"""motion_plan 으로 움직이는 가상 로봇 (robot_server.SimBackend 의 담기 순서 · 봉투 자리 계산은 그대로).
같은 상품이 여러 개면 '지금 안 걸리고 꺼낼 수 있는 것'부터 집는다. 꺼낼 수 없으면 부딪히지 않고 건너뛴다."""
import hashlib
import json
import math
import os
import pickle
import time

import numpy as np

import config
import collision as COL
import motion_plan as MP
import robot_server as RS
from logic.basket import Placed
from logic import sim_world
from robot import sim_arm as SA
from robot.robot_arm import MotionError, PlaceFailed

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser(os.environ.get("PHOTO_CACHE", "~/.cache/rokey_photo_sim.pkl"))          # 한 번 찾은 집는 방법 (파일이 바뀌면 다시 계산)


class PlannedBackend(RS.SimBackend):
    view_moves = False

    def __init__(self, speed, publish_joints, shelf_file=None):
        super().__init__(speed, publish_joints, shelf_file=shelf_file)
        self.planner = MP.Planner(json.load(open(shelf_file, encoding="utf-8")))
        wrap = SA._wrap_near                                        # movej 는 계획한 관절값 그대로 (한 바퀴 다르게 감지 않음 — 두산 movej 와 같음)
        SA._wrap_near = lambda q, ref: list(q) if ref is self.arm.q else wrap(q, ref)
        self.stage_item = None                                      # 탁자에 잠깐 놓은 상품
        self.eye = None                                             # 가상 RealSense (sim/virtual_realsense.py)
        self.pushing = None                                         # 굴리는 중인 캔 (item, push)
        self.bag_items = []                                         # 봉투에 놓은 상품 장애물 (실제 놓인 모양)
        h = hashlib.md5()
        for f in (shelf_file, os.path.join(HERE, "motion_plan.py"), os.path.join(HERE, "collision.py"), os.path.join(HERE, "photo_sim.py")):
            h.update(open(f, "rb").read())
        h.update(str((config.BASKET_CENTER, config.BASKET_YAW, config.BASKET_SIZE, config.SIM_BAG_WALL)).encode())
        self.sig, self.cache = h.hexdigest(), {}
        try:
            sig, c = pickle.load(open(CACHE, "rb"))
            self.cache = c if sig == self.sig else {}
        except Exception:
            pass

    # ---------------------------------------------------------------- RealSense 로 확인 (가상 카메라)
    def observe(self, what, title=""):
        """촬영 자세로 가서 확인하고 결과를 RViz 에 (집기 전: 상자 · 매대, 담은 뒤: 상자)"""
        if self.eye is None:
            from virtual_realsense import VirtualRealSense
            self.eye = VirtualRealSense(self)
        self.stage = "RealSense 확인"
        q = self.eye.pose(what)
        if q is None:
            print(f"  📷 {what}: 닿는 촬영 자세가 없어 확인을 건너뜁니다")
            return None
        obs = [MP.obstacle(s) for p in self.shelf.slots for s in self._left(p)] + [x["box"] for x in self.bag_items]
        self.text = {"box": "RealSense: box", "upper": "RealSense: upper shelf", "lower": "RealSense: lower shelf"}[what]
        try:
            q = min(self.planner.same_pose(self.planner._norm(q)), key=lambda v: self.planner.travel(self.arm.q, v) + self.planner.travel(v, config.JREADY))
            self.go(q, self.arm.gripper.width, None, obs)
        except MP.NoPlan:
            print(f"  📷 {what}: 촬영 자세로 가는 길이 없어 건너뜁니다")
            return None
        r = self.eye.check_box(title) if what == "box" else self.eye.check_shelf(what)
        self.arm._sleep(1.5)                                        # 잠깐 멈춰서 보여 줌
        return r

    def new_bag(self):
        super().new_bag()
        self.bag_items = []

    # ---------------------------------------------------------------- 매대: 집을 수 있는 것 고르기
    def _left(self, pid):
        return list(self.shelf.slots[pid][self.shelf.first[pid]:self.shelf.first[pid] + self.shelf.count[pid]])

    def choose(self, pid, left):
        """남은 것(left) 중 안 부딪히고 꺼낼 수 있는 pid → (자리, 집는 방법) 또는 (None, 이유)"""
        others = [s for p in left for s in left[p]]
        why = "매대에 없음"
        for s in left[pid]:
            obs = [o for o in others if o is not s]
            key = (pid, s["x"], s["y"], tuple(sorted((o["pid"], o["x"], o["y"]) for o in obs)))
            if key not in self.cache:
                try:
                    self.cache[key] = self.planner.grasp(s, obs)
                except MP.NoPlan as e:
                    self.cache[key] = str(e)
                os.makedirs(os.path.dirname(CACHE), exist_ok=True)
                pickle.dump((self.sig, self.cache), open(CACHE, "wb"))
            if isinstance(self.cache[key], dict):
                return s, self.cache[key]
            why = self.cache[key]
        return None, why

    def go(self, q, width, held=None, obs=()):
        self.follow(self.planner.path(self.arm.q, q, width, held, list(obs)))

    def follow(self, pts):
        """중간 자세에서 멈추지 않고 이어서 움직임 (실제 두산 팔의 movej radius 로 잇기에 해당). 검사한 꺾은선을 그대로 따라감"""
        arm = self.arm
        if len(pts) == 1:
            arm.movej(list(pts[0]))
            return
        P = [np.array(arm.q, float)] + [np.array(v, float) for v in pts]
        t = np.array([0.0] + list(np.cumsum([np.abs(b - a).max() for a, b in zip(P, P[1:])])))
        total = t[-1] / config.VELOCITY / arm.speed
        n = max(int(total * arm.hz), 2)
        for k in range(1, n + 1):
            s = k / n
            x = (s * s * (3 - 2 * s)) * t[-1]
            i = min(int(np.searchsorted(t, x, side="right")) - 1, len(P) - 2)
            arm.q = list(P[i] + (P[i + 1] - P[i]) * ((x - t[i]) / max(t[i + 1] - t[i], 1e-9)))
            arm._emit()
            arm._sleep(total / n)
        arm.q = list(P[-1])
        arm._emit()

    def pose(self, M):
        return SA.matrix_to_pose(M)

    # ---------------------------------------------------------------- 담기
    #   담기 전에 주문 전체를 여러 배치로 짜 보고 가장 많이 담는 것을 고른다 (구석 · 세우기 우선 여부)
    VARIANTS = [("row", False), ((-1, 0), False), ((-1, 1), True), ((-1, -1), True), ((-1, 1), False), ((-1, -1), False), ((1, 1), True), ((1, -1), False)]
    PLAN_BUDGET = 150.0                                              # 배치를 더 찾아보는 최대 시간(초)

    def _plan_order(self, seq, corner, stand):
        """seq 를 차례로 (막힌 것은 뒤로 미뤄) 담는 계획 → (단계 목록, 못 담는 것)"""
        row = corner == "row"                                       # 캔을 한 줄로 (15cm 변과 나란히 눕혀 3개)
        self.planner.corner = (-1, 0) if row else corner
        left = {p: list(self.shelf.slots[p][self.shelf.first[p]:self.shelf.first[p] + self.shelf.count[p]]) for p in self.shelf.slots}
        bag, steps, skipped, queue, retry, moved = list(self.bag_items), [], [], list(seq), [], False
        while queue or retry:
            if not queue:
                if not moved:
                    skipped += [(p, "막혀 있어 안 부딪히고 꺼낼 수 없음") for p in retry]
                    break
                queue, retry, moved = retry, [], False
            pid = queue.pop(0)
            if not left.get(pid):
                skipped.append((pid, "매대에 없음"))
                continue
            s, g = self.choose(pid, left)
            if s is None:
                retry.append(pid)
                continue
            try:
                put, g, g2, pl = self.plan_bag(pid, s, g, bag, stand, row)
            except MP.NoPlan:
                skipped.append((pid, "봉투 옆면에 안 닿고 넣을 자리 없음"))
                continue
            it, d, rnd = self.pp.item(pid), MP.dims(s), pid in sim_world.ROUND
            c, flat = pl["c"] - [0, 0, 5.0], not (pl["mode"] == "lying" and rnd)
            item = {"pid": pid, "c": c, "uv": pl["uv"], "h": pl["half"], "top": pl["base"] + 2 * pl["half"][2], "R": pl["R_item"], "d": d,
                    "weight": it.weight, "fragile": it.fragile, "stack": flat,
                    "box": MP.Cyl("봉투:" + pid, c, d[0] / 2, d[2] / 2, pl["R_item"]) if rnd else COL.Box("봉투:" + pid, c, pl["half"], math.radians(config.BASKET_YAW))}
            before = list(bag)
            if pl.get("extra"):
                item = dict(item, row=True, stack=False)
            bag = self._after(bag, item, pl)
            steps.append((pid, s, g, put, g2, pl, item, before, list(bag)))
            left[pid] = [o for o in left[pid] if o is not s]
            moved = True
        return steps, skipped

    def pack(self, items, progress):
        seq, plan = self.sequence(items)
        self.pp.last_plan = plan
        self.observe("box", "물건 집기 전")
        for sh in sorted({self.shelf.slots[p][0]["shelf"] for p in set(seq) if self.shelf.slots.get(p)}, reverse=True):
            self.observe(sh)
        best, t0 = None, time.time()
        cans = sum(p in sim_world.ROUND and bool((self.info.get(p, {}).get("packing") or {}).get("rolls_when_lying")) for p in seq)
        variants = [v for v in self.VARIANTS if v[0] != "row" or cans >= 2]
        for corner, stand in variants:
            r = self._plan_order(seq, corner, stand)
            # 많이 담는 것 → 같으면 덜 움직이는 것 (탁자에 놓았다 다시 잡기는 약 25초)
            sec = sum(st[5].get("time", 0.0) for st in r[0])
            if best is None or (len(r[0]), -sec) > (len(best[0]), -best[2]):
                best = (*r, sec)
            full = not any("봉투" in w for _, w in best[1])
            if (full and not any(st[3] for st in best[0])) or time.time() - t0 > (45.0 if full else self.PLAN_BUDGET):
                break
        steps, skipped, _ = best
        done = {}
        for pid, why in skipped:
            print(f"  ⏭ {self.info.get(pid, {}).get('name', pid)}: {why}")
        for pid, s, g, put, g2, pl, item, bag, after in steps:
            name = self.info.get(pid, {}).get("name", pid)
            self.text = f"{sum(done.values()) + 1}/{len(seq)} {pid}"
            progress(pid, sum(done.values()), current=True)
            print(f"    [plan] {name}: 좌우 {g['yaw']}° · 아래로 {g['pitch']}° ({g['mv']}) 로 집기 ({g['rise']:.0f}mm 들고 {g['pull']:.0f}mm 빼기), 여유 {g['gap']:.0f}mm → "
                  + ("탁자에 놓고 위에서 다시 잡아 " if put else "") + f"봉투 ({pl['c'][0]:.0f}, {pl['c'][1]:.0f}) 받침 {pl['base']:.0f}mm 에 "
                  + f"{'한 줄로 눕혀서' if pl.get('extra') else '눕혀서' if pl['mode'] == 'lying' else '세워서'}, 손 기울기 {pl['tilt']:.0f}° (들어갈 때 {pl.get('lean', 0):.0f}° 더 기울임)")
            ss, i = self.shelf.slots[pid], self.shelf.first[pid]    # 고른 것을 맨 앞으로 (take 가 앞에서 뺌)
            k = next(j for j, v in enumerate(ss) if v is s)
            ss[i], ss[k] = ss[k], ss[i]
            self.shelf.take(pid)
            rest = g["obs"] + [x["box"] for x in bag]
            arm = self.arm
            try:
                self._take(g, s, np.eye(3), [s["x"], s["y"], s["z"] + s["height"] / 2], rest)
                arm.movel(self.pose(g["M_lift"]))
                if g["pull"] > 0:
                    arm.movel(self.pose(g["M_exit"]))
                self.stage = "탁자에 놓기" if put else "상자로 옮기기"
                if put:                                             # 탁자에 놓고 → 손을 빼고 → 위에서 다시 잡음
                    self.go(put["q_above"], g["w"], g["held"], rest)
                    arm.movel(self.pose(put["M_place"]))
                    self._open(g["width"])
                    self.stage_item = dict(s, x=put["c"][0], y=put["c"][1], z=0.0, R=put["R_item"])
                    arm.movel(self.pose(put["M_back"]))
                    self._take(g2, s, put["R_item"], put["c"] - [0, 0, 4.0], rest, [MP.obstacle(g2["item"])])
                    self.stage_item = None
                    arm.movel(self.pose(g2["M_exit"]))
                self.stage = "상자로 옮기기"
                self.go(pl["q_above"], g2["w"], g2["held"], rest)
                self.stage = "상자에 넣기"
                arm.movel(self.pose(pl["M_place"]))
                self._open(pl["rel"])
                settled = pl.get("extra") and pl["extra"][0] == "settle"
                self.bag_items = after if settled else bag + [item]         # (셋째 캔은 놓는 순간 벌어지며 내려앉음)
                arm.movel(self.pose(pl["M_above"]))
                width = pl["rel"]
                if pl.get("push"):                                          # 닫은 손가락으로 캔을 벽까지 굴림
                    p, width = pl["push"], 0.0
                    arm.gripper.open_to(0.0)
                    self.go(p["q_above"], 0.0, None, g["obs"] + [x["box"] for x in self.bag_items])
                    arm.movel(self.pose(p["M_start"]))
                    self.bag_items, self.pushing = bag, (item, p)
                    arm.movel(self.pose(p["M_end"]))
                    self.bag_items, self.pushing = after, None
                    arm.movel(self.pose(p["M_up"]))
                self.bag_items = after
                self.pp.placed = [Placed(x["pid"], x["c"][0], x["c"][1], 2 * x["h"][0], 2 * x["h"][1], x["top"] - 2 * x["h"][2], x["top"],
                                         x["weight"], x["fragile"], stackable=x["stack"]) for x in self.bag_items]
            except (MP.NoPlan, MotionError) as e:
                self.stage_item = None
                if arm.held is not None:                            # 쥔 채 실패 → 떨어뜨리지 않고 그 자리에 멈춤 (직원이 받음)
                    raise PlaceFailed(pid, name, e, at_ready=False)
                raise MotionError(f"{name}: {e}")
            done[pid] = done.get(pid, 0) + 1
            progress(pid, sum(done.values()))
        if done:
            self.observe("box", "다 담은 뒤")
        self.stage = "대기 자세로"
        self.go(config.JREADY, self.arm.gripper.width, None, [x["box"] for x in self.bag_items]
                + [MP.obstacle(s) for p in self.shelf.slots for s in self._left(p)])
        self.text = ""
        return done, skipped

    def _after(self, bag, item, pl):
        """놓은 (굴린 · 내려앉은) 뒤 상자 안 물건 목록"""
        ex = pl.get("extra")
        bag = list(bag) + [item]
        if ex and ex[0] == "push":
            bag[-1] = self._moved(item, ex[2], None)
        elif ex and ex[0] == "settle":
            bag = [dict(self._moved(x, u, z), stack=True) for x, u, z in self.planner.settle(bag, config.BASKET_SIZE[0])]
        return bag

    @staticmethod
    def _moved(x, u, zc):
        """상자 안 물건을 u 자리로 (zc: 바닥에서 중심 높이, None 이면 그대로)"""
        B = MP.Rotation.from_euler("z", math.radians(config.BASKET_YAW)).as_matrix()
        c = np.array(x["c"], float)
        c[:2] = np.array(config.BASKET_CENTER[:2]) + B[:2, :2] @ [u, x["uv"][1]]
        if zc is not None:
            c[2] = config.BASKET_CENTER[2] + zc
        return dict(x, c=c, uv=np.array([u, x["uv"][1]]), top=c[2] - config.BASKET_CENTER[2] + x["h"][2],
                    box=MP.Cyl("봉투:" + x["pid"], c, x["d"][0] / 2, x["d"][2] / 2, x["R"]))

    def _open(self, width):
        self.arm.gripper.open_to(width)
        self.arm.held = None

    def _take(self, g, s, R, c, rest, extra=None):
        """g 의 방법으로 다가가 쥠. R · c: 상품의 지금 방향 · 중심"""
        arm, d = self.arm, MP.dims(s)
        arm.gripper.open_to(g["width"])
        self.stage = "매대로 가기" if extra is None else "탁자에서 다시 잡기"
        self.go(g["q_pre"], g["width"], None, rest + (extra if extra is not None else [MP.obstacle(s)]))
        if extra is None:
            self.stage = "매대 들어가기 · 나오기"
        arm.target_item = dict(s, length=d[0], width=d[1], grip_width=g["w"], T_world=MP.mat(np.array(R), c))
        arm.movel(self.pose(g["M_grasp"]))
        arm.gripper.grip()

    def plan_bag(self, pid, s, g, bag, stand=False, row=False):
        """→ (탁자에 놓기 또는 None, 매대에서 집는 방법, 봉투에 넣을 때 쥔 방법, 놓기). 세우기가 우선, 눕혀도 되는 상품만 눕힘"""
        it, pk = self.pp.item(pid), self.info.get(pid, {}).get("packing") or {}
        modes = ["upright"] + (["lying"] if pk.get("can_lie") else [])

        def rule(b):                                                # 그 위에 올려도 되나 (basket.py 규칙 + 상품 속성)
            if not b["stack"] or it.weight > b["weight"]:
                return False
            if b["fragile"]:
                return it.weight <= config.FRAGILE_TOP_MAX_G
            how = (self.info.get(b["pid"], {}).get("packing") or {}).get("stack_on_top", "no")
            return how == "yes" or (how == "light_only" and it.weight <= config.FRAGILE_TOP_MAX_G)
        obs = g["obs"] + [x["box"] for x in bag]
        alts = g.get("alts") or [g]
        best, why = None, MP.NoPlan(f"{pid}: 세울 방법이 없음")
        tries = ([dict(row=True)] if row and "lying" in modes else []) + ([dict()] if not stand else [])
        for kw in tries:                                            # 바로 넣기: 집는 방법마다 넣어 보고, 집기 + 옮기기 시간이 가장 짧은 것
            for a in alts:
                try:
                    pl = self.planner.place(a, s, modes, bag, rule, **kw)
                except MP.NoPlan as e:
                    why = e
                    continue
                t = a["before"] + pl["carry"]
                if best is None or t < best[0]:
                    best = (t, None, a, a, dict(pl, time=t))
            if best is not None:
                return best[1:]
        found = None
        for a in alts[:2]:                                          # 위에서 다시 잡으면 세워서 넣을 수 있음
            for n, (put, g2) in enumerate(self.planner.stage(a, s, obs)):
                if n >= 4:                                          # (다시 잡는 방법 4가지까지만)
                    break
                try:
                    pl = self.planner.place(g2, s, ["upright"], bag, rule, iters=10, budget=8.0)
                except MP.NoPlan as e:
                    why = e
                    continue
                t = a["before"] + self.planner.travel(a["q_exit"], put["q_above"]) + self.planner.travel(put["q_back"], g2["q_pre"]) + pl["carry"]
                if found is None or t < found[0]:
                    found = (t, put, a, g2, dict(pl, time=t + 25.0))
            if found is not None:
                break
        if found is not None:
            return found[1:]
        if stand:                                                   # (세우기 우선) 못 세우면 눕히기
            pl = self.planner.place(g, s, modes, bag, rule)
            return None, g, g, dict(pl, time=g["before"] + pl["carry"])
        raise why

    def markers(self):
        """매대 · 봉투 표시 + 충돌 검사에 쓰는 선반 판 · 기둥 · 탁자 (벽은 화면을 가려 뺌)"""
        out = [m for m in super().markers() if m["ns"] != "bag_items"]
        shown = [(b["pid"], b["d"], b["R"], b["c"], (0.18, 0.62, 0.56, 0.9)) for b in self.bag_items]
        if self.pushing is not None:                                 # 손가락이 민 만큼 굴러간 자리
            x, p = self.pushing
            B = MP.Rotation.from_euler("z", math.radians(config.BASKET_YAW)).as_matrix()
            u = (B.T[:2, :2] @ (self.arm.tcp_matrix()[:2, 3] - config.BASKET_CENTER[:2]))[0] + p["sg"] * (p["r"] + p["t"])
            m = self._moved(x, max(u, p["u0"]) if p["sg"] > 0 else min(u, p["u0"]), None)
            shown.append((m["pid"], m["d"], m["R"], m["c"], (0.95, 0.55, 0.15, 0.95)))
        if self.stage_item is not None:
            s = self.stage_item
            shown.append((s["pid"], MP.dims(s), s["R"], [s["x"], s["y"], s["height"] / 2], (0.95, 0.75, 0.15, 0.95)))
        for k, (pid, d, R, c, col) in enumerate(shown):              # 봉투 안 · 탁자에 잠깐 놓은 상품 (실제 놓인 방향)
            out.append({"ns": "bag_items", "id": k, "type": "cylinder" if pid in sim_world.ROUND else "cube", "pos": tuple(np.array(c) / 1000),
                        "quat": sim_world._quat(R), "scale": tuple(np.array(d) / 1000), "color": col})
        for k in range(len(shown), 20):
            out.append({"ns": "bag_items", "id": k, "type": "delete"})
        for k in range(len(self.pp.placed), 20):                     # 새 봉투면 예전 이름표도 지움
            out.append({"ns": "bag_labels", "id": k, "type": "delete"})
        for k, b in enumerate(self.planner.static):
            if b.name == "벽":
                continue
            c, h = b.c.copy(), b.h.copy()
            if b.name == "탁자":                                     # 윗면만 얇게
                c[2], h[2] = -10.0, 10.0
            out.append({"ns": "world", "id": k, "type": "cube", "pos": tuple(c / 1000), "scale": tuple(2 * h / 1000),
                        "quat": (0.0, 0.0, float(np.sin(b.yaw / 2)), float(np.cos(b.yaw / 2))),
                        "color": (0.72, 0.6, 0.42, 0.7) if b.name == "탁자" else (0.95, 0.95, 1.0, 0.45) if b.name == "봉투벽" else (0.85, 0.85, 0.88, 0.55)})
        return out

    def bag(self, cmd, pid=None, count=1):
        if cmd == "new_bag":
            self.bag_items = []
        return super().bag(cmd, pid, count)
