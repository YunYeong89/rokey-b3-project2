"""motion_plan 으로 움직이는 가상 로봇 (robot_server.SimBackend 의 담기 순서 · 봉투 자리 계산은 그대로).
같은 상품이 여러 개면 '지금 안 걸리고 꺼낼 수 있는 것'부터 집는다. 꺼낼 수 없으면 부딪히지 않고 건너뛴다."""
import contextlib
import hashlib
import itertools
import json
import math
import os
import pickle
import random
import time

import numpy as np

import config
import collision as COL
import depth_fit as DF
import motion_plan as MP
import robot_server as RS
from logic.basket import Placed
from logic import sim_world
from robot import sim_arm as SA
from robot.robot_arm import Interrupted, MotionError, PlaceFailed

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser(os.environ.get("PHOTO_CACHE", "~/.cache/rokey_photo_sim.pkl"))          # 한 번 찾은 집는 방법 (파일이 바뀌면 다시 계산)


CANS = {"cola", "pepsi"}                                            # 같은 크기 캔 — 3개면 짧은 변과 나란히 눕혀 한 줄로 깔고 그 위에 쌓음


class PlannedBackend(RS.SimBackend):
    view_moves = False

    def __init__(self, speed, publish_joints, shelf_file=None):
        super().__init__(speed, publish_joints, shelf_file=shelf_file)
        self.planner = MP.Planner(json.load(open(shelf_file, encoding="utf-8")))
        self.planner.cancel = lambda: self.arm.check_stop()          # 경로 · 배치 계산 중에도 음성 '멈춰'를 봄 (robot_server 가 arm.stop 을 줌)
        wrap = SA._wrap_near                                        # movej 는 계획한 관절값 그대로 (한 바퀴 다르게 감지 않음 — 두산 movej 와 같음)
        SA._wrap_near = lambda q, ref: list(q) if ref is self.arm.q else wrap(q, ref)
        self.stage_item = None                                      # 탁자에 잠깐 놓은 상품
        self.doing = None                                           # 옮기는 중인 상품 {pid, s, g, put, g2, grip: g · g2 · None(탁자 위 · 아직 안 쥠)} — 멈췄을 때 되돌리기용
        self.eye = None                                             # 가상 RealSense (sim/virtual_realsense.py)
        self.pushing = None                                         # 굴리는 중인 캔 (item, push)
        self.side_items = []                                        # 상자에 안 들어가 장바구니 왼쪽 탁자에 둔 상품
        self.bag_items = []                                         # 봉투에 놓은 상품 장애물 (실제 놓인 모양)
        h = hashlib.md5()
        for f in (shelf_file, os.path.join(HERE, "motion_plan.py"), os.path.join(HERE, "depth_fit.py"), os.path.join(HERE, "collision.py"), os.path.join(HERE, "photo_sim.py"), os.path.join(HERE, "planned_backend.py")):
            h.update(open(f, "rb").read())
        h.update(str((config.BASKET_CENTER, config.BASKET_YAW, config.BASKET_SIZE, config.SIM_BAG_WALL, config.CONTAINER_DEPTH, config.CONTAINER_MAX)).encode())
        self.sig, self.cache = h.hexdigest(), {}
        try:
            sig, c = pickle.load(open(CACHE, "rb"))
            self.cache = c if sig == self.sig else {}
        except Exception:
            pass

    # ---------------------------------------------------------------- RealSense 로 확인 (가상 카메라)
    def observe(self, what, title="", ask=None, name=None):
        """촬영 자세로 가서 확인하고 결과를 RViz 에 (집기 전: 상자 · 매대, 담은 뒤: 상자)"""
        if self.eye is None:
            from virtual_realsense import VirtualRealSense
            self.eye = VirtualRealSense(self)
        self.stage = "RealSense 확인"
        q = self.eye.pose(what)
        if q is None:
            print(f"  📷 {what}: 닿는 촬영 자세가 없어 확인을 건너뜁니다")
            self.eye.answer = (True, [], [], None)                  # 못 찍으면 계획대로
            return None
        obs = [MP.obstacle(s) for p in self.shelf.slots for s in self._left(p)] + [x["box"] for x in self.bag_items + self.side_items]
        text, self.text = self.text, {"box": "RealSense: box", "upper": "RealSense: upper shelf", "lower": "RealSense: lower shelf"}[what]
        try:
            q = min(self.planner.same_pose(self.planner._norm(q)), key=lambda v: self.planner.travel(self.arm.q, v) + self.planner.travel(v, config.JREADY))
            self.go(q, self.arm.gripper.width, None, obs)
        except MP.NoPlan:
            print(f"  📷 {what}: 촬영 자세로 가는 길이 없어 건너뜁니다")
            self.text, self.eye.answer = text, (True, [], [], None)
            return None
        r = self.eye.check_box(title, ask, name) if what == "box" else self.eye.check_shelf(what)
        self.text = text
        self.arm._sleep(1.5 if ask is None else 1.0)                                        # 잠깐 멈춰서 보여 줌
        return r

    DEPTH = os.environ.get("PHOTO_DEPTH", "1") != "0"               # 넣을 때마다 RealSense 깊이로 확인

    def _shape(self, pid):
        """깊이 탐색에 쓰는 상품 모양 → (크기, 둥근가, 눕혀도 되나, 세워도 되나, 길쭉한 판인가)"""
        d, pk = MP.dims((self._left(pid) or self.shelf.slots[pid])[0]), self.info.get(pid, {}).get("packing") or {}
        return d, pid in sim_world.ROUND, bool(pk.get("can_lie")) or pid in self.planner.EDGE, pid not in self.planner.LIE_ONLY, pid in self.planner.LEAN_LAY

    def _search(self, pid, H, us, vs):
        d, rnd, lie, up, flat = self._shape(pid)
        return DF.search(H, us, vs, d, rnd, lie, up, np.array(config.BASKET_SIZE) / 2, config.CONTAINER_MAX, flat)

    def _ask(self, pid, pl, last=None):
        """깊이로 빈 공간을 탐색해, 계획한 자리가 찾은 빈자리 중 하나인지 묻는 함수 → ask. last: 방금 놓은 상품 (어디 앉았는지 확인)"""
        ex, half, (u, v) = pl.get("extra") or ("",), pl["half"], pl["uv"]
        name = self.info.get(pid, {}).get("name", pid)
        u, top = (ex[1] if ex[0] in ("nest", "arch") else u), pl["base"] + 2 * half[2]
        v = ex[4] if ex[0] == "nest" and len(ex) > 4 else v

        def ask(H, us, vs):
            out = []
            if last is not None:
                z = DF.top_at(H, us, vs, *last["uv"], *last["h"][:2])
                if z is not None:
                    out.append(f"방금 넣은 {self.info.get(last['pid'], {}).get('name', last['pid'])}: 잰 윗면 {z:.0f} mm (예상 {last['top']:.0f})")
            if ex[0] in ("push", "row"):                                         # 콜라 첫째 · 둘째: 바닥이 비었나
                z = DF.top_at(H, us, vs, u, v, half[0], half[1]) or 0.0
                return z < DF.TOL, out + [f"다음 {name}: 바닥 자리 잰 높이 {z:.0f} mm → {'넣음' if z < DF.TOL else '안 들어감'}"], [], (u, v, half[0], half[1])
            if ex[0] in ("settle", "arch"):                                      # 사이 · 옆으로 밀고 앉는 것: 남은 폭
                w = DF.gap_width(H, 20.0 if ex[0] == "settle" else 90.0)
                ok = w >= 2 * half[0] - (12.0 if ex[0] == "settle" else 22.0)
                return ok, out + [f"다음 {name}: 남은 폭 {w:.0f} mm → {'밀고 들어감' if ok else '안 들어감'}"], [], (u, v, half[0], half[1])
            found = self._search(pid, H, us, vs)
            spots = DF.places(found)
            hit = DF.near(found, None, u, v, top)
            out.append(f"다음 {name}: 깊이 탐색 빈자리 {len(spots)}곳 → " + (f"({u:+.0f}, {v:+.0f}) 에 {hit[1]}, 윗면 {hit[0]:.0f} mm (계획 {top:.0f})" if hit else "계획한 자리와 안 맞음"))
            return hit is not None, out, spots, (u, v, half[0], half[1])
        return ask

    def _ask_rest(self, pids, last=None):
        """계획에서 못 넣은 상품들: 깊이로 빈자리 탐색"""
        def ask(H, us, vs):
            out, spots = [], []
            for pid in pids:
                got = DF.places(self._search(pid, H, us, vs))
                spots += got
                out.append(f"{self.info.get(pid, {}).get('name', pid)}: " + (f"빈자리 {len(got)}곳 보임 (윗면 {got[0][0]:.0f} mm~)" if got else "20cm 안에 빈자리 없음"))
            return False, out, spots, None
        return ask

    def _by_depth(self, pid):
        """지금 찍은 깊이에서 찾은 빈자리에 넣는 계획을 바로 다시 세움 → 단계 또는 None"""
        left = {p: self._left(p) for p in self.shelf.slots}
        if self.eye is None or getattr(self.eye, "H", None) is None or not left.get(pid):
            return None
        found = DF.places(self._search(pid, *self.eye.H), 12.0)
        s, g = self.choose(pid, left)
        if not found or s is None:
            return None
        pl, corner = self.planner, self.planner.corner
        self.loose = pl.loose = True
        pl.only = [(f[2], f[3]) for f in found]
        try:
            for pl.corner in ((-1, 0), (9, 0)):
                try:
                    put, a, g2, plan = self.plan_bag(pid, s, g, list(self.bag_items))
                except MP.NoPlan:
                    continue
                item, after = self._put(pid, s, plan, list(self.bag_items))
                return (pid, s, a, put, g2, plan, item, list(self.bag_items), after)
        finally:
            self.loose, pl.loose, pl.only, pl.corner = False, False, None, corner
        return None

    def new_bag(self):
        if os.environ.get("PHOTO_REFILL"):                          # 주문마다 매대를 처음처럼 다시 채움 (연속 시연)
            self.shelf = self._make_shelf(self.shelf.path)
        super().new_bag()
        self.bag_items, self.side_items = [], []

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
                self.save_cache()
            if isinstance(self.cache[key], dict):
                return s, self.cache[key]
            why = self.cache[key]
        return None, why

    def save_cache(self):
        os.makedirs(os.path.dirname(CACHE) or ".", exist_ok=True)
        tmp = CACHE + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump((self.sig, self.cache), f)
        os.replace(tmp, CACHE)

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
    ROWS = [(("row", -1, 0), False), (("row", 9, 0), False), (("row", 0, 0), False), (("row", -1, 1), False), (("row", 1, -1), False)]     # 캔 한 줄 + 나머지를 채우는 구석
    VARIANTS = [ROWS[0], ((-1, 0), False), ((-1, 1), True), ((-1, -1), True), ((-1, 1), False), ((-1, -1), False), ((1, 1), True), ((1, -1), False)]
    loose = False                                                    # 쌓기 규칙(무게 · 위에 못 올림)을 무시하고 자리 · 안정만 봄
    PLAN_BUDGET = float(os.environ.get("PLAN_BUDGET", "150"))          # 배치를 더 찾아보는 최대 시간(초) — 9개 주문에서 200초와 담은 개수가 같았음

    def _plan_order(self, seq, corner, stand):
        """seq 를 차례로 (막힌 것은 뒤로 미뤄) 담는 계획 → (단계 목록, 못 담는 것)"""
        row = corner[0] == "row"                                    # 캔을 한 줄로 (15cm 변과 나란히 눕혀 3개)
        self.planner.corner = corner[1:] if row else corner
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
            memo = ("bag", pid, s["x"], s["y"], tuple(sorted((o["pid"], o["x"], o["y"]) for p in left for o in left[p])),
                    tuple((x["pid"], *np.round(x["c"], 1)) for x in bag + self.side_items), "L" if self.loose else stand, row,
                    None if row and pid in CANS and len(bag) < 3 else self.planner.corner)     # (콜라 한 줄은 구석 설정과 상관없음)
            if memo not in self.cache:                              # 같은 상황은 한 번만 계산 (10번 연속 실행 등)
                try:
                    self.cache[memo] = self.plan_bag(pid, s, g, bag, stand, row)
                except MP.NoPlan as e:
                    self.cache[memo] = str(e)
                self.save_cache()
            got = self.cache[memo]
            if not isinstance(got, str):
                put, g, g2, pl = got
            else:
                skipped.append((pid, "봉투 옆면에 안 닿고 넣을 자리 없음"))
                continue
            before = list(bag)
            item, bag = self._put(pid, s, pl, bag)
            steps.append((pid, s, g, put, g2, pl, item, before, list(bag)))
            left[pid] = [o for o in left[pid] if o is not s]
            moved = True
        return steps, skipped

    @staticmethod
    def _how(pl):
        """놓는 방법을 글로"""
        kind, drop = (pl.get("extra") or ("",))[0], pl.get("drop", 5.0)
        if "slope" in pl:
            return f"다른 상품에 기대어 {pl['slope']:.0f}° 비스듬히"
        if pl["mode"] == "lean":
            return f"집은 그대로 기울여 넣고 {drop:.0f}mm 위에서 놓아 눕히기"
        how = {"arch": "먼저 눕힌 것을 옆으로 밀고 나란히 눕혀서", "nest": "골에 눕혀서", "push": "한 줄로 눕혀서", "row": "한 줄로 눕혀서",
               "settle": "한 줄로 눕혀서"}.get(kind, "눕혀서" if pl["mode"] == "lying" else "세워서")
        return how + (f" ({drop:.0f}mm 위에서 떨어뜨림)" if drop > 12 else "")

    def _more(self, queue, side, late, tried):
        """계획한 것을 다 담은 뒤: 못 넣은 상품을 깊이로 찾은 빈자리에 넣어 봄 (되면 queue 에 추가)"""
        if not self.DEPTH:
            return False
        for v in list(side) + [(p,) for p in late]:
            pid = v[0]
            if tried.get(pid):
                continue
            tried[pid] = True
            self.observe("box", f"{self.info.get(pid, {}).get('name', pid)} 빈자리 탐색", self._ask_rest([pid]), f"rest_{pid}")
            step = self._by_depth(pid)
            print(f"  🔍 {self.info.get(pid, {}).get('name', pid)}: 깊이로 찾은 빈자리에 " + ("넣기로 함" if step else "로봇이 넣을 방법 없음 → 장바구니 왼쪽"))
            if step:
                if v in side:
                    side.remove(v)
                else:
                    late.remove(pid)
                queue.append(step)
                return True
        return False

    def _put(self, pid, s, pl, bag):
        """놓기 계획 pl 대로 놓은 상품과 그 뒤 상자 안 목록 → (item, bag)"""
        it, d, rnd = self.pp.item(pid), MP.dims(s), pid in sim_world.ROUND
        c, flat = pl["c"] - [0, 0, pl.get("drop", 5.0) if pl["mode"] != "lean" else 5.0], not (pl["mode"] == "lying" and rnd)
        item = {"pid": pid, "c": c, "uv": pl["uv"], "h": pl["half"], "top": pl["base"] + 2 * pl["half"][2], "R": pl["R_item"], "d": d,
                "weight": it.weight, "fragile": it.fragile, "stack": flat, "narrow": self.planner.narrow(pl["uv"], pl["half"], pl["base"], bag),
                "box": MP.Cyl("봉투:" + pid, c, d[0] / 2, d[2] / 2, pl["R_item"]) if rnd else COL.Box("봉투:" + pid, c, pl["half"], math.radians(config.BASKET_YAW))}
        if pl["mode"] == "lean":                                # 놓으면 넘어가 누움 → 누운 자리 · 방향으로 기록
            bx = COL.Box("봉투:" + pid, pl["lay"]["c"], np.array(d) / 2)
            bx.R = np.array(pl["lay"]["R"])                     # (비스듬히 기댄 것도 모양 그대로)
            item.update(c=pl["lay"]["c"], R=pl["lay"]["R"], stack=False, box=bx, tilt="slope" in pl)
        if pl.get("extra") and pl["extra"][0] in ("nest", "arch"):         # 깔린 캔 사이 홈으로 굴러 들어가 누움
            item = self._moved(dict(item, release=item), pl["extra"][1], pl["extra"][2], pl["extra"][4] if pl["extra"][0] == "nest" and len(pl["extra"]) > 4 else None)
        elif pl.get("extra") and pl["extra"][0] != "lay":
            item = dict(item, row=True, stack=False)
        return item, self._after(bag, item, pl)

    def pack(self, items, progress):
        seq, plan = self.sequence(items)
        self.pp.last_plan = plan
        self.observe("box", "물건 집기 전")
        for sh in sorted({self.shelf.slots[p][0]["shelf"] for p in set(seq) if self.shelf.slots.get(p)}, reverse=True):
            self.observe(sh)
        steps, skipped, side = self.best_plan(seq)
        side, done = list(side), {}
        for pid, why in skipped:
            print(f"  ⏭ {self.info.get(pid, {}).get('name', pid)}: {why}")
        queue, late, shot, redo, tried = list(steps), [], 0, {}, {}
        while queue or self._more(queue, side, late, tried):
            pid, s, g, put, g2, pl, item, bag, after = queue.pop(0)
            name = self.info.get(pid, {}).get("name", pid)
            self.text = f"{sum(done.values()) + 1}/{len(seq)} {pid}"
            progress(pid, sum(done.values()), current=True)
            if self.DEPTH:                                          # 넣을 때마다 찍어서 빈 공간 탐색 (첫 상품은 집기 전에 찍은 사진으로)
                last = self.bag_items[-1] if self.bag_items else None
                ask, ok = self._ask(pid, pl, last), False
                for k in range(2):
                    if shot == 0 and k == 0 and getattr(self.eye, "H", None) is not None:
                        ok, notes, _, _ = ask(*self.eye.H)
                        print("\n".join("     · " + n for n in notes))
                    else:
                        self.observe("box", f"{name} 넣기 전 (공간 탐색)", ask, f"put_{shot}_{pid}")
                        ok = self.eye.answer[0]
                    if ok:
                        break
                shot += 1
                if not ok and not redo.get(pid):                    # 계획한 자리와 다름 → 깊이로 찾은 자리에 다시 계획
                    redo[pid] = True
                    step = self._by_depth(pid)
                    print(f"  ↻ {name}: 깊이로 찾은 빈자리에 다시 계획 " + ("성공" if step else "실패"))
                    if step:
                        pid, s, g, put, g2, pl, item, bag, after = step
                        ok = True
                if not ok:
                    print(f"  ⏭ {name}: 깊이로 보니 넣을 자리가 아님")
                    late.append(pid)
                    if queue:
                        more, sk, _ = self.best_plan([st[0] for st in queue])
                        queue, late = list(more), late + [p for p, _ in sk]
                    continue
            print(f"    [plan] {name}: 좌우 {g['yaw']}° · 아래로 {g['pitch']}° ({g['mv']}) 로 집기 ({g['rise']:.0f}mm 들고 {g['pull']:.0f}mm 빼기), 여유 {g['gap']:.0f}mm → "
                  + ("탁자에 놓고 위에서 다시 잡아 " if put else "") + f"봉투 ({pl['c'][0]:.0f}, {pl['c'][1]:.0f}) 받침 {pl['base']:.0f}mm 에 "
                  + f"{self._how(pl)}, 손 기울기 {pl['tilt']:.0f}° (들어갈 때 {pl.get('lean', 0):.0f}° 더 기울임)")
            ss, i = self.shelf.slots[pid], self.shelf.first[pid]    # 고른 것을 맨 앞으로 (take 가 앞에서 뺌)
            k = next(j for j, v in enumerate(ss) if j >= i and (v["x"], v["y"]) == (s["x"], s["y"]))
            ss[i], ss[k] = ss[k], ss[i]
            self.shelf.take(pid)
            self.doing = dict(pid=pid, s=s, g=g, put=put, g2=g2, grip=None)
            rest = g["obs"] + [x["box"] for x in bag + self.side_items]
            arm = self.arm
            try:
                self._take(g, s, np.eye(3), [s["x"], s["y"], s["z"] + s["height"] / 2], rest)
                self.doing["grip"] = "g"
                arm.movel(self.pose(g["M_lift"]))
                if g["pull"] > 0:
                    arm.movel(self.pose(g["M_exit"]))
                self.stage = "탁자에 놓기" if put else "상자로 옮기기"
                if put:                                             # 탁자에 놓고 → 손을 빼고 → 위에서 다시 잡음 (팔 · 카메라는 탁자와 30mm)
                    with self._near_table():
                        self.go(put["q_above"], g["w"], g["held"], rest)
                        arm.movel(self.pose(put["M_place"]))
                        self._open(g["width"])
                        self.stage_item = dict(s, x=put["c"][0], y=put["c"][1], z=0.0, R=put["R_item"])
                        self.doing["grip"] = None
                        arm.movel(self.pose(put["M_back"]))
                        self._take(g2, s, put["R_item"], put["c"] - [0, 0, 4.0], rest, [MP.obstacle(g2["item"])])
                        self.stage_item = None
                        self.doing["grip"] = "g2"
                        arm.movel(self.pose(g2["M_exit"]))
                self.stage = "상자로 옮기기"
                self.go(pl["q_above"], g2["w"], g2["held"], rest)
                self.stage = "상자에 넣기"
                arm.movel(self.pose(pl["M_place"]))
                self._open(pl["rel"])
                self.doing = None                                           # (상자에 놓았음 — 이제 멈춰도 되돌릴 것 없음)
                settled = pl.get("extra") and pl["extra"][0] == "settle"
                self.bag_items = after if settled else bag + [item.get("release", item)]    # (셋째 캔은 놓는 순간 벌어지며 내려앉음, 홈에 놓은 것은 손이 빠진 뒤 굴러 들어감)
                arm.movel(self.pose(pl["M_above"]))
                if pl.get("push"):                                          # 닫은 손가락으로 캔을 벽까지 굴림
                    p = pl["push"]
                    arm.gripper.open_to(0.0)
                    self.go(p["q_above"], 0.0, None, g["obs"] + [x["box"] for x in self.bag_items + self.side_items])
                    arm.movel(self.pose(p["M_start"]))
                    self.bag_items, self.pushing = bag, (item, p)
                    arm.movel(self.pose(p["M_end"]))
                    self.bag_items, self.pushing = after, None
                    arm.movel(self.pose(p["M_up"]))
                self.bag_items = after
                self._sync_placed()
            except Interrupted:                                     # 음성 '멈춰' (robot_server 가 되돌리기 · 홈 이동을 이어서 함)
                if self.doing is None:                              # 상자에 놓고 물러나던 중 → 넣은 것으로 기록
                    self.bag_items, self.pushing = after, None
                    self._sync_placed()
                    done[pid] = done.get(pid, 0) + 1
                    try:
                        progress(pid, sum(done.values()))
                    except Interrupted:
                        pass
                raise
            except (MP.NoPlan, MotionError) as e:
                self.stage_item = None
                if arm.held is not None:                            # 쥔 채 실패 → 떨어뜨리지 않고 그 자리에 멈춤 (직원이 받음)
                    raise PlaceFailed(pid, name, e, at_ready=False)
                raise MotionError(f"{name}: {e}")
            done[pid] = done.get(pid, 0) + 1
            progress(pid, sum(done.values()))
        if tried or late:                                           # 깊이로 다시 넣어 본 뒤 남은 것을 지금 상태에서 옆에 둠
            aside = late + [v[0] for v in side]
            fixed, side = self._plan_side([], [(p, "봉투") for p in aside])
            skipped = [v for v in skipped if v[0] not in tried and v[0] not in late] + fixed
        if done and not tried:
            self.observe("box", "다 담은 뒤")
        for pid, s, g, put, item in side:                           # 상자에 안 들어가는 것은 장바구니 왼쪽에
            name, arm = self.info.get(pid, {}).get("name", pid), self.arm
            self.text = f"{pid}: left of box"
            progress(pid, done.get(pid, 0), current=True)
            print(f"    [plan] {name}: 상자에 자리가 없어 장바구니 왼쪽 ({item['c'][0]:.0f}, {item['c'][1]:.0f}) 에 둠")
            ss, i = self.shelf.slots[pid], self.shelf.first[pid]
            k = next(j for j, v in enumerate(ss) if j >= i and (v["x"], v["y"]) == (s["x"], s["y"]))
            ss[i], ss[k] = ss[k], ss[i]
            self.shelf.take(pid)
            self.doing = dict(pid=pid, s=s, g=g, put=None, g2=None, grip=None)
            rest = g["obs"] + [x["box"] for x in self.bag_items + self.side_items]
            try:
                self._take(g, s, np.eye(3), [s["x"], s["y"], s["z"] + s["height"] / 2], rest)
                self.doing["grip"] = "g"
                arm.movel(self.pose(g["M_lift"]))
                if g["pull"] > 0:
                    arm.movel(self.pose(g["M_exit"]))
                self.stage = "장바구니 왼쪽에 두기"
                self.go(put["q_above"], g["w"], g["held"], rest)
                arm.movel(self.pose(put["M_place"]))
                self._open(g["width"])
                self.doing = None
                self.side_items = self.side_items + [item]
                arm.movel(self.pose(put["M_back"]))
            except (MP.NoPlan, MotionError) as e:
                if arm.held is not None:
                    raise PlaceFailed(pid, name, e, at_ready=False)
                raise MotionError(f"{name}: {e}")
        self.stage = "대기 자세로"
        self.go(config.JREADY, self.arm.gripper.width, None, [x["box"] for x in self.bag_items + self.side_items]
                + [MP.obstacle(s) for p in self.shelf.slots for s in self._left(p)])
        self.text = ""
        return done, skipped

    def best_plan(self, seq):
        """여러 배치 · 담는 순서로 짜 보고 가장 많이 담는 계획 → (단계 목록, 못 담는 것, 장바구니 왼쪽에 둘 것)"""
        key = ("best", tuple(seq), tuple(sorted((p, s["x"], s["y"]) for p in self.shelf.slots for s in self._left(p))),
               tuple((x["pid"], *np.round(x["c"], 1)) for x in self.bag_items + self.side_items))
        if key in self.cache:
            return self.cache[key]
        best, t0 = None, time.time()
        cans = sum(p in sim_world.ROUND and bool((self.info.get(p, {}).get("packing") or {}).get("rolls_when_lying")) for p in seq)
        variants = [v for v in self.VARIANTS if v[0][0] != "row" or (cans >= 1 and len(seq) >= 2)]
        must = sum(p in CANS for p in seq) >= 3                               # 콜라 3개는 한 줄 배치로만 들어감 → 콜라를 먼저 다 담는 배치 안에서만 고름
        if must:
            variants = self.ROWS
        elif cans:
            variants = variants[:1] + [(("row", 9, 0), False)] * (variants[0][0][0] == "row") + variants[1:]
        rest = [p for p in seq if p not in CANS]                      # 콜라 다음 상품들의 담는 순서도 바꿔 봄 (무거운 것 먼저가 기본)
        if len(rest) <= 3:
            perm = list(dict.fromkeys(itertools.permutations(rest)))
        else:                                                       # 많으면 몇 가지만 (가벼운 것 먼저 · 무작위 — 같은 주문이면 늘 같음)
            rng = random.Random(str(seq))
            vol = lambda p: -float(np.prod(MP.dims(self.shelf.slots[p][0]))) if self.shelf.slots.get(p) else 0.0
            perm = list(dict.fromkeys([tuple(sorted(rest, key=vol)), tuple(rest[::-1])] + [tuple(rng.sample(rest, len(rest))) for _ in range(8)]))
        orders = [list(seq)] + [q for q in ([p for p in seq if p in CANS] + list(q) for q in perm) if q != list(seq)][:5]
        if must:
            pairs = [(v, q) for v in variants for q in orders]
        else:
            pairs = [(v, q) for q in orders[:2] for v in variants] + [(v, q) for v in variants[:4] for q in orders[2:]]
        trials = [(loose, v, q) for loose in (False, True) for v, q in pairs]
        was = False
        for loose, (corner, stand), q in trials:
            if loose and not any("봉투" in w for _, w in best[1]):
                break
            if loose and not was:
                was, t0 = True, time.time()                         # 쌓기 제한을 푼 시도는 시간을 따로 잼
            if time.time() - t0 > self.PLAN_BUDGET:
                continue
            self.loose = self.planner.loose = loose
            try:
                r = self._plan_order(q, corner, stand)
            finally:
                self.loose = self.planner.loose = False
            # 많이 담는 것 → 같으면 덜 움직이는 것 (탁자에 놓았다 다시 잡기는 약 25초)
            sec = sum(st[5].get("time", 0.0) for st in r[0])
            n_must = sum(st[0] in CANS for st in r[0]) if must else 0
            if best is None or (n_must, len(r[0]), -sec) > (best[3], len(best[0]), -best[2]):
                best = (*r, sec, n_must)
            full = not any("봉투" in w for _, w in best[1])
            if full and (not any(st[3] for st in best[0]) or time.time() - t0 > 45.0):
                break
        self.cache[key] = (best[0], *self._plan_side(*best[:2]))
        self.save_cache()
        return self.cache[key]

    def _plan_side(self, steps, skipped):
        """자리가 없어 못 담는 것 → (못 담는 것 (이유 고침), 장바구니 왼쪽에 둘 것 [(pid, 매대 자리, 집는 방법, 놓기, 상품)])"""
        left = {p: self._left(p) for p in self.shelf.slots}
        for st in steps:
            left[st[0]] = [o for o in left[st[0]] if (o["x"], o["y"]) != (st[1]["x"], st[1]["y"])]
        bag = steps[-1][8] if steps else list(self.bag_items)
        why, side = [], []
        for pid, w in skipped:
            s, g = self.choose(pid, left) if "봉투" in w and left.get(pid) else (None, w)
            got, t_got = None, 1e9
            for a in ((g.get("alts") or [g])[:3] if s is not None else []):
                obs = a["obs"] + [x["box"] for x in bag + self.side_items + [v[4] for v in side]]
                try:
                    put = self.planner.set_aside(a, s, obs, [(x["c"][0], x["c"][1], x["r"]) for x in self.side_items + [v[4] for v in side]])
                except MP.NoPlan as e:
                    w = str(e)
                    continue
                t = a["before"] + self.planner.travel(a["q_exit"], put["q_above"])
                if t >= t_got:
                    continue
                d, c, t_got = MP.dims(s), put["c"] - [0, 0, 4.0], t
                yaw = math.atan2(put["R_item"][1, 0], put["R_item"][0, 0])
                box = MP.Cyl("왼쪽:" + pid, c, d[0] / 2, d[2] / 2) if pid in sim_world.ROUND else COL.Box("왼쪽:" + pid, c, d / 2, yaw)
                got = (pid, s, a, put, {"pid": pid, "c": c, "R": put["R_item"], "d": d, "r": put["r"], "box": box})
            if got is None:
                why.append((pid, w))
                continue
            side.append(got)
            left[pid] = [o for o in left[pid] if o is not s]
            why.append((pid, "상자에 자리가 없어 장바구니 왼쪽에 둠"))
        return why, side

    def _after(self, bag, item, pl):
        """놓은 (굴린 · 내려앉은) 뒤 상자 안 물건 목록"""
        ex = pl.get("extra")
        bag = list(bag) + [item]
        if ex and ex[0] == "push":
            bag[-1] = self._moved(item, ex[2], None)
        elif ex and ex[0] == "arch":                                # 먼저 있던 것이 옆으로 밀려남
            bag[ex[6]] = self._moved(bag[ex[6]], ex[4], ex[5])
        elif ex and ex[0] == "settle":
            bag = [dict(self._moved(x, u, z), stack=True) for x, u, z in self.planner.settle(bag, config.BASKET_SIZE[0])]
        return bag

    @staticmethod
    def _moved(x, u, zc, v=None):
        """상자 안 물건을 u (v) 자리로 (zc: 바닥에서 중심 높이, None 이면 그대로)"""
        B = MP.Rotation.from_euler("z", math.radians(config.BASKET_YAW)).as_matrix()
        c = np.array(x["c"], float)
        v = x["uv"][1] if v is None else v
        c[:2] = np.array(config.BASKET_CENTER[:2]) + B[:2, :2] @ [u, v]
        if zc is not None:
            c[2] = config.BASKET_CENTER[2] + zc
        return dict(x, c=c, uv=np.array([u, v]), top=c[2] - config.BASKET_CENTER[2] + x["h"][2],
                    box=MP.Cyl("봉투:" + x["pid"], c, x["d"][0] / 2, x["d"][2] / 2, x["R"]))

    def _open(self, width):
        self.arm.gripper.open_to(width)
        self.arm.held = None

    def _sync_placed(self):
        """상자 안 기록(bag_items) → 실제 코드의 넣은 목록 (pp.placed)"""
        self.pp.placed = [Placed(x["pid"], x["c"][0], x["c"][1], 2 * x["h"][0], 2 * x["h"][1], x["top"] - 2 * x["h"][2], x["top"],
                                 x["weight"], x["fragile"], stackable=x["stack"]) for x in self.bag_items]

    # ---------------------------------------------------------------- 음성 '멈춰' 뒤 (robot_server 의 /robot_actions)
    def holding(self):
        """쥐고 있는 상품 id (없으면 None)"""
        return self.doing["pid"] if self.doing and self.doing["grip"] else None

    def busy_item(self):
        """옮기는 중인 상품 id — 쥐고 있거나, 탁자에 잠깐 놓았거나, 집으러 가는 중"""
        return self.doing["pid"] if self.doing else None

    def return_held(self):
        """멈춘 자리에서 쥔 상품(또는 탁자에 잠깐 놓은 상품)을 매대 원래 자리에 되돌림 → 되돌린 상품 id (없으면 None).
        위에서 다시 잡은 것은 탁자에 내려놓고 앞에서 다시 잡아 꺼낼 때의 반대로. 길을 못 찾으면 MP.NoPlan / MotionError (쥔 채)"""
        d, arm = self.doing, self.arm
        if d is None:
            return None
        s, g, put = d["s"], d["g"], d["put"]
        rest = g["obs"] + [x["box"] for x in self.bag_items + self.side_items]
        if d["grip"] is None and self.stage_item is None:               # 아직 안 쥠 (집으러 가는 중) → 매대 기록만 되돌림
            arm.target_item = None
            self.shelf.put_back(s)
            self.doing = None
            return None
        self.stage = "되돌리기"
        with self._near_table():                                        # (탁자 쪽 되돌리기도 팔 · 카메라는 탁자와 30mm)
            if d["grip"] == "g2":                                       # 위에서 다시 잡은 채 → 탁자 그 자리에 내려놓음
                g2 = d["g2"]
                self.go(g2["q_pre"], g2["w"], g2["held"], rest)
                arm.movel(self.pose(g2["M_grasp"]))
                self._open(g2["width"])
                self.stage_item = dict(s, x=put["c"][0], y=put["c"][1], z=0.0, R=put["R_item"])
                d["grip"] = None
                arm.movel(self.pose(SA.fk(g2["q_pre"])))
            if d["grip"] is None:                                       # 탁자 위 → 놓을 때 쥐었던 대로 앞에서 다시 잡음
                item_obs = [MP.obstacle(dict(s, x=put["c"][0], y=put["c"][1], z=0.0))]
                arm.gripper.open_to(g["width"])
                self.go(put["q_back"], g["width"], None, rest + item_obs)
                arm.target_item = dict(s, length=MP.dims(s)[0], width=MP.dims(s)[1], grip_width=g["w"], T_world=MP.mat(np.array(put["R_item"]), put["c"]))
                arm.movel(self.pose(put["M_place"]))
                arm.gripper.grip()
                self.stage_item = None
                d["grip"] = "g"
                arm.movel(self.pose(SA.fk(put["q_above"])))
        self.go(g["q_exit"], g["w"], g["held"], rest)                   # 매대에서 쥔 그대로 → 꺼낼 때의 반대로 밀어 넣고 놓음
        if g["pull"] > 0:
            arm.movel(self.pose(g["M_lift"]))
        arm.movel(self.pose(g["M_grasp"]))
        self._open(g["width"])
        self.shelf.put_back(s)
        self.doing = None
        arm.movel(self.pose(SA.fk(g["q_pre"])))
        return d["pid"]

    def home_safely(self):
        """대기 자세로 — 상자 · 매대 · 쥔 것과 안 부딪히는 길"""
        self.stage = "대기 자세로"
        held = self.doing["g2" if self.doing["grip"] == "g2" else "g"]["held"] if self.holding() else None
        self.go(config.JREADY, self.arm.gripper.width, held, [x["box"] for x in self.bag_items + self.side_items]
                + [MP.obstacle(s) for p in self.shelf.slots for s in self._left(p)])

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

    def _stages(self, a, s):
        """탁자에 놓고 다시 잡는 방법 6가지까지 (상자 안 내용과 상관없어 한 번만 계산)"""
        obs = a["obs"] + [x["box"] for x in self.side_items]
        key = ("stage", s["pid"], s["x"], s["y"], tuple(np.round(a["M_grasp"], 1).ravel()), tuple(np.round(a["q_exit"])),
               tuple(sorted(tuple(np.round(o.c).tolist()) for o in obs)))
        if key not in self.cache:
            with self._near_table():
                self.cache[key] = list(itertools.islice(self.planner.stage(a, s, obs), 6))
            self.save_cache()
        return self.cache[key]

    @contextlib.contextmanager
    def _near_table(self):
        """탁자에 놓았다 다시 잡는 동안: 팔 · 카메라가 탁자와도 선반처럼 SHELF_ARM(30mm) 떨어지게"""
        self.planner.table_arm = True
        try:
            yield
        finally:
            self.planner.table_arm = False

    def plan_bag(self, pid, s, g, bag, stand=False, row=False):
        """→ (탁자에 놓기 또는 None, 매대에서 집는 방법, 봉투에 넣을 때 쥔 방법, 놓기). 세우기가 우선, 눕혀도 되는 상품만 눕힘"""
        it, pk = self.pp.item(pid), self.info.get(pid, {}).get("packing") or {}
        modes = ["upright"] + (["lying"] if pk.get("can_lie") else [])
        lie_only, self.planner.weight = pid in self.planner.LIE_ONLY, it.weight
        if pid in self.planner.EDGE and self.planner.corner != (0, 0):      # (가운데 배치에서는 눕혀 — 위에 더 쌓게)
            modes = modes + ["edge"]
        if lie_only:
            modes, stand = ["lying"], False

        def rule(b, valley=False):                                  # 그 위에 올려도 되나. valley: 굴러 멈춘 골에서 기대는 것
            if b.get("tilt"):                                       # 비스듬히 기댄 것 위에는 안 됨
                return False
            # 바닥에 누워 굴러갈 수 있는 캔 위 · 골도 됨 — 단 두 군데로 받쳐야 하고 (support: 꼭대기 선 하나로는 안 됨)
            # 5cm 넘게 떨어뜨리지 않음 (motion_plan.ROLL_DROP). 그래도 구르면 다음 깊이 사진으로 다시 계획
            if self.loose:                                          # 상품 위에 상품 올려도 됨 (규칙대로 안 들어갈 때)
                return True
            return strict(b, valley)

        def strict(b, valley):                                      # basket.py 규칙 + 상품 속성 (무게 · 깨짐 · 위에 올려도 되는 상품)
            if b["stack"] and b.get("row"):                         # 한 줄로 눕힌 콜라 3개 위에는 무거운 것도 됨
                return True
            if not (b["stack"] or valley) or it.weight > b["weight"]:
                return False
            if b["fragile"]:
                return it.weight <= config.FRAGILE_TOP_MAX_G
            how = (self.info.get(b["pid"], {}).get("packing") or {}).get("stack_on_top", "no")
            return how == "yes" or (how == "light_only" and it.weight <= config.FRAGILE_TOP_MAX_G)
        alts = g.get("alts") or [g]
        why = MP.NoPlan(f"{pid}: 세울 방법이 없음")

        def cheapest(make):
            """집는 방법마다 make(집는 방법) 으로 넣어 보고 집기 + 옮기기가 가장 빠른 것 → (None, 집기, 집기, 놓기) 또는 None"""
            nonlocal why
            best = None
            for a in alts:
                try:
                    pl = make(a)
                except MP.NoPlan as e:
                    why = e
                    continue
                if pl is not None and (best is None or a["before"] + pl["carry"] < best[0]):
                    best = (a["before"] + pl["carry"], (None, a, a, dict(pl, time=a["before"] + pl["carry"])))
            return best and best[1]

        def lean():                                                 # 집은 상태 그대로 기울여 넣고 눕힘 (다시 잡지 않음)
            return cheapest(lambda a: self.planner.place_lean(a, s, bag, rule))

        def from_rim():                                             # 상자 바로 위에서 떨어뜨림 (손은 벽 위, 집은 그대로)
            return cheapest(lambda a: self.planner.place(a, s, modes, bag, rule, rim=True))

        # 1. 상자 안에 바로 놓기 (콜라 한 줄 → 그냥 놓기), 빼빼로는 기울여 넣기
        for kw in ([dict(row=True)] if row and "lying" in modes else []) + ([dict()] if not stand else []):
            got = cheapest(lambda a: self.planner.place(a, s, modes, bag, rule, **kw))
            if got:
                return got
        got = lean() if pid in self.planner.LEAN_LAY else None
        # 2. 뒤에 집는 상품(상자에 물건이 이미 있음)은 상자 바로 위에서 떨어뜨려도 됨 — '좁게' 배치는 탁자에서 다시 잡아 세우는 것을 먼저
        late = bool(bag) and pid not in CANS
        narrow = self.planner.corner == (9, 0) or (pid in self.planner.STACK_SAME and any(b["pid"] == pid for b in bag))   # (같은 상품 위에 살짝 얹으려면 다시 잡기 먼저)
        if not got and late and not narrow:
            got = from_rim()
        if got:
            return got
        if sum(bool(b.get("row")) for b in bag) >= 3 and bag[0]["top"] + s["height"] > config.CONTAINER_MAX and not lie_only:
            raise why                                               # 세우면 20cm 를 넘음 (콜라 줄 위 빼빼로 66 + 160mm)
        # 3. 탁자에 놓고 위에서 다시 잡아 세우기
        found = None
        for a in ([] if lie_only else alts[:2]):
            for put, g2 in self._stages(a, s):
                try:
                    pl = self.planner.place(g2, s, ["upright"], bag, rule, iters=10, budget=8.0)
                except MP.NoPlan as e:
                    why = e
                    continue
                sec = a["before"] + self.planner.travel(a["q_exit"], put["q_above"]) + self.planner.travel(put["q_back"], g2["q_pre"]) + pl["carry"]
                if found is None or sec < found[0]:
                    found = (sec, put, a, g2, dict(pl, time=sec + 25.0))
            if found is not None:
                return found[1:]
        # 4. 그래도 안 되면: 봉지는 기울여 눕히기 · (세우기 우선일 때) 눕히기 · 상자 위에서 떨어뜨리기 (집은 그대로 → 다시 잡아서)
        got = lean() if pid in self.planner.LEAN_LAST else None
        if got:
            return got
        if stand:
            pl = self.planner.place(g, s, modes, bag, rule)
            return None, g, g, dict(pl, time=g["before"] + pl["carry"])
        if late:
            got = from_rim() if narrow else None
            if got:
                return got
            for a in ([] if lie_only else alts[:1]):
                for put, g2 in self._stages(a, s)[:3]:
                    try:
                        pl = self.planner.place(g2, s, ["upright"], bag, rule, iters=10, budget=8.0, rim=True)
                    except MP.NoPlan as e:
                        why = e
                        continue
                    return put, a, g2, dict(pl, time=a["before"] + pl["carry"] + 30.0)
        raise why

    def markers(self):
        """매대 · 봉투 표시 + 충돌 검사에 쓰는 선반 판 · 기둥 · 탁자 (벽은 화면을 가려 뺌)"""
        out = [m for m in super().markers() if m["ns"] != "bag_items"]
        shown = [(b["pid"], b["d"], b["R"], b["c"], (0.18, 0.62, 0.56, 0.9)) for b in self.bag_items]
        shown += [(b["pid"], b["d"], b["R"], b["c"], (0.60, 0.42, 0.85, 0.95)) for b in self.side_items]      # 장바구니 왼쪽에 둔 것 (보라)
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
