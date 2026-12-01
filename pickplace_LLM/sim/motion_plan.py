"""걸리지 않는 집기 · 이동 · 놓기 계획 (사진 배치 시뮬레이션용).

  집기 : 좌우(yaw) · 아래로(pitch) 기울인 대각선 자세 × 쥐는 높이 × 들어가는 방향을 모두 만들어
         ① 손 · 쥔 상품이 선반 · 이웃에 안 닿고 ② 팔 전체도 안 닿으며 ③ 여유가 가장 큰 것
         → 선반 밖에서 직선으로 들어가 쥐고, 살짝 들어, 선반을 완전히 빠져나올 때까지 직선으로 나온다
  이동 : 관절 공간 RRT-Connect (곧바로 가서 안 걸리면 그대로) → 줄이기
  놓기 : 상품이 바로 서게(또는 눕게) 하는 손 자세들 중 안 닿는 것, 봉투 위에서 수직으로
모두 movej / movel 로만 움직이므로 실제 두산 팔과 같은 종류의 명령이다.
"""
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

import config
import collision as COL
from robot import sim_arm as SA
from logic import sim_world as W
from scipy.spatial import cKDTree

TRANSIT = 15.0          # 이동 중 여유 mm
TIGHT = 5.0             # 선반 안 · 봉투 안 직선 동작의 최소 여유 mm
WANT = 15.0             # 이만큼 여유가 있으면 충분 (더 큰 여유보다 덜 기울인 쪽을 고름)
LIFT = 12.0
HAND_LINKS = lambda n: n.startswith("rg2") or n in ("camera", "link_6")


def finger_of(width):
    lo, hi = SA.FINGER_RANGE
    return lo + (1.0 - width / SA.GRIPPER_OPEN) * (hi - lo)


def tool_R(yaw_deg, pitch_deg):
    """yaw: -y(매대 정면)에서 좌우로, pitch: 수평에서 아래로 — 손가락은 수평으로 닫힘 (도구 x)"""
    a, p = math.radians(-90 + yaw_deg), math.radians(pitch_deg)
    z = np.array([math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)])
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    if config.GRIPPER_CLOSE_AXIS != "x":
        raise SystemExit("motion_plan 은 GRIPPER_CLOSE_AXIS = 'x' 만 지원")
    return np.column_stack([x, np.cross(z, x), z])


def mat(R, p):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, p
    return M


def dims(s):
    """쥔 상품의 (x, y, z) 크기 — dx · dy 는 매대에 놓인 방향 (없으면 폭)"""
    return np.array([s.get("dx", s["width"]), s.get("dy", s["width"]), s["height"]], float)


def item_points(s, shave=3.0, step=12.0):
    d = dims(s) / 2
    if s["pid"] in W.ROUND:
        t = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        ring = np.c_[np.cos(t), np.sin(t)] * d[0]
        zs = np.linspace(-d[2] + shave, d[2], max(int(2 * d[2] / step), 2) + 1)
        pts = [np.c_[ring * k, np.full(len(t), z)] for z in zs for k in ((1.0, .5) if z in (zs[0], zs[-1]) else (1.0,))]
        return np.concatenate(pts)
    return COL.box_points((-d[0], -d[1], -d[2] + shave), (d[0], d[1], d[2]), step)


class Cyl:
    """둥근 상품 장애물 (R: 놓인 방향 — 눕힌 캔도 원통 그대로)"""

    def __init__(self, name, c, r, hz, R=None):
        self.name, self.c, self.r, self.hz, self.R = name, np.array(c, float), r, hz, None if R is None else np.array(R, float)

    def dist(self, P):
        Q = P - self.c
        if self.R is not None:
            Q = Q @ self.R
        d = np.c_[np.hypot(Q[:, 0], Q[:, 1]) - self.r, np.abs(Q[:, 2]) - self.hz]
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)


def obstacle(s):
    d, c = dims(s), [s["x"], s["y"], s["z"] + s["height"] / 2]
    return Cyl("상품:" + s["pid"], c, d[0] / 2, d[2] / 2) if s["pid"] in W.ROUND else COL.Box("상품:" + s["pid"], c, d / 2)


_A = np.array(SA._FIXED)
_W = np.array([1, 1, 1, 200, 200, 200.0])
_LO, _HI = np.array(SA.LIMITS, float).T


def _chain(q):
    """관절 (deg) → (TCP 4x4, 관절 축들, 관절 원점들)"""
    M, Z, O = np.eye(4), np.empty((6, 3)), np.empty((6, 3))
    r = np.radians(q)
    cs, sn = np.cos(r), np.sin(r)
    for k in range(6):
        M = M @ _A[k]
        Z[k], O[k] = M[:3, 2], M[:3, 3]
        x, y = M[:, 0].copy(), M[:, 1].copy()
        M[:, 0], M[:, 1] = cs[k] * x + sn[k] * y, -sn[k] * x + cs[k] * y
    M = M.copy()
    M[:3, 3] += M[:3, 2] * config.GRIPPER_LENGTH
    return M, Z, O


def _rotvec(R):
    """회전 행렬 → 회전 벡터 (빠르게)"""
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s, c = math.sqrt(float(v @ v)) / 2, (R[0, 0] + R[1, 1] + R[2, 2] - 1) / 2
    if s < 1e-7:
        return v / 2 if c > 0 else Rotation.from_matrix(R).as_rotvec()
    return v / (2 * s) * math.atan2(s, c)


def fast_ik(target, seed, iters=60, tol_mm=0.3, tol_rad=0.002):
    """sim_arm.ik 와 같은 감쇠 최소제곱 — 미분을 식으로 계산해서 빠름"""
    q = np.array(seed, float)
    M, Z, O = _chain(q)
    e = np.concatenate([target[:3, 3] - M[:3, 3], _rotvec(target[:3, :3] @ M[:3, :3].T)])
    for _ in range(iters):
        if e[0] ** 2 + e[1] ** 2 + e[2] ** 2 < tol_mm ** 2 and e[3] ** 2 + e[4] ** 2 + e[5] ** 2 < tol_rad ** 2:
            return q
        d = M[:3, 3] - O
        J = np.empty((6, 6))
        J[0], J[1], J[2] = Z[:, 1] * d[:, 2] - Z[:, 2] * d[:, 1], Z[:, 2] * d[:, 0] - Z[:, 0] * d[:, 2], Z[:, 0] * d[:, 1] - Z[:, 1] * d[:, 0]
        J[3:] = Z.T
        Jw, ew = J * _W[:, None], e * _W
        cost = math.sqrt(float(ew @ ew))
        lam = 0.5 + 0.01 * cost
        step = Jw.T @ np.linalg.solve(Jw @ Jw.T + lam ** 2 * np.eye(6), ew)
        step = np.clip(np.degrees(step), -15, 15)
        for _ in range(6):
            nq = np.minimum(np.maximum(q + step, _LO), _HI)
            N = _chain(nq)
            ne = np.concatenate([target[:3, 3] - N[0][:3, 3], _rotvec(target[:3, :3] @ N[0][:3, :3].T)])
            w = ne * _W
            if math.sqrt(float(w @ w)) < cost:
                break
            step = step / 2
        else:
            return None
        q, e, (M, Z, O) = nq, ne, N
    return None


_ST = [(np.array([s, r * s, r * s, k * s, k * s, s]), lift) for s in (0.2, 0.32, 0.45, 0.6, 0.75) for k in (0.0, 0.25, 0.5)
       for r in (1.0, 0.0, 1.0 / s) for lift in (0.0, -10.0, -20.0)]
_STAGGER = np.array([f for f, _ in _ST])
_STAGGER_LIFT = np.array([[0, l, 0, 0, 0, 0] for _, l in _ST])


class NoPlan(Exception):
    pass


class Planner:
    def __init__(self, data):
        self.ck = COL.Checker(data)
        self._hand = {}
        self.static = self.ck.static
        full = self.ck.robot.cloud                       # 계획은 성긴 점으로 (검사는 촘촘하게 — check_motion.py)
        self.cloud = {n: self._thin(P, 14.0) for n, P in full.items()}
        self._fing = {}
        self.ball = {}
        for n, P in self.cloud.items():
            c = (P.min(0) + P.max(0)) / 2
            self.ball[n] = (c, float(np.linalg.norm(P - c, axis=1).max()))
        self.trees = {n: cKDTree(self.cloud[n]) for n in COL.BODY}
        planks = [np.array(p["corners"], float) for p in data["planks"]]
        C = np.concatenate(planks)
        yaw = [b for b in self.static if b.name.startswith("선반판")][0].yaw
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        L = C @ R
        lo, hi = L.min(0), L.max(0)
        m = R @ ((lo + hi) / 2)
        self.volume = COL.Box("선반 공간", [m[0], m[1], 0], [(hi[0] - lo[0]) / 2 + 30, (hi[1] - lo[1]) / 2, 2000], yaw)
        self.rng = np.random.default_rng(1)
        self.q_home = np.array(config.JREADY, float)

    @staticmethod
    def _thin(P, v):
        _, k = np.unique(np.floor(P / v).astype(int), axis=0, return_index=True)
        return P[k]

    # ---------------------------------------------------------------- 거리
    def _min(self, P, obs):
        return min((float(o.dist(P).min()) for o in obs), default=1e9)

    def hand_cloud(self, width):
        """손(그리퍼 · 카메라 · link_6) 점 — TCP 좌표"""
        F = self.ck.robot.frames([0] * 6, finger_of(width))
        T = np.linalg.inv(SA.fk([0] * 6))
        out = []
        key = round(float(width), 1)
        if key in self._hand:
            return self._hand[key]
        for n, P in self.ck.robot.cloud.items():                      # 손은 검사기와 같은 촘촘한 점
            if HAND_LINKS(n):
                M = T @ F[n]
                out.append(P @ M[:3, :3].T + M[:3, 3])
        self._hand[key] = np.concatenate(out)
        return self._hand[key]

    def palm_cloud(self, width, knuckles=False):
        F = self.ck.robot.frames([0] * 6, finger_of(width))
        T = np.linalg.inv(SA.fk([0] * 6))
        out = []
        for n in self.ck.robot.cloud:
            if n not in ("rg2_base_link", "camera") and not (knuckles and "knuckle" in n):
                continue
            M = T @ F[n]
            out.append(self.ck.robot.cloud[n] @ M[:3, :3].T + M[:3, 3])
        return np.concatenate(out)

    def free(self, q, width, held=None, obs=(), margin=TRANSIT, only_static=False):
        """관절 q 에서 팔 전체의 최소 거리 - margin ≥ 0 ?  held: (점, T_tcp_item)"""
        return self.gap(q, width, held, obs) >= margin

    CAP = 40.0              # 이보다 먼 거리는 정확히 재지 않음 (빠르게)

    def gap(self, q, width, held=None, obs=()):
        """팔 · 손 · 쥔 상품 ↔ 장애물(쥔 상품도 닿으면 안 됨) · 로봇 몸통의 최소 거리 (CAP 까지만)"""
        F = self.fast_frames(q, finger_of(width))
        parts = [(P, F[n], self.ball[n], n) for n, P in self.cloud.items() if n not in COL.SKIP_STATIC]
        if held is not None:
            c = (held[0].min(0) + held[0].max(0)) / 2
            parts.append((held[0], SA.fk(q) @ held[1], (c, float(np.linalg.norm(held[0] - c, axis=1).max())), "held"))
        ctr = np.array([M[:3, :3] @ bl[0] + M[:3, 3] for _, M, bl, _ in parts])
        rad = np.array([bl[1] for _, _, bl, _ in parts])
        todo = []
        for o in list(self.static) + list(obs):
            lb = o.dist(ctr) - rad                                   # 감싸는 공까지의 거리 — 이보다 가까울 수 없음
            todo += [(lb[k], k, o) for k in np.where(lb < self.CAP)[0]]
        todo.sort(key=lambda v: v[0])
        g, world = self.CAP, {}
        for lb, k, o in todo:
            if lb >= g:
                break
            if k not in world:
                P, M = parts[k][0], parts[k][1]
                world[k] = P @ M[:3, :3].T + M[:3, 3]
            g = min(g, float(o.dist(world[k]).min()))
        hand = [k for k, p in enumerate(parts) if p[3].startswith(COL.HAND) or p[3] == "held"]       # 로봇 몸통과
        for n in COL.BODY:
            c = F[n][:3, :3] @ self.ball[n][0] + F[n][:3, 3]
            near = [k for k in hand if np.linalg.norm(ctr[k] - c) - rad[k] - self.ball[n][1] < g + 8.0]
            if not near:
                continue
            tree = self.trees[n]
            Mi = np.linalg.inv(F[n])
            for k in near:
                P, M = parts[k][0], Mi @ parts[k][1]
                g = min(g, float(tree.query(P[::2] @ M[:3, :3].T + M[:3, 3], distance_upper_bound=g + 9.0)[0].min()) - 8.0)
        return g

    def fast_frames(self, q, finger):
        """Robot.frames 와 같음 (관절 회전을 바로 계산해서 빠르게)"""
        key = round(float(finger), 4)
        if key not in self._fing:                                     # 그리퍼 관절은 벌린 폭이 같으면 늘 같음 (rg2_base_link 기준)
            F0 = self.ck.robot.frames([0] * 6, finger)
            Bi = np.linalg.inv(F0["link_6"])
            self._fing[key] = {n: Bi @ M for n, M in F0.items() if n in self.cloud and (n.startswith("rg2") or n == "camera")}
        M, F = np.eye(4), {"base_link": np.eye(4)}
        for k, (A, v) in enumerate(zip(SA._FIXED, q)):
            c, s = math.cos(math.radians(v)), math.sin(math.radians(v))
            R = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
            M = M @ A @ R
            F[f"link_{k + 1}"] = M
        for n, L in self._fing[key].items():
            F[n] = M @ L
        return F

    # ---------------------------------------------------------------- 역기구학 · 직선
    def iks(self, M, near=None, limit=6, down=False):
        """down: 손이 아래를 향하는 자세 (봉투 · 탁자) — 시작값을 그 모양으로만 (빠름)"""
        az = math.degrees(math.atan2(M[1, 3], M[0, 3]))
        seeds = ([list(near)] if near is not None else [])
        seeds += [[az + a, j2, j3, j4, j5, j6] for a in (0, 25, -25) for j2, j3 in ((0, 90), (-30, 120), (30, 60), (-20, 140))
                  for j4, j5, j6 in ((0, 30, 0), (0, 70, 90), (0, -60, 90), (90, 60, 0), (-90, 60, 0), (180, 60, 0))]
        ref = np.array(self.q_home if near is None else near, float)
        if down:
            yaw = math.degrees(math.atan2(M[1, 0], M[0, 0]))
            seeds = [[az, j2, j3, 0, 180 - j2 - j3, az - yaw + 180 + k] for j2, j3 in ((5, 80), (-20, 110), (25, 60)) for k in (0, 180)]
            seeds += [list(near)] if near is not None else []
        out = []
        for s in seeds:
            q = fast_ik(M, s, iters=40 if down else 60)
            if q is None:
                continue
            q = self._norm(q)
            if abs(q[2]) < 12 or abs(q[4]) < 6 or not (0 < q[2] < 150) or abs(q[1]) > 100:    # 특이점 · 팔꿈치 아래
                continue
            if all(np.abs(self._norm(q - o)).max() > 2 for o in out):
                out.append(q)
                if len(out) >= limit:
                    break
        # 팔 모양마다, 같은 자세를 만드는 손목 해(뒤집기 · 한 바퀴) 중 지금 관절에서 가장 덜 움직이는 것
        full = [min(self.same_pose(q), key=lambda v: self.travel(ref, v)) for q in out]
        return sorted(full, key=lambda v: self.travel(ref, v))[:limit]

    @staticmethod
    def _norm(q):
        q = np.array(q, float)
        q[[0, 3, 5]] = (q[[0, 3, 5]] + 180.0) % 360.0 - 180.0
        return q

    @staticmethod
    def same_pose(q):
        """손 자세가 똑같은 관절들: 손목 뒤집기 (J4+180, -J5, J6+180) 와 J4 · J6 한 바퀴"""
        out = []
        for b in (np.array(q, float), np.array(q, float) * [1, 1, 1, 1, -1, 1] + [0, 0, 0, 180, 0, 180]):
            for k4 in (-360, 0, 360):
                for k6 in (-360, 0, 360):
                    v = b + [0, 0, 0, k4, 0, k6]
                    if abs(v[3]) <= 190 and abs(v[5] - config.JREADY[5]) <= 190:      # 대기 자세에서 한 바퀴 넘게 감기지 않게
                        out.append(v)
        return out

    @staticmethod
    def same_pair(qa, qb):
        """이어진 두 자세(직선으로 이어 움직이는 시작 · 끝)의 손목 해를 같은 쪽으로 바꾼 짝들 [(qa', qb')]"""
        out = []
        for f in (0, 1):
            a, b = (np.array(q, float) * ([1, 1, 1, 1, -1, 1] if f else 1) + ([0, 0, 0, 180, 0, 180] if f else 0) for q in (qa, qb))
            for k4 in (-360, 0, 360):
                for k6 in (-360, 0, 360):
                    d = np.array([0, 0, 0, k4, 0, k6])
                    if all(abs(v[3] + k4) <= 190 and abs(v[5] + k6 - config.JREADY[5]) <= 190 for v in (a, b)):
                        out.append((a + d, b + d))
        return out

    @staticmethod
    def travel(a, b):
        """관절 이동이 걸리는 시간(초) + 다른 관절들도 덜 움직이게 조금"""
        d = np.abs(np.array(b, float) - np.array(a, float))
        return float(d.max()) / config.VELOCITY + 0.004 * float(d.sum())

    def line(self, q, M1, step=12.0):
        """q 의 자세에서 M1 까지 직선 (방향은 고르게 돌림 — movel 과 같음) → 관절 목록 (안 되면 None)"""
        M0 = SA.fk(q)
        turn = Rotation.from_matrix(M0[:3, :3].T @ M1[:3, :3]).as_rotvec()
        n = max(int(np.linalg.norm(M1[:3, 3] - M0[:3, 3]) / step), int(np.degrees(np.linalg.norm(turn)) / (step / 4)), 1)
        out, q = [], np.array(q)
        for k in range(1, n + 1):
            M = M1.copy()
            if k < n:
                M[:3, :3] = M0[:3, :3] @ Rotation.from_rotvec(turn * k / n).as_matrix()
            M[:3, 3] = M0[:3, 3] + (M1[:3, 3] - M0[:3, 3]) * k / n
            nq = fast_ik(M, q, iters=25)
            if nq is None or np.abs(nq - q).max() > 15 or abs(nq[4]) < 4:
                return None
            q = np.array(nq)
            out.append(q)
        return out

    # ---------------------------------------------------------------- 집기
    def grasp(self, s, others, tries=14):
        """→ 계획 dict (pre · grasp · lift · exit 관절, 자세 …) 또는 NoPlan"""
        obs = [obstacle(o) for o in others]
        own = obstacle(s)
        d = dims(s)
        rnd = s["pid"] in W.ROUND
        pts = item_points(s)
        c = np.array([s["x"], s["y"], s["z"] + d[2] / 2])
        cand = []
        tiers = [[(y, p) for y in (0, 10, -10) for p in (0, 10, 20)], [(y, p) for y in (20, -20, 30, -30) for p in (0, 10, 20)] + [(0, 30), (0, 40)],
                 [(y, p) for y in (40, -40, 50, -50) for p in (0, 10, 20, 30)] + [(y, p) for y in (10, -10, 20, -20, 30, -30) for p in (30, 40)]]
        thin = {}
        for tier in tiers:                                                    # 덜 기울인 것부터 — 쓸 만한 게 충분하면 더 안 봄
            if sum(v[-1] >= 8.0 for v in cand) >= 8:
                break
            for yaw, pitch in tier:
                if not rnd and abs(yaw) > 20:                         # 상자는 비스듬히 쥐면 모서리만 닿음
                    continue
                R0 = tool_R(yaw, pitch)
                w = d[0] if rnd else abs(R0[0, 0]) * d[0] + abs(R0[1, 0]) * d[1]
                if w > 104:
                    continue
                width = min(w + 2 * config.TARGET_OPEN_MARGIN, SA.GRIPPER_OPEN)
                for v in (width, w):
                    if v not in thin:
                        thin[v] = self._thin(self.hand_cloud(v), 11.0)
                hand_o, hand_c, palm = thin[width], thin[w], self.palm_cloud(width)
                for fh, flip in ((f, k) for f in (0.5, 0.65, 0.8) for k in (0, 1)):      # flip: 손목 카메라가 아래로 (손을 180° 돌려 쥠)
                    R = R0 @ np.diag([-1.0, -1.0, 1.0]) if flip else R0
                    g = c + [0, 0, (fh - 0.5) * d[2]]
                    for mv in ("수평", "손방향"):
                        if mv == "손방향" and pitch == 0:
                            continue
                        dr = R[:, 2].copy()
                        if mv == "수평":
                            dr[2] = 0
                            dr /= np.linalg.norm(dr)
                        if self._min(palm @ R.T + g, [own]) < 2.0:
                            continue
                        worst, L = 1e9, 0.0
                        while True:                                    # 들어갈 때 (빈 손) · 나올 때 (쥔 채, 살짝 들고)
                            off = -dr * L
                            Ho = hand_o @ R.T + g + off
                            Hc = np.concatenate([hand_c @ R.T + g + off, pts + c + off]) + [0, 0, LIFT]
                            worst = min(worst, self._min(Ho, self.static + obs), self._min(Hc, self.static + obs))
                            if worst < TIGHT or L > 500:
                                break
                            if min(self.volume.dist(Ho).min(), self.volume.dist(Hc).min()) >= 25:
                                break
                            L += 20.0
                        if worst < TIGHT or L > 500:
                            continue
                        cost = -6 * min(worst, WANT) + abs(yaw) + 0.8 * pitch + 40 * (fh - 0.5) + L * 0.05 + 0.5 * flip
                        cand.append((cost, yaw, pitch, fh, mv, w, width, R, g, dr, L, worst))
        cand.sort(key=lambda t: t[0])
        why, found, t0 = "손이 들어갈 수 있는 대각선 자세가 없음", [], time.time()
        hovers = self.hovers()
        failed, tried = {}, 0
        for cost, yaw, pitch, fh, mv, w, width, R, g, dr, L, worst in cand:
            if tried >= tries + 12 or (found and (time.time() - t0 > 15.0 or tried >= tries)):
                break
            kind = (yaw, pitch, bool(R[2, 1] < 0))
            if failed.get(kind, 0) >= 2:                                      # 같은 방향이 두 번 안 되면 (팔이 탁자에 걸리는 등) 다음 방향으로
                continue
            tried += 1
            failed[kind] = failed.get(kind, 0) + 1
            why = "팔이 선반 · 탁자에 닿거나 안 닿는 자리"
            Mg = mat(R, g)
            Tti = np.linalg.inv(Mg) @ mat(np.eye(3), c)
            held = (pts, Tti)
            up = np.array([0, 0, LIFT])
            # 들어가기: 상품에서 떨어진 만큼만 (짧은 것부터 — 막히면 선반 밖까지)
            got = None
            for Lp in sorted({min(L, max(60.0, d[1] / 2 + 45.0)), min(L, 110.0), min(L, 160.0), L}):
                for qp in self.iks(mat(R, g - dr * Lp), limit=5):
                    if not self.free(qp, width, None, obs + [own], 8.0):
                        continue
                    go = self.line(qp, Mg)
                    if go is None or min(self.gap(q, width, None, obs) for q in go[::2] + go[-1:]) < TIGHT:
                        continue
                    f = self.line(qp, Mg, 4.0)
                    if f is None:
                        continue
                    got = (Lp, qp, go)
                    break
                if got and (Lp >= L or self.edge(self.q_home, qp, width, None, obs + [own], 8.0, 8.0)):
                    break
            if got is None:
                continue
            Lp, qp, go = got
            # 나오기: 덜 움직이는 것부터 — 위로 들어 바로 / 조금만 빼고 / 다 빼고. 상자까지 관절 이동이 안 막히는 것
            outs = [(0.0, h) for h in (45.0, 70.0, 100.0)] if s.get("shelf") == "upper" else []
            outs += [(b, LIFT) for b in (40.0, 80.0, 120.0, 160.0, 200.0, 260.0, 320.0) if b < L] + [(L, LIFT)]
            if s.get("shelf") == "upper":
                outs += [(40.0, 50.0), (80.0, 50.0)]
            outs.sort(key=lambda o: o[0] + o[1])
            best = None
            for back_l, h in outs:
                Ml = mat(R, g + [0, 0, h])
                Me = mat(R, g - dr * back_l + [0, 0, h])
                lift = self.line(go[-1], Ml, 4.0)
                out = lift and (self.line(lift[-1], Me, 4.0) if back_l else lift)
                if not out:
                    continue
                qs = lift[len(lift) // 3::4] + lift[-1:] + (out[::4] + out[-1:] if back_l else [])
                gp = min(self.gap(q, w, held, obs) for q in qs)
                if gp < TIGHT:
                    continue
                qe = out[-1]
                ge = self.gap(qe, w, held, obs)
                m = max(min(TRANSIT, ge - 0.5), 6.0)
                lin = (back_l + h) / config.VELOCITY
                # 집는 자세의 손목 해(뒤집기 · 한 바퀴)와 상자 위 자세를 함께 — 대기 → 집기 → 상자까지 가장 덜 도는 것
                combos = sorted(((0.6 * self.travel(self.q_home, vp) + self.travel(ve, qh), vp, ve, qh)
                                 for vp, ve in self.same_pair(qp, qe) for qh in hovers), key=lambda c: c[0])
                for c0, vp, ve, qh in combos[:4]:
                    if ge >= 6.5 and self.direct(ve, qh, w, held, obs):
                        c2 = lin + c0
                        if best is None or c2 < best[0]:
                            best = (c2, Ml, Me, ve, gp, back_l, h, vp)
                        break
                if best is not None and lin > best[0]:
                    break
            if best is None:                                                # 곧바로 가는 길이 없음 → 다 빼고 (경로는 나중에 돌아감)
                Ml, Me = mat(R, g + up), mat(R, g - dr * L + up)
                lift = self.line(go[-1], Ml, 4.0)
                out = lift and self.line(lift[-1], Me, 4.0)
                if not out:
                    continue
                gp = min(self.gap(q, w, held, obs) for q in lift[-1:] + out[::4] + out[-1:])
                if gp < TIGHT:
                    continue
                c0, vp, ve = min(((0.6 * self.travel(self.q_home, vp) + self.travel(ve, qh), vp, ve)
                                  for vp, ve in self.same_pair(qp, out[-1]) for qh in hovers), key=lambda c: c[0])
                best = (6.0 + c0 + L / config.VELOCITY, Ml, Me, ve, gp, L, LIFT, vp)
            qp = best[7]
            failed[kind] -= 1
            total = best[0] + Lp / config.VELOCITY + 0.03 * (abs(yaw) + pitch)
            found.append((total, dict(yaw=yaw, pitch=pitch, fh=fh, mv=mv, w=w, width=width, gap=min(best[4], worst), held=held, R=R, q_pre=qp, M_grasp=Mg,
                                      M_lift=best[1], M_exit=best[2], q_exit=best[3], obs=obs, pull=best[5], rise=best[6], enter=Lp,
                                      before=(Lp + best[5] + best[6]) / config.VELOCITY + 0.6 * self.travel(self.q_home, qp))))
            if len(found) >= 5:
                break
        if found:                                                            # 덜 움직이는 순서 — 어느 것을 쓸지는 넣는 방법까지 보고 정함 (plan_bag)
            found.sort(key=lambda f: f[0])
            return dict(found[0][1], alts=[f[1] for f in found])
        raise NoPlan(f"{s['pid']}: {why} (후보 {len(cand)})")

    def hovers(self):
        """상자 위에서 손을 아래로 한 자세들 (집은 뒤 어느 쪽으로 가는지 어림 — 덜 움직이는 집기 · 나오기를 고를 때)"""
        key = tuple(config.BASKET_CENTER[:3])
        if getattr(self, "_hov", (None,))[0] != key:
            out = []
            for yaw in range(0, 360, 90):
                R = np.column_stack([[math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0], [math.sin(math.radians(yaw)), -math.cos(math.radians(yaw)), 0], [0, 0, -1.0]])
                z = config.BASKET_CENTER[2] + getattr(config, "SIM_BAG_WALL", 200.0) + 75.0
                out += self.iks(mat(R, [config.BASKET_CENTER[0], config.BASKET_CENTER[1], z]), limit=2, down=True)
            self._hov = (key, out)
        return self._hov[1]

    corner = (-1, 0)                                              # 봉투 어느 구석부터 채울지 (x, y: -1 · 1, 0 = 가까운 쪽)
    REACH = 411.0 + 368.0 - 12.0                                  # 어깨 → 손목 최대 (팔꿈치를 다 펴기 전)

    @staticmethod
    def _lean(R, p, deg):
        """손을 로봇에서 바깥쪽으로 deg 만큼 더 기울인 방향 (손끝이 바깥, 손목이 로봇 쪽)"""
        az = math.atan2(p[1], p[0])
        return Rotation.from_rotvec(np.array([math.sin(az), -math.cos(az), 0]) * math.radians(deg)).as_matrix() @ R

    def _place_from(self, Ma, T, g, bag_obs, more):
        """벽 위 자세 Ma → 놓는 자세 T 로 안 닿고 내려가고, 놓은 뒤 올라올 수 있는 관절 해 → q 또는 None"""
        qs = self.iks(Ma, near=g["q_exit"], limit=3, down=True)
        if more:                                                            # 앞 후보 몇 개는 시작값을 더 많이
            qs += self.iks(Ma, near=g["q_exit"], limit=4)
        for qa in qs:
            if self.gap(qa, g["w"], g["held"], bag_obs) < TRANSIT - 3:
                continue
            dn = self.line(qa, T, 15.0)
            if dn is None:
                continue
            if min(self.gap(q, g["w"], g["held"], bag_obs) for q in dn[:-1:2]) < 2.0:
                continue
            if min(self.gap(q, g["width"], None, bag_obs) for q in dn[::2] + dn[-1:]) < 4.0:     # 놓고 벌린 채 올라올 때
                continue
            fine = self.line(qa, T, 4.0)                                    # 실제 이동(movel)과 같은 촘촘함으로 내려가기 · 올라오기
            if fine is None or self.line(fine[-1], Ma, 4.0) is None:
                continue
            if min(self.gap(q, g["width"], None, bag_obs) for q in fine[::4]) < 4.0:
                continue
            return qa
        return None

    def in_reach(self, M):
        """손목(J5)이 팔 길이 안에 있나 — 역기구학을 풀기 전에 거름"""
        w = M[:3, 3] - M[:3, 2] * (config.GRIPPER_LENGTH + 121.0)
        return np.linalg.norm(w - [0, 0, 134.5]) < self.REACH

    # ---------------------------------------------------------------- 놓기 (봉투 옆면에 안 닿게)
    HAND_WALL = 8.0         # 손 ↔ 옆면 최소 mm
    ITEM_WALL = 4.0         # 쥔 상품 ↔ 옆면 최소 mm (상품도 벽에 닿으면 안 됨)
    MAX_TILT = 35.0         # 손이 수직에서 기울어도 되는 각
    LEAN = (0.0, 10.0, 18.0, 26.0, 34.0)   # 벽 위에서 시작할 때 손을 바깥으로 기울이는 각 — 내려가면서 세움 (먼 상자에서 팔이 닿게)

    def _item_rots(self, s, lying):
        """봉투에 놓을 상품 방향 후보 (봉투 축에 맞춤)"""
        yb = math.radians(config.BASKET_YAW)
        rnd = s["pid"] in W.ROUND
        out = []
        if not lying:
            step = 15 if rnd else 90
            return [Rotation.from_euler("z", yb + math.radians(y)).as_matrix() for y in range(0, 360, step)]
        for a in range(0, 360, 90):
            ax = np.array([math.cos(yb + math.radians(a)), math.sin(yb + math.radians(a)), 0])
            for roll in range(0, 360, 15 if rnd else 90):
                x0 = Rotation.from_rotvec(ax * math.radians(roll)).apply([0, 0, 1.0])
                out.append(np.column_stack([x0, np.cross(ax, x0), ax]))
        return out

    def support(self, x, y, hx, hy, bag, rule):
        """(x, y) 에 반 크기 (hx, hy) 로 놓을 때 받침 높이 (봉투 바닥 기준 mm), 못 놓으면 None"""
        over = []
        for b in bag:
            ox = min(x + hx, b["uv"][0] + b["h"][0]) - max(x - hx, b["uv"][0] - b["h"][0])
            oy = min(y + hy, b["uv"][1] + b["h"][1]) - max(y - hy, b["uv"][1] - b["h"][1])
            if ox > 1 and oy > 1:
                over.append((b["top"], ox * oy, b))
        if not over:
            return 0.0
        top = max(t for t, _, _ in over)
        under = [(ar, b) for t, ar, b in over if t > top - config.SUPPORT_TOL]
        if sum(ar for ar, _ in under) < config.MIN_SUPPORT_RATIO * 4 * hx * hy:
            return None
        return top if all(rule(b) for _, b in under) else None

    def place(self, g, s, modes, bag, rule, iters=25, budget=20.0, row=False):
        """쥔 상품을 봉투에 놓는 방법 → dict 또는 NoPlan.
        g: 쥔 방법 (held · w · width), modes: 허용되는 놓는 모양, bag: 이미 넣은 것 [{c, h, top, box …}], rule(b): 그 위에 올려도 되나"""
        cx, cy, fz = config.BASKET_CENTER[:3]
        yb = math.radians(config.BASKET_YAW)
        hi = np.array(config.BASKET_SIZE, float) / 2                            # 봉투 좌표 (가운데 원점, u = 긴 쪽, v = 짧은 쪽 — 비스듬해도 됨)
        lo = -hi
        B = Rotation.from_euler("z", yb).as_matrix()
        wall = fz + getattr(config, "SIM_BAG_WALL", config.CONTAINER_MAX)
        Tti, pts = g["held"][1], g["held"][0]
        rel = min(g["w"] + 8.0, g["width"])                                       # 상자 안에서는 조금만 벌려 놓음
        g = dict(g, width=rel)
        hands = [self.hand_cloud(v) for v in (g["w"], rel)]
        bag_obs = [b["box"] for b in bag]
        d = dims(s)
        cand = []
        if row:                                                                 # 캔 한 줄 (15cm 변과 나란히 눕혀 3개)
            cand = self._row_candidates(s, Tti, pts, hands, bag, B, lo, hi, wall, fz, (cx, cy))
        for mode in ([] if row else modes):
            for Ri in self._item_rots(s, mode == "lying"):
                Rt = Ri @ Tti[:3, :3].T
                tilt = math.degrees(math.acos(min(1.0, max(-1.0, -Rt[2, 2]))))
                if tilt > self.MAX_TILT:
                    continue
                half = np.abs(B.T @ Ri) @ (d / 2)                               # 봉투 좌표에서 반 크기
                off = -Rt @ Tti[:3, 3]                                          # 상품 중심 → TCP
                H = [h @ Rt.T + off for h in hands]
                HB = [P @ B for P in H]                                         # 봉투 좌표에서 본 손
                I = pts @ Ri.T
                for x in np.arange(lo[0] + half[0] + self.ITEM_WALL, hi[0] - half[0] - self.ITEM_WALL + 1e-6, 8.0):
                    for y in np.arange(lo[1] + half[1] + self.ITEM_WALL, hi[1] - half[1] - self.ITEM_WALL + 1e-6, 8.0):
                        base = self.support(x, y, half[0] - 2, half[1] - 2, bag, rule)
                        if base and mode == "lying" and s["pid"] in W.ROUND:     # 둥근 것을 눕혀 쌓으면 굴러떨어짐
                            continue
                        if base is None or base + 2 * half[2] > config.CONTAINER_MAX:
                            continue
                        gx, gy = B[:2, :2] @ [x, y]                              # base 방향으로 본 자리 (봉투 가운데에서)
                        c = np.array([cx + gx, cy + gy, fz + base + half[2] + 5.0])
                        # 옆면 위로 올라갔을 때 손목이 닿는 높이인지 (대충: 손끝이 옆면 위)
                        tp = c + off
                        up = max(wall + 10.0 - (c[2] - half[2]), 30.0)
                        if min(np.linalg.norm(tp + [0, 0, up] - self._lean(Rt, tp, a)[:, 2] * (config.GRIPPER_LENGTH + 121.0) - [0, 0, 134.5])
                               for a in (0.0, 34.0)) > self.REACH:
                            continue
                        ok = True
                        for P in HB:                                           # 옆면 높이 아래의 손은 봉투 안에만
                            Q = P[P[:, 2] + c[2] < wall + 8.0]
                            if len(Q) and ((Q[:, :2].min(0) + [x, y] < lo + self.HAND_WALL).any()
                                           or (Q[:, :2].max(0) + [x, y] > hi - self.HAND_WALL).any()):
                                ok = False
                                break
                        if not ok:
                            continue
                        high = base + 2 * half[2] > config.CONTAINER_DEPTH     # 평소 높이를 넘으면 나중에
                        near = -self.corner[0] * gx + (-self.corner[1] * gy if self.corner[1] else -0.4 * abs(gy))
                        cand.append((1000 * high + base * 3 + 0.3 * tilt + 0.25 * near + (0 if mode == modes[0] else 25),
                                     mode, Ri, Rt, half, c, base, H, I, tilt, None))
        cand.sort(key=lambda t: t[0])
        why, tried, seen, t0 = "봉투 옆면에 안 닿고 들어갈 자리가 없음", 0, [], time.time()
        good = []                                                               # 넣을 수 있는 것 몇 개 중 덜 움직이는 것
        for cost, mode, Ri, Rt, half, c, base, H, I, tilt, extra in cand:
            if time.time() - t0 > budget:
                break
            if good and (cost > good[0][1] + 14.0 or len(good) >= 5 or time.time() - t0 > 8.0):
                break
            key = (mode, round(c[0] / 24), round(c[1] / 24), tuple(np.round(Rt[:, 0], 1)))
            if key in seen:
                continue
            if min(self._min(P + c, self.static + bag_obs) for P in H) < 4.0 or self._min(I + c, bag_obs) < 2.0:
                continue
            seen.append(key)
            tried += 1
            if tried > iters:
                break
            why = "팔이 봉투 옆면 · 탁자에 닿거나 안 닿는 자리"
            T = mat(Ri, c) @ np.linalg.inv(Tti)
            me = Cyl("", c, d[0] / 2, d[2] / 2, Ri) if s["pid"] in W.ROUND else None
            if me is not None and (self._min(self.palm_cloud(g["width"], True) @ Rt.T + T[:3, 3], [me]) < 5.5):
                continue                                            # (놓으면 상품이 5mm 내려앉음 → 여유 포함)
            for lean in self.LEAN:
                Ra = self._lean(T[:3, :3], T[:3, 3], lean)
                turn = Ra @ T[:3, :3].T
                Ha, Ia = H[0] - (T[:3, 3] - c), I - (T[:3, 3] - c)                   # TCP 기준 점
                low = min(float((Ha @ turn.T)[:, 2].min()), float((Ia @ turn.T)[:, 2].min())) + T[2, 3]
                got, pick = None, None
                for more_up in (0.0, 10.0, 22.0):                                     # 조금 더 높이서 시작하면 한 번에 갈 수 있나
                    Mk = mat(Ra, T[:3, 3])
                    Mk[2, 3] += max(wall + TRANSIT + 4.0 - low, 30.0) + more_up       # 손 · 상품이 벽 위로 완전히 올라온 높이
                    if not self.in_reach(Mk):
                        break
                    qk = self._place_from(Mk, T, g, bag_obs, tried <= 4)
                    if qk is None:
                        continue
                    lim = (pick if pick is not None else min([v[0] for v in good], default=1e9)) - 2 * more_up / config.VELOCITY
                    way = self.quick(g["q_exit"], qk, g["w"], g["held"], bag_obs + list(g.get("obs", ())), limit=lim)
                    tm = 2 * more_up / config.VELOCITY + (way[0] if way else self.travel(g["q_exit"], qk) + 6.0)
                    if got is None or tm < pick:
                        got, pick, Ma = qk, tm, Mk
                    if way and len(way[1]) == 1:
                        break
                if got is not None:
                    out = {}
                    if extra and extra[0] == "push":                        # 놓은 뒤 닫은 손가락으로 벽까지 굴림
                        try:
                            out["push"] = self._push(Ma, got, c, extra[1], extra[2], d[0] / 2, bag, fz, B, (cx, cy))
                        except NoPlan as e:
                            why = str(e)
                            break
                    out["carry"] = pick
                    good.append((out["carry"] + 0.1 * (cost - (good[0][1] if good else cost)) + 0.05 * lean, cost, dict(out, extra=extra, rel=rel, q_above=got, M_place=T, M_above=Ma, R_item=Ri, c=c, uv=(B.T @ (c - [cx, cy, c[2]]))[:2], half=half, base=base,
                                mode=mode, tilt=tilt, lean=lean)))
                    break
                if time.time() - t0 > budget:
                    break
        if good:
            return min(good, key=lambda v: v[0])[2]
        raise NoPlan(f"{s['pid']}: {why} (후보 {len(cand)})")

    # ---------------------------------------------------------------- 캔 한 줄: 짧은 변과 나란히 눕혀 3개 (2개 먼저, 하나는 그 사이)
    ROW_WALL = 5.0          # 줄을 만들 때 손 ↔ 벽 최소 mm

    @staticmethod
    def row_cans(bag):
        """상자에 있는 것이 모두 '한 줄' 캔이면 그 목록 (u 순서), 아니면 None"""
        if any("row" not in b for b in bag):
            return None
        return sorted(bag, key=lambda b: b["uv"][0])

    def _row_candidates(self, s, Tti, pts, hands, bag, B, lo, hi, wall, fz, ctr):
        d, r = dims(s), dims(s)[0] / 2
        cans = self.row_cans(bag)
        L = hi[0] - lo[0]
        if cans is None or s["pid"] not in W.ROUND or d[2] > hi[1] - lo[1] - 4 or len(cans) >= 3:
            return []
        if sum(2 * b["d"][0] / 2 for b in cans) + 2 * r > L + 0.5:
            return []
        out = []
        for Ri in self._item_rots(s, True):
            if abs((B.T @ Ri[:, 2])[1]) < 0.99:                                 # 캔 축이 짧은 변(v)과 나란하게
                continue
            Rt = Ri @ Tti[:3, :3].T
            tilt = math.degrees(math.acos(min(1.0, max(-1.0, -Rt[2, 2]))))
            if tilt > 25:
                continue
            half = np.array([r, d[2] / 2, r])
            off = -Rt @ Tti[:3, 3]
            H, I = [h @ Rt.T + off for h in hands], pts @ Ri.T
            HB = [P @ B for P in H]
            if len(cans) == 2:                                                  # 셋째: 두 캔 사이 홈에 (놓으면 벌어지며 내려앉음)
                a, b = cans
                ra, rb = a["d"][0] / 2, b["d"][0] / 2
                gap = b["uv"][0] - a["uv"][0]
                # 두 원통에 얹힌 원통의 중심 (바닥 = 0)
                R1, R2 = ra + r, rb + r
                p, q = np.array([a["uv"][0], ra]), np.array([b["uv"][0], rb])
                D = np.linalg.norm(q - p)
                if D >= R1 + R2:
                    us = [((a["uv"][0] + ra + b["uv"][0] - rb) / 2, r)]
                else:
                    k = (R1 ** 2 - R2 ** 2 + D ** 2) / (2 * D)
                    hgt = math.sqrt(max(R1 ** 2 - k ** 2, 0))
                    n = np.array([-(q - p)[1], (q - p)[0]]) / D
                    m = p + (q - p) / D * k + n * hgt
                    us = [(m[0], max(m[1], r))]
                spots = [(u, zc + 4.0, ("settle",)) for u, zc in us]             # 손가락이 아래 캔에 안 닿게 조금 위에서
            elif len(cans) == 1:                                                # 둘째: 반대쪽
                spots = [(u, r, ("row",)) for u in (38, 35, 32, 29, 26)]
            else:                                                               # 첫째: 놓고 벽까지 굴림
                spots = [(-u, r, ("push", -u, lo[0] + r)) for u in (38, 35, 32, 29, 26)]
            for u, zc, extra in spots:
                for v in (0.0, 8.0, -8.0):
                    if abs(v) + d[2] / 2 > hi[1] - 1:
                        continue
                    gx, gy = B[:2, :2] @ [u, v]
                    c = np.array([ctr[0] + gx, ctr[1] + gy, fz + zc + 5.0])
                    ok = True
                    for P in HB:
                        Q = P[P[:, 2] + c[2] < wall + 6.0]
                        if len(Q) and ((Q[:, :2].min(0) + [u, v] < lo + self.ROW_WALL).any()
                                       or (Q[:, :2].max(0) + [u, v] > hi - self.ROW_WALL).any()):
                            ok = False
                            break
                    if ok:
                        out.append((tilt * 0.3 + abs(v) * 0.5 - abs(u) * 0.2, "lying", Ri, Rt, half, c, 0.0, H, I, tilt, extra))
        return out

    def _push(self, Ma, qa, c, u0, u1, r, bag, fz, B, ctr):
        """닫은 손가락을 캔 안쪽에 내려 u0 → u1 (벽) 로 굴림. 손가락은 짧은 변 방향으로 닫음 (u 쪽으로 얇게)"""
        sg = 1.0 if u1 > u0 else -1.0
        hand = self.hand_cloud(0.0)
        tip = hand[(hand[:, 2] > -22)]
        t = float(np.abs(tip[:, 1]).max())                                      # 미는 쪽 손가락 두께 절반
        z = fz + r + 4.0
        bag_obs = [b["box"] for b in bag]
        for flip in (0, 180):
            yaw = math.degrees(math.atan2(B[1, 1], B[0, 1])) + flip              # 도구 x (닫히는 방향) = 봉투 v
            x = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0])
            Rt = np.column_stack([x, np.cross([0, 0, -1.0], x), [0, 0, -1.0]])

            def pose(u, zz):
                g = B[:2, :2] @ [u, 0.0]
                return mat(Rt, [ctr[0] + g[0], ctr[1] + g[1], zz])
            us, ue = u0 - sg * (r + t + 6.0), u1 - sg * (r + t)
            S, E = pose(us, z), pose(ue, z)
            low = float((hand @ Rt.T)[:, 2].min())
            up = fz + getattr(config, "SIM_BAG_WALL", config.CONTAINER_MAX) + TRANSIT + 4.0 - low
            As, Ae = pose(us, up), pose(ue, up)
            for q0 in self.iks(As, near=qa, limit=4, down=True):
                if self.gap(q0, 0.0, None, bag_obs) < TRANSIT - 3:
                    continue
                dn = self.line(q0, S, 4.0)
                mv = dn and self.line(dn[-1], E, 4.0)
                out = mv and self.line(mv[-1], Ae, 4.0)
                if not out:
                    continue
                if min(self.gap(q, 0.0, None, bag_obs) for q in dn[::4] + dn[-1:] + mv[::3] + mv[-1:] + out[::4]) < 4.0:
                    continue
                return dict(q_above=q0, M_start=S, M_end=E, M_up=Ae, t=t, sg=sg, u0=u0, u1=u1, r=r)
        raise NoPlan("캔을 벽까지 굴릴 수 없음")

    @staticmethod
    def settle(bag, L):
        """세 캔이 한 층으로 내려앉은 자리: 왼쪽 · 오른쪽은 벽에, 가운데는 사이에 (사람이 해 보고 확인한 배치)"""
        a, m, b = sorted(bag, key=lambda x: x["uv"][0])
        ra, rm, rb = (x["d"][0] / 2 for x in (a, m, b))
        ua, ub = -L / 2 + ra, L / 2 - rb
        um = ((ua + ra) + (ub - rb)) / 2
        return [(a, ua, ra), (m, um, rm), (b, ub, rb)]

    # ---------------------------------------------------------------- 탁자에 놓고 위에서 다시 잡기
    STAGE = [(330.0, 200.0), (430.0, 220.0), (230.0, 240.0), (560.0, 220.0), (150.0, 250.0)]   # 탁자 빈자리 (봉투 · 받침에서 떨어진 곳)

    def stage(self, g, s, obs):
        """쥔 채 탁자에 바로 세워 놓기 + 위에서(수직) 다시 쥐기 → (놓기 dict, 새로 쥔 g)"""
        d, rnd = dims(s), s["pid"] in W.ROUND
        Tti = g["held"][1]
        pts = item_points(s)
        for sx, sy in self.STAGE:
            c = np.array([sx, sy, d[2] / 2 + 4.0])
            put = None
            for y in range(0, 360, 15):
                Ri = Rotation.from_euler("z", math.radians(y)).as_matrix()
                T = mat(Ri, c) @ np.linalg.inv(Tti)
                if min(self._min(h @ T[:3, :3].T + T[:3, 3], self.static + obs) for h in (self.hand_cloud(g["w"]), self.hand_cloud(g["width"]))) < 5.0:
                    continue
                Ma = T.copy()
                Ma[2, 3] += 120.0
                bk = T.copy()
                dr = T[:3, 2].copy()
                dr[2] = 0
                bk[:3, 3] -= dr / np.linalg.norm(dr) * 130.0                     # 놓은 뒤 손을 수평으로 빼는 자리
                for qa in self.iks(Ma, near=g["q_exit"], limit=3):
                    if self.gap(qa, g["w"], g["held"], obs) < TRANSIT:
                        continue
                    dn = self.line(qa, T)
                    if dn is None or min(self.gap(q, g["w"], None, obs) for q in dn[::2] + dn[-1:]) < TIGHT:
                        continue
                    out = self.line(dn[-1], bk)
                    if out is None or min(self.gap(q, g["width"], None, obs) for q in out[::2] + out[-1:]) < TIGHT:
                        continue
                    f = self.line(qa, T, 4.0)
                    if f is None or self.line(f[-1], bk, 4.0) is None:
                        continue
                    put = dict(q_above=qa, M_place=T, M_back=bk, q_back=out[-1], R_item=Ri, c=c)
                    break
                if put:
                    break
            if not put:
                continue
            Ri, c0 = put["R_item"], c - [0, 0, 4.0]
            obs2 = list(obs)
            it = dict(s, x=c0[0], y=c0[1], z=0.0)
            for y in range(0, 360, 15 if rnd else 180):
                Rg = np.column_stack([[math.cos(math.radians(y)), math.sin(math.radians(y)), 0],
                                      [math.sin(math.radians(y)), -math.cos(math.radians(y)), 0], [0, 0, -1.0]])
                if not rnd:                                                     # 상자: 좁은 변을 쥠
                    ax = Ri[:, 0] if d[0] <= d[1] else Ri[:, 1]
                    ax = ax if y == 0 else -ax
                    Rg = np.column_stack([ax, np.cross([0, 0, -1.0], ax), [0, 0, -1.0]])
                w = d[0] if rnd else min(d[0], d[1])
                width = min(w + 2 * config.TARGET_OPEN_MARGIN, SA.GRIPPER_OPEN)
                for gz in sorted({max(min(d[2] / 2, d[2] - 12.0), 18.0), max(d[2] - 25.0, 20.0), max(d[2] - 45.0, 20.0), max(d[2] - 14.0, 22.0)}):
                    Mg = mat(Rg, [c0[0], c0[1], gz])
                    if min(self._min(self.hand_cloud(v) @ Rg.T + Mg[:3, 3], self.static + obs2) for v in (width, (w + width) / 2, w)) < 4.0:
                        continue
                    if min(self._min(self.palm_cloud(v, True) @ Rg.T + Mg[:3, 3], [obstacle(it)]) for v in (width, w)) < (3.0 if rnd else 0.2):
                        continue
                    Mu = Mg.copy()
                    Mu[2, 3] += 130.0
                    held = (pts, np.linalg.inv(Mg) @ mat(Ri, c0))
                    for qu in self.iks(Mu, near=put["q_back"], limit=3, down=True):
                        if self.gap(qu, width, None, obs2) < TRANSIT:
                            continue
                        dn = self.line(qu, Mg)
                        if dn is None or min(self.gap(q, width, None, obs2) for q in dn[::2] + dn[-1:]) < 4.0:
                            continue
                        f = self.line(qu, Mg, 4.0)
                        if f is None or self.line(f[-1], Mu, 4.0) is None:
                            continue
                        yield put, dict(g, w=w, width=width, held=held, q_pre=qu, M_grasp=Mg, M_exit=Mu, q_exit=qu, R=Rg, item=it, R_item=Ri)
                        break

    # ---------------------------------------------------------------- 관절 이동 (RRT-Connect)
    def edge(self, a, b, width, held, obs, margin, step=4.0):
        n = max(int(np.abs(b - a).max() / step), 1)
        ks = list(range(1, n + 1))
        ks.sort(key=lambda k: -((k * 7919) % (n + 1)))                  # 골고루 먼저 봄
        return all(self.free(a + (b - a) * k / n, width, held, obs, margin) for k in ks)

    def path(self, a, b, width, held=None, obs=(), margin=TRANSIT, iters=1500):
        a, b = np.array(a, float), np.array(b, float)
        m = min(margin, self.gap(a, width, held, obs) - 0.5, self.gap(b, width, held, obs) - 0.5)
        m = max(m, 3.0)
        if self.edge(a, b, width, held, obs, m):
            return [b]
        got = self.quick(a, b, width, held, obs, budget=6.0)
        if got is not None:
            return self.relax([a] + got[1], width, held, obs, m)[1:]
        # 중간 자세 하나: 곧바로 가는 길의 중간에서 조금만 비킨 것부터 (이동 시간이 짧은 순서)
        up = []
        for s in (0.3, 0.5, 0.7):
            c = a + (b - a) * s
            for d2 in (0, -8, -16, -26, -38):
                for d3 in (0, -14, 14, 28, 42):
                    for d1 in (0, -12, 12):
                        if d1 or d2 or d3:
                            up.append(c + [d1, d2, d3, 0, -d2 - d3 if abs(c[4] - d2 - d3) < 150 else 0, 0])
                            up.append(c + [d1, d2, d3, 0, 0, 0])
        for j1 in (a[0], (a[0] + b[0]) / 2, b[0]):
            for j2, j3 in ((-20, 100), (-35, 110), (-10, 120), (-45, 130)):
                for w3 in (a[3:], (a[3:] + b[3:]) / 2, b[3:]):
                    up.append(np.array([j1, j2, j3, *w3]))
        up = [v for v in up if 5 < v[2] < 150 and abs(v[1]) < 100]
        up.sort(key=lambda v: self.travel(a, v) + self.travel(v, b))
        t0 = time.time()
        for v in up:
            if time.time() - t0 > 12.0:
                break
            if self.free(v, width, held, obs, m) and self.edge(a, v, width, held, obs, m) and self.edge(v, b, width, held, obs, m):
                return self.relax([a, v, b], width, held, obs, m)[1:]
        lo, hi = np.minimum(a, b) - 50, np.maximum(a, b) + 50
        A, B = [(a, -1)], [(b, -1)]
        swap = False
        for _ in range(iters):
            t = self.rng.uniform(lo, hi)
            T1, T2 = (B, A) if swap else (A, B)
            k = min(range(len(T1)), key=lambda i: np.abs(T1[i][0] - t).max())
            n0 = T1[k][0]
            n1 = n0 + (t - n0) * min(1.0, 18.0 / max(np.abs(t - n0).max(), 1e-6))
            if self.edge(n0, n1, width, held, obs, m):
                T1.append((n1, k))
                j = min(range(len(T2)), key=lambda i: np.abs(T2[i][0] - n1).max())
                if self.edge(n1, T2[j][0], width, held, obs, m):
                    def chain(T, i):
                        out = []
                        while i >= 0:
                            out.append(T[i][0])
                            i = T[i][1]
                        return out
                    p = chain(T1, len(T1) - 1)[::-1] + chain(T2, j)
                    p = p[::-1] if swap else p
                    return self.relax(self.shorten(p, width, held, obs, m), width, held, obs, m)[1:]
            swap = not swap
        raise NoPlan("걸리지 않는 이동 경로를 못 찾음")

    def direct(self, a, b, width, held, obs):
        """a → b 를 관절 이동 한 번에 갈 수 있나 (path 와 같은 여유)"""
        a, b = np.array(a, float), np.array(b, float)
        m = max(min(TRANSIT, self.gap(a, width, held, obs) - 0.5, self.gap(b, width, held, obs) - 0.5), 3.0)
        return self.edge(a, b, width, held, obs, m, 6.0)

    def quick(self, a, b, width, held, obs, limit=1e9, budget=2.5):
        """짧은 길: 곧바로, 아니면 '몸통을 먼저 돌리고 손을 숙이는'(나오기) · '손을 먼저 펴고 몸통을 돌리는'(들어가기) 중간 자세 하나
        → (시간, [중간, b]) 또는 None. limit 보다 오래 걸리는 것은 보지 않음"""
        a, b = np.array(a, float), np.array(b, float)
        if self.travel(a, b) >= limit:
            return None
        m = max(min(TRANSIT, self.gap(a, width, held, obs) - 0.5, self.gap(b, width, held, obs) - 0.5), 3.0)
        if self.edge(a, b, width, held, obs, m, 6.0):
            return self.travel(a, b), [b]
        V = []
        for x, y in ((a, b), (b, a)):                                   # 앞쪽에서 늦추기 · 뒤쪽에서 늦추기
            V.append(x + (y - x) * _STAGGER + _STAGGER_LIFT)
        V = np.concatenate(V)
        d1, d2 = np.abs(V - a), np.abs(b - V)
        C = (d1.max(1) + d2.max(1)) / config.VELOCITY + 0.004 * (d1.sum(1) + d2.sum(1))
        ok = (C < limit) & (V[:, 2] > 5) & (V[:, 2] < 150) & (np.abs(V[:, 1]) < 100)
        order = np.argsort(C)
        cand = [(float(C[k]), V[k]) for k in order if ok[k]]
        t0 = time.time()
        for c, v in cand:
            if time.time() - t0 > budget:
                break
            if self.free(v, width, held, obs, m) and self.edge(a, v, width, held, obs, m, 8.0) and self.edge(v, b, width, held, obs, m, 6.0) \
                    and self.edge(a, v, width, held, obs, m, 4.0):
                return c, [v, b]
        return None

    def relax(self, p, width, held, obs, m, tries=30):
        """중간 자세를 조금씩 당겨 이동 시간을 줄임 (안 닿는 범위에서)"""
        p = [np.array(v, float) for v in p]
        cost = lambda q: sum(self.travel(x, y) for x, y in zip(q, q[1:]))
        best = cost(p)
        for _ in range(tries):
            if len(p) < 3:
                break
            k = int(self.rng.integers(1, len(p) - 1))
            mid = (p[k - 1] + p[k + 1]) / 2
            v = p[k] + (mid - p[k]) * self.rng.uniform(0.1, 0.6) + self.rng.normal(0, 3, 6)
            q = p[:k] + [v] + p[k + 1:]
            c = cost(q)
            if c < best - 0.02 and self.edge(p[k - 1], v, width, held, obs, m) and self.edge(v, p[k + 1], width, held, obs, m):
                p, best = q, c
        return p

    def shorten(self, p, width, held, obs, m, tries=60):
        p = list(p)
        for _ in range(tries):
            if len(p) < 3:
                break
            i, j = sorted(self.rng.choice(len(p), 2, replace=False))
            if j - i > 1 and self.edge(p[i], p[j], width, held, obs, m):
                p = p[:i + 1] + p[j:]
        return p
