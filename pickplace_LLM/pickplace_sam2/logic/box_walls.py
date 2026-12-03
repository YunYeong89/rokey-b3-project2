"""단단한 상자 벽 피하기 — 팔 · RG2 · 손목 카메라 · 쥔 상품이 상자 벽에 닿지 않게

  config.BOX_WALL_HEIGHT > 0 이면 켜짐 (안 바닥에서 벽 윗면까지 mm). 0 이면 예전 비닐봉투처럼 벽을 보지 않음.
  상자 안쪽 = config.BASKET_CENTER (안 바닥 중심) · BASKET_SIZE (가로, 세로) · BASKET_YAW — 봉투(상자) 인식이 바꾸면 그 값을 따라감
  ① 자리 고르기: hand_fits() — 수직으로 내려간 손이 벽과 BOX_HAND_MARGIN 이상 떨어지는 자리 · 방향만 (basket.py 의 fits)
  ② 동작 감시:   BoxGuard   — 팔이 움직이기 '전에' 경로를 따라가며 검사. 관절 이동은 돌아가는 길을 찾고, 없으면 MotionError
손 크기: data/hand_profile.json (메시에서 만든 표, TCP 기준 — 실제 로봇의 TCP 는 손가락 끝이어야 함)
"""
import functools
import json
import math
import os

import numpy as np
from scipy.spatial.transform import Rotation

import config

PROFILE = os.path.join(config.DATA_DIR, "hand_profile.json")
TIP = 11.0                  # 손가락 끝이 TCP 보다 더 나온 길이 (가상 팔 기준 — 실제 TCP 는 손가락 끝이라 여유가 됨)
FOREARM_R, WRIST_R = 65.0, 62.0


def active():
    return float(getattr(config, "BOX_WALL_HEIGHT", 0.0) or 0.0) > 0


def rim_z():
    """상자 벽 윗면 (접어 내린 비닐 포함) base z"""
    return config.BASKET_CENTER[2] + config.BOX_WALL_HEIGHT + config.BOX_RIM_EXTRA


def above_z(below, top=None):
    """손 · 쥔 상품이 벽 위로 완전히 올라온 TCP 높이. below: TCP 아래로 내려온 길이 (쥔 상품)
    top: 상자 안 가장 높은 물건 윗면 (안 바닥에서 mm) — 벽보다 높이 쌓였으면(CONTAINER_MAX 220) 그 위로"""
    base = rim_z() if top is None else max(rim_z(), config.BASKET_CENTER[2] + float(top))
    return base + config.BOX_RIM_CLEAR + max(TIP, float(below))


def release_width(item_width):
    """상자 안에서 놓을 때 벌리는 폭 — 다 벌리면(110mm) 벽에 닿음"""
    return min(float(item_width) + config.BOX_RELEASE_OPEN, config.GRIPPER_OPEN)


@functools.lru_cache(maxsize=None)
def _profiles():
    with open(PROFILE, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f)["widths"].items()}


@functools.lru_cache(maxsize=64)
def hand_points(width):
    """벌린 폭 width(mm) 일 때 손 둘레 점 (N, 3) — 도구 좌표, TCP 원점, x 가 손가락이 닫히는 방향. 좁은 쪽 · 넓은 쪽 표를 다 포함"""
    prof = _profiles()
    keys = sorted(prof)
    w = min(max(float(width), keys[0]), keys[-1])
    use = {max(k for k in keys if k <= w + 1e-6), min(k for k in keys if k >= w - 1e-6)}
    out = []
    for k in use:
        for z0, z1, x0, x1, y0, y1 in prof[k]:
            xs = np.linspace(x0, x1, max(int((x1 - x0) / 12), 1) + 1)
            ys = np.linspace(y0, y1, max(int((y1 - y0) / 12), 1) + 1)
            ring = np.concatenate([np.c_[xs, np.full(len(xs), y0)], np.c_[xs, np.full(len(xs), y1)],
                                   np.c_[np.full(len(ys), x0), ys], np.c_[np.full(len(ys), x1), ys]])
            out += [np.c_[ring, np.full(len(ring), float(z))] for z in (z0, z1)]
    P = np.unique(np.concatenate(out).round(1), axis=0)
    return P if config.GRIPPER_CLOSE_AXIS == "x" else P[:, [1, 0, 2]] * [1, -1, 1]


def wall_gap(P):
    """base 점들 (N, 3) 과 상자 벽 4개 사이 최소 거리 (음수 = 파고듦)"""
    c, s = math.cos(math.radians(config.BASKET_YAW)), math.sin(math.radians(config.BASKET_YAW))
    d = P[:, :2] - np.array(config.BASKET_CENTER[:2])
    u, v = np.abs(d[:, 0] * c + d[:, 1] * s), np.abs(-d[:, 0] * s + d[:, 1] * c)        # 네 벽은 대칭
    L, W, t = config.BASKET_SIZE[0] / 2, config.BASKET_SIZE[1] / 2, config.BOX_WALL_THICK
    z0, z1 = config.BASKET_CENTER[2] - 30.0, rim_z()
    dz = np.abs(P[:, 2] - (z0 + z1) / 2) - (z1 - z0) / 2
    best = np.inf
    for a, b, A, B in ((u, v, L, W), (v, u, W, L)):                                     # a 쪽 벽: a ∈ [A, A+t], b ≤ B+t
        q = np.stack([np.abs(a - (A + t / 2)) - t / 2, b - (B + t), dz], 1)
        g = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
        best = min(best, float(g.min()))
    return best


def pose_T(pose):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYZ", pose[3:6], degrees=True).as_matrix()
    T[:3, 3] = pose[:3]
    return T


def hand_gap(T, width):
    P = hand_points(round(float(width)))
    return wall_gap(P @ T[:3, :3].T + T[:3, 3])


def hand_fits(pose, width, margin=None):
    """이 자세(놓는 자세)에서 손이 벽과 margin 이상 떨어지나 — 쥔 폭(width - BOX_RELEASE_OPEN)부터 벌린 폭까지
    (닫을수록 손가락이 앞으로 길어지므로 벌린 폭만 보면 안 됨)"""
    T = pose_T(pose)
    need = config.BOX_HAND_MARGIN if margin is None else margin
    return min(hand_gap(T, w) for w in (width, max(width - config.BOX_RELEASE_OPEN, 0.0))) >= need


def turned(pose):
    """같은 자세를 손끝 방향 축으로 180° 돌림 (손가락은 대칭, 손목 카메라만 반대쪽)"""
    from logic.front_grasp import _zyz
    R = Rotation.from_euler("ZYZ", pose[3:6], degrees=True).as_matrix() @ np.diag([-1.0, -1.0, 1.0])
    return list(pose[:3]) + _zyz(R)


def held_points(x, y, z0, z1):
    """쥔 상품을 감싸는 상자의 점 (도구 좌표): x · y 는 (최소, 최대), z0 ~ z1"""
    g = lambda a, b: np.linspace(a, b, max(int(abs(b - a) / 15), 1) + 1)
    X, Y, Z = np.meshgrid(g(*x), g(*y), g(z0, z1), indexing="ij")
    P = np.stack([X, Y, Z], -1).reshape(-1, 3)
    edge = ((P[:, 0] == P[:, 0].min()) | (P[:, 0] == P[:, 0].max()) | (P[:, 1] == P[:, 1].min()) | (P[:, 1] == P[:, 1].max())
            | (P[:, 2] == P[:, 2].min()) | (P[:, 2] == P[:, 2].max()))
    return P[edge]


class BoxGuard:
    """arm.guard 로 달아 두면 movej · movel 이 움직이기 전에 부른다"""

    def __init__(self, tool_len):
        self.L = float(tool_len)
        self.held = None                # 쥔 상품 점 (도구 좌표) — 옮기는 동안 벽을 밀고 지나가지 않게
        self.width = None               # 쥐고 있을 때 손 폭 (None 이면 그리퍼에 마지막으로 명령한 폭)

    @staticmethod
    def tool_length(arm):
        """컨트롤러 좌표(TCP)와 관절 → 플랜지~TCP 길이. 계산(URDF)과 컨트롤러가 안 맞으면 RuntimeError (검사를 믿을 수 없음)"""
        from robot import sim_arm as SA
        F, p = SA.fk(arm.current_posj(), tcp=0.0), np.array(arm.current_posx()[:3])
        d = F[:3, :3].T @ (p - F[:3, 3])
        if np.hypot(d[0], d[1]) > 20.0 or not 120.0 <= d[2] <= 320.0:
            raise RuntimeError(f"TCP 가 플랜지에서 ({d[0]:.0f}, {d[1]:.0f}, {d[2]:.0f})mm — 손가락 끝(앞으로 120~320mm)이어야 상자 벽 검사를 할 수 있습니다. "
                               "펜던트의 TCP 설정을 확인하세요")
        return float(d[2])

    # ---------------------------------------------------------------- 검사
    def _hand(self, T, width):
        g = hand_gap(T, self.width if self.width is not None else width)
        if self.held is not None:
            g = min(g, wall_gap(self.held @ T[:3, :3].T + T[:3, 3]) + config.BOX_GUARD_MARGIN - config.BOX_ITEM_MARGIN)     # 쥔 상품도 닿으면 안 됨
        w = T[:3, 3] - T[:3, 2] * (self.L + 121.0)                                          # 손목(J5)
        return min(g, wall_gap(w[None]) - WRIST_R)

    def _joints(self, q, width):
        from robot import sim_arm as SA
        M, pts = np.eye(4), []
        for k, (F, a) in enumerate(zip(SA._FIXED, q)):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            R = np.eye(4)
            R[:2, :2] = [[c, -s], [s, c]]
            M = M @ F @ R
            pts.append(M[:3, 3].copy())
        T = M.copy()
        T[:3, 3] = M[:3, 3] + M[:3, 2] * self.L
        g = self._hand(T, width)
        seg = np.linspace(pts[2], pts[4], 12)                                               # 팔뚝 (팔꿈치 ~ 손목)
        return min(g, wall_gap(seg) - FOREARM_R)

    def path_gap(self, q0, q1, width):
        q0, q1 = np.array(q0, float), np.array(q1, float)
        n = max(int(np.abs(q1 - q0).max() / 2.0), 1)
        return min(self._joints(q0 + (q1 - q0) * k / n, width) for k in range(1, n + 1))

    def route(self, q0, q1, width):
        """관절 이동 q0 → q1 → 거쳐 갈 관절 목록 (그대로 되면 [q1]). 안 닿는 길이 없으면 MotionError"""
        from robot.robot_arm import MotionError
        need = config.BOX_GUARD_MARGIN
        start = self._joints(np.array(q0, float), width)
        if start < need:                                                                    # 이미 벽 가까이 — 여기서 관절 이동은 위험
            raise MotionError(f"손이 상자 벽에서 {start:.0f}mm — 관절 이동을 하지 않습니다 (위로 빼낸 뒤 다시)")
        if self.path_gap(q0, q1, width) >= need:
            return [list(q1)]
        q0, q1 = list(map(float, q0)), list(map(float, q1))
        for j2, j3 in ((config.JREADY[1], config.JREADY[2]), (-20.0, 110.0), (-35.0, 125.0), (-10.0, 70.0)):
            for tail in (q0[3:], q1[3:], list(config.JREADY[3:])):
                a, b = [q0[0], j2, j3] + list(tail), [q1[0], j2, j3] + list(tail)
                for way in ([a], [b], [a, b]):
                    legs = [q0] + way + [q1]
                    if all(self.path_gap(x, y, width) >= need for x, y in zip(legs, legs[1:])):
                        print(f"    [guard] 상자 벽을 피해 {len(way)}곳을 거쳐 갑니다")
                        return [list(v) for v in way] + [q1]
        raise MotionError("상자 벽에 닿지 않고 갈 길이 없습니다 (움직이지 않음)")

    def check_line(self, pose0, pose1, width):
        """직선 이동 pose0 → pose1 을 하기 전에. 벽에 닿으면 MotionError (움직이지 않음)"""
        from robot.robot_arm import MotionError
        A, B = pose_T(pose0), pose_T(pose1)
        turn = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()
        n = max(int(np.linalg.norm(B[:3, 3] - A[:3, 3]) / 5.0), int(math.degrees(np.linalg.norm(turn)) / 2.0), 1)
        first = self._hand(A, width)
        for k in range(1, n + 1):
            T = np.eye(4)
            T[:3, :3] = A[:3, :3] @ Rotation.from_rotvec(turn * k / n).as_matrix()
            T[:3, 3] = A[:3, 3] + (B[:3, 3] - A[:3, 3]) * k / n
            g = self._hand(T, width)
            if g < config.BOX_GUARD_MARGIN and g < first - 0.5:                              # (이미 가까우면 멀어지는 쪽은 허용)
                raise MotionError(f"직선 이동이 상자 벽에 {max(g, 0):.0f}mm 까지 가까워져 움직이지 않습니다 (목표 {[round(float(v)) for v in pose1[:3]]})")
