"""가상 로봇 팔 — 로봇 없이 시험. DoosanArm 의 집기(pick) · 놓기(place) · 대기 자세(home) 동작은 그대로 쓰고,
관절 이동(movej) · 직선 이동(movel) · 역기구학(ik_nearest) · 그리퍼만 계산으로 흉내 낸다.

  arm = SimArm(speed=3.0, on_state=publish)   # on_state(관절 deg 6개, 그리퍼 폭 mm) — 움직이는 동안 30Hz 로 불림 (RViz 발행용)
  arm.movej(config.JREADY); arm.pick(pose, approach_dir); arm.place(pose)  ← 실제 로봇 코드와 같은 호출

기구학: m0609 URDF (dsr_description2) 의 base_link → link_6 관절 6개. TCP = 플랜지에서 그리퍼 방향으로 GRIPPER_LENGTH.
좌표 · 자세는 두산과 같은 posx [x, y, z (mm), rx, ry, rz (ZYZ deg)].
움직임은 실제 속도 (movej VELOCITY deg/s, movel VELOCITY mm/s) 를 speed 배 빠르게. 매 단계 역기구학이 안 풀리면
실제 로봇처럼 MotionError (작업 범위 밖 · 특이점).
손 감지 (arm.safety): 움직이는 스텝(30Hz)마다 확인 → 켜지면 그 자리에서 멈추고 HumanIntrusion (실제 팔의 move_stop 대신).
"""
import math
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import config
from robot.robot_arm import DoosanArm, MotionError

# m0609 관절 원점 (xyz m, rpy rad) — base_link 기준 joint_1 → joint_6, 회전축은 모두 자기 z
CHAIN = [((0.0, 0.0, 0.1345), (0.0, 0.0, 0.0)),
         ((0.0, 0.0062, 0.0), (0.0, -1.571, -1.571)),
         ((0.411, 0.0, 0.0), (0.0, 0.0, 1.571)),
         ((0.0, -0.368, 0.0), (1.571, 0.0, 0.0)),
         ((0.0, 0.0, 0.0), (-1.571, 0.0, 0.0)),
         ((0.0, -0.121, 0.0), (1.571, 0.0, 0.0))]
LIMITS = [(-360, 360), (-360, 360), (-150, 150), (-360, 360), (-360, 360), (-360, 360)]   # deg
_FIXED = []
for xyz, rpy in CHAIN:
    M = np.eye(4)
    M[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    M[:3, 3] = np.array(xyz) * 1000.0                      # mm
    _FIXED.append(M)
GRIPPER_OPEN = config.GRIPPER_OPEN                          # mm (RG2 최대 110)
FINGER_RANGE = (-0.558505, 0.785398)                        # rg2_finger_joint (rad): 열림 ~ 닫힘 (URDF limit)


def fk(q_deg, tcp=None):
    """관절 (deg) → TCP 4x4 (mm). tcp: 플랜지에서 TCP 까지 (기본 GRIPPER_LENGTH)"""
    M = np.eye(4)
    for F, q in zip(_FIXED, q_deg):
        c, s = math.cos(math.radians(q)), math.sin(math.radians(q))
        Rz = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        M = M @ F @ Rz
    T = np.eye(4)
    T[2, 3] = config.GRIPPER_LENGTH if tcp is None else tcp
    return M @ T


def pose_to_matrix(pose):
    M = np.eye(4)
    M[:3, :3] = Rotation.from_euler("ZYZ", pose[3:6], degrees=True).as_matrix()
    M[:3, 3] = pose[:3]
    return M


def matrix_to_pose(M):
    return [float(v) for v in M[:3, 3]] + [float(v) for v in Rotation.from_matrix(M[:3, :3]).as_euler("ZYZ", degrees=True)]


def _error(M, target):
    """위치 오차 (mm) 3 + 자세 오차 (회전 벡터 rad) 3"""
    dp = target[:3, 3] - M[:3, 3]
    dr = Rotation.from_matrix(target[:3, :3] @ M[:3, :3].T).as_rotvec()
    return np.concatenate([dp, dr])


def ik(target, seed, iters=120, tol_mm=0.3, tol_rad=0.002):
    """감쇠 최소제곱 역기구학 → 관절 (deg) 또는 None. target: 4x4 (mm)"""
    q = np.array(seed, dtype=float)
    w = np.array([1, 1, 1, 200, 200, 200.0])               # 1 rad 자세 오차 ≈ 200mm 위치 오차로 봄

    def clamp(v):
        return np.array([min(max(x, lo), hi) for x, (lo, hi) in zip(v, LIMITS)])
    e = _error(fk(q), target)
    for _ in range(iters):
        if np.linalg.norm(e[:3]) < tol_mm and np.linalg.norm(e[3:]) < tol_rad:
            return q
        J = np.zeros((6, 6))
        for k in range(6):
            dq = q.copy()
            dq[k] += 0.01
            J[:, k] = (_error(fk(q), target) - _error(fk(dq), target)) / math.radians(0.01)   # = d(TCP)/dq
        Jw, ew = J * w[:, None], e * w
        lam = 0.5 + 0.01 * np.linalg.norm(ew)
        step = Jw.T @ np.linalg.solve(Jw @ Jw.T + lam ** 2 * np.eye(6), ew)
        step = np.clip(np.degrees(step), -15, 15)
        cost = np.linalg.norm(ew)
        for _ in range(6):                                  # 오차가 줄 때까지 걸음을 반씩 (특이점 근처에서 왔다 갔다 하지 않게)
            nq = clamp(q + step)
            ne = _error(fk(nq), target)
            if np.linalg.norm(ne * w) < cost:
                break
            step = step / 2
        else:
            return None                                     # 더 줄일 수 없음 (닿지 않는 자리)
        q, e = nq, ne
    return None


def _wrap_near(q, ref):
    """회전 관절을 ref 와 가장 가까운 각도로 (±360)"""
    out = list(q)
    for k in (0, 3, 5):
        while out[k] - ref[k] > 180 and out[k] - 360 >= LIMITS[k][0]:
            out[k] -= 360
        while out[k] - ref[k] < -180 and out[k] + 360 <= LIMITS[k][1]:
            out[k] += 360
    return out


class SimGripper:
    def __init__(self, arm):
        self.arm = arm
        self.width = GRIPPER_OPEN

    def _to(self, width):
        self.arm._animate_gripper(width)

    def grip(self, force=config.GRIPPER_FORCE):
        """쥘 상품이 있으면 그 폭까지 닫고 성공 (가상 — 실패 없음)"""
        held = self.arm.target_item
        self._to(held["grip_width"] if held else 0.0)
        if held is not None and "T_world" in held:                 # 쥔 순간 상품이 TCP 에 붙은 자리 (들고 갈 때 따라 움직임)
            held["T_tcp_item"] = np.linalg.inv(self.arm.tcp_matrix()) @ held["T_world"]
        self.arm.held, self.arm.target_item = held, None
        return True if held is not None else bool(self.arm.always_grip)

    def release(self):
        self._to(GRIPPER_OPEN)
        if self.arm.held is not None:
            self.arm.released.append(self.arm.held)
        self.arm.held = None
        return True

    def open_to(self, width_mm):
        self._to(min(float(width_mm), GRIPPER_OPEN))
        held = self.arm.held
        if held is not None and float(width_mm) > held.get("grip_width", 0.0) + 4.0:     # 상품보다 넓게 벌림 = 놓음
            self.arm.released.append(held)
            self.arm.held = None

    def close(self):
        pass


class SimArm(DoosanArm):
    """DoosanArm 과 같은 공개 동작 (home · pick · place · movej · movel · movejx · current_posx)"""

    def __init__(self, speed=3.0, on_state=None, start=None, hz=30.0):
        self.rclpy = None
        self.node = None
        self.dr = None
        self.speed = max(float(speed), 0.01)
        self.on_state = on_state
        self.hz = hz
        self.q = list(start or config.JREADY)
        self.lock = threading.Lock()
        self.target_item = None     # 다음 grip 에서 쥘 상품 (백엔드가 pick 전에 정함)
        self.held = None            # 지금 쥐고 있는 상품
        self.released = []          # 놓은 상품 기록
        self.always_grip = True
        self.gripper = SimGripper(self)
        self._emit()

    # ---------------------------------------------------------------- 상태
    def _emit(self):
        if self.on_state:
            self.on_state(list(self.q), self.gripper.width)

    def _sleep(self, dt):
        if dt > 0:
            time.sleep(dt)

    def tcp_matrix(self):
        return fk(self.q)

    def current_posx(self):
        return matrix_to_pose(fk(self.q))

    def current_posj(self):
        return list(self.q)

    def is_holding(self, assumed):
        return self.held is not None

    def finger_angle(self):
        """그리퍼 폭 (mm) → rg2_finger_joint (rad)"""
        lo, hi = FINGER_RANGE
        return lo + (1.0 - self.gripper.width / GRIPPER_OPEN) * (hi - lo)

    def _animate_gripper(self, width, duration=0.6):
        start, steps = self.gripper.width, max(int(duration / self.speed * self.hz), 1)
        for k in range(1, steps + 1):
            self.gripper.width = start + (width - start) * k / steps
            self._emit()
            self._sleep(1.0 / self.hz)

    # ---------------------------------------------------------------- 관절 이동
    def movej(self, joints, slow=False):
        for q in self._route(_wrap_near([float(v) for v in joints], self.q)):
            self._movej(q, slow)

    def _movej(self, joints, slow=False):
        vel = config.FRAGILE_VELOCITY if slow else config.VELOCITY          # deg/s
        target = _wrap_near([float(v) for v in joints], self.q)
        start = np.array(self.q)
        delta = np.array(target) - start
        duration = float(np.max(np.abs(delta))) / vel / self.speed
        steps = max(int(duration * self.hz), 1)
        self._check_safety()
        for k in range(1, steps + 1):
            self._check_safety()                                            # 손 감지 → 그 자리에서 멈춤
            s = k / steps
            s = s * s * (3 - 2 * s)                                         # 부드럽게 출발 · 정지
            self.q = list(start + delta * s)
            self._emit()
            self._sleep(duration / steps)
        self.q = list(target)
        self._emit()

    # ---------------------------------------------------------------- 직선 이동
    def movel(self, pose, slow=False):
        vel = config.FRAGILE_VELOCITY if slow else config.VELOCITY          # mm/s
        if self.guard is not None:
            self.guard.check_line(self.current_posx(), pose, self._hand_width())
        A, B = fk(self.q), pose_to_matrix(pose)
        dist = float(np.linalg.norm(B[:3, 3] - A[:3, 3]))
        ang = float(np.linalg.norm(Rotation.from_matrix(B[:3, :3] @ A[:3, :3].T).as_rotvec()))
        n = max(int(dist / 4.0), int(math.degrees(ang) / 2.0), 1)          # 4mm · 2° 마다 역기구학
        slerp = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))
        duration = max(dist / vel, math.degrees(ang) / vel) / self.speed
        q = list(self.q)
        path = []
        for k in range(1, n + 1):
            s = k / n
            M = np.eye(4)
            M[:3, :3] = slerp([s]).as_matrix()[0]
            M[:3, 3] = A[:3, 3] + (B[:3, 3] - A[:3, 3]) * s
            nq = ik(M, q)
            if nq is None or max(abs(a - b) for a, b in zip(nq, q)) > 30:  # 풀리지 않거나 관절이 튐 = 특이점
                raise MotionError(f"목표 {[round(v, 1) for v in pose]} 에 직선으로 갈 수 없음 (가상: {s * 100:.0f}% 지점, 특이점 · 작업 범위)")
            q = list(nq)
            path.append(q)
        self._check_safety()
        for q in path:                                                      # 다 풀린 뒤에 움직임 (중간에 멈추지 않게)
            self._check_safety()                                            # 손 감지 → 그 자리에서 멈춤
            self.q = q
            self._emit()
            self._sleep(duration / len(path))

    # ---------------------------------------------------------------- 역기구학 (두산 ikin 8가지 해 대신)
    def ik_nearest(self, pose):
        target = pose_to_matrix(pose)
        az = math.degrees(math.atan2(pose[1], pose[0]))
        seeds = [self.q] + [[az + a, j2, j3, j4, j5, j6] for a in (0, 180) for j2, j3 in ((0, 90), (-30, 120), (30, 60), (20, 100), (45, 45))
                            for j4, j5, j6 in ((0, 90, 0), (0, -90, 0), (0, 45, 0), (0, 135, 0), (180, 90, 0), (90, 90, 0), (-90, 90, 0))]
        sols = []
        for sd in seeds:
            q = ik(target, sd)
            if q is not None and not any(max(abs(a - b) for a, b in zip(q, s)) < 1.0 for s in sols):
                sols.append(_wrap_near(list(q), self.q))
        best = None
        for q in sols:
            cost = sum(abs(a - b) for a, b in zip(q, self.q))
            if abs(q[2]) < config.IK_MIN_ELBOW or abs(q[4]) < config.IK_MIN_WRIST:     # DoosanArm.ik_nearest 와 같은 규칙
                cost += 10000.0
            if abs((q[0] - az + 180.0) % 360.0 - 180.0) > 90.0:
                cost += 1000.0
            if q[2] < 0:
                cost += 500.0
            if best is None or cost < best[0]:
                best = (cost, q)
        return None if best is None else best[1]

    def shutdown(self):
        pass
