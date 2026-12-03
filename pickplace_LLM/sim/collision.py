"""가상 동작의 충돌 검사 — 로봇 실제 메시(팔 · RG2 · 손목 카메라 상자)와 쥔 상품을 점으로 바꿔,
선반 판 · 기둥 · 탁자 · 벽 · 다른 상품(상자)까지의 거리를 관절값마다 잰다 (mm, 음수 = 파고듦).

자리는 data/fixed_shelf_photo.json 의 planks · obstacles (사진 추정, 오차 1~2cm) → 여유 MARGIN 을 두고 본다.
메시: ~/cobot2_ws/src 의 dsr_description2 · onrobot_rg_description (xacro 로 푼 URDF).
검사하지 않는 것: 봉투 비닐, 케이블, 봉투 안 상품끼리.
"""
import math
import os
import struct
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

WS = os.path.expanduser("~/cobot2_ws/src")
XACRO = WS + "/m0609_rg2_bringup/urdf/m0609_with_rg2.urdf.xacro"
PKG = {"dsr_description2": WS + "/doosan-robot2/dsr_description2",
       "onrobot_rg_description": WS + "/onrobot-ros2/onrobot_rg_description"}
VOXEL = 9.0                                   # 점 간격 mm (판 두께 · 여유보다 촘촘하게)
# 손목 카메라: RealSense D435i 본체 (90 x 25 x 25mm) + 브래킷 판 — link_6 좌표 mm (도구 y 쪽 = 정면 집기 때 위)
# m0609_with_rg2_camera.urdf.xacro 의 camera_link · bracket_link 위치 그대로 (한 상자로 감싸면 '아래로 36mm + 옆으로 121mm' 덩어리가 되어
# 상자 안에 낮게 놓을 때 벽 윗면에 걸림 — 실제로는 아래쪽은 본체만, 멀리 나온 것은 플랜지 높이의 얇은 판)
CAMERA_BOXES = [((-55, 50, 11), (35, 75, 36)),       # D435i 본체
                ((-57, 0, -8), (37, 121, 4))]        # 브래킷 판
SKIP_STATIC = {"base_link", "link_1"}         # 탁자에 고정된 부분
HAND = ("link_5", "link_6", "camera", "rg2")
BODY = ("base_link", "link_1", "link_2")


def _rpy(s):
    return Rotation.from_euler("xyz", [float(v) for v in s.split()]).as_matrix()


def _origin(el):
    M = np.eye(4)
    o = el.find("origin") if el is not None else None
    if o is not None:
        M[:3, :3] = _rpy(o.get("rpy", "0 0 0"))
        M[:3, 3] = np.array([float(v) for v in o.get("xyz", "0 0 0").split()]) * 1000
    return M


def _stl(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b, np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), n, 84)
    return a["v"].reshape(-1, 3, 3).astype(float)


def _dae(path):
    r = ET.parse(path).getroot()
    ns = {"c": r.tag.split("}")[0][1:]}
    geo = {}
    for g in r.findall(".//c:geometry", ns):
        src = {s.get("id"): np.array(s.find("c:float_array", ns).text.split(), float).reshape(-1, 3)
               for s in g.findall(".//c:source", ns) if len(s.findall(".//c:param", ns)) == 3}
        verts = {v.get("id"): v.find("c:input", ns).get("source")[1:] for v in g.findall(".//c:vertices", ns)}
        tri = []
        for t in g.findall(".//c:triangles", ns) + g.findall(".//c:polylist", ns):
            ins = t.findall("c:input", ns)
            st = max(int(i.get("offset")) for i in ins) + 1
            vi = next(i for i in ins if i.get("semantic") == "VERTEX")
            P = src[verts[vi.get("source")[1:]]]
            idx = np.array(t.find("c:p", ns).text.split(), int).reshape(-1, st)[:, int(vi.get("offset"))]
            vc = t.find("c:vcount", ns)
            if vc is not None:                                   # 다각형 → 삼각형
                k = 0
                for n in map(int, vc.text.split()):
                    tri += [P[[idx[k], idx[k + j], idx[k + j + 1]]] for j in range(1, n - 1)]
                    k += n
            else:
                tri += list(P[idx.reshape(-1, 3)])
        geo[g.get("id")] = np.array(tri)
    out = []

    def walk(node, M):
        for m in node.findall("c:matrix", ns):
            M = M @ np.array(m.text.split(), float).reshape(4, 4)
        for i in node.findall("c:instance_geometry", ns):
            T = geo[i.get("url")[1:]]
            if len(T):
                out.append(T @ M[:3, :3].T + M[:3, 3])
        for c in node.findall("c:node", ns):
            walk(c, M)
    for n in r.findall(".//c:visual_scene/c:node", ns):
        walk(n, np.eye(4))
    return np.concatenate(out)


def _sample(tri, voxel=VOXEL):
    """삼각형 면 → 고르게 뿌린 점 (voxel 간격)"""
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = min(max(int(a.sum() / voxel ** 2 * 6), 300), 60000)
    rng = np.random.default_rng(0)
    k = rng.choice(len(tri), n, p=a / a.sum())
    r1, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    P = tri[k, 0] * (1 - r1) + tri[k, 1] * r1 * (1 - r2) + tri[k, 2] * r1 * r2
    _, first = np.unique(np.floor(P / voxel).astype(int), axis=0, return_index=True)
    return P[first]


def box_points(lo, hi, step=10.0):
    ax = [np.linspace(a, b, max(int(math.ceil((b - a) / step)), 1) + 1) for a, b in zip(lo, hi)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return G[((G <= np.array(lo) + 1e-6) | (G >= np.array(hi) - 1e-6)).any(1)]


class Robot:
    def __init__(self):
        r = ET.fromstring(subprocess.check_output(["xacro", XACRO]))
        self.joints, self.cloud = [], {}
        for j in r.findall("joint"):
            ax, p = j.find("axis"), j.find("parent")
            if p is None:
                continue
            self.joints.append((j.get("name"), j.get("type"), p.get("link"), j.find("child").get("link"), _origin(j),
                                np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else None))
        for l in r.findall("link"):
            pts = []
            for c in l.findall("collision"):
                m = c.find("geometry/mesh")
                if m is None:
                    continue
                pkg, rest = m.get("filename")[len("package://"):].split("/", 1)
                f, M = os.path.join(PKG[pkg], rest), _origin(c)
                if f.endswith(".dae"):
                    T = _dae(f) * float(m.get("scale", "1").split()[0]) * 1000
                else:
                    T = _stl(f)
                    T = T * float(m.get("scale", "1").split()[0]) * 1000
                P = _sample(T)
                pts.append(P @ M[:3, :3].T + M[:3, 3])
            if pts:
                self.cloud[l.get("name")] = np.concatenate(pts)
        self.cloud["camera"] = np.concatenate([box_points(*b) for b in CAMERA_BOXES])

    def frames(self, q_deg, finger):
        from logic import sim_world as W
        val = dict(zip(*W.joint_state(q_deg, finger)))
        F, todo = {"base_link": np.eye(4)}, list(self.joints)
        while todo:
            left = []
            for j in todo:
                name, typ, par, ch, O, ax = j
                if par not in F:
                    left.append(j)
                    continue
                M = F[par] @ O
                if typ in ("revolute", "continuous") and ax is not None:
                    R = np.eye(4)
                    R[:3, :3] = Rotation.from_rotvec(ax * val.get(name, 0.0)).as_matrix()
                    M = M @ R
                F[ch] = M
            if len(left) == len(todo):
                break
            todo = left
        F["camera"] = F["link_6"]
        return F

    def points(self, q_deg, finger):
        F = self.frames(q_deg, finger)
        return {n: P @ F[n][:3, :3].T + F[n][:3, 3] for n, P in self.cloud.items() if n in F}


class Box:
    """z 축으로만 돌린 상자 (중심 · 반 크기 mm · 각도)"""

    def __init__(self, name, center, half, yaw=0.0):
        self.name, self.c, self.h, self.yaw = name, np.array(center, float), np.array(half, float), yaw
        c, s = math.cos(yaw), math.sin(yaw)
        self.R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def dist(self, P):
        d = np.abs((P - self.c) @ self.R) - self.h
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)


def plank_box(name, p):
    C = np.array(p["corners"], float)                      # 앞왼 · 앞오 · 뒤오 · 뒤왼
    th = float(p.get("thick", 20))
    u = (C[0] - C[1]) + (C[3] - C[2])
    yaw = math.atan2(u[1], u[0])
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    L = (C - C.mean(0)) @ R
    lo, hi = L.min(0), L.max(0)
    m = C.mean(0) + R @ ((lo + hi) / 2)
    return Box(name, [m[0], m[1], p["z"] - th / 2], [(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, th / 2], yaw)


def world_boxes(data):
    out = [plank_box(f"선반판z{p['z']}", p) for p in data.get("planks", [])]
    for o in data.get("obstacles", []):
        out.append(Box(o["name"], o["center"], np.array(o["size"]) / 2, math.radians(o.get("yaw", 0))))
    return out


def bag_walls(config, height=None):
    """봉투 옆면 4개 (안쪽 크기 config.BASKET_SIZE, 바닥 ~ height) — 단단한 벽으로 본다"""
    h = getattr(config, "SIM_BAG_WALL", config.CONTAINER_MAX) if height is None else height
    L, Wd = config.BASKET_SIZE
    cx, cy, fz = config.BASKET_CENTER[:3]
    yaw = math.radians(config.BASKET_YAW)
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    k = getattr(config, "SIM_WALL_THICK", 40.0) / 2   # 벽 두께 절반 (안쪽 면은 그대로, 바깥으로)
    for u, v, a, b in ((L / 2 + k, 0, k, Wd / 2 + 2 * k), (-L / 2 - k, 0, k, Wd / 2 + 2 * k),
                       (0, Wd / 2 + k, L / 2 + 2 * k, k), (0, -Wd / 2 - k, L / 2 + 2 * k, k)):
        out.append(Box("봉투벽", [cx + u * c - v * s, cy + u * s + v * c, fz + h / 2], [a, b, h / 2], yaw))
    return out


def item_box(s):
    return Box(f"상품:{s['pid']}", [s["x"], s["y"], s["z"] + s["height"] / 2], [s.get("dx", s["width"]) / 2, s.get("dy", s["width"]) / 2, s["height"] / 2])


class Checker:
    def __init__(self, data):
        import config
        self.robot, self.static = Robot(), world_boxes(data) + bag_walls(config)

    def clearance(self, q, finger, held_pts=None, items=()):
        """→ {(부위, 장애물): 거리 mm}"""
        P = self.robot.points(q, finger)
        if held_pts is not None:
            P["쥔상품"] = held_pts
        out = {}
        for n, pts in P.items():
            if n in SKIP_STATIC:
                continue
            for b in list(self.static) + list(items):
                k = (n, b.name)                         # 같은 이름(벽 4개 · 콜라 여러 개)은 가장 가까운 것
                out[k] = min(out.get(k, 1e9), float(b.dist(pts).min()))
        body = np.concatenate([P[n] for n in BODY])
        tree = cKDTree(body)
        for n, pts in P.items():
            if n.startswith(HAND) or n == "쥔상품":
                out[(n, "로봇몸통")] = float(tree.query(pts)[0].min()) - VOXEL / 2
        return out
