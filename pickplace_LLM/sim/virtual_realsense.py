"""가상 RealSense — 손목 카메라 자리(T_gripper2camera)에서 보이는 컬러 · 깊이를 그려서 '확인한 사실' 을 RViz 에 띄운다.

  상품 구분(어느 픽셀이 무엇인지)은 그릴 때 아는 값을 씀 (SAM · DINO 를 돌린 것이 아님 — 실제 카메라에서는 그 자리에 SAM/DINO)
  깊이(잡음 · 빈 픽셀 포함) → 좌표 → 상자 중앙 점 · 직사각형은 실제 로봇 코드 (vision/geometry.py, vision/bag.py) 그대로
토픽: /realsense_sim/image (확인 결과를 그린 사진) · /realsense_sim/points (깊이 점) · /realsense_sim/markers (카메라 시야 · 중앙 점 · 직사각형)
"""
import math
import os

import cv2
import numpy as np

import config
import depth_fit as DF
import motion_plan as MP
from logic import sim_world as W
from robot import sim_arm as SA
from vision import bag, geometry

WID, HEI, F = 640, 360, 465.0                    # D435 컬러 16:9 (69° x 42°)
INTR = {"fx": F, "fy": F, "ppx": WID / 2, "ppy": HEI / 2}
COLOR = {"cola": (190, 25, 30), "pepsi": (25, 30, 60), "pineapple": (205, 160, 40), "cider": (60, 120, 215), "cup_ramen": (205, 60, 35), "tuna_can": (235, 200, 40), "spam_can": (40, 50, 110),
         "pepero": (20, 100, 60), "snack_bag": (235, 160, 40)}      # RGB
SHORT = {"pepsi": "펩시", "pineapple": "파인애플", "spam_can": "스팸", "tuna_can": "참치", "cup_ramen": "컵라면", "pepero": "빼빼로"}
NAME = {"탁자": (214, 184, 140), "벽": (205, 208, 210)}
FONT = next((f for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
                         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc") if os.path.exists(f)), None)


def look_at(pos, target, up=(0, 0, 1.0)):
    """카메라 자세 4x4 (z 앞, x 오른쪽, y 아래)"""
    z = np.array(target, float) - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-3:
        x = np.cross(z, (1.0, 0, 0))
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.column_stack([x, np.cross(z, x), z]), pos
    return M


def prim_box(name, c, half, R, color, key):
    return {"t": "box", "name": name, "c": np.array(c, float), "h": np.array(half, float), "R": np.array(R, float), "col": color, "key": key}


def prim_item(pid, c, d, R, key):
    col = COLOR.get(pid, (150, 150, 150))
    if pid in W.ROUND:
        return {"t": "cyl", "name": pid, "c": np.array(c, float), "r": d[0] / 2, "hz": d[2] / 2, "R": np.array(R, float), "col": col, "key": key}
    return prim_box(pid, c, np.array(d) / 2, R, col, key)


def render(T, prims, rng=None):
    """→ (컬러 BGR, 깊이 mm (uint16), key 번호 배열, keys)"""
    vv, uu = np.mgrid[0:HEI, 0:WID]
    D = np.stack([(uu - INTR["ppx"]) / F, (vv - INTR["ppy"]) / F, np.ones_like(uu, float)], -1).reshape(-1, 3) @ T[:3, :3].T
    O = T[:3, 3]
    best, idx = np.full(len(D), 1e9), np.full(len(D), -1)
    nrm = np.zeros((len(D), 3))
    for k, p in enumerate(prims):
        o, d = (O - p["c"]) @ p["R"], D @ p["R"]
        with np.errstate(divide="ignore", invalid="ignore"):
            if p["t"] == "box":
                t1, t2 = (-p["h"] - o) / d, (p["h"] - o) / d
                tn, tf = np.minimum(t1, t2), np.maximum(t1, t2)
                a = tn.argmax(1)
                t = tn.max(1)
                ok = (t <= tf.min(1)) & (t > 1)
                n = np.zeros((len(D), 3))
                n[np.arange(len(D)), a] = -np.sign(d[np.arange(len(D)), a])
            else:
                A = d[:, 0] ** 2 + d[:, 1] ** 2
                Bq = o[0] * d[:, 0] + o[1] * d[:, 1]
                disc = Bq ** 2 - A * (o[0] ** 2 + o[1] ** 2 - p["r"] ** 2)
                ts = (-Bq - np.sqrt(np.maximum(disc, 0))) / A
                zs = o[2] + ts * d[:, 2]
                side = (disc > 0) & (ts > 1) & (np.abs(zs) <= p["hz"])
                t = np.where(side, ts, 1e9)
                n = np.stack([(o[0] + ts * d[:, 0]) / p["r"], (o[1] + ts * d[:, 1]) / p["r"], np.zeros(len(D))], -1)
                for s in (-1, 1):
                    tc = (s * p["hz"] - o[2]) / d[:, 2]
                    hit = (tc > 1) & ((o[0] + tc * d[:, 0]) ** 2 + (o[1] + tc * d[:, 1]) ** 2 <= p["r"] ** 2) & (tc < t)
                    t = np.where(hit, tc, t)
                    n[hit] = (0, 0, s)
                ok = t < 1e8
        win = ok & (t < best)
        best[win], idx[win] = t[win], k
        nrm[win] = n[win] @ p["R"].T
    L = np.array([0.3, 0.35, 0.9])
    L /= np.linalg.norm(L)
    sh = 0.55 + 0.45 * np.clip(nrm @ L, 0, 1)
    col = np.array([p["col"] for p in prims] + [(60, 62, 66)], float)[idx] * sh[:, None]
    rng = rng or np.random.default_rng(0)
    img = np.clip(col + rng.normal(0, 3, (len(D), 1)), 0, 255).reshape(HEI, WID, 3).astype(np.uint8)[:, :, ::-1].copy()
    z = np.where(idx >= 0, best, 0)                                    # 광선의 카메라 z = 1 → t 가 곧 깊이
    z = np.where(z > 0, z + rng.normal(0, 1, len(D)) * (0.002 * z), 0)
    z[rng.random(len(D)) < 0.02] = 0
    keys = [p["key"] for p in prims]
    return img, np.clip(z, 0, 65000).reshape(HEI, WID).astype(np.uint16), idx.reshape(HEI, WID), keys


def put_text(img, items):
    """한글 글자 [(x, y, 글, RGB, 크기)]"""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img[:, :, ::-1])
    dr = ImageDraw.Draw(im, "RGBA")
    for x, y, s, c, size in items:
        f = ImageFont.truetype(FONT, size) if FONT else ImageFont.load_default()
        b = dr.textbbox((x, y), s, font=f)
        dr.rectangle([b[0] - 3, b[1] - 2, b[2] + 3, b[3] + 2], fill=(0, 0, 0, 170))
        dr.text((x, y), s, font=f, fill=c)
    return np.array(im)[:, :, ::-1].copy()


OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "realsense")     # 확인한 사진 (원본 크기)


class VirtualRealSense:
    """backend: PlannedBackend"""

    def __init__(self, backend):
        self.b = backend
        self.rng = np.random.default_rng(3)
        self.node = None
        self.facts = []
        try:
            import rclpy
            if rclpy.ok():
                from sensor_msgs.msg import Image, PointCloud2
                from visualization_msgs.msg import MarkerArray
                from rclpy.qos import QoSProfile, DurabilityPolicy
                q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                self.node = rclpy.create_node("virtual_realsense")
                self.pub_i = self.node.create_publisher(Image, "/realsense_sim/image", q)
                self.pub_p = self.node.create_publisher(PointCloud2, "/realsense_sim/points", q)
                self.pub_m = self.node.create_publisher(MarkerArray, "/realsense_sim/markers", q)
        except ImportError:
            pass
        self.poses = {}

    # ---------------------------------------------------------------- 자세
    def cam_T(self):
        return SA.fk(self.b.arm.q) @ geometry._GRIPPER2CAM

    def pose(self, what):
        """촬영 자세 (관절) — 여러 카메라 자리 중 닿고 안 부딪히는 첫 것"""
        if what in self.poses:
            return self.poses[what]
        cx, cy = config.BASKET_CENTER[:2]
        if what == "box":
            tgt = (cx, cy, 130.0)
            a = math.atan2(cy, cx)
            down = [((cx, cy, z), (cx, cy, 0.0), (math.cos(b), math.sin(b), 0)) for z in (640, 610, 580, 550, 670)
                    for b in (a, a + math.pi, a + math.pi / 2, a - math.pi / 2)]          # 상자 바로 위에서 수직으로 (먼저)
            cands = [((cx - k * math.cos(a), cy - k * math.sin(a), z), tgt, (math.cos(a), math.sin(a), 0)) for z in (720, 680, 640, 600)
                     for k in (60, 110, 160, 210, 260)]
        elif what == "upper":
            down, cands = [], [((x, y, z), (30.0, -850.0, 280.0), (0, 0, 1)) for y in (-120, -160, -200, -60) for z in (520, 470, 560) for x in (30, 0, 80)]
        else:
            down, cands = [], [((x, y, z), (80.0, -860.0, -90.0), (0, 0, 1)) for y in (-230, -200, -170) for z in (290, 250, 210) for x in (130, 80, 40)]
        obs = [MP.obstacle(s) for p in self.b.shelf.slots for s in self.b._left(p)]
        best = []                                                    # 닿는 자세 몇 개 중 대기 자세에서 가장 덜 움직이는 것
        for pos, tgt, up in down + cands:
            if best and tuple(pos[:2]) != tuple(tgt[:2]) and down:                        # 수직으로 되는 자세가 있으면 기울인 것은 안 봄
                break
            M = look_at(np.array(pos, float), tgt, up) @ np.linalg.inv(geometry._GRIPPER2CAM)
            for q in self.b.planner.iks(M, near=config.JREADY, limit=4):
                if self.b.planner.gap(q, SA.GRIPPER_OPEN, None, obs) >= 20:
                    best.append(q)
                    break
            if len(best) >= 4:
                break
        self.poses[what] = min(best, key=lambda q: self.b.planner.travel(self.b.planner.q_home, q)) if best else None
        return self.poses[what]

    # ---------------------------------------------------------------- 장면
    def scene(self):
        b = self.b
        out = []
        for s in b.planner.static:
            c, s_ = math.cos(s.yaw), math.sin(s.yaw)
            col = (246, 246, 244) if s.name == "봉투벽" else NAME.get(s.name, (236, 236, 238))
            out.append(prim_box(s.name, s.c, s.h, [[c, -s_, 0], [s_, c, 0], [0, 0, 1]], col, "box" if s.name == "봉투벽" else None))
        yaw = math.radians(config.BASKET_YAW)
        R = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
        fz = config.BASKET_CENTER[2]
        if fz > 0:
            out.append(prim_box("상자바닥", [*config.BASKET_CENTER[:2], fz / 2], [config.BASKET_SIZE[0] / 2 + 9, config.BASKET_SIZE[1] / 2 + 9, fz / 2], R,
                                (225, 225, 225), "box"))
        for p in b.shelf.slots:
            for s in b._left(p):
                out.append(prim_item(p, [s["x"], s["y"], s["z"] + s["height"] / 2], MP.dims(s), np.eye(3), ("shelf", p, s["x"], s["y"], s["shelf"])))
        for k, x in enumerate(b.bag_items):
            out.append(prim_item(x["pid"], x["c"], x["d"], x["R"], ("in", x["pid"], k)))
        return out

    # ---------------------------------------------------------------- 확인
    def shoot(self):
        T = self.cam_T()
        img, depth, idx, keys = render(T, self.scene(), self.rng)
        return T, img, depth, idx, keys

    def check_box(self, title="물건 집기 전", ask=None, name=None):
        """상자 확인: 테두리 → 중앙 점 → 직사각형 (bag.py) + 안의 물건.
        ask(H, us, vs) → (되나, [설명], 찾은 빈자리, 고른 자리): 깊이로 만든 높이 지도에서 빈 공간을 탐색 (self.answer) — 높이 지도를 오른쪽 위에 그림"""
        T, img, depth, idx, keys = self.shoot()
        posx = SA.matrix_to_pose(SA.fk(self.b.arm.q))
        kind = np.array([1 if k == "box" else 2 if isinstance(k, tuple) and k[0] == "in" else 0 for k in keys] + [0])[idx]
        mask = kind > 0
        P, ratio = bag.mask_points(mask, depth, INTR, posx)
        text, r = [], None
        self.H = DF.height_map(P, config.BASKET_CENTER, math.radians(config.BASKET_YAW), config.BASKET_SIZE, config.BASKET_CENTER[2]) if len(P) else None
        try:
            if not len(P):
                raise bag.BagError("상자 깊이를 못 읽음")
            g, org = bag.top_view(P)
            if bag.cut_off(P, mask, g, org) > config.BAG_MAX_CUT:
                raise bag.BagError("상자가 사진 밖으로 잘림")
            r = bag.fit_rect(g, org, default_yaw=config.BASKET_YAW)
            top = float(np.percentile(P[:, 2], 95))
            diff = math.hypot(r.x - config.BASKET_CENTER[0], r.y - config.BASKET_CENTER[1])
            cs, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, (255, 120, 0), 2)
            q = np.array([bag.base_to_pixel([*c, 210.0], INTR, posx) for c in r.corners()], int)
            cv2.polylines(img, [q], True, (0, 220, 0), 2)
            u, v = bag.base_to_pixel([r.x, r.y, 210.0], INTR, posx)
            cv2.circle(img, (int(u), int(v)), 6, (0, 0, 255), -1)
            text = [f"상자 중심 ({r.x:.0f}, {r.y:.0f}) mm · 긴 쪽 방향 {r.yaw:.0f}°", f"담는 칸 {r.long:.0f} x {r.short:.0f} mm (직사각형이 안에 {r.cover * 100:.0f}%)",
                    f"테두리 {r.seen_long:.0f} x {r.seen_short:.0f} · 윗면 높이 {top:.0f} mm", f"계획 좌표와 차이 {diff:.1f} mm"]
        except bag.BagError as e:
            text = [f"✗ {e}"]
        inside = {}
        for k, key in enumerate(keys):
            if isinstance(key, tuple) and key[0] == "in" and (idx == k).sum() > 60:
                inside[key[1]] = inside.get(key[1], 0) + 1
        text.append("상자 안: " + (", ".join(f"{SHORT.get(p, self.b.info[p]['name'])} {n}개" for p, n in inside.items()) or "비어 있음"))
        self.answer = (False, ["깊이를 못 읽음"], [], None) if self.H is None else ask(*self.H) if ask else (True, [], [], None)
        if ask:
            text = text[-1:] + ([f"깊이로 잰 가장 높은 곳 {np.nanmax(self.H[0]):.0f} mm (한도 {config.CONTAINER_MAX:.0f})"] if self.H is not None else []) + self.answer[1]
            if self.H is not None:
                pic = DF.picture(*self.H, self.answer[2], self.answer[3])
                cv2.rectangle(pic, (0, 0), (pic.shape[1] - 1, pic.shape[0] - 1), (0, 255, 0) if self.answer[0] else (0, 0, 255), 2)
                img[30:30 + pic.shape[0], WID - pic.shape[1] - 8:WID - 8] = pic
        self.show(name or ("box_after" if inside else "box_before"), f"[RealSense 확인] 상자 — {title}", text, img, depth, T, rect=r)
        return r

    def check_shelf(self, shelf):
        """매대 확인: 보이는 상품과 깊이로 잰 자리"""
        T, img, depth, idx, keys = self.shoot()
        posx = SA.matrix_to_pose(SA.fk(self.b.arm.q))
        labels, count, err = [], {}, []
        order = [(k, key) for k, key in enumerate(keys) if isinstance(key, tuple) and key[0] == "shelf" and key[4] == shelf]
        for k, key in order:
            m = idx == k
            if m.sum() < 150:
                continue
            pid = key[1]
            ys, xs = np.where(m)
            x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
            full = (y2 - y1) * (x2 - x1)
            hidden = m.sum() < 0.55 * full
            z = depth[m & (depth > 0)].astype(float)
            uv = (xs.mean(), ys.mean())
            near = np.percentile(z, 20)
            p = geometry.pixel_to_base(uv[0], uv[1], near, INTR, posx)
            d = np.array([p[0] - T[0, 3], p[1] - T[1, 3]])
            half = (MP.dims(next(s for s in self.b._left(pid) if s["x"] == key[2] and s["y"] == key[3]))[1]) / 2
            p[:2] += d / np.linalg.norm(d) * half
            err.append(math.hypot(p[0] - key[2], p[1] - key[3]) if not hidden else np.nan)
            count[pid] = count.get(pid, 0) + 1
            col = (0, 165, 255) if hidden else (0, 220, 0)
            cs, _ = cv2.findContours(m.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, col, 2)
            labels.append((int(x1), max(int(y1) - 17, 0), SHORT.get(pid, self.b.info[pid]["name"]) + ("(가림)" if hidden else f" {p[0]:.0f},{p[1]:.0f}"),
                           (255, 190, 90) if hidden else (140, 255, 140), 12))
        img = put_text(img, labels)
        ok = [e for e in err if not np.isnan(e)]
        text = ["보이는 상품: " + (", ".join(f"{SHORT.get(p, self.b.info[p]['name'])} {n}" for p, n in count.items()) or "없음"),
                f"깊이로 잰 자리와 시뮬레이션 정답 차이 평균 {np.mean(ok):.0f} mm" if ok else "잰 상품 없음"]
        self.show("shelf_" + shelf, f"[RealSense 확인] 매대 {'윗칸' if shelf == 'upper' else '아랫칸'}", text, img, depth, T,
                  label=(shelf, "RealSense_" + shelf + ":_" + "_".join(f"{p}x{n}" for p, n in count.items())))
        return count

    # ---------------------------------------------------------------- RViz
    def show(self, name, title, text, img, depth, T, rect=None, label=None):
        self.facts = [title] + text
        print("  📷 " + title + "\n" + "\n".join("     · " + t for t in text))
        items = [(8, 6, title + "  (가상 카메라)", (255, 230, 120), 15)]
        items += [(8, HEI - 20 * (len(text) - i) - 4, t, (255, 255, 255), 14) for i, t in enumerate(text)]
        img = put_text(img, items)
        self.last = img
        os.makedirs(OUT, exist_ok=True)
        cv2.imwrite(os.path.join(OUT, name + ".jpg"), img)
        if self.node is None:
            return
        from builtin_interfaces.msg import Time
        from geometry_msgs.msg import Point
        from sensor_msgs.msg import Image, PointCloud2, PointField
        from std_msgs.msg import ColorRGBA
        from visualization_msgs.msg import Marker, MarkerArray
        m = Image(height=HEI, width=WID, encoding="bgr8", step=WID * 3, data=img.tobytes())
        m.header.frame_id = "base_link"
        self.pub_i.publish(m)
        vv, uu = np.mgrid[0:HEI:3, 0:WID:3]
        z = depth[::3, ::3].astype(float)
        ok = (z > 0) & (z < 1400)
        Pc = np.stack([(uu[ok] - INTR["ppx"]) / F * z[ok], (vv[ok] - INTR["ppy"]) / F * z[ok], z[ok]], -1) @ T[:3, :3].T + T[:3, 3]
        c = img[::3, ::3][ok].astype(np.uint32)
        rgb = (c[:, 2] << 16) | (c[:, 1] << 8) | c[:, 0]
        arr = np.zeros(len(Pc), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("rgb", "u4")])
        arr["x"], arr["y"], arr["z"], arr["rgb"] = *(Pc.T / 1000), rgb
        pc = PointCloud2(height=1, width=len(arr), point_step=16, row_step=16 * len(arr), is_dense=True, data=arr.tobytes())
        pc.header.frame_id = "base_link"
        pc.fields = [PointField(name=n, offset=4 * i, datatype=PointField.UINT32 if n == "rgb" else PointField.FLOAT32, count=1) for i, n in enumerate(("x", "y", "z", "rgb"))]
        self.pub_p.publish(pc)
        pt = lambda v: Point(x=float(v[0]) / 1000, y=float(v[1]) / 1000, z=float(v[2]) / 1000)

        def mk(ns, i, typ, scale, color, pts=(), pos=None):
            k = Marker()
            k.header.frame_id, k.header.stamp, k.ns, k.id, k.type = "base_link", Time(), ns, i, typ
            k.scale.x, k.scale.y, k.scale.z = scale
            k.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3])
            k.pose.orientation.w = 1.0
            k.points = [pt(p) for p in pts]
            if pos is not None:
                k.pose.position = pt(pos)
            return k
        far = 250.0
        cor = [T[:3, 3] + T[:3, :3] @ (np.array([(u - INTR["ppx"]) / F, (v - INTR["ppy"]) / F, 1.0]) * far) for u, v in ((0, 0), (WID, 0), (WID, HEI), (0, HEI))]
        lines = [p for i in range(4) for p in (T[:3, 3], cor[i])] + [p for i in range(4) for p in (cor[i], cor[(i + 1) % 4])]
        arr = MarkerArray()
        arr.markers.append(mk("camera", 0, Marker.LINE_LIST, (0.004, 0.0, 0.0), (0.2, 0.9, 1.0, 0.9), lines))
        if rect is not None:
            q = [[*c, 214.0] for c in rect.corners()]
            arr.markers.append(mk("rect", 0, Marker.LINE_STRIP, (0.006, 0.0, 0.0), (0.1, 1.0, 0.2, 1.0), q + q[:1]))
            arr.markers.append(mk("center", 0, Marker.SPHERE, (0.022, 0.022, 0.022), (1.0, 0.1, 0.1, 1.0), pos=[rect.x, rect.y, 214.0]))
            t = mk("center_text", 0, Marker.TEXT_VIEW_FACING, (0.0, 0.0, 0.03), (0.4, 1.0, 0.5, 1.0), pos=[rect.x, rect.y, 250.0])
            t.text = f"RealSense({rect.x:.0f},{rect.y:.0f})_{rect.long:.0f}x{rect.short:.0f}"
            arr.markers.append(t)
        if label is not None:                                         # 매대에서 확인한 개수를 화면에 남김
            shelf, s = label
            z = 231.0 if shelf == "upper" else -134.0
            t = mk("shelf_text", 0 if shelf == "upper" else 1, Marker.TEXT_VIEW_FACING, (0.0, 0.0, 0.035), (0.4, 1.0, 0.5, 1.0), pos=[30.0, -720.0, z + 190.0])
            t.text = s
            arr.markers.append(t)
        self.pub_m.publish(arr)
