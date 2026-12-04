"""시점끼리 겹치는 표면으로 카메라 장착 보정을 추정한다.

모든 시점은 같은 장착 오차를 가진다고 본다:
보정된 base_from_camera = 저장된 base_from_camera @ matrix.
상품 표면은 시점끼리, 테이블은 하나의 평면에 맞춘다. 상품을 뒤집은 세션도 장착은 같으므로
함께 추정한다(표면은 세션 안에서만 비교한다).

결과는 calibration.py와 같은 형식의 임시 보정 파일이다. 촬영 파일은 바꾸지 않고, 로봇
이동에는 쓰지 않는다. 궤도처럼 상품 축을 도는 촬영에서는 그 축에 대한 회전과 위아래
이동이 거의 드러나지 않는다. 이 두 방향은 작게 유지되며 표면 모양에는 영향이 없다.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .session import validate_transform

VOXEL_M = 0.002
NEIGHBOURS = 16
FLATNESS = 0.05  # 이웃 분산 중 법선 방향 비율. 모서리와 튀는 점을 뺀다
MIN_RANGE_M = 0.15  # 카메라 가까이 보이는 손가락이나 브라켓은 카메라와 같이 움직인다
ROI_MARGIN_M = 0.03
TABLE_BAND_M = 0.006
PRODUCT_ABOVE_M = 0.008
NORMAL_AGREE = 0.7
PAIR_SAMPLES = 300
TABLE_SAMPLES = 200
DISTANCES_M = (0.008, 0.006, 0.004, 0.003, 0.003, 0.003, 0.003, 0.003)
LOSS_SCALE_M = 0.001
# 장착 오차가 없다는 약한 사전값. 데이터로 정해지지 않는 방향만 붙잡는다.
PRIOR_M = 0.02
LEVER_M = 0.3  # 회전(rad)을 길이로 바꾸는 거리: 카메라와 상품 사이
PRIOR_WEIGHT = 0.01
SCORE_DISTANCE_M = 0.005

MIN_VIEWS = 8
MAX_SHIFT_M = 0.03
MAX_ROTATION_DEG = 3.0
# 짝수 시점으로 구한 보정을 홀수 시점에 (그리고 반대로) 써 본다. 그 시점들로 직접 구한
# 보정보다 이만큼 넘게 나쁘면 한쪽 시점에만 맞춘 값이다. test04에서는 0.06 / 0.09 mm였다.
MAX_HELDOUT_MEDIAN_MM = 0.15
MAX_HELDOUT_P90_MM = 0.4


@dataclass
class View:
    name: str
    pose: np.ndarray  # 저장된 base_from_camera
    points: np.ndarray  # 카메라 좌표
    normals: np.ndarray  # 카메라 좌표, 카메라 쪽


def correction_matrix(x):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    matrix[:3, 3] = x[3:6]
    return matrix


def surface_normals(points):
    """이웃 평면의 법선(카메라 쪽)과 평평함. 카메라는 원점에 있다."""
    count = min(NEIGHBOURS, len(points))
    _, index = cKDTree(points).query(points, k=count)
    near = points[index] - points[index].mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", near, near))
    normals = vectors[:, :, 0]
    normals[np.einsum("ni,ni->n", normals, points) > 0] *= -1
    flatness = values[:, 0] / np.maximum(values.sum(axis=1), 1e-18)
    return normals, flatness


def read_session(folder, remove_robot=False, robot_padding_m=None):
    folder = Path(folder)
    scan = json.loads((folder / "session.json").read_text())["scan"]
    lo = np.asarray(scan["roi_min_m"], float) - ROI_MARGIN_M
    hi = np.asarray(scan["roi_max_m"], float) + ROI_MARGIN_M
    support = float(scan["support_z_m"])
    views, frames = [], set()
    for path in sorted(folder.glob("view-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            pose = validate_transform(data["base_from_camera"])
            points = np.asarray(data["points_camera_m"], dtype=float).reshape(-1, 3)
            frames.add(str(data["camera_frame"]))
            snapshot = None
            if remove_robot:
                from .robot_filter import read_snapshot

                snapshot = read_snapshot(
                    data, scan["base_frame"], int(data["stamp_ns"])
                )
        distance = np.linalg.norm(points, axis=1)
        points = points[np.isfinite(points).all(axis=1) & (distance > MIN_RANGE_M)]
        base = points @ pose[:3, :3].T + pose[:3, 3]
        keep = (
            (base[:, :2] >= lo[:2]).all(axis=1)
            & (base[:, :2] <= hi[:2]).all(axis=1)
            & (base[:, 2] >= support - ROI_MARGIN_M)
            & (base[:, 2] <= hi[2])
        )
        if snapshot is not None:
            from .robot_filter import remove_robot as remove

            kept = remove(base[keep], snapshot, robot_padding_m)
            # remove() returns surviving points; keep their camera coordinates.
            inverse = np.linalg.inv(pose)
            camera = kept @ inverse[:3, :3].T + inverse[:3, 3]
        else:
            camera = points[keep]
            kept = base[keep]
        if len(camera) < NEIGHBOURS:
            views.append(View(path.name, pose, np.zeros((0, 3)), np.zeros((0, 3))))
            continue
        _, first = np.unique(
            np.floor(kept / VOXEL_M).astype(np.int64), axis=0, return_index=True
        )
        camera = camera[np.sort(first)]
        normals, flatness = surface_normals(camera)
        flat = flatness < FLATNESS
        views.append(View(path.name, pose, camera[flat], normals[flat]))
    if not views:
        raise ValueError(f"촬영 파일이 없습니다: {folder}")
    return views, frames, scan


def to_base(view, matrix):
    pose = view.pose @ matrix
    return view.points @ pose[:3, :3].T + pose[:3, 3], view.normals @ pose[:3, :3].T


class Problem:
    """세션별 시점 목록. 대응점은 현재 보정으로 찾고, 찾은 뒤에는 고정한다."""

    def __init__(self, sessions, support_z, seed=0):
        self.sessions, self.support = sessions, support_z
        self.rng = np.random.default_rng(seed)

    def parts(self, base):
        table = np.abs(base[:, 2] - self.support) < TABLE_BAND_M
        return table, base[:, 2] > self.support + PRODUCT_ABOVE_M

    def associate(self, matrix, distance):
        pose_a, cam_a, pose_b, cam_b, normal_b = [], [], [], [], []
        table_pose, table_cam = [], []
        for views in self.sessions:
            seen = [to_base(v, matrix) for v in views]
            products = [np.flatnonzero(self.parts(b)[1]) for b, _ in seen]
            trees = [
                cKDTree(b[i]) if len(i) else None for (b, _), i in zip(seen, products)
            ]
            for i, view in enumerate(views):
                base, normals = seen[i]
                table = np.flatnonzero(
                    self.parts(base)[0] & (np.abs(normals[:, 2]) > 0.95)
                )
                if len(table) > TABLE_SAMPLES:
                    table = self.rng.choice(table, TABLE_SAMPLES, replace=False)
                table_pose += [view.pose] * len(table)
                table_cam.append(view.points[table])
                for j, other in enumerate(views):
                    if i == j or trees[j] is None or not len(products[i]):
                        continue
                    found, near = trees[j].query(
                        base[products[i]], distance_upper_bound=distance
                    )
                    ok = np.isfinite(found)
                    a, b = products[i][ok], products[j][near[ok]]
                    agree = (
                        np.einsum("ni,ni->n", normals[a], seen[j][1][b]) > NORMAL_AGREE
                    )
                    a, b = a[agree], b[agree]
                    if len(a) < 30:
                        continue
                    if len(a) > PAIR_SAMPLES:
                        pick = self.rng.choice(len(a), PAIR_SAMPLES, replace=False)
                        a, b = a[pick], b[pick]
                    pose_a += [view.pose] * len(a)
                    pose_b += [other.pose] * len(b)
                    cam_a.append(view.points[a])
                    cam_b.append(other.points[b])
                    normal_b.append(other.normals[b])
        stack = lambda rows: np.concatenate(rows) if rows else np.zeros((0, 3))
        poses = lambda rows: np.asarray(rows).reshape(-1, 4, 4)
        return dict(
            pose_a=poses(pose_a),
            cam_a=stack(cam_a),
            pose_b=poses(pose_b),
            cam_b=stack(cam_b),
            normal_b=stack(normal_b),
            table_pose=poses(table_pose),
            table_cam=stack(table_cam),
        )

    @staticmethod
    def residuals(x, pairs, prior):
        matrix = correction_matrix(x[:6])

        def move(poses, points, translate=True):
            full = poses @ matrix
            moved = np.einsum("nij,nj->ni", full[:, :3, :3], points)
            return moved + full[:, :3, 3] if translate else moved

        a = move(pairs["pose_a"], pairs["cam_a"])
        b = move(pairs["pose_b"], pairs["cam_b"])
        normal = move(pairs["pose_b"], pairs["normal_b"], translate=False)
        surface = np.einsum("ni,ni->n", a - b, normal)
        tilt = np.array([x[6], x[7], 1.0])
        table = move(pairs["table_pose"], pairs["table_cam"]) @ (
            tilt / np.linalg.norm(tilt)
        )
        return np.concatenate(
            [surface, table - x[8], prior * np.r_[x[:3] * LEVER_M, x[3:6]] / PRIOR_M]
        )

    def solve(self, x=None):
        if x is None:
            x = np.zeros(9)
            x[8] = self.support
        for distance in DISTANCES_M:
            pairs = self.associate(correction_matrix(x[:6]), distance)
            count = len(pairs["cam_a"]) + len(pairs["table_cam"])
            if len(pairs["cam_a"]) < 500:
                raise ValueError("시점끼리 겹치는 상품 표면이 부족합니다.")
            x = least_squares(
                self.residuals,
                x,
                args=(pairs, np.sqrt(count) * PRIOR_WEIGHT),
                loss="soft_l1",
                f_scale=LOSS_SCALE_M,
            ).x
        return x


def consistency(views, matrix, support_z):
    """상품 점과 다른 시점 표면 사이의 거리(mm): 전체 중앙값, 90%, 시점별 중앙값."""
    seen = [to_base(v, matrix) for v in views]
    product = [b[:, 2] > support_z + PRODUCT_ABOVE_M for b, _ in seen]
    every, per_view, heights = [], {}, []
    for i, view in enumerate(views):
        base = seen[i][0]
        table = np.abs(base[:, 2] - support_z) < TABLE_BAND_M
        if table.any():
            heights.append(float(np.median(base[table, 2])))
        others = [j for j in range(len(views)) if j != i and product[j].any()]
        if not product[i].any() or not others:
            continue
        points = np.concatenate([seen[j][0][product[j]] for j in others])
        normals = np.concatenate([seen[j][1][product[j]] for j in others])
        found, near = cKDTree(points).query(
            base[product[i]], distance_upper_bound=SCORE_DISTANCE_M
        )
        ok = np.isfinite(found)
        if not ok.any():
            continue
        gap = (
            np.abs(
                np.einsum(
                    "ni,ni->n",
                    base[product[i]][ok] - points[near[ok]],
                    normals[near[ok]],
                )
            )
            * 1000
        )
        every.append(gap)
        per_view[view.name] = float(np.median(gap))
    if not every:
        raise ValueError("시점끼리 겹치는 상품 표면이 없습니다.")
    gaps = np.concatenate(every)
    return {
        "median_mm": float(np.median(gaps)),
        "p90_mm": float(np.percentile(gaps, 90)),
        "table_range_mm": float(np.ptp(heights) * 1000) if heights else None,
        "per_view_median_mm": per_view,
    }


def difference(a, b):
    delta = np.linalg.inv(a) @ b
    angle = np.rad2deg(np.linalg.norm(Rotation.from_matrix(delta[:3, :3]).as_rotvec()))
    return float(np.linalg.norm(delta[:3, 3])), float(angle)


def estimate(sessions, support_z):
    total = sum(len(views) for views in sessions)
    if total < MIN_VIEWS:
        raise ValueError(f"보정 추정에는 최소 {MIN_VIEWS}개 촬영이 필요합니다.")
    x = Problem(sessions, support_z).solve()
    matrix = correction_matrix(x[:6])
    shift = float(np.linalg.norm(x[3:6]))
    angle = float(np.rad2deg(np.linalg.norm(x[:3])))
    if shift > MAX_SHIFT_M or angle > MAX_ROTATION_DEG:
        raise ValueError(
            f"보정량이 너무 큽니다 ({shift * 1000:.1f} mm, {angle:.2f}°). "
            "TF 연결과 프레임 이름을 확인하세요."
        )
    # 짝수와 홀수 시점으로 따로 구해 서로의 시점에 써 본다. 궤도 촬영에서는 보정값 자체가
    # 모양과 무관한 방향(상품 축 회전, 위아래)으로 갈릴 수 있으므로 값이 아니라 결과를 본다.
    halves = [[views[start::2] for views in sessions] for start in (0, 1)]
    fitted = [
        correction_matrix(Problem(part, support_z).solve(x.copy())[:6])
        for part in halves
    ]
    heldout = []
    for own in (0, 1):
        for views in halves[own]:
            if len(views) < 2:
                continue
            direct = consistency(views, fitted[own], support_z)
            other = consistency(views, fitted[1 - own], support_z)
            heldout.append(
                [
                    other["median_mm"] - direct["median_mm"],
                    other["p90_mm"] - direct["p90_mm"],
                ]
            )
    if not heldout:
        raise ValueError("교차 검증할 시점이 부족합니다.")
    worse_median, worse_p90 = np.max(heldout, axis=0)
    if worse_median > MAX_HELDOUT_MEDIAN_MM or worse_p90 > MAX_HELDOUT_P90_MM:
        raise ValueError(
            "보정값이 불안정합니다. 시점을 반씩 나눠 구한 보정을 다른 절반에 쓰면 표면 차이가 "
            f"중앙값 {worse_median:.2f} mm, 90% {worse_p90:.2f} mm 더 큽니다. "
            "다양한 방향에서 찍은 촬영이 필요합니다."
        )
    split_m, split_deg = difference(*fitted)
    tilt = np.rad2deg(np.arctan(x[6:8]))
    return matrix, {
        "shift_mm": (x[3:6] * 1000).tolist(),
        "rotation_deg": np.rad2deg(x[:3]).tolist(),
        "heldout_worse_median_mm": float(worse_median),
        "heldout_worse_p90_mm": float(worse_p90),
        # 값의 차이는 참고용이다. 모양과 무관한 방향이 섞여 있다.
        "split_half_mm": split_m * 1000,
        "split_half_deg": split_deg,
        "table": {"tilt_deg": tilt.tolist(), "height_mm": float(x[8] * 1000)},
    }


def check(views, matrix, support_z, name):
    before = consistency(views, np.eye(4), support_z)
    after = consistency(views, matrix, support_z)
    print(
        f"{name}: 시점 간 표면 차이 중앙값 {before['median_mm']:.2f} → "
        f"{after['median_mm']:.2f} mm, 90% {before['p90_mm']:.2f} → {after['p90_mm']:.2f} mm"
    )
    if after["median_mm"] >= before["median_mm"] or after["p90_mm"] >= before["p90_mm"]:
        raise ValueError(f"{name}: 보정 후 시점 간 표면 차이가 줄지 않았습니다.")
    worst = sorted(after["per_view_median_mm"].items(), key=lambda row: -row[1])[:3]
    return {
        "before": {k: v for k, v in before.items() if k != "per_view_median_mm"},
        "after": {k: v for k, v in after.items() if k != "per_view_median_mm"},
        "worst_views": [{"file": f, "median_mm": v} for f, v in worst],
    }


def build(fit_folders, validate_folders=(), remove_robot=False, robot_padding_m=None):
    groups = []
    for role, folders in (("fit", fit_folders), ("validation", validate_folders)):
        for folder in folders:
            views, frames, scan = read_session(folder, remove_robot, robot_padding_m)
            groups.append((Path(folder), role, views, frames, scan))
    if not any(role == "fit" for _, role, *_ in groups):
        raise ValueError("보정을 추정할 세션이 없습니다.")
    frames = {frame for group in groups for frame in group[3]}
    if len(frames) != 1:
        raise ValueError("카메라 프레임이 다른 촬영이 섞여 있습니다.")
    supports = {float(group[4]["support_z_m"]) for group in groups}
    if len(supports) != 1:
        raise ValueError("support_z_m이 다른 세션이 섞여 있습니다.")
    support = supports.pop()
    names = [view.name for group in groups for view in group[2]]
    if len(names) != len(set(names)):
        raise ValueError("같은 촬영 파일이 두 번 들어 있습니다.")
    fit = [views for _, role, views, _, _ in groups if role == "fit"]
    matrix, quality = estimate(fit, support)
    sessions = []
    for folder, role, views, _, _ in groups:
        result = check(views, matrix, support, folder.name)
        files = [view.name for view in views]
        sessions.append({"name": folder.name, "role": role, "files": files, **result})
    return {
        "format": 1,
        "kind": "camera_correction",
        "method": "view_consistency",
        "note": "corrected base_from_camera = saved base_from_camera @ matrix. "
        "Temporary; not a hand-eye calibration. Not for robot motion.",
        "camera_frame": frames.pop(),
        "matrix": matrix.tolist(),
        **quality,
        "sessions": sessions,
        "robot_removed": remove_robot,
        "robot_padding_mm": (
            robot_padding_m * 1000 if robot_padding_m is not None else None
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--session",
        action="append",
        required=True,
        help="보정을 추정할 세션 폴더. 정방향과 뒤집은 세션을 함께 줄 수 있다",
    )
    parser.add_argument(
        "--validate", nargs="*", default=[], help="추정에 쓰지 않고 검증만 할 세션 폴더"
    )
    parser.add_argument("--output", required=True, help="새 보정 JSON (덮어쓰기 금지)")
    parser.add_argument(
        "--remove-robot",
        action="store_true",
        help="저장된 로봇 형상을 먼저 지운다 (로봇 형상을 저장한 촬영만)",
    )
    parser.add_argument(
        "--robot-padding-mm", type=float, help="로봇 제거 여유, 0~50 mm"
    )
    args = parser.parse_args(argv)
    if args.robot_padding_mm is not None:
        if not args.remove_robot or not 0 <= args.robot_padding_mm <= 50:
            parser.error(
                "--robot-padding-mm은 --remove-robot과 함께 0~50 mm로 지정하세요."
            )
    padding = (
        args.robot_padding_mm / 1000 if args.robot_padding_mm is not None else None
    )
    try:
        result = build(args.session, args.validate, args.remove_robot, padding)
        with Path(args.output).open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    print("이동(mm):", [round(v, 2) for v in result["shift_mm"]])
    print("회전(deg):", [round(v, 3) for v in result["rotation_deg"]])
    print(
        "교차 검증(다른 절반의 보정을 쓸 때 더 커지는 표면 차이): 중앙값 "
        f"{result['heldout_worse_median_mm']:.2f} mm, 90% {result['heldout_worse_p90_mm']:.2f} mm"
    )
    print(f"보정 저장: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
