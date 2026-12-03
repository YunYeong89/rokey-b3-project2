"""저장된 촬영의 테이블 평면으로 카메라 장착 TF 오차를 추정한다.

로봇을 움직이지 않고 촬영 파일도 바꾸지 않는다. 정식 hand-eye 캘리브레이션을
대신하지 않으며, 기존 촬영을 살리기 위한 임시 보정이다.
"""

import argparse
import json
from pathlib import Path
import sys

MIN_VIEWS = 8
MAX_RANGE_M = 0.003
MAX_SHIFT_M = 0.03
MAX_ROTATION_DEG = 3.0
MAX_STD_M = 0.003
MAX_STD_DEG = 0.2
# 기울기(rad)를 길이 잔차로 바꾸는 거리: 카메라와 테이블 사이의 대략적인 거리
LEVER_M = 0.4


def read_planes(folder, remove_robot=False, robot_padding_m=None):
    """촬영별 테이블 평면을 카메라 좌표의 (법선, 평면 위의 점)으로 읽는다."""
    import numpy as np

    from .session import validate_transform
    from .table import find_table_plane

    folder = Path(folder)
    scan = json.loads((folder / "session.json").read_text())["scan"]
    xy = (np.asarray(scan["roi_min_m"][:2]) + scan["roi_max_m"][:2]) / 2
    planes, names, frames = [], [], set()
    for path in sorted(folder.glob("view-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            pose = validate_transform(data["base_from_camera"])
            points = np.asarray(data["points_camera_m"], dtype=float)
            frames.add(str(data["camera_frame"]))
            snapshot = None
            if remove_robot:
                from .robot_filter import read_snapshot
                snapshot = read_snapshot(data, scan["base_frame"], int(data["stamp_ns"]))
        points = points @ pose[:3, :3].T + pose[:3, 3]
        points = points[np.isfinite(points).all(axis=1)]
        if snapshot is not None:
            from .robot_filter import remove_robot as remove
            points = remove(points, snapshot, robot_padding_m)
        normal, offset, _ = find_table_plane(points, scan, 0.003, 0.05)
        anchor = np.r_[xy, -(normal[:2] @ xy + offset) / normal[2]]
        inverse = pose[:3, :3].T
        planes.append((pose, inverse @ normal, inverse @ (anchor - pose[:3, 3])))
        names.append(path.name)
    if not planes:
        raise ValueError(f"촬영 파일이 없습니다: {folder}")
    return planes, names, frames


def correction_matrix(x):
    import numpy as np
    from scipy.spatial.transform import Rotation

    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    matrix[:3, 3] = x[3:6]
    return matrix


def residuals(x, planes):
    """x = 회전(3), 이동(3), 테이블 기울기(2), 테이블 높이(1)."""
    import numpy as np

    matrix = correction_matrix(x)
    table = np.array([x[6], x[7], 1.0])
    table /= np.linalg.norm(table)
    rows = []
    for pose, normal, point in planes:
        fixed = pose @ matrix
        tilt = fixed[:3, :3] @ normal - table
        height = table @ (fixed[:3, :3] @ point + fixed[:3, 3]) - x[8]
        rows.append([*(tilt[:2] * LEVER_M), height])
    return np.asarray(rows).ravel()


def solve(planes):
    import numpy as np
    from scipy.optimize import least_squares

    return least_squares(
        residuals, np.zeros(9), args=(planes,), loss="soft_l1", f_scale=0.002
    )


def heights(planes, matrix):
    """촬영별 테이블 높이. 같은 테이블이므로 편차가 곧 자세 오차이다."""
    import numpy as np

    out = []
    for pose, normal, point in planes:
        fixed = pose @ matrix
        n, p = fixed[:3, :3] @ normal, fixed[:3, :3] @ point + fixed[:3, 3]
        out.append((n, p))
    xy = np.median([p[:2] for _, p in out], axis=0)
    return np.array([p[2] + n[:2] @ (p[:2] - xy) / n[2] for n, p in out])


def estimate(planes):
    import numpy as np

    if len(planes) < MIN_VIEWS:
        raise ValueError(f"보정 추정에는 최소 {MIN_VIEWS}개 촬영이 필요합니다.")
    x = solve(planes).x
    matrix = correction_matrix(x)
    shift = float(np.linalg.norm(x[3:6]))
    angle = float(np.rad2deg(np.linalg.norm(x[:3])))
    if shift > MAX_SHIFT_M or angle > MAX_ROTATION_DEG:
        raise ValueError(
            f"보정량이 너무 큽니다 ({shift * 1000:.1f} mm, {angle:.2f}°). "
            "TF 연결과 프레임 이름을 확인하세요."
        )
    # 촬영을 다시 뽑아 추정값이 흔들리는 정도를 본다. 카메라 방향이 단조로우면 커진다.
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(40):
        chosen = rng.choice(len(planes), len(planes))
        samples.append(solve([planes[i] for i in chosen]).x[:6])
    std = np.std(samples, axis=0)
    std_deg, std_m = np.rad2deg(std[:3]), std[3:]
    if std_deg.max() > MAX_STD_DEG or std_m.max() > MAX_STD_M:
        raise ValueError(
            "보정값이 불안정합니다. 다양한 방향과 기울기의 촬영이 필요합니다 "
            f"(표준편차 {std_m.max() * 1000:.1f} mm, {std_deg.max():.2f}°)."
        )
    return matrix, {
        "shift_mm": (x[3:6] * 1000).tolist(),
        "rotation_deg": np.rad2deg(x[:3]).tolist(),
        "bootstrap_std_mm": (std_m * 1000).tolist(),
        "bootstrap_std_deg": std_deg.tolist(),
    }


def check(planes, matrix, name):
    import numpy as np

    before = float(np.ptp(heights(planes, np.eye(4))))
    after = float(np.ptp(heights(planes, matrix)))
    print(f"{name}: 테이블 높이 편차 {before * 1000:.1f} → {after * 1000:.1f} mm")
    if after > MAX_RANGE_M or after >= before:
        raise ValueError(
            f"{name}: 보정 후에도 테이블 높이 편차가 기준"
            f"({MAX_RANGE_M * 1000:.0f} mm)을 넘거나 나아지지 않았습니다."
        )
    return {"before_range_mm": before * 1000, "after_range_mm": after * 1000}


def build(fit_folder, validate_folders, remove_robot=False, robot_padding_m=None):
    planes, names, frames = read_planes(fit_folder, remove_robot, robot_padding_m)
    matrix, quality = estimate(planes)
    sessions = []
    groups = [(Path(fit_folder), planes, names, frames, "fit")]
    for folder in validate_folders:
        groups.append((Path(folder), *read_planes(folder, remove_robot, robot_padding_m), "validation"))
    if {frame for group in groups for frame in group[3]} != set(list(frames)[:1]):
        raise ValueError("카메라 프레임이 다른 촬영이 섞여 있습니다.")
    for folder, group, files, _, role in groups:
        result = check(group, matrix, folder.name)
        sessions.append({"name": folder.name, "role": role, "files": files, **result})
    return {
        "format": 1,
        "kind": "camera_correction",
        "note": "corrected base_from_camera = saved base_from_camera @ matrix. "
        "Temporary; not a hand-eye calibration. Not for robot motion.",
        "camera_frame": next(iter(frames)),
        "matrix": matrix.tolist(),
        **quality,
        "sessions": sessions,
        "robot_removed": remove_robot,
        "robot_padding_mm": robot_padding_m * 1000 if robot_padding_m is not None else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="보정을 추정할 세션 폴더")
    parser.add_argument(
        "--validate",
        nargs="*",
        default=[],
        help="추정에 쓰지 않고 검증만 할 세션 폴더",
    )
    parser.add_argument("--output", required=True, help="새 보정 JSON (덮어쓰기 금지)")
    parser.add_argument("--remove-robot", action="store_true",
                        help="테이블 추정 전 저장된 로봇 형상 제거 (새 촬영만)")
    parser.add_argument("--robot-padding-mm", type=float, help="로봇 제거 여유, 0~50 mm")
    args = parser.parse_args(argv)
    if args.robot_padding_mm is not None:
        if not args.remove_robot or not 0 <= args.robot_padding_mm <= 50:
            parser.error("--robot-padding-mm은 --remove-robot과 함께 0~50 mm로 지정하세요.")
    try:
        result = build(args.session, args.validate, args.remove_robot,
                       args.robot_padding_mm / 1000 if args.robot_padding_mm is not None else None)
        with Path(args.output).open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, KeyError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    print("이동(mm):", [round(v, 2) for v in result["shift_mm"]])
    print("회전(deg):", [round(v, 3) for v in result["rotation_deg"]])
    print(f"보정 저장: {args.output}")
    return 0
