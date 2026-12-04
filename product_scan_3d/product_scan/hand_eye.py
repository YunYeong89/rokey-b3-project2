"""Hand-eye calibration result -> camera correction for saved scans.

The team's hand-eye result (`T_gripper2camera.npy`, as in pickplace_LLM) is the camera
optical frame in the frame of the TCP that was active on the controller during the
calibration, in millimetres:

    base point = posx(TCP, ZYZ) @ T_gripper2camera @ camera point

Scans store `base_from_camera` from ROS TF, i.e. through the URDF camera mount, and
their points in the depth optical frame. With the hand-eye result the depth camera is

    base_from_link6 @ link6_from_tcp @ tcp_from_color @ color_from_depth

instead of `base_from_link6 @ link6_from_depth (URDF)`. The difference is one constant
matrix, written in the existing camera correction format:

    corrected base_from_camera = saved base_from_camera @ matrix

Unlike a temporary correction it is not bound to particular captures, but to the
URDF camera mount that the captures were recorded with. Nothing moves a robot and
no capture file is changed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

METHOD = "hand_eye"
FLANGE_FRAME = "link_6"  # Doosan: the posx frame when no TCP is set
COLOR_FRAME = "camera_color_optical_frame"
DEPTH_FRAME = "camera_depth_optical_frame"
# A hand-eye result far from the URDF mount means a wrong TCP, frame or unit.
MAX_SHIFT_MM = 50.0
MAX_ROTATION_DEG = 5.0


# --- small geometry ------------------------------------------------------------


def posx_matrix(values_mm_deg):
    """Doosan [x, y, z (mm), A, B, C (deg, ZYZ)] -> 4x4 in metres."""
    values = np.asarray(values_mm_deg, float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("A TCP needs six finite values: x y z (mm) A B C (deg)")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("ZYZ", values[3:], degrees=True).as_matrix()
    matrix[:3, 3] = values[:3] / 1000
    return matrix


def rigid(matrix, name):
    matrix = np.asarray(matrix, float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or np.linalg.det(rotation) < 0.999
    ):
        raise ValueError(f"{name} is not a rotation and a translation")
    return matrix


def read_matrix(path, unit="mm"):
    """tcp_from_camera in metres from a .npy (or .json/.txt with 16 numbers)."""
    path = Path(path)
    if path.suffix == ".npy":
        matrix = np.load(path, allow_pickle=False)
    elif path.suffix == ".json":
        matrix = np.asarray(json.loads(path.read_text()), float)
    else:
        matrix = np.loadtxt(path)
    matrix = rigid(np.asarray(matrix, float).reshape(4, 4), str(path))
    distance = float(np.linalg.norm(matrix[:3, 3]))
    if unit == "mm":
        if distance < 1.0:
            raise ValueError(
                f"{path}: the camera is {distance:g} from the TCP; "
                "that looks like metres. Give --unit m"
            )
        matrix[:3, 3] /= 1000
    elif unit == "m":
        if distance > 1.0:
            raise ValueError(
                f"{path}: the camera is {distance:g} m from the TCP; "
                "that looks like millimetres. Give --unit mm"
            )
    else:
        raise ValueError("unit must be mm or m")
    return matrix


def urdf_transform(urdf, parent, child):
    """parent_from_child through fixed joints only; a moving joint is refused."""
    root = ET.parse(urdf).getroot()
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    matrix, link, seen = np.eye(4), child, set()
    while link != parent:
        if link not in joints or link in seen:
            raise ValueError(f"{child} is not below {parent} in {urdf}")
        seen.add(link)
        joint = joints[link]
        if joint.get("type") != "fixed":
            raise ValueError(
                f"{parent} -> {child} passes the moving joint {joint.get('name')}; "
                "the camera must be fixed to the flange frame"
            )
        origin = joint.find("origin")
        xyz = rpy = "0 0 0"
        if origin is not None:
            xyz, rpy = origin.get("xyz", xyz), origin.get("rpy", rpy)
        step = np.eye(4)
        step[:3, :3] = Rotation.from_euler(
            "xyz", [float(v) for v in rpy.split()]
        ).as_matrix()
        step[:3, 3] = [float(v) for v in xyz.split()]
        matrix = step @ matrix
        link = joint.find("parent").get("link")
    return matrix


def difference(matrix):
    """Shift (mm) and rotation (deg) of a correction matrix."""
    angle = Rotation.from_matrix(matrix[:3, :3]).magnitude()
    return float(np.linalg.norm(matrix[:3, 3]) * 1000), float(np.rad2deg(angle))


# --- the correction ----------------------------------------------------------


def correction_matrix(
    link6_from_depth, link6_from_tcp, tcp_from_color, color_from_depth
):
    """Saved (URDF) depth camera -> hand-eye depth camera."""
    return (
        np.linalg.inv(link6_from_depth)
        @ link6_from_tcp
        @ tcp_from_color
        @ color_from_depth
    )


def build(
    matrix_path,
    tcp_mm_deg,
    urdf,
    unit="mm",
    flange=FLANGE_FRAME,
    hand_eye_frame=COLOR_FRAME,
    capture_frame=DEPTH_FRAME,
    max_shift_mm=MAX_SHIFT_MM,
    max_rotation_deg=MAX_ROTATION_DEG,
):
    tcp_from_camera = read_matrix(matrix_path, unit)
    link6_from_tcp = posx_matrix(tcp_mm_deg)
    link6_from_depth = urdf_transform(urdf, flange, capture_frame)
    link6_from_color = urdf_transform(urdf, flange, hand_eye_frame)
    color_from_depth = np.linalg.inv(link6_from_color) @ link6_from_depth
    matrix = correction_matrix(
        link6_from_depth, link6_from_tcp, tcp_from_camera, color_from_depth
    )
    shift, angle = difference(matrix)
    if shift > max_shift_mm or angle > max_rotation_deg:
        raise ValueError(
            f"The hand-eye camera is {shift:.1f} mm and {angle:.2f} deg away from the "
            f"URDF camera (limit {max_shift_mm:g} mm, {max_rotation_deg:g} deg). "
            "Check the TCP, the flange frame, the camera frame and the unit"
        )
    raw = Path(matrix_path).read_bytes()
    implied_tcp = link6_from_color @ np.linalg.inv(tcp_from_camera)
    return {
        "format": 1,
        "kind": "camera_correction",
        "method": METHOD,
        "note": "corrected base_from_camera = saved base_from_camera @ matrix. "
        "From a hand-eye calibration; valid for every capture recorded with the "
        "URDF camera mount below. Not for robot motion.",
        "camera_frame": capture_frame,
        "matrix": matrix.tolist(),
        "shift_mm": (matrix[:3, 3] * 1000).tolist(),
        "rotation_deg": Rotation.from_matrix(matrix[:3, :3])
        .as_rotvec(degrees=True)
        .tolist(),
        "hand_eye": {
            "file": Path(matrix_path).name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "unit": unit,
            "camera_frame": hand_eye_frame,
            "tcp_from_camera_m": tcp_from_camera.tolist(),
            "tcp_mm_deg": [float(v) for v in tcp_mm_deg],
            "flange_frame": flange,
        },
        "urdf": {
            "file": Path(urdf).name,
            "sha256": hashlib.sha256(Path(urdf).read_bytes()).hexdigest(),
            "flange_from_capture_frame_m": link6_from_depth.tolist(),
            "color_from_depth_m": color_from_depth.tolist(),
        },
        # The TCP that the URDF mount would need for this hand-eye result: a check
        # against the controller value, not used for anything.
        "tcp_implied_by_urdf_mount_mm": (implied_tcp[:3, 3] * 1000).tolist(),
        "sessions": [],
    }


# --- check on saved scans ---------------------------------------------------------


def check_sessions(folders, matrix):
    """Table height range and surface agreement between views, before and after."""
    from . import calibration, view_registration

    rows = []
    for folder in folders:
        planes, _, frames = calibration.read_planes(folder)
        views, _, scan = view_registration.read_session(folder)
        support = float(scan["support_z_m"])
        row = {"session": str(folder), "camera_frames": sorted(frames)}
        for name, m in (("before", np.eye(4)), ("after", matrix)):
            table = calibration.heights(planes, m)
            surface = view_registration.consistency(views, m, support)
            row[name] = {
                "table_range_mm": float(np.ptp(table) * 1000),
                "surface_median_mm": surface["median_mm"],
                "surface_p90_mm": surface["p90_mm"],
            }
        rows.append(row)
    return rows


# --- command line --------------------------------------------------------------


def parser():
    result = argparse.ArgumentParser(
        prog="python -m product_scan.hand_eye",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = result.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make", help="hand-eye result -> camera correction")
    make.add_argument("--matrix", required=True, help="T_gripper2camera.npy")
    make.add_argument(
        "--tcp-mm-deg",
        type=float,
        nargs=6,
        required=True,
        metavar=("X", "Y", "Z", "A", "B", "C"),
        help="TCP active during the hand-eye calibration (controller, ZYZ)",
    )
    make.add_argument("--urdf", required=True, help="URDF the scans were recorded with")
    make.add_argument("--output", required=True, help="New correction file (.json)")
    make.add_argument("--unit", choices=("mm", "m"), default="mm")
    make.add_argument("--flange-frame", default=FLANGE_FRAME)
    make.add_argument("--hand-eye-frame", default=COLOR_FRAME)
    make.add_argument("--capture-frame", default=DEPTH_FRAME)
    make.add_argument("--max-shift-mm", type=float, default=MAX_SHIFT_MM)
    make.add_argument("--max-rotation-deg", type=float, default=MAX_ROTATION_DEG)
    check = commands.add_parser("check", help="Compare saved scans before and after")
    check.add_argument("--correction", required=True)
    check.add_argument("--session", action="append", required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "make":
            result = build(
                args.matrix,
                args.tcp_mm_deg,
                args.urdf,
                args.unit,
                args.flange_frame,
                args.hand_eye_frame,
                args.capture_frame,
                args.max_shift_mm,
                args.max_rotation_deg,
            )
            with Path(args.output).open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            shift, angle = difference(np.asarray(result["matrix"]))
            print(f"Hand-eye vs URDF camera: {shift:.1f} mm, {angle:.2f} deg")
            tcp = result["tcp_implied_by_urdf_mount_mm"]
            print(
                "TCP the URDF mount would need: "
                f"({tcp[0]:.1f}, {tcp[1]:.1f}, {tcp[2]:.1f}) mm; "
                f"given {args.tcp_mm_deg[:3]}"
            )
            print(f"Saved: {args.output}")
        else:
            from .correction import load_correction

            correction = load_correction(args.correction)
            if correction.files is not None:
                raise ValueError("check is for hand-eye corrections")
            for row in check_sessions(args.session, correction.matrix):
                b, a = row["before"], row["after"]
                print(
                    f"{row['session']}: table range {b['table_range_mm']:.1f} -> "
                    f"{a['table_range_mm']:.1f} mm, surface between views "
                    f"{b['surface_median_mm']:.2f}/{b['surface_p90_mm']:.2f} -> "
                    f"{a['surface_median_mm']:.2f}/{a['surface_p90_mm']:.2f} mm "
                    "(median/90%)"
                )
    except (OSError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
