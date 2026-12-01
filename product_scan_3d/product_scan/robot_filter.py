"""URDF collision self-filter. Only reads geometry and TF; never controls a robot.

Each collision mesh is approximated by its convex hull, not one hull of the arm.
Snapshots embed geometry and BASE poses so offline filtering needs neither ROS nor
the original mesh files. Filtering precedes table fitting/alignment.
"""

from pathlib import Path
import hashlib
import json
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .session import validate_transform


def _numbers(text, count):
    values = np.fromstring(text or "", sep=" ")
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"Expected {count} finite geometry coordinates")
    return values


def _origin(element):
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = _numbers(element.get("xyz", "0 0 0"), 3)
        matrix[:3, :3] = Rotation.from_euler(
            "xyz", _numbers(element.get("rpy", "0 0 0"), 3)
        ).as_matrix()
    return matrix


def _mesh_path(filename, folder):
    if filename.startswith("package://"):
        from ament_index_python.packages import get_package_share_directory

        package, relative = filename[len("package://"):].split("/", 1)
        return Path(get_package_share_directory(package)) / relative
    path = Path(filename.removeprefix("file://")).expanduser()
    return path if path.is_absolute() else folder / path


def _stl_vertices(path):
    data = path.read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + count * 50:
            triangles = np.frombuffer(data, dtype=np.dtype([
                ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")
            ]), offset=84, count=count)
            return triangles["vertices"].reshape(-1, 3).astype(float)
    rows = [line.split()[1:] for line in data.decode("ascii").splitlines()
            if line.strip().startswith("vertex ")]
    return np.asarray(rows, dtype=float).reshape(-1, 3)


def _dae_vertices(path):
    """Read static COLLADA geometry with scene transforms (M0609 collision DAE).

    Animated/instanced-node models are rejected rather than silently masking the
    wrong space. Mesh coordinates use the DAE scene's native units; URDF scale is
    applied by the caller, matching this robot's mm collision resources.
    """
    root = ET.parse(path).getroot()
    ns = {"c": root.tag.split("}")[0].lstrip("{")}
    if root.findall(".//c:controller", ns) or root.findall(".//c:instance_node", ns):
        raise ValueError(f"Unsupported animated/instanced COLLADA: {path}")
    unit = root.find("c:asset/c:unit", ns)
    if unit is not None and float(unit.get("meter", "1")) != 1.0:
        raise ValueError(f"DAE must use native meter=1 with URDF mesh scale: {path}")
    geometries = {}
    for geo in root.findall("c:library_geometries/c:geometry", ns):
        mesh = geo.find("c:mesh", ns)
        if mesh is None:
            raise ValueError(f"Only static polygon DAE meshes are supported: {path}")
        sources = {s.get("id"): s for s in mesh.findall("c:source", ns)}
        arrays = []
        for item in mesh.findall("c:vertices/c:input", ns):
            if item.get("semantic") != "POSITION":
                continue
            source = sources[item.get("source").removeprefix("#")]
            accessor = source.find("c:technique_common/c:accessor", ns)
            floats = {a.get("id"): a for a in source.findall("c:float_array", ns)}
            a = floats[accessor.get("source").removeprefix("#")]
            data = np.fromstring(a.text or "", sep=" ")
            stride, count = int(accessor.get("stride", "1")), int(accessor.get("count"))
            offset = int(accessor.get("offset", "0"))
            if stride < 3 or len(data) < offset + count * stride:
                raise ValueError(f"Invalid COLLADA vertex accessor: {path}")
            arrays.append(data[offset:offset + count * stride].reshape(count, stride)[:, :3])
        if not arrays:
            raise ValueError(f"No COLLADA position vertices: {path}")
        geometries[geo.get("id")] = np.concatenate(arrays)
    scene_ref = root.find("c:scene/c:instance_visual_scene", ns)
    if scene_ref is None:
        raise ValueError(f"COLLADA has no active scene: {path}")
    scenes = {s.get("id"): s for s in root.findall("c:library_visual_scenes/c:visual_scene", ns)}
    scene = scenes[scene_ref.get("url").removeprefix("#")]
    vertices = []

    def visit(node, parent):
        matrix = np.eye(4)
        for child in node:
            tag = child.tag.split("}")[-1]
            part = np.eye(4)
            if tag == "matrix":
                part = _numbers(child.text, 16).reshape(4, 4)
                if not np.allclose(part[3], [0, 0, 0, 1]):
                    raise ValueError(f"Invalid COLLADA affine matrix: {path}")
            elif tag == "translate":
                part[:3, 3] = _numbers(child.text, 3)
            elif tag == "scale":
                part[:3, :3] = np.diag(_numbers(child.text, 3))
            elif tag == "rotate":
                axis_angle = _numbers(child.text, 4)
                length = np.linalg.norm(axis_angle[:3])
                if length == 0:
                    raise ValueError(f"Invalid COLLADA rotation axis: {path}")
                part[:3, :3] = Rotation.from_rotvec(
                    axis_angle[:3] / length * np.deg2rad(axis_angle[3])
                ).as_matrix()
            elif tag in ("lookat", "skew"):
                raise ValueError(f"Unsupported COLLADA transform {tag}: {path}")
            else:
                continue
            matrix = matrix @ part
        matrix = parent @ matrix
        for instance in node.findall("c:instance_geometry", ns):
            v = geometries[instance.get("url").removeprefix("#")]
            vertices.append(v @ matrix[:3, :3].T + matrix[:3, 3])
        for child in node.findall("c:node", ns):
            visit(child, matrix)

    for node in scene.findall("c:node", ns):
        visit(node, np.eye(4))
    if not vertices:
        raise ValueError(f"No instantiated COLLADA meshes: {path}")
    return np.concatenate(vertices)


def _geometry(element, folder):
    if element is None or len(element) != 1:
        raise ValueError("Each URDF collision must contain one geometry")
    shape = element[0]
    kind = shape.tag
    if kind == "box":
        size = _numbers(shape.get("size"), 3)
        if np.any(size <= 0):
            raise ValueError("Robot box dimensions must be positive")
        return {"kind": kind, "size": size.tolist()}
    if kind in ("sphere", "cylinder"):
        radius = float(shape.get("radius"))
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Robot radius must be positive")
        result = {"kind": kind, "radius": radius}
        if kind == "cylinder":
            length = float(shape.get("length"))
            if not np.isfinite(length) or length <= 0:
                raise ValueError("Robot cylinder length must be positive")
            result["length"] = length
        return result
    if kind != "mesh":
        raise ValueError(f"Unsupported URDF collision geometry: {kind}")
    path = _mesh_path(shape.get("filename", ""), folder)
    scale = _numbers(shape.get("scale", "1 1 1"), 3)
    if np.any(scale == 0):
        raise ValueError("Robot mesh scale cannot be zero")
    if path.suffix.lower() == ".stl":
        vertices = _stl_vertices(path)
    elif path.suffix.lower() == ".dae":
        vertices = _dae_vertices(path)
    else:
        raise ValueError(f"Robot mesh must be STL or static DAE: {path}")
    vertices = vertices * scale
    if len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError(f"Invalid robot collision vertices: {path}")
    try:
        hull = ConvexHull(vertices)
    except QhullError as exc:
        raise ValueError(f"Robot collision mesh is not a 3D volume: {path}") from exc
    return {"kind": "hull", "equations": hull.equations.tolist(),
            "bounds": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()]}


class RobotModel:
    def __init__(self, path, padding_m=0.005):
        path = Path(path).expanduser()
        if not np.isfinite(padding_m) or not 0 <= padding_m <= 0.05:
            raise ValueError("Robot padding must be between 0 and 50 mm")
        content = path.read_bytes()
        try:
            root = ET.fromstring(content)
        except ET.ParseError as exc:
            raise ValueError(f"Invalid URDF XML: {path}") from exc
        if root.tag != "robot" or any("xacro" in node.tag for node in root.iter()):
            raise ValueError("Use an expanded URDF; run xacro first")
        self.shapes = []
        for link in root.findall("link"):
            for collision in link.findall("collision"):
                self.shapes.append((link.get("name"), _origin(collision.find("origin")),
                                    _geometry(collision.find("geometry"), path.parent)))
        if not self.shapes or any(not link for link, _, _ in self.shapes):
            raise ValueError("URDF has no named collision links")
        self.links = sorted({link for link, _, _ in self.shapes})
        self.padding_m = float(padding_m)
        self.digest = hashlib.sha256(content).hexdigest()

    def snapshot(self, base_frame, stamp_ns, lookup):
        """lookup(link) must return BASE<-link at the cloud's exact timestamp."""
        poses = {link: validate_transform(lookup(link)) for link in self.links}
        return {"format": 1, "base_frame": base_frame, "stamp_ns": int(stamp_ns),
                "urdf_sha256": self.digest, "padding_m": self.padding_m,
                "shapes": [{"link": link, "base_from_shape": (poses[link] @ origin).tolist(),
                            "geometry": geometry} for link, origin, geometry in self.shapes]}


def read_snapshot(view, base_frame, stamp_ns, required=True):
    if "robot_snapshot_json" not in view:
        if required:
            raise ValueError("로봇 형상/링크 TF가 없는 기존 촬영입니다. "
                             "capture --robot-urdf로 새 세션을 촬영하세요.")
        return None
    snapshot = json.loads(str(view["robot_snapshot_json"]))
    if (snapshot.get("format") != 1 or snapshot.get("base_frame") != base_frame
            or snapshot.get("stamp_ns") != int(stamp_ns)):
        raise ValueError("Robot snapshot frame/timestamp does not match this capture")
    return snapshot


def keep_mask(points, snapshot, padding_m=None):
    """True for points outside every padded collision shape, in snapshot BASE."""
    points = np.asarray(points, dtype=float)
    padding = snapshot["padding_m"] if padding_m is None else padding_m
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Robot filter expects Nx3 BASE points")
    if not np.isfinite(padding) or not 0 <= padding <= 0.05:
        raise ValueError("Robot padding must be between 0 and 50 mm")
    if not snapshot.get("shapes"):
        raise ValueError("Robot snapshot has no collision shapes")
    keep = np.isfinite(points).all(axis=1)
    for shape in snapshot["shapes"]:
        tf = validate_transform(shape["base_from_shape"])
        geometry = shape["geometry"]
        kind = geometry["kind"]
        index = np.flatnonzero(keep)
        local = (points[index] - tf[:3, 3]) @ tf[:3, :3]
        if kind == "box":
            half = np.asarray(geometry["size"]) / 2
            inside = np.linalg.norm(np.maximum(np.abs(local) - half, 0), axis=1) <= padding
        elif kind == "sphere":
            inside = np.linalg.norm(local, axis=1) <= geometry["radius"] + padding
        elif kind == "cylinder":
            radial = np.maximum(np.linalg.norm(local[:, :2], axis=1) - geometry["radius"], 0)
            axial = np.maximum(np.abs(local[:, 2]) - geometry["length"] / 2, 0)
            inside = np.hypot(radial, axial) <= padding
        elif kind == "hull":
            equations = np.asarray(geometry["equations"], dtype=float)
            bounds = np.asarray(geometry["bounds"], dtype=float)
            if (equations.ndim != 2 or equations.shape[1] != 4 or len(equations) < 4
                    or bounds.shape != (2, 3) or not np.isfinite(equations).all()
                    or not np.isfinite(bounds).all()):
                raise ValueError("Invalid robot convex hull snapshot")
            inside = np.zeros(len(local), dtype=bool)
            candidates = np.flatnonzero(((local >= bounds[0] - padding)
                                          & (local <= bounds[1] + padding)).all(axis=1))
            for chunk in np.array_split(candidates, max(1, (len(candidates) + 2047) // 2048)):
                inside[chunk] = (local[chunk] @ equations[:, :3].T
                                 + equations[:, 3] <= padding + 1e-10).all(axis=1)
        else:
            raise ValueError(f"Unknown saved robot geometry: {kind}")
        keep[index[inside]] = False
    return keep


def remove_robot(points, snapshot, padding_m=None):
    return points[keep_mask(points, snapshot, padding_m)]
