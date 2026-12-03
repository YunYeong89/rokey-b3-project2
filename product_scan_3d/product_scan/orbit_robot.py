"""Kinematics and collision model of the arm, read from an expanded URDF.

Only geometry: this module neither uses ROS nor moves a robot. Cables, fixtures and
people are unknown to it, so a path that passes is not certified to be safe.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

from .robot_filter import _dae_vertices, _mesh_path, _origin, _stl_vertices

ARM = [f"joint_{i}" for i in range(1, 7)]
COVER_M = 0.010  # no surface point is farther than this from a sample


@dataclass(frozen=True)
class Obstacles:
    """Table plane and an upright cylinder that contains the product."""

    centre_xy: tuple
    diameter_m: float
    height_m: float
    table_z_m: float = 0.0
    table_clearance_m: float = 0.015
    object_clearance_m: float = 0.030
    self_clearance_m: float = 0.005
    # Cables, camera mount tolerance and gripper parts missing in the URDF.
    tool_padding_m: float = 0.010

    def __post_init__(self):
        values = [*self.centre_xy, *list(vars(self).values())[1:]]
        if not np.isfinite(values).all():
            raise ValueError("Obstacle values must be finite")
        if min(self.diameter_m, self.height_m) <= 0:
            raise ValueError("Product diameter and height must be positive")
        clearances = (
            self.table_clearance_m,
            self.object_clearance_m,
            self.self_clearance_m,
            self.tool_padding_m,
        )
        if min(clearances) < 0:
            raise ValueError("Clearances cannot be negative")


@dataclass
class Shape:
    link: str
    body: int  # number of arm joints that move it; 6 is the hand
    tool: bool
    vertices: np.ndarray
    samples: np.ndarray
    equations: np.ndarray
    centre: np.ndarray
    radius: float


def _cover(vertices):
    """Points on a hull surface such that every surface point is within COVER_M."""
    hull = ConvexHull(vertices)
    points = [vertices[hull.vertices]]
    stack = list(vertices[hull.simplices])
    while stack:
        triangle = stack.pop()
        centre = triangle.mean(axis=0)
        if np.linalg.norm(triangle - centre, axis=1).max() <= COVER_M:
            points.append(centre[None])
            continue
        edges = np.linalg.norm(triangle - np.roll(triangle, -1, axis=0), axis=1)
        k = int(edges.argmax())
        a, b, c = triangle[k], triangle[(k + 1) % 3], triangle[(k + 2) % 3]
        middle = (a + b) / 2
        stack += [np.array([a, middle, c]), np.array([middle, b, c])]
    return np.vstack(points), hull


def _rotation(axis, angle):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    result = np.eye(4)
    result[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    return result


def _outer_hull(vertices, directions=60):
    """Few-faced convex polytope that CONTAINS the vertices (never smaller)."""
    from scipy.spatial import HalfspaceIntersection

    grid = np.array(
        [
            [x, y, z]
            for x in (-1, 0, 1)
            for y in (-1, 0, 1)
            for z in (-1, 0, 1)
            if (x, y, z) != (0, 0, 0)
        ],
        dtype=float,
    )
    k = np.arange(directions) + 0.5  # evenly spread on the sphere
    z, turn = 1 - 2 * k / directions, np.pi * (1 + 5**0.5) * k
    r = np.sqrt(1 - z**2)
    grid = np.vstack([grid, np.c_[r * np.cos(turn), r * np.sin(turn), z]])
    grid /= np.linalg.norm(grid, axis=1)[:, None]
    offset = (vertices @ grid.T).max(axis=0)
    return HalfspaceIntersection(
        np.c_[grid, -offset], vertices[ConvexHull(vertices).vertices].mean(axis=0)
    ).intersections


class ArmModel:
    def __init__(self, path, camera_frame="camera_depth_optical_frame"):
        path = Path(path).expanduser()
        content = path.read_bytes()
        self.digest = hashlib.sha256(content).hexdigest()
        root = ET.fromstring(content)
        if any("xacro" in node.tag for node in root.iter()):
            raise ValueError("Use an expanded URDF; run xacro first")
        self.camera_frame = camera_frame
        self.joints = {}
        for joint in root.findall("joint"):
            axis = joint.find("axis")
            axis = [1, 0, 0] if axis is None else axis.get("xyz").split()
            limit, mimic = joint.find("limit"), joint.find("mimic")
            self.joints[joint.find("child").get("link")] = dict(
                name=joint.get("name"),
                kind=joint.get("type"),
                parent=joint.find("parent").get("link"),
                origin=_origin(joint.find("origin")),
                axis=np.array(axis, dtype=float),
                limit=(
                    None
                    if limit is None
                    else (float(limit.get("lower", 0)), float(limit.get("upper", 0)))
                ),
                mimic=(
                    None
                    if mimic is None
                    else (
                        mimic.get("joint"),
                        float(mimic.get("multiplier", 1)),
                        float(mimic.get("offset", 0)),
                    )
                ),
            )
        by_name = {j["name"]: (child, j) for child, j in self.joints.items()}
        if any(name not in by_name for name in ARM):
            raise ValueError("URDF has no joint_1 ... joint_6")
        if camera_frame not in self.joints:
            raise ValueError(f"URDF has no camera frame {camera_frame}")
        self.limits = np.array([by_name[name][1]["limit"] for name in ARM])
        self.arm_links = [by_name[name][0] for name in ARM]
        self._fixed, self._axis = [], []
        previous = "base_link"
        for link, name in zip(self.arm_links, ARM):
            joint = by_name[name][1]
            if joint["parent"] != previous:
                raise ValueError("Expected a serial arm starting at base_link")
            self._fixed.append(joint["origin"])
            self._axis.append(joint["axis"] / np.linalg.norm(joint["axis"]))
            previous = link
        self.camera = self._offset(camera_frame, {})[1]
        self.shapes = self._load_shapes(root, path.parent)
        self.reach = self._reach()
        self.pairs = self._pairs()

    def _offset(self, link, hand):
        """(number of arm joints before link, transform from that arm link)."""
        matrix = np.eye(4)
        while link != "base_link" and link not in self.arm_links:
            joint = self.joints[link]
            value = 0.0
            if joint["kind"] in ("revolute", "continuous"):
                source = joint["name"]
                scale = 1.0
                if joint["mimic"]:
                    source, scale, shift = joint["mimic"]
                    value = shift
                value += scale * hand.get(source, 0.0)
                matrix = _rotation(joint["axis"], value) @ matrix
            elif joint["kind"] != "fixed":
                raise ValueError(f"Unsupported joint type: {joint['name']}")
            matrix = joint["origin"] @ matrix
            link = joint["parent"]
        body = 0 if link == "base_link" else self.arm_links.index(link) + 1
        return body, matrix

    def _load_shapes(self, root, folder):
        movable = {
            j["name"]: j["limit"]
            for j in self.joints.values()
            if j["name"] not in ARM and j["kind"] == "revolute" and not j["mimic"]
        }
        shapes = []
        for link in root.findall("link"):
            name = link.get("name")
            hands = [{}]
            # The real finger opening is unknown: keep every opening collision free.
            if name not in self.arm_links and self._uses_finger(name):
                hands = [
                    {k: lo + (hi - lo) * t for k, (lo, hi) in movable.items()}
                    for t in (0, 0.25, 0.5, 0.75, 1)
                ]
            for collision in link.findall("collision"):
                element = list(collision.find("geometry"))[0]
                local = self._vertices(element, folder)
                origin = _origin(collision.find("origin"))
                placed = []
                for hand in hands:
                    body, offset = self._offset(name, hand)
                    tf = offset @ origin
                    placed.append(local @ tf[:3, :3].T + tf[:3, 3])
                vertices = np.vstack(placed)
                tool = name not in self.arm_links and name != "base_link"
                vertices = _outer_hull(vertices)
                samples, hull = _cover(vertices)
                centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
                shapes.append(
                    Shape(
                        name,
                        body,
                        tool,
                        vertices,
                        samples,
                        np.unique(hull.equations.round(10), axis=0),
                        centre,
                        np.linalg.norm(vertices - centre, axis=1).max(),
                    )
                )
        if not any(s.tool for s in shapes):
            raise ValueError("URDF has no tool geometry; use the URDF with the gripper")
        return shapes

    def _uses_finger(self, link):
        while link in self.joints and link not in self.arm_links:
            if self.joints[link]["kind"] == "revolute":
                return True
            link = self.joints[link]["parent"]
        return False

    @staticmethod
    def _vertices(element, folder):
        if element.tag == "box":
            half = np.array([float(v) for v in element.get("size").split()]) / 2
            corners = [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
            return np.array(corners) * half
        if element.tag != "mesh":
            raise ValueError(f"Unsupported collision geometry: {element.tag}")
        path = _mesh_path(element.get("filename", ""), folder)
        read = _stl_vertices if path.suffix.lower() == ".stl" else _dae_vertices
        scale = [float(v) for v in element.get("scale", "1 1 1").split()]
        return read(path) * scale

    def _reach(self):
        """Upper bounds: how far a point of each shape is from each joint axis."""
        table = []
        for shape in self.shapes:
            far = np.linalg.norm(shape.vertices, axis=1).max()
            row = np.zeros(6)
            for i in range(shape.body - 1, -1, -1):
                row[i] = far
                far += np.linalg.norm(self._fixed[i][:3, 3])
            table.append(row)
        return np.array(table)

    def _pairs(self):
        pairs = []
        for i, a in enumerate(self.shapes):
            for j, b in enumerate(self.shapes):
                low, high = sorted((a, b), key=lambda s: s.body)
                # Neighbours touch by construction; the hand never moves in itself.
                apart = high.body - low.body >= 2
                hand = high.tool and not low.tool and low.body == 5
                if i < j and (apart or hand):
                    pairs.append((i, j))
        return pairs

    def frames(self, q):
        """Poses of base_link and the six arm links."""
        result = [np.eye(4)]
        for fixed, axis, angle in zip(self._fixed, self._axis, q):
            result.append(result[-1] @ fixed @ _rotation(axis, angle))
        return result

    def camera_pose(self, q):
        return self.frames(q)[6] @ self.camera

    def solve(self, target, seeds, iterations=60):
        """Damped Newton from several seeds; returns distinct exact solutions."""
        q = np.array(seeds, dtype=float)
        n = len(q)
        for _ in range(iterations):
            origins, axes, pose = self._batch(q)
            position = target[:3, 3] - pose[:, :3, 3]
            turn = 0.5 * sum(
                np.cross(pose[:, :3, k], np.broadcast_to(target[:3, k], (n, 3)))
                for k in range(3)
            )
            error = np.concatenate([position, 0.4 * turn], axis=1)
            jacobian = np.concatenate(
                [np.cross(axes, pose[:, None, :3, 3] - origins), 0.4 * axes], axis=2
            )
            # Solves (J J^T + c I) y = e with rows of `jacobian` as joint columns.
            gram = np.swapaxes(jacobian, 1, 2) @ jacobian
            y = np.linalg.solve(gram + 1e-7 * np.eye(6), error[:, :, None])
            step = (jacobian @ y)[:, :, 0]
            q = q + np.clip(step, -0.3, 0.3)
        _, _, pose = self._batch(q)
        good = np.linalg.norm(pose[:, :3, 3] - target[:3, 3], axis=1) < 1e-4
        good &= np.abs(pose[:, :3, :3] - target[:3, :3]).max(axis=(1, 2)) < 1e-3
        return q[good]

    def _batch(self, q):
        pose = np.broadcast_to(np.eye(4), (len(q), 4, 4))
        origins, axes = [], []
        for i in range(6):
            pose = pose @ self._fixed[i]
            origins.append(pose[:, :3, 3])
            axes.append(pose[:, :3, :3] @ self._axis[i])
            x, y, z = self._axis[i]
            k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            turn = np.zeros((len(q), 4, 4))
            turn[:, 3, 3] = 1
            s, c = np.sin(q[:, i])[:, None, None], np.cos(q[:, i])[:, None, None]
            turn[:, :3, :3] = np.eye(3) + s * k + (1 - c) * (k @ k)
            pose = pose @ turn
        return np.stack(origins, 1), np.stack(axes, 1), pose @ self.camera

    def gaps(self, q, obstacles):
        """Lower bounds of all free distances beyond the clearances.

        Yields (gap, reach, what). Only joints with a non-zero `reach` can change the
        distance, by at most reach[i] per radian.
        """
        frames = self.frames(q)
        for n, shape in enumerate(self.shapes):
            if shape.body < 2:
                continue  # base and link 1 stand next to the table by design
            tf = frames[shape.body]
            pad = obstacles.tool_padding_m if shape.tool else 0.0
            z = shape.vertices @ tf[2, :3] + tf[2, 3]
            gap = z.min() - obstacles.table_z_m - obstacles.table_clearance_m - pad
            yield gap, self.reach[n], f"table/{shape.link}"
            centre = tf[:3, :3] @ shape.centre + tf[:3, 3]
            middle = obstacles.table_z_m + obstacles.height_m / 2
            around = np.hypot(obstacles.diameter_m, obstacles.height_m) / 2
            need = obstacles.object_clearance_m + pad
            far = np.linalg.norm(centre - [*obstacles.centre_xy, middle])
            gap = far - shape.radius - around - need
            if gap < 0.1:
                samples = shape.samples @ tf[:3, :3].T + tf[:3, 3]
                radial = np.hypot(*(samples[:, :2] - obstacles.centre_xy).T)
                radial = radial - obstacles.diameter_m / 2
                above = samples[:, 2] - obstacles.table_z_m - obstacles.height_m
                distance = np.where(
                    (radial > 0) & (above > 0),
                    np.hypot(radial, above),
                    np.maximum(radial, above),
                )
                gap = distance.min() - COVER_M - need
            yield gap, self.reach[n], f"product/{shape.link}"
        for i, j in self.pairs:
            a, b = self.shapes[i], self.shapes[j]
            pad = obstacles.self_clearance_m
            if a.tool or b.tool:
                pad += obstacles.tool_padding_m
            relative = np.linalg.inv(frames[b.body]) @ frames[a.body]
            centre = relative[:3, :3] @ a.centre + relative[:3, 3]
            gap = np.linalg.norm(centre - b.centre) - a.radius - b.radius - pad
            if gap < 0.05:
                gap = self._gap(a, b, relative) - pad
            low, high = (i, j) if a.body < b.body else (j, i)
            reach = self.reach[high].copy()
            reach[: self.shapes[low].body] = 0  # joints that move both alike
            yield gap, reach, f"{self.shapes[low].link}/{self.shapes[high].link}"

    def clearance(self, q, obstacles, tolerance_deg=0.0):
        """(smallest gap left after the permitted joint error, what is closest)."""
        error = np.radians(tolerance_deg)
        best, what = np.inf, "free"
        for gap, reach, name in self.gaps(q, obstacles):
            if gap - error * reach.sum() < best:
                best, what = gap - error * reach.sum(), name
        return best, what

    def blocked(self, q, obstacles, minimum_m, tolerance_deg=0.0):
        """Like clearance() < minimum_m, but stops at the first hit."""
        error = np.radians(tolerance_deg)
        return any(
            gap - error * reach.sum() < minimum_m
            for gap, reach, _ in self.gaps(q, obstacles)
        )

    @staticmethod
    def _gap(a, b, relative):
        """Lower bound of the distance of two convex shapes.

        The closest surface point has a sample within COVER_M, and the distance to a
        half space never exceeds the distance to the hull.
        """
        result = -np.inf
        for x, y, tf in ((a, b, relative), (b, a, np.linalg.inv(relative))):
            points = x.samples @ tf[:3, :3].T + tf[:3, 3]
            inside = points @ y.equations[:, :3].T + y.equations[:, 3]
            result = max(result, inside.max(axis=1).min() - COVER_M)
        return result

    def check_path(self, start, end, obstacles, minimum_m=0.002, tolerance_deg=0.0):
        """None if the straight joint path is free, else a description.

        Advances only as far as the clearance permits, so nothing between two checked
        poses is missed. `tolerance_deg` is the tracking error allowed for every joint.
        """
        start, end = np.asarray(start, float), np.asarray(end, float)
        delta, error = np.abs(end - start), np.radians(tolerance_deg)
        t = 0.0
        while True:
            ahead = 1.0
            for gap, reach, what in self.gaps(start + t * (end - start), obstacles):
                gap -= error * reach.sum()
                if gap < minimum_m:
                    return f"{what} at {t * 100:.0f}%"
                speed = float(reach @ delta)
                if speed > 0:
                    ahead = min(ahead, 0.95 * gap / speed)
            if t >= 1.0:
                return None
            t = min(t + ahead, 1.0)
