"""Plans camera poses on rings around the product and collision-free moves.

Offline: needs no ROS and moves nothing.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

from .orbit_robot import ArmModel, Obstacles

FORMAT = 1
MAX_WORKERS = 20
KEEP = 6  # poses kept per view and distance
DETOUR = 1.0  # rad, price of a detour through home
LARGE_STEP = 1.2  # rad, beyond it a move is only checked when it is wanted
SKIP = 100.0  # rad, price of leaving a view out
# Joint limits set on this robot's teach pendant (safety, global, normal), 2026-12-02.
CONTROLLER_LIMIT_DEG = (360.0, 95.0, 135.0, 360.0, 135.0, 360.0)
HOME_DEG = (0.0, -20.0, 90.0, 0.0, 110.0, 0.0)
MIN_GAP_M = 0.002
# The drive stops the robot when a joint leaves the planned line by more than this.
TRACKING_DEG = 0.15


@dataclass(frozen=True)
class OrbitSettings:
    centre_xy: tuple = (0.4, 0.0)
    product_diameter_m: float = 0.10
    product_height_m: float = 0.13
    table_z_m: float = 0.0
    # Tried in this order for every view: the hand needs more room in some poses.
    distances_m: tuple = (0.30, 0.32, 0.34, 0.38)
    elevations_deg: tuple = (60.0, 50.0, 40.0)
    views: int = 12
    look_at_height_m: float | None = None  # default: half of the product
    home_deg: tuple = HOME_DEG
    # Inside the controller's safety setting (CONTROLLER_LIMIT_DEG) by at least 2 deg.
    # J1, J4 and J6 are narrower still: spares cables, keeps the arm in front.
    joint_limit_deg: tuple = (95.0, 93.0, 133.0, 90.0, 133.0, 180.0)
    keep_wrist: bool = True  # J5 keeps the sign it has at home: no wrist flips
    table_clearance_m: float = 0.015
    object_clearance_m: float = 0.030
    self_clearance_m: float = 0.005
    tool_padding_m: float = 0.010

    def __post_init__(self):
        numbers = [
            *self.centre_xy,
            *self.distances_m,
            *self.elevations_deg,
            *self.home_deg,
            *self.joint_limit_deg,
            self.target[2],
        ]
        if not np.isfinite(numbers).all():
            raise ValueError("Orbit values must be finite")
        if len(self.centre_xy) != 2 or len(self.home_deg) != 6:
            raise ValueError("Expected 2 centre coordinates and 6 home joints")
        if len(self.joint_limit_deg) != 6 or min(self.joint_limit_deg) <= 0:
            raise ValueError("Expected 6 positive joint limits")
        if self.keep_wrist and self.home_deg[4] == 0:
            raise ValueError("keep_wrist needs a home with J5 other than 0")
        if not 4 <= self.views <= 72:
            raise ValueError("views per ring must be between 4 and 72")
        rings = self.elevations_deg
        if not rings or len(set(rings)) != len(rings):
            raise ValueError("Give at least one elevation, without duplicates")
        if min(rings) < 5 or max(rings) > 85:
            raise ValueError("Elevations must be between 5 and 85 degrees")
        if not self.distances_m or not all(0.2 <= d <= 0.6 for d in self.distances_m):
            raise ValueError("Camera distance must be between 0.2 and 0.6 m")
        self.obstacles  # validates the remaining values

    def wrist_kept(self, j5):
        return not self.keep_wrist or j5 * self.home_deg[4] > 0

    @property
    def target(self):
        height = self.look_at_height_m
        if height is None:
            height = self.product_height_m / 2
        return np.array([*self.centre_xy, self.table_z_m + height], dtype=float)

    @property
    def obstacles(self):
        return Obstacles(
            tuple(self.centre_xy),
            self.product_diameter_m,
            self.product_height_m,
            self.table_z_m,
            self.table_clearance_m,
            self.object_clearance_m,
            self.self_clearance_m,
            self.tool_padding_m,
        )


@dataclass
class Plan:
    settings: OrbitSettings
    urdf_sha256: str
    views: list = field(default_factory=list)  # elevation, azimuth, state, joints_deg
    moves: list = field(default_factory=list)  # joints_deg, view index or None

    @property
    def reached(self):
        return [v for v in self.views if v["state"] == "planned"]

    def content(self):
        return {
            "format": FORMAT,
            "settings": asdict(self.settings),
            "urdf_sha256": self.urdf_sha256,
            "views": self.views,
            "moves": self.moves,
        }

    @property
    def id(self):
        text = json.dumps(json.loads(json.dumps(self.content())), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:8]

    def save(self, path):
        with Path(path).open("x", encoding="utf-8") as stream:
            json.dump({**self.content(), "id": self.id}, stream, indent=1)


def load_plan(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"Not an orbit plan: {path}")
    values = {
        k: tuple(v) if isinstance(v, list) else v for k, v in data["settings"].items()
    }
    plan = Plan(
        OrbitSettings(**values), data["urdf_sha256"], data["views"], data["moves"]
    )
    if plan.id != data.get("id"):
        raise ValueError("The plan was changed after planning; plan again")
    return plan


def camera_pose(target, distance, elevation_deg, azimuth_deg, roll_deg=0.0):
    """BASE<-optical frame: +Z looks at the target, roll turns about that axis."""
    e, a, r = np.radians([elevation_deg, azimuth_deg, roll_deg])
    out = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    side = np.array([-np.sin(a), np.cos(a), 0])
    down = np.cross(-out, side)
    matrix = np.eye(4)
    matrix[:3, 0] = np.cos(r) * side + np.sin(r) * down
    matrix[:3, 1] = np.cos(r) * down - np.sin(r) * side
    matrix[:3, 2] = -out
    matrix[:3, 3] = target + distance * out
    return matrix


def wrap(solutions, limits):
    """Every equivalent joint vector inside the limits."""
    result = []
    for q in solutions:
        choices = [
            [
                v
                for v in np.remainder(a + np.pi, 2 * np.pi)
                - np.pi
                + 2 * np.pi * np.array([-1, 0, 1])
                if abs(v) <= m
            ]
            for a, m in zip(q, limits)
        ]
        grid = np.array(np.meshgrid(*choices)).reshape(6, -1).T
        result += list(grid)
    return result


def candidates(model, settings, elevation, azimuth, distance, rolls=24, seeds=24):
    """Collision-free joint solutions of one view, best clearance first."""
    rng = np.random.default_rng(int(elevation * 1000 + azimuth * 7 + distance * 1e6))
    limits = np.minimum(np.radians(settings.joint_limit_deg), model.limits[:, 1])
    found, reachable, blocked = [], False, {}
    for roll in np.arange(rolls) * 360 / rolls:
        pose = camera_pose(settings.target, distance, elevation, azimuth, roll)
        start = rng.uniform(-1, 1, (seeds, 6)) * [1.2, 1.0, 1.0, 3.1, 2.0, 3.1]
        start[:, 0] += np.arctan2(pose[1, 3], pose[0, 3])
        start[:, 2] += 1.4
        solved = model.solve(pose, start)
        if len(solved):
            turns = np.round(np.remainder(solved, 2 * np.pi), 2) % 6.28
            solved = solved[np.unique(turns, axis=0, return_index=True)[1]]
        for q in solved:
            same = [v for v in wrap([q], limits) if settings.wrist_kept(v[4])]
            if not same:
                continue
            reachable = True
            gap, what = model.clearance(q, settings.obstacles, TRACKING_DEG)
            if gap < MIN_GAP_M:
                blocked[what] = blocked.get(what, 0) + 1
                continue
            found += [(min(gap, 0.05), v) for v in same]
    if not found:
        reason = "unreachable"
        if reachable:
            reason = "collision " + max(blocked, key=blocked.get)
        return [], reason
    return [q for _, q in sorted(found, key=lambda item: -item[0])], "ok"


_worker = None  # planner of a worker process


def _start(planner):
    global _worker
    _worker = planner


def _layer(view):
    view = dict(view)
    picked, reason = _worker.layer(view)
    return view, picked, reason


def _free(pair):
    return _worker.free(*pair)


def _rough(job):
    """Which moves from one pose are not blocked at a few poses on the way."""
    start, ends = job
    far = np.abs(ends - start).max(axis=1) > LARGE_STEP
    # Large steps are expensive, so a route rarely asks for them.
    return [skip or _worker.rough(start, end) for skip, end in zip(far, ends)]


class Planner:
    def __init__(self, model, settings):
        self.model, self.settings = model, settings
        self.home = np.radians(settings.home_deg)
        self.checked = {}

    @staticmethod
    def key(a, b):
        return tuple(np.round(a, 6)), tuple(np.round(b, 6))

    def remember(self, a, b, free):
        # The same joint line is free in both directions.
        self.checked[self.key(a, b)] = self.checked[self.key(b, a)] = free

    def free(self, a, b):
        if self.key(a, b) not in self.checked:
            problem = self.model.check_path(
                a, b, self.settings.obstacles, MIN_GAP_M, TRACKING_DEG
            )
            self.remember(a, b, problem is None)
        return self.checked[self.key(a, b)]

    def rough(self, a, b):
        """Quick filter only: False is certain, True still needs free()."""
        for t in (0.5, 0.25, 0.75):
            q = a + t * (b - a)
            if self.model.blocked(q, self.settings.obstacles, MIN_GAP_M, TRACKING_DEG):
                return False
        return True

    def check_all(self, pairs, pool):
        """Fill the cache for many moves at once."""
        todo = [(a, b) for a, b in pairs if self.key(a, b) not in self.checked]
        for (a, b), free in zip(todo, pool.map(_free, todo, chunksize=1)):
            self.remember(a, b, free)

    def layer(self, view):
        """Clearly different poses of one view, over all distances."""
        picked, reason = [], None
        for distance in self.settings.distances_m:
            found, why = candidates(
                self.model,
                self.settings,
                view["elevation"],
                view["azimuth"],
                distance,
            )
            reason = reason or why
            kept = 0
            for q in found:
                if kept == KEEP:
                    break
                if all(np.abs(q - p).max() > np.radians(12) for p, _ in picked):
                    picked.append((q, float(distance)))
                    kept += 1
        return picked, "ok" if picked else reason

    def effort(self, a, b):
        """Joint travel in radians; a and b may be arrays of joint vectors."""
        delta = np.abs(a - b)
        return delta.max(axis=-1) + 0.3 * delta.sum(axis=-1)

    def route(self, layers, pool):
        """Cheapest sequence of one pose per layer; returns [(layer, pose, via home)].

        Moves are assumed free until a route uses them. A route with a blocked move is
        searched again without it. A layer that cannot be entered is left out.
        """
        poses = [np.array([q for q, _ in layer]) for layer in layers]
        home = [self.effort(p, self.home) for p in poses]
        direct = {}  # (layer, layer) -> table of move costs
        jobs = [(self.home, p) for p in poses]
        for p, following in zip(poses, poses[1:]):
            jobs += [(a, following) for a in p]
        seen = [np.array(ok) for ok in pool.imap(_rough, jobs, chunksize=1)]
        for n, ok in enumerate(seen[: len(poses)]):
            home[n][~ok] = np.inf
        rest = iter(seen[len(poses) :])
        for n, (p, following) in enumerate(zip(poses, poses[1:])):
            table = self.effort(p[:, None], following[None])
            table[~np.array([next(rest) for _ in p])] = np.inf
            direct[n, n + 1] = table
        while True:
            cost, back = [], []
            for n, here in enumerate(poses):
                best = home[n] + SKIP * n
                source = [None] * len(here)
                for m in range(n - 1, -1, -1):
                    if (m, n) not in direct:
                        direct[m, n] = self.effort(poses[m][:, None], here[None])
                    via = home[m][:, None] + home[n][None] + DETOUR
                    table = np.minimum(direct[m, n], via)
                    total = cost[m][:, None] + table + SKIP * (n - m - 1)
                    row = total.argmin(axis=0)
                    value = total[row, np.arange(len(here))]
                    for j in np.flatnonzero(value < best):
                        best[j] = value[j]
                        source[j] = (m, int(row[j]))
                cost.append(best)
                back.append(source)
            ends = [
                (c[j] + home[n][j] + SKIP * (len(poses) - 1 - n), n, j)
                for n, c in enumerate(cost)
                for j in [int((c + home[n]).argmin())]
            ]
            value, n, j = min(ends)
            if not np.isfinite(value):
                raise ValueError("No view can be reached on a free path")
            chain = [(n, j)]
            while back[chain[0][0]][chain[0][1]] is not None:
                chain.insert(0, back[chain[0][0]][chain[0][1]])
            route, edges, entries = [], [], set()
            for k, (n, j) in enumerate(chain):
                through = k == 0
                if k:
                    m, i = chain[k - 1]
                    detour = home[m][i] + home[n][j] + DETOUR
                    through = direct[m, n][i, j] > detour
                    if through:
                        entries |= {(m, i), (n, j)}
                    else:
                        edges.append((m, i, n, j))
                route.append((n, poses[n][j], through))
            entries |= {chain[0], chain[-1]}
            entries = sorted(entries)
            pairs = [(poses[m][i], poses[n][j]) for m, i, n, j in edges]
            pairs += [(self.home, poses[n][j]) for n, j in entries]
            self.check_all(pairs, pool)
            good = True
            for m, i, n, j in edges:
                if not self.free(poses[m][i], poses[n][j]):
                    direct[m, n][i, j] = np.inf
                    good = False
            for n, j in entries:
                if not self.free(self.home, poses[n][j]):
                    home[n][j] = np.inf
                    good = False
            if good:
                return route


def make_plan(model, settings, log=lambda text: None):
    gap, what = model.clearance(
        np.radians(settings.home_deg), settings.obstacles, TRACKING_DEG
    )
    if gap < MIN_GAP_M:
        raise ValueError(
            f"Home is too close to {what} ({gap * 1e3:.0f} mm beyond clearance)"
        )
    planner = Planner(model, settings)
    plan = Plan(settings, model.digest)
    for ring, elevation in enumerate(settings.elevations_deg):
        angles = np.arange(settings.views) * 360 / settings.views
        # Alternate the direction so that the next ring starts where this one ended.
        for azimuth in angles if ring % 2 == 0 else angles[::-1]:
            plan.views.append(
                {"elevation": float(elevation), "azimuth": float(azimuth)}
            )
    layers, index = [], []
    # Workers are single threaded already; more BLAS threads would only compete.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    context = multiprocessing.get_context("spawn")
    with context.Pool(
        min(os.cpu_count() or 1, MAX_WORKERS), _start, (planner,)
    ) as pool:
        results = pool.imap(_layer, list(plan.views), chunksize=1)
        for n, (view, layer, reason) in enumerate(results):
            view["state"] = "planned" if layer else reason
            plan.views[n] = view
            log(f"  {view['elevation']:g} / {view['azimuth']:g}: {view['state']}")
            if layer:
                layers.append(layer)
                index.append(n)
        if not layers:
            raise ValueError("No view can be reached")
        route = planner.route(layers, pool)

    def degrees(q):
        return [round(float(v), 4) for v in np.degrees(q)]

    home = degrees(planner.home)
    used = set()
    for n, q, through_home in route:
        if through_home:
            plan.moves.append({"joints_deg": home, "view": None})
        view = plan.views[index[n]]
        view["joints_deg"] = degrees(q)
        view["distance_m"] = next(d for p, d in layers[n] if p is q or (p == q).all())
        plan.moves.append({"joints_deg": degrees(q), "view": index[n]})
        used.add(index[n])
    plan.moves.append({"joints_deg": home, "view": None})
    for n in index:
        if n not in used:
            plan.views[n]["state"] = "no free path"
    verify(plan, model)
    return plan


def verify(plan, model):
    """Check a plan again from its stored numbers, independent of the planner."""
    settings = plan.settings
    if plan.urdf_sha256 != model.digest:
        raise ValueError("The plan belongs to another URDF; plan again")
    if not plan.moves:
        raise ValueError("The plan has no moves")
    limits = np.minimum(settings.joint_limit_deg, np.degrees(model.limits[:, 1]))
    joints = np.array([m["joints_deg"] for m in plan.moves], dtype=float)
    if joints.shape != (len(plan.moves), 6) or not np.isfinite(joints).all():
        raise ValueError("The plan has invalid joint values")
    if (np.abs(joints) > limits + 1e-3).any():
        raise ValueError("The plan exceeds a joint limit")
    if not all(settings.wrist_kept(j5) for j5 in joints[:, 4]):
        raise ValueError("The plan flips the wrist")
    for move in plan.moves:
        if move["view"] is None:
            continue
        view = plan.views[move["view"]]
        pose = model.camera_pose(np.radians(move["joints_deg"]))
        expected = camera_pose(
            settings.target, view["distance_m"], view["elevation"], view["azimuth"]
        )
        if (
            np.linalg.norm(pose[:3, 3] - expected[:3, 3]) > 0.001
            or pose[:3, 2] @ expected[:3, 2] < 0.9999
        ):
            raise ValueError("A planned pose does not look at the product")
    for a, b in zip(joints, joints[1:]):
        problem = model.check_path(
            np.radians(a),
            np.radians(b),
            settings.obstacles,
            MIN_GAP_M / 2,
            TRACKING_DEG,
        )
        if problem:
            raise ValueError(f"Planned move is not free: {problem}")


def largest_gap(plan, elevation):
    """Largest azimuth range without a view, in degrees."""
    angles = sorted(v["azimuth"] for v in plan.reached if v["elevation"] == elevation)
    if not angles:
        return 360.0
    return float(np.diff([*angles, angles[0] + 360]).max())


def summary(plan):
    lines = [f"Plan {plan.id}: {len(plan.reached)}/{len(plan.views)} views"]
    for elevation in plan.settings.elevations_deg:
        ring = [v for v in plan.views if v["elevation"] == elevation]
        ok = [v for v in ring if v["state"] == "planned"]
        lines.append(
            f"  elevation {elevation:g} deg: {len(ok)}/{len(ring)} views, "
            f"largest gap {largest_gap(plan, elevation):.0f} deg"
        )
        for v in ring:
            if v["state"] != "planned":
                lines.append(f"    missing azimuth {v['azimuth']:g}: {v['state']}")
    joints = np.array([m["joints_deg"] for m in plan.moves])
    steps = np.abs(np.diff(joints, axis=0)).max(axis=1)
    home = sum(m["view"] is None for m in plan.moves[1:-1])
    lines.append(
        f"  {len(steps)} moves, largest joint step {steps.max():.0f} deg, "
        f"{home} detours through home"
    )
    return "\n".join(lines)
