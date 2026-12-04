"""Measured-scene collision and IK planning for calibrated M0609/RG2 grasps.

DINOv3 selects horizontal cross-section centroids. Front entry fixes planning TCP +z
along the inward shelf normal, +x upward and +y along the horizontal jaws. Opening
is the estimated local width plus 10 mm; lift is 10 mm and extraction returns to
pre-grasp plus that height. Circular/flat sections model unobserved contact faces.

The scene comes from measured RGB-D, with target ownership kept separate from
other objects and furniture. Robot meshes, camera and pads are checked at the pose,
through approach/extraction, and along the arm transit. Camera collision geometry
uses the installed hand-eye calibration. Observation-only plans check the pre-grasp
transit and cannot be executed as final grasps. Internal lengths are meters and
joint angles radians; robot.py converts to controller mm/ZYZ degrees.

Measured geometric completion (default), or optional OctMAE, supplies explicit query points instead: the completed
cloud's 3D center and top center, with the completed surface/volume as the target's contact geometry (obstacles
stay measured). The hand is placed at each over the whole approach cone (inward shelf normal, or straight down for
the top with its insertion; TILTS x AZIMUTHS) and every roll, never rising (the straight retreat along -approach
would lower the carried object onto the shelf), without the MIN_ACROSS rule (a squat can's PCA axis is arbitrary);
candidates are tried nearest to the current TCP first and, of up to NEAREST poses per point passing the hand, path
and IK checks, the one with the smallest joint change from the current joints is kept.

Ported from vision_with_ur5e/vision/planning.py; no simulator runtime is imported.
"""
from collections import Counter
from dataclasses import dataclass
import functools

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.interpolate import CubicSpline

from vision_project.environment import table_bounds
from vision_project.robot import (BASE, FLANGE, GRIPPER, GRIPPER_BASE, PADS, JOINTS,
                                  TCP, ROBOT, eased, solve_ik, configure_camera, observation_view)

UP = np.array([0.0, 0.0, 1.0])
UP_LIMIT = np.cos(np.radians(75))  # approach . up above this rises more than 15 deg: a grasp from below
FINE, COARSE = 0.005, 0.02  # m, voxel of the measured surfaces within NEAR of a target / elsewhere
NEAR = 0.12        # m
OWN = 0.01         # m: associate noisy earlier-view target samples; keep other earlier surfaces beyond this
EXTRUDE = 0.05     # m a surface voxel is stretched behind itself along its camera ray
SOFT = 0.02        # m, clearance of a shortlisted grasp is measured up to this
HAND_GAP = 0.003   # m clearance from other objects and measured surroundings, excluding the active target
ARM_GAP = 0.01     # m the arm keeps on its way to the pre-grasp pose
OBSERVATION_TILTS = np.radians((15, 20, 30))  # look down at the individual target center
TILTS = np.radians((15, 30, 45))  # approach tilts from the cone axis, besides the axis itself
AZIMUTHS = 8       # tilt directions around the cone axis
ROLLS = 16         # roll steps about the approach (full turn)
OPEN_MARGINS = (0.006, 0.01)  # m of opening per side beyond the target's planning boxes (FINE / 2 past its surface)
MIN_MARGIN = 0.004  # m per side beyond them the widest target that still fits leaves
MIN_POINTS = 10     # target points between the pads, both all and observed ones (not only the hidden-back guess)
MIN_COVER = 3       # target points under each outer half of the pads' width: no pad hanging over an edge (a rim)
MIN_HEAT = 0.5      # share of the object's best heat a grasp centroid needs to be searched at all
TOP_SHARE = 0.20    # upper share of observed height searched for a top-down seam pinch
SPACING = 0.02      # m between grasp centroids along the target's major axis (cross-sections)
OFFSETS = (0.0, 0.005, 0.01, 0.015, 0.02)  # m the pads' middle may sit toward the camera from the centroid: a can's
                                           # diameter chord is out of reach of short fingers (2F-85: the palm is 27 mm
                                           # before the pads' middle), and a chord near it holds as well (ANTIPODAL)
W_OFFSET = 0.2      # score cost of the largest offset
SLICE = 0.008       # m thickness of the cloud a cross-section's center is fitted to
ROUND_RMS = 0.0025  # m circle-fit residual under which a cross-section is round (fused D435 noise at 0.85 m: ~1.9)
ROUND_ARC = np.radians(90)  # least arc of that circle the section's points must span
ROUND_RADIUS = 0.06  # m, largest round section: wider ones (a bag's bulge) are flat and past any gripper stroke
FLAT_DEPTH = 0.5    # hidden depth of a flat cross-section: this share of its seen width, unless more depth is seen
MIN_ACROSS = 0.5    # least 1 - |closing . major axis|: closing tilted over 30 deg off the across plane pinches an edge
BEYOND, ENCLOSE = 0.015, 0.002  # m past the pad tips where the observed target may not be ENCLOSE wider than between
                                # the pads
CONTACT, ANTIPODAL = 0.004, np.cos(np.radians(35))  # visible points within CONTACT of a pad's contact side must face
                                                    # along the closing axis (mean |normal . closing|): no edge pinches
REACH = 0.12        # m around the grasp point whose target points can be between the pads
PRE = 0.15          # m back: keep the wrist D435 beyond its 0.2 m depth minimum during pre-grasp observation
LIFT, RETREAT = 0.01, PRE  # m up, then back to the pre-grasp position plus LIFT * UP
OPEN_EXTRA = 0.01   # m total extra opening beyond the observed left/right width
SHELF_NORMAL = np.array([0.0, 1.0, 0.0])  # base frame, outward from the shelf front
STEPS = 8           # IK samples of a straight TCP move
SHORTLIST = 40      # candidates per grasp point (best aligned first) that clear HAND_GAP at the grasp and get scored
IK_TRIES = 6        # scored candidates per grasp point given to IK, best first
JUMP = 0.3          # rad, largest joint step between IK samples of a straight move
PATH_SAMPLES = 30   # joint samples checked along the move to the pre-grasp pose
NEAREST = 3         # nearest-joint selection (OctMAE): feasible poses compared per query point
TURN = 0.5          # m of pre-grasp TCP travel ordered like 1 rad of TCP rotation (nearness to the current TCP)
W_ALIGN, W_AXIS, W_CLEAR, W_JOINT = 0.3, 0.3, 0.3, 0.2
# score = heat + W_ALIGN cos(a, cone axis) + W_AXIS (1 - |closing . major axis|) + W_CLEAR clear / SOFT - W_JOINT dq / pi

PLANNING = f"""<mujoco>
  <option integrator="implicitfast" cone="elliptic" impratio="10"/>
  <asset><model name="robot" file="{ROBOT}" content_type="text/xml"/></asset>
  <worldbody>
    <attach model="robot" body="{BASE}" prefix="arm_"/>
    <body name="hand" mocap="true"><attach model="robot" body="{FLANGE}" prefix="hand_"/></body>
  </worldbody>
</mujoco>"""


def geom_points(model, data, g):
    """World points spanning a geom: a box's corners or a mesh's vertices."""
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[g]
        local = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    else:
        local = np.array(np.meshgrid((-1, 1), (-1, 1), (-1, 1))).reshape(3, -1).T * model.geom_size[g]
    return local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]


def within(model, body, ancestor):
    while body not in (0, ancestor):
        body = model.body_parentid[body]
    return body == ancestor


@functools.cache
def fingers(steps=18):
    """The robot model's gripper closed in `steps` actuator commands with gravity off: commands (S,), finger joint names
    (the joints under GRIPPER_BASE), their qpos (S, J), pad gap (S,) m, and the pad region in the TCP frame per step
    (x half width, z low (S,), z high (S,)): the pads swing forward as they close (2F-85 13 mm, RG2 44 mm)."""
    model = mujoco.MjModel.from_xml_path(str(ROBOT))
    model.opt.gravity[:] = 0
    data = mujoco.MjData(model)
    act, base = model.actuator(GRIPPER).id, model.body(GRIPPER_BASE).id
    names = [model.joint(j).name for j in range(model.njnt) if within(model, model.jnt_bodyid[j], base)]
    qadr = [model.joint(name).qposadr[0] for name in names]
    site = model.site(TCP).id
    pads = [[model.geom(name).id for name in side] for side in PADS]
    ctrls = np.linspace(*model.actuator_ctrlrange[act], steps)
    qpos, gaps, low, high, half = [], [], [], [], 0.0
    for ctrl in ctrls:
        data.ctrl[act] = ctrl
        mujoco.mj_step(model, data, nstep=int(1.0 / model.opt.timestep))
        R, p = data.site_xmat[site].reshape(3, 3), data.site_xpos[site]
        a, b = [(np.concatenate([geom_points(model, data, g) for g in side]) - p) @ R for side in pads]
        gaps.append(max(b[:, 1].min() - a[:, 1].max(), a[:, 1].min() - b[:, 1].max()))
        low.append(min(a[:, 2].min(), b[:, 2].min()))
        high.append(max(a[:, 2].max(), b[:, 2].max()))
        half = max(half, np.abs(a[:, 0]).max(), np.abs(b[:, 0]).max())
        qpos.append(data.qpos[qadr].copy())
    return ctrls, names, np.array(qpos), np.array(gaps), (half, np.array(low), np.array(high))


@functools.cache
def hand_cores(step=0.004, least=0.008):
    """Spheres inside the hand parts that do not move with the fingers (flange link, camera mount, D435i, gripper base)
    in the TCP frame: centers (S, 3), radii (S,). Interior grid points of each convex hull at least `least` deep, largest
    first, each kept unless it sits inside a sphere kept before."""
    model = mujoco.MjModel.from_xml_path(str(ROBOT))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    site, wrist = model.site(TCP).id, model.body(FLANGE).id
    R, p = data.site_xmat[site].reshape(3, 3), data.site_xpos[site]
    centers, radii = [], []
    for g in range(model.ngeom):
        body = model.geom_bodyid[g]
        chain = [body]
        while chain[-1] not in (0, wrist):
            chain.append(model.body_parentid[chain[-1]])
        if model.geom_group[g] != 3 or chain[-1] != wrist or any(model.body_jntnum[b] for b in chain[:-1]):
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            local = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            local = np.array(np.meshgrid((-1, 1), (-1, 1), (-1, 1))).reshape(3, -1).T * model.geom_size[g]
        else:  # cylinder (wrist 3): a 16-gon prism inside it
            r, h = model.geom_size[g][:2]
            t = np.arange(16) * np.pi / 8
            ring = np.column_stack([r * np.cos(t), r * np.sin(t)])
            local = np.vstack([np.column_stack([ring, np.full(16, z)]) for z in (-h, h)])
        vertices = (local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] - p) @ R
        faces = ConvexHull(vertices).equations
        grid = np.stack(np.meshgrid(*[np.arange(a, b, step) for a, b in zip(vertices.min(0), vertices.max(0))]),
                        -1).reshape(-1, 3)
        depth = -(grid @ faces[:, :3].T + faces[:, 3]).max(1)
        kept = []
        for i in np.argsort(-depth):
            if depth[i] < least:
                break
            if all(np.linalg.norm(grid[i] - grid[j]) > depth[j] for j in kept):
                kept.append(i)
        centers.append(grid[kept])
        radii.append(depth[kept])
    return np.concatenate(centers), np.concatenate(radii)


def finger_state(gap):
    """(2F-85 command, finger qpos) of a pad opening (m), interpolated in fingers()."""
    ctrls, _, qpos, gaps, _ = fingers()
    order = np.argsort(gaps)
    gap = np.clip(gap, gaps.min(), gaps.max())
    return float(np.interp(gap, gaps[order], ctrls[order])), np.array([np.interp(gap, gaps[order], q[order])
                                                                       for q in qpos.T])


def voxelize(points, voxel):
    """Mean point (V, 3) of each voxel (edge `voxel` m) holding points (N, 3): the surface at the voxel's resolution,
    without the grid's quantization (a voxel center may sit voxel / 2 off the surface)."""
    points = np.asarray(points, float)
    _, inverse, count = np.unique(np.floor(points / voxel).astype(np.int64), axis=0, return_inverse=True,
                                  return_counts=True)
    inverse = inverse.ravel()
    return np.column_stack([np.bincount(inverse, points[:, i]) for i in range(3)]) / count[:, None]


def scene_clouds(points, camera, targets, far=None, own=None, round_ownership=False, views=()):
    """PlanningScene clouds from the surfaces measured at the grasp view (points (N, 3) base, seen from camera) and the
    target clouds [(M_k, 3)]: target k as object k at FINE (with the points of own[k], the measured surface in its
    mask, including the silhouette lost in fusion), the other surfaces at FINE within NEAR of a target and COARSE farther, plus far = (points,
    camera) of an earlier wider view outside both."""
    if round_ownership:
        supported = []
        for target in targets:
            inside = np.zeros(len(points), bool)
            if len(target) >= 12:
                sections = grasp_centroids(target, camera, target, np.ones(len(target)), axis=UP)
                for section in sections:
                    if section.shape == 'round':
                        # Measured points inside a validated circular section
                        # belong to that object even if SAM missed its silhouette.
                        delta = points-section.point
                        inside |= ((np.abs(delta[:, 2]) <= SLICE/2)
                                   & (np.linalg.norm(delta[:, :2], axis=1) <= section.size/2 + FINE/2))
            supported.append(inside)
        unique = np.sum(supported, axis=0) == 1
        previous = own if own is not None else [np.empty((0, 3)) for _ in targets]
        own = [np.concatenate([mine, points[inside & unique]]) for mine, inside in zip(previous, supported)]
    if own is not None:
        targets = [np.concatenate([target, mine])
                   for target, mine in zip(targets, own)]
    clouds = [(target, camera, FINE, k) for k, target in enumerate(targets)]
    tree = cKDTree(np.concatenate(targets))
    distance = tree.query(points, distance_upper_bound=NEAR)[0]
    clouds += [(points[(distance >= FINE) & (distance < NEAR)], camera, FINE, -1),
               (points[distance >= NEAR], camera, COARSE, -1)]
    if far is not None:
        mine = cKDTree(points).query(far[0], distance_upper_bound=COARSE)[0] >= COARSE
        clouds.append((far[0][mine & (tree.query(far[0], distance_upper_bound=OWN)[0] >= OWN)], far[1], COARSE, -1))
    measured = cKDTree(points)
    for more, origin in views:
        new = ((measured.query(more, distance_upper_bound=FINE)[0] >= FINE)
               & (tree.query(more, distance_upper_bound=OWN)[0] >= OWN))
        near = tree.query(more, distance_upper_bound=NEAR)[0] < NEAR
        clouds += [(more[new & near], origin, FINE, -1), (more[new & ~near], origin, COARSE, -1)]
    return [cloud for cloud in clouds if len(cloud[0])]


class PlanningScene:
    """Planning model: M0609, a copy of its wrist subtree (camera mount + gripper) on a mocap body (the
    hand, placed by TCP pose without IK), and the measured surfaces as boxes owned by object ids (-1 = scene, k = target
    k). The hand meets only the boxes; the arm meets the boxes and itself. Distances are measured up to the margin of
    the call: colliding poses meet hundreds of overlapping boxes, so feasibility checks use a small one."""

    def __init__(self, clouds, tcp_camera=None, table=True, meshes=(), obstacles=()):
        """clouds: [(points (N, 3) base m, camera position (3,), voxel m, object id)].
        meshes: [(object id, [(vertices, faces)], surface points, camera)] of registered complete targets (mesh_grasp).
        obstacles: [(name, center m, half-size m, quaternion wxyz)] of additional fixed boxes.

        The fixed robot table remains an environment obstacle even without observed depth.
        table=False is available for isolated geometry comparisons in offline tests.
        """
        spec = mujoco.MjSpec.from_string(PLANNING)
        owners, samples, sample_owners, quat = [], [], [], np.empty(4)
        mesh_owners = {}
        if meshes:
            # Recent MuJoCo versions skip mocap-vs-static contacts. This planning
            # model is never stepped, so a directly positioned free body is appropriate.
            hand = spec.body('hand')
            hand.mocap = False
            hand.mass = .01
            hand.inertia = [.00001, .00001, .00001]
            hand.explicitinertial = True
            hand.add_joint(name='mesh_hand_free', type=mujoco.mjtJoint.mjJNT_FREE)
        if table:
            lower, upper = table_bounds()
            spec.worldbody.add_geom(name='robot_table', type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=(lower+upper)/2, size=(upper-lower)/2, group=4)
            owners.append(-1)
        for name, center, half, rotation in obstacles:
            spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=center, size=half,
                                    quat=rotation, group=4)
            owners.append(-1)
        self.targets = {owner: (points, camera) for points, camera, _, owner in clouds if owner >= 0}  # as modeled
        for points, camera, voxel, owner in clouds:
            centers = voxelize(points, voxel)
            rays = centers - camera
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            layers = [centers + rays * t for t in np.arange(0, EXTRUDE + voxel / 2, voxel)]
            samples += layers
            sample_owners += [np.full(len(centers), owner, dtype=int) for _ in layers]
            for center, ray in zip(centers, rays):
                mujoco.mju_quatZ2Vec(quat, ray)
                spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=center + ray * EXTRUDE / 2, quat=quat,
                                        size=(voxel / 2, voxel / 2, (voxel + EXTRUDE) / 2), group=4)
            owners += [owner] * len(centers)
        # Registered complete meshes use native hull collision, without partial-view ray extrusion.
        for owner, parts, points, camera in meshes:
            self.targets[owner] = (points, camera)
            samples.append(points)
            sample_owners.append(np.full(len(points), owner, dtype=int))
            carry = spec.worldbody.add_body(name=f'carried_{owner}')
            carry.add_joint(name=f'carried_free_{owner}', type=mujoco.mjtJoint.mjJNT_FREE)
            for part, (vertices, faces) in enumerate(parts):
                name = f'registered_{owner}_{part}'
                spec.add_mesh(name=name, uservert=np.asarray(vertices).ravel(),
                              userface=np.asarray(faces, dtype=np.int32).ravel(), maxhullvert=64)
                spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, group=4,
                                        contype=0, conaffinity=7)
                carry.add_geom(name='carry_' + name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                               group=5, mass=.01, contype=4, conaffinity=0)
                owners.append(owner)
            mesh_owners[owner] = f'carried_{owner}'
        self.model = model = spec.compile()
        configure_camera(model, tcp_camera, ('arm_', 'hand_'))
        self.data = mujoco.MjData(model)
        self.samples = np.concatenate(samples) if samples else np.empty((0, 3))
        self.sample_owners = np.concatenate(sample_owners) if sample_owners else np.empty(0, dtype=int)
        self.trees = {}  # one exact obstacle tree per excluded owner; neighbors are never skipped by proximity
        self.objects = max(owners, default=-1) + 2  # distance slots: scene, then target 0, 1, ...
        root = model.body_rootid[model.geom_bodyid]
        solid = model.geom_group == 3  # collision geoms (contype differs per robot model)
        self.arm_geoms = solid & (root == model.body('arm_' + BASE).id)
        self.hand_geoms = solid & (root == model.body('hand').id)
        self.boxes = boxes = model.geom_bodyid == 0
        self.owner = np.full(model.ngeom, -2)
        self.owner[boxes] = owners
        self.table_geom = model.geom('robot_table').id if table else None
        self.table_mount_geoms = np.flatnonzero(self.arm_geoms & (model.geom_bodyid == model.body('arm_' + BASE).id))
        self.hand_qadr = int(model.joint('mesh_hand_free').qposadr[0]) if meshes else None
        self.carried = {owner: (int(model.joint(f'carried_free_{owner}').qposadr[0]),
                                model.geom_bodyid == model.body(name).id)
                        for owner, name in mesh_owners.items()}
        for _, mask in self.carried.values():
            self.owner[mask] = -3
        self.modes = {}
        for mode, moving, bit in (('hand', self.hand_geoms, 2), ('arm', self.arm_geoms, 1)):
            contype, conaffinity = np.zeros(model.ngeom, np.int32), np.zeros(model.ngeom, np.int32)
            contype[moving], conaffinity[boxes] = bit, bit
            conaffinity[moving] = 1 if mode == 'arm' else 0  # the arm also meets itself
            self.modes[mode] = contype, conaffinity
        self.mode, self.margin, self.ignored_owner = None, None, None
        self.arm_qadr = [model.joint('arm_' + name).qposadr[0] for name in JOINTS]
        names = fingers()[1]
        self.finger_qadr = [model.joint(p + name).qposadr[0] for p in ('arm_', 'hand_') for name in names]
        gripper = model.body('arm_' + GRIPPER_BASE).id
        self.gripper_bodies = {b for b in range(model.nbody) if within(model, b, gripper)}
        mujoco.mj_kinematics(model, self.data)  # mocap at the origin: hand frame <- TCP
        site = model.site('hand_' + TCP).id
        tcp = np.eye(4)
        tcp[:3, :3], tcp[:3, 3] = self.data.site_xmat[site].reshape(3, 3), self.data.site_xpos[site]
        self.tcp_hand = np.linalg.inv(tcp)
        self.open(fingers()[3].max())

    def target_clear(self, tcp, owner, penetration=0.001):
        """Allow target contact at pads, but reject penetration into palm, camera and other hand parts."""
        self.hand(tcp, margin=0., ignore=None)
        count = self.data.ncon
        pairs = self.data.contact.geom[:count]
        target = (self.owner[pairs] == owner).any(1)
        pads = {self.model.geom('hand_' + name).id for side in PADS for name in side}
        allowed = np.isin(pairs, list(pads)).any(1)
        return not np.any(target & ~allowed & (self.data.contact.dist[:count] < -penetration))

    def arm_target_clear(self, q, owner, penetration=0.001):
        self.arm(q, margin=0., ignore=None)
        count = self.data.ncon
        pairs = self.data.contact.geom[:count]
        pads = {self.model.geom('arm_' + name).id for side in PADS for name in side}
        target = (self.owner[pairs] == owner).any(1)
        allowed = np.isin(pairs, list(pads)).any(1)
        return not np.any(target & ~allowed & (self.data.contact.dist[:count] < -penetration))

    def carried_clearance(self, owner, delta, margin=SOFT, with_arm=False):
        """Move the grasped mesh by delta (base <- original base); include all other owners and environment."""
        qadr, moving = self.carried[owner]
        self.data.qpos[qadr:qadr+3] = delta[:3, 3]
        mujoco.mju_mat2Quat(self.data.qpos[qadr+3:qadr+7], delta[:3, :3].ravel())
        mode = ('carry', owner, with_arm)
        if mode not in self.modes:
            contype = np.zeros(self.model.ngeom, np.int32)
            affinity = contype.copy()
            contype[moving] = 4
            affinity[self.boxes & (self.owner != owner)] = 4
            if with_arm:
                affinity[self.arm_geoms] = 4
                for side in PADS:
                    for name in side:
                        affinity[self.model.geom('arm_' + name).id] = 0
            self.modes[mode] = contype, affinity
        _, distances = self.collide(mode, margin)
        return float(distances.min()) if len(distances) else float(margin)

    def carried_contacts(self, owner, delta, margin=SOFT, with_arm=False):
        """Per obstacle distances, so an initial support contact cannot excuse a new neighbor collision."""
        self.carried_clearance(owner, delta, margin, with_arm)
        pairs, distances = self.last_pairs, self.last_distances
        moving = self.carried[owner][1]
        obstacle = np.where(moving[pairs[:, 0]], pairs[:, 1], pairs[:, 0])
        contacts = {}
        for geom, distance in zip(obstacle, distances):
            contacts[int(geom)] = min(contacts.get(int(geom), margin), float(distance))
        return contacts

    def open(self, gap):
        """Set the pad opening (m) of the arm's gripper and the hand; returns its 2F-85 command."""
        ctrl, q = finger_state(gap)
        self.data.qpos[self.finger_qadr] = np.tile(q, 2)
        return ctrl

    def collide(self, mode, margin, ignore=None):
        """Kinematics and contacts within margin (m) with only `mode` ('hand' or 'arm') moving -> (geom pairs (C, 2),
        distances (C,)). ignore removes only that target's boxes; environment and other owners stay enabled."""
        if self.mode != mode or self.ignored_owner != ignore:
            self.model.geom_contype[:], self.model.geom_conaffinity[:] = self.modes[mode]
            if ignore is not None:
                self.model.geom_conaffinity[self.boxes & (self.owner == ignore)] = 0
            if self.carried:
                # MuJoCo's broad phase uses the per-body union compiled from geom masks.
                # Update it too when switching to a runtime collision mode (including carried meshes).
                self.model.body_contype[:] = 0
                self.model.body_conaffinity[:] = 0
                np.bitwise_or.at(self.model.body_contype, self.model.geom_bodyid, self.model.geom_contype)
                np.bitwise_or.at(self.model.body_conaffinity, self.model.geom_bodyid, self.model.geom_conaffinity)
            self.mode = mode
            self.ignored_owner = ignore
        if self.margin != margin:
            self.model.geom_margin[self.boxes] = margin
            self.margin = margin
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        n = self.data.ncon
        geoms, distances = self.data.contact.geom[:n].copy(), self.data.contact.dist[:n].copy()
        if self.carried:
            # A runtime margin does not enlarge the compiled static BVH. Query
            # near AABB pairs directly so positive clearance is measured too.
            moving = np.flatnonzero(self.model.geom_contype)
            obstacles = self.boxes & (self.model.geom_conaffinity != 0)
            if isinstance(mode, tuple) and mode[-1]:
                obstacles |= self.arm_geoms & (self.model.geom_conaffinity != 0)
            extra_pairs, extra_distances = self.exact_pairs(moving, np.flatnonzero(obstacles), margin,
                                                            nearest_only=not isinstance(mode, tuple))
            if len(extra_pairs):
                geoms = np.vstack((geoms, extra_pairs))
                distances = np.r_[distances, extra_distances]
        if self.table_geom is not None:
            # Only the bolted, stationary base may touch the table; moving links and the hand remain checked.
            mounting = (geoms == self.table_geom).any(1) & np.isin(geoms, self.table_mount_geoms).any(1)
            geoms, distances = geoms[~mounting], distances[~mounting]
        self.last_pairs, self.last_distances = geoms, distances
        return geoms, distances

    def exact_pairs(self, moving, obstacles, margin, nearest_only=False):
        """AABB broad phase followed by MuJoCo convex geometry distance, independent of contact filters."""
        rotation = self.data.geom_xmat.reshape(-1, 3, 3)
        bounds = self.model.geom_aabb
        centers = self.data.geom_xpos+np.einsum('nij,nj->ni', rotation, bounds[:, :3])
        half = np.einsum('nij,nj->ni', abs(rotation), bounds[:, 3:])
        pairs, distances = [], []
        limit = margin
        for g in moving:
            separation = np.maximum(abs(centers[obstacles]-centers[g])-half[obstacles]-half[g], 0)
            lower = np.linalg.norm(separation, axis=1)
            near = np.flatnonzero(lower <= limit+1e-9)
            for index in near[np.argsort(lower[near])]:
                if lower[index] > limit+1e-9:
                    break
                other = obstacles[index]
                distance = mujoco.mj_geomDistance(self.model, self.data, int(g), int(other), limit, None)
                if distance < limit:
                    pairs.append((int(g), int(other)))
                    distances.append(float(distance))
                    if nearest_only:
                        if distance < 0:
                            return np.asarray(pairs, dtype=int).reshape(-1, 2), np.asarray(distances)
                        limit = float(distance)
        return np.asarray(pairs, dtype=int).reshape(-1, 2), np.asarray(distances)

    def contact_details(self, geoms=None, distances=None):
        """Closest collision contacts from the last query or supplied exact pairs, base meters."""
        if geoms is None:
            geoms, distances = self.collide(self.mode, self.margin, self.ignored_owner)
        rows = []
        for index in np.argsort(distances)[:8]:
            pair = geoms[index]
            if distances[index] >= self.margin:
                continue
            owners = self.owner[pair]
            rows.append(dict(geoms=[self.model.geom(int(g)).name or f'voxel_{int(g)}' for g in pair],
                             bodies=[self.model.body(int(self.model.geom_bodyid[g])).name for g in pair],
                             owners=owners.tolist(), distance_mm=float(distances[index]*1000),
                             centers_base_m=self.data.geom_xpos[pair].tolist()))
        return rows

    def distances(self, geoms, dist):
        """Smallest distance (capped at the margin) per object slot: scene, target 0, 1, ..."""
        owner = self.owner[geoms].max(1)  # the box of each pair (the other geom is robot: -2)
        out = np.full(self.objects, self.margin)  # nothing within the margin
        np.minimum.at(out, owner[owner >= -1] + 1, dist[owner >= -1])
        return out

    def blocked(self, tcps, ignore=None):
        """(C,) True where an occupied point lies within HAND_GAP of the hand's fixed core (hand_cores) at the TCP poses
        (C, 4, 4), excluding only samples owned by ignore: certain collisions, found without MuJoCo."""
        if not len(tcps):
            return np.zeros(len(tcps), bool)
        if ignore not in self.trees:
            points = self.samples if ignore is None else self.samples[self.sample_owners != ignore]
            self.trees[ignore] = cKDTree(points) if len(points) else None
        tree = self.trees[ignore]
        if tree is None:
            return np.zeros(len(tcps), bool)
        centers, radii = hand_cores()
        world = np.einsum('cij,sj->csi', tcps[:, :3, :3], centers) + tcps[:, None, :3, 3]
        hits = tree.query_ball_point(world.reshape(-1, 3), np.tile(radii + HAND_GAP, len(tcps)),
                                          return_length=True)
        return hits.reshape(len(tcps), -1).any(1)

    def hand(self, tcp, margin=HAND_GAP, ignore=None):
        """Hand at the 4x4 TCP pose (base) -> distances per object slot, up to margin."""
        pose = tcp @ self.tcp_hand
        if self.hand_qadr is None:
            self.data.mocap_pos[0] = pose[:3, 3]
            mujoco.mju_mat2Quat(self.data.mocap_quat[0], pose[:3, :3].flatten())
        else:
            qadr = self.hand_qadr
            self.data.qpos[qadr:qadr+3] = pose[:3, 3]
            mujoco.mju_mat2Quat(self.data.qpos[qadr+3:qadr+7], pose[:3, :3].flatten())
        return self.distances(*self.collide('hand', margin, ignore))

    def arm(self, q, margin=ARM_GAP, ignore=None):
        """Arm at joints q (rad) -> (distances per object slot up to margin, robot body pairs in contact outside the
        gripper)."""
        self.data.qpos[self.arm_qadr] = q
        geoms, dist = self.collide('arm', margin, ignore)
        bodies = self.model.geom_bodyid[geoms]
        own = (self.owner[geoms] == -2).all(1)
        pairs = {tuple(sorted(pair)) for pair in bodies[own].tolist()
                 if not (pair[0] in self.gripper_bodies and pair[1] in self.gripper_bodies)}
        return self.distances(geoms[~own], dist[~own]), pairs

    def outline(self, tcp):
        """Points (P, 3) on the hand's collision geoms at the TCP pose, for display."""
        self.hand(tcp)
        model, data, points = self.model, self.data, []
        for g in np.flatnonzero(self.hand_geoms):
            R, p = data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                local = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            else:  # box: its surface on a 6 x 6 grid
                grid = np.array(np.meshgrid(*[np.linspace(-1, 1, 6)] * 3)).reshape(3, -1).T
                local = grid[(np.abs(grid) == 1).any(1)] * model.geom_size[g]
            points.append(local @ R.T + p)
        return np.concatenate(points)


@dataclass
class GraspPose:
    point: np.ndarray   # (3,) grasp centroid inside the target (base, m), from the heatmap's cross-section
    center: np.ndarray  # (3,) grasp center (middle of the closed pads): the centroid moved up to OFFSETS[-1] toward
                        # the camera along the approach and along the closing axis onto the middle of the pads' chord
    tcp: np.ndarray     # 4x4 base <- TCP at the grasp
    gap: float          # m, pad opening for the approach
    ctrl: float         # gripper command (0 open .. 255 closed) of that opening
    pre: np.ndarray     # (6,) joints at the pre-grasp pose, PRE back along the approach
    reach: np.ndarray   # (STEPS, 6) joints of the straight move pre-grasp -> grasp
    leave: np.ndarray   # (2 STEPS, 6) joints of the lift and the retreat after closing
    score: float        # orientation score at this point (heat + geometry terms); the top_k go by heat
    terms: dict         # heat (0..1, the centroid's mean), align (cos), axis (1 - |closing . major axis|),
                        # clear (m), offset (m toward the camera), joint (rad)


@dataclass
class Centroid:
    point: np.ndarray   # (3,) grasp centroid inside the target (base, m)
    axis: np.ndarray    # (3,) the target's major axis, normal of the cross-section
    heat: float         # mean heat of the backend's points within half a SPACING of the cross-section
    shape: str          # 'round': circle center; 'flat': rectangle center with an assumed hidden depth
    size: float         # m, circle diameter or the section's seen width


def grasp_centroids(target, camera, points, heat, axis=None):
    """Grasp centroids inside the target from its fused cloud (M, 3) seen from camera: cross-sections SLICE thick
    across its major axis every SPACING. A section that a circle fits (residual under ROUND_RMS over at least ROUND_ARC
    of it, radius up to ROUND_RADIUS) gives the circle's center (a can's axis); any other gives the center of a rectangle along the section's
    principal axes whose depth away from the camera is the larger of the depth seen and FLAT_DEPTH of the width seen
    (the hidden back is assumed, no product sizes). Each centroid's heat is the mean heat of the backend's points
    (N, 3) with heat (N,) within half a SPACING of its section."""
    mean = target.mean(0)
    axis = np.linalg.svd(target - mean, full_matrices=False)[2][0] if axis is None else np.asarray(axis, float)
    e1, e2 = basis(axis)
    plane = np.column_stack([e1, e2])
    h, hp = (target - mean) @ axis, (points - mean) @ axis
    away = (mean - camera) @ plane
    away /= max(np.linalg.norm(away), 1e-9)  # in-section direction away from the camera
    out = []
    levels = (np.array([(h.min()+h.max())/2]) if np.ptp(h) < 2*SPACING
              else np.arange(h.min() + SPACING / 2, h.max(), SPACING))
    for level in levels:
        near, section = np.abs(hp - level) <= SPACING / 2, np.abs(h - level) <= SLICE / 2
        if not near.any() or section.sum() < 12:
            continue
        q = (target[section] - mean) @ plane
        (cx, cy, c), *_ = np.linalg.lstsq(np.column_stack([2 * q, np.ones(len(q))]), (q ** 2).sum(1), rcond=None)
        radius = np.sqrt(max(c + cx ** 2 + cy ** 2, 0.0))
        residual = np.sqrt(np.mean((np.linalg.norm(q - (cx, cy), axis=1) - radius) ** 2))
        angles = np.sort(np.arctan2(q[:, 1] - cy, q[:, 0] - cx))
        arc = 2 * np.pi - np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()
        if residual <= ROUND_RMS and arc >= ROUND_ARC and radius <= ROUND_RADIUS:
            center, shape, size = np.array([cx, cy]), 'round', 2 * radius
        else:
            axes = np.linalg.svd(q - q.mean(0), full_matrices=False)[2]
            k = int(np.argmax(np.abs(axes @ away)))
            deep, face = axes[k] * np.sign(axes[k] @ away), axes[1 - k]
            along, depth = q @ face, q @ deep
            width = np.ptp(along)
            center = face * (along.max() + along.min()) / 2 + deep * (depth.min() + max(np.ptp(depth), FLAT_DEPTH * width) / 2)
            shape, size = 'flat', width
        out.append(Centroid(mean + axis * level + plane @ center, axis, float(heat[near].mean()), shape, float(size)))
    return out


def local_normals(points, camera, k=12):
    """Unit normals (N, 3) of a cloud from its k nearest points (smallest principal axis), facing the camera. Local on
    purpose: the backends' 4 cm normals round a can's silhouette toward the camera."""
    _, index = cKDTree(points).query(points, k)
    near = points[index] - points[index].mean(1, keepdims=True)
    normals = np.linalg.eigh(np.einsum('nki,nkj->nij', near, near))[1][:, :, 0]
    return normals * np.sign(((camera - points) * normals).sum(1))[:, None]


def basis(a):
    """Unit u, v with u x v = a."""
    helper = np.array((1.0, 0.0, 0.0)) if abs(a[0]) < 0.9 else np.array((0.0, 1.0, 0.0))
    u = np.cross(a, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def straight(tcp, offsets):
    """TCP poses at the 4x4 pose shifted by offsets (S, 3) (base, m)."""
    poses = np.repeat(tcp[None], len(offsets), 0)
    poses[:, :3, 3] += offsets
    return poses


def pick_paths(joints, pre, reach, leave):
    """Continuous entry through pre-grasp; lift/extraction retain a shared height-transition anchor."""
    transit = np.array([eased(joints, pre, fraction) for fraction in np.linspace(0, 1, PATH_SAMPLES)])
    return dict(entry=np.vstack([transit, reach]),
                lift=np.vstack([reach[-1], leave[:STEPS]]),
                retreat=np.vstack([leave[STEPS-1], leave[STEPS:]]))


def spline_samples(path, per_segment=4):
    """Chord-length joint knots, cubic and chord samples for checking a controller spline approximation."""
    path = np.asarray(path, float).reshape(-1, 6)
    keep = np.r_[True, abs(np.diff(path, axis=0)).max(1) > 1e-10]
    path = path[keep]
    if len(path) == 1:
        return path, np.array([0.]), np.array([0.]), keep
    knots = np.r_[0., np.cumsum(abs(np.diff(path, axis=0)).max(1))]
    knots /= knots[-1]
    times = np.concatenate([np.linspace(a, b, per_segment, endpoint=False) for a, b in zip(knots[:-1], knots[1:])]
                           +[np.array([1.])])
    cubic = CubicSpline(knots, path, bc_type='clamped')(times)
    chords = np.column_stack([np.interp(times, knots, path[:, j]) for j in range(6)])
    return np.vstack([cubic, chords]), np.r_[times, times], knots, keep


class GraspPlanner:
    """Per heatmap grasp point (best first): candidates best aligned and across the major axis first, the first
    SHORTLIST whose hand clears HAND_GAP at the grasp (certain hits dropped by PlanningScene.blocked before MuJoCo) are
    ranked by heat + W_ALIGN cos(a, cone axis) + W_AXIS across + W_CLEAR clearance (measured up to SOFT); the best
    ones get the straight-move hand checks, then IK with the arm checks, until one passes or IK_TRIES did not. The
    surviving pose of each point (score minus W_JOINT of its largest joint move) competes for the top_k. stats counts
    the candidates and why they were dropped in the last call."""

    def __init__(self, tf, top_k, cone='shelf', shelf_normal=None):
        self.tf, self.top_k, self.cone, self.stats = tf, top_k, cone, Counter()
        normal = SHELF_NORMAL.copy() if shelf_normal is None else np.asarray(shelf_normal, float)
        if np.linalg.norm(normal) == 0 or abs(normal[2]) > 1e-6:
            raise ValueError('The shelf front normal must be a nonzero horizontal base-frame vector.')
        self.shelf_normal = normal / np.linalg.norm(normal)
        self.top_pinch = False
        self.observe_only = False
        self.observation = None  # intrinsics, image shape, minimum object depth, image fill
        self.explicit = None  # the current OctMAE query point (its height sets the top insertion)
        self.nearest, self.current, self.frontal = False, None, cone == 'shelf'
        self.section = None
        _, _, _, gaps, (self.half, low, high) = fingers()
        order = np.argsort(gaps)
        self.max_gap = gaps.max()
        self.usable_gap = self.max_gap - (OPEN_EXTRA if cone == 'shelf' else FINE + 2 * MIN_MARGIN)
        self.region = lambda width: (np.interp(width, gaps[order], low[order]),  # pads' z range at an opening
                                     np.interp(width, gaps[order], high[order]))
        self.length = float((high - low).min())  # pad length along the approach
        self.rolls = np.arange(ROLLS) * 2 * np.pi / ROLLS

    def central_width(self, target, camera):
        """Estimated middle horizontal cross-section width, not an image-box width or a mass center.

        Round sections use their fitted diameter; flat sections use their observed face width.
        A missing section stays unknown rather than being classified as too wide.
        """
        sections = grasp_centroids(target, camera, target, np.ones(len(target)), axis=UP)
        if not sections:
            return None
        axis = sections[0].axis
        level = (target @ axis).min() / 2 + (target @ axis).max() / 2
        return min(sections, key=lambda section: abs(section.point @ axis - level)).size

    def __call__(self, scene, result, owner, target, camera, joints, top=False, observe_only=False):
        """scene: PlanningScene; result: the target's AffordanceResult (grasps = points to search, best first); owner:
        the target's object id in scene; target: its fused points (M, 3) base, seen from camera (3,); joints: current
        arm joints. The grasp centers are the target's grasp centroids (grasp_centroids, inside it, each with the mean
        heat of its cross-section's heatmap points). Returns the first top_k feasible centroids in mean-heat order.
        Legacy view/normal cones additionally require MIN_HEAT of the best section's heat.
        observe_only returns a collision-checked observation transit, without executable reach/leave paths."""
        self.top_pinch = top
        self.observe_only = observe_only
        self.explicit = None
        surface = target, local_normals(target, camera)  # visible points with their own normals
        modeled = scene.targets[owner][0]  # the target the hand is checked against (with its own measured surface)
        rays = (modeled - camera) / np.linalg.norm(modeled - camera, axis=1)[:, None]
        solid = voxelize(np.concatenate([modeled + rays * t for t in np.linspace(0, EXTRUDE, 6)]), 0.004)  # hidden back
        explicit = getattr(result, 'centroids', None)
        self.nearest = explicit is not None and result.fit.get('selection') == 'nearest'
        if explicit is not None:  # completion: the target's contact geometry only; obstacles stay measured
            surface, solid = (result.model_points, result.model_normals), result.solid_points
        start = scene.arm(joints, HAND_GAP, ignore=owner)[1]
        major = np.linalg.svd(target - target.mean(0), full_matrices=False)[2][0]
        if self.nearest:  # the completed volume, not the one-sided measured cloud, gives the major axis
            major = np.linalg.svd(solid - solid.mean(0), full_matrices=False)[2][0]
            self.current = self.tf.base_tcp(joints)
        self.stats, poses = Counter(), []
        self.queries = []
        heat = 1 / (1 + np.exp(-result.affordance.astype(float)))
        if explicit is not None:
            centroids = explicit
        elif top:
            # GEAL is run on the full object. Restrict its output geometrically afterwards,
            # so a hot body region cannot override the requested upper-seam policy.
            low, high = np.percentile(target[:, 2], (1, 99))
            band = min(TOP_SHARE * (high - low), self.length)
            selected = []
            for index in np.argsort(-heat):
                point = result.points[index]
                if not high - band <= point[2] <= high + FINE:
                    continue
                if all(np.linalg.norm(point - result.points[j]) >= SPACING for j in selected):
                    selected.append(int(index))
                    if len(selected) == len(result.grasps):
                        break
            result.grasps = np.array(selected, dtype=int)
            centroids = [Centroid(result.points[j].astype(float), major, float(heat[j]), 'top_seam', 0.)
                         for j in selected]
        else:
            # Front entry measures left/right at a height, even if a cropped
            # observation makes PCA mistake a can's width for its major axis.
            section_axis = UP if self.cone == 'shelf' else major
            centroids = grasp_centroids(target, camera, result.points.astype(float), heat, axis=section_axis)
            # Only sections supported by the backend's selected candidate points are searched.
            levels = result.points[result.grasps] @ section_axis
            centroids = sorted((c for c in centroids if np.any(np.abs(levels - c.point @ section_axis) <= SPACING / 2)),
                               key=lambda c: -c.heat)
        for centroid in centroids:
            if explicit is not None:
                self.explicit, self.top_pinch = centroid, centroid.mode == 'top'
            if self.cone != 'shelf' and centroid.heat < MIN_HEAT * centroids[0].heat:
                self.stats['heat: low'] += 1
                continue
            point = centroid.point
            self.section = centroid
            if self.top_pinch:
                axis = -UP  # pre-grasp is above the seam, followed by a vertical descent
            elif self.cone == 'shelf':
                axis = -self.shelf_normal
            elif self.cone == 'view':
                axis = point - camera
            else:  # -normal of the nearest heatmap point
                axis = -result.normals[np.argmin(np.linalg.norm(result.points - point, axis=1))].astype(float)
            query = dict(mode=getattr(centroid, 'mode', 'section'), point_base_m=point.tolist(),
                         rejections=[], geometry=[])
            self.queries.append(query)
            before = self.stats.copy()
            self.stats['centroid: ' + centroid.shape] += 1
            pose = self.best(scene, owner, solid, surface, point, axis / np.linalg.norm(axis), centroid.heat, major,
                             joints, start)
            query.update(feasible=pose is not None, counters=dict(self.stats-before))
            if pose is not None and (explicit is not None or
                                     all(np.linalg.norm(pose.center - other.center) >= SPACING for other in poses)):
                pose.terms.update(section_shape=centroid.shape, section_size_m=centroid.size,
                                  section_axis=centroid.axis.tolist())
                if explicit is not None:
                    pose.terms.update(mode=centroid.mode, completion=result.fit,
                                      top_insertion_m=self.insertion() if self.top_pinch else 0.)
                poses.append(pose)
                if len(poses) == self.top_k:
                    break
        return poses

    def observe_target(self, scene, target, joints):
        """Reach an individual centered view using measurements only, before detailed shape reconstruction."""
        self.stats = Counter()
        query = dict(mode='individual_observation', point_base_m=np.percentile(target, (2, 98), axis=0).mean(0).tolist(),
                     rejections=[], geometry=[], feasible=False, counters={})
        self.queries = [query]
        if self.observation is None:
            raise ValueError('Individual observation needs camera intrinsics and image shape')
        intrinsics, shape, near, fill = self.observation
        scene.open(self.max_gap)
        touching = scene.arm(joints, ARM_GAP)[1]
        for back in np.arange(0., .201, .05):
            for tilt in OBSERVATION_TILTS:
                direction = -np.cos(tilt)*self.shelf_normal-np.sin(tilt)*UP
                camera = observation_view(target, intrinsics, shape, direction, near+back, fill)
                tcp = camera @ np.linalg.inv(self.tf.tcp_camera)
                if scene.hand(tcp).min() < HAND_GAP:
                    self.stats['observation: hand'] += 1
                    self.rejection('observation: hand', scene, tcp)
                    continue
                solutions = self.tf.solve(camera, joints, starts=16)[:3]
                if not solutions:
                    self.stats['observation: IK'] += 1
                    self.rejection('observation: IK', tcp=tcp)
                for q in solutions:
                    if not all(self.clear(scene, eased(joints, q, s), ARM_GAP, touching)
                               for s in np.linspace(1, 0, PATH_SAMPLES)):
                        self.stats['observation: transit'] += 1
                        self.rejection('observation: transit', scene, tcp, q)
                        continue
                    self.stats['observation: pose'] += 1
                    query.update(feasible=True, counters=dict(self.stats))
                    center = np.asarray(query['point_base_m'])
                    return [GraspPose(center, center, tcp, self.max_gap, scene.open(self.max_gap), q,
                        np.empty((0, 6)), np.empty((0, 6)), .5,
                        dict(heat=.5, joint=float(abs(q-joints).max()), width_m=0.,
                             opening_extra_m=float(self.max_gap), observation_only=True,
                             observation_camera=camera.tolist(), observation_tilt_deg=float(np.degrees(tilt)),
                             shape_source='measured_target_only'))]
        query['counters'] = dict(self.stats)
        return []

    def candidates(self, point, a0, solid, surface, major):
        """[(4x4 TCP pose, opening, target width, cos to the cone axis a0, grasp center, offset)] per approach in the
        cone, roll and offset (fit): the pads' middle `offset` (OFFSETS) toward the camera from the point (the
        centroid) along the approach, then onto the middle of the target between the pads along the closing axis.
        surface: visible points (N, 3) and their normals."""
        e1, e2 = basis(a0)
        azimuth = np.arange(AZIMUTHS) * 2 * np.pi / AZIMUTHS
        frontal = self.cone == 'shelf' and not self.top_pinch and not self.nearest
        self.frontal = frontal
        dirs = a0[None] if (self.top_pinch and not self.nearest) or frontal else np.vstack(
            [a0] + [np.cos(t) * a0 + np.sin(t) * (np.cos(azimuth)[:, None] * e1
                                                + np.sin(azimuth)[:, None] * e2) for t in TILTS])
        dirs = dirs[dirs @ UP <= (1e-9 if self.nearest else UP_LIMIT)]  # nearest mode: never a rising approach
        local = solid[np.linalg.norm(solid - point, axis=1) < REACH] - point
        near = np.linalg.norm(surface[0] - point, axis=1) < REACH
        seen, normals = surface[0][near] - point, surface[1][near]
        if not len(local):
            return []
        # Keep the wrist camera above the jaws for the pre-grasp observation.
        rolls = np.array([0.]) if frontal else np.arange(ROLLS) * 2 * np.pi / ROLLS
        self.rolls = rolls
        cos, sin = np.cos(rolls)[:, None], np.sin(rolls)[:, None]
        out = []
        for a in dirs:
            u, v = (UP, np.cross(a, UP)) if frontal else basis(a)
            pu, pv, pz = local @ u, local @ v, local @ a
            x, y = cos * pu + sin * pv, cos * pv - sin * pu  # (roll, point): camera side and closing coordinates
            sx, sy = cos * (seen @ u) + sin * (seen @ v), cos * (seen @ v) - sin * (seen @ u)  # (roll, seen point)
            facing = np.abs(normals @ (cos * v - sin * u).T).T  # (roll, seen point): |normal . closing axis|
            offsets = OFFSETS if self.explicit is None else (-self.insertion(),) if self.top_pinch else (0.,)
            for offset in offsets:  # pads' middle `offset` toward the camera (negative: below the top point)
                out += self.fit(point, a, a0, u, v, offset, major, x, y, pz + offset, sx, sy, seen @ a + offset,
                                facing)
        return out

    def fit(self, point, a, a0, u, v, offset, major, x, y, pz, sx, sy, sz, facing):
        """Candidate rows of one approach a with the pads' middle `offset` toward the camera from the point. x, y:
        the target's coordinates across the pads and along the closing axis per roll, pz along the approach from the
        pads' middle; sx, sy, sz the same for the seen points (sz per point), facing their |normal . closing axis|.
        Kept: MIN_POINTS target points between the pads (within their half width across, half the pad length along
        the approach; MIN_COVER on each half of the pad width; MIN_POINTS of them observed), the width fits the
        opening, no observed point within BEYOND past the pads lies outside them (the widest part is enclosed),
        the surfaces the pads meet face the closing axis (ANTIPODAL) and the closing axis is MIN_ACROSS across the
        major axis. The TCP goes where the pads' middle at that opening is at the grasp center."""
        half, length = self.half, self.length / 2
        cos, sin = np.cos(self.rolls)[:, None], np.sin(self.rolls)[:, None]
        band = np.abs(x) <= half
        inside = band & (np.abs(pz) <= length)  # between the pads
        top, bottom = np.where(inside, y, -np.inf).max(-1), np.where(inside, y, np.inf).min(-1)
        frontal = self.frontal
        if frontal:
            # Measure the segmented surface, not the extruded collision voxels.
            # Use the full visible left/right silhouette across the pad's height.
            silhouette = np.abs(sx) <= half
            top = np.where(silhouette, sy, -np.inf).max(-1)
            bottom = np.where(silhouette, sy, np.inf).min(-1)
        round_section = (frontal and self.section is not None and self.section.shape == 'round'
                         and abs(self.section.axis @ UP) >= .9)
        if round_section:
            # A validated circular section supplies the occluded silhouette and
            # opposing side normals, instead of depth normals at an eroded mask edge.
            top = np.maximum(top, self.section.size / 2)
            bottom = np.minimum(bottom, -self.section.size / 2)
        width = top - bottom
        touch = (np.abs(sx) <= half) & (np.abs(sz) <= length)
        past = (np.abs(sx) <= half) & (sz > length) & (sz <= length + BEYOND)  # observed only: the hidden-back guess
        # spreads along diverging camera rays and would look wider behind any silhouette
        antipodal = np.ones(width.shape, bool)
        for side in (sy >= top[:, None] - CONTACT, sy <= bottom[:, None] + CONTACT):
            hit = touch & side
            count = hit.sum(-1)
            if self.explicit is not None:  # completed faces: both pads need supported faces along the closing axis
                antipodal &= (hit & (facing >= ANTIPODAL)).sum(-1) >= MIN_COVER
            else:
                antipodal &= (count == 0) | ((facing * hit).sum(-1) >= ANTIPODAL * count)
        if round_section:
            antipodal[:] = True  # antipodal radial normals of the fitted circle
        if frontal and self.section is not None and self.section.shape == 'flat':
            # A planar package front does not expose both side-face normals.
            # Infer opposing faces only when its central observed strip is flat
            # along the fixed approach, using the same rectangular-section model.
            for j in range(len(width)):
                face = (np.abs(sx[j]) <= half) & (np.abs(sy[j] - (top[j]+bottom[j])/2) <= .35*width[j])
                if face.sum() >= MIN_POINTS and np.ptp(np.percentile(sz[face], (10, 90))) <= 2*CONTACT:
                    antipodal[j] = True
        enclosed = ((np.where(past, sy, -np.inf).max(-1) <= top + ENCLOSE)
                    & (np.where(past, sy, np.inf).min(-1) >= bottom - ENCLOSE))
        if self.top_pinch:
            # A bag may widen below its thin seal. Target contact is allowed;
            # full-hand collision checks still protect other objects and the stand.
            enclosed = np.ones_like(enclosed)
        covered = ((inside & (x > half / 2)).sum(-1) >= MIN_COVER) & ((inside & (x < -half / 2)).sum(-1) >= MIN_COVER)
        required = width + (OPEN_EXTRA if frontal else FINE + 2 * MIN_MARGIN)
        fits = (inside.sum(-1) >= MIN_POINTS) & (required <= self.max_gap)
        if getattr(self, 'queries', None):
            finite = np.isfinite(width)
            self.queries[-1]['geometry'].append(dict(
                approach_base=a.tolist(), tested_rolls=len(width),
                width_min_max_mm=(np.array([width[finite].min(), width[finite].max()])*1000).tolist() if finite.any() else None,
                required_min_mm=float(required[finite].min()*1000) if finite.any() else None,
                maximum_opening_mm=float(self.max_gap*1000),
                insufficient_points=int((inside.sum(-1) < MIN_POINTS).sum())))
        self.stats['geom: opening'] += int((np.isfinite(width) & (required > self.max_gap)).sum())
        contact_checks = () if getattr(self, 'observe_only', False) else (
            ('cover', covered), ('enclose', enclosed), ('unseen', touch.sum(-1) >= MIN_POINTS),
            ('antipodal', antipodal))
        for name, ok in contact_checks:
            self.stats['geom: ' + name] += int((fits & ~ok).sum())
            fits &= ok
        out = []
        for j in np.flatnonzero(fits):
            side = u * cos[j, 0] + v * sin[j, 0]
            closing = np.cross(a, side)
            if not frontal and not self.nearest and 1 - abs(closing @ major) < MIN_ACROSS:
                self.stats['geom: across'] += 1
                continue
            center = point - offset * a + closing * (top[j] + bottom[j]) / 2
            low, high = self.region(width[j])  # pads along the approach (TCP frame) when they meet the target
            tcp = np.eye(4)
            tcp[:3, :3] = np.column_stack([side, closing, a])
            tcp[:3, 3] = center - (low + high) / 2 * a
            gaps = {width[j] + OPEN_EXTRA} if frontal else {
                min(width[j] + FINE + 2 * margin, self.max_gap) for margin in OPEN_MARGINS}  # margins from the
            # faces of the target's FINE boxes the hand is checked against (FINE / 2 past its surface per side)
            out += [(tcp, gap, width[j], float(a @ a0), center, offset) for gap in sorted(gaps)]
        return out

    def rejection(self, reason, scene=None, tcp=None, joints=None):
        """One representative per rejection type and query; counters retain all trials."""
        if not getattr(self, 'queries', None):
            return
        rows = self.queries[-1]['rejections']
        if any(row['reason'] == reason for row in rows):
            return
        row = dict(reason=reason)
        if tcp is not None:
            row['tcp_base_m'] = np.asarray(tcp).tolist()
        if joints is not None:
            row['joints_rad'] = np.asarray(joints).tolist()
        if scene is not None:
            row['contacts'] = scene.contact_details()
        rows.append(row)

    def best(self, scene, owner, solid, surface, point, a0, heat, major, joints, start):
        """The best GraspPose at one grasp point (approach cone axis a0), or None."""
        candidates = self.candidates(point, a0, solid, surface, major)
        self.stats['candidates'] += len(candidates)
        if self.nearest:  # nearest to the current TCP first: IK and path checks then run in that order
            candidates.sort(key=lambda row: self.nearness(row[0]))
        if self.observe_only:
            # Center the selected individual object using the camera extrinsics. Its final horizontal
            # entry pose is planned only after fresh RGB-D at this checked observation configuration.
            if self.observation is None:
                raise ValueError('Centered pre-grasp observation requires camera intrinsics and image shape')
            intrinsics, shape, near, fill = self.observation
            # The camera looks from the front along the cone axis' horizontal part; a top query point's
            # straight-down axis has none, so the inward shelf normal is used.
            front = a0-(a0 @ UP)*UP
            front = front/np.linalg.norm(front) if np.linalg.norm(front) > 1e-6 else -self.shelf_normal
            for tcp, gap, width, align, center, offset in candidates[:1]:
                scene.open(gap)
                for back in np.arange(0., .201, .05):
                    for tilt in OBSERVATION_TILTS:
                        direction = np.cos(tilt)*front-np.sin(tilt)*UP
                        camera = observation_view(surface[0], intrinsics, shape, direction, near+back, fill)
                        observation_tcp = camera @ np.linalg.inv(self.tf.tcp_camera)
                        if scene.hand(observation_tcp).min() < HAND_GAP:
                            self.rejection('observation: hand', scene, observation_tcp)
                            self.stats['observation: hand'] += 1
                            continue
                        solutions = self.tf.solve(camera, joints, starts=16)[:3]
                        if not solutions:
                            self.rejection('observation: IK', tcp=observation_tcp)
                            self.stats['observation: IK'] += 1
                        for q in solutions:
                            if not all(self.clear(scene, eased(joints, q, s), ARM_GAP, start)
                                       for s in np.linspace(1, 0, PATH_SAMPLES)):
                                self.rejection('observation: transit', scene, observation_tcp, q)
                                self.stats['observation: transit'] += 1
                                continue
                            joint = float(abs(q-joints).max())
                            self.stats['observation: pose'] += 1
                            return GraspPose(point, center, tcp, gap, scene.open(gap), q,
                                             np.empty((0, len(joints))), np.empty((0, len(joints))), heat,
                                             dict(heat=heat, align=align, axis=1-abs(tcp[:3, 1] @ major),
                                                  clear=HAND_GAP, offset=offset, joint=joint,
                                                  width_m=float(width), opening_extra_m=float(gap-width),
                                                  observation_camera=camera.tolist(), observation_only=True))
            return None
        if candidates:
            blocked = scene.blocked(np.array([row[0] for row in candidates]), ignore=owner)
            if blocked.any():
                self.rejection('hand: core', tcp=candidates[int(np.flatnonzero(blocked)[0])][0])
            self.stats['hand: core'] += int(blocked.sum())
            candidates = [row for row, hit in zip(candidates, blocked) if not hit]
        ranked = []
        prior = [W_ALIGN * align + W_AXIS * (1 - abs(tcp[:3, 1] @ major)) - W_OFFSET * offset / OFFSETS[-1]
                 for tcp, _, _, align, _, offset in candidates]
        for order in (range(len(candidates)) if self.nearest else np.argsort(prior)[::-1]):
            tcp, gap, width, align, center, offset = candidates[order]
            scene.open(gap)
            self.stats['hand checked'] += 1
            if scene.hand(tcp, ignore=owner).min() >= HAND_GAP:
                clear = float(np.delete(scene.hand(tcp, SOFT, ignore=owner), owner + 1).min())
                axis = 1 - abs(tcp[:3, 1] @ major)
                ranked.append((heat + prior[order] + W_CLEAR * clear / SOFT, tcp, gap, width,
                               dict(heat=heat, align=align, axis=axis, clear=clear, offset=offset,
                                    width_m=float(width), opening_extra_m=float(gap - width),
                                    approach=self.cone, shelf_normal=self.shelf_normal.tolist(),
                                    lift_m=LIFT, retreat_m=RETREAT), center))
                if len(ranked) == SHORTLIST:
                    break
            else:
                self.stats['hand: pose'] += 1
                self.rejection('hand: pose', scene, tcp)
        tries, found = 0, []
        for score, tcp, gap, width, terms, center in (ranked if self.nearest else sorted(ranked, key=lambda row: -row[0])):
            reach, leave = self.moves(tcp)
            scene.open(gap)
            if any(scene.hand(T, ignore=owner).min() < HAND_GAP for T in reach[::2]):
                self.rejection('hand: reach', scene, tcp)
                self.stats['hand: reach'] += 1
                continue
            scene.open(width)  # closed on the target, which now moves with the hand
            if any(scene.hand(T, ignore=owner).min() < HAND_GAP for T in leave[::2]):
                self.rejection('hand: leave', scene, tcp)
                self.stats['hand: leave'] += 1
                continue
            plan = self.plan_arm(scene, owner, tcp, gap, width, joints, start)
            if plan is not None:
                self.stats['pose'] += 1
                joint = float(np.abs(plan[0] - joints).max())
                pose = GraspPose(point, center, tcp, gap, scene.open(gap), *plan, score - W_JOINT * joint / np.pi,
                                 dict(terms, joint=joint))
                if not self.nearest:
                    return pose
                found.append(pose)  # the next nearest by TCP may still need less joint motion
                if len(found) == NEAREST:
                    break
                continue
            tries += 1
            if tries == IK_TRIES:
                self.stats['search: IK budget exhausted'] += 1
                break
        return min(found, key=lambda pose: pose.terms['joint']) if found else None

    def insertion(self):
        """m the pads' middle goes below an explicit top point: half the completed height, at most 40 % of a pad."""
        return min(self.explicit.height / 2, .4 * self.length)

    def nearness(self, tcp):
        """Rotation (rad) plus travel (per TURN m) from the current TCP to the candidate's pre-grasp TCP: the order
        in which nearest-joint selection tries candidates (the joints are only known after IK)."""
        rotation = np.arccos(np.clip((np.trace(self.current[:3, :3].T @ tcp[:3, :3]) - 1) / 2, -1.0, 1.0))
        travel = np.linalg.norm(tcp[:3, 3] - PRE * tcp[:3, 2] - self.current[:3, 3])
        return rotation + travel / TURN

    @staticmethod
    def moves(tcp):
        """TCP poses (pre-grasp -> grasp, STEPS) and (lift then retreat, 2 STEPS) of a grasp pose."""
        s = np.linspace(1, STEPS, STEPS)[:, None] / STEPS
        a = tcp[:3, 2]
        reach = straight(tcp, -(1 - s) * PRE * a)
        lift = straight(tcp, s * LIFT * UP)
        return reach, np.concatenate([lift, straight(lift[-1], -s * RETREAT * a)])

    def plan_arm(self, scene, owner, tcp, gap, width, joints, start):
        """(pre-grasp joints, reach joints, leave joints) of a grasp pose whose arm moves are clear, or None."""
        reach_poses, leave_poses = self.moves(tcp)
        pre = straight(tcp, -PRE * tcp[None, :3, 2])[0]
        solutions = self.tf.solve(pre @ self.tf.tcp_camera, joints, starts=16)[:3]
        if not solutions:
            self.rejection('arm: no IK', tcp=pre)
            self.stats['arm: no IK'] += 1
        for q in solutions:
            scene.open(gap)
            if not all(self.clear(scene, eased(joints, q, s), ARM_GAP, start, owner)
                       for s in np.linspace(1, 0, PATH_SAMPLES)):
                self.rejection('arm: transit', scene, pre, q)
                self.stats['arm: transit'] += 1
                continue
            reach = self.chain(q, reach_poses)
            if reach is None or not all(self.clear(scene, p, HAND_GAP, start, owner) for p in reach):
                self.rejection('arm: reach ' + ('IK' if reach is None else 'contact'),
                               scene if reach is not None else None, tcp, q)
                self.stats['arm: reach ' + ('IK' if reach is None else 'contact')] += 1
                continue
            scene.open(width)
            leave = self.chain(reach[-1], leave_poses)
            if leave is None or not all(self.clear(scene, p, HAND_GAP, start, owner) for p in leave):
                self.rejection('arm: leave ' + ('IK' if leave is None else 'contact'),
                               scene if leave is not None else None, tcp, reach[-1])
                self.stats['arm: leave ' + ('IK' if leave is None else 'contact')] += 1
                continue
            paths = pick_paths(joints, q, reach, leave)
            margins = np.r_[np.full(PATH_SAMPLES, ARM_GAP), np.full(len(reach), HAND_GAP)]
            scene.open(gap)
            if not self.smooth_path(scene, paths['entry'], margins, start, owner):
                self.stats['arm: spline entry'] += 1
                continue
            scene.open(width)
            if not self.smooth_path(scene, paths['lift'], np.full(len(paths['lift']), HAND_GAP), start, owner):
                self.stats['arm: spline lift'] += 1
                continue
            if not self.smooth_path(scene, paths['retreat'], np.full(len(paths['retreat']), HAND_GAP), start, owner):
                self.stats['arm: spline retreat'] += 1
                continue
            return q, reach, leave
        return None

    def smooth_path(self, scene, path, margins, touching, owner):
        samples, times, knots, keep = spline_samples(path)
        margins = np.asarray(margins)[keep]
        for q, margin in zip(samples, np.interp(times, knots, margins)):
            if ((q < self.tf.lo) | (q > self.tf.hi)).any():
                self.rejection('arm: spline joint limit', joints=q)
                return False
            if not self.clear(scene, q, margin, touching, owner):
                self.rejection('arm: spline contact', scene, joints=q)
                return False
        return True

    @staticmethod
    def clear(scene, q, gap, start, ignore=None):
        """Arm at q keeps gap from every object (but `ignore`) and adds no self contact."""
        distance, pairs = scene.arm(q, gap, ignore=ignore)
        if ignore is not None:
            distance = np.delete(distance, ignore + 1)
        return distance.min() >= gap and pairs <= start

    def chain(self, q, poses):
        """Joints (S, 6) through the TCP poses from q, each IK step started at the last; None on a miss or a jump."""
        tf, path = self.tf, []
        for T in poses:
            step, converged = solve_ik(tf.model, tf.data, tf.site, q, T[:3, 3], T[:3, :3], iters=100)
            if not converged or np.abs(step - q).max() > JUMP:
                return None
            path.append(step)
            q = step
        return np.array(path)
