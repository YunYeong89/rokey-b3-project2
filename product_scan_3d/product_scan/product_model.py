"""Measured-reference geometry fitted to observations, without altering raw scans.

Rigid dimensions come from the catalog. Flexible bags are pillow-shaped film tubes
(product_scan.pillow) whose size is estimated within the catalog slack; they are an
idealised shape, not a claim to recover the material surface. All exported artifacts
carry the product reference and observation agreement separately.
"""

from dataclasses import dataclass, asdict, field
from itertools import permutations, product as combinations
from pathlib import Path
import json

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import pillow
from .catalog import FAMILIES
from .reconstruction import convex_geometry, Model, ply_bytes
from .surface_merge import load_observed, _centre_xy


def size_xyz(family, dims):
    if family == 'can':
        return np.array([dims[0], dims[0], dims[1]])
    if family == 'cup':
        return np.array([max(dims[:2]), max(dims[:2]), dims[2]])
    return np.asarray(dims)


def support_height(family, dims, rotation, seal=None):
    if family == 'bag':
        return pillow.support_height(dims, rotation, _seal(seal))
    z = rotation[2]
    if family == 'can':
        return dims[0] / 2 * np.linalg.norm(z[:2]) + dims[1] / 2 * abs(z[2])
    if family == 'cup':
        top, bottom, height = dims
        radial = np.linalg.norm(z[:2])
        return -min(-height / 2 * z[2] - bottom / 2 * radial,
                    height / 2 * z[2] - top / 2 * radial)
    return float(np.abs(z) @ (dims / 2))  # box


def _seal(seal):
    return pillow.DEFAULT_SEAL_M if seal is None else seal


def project_local(points, family, dims, seal=None):
    """Project to the reference boundary; points on it stay where they are."""
    if family == 'box':
        half = dims / 2
        q = np.clip(points, -half, half)
        inside = (np.abs(points) <= half).all(axis=1)
        axis = np.argmin(half - np.abs(points[inside]), axis=1)
        rows = np.flatnonzero(inside)
        q[rows, axis] = np.where(points[rows, axis] >= 0, half[axis], -half[axis])
        return q
    if family == 'bag':
        return pillow.project(points, dims, _seal(seal))
    radial = np.linalg.norm(points[:, :2], axis=1)
    direction = points[:, :2] / np.maximum(radial[:, None], 1e-12)
    direction[radial < 1e-12] = [1, 0]
    if family == 'can':
        top, bottom, height = dims[0], dims[0], dims[1]
    else:
        top, bottom, height = dims
    # Closest boundary in the (radius,z) profile; no fictitious surface on the axis.
    rz = np.c_[radial, points[:, 2]]
    segments = [(np.array([bottom / 2, -height / 2]), np.array([top / 2, height / 2])),
                (np.array([0, -height / 2]), np.array([bottom / 2, -height / 2])),
                (np.array([0, height / 2]), np.array([top / 2, height / 2]))]
    candidates = []
    for a, b in segments:
        delta = b - a
        t = np.clip((rz - a) @ delta / (delta @ delta), 0, 1)
        candidates.append(a + t[:, None] * delta)
    values = np.stack(candidates, axis=1)
    nearest = np.argmin(np.sum((values - rz[:, None]) ** 2, axis=2), axis=1)
    result = values[np.arange(len(points)), nearest]
    return np.c_[direction * result[:, :1], result[:, 1]]


def residual_local(points, family, dims, seal=None):
    if family == 'box':
        q = np.abs(points) - dims / 2
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
    if family == 'bag':
        return pillow.signed_distance(points, dims, _seal(seal))
    if family == 'can':
        top, bottom, height = dims[0], dims[0], dims[1]
    else:
        top, bottom, height = dims
    radius = bottom / 2 + (top - bottom) / 2 * (points[:, 2] / height + .5)
    inside = ((np.abs(points[:, 2]) <= height / 2)
              & (np.linalg.norm(points[:, :2], axis=1) <= radius))
    projected = project_local(points, family, dims)
    distance = np.linalg.norm(points - projected, axis=1)
    return np.where(inside, -distance, distance)


def geometry(family, dims, seal=None):
    """Canonical, centred, closed proxy; details deliberately omitted."""
    if family == 'bag':
        v, f = pillow.mesh(dims, _seal(seal))
        volume, centre = pillow.volume_centroid(v, f)
        return v, f, centre, volume
    if family in ('can', 'cup'):
        if family == 'can':
            top, bottom, height = dims[0], dims[0], dims[1]
        else:
            top, bottom, height = dims
        angle = np.arange(128) * 2 * np.pi / 128
        vertices = np.vstack([np.c_[r * np.cos(angle), r * np.sin(angle), np.full(128, z)]
                              for r, z in ((bottom / 2, -height / 2), (top / 2, height / 2))])
    else:
        vertices = np.array(list(combinations((-1., 1.), repeat=3))) * dims / 2
    v, f, _, centre, volume = convex_geometry(vertices)
    return v, f, centre, volume


@dataclass
class ReferenceFit:
    product: object
    dimensions: np.ndarray
    base_from_model: np.ndarray
    observed: np.ndarray
    projected: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    quality: dict
    volume: float
    centroid: np.ndarray
    image_views: list = field(default_factory=list)


def fit_reference(points, product, support_z, voxel, inverted=False, *, image_views=None):
    points = np.asarray(points, float)
    if len(points) < 100 or not np.isfinite(points).all():
        raise ValueError('Not enough finite observations for a product reference')
    family, nominal = product.family, product.dimensions_m
    seal = product.seal_m
    images = image_views or []
    silhouette_images = []
    if images:
        from .image_fusion import silhouette_views, silhouette_residual
        silhouette_images = silhouette_views(images)
    nominal_vertices = geometry(family, nominal, seal)[0] if silhouette_images else None
    rng = np.random.default_rng(63)
    sample = points[rng.choice(len(points), min(3500, len(points)), replace=False)]
    silhouette_weight = np.sqrt(len(sample) / (64 * len(silhouette_images))) if silhouette_images else 0.
    centre = _centre_xy(points)
    seeds = []
    if family in ('can', 'cup'):
        seeds = [np.diag([1., -1., -1.]) if inverted else np.eye(3)]
    else:
        seeds = [Rotation.from_euler('z', value, degrees=True).as_matrix() for value in (0, 45, 90, 135)]
        covariance = np.cov(points.T)
        basis = np.linalg.eigh(covariance)[1]
        for order in permutations(range(3)):
            for signs in combinations((-1., 1.), repeat=3):
                r = basis[:, order] * signs
                if np.linalg.det(r) > 0:
                    seeds.append(r)
    rotational = 2 if family in ('can', 'cup') else 3
    flexible = family == 'bag'
    slack = np.array([product.slack_mm[k] for k in FAMILIES[family][1]]) / 1000 if flexible else None
    upright_sign = -1 if inverted else 1
    initial = np.r_[centre, np.zeros(rotational), nominal if flexible else []]
    lower = np.r_[points[:, :2].min(axis=0) - .02, np.full(rotational, -.35), nominal - slack if flexible else []]
    upper = np.r_[points[:, :2].max(axis=0) + .02, np.full(rotational, .35), nominal + slack if flexible else []]

    def solve(seed, start, budget):
        def decode(x):
            angle = np.r_[x[2:4], 0.] if rotational == 2 else x[2:5]
            r = Rotation.from_rotvec(angle).as_matrix() @ seed
            dims = x[-3:] if flexible else nominal
            c = np.r_[x[:2], support_z + support_height(family, dims, r, seal)]
            return r, c, dims
        def residual(x):
            r, c, dims = decode(x)
            value = residual_local((sample - c) @ r, family, dims, seal)
            if silhouette_images:
                vertices = nominal_vertices * (dims / nominal) if flexible else nominal_vertices
                value = np.r_[value, silhouette_weight * silhouette_residual(vertices @ r.T + c, silhouette_images)]
            if flexible:
                value = np.r_[value, (dims - nominal) / slack * voxel]
            return value
        solved = least_squares(residual, start, bounds=(lower, upper),
                               loss='soft_l1', f_scale=max(.0005, voxel / 2),
                               x_scale='jac', max_nfev=budget)
        score = float(np.mean(np.minimum(np.abs(residual(solved.x)), .02)))
        return seed, score, solved, decode

    # A bag's distance is slower to evaluate: a short fit from every start, then finish
    # the best few and the best one with the expected up direction.
    tried = [solve(seed, initial, 12 if flexible else 100) for seed in seeds]
    if flexible:
        ranked = sorted(tried, key=lambda row: row[1])
        keep = ranked[:3]
        expected = [row for row in ranked if upright_sign * row[3](row[2].x)[0][2, 2] > .5]
        if expected and not any(row is expected[0] for row in keep):
            keep.append(expected[0])
        tried = [solve(seed, solved.x, 100) for seed, _, solved, _ in keep]
    best = None
    for seed, score, solved, decode in tried:
        if (best is None or score < best[0] - voxel * .01
                or (abs(score - best[0]) <= voxel * .01
                    and upright_sign * decode(solved.x)[0][2, 2] > upright_sign * best[2][0][2, 2])):
            best = (score, solved, decode(solved.x))
    _, solved, (r, c, dims) = best
    local = (points - c) @ r
    projected_local = project_local(local, family, dims, seal)
    residual = np.linalg.norm(local - projected_local, axis=1)
    tolerance = product.fit_tolerance_mm / 1000
    within = float(np.mean(residual <= tolerance))
    p90 = float(np.quantile(residual, .9))
    singular = np.linalg.svd(solved.jac[:len(sample)], compute_uv=False)
    rank = int(np.sum(singular > max(singular[0] * 1e-5, 1e-8)))
    observable = rank == len(solved.x)
    accepted = within >= .90 and p90 <= tolerance and observable and solved.success
    at_limit = bool(flexible and np.any(np.abs(dims - nominal) >= slack * .99))
    accepted = accepted and not at_limit
    tf = np.eye(4); tf[:3, :3] = r; tf[:3, 3] = c
    v, f, centroid, volume = geometry(family, dims, seal)
    quality = {'status': 'reference_consistent' if accepted else 'review_required',
               'dimensions_source': 'catalog_fixed' if not flexible else 'catalog_bounded_fit',
               'reference_dimensions_mm': dict(product.dimensions_mm),
               'model_dimensions_mm': dict(zip(FAMILIES[family][1], (dims * 1000).tolist())),
               'pose_observable': observable, 'solver_converged': bool(solved.success),
               'fit_tolerance_mm': product.fit_tolerance_mm,
               'dimension_limit_reached': at_limit,
               'observed_bounds_quantile_mm': ((np.quantile(local, .995, axis=0)
                                                - np.quantile(local, .005, axis=0)) * 1000).tolist(),
               'observed_to_reference_median_mm': float(np.median(residual) * 1000),
               'observed_to_reference_p90_mm': p90 * 1000, 'within_tolerance': within,
               'pose': 'inverted' if inverted else 'upright',
               'note': 'Dimensions are manual references, not proof of camera accuracy. Fine details are omitted.'}
    if family == 'can':
        radial = np.linalg.norm(local[:, :2], axis=1)
        body = (np.abs(local[:, 2]) < nominal[1] * .3) & (radial > nominal[0] * .25)
        if body.sum() >= 30:
            quality['observed_body_diameter_mm'] = float(2 * np.median(radial[body]) * 1000)
    if images:
        pixel_error = np.abs(silhouette_residual(v @ r.T + c, silhouette_images, metric=False))
        tolerance_px = min(i.payload['meta']['capture_settings']['silhouette_tolerance_px'] for i in images)
        p90_px = float(np.quantile(pixel_error, .9)) if len(pixel_error) else None
        quality['silhouette'] = dict(views_used=len(silhouette_images), p90_px=p90_px,
                                     tolerance_px=tolerance_px, residual_weight=float(silhouette_weight),
                                     constraint='RGB outline + depth + catalog dimensions')
        if p90_px is None or p90_px > tolerance_px:
            quality['status'] = 'review_required'
    return ReferenceFit(product, dims.copy(), tf, points.copy(), projected_local @ r.T + c,
                        v, f, quality, volume, centroid, images)


def build_reference(sessions, settings, product, corrections=None, remove_robot=False, robot_padding_m=None, *, use_images=False):
    corrections = corrections or [None] * len(sessions)
    if len(sessions) not in (1, 2) or len(settings) != len(sessions) or len(corrections) != len(sessions):
        raise ValueError('Reference reconstruction needs one or two sessions with matching settings/corrections')
    fits, observations = [], []
    for i, (folder, scan, correction) in enumerate(zip(sessions, settings, corrections)):
        observed = load_observed(folder, scan, correction, remove_robot, robot_padding_m, use_images=use_images)
        fit = fit_reference(observed.points, product, scan.support_z_m, scan.voxel_m, inverted=i == 1,
                            image_views=observed.image_views)
        fits.append(fit); observations.append(observed)
    # Transform observations through the fitted reference frames, not an unobservable axial yaw.
    up = fits[0]
    yaw, appearance = 0., None
    if use_images and len(fits) == 2:
        from .image_fusion import appearance_yaw
        yaw, appearance = appearance_yaw(fits[0], fits[1], observations[0].image_views, observations[1].image_views)
    clouds, cleaning = [], {}
    transforms = []
    images = []
    for i, (fit, observed) in enumerate(zip(fits, observations)):
        rotation = np.eye(4)
        if i == 1:
            rotation[:3, :3] = Rotation.from_euler('z', yaw).as_matrix()
        transform = up.base_from_model @ rotation @ np.linalg.inv(fit.base_from_model)
        local = (fit.observed - fit.base_from_model[:3, 3]) @ fit.base_from_model[:3, :3]
        clouds.append(local @ rotation[:3, :3].T @ up.base_from_model[:3, :3].T + up.base_from_model[:3, 3])
        if i == 0 or appearance is None or appearance['status'] == 'aligned':
            images.extend(image.aligned(transform) for image in observed.image_views)
        transforms.append(transform.tolist())
        cleaning[str(i)] = observed.report
    combined = np.concatenate(clouds)
    if product.family == 'bag' and len(fits) > 1:
        differences = np.abs(fits[0].dimensions - fits[1].dimensions)
        slack = np.array([product.slack_mm[k] for k in FAMILIES[product.family][1]]) / 1000
        if (differences > slack).any():
            up.quality['status'] = 'review_required'
            up.quality['deformation_warning'] = 'Bag shape changed between sessions; a single rigid alignment is only an envelope estimate'
    local = (combined - up.base_from_model[:3, 3]) @ up.base_from_model[:3, :3]
    model_points = project_local(local, product.family, up.dimensions, product.seal_m) @ up.base_from_model[:3, :3].T + up.base_from_model[:3, 3]
    combined_error = np.linalg.norm(combined - model_points, axis=1)
    combined_within = float(np.mean(combined_error <= product.fit_tolerance_mm / 1000))
    combined_p90 = float(np.quantile(combined_error, .9) * 1000)
    vertices_world = up.vertices @ up.base_from_model[:3, :3].T + up.base_from_model[:3, 3]
    quality = {'method': 'catalog_reference', 'product': product.snapshot(),
               'capture_product_references': [json.loads((Path(p) / 'session.json').read_text()).get('product') for p in sessions],
               'input_sessions': [str(p) for p in sessions],
               'scan_settings': [asdict(s) for s in settings],
               'camera_corrections': [None if c is None else {
                   'matrix': c.matrix.tolist(), 'camera_frame': c.camera_frame,
                   'validated_files': 'any (hand-eye)' if c.files is None else sorted(c.files)} for c in corrections],
               'table_removed': True, 'robot_removed': remove_robot,
               'robot_padding_m': robot_padding_m,
               'status': ('reference_consistent' if all(f.quality['status'] == 'reference_consistent' for f in fits)
                          and combined_within >= .90 and combined_p90 <= product.fit_tolerance_mm else 'review_required'),
               'combined_observed_to_model_p90_mm': combined_p90,
               'combined_within_tolerance': combined_within,
               'sessions': [f.quality for f in fits],
               'alignment': transforms, 'coordinate_frame': 'upright_table_aligned_base',
               'azimuth_policy': ('axial rotation unresolved; no label or marker alignment'
                                  if product.family in ('can', 'cup') else
                                  'geometry only; symmetry-equivalent orientations may differ'),
               'base_from_model': up.base_from_model.tolist(),
               'model_size_m': size_xyz(product.family, up.dimensions).tolist(),
               'observed_bounds_m': np.ptp(combined, axis=0).tolist(),
               'model_volume_m3': up.volume,
               'volume_definition': 'ideal proxy exterior; not capacity or actual material volume',
               'watertight': True, 'inferred_surface': True,
               'note': 'Raw observations and model-projected points are separate; fitting references does not calibrate the sensor.'}
    if use_images:
        up.image_views = images
        quality['images_used'] = True
        quality['appearance_alignment'] = appearance
        quality['appearance_sessions_used'] = [str(sessions[0])] + ([str(sessions[1])] if len(sessions) == 2 and appearance['status'] == 'aligned' else [])
        if appearance is not None and appearance['status'] == 'aligned':
            quality['azimuth_policy'] = 'RGB label profiles resolve symmetry-equivalent yaw; 5 degree sampling'
    return up, combined, model_points, vertices_world, quality, cleaning


def registration_model(result):
    fit, observed, projected, vertices, quality, cleaning = result
    if (fit.product.family == 'bag' or quality['status'] != 'reference_consistent'
            or fit.base_from_model[2, 2] < np.cos(np.deg2rad(5))):
        raise ValueError('Reference needs review, is tilted, or is deformable; inspect preview instead of registering grasp data')
    height = size_xyz(fit.product.family, fit.dimensions)[2]
    shift = np.array([0., 0., height / 2])
    vertices = fit.vertices + shift
    _, _, equations, centre, volume = convex_geometry(vertices)
    points = (projected - fit.base_from_model[:3, 3]) @ fit.base_from_model[:3, :3] + shift
    tf = fit.base_from_model.copy()
    tf[:3, 3] -= tf[:3, :3] @ shift
    point_colors = vertex_colors = None
    if fit.image_views:
        from .image_fusion import colorize, vertex_normals
        point_colors, point_valid = colorize(projected, fit.image_views, fit.product.fit_tolerance_mm / 1000)
        vertex_colors, vertex_valid = colorize(result[3], fit.image_views, fit.product.fit_tolerance_mm / 1000,
                                                vertex_normals(result[3], fit.faces))
        quality['appearance'] = dict(projected_color_fraction=float(point_valid.mean()),
                                     mesh_vertex_color_fraction=float(vertex_valid.mean()),
                                     unobserved_color_rgb=[160, 160, 160])
    return Model(points, vertices, fit.faces, equations, centre, volume,
                 size_xyz(fit.product.family, fit.dimensions), tf, point_colors, vertex_colors)


def export_reference(output, result):
    fit, observed, projected, vertices, quality, cleaning = result
    output = Path(output)
    if output.exists():
        raise ValueError(f'Output already exists: {output}')
    output.mkdir(parents=True)
    point_colors = model_colors = mesh_colors = None
    if fit.image_views:
        from .image_fusion import colorize, vertex_normals, export_textures
        tolerance = max(.004, fit.product.fit_tolerance_mm / 1000)
        point_colors, valid_points = colorize(observed, fit.image_views, tolerance)
        model_colors, valid_model = colorize(projected, fit.image_views, tolerance)
        mesh_colors, valid_mesh = colorize(vertices, fit.image_views, tolerance, vertex_normals(vertices, fit.faces))
        quality['appearance'] = dict(observed_color_fraction=float(valid_points.mean()),
                                     projected_color_fraction=float(valid_model.mean()),
                                     mesh_vertex_color_fraction=float(valid_mesh.mean()),
                                     **export_textures(output, vertices, fit.faces, fit.image_views, tolerance))
    # mesh/cloud aliases preserve the old viewer workflow, but the metadata is explicit.
    for name, points, faces, colors, role in (
        ('observed_cloud.ply', observed, None, point_colors, 'measured_filtered_observations'),
        ('model_cloud.ply', projected, None, model_colors, 'model_projected_not_raw_measurement'),
        ('cloud.ply', observed, None, point_colors, 'measured_filtered_observations'),
        ('model_mesh.ply', vertices, fit.faces, mesh_colors, 'ideal_catalog_reference'),
        ('mesh.ply', vertices, fit.faces, mesh_colors, 'ideal_catalog_reference')):
        data = ply_bytes(points, faces, colors=colors).replace(b'format ascii 1.0\n',
                ('format ascii 1.0\ncomment role ' + role + '\ncomment units m\n').encode(), 1)
        (output / name).write_bytes(data)
    (output / 'summary.json').write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'quality.json').write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'cleaning.json').write_text(json.dumps(cleaning, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'product.json').write_text(json.dumps(fit.product.snapshot(), ensure_ascii=False, indent=2), encoding='utf-8')
