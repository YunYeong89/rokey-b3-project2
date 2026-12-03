"""Observed-surface fusion of upright/flipped scans, without rotational symmetry.

Rigid alignment preserves scale. Several yaw initializations and independent
holdout points validate overlap. Unsupported observations are recorded and never
deleted from capture files. Poisson inference is trimmed to observed support.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .reconstruction import voxel_average
from .session import read_views, transform_points, validate_transform


@dataclass
class Observed:
    points: np.ndarray
    normals: np.ndarray
    height: float
    report: dict
    rejected: np.ndarray
    support_z: float = 0.0
    image_views: list = field(default_factory=list)


@dataclass
class SurfaceMerged:
    points: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    volume_m3: float | None
    quality: dict
    alignment: dict
    cleaning: dict
    rejected: np.ndarray
    up_points: np.ndarray
    down_points: np.ndarray


def _open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError('Surface merge needs Open3D: python -m pip install -e ".[mesh]"') from exc
    return o3d


def _statistical_mask(points, voxel):
    if len(points) < 12:
        return np.zeros(len(points), dtype=bool)
    distances = cKDTree(points).query(points, k=min(12, len(points)))[0][:, 1:].mean(axis=1)
    median = np.median(distances)
    mad = np.median(np.abs(distances - median))
    return distances <= median + max(4 * mad, 2 * voxel)


def _normals(points, camera, voxel):
    o3d = _open3d()
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * voxel, max_nn=32))
    cloud.orient_normals_towards_camera_location(camera)
    return np.asarray(cloud.normals).copy()


def _local_surface_mask(points, voxel):
    """Reject spikes beside a well supported plane, preserving nonplanar edges."""
    if len(points) < 24:
        return np.ones(len(points), dtype=bool)
    distance, index = cKDTree(points).query(points, k=min(40, len(points)),
                                           distance_upper_bound=5 * voxel)
    valid = np.isfinite(distance[:, 1:])
    neighbours = points[np.where(valid, index[:, 1:], 0)]
    total = np.maximum(valid.sum(axis=1), 1)
    centre = (neighbours * valid[:, :, None]).sum(axis=1) / total[:, None]
    delta = (neighbours - centre[:, None]) * valid[:, :, None]
    covariance = np.einsum('nki,nkj->nij', delta, delta) / total[:, None, None]
    values, vectors = np.linalg.eigh(covariance)
    normal = vectors[:, :, 0]
    plane = (valid.sum(axis=1) >= 12) & (values[:, 0] < .15 * values[:, 1])
    residual = np.abs(np.einsum('nki,ni->nk', neighbours - centre[:, None], normal))
    # Missing neighbours must not make a sparse patch look artificially precise.
    residual[~valid] = np.inf
    ordered = np.sort(residual, axis=1)
    spread = ordered[np.arange(len(points)), np.minimum(valid.sum(axis=1) // 2, ordered.shape[1] - 1)]
    offset = np.abs(np.einsum('ni,ni->n', points - centre, normal))
    return ~plane | (offset <= np.maximum(voxel, 4 * spread))


def _fuse(points, normals, voxel):
    _, inverse, counts = np.unique(np.floor(points / voxel).astype(np.int64),
                                    axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 3)); normal_sums = np.zeros_like(sums)
    np.add.at(sums, inverse, points)
    np.add.at(normal_sums, inverse, normals)
    length = np.linalg.norm(normal_sums, axis=1)
    valid = length > .1
    return sums[valid] / counts[valid, None], normal_sums[valid] / length[valid, None]


def _main_component(points, voxel):
    pairs = cKDTree(points).query_pairs(2.5 * voxel, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(points), len(points)))
    count, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    largest = sizes.argmax()
    if sizes[largest] < .85 * len(points):
        raise ValueError('Several substantial disconnected surfaces remain; check ROI or add overlapping views')
    return labels == largest


def load_observed(folder, settings, correction=None, remove_robot=False, robot_padding_m=None, *, use_images=False):
    reports = []
    image_views = [] if use_images else None
    frames, poses = read_views(folder, settings, correction, remove_table=True,
                              remove_robot=remove_robot, robot_padding_m=robot_padding_m,
                              skip_bad_views=True, view_report=reports, image_views=image_views)
    accepted = [r for r in reports if r['status'] == 'accepted']
    voxel = settings.voxel_m
    samples = []
    rejected = []
    for frame, row in zip(frames, accepted):
        sample = voxel_average(frame, voxel)
        mask = _statistical_mask(sample, voxel)
        row['sampled_points'] = len(sample)
        row['isolated_points_removed'] = int((~mask).sum())
        rejected.append(sample[~mask]); samples.append(sample[mask])
    trees = [cKDTree(p) for p in samples]
    for i, (sample, row) in enumerate(zip(samples, accepted)):
        mask = np.zeros(len(sample), dtype=bool)
        for j, tree in enumerate(trees):
            if i != j:
                mask |= np.isfinite(tree.query(sample, distance_upper_bound=2 * voxel)[0])
        row['confirmed_fraction'] = float(mask.mean()) if len(mask) else 0.0
        if mask.sum() < settings.min_points_per_view or row['confirmed_fraction'] < .15:
            row.update(status='excluded', reason='Too little surface confirmed by other captures')
            mask[:] = False
    if sum(r['status'] == 'accepted' for r in accepted) < settings.min_views:
        raise ValueError(f'Need at least {settings.min_views} overlapping usable captures after denoising')
    good_indices = [i for i, row in enumerate(accepted) if row['status'] == 'accepted']
    stable_masks = [np.zeros(len(p), dtype=bool) for p in samples]
    while True:
        excluded = []
        for i in good_indices:
            mask = np.zeros(len(samples[i]), dtype=bool)
            for j in good_indices:
                if i != j:
                    mask |= np.isfinite(trees[j].query(samples[i], distance_upper_bound=2 * voxel)[0])
            stable_masks[i] = mask
            if mask.sum() < settings.min_points_per_view:
                excluded.append(i)
                accepted[i].update(status='excluded', reason='Support disappeared after other bad captures were excluded')
        if not excluded:
            break
        good_indices = [i for i in good_indices if i not in excluded]
        if len(good_indices) < settings.min_views:
            raise ValueError(f'Need at least {settings.min_views} mutually supported usable captures')
    points, normals = [], []
    for i, (sample, row) in enumerate(zip(samples, accepted)):
        # Excluded captures must not be the sole evidence supporting another one.
        mask = stable_masks[i] if i in good_indices else np.zeros(len(sample), dtype=bool)
        rejected.append(sample[~mask])
        row['retained_points'] = int(mask.sum())
        if mask.sum() < 12:
            continue
        points.append(sample[mask])
        normals.append(_normals(sample[mask], poses[i, :3, 3], voxel))
    if not points:
        raise ValueError('No confirmed product surface remains')
    fused, normal = _fuse(np.concatenate(points), np.concatenate(normals), voxel)
    mask = _statistical_mask(fused, voxel) & _local_surface_mask(fused, voxel)
    rejected.append(fused[~mask]); fused, normal = fused[mask], normal[mask]
    if len(fused) < 200:
        raise ValueError('Too few confirmed surface samples; capture more overlapping views')
    mask = _main_component(fused, voxel)
    rejected.append(fused[~mask]); fused, normal = fused[mask], normal[mask]
    lo, hi = np.asarray(settings.roi_min_m), np.asarray(settings.roi_max_m)
    lower, upper = np.quantile(fused, [.005, .995], axis=0)
    if (lower[:2] < lo[:2] + voxel).any() or (upper > hi - voxel).any():
        raise ValueError('Product reaches the ROI wall; enlarge the ROI and recapture')
    height = float(np.quantile(fused[:, 2], .995) - settings.support_z_m)
    if height < 8 * voxel:
        raise ValueError('Product is too small relative to voxel_m')
    rejected = np.concatenate(rejected)
    report = {'session': str(folder), 'views': reports, 'retained_points': len(fused),
              'rejected_sample_observations': len(rejected),
              'note': 'Counts are sampled observations, not original camera pixels. Raw captures are unchanged.'}
    kept_images = ([image_views[i] for i in good_indices] if image_views is not None else [])
    return Observed(fused, normal, height, report, rejected, settings.support_z_m, kept_images)


def _distance_score(source, target, distance, source_normals=None, target_normals=None):
    forward, ti = cKDTree(target).query(source)
    backward, si = cKDTree(source).query(target)
    metrics = {'source_overlap': float(np.mean(forward <= distance)),
               'target_overlap': float(np.mean(backward <= distance)),
               'source_p90_mm': float(np.quantile(forward, .9) * 1000),
               'target_p90_mm': float(np.quantile(backward, .9) * 1000),
               'trimmed_mean_mm': float(np.mean(np.r_[np.minimum(forward, distance * 2),
                                                        np.minimum(backward, distance * 2)]) * 1000)}
    if source_normals is not None and target_normals is not None:
        plane_f = np.abs(np.einsum('ni,ni->n', source - target[ti], target_normals[ti]))
        plane_b = np.abs(np.einsum('ni,ni->n', target - source[si], source_normals[si]))
        compatible_f = np.einsum('ni,ni->n', source_normals, target_normals[ti]) > .3
        compatible_b = np.einsum('ni,ni->n', target_normals, source_normals[si]) > .3
        error_f = np.where((forward <= 3 * distance) & compatible_f, plane_f, 2 * distance)
        error_b = np.where((backward <= 3 * distance) & compatible_b, plane_b, 2 * distance)
        metrics['point_to_plane_mean_mm'] = float(np.mean(np.minimum(np.r_[error_f, error_b], 2 * distance)) * 1000)
    return metrics


def _centre_xy(points):
    """Rotation-equivariant geometric median, unlike an axis-aligned box centre."""
    xy = points[:, :2]
    centre = xy.mean(axis=0)
    for _ in range(50):
        weight = 1 / np.maximum(np.linalg.norm(xy - centre, axis=1), 1e-8)
        updated = (xy * weight[:, None]).sum(axis=0) / weight.sum()
        if np.linalg.norm(updated - centre) < 1e-7:
            return updated
        centre = updated
    return centre


def _icp(source, source_normal, target, target_normal, initial, voxel):
    """Trimmed robust point-to-plane ICP with a weak gravity/height prior."""
    tree = cKDTree(target)
    tf = initial.copy()
    centre = np.median(target, axis=0)
    radius = max(np.linalg.norm(np.ptp(target, axis=0)) / 2, 8 * voxel)
    for limit in (8 * voxel, 4 * voxel, 2 * voxel):
        for _ in range(25):
            moved = transform_points(source, tf)
            distance, index = tree.query(moved)
            moved_normal = source_normal @ tf[:3, :3].T
            compatible = np.einsum('ni,ni->n', moved_normal, target_normal[index]) > .3
            good = (distance < limit) & compatible
            if good.sum() < 80:
                break
            good &= distance <= np.quantile(distance[good], .9)
            p, q, n = moved[good], target[index[good]], target_normal[index[good]]
            residual = np.einsum('ni,ni->n', p - q, n)
            jacobian = np.c_[n, np.cross(p - centre, n) / radius]
            weight = np.minimum(1., voxel / np.maximum(np.abs(residual), 1e-12))
            hessian = (jacobian.T * weight) @ jacobian / len(p)
            gradient = jacobian.T @ (weight * residual) / len(p)
            prior = np.diag([1e-5, 1e-5, .02, .002, .002, 1e-4])
            # Anchor only weakly constrained directions to the flipped, leveled pose.
            delta = tf @ np.linalg.inv(initial)
            current = np.r_[delta[:3, :3] @ centre + delta[:3, 3] - centre,
                            Rotation.from_matrix(delta[:3, :3]).as_rotvec() * radius]
            step = -np.linalg.solve(hessian + prior, gradient + prior @ current)
            step[:3] = np.clip(step[:3], -2 * voxel, 2 * voxel)
            omega = step[3:] / radius
            angle = np.linalg.norm(omega)
            if angle > np.deg2rad(3):
                omega *= np.deg2rad(3) / angle
            update = np.eye(4)
            update[:3, :3] = Rotation.from_rotvec(omega).as_matrix()
            update[:3, 3] = centre - update[:3, :3] @ centre + step[:3]
            tf = update @ tf
            anchor = np.linalg.solve(initial[:3, :3], centre - initial[:3, 3])
            vertical_shift = (tf[:3, :3] @ anchor + tf[:3, 3] - centre)[2]
            tf[2, 3] -= vertical_shift - np.clip(vertical_shift, -voxel, voxel)
            if np.linalg.norm(step[:3]) < voxel / 100 and np.linalg.norm(omega) < 1e-4:
                break
    return validate_transform(tf)


def align_observed(up, down, voxel, down_yaw_deg=None, *, yaw_free=False):
    if yaw_free and down_yaw_deg is not None:
        raise ValueError('Choose either --yaw-free or --down-yaw-deg, not both')
    if down_yaw_deg is not None and not np.isfinite(down_yaw_deg):
        raise ValueError('down yaw must be finite')
    if abs(up.height - down.height) > max(5 * voxel, .08 * max(up.height, down.height)):
        raise ValueError('Upright/flipped heights disagree; check product, calibration and captures')
    def shared_sides(observation):
        # A cup's inside and its two end faces are legitimately seen in only one
        # orientation. Register outward side walls; retain ALL surfaces for mesh
        # reconstruction. This is a normal/visibility selection, not a round fit.
        points, normal = observation.points, observation.normals
        lo, hi = np.quantile(points, [.005, .995], axis=0)
        centre = _centre_xy(points)
        radial = points[:, :2] - centre
        length = np.linalg.norm(radial, axis=1)
        outward = np.einsum('ni,ni->n', radial, normal[:, :2]) / np.maximum(length, voxel)
        return ((points[:, 2] > lo[2] + 3 * voxel) & (points[:, 2] < hi[2] - 3 * voxel)
                & (np.linalg.norm(normal[:, :2], axis=1) > .5) & (outward > .15))

    target_mask, source_mask = shared_sides(up), shared_sides(down)
    target, tn = up.points[target_mask], up.normals[target_mask]
    source, sn = down.points[source_mask], down.normals[source_mask]
    if min(len(source), len(target)) < 300:
        raise ValueError('Insufficient shared side surface; add lower side views in both sessions')
    # Deterministic independent holdouts are never used for fitting transforms.
    rng = np.random.default_rng(42)
    si, ti = rng.permutation(len(source)), rng.permutation(len(target))
    train_s, hold_s, check_s = si[np.arange(len(si)) % 5 < 3], si[3::5], si[4::5]
    train_t, hold_t, check_t = ti[np.arange(len(ti)) % 5 < 3], ti[3::5], ti[4::5]
    train_s = train_s[:4000]; train_t = train_t[:4000]
    centre_t = (np.quantile(up.points, .01, axis=0) + np.quantile(up.points, .99, axis=0)) / 2
    centre_s = (np.quantile(down.points, .01, axis=0) + np.quantile(down.points, .99, axis=0)) / 2
    centre_t[:2], centre_s[:2] = _centre_xy(up.points), _centre_xy(down.points)
    yaws = np.arange(0, 360, 15.) if down_yaw_deg is None else down_yaw_deg + np.array([-10., 0., 10.])
    candidates = []
    for yaw in yaws:
        initial = np.eye(4)
        initial[:3, :3] = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ np.diag([1., -1., -1.])
        initial[:3, 3] = centre_t - initial[:3, :3] @ centre_s
        # The inverted scan observes the original support face. Anchor its top
        # to the upright support plane, rather than freely sliding a cone/cup in Z.
        initial[2, 3] = up.support_z + down.support_z + down.height
        tf = _icp(source[train_s], sn[train_s], target[train_t], tn[train_t], initial, voxel)
        inverted_axis = -tf[:3, 2]
        tilt = np.rad2deg(np.arccos(np.clip(inverted_axis[2], -1, 1)))
        if tilt > 12:
            continue
        moved = transform_points(source[hold_s], tf)
        quality = _distance_score(moved, target[hold_t], 2 * voxel,
                                  sn[hold_s] @ tf[:3, :3].T, tn[hold_t])
        candidates.append((quality['point_to_plane_mean_mm'], tf, quality))
    if not candidates:
        raise ValueError('Could not align upright/flipped scans consistently with table orientation')
    candidates.sort(key=lambda item: item[0])
    selection_score, best, _ = candidates[0]
    quality = _distance_score(transform_points(source[check_s], best), target[check_t], 2 * voxel,
                              sn[check_s] @ best[:3, :3].T, tn[check_t])
    if min(quality['source_overlap'], quality['target_overlap']) < .65:
        raise ValueError('Too little matching side surface after rigid registration; check calibration or recapture')
    if max(quality['source_p90_mm'], quality['target_p90_mm']) > 4 * voxel * 1000:
        raise ValueError('Side surfaces still disagree after registration; do not force a mesh')
    ambiguous = False
    for score, alternative, q in candidates[1:]:
        if score > candidates[0][0] + .15 * voxel * 1000:
            continue
        rotation_delta = Rotation.from_matrix(alternative[:3, :3] @ best[:3, :3].T).magnitude()
        if rotation_delta < np.deg2rad(25):
            continue
        a = transform_points(down.points, best)
        b = transform_points(down.points, alternative)
        different = cKDTree(a).query(b)[0] > 2 * voxel
        if different.mean() > .02:
            ambiguous = True
            break
    if ambiguous and down_yaw_deg is None and not yaw_free:
        raise ValueError('Yaw alignment is ambiguous for asymmetric details; supply --down-yaw-deg from a marker/reference, '
                         'or --yaw-free if relative azimuth is irrelevant (e.g. concentric can end recesses)')
    quality.update(down_yaw_hint_deg=down_yaw_deg, ambiguous_yaw=ambiguous,
                   yaw_free_requested=bool(yaw_free),
                   yaw_status=('undetermined_accepted' if ambiguous and yaw_free else
                               'reference_hint' if down_yaw_deg is not None else 'geometry_consistent'),
                   candidates_evaluated=len(candidates),
                   selection_point_to_plane_mean_mm=selection_score,
                   alignment_surface='outward_side_normals_without_support_contact_bands',
                   note='Independent holdout overlap, not absolute dimensional accuracy; no scale adjustment.')
    return best, quality


def _surface_coverage(points):
    lower, upper = np.quantile(points[:, 2], [.005, .995])
    middle = points[(points[:, 2] > lower + .2 * (upper - lower))
                    & (points[:, 2] < upper - .2 * (upper - lower))]
    centre = _centre_xy(points)
    angle = np.arctan2(middle[:, 1] - centre[1], middle[:, 0] - centre[0])
    bins = np.floor((angle % (2 * np.pi)) / (2 * np.pi) * 36).astype(int) % 36
    seen = np.bincount(bins, minlength=36) >= 5
    run = longest = 0
    for value in np.r_[seen, seen]:
        run = 0 if value else run + 1
        longest = max(run, longest)
    if seen.mean() < .6 or longest > 12:
        raise ValueError('A large side surface is unobserved; add side captures instead of inferring it')
    return {'observed_azimuth_fraction': float(seen.mean()), 'largest_empty_arc_deg': int(min(longest, 36) * 10)}


def _supported_mesh_components(mesh, points, voxel):
    """Keep small observed patches; triangle count alone cannot identify noise."""
    o3d = _open3d()
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(labels), np.asarray(counts)
    if not len(counts):
        raise ValueError('No reconstructed surface remains')
    largest = int(counts.argmax())
    if counts[largest] < .95 * counts.sum():
        raise ValueError('Reconstructed mesh has several substantial disconnected components')
    keep = np.ones(len(counts), dtype=bool)
    if len(counts) > 1:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        closest = scene.compute_closest_points(o3d.core.Tensor(points.astype(np.float32)))
        distance = np.linalg.norm(closest['points'].numpy() - points, axis=1)
        triangle = closest['primitive_ids'].numpy()
        support = np.bincount(labels[triangle[distance <= 2 * voxel]], minlength=len(counts))
        keep = support >= max(8, int(np.ceil(len(points) * .0005)))
        keep[largest] = True
        mesh.remove_triangles_by_mask(~keep[labels])
        mesh.remove_unreferenced_vertices()
    return {'components_before': len(counts), 'components_retained': int(keep.sum()),
            'unsupported_components_removed': int((~keep).sum()),
            'connected': bool(keep.sum() == 1)}


def _poisson_surface_candidate(points, normal, voxel):
    o3d = _open3d()
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.normals = o3d.utility.Vector3dVector(normal)
    span = np.ptp(points, axis=0).max()
    depth = int(np.clip(np.ceil(np.log2(span / voxel)), 6, 9))
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=depth, scale=1.1, linear_fit=True, n_threads=2)
    vertices = np.asarray(mesh.vertices)
    distance = cKDTree(points).query(vertices)[0]
    densities = np.asarray(densities)
    # Density alone is not a reason to remove a real, sparsely sampled feature.
    unsupported = distance > 3 * voxel
    removed = int(unsupported.sum())
    mesh.remove_vertices_by_mask(unsupported)
    triangle_centres = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].mean(axis=1)
    unsupported_faces = cKDTree(points).query(triangle_centres)[0] > 3 * voxel
    mesh.remove_triangles_by_mask(unsupported_faces)
    mesh.remove_degenerate_triangles(); mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices(); mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) < 100:
        raise ValueError('Not enough observed surface to construct a mesh')
    components = _supported_mesh_components(mesh, points, voxel)
    vertices, faces = np.asarray(mesh.vertices).copy(), np.asarray(mesh.triangles).copy()
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    cloud_distance = scene.compute_distance(o3d.core.Tensor(points.astype(np.float32))).numpy()
    p90 = float(np.quantile(cloud_distance, .9))
    omitted = float(np.mean(cloud_distance > 2 * voxel))
    watertight = bool(mesh.is_watertight())
    volume = float(mesh.get_volume()) if watertight and components['connected'] else None
    return vertices, faces, volume, {
        'algorithm': 'screened_poisson_observed_support', 'poisson_depth': depth,
        **components,
        'low_density_vertices': int((densities < np.quantile(densities, .01)).sum()),
        'unsupported_vertices_removed': removed, 'watertight': watertight,
        'unsupported_triangles_removed': int(unsupported_faces.sum()),
        'cloud_to_mesh_p90_mm': p90 * 1000,
        'mesh_to_cloud_p90_mm': float(np.quantile(cKDTree(points).query(vertices)[0], .9) * 1000),
        'cloud_points_within_2_voxels': 1 - omitted,
        'note': 'Unobserved surfaces are not validated. Open/disconnected meshes have no reported volume.'}


def reconstruct_surface(points, normal, voxel):
    """Compare camera-oriented and fused-cloud normals against observed support.

    Geometry and acceptance thresholds are unchanged between attempts. Global
    normals repair grazing-view PCA errors without projecting or dropping points.
    """
    o3d = _open3d()
    attempts, valid_candidates = [], []
    for method in ('camera_oriented', 'post_fusion_pca'):
        candidate_normal = normal
        if method == 'post_fusion_pca':
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
            cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * voxel, max_nn=40))
            candidate_normal = np.asarray(cloud.normals).copy()
            candidate_normal[np.einsum('ni,ni->n', candidate_normal, normal) < 0] *= -1
        try:
            vertices, faces, volume, quality = _poisson_surface_candidate(points, candidate_normal, voxel)
        except (ValueError, RuntimeError) as exc:
            attempts.append({'normal_method': method, 'error': str(exc)})
            continue
        quality['normal_method'] = method
        coverage = quality['cloud_points_within_2_voxels']
        accepted = (coverage >= .98 and quality['cloud_to_mesh_p90_mm'] <= 2 * voxel * 1000)
        attempts.append({'normal_method': method, 'accepted': accepted,
                         'covered_fraction': coverage,
                         'cloud_to_mesh_p90_mm': quality['cloud_to_mesh_p90_mm'],
                         'components_retained': quality['components_retained']})
        if accepted:
            valid_candidates.append((vertices, faces, volume, quality))
    if not valid_candidates:
        measured = [a for a in attempts if 'covered_fraction' in a]
        if measured:
            best = max(measured, key=lambda a: a['covered_fraction'])
            raise ValueError(
                f"Mesh would omit observed details: best coverage {best['covered_fraction']:.1%}, "
                f"p90 {best['cloud_to_mesh_p90_mm']:.2f} mm; need 98% within {2 * voxel * 1000:g} mm. "
                "Check inter-view alignment and capture density.")
        raise ValueError('Surface reconstruction failed: ' + '; '.join(a['error'] for a in attempts))
    result = min(valid_candidates, key=lambda c: (
        c[3]['cloud_to_mesh_p90_mm'] + c[3]['mesh_to_cloud_p90_mm'],
        c[3]['components_retained']))
    result[3]['reconstruction_attempts'] = attempts
    return result


def merge_surface_sessions(up_folder, down_folder, settings, up_correction=None,
                           down_correction=None, *, down_settings=None,
                           remove_robot=False, robot_padding_m=None, down_yaw_deg=None,
                           yaw_free=False):
    up_folder, down_folder = Path(up_folder), Path(down_folder)
    up_names = {p.name for p in up_folder.glob('view-*.npz')}
    if up_names & {p.name for p in down_folder.glob('view-*.npz')}:
        raise ValueError('The two sessions contain the same captures')
    _open3d()
    down_settings = down_settings or settings
    up = load_observed(up_folder, settings, up_correction, remove_robot, robot_padding_m)
    down = load_observed(down_folder, down_settings, down_correction, remove_robot, robot_padding_m)
    voxel = max(settings.voxel_m, down_settings.voxel_m)
    tf, alignment_quality = align_observed(up, down, voxel, down_yaw_deg, yaw_free=yaw_free)
    down_points = transform_points(down.points, tf)
    down_normals = down.normals @ tf[:3, :3].T
    points, normal = _fuse(np.vstack([up.points, down_points]),
                           np.vstack([up.normals, down_normals]), voxel)
    mask = _statistical_mask(points, voxel) & _local_surface_mask(points, voxel)
    rejected = [up.rejected, transform_points(down.rejected, tf), points[~mask]]
    points, normal = points[mask], normal[mask]
    coverage = _surface_coverage(points)
    vertices, faces, volume, mesh_quality = reconstruct_surface(points, normal, voxel)
    rejected_points = np.concatenate(rejected)
    quality = {'method': 'surface', 'size_m': np.ptp(points, axis=0).tolist(),
               'points': len(points), 'triangles': len(faces),
               'outlier_filtering': {
                   'up_excluded_views': sum(r['status'] == 'excluded' for r in up.report['views']),
                   'down_excluded_views': sum(r['status'] == 'excluded' for r in down.report['views']),
                   'rejected_sample_observations': len(rejected_points)},
               'registration': alignment_quality, 'surface': mesh_quality,
               'coverage': coverage,
               'warnings': (['Yaw is undetermined; relative azimuth of asymmetric details is unverified.']
                            if alignment_quality['yaw_status'] == 'undetermined_accepted' else []),
               'problems': ([] if mesh_quality['watertight'] else ['Mesh is open; volume is unavailable'])
                           + ([] if mesh_quality['connected'] else
                              ['Mesh has disconnected observed patches; volume is unavailable']),
               'coordinate_frame': 'upright_table_aligned_base', 'voxel_m': voxel}
    alignment = {'down_to_up': tf.tolist(), 'up_base_frame': settings.base_frame,
                 'down_base_frame': down_settings.base_frame, 'quality': alignment_quality,
                 'note': 'Maps table-aligned down BASE points into table-aligned up BASE; not a robot-motion TF.'}
    return SurfaceMerged(points, vertices, faces, volume, quality, alignment,
                         {'up': up.report, 'down': down.report,
                          'after_alignment_removed_samples': int((~mask).sum()),
                          'raw_files_modified': False}, rejected_points,
                         up.points, down_points)
