"""Image masks, silhouette constraints, conservative color fusion and texture export."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .rgbd import opencv, project, color_zbuffer, RgbdSettings
from .session import transform_points


@dataclass
class ImageView:
    payload: dict
    base_from_depth: np.ndarray
    mask: np.ndarray
    zbuffer: np.ndarray
    name: str
    report: dict
    distance: np.ndarray

    @property
    def base_from_color(self):
        return self.base_from_depth @ np.linalg.inv(self.payload['meta']['color_from_depth'])

    def aligned(self, transform):
        return replace(self, base_from_depth=transform @ self.base_from_depth)


def _pixels(points, payload, base_from_depth):
    camera = transform_points(points, np.asarray(payload['meta']['color_from_depth']) @ np.linalg.inv(base_from_depth))
    uv, valid = project(camera, payload['meta']['color_info'])
    pix = np.rint(np.clip(uv, -1e6, 1e6)).astype(int)
    return camera, uv, pix, valid


def segment(points, payload, base_from_depth, name, voxel):
    """Depth seeds constrain GrabCut; RGB only removes candidates, never invents depth."""
    cv2 = opencv()
    rgb = payload['rgb']; h, w = rgb.shape[:2]
    camera, uv, pix, valid = _pixels(points, payload, base_from_depth)
    zbuffer = color_zbuffer(payload)
    indices = np.flatnonzero(valid)
    valid[indices] &= np.abs(camera[indices, 2] - zbuffer[pix[indices, 1], pix[indices, 0]]) <= max(.004, 2 * voxel)
    rough = np.zeros((h, w), np.uint8)
    rough[pix[valid, 1], pix[valid, 0]] = 1
    rough = cv2.morphologyEx(rough, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(rough)
    if count < 2:
        raise ValueError('No visible RGB-D product seeds; check camera extrinsics and ROI')
    area = stats[1:, cv2.CC_STAT_AREA]
    largest = 1 + area.argmax()
    if area.max() < 30 or (area > .3 * area.max()).sum() > 1:
        raise ValueError('Several RGB-D objects or too few foreground seeds; tighten ROI')
    rough = (labels == largest).astype(np.uint8)
    inner = cv2.erode(rough, np.ones((3, 3), np.uint8))
    if inner.sum() < 10:
        raise ValueError('Not enough interior foreground seeds for RGB segmentation')
    outer = cv2.dilate(rough, np.ones((15, 15), np.uint8))
    classes = np.full((h, w), cv2.GC_BGD, np.uint8)
    classes[outer > 0] = cv2.GC_PR_BGD
    classes[rough > 0] = cv2.GC_PR_FGD
    classes[inner > 0] = cv2.GC_FGD
    if not (classes == cv2.GC_BGD).any():
        raise ValueError('Product fills the color frame; move back to leave background visible')
    cfg = RgbdSettings(**payload['meta']['capture_settings'])
    try:
        cv2.grabCut(rgb, classes, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    cfg.grabcut_iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error as exc:
        raise ValueError(f'RGB foreground segmentation failed: {exc}') from exc
    mask = ((classes == cv2.GC_FGD) | (classes == cv2.GC_PR_FGD)).astype(np.uint8)
    # Reject separate color regions, keeping the component supported by depth seeds.
    _, labels = cv2.connectedComponents(mask)
    component = np.bincount(labels[inner > 0]).argmax()
    mask = (labels == component) & (labels != 0)
    keep = valid.copy()
    indices = np.flatnonzero(keep)
    keep[indices] &= mask[pix[indices, 1], pix[indices, 0]]
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distance -= cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    touches_edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    report = dict(file=name, method='depth_seeded_rgb_grabcut', foreground_pixels=int(mask.sum()),
                  candidate_points=len(points), retained_points=int(keep.sum()),
                  removed_points=int((~keep).sum()), mask_touches_image_edge=touches_edge,
                  color_depth_skew_ms=abs(payload['meta']['color_stamp_ns'] - payload['meta']['depth_stamp_ns']) / 1e6)
    view = ImageView(payload, base_from_depth.copy(), mask, zbuffer, name, report, distance)
    return points[keep], view


def boundary(vertices, image, count=64):
    """Projected convex-model silhouette, sampled uniformly by image arc length."""
    uv, valid = project(transform_points(vertices, np.linalg.inv(image.base_from_color)), image.payload['meta']['color_info'])
    if not valid.all():
        return None
    hull = opencv().convexHull(uv.astype(np.float32)).reshape(-1, 2)
    end = np.roll(hull, -1, axis=0)
    length = np.linalg.norm(end - hull, axis=1)
    if length.sum() < 5:
        return None
    cumulative = np.r_[0., np.cumsum(length)]
    t = np.arange(count) * cumulative[-1] / count
    index = np.minimum(np.searchsorted(cumulative[1:], t, side='right'), len(hull) - 1)
    return hull[index] + ((t - cumulative[index]) / np.maximum(length[index], 1e-9))[:, None] * (end[index] - hull[index])


def silhouette_views(images):
    usable = [v for v in images if not v.report['mask_touches_image_edge']]
    return [usable[i] for i in np.linspace(0, len(usable) - 1, min(8, len(usable))).astype(int)] if usable else []


def silhouette_residual(vertices, images, metric=True):
    values = []
    for image in images:
        edge = boundary(vertices, image)
        if edge is None:
            values.append(np.full(64, .03 if metric else 100.))
            continue
        signed = map_coordinates(image.distance, [edge[:, 1], edge[:, 0]], order=1, mode='nearest')
        if metric:
            foreground_z = image.zbuffer[image.mask & np.isfinite(image.zbuffer)]
            scale = np.median(foreground_z) / image.payload['meta']['color_info']['k'][0][0] if len(foreground_z) else .001
            signed = signed * scale
        values.append(signed)
    return np.concatenate(values) if values else np.empty(0)


def colorize(points, images, tolerance=.006, normals=None):
    colors = np.full((len(points), 3), 160, np.uint8)
    score = np.zeros(len(points))
    for image in images:
        camera, uv, pix, valid = _pixels(points, image.payload, image.base_from_depth)
        idx = np.flatnonzero(valid)
        measured = image.zbuffer[pix[idx, 1], pix[idx, 0]]
        ok = image.mask[pix[idx, 1], pix[idx, 0]] & np.isfinite(measured) & (np.abs(camera[idx, 2] - measured) <= tolerance)
        idx = idx[ok]
        weight = 1 / np.maximum(camera[idx, 2], .05) ** 2
        if normals is not None:
            toward_camera = image.base_from_color[:3, 3] - points[idx]
            toward_camera /= np.maximum(np.linalg.norm(toward_camera, axis=1)[:, None], 1e-9)
            weight *= np.maximum(np.einsum('ij,ij->i', normals[idx], toward_camera), 0) ** 2
        take = weight > score[idx]
        chosen = idx[take]
        colors[chosen] = image.payload['rgb'][pix[chosen, 1], pix[chosen, 0]]
        score[chosen] = weight[take]
    return colors, score > 0


def _profile(fit, images):
    family, dims = fit.product.family, fit.dimensions
    angle = np.arange(72) * 2 * np.pi / 72
    height = dims[-1]
    z = np.linspace(-height * .38, height * .38, 16)
    zz, aa = np.meshgrid(z, angle, indexing='ij')
    if family == 'can':
        radius = np.full_like(zz, dims[0] / 2)
    elif family == 'cup':
        radius = (dims[1] + (dims[0] - dims[1]) * (zz / height + .5)) / 2
    else:
        radius = 1 / np.maximum(np.abs(np.cos(aa)) / (dims[0] / 2), np.abs(np.sin(aa)) / (dims[1] / 2))
    points = np.c_[(radius * np.cos(aa)).ravel(), (radius * np.sin(aa)).ravel(), zz.ravel()]
    world = transform_points(points, fit.base_from_model)
    rgb, valid = colorize(world, images, max(.004, fit.product.fit_tolerance_mm / 1000))
    return rgb.reshape(16, 72, 3).astype(float), valid.reshape(16, 72)


def appearance_yaw(up, down, up_images, down_images):
    """Only resolve symmetry-equivalent rotations; ambiguous/flat textures stay unresolved."""
    if up.product.family == 'bag':
        return 0., {'status': 'unresolved', 'reason': 'Deformable bag; use upright images for appearance'}
    a, va = _profile(up, up_images); b, vb = _profile(down, down_images)
    if up.product.family == 'box':
        candidates = [0, 18, 36, 54] if np.isclose(up.dimensions[0], up.dimensions[1], atol=1e-6) else [0, 36]
    else:
        candidates = list(range(72))
    def angular_texture(rgb, valid):
        rows = [np.std(row[mask], axis=0).mean() for row, mask in zip(rgb, valid) if mask.sum() >= 10]
        return float(np.mean(rows)) if rows else 0.
    texture = min(angular_texture(a, va), angular_texture(b, vb))
    scores = []
    for shift in candidates:
        shared = va & np.roll(vb, shift, axis=1)
        if shared.sum() < 150:
            continue
        difference = np.mean(np.abs(a[shared] - np.roll(b, shift, axis=1)[shared]), axis=1)
        scores.append((float(np.mean(np.minimum(difference, 80))), shift, int(shared.sum())))
    scores.sort()
    if not scores or not np.isfinite(texture) or texture < 8:
        return 0., dict(status='unresolved', reason='Insufficient overlapping label texture', angular_texture=texture)
    best = scores[0]
    competitors = [s for s in scores[1:] if min((s[1] - best[1]) % 72, (best[1] - s[1]) % 72) > 3]
    margin = (competitors[0][0] - best[0]) / max(competitors[0][0], 1.) if competitors else 0.
    accepted = bool(competitors and best[0] < 25 and margin >= .2)
    report = dict(status='aligned' if accepted else 'unresolved', yaw_deg=best[1] * 5.,
                  mean_rgb_difference=best[0], margin=margin, overlapping_samples=best[2], angular_texture=texture,
                  reason='Matched overlapping label profiles' if accepted else 'Texture match is ambiguous or inconsistent')
    return np.deg2rad(best[1] * 5.) if accepted else 0., report


def vertex_normals(vertices, faces):
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(normals, faces[:, i], face_normals)
    return normals / np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)


def export_textures(output, vertices, faces, images, tolerance):
    """OBJ uses the captured full-resolution images; unsupported faces stay grey."""
    cv2 = opencv(); output = Path(output)
    directory = output / 'images'; directory.mkdir()
    records, materials = [], ['newmtl unobserved\nKd 0.63 0.63 0.63\n']
    tri = vertices[faces]; centre = tri.mean(axis=1)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    best, chosen = np.zeros(len(faces)), np.full(len(faces), -1)
    projections = []
    for i, image in enumerate(images):
        filename = f'view_{i:04d}.png'
        if not cv2.imwrite(str(directory / filename), image.payload['rgb'][:, :, ::-1]):
            raise OSError('Could not write RGB texture')
        cv2.imwrite(str(directory / f'view_{i:04d}_mask.png'), image.mask.astype(np.uint8) * 255)
        materials.append(f'newmtl view_{i}\nKd 1 1 1\nmap_Kd images/{filename}\n')
        camera, uv, pix, valid = _pixels(vertices, image.payload, image.base_from_depth)
        idx = np.flatnonzero(valid)
        valid[idx] &= (image.mask[pix[idx, 1], pix[idx, 0]]
                       & (np.abs(camera[idx, 2] - image.zbuffer[pix[idx, 1], pix[idx, 0]]) <= tolerance))
        _, visible_centres = colorize(centre, [image], tolerance, normals)
        direction = image.base_from_color[:3, 3] - centre
        direction /= np.maximum(np.linalg.norm(direction, axis=1)[:, None], 1e-12)
        weight = np.maximum(np.einsum('ij,ij->i', normals, direction), 0)
        weight *= valid[faces].all(axis=1) & visible_centres
        take = weight > best
        best[take], chosen[take] = weight[take], i
        projections.append(uv)
        records.append(dict(name=image.name, rgb=filename, report=image.report,
                            meta=image.payload['meta'], processed_base_from_depth=image.base_from_depth.tolist()))
    lines = ['# Ideal catalog reference; photographic texture does not validate geometry\n', 'mtllib model_textured.mtl\n']
    lines += [f'v {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n' for p in vertices]
    texture_index = 1
    for face, view_index in zip(faces, chosen):
        if view_index < 0:
            # Every face needs UV indices: mixed UV/no-UV faces lose texture in some readers.
            lines += ['vt 0 0\n'] * 3
            lines += ['usemtl unobserved\n', 'f ' + ' '.join(f'{int(v) + 1}/{texture_index + j}' for j, v in enumerate(face)) + '\n']
        else:
            info = images[view_index].payload['meta']['color_info']
            uv = projections[view_index][face]
            lines += [f'vt {(u + .5) / info["width"]:.9f} {1 - (v + .5) / info["height"]:.9f}\n' for u, v in uv]
            lines += [f'usemtl view_{view_index}\n', 'f ' + ' '.join(f'{int(v) + 1}/{texture_index + j}' for j, v in enumerate(face)) + '\n']
        texture_index += 3
    (output / 'model_textured.obj').write_text(''.join(lines))
    (output / 'model_textured.mtl').write_text('\n'.join(materials))
    (output / 'image_views.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))
    return dict(textured_faces=int((chosen >= 0).sum()), total_faces=len(faces),
                unobserved_faces=int((chosen < 0).sum()), unobserved_color_rgb=[160, 160, 160])
