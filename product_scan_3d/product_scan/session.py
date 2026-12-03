"""Capture sessions contain immutable camera observations and calibrated poses."""

from dataclasses import asdict
import json
from pathlib import Path
import uuid

import numpy as np


def validate_transform(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected finite 4x4 transform")
    rotation = matrix[:3, :3]
    if not (np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            and np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
            and np.allclose(matrix[3], [0, 0, 0, 1])):
        raise ValueError("Transform must be rigid and right-handed")
    return matrix


def transform_points(points, matrix):
    matrix = validate_transform(matrix)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def crop(points, settings):
    return points[np.isfinite(points).all(axis=1)
                  & (points >= settings.roi_min_m).all(axis=1)
                  & (points <= settings.roi_max_m).all(axis=1)]


def open_session(folder, settings, product=None, *, rgbd=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "session.json"
    config = asdict(settings)
    if manifest.exists():
        stored = json.loads(manifest.read_text())
        if stored.get('rgbd_capture') != (asdict(rgbd) if rgbd is not None else None):
            raise ValueError('RGB-D capture settings differ; use a new session instead of mixing capture modes')
        snapshot = product.snapshot() if product is not None else None
        if stored.get('product') != snapshot:
            raise ValueError('Product reference differs from existing session; use a new session for capture')
        if stored["scan"] != config:
            raise ValueError("Capture configuration differs from existing session")
    else:
        with manifest.open("x", encoding="utf-8") as stream:
            value = {"scan": config, "format": 1}
            if product is not None:
                value['product'] = product.snapshot()
            if rgbd is not None:
                value['rgbd_capture'] = asdict(rgbd)
            json.dump(value, stream, ensure_ascii=False, indent=2)
    return folder


def product_surface_count(points_camera, matrix, settings):
    """Number of 2 mm surface samples on the product, without the support plane.

    ROI points alone also count the table, so a capture that missed the product
    (for example too close for the depth camera) would look good.
    """
    from .table import remove_table
    points = np.asarray(points_camera, dtype=float).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) > 0)]
    points = transform_points(points, validate_transform(matrix))
    try:
        points, _ = remove_table(points, asdict(settings))
    except ValueError:
        pass  # No table in sight: the height limit below still excludes it.
    points = crop(points, settings)
    floor = settings.support_z_m + min(0.02, 0.2 * settings.expected_size_m[2])
    points = points[points[:, 2] > floor]
    return len(np.unique(np.floor(points / 0.002).astype(np.int64), axis=0))


def save_view(folder, points_camera, matrix, stamp_ns, camera_frame, settings,
              robot_snapshot=None, *, rgbd_payload=None):
    points = np.asarray(points_camera, dtype=float).reshape(-1, 3)
    matrix = validate_transform(matrix)
    valid = np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) > 0)
    points = points[valid]
    base_points = transform_points(points, matrix)
    extra = {}
    if rgbd_payload is not None:
        from .rgbd import payload_arrays
        extra.update(payload_arrays(rgbd_payload, stamp_ns, camera_frame))
    if robot_snapshot is not None:
        from .robot_filter import read_snapshot, remove_robot
        extra["robot_snapshot_json"] = json.dumps(robot_snapshot, allow_nan=False)
        read_snapshot(extra, settings.base_frame, stamp_ns)
        base_points = remove_robot(base_points, robot_snapshot)
    count = len(crop(base_points, settings))
    if count < settings.min_points_per_view:
        raise ValueError(f"Only {count} ROI points; check ROI and calibration")
    filename = folder / f"view-{stamp_ns:020d}-{uuid.uuid4().hex[:8]}.npz"
    temp = filename.with_suffix(".tmp")
    with temp.open("xb") as stream:
        np.savez_compressed(stream, points_camera_m=points, base_from_camera=matrix,
                            stamp_ns=stamp_ns, camera_frame=camera_frame, **extra)
    temp.rename(filename)
    return filename, count


def capture_config(config):
    """The stored points do not depend on the measured product size."""
    return {k: v for k, v in config.items()
            if k not in ("expected_size_m", "size_tolerance_m")}


def read_views(folder, settings, correction=None, remove_table=False,
               remove_robot=False, robot_padding_m=None, *, skip_bad_views=False,
               view_report=None, image_views=None):
    folder = Path(folder)
    manifest = json.loads((folder / "session.json").read_text())
    if manifest.get("format") != 1 or capture_config(manifest["scan"]) != capture_config(asdict(settings)):
        raise ValueError("Session format or scan configuration mismatch")
    paths = sorted(folder.glob("view-*.npz"))
    if len(paths) < settings.min_views:
        raise ValueError(f"Need at least {settings.min_views} saved views")
    frames, poses = [], []
    camera_frames = set()
    timestamps = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as view:
            payload = None
            if image_views is not None:
                from .rgbd import read_payload
                payload = read_payload(view)  # Missing/malformed images must never silently downgrade to XYZ.
            matrix = validate_transform(view["base_from_camera"])
            points = np.asarray(view["points_camera_m"], dtype=float)
            stamp = int(view["stamp_ns"])
            snapshot = None
            if remove_robot:
                from .robot_filter import read_snapshot
                snapshot = read_snapshot(view, settings.base_frame, stamp)
            camera_frames.add(str(view["camera_frame"]))
            if correction is not None:
                matrix = correction.apply(matrix, path.name, str(view["camera_frame"]))
            if stamp in timestamps:
                raise ValueError("Duplicate capture timestamp")
            timestamps.add(stamp)
            if points.ndim != 2 or points.shape[1] != 3:
                raise ValueError(f"Malformed point cloud: {path}")
            points = transform_points(points, matrix)
            # Missing/corrupt robot metadata is a configuration error, never an
            # observation to silently exclude from a robot-filtered model.
            if snapshot is not None:
                from .robot_filter import remove_robot as remove
                points = remove(points, snapshot, robot_padding_m)
            try:
                if remove_table:
                    from .table import remove_table as remove
                    points, alignment = remove(points[np.isfinite(points).all(axis=1)],
                                               asdict(settings))
                    matrix = alignment @ matrix
                points = crop(points, settings)
                image = None
                if payload is not None:
                    from .image_fusion import segment
                    points, image = segment(points, payload, matrix, path.name, settings.voxel_m)
                if len(points) < settings.min_points_per_view:
                    raise ValueError(f"Too few ROI points: {path.name}")
            except ValueError as exc:
                if not skip_bad_views:
                    raise
                if view_report is not None:
                    view_report.append({"file": path.name, "status": "excluded", "reason": str(exc)})
                continue
            frames.append(points)
            poses.append(matrix)
            if image_views is not None:
                image_views.append(image)
            if view_report is not None:
                row = {"file": path.name, "status": "accepted", "roi_points": len(points)}
                if image is not None:
                    row['image_filter'] = image.report
                view_report.append(row)
    if len(camera_frames) != 1:
        raise ValueError("Mixed camera frames in session")
    if len(frames) < settings.min_views:
        raise ValueError(f"Need at least {settings.min_views} usable views; only {len(frames)} remain")
    return frames, np.asarray(poses)
