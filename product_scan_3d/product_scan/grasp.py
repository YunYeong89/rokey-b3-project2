"""Generate unvalidated parallel-jaw grasp candidates on the exterior model."""

import numpy as np


def line_contacts(equations, point, direction):
    """Intersect a line with all convex hull half-spaces."""
    normals = equations[:, :3]
    slope = normals @ direction
    intercept = normals @ point + equations[:, 3]
    parallel = np.abs(slope) < 1e-9
    if np.any(intercept[parallel] > 1e-8):
        return None
    lower = np.flatnonzero(slope < -1e-9)
    upper = np.flatnonzero(slope > 1e-9)
    if not len(lower) or not len(upper):
        return None
    lo = lower[np.argmax(-intercept[lower] / slope[lower])]
    hi = upper[np.argmin(-intercept[upper] / slope[upper])]
    a, b = -intercept[lo] / slope[lo], -intercept[hi] / slope[hi]
    if a >= b:
        return None
    return a, b, normals[lo], normals[hi]


def generate_grasps(model, gripper):
    candidates = []
    for mode, approach, closing in directions():
        across = np.cross(approach, closing)
        rotation = np.column_stack([closing, across, approach])
        surface = float(np.min(model.vertices @ approach))
        width_all = float(np.ptp(model.vertices @ closing))
        opening = width_all + 2 * gripper.open_margin_m
        if opening > gripper.max_open_m:
            continue
        # Evaluate pad centers close to the volume center, with several insertion depths.
        preferred = float(model.center_m @ approach)
        half_pad = gripper.pad_length_m / 2
        minimum = surface + half_pad
        maximum = min(surface + gripper.finger_reach_m - gripper.palm_margin_m - half_pad,
                      float(np.max(model.vertices @ approach)) - half_pad)
        if maximum < minimum:
            continue
        depths = np.unique([np.clip(preferred, minimum, maximum), minimum, maximum,
                            (minimum + maximum) / 2])
        for depth in depths:
            point = model.center_m + (depth - preferred) * approach
            contact = line_contacts(model.equations, point, closing)
            if contact is None:
                continue
            left, right, nl, nr = contact
            width = right - left
            if not gripper.min_open_m <= width <= gripper.max_open_m:
                continue
            # Both surfaces must oppose the closing axis (within 30 degrees).
            opposition = min(float(-nl @ closing), float(nr @ closing))
            if opposition < np.cos(np.pi / 6):
                continue
            center = point + ((left + right) / 2) * closing
            gap = 0.0
            for u in (-half_pad, 0, half_pad):
                for v in (-gripper.pad_width_m / 2, 0, gripper.pad_width_m / 2):
                    test = line_contacts(model.equations, point + u * approach + v * across, closing)
                    if test is None:
                        gap = np.inf
                        continue
                    gap = max(gap, abs(test[0] - left), abs(test[1] - right))
            if gap > gripper.contact_gap_m:
                continue
            # Reject local narrow contacts when wider parts would block the closing jaws.
            if width_all - width > 2 * gripper.contact_gap_m:
                continue
            tip = center + half_pad * approach
            lowest = min(center[2], tip[2]) - abs(across[2]) * gripper.pad_width_m / 2
            if lowest < gripper.floor_margin_m:
                continue
            # Gravity-induced lever arm about the horizontal closing axis.
            offset = model.center_m - center
            lever = abs(float(np.cross(offset, [0, 0, 1]) @ closing))
            candidates.append({
                "mode": mode, "pad_center_m": center.tolist(),
                "rotation_object_from_grasp": rotation.tolist(),
                "contact_left_m": (point + left * closing).tolist(),
                "contact_right_m": (point + right * closing).tolist(),
                "width_m": float(width), "opening_m": opening,
                "insertion_m": float(depth + half_pad - surface),
                "grip_force_n": gripper.grip_force_n,
                "gravity_lever_m": lever, "center_distance_m": float(np.linalg.norm(offset)),
                "pad_gap_m": float(gap), "opposition": opposition,
                "validated": False,
            })
    candidates.sort(key=lambda c: (round(c["gravity_lever_m"], 6),
                                   c["center_distance_m"], c["pad_gap_m"], c["opening_m"]))
    for rank, candidate in enumerate(candidates, 1):
        candidate["rank"] = rank
    return candidates


def directions():
    up = np.array([0., 0., 1.])
    for degrees in range(0, 360, 45):
        yaw = np.deg2rad(degrees)
        approach = np.array([-np.cos(yaw), -np.sin(yaw), 0.])
        yield f"side_{degrees}", approach, np.cross(up, approach)
    for degrees in range(0, 180, 45):
        yaw = np.deg2rad(degrees)
        yield f"top_{degrees}", -up, np.array([np.cos(yaw), np.sin(yaw), 0.])
