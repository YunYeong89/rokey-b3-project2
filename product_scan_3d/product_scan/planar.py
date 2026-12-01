"""바닥의 Z/기울기를 유지하는 제한된 XY/yaw 점군 정합. 로봇 제어 기능은 없다."""

import numpy as np
from scipy.spatial import cKDTree


def apply_planar(points, parameters, pivot):
    if np.all(np.asarray(parameters) == 0):
        return points.copy()
    dx, dy, angle = parameters
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    result = points.copy()
    result[:, :2] = (points[:, :2] - pivot) @ rotation.T + pivot + [dx, dy]
    return result


def sample_surface(points, voxel=0.002):
    """밀도 차이를 줄이고 바닥 잔여점 영향을 제한하기 위한 대표점."""
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    total = np.zeros((len(counts), 3))
    np.add.at(total, inverse, points)
    return total / counts[:, None]


def normals(points):
    if len(points) < 24:
        return np.zeros_like(points), np.zeros(len(points), dtype=bool)
    distances, indices = cKDTree(points).query(points, k=24)
    neighbours = points[indices]
    weights = distances < 0.01
    count = weights.sum(axis=1)
    center = (neighbours * weights[:, :, None]).sum(axis=1) / np.maximum(
        count[:, None], 1
    )
    delta = (neighbours - center[:, None, :]) * weights[:, :, None]
    covariance = np.einsum("nki,nkj->nij", delta, delta) / np.maximum(
        count[:, None, None], 1
    )
    values, vectors = np.linalg.eigh(covariance)
    normal = vectors[:, :, 0]
    reliable = (count >= 8) & (
        (values[:, 1] - values[:, 0]) > 0.15 * np.maximum(values[:, 2], 1e-12)
    )
    return normal, reliable


def distance_metrics(points, target):
    distance = cKDTree(target).query(points)[0]
    return {
        "median_mm": float(np.median(distance) * 1000),
        "p90_mm": float(np.quantile(distance, 0.9) * 1000),
        "within_3mm": float(np.mean(distance <= 0.003)),
        "clipped_mean_mm": float(np.mean(np.minimum(distance, 0.02)) * 1000),
    }


def fit_planar(source, target, pivot, max_shift=0.02, max_yaw_deg=10.0):
    """측면 법선으로 XY/yaw를 추정한다. Z, roll, pitch는 변경하지 않는다."""
    source_normal, source_valid = normals(source)
    target_normal, target_valid = normals(target)
    source_side = source_valid & (np.linalg.norm(source_normal[:, :2], axis=1) > 0.4)
    target_side = target_valid & (np.linalg.norm(target_normal[:, :2], axis=1) > 0.4)
    src, src_normal = source[source_side], source_normal[source_side]
    dst, dst_normal = target[target_side], target_normal[target_side]
    if min(len(src), len(dst)) < 80:
        return np.zeros(3), {"reason": "side_surface_insufficient", "matches": 0}
    tree = cKDTree(dst)
    parameters = np.zeros(3)
    radius = max(
        float(np.quantile(np.linalg.norm(src[:, :2] - pivot, axis=1), 0.8)), 0.02
    )
    prior = np.diag([0.0002, 0.0002, 0.02])
    max_angle = np.deg2rad(max_yaw_deg)
    last_matches = 0
    last_condition = float("inf")
    for distance_limit in [0.02, 0.012, 0.008]:
        for _ in range(25):
            moved = apply_planar(src, parameters, pivot)
            distance, index = tree.query(moved)
            angle = parameters[2]
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -s], [s, c]])
            moved_normal = src_normal.copy()
            moved_normal[:, :2] = src_normal[:, :2] @ rotation.T
            compatible = (
                np.abs(np.einsum("ij,ij->i", moved_normal, dst_normal[index])) > 0.7
            )
            mask = (distance < distance_limit) & compatible
            if mask.sum() < 80:
                break
            # 먼 대응점과 경계점이 지배하지 않도록 거리 상위 10%를 제외한다.
            mask &= distance <= np.quantile(distance[mask], 0.9)
            if mask.sum() < 60:
                break
            p, q, n = moved[mask], dst[index[mask]], dst_normal[index[mask]]
            residual = np.einsum("ij,ij->i", p - q, n)
            arm = p[:, :2] - pivot - parameters[:2]
            jacobian = np.c_[
                n[:, 0], n[:, 1], (-n[:, 0] * arm[:, 1] + n[:, 1] * arm[:, 0]) / radius
            ]
            weight = np.minimum(1, 0.002 / np.maximum(np.abs(residual), 1e-12))
            hessian = (jacobian.T * weight) @ jacobian / len(p)
            gradient = jacobian.T @ (weight * residual) / len(p)
            # 원통의 yaw처럼 근거가 약한 축은 초기 자세에서 크게 움직이지 않도록 한다.
            scaled_parameters = parameters * [1, 1, radius]
            step = -np.linalg.solve(
                hessian + prior, gradient + prior @ scaled_parameters
            )
            step[:2] = np.clip(step[:2], -0.003, 0.003)
            step[2] = np.clip(step[2], -radius * np.deg2rad(1), radius * np.deg2rad(1))
            updated = parameters + step / [1, 1, radius]
            shift = np.linalg.norm(updated[:2])
            if shift > max_shift:
                updated[:2] *= max_shift / shift
            updated[2] = np.clip(updated[2], -max_angle, max_angle)
            change = updated - parameters
            parameters = updated
            last_matches = len(p)
            last_condition = float(np.linalg.cond(hessian + prior))
            if np.linalg.norm(change[:2]) < 0.00002 and abs(change[2]) < np.deg2rad(
                0.02
            ):
                break
    return parameters, {
        "reason": "fitted" if last_matches >= 60 else "overlap_insufficient",
        "matches": last_matches,
        "regularized_condition": (
            last_condition if np.isfinite(last_condition) else None
        ),
        "at_limit": bool(
            np.linalg.norm(parameters[:2]) > max_shift * 0.98
            or abs(parameters[2]) > max_angle * 0.98
        ),
    }


MIN_SURFACE = 100


def register_frames(
    frames, support_z=0.0, max_shift=0.02, max_yaw_deg=10.0, reference=0
):
    """첫 촬영을 고정하고, 각 촬영을 자신을 제외한 점군에 맞춘다. Z는 유지한다."""
    if len(frames) < 2:
        raise ValueError("정합에는 최소 두 개의 촬영이 필요합니다.")
    if not 0 <= reference < len(frames):
        raise ValueError("기준 촬영 번호가 범위를 벗어났습니다.")
    height = float(
        np.quantile(np.concatenate([p[:, 2] for p in frames]), 0.99) - support_z
    )
    floor_cut = support_z + min(0.02, height * 0.2)
    surfaces = [sample_surface(p[p[:, 2] > floor_cut]) for p in frames]
    usable = [len(p) >= MIN_SURFACE for p in surfaces]
    if not usable[reference]:
        raise ValueError(
            f"기준 촬영 [{reference}]에 물체 표면이 부족합니다. --reference로 다른 촬영을 지정하세요."
        )
    # 대부분이 불량이면 개별 촬영이 아니라 설정 문제이므로 중단한다.
    if sum(usable) < 2 or sum(usable) * 2 < len(frames):
        raise ValueError(
            f"{len(frames)}개 중 {len(frames) - sum(usable)}개 촬영에 정합할 물체 표면이 "
            "부족합니다. ROI와 테이블 제거 설정을 확인하세요."
        )
    empty = np.empty((0, 3))
    # 불량 촬영은 다른 촬영의 정합 목표에도 쓰지 않는다.
    surfaces = [p if good else empty for p, good in zip(surfaces, usable)]
    pivot = np.median(np.concatenate(surfaces)[:, :2], axis=0)
    output, reports = [], []
    for index, (points, surface) in enumerate(zip(frames, surfaces)):
        if not usable[index]:
            output.append(points)
            reports.append(
                {
                    "index": index,
                    "status": "skipped",
                    "reason": "object_surface_insufficient",
                    "shift_xy_mm": [0.0, 0.0],
                    "yaw_deg": 0.0,
                    "pivot_xy_m": pivot.tolist(),
                    "needs_review": True,
                }
            )
            continue
        # 초기 정렬을 기준으로 평가 대상을 고정해 결과에 맞춰 목표가 움직이지 않게 한다.
        target = sample_surface(
            np.concatenate([p for i, p in enumerate(surfaces) if i != index])
        )
        before = distance_metrics(surface, target)
        # 짝수 대표점으로 정합하고 홀수 대표점은 별도 검증에 사용한다.
        train, holdout = surface[::2], surface[1::2]
        before_validation = distance_metrics(holdout, target)
        if index == reference:
            parameters, fit = np.zeros(3), {"reason": "anchor", "matches": 0}
        else:
            parameters, fit = fit_planar(train, target, pivot, max_shift, max_yaw_deg)
        candidate = apply_planar(surface, parameters, pivot)
        after = distance_metrics(candidate, target)
        after_validation = distance_metrics(
            apply_planar(holdout, parameters, pivot), target
        )
        improvement = (
            before_validation["clipped_mean_mm"] - after_validation["clipped_mean_mm"]
        )
        accepted = (
            index != reference
            and fit["reason"] == "fitted"
            and not fit.get("at_limit", False)
            and improvement > max(0.08, 0.05 * before_validation["clipped_mean_mm"])
            and after_validation["within_3mm"] >= before_validation["within_3mm"] - 0.02
            and after_validation["median_mm"] <= before_validation["median_mm"] + 0.15
            and after_validation["p90_mm"] <= before_validation["p90_mm"] + 0.3
        )
        if index == reference:
            status = "anchor"
        elif accepted:
            status = "accepted"
        elif before["within_3mm"] >= 0.75 and before["median_mm"] <= 2.0:
            status = "unchanged"
        else:
            status = "unstable"
        chosen = parameters if accepted else np.zeros(3)
        report = {
            "index": index,
            "status": status,
            "fit": fit,
            "before": before,
            "after": after if accepted else before,
            "candidate_after": after,
            "shift_xy_mm": (chosen[:2] * 1000).tolist(),
            "yaw_deg": float(np.rad2deg(chosen[2])),
            "candidate_shift_xy_mm": (parameters[:2] * 1000).tolist(),
            "candidate_yaw_deg": float(np.rad2deg(parameters[2])),
            "pivot_xy_m": pivot.tolist(),
            "needs_review": bool((after if accepted else before)["within_3mm"] < 0.8),
            "evaluation_target": "other_captures_before_registration",
        }
        output.append(apply_planar(points, chosen, pivot))
        reports.append(report)
    return output, reports
