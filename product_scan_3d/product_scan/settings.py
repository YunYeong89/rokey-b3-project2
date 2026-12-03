"""Validated settings shared by the capture and offline registration steps."""

from dataclasses import dataclass
from pathlib import Path
import tomllib

import numpy as np


def vector(value, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{name}: expected three finite coordinates")
    return array


@dataclass(frozen=True)
class ScanSettings:
    topic: str
    base_frame: str
    camera_frame: str
    roi_min_m: list[float]
    roi_max_m: list[float]
    front_yaw_deg: float
    support_z_m: float
    expected_size_m: list[float]
    size_tolerance_m: float
    voxel_m: float
    min_points_per_view: int = 100
    min_views: int = 5

    def __post_init__(self):
        lo = vector(self.roi_min_m, "roi_min_m")
        hi = vector(self.roi_max_m, "roi_max_m")
        size = vector(self.expected_size_m, "expected_size_m")
        if np.any(hi <= lo) or np.any(size <= 0):
            raise ValueError("Invalid ROI or product dimensions")
        if not self.topic or not self.base_frame:
            raise ValueError("topic and base_frame must be specified")
        values = [self.front_yaw_deg, self.support_z_m, self.size_tolerance_m, self.voxel_m]
        if not np.isfinite(values).all() or min(values[2:]) <= 0:
            raise ValueError("Invalid scan geometry settings")
        if lo[2] <= self.support_z_m or lo[2] - self.support_z_m > self.size_tolerance_m:
            raise ValueError("Place ROI bottom just above the support plane")
        if self.min_views < 5 or self.min_points_per_view < 10:
            raise ValueError("Need at least five views and ten points per view")


@dataclass(frozen=True)
class GripperSettings:
    model: str
    max_open_m: float
    min_open_m: float
    finger_reach_m: float
    pad_length_m: float
    pad_width_m: float
    open_margin_m: float
    palm_margin_m: float
    contact_gap_m: float
    floor_margin_m: float
    grip_force_n: float

    def __post_init__(self):
        values = [v for k, v in vars(self).items() if k != "model"]
        if not self.model or not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Invalid gripper settings")
        if min(self.pad_length_m, self.pad_width_m, self.grip_force_n, self.contact_gap_m) <= 0:
            raise ValueError("Pad dimensions, force and contact gap must be positive")
        if self.min_open_m >= self.max_open_m - 2 * self.open_margin_m:
            raise ValueError("No usable opening width")
        if self.finger_reach_m <= self.pad_length_m + self.palm_margin_m:
            raise ValueError("Finger reach must exceed pad length and palm margin")


def load_settings(path, product=None):
    with Path(path).open("rb") as stream:
        data = tomllib.load(stream)
    values = dict(data['scan'])
    if product is not None:
        values['expected_size_m'] = product.expected_size_m
        values.setdefault('size_tolerance_m', max(product.fit_tolerance_mm / 1000,
                                                 values['roi_min_m'][2] - values['support_z_m']))
    elif 'expected_size_m' not in values:
        raise ValueError('Choose --product for product measurements, or specify legacy expected_size_m')
    return ScanSettings(**values), GripperSettings(**data["gripper"])
