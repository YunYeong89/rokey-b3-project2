"""Camera mounting correction in the saved camera frame:
corrected base_from_camera = saved base_from_camera @ matrix

A temporary correction is bound to the captures it was validated on. A hand-eye
correction (product_scan.hand_eye) applies to every capture of its camera frame.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .session import validate_transform


@dataclass(frozen=True)
class CameraCorrection:
    matrix: np.ndarray
    camera_frame: str
    files: frozenset  # None: a hand-eye correction for any capture

    def apply(self, pose, name, camera_frame):
        # Another capture may already use a recalibrated TF: never correct it twice.
        if self.files is not None and name not in self.files:
            raise ValueError(
                f"{name} was not used to validate this camera correction. "
                "Do not apply it to new captures"
            )
        if camera_frame != self.camera_frame:
            raise ValueError("Camera correction belongs to another camera frame")
        return validate_transform(pose) @ self.matrix


def load_correction(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != 1 or data.get("kind") != "camera_correction":
        raise ValueError(f"Not a camera correction file: {path}")
    if data.get("method") == "hand_eye":
        return CameraCorrection(
            validate_transform(data["matrix"]), data["camera_frame"], None
        )
    names = [name for group in data["sessions"] for name in group["files"]]
    if not names:
        raise ValueError("Camera correction lists no captures")
    return CameraCorrection(
        validate_transform(data["matrix"]), data["camera_frame"], frozenset(names)
    )
