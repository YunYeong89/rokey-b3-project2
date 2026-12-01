"""Fixed cell geometry in the calibrated robot-base frame."""
import json

import numpy as np

from vision_project.model_loader import package_resource


def table_bounds():
    """Return lower/upper table corners in base meters from the installed cell resource."""
    config = json.loads(package_resource('robot_table.json').read_text())
    if config['frame'] != 'robot_base' or config['units'] != 'mm':
        raise ValueError('Robot table must use robot_base coordinates and millimeter units')
    bounds = np.asarray(config['bounds_base_mm'], dtype=float) / 1000
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or not (bounds[1] > bounds[0]).all():
        raise ValueError('Robot table needs finite, strictly ordered lower/upper corners')
    return bounds
