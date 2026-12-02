"""Render a validation scene without loading segmentation models; outputs stay in Agent_util."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'Agent_util/artifacts/linux_scene')
    args = parser.parse_args()
    os.environ.setdefault('MUJOCO_GL', 'osmesa' if platform.system() == 'Linux' else 'glfw')
    spec = importlib.util.spec_from_file_location('benchmark_segmentation', ROOT / 'benchmark/segmentation.py')
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    options = bench.parser().parse_args(['capture', '--dataset', str(args.output / 'data')])
    bench.capture(options)
    manifest = json.loads((options.dataset / 'manifest.json').read_text())
    import numpy as np
    from PIL import Image
    from sim.simulation import Simulation

    frame = manifest['frames'][0]
    objects = frame['objects']
    assert len(objects) == 16
    assert len({row['item'] for row in objects}) == 8
    rgb = np.asarray(Image.open(options.dataset / frame['rgb']))
    with np.load(options.dataset / frame['gt']) as data:
        labels = data['labels'].copy()
    assert rgb.shape == (480, 640, 3) and labels.shape == (480, 640)
    assert rgb.max() > rgb.min() and np.any(labels > 0)
    simulation = Simulation('scan_pose')
    import mujoco
    mujoco.mj_step(simulation.model, simulation.data)
    assert np.isfinite(simulation.data.qpos).all()
    summary = {'platform': platform.platform(), 'python': platform.python_version(),
               'mujoco': mujoco.__version__, 'backend': os.environ['MUJOCO_GL'],
               'objects': len(objects), 'items': 8,
               'visible_objects': sum(row['visible_pixels'] > 0 for row in objects),
               'rgb_shape': list(rgb.shape), 'viewer_state_initialization': 'OK',
               'physics_step': 'OK', 'model_inference': False}
    bench.write_json(args.output / 'validation.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
