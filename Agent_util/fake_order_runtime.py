"""Minimal perception boundaries for state tests in a ROS-only NumPy environment.

The production GraspDetector/OrderPickDetector, parser, perception payload and ROS
types are imported normally. This does not validate image processing, IK or physics.
"""
import ast
from dataclasses import dataclass
from pathlib import Path
import sys
from types import ModuleType

import numpy as np


def install():
    root = Path(__file__).resolve().parents[1] / 'vision_project'
    cv2 = ModuleType('cv2')
    cv2.COLOR_BGR2RGB = 1
    cv2.COLOR_RGB2BGR = 2
    cv2.cvtColor = lambda image, code: image.copy()
    cv2.erode = lambda mask, kernel: mask.copy()
    cv2.error = type('FakeCvError', (Exception,), {})
    sys.modules['cv2'] = cv2

    from vision_project.robot import eased

    class ObjectDetector:
        def set_instruction(self, text):
            self.pipeline.set_instruction(text)

        def camera_intrinsics(self):
            k = self.source.intrinsics
            return k['fx'], k['fy'], k['ppx'], k['ppy']

        def publish(self, overlay, payload):
            self.result = payload

    detector = ModuleType('vision_project.detect_obj')
    detector.ObjectDetector = ObjectDetector
    sys.modules[detector.__name__] = detector

    # Load the real path concatenation and View dataclass without importing the
    # unused MuJoCo/Open3D/Torch inference stack. Constants come from the source.
    planning = ModuleType('vision_project.planning')
    planning.__dict__.update(np=np, eased=eased)
    tree = ast.parse((root / 'planning.py').read_text())
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == 'pick_paths':
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                and target.id in ('STEPS', 'PATH_SAMPLES') for target in node.targets):
            selected.append(node)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(root / 'planning.py'), 'exec'), planning.__dict__)
    sys.modules[planning.__name__] = planning

    grasp = ModuleType('vision_project.grasp')
    grasp.__dict__.update(np=np, dataclass=dataclass)
    sys.modules[grasp.__name__] = grasp
    view = next(node for node in ast.parse((root / 'grasp.py').read_text()).body
                if isinstance(node, ast.ClassDef) and node.name == 'View')
    exec(compile(ast.Module(body=[view], type_ignores=[]), str(root / 'grasp.py'), 'exec'), grasp.__dict__)

    onrobot = ModuleType('vision_project.onrobot')
    onrobot.RG = lambda *args: (_ for _ in ()).throw(AssertionError('No real Modbus connections in tests'))
    sys.modules[onrobot.__name__] = onrobot
