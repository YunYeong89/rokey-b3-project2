"""Native M0609 viewer, wrist RGB-D windows and keyboard teleop; no ROS/real robot.

  bash benchmark/ubuntu.sh view --pose scan_pose
  python -m sim.simulation --pose scan_pose --no-camera --no-teleop
  bash launch/launch.sh --detect --place --model sam3 --instruction "coke, pepero, cup noodle"

--detect shows only the vision/detect_obj.py window instead of the color/depth windows; the other arguments go to it
(--grasp / --pick / --place move the arm through sim.teleop.ArmShm). Use launch/launch.sh, which picks the venv
interpreter (mjpython on macOS).
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import signal
import subprocess
import sys
import time

import mujoco
import mujoco.viewer

from sim import robot
from sim.camera import CameraWindows, mount_camera
from sim.teleop import ARM, JOINTS, Teleop, load_pose

ROOT = Path(__file__).resolve().parents[1]


class Simulation:
    def __init__(self, pose):
        self.model = mujoco.MjModel.from_xml_path(str(robot.SCENE))
        mount_camera(self.model)  # UR_VISION_CAMERA_CALIBRATION: real hand-eye mount
        self.data = mujoco.MjData(self.model)
        for joint, actuator, value in zip(JOINTS, ARM, load_pose(pose)):
            self.data.qpos[self.model.joint(joint).qposadr[0]] = value
            self.data.ctrl[self.model.actuator(actuator).id] = value
        mujoco.mj_forward(self.model, self.data)

    def run(self, camera=None, teleop=None):
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            anchor = time.perf_counter() - self.data.time
            while viewer.is_running():
                now = time.perf_counter() - anchor
                if abs(now - self.data.time) > .1:
                    anchor, now = time.perf_counter() - self.data.time, self.data.time
                if teleop is not None:
                    teleop.apply(self.data)
                while self.data.time < now:
                    mujoco.mj_step(self.model, self.data)
                    if camera is not None:
                        camera.update(self.data)
                viewer.sync()
                time.sleep(max(0., 1 / 60 - (time.perf_counter() - anchor - now)))


class Detector:
    """vision/detect_obj.py in its own process (it reads the camera through shared memory).
    The terminal belongs to teleop, so instructions reach the detector's stdin through a pipe."""

    def __init__(self, args):
        self.process = subprocess.Popen([sys.executable, '-m', 'vision.detect_obj', *args], cwd=ROOT,
                                        stdin=subprocess.PIPE, text=True)

    def instruct(self, text):
        if self.process.poll() is not None:
            print('detect_obj is not running.')
            return
        self.process.stdin.write(text + '\n')
        self.process.stdin.flush()

    def close(self):
        self.process.send_signal(signal.SIGINT)
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    robot.add_argument(parser)  # the detector process gets the robot through UR_VISION_ROBOT
    parser.add_argument('--pose', help='Start pose in configs/<robot>/pose.json (default: scan_pose, homepose with '
                                       '--detect).')
    parser.add_argument('--no-camera', action='store_true')
    parser.add_argument('--no-teleop', action='store_true')
    parser.add_argument('--detect', '--launch', dest='detect', action='store_true',
                        help='Show only the vision/detect_obj.py window instead of the color/depth windows; '
                             'other arguments go to it.')
    parser.add_argument('--inventory', action='store_true',
                        help='Inventory check (implies --detect): visit every observed upper category and count the '
                             'items of configs/inventory.json (vision/inventory.py).')
    args, detect_args = parser.parse_known_args()
    if args.inventory:
        args.detect = True
        detect_args.append('--inventory')
    if detect_args and not args.detect:
        parser.error(f'unrecognized arguments: {" ".join(detect_args)}')
    if args.detect and (args.no_camera or args.no_teleop):
        parser.error('--detect needs the camera (shared memory) and teleop (arm moves, key i).')
    try:
        with ExitStack() as cleanup:
            simulation = Simulation(args.pose or ('homepose' if args.detect else 'scan_pose'))
            camera = None if args.no_camera else CameraWindows(robot.SCENE, windows=not args.detect)
            if camera is not None:
                cleanup.callback(camera.close)
            detector = Detector(detect_args) if args.detect else None
            if detector is not None:
                cleanup.callback(detector.close)
            teleop = None if args.no_teleop else Teleop(simulation.model, simulation.data,
                                                        instruct=detector.instruct if detector else None)
            if teleop is not None:
                cleanup.callback(teleop.close)
            simulation.run(camera, teleop)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
