"""Native M0609 viewer, wrist RGB-D windows and keyboard teleop; no ROS/real robot.

  bash benchmark/ubuntu.sh view --pose scan_pose
  python -m sim.simulation --pose scan_pose --no-camera --no-teleop

Use launch/launch.sh on macOS, where the viewer requires mjpython.
"""
import argparse
from contextlib import ExitStack
import time

import mujoco
import mujoco.viewer

from sim import robot
from sim.camera import CameraWindows
from sim.teleop import ARM, JOINTS, Teleop, load_pose


class Simulation:
    def __init__(self, pose):
        self.model = mujoco.MjModel.from_xml_path(str(robot.SCENE))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    robot.add_argument(parser)
    parser.add_argument('--pose', default='scan_pose')
    parser.add_argument('--no-camera', action='store_true')
    parser.add_argument('--no-teleop', action='store_true')
    args = parser.parse_args()
    try:
        with ExitStack() as cleanup:
            simulation = Simulation(args.pose)
            camera = None if args.no_camera else CameraWindows(robot.SCENE)
            if camera is not None:
                cleanup.callback(camera.close)
            teleop = None if args.no_teleop else Teleop(simulation.model, simulation.data)
            if teleop is not None:
                cleanup.callback(teleop.close)
            simulation.run(camera, teleop)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
