"""sim_robot: mock M0609 + RG2 + D435i on the ROS interfaces of the real cell, backed by the MuJoCo simulation.

Started next to launch/launch.sh (sim.launch.py starts both), so robot code runs unchanged as on the real robot:
  Doosan controller   <namespace>  (default /dsr01/dsr_controller2/) dsr_msgs2 services
                      aux_control/get_current_posx|posj, system/get|set_robot_mode, motion/check_motion|fkin|ikin|
                      move_joint|move_line|move_spline_joint|move_stop, tool/get|set_current_tool, tcp/get|set_current_tcp
                      + /dsr01/joint_states. Moves are blocking (sync) and timed like the simulation plays them;
                      the reported joints are the commanded ones once a move is over, like the controller.
  RG2                 Modbus TCP on gripper_host:gripper_port (default 127.0.0.1:502, slave 65, Compute Box registers)
  RealSense D435i     /camera/color/image_raw (rgb8), /camera/aligned_depth_to_color/image_raw (16UC1 mm),
                      /camera/color/camera_info, stamped with ROS time at publication; the simulated camera sits
                      at the real hand-eye result (sim.launch.py camera_calibration)
"""
from pathlib import Path
from threading import Event, Lock, Thread
import time

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float64MultiArray

from sim_robot.sim import JOINTS, RG2_MAX, Gripper, Kinematics, SimLink, move_duration

SETTLE = .2  # s of simulation time after a move's planned end


class MockRobot:
    def __init__(self, node):
        from dsr_msgs2 import srv
        self.node, self.srv = node, srv
        p = lambda name, value: node.declare_parameter(name, value).value  # noqa: E731
        namespace = p('namespace', '/dsr01/dsr_controller2/').rstrip('/')+'/'
        self.kin = Kinematics(Path(p('sim_root', str(Path.home()/'vision_with_ur5e')))
                              / 'assets/robot/doosan_m0609/m0609.mjcf')
        node.get_logger().info('Waiting for the MuJoCo simulation (launch/launch.sh)')
        self.link = SimLink()
        _, self.stamp, *_, joints = self.link.frame()
        self.target, self.mode, self.tool, self.tcp = joints, 1, 'Tool Weight', 'GripperDA_v1'
        self.busy_until, self.lock, self.stop = 0., Lock(), Event()
        group = ReentrantCallbackGroup()
        services = {
            'aux_control/get_current_posx': (srv.GetCurrentPosx, self.get_posx),
            'aux_control/get_current_posj': (srv.GetCurrentPosj, self.get_posj),
            'system/get_robot_mode': (srv.GetRobotMode, lambda q, r: self.reply(r, robot_mode=self.mode)),
            'system/set_robot_mode': (srv.SetRobotMode, lambda q, r: self.reply(r, mode=q.robot_mode)),
            'motion/check_motion': (srv.CheckMotion, lambda q, r: self.reply(r, status=2 if self.moving() else 0)),
            'motion/fkin': (srv.Fkin, lambda q, r: self.reply(r, conv_posx=self.kin.posx(np.radians(q.pos)))),
            'motion/ikin': (srv.Ikin, self.ikin),
            'motion/move_joint': (srv.MoveJoint, lambda q, r: self.reply(r, success=self.move(np.radians(q.pos)))),
            'motion/move_spline_joint': (srv.MoveSplineJoint, self.move_spline),
            'motion/move_line': (srv.MoveLine, self.move_line),
            'motion/move_stop': (srv.MoveStop, self.move_stop),
            'tool/get_current_tool': (srv.GetCurrentTool, lambda q, r: self.reply(r, info=self.tool)),
            'tool/set_current_tool': (srv.SetCurrentTool, lambda q, r: self.reply(r, tool=q.name)),
            'tcp/get_current_tcp': (srv.GetCurrentTcp, lambda q, r: self.reply(r, info=self.tcp)),
            'tcp/set_current_tcp': (srv.SetCurrentTcp, lambda q, r: self.reply(r, tcp=q.name))}
        self.services = [node.create_service(kind, namespace+name, callback, callback_group=group)
                         for name, (kind, callback) in services.items()]
        self.gripper = Gripper(p('gripper_host', '127.0.0.1'), p('gripper_port', 502), self.grip)
        self.frame_id = 'camera_color_optical_frame'
        self.pubs = dict(color=node.create_publisher(Image, '/camera/color/image_raw', 1),
                         depth=node.create_publisher(Image, '/camera/aligned_depth_to_color/image_raw', 1),
                         info=node.create_publisher(CameraInfo, '/camera/color/camera_info', 1),
                         joints=node.create_publisher(JointState, p('joint_state_topic', '/dsr01/joint_states'), 10))
        Thread(target=self.publish_frames, daemon=True).start()
        node.get_logger().info(f'Mock robot ready: {namespace}*, RG2 Modbus, /camera/* from the simulation')

    def reply(self, response, success=True, **values):
        for name in ('mode', 'tool', 'tcp'):  # setters
            if name in values:
                setattr(self, name, values.pop(name))
        for name, value in values.items():
            setattr(response, name, value)
        response.success = bool(success)
        return response

    # ------------------------------------------------------------------ state
    def moving(self):
        return self.stamp < self.busy_until

    def joints(self):
        """Commanded joints once a move is over (controller view), the simulated ones while moving"""
        return self.link.frame()[5] if self.moving() else self.target

    def get_posx(self, request, response):
        response.task_pos_info = [Float64MultiArray(data=self.kin.posx(self.joints())+[2.])]
        return self.reply(response)

    def get_posj(self, request, response):
        return self.reply(response, pos=np.degrees(self.joints()).tolist())

    def ikin(self, request, response):
        q = self.kin.ik(list(request.pos), self.joints())
        return self.reply(response, success=q is not None, conv_posj=np.degrees(q if q is not None else np.zeros(6)).tolist())

    # ------------------------------------------------------------------ motion (blocking, like sync_type 0)
    def move(self, path, gripper=None):
        path = np.reshape(path, (-1, 6))
        with self.lock:
            self.stop.clear()
            start = self.target
            self.link.move(path, gripper)
            self.target = path[-1]
            self.busy_until = self.link.frame()[1]+move_duration(start, path)+SETTLE
        while self.moving():
            if self.stop.wait(.02):
                return False
        return True

    def move_spline(self, request, response):
        path = np.radians([list(row.data) for row in request.pos[:request.pos_cnt]])
        return self.reply(response, success=self.move(path))

    def move_line(self, request, response):
        path = self.kin.line(self.joints(), list(request.pos))
        if path is None:
            self.node.get_logger().warn(f'move_line: no IK along the line to {np.round(request.pos[:3], 1).tolist()}')
            return self.reply(response, success=False)
        return self.reply(response, success=self.move(path))

    def move_stop(self, request, response):
        with self.lock:
            joints = self.link.frame()[5]
            self.link.move(joints)
            self.target, self.busy_until = joints, 0.
            self.stop.set()
        return self.reply(response)

    def grip(self, width):
        """RG2 width (mm) -> simulated gripper command (0 open .. 255 closed); the arm holds its target"""
        command = 255.*(1-width/RG2_MAX)
        with self.lock:
            self.link.move(self.target, command)
            self.busy_until = self.link.frame()[1]+move_duration(self.target, self.target)+SETTLE
        return move_duration(self.target, self.target)+SETTLE

    # ------------------------------------------------------------------ camera and joint states
    def publish_frames(self):
        seen = 0
        while rclpy.ok():
            seq, self.stamp, bgr, depth, (fx, fy, cx, cy), joints = self.link.frame()
            self.gripper.update()
            if seq == seen:
                time.sleep(.005)
                continue
            seen = seq
            stamp = self.node.get_clock().now().to_msg()
            color = Image(height=bgr.shape[0], width=bgr.shape[1], encoding='rgb8', step=bgr.shape[1]*3,
                          data=np.ascontiguousarray(bgr[..., ::-1]).tobytes())
            millimeters = np.where(np.isfinite(depth) & (depth > 0), np.round(depth*1000), 0).astype(np.uint16)
            aligned = Image(height=depth.shape[0], width=depth.shape[1], encoding='16UC1', step=depth.shape[1]*2,
                            data=millimeters.tobytes())
            info = CameraInfo(height=bgr.shape[0], width=bgr.shape[1], distortion_model='plumb_bob', d=[0.]*5,
                              k=[fx, 0., cx, 0., fy, cy, 0., 0., 1.], r=[1., 0., 0., 0., 1., 0., 0., 0., 1.],
                              p=[fx, 0., cx, 0., 0., fy, cy, 0., 0., 0., 1., 0.])
            for message in (color, aligned, info):
                message.header.stamp, message.header.frame_id = stamp, self.frame_id
            self.pubs['color'].publish(color)
            self.pubs['depth'].publish(aligned)
            self.pubs['info'].publish(info)
            state = JointState(name=JOINTS, position=joints.tolist())
            state.header.stamp = stamp
            self.pubs['joints'].publish(state)


def main():
    rclpy.init()
    node = rclpy.create_node('sim_robot')
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    try:
        MockRobot(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
