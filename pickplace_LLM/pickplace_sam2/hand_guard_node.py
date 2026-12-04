"""손 감지 노드 — 손목 RealSense 앞에 손이 들어오면 /safety/hand 로 알린다 (로봇은 움직이지 않음).

  # 터미널 1 — 카메라 (bringup camera:=true 면 이미 떠 있음)
  ros2 launch m0609_rg2_bringup bringup.launch.py camera:=true
  # 터미널 2
  cd ~/corecode/pickplace_LLM/pickplace_sam2 && python3 hand_guard_node.py
  python3 hand_guard_node.py --debug-image      # 판정 그림을 /safety/hand/image 로도 (rqt_image_view 로 보기)
  ros2 topic echo /safety/hand                  # 결과 보기

보내는 것: /safety/hand (std_msgs/String, JSON) — 카메라 프레임마다 + 카메라가 끊기면 계속
  {stamp, present, raw, reason, clear_sec, nearest_mm, blocked, blocked_frac, depth_ok, fps, hands: [...]}
  present    : 멈춰야 함 (디바운스 · 카메라 끊김 포함)
  reason     : "hand" / "lens_blocked" / "camera_stale" / ""
  clear_sec  : 마지막으로 잡힌 뒤 지난 초 — 로봇은 present 가 False 이고 clear_sec ≥ HAND_CLEAR_SEC 일 때 다시 움직임
  blocked    : 렌즈 가림 판정 — 상품을 쥘 때 상품이 최소 거리 안으로 들어와도 켜질 수 있음 (로봇 쪽에서 단계별로 무시)
로봇 쪽(SafetyGate)은 이 토픽이 HAND_STALE_SEC 넘게 안 와도 '있음' 으로 봐야 한다 (이 노드가 죽은 경우).
값 맞추기는 hand_check.py 로 (config.py 11절).
"""
import argparse
import time

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

import config
from vision import hand_guard


def _stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class HandGuardNode(Node):
    """컬러 · 깊이를 받아 두고, 타이머마다 가장 최근 컬러 한 장만 판정 (밀린 사진은 버림 — 늦게 판정하면 의미 없음)"""

    def __init__(self, guard, rate=30.0, debug_image=False, on_report=None):
        super().__init__("hand_guard")
        self.guard, self.bridge, self.on_report = guard, CvBridge(), on_report
        self.color_msg = self.depth_msg = None
        self.color_rx = None                       # 마지막 컬러를 받은 시각 (monotonic)
        self._depth = None                         # 이번에 판정한 깊이 (on_report 에 넘김)
        self.last_done = None                      # 마지막으로 판정한 컬러의 stamp
        self.last_log = 0.0
        self.create_subscription(Image, config.COLOR_TOPIC, self._on_color, qos_profile_sensor_data)
        self.create_subscription(Image, config.DEPTH_TOPIC, self._on_depth, qos_profile_sensor_data)
        self.pub = self.create_publisher(String, config.HAND_TOPIC, 10)
        self.pub_img = self.create_publisher(Image, config.HAND_TOPIC + "/image", 1) if debug_image else None
        self.started = time.monotonic()
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f"손 감지 시작 — {config.COLOR_TOPIC} → {config.HAND_TOPIC} "
                               f"(가까움 {config.HAND_NEAR_MM:.0f}mm, 재개 {config.HAND_CLEAR_SEC:.1f}s)")

    def _on_color(self, msg):
        self.color_msg, self.color_rx = msg, time.monotonic()

    def _on_depth(self, msg):
        self.depth_msg = msg

    def publish(self, report, color=None):
        self.pub.publish(String(data=report.to_json()))
        if self.on_report:
            self.on_report(report, color, self._depth)
        now = time.monotonic()
        if now - self.last_log > 1.0 or (report.present and report.reason == "camera_stale" and now - self.last_log > 0.5):
            self.last_log = now
            state = f"STOP({report.reason})" if report.present else f"OK clear {min(report.clear_sec, 999):.1f}s"
            near = "-" if report.nearest_mm is None else f"{report.nearest_mm:.0f}mm"
            self.get_logger().info(f"{state}  손 {len(report.hands)}  가까움 {near}  {report.fps:.0f}fps")
        if self.pub_img is not None and color is not None:
            self.pub_img.publish(self.bridge.cv2_to_imgmsg(hand_guard.draw(color, report), encoding="bgr8"))

    def tick(self):
        now = time.monotonic()
        self._depth = None
        if self.color_rx is None or now - self.color_rx > config.HAND_STALE_SEC:
            if self.color_rx is not None or now - self.started > 2.0:     # 처음 2초는 카메라 연결을 기다림 (그동안도 있음)
                self.publish(self.guard.stale(now))
            else:
                self.guard.deb.force(now)
            return
        msg = self.color_msg
        if self.last_done == _stamp(msg):
            return                                  # 새 사진 없음
        self.last_done = _stamp(msg)
        color = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        depth, depth_ok = None, False
        if self.depth_msg is not None and abs(_stamp(self.depth_msg) - _stamp(msg)) <= config.HAND_SYNC_SEC:
            depth = self.bridge.imgmsg_to_cv2(self.depth_msg, desired_encoding="passthrough")
            depth_ok = depth.shape[:2] == color.shape[:2]       # 정렬된 깊이(aligned_depth_to_color)여야 함
            if not depth_ok:
                depth = None
        self._depth = depth
        self.publish(self.guard.process(color, depth, now, depth_ok), color)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rate", type=float, default=30.0, help="판정 주기 Hz (카메라 fps 이하)")
    ap.add_argument("--debug-image", action="store_true", help=f"판정 그림을 {config.HAND_TOPIC}/image 로 보냄")
    args = ap.parse_args()
    rclpy.init()
    node = HandGuardNode(hand_guard.HandGuard(hand_guard.make_detector()), args.rate, args.debug_image)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
