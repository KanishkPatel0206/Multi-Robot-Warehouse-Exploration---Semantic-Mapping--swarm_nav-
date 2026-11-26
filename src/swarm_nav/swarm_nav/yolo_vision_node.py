"""
yolo_vision_node.py — swarm_nav (Gazebo Classic, ROS 2 Humble, WSL1)

Fixes in this version vs previous:
  - Subscribes to 'scan' not 'base_scan' (Gazebo Classic publishes /botN/scan)
  - vision_swarm.launch.py remap changed to match
  - Silent cv2 crash now logs the full traceback so errors are visible
  - QT_QPA_PLATFORM=offscreen still set before cv2 import
"""

import os
import traceback

# Must be set BEFORE importing cv2 to prevent libQt5Core crash (WSL1)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import rclpy
from rclpy.node import Node
import json
import math
import cv2
import numpy as np

from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from ultralytics import YOLO

CLASS_NAME_MAP = {
    "shelf":         "eb_metal_shelf",
    "cardboard_box": "eb_cardboard_box",
    "office_chair":  "eb_office_chair",
}

CONFIDENCE_THRESHOLD = 0.5
CAMERA_HFOV          = 1.047
IMAGE_WIDTH          = 640


class YoloVisionNode(Node):

    def __init__(self):
        super().__init__('yolo_vision_node')
        self.bridge = CvBridge()

        ns = self.get_namespace()
        self.ns = '' if ns == '/' else ns.lstrip('/')

        self.declare_parameter('model_path',  '/home/kanishk/ros2_ws/best.pt')
        self.declare_parameter('device',      'cpu')
        self.declare_parameter('frame_skip',  1)

        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        device     = self.get_parameter('device').get_parameter_value().string_value
        frame_skip = self.get_parameter('frame_skip').get_parameter_value().integer_value

        self.frame_skip   = max(1, frame_skip)
        self._frame_count = 0
        self.device       = device

        self.get_logger().info(f'Loading YOLO model from {model_path} (device={device}) ...')
        self.model = YOLO(model_path)
        self.model.to(device)
        self.get_logger().info(f'Model loaded. Classes: {self.model.names}')

        self.latest_scan = None

        # ── Subscriptions ─────────────────────────────────────────────────
        # Subscribes to relative 'scan' → resolves to /bot1/scan
        # which is what Gazebo Classic libgazebo_ros_ray_sensor publishes.
        # (Previous version used 'base_scan' which doesn't exist in topic list)
        self.create_subscription(
            Image,
            'camera/image_raw',   # → /bot1/camera/image_raw  ✓ confirmed in topic list
            self.image_callback,
            10
        )
        self.create_subscription(
            LaserScan,
            'scan',               # → /bot1/scan  ✓ confirmed in topic list
            self._scan_cb,
            qos_profile_sensor_data
        )

        self.yolo_pub  = self.create_publisher(String, 'yolo_raw',         10)
        self.debug_pub = self.create_publisher(Image,  'yolo/debug_image', 10)

        self.get_logger().info(
            f'YOLOv8 Vision Node ONLINE  (ns=/{self.ns}, device={device})'
        )

    def _scan_cb(self, msg: LaserScan):
        self.latest_scan = msg

    def image_callback(self, msg: Image):
        self._frame_count += 1
        if self._frame_count % self.frame_skip != 0:
            return

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            img_h, img_w = cv_image.shape[:2]
        except Exception as e:
            self.get_logger().error(f'cv_bridge conversion failed: {e}\n{traceback.format_exc()}')
            return

        try:
            results = self.model(
                cv_image,
                verbose=False,
                conf=CONFIDENCE_THRESHOLD,
                device=self.device,
            )
        except Exception as e:
            self.get_logger().error(f'YOLO inference failed: {e}\n{traceback.format_exc()}')
            return

        detection_count = 0

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence    = float(box.conf[0])
                class_id      = int(box.cls[0])
                original_name = self.model.names[class_id]
                output_name   = CLASS_NAME_MAP.get(original_name, original_name)

                u_center = int((x1 + x2) / 2)
                v_center = int((y1 + y2) / 2)

                distance, bearing, rel_x, rel_y = self._lidar_distance(u_center, img_w)

                detection_data = {
                    'class':       output_name,
                    'original':    original_name,
                    'confidence':  round(confidence, 3),
                    'u_center':    u_center,
                    'v_center':    v_center,
                    'bbox':        [int(x1), int(y1), int(x2), int(y2)],
                    'lidar_dist':  round(distance, 3) if distance is not None else None,
                    'bearing_deg': round(math.degrees(bearing), 1) if bearing is not None else None,
                    'rel_x':       round(rel_x, 3) if rel_x is not None else None,
                    'rel_y':       round(rel_y, 3) if rel_y is not None else None,
                }

                msg_out = String()
                msg_out.data = json.dumps(detection_data)
                self.yolo_pub.publish(msg_out)
                detection_count += 1

                color = self._class_color(class_id)
                cv2.rectangle(cv_image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(cv_image, f'{output_name} {confidence:.2f}',
                            (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                if distance is not None:
                    overlay_y = int(y2) + 18
                    for i, txt in enumerate([
                        f'Dist: {distance:.2f}m',
                        f'Pos: ({rel_x:.2f}, {rel_y:.2f})m',
                        f'Bearing: {math.degrees(bearing):.1f}deg',
                    ]):
                        ty = overlay_y + i * 18
                        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                        cv2.rectangle(cv_image,
                                      (int(x1), ty - th - 2),
                                      (int(x1) + tw + 4, ty + 4),
                                      (0, 0, 0), -1)
                        cv2.putText(cv_image, txt, (int(x1) + 2, ty),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                else:
                    cv2.putText(cv_image, 'No LiDAR',
                                (int(x1), int(y2) + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        if detection_count > 0:
            self.get_logger().info(f'Published {detection_count} detections')

        # ── Publish debug image — in its own try so it never silently fails ──
        try:
            debug_msg = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
            debug_msg.header = msg.header
            self.debug_pub.publish(debug_msg)
        except Exception as e:
            self.get_logger().error(
                f'Debug image publish failed: {e}\n{traceback.format_exc()}'
            )

    def _lidar_distance(self, u_pixel: int, img_width: int):
        if self.latest_scan is None:
            return None, None, None, None
        scan = self.latest_scan
        normalised = (u_pixel - img_width / 2.0) / (img_width / 2.0)
        bearing    = -normalised * (CAMERA_HFOV / 2.0)
        if not (scan.angle_min <= bearing <= scan.angle_max):
            return None, None, None, None
        index      = int((bearing - scan.angle_min) / scan.angle_increment)
        num_ranges = len(scan.ranges)
        if not (0 <= index < num_ranges):
            return None, None, None, None
        window_idx = max(1, int(math.radians(2.0) / scan.angle_increment))
        lo = max(0, index - window_idx)
        hi = min(num_ranges - 1, index + window_idx)
        valid = [r for r in scan.ranges[lo:hi + 1]
                 if scan.range_min < r < scan.range_max
                 and not math.isnan(r) and not math.isinf(r)]
        if not valid:
            return None, None, None, None
        distance = float(np.median(valid))
        return distance, bearing, distance * math.cos(bearing), distance * math.sin(bearing)

    def _class_color(self, class_id: int):
        return [(0, 255, 0), (255, 128, 0), (0, 128, 255)][class_id % 3]


def main(args=None):
    rclpy.init(args=args)
    node = YoloVisionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()