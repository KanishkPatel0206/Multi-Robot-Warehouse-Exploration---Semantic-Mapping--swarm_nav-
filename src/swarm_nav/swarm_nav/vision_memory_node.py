"""
vision_memory_node.py  —  swarm_nav  (Gazebo Classic · ROS 2 Humble · WSL1)

Converted from singular_brain (Gazebo Fortress / WSL2).

Key changes vs the Fortress version
────────────────────────────────────
1. Topic subscriptions use RELATIVE names (not f'{ns}/...').
   ROS 2 prepends the node namespace automatically when namespace= is set
   in the launch file.  Manual prefixing caused double-prefixing.
2. CAMERA_OFFSET_X: 0.25 m (diff_rover) → 0.073 m (waffle_pi URDF value).
3. TF lookup: 'map' hardcoded → '{ns}/map' and '{ns}/odom'.
   Each waffle_pi robot has its own map frame (e.g. bot1/map) from
   slam.launch.py — looking up the global 'map' frame would fail.
4. 'use_sim_time' declaration removed (built-in ROS 2 param; redeclaring
   it raises ParameterAlreadyDeclaredException).
5. numpy imported before cv_bridge to avoid _ARRAY_API not found error
   caused by numpy 2.x incompatibility with Humble's compiled cv_bridge.
6. QT_QPA_PLATFORM=offscreen set before cv2 import (WSL1 Qt fix).
"""

import os

# Must precede any cv2 / cv_bridge import to suppress Qt GUI backend errors
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# numpy must be imported BEFORE cv_bridge to force correct numpy C-ABI
# resolution when numpy >= 2.x is installed alongside Humble's cv_bridge.
import numpy as np  # noqa: F401  (import order matters)

import rclpy
from rclpy.node import Node
import redis
import json
import math
import time
import fcntl
from datetime import datetime

from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from rclpy.qos import qos_profile_sensor_data

# ── Constants ─────────────────────────────────────────────────────────────────

# Minimum seconds between writes for the same object class per robot.
DEDUP_COOLDOWN_S = 2.0

# Camera-to-base_link forward offset from turtlebot3_waffle_pi URDF.
# camera_joint origin: xyz="0.073 -0.011 0.084"
# (diff_rover used 0.25 m; waffle_pi is 0.073 m)
CAMERA_OFFSET_X = 0.073   # metres forward along robot heading


class VisionMemoryNode(Node):

    def __init__(self):
        super().__init__('vision_memory_node')

        # ── Parameters ────────────────────────────────────────────────────
        self.declare_parameter(
            'json_output_path',
            os.path.expanduser('~/yolo_in_ros2/warehouse_objects.json')
        )
        self.declare_parameter('use_redis', False)
        self.declare_parameter('robot_id',  '')
        # NOTE: do NOT declare 'use_sim_time' — built-in ROS 2 parameter.

        self.json_output_path = (
            self.get_parameter('json_output_path')
                .get_parameter_value().string_value
        )
        self.use_redis = (
            self.get_parameter('use_redis')
                .get_parameter_value().bool_value
        )

        # Derive namespace string (e.g. 'bot1') — used for TF frame names
        ns = self.get_namespace()
        self.ns       = '' if ns == '/' else ns.lstrip('/')
        robot_id_param = (
            self.get_parameter('robot_id')
                .get_parameter_value().string_value
        )
        self.robot_id = (
            robot_id_param if robot_id_param
            else (self.ns or 'default_robot')
        )

        # ── Redis (optional) ──────────────────────────────────────────────
        if self.use_redis:
            try:
                self.redis_client = redis.Redis(
                    host='localhost', port=6379, db=0, decode_responses=True)
                self.redis_client.ping()
                self.get_logger().info('Redis connected.')
            except redis.ConnectionError:
                self.get_logger().warn(
                    'Redis connection failed — Redis writes disabled.')
                self.use_redis    = False
                self.redis_client = None
        else:
            self.redis_client = None

        # ── State ─────────────────────────────────────────────────────────
        self.bridge             = CvBridge()
        self.tf_buffer          = Buffer()
        self.tf_listener        = TransformListener(self.tf_buffer, self)
        self.latest_depth_image = None
        self._last_write: dict[str, float] = {}

        # ── Subscriptions — RELATIVE topics ──────────────────────────────
        # With namespace=bot1, ROS 2 resolves:
        #   'camera/depth/image_raw' → /bot1/camera/depth/image_raw
        #   'yolo_raw'               → /bot1/yolo_raw
        self.create_subscription(
            Image,
            'camera/depth/image_raw',
            self._depth_cb,
            qos_profile_sensor_data
        )
        self.create_subscription(
            String,
            'yolo_raw',
            self._yolo_cb,
            10
        )

        self.get_logger().info(
            f'VisionMemoryNode ready  (robot_id={self.robot_id})'
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _depth_cb(self, msg: Image):
        try:
            self.latest_depth_image = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='32FC1'
            )
        except Exception as exc:
            self.get_logger().warn(
                f'Depth conversion failed: {exc}', once=True)

    def _yolo_cb(self, msg: String):
        try:
            det = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().error('Malformed YOLO JSON — skipping.')
            return

        obj_name = det.get('class', 'unknown')

        # Deduplicate within cooldown window
        now = time.monotonic()
        if now - self._last_write.get(obj_name, 0.0) < DEDUP_COOLDOWN_S:
            return

        self.get_logger().info(f'Processing detection: {obj_name}')

        # ── Distance: LiDAR preferred, depth cam fallback ─────────────────
        lidar_dist = det.get('lidar_dist')
        if lidar_dist is not None and lidar_dist > 0:
            distance    = lidar_dist
            dist_source = 'lidar'
        else:
            distance    = self._sample_depth(det)
            dist_source = 'depth'

        # ── Robot pose from TF ────────────────────────────────────────────
        rover_x, rover_y, rover_yaw = self._lookup_pose()

        # ── Project object into world/map frame ───────────────────────────
        bearing_deg = det.get('bearing_deg')
        obj_heading = (
            rover_yaw + math.radians(bearing_deg)
            if bearing_deg is not None
            else rover_yaw
        )

        cam_x = rover_x + CAMERA_OFFSET_X * math.cos(rover_yaw)
        cam_y = rover_y + CAMERA_OFFSET_X * math.sin(rover_yaw)
        obj_x = cam_x + distance * math.cos(obj_heading)
        obj_y = cam_y + distance * math.sin(obj_heading)

        now_dt  = datetime.now().astimezone().isoformat()
        payload = {
            'robot_id':    self.robot_id,
            'x':           round(obj_x, 3),
            'y':           round(obj_y, 3),
            'yaw':         round(rover_yaw, 3),
            'confidence':  det.get('confidence', 0.0),
            'lidar_dist':  round(distance, 3),
            'bearing_deg': bearing_deg,
            'rel_x':       det.get('rel_x'),
            'rel_y':       det.get('rel_y'),
            'dist_source': dist_source,
            'timestamp':   now_dt,
        }

        self._write_to_json(obj_name, payload)

        if self.use_redis and self.redis_client:
            redis_payload = payload.copy()
            redis_payload['Id']       = f'{obj_name}_{self.robot_id}'
            redis_payload['Obj name'] = obj_name
            redis_payload['X']        = payload['x']
            redis_payload['Y']        = payload['y']
            redis_payload['Yaw']      = payload['yaw']
            redis_payload['conf']     = payload['confidence']
            try:
                self.redis_client.set(obj_name, json.dumps(redis_payload))
            except redis.RedisError as exc:
                self.get_logger().error(f'Redis write failed: {exc}')

        self._last_write[obj_name] = now
        self.get_logger().info(
            f'Mapped {obj_name} → map ({obj_x:.2f}, {obj_y:.2f})'
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _sample_depth(self, det: dict) -> float:
        FALLBACK = 2.0
        if self.latest_depth_image is None:
            self.get_logger().warn(
                'No depth image yet — using fallback 2.0 m.', once=True)
            return FALLBACK
        try:
            u, v = int(det['u_center']), int(det['v_center'])
            h, w = self.latest_depth_image.shape[:2]
            if not (0 <= u < w and 0 <= v < h):
                return FALLBACK
            d = float(self.latest_depth_image[v, u])
            if math.isnan(d) or math.isinf(d) or d <= 0.0:
                return FALLBACK
            return d
        except (KeyError, IndexError, ValueError) as exc:
            self.get_logger().warn(
                f'Depth extraction error: {exc} — fallback.')
            return FALLBACK

    def _write_to_json(self, obj_name: str, payload: dict):
        """Atomically merge detection into the shared JSON file."""
        try:
            os.makedirs(
                os.path.dirname(os.path.abspath(self.json_output_path)),
                exist_ok=True
            )
            with open(self.json_output_path, 'a+') as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                try:
                    f.seek(0)
                    content = f.read()
                    data = {}
                    if content:
                        try:
                            data = json.loads(content)
                        except json.JSONDecodeError:
                            self.get_logger().warn(
                                'JSON corrupt — starting fresh.')

                    data.setdefault(
                        'metadata',
                        {'last_updated': '', 'contributing_robots': []}
                    )
                    data.setdefault('detections', {})

                    data['metadata']['last_updated'] = payload['timestamp']
                    if self.robot_id not in data['metadata']['contributing_robots']:
                        data['metadata']['contributing_robots'].append(
                            self.robot_id)

                    data['detections'].setdefault(obj_name, [])
                    entries = [
                        e for e in data['detections'][obj_name]
                        if e.get('robot_id') != self.robot_id
                    ]
                    entries.append(payload)
                    data['detections'][obj_name] = entries

                    f.seek(0)
                    f.truncate()
                    json.dump(data, f, indent=2)
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)
        except Exception as exc:
            self.get_logger().error(f'JSON write failed: {exc}')

    def _lookup_pose(self) -> tuple[float, float, float]:
        """
        Return (x, y, yaw) of base_footprint in the map frame.

        Frame naming follows slam.launch.py conventions for this swarm:
          map frame  = '{robot}/map'           e.g. 'bot1/map'
          odom frame = '{robot}/odom'          e.g. 'bot1/odom'
          base frame = '{robot}/base_footprint'

        Falls back to odom frame if map is not yet published (SLAM still
        initialising), then to (0, 0, 0) if TF tree is not ready at all.

        CHANGED from Fortress version: 'map' was looked up as a global
        frame, which fails in the swarm because each robot has its own
        per-robot map frame.
        """
        if self.ns:
            base_frame = f'{self.ns}/base_footprint'
            map_frame  = f'{self.ns}/map'
            odom_frame = f'{self.ns}/odom'
        else:
            base_frame = 'base_footprint'
            map_frame  = 'map'
            odom_frame = 'odom'

        for parent in (map_frame, odom_frame):
            try:
                t   = self.tf_buffer.lookup_transform(
                    parent, base_frame, rclpy.time.Time()
                )
                tx  = t.transform.translation.x
                ty  = t.transform.translation.y
                q   = t.transform.rotation
                yaw = math.atan2(
                    2.0 * (q.w * q.z + q.x * q.y),
                    1.0 - 2.0 * (q.y * q.y + q.z * q.z)
                )
                if parent == odom_frame:
                    self.get_logger().warn(
                        f'{map_frame} not ready — using {odom_frame} '
                        f'(may drift).', once=True
                    )
                return tx, ty, yaw
            except TransformException:
                continue

        self.get_logger().warn(
            'TF tree not ready — assuming origin (0, 0, 0).', once=True
        )
        return 0.0, 0.0, 0.0


def main(args=None):
    rclpy.init(args=args)
    node = VisionMemoryNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
