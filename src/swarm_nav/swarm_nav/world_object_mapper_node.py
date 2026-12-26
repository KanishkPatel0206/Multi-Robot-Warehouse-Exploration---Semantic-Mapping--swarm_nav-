"""
world_object_mapper_node.py — swarm_nav (Gazebo Classic · ROS 2 Humble · WSL1)

Purpose
───────
vision_memory_node.py projects each detection into the ROBOT'S OWN map
frame ('{ns}/map'). That's fine for that robot's local bookkeeping, but
it means robot1's and robot2's coordinates are NOT comparable — they
live in two different, independently-originated frames. Two robots
looking at the same physical box end up with two unrelated (x, y)
pairs.

This node fixes that by projecting detections into the swarm-wide
'world' frame instead, then fusing detections of the same class that
land close to each other (regardless of which robot saw them) into a
single tracked object instance with a stable id.

IMPORTANT — this depends on a 'world' frame actually existing in TF.
map_merge (multirobot_map_merge) declares world_frame: "world" in its
params.yaml but never broadcasts it — it only stamps the merged
occupancy-grid header with that frame_id for RViz. The accompanying
launch change (world_frame_broadcast in vision_swarm.launch.py) adds
static_transform_publisher nodes using the SAME init-pose values
already declared in map_merge/config/params.yaml, so 'world' becomes
a real, queryable TF frame. If you don't launch that alongside this
node, every TF lookup here will fail and detections will be dropped.

If you later switch map_merge to known_init_poses: false (poses
estimated from image feature matching instead of fixed offsets), the
static transforms published alongside this node will go stale — that
case isn't handled here and would need its own follow-up.

Design notes
────────────
- One instance of this node runs per robot namespace (same pattern as
  vision_memory_node), subscribing to that robot's own 'yolo_raw'.
- Fusion happens at write-time: a new detection is matched against
  existing world-object instances of the same class within
  FUSION_RADIUS_M. A match updates that instance (confidence-weighted
  position average, contributing_robots set, last_seen). No match
  creates a new instance with a fresh id.
- The shared file write uses the same flock-based read/merge/write
  pattern as vision_memory_node, so multiple robot processes writing
  concurrently is safe.
- A new object stays 'confirmed: false' in the file, and is not published,
  until it has been seen MIN_OBSERVATIONS times.
- Fused state is also published on a flat (non-namespaced) topic,
  '/world_objects', as a JSON string — so other robots/processes can
  react immediately instead of polling the file.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import math
import time
import fcntl
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSHistoryPolicy
from std_msgs.msg import String
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

# ── Constants ────────────────────────────────────────────────────────────────

# Minimum seconds between processing the same object class per robot.
DEDUP_COOLDOWN_S = 2.0

# Camera-to-base_link forward offset (turtlebot3_waffle_pi URDF,
# camera_joint origin xyz="0.073 -0.011 0.084"). Same value used in
# vision_memory_node.py — keep these in sync if the robot model changes.
CAMERA_OFFSET_X = 0.073   # metres forward along robot heading

# Two detections of the same class within this radius (metres) in the
# world frame are treated as the same physical object.
FUSION_RADIUS_M = 0.6

# Shelves are 1.04 m long, so two robots looking at opposite ends of one shelf
# can measure points up to a shelf length apart.
SHELF_FUSION_RADIUS_M = 1.0

# An object is only announced on /world_objects after this many sightings.
MIN_OBSERVATIONS = 2

WORLD_FRAME = 'world'


class WorldObjectMapperNode(Node):

    def __init__(self):
        super().__init__('world_object_mapper_node')

        # ── Parameters ───────────────────────────────────────────────────
        self.declare_parameter(
            'json_output_path',
            os.path.expanduser('~/yolo_in_ros2/world_objects.json')
        )
        self.declare_parameter('robot_id', '')
        self.declare_parameter('fusion_radius_m', FUSION_RADIUS_M)
        self.declare_parameter('shelf_fusion_radius_m', SHELF_FUSION_RADIUS_M)
        self.declare_parameter('min_observations', MIN_OBSERVATIONS)
        # NOTE: do NOT declare 'use_sim_time' — built-in ROS 2 parameter.

        self.json_output_path = (
            self.get_parameter('json_output_path')
                .get_parameter_value().string_value
        )
        self.fusion_radius_m = (
            self.get_parameter('fusion_radius_m')
                .get_parameter_value().double_value
        )

        self.shelf_fusion_radius_m = self.get_parameter('shelf_fusion_radius_m').value
        self.min_observations = self.get_parameter('min_observations').value

        ns = self.get_namespace()
        self.ns = '' if ns == '/' else ns.lstrip('/')
        robot_id_param = (
            self.get_parameter('robot_id')
                .get_parameter_value().string_value
        )
        self.robot_id = (
            robot_id_param if robot_id_param
            else (self.ns or 'default_robot')
        )

        # ── State ────────────────────────────────────────────────────────
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        # Recent sightings per class: [(time, x, y)]
        self._recent: dict[str, list] = {}

        # ── Subscriptions — relative topic, resolves to '{ns}/yolo_raw' ──
        self.create_subscription(
            String,
            'yolo_raw',
            self._yolo_cb,
            10
        )

        # ── Publisher — ABSOLUTE topic so every robot's instance of this
        #    node publishes to the SAME global topic, not '{ns}/world_objects'
        latched_qos = QoSProfile(
            depth=10,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
        )
        self.world_objects_pub = self.create_publisher(
            String, '/world_objects', latched_qos
        )

        self.get_logger().info(
            f'WorldObjectMapperNode ready  (robot_id={self.robot_id}, '
            f'fusion_radius={self.fusion_radius_m} m)'
        )

    # ── Callbacks ────────────────────────────────────────────────────────────

    def _yolo_cb(self, msg: String):
        try:
            det = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().error('Malformed YOLO JSON — skipping.')
            return

        obj_name = det.get('class', 'unknown')

        # ── Distance: LiDAR preferred, depth cam fallback already baked
        #    into the upstream message via 'lidar_dist' / null handling.
        #    world_object_mapper trusts whatever yolo_vision_node measured;
        #    it does not re-sample depth itself.
        distance = det.get('lidar_dist')
        if distance is None or distance <= 0:
            self.get_logger().warn(
                f'No usable distance for {obj_name} — skipping.', once=False
            )
            return

        # ── Robot pose in the shared WORLD frame (not '{ns}/map') ─────────
        pose = self._lookup_world_pose()
        if pose is None:
            self.get_logger().warn(
                f"No '{WORLD_FRAME}' transform yet for {self.ns or 'robot'} "
                f'— is world_frame_broadcast launched? Skipping detection.',
                once=True
            )
            return
        rover_x, rover_y, rover_yaw = pose

        bearing_deg = det.get('bearing_deg')
        obj_heading = (
            rover_yaw + math.radians(bearing_deg)
            if bearing_deg is not None
            else rover_yaw
        )

        cam_x = rover_x + CAMERA_OFFSET_X * math.cos(rover_yaw)
        cam_y = rover_y + CAMERA_OFFSET_X * math.sin(rover_yaw)
        world_x = cam_x + distance * math.cos(obj_heading)
        world_y = cam_y + distance * math.sin(obj_heading)

        # Cooldown per PLACE, not per class: with several shelves in view, a
        # per-class cooldown recorded one of them and ignored the others.
        now = time.monotonic()
        recent = [r for r in self._recent.get(obj_name, [])
                  if now - r[0] < DEDUP_COOLDOWN_S]
        self._recent[obj_name] = recent
        if any(math.hypot(x - world_x, y - world_y) <= self._radius(obj_name)
               for _, x, y in recent):
            return

        confidence = det.get('confidence', 0.0)
        now_dt = datetime.now().astimezone().isoformat()

        self._fuse_and_write(
            obj_name=obj_name,
            world_x=round(world_x, 3),
            world_y=round(world_y, 3),
            confidence=confidence,
            timestamp=now_dt,
        )

        recent.append((now, world_x, world_y))

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _radius(self, obj_name):
        return (self.shelf_fusion_radius_m if 'shelf' in obj_name
                else self.fusion_radius_m)

    def _lookup_world_pose(self):
        """
        Return (x, y, yaw) of this robot's base_footprint in the shared
        WORLD frame, or None if that transform isn't available yet.

        Relies on world_frame_broadcast (static_transform_publisher pair)
        publishing 'world' -> '{ns}/map'; tf2 chains the rest
        ('{ns}/map' -> '{ns}/odom' -> '{ns}/base_footprint') the same way
        vision_memory_node already does locally.
        """
        base_frame = f'{self.ns}/base_footprint' if self.ns else 'base_footprint'
        try:
            t = self.tf_buffer.lookup_transform(
                WORLD_FRAME, base_frame, rclpy.time.Time()
            )
        except TransformException:
            return None

        tx = t.transform.translation.x
        ty = t.transform.translation.y
        q = t.transform.rotation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )
        return tx, ty, yaw

    def _fuse_and_write(self, obj_name, world_x, world_y, confidence, timestamp):
        """
        Atomically merge a new world-frame detection into the shared
        world_objects.json file, fusing it into an existing tracked
        instance if one of the same class is within fusion_radius_m,
        otherwise creating a new instance with a stable id.
        """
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
                                'world_objects.json corrupt — starting fresh.')

                    data.setdefault(
                        'metadata',
                        {
                            'last_updated': '',
                            'contributing_robots': [],
                            'world_frame': WORLD_FRAME,
                            'fusion_radius_m': self.fusion_radius_m,
                            'next_instance_index': {},
                        }
                    )
                    data.setdefault('objects', {})

                    data['metadata']['last_updated'] = timestamp
                    if self.robot_id not in data['metadata']['contributing_robots']:
                        data['metadata']['contributing_robots'].append(self.robot_id)

                    instances = data['objects'].setdefault(obj_name, [])
                    fused = self._find_fusion_match(
                        instances, world_x, world_y, self._radius(obj_name))

                    if fused is not None:
                        self._merge_into_instance(
                            fused, world_x, world_y, confidence,
                            self.robot_id, timestamp
                        )
                        out_instance = fused
                    else:
                        next_idx = data['metadata']['next_instance_index'].get(
                            obj_name, 1
                        )
                        new_instance = {
                            'id': f'{obj_name}_{next_idx:04d}',
                            'x': world_x,
                            'y': world_y,
                            'confidence': confidence,
                            'contributing_robots': [self.robot_id],
                            'observations': 1,
                            'first_seen': timestamp,
                            'last_seen': timestamp,
                        }
                        instances.append(new_instance)
                        data['metadata']['next_instance_index'][obj_name] = next_idx + 1
                        out_instance = new_instance

                    out_instance['confirmed'] = (
                        out_instance['observations'] >= self.min_observations)

                    f.seek(0)
                    f.truncate()
                    json.dump(data, f, indent=2)
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)

            if out_instance['confirmed']:
                self._publish_world_object(obj_name, out_instance)

        except Exception as exc:
            self.get_logger().error(f'world_objects.json write failed: {exc}')

    def _find_fusion_match(self, instances, x, y, radius):
        """Return the nearest existing instance within radius, or None."""
        best = None
        best_dist = radius
        for inst in instances:
            d = math.hypot(inst['x'] - x, inst['y'] - y)
            if d <= best_dist:
                best = inst
                best_dist = d
        return best

    @staticmethod
    def _merge_into_instance(inst, x, y, confidence, robot_id, timestamp):
        """Confidence-weighted running average of position, in place."""
        w_old = inst['confidence'] * inst['observations']
        w_new = confidence
        total_w = w_old + w_new if (w_old + w_new) > 0 else 1.0

        inst['x'] = round((inst['x'] * w_old + x * w_new) / total_w, 3)
        inst['y'] = round((inst['y'] * w_old + y * w_new) / total_w, 3)
        inst['confidence'] = round(max(inst['confidence'], confidence), 3)
        inst['observations'] += 1
        inst['last_seen'] = timestamp
        if robot_id not in inst['contributing_robots']:
            inst['contributing_robots'].append(robot_id)

    def _publish_world_object(self, obj_name, instance):
        msg = String()
        msg.data = json.dumps({'class': obj_name, **instance})
        self.world_objects_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = WorldObjectMapperNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
