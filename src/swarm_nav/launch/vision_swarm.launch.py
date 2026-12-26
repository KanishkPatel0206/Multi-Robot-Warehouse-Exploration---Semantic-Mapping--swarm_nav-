"""
vision_swarm.launch.py — swarm_nav (Gazebo Classic, ROS 2 Humble, WSL1)

Fix: removed scan:=base_scan remap. /bot1/scan exists in topic list;
     /bot1/base_scan does NOT. Node now subscribes to relative 'scan'.

Added — world frame + world_object_mapper_node
────────────────────────────────────────────────
multirobot_map_merge declares world_frame: "world" and
known_init_poses: true with fixed per-robot offsets in
map_merge/config/params.yaml, but it never actually broadcasts a TF
transform for that frame — it only stamps the merged occupancy-grid
message's header.frame_id. Without a real 'world' TF frame,
vision_memory_node's per-robot map-frame coordinates
('robot1/map', 'robot2/map') are not comparable across robots.

world_frame_broadcast() below reads the SAME init-pose values out of
multirobot_map_merge's own params.yaml (single source of truth — no
duplicated magic numbers) and republishes them as static transforms
'world' -> '{robot}/map'. That makes 'world' a real, queryable frame
that world_object_mapper_node then uses to project detections into
swarm-wide coordinates.

If multirobot_map_merge is ever reconfigured with
known_init_poses: false (poses estimated from image-feature matching
instead of fixed offsets), these static transforms will go stale —
that scenario isn't handled here and would need a follow-up that
publishes the *estimated* transform dynamically instead.
"""

import os
import yaml

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

ROBOTS           = ['robot1', 'robot2']
MODEL_PATH       = os.path.expanduser('~/ros2_ws/best.pt')
JSON_OUTPUT_PATH = os.path.expanduser('~/ros2_ws/warehouse_objects.json')
WORLD_JSON_PATH  = os.path.expanduser('~/ros2_ws/world_objects.json')

MAP_MERGE_PARAMS_PATH = (
    get_package_share_directory('multirobot_map_merge')
    + '/config/params.yaml'
)


def _load_robot_init_poses() -> dict:
    """
    Pull each robot's (x, y, z, yaw) straight out of
    multirobot_map_merge's params.yaml so the static transforms here
    can never drift out of sync with what map_merge itself assumes.

    Falls back to (0, 0, 0, 0) for any robot missing from that file
    (with a printed warning) rather than failing the whole launch.
    """
    with open(MAP_MERGE_PARAMS_PATH, 'r') as f:
        params = yaml.safe_load(f)

    mm_params = params.get('map_merge', {}).get('ros__parameters', {})

    poses = {}
    for robot in ROBOTS:
        prefix = f'/{robot}/map_merge/init_pose_'
        x = mm_params.get(prefix + 'x')
        y = mm_params.get(prefix + 'y')
        z = mm_params.get(prefix + 'z')
        yaw = mm_params.get(prefix + 'yaw')
        if None in (x, y, z, yaw):
            print(
                f'[vision_swarm.launch] WARNING: no init_pose found for '
                f'{robot} in {MAP_MERGE_PARAMS_PATH} — defaulting to '
                f'(0, 0, 0, 0). Fix map_merge/config/params.yaml if this '
                f'is unexpected.'
            )
            x, y, z, yaw = 0.0, 0.0, 0.0, 0.0
        poses[robot] = (x, y, z, yaw)
    return poses


def _world_frame_broadcast(robot: str, pose: tuple) -> Node:
    x, y, z, yaw = pose
    return Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name=f'world_to_{robot}_map_broadcaster',
        output='screen',
        arguments=[
            '--x', str(x), '--y', str(y), '--z', str(z),
            '--yaw', str(yaw), '--pitch', '0', '--roll', '0',
            '--frame-id', 'world',
            '--child-frame-id', f'{robot}/map',
        ],
    )


def generate_launch_description():
    nodes = []
    init_poses = _load_robot_init_poses()

    for robot in ROBOTS:

        nodes.append(_world_frame_broadcast(robot, init_poses[robot]))

        yolo_node = Node(
            package='swarm_nav',
            executable='yolo_vision_node',
            name='yolo_vision_node',
            namespace=robot,
            output='screen',
            parameters=[{
                'model_path':   MODEL_PATH,
                'device':       'cpu',
                'frame_skip':   1,
                'use_sim_time': True,
            }],
            remappings=[
                ('camera/image_raw', 'intel_realsense_r200_depth/image_raw'),
                ('scan', 'scan'),
                ],
        )

        memory_node = Node(
            package='swarm_nav',
            executable='vision_memory_node',
            name='vision_memory_node',
            namespace=robot,
            output='screen',
            parameters=[{
                'json_output_path': JSON_OUTPUT_PATH,
                'use_redis':        False,
                'robot_id':         robot,
                'use_sim_time':     True,
            }],
            # No remappings needed:
            #   'camera/depth/image_raw' → /bot1/camera/depth/image_raw  ✓ exists
            #   'yolo_raw'               → /bot1/yolo_raw                 ✓ exists
        )

        world_mapper_node = Node(
            package='swarm_nav',
            executable='world_object_mapper_node',
            name='world_object_mapper_node',
            namespace=robot,
            output='screen',
            parameters=[{
                'json_output_path': WORLD_JSON_PATH,
                'robot_id':         robot,
                'fusion_radius_m':  0.6,
                'use_sim_time':     True,
            }],
            # Subscribes to relative 'yolo_raw' → '{robot}/yolo_raw', same as
            # vision_memory_node. Publishes to the ABSOLUTE topic
            # '/world_objects' (set in the node itself), shared by all robots.
        )

        nodes.append(yolo_node)
        nodes.append(memory_node)
        nodes.append(world_mapper_node)

    return LaunchDescription(nodes)
