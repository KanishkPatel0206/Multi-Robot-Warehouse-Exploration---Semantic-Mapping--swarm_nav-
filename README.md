# Multi-Robot Warehouse Exploration & Semantic Mapping (`ros2_ws`)

ROS 2 Humble workspace for multi-robot warehouse exploration and vision-based semantic object mapping in Gazebo Classic (WSL1).

## Team Members

| Name | Roll Number | Contribution |
| :--- | :--- | :--- |
| **Kanishk Patel** | `ME24B035` | Designed and implemented `swarm_nav` (YOLO vision, LiDAR ranging, per-robot memory, and world-frame object fusion) |
| **Atharva Bhosale** | `ME24B005` | Ported and modified open-source exploration / SLAM / ROS 2 packages |
| **Varshini Lolla** | `ME25B020` | Ported and modified open-source exploration / SLAM / ROS 2 packages |
| **Hari Charan** | `ME25B039` | Ported and modified open-source exploration / SLAM / ROS 2 packages |
| **Ayush Kumar** | `EE25B008` | Ported and modified open-source exploration / SLAM / ROS 2 packages |

## Repository Structure & Attribution

- **`src/swarm_nav/`** *(Original work by Kanishk Patel, `ME24B035`)* — ROS 2 Humble perception and semantic mapping package for two TurtleBot3 Waffle Pi robots (`robot1`, `robot2`):
  - `yolo_vision_node.py` — YOLOv8 (`best.pt`) object detection + ±2° median `LaserScan` ranging (`yolo_raw`, `yolo/debug_image`).
  - `vision_memory_node.py` — Per-robot `{ns}/map` projection, depth/LiDAR fallback, cooldown deduplication, and `fcntl`-locked JSON storage (`warehouse_objects.json`).
  - `world_object_mapper_node.py` — Cross-robot `world`-frame projection, `0.6 m` confidence-weighted object fusion (`world_objects.json`), and latched `/world_objects` publishing.
  - `launch/vision_swarm.launch.py` — Launches all perception nodes for `robot1` & `robot2` and broadcasts static `world -> {robot}/map` transforms synced with `multirobot_map_merge`.
- **Ported & modified open-source repositories:**
  - `src/m-explore-ros2/` — Frontier exploration and multi-robot map merging (based on [`robo-friends/m-explore-ros2`](https://github.com/robo-friends/m-explore-ros2)).
  - `src/slam_gmapping/` — Namespaced GMapping SLAM for ROS 2 (based on [`charlielito/slam_gmapping`](https://github.com/charlielito/slam_gmapping), `feature/namespace_launch`).
  - `src/RL_Catch_Turtle/` — Reinforcement learning turtle-catching package (based on [`batharva/Catch_Nearest_Turtle_ROS2`](https://github.com/batharva/Catch_Nearest_Turtle_ROS2)).
- **Top-level artifacts:**
  - `best.pt` — Custom-trained YOLOv8 weights (`shelf`, `cardboard_box`, `office_chair`).
  - `warehouse_objects.json` — Recorded per-robot object detections from Gazebo simulation.
  - `swarm_nav_report.docx` — Summary report of the work done in `swarm_nav`.

## Quick Start

```bash
cd ~/ros2_ws
colcon build
source install/setup.bash
ros2 launch swarm_nav vision_swarm.launch.py
```

