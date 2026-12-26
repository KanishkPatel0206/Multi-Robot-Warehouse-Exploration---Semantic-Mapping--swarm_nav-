# Multi-Robot Warehouse Mapping (`swarm_nav`)

**Two simulated robots find shelves and boxes in a warehouse and mark them on one shared map.**

ROS 2 Humble · Gazebo · YOLOv8 · LiDAR · TurtleBot3 Waffle Pi

![Two robots driving through a simulated warehouse, with their labelled camera views and the shared object map](assets/demo.gif)

*Gazebo simulation, 15 seconds. The robots were given destinations; detection and marking run live.*

## Results

| | |
|---|---|
| **6 of 6** | objects shown on the map were real: 3 shelves, 2 boxes, 1 chair |
| **3 to 31 cm** | distance between each mark and the object's real position |
| **0** | false or double marks shown |
| **13 per second** | camera pictures checked per robot, on an RTX 4050 |

*Measured in one 15-second simulated run, compared with the positions in the world file. Four more shelves in the building were not marked in that time.*

## Why it matters

A warehouse needs to know what is where. Here, each robot sees only part of the floor, but both write to the same map. When both see the same shelf, it is stored once, with both robots listed as sources.

## How it works

```mermaid
flowchart LR
  C[Camera] --> Y[YOLOv8 detection]
  L[LiDAR] --> D[Distance to the object]
  Y --> D
  D --> S{Does the distance fit<br/>the object's size?}
  S -- no --> X[No mark]
  S -- yes --> W[Position in the world]
  W --> F[Shared map<br/>shown after 2 sightings]
```

| File in `src/swarm_nav/swarm_nav/` | What it does |
|---|---|
| `yolo_vision_node.py` | Finds objects in the camera picture and measures their distance with the LiDAR |
| `world_object_mapper_node.py` | Turns sightings from both robots into one map (`/world_objects`, `world_objects.json`) |
| `vision_memory_node.py` | Keeps each robot's own list (`warehouse_objects.json`) |

**A problem worth solving:** a box seen *through* an open shelf was first marked at the shelf's position, because the LiDAR hit the shelf. The distance is now compared with how big the object looks, and rejected if the two don't fit.

## Run it

Needs Ubuntu 22.04, ROS 2 Humble, `ultralytics`, and a running simulation with robots named `robot1` and `robot2`.

```bash
cd ~/ros2_ws
colcon build
source install/setup.bash
ros2 launch swarm_nav vision_swarm.launch.py
```

Set the paths at the top of `vision_swarm.launch.py` to your own workspace. To switch on the size check for boxes, set `height_cardboard_box` to the height of your boxes in metres.

## Known limits

- Tested in simulation only, not on real robots.
- The detector knows three things: shelf, cardboard box and office chair. It sometimes mistakes part of a shelf for a box; the size check and the two-sightings rule are there to keep those off the map.
- The TurtleBot3 LiDAR reaches 3.5 m, so objects further away are seen but not marked.

## Team

| Name | Contribution |
|---|---|
| **Kanishk Patel** | Designed and built `swarm_nav`: detection, distance measurement, robot memory and the shared map |
| Atharva Bhosale, Varshini Lolla, Hari Charan, Ayush Kumar | Ported and modified the open-source exploration, SLAM and ROS 2 packages |

## Built on

- [`m-explore-ros2`](https://github.com/robo-friends/m-explore-ros2): exploration and map merging
- [`slam_gmapping`](https://github.com/charlielito/slam_gmapping): mapping
- [`Catch_Nearest_Turtle_ROS2`](https://github.com/batharva/Catch_Nearest_Turtle_ROS2): basis of `RL_Catch_Turtle`
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics): object detection
