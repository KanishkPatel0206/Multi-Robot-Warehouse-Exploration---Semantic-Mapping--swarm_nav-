# RL Catch Nearest Turtle (ROS 2)

This project compares two controllers for nearest-target pursuit in `turtlesim`:

- **Classical baseline:** a proportional distance/heading controller.
- **RL controller:** a PPO policy trained in a reproducible Gymnasium environment and deployed as a ROS 2 node.

The RL policy receives the nearest target's normalized distance and heading error, along with the previously commanded linear and angular velocities. It outputs normalized continuous linear and angular velocity commands.

## Repository layout

```text
my_turtle_bringup/        ROS launch files and controller parameters
turtlesim_node/           target spawner, classical controller, PPO inference node
rl/                       Gymnasium environment, training, and evaluation scripts
models/                   saved PPO policies (created locally; not committed)
experiments/              evaluation CSVs and plots (created locally; not committed)
```

## 1. Build the ROS 2 workspace

Place this repository in the `src` folder of a ROS 2 workspace, then build and source it:

```bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select my_robot_interface turtlesim_node my_turtle_bringup
source install/setup.bash
```

The baseline needs ROS 2, `turtlesim`, `geometry_msgs`, and Python dependencies already declared in the ROS packages.

## 2. Run the classical baseline

```bash
ros2 launch my_turtle_bringup turtlesim_catch_them_all.launch.xml
```

This remains the reference controller for comparison. It selects the closest spawned turtle and calls the existing `catch_turtle` service when it reaches the catch radius.

## 3. Train PPO

Use a Python environment compatible with the ROS Python environment, then install the training dependencies:

```bash
python -m pip install -r requirements.txt
python -m rl.train --timesteps 250000 --seed 42
```

The trained model is saved as `models/ppo_turtle_catch.zip`. To train with moving targets, add `--moving-targets`. The environment uses randomized target layouts on every reset, so a saved model is not fitted to one fixed scene.

## 4. Evaluate on held-out episodes

```bash
python -m rl.evaluate --model models/ppo_turtle_catch.zip --episodes 100 --output experiments/ppo_results.csv
```

The CSV contains success, catch time, number of steps, final distance, and episode return. Run the same fixed evaluation protocol for the classical controller before making any performance claim.

## 5. Deploy the policy in ROS 2

Pass the saved policy with an absolute `model_path`, source the workspace, then launch:

```bash
ros2 launch my_turtle_bringup turtlesim_rl.launch.xml model_path:=/absolute/path/to/models/ppo_turtle_catch.zip
```

`rl_turtle_controller` subscribes to `/turtle1/pose` and `alive_turtles`, selects the nearest turtle, runs deterministic PPO inference, publishes `/turtle1/cmd_vel`, and uses the existing `catch_turtle` service within the configured catch radius.

## RL formulation

| Component | Design |
| --- | --- |
| Observation | normalized nearest-target distance, normalized heading error, previous linear velocity, previous angular velocity |
| Action | `[linear_velocity_fraction, angular_velocity_fraction]`, bounded to `[0, 1] × [-1, 1]` |
| Reward | `+100` for a catch; otherwise a step cost and distance/heading shaping penalties |
| Randomization | target positions every episode; optional target motion |
| Algorithm | PPO (`stable-baselines3`) |

The observation normalization and action scaling in `rl/turtle_catch_env.py` are deliberately mirrored in `turtlesim_node/rl_controller.py`. Change both together if the RL formulation changes.

## Suggested benchmark

Evaluate each controller over at least 100 randomized starting scenes and report only measured values:

- success rate;
- time to catch;
- path length (add to both evaluators when comparing); and
- control steps.

For a stronger generalization experiment, train with 2–5 targets, then evaluate with 6–10 targets or with `--moving-targets`.
