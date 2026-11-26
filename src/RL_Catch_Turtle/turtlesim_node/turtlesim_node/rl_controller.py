"""Deploy a trained PPO policy as a turtlesim ROS 2 controller."""

import math
from functools import partial

import rclpy
from geometry_msgs.msg import Twist
from my_robot_interface.msg import TurtleArray
from my_robot_interface.srv import CatchTurtle
from rclpy.node import Node
from turtlesim.msg import Pose


class RLTurtleController(Node):
    """Select the closest target and convert PPO actions into ``cmd_vel``."""

    def __init__(self):
        super().__init__("rl_turtle_controller")
        self.declare_parameter("model_path", "models/ppo_turtle_catch.zip")
        self.declare_parameter("control_frequency", 10.0)
        self.declare_parameter("max_linear_speed", 2.0)
        self.declare_parameter("max_angular_speed", 4.0)
        self.declare_parameter("catch_radius", 0.5)

        try:
            from stable_baselines3 import PPO
        except ImportError as error:
            raise RuntimeError(
                "stable-baselines3 is required for the RL controller. "
                "Install requirements.txt in the ROS Python environment."
            ) from error

        model_path = self.get_parameter("model_path").value
        self.model = PPO.load(model_path)
        self.max_linear_speed = float(self.get_parameter("max_linear_speed").value)
        self.max_angular_speed = float(self.get_parameter("max_angular_speed").value)
        self.catch_radius = float(self.get_parameter("catch_radius").value)
        frequency = float(self.get_parameter("control_frequency").value)
        if frequency <= 0.0:
            raise ValueError("control_frequency must be positive")

        self.pose = None
        self.targets = []
        self.last_linear = 0.0
        self.last_angular = 0.0
        self.catch_in_progress = False
        self.cmd_publisher = self.create_publisher(Twist, "/turtle1/cmd_vel", 10)
        self.create_subscription(Pose, "/turtle1/pose", self._on_pose, 10)
        self.create_subscription(TurtleArray, "alive_turtles", self._on_targets, 10)
        self.catch_client = self.create_client(CatchTurtle, "catch_turtle")
        self.create_timer(1.0 / frequency, self._control)
        self.get_logger().info(f"Loaded PPO policy from {model_path}")

    def _on_pose(self, pose):
        self.pose = pose

    def _on_targets(self, message):
        self.targets = list(message.turtles)

    def _nearest_target(self):
        if self.pose is None or not self.targets:
            return None
        return min(self.targets, key=lambda target: math.hypot(target.x - self.pose.x, target.y - self.pose.y))

    def _observation(self, target):
        dx, dy = target.x - self.pose.x, target.y - self.pose.y
        distance = math.hypot(dx, dy)
        desired_heading = math.atan2(dy, dx)
        heading_error = math.atan2(math.sin(desired_heading - self.pose.theta), math.cos(desired_heading - self.pose.theta))
        # Must stay in lockstep with rl/turtle_catch_env.py.
        return [
            min(distance / math.hypot(11.0, 11.0), 1.0),
            heading_error / math.pi,
            self.last_linear / self.max_linear_speed,
            self.last_angular / self.max_angular_speed,
        ]

    def _control(self):
        target = self._nearest_target()
        if target is None or self.catch_in_progress:
            return
        distance = math.hypot(target.x - self.pose.x, target.y - self.pose.y)
        if distance <= self.catch_radius:
            self._catch(target.name)
            return

        action, _ = self.model.predict(self._observation(target), deterministic=True)
        linear = float(max(0.0, min(1.0, action[0]))) * self.max_linear_speed
        angular = float(max(-1.0, min(1.0, action[1]))) * self.max_angular_speed
        command = Twist()
        command.linear.x, command.angular.z = linear, angular
        self.cmd_publisher.publish(command)
        self.last_linear, self.last_angular = linear, angular

    def _catch(self, name):
        if not self.catch_client.wait_for_service(timeout_sec=0.1):
            self.get_logger().warn("Waiting for catch_turtle service")
            return
        self.catch_in_progress = True
        request = CatchTurtle.Request()
        request.name = name
        future = self.catch_client.call_async(request)
        future.add_done_callback(partial(self._on_catch_response, name=name))

    def _on_catch_response(self, future, name):
        self.catch_in_progress = False
        try:
            if not future.result().success:
                self.get_logger().warn(f"Could not catch {name}")
        except Exception as error:
            self.get_logger().error(f"Catch service failed: {error}")


def main(args=None):
    rclpy.init(args=args)
    node = RLTurtleController()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
