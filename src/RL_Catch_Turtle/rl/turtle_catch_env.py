"""A lightweight Gymnasium approximation of the turtlesim nearest-target task."""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class TurtleCatchEnv(gym.Env):
    """Continuous-control pursuit task with randomized static or moving targets.

    Actions are normalized ``[linear, angular]`` commands.  The observation is
    normalized distance, heading error, and the previously applied velocities.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        num_targets=3,
        moving_targets=False,
        max_steps=500,
        dt=0.1,
        max_linear_speed=2.0,
        max_angular_speed=4.0,
        catch_radius=0.5,
    ):
        super().__init__()
        if num_targets < 1:
            raise ValueError("num_targets must be at least one")
        self.num_targets, self.moving_targets, self.max_steps = num_targets, moving_targets, max_steps
        self.dt, self.max_linear_speed = dt, max_linear_speed
        self.max_angular_speed, self.catch_radius = max_angular_speed, catch_radius
        self.world_size = 11.0
        self.max_distance = math.hypot(self.world_size, self.world_size)
        self.action_space = spaces.Box(np.array([0.0, -1.0], np.float32), np.ones(2, np.float32), dtype=np.float32)
        self.observation_space = spaces.Box(-np.ones(4, np.float32), np.ones(4, np.float32), dtype=np.float32)
        self.hunter = None
        self.targets = None
        self.target_velocities = None
        self.last_linear = self.last_angular = 0.0
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.hunter = self.np_random.uniform(1.0, 10.0, size=3)
        self.hunter[2] = self.np_random.uniform(-math.pi, math.pi)
        self.targets = self.np_random.uniform(0.5, 10.5, size=(self.num_targets, 2))
        self.target_velocities = self.np_random.uniform(-0.7, 0.7, size=(self.num_targets, 2)) if self.moving_targets else np.zeros((self.num_targets, 2))
        self.last_linear = self.last_angular = 0.0
        self.steps = 0
        return self._observation(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), self.action_space.low, self.action_space.high)
        self.last_linear = float(action[0]) * self.max_linear_speed
        self.last_angular = float(action[1]) * self.max_angular_speed
        self.hunter[2] = self._wrap(self.hunter[2] + self.last_angular * self.dt)
        self.hunter[:2] = np.clip(self.hunter[:2] + self.last_linear * self.dt * np.array([math.cos(self.hunter[2]), math.sin(self.hunter[2])]), 0.0, self.world_size)
        self._move_targets()
        self.steps += 1
        distance, heading_error = self._nearest_metrics()
        caught = distance <= self.catch_radius
        terminated, truncated = caught, self.steps >= self.max_steps
        # Dense progress signal plus a sparse terminal success reward.
        reward = 100.0 if caught else -0.1 - 0.5 * (distance / self.max_distance) - 0.05 * abs(heading_error) / math.pi
        return self._observation(), reward, terminated, truncated, {"distance": distance, "caught": caught}

    def _move_targets(self):
        self.targets += self.target_velocities * self.dt
        for axis in range(2):
            lower, upper = self.targets[:, axis] < 0.0, self.targets[:, axis] > self.world_size
            self.target_velocities[lower | upper, axis] *= -1.0
            self.targets[:, axis] = np.clip(self.targets[:, axis], 0.0, self.world_size)

    def _nearest_metrics(self):
        deltas = self.targets - self.hunter[:2]
        distances = np.linalg.norm(deltas, axis=1)
        delta = deltas[int(np.argmin(distances))]
        desired = math.atan2(delta[1], delta[0])
        return float(np.min(distances)), self._wrap(desired - self.hunter[2])

    def _observation(self):
        distance, heading_error = self._nearest_metrics()
        return np.array([distance / self.max_distance, heading_error / math.pi, self.last_linear / self.max_linear_speed, self.last_angular / self.max_angular_speed], dtype=np.float32)

    @staticmethod
    def _wrap(angle):
        return math.atan2(math.sin(angle), math.cos(angle))
