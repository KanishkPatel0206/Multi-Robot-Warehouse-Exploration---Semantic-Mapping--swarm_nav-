"""Train PPO and save the policy used by the ROS 2 inference node."""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from rl.turtle_catch_env import TurtleCatchEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=250_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-targets", type=int, default=3)
    parser.add_argument("--moving-targets", action="store_true")
    parser.add_argument("--output", default="models/ppo_turtle_catch")
    args = parser.parse_args()
    environment = make_vec_env(lambda: TurtleCatchEnv(args.num_targets, args.moving_targets), n_envs=4, seed=args.seed)
    model = PPO("MlpPolicy", environment, verbose=1, seed=args.seed, tensorboard_log="runs")
    model.learn(total_timesteps=args.timesteps, progress_bar=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    environment.close()


if __name__ == "__main__":
    main()
