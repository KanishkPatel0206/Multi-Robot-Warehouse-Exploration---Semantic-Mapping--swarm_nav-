"""Evaluate a PPO policy over held-out randomized episodes and write a CSV."""

import argparse
import csv
from pathlib import Path

from stable_baselines3 import PPO

from rl.turtle_catch_env import TurtleCatchEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/ppo_turtle_catch.zip")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-targets", type=int, default=3)
    parser.add_argument("--moving-targets", action="store_true")
    parser.add_argument("--output", default="experiments/ppo_results.csv")
    args = parser.parse_args()
    model, environment = PPO.load(args.model), TurtleCatchEnv(args.num_targets, args.moving_targets)
    rows = []
    for episode in range(args.episodes):
        observation, _ = environment.reset(seed=10_000 + episode)
        terminated = truncated = False
        total_reward = 0.0
        final_info = {}
        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, final_info = environment.step(action)
            total_reward += reward
        rows.append({"episode": episode, "success": int(terminated), "steps": environment.steps, "catch_time_s": environment.steps * environment.dt, "final_distance": final_info["distance"], "return": total_reward})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    success_rate = sum(row["success"] for row in rows) / len(rows)
    print(f"Wrote {output}; success rate: {success_rate:.1%}")


if __name__ == "__main__":
    main()
