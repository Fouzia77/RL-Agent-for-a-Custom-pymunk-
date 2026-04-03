"""
evaluate.py — Load and visualise a trained PPO agent
=====================================================
Usage:
    python evaluate.py --model_path models/ppo_model.zip [--episodes N]
                       [--save_gif] [--gif_path media/agent.gif]
                       [--headless]
"""

import argparse
import os

import imageio
import numpy as np
import pygame
from stable_baselines3 import PPO

from environment import DoublePendulumEnv


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO agent")
    parser.add_argument("--model_path", type=str, default="models/ppo_model.zip",
                        help="Path to the saved PPO model (.zip)")
    parser.add_argument("--episodes",   type=int, default=5,
                        help="Number of evaluation episodes (default: 5)")
    parser.add_argument("--save_gif",   action="store_true",
                        help="Save a GIF of the evaluation")
    parser.add_argument("--gif_path",   type=str, default="media/agent.gif",
                        help="Output path for the GIF (default: media/agent.gif)")
    parser.add_argument("--headless",   action="store_true",
                        help="Run without rendering a window (for servers)")
    parser.add_argument("--max_steps",  type=int, default=500,
                        help="Max steps per episode for recording (default: 500)")
    return parser.parse_args()


def main():
    args = parse_args()

    render_mode = "rgb_array" if args.headless or args.save_gif else "human"

    # ------------------------------------------------------------------ #
    # Load model and environment
    # ------------------------------------------------------------------ #
    env = DoublePendulumEnv(render_mode=render_mode)

    print(f"[evaluate] Loading model: {args.model_path}")
    model = PPO.load(args.model_path, env=env)
    print("[evaluate] Model loaded successfully.")

    if args.save_gif:
        os.makedirs(os.path.dirname(args.gif_path) if os.path.dirname(args.gif_path) else ".", exist_ok=True)

    frames = []
    episode_rewards = []

    for ep in range(args.episodes):
        obs, info = env.reset()
        total_reward = 0.0
        done = False
        step = 0

        while not done and step < args.max_steps:
            # Deterministic action (no exploration noise at eval time)
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            step += 1

            # Render
            if render_mode == "rgb_array":
                frame = env.render()
                if frame is not None and args.save_gif:
                    frames.append(frame.astype(np.uint8))
            else:
                env.render()

            # Keep pygame alive on non-headless mode
            if not args.headless:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        done = True

        episode_rewards.append(total_reward)
        print(f"  Episode {ep + 1}/{args.episodes} | steps={step} | reward={total_reward:.2f}")

    # ------------------------------------------------------------------ #
    # Save GIF
    # ------------------------------------------------------------------ #
    if args.save_gif and frames:
        print(f"[evaluate] Saving GIF ({len(frames)} frames) → {args.gif_path}")
        imageio.mimsave(args.gif_path, frames, fps=30)
        print(f"[evaluate] GIF saved: {args.gif_path}")

    mean_r = float(np.mean(episode_rewards))
    print(f"\n[evaluate] Mean reward over {args.episodes} episodes: {mean_r:.2f}")

    env.close()
    print("[evaluate] Done!")


if __name__ == "__main__":
    main()
