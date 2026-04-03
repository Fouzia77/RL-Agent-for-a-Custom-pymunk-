"""
train.py — PPO Training Script for the Double Inverted Pendulum
================================================================
Usage:
    python train.py [--timesteps N] [--reward_type baseline|shaped]
                    [--save_path PATH] [--log_dir DIR]

Example:
    python train.py --timesteps 200000 --reward_type shaped \
                    --save_path models/ppo_shaped.zip --log_dir logs/shaped
"""

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from environment import DoublePendulumEnv


def parse_args():
    parser = argparse.ArgumentParser(description="Train a PPO agent on DoublePendulumEnv")
    parser.add_argument("--timesteps",   type=int,   default=200_000,
                        help="Total training timesteps (default: 200000)")
    parser.add_argument("--reward_type", type=str,   default="shaped",
                        choices=["baseline", "shaped"],
                        help="Reward function to use (default: shaped)")
    parser.add_argument("--save_path",   type=str,   default="models/ppo_model.zip",
                        help="Path to save the final model (default: models/ppo_model.zip)")
    parser.add_argument("--log_dir",     type=str,   default="logs",
                        help="Directory for Monitor CSV logs (default: logs)")
    parser.add_argument("--n_envs",      type=int,   default=4,
                        help="Number of parallel environments (default: 4)")
    return parser.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------ #
    # Create directories
    # ------------------------------------------------------------------ #
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.save_path) if os.path.dirname(args.save_path) else ".", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print(f"[train] reward_type : {args.reward_type}")
    print(f"[train] timesteps   : {args.timesteps:,}")
    print(f"[train] save_path   : {args.save_path}")
    print(f"[train] log_dir     : {args.log_dir}")

    # ------------------------------------------------------------------ #
    # Build (possibly vectorised) environment with Monitor wrapper
    # ------------------------------------------------------------------ #
    def make_env():
        env = DoublePendulumEnv(reward_type=args.reward_type, render_mode=None)
        env = Monitor(env, filename=os.path.join(args.log_dir, "monitor"))
        return env

    # Use multiple parallel envs for faster data collection
    n_envs = min(args.n_envs, 8)
    vec_env = make_vec_env(
        lambda: DoublePendulumEnv(reward_type=args.reward_type, render_mode=None),
        n_envs=n_envs,
        monitor_dir=args.log_dir,
    )

    # ------------------------------------------------------------------ #
    # PPO Agent
    # ------------------------------------------------------------------ #
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=None,
    )

    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #
    checkpoint_path = os.path.join(
        os.path.dirname(args.save_path) or "models",
        f"checkpoint_{args.reward_type}",
    )
    checkpoint_cb = CheckpointCallback(
        save_freq=max(10_000 // n_envs, 1),
        save_path=checkpoint_path,
        name_prefix="ppo",
        verbose=1,
    )

    # ------------------------------------------------------------------ #
    # Train
    # ------------------------------------------------------------------ #
    model.learn(
        total_timesteps=args.timesteps,
        callback=checkpoint_cb,
        progress_bar=True,
    )

    # ------------------------------------------------------------------ #
    # Save final model
    # ------------------------------------------------------------------ #
    model.save(args.save_path)
    print(f"\n[train] Model saved to: {args.save_path}")
    print("[train] Done!")


if __name__ == "__main__":
    main()
