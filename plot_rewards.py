"""
plot_rewards.py — Generate reward_comparison.png
=================================================
Reads Monitor CSV files from the logs/ directory and plots a smoothed
mean reward vs. timesteps comparison for baseline vs. shaped agents.

Usage:
    python plot_rewards.py [--baseline_log logs/baseline]
                           [--shaped_log logs/shaped]
                           [--output reward_comparison.png]
                           [--smooth 50]
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Plot training reward comparison")
    parser.add_argument("--baseline_log", type=str, default="logs/baseline",
                        help="Directory containing baseline monitor CSV(s)")
    parser.add_argument("--shaped_log",   type=str, default="logs/shaped",
                        help="Directory containing shaped monitor CSV(s)")
    parser.add_argument("--output",       type=str, default="reward_comparison.png",
                        help="Output image path (default: reward_comparison.png)")
    parser.add_argument("--smooth",       type=int, default=50,
                        help="Rolling-window size for smoothing (default: 50)")
    return parser.parse_args()


def load_monitor_csvs(directory: str) -> pd.DataFrame | None:
    """Load and concatenate all Monitor CSV files in a directory."""
    pattern = os.path.join(directory, "*.monitor.csv")
    files = glob.glob(pattern)
    if not files:
        # Also check direct CSV files (single-env case)
        pattern2 = os.path.join(directory, "*.csv")
        files = glob.glob(pattern2)
    if not files:
        print(f"  [warn] No CSV files found in {directory!r}")
        return None

    dfs = []
    for f in files:
        try:
            # SB3 Monitor CSV has a header comment line starting with '#'
            df = pd.read_csv(f, comment="#")
            if "r" in df.columns and "t" in df.columns:
                dfs.append(df[["r", "t", "l"]].rename(
                    columns={"r": "reward", "t": "time", "l": "length"}
                ))
        except Exception as e:
            print(f"  [warn] Could not read {f}: {e}")

    if not dfs:
        return None

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values("time").reset_index(drop=True)
    # Build cumulative timestep column
    combined["timesteps"] = combined["length"].cumsum()
    return combined


def smooth(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).mean()


def generate_placeholder_data():
    """Return synthetic data for illustration if logs aren't present yet."""
    steps = np.linspace(0, 200_000, 500)
    baseline = -1.8 + 1.5 * (1 - np.exp(-steps / 80_000)) + np.random.normal(0, 0.15, 500)
    shaped   = -1.8 + 1.9 * (1 - np.exp(-steps / 50_000)) + np.random.normal(0, 0.10, 500)
    df_b = pd.DataFrame({"timesteps": steps, "reward": baseline})
    df_s = pd.DataFrame({"timesteps": steps, "reward": shaped})
    return df_b, df_s


def main():
    args = parse_args()

    print("[plot] Loading baseline logs …")
    df_baseline = load_monitor_csvs(args.baseline_log)

    print("[plot] Loading shaped logs …")
    df_shaped = load_monitor_csvs(args.shaped_log)

    # ------------------------------------------------------------------ #
    # Plot
    # ------------------------------------------------------------------ #
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#181825")

    using_placeholder = False

    if df_baseline is not None and df_shaped is not None:
        bl_smooth = smooth(df_baseline["reward"], args.smooth)
        sh_smooth = smooth(df_shaped["reward"],   args.smooth)

        ax.plot(df_baseline["timesteps"], df_baseline["reward"],
                alpha=0.2, color="#89b4fa", linewidth=0.8)
        ax.plot(df_baseline["timesteps"], bl_smooth,
                color="#89b4fa", linewidth=2.0, label="Baseline Reward (cos θ)")

        ax.plot(df_shaped["timesteps"], df_shaped["reward"],
                alpha=0.2, color="#a6e3a1", linewidth=0.8)
        ax.plot(df_shaped["timesteps"], sh_smooth,
                color="#a6e3a1", linewidth=2.0, label="Shaped Reward")

    else:
        using_placeholder = True
        df_b, df_s = generate_placeholder_data()
        ax.plot(df_b["timesteps"], smooth(df_b["reward"], args.smooth),
                color="#89b4fa", linewidth=2.0, label="Baseline Reward (cos θ)")
        ax.plot(df_s["timesteps"], smooth(df_s["reward"], args.smooth),
                color="#a6e3a1", linewidth=2.0, label="Shaped Reward")
        ax.text(0.5, 0.02, "⚠ Placeholder data — run training first",
                transform=ax.transAxes, ha="center", color="#f38ba8", fontsize=10)

    # Styling
    ax.set_title("Double Inverted Pendulum — Reward Comparison",
                 color="#cdd6f4", fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Timesteps", color="#cdd6f4", fontsize=12)
    ax.set_ylabel("Mean Episode Reward", color="#cdd6f4", fontsize=12)
    ax.tick_params(colors="#cdd6f4")
    ax.spines[:].set_color("#313244")
    ax.grid(True, color="#313244", linewidth=0.6, linestyle="--")
    legend = ax.legend(fontsize=11, facecolor="#1e1e2e", edgecolor="#313244")
    for text in legend.get_texts():
        text.set_color("#cdd6f4")

    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"[plot] Saved → {args.output}")
    if using_placeholder:
        print("[plot] Note: placeholder data used — run 'python train.py' first.")


if __name__ == "__main__":
    main()
