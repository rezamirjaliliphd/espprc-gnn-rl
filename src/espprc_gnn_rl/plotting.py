"""Plot training metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_training_metrics(metrics_csv: str | Path, out_png: str | Path | None = None) -> Path:
    """Plot reward and feasibility curves from `train_metrics.csv`."""

    metrics_csv = Path(metrics_csv)
    if out_png is None:
        out_png = metrics_csv.with_name("training_curves.png")
    out_png = Path(out_png)
    df = pd.read_csv(metrics_csv)
    if df.empty:
        raise ValueError(f"No rows found in {metrics_csv}")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax = axes[0]
    ax.plot(df["epoch"], df["avg_reward"], label="train avg reward", linewidth=2)
    if "val_avg_reward" in df and df["val_avg_reward"].notna().any():
        ax.plot(df["epoch"], df["val_avg_reward"], label="validation avg reward", linewidth=2)
    ax.set_ylabel("Reward")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(df["epoch"], df["feasible_rate"], label="train feasible rate", linewidth=2)
    ax.plot(df["epoch"], df["negative_rate"], label="train negative RC rate", linewidth=2)
    if "val_sample_feasible_rate" in df and df["val_sample_feasible_rate"].notna().any():
        ax.plot(df["epoch"], df["val_sample_feasible_rate"], label="validation feasible rate", linewidth=2)
    if "val_sample_negative_rate" in df and df["val_sample_negative_rate"].notna().any():
        ax.plot(df["epoch"], df["val_sample_negative_rate"], label="validation negative RC rate", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot ESPPRC GNN/RL training metrics.")
    parser.add_argument("--metrics-csv", required=True)
    parser.add_argument("--out-png", default=None)
    args = parser.parse_args(argv)
    out = plot_training_metrics(args.metrics_csv, args.out_png)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

