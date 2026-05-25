from __future__ import annotations

import csv
from pathlib import Path

from espprc_gnn_rl.cvrp_column_generation import generate_synthetic_cvrp, run_cvrp_column_generation
from espprc_gnn_rl.plotting import plot_training_metrics


def test_plot_training_metrics() -> None:
    out_dir = Path("checkpoints/test_plot")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "train_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "avg_reward", "feasible_rate", "negative_rate"])
        writer.writeheader()
        writer.writerow({"epoch": 1, "avg_reward": 1.0, "feasible_rate": 0.2, "negative_rate": 0.1})
        writer.writerow({"epoch": 2, "avg_reward": 2.0, "feasible_rate": 0.4, "negative_rate": 0.3})
    png = plot_training_metrics(csv_path, out_dir / "training_curves.png")
    assert png.exists()


def test_cvrp_column_generation_exact_smoke() -> None:
    vrp = generate_synthetic_cvrp(n_customers=5, capacity=15, seed=3)
    result = run_cvrp_column_generation(vrp, max_iterations=3, exact_fallback=True, exact_time_limit=2.0)
    assert result.master.success
    assert len(result.routes) >= vrp.n_customers
    assert result.iterations >= 1

