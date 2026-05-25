from __future__ import annotations

from pathlib import Path

from espprc_gnn_rl.config import DataConfig, ModelConfig, TrainConfig
from espprc_gnn_rl.train import train_synthetic


def test_training_smoke() -> None:
    out_dir = Path("checkpoints/test_smoke")
    policy = train_synthetic(
        data_config=DataConfig(n_nodes=8, edge_prob=0.35, n_resources=1, seed=11),
        model_config=ModelConfig(hidden_dim=32, n_layers=1, n_heads=4, ff_dim=64, dropout=0.0),
        train_config=TrainConfig(
            epochs=2,
            batch_size=2,
            validation_size=2,
            n_eval_samples=2,
            checkpoint_dir=str(out_dir),
            log_every=1,
            seed=11,
        ),
    )
    assert policy is not None
    assert (out_dir / "last.pt").exists()
