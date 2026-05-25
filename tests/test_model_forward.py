from __future__ import annotations

import torch

from espprc_gnn_rl.config import ModelConfig
from espprc_gnn_rl.data import generate_synthetic_instance
from espprc_gnn_rl.env import ESPPRCEnv
from espprc_gnn_rl.models import ESPPRCPolicy


def test_model_forward() -> None:
    inst = generate_synthetic_instance(n_nodes=8, edge_prob=0.35, n_resources=2, seed=7)
    policy = ESPPRCPolicy.from_instance(
        inst,
        ModelConfig(hidden_dim=32, n_layers=1, n_heads=4, ff_dim=64, dropout=0.0),
    )
    env = ESPPRCEnv()
    state = env.reset(inst)
    mask = env.get_valid_action_mask()
    out = policy.action_distribution(inst, state, mask)
    valid_logits = out.logits[mask]
    assert valid_logits.numel() > 0
    assert torch.isfinite(valid_logits).all()
    assert bool(mask[out.action])

