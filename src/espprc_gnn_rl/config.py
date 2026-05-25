"""Configuration dataclasses for the ESPPRC GNN/RL prototype."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(slots=True)
class DataConfig:
    n_nodes: int = 50
    edge_prob: float = 0.12
    n_resources: int = 2
    cost_range: Tuple[float, float] = (-1.0, 1.0)
    resource_range: Tuple[float, float] = (0.05, 1.0)
    allow_negative_costs: bool = True
    resource_slack: float = 1.8
    seed: int = 0


@dataclass(slots=True)
class ModelConfig:
    hidden_dim: int = 128
    n_layers: int = 3
    n_heads: int = 8
    ff_dim: int = 512
    dropout: float = 0.1
    prefer_pyg: bool = True


@dataclass(slots=True)
class RewardConfig:
    feasible_bonus: float = 5.0
    negative_rc_bonus: float = 5.0
    infeasible_penalty: float = 5.0
    resource_violation_penalty: float = 10.0
    lower_bound_violation_penalty: float = 5.0
    dead_end_penalty: float = 3.0
    length_penalty: float = 0.01
    cost_scale: float = 1.0


@dataclass(slots=True)
class DecodeConfig:
    max_steps: int | None = None
    use_resource_to_sink_pruning: bool = True
    incumbent_cost: float | None = None
    use_incumbent_pruning: bool = False
    temperature: float = 1.0
    deterministic: bool = False


@dataclass(slots=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 64
    lr: float = 1e-4
    grad_clip: float = 1.0
    entropy_coef: float = 0.01
    n_train_samples_per_instance: int = 1
    n_eval_samples: int = 128
    baseline: str = "moving_average"
    moving_average_beta: float = 0.9
    validation_size: int = 64
    validation_interval: int = 1
    checkpoint_dir: str = "checkpoints"
    seed: int = 0
    device: str = "cpu"
    log_every: int = 1
