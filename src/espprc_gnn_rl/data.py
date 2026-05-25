"""Synthetic ESPPRC instance generation and instance container."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch


@dataclass(slots=True)
class ESPPRCInstance:
    """A directed ESPPRC pricing instance.

    Edge feature convention:
        edge_cost[e] is the reduced/objective cost.
        edge_res[e, k] is the consumption of resource k.
    """

    n_nodes: int
    source: int
    sink: int
    edge_index: torch.LongTensor
    edge_cost: torch.Tensor
    edge_res: torch.Tensor
    res_min: torch.Tensor
    res_max: torch.Tensor
    node_features: torch.Tensor | None = None
    edge_features: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_edges(self) -> int:
        return int(self.edge_index.shape[1])

    @property
    def n_resources(self) -> int:
        return int(self.edge_res.shape[1])

    def to(self, device: torch.device | str) -> "ESPPRCInstance":
        kwargs: dict[str, Any] = {
            "edge_index": self.edge_index.to(device),
            "edge_cost": self.edge_cost.to(device),
            "edge_res": self.edge_res.to(device),
            "res_min": self.res_min.to(device),
            "res_max": self.res_max.to(device),
            "node_features": None if self.node_features is None else self.node_features.to(device),
            "edge_features": None if self.edge_features is None else self.edge_features.to(device),
        }
        metadata = {}
        for key, value in self.metadata.items():
            metadata[key] = value.to(device) if torch.is_tensor(value) else value
        return replace(self, metadata=metadata, **kwargs)


def _add_edge(
    edges: dict[tuple[int, int], tuple[float, np.ndarray]],
    i: int,
    j: int,
    cost: float,
    res: np.ndarray,
) -> None:
    if i != j:
        edges[(i, j)] = (float(cost), res.astype(np.float32))


def generate_synthetic_instance(
    n_nodes: int = 50,
    edge_prob: float = 0.12,
    n_resources: int = 2,
    cost_range: tuple[float, float] = (-1.0, 1.0),
    resource_range: tuple[float, float] = (0.05, 1.0),
    allow_negative_costs: bool = True,
    seed: int | None = None,
    source: int = 0,
    sink: int | None = None,
    resource_slack: float = 1.8,
) -> ESPPRCInstance:
    """Generate a random directed graph with at least one feasible source-sink path."""

    rng = np.random.default_rng(seed)
    sink = n_nodes - 1 if sink is None else sink
    if source == sink:
        raise ValueError("source and sink must be distinct")

    low_c, high_c = cost_range
    if not allow_negative_costs:
        low_c = max(0.0, low_c)
    low_r, high_r = resource_range

    edges: dict[tuple[int, int], tuple[float, np.ndarray]] = {}

    # Guaranteed elementary backbone path.
    middle = [v for v in range(n_nodes) if v not in (source, sink)]
    rng.shuffle(middle)
    path_len = int(rng.integers(1, max(2, min(n_nodes - 1, 6))))
    backbone = [source] + middle[: max(0, path_len - 1)] + [sink]
    backbone_res = []
    for i, j in zip(backbone[:-1], backbone[1:]):
        res = rng.uniform(low_r, high_r, size=n_resources).astype(np.float32)
        # Bias guaranteed path toward useful negative reduced cost when allowed.
        if allow_negative_costs:
            cost = rng.uniform(min(low_c, -1.0), min(high_c, 0.2))
        else:
            cost = rng.uniform(low_c, high_c)
        _add_edge(edges, i, j, cost, res)
        backbone_res.append(res)

    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j or (i, j) in edges:
                continue
            if rng.random() <= edge_prob:
                cost = rng.uniform(low_c, high_c)
                res = rng.uniform(low_r, high_r, size=n_resources).astype(np.float32)
                _add_edge(edges, i, j, cost, res)

    if not edges:
        raise RuntimeError("synthetic generation produced no edges")

    edge_pairs = list(edges.keys())
    edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
    edge_cost = torch.tensor([edges[p][0] for p in edge_pairs], dtype=torch.float32)
    edge_res = torch.tensor(np.stack([edges[p][1] for p in edge_pairs]), dtype=torch.float32)

    path_res = np.sum(np.stack(backbone_res), axis=0) if backbone_res else np.zeros(n_resources)
    res_min = torch.zeros(n_resources, dtype=torch.float32)
    res_max = torch.tensor(np.maximum(path_res * resource_slack, high_r), dtype=torch.float32)

    instance = ESPPRCInstance(
        n_nodes=n_nodes,
        source=source,
        sink=sink,
        edge_index=edge_index,
        edge_cost=edge_cost,
        edge_res=edge_res,
        res_min=res_min,
        res_max=res_max,
        metadata={"guaranteed_path": backbone},
    )

    from espprc_gnn_rl.graph_utils import normalize_instance_features

    return normalize_instance_features(instance)


def generate_batch(
    batch_size: int,
    seed: int = 0,
    **kwargs: Any,
) -> list[ESPPRCInstance]:
    """Generate a list of independent synthetic ESPPRC instances."""

    return [
        generate_synthetic_instance(seed=seed + i, **kwargs)
        for i in range(batch_size)
    ]

