"""Adapters for exact ESPPRC pricing backends."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import torch

from espprc_gnn_rl.data import ESPPRCInstance
from espprc_gnn_rl.graph_utils import edge_lookup


@dataclass(slots=True)
class ExactESPPRCResult:
    path_nodes: list[int]
    path_edges: list[int]
    reduced_cost: float
    resources: list[float]
    feasible: bool
    negative_reduced_cost: bool
    raw: dict


def instance_to_networkx(instance: ESPPRCInstance) -> nx.DiGraph:
    """Convert an `ESPPRCInstance` to the NetworkX format used by `espprc`."""

    graph = nx.DiGraph()
    for node in range(instance.n_nodes):
        graph.add_node(node)
    src = instance.edge_index[0].detach().cpu().tolist()
    dst = instance.edge_index[1].detach().cpu().tolist()
    costs = instance.edge_cost.detach().cpu().tolist()
    res = instance.edge_res.detach().cpu().tolist()
    for i, j, cost, resource in zip(src, dst, costs, res):
        graph.add_edge(i, j, weight=float(cost), res_cost=[float(v) for v in resource])
    return graph


def solve_exact_espprc_instance(
    instance: ESPPRCInstance,
    time_limit: float | None = None,
    threshold: float | None = None,
    direction: str = "both",
    bounds_pruning: bool = True,
    use_bitwise: bool = True,
) -> ExactESPPRCResult:
    """Solve an ESPPRC instance with `espprc.solve_espprc_enhanced`.

    This is intended as an exact pricing fallback after the learned heuristic.
    """

    try:
        from espprc import solve_espprc_enhanced as bidirectional
    except ImportError as exc:
        raise ImportError("Install/build the `espprc` package to use exact pricing.") from exc

    graph = instance_to_networkx(instance)
    raw = bidirectional(
        graph,
        instance.res_min.detach().cpu().tolist(),
        instance.res_max.detach().cpu().tolist(),
        [0.0] * instance.n_resources,
        source=instance.source,
        sink=instance.sink,
        elementary=True,
        bounds_pruning=bounds_pruning,
        direction=direction,
        time_limit=time_limit,
        threshold=threshold,
        use_bitwise=use_bitwise and instance.n_nodes <= 64,
    )
    path = list(raw.get("path") or [])
    id_to_node = raw.get("id_to_node")
    if id_to_node:
        path = [id_to_node[node] for node in path]

    lookup = instance.metadata.get("edge_lookup") or edge_lookup(instance)
    path_edges = []
    for i, j in zip(path[:-1], path[1:]):
        if (i, j) in lookup:
            path_edges.append(lookup[(i, j)])

    resources = [float(v) for v in raw.get("resources", [])]
    cost = float(raw.get("cost", 0.0))
    if path_edges:
        total_res = instance.edge_res[torch.tensor(path_edges, dtype=torch.long)].sum(dim=0).detach().cpu()
        total_cost = float(instance.edge_cost[torch.tensor(path_edges, dtype=torch.long)].sum().detach().cpu())
        feasible = (
            bool(path)
            and path[0] == instance.source
            and path[-1] == instance.sink
            and bool((total_res <= instance.res_max.cpu() + 1e-7).all())
            and bool((total_res + 1e-7 >= instance.res_min.cpu()).all())
        )
        resources = total_res.tolist()
        cost = total_cost
    else:
        feasible = False

    return ExactESPPRCResult(
        path_nodes=path,
        path_edges=path_edges,
        reduced_cost=cost,
        resources=resources,
        feasible=feasible,
        negative_reduced_cost=feasible and cost < -1e-6,
        raw=raw,
    )

