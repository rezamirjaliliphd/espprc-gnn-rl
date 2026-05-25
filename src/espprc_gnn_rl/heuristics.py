"""Simple non-exact heuristic baselines for sanity checks."""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass

import torch

from espprc_gnn_rl.config import DecodeConfig, RewardConfig
from espprc_gnn_rl.data import ESPPRCInstance
from espprc_gnn_rl.env import ESPPRCEnv
from espprc_gnn_rl.graph_utils import build_adjacency


@dataclass(slots=True)
class HeuristicResult:
    name: str
    path_nodes: list[int]
    path_edges: list[int]
    total_cost: float
    total_resources: torch.Tensor
    feasible: bool
    reached_sink: bool

    @property
    def negative_reduced_cost(self) -> bool:
        return self.feasible and self.total_cost < -1e-6


def _from_env(name: str, env: ESPPRCEnv) -> HeuristicResult:
    assert env.state is not None
    return HeuristicResult(
        name=name,
        path_nodes=list(env.state.path_nodes),
        path_edges=list(env.state.path_edges),
        total_cost=float(env.state.cumulative_cost.detach().cpu()),
        total_resources=env.state.cumulative_resources.detach().cpu(),
        feasible=env.is_feasible(),
        reached_sink=env.state.reached_sink,
    )


def greedy_lowest_cost_successor(instance: ESPPRCInstance) -> HeuristicResult:
    env = ESPPRCEnv(RewardConfig(), DecodeConfig())
    state = env.reset(instance)
    while not state.done:
        mask = env.get_valid_action_mask()
        if not bool(mask.any()):
            env.finalize_if_dead_end()
            break
        candidates = torch.nonzero(mask, as_tuple=False).flatten().tolist()
        action = min(candidates, key=lambda j: float(instance.edge_cost[env.edge_id_for(j)]))
        state = env.step(action)
    return _from_env("greedy_lowest_cost_successor", env)


def random_valid_walk(instance: ESPPRCInstance, n_trials: int = 64, seed: int = 0) -> HeuristicResult:
    rng = random.Random(seed)
    best: HeuristicResult | None = None
    for _ in range(n_trials):
        env = ESPPRCEnv(RewardConfig(), DecodeConfig())
        state = env.reset(instance)
        while not state.done:
            mask = env.get_valid_action_mask()
            if not bool(mask.any()):
                env.finalize_if_dead_end()
                break
            state = env.step(rng.choice(torch.nonzero(mask, as_tuple=False).flatten().tolist()))
        result = _from_env("random_valid_walk", env)
        if best is None:
            best = result
        elif (result.feasible, -result.total_cost) > (best.feasible, -best.total_cost):
            best = result
    assert best is not None
    return best


def shortest_path_ignore_resources(instance: ESPPRCInstance) -> HeuristicResult:
    """Bellman-Ford style shortest path on reduced costs, then feasibility check."""

    adj = build_adjacency(instance)
    dist = [float("inf")] * instance.n_nodes
    pred: list[tuple[int, int] | None] = [None] * instance.n_nodes
    dist[instance.source] = 0.0
    for _ in range(instance.n_nodes - 1):
        changed = False
        for i in range(instance.n_nodes):
            if dist[i] == float("inf"):
                continue
            for j, edge_id in adj[i]:
                nd = dist[i] + float(instance.edge_cost[edge_id])
                if nd < dist[j]:
                    dist[j] = nd
                    pred[j] = (i, edge_id)
                    changed = True
        if not changed:
            break
    if pred[instance.sink] is None:
        env = ESPPRCEnv()
        env.reset(instance)
        env.finalize_if_dead_end()
        return _from_env("shortest_path_ignore_resources", env)

    edges = []
    nodes = [instance.sink]
    cur = instance.sink
    seen = {cur}
    while cur != instance.source and pred[cur] is not None:
        prev, edge_id = pred[cur]
        if prev in seen and prev != instance.source:
            break
        edges.append(edge_id)
        nodes.append(prev)
        seen.add(prev)
        cur = prev
    nodes.reverse()
    edges.reverse()

    total_cost = float(instance.edge_cost[edges].sum().detach().cpu()) if edges else 0.0
    total_res = instance.edge_res[edges].sum(dim=0).detach().cpu() if edges else torch.zeros(instance.n_resources)
    elementary = len(nodes) == len(set(nodes))
    reached = bool(nodes and nodes[0] == instance.source and nodes[-1] == instance.sink)
    feasible = reached and elementary and bool((total_res <= instance.res_max.cpu() + 1e-7).all()) and bool(
        (total_res + 1e-7 >= instance.res_min.cpu()).all()
    )
    return HeuristicResult(
        name="shortest_path_ignore_resources",
        path_nodes=nodes,
        path_edges=edges,
        total_cost=total_cost,
        total_resources=total_res,
        feasible=feasible,
        reached_sink=reached,
    )

