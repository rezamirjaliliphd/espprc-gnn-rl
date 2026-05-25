"""Graph utilities, shortest-path estimates, and feature construction."""

from __future__ import annotations

import heapq
from dataclasses import replace

import torch

from espprc_gnn_rl.data import ESPPRCInstance


def build_adjacency(instance: ESPPRCInstance) -> list[list[tuple[int, int]]]:
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(instance.n_nodes)]
    src = instance.edge_index[0].detach().cpu().tolist()
    dst = instance.edge_index[1].detach().cpu().tolist()
    for edge_id, (i, j) in enumerate(zip(src, dst)):
        adjacency[i].append((j, edge_id))
    return adjacency


def build_reverse_adjacency(instance: ESPPRCInstance) -> list[list[tuple[int, int]]]:
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(instance.n_nodes)]
    src = instance.edge_index[0].detach().cpu().tolist()
    dst = instance.edge_index[1].detach().cpu().tolist()
    for edge_id, (i, j) in enumerate(zip(src, dst)):
        adjacency[j].append((i, edge_id))
    return adjacency


def edge_lookup(instance: ESPPRCInstance) -> dict[tuple[int, int], int]:
    src = instance.edge_index[0].detach().cpu().tolist()
    dst = instance.edge_index[1].detach().cpu().tolist()
    return {(i, j): edge_id for edge_id, (i, j) in enumerate(zip(src, dst))}


def shortest_dist_to_sink(instance: ESPPRCInstance, weights: torch.Tensor) -> torch.Tensor:
    """Shortest nonnegative distance from each node to sink using reverse Dijkstra."""

    if bool((weights < 0).any()):
        raise ValueError("Dijkstra estimates require nonnegative weights")
    rev = build_reverse_adjacency(instance)
    dist = [float("inf")] * instance.n_nodes
    dist[instance.sink] = 0.0
    heap: list[tuple[float, int]] = [(0.0, instance.sink)]
    w = weights.detach().cpu().tolist()
    while heap:
        d_i, i = heapq.heappop(heap)
        if d_i != dist[i]:
            continue
        for pred, edge_id in rev[i]:
            nd = d_i + float(w[edge_id])
            if nd < dist[pred]:
                dist[pred] = nd
                heapq.heappush(heap, (nd, pred))
    return torch.tensor(dist, dtype=torch.float32)


def shortest_dist_from_source(instance: ESPPRCInstance, weights: torch.Tensor) -> torch.Tensor:
    """Shortest nonnegative distance from source to each node using Dijkstra."""

    if bool((weights < 0).any()):
        raise ValueError("Dijkstra estimates require nonnegative weights")
    adj = build_adjacency(instance)
    dist = [float("inf")] * instance.n_nodes
    dist[instance.source] = 0.0
    heap: list[tuple[float, int]] = [(0.0, instance.source)]
    w = weights.detach().cpu().tolist()
    while heap:
        d_i, i = heapq.heappop(heap)
        if d_i != dist[i]:
            continue
        for nxt, edge_id in adj[i]:
            nd = d_i + float(w[edge_id])
            if nd < dist[nxt]:
                dist[nxt] = nd
                heapq.heappush(heap, (nd, nxt))
    return torch.tensor(dist, dtype=torch.float32)


def resource_shortest_estimates(instance: ESPPRCInstance) -> tuple[torch.Tensor, torch.Tensor]:
    """Return min resource-to-sink and source-to-node estimates with shape [n, K]."""

    to_sink = []
    from_source = []
    for k in range(instance.n_resources):
        weights = instance.edge_res[:, k].detach().cpu()
        to_sink.append(shortest_dist_to_sink(instance, weights))
        from_source.append(shortest_dist_from_source(instance, weights))
    return torch.stack(to_sink, dim=1), torch.stack(from_source, dim=1)


def normalize_instance_features(instance: ESPPRCInstance) -> ESPPRCInstance:
    """Build node and edge features used by the policy network.

    Node features: normalized node id, source/sink flags, out/in degree,
    min resource to sink, and min resource from source.
    Edge features: raw cost/resources plus normalized cost/resources.
    """

    device = instance.edge_cost.device
    adjacency = build_adjacency(instance)
    out_deg = torch.tensor([len(a) for a in adjacency], dtype=torch.float32, device=device)
    in_deg = torch.zeros(instance.n_nodes, dtype=torch.float32, device=device)
    for dst in instance.edge_index[1]:
        in_deg[int(dst)] += 1.0

    min_to_sink, min_from_source = resource_shortest_estimates(instance)
    min_to_sink = torch.nan_to_num(min_to_sink.to(device), posinf=0.0)
    min_from_source = torch.nan_to_num(min_from_source.to(device), posinf=0.0)
    denom = torch.clamp(instance.res_max.to(device), min=1e-6)

    node_id = torch.linspace(0.0, 1.0, steps=instance.n_nodes, device=device).unsqueeze(1)
    is_source = torch.zeros(instance.n_nodes, 1, device=device)
    is_sink = torch.zeros(instance.n_nodes, 1, device=device)
    is_source[instance.source, 0] = 1.0
    is_sink[instance.sink, 0] = 1.0
    deg_norm = torch.stack(
        [
            out_deg / max(1, instance.n_nodes - 1),
            in_deg / max(1, instance.n_nodes - 1),
        ],
        dim=1,
    )
    node_features = torch.cat(
        [node_id, is_source, is_sink, deg_norm, min_to_sink / denom, min_from_source / denom],
        dim=1,
    ).float()

    cost = instance.edge_cost.float()
    cost_std = torch.clamp(cost.std(unbiased=False), min=1e-6)
    norm_cost = ((cost - cost.mean()) / cost_std).unsqueeze(1)
    norm_res = instance.edge_res.float() / denom
    edge_features = torch.cat(
        [cost.unsqueeze(1), instance.edge_res.float(), norm_cost, norm_res],
        dim=1,
    ).float()

    metadata = dict(instance.metadata)
    metadata["adjacency"] = adjacency
    metadata["edge_lookup"] = edge_lookup(instance)
    metadata["min_resource_to_sink"] = min_to_sink.float()
    metadata["min_resource_from_source"] = min_from_source.float()
    return replace(instance, node_features=node_features, edge_features=edge_features, metadata=metadata)

