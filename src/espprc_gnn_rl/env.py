"""Sequential ESPPRC construction environment."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from espprc_gnn_rl.config import DecodeConfig, RewardConfig
from espprc_gnn_rl.data import ESPPRCInstance
from espprc_gnn_rl.graph_utils import build_adjacency, edge_lookup


@dataclass(slots=True)
class ESPPRCState:
    current_node: int
    visited: torch.Tensor
    cumulative_cost: torch.Tensor
    cumulative_resources: torch.Tensor
    path_nodes: list[int]
    path_edges: list[int]
    done: bool = False
    infeasible: bool = False
    reached_sink: bool = False


class ESPPRCEnv:
    """Single-instance environment for source-to-sink elementary path decoding."""

    def __init__(
        self,
        reward_config: RewardConfig | None = None,
        decode_config: DecodeConfig | None = None,
    ) -> None:
        self.reward_config = reward_config or RewardConfig()
        self.decode_config = decode_config or DecodeConfig()
        self.instance: ESPPRCInstance | None = None
        self.adjacency: list[list[tuple[int, int]]] = []
        self.edge_lookup: dict[tuple[int, int], int] = {}
        self.state: ESPPRCState | None = None

    def reset(self, instance: ESPPRCInstance) -> ESPPRCState:
        self.instance = instance
        self.adjacency = instance.metadata.get("adjacency") or build_adjacency(instance)
        self.edge_lookup = instance.metadata.get("edge_lookup") or edge_lookup(instance)
        device = instance.edge_cost.device
        visited = torch.zeros(instance.n_nodes, dtype=torch.bool, device=device)
        visited[instance.source] = True
        self.state = ESPPRCState(
            current_node=instance.source,
            visited=visited,
            cumulative_cost=torch.tensor(0.0, dtype=torch.float32, device=device),
            cumulative_resources=torch.zeros(instance.n_resources, dtype=torch.float32, device=device),
            path_nodes=[instance.source],
            path_edges=[],
        )
        return self.state

    @property
    def max_steps(self) -> int:
        assert self.instance is not None
        return self.decode_config.max_steps or (self.instance.n_nodes + 5)

    def get_valid_action_mask(self) -> torch.Tensor:
        """Return boolean mask over next-node actions."""

        assert self.instance is not None and self.state is not None
        inst = self.instance
        st = self.state
        mask = torch.zeros(inst.n_nodes, dtype=torch.bool, device=inst.edge_cost.device)
        if st.done:
            return mask

        min_to_sink = inst.metadata.get("min_resource_to_sink")
        if torch.is_tensor(min_to_sink):
            min_to_sink = min_to_sink.to(inst.edge_cost.device)

        for nxt, edge_id in self.adjacency[st.current_node]:
            if nxt != inst.sink and bool(st.visited[nxt]):
                continue
            next_res = st.cumulative_resources + inst.edge_res[edge_id]
            if bool((next_res > inst.res_max + 1e-7).any()):
                continue
            if (
                self.decode_config.use_resource_to_sink_pruning
                and torch.is_tensor(min_to_sink)
                and nxt != inst.sink
            ):
                if bool((next_res + min_to_sink[nxt] > inst.res_max + 1e-7).any()):
                    continue
            if (
                self.decode_config.use_incumbent_pruning
                and self.decode_config.incumbent_cost is not None
                and float(st.cumulative_cost + inst.edge_cost[edge_id]) >= self.decode_config.incumbent_cost
            ):
                continue
            mask[nxt] = True
        return mask

    def edge_id_for(self, next_node: int) -> int:
        assert self.state is not None
        try:
            return self.edge_lookup[(self.state.current_node, next_node)]
        except KeyError as exc:
            raise ValueError(f"No edge ({self.state.current_node}, {next_node})") from exc

    def step(self, next_node: int) -> ESPPRCState:
        assert self.instance is not None and self.state is not None
        inst = self.instance
        st = self.state
        if st.done:
            return st
        mask = self.get_valid_action_mask()
        if not bool(mask[next_node]):
            st.done = True
            st.infeasible = True
            return st

        edge_id = self.edge_id_for(next_node)
        st.path_edges.append(edge_id)
        st.path_nodes.append(next_node)
        st.cumulative_cost = st.cumulative_cost + inst.edge_cost[edge_id]
        st.cumulative_resources = st.cumulative_resources + inst.edge_res[edge_id]
        st.current_node = next_node
        if next_node != inst.sink:
            st.visited[next_node] = True
        else:
            st.done = True
            st.reached_sink = True

        if len(st.path_edges) >= self.max_steps:
            st.done = True
            st.infeasible = not st.reached_sink
        return st

    def finalize_if_dead_end(self) -> None:
        assert self.state is not None
        if self.state.done:
            return
        if not bool(self.get_valid_action_mask().any()):
            self.state.done = True
            self.state.infeasible = True

    def is_feasible(self) -> bool:
        assert self.instance is not None and self.state is not None
        st = self.state
        inst = self.instance
        lower_ok = bool((st.cumulative_resources + 1e-7 >= inst.res_min).all())
        upper_ok = bool((st.cumulative_resources <= inst.res_max + 1e-7).all())
        return st.reached_sink and lower_ok and upper_ok and not st.infeasible

    def compute_final_reward(self) -> torch.Tensor:
        assert self.instance is not None and self.state is not None
        cfg = self.reward_config
        st = self.state
        inst = self.instance
        path_len = len(st.path_edges)
        upper_violation = torch.clamp(st.cumulative_resources - inst.res_max, min=0.0).sum()
        lower_violation = torch.clamp(inst.res_min - st.cumulative_resources, min=0.0).sum()

        if self.is_feasible():
            reward = -st.cumulative_cost / max(cfg.cost_scale, 1e-6)
            reward = reward + cfg.feasible_bonus
            if float(st.cumulative_cost) < -1e-6:
                reward = reward + cfg.negative_rc_bonus
            reward = reward - cfg.length_penalty * path_len
            return reward

        reward = torch.tensor(-cfg.infeasible_penalty, dtype=torch.float32, device=inst.edge_cost.device)
        if not st.reached_sink:
            reward = reward - cfg.dead_end_penalty
        reward = reward - cfg.resource_violation_penalty * upper_violation
        reward = reward - cfg.lower_bound_violation_penalty * lower_violation
        reward = reward - cfg.length_penalty * path_len
        return reward

