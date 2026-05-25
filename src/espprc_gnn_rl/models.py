"""Edge-aware GNN encoder and ESPPRC decoder policy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.distributions import Categorical

from espprc_gnn_rl.config import ModelConfig
from espprc_gnn_rl.data import ESPPRCInstance

if TYPE_CHECKING:
    from espprc_gnn_rl.env import ESPPRCState


@dataclass(slots=True)
class PolicyOutput:
    action: int
    log_prob: torch.Tensor
    entropy: torch.Tensor
    logits: torch.Tensor
    mask: torch.Tensor


class EdgeAwareAttentionLayer(nn.Module):
    """Pure PyTorch edge-aware attention layer over outgoing neighbors."""

    def __init__(self, hidden_dim: int, n_heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        if hidden_dim % n_heads != 0:
            raise ValueError("hidden_dim must be divisible by n_heads")
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.w_q = nn.Linear(hidden_dim, hidden_dim)
        self.w_k = nn.Linear(2 * hidden_dim, hidden_dim)
        self.w_v = nn.Linear(2 * hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.edge_update = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        edge_index: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        q = self.w_q(h).view(-1, self.n_heads, self.head_dim)
        edge_input = torch.cat([h[dst], e], dim=-1)
        k = self.w_k(edge_input).view(-1, self.n_heads, self.head_dim)
        v = self.w_v(edge_input).view(-1, self.n_heads, self.head_dim)

        messages = torch.zeros_like(q)
        for node in range(h.shape[0]):
            idx = torch.nonzero(src == node, as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            scores = (q[node].unsqueeze(0) * k[idx]).sum(dim=-1) / math.sqrt(self.head_dim)
            alpha = torch.softmax(scores, dim=0)
            msg = (alpha.unsqueeze(-1) * v[idx]).sum(dim=0)
            messages[node] = msg

        msg_flat = messages.reshape(h.shape[0], self.hidden_dim)
        h = self.norm1(h + self.dropout(self.out(msg_flat)))
        h = self.norm2(h + self.dropout(self.ff(h)))
        e = self.edge_update(torch.cat([h[src], h[dst], e], dim=-1))
        return h, e


class EdgeAwareGNNEncoder(nn.Module):
    """Encoder returning node, edge, and graph embeddings."""

    def __init__(self, node_dim: int, edge_dim: int, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.node_proj = nn.Linear(node_dim, config.hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, config.hidden_dim)
        self.layers = nn.ModuleList(
            [
                EdgeAwareAttentionLayer(
                    hidden_dim=config.hidden_dim,
                    n_heads=config.n_heads,
                    ff_dim=config.ff_dim,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.LongTensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.node_proj(node_features)
        e = self.edge_proj(edge_features)
        for layer in self.layers:
            h, e = layer(h, e, edge_index)
        graph = torch.cat([h.mean(dim=0), e.mean(dim=0)], dim=0)
        return h, e, graph


class ESPPRCPolicy(nn.Module):
    """Encoder-decoder policy that scores valid outgoing next-node actions."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        n_resources: int,
        config: ModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.n_resources = n_resources
        h = self.config.hidden_dim
        self.encoder = EdgeAwareGNNEncoder(node_dim, edge_dim, self.config)
        graph_dim = 2 * h
        context_dim = graph_dim + 3 * h + 2 * n_resources + 3
        candidate_dim = h + h + 1 + n_resources
        self.score_mlp = nn.Sequential(
            nn.Linear(context_dim + candidate_dim, self.config.ff_dim),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.ff_dim, self.config.ff_dim // 2),
            nn.ReLU(),
            nn.Linear(self.config.ff_dim // 2, 1),
        )

    @classmethod
    def from_instance(
        cls,
        instance: ESPPRCInstance,
        config: ModelConfig | None = None,
    ) -> "ESPPRCPolicy":
        if instance.node_features is None or instance.edge_features is None:
            raise ValueError("instance must have normalized features")
        return cls(
            node_dim=instance.node_features.shape[1],
            edge_dim=instance.edge_features.shape[1],
            n_resources=instance.n_resources,
            config=config,
        )

    def encode(self, instance: ESPPRCInstance) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if instance.node_features is None or instance.edge_features is None:
            raise ValueError("instance is missing node_features or edge_features")
        return self.encoder(instance.node_features, instance.edge_index, instance.edge_features)

    def action_distribution(
        self,
        instance: ESPPRCInstance,
        state: "ESPPRCState",
        valid_mask: torch.Tensor,
        deterministic: bool = False,
        temperature: float = 1.0,
        encoded: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> PolicyOutput:
        node_h, edge_h, graph_h = encoded if encoded is not None else self.encode(instance)
        device = instance.edge_cost.device
        h_cur = node_h[state.current_node]
        h_src = node_h[instance.source]
        h_sink = node_h[instance.sink]
        res_ratio = state.cumulative_resources / torch.clamp(instance.res_max, min=1e-6)
        rem_ratio = (instance.res_max - state.cumulative_resources) / torch.clamp(instance.res_max, min=1e-6)
        scalar_state = torch.tensor(
            [
                float(state.cumulative_cost.detach().cpu()),
                len(state.path_edges) / max(1, instance.n_nodes),
                float(state.visited.float().mean().detach().cpu()),
            ],
            dtype=torch.float32,
            device=device,
        )
        context = torch.cat([graph_h, h_cur, h_src, h_sink, res_ratio, rem_ratio, scalar_state], dim=0)

        logits = torch.full((instance.n_nodes,), -torch.inf, dtype=torch.float32, device=device)
        valid_nodes = torch.nonzero(valid_mask, as_tuple=False).flatten()
        if valid_nodes.numel() == 0:
            zero = torch.tensor(0.0, dtype=torch.float32, device=device)
            return PolicyOutput(state.current_node, zero, zero, logits, valid_mask)

        edge_lookup = instance.metadata["edge_lookup"]
        scores = []
        for node in valid_nodes.tolist():
            edge_id = edge_lookup[(state.current_node, node)]
            candidate = torch.cat(
                [
                    node_h[node],
                    edge_h[edge_id],
                    instance.edge_cost[edge_id].view(1),
                    instance.edge_res[edge_id],
                ],
                dim=0,
            )
            scores.append(self.score_mlp(torch.cat([context, candidate], dim=0)).squeeze(-1))
        logits[valid_nodes] = torch.stack(scores) / max(temperature, 1e-6)
        dist = Categorical(logits=logits)
        if deterministic:
            action = int(torch.argmax(logits).item())
        else:
            action = int(dist.sample().item())
        return PolicyOutput(
            action=action,
            log_prob=dist.log_prob(torch.tensor(action, device=device)),
            entropy=dist.entropy(),
            logits=logits,
            mask=valid_mask,
        )
