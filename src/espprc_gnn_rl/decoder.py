"""Rollout and inference utilities for the ESPPRC policy."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from espprc_gnn_rl.config import DecodeConfig, RewardConfig
from espprc_gnn_rl.data import ESPPRCInstance
from espprc_gnn_rl.env import ESPPRCEnv
from espprc_gnn_rl.models import ESPPRCPolicy


@dataclass(slots=True)
class RolloutResult:
    path_nodes: list[int]
    path_edges: list[int]
    total_cost: float
    total_resources: torch.Tensor
    feasible: bool
    reached_sink: bool
    log_probs: list[torch.Tensor]
    entropy_sum: torch.Tensor
    reward: torch.Tensor

    @property
    def is_negative_reduced_cost(self) -> bool:
        return self.feasible and self.total_cost < -1e-6


def _run_rollout(
    policy: ESPPRCPolicy,
    instance: ESPPRCInstance,
    reward_config: RewardConfig | None = None,
    decode_config: DecodeConfig | None = None,
    deterministic: bool = False,
) -> RolloutResult:
    decode_config = decode_config or DecodeConfig()
    env = ESPPRCEnv(reward_config=reward_config, decode_config=decode_config)
    state = env.reset(instance)
    log_probs: list[torch.Tensor] = []
    entropy_sum = torch.tensor(0.0, dtype=torch.float32, device=instance.edge_cost.device)
    encoded = policy.encode(instance)

    while not state.done:
        mask = env.get_valid_action_mask()
        if not bool(mask.any()):
            env.finalize_if_dead_end()
            break
        out = policy.action_distribution(
            instance,
            state,
            mask,
            deterministic=deterministic,
            temperature=decode_config.temperature,
            encoded=encoded,
        )
        log_probs.append(out.log_prob)
        entropy_sum = entropy_sum + out.entropy
        state = env.step(out.action)

    reward = env.compute_final_reward()
    return RolloutResult(
        path_nodes=list(state.path_nodes),
        path_edges=list(state.path_edges),
        total_cost=float(state.cumulative_cost.detach().cpu()),
        total_resources=state.cumulative_resources.detach().cpu(),
        feasible=env.is_feasible(),
        reached_sink=state.reached_sink,
        log_probs=log_probs,
        entropy_sum=entropy_sum,
        reward=reward,
    )


def sample_rollout(
    policy: ESPPRCPolicy,
    instance: ESPPRCInstance,
    reward_config: RewardConfig | None = None,
    decode_config: DecodeConfig | None = None,
) -> RolloutResult:
    return _run_rollout(policy, instance, reward_config, decode_config, deterministic=False)


def greedy_rollout(
    policy: ESPPRCPolicy,
    instance: ESPPRCInstance,
    reward_config: RewardConfig | None = None,
    decode_config: DecodeConfig | None = None,
) -> RolloutResult:
    return _run_rollout(policy, instance, reward_config, decode_config, deterministic=True)


def result_key(result: RolloutResult) -> tuple[int, int, float, float]:
    """Ordering key: negative feasible first, feasible next, then reward."""

    return (
        0 if result.is_negative_reduced_cost else 1,
        0 if result.feasible else 1,
        result.total_cost if result.feasible else -float(result.reward.detach().cpu()),
        -float(result.reward.detach().cpu()),
    )


def multi_sample_decode(
    policy: ESPPRCPolicy,
    instance: ESPPRCInstance,
    n_samples: int = 128,
    reward_config: RewardConfig | None = None,
    decode_config: DecodeConfig | None = None,
    include_greedy: bool = True,
) -> RolloutResult:
    results: list[RolloutResult] = []
    if include_greedy:
        results.append(greedy_rollout(policy, instance, reward_config, decode_config))
    with torch.no_grad():
        for _ in range(n_samples):
            results.append(sample_rollout(policy, instance, reward_config, decode_config))
    return sorted(results, key=result_key)[0]


def solve_espprc_heuristic(
    instance: ESPPRCInstance,
    policy: ESPPRCPolicy,
    n_samples: int = 128,
    reward_config: RewardConfig | None = None,
    decode_config: DecodeConfig | None = None,
) -> dict[str, object]:
    """Pricing-oriented inference wrapper.

    Returns the best feasible sampled path by reduced cost, and marks whether it
    is a negative reduced-cost column candidate.
    """

    result = multi_sample_decode(
        policy=policy,
        instance=instance,
        n_samples=n_samples,
        reward_config=reward_config,
        decode_config=decode_config,
        include_greedy=True,
    )
    return {
        "path_nodes": result.path_nodes,
        "path_edges": result.path_edges,
        "reduced_cost": result.total_cost,
        "resources": result.total_resources,
        "feasible": result.feasible,
        "reached_sink": result.reached_sink,
        "negative_reduced_cost": result.is_negative_reduced_cost,
        "reward": float(result.reward.detach().cpu()),
    }
