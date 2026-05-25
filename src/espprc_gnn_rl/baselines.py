"""Variance-reduction baselines for REINFORCE."""

from __future__ import annotations

import copy

import torch

from espprc_gnn_rl.config import DecodeConfig, RewardConfig
from espprc_gnn_rl.data import ESPPRCInstance
from espprc_gnn_rl.decoder import greedy_rollout
from espprc_gnn_rl.models import ESPPRCPolicy


class MovingAverageBaseline:
    def __init__(self, beta: float = 0.9) -> None:
        self.beta = beta
        self.value: float | None = None

    def evaluate(self, rewards: torch.Tensor) -> torch.Tensor:
        batch_mean = float(rewards.detach().mean().cpu())
        if self.value is None:
            self.value = batch_mean
        else:
            self.value = self.beta * self.value + (1.0 - self.beta) * batch_mean
        return torch.full_like(rewards, self.value)


class GreedyRolloutBaseline:
    """Frozen greedy baseline similar in spirit to Kool et al.'s rollout baseline."""

    def __init__(self, policy: ESPPRCPolicy) -> None:
        self.policy = copy.deepcopy(policy).eval()
        for param in self.policy.parameters():
            param.requires_grad_(False)
        self.best_validation_reward: float | None = None

    @torch.no_grad()
    def evaluate(
        self,
        instances: list[ESPPRCInstance],
        reward_config: RewardConfig,
        decode_config: DecodeConfig,
    ) -> torch.Tensor:
        rewards = [
            greedy_rollout(self.policy, instance, reward_config, decode_config).reward
            for instance in instances
        ]
        return torch.stack(rewards)

    @torch.no_grad()
    def maybe_update(
        self,
        current_policy: ESPPRCPolicy,
        validation_instances: list[ESPPRCInstance],
        reward_config: RewardConfig,
        decode_config: DecodeConfig,
    ) -> bool:
        rewards = [
            greedy_rollout(current_policy, instance, reward_config, decode_config).reward
            for instance in validation_instances
        ]
        mean_reward = float(torch.stack(rewards).mean().cpu())
        if self.best_validation_reward is None or mean_reward > self.best_validation_reward:
            self.best_validation_reward = mean_reward
            self.policy = copy.deepcopy(current_policy).eval()
            for param in self.policy.parameters():
                param.requires_grad_(False)
            return True
        return False

