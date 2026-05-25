"""REINFORCE training loop for the ESPPRC policy."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm import trange

from espprc_gnn_rl.baselines import GreedyRolloutBaseline, MovingAverageBaseline
from espprc_gnn_rl.config import DataConfig, DecodeConfig, ModelConfig, RewardConfig, TrainConfig
from espprc_gnn_rl.data import ESPPRCInstance, generate_batch, generate_synthetic_instance
from espprc_gnn_rl.decoder import greedy_rollout, multi_sample_decode, sample_rollout
from espprc_gnn_rl.models import ESPPRCPolicy
from espprc_gnn_rl.utils import get_device, set_seed


def append_metrics_csv(path: Path, row: dict[str, float | int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames = [
        "epoch",
        "loss",
        "avg_reward",
        "avg_advantage",
        "feasible_rate",
        "negative_rate",
        "dead_end_rate",
        "avg_entropy",
        "avg_path_len",
        "val_greedy_feasible_rate",
        "val_sample_feasible_rate",
        "val_sample_negative_rate",
        "val_sample_avg_cost_feasible",
        "val_sample_best_cost",
        "val_avg_reward",
    ]
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _data_kwargs(config: DataConfig) -> dict[str, Any]:
    payload = asdict(config)
    payload.pop("seed", None)
    return payload


@torch.no_grad()
def validate_policy(
    policy: ESPPRCPolicy,
    instances: list[ESPPRCInstance],
    reward_config: RewardConfig,
    decode_config: DecodeConfig,
    n_samples: int,
) -> dict[str, float]:
    policy.eval()
    greedy_results = [greedy_rollout(policy, inst, reward_config, decode_config) for inst in instances]
    sampled_results = [
        multi_sample_decode(policy, inst, n_samples=n_samples, reward_config=reward_config, decode_config=decode_config)
        for inst in instances
    ]
    feasible = [r for r in sampled_results if r.feasible]
    greedy_feasible = [r for r in greedy_results if r.feasible]
    policy.train()
    return {
        "greedy_feasible_rate": len(greedy_feasible) / max(1, len(instances)),
        "sample_feasible_rate": len(feasible) / max(1, len(instances)),
        "sample_negative_rate": sum(r.is_negative_reduced_cost for r in sampled_results) / max(1, len(instances)),
        "sample_avg_cost_feasible": float(sum(r.total_cost for r in feasible) / max(1, len(feasible))),
        "sample_best_cost": float(min((r.total_cost for r in feasible), default=float("inf"))),
        "avg_reward": float(torch.stack([r.reward for r in sampled_results]).mean().cpu()),
    }


def save_checkpoint(
    path: Path,
    policy: ESPPRCPolicy,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    data_config: DataConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    reward_config: RewardConfig,
    sample_instance: ESPPRCInstance,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "data_config": asdict(data_config),
            "model_config": asdict(model_config),
            "train_config": asdict(train_config),
            "reward_config": asdict(reward_config),
            "node_dim": sample_instance.node_features.shape[1],
            "edge_dim": sample_instance.edge_features.shape[1],
            "n_resources": sample_instance.n_resources,
            "metrics": metrics,
        },
        path,
    )


def train_synthetic(
    data_config: DataConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    reward_config: RewardConfig | None = None,
    decode_config: DecodeConfig | None = None,
) -> ESPPRCPolicy:
    reward_config = reward_config or RewardConfig()
    decode_config = decode_config or DecodeConfig()
    set_seed(train_config.seed)
    device = get_device(train_config.device)

    sample_instance = generate_synthetic_instance(seed=data_config.seed, **_data_kwargs(data_config)).to(device)
    policy = ESPPRCPolicy.from_instance(sample_instance, model_config).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=train_config.lr)
    moving_baseline = MovingAverageBaseline(beta=train_config.moving_average_beta)
    greedy_baseline = GreedyRolloutBaseline(policy) if train_config.baseline == "greedy" else None

    validation = [
        inst.to(device)
        for inst in generate_batch(
            train_config.validation_size,
            seed=data_config.seed + 10_000,
            **_data_kwargs(data_config),
        )
    ]
    checkpoint_dir = Path(train_config.checkpoint_dir)
    metrics_csv = checkpoint_dir / "train_metrics.csv"
    best_reward = -float("inf")

    for epoch in trange(1, train_config.epochs + 1, desc="epochs"):
        policy.train()
        instances = [
            inst.to(device)
            for inst in generate_batch(train_config.batch_size, seed=data_config.seed + epoch * 1000, **_data_kwargs(data_config))
        ]
        rollouts = []
        logp_sums = []
        entropies = []
        for inst in instances:
            for _ in range(train_config.n_train_samples_per_instance):
                result = sample_rollout(policy, inst, reward_config, decode_config)
                rollouts.append(result)
                if result.log_probs:
                    logp_sums.append(torch.stack(result.log_probs).sum())
                else:
                    logp_sums.append(torch.tensor(0.0, device=device))
                entropies.append(result.entropy_sum)

        rewards = torch.stack([r.reward for r in rollouts]).to(device)
        if greedy_baseline is not None:
            repeated_instances = [
                inst
                for inst in instances
                for _ in range(train_config.n_train_samples_per_instance)
            ]
            baselines = greedy_baseline.evaluate(repeated_instances, reward_config, decode_config).to(device)
        else:
            baselines = moving_baseline.evaluate(rewards).to(device)
        advantages = rewards - baselines
        logp_tensor = torch.stack(logp_sums)
        entropy_tensor = torch.stack(entropies)
        policy_loss = -(advantages.detach() * logp_tensor).mean()
        entropy_loss = -train_config.entropy_coef * entropy_tensor.mean()
        loss = policy_loss + entropy_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), train_config.grad_clip)
        optimizer.step()

        metrics = {
            "epoch": epoch,
            "loss": float(loss.detach().cpu()),
            "avg_reward": float(rewards.detach().mean().cpu()),
            "avg_advantage": float(advantages.detach().mean().cpu()),
            "feasible_rate": sum(r.feasible for r in rollouts) / max(1, len(rollouts)),
            "negative_rate": sum(r.is_negative_reduced_cost for r in rollouts) / max(1, len(rollouts)),
            "dead_end_rate": sum(not r.reached_sink for r in rollouts) / max(1, len(rollouts)),
            "avg_entropy": float(entropy_tensor.detach().mean().cpu()),
            "avg_path_len": sum(len(r.path_edges) for r in rollouts) / max(1, len(rollouts)),
        }

        if epoch % train_config.validation_interval == 0:
            val_metrics = validate_policy(
                policy,
                validation,
                reward_config,
                decode_config,
                n_samples=min(train_config.n_eval_samples, 32),
            )
            metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
            print(metrics)
            if greedy_baseline is not None:
                greedy_baseline.maybe_update(policy, validation, reward_config, decode_config)
            if val_metrics["avg_reward"] > best_reward:
                best_reward = val_metrics["avg_reward"]
                save_checkpoint(
                    checkpoint_dir / "best.pt",
                    policy,
                    optimizer,
                    epoch,
                    data_config,
                    model_config,
                    train_config,
                    reward_config,
                    sample_instance,
                    metrics,
                )
        elif epoch % train_config.log_every == 0:
            print(metrics)
        append_metrics_csv(metrics_csv, metrics)

    save_checkpoint(
        checkpoint_dir / "last.pt",
        policy,
        optimizer,
        train_config.epochs,
        data_config,
        model_config,
        train_config,
        reward_config,
        sample_instance,
        metrics,
    )
    return policy


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ESPPRC GNN/RL policy on synthetic instances.")
    parser.add_argument("--n-nodes", type=int, default=50)
    parser.add_argument("--n-resources", type=int, default=2)
    parser.add_argument("--edge-prob", type=float, default=0.12)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--ff-dim", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--validation-size", type=int, default=64)
    parser.add_argument("--validation-interval", type=int, default=1)
    parser.add_argument("--n-eval-samples", type=int, default=128)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    data_config = DataConfig(
        n_nodes=args.n_nodes,
        n_resources=args.n_resources,
        edge_prob=args.edge_prob,
        seed=args.seed,
    )
    model_config = ModelConfig(
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ff_dim=args.ff_dim,
    )
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        validation_size=args.validation_size,
        validation_interval=args.validation_interval,
        n_eval_samples=args.n_eval_samples,
    )
    train_synthetic(data_config, model_config, train_config)


if __name__ == "__main__":
    main()
