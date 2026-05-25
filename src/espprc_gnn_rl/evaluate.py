"""Evaluation entry points for trained ESPPRC policies."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from espprc_gnn_rl.config import DataConfig, DecodeConfig, ModelConfig, RewardConfig
from espprc_gnn_rl.data import generate_batch
from espprc_gnn_rl.decoder import greedy_rollout, multi_sample_decode
from espprc_gnn_rl.heuristics import greedy_lowest_cost_successor, random_valid_walk, shortest_path_ignore_resources
from espprc_gnn_rl.models import ESPPRCPolicy
from espprc_gnn_rl.utils import Timer, get_device, set_seed


def load_policy(checkpoint_path: str | Path, device: str = "cpu") -> tuple[ESPPRCPolicy, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = ModelConfig(**ckpt["model_config"])
    policy = ESPPRCPolicy(
        node_dim=ckpt["node_dim"],
        edge_dim=ckpt["edge_dim"],
        n_resources=ckpt["n_resources"],
        config=model_config,
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    return policy, ckpt


@torch.no_grad()
def evaluate_policy(
    policy: ESPPRCPolicy,
    instances,
    reward_config: RewardConfig,
    sample_sizes: list[int],
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    methods = ["policy_greedy"] + [f"policy_sample_{n}" for n in sample_sizes]
    for method in methods:
        results = []
        with Timer() as timer:
            for inst in instances:
                if method == "policy_greedy":
                    result = greedy_rollout(policy, inst, reward_config, DecodeConfig())
                else:
                    n_samples = int(method.rsplit("_", 1)[-1])
                    result = multi_sample_decode(policy, inst, n_samples, reward_config, DecodeConfig())
                results.append(result)
        feasible = [r for r in results if r.feasible]
        rows.append(
            {
                "method": method,
                "feasible_rate": len(feasible) / max(1, len(results)),
                "negative_rate": sum(r.is_negative_reduced_cost for r in results) / max(1, len(results)),
                "avg_cost_feasible": sum(r.total_cost for r in feasible) / max(1, len(feasible)),
                "best_cost": min((r.total_cost for r in feasible), default=float("inf")),
                "runtime_per_instance": timer.elapsed / max(1, len(results)),
            }
        )
    return rows


def evaluate_heuristics(instances) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    heuristic_fns = [
        shortest_path_ignore_resources,
        greedy_lowest_cost_successor,
        lambda inst: random_valid_walk(inst, n_trials=64),
    ]
    for fn in heuristic_fns:
        results = []
        with Timer() as timer:
            for inst in instances:
                results.append(fn(inst))
        feasible = [r for r in results if r.feasible]
        rows.append(
            {
                "method": results[0].name if results else fn.__name__,
                "feasible_rate": len(feasible) / max(1, len(results)),
                "negative_rate": sum(r.negative_reduced_cost for r in results) / max(1, len(results)),
                "avg_cost_feasible": sum(r.total_cost for r in feasible) / max(1, len(feasible)),
                "best_cost": min((r.total_cost for r in feasible), default=float("inf")),
                "runtime_per_instance": timer.elapsed / max(1, len(results)),
            }
        )
    return rows


def write_csv(path: str | Path, rows: list[dict[str, float | str]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained ESPPRC GNN/RL policy.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n-nodes", type=int, default=50)
    parser.add_argument("--n-resources", type=int, default=2)
    parser.add_argument("--edge-prob", type=float, default=0.12)
    parser.add_argument("--n-instances", type=int, default=100)
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out-csv", type=str, default="evaluation_results.csv")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    set_seed(args.seed)
    device = get_device(args.device)
    policy, _ = load_policy(args.checkpoint, device=str(device))
    data_config = DataConfig(
        n_nodes=args.n_nodes,
        n_resources=args.n_resources,
        edge_prob=args.edge_prob,
        seed=args.seed,
    )
    instances = [
        inst.to(device)
        for inst in generate_batch(
            args.n_instances,
            seed=args.seed,
            n_nodes=data_config.n_nodes,
            edge_prob=data_config.edge_prob,
            n_resources=data_config.n_resources,
            cost_range=data_config.cost_range,
            resource_range=data_config.resource_range,
            allow_negative_costs=data_config.allow_negative_costs,
            resource_slack=data_config.resource_slack,
        )
    ]
    sample_sizes = sorted(set([16, 64, args.n_samples]))
    rows = evaluate_policy(policy, instances, RewardConfig(), sample_sizes)
    rows.extend(evaluate_heuristics(instances))
    write_csv(args.out_csv, rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()

