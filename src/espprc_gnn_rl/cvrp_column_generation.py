"""Small CVRP column-generation prototype with ESPPRC pricing.

The restricted master is the LP relaxation of set partitioning:

    min sum_r cost_r x_r
    s.t. sum_{r covers i} x_r = 1  for every customer i
         x_r >= 0

Pricing is an ESPPRC over customer paths with one capacity resource. Edge
weights are reduced costs: travel_cost(i,j) - dual[j] when entering customer j.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog

from espprc_gnn_rl.config import DecodeConfig, RewardConfig
from espprc_gnn_rl.data import ESPPRCInstance
from espprc_gnn_rl.decoder import solve_espprc_heuristic
from espprc_gnn_rl.exact_pricing import ExactESPPRCResult, solve_exact_espprc_instance
from espprc_gnn_rl.graph_utils import normalize_instance_features
from espprc_gnn_rl.models import ESPPRCPolicy


@dataclass(slots=True)
class CVRPInstance:
    coords: np.ndarray  # [n_customers + 1, 2], node 0 is depot
    demands: np.ndarray  # [n_customers + 1], demand[0] = 0
    capacity: float

    @property
    def n_customers(self) -> int:
        return int(len(self.demands) - 1)

    @property
    def distance(self) -> np.ndarray:
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        return np.sqrt((diff * diff).sum(axis=-1))


@dataclass(slots=True)
class RouteColumn:
    customers: tuple[int, ...]
    cost: float
    demand: float


@dataclass(slots=True)
class MasterSolution:
    objective: float
    lambdas: np.ndarray
    duals: np.ndarray
    success: bool
    message: str


@dataclass(slots=True)
class ColumnGenerationResult:
    routes: list[RouteColumn]
    master: MasterSolution
    iterations: int
    pricing_history: list[dict[str, float | int | str]] = field(default_factory=list)


def generate_synthetic_cvrp(
    n_customers: int = 12,
    capacity: float = 20.0,
    demand_range: tuple[int, int] = (1, 8),
    seed: int = 0,
) -> CVRPInstance:
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 1.0, size=(n_customers + 1, 2))
    demands = np.zeros(n_customers + 1, dtype=float)
    demands[1:] = rng.integers(demand_range[0], demand_range[1] + 1, size=n_customers)
    if demands[1:].max() > capacity:
        raise ValueError("capacity must be at least the largest customer demand")
    return CVRPInstance(coords=coords, demands=demands, capacity=capacity)


def initial_singleton_routes(instance: CVRPInstance) -> list[RouteColumn]:
    dist = instance.distance
    routes = []
    for customer in range(1, instance.n_customers + 1):
        routes.append(
            RouteColumn(
                customers=(customer,),
                cost=float(dist[0, customer] + dist[customer, 0]),
                demand=float(instance.demands[customer]),
            )
        )
    return routes


def route_cost(instance: CVRPInstance, customers: tuple[int, ...]) -> float:
    if not customers:
        return 0.0
    dist = instance.distance
    cost = dist[0, customers[0]]
    for i, j in zip(customers[:-1], customers[1:]):
        cost += dist[i, j]
    cost += dist[customers[-1], 0]
    return float(cost)


def solve_master_lp(instance: CVRPInstance, routes: list[RouteColumn]) -> MasterSolution:
    n = instance.n_customers
    c = np.array([r.cost for r in routes], dtype=float)
    a_eq = np.zeros((n, len(routes)), dtype=float)
    for col, route in enumerate(routes):
        for customer in route.customers:
            a_eq[customer - 1, col] = 1.0
    res = linprog(c, A_eq=a_eq, b_eq=np.ones(n), bounds=(0.0, None), method="highs")
    if not res.success:
        return MasterSolution(float("inf"), np.zeros(len(routes)), np.zeros(n), False, res.message)
    duals = np.array(res.eqlin.marginals, dtype=float)
    return MasterSolution(float(res.fun), np.array(res.x, dtype=float), duals, True, res.message)


def build_cvrp_pricing_instance(instance: CVRPInstance, duals: np.ndarray) -> ESPPRCInstance:
    """Build ESPPRC pricing graph for one-vehicle CVRP route generation."""

    n = instance.n_customers
    source = 0
    sink = n + 1
    dist = instance.distance
    edges: list[tuple[int, int]] = []
    costs: list[float] = []
    resources: list[list[float]] = []

    for customer in range(1, n + 1):
        edges.append((source, customer))
        costs.append(float(dist[0, customer] - duals[customer - 1]))
        resources.append([float(instance.demands[customer])])

    for i in range(1, n + 1):
        for j in range(1, n + 1):
            if i == j:
                continue
            edges.append((i, j))
            costs.append(float(dist[i, j] - duals[j - 1]))
            resources.append([float(instance.demands[j])])
        edges.append((i, sink))
        costs.append(float(dist[i, 0]))
        resources.append([0.0])

    esp = ESPPRCInstance(
        n_nodes=n + 2,
        source=source,
        sink=sink,
        edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous(),
        edge_cost=torch.tensor(costs, dtype=torch.float32),
        edge_res=torch.tensor(resources, dtype=torch.float32),
        res_min=torch.zeros(1, dtype=torch.float32),
        res_max=torch.tensor([instance.capacity], dtype=torch.float32),
        metadata={"kind": "cvrp_pricing"},
    )
    return normalize_instance_features(esp)


def route_from_pricing_path(instance: CVRPInstance, path_nodes: list[int]) -> RouteColumn | None:
    customers = tuple(node for node in path_nodes if 1 <= node <= instance.n_customers)
    if not customers:
        return None
    demand = float(instance.demands[list(customers)].sum())
    if demand > instance.capacity + 1e-7:
        return None
    return RouteColumn(customers=customers, cost=route_cost(instance, customers), demand=demand)


def price_with_heuristic(
    pricing_instance: ESPPRCInstance,
    policy: ESPPRCPolicy,
    n_samples: int,
) -> dict[str, object]:
    return solve_espprc_heuristic(
        pricing_instance,
        policy,
        n_samples=n_samples,
        reward_config=RewardConfig(feasible_bonus=1.0, negative_rc_bonus=2.0),
        decode_config=DecodeConfig(use_resource_to_sink_pruning=True),
    )


def price_with_exact(pricing_instance: ESPPRCInstance, time_limit: float | None = None) -> ExactESPPRCResult:
    return solve_exact_espprc_instance(
        pricing_instance,
        time_limit=time_limit,
        threshold=-1e-6,
        bounds_pruning=True,
        direction="both",
        use_bitwise=True,
    )


def run_cvrp_column_generation(
    instance: CVRPInstance,
    policy: ESPPRCPolicy | None = None,
    max_iterations: int = 50,
    heuristic_samples: int = 128,
    exact_fallback: bool = True,
    exact_time_limit: float | None = 5.0,
    reduced_cost_tol: float = 1e-6,
) -> ColumnGenerationResult:
    routes = initial_singleton_routes(instance)
    seen = {route.customers for route in routes}
    history: list[dict[str, float | int | str]] = []
    master = solve_master_lp(instance, routes)

    for iteration in range(1, max_iterations + 1):
        master = solve_master_lp(instance, routes)
        if not master.success:
            break
        pricing_instance = build_cvrp_pricing_instance(instance, master.duals)
        source_used = "none"
        reduced_cost = math.inf
        path_nodes: list[int] = []

        if policy is not None:
            h = price_with_heuristic(pricing_instance, policy, heuristic_samples)
            if bool(h["feasible"]):
                reduced_cost = float(h["reduced_cost"])
                path_nodes = list(h["path_nodes"])
                source_used = "gnn"

        if (not path_nodes or reduced_cost >= -reduced_cost_tol) and exact_fallback:
            exact = price_with_exact(pricing_instance, time_limit=exact_time_limit)
            if exact.feasible:
                reduced_cost = exact.reduced_cost
                path_nodes = exact.path_nodes
                source_used = "exact"

        history.append(
            {
                "iteration": iteration,
                "master_objective": master.objective,
                "pricing_reduced_cost": reduced_cost,
                "n_routes": len(routes),
                "pricing_source": source_used,
            }
        )

        if not path_nodes or reduced_cost >= -reduced_cost_tol:
            break
        route = route_from_pricing_path(instance, path_nodes)
        if route is None or route.customers in seen:
            break
        routes.append(route)
        seen.add(route.customers)

    master = solve_master_lp(instance, routes)
    return ColumnGenerationResult(routes=routes, master=master, iterations=len(history), pricing_history=history)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a small CVRP column-generation example.")
    parser.add_argument("--n-customers", type=int, default=12)
    parser.add_argument("--capacity", type=float, default=20.0)
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exact-time-limit", type=float, default=5.0)
    parser.add_argument("--out-csv", type=str, default="checkpoints/cvrp_cg_history.csv")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    instance = generate_synthetic_cvrp(args.n_customers, args.capacity, seed=args.seed)
    result = run_cvrp_column_generation(
        instance,
        policy=None,
        max_iterations=args.max_iterations,
        exact_fallback=True,
        exact_time_limit=args.exact_time_limit,
    )
    print(f"LP objective: {result.master.objective:.4f}")
    print(f"routes: {len(result.routes)}")
    print(f"iterations: {result.iterations}")
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    if result.pricing_history:
        import csv

        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(result.pricing_history[0].keys()))
            writer.writeheader()
            writer.writerows(result.pricing_history)
        print(f"history: {out}")


if __name__ == "__main__":
    main()

