# ESPPRC GNN/RL Research Prototype

This package implements a heuristic GNN-based reinforcement learning agent for the Elementary Shortest Path Problem with Resource Constraints (ESPPRC), aimed at pricing subproblems in branch-and-price or column generation.

The model treats ESPPRC as sequential path construction. At each state, the current node selects one outgoing successor. The environment masks invalid successors by outgoing adjacency, elementarity, resource upper bounds, optional resource-to-sink feasibility estimates, and optional incumbent cost pruning. A feasible source-to-sink path with negative reduced cost is returned as a useful column candidate.

## Paper Connections

The implementation is inspired by Kool et al., "Attention, Learn to Solve Routing Problems!":

- attention/GNN encoder-decoder policy,
- sequential constructive decoding,
- feasibility masks,
- REINFORCE loss,
- greedy and multi-sample decoding,
- rollout-style baseline support.

It is also inspired by Jin and Yu, "A Learning-Based Framework for Constrained Shortest Path Problems":

- directed graph edge features where edge cost is the first objective/reduced-cost feature and remaining edge values are resources,
- edge-aware attention/message passing,
- source-to-sink elementary path construction,
- dynamic decoder context with current node, sink, graph embedding, cumulative resources, remaining resources, cumulative cost, and visited fraction,
- pruning by resource feasibility and shortest resource estimates,
- reward shaping for feasible low reduced-cost paths.

## Install

From this directory:

```bash
pip install -e .
```

Or run scripts directly without installation:

```bash
python scripts/train_synthetic.py --help
```

## Train On Synthetic ESPPRC Instances

```bash
python scripts/train_synthetic.py --n-nodes 50 --n-resources 2 --epochs 50 --batch-size 64 --validation-size 16 --n-eval-samples 16 --validation-interval 5 --checkpoint-dir checkpoints
```

Tiny smoke run:

```bash
python scripts/train_synthetic.py --n-nodes 10 --n-resources 1 --epochs 2 --batch-size 4 --hidden-dim 32 --n-layers 1 --n-heads 4 --ff-dim 64 --validation-size 2 --n-eval-samples 2 --checkpoint-dir checkpoints/tiny
```

## Evaluate

```bash
python scripts/eval_synthetic.py --checkpoint checkpoints/best.pt --n-nodes 50 --n-resources 2 --n-instances 100 --n-samples 128 --out-csv evaluation_results.csv
```

## Plot Reward Curves

Training writes a CSV log automatically:

```text
checkpoints/<run_name>/train_metrics.csv
```

Create a reward/feasibility plot:

```bash
python scripts/plot_training.py --metrics-csv checkpoints/espprc_50/train_metrics.csv --out-png checkpoints/espprc_50/training_curves.png
```

The top panel shows average training reward and validation reward. The bottom panel shows feasible-path rate and negative reduced-cost feasible-path rate.

## CVRP Column Generation Example

The package also includes a compact CVRP column-generation prototype. The restricted master is an LP set-partitioning relaxation. Pricing is an ESPPRC with one capacity resource:

```bash
python scripts/run_cvrp_cg.py --n-customers 12 --capacity 20 --max-iterations 30 --out-csv checkpoints/cvrp_cg_history.csv
```

By default this example uses your exact backend:

```python
from espprc import solve_espprc_enhanced as bidirectional
```

The pricing graph uses reduced-cost edge weights:

```text
depot/source -> customer j: distance(0,j) - dual[j]
customer i -> customer j: distance(i,j) - dual[j]
customer i -> sink/depot: distance(i,0)
```

Resource consumption is customer demand when entering a customer and zero when returning to the sink. A negative reduced-cost ESPPRC path becomes a new route column.

Programmatic use:

```python
from espprc_gnn_rl.cvrp_column_generation import (
    generate_synthetic_cvrp,
    run_cvrp_column_generation,
)

vrp = generate_synthetic_cvrp(n_customers=20, capacity=30, seed=1)
result = run_cvrp_column_generation(vrp, max_iterations=50, exact_fallback=True)
print(result.master.objective)
print(len(result.routes))
```

You can pass a trained `ESPPRCPolicy` as `policy=...`; the code tries GNN pricing first and calls exact ESPPRC as fallback when the heuristic does not find a negative reduced-cost route.

Evaluation compares:

- greedy policy decoding,
- sampled policy decoding with multiple sample counts,
- shortest path ignoring resources,
- greedy lowest-cost valid successor,
- random valid walk.

## Use In A Pricing Routine

Construct an `ESPPRCInstance` with your branch-and-price graph:

```python
import torch
from espprc_gnn_rl.data import ESPPRCInstance
from espprc_gnn_rl.graph_utils import normalize_instance_features
from espprc_gnn_rl.decoder import solve_espprc_heuristic

inst = ESPPRCInstance(
    n_nodes=n,
    source=source,
    sink=sink,
    edge_index=torch.tensor([[i0, i1, ...], [j0, j1, ...]], dtype=torch.long),
    edge_cost=torch.tensor(reduced_costs, dtype=torch.float32),
    edge_res=torch.tensor(resources, dtype=torch.float32),  # [m, K]
    res_min=torch.zeros(K),
    res_max=torch.tensor(resource_upper_bounds, dtype=torch.float32),
)
inst = normalize_instance_features(inst)
answer = solve_espprc_heuristic(inst, policy, n_samples=128)
if answer["negative_reduced_cost"]:
    path_edges = answer["path_edges"]
```

Returned fields include `path_nodes`, `path_edges`, `reduced_cost`, `resources`, `feasible`, and `negative_reduced_cost`.

## Notes And Limitations

This is a research prototype, not an exact ESPPRC solver. It does not guarantee optimality or even feasibility on every instance. The fallback encoder is pure PyTorch and intentionally readable; PyTorch Geometric can be added later for speed. The synthetic generator is only a training/demo source and should be replaced or supplemented with instances matching your column-generation pricing distribution.
