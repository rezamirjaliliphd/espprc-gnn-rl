# ESPPRC GNN/REINFORCE: training re-run, 2026-12-02

## Run setup (seed 0; seeds 1–4 use the same environment, see "Five seeds")

| Item | Value |
|---|---|
| Repo | https://github.com/rezamirjaliliphd/espprc-gnn-rl |
| Commit | `249cf55392eb68d2c32307c8e7f69bc4f54a129c` (2026-05-24 22:24:12 −0500, "Initial ESPPRC GNN RL prototype") |
| Device | GPU: NVIDIA A100-SXM4-80GB, GPU 0 (`CUDA_VISIBLE_DEVICES=0`, `--device cuda`) |
| Python / PyTorch | 3.12.4 / 2.6.0+cu124 (venv `.venv-gpu`) |
| ESPPRC backend | `espprc` 0.3.0.dev0, built from a local clone of https://github.com/rezamirjaliliphd/ESPPRC at `1df36ab63abfee8d84b0c8836e1be713cb9771af`. Training does not call it: only `exact_pricing.py` (CVRP column generation) imports it. |
| Started | 2026-12-02T13:12:51-06:00  |
| Wall-clock time | **6:54.65** (`seed0/run.log` line 56: `Elapsed (wall clock) time (h:mm:ss or m:ss): 6:54.65`) |
| Other timing | User 411.79 s, system 3.10 s, CPU 100% (single core), max RSS 1,715,696 kB, exit status 0 (`seed0/run.log` lines 53–55, 61, 74) |

Command (`seed0/run.log` line 52):

```
python scripts/train_synthetic.py --n-nodes 50 --n-resources 2 --epochs 50 --batch-size 64 --validation-size 16 --n-eval-samples 16 --validation-interval 5 --checkpoint-dir checkpoints --device cuda
```

This is the README command with `--device cuda` added. Without that flag the trainer defaults to CPU.
Other settings are CLI defaults: seed 0, edge-prob 0.12, hidden-dim 128, 3 layers, 8 heads, lr 1e-4.
Validation runs every 5 epochs on 16 instances, with 16 samples per instance for multi-sample decoding.

Files in this folder: `seedN/run.log` (training output plus `/usr/bin/time -v`), `seedN/train_metrics.csv`, and
`seedN/training_curves.png` (from `scripts/plot_training.py`). The model checkpoints (`best.pt`, selected by highest
`val_avg_reward`, and `last.pt`) were not committed.

## Five seeds (0–4)

Seeds 1–4 used the same command with `--seed N` and `--checkpoint-dir checkpoints_seedN`, logging to `seedN/run.log` here.
The seed sets model initialization, the training instances, and the 16 validation instances (seed + 10000).
**Each seed is therefore scored on a different validation set.**

| Seed | GPU | Started | Wall clock | Log / CSV |
|---|---|---|---|---|
| 0 | 0 | 13:12:51 | 6:54.65 | `seed0/run.log` / `seed0/train_metrics.csv` |
| 1 | 0 | 13:22:38 | 7:19.91 | `seed1/run.log` / `seed1/train_metrics.csv` |
| 2 | 4 | 13:26:50 | 7:43.05 | `seed2/run.log` / `seed2/train_metrics.csv` |
| 3 | 5 | 13:26:50 | 7:43.35 | `seed3/run.log` / `seed3/train_metrics.csv` |
| 4 | 6 | 13:26:50 | 7:35.10 | `seed4/run.log` / `seed4/train_metrics.csv` |

Wall clock is from each log's `Elapsed (wall clock)` line (line 56); every run had exit status 0 and used 99–100% of one CPU core.
Seed 0 ran alone. Seeds 1–4 overlapped: seed 1 started alone, and seeds 2–4 were started in parallel while seed 1 was
running. The server had 8 CPU cores and a load average of about 72 from other users, so the times are not strictly comparable.

Validation values per seed. Final is epoch 50; best is the maximum, or the minimum for cost, over validation epochs 5, 10, …, 50.

| Seed | `val_sample_feasible_rate` final / best | `val_greedy_feasible_rate` final / best (first epoch at 1.0) | `val_sample_negative_rate` final / best (epochs) | `val_sample_best_cost` final / best (epoch) |
|---|---|---|---|---|
| 0 | 1.0 / 1.0 | 1.0 / 1.0 (20) | 0.8125 / 0.9375 (5–30) | −3.633427858352661 / −5.208423614501953 (15) |
| 1 | 1.0 / 1.0 | 1.0 / 1.0 (15) | 0.875 / 0.9375 (5–35) | −3.516191244125366 / −5.303043365478516 (25) |
| 2 | 1.0 / 1.0 | 1.0 / 1.0 (5) | 0.9375 / 0.9375 (5–40, 50) | −3.036746025085449 / −5.673436641693115 (45) |
| 3 | 1.0 / 1.0 | 1.0 / 1.0 (5) | 0.9375 / 0.9375 (5–35, 50) | −3.622680425643921 / −7.087035179138184 (35) |
| 4 | 1.0 / 1.0 | 1.0 / 1.0 (15) | 0.875 / 0.9375 (5–40) | −3.771075963973999 / −6.067323684692383 (30) |

In two decimals: the multi-sample negative-reduced-cost rate peaks at 0.94 (15 of 16 instances) in every seed and never reaches 1.0.
Its final values are 0.81–0.94. Best reduced cost ranges from −5.21 to −7.09 across seeds; final values range from −3.04 to −3.77.
No validation epoch in any seed has a `val_sample_best_cost` that rounds to −3.68.

Each seed folder has `run.log`, `train_metrics.csv` and `training_curves.png`.

## Seed 0 in detail

Source: `seed0/train_metrics.csv`. Validation rows are at epochs 5, 10, …, 50; epoch N is CSV line N+1.
Values are copied from the CSV; the 2-decimal figure is shown in brackets.

| Metric (CSV column) | Final (epoch 50) | Best | Best at epoch(s) |
|---|---|---|---|
| `val_sample_feasible_rate` (multi-sample) | 1.0 | 1.0 | every validation epoch (5–50) |
| `val_greedy_feasible_rate` | 1.0 | 1.0 | 20–50 (0.9375 at 5, 10, 15) |
| `val_sample_negative_rate` (multi-sample) | 0.8125 [0.81] | 0.9375 [0.94] | 5, 10, 15, 20, 25, 30 |
| greedy negative-reduced-cost rate | not recorded | not recorded | — |
| `val_sample_best_cost` (best validation reduced cost; lower is better) | −3.633427858352661 [−3.63] | −5.208423614501953 [−5.21] | 15 |

Full validation series from the CSV:

| Epoch | greedy_feasible | sample_feasible | sample_negative | sample_avg_cost_feasible | sample_best_cost | val_avg_reward |
|---|---|---|---|---|---|---|
| 5 | 0.9375 | 1.0 | 0.9375 | −1.155657475348562 | −2.832709312438965 | 10.81003189086914 |
| 10 | 0.9375 | 1.0 | 0.9375 | −1.190966737922281 | −2.6880695819854736 | 10.84096622467041 |
| 15 | 0.9375 | 1.0 | 0.9375 | −1.487735582049936 | −5.208423614501953 | 11.138360977172852 |
| 20 | 1.0 | 1.0 | 0.9375 | −1.3229459426365793 | −2.7809817790985107 | 10.971695899963379 |
| 25 | 1.0 | 1.0 | 0.9375 | −1.2151643759571016 | −3.466188907623291 | 10.871414184570312 |
| 30 | 1.0 | 1.0 | 0.9375 | −1.2119467458687723 | −2.7809817790985107 | 10.861321449279785 |
| 35 | 1.0 | 1.0 | 0.875 | −1.343592767138034 | −3.534184455871582 | 10.682967185974121 |
| 40 | 1.0 | 1.0 | 0.8125 | −0.8498135339468718 | −2.380941867828369 | 9.886688232421875 |
| 45 | 1.0 | 1.0 | 0.875 | −1.1783803557045758 | −3.700719118118286 | 10.525880813598633 |
| 50 | 1.0 | 1.0 | 0.8125 | −1.1709206532686949 | −3.633427858352661 | 10.202170372009277 |

Notes on the metrics (from `src/espprc_gnn_rl/train.py`, `validate_policy`):
- The code never computes a greedy negative-reduced-cost rate. It only reports the greedy feasible rate.
- `val_sample_best_cost` is the single lowest reduced cost among feasible sampled paths over all 16 validation instances. It is not a per-instance average; that is `val_sample_avg_cost_feasible`.
- `best.pt` is the epoch with the highest `val_avg_reward`, which is epoch 15 (11.138360977172852).

## Comparison with resume claims

| Resume claim | Seeds 0–4 | Status |
|---|---|---|
| Synthetic ESPPRC, 50 nodes, 2 resource constraints | `--n-nodes 50 --n-resources 2` (line 52 of each log) | MATCHES (configuration) |
| 50 epochs in about 1.8 minutes | 6:54.65 to 7:43.35 on A100s (line 56 of each log) | DIFFERENT |
| 100% validation feasible-path rate | `val_sample_feasible_rate` = 1.0 at every validation epoch of every seed; greedy reaches 1.0 by epoch 20 in every seed and stays there | VERIFIED |
| 100% validation negative-reduced-cost discovery rate, multi-sample | `val_sample_negative_rate` best 0.9375 (15/16) in every seed; final 0.8125–0.9375 | DIFFERENT |
| Best validation reduced cost −3.68 | `val_sample_best_cost` best −5.21 to −7.09 (seed 0: −5.208423614501953, epoch 15); final −3.04 to −3.77; no epoch in any seed rounds to −3.68 | DIFFERENT |

GPU runs are not guaranteed to be bit-for-bit reproducible, and a different machine or PyTorch version
could give different numbers.

## Aborted CPU run (not used)

An earlier run of the unchanged README command on CPU (`.venv`, PyTorch 2.15.0+cu132, which cannot use this
server's CUDA 12.4 driver) was stopped at about epoch 18 and replaced by the GPU runs. Its partial output is not included here.
