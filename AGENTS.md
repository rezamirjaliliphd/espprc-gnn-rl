# AGENTS.md (Codex)

## Project
- Learned path construction for ESPPRC pricing: a GNN trained with REINFORCE. Status: ongoing research prototype.
- This repo is PUBLIC. Put no private results, unpublished manuscripts, or client data in it.
- Verified results live in `results/rerun-2026-12-02/` (5 seeds). `progress.yml` lists the claims and evidence paths.
- Next step: measure the exact-pricing time saved inside full column generation.

## Rules
- Report only what you ran or read. Mark guesses as GUESS. Never invent a number.
- Every number needs a results file and the command that produced it. Re-run it once before it enters the README or `progress.yml`.
- Do not hand-edit result files. Do not restore the old unverified README numbers.
- Setup: `requirements.txt` and `pyproject.toml`. Add no new dependency without asking.
- One task, one goal. Keep changes small and runnable.

## When you finish
- Update `progress.yml`: `updated`, `next`, and any claim with its evidence path.
- Reply in at most 15 lines: files changed, one command to verify, open issues.
