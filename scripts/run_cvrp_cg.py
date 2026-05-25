"""CLI wrapper for the CVRP column-generation example."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from espprc_gnn_rl.cvrp_column_generation import main


if __name__ == "__main__":
    main()

