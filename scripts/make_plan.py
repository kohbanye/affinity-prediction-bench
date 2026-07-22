"""Generate the array-job shard plan for a model.

Each line of the plan is one array task: `<aid> <start> <count>`. `$SGE_TASK_ID`
indexes into it (1-based), which keeps the job script trivial and makes reruns of
individual failed tasks easy.

Shard sizes are chosen so one task lands comfortably inside TSUBAME4's 24 h wall
limit at the per-ligand rates reported in the Boltzina paper (Boltz-2 16.5 s,
Boltzina 2.3 s, Nesso-1 ~1 s), with roughly 2x headroom:

    boltz2    1,000 lig/shard  ~4.6 h    400 tasks
    boltzina  2,000 lig/shard  ~1.3 h    200 tasks
    nesso     5,000 lig/shard  ~1.4 h     80 tasks
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from affbench.metrics import BENCH_AIDS  # noqa: E402

SHARD_SIZE = {"boltz2": 1000, "boltzina": 2000, "nesso": 5000}
# Per-ligand seconds reported in Boltzina Table/sec. 3.2, used only for planning.
SEC_PER_LIG = {"boltz2": 16.5, "boltzina": 2.3, "nesso": 1.0}
# TSUBAME billing coefficient of the resource type each model uses.
RESOURCE = {"boltz2": ("gpu_1", 0.20), "boltzina": ("node_q", 0.25), "nesso": ("gpu_1", 0.20)}
POINT_JPY = 62.5  # ~1,000 JPY per 16 node-hours


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(SHARD_SIZE))
    ap.add_argument("--testset", default=str(REPO / "data" / "testset"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard-size", type=int, default=None)
    ap.add_argument("--aid", action="append")
    args = ap.parse_args()

    size = args.shard_size or SHARD_SIZE[args.model]
    aids = args.aid or list(BENCH_AIDS)
    ts_dir = Path(args.testset)

    rows = []
    for aid in aids:
        p = ts_dir / f"AID{aid}.parquet"
        if not p.exists():
            raise SystemExit(f"missing {p}; run scripts/build_testset.py first")
        n = len(pd.read_parquet(p, columns=["CID"]))
        for start in range(0, n, size):
            rows.append((aid, start, min(size, n - start)))

    out = Path(args.out or REPO / "plans" / f"{args.model}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{a} {s} {c}\n" for a, s, c in rows))

    n_lig = sum(c for _, _, c in rows)
    hours = n_lig * SEC_PER_LIG[args.model] / 3600
    rtype, coeff = RESOURCE[args.model]
    cost = hours * coeff * POINT_JPY
    per_task_h = size * SEC_PER_LIG[args.model] / 3600

    print(f"model      : {args.model}")
    print(f"plan       : {out}")
    print(f"tasks      : {len(rows)}  ({size} ligands each, ~{per_task_h:.1f} h/task)")
    print(f"ligands    : {n_lig:,}")
    print(f"resource   : {rtype} (coeff {coeff})")
    print(f"est. compute: {hours:,.0f} {rtype}-hours  ~= {cost:,.0f} JPY")
    return 0


if __name__ == "__main__":
    sys.exit(main())
