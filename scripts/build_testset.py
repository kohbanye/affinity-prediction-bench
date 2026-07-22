"""Build the 8-assay MF-PCBA screening test set.

PAINS filter -> random sample to 50,000 -> deduplicate, per assay. See
affbench/dataset.py for the protocol and where it is inferred rather than
documented, and the README for why the active definition matters.

Usage:
    uv run python scripts/build_testset.py [--processes N] [--aid AID ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from affbench.dataset import DEFAULT_SEED, TARGET_SIZE, build_all  # noqa: E402
from affbench.metrics import BENCH_AIDS, BOLTZINA_TABLE1  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default=str(REPO / "data" / "mfpcba_raw"))
    ap.add_argument("--out-dir", default=str(REPO / "data" / "testset"))
    ap.add_argument("--target-size", type=int, default=TARGET_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--aid", action="append")
    args = ap.parse_args()

    aids = args.aid or list(BENCH_AIDS)
    combined, provs = build_all(
        aids,
        Path(args.raw_root),
        Path(args.out_dir),
        target_size=args.target_size,
        seed=args.seed,
        processes=args.processes,
    )

    print(f"\ntotal {len(combined):,} rows, {int(combined['active'].sum()):,} actives")

    # Boltzina published per-assay counts for their reconstruction of the same
    # benchmark. We do not expect a match (their active definition is more
    # permissive - see README), but the comparison makes the gap explicit rather
    # than leaving it to be discovered during analysis.
    print("\n--- ours vs Boltzina Table 1 ---")
    print(f"{'AID':>8} {'n':>7} {'act':>6} {'rate%':>7}   {'act(B)':>7} {'rate%(B)':>9}  ratio")
    for aid in aids:
        p = provs[aid]
        b = BOLTZINA_TABLE1.get(aid)
        if not b:
            continue
        bn = b["active"] + b["inactive"]
        brate = b["active"] / bn * 100
        rate = p["hit_rate"] * 100
        ratio = brate / rate if rate else float("nan")
        print(f"{aid:>8} {p['n_final']:>7,} {p['n_final_active']:>6} {rate:>7.3f}"
              f"   {b['active']:>7} {brate:>9.3f}  {ratio:>5.2f}x")

    print(f"\nwrote {args.out_dir}/testset.parquet and provenance.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
