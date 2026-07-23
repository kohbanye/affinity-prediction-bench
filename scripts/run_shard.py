"""Run one model over one shard of one assay.

This is the unit of work for a TSUBAME array job: `$SGE_TASK_ID` picks a row from
a shard plan (scripts/make_plan.py) and this script executes it.

All per-ligand artefacts -- YAML inputs, per-record output directories, docked
poses -- are written under $T4TMPDIR, the node-local SSD that is wiped when the
job ends. Only one Parquet per shard is written back to the shared filesystem.
The full benchmark is 400,000 ligands x 3 models; keeping those intermediates on
Lustre would cost millions of inodes on a filesystem that has ~50M left.

Usage:
    run_shard.py --model boltz2 --aid 2097 --start 0 --count 1000 \
                 --out-root results/boltz2
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from affbench.adapters import boltz2, boltzina, nesso  # noqa: E402

ADAPTERS = {"boltz2": boltz2, "boltzina": boltzina, "nesso": nesso}


def scratch_root() -> Path:
    """Node-local scratch. Never /tmp (forbidden) and never $HOME (quota-limited).

    T4TMPDIR is the node-local SSD wiped at job end and is what we want. TMPDIR is
    also honoured, but the TSUBAME login profile conventionally sets it to
    $HOME/tmpdir -- and $HOME is a tiny, shared, easily-filled quota. So any
    candidate that resolves under $HOME is rejected and we fall back to a scratch
    dir on the group filesystem, keeping every intermediate off $HOME regardless
    of how the environment was set up.
    """
    home = Path(os.environ.get("HOME", "/home")).resolve()
    for var in ("T4TMPDIR", "TMPDIR"):
        v = os.environ.get(var)
        if not v:
            continue
        p = Path(v)
        if not p.is_dir():
            continue
        if home in p.resolve().parents or p.resolve() == home:
            continue  # under $HOME -> skip; the docstring promise is enforced here
        return p
    fallback = Path(os.environ.get("AFFBENCH_CACHE", "/gs/bs/tga-ohuelab/sakano/cache/affbench")) / "tmp"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--aid", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--testset", default=str(REPO / "data" / "testset"))
    ap.add_argument("--targets", default=str(REPO / "data" / "targets" / "targets.json"))
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--keep-outputs", action="store_true",
                    help="keep model intermediates (debugging only; inode-heavy)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    shard_id = args.start // args.count if args.count else 0
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / f"AID{args.aid}_s{shard_id:05d}.parquet"

    if out_path.exists() and not args.overwrite:
        print(f"[skip] {out_path} exists")
        return 0

    # --- inputs -------------------------------------------------------------
    ts = pd.read_parquet(Path(args.testset) / f"AID{args.aid}.parquet")
    shard = ts.iloc[args.start : args.start + args.count].copy()
    if shard.empty:
        print(f"[skip] empty shard start={args.start} count={args.count} (assay has {len(ts)})")
        return 0

    targets = json.loads(Path(args.targets).read_text())
    target = targets[args.aid]
    target["aid"] = args.aid

    # --- run ----------------------------------------------------------------
    work = scratch_root() / f"affbench_{args.model}_{args.aid}_{shard_id:05d}"
    work.mkdir(parents=True, exist_ok=True)

    kw: dict = {"keep_outputs": args.keep_outputs}
    if args.num_workers is not None:
        kw["num_workers"] = args.num_workers

    t0 = time.perf_counter()
    print(f"[run] {args.model} AID{args.aid} shard {shard_id} "
          f"({len(shard)} ligands) on {socket.gethostname()}", flush=True)
    try:
        df = ADAPTERS[args.model].run(shard, target, work, **kw)
    except Exception as e:
        print(f"[fail] {e}", flush=True)
        raise
    finally:
        # Always remove the shard's scratch tree. On T4TMPDIR this is redundant
        # (the node wipes it at job end), but on the group-FS fallback it is what
        # stops abandoned intermediates from piling up inodes across thousands of
        # shards. --keep-outputs opts out for debugging.
        if not args.keep_outputs:
            import shutil
            shutil.rmtree(work, ignore_errors=True)
    wall = time.perf_counter() - t0

    # --- annotate + persist -------------------------------------------------
    df["aid"] = args.aid
    df["shard"] = shard_id
    df["shard_start"] = args.start
    df["n_in_shard"] = len(shard)
    df["wall_seconds"] = wall
    df["seconds_per_ligand"] = wall / len(shard)
    df["host"] = socket.gethostname()

    # Carry the ground truth alongside the prediction so each shard is
    # self-contained and evaluation never needs a re-join against the test set.
    df = df.merge(
        shard[["CID", "active", "heavy_atoms", "mol_weight"]], on="CID", how="left"
    )

    tmp = out_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out_path)  # atomic: a partial file must never look complete

    n_ok = int(df["ok"].sum())
    print(f"[done] {n_ok}/{len(df)} ok in {wall / 60:.1f} min "
          f"({wall / len(shard):.2f} s/ligand) -> {out_path}", flush=True)
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
