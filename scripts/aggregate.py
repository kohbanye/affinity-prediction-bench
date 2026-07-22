"""Collect per-shard Parquet results and score them.

Reads results/<model>/AID*_s*.parquet, checks coverage against the test set,
and writes:

    results/predictions.parquet   one row per (model, assay, compound)
    results/per_assay.csv         per-assay metrics for every model
    results/summary.csv           the unweighted macro-averages Boltz-2 reports
    results/speed.csv             per-shard wall-clock -> seconds per ligand

Coverage is reported rather than silently ignored: Boltzina legitimately loses
ligands that AutoDock Vina cannot pose (arsenic/boron, or a >5 min timeout), and
that loss is part of the result, not an error to hide.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from affbench.metrics import BENCH_AIDS, evaluate  # noqa: E402

MODEL_LABEL = {"boltz2": "Boltz-2", "boltzina": "Boltzina", "nesso": "Nesso-1"}
SCORE_COL = "affinity_probability_binary"


def load_model(model: str, results_root: Path) -> pd.DataFrame | None:
    d = results_root / model
    shards = sorted(d.glob("AID*_s*.parquet"))
    if not shards:
        return None
    df = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    df["model_key"] = model
    df["model"] = MODEL_LABEL[model]
    # A CID can only appear once per assay; guard against a shard being counted
    # twice after a rerun.
    df = df.drop_duplicates(subset=["aid", "CID"], keep="last")
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--testset", default=str(REPO / "data" / "testset"))
    ap.add_argument("--model", action="append")
    args = ap.parse_args()

    results_root = Path(args.results)
    models = args.model or list(MODEL_LABEL)

    ts = pd.read_parquet(Path(args.testset) / "testset.parquet")
    expected = ts.groupby("aid").size()

    frames = []
    print(f"{'model':<10} {'assay':>8} {'done':>7} {'expect':>7} {'cover':>7} {'ok':>7} {'fail':>6}")
    for m in models:
        df = load_model(m, results_root)
        if df is None:
            print(f"{MODEL_LABEL[m]:<10} (no shards yet)")
            continue
        for aid in BENCH_AIDS:
            g = df[df["aid"] == aid]
            if g.empty:
                continue
            exp = int(expected.get(aid, 0))
            n_ok = int(g["ok"].sum())
            print(f"{MODEL_LABEL[m]:<10} {aid:>8} {len(g):>7,} {exp:>7,} "
                  f"{len(g) / exp * 100 if exp else 0:>6.1f}% {n_ok:>7,} {len(g) - n_ok:>6,}")
        frames.append(df)

    if not frames:
        print("\nnothing to aggregate yet")
        return 1

    allpred = pd.concat(frames, ignore_index=True)
    results_root.mkdir(parents=True, exist_ok=True)
    allpred.to_parquet(results_root / "predictions.parquet", index=False)

    # --- accuracy ----------------------------------------------------------
    per_assay, summary = [], []
    for m, g in allpred.groupby("model_key"):
        scored = g[g["ok"]].dropna(subset=[SCORE_COL])
        if scored.empty:
            continue
        res = evaluate(scored, score_col=SCORE_COL, label_col="active", assay_col="aid")
        pa = res.per_assay.reset_index()
        pa.insert(0, "model", MODEL_LABEL[m])
        per_assay.append(pa)
        row = {"model": MODEL_LABEL[m], **res.aggregate}
        summary.append(row)

    per_assay_df = pd.concat(per_assay, ignore_index=True)
    summary_df = pd.DataFrame(summary)
    per_assay_df.to_csv(results_root / "per_assay.csv", index=False)
    summary_df.to_csv(results_root / "summary.csv", index=False)

    # --- speed -------------------------------------------------------------
    # One row per shard: wall-clock over that shard divided by its ligand count.
    speed = (
        allpred.groupby(["model", "aid", "shard"])
        .agg(n=("CID", "size"),
             wall_seconds=("wall_seconds", "first"),
             seconds_per_ligand=("seconds_per_ligand", "first"))
        .reset_index()
    )
    speed.to_csv(results_root / "speed.csv", index=False)

    print("\n--- summary (unweighted macro-average across assays) ---")
    cols = ["model", "n_assays", "n_total", "AP", "EF@0.5%", "EF@1.0%",
            "EF@2.0%", "EF@5.0%", "AUROC", "AUROC_global"]
    cols = [c for c in cols if c in summary_df.columns]
    print(summary_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n--- speed (median s/ligand over shards) ---")
    print(speed.groupby("model")["seconds_per_ligand"].median().to_string())

    print(f"\nwrote {results_root}/{{predictions.parquet,per_assay.csv,summary.csv,speed.csv}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
