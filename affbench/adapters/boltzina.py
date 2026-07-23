"""Boltzina adapter.

Boltzina replaces Boltz-2's structure module with AutoDock Vina poses: it docks
each ligand into a fixed grid and feeds the best pose straight to Boltz-2's
affinity module. That means, unlike the other two models, it needs a receptor and
a pocket.

Per the paper (sec. 2.3), the receptor is *not* a crystal structure: for each
target one protein-ligand complex is predicted with Boltz-2 using a reference
ligand, and the grid centre is the centroid of that predicted holo ligand. Both
are prepared once per target by scripts/prepare_targets.py; this adapter consumes
them via `target["boltz_work_dir"]` and `target["grid_center"]`.

Docking settings follow the paper: grid box 20 A, exhaustiveness 8 (Vina's
default), best pose only.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd

from .common import record_id, run_cli


def run(
    ligands: pd.DataFrame,
    target: dict,
    workdir: Path,
    *,
    boltzina_bin: str | None = None,
    num_workers: int = 48,
    batch_size: int = 8,
    grid_size: float = 20.0,
    recycling_steps: int | None = None,
    keep_outputs: bool = False,
) -> pd.DataFrame:
    boltzina_bin = boltzina_bin or os.environ.get("BOLTZINA_BIN", "boltzina")

    workdir.mkdir(parents=True, exist_ok=True)
    out_dir = workdir / "out"

    work_dir = target.get("boltz_work_dir")
    center = target.get("grid_center")
    if not work_dir or not center:
        raise ValueError(
            f"target {target.get('aid')} lacks boltz_work_dir/grid_center; "
            "run scripts/prepare_targets.py first"
        )

    # Boltzina keys its results by the ligand name in the .smi file, so use the
    # same record_id the other adapters use as the join key back to CID.
    smi = workdir / "ligands.smi"
    mapping: dict[str, int] = {}
    with smi.open("w") as fh:
        for cid, s in zip(ligands["CID"], ligands["canonical_smiles"], strict=True):
            rid = record_id(cid)
            mapping[rid] = int(cid)
            fh.write(f"{s}\t{rid}\n")

    cmd = [
        boltzina_bin, "run", smi,
        "--work-dir", work_dir,
        "--output-dir", out_dir,
        "--grid-center", ",".join(f"{c:.3f}" for c in center),
        "--grid-size", str(grid_size),
        "--num-workers", str(num_workers),
        "--batch-size", str(batch_size),
    ]
    if recycling_steps is not None:
        cmd += ["--recycling-steps", str(recycling_steps)]

    rc, secs = run_cli(cmd, workdir / "boltzina.log")

    # Boltzina writes results.csv; tolerate the alternate name used by the
    # library entry point.
    csv = out_dir / "results.csv"
    if not csv.exists():
        csv = out_dir / "boltzina_results.csv"

    if csv.exists():
        res = pd.read_csv(csv)
        # Boltzina's `ligand_name` is the full path to the prepared input PDB
        # (".../input_pdbs/lig190.pdb"), not the bare record id. Recover the
        # record id from the filename stem before joining back to CID -- mapping
        # the raw path would miss every ligand, leaving df with NaN CIDs and
        # making the "missing" padding below re-add all of them as duplicates.
        res["record_id"] = res["ligand_name"].map(lambda p: Path(str(p)).stem)
        # One row per pose; keep the best-ranked pose per ligand (the paper
        # evaluates only Vina's top pose for the main comparison).
        if "docking_rank" in res.columns:
            res = res.sort_values("docking_rank").drop_duplicates("record_id", keep="first")
        res["CID"] = res["record_id"].map(mapping)
        keep = [
            c for c in [
                "CID", "record_id", "docking_score",
                "affinity_pred_value", "affinity_probability_binary",
            ] if c in res.columns
        ]
        df = res[keep].copy()
        df["ok"] = df["affinity_probability_binary"].notna()
    else:
        df = pd.DataFrame(columns=["CID", "record_id", "affinity_probability_binary", "ok"])

    # Ligands Vina could not pose (arsenic/boron, or a >5 min timeout) never
    # appear in results.csv. Re-add them as explicit failures so the shard's row
    # count always matches its input and the loss is visible downstream.
    missing = set(mapping.values()) - set(df["CID"].dropna().astype(int))
    if missing:
        pad = pd.DataFrame({"CID": sorted(missing)})
        pad["record_id"] = pad["CID"].map(record_id)
        pad["affinity_probability_binary"] = None
        pad["affinity_pred_value"] = None
        pad["ok"] = False
        df = pd.concat([df, pad], ignore_index=True)

    df["model"] = "Boltzina"
    df["shard_seconds"] = secs
    df["shard_rc"] = rc

    if not keep_outputs:
        shutil.rmtree(out_dir, ignore_errors=True)
        smi.unlink(missing_ok=True)
    return df
