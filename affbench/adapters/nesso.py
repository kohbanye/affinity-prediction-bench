"""Nesso-1 adapter.

Nesso-1 deliberately mirrors Boltz-2's input YAML and affinity-JSON schema, so
this adapter differs from the Boltz-2 one mainly in what it does *not* need: no
MSA. Nesso-1 conditions on ESM-2 embeddings instead, which are computed once per
unique sequence and cached, so an assay's 50,000 ligands pay that cost once.

Defaults are the CLI defaults, which the technical report describes as the
evaluated configuration:

    recycling_steps           = 5
    precision                 = bf16-mixed
    refine_protein_inference  = on   (two-stage pocket cropping, "nesso-pocket")
    affinity_protein_cutoff   = 15 A
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd

from .common import collect_affinity, run_cli, write_inputs


def run(
    ligands: pd.DataFrame,
    target: dict,
    workdir: Path,
    *,
    nesso_bin: str | None = None,
    num_workers: int = 2,
    no_kernels: bool = False,
    keep_outputs: bool = False,
) -> pd.DataFrame:
    nesso_bin = nesso_bin or os.environ.get("NESSO_BIN", "nesso")

    workdir.mkdir(parents=True, exist_ok=True)
    in_dir = workdir / "in"
    out_dir = workdir / "out"

    # `esm_path` is optional: without it Nesso-1 computes and caches the
    # embedding on first use, which is equivalent but repeats the work in every
    # shard. Precomputing once per target keeps shards cheap.
    mapping = write_inputs(
        ligands, in_dir, target["sequence"], esm=target.get("esm_path")
    )

    cmd = [
        nesso_bin, "predict", in_dir,
        "--out_dir", out_dir,
        "--accelerator", "gpu",
        "--devices", "1",
        "--num_workers", str(num_workers),
        "--override",
    ]
    if no_kernels:
        cmd.append("--no_kernels")

    rc, secs = run_cli(cmd, workdir / "nesso.log")

    df = collect_affinity(out_dir / "predictions", mapping, filename="affinity.json")
    df["model"] = "Nesso-1"
    df["shard_seconds"] = secs
    df["shard_rc"] = rc

    if not keep_outputs:
        shutil.rmtree(in_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
    return df
