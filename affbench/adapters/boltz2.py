"""Boltz-2 adapter.

Run settings are the CLI defaults, which is what the paper describes as "default
settings" and which we verified match Appendix B.5.1 exactly:

    recycling_steps        = 5     (hardcoded for the affinity pass in main.py)
    sampling_steps         = 200   (--sampling_steps_affinity default)
    diffusion_samples      = 5     (--diffusion_samples_affinity default)
    affinity_mw_correction = off   (regression-head only; irrelevant to ranking)
    steering / potentials  = off   (disabled for the affinity pass)

The MSA is computed once per target and referenced from every ligand YAML, so the
50,000 ligands of an assay share a single alignment instead of recomputing it.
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
    boltz_bin: str | None = None,
    cache: str | None = None,
    num_workers: int = 4,
    keep_outputs: bool = False,
) -> pd.DataFrame:
    boltz_bin = boltz_bin or os.environ.get("BOLTZ_BIN", "boltz")
    cache = cache or os.environ.get("BOLTZ_CACHE", str(Path.home() / ".boltz"))

    workdir.mkdir(parents=True, exist_ok=True)
    in_dir = workdir / "in"
    out_dir = workdir / "out"

    msa = target.get("msa_path")
    if not msa:
        raise ValueError(
            f"target {target.get('aid')} has no msa_path; run scripts/prepare_targets.py first"
        )

    mapping = write_inputs(ligands, in_dir, target["sequence"], msa=msa)

    cmd = [
        boltz_bin, "predict", in_dir,
        "--out_dir", out_dir,
        "--cache", cache,
        "--devices", "1",
        "--accelerator", "gpu",
        "--num_workers", str(num_workers),
        "--output_format", "mmcif",
        # Structure-pass knobs; the affinity pass re-predicts internally with its
        # own hardcoded settings, so these only affect the (unused) structure
        # output. Keep them minimal to avoid paying for structures we discard.
        "--diffusion_samples", "1",
        "--override",
    ]

    rc, secs = run_cli(cmd, workdir / "boltz2.log")

    pred_dir = out_dir / f"boltz_results_{in_dir.stem}" / "predictions"
    df = collect_affinity(pred_dir, mapping, filename="affinity_{rid}.json")
    df["model"] = "Boltz-2"
    df["shard_seconds"] = secs
    df["shard_rc"] = rc

    if not keep_outputs:
        shutil.rmtree(in_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
    return df
