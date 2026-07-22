"""Helpers shared by the Boltz-2 and Nesso-1 adapters.

Both models consume the same YAML schema (Nesso-1 deliberately mirrors Boltz-2's)
and both emit an affinity JSON per record, so YAML generation and result
collection are shared; only the MSA/ESM handling and the CLI invocation differ.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pandas as pd

from . import AFFINITY_FIELDS


def record_id(cid: int | str) -> str:
    """Stable join key between a YAML filename and its output directory."""
    return f"lig{int(cid)}"


def write_yaml(
    path: Path,
    sequence: str,
    smiles: str,
    *,
    msa: str | None = None,
    esm: str | None = None,
    protein_id: str = "A",
    ligand_id: str = "B",
) -> None:
    """Write a single-protein / single-ligand affinity YAML.

    SMILES are single-quoted with internal quotes doubled: PubChem SMILES contain
    backslashes (E/Z bonds) and square brackets, which YAML would otherwise
    mangle in double-quoted or bare scalars.
    """
    smi = smiles.replace("'", "''")
    lines = ["version: 1", "sequences:", "  - protein:", f"      id: {protein_id}",
             f"      sequence: {sequence}"]
    if msa:
        lines.append(f"      msa: {msa}")
    if esm:
        lines.append(f"      esm: {esm}")
    lines += [
        "  - ligand:",
        f"      id: {ligand_id}",
        f"      smiles: '{smi}'",
        "properties:",
        "  - affinity:",
        f"      binder: {ligand_id}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_inputs(
    ligands: pd.DataFrame,
    in_dir: Path,
    sequence: str,
    *,
    msa: str | None = None,
    esm: str | None = None,
) -> dict[str, int]:
    """Materialise one YAML per ligand. Returns record_id -> CID."""
    in_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, int] = {}
    for cid, smi in zip(ligands["CID"], ligands["canonical_smiles"], strict=True):
        rid = record_id(cid)
        write_yaml(in_dir / f"{rid}.yaml", sequence, smi, msa=msa, esm=esm)
        mapping[rid] = int(cid)
    return mapping


def collect_affinity(
    pred_dir: Path,
    mapping: dict[str, int],
    *,
    filename: str = "affinity.json",
) -> pd.DataFrame:
    """Gather per-record affinity JSONs into one frame.

    `filename` is "affinity.json" for Nesso-1 and "affinity_{record_id}.json" for
    Boltz-2 (pass the literal "{rid}" placeholder for the latter).
    """
    rows = []
    for rid, cid in mapping.items():
        fn = filename.format(rid=rid)
        p = pred_dir / rid / fn
        row: dict = {"CID": cid, "record_id": rid, "ok": False}
        if p.exists():
            try:
                d = json.loads(p.read_text())
                for f in AFFINITY_FIELDS:
                    row[f] = d.get(f)
                # Nesso-1 also reports interface distogram entropy; keep it as a
                # confidence signal when present.
                for extra in ("entropy_crop_pl", "affinity_logits_binary"):
                    if extra in d:
                        row[extra] = d[extra]
                row["ok"] = row.get("affinity_probability_binary") is not None
            except json.JSONDecodeError:
                pass
        if not row["ok"]:
            for f in AFFINITY_FIELDS:
                row.setdefault(f, None)
        rows.append(row)
    return pd.DataFrame(rows)


def run_cli(cmd: list[str], log: Path, env: dict | None = None, cwd: Path | None = None) -> tuple[int, float]:
    """Run a model CLI, tee-ing stdout/stderr to `log`. Returns (rc, seconds)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log.open("w") as fh:
        fh.write("$ " + " ".join(map(str, cmd)) + "\n\n")
        fh.flush()
        proc = subprocess.run(
            [str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=cwd
        )
    return proc.returncode, time.perf_counter() - t0
