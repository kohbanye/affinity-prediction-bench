"""Prepare the per-target assets every model run depends on.

For each of the 8 assays this produces, once:

  1. an MSA  -- computed via the MMseqs2 server and then referenced by all 50,000
     ligand YAMLs of that assay, so Boltz-2 aligns the target once, not 50,000
     times;
  2. a Boltz-2 predicted holo complex (target sequence + reference ligand), which
     is the receptor Boltzina docks into;
  3. the docking grid centre, taken as the centroid of the predicted holo ligand.

This mirrors Boltzina sec. 2.3: "Docking was performed using one protein-ligand
complex structure predicted by Boltz-2 as a reference structure for each target.
For the six assays where clear known complex structures existed in the PDB
database, those ligands were used; for the remaining two assays, the most potent
ligand among MF-PCBA binders was used as input to predict holo structures ...
the centroid of the holo ligand was used as the grid center."

Results are merged back into data/targets/targets.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from affbench.adapters.common import write_yaml  # noqa: E402
from affbench.dataset import AID_TO_DR, raw_dir_for  # noqa: E402

TARGET_DIR = REPO / "data" / "targets"


def most_potent_binder(aid: str, raw_root: Path) -> tuple[str, float]:
    """SMILES of the most potent confirmed binder in the MF-PCBA DR data.

    MF-PCBA's `DR` column is already potency-oriented (pXC50 / pAC50 / -log XC50),
    so larger is more potent regardless of which transform the assay used.
    """
    d = raw_dir_for(aid, raw_root)
    src = d / ("DR.csv" if AID_TO_DR[aid] else "SD.csv")
    df = pd.read_csv(src)
    df = df[df["Activity"].astype(str).str.strip() == "Active"]
    df = df.dropna(subset=["DR", "neut-smiles"])
    if df.empty:
        raise RuntimeError(f"AID {aid}: no confirmed actives with a DR value in {src}")
    best = df.loc[df["DR"].idxmax()]
    return str(best["neut-smiles"]), float(best["DR"])


def ligand_centroid(cif: Path, chain: str = "B") -> list[float]:
    """Centroid of the ligand chain's atoms in a predicted mmCIF."""
    xs, ys, zs = [], [], []
    header: list[str] = []
    in_loop = False
    for line in cif.read_text().splitlines():
        s = line.strip()
        if s.startswith("_atom_site."):
            header.append(s.split(".", 1)[1])
            in_loop = True
            continue
        if in_loop:
            if s.startswith("#") or s.startswith("loop_") or not s:
                if xs:
                    break
                in_loop = False
                header = []
                continue
            parts = s.split()
            if len(parts) < len(header):
                continue
            rec = dict(zip(header, parts, strict=False))
            # auth_asym_id is the chain as labelled in the input YAML, so chain
            # "B" is exactly the ligand we asked Boltz-2 to cofold.
            ch = rec.get("auth_asym_id") or rec.get("label_asym_id")
            if ch != chain:
                continue
            try:
                xs.append(float(rec["Cartn_x"]))
                ys.append(float(rec["Cartn_y"]))
                zs.append(float(rec["Cartn_z"]))
            except (KeyError, ValueError):
                continue
    if not xs:
        raise RuntimeError(f"no atoms for chain {chain} in {cif}")
    return [float(np.mean(xs)), float(np.mean(ys)), float(np.mean(zs))]


def prepare_one(
    aid: str,
    rec: dict,
    *,
    boltz_bin: str,
    cache: str,
    raw_root: Path,
    work_root: Path,
    force: bool = False,
) -> dict:
    tdir = TARGET_DIR / aid
    tdir.mkdir(parents=True, exist_ok=True)

    # 1. reference ligand
    smi = rec.get("reference_ligand_smiles")
    if not smi:
        smi, potency = most_potent_binder(aid, raw_root)
        rec["reference_ligand_smiles"] = smi
        rec["reference_ligand_source"] = f"most potent MF-PCBA binder (DR={potency:.2f})"
        print(f"  reference ligand from MF-PCBA (DR={potency:.2f}): {smi[:60]}")

    # 2. Boltz-2 cofold of target + reference ligand (also produces the MSA)
    work = work_root / f"target_{aid}"
    results = work / f"boltz_results_{aid}"
    done = results / "predictions" / aid / f"{aid}_model_0.cif"

    if force or not done.exists():
        work.mkdir(parents=True, exist_ok=True)
        yml = work / f"{aid}.yaml"
        write_yaml(yml, rec["sequence"], smi)
        cmd = [
            boltz_bin, "predict", str(yml),
            "--out_dir", str(work),
            "--cache", cache,
            "--use_msa_server",
            "--devices", "1",
            "--accelerator", "gpu",
            "--output_format", "mmcif",
            "--override",
        ]
        print(f"  $ {' '.join(cmd)}", flush=True)
        log = tdir / "prepare.log"
        with log.open("w") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not done.exists():
            raise RuntimeError(f"AID {aid}: boltz predict failed (rc={rc}); see {log}")

    # 3. persist MSA + holo structure next to the target definition.
    #    The server-generated MSA lands inside boltz_results_<stem>/msa/, not in
    #    the --out_dir root.
    msa_dir = results / "msa"
    msa_src = msa_dir / f"{aid}_0.csv"
    if not msa_src.exists():
        cands = sorted(msa_dir.glob(f"{aid}*.csv")) if msa_dir.is_dir() else []
        if not cands:
            raise RuntimeError(f"AID {aid}: no MSA produced under {msa_dir}")
        msa_src = cands[0]
    msa_dst = tdir / "msa.csv"
    shutil.copyfile(msa_src, msa_dst)

    holo_dst = tdir / "holo.cif"
    shutil.copyfile(done, holo_dst)

    center = ligand_centroid(holo_dst, chain="B")

    rec["msa_path"] = str(msa_dst)
    rec["holo_cif"] = str(holo_dst)
    rec["boltz_work_dir"] = str(results)
    rec["grid_center"] = center
    rec["n_msa_rows"] = sum(1 for _ in msa_dst.open()) - 1
    print(f"  MSA {rec['n_msa_rows']} rows | grid center "
          f"({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aid", action="append")
    ap.add_argument("--raw-root", default=str(REPO / "data" / "mfpcba_raw"))
    ap.add_argument("--work-root", default=str(REPO / "data" / "targets" / "_work"))
    ap.add_argument("--boltz-bin", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import os

    boltz_bin = args.boltz_bin or os.environ.get("BOLTZ_BIN", "boltz")
    cache = args.cache or os.environ.get("BOLTZ_CACHE", str(Path.home() / ".boltz"))

    path = TARGET_DIR / "targets.json"
    targets = json.loads(path.read_text())
    aids = args.aid or list(targets)

    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    failed = []
    for aid in aids:
        print(f"=== AID {aid} ({targets[aid]['label']}) ===", flush=True)
        try:
            targets[aid] = prepare_one(
                aid, targets[aid],
                boltz_bin=boltz_bin, cache=cache,
                raw_root=Path(args.raw_root), work_root=work_root,
                force=args.force,
            )
            path.write_text(json.dumps(targets, indent=2))  # checkpoint each target
        except Exception as e:
            print(f"!!! AID {aid} FAILED: {e}", flush=True)
            failed.append(aid)

    print(f"\nwrote {path}")
    if failed:
        print(f"FAILED: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
