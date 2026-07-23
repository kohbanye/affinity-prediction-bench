"""Build the consolidated `ccd.pkl` that Boltzina expects in the Boltz cache.

Boltzina's `Boltzina._load_ccd()` reads a single `ccd.pkl` ({comp_id: RDKit Mol})
from the Boltz cache dir and uses it as the standard-component dictionary when it
parses a docked protein-ligand complex (`parse_mmcif(mols=ccd, moldir=...)`). The
ligand itself comes from the per-ligand `moldir`; `ccd.pkl` supplies the receptor's
polymer residues.

Newer Boltz-2 caches ship the CCD as a *directory* of per-component pickles
(`mols/ALA.pkl`, `mols/PRO.pkl`, ...) loaded on demand, and no longer write the
consolidated `ccd.pkl`. With `ccd.pkl` absent, `_load_ccd()` silently returns `{}`,
so every receptor residue misses the in-memory dict, falls through to
`load_molecules(per_ligand_moldir, ["PRO"])`, and dies with

    parse_mmcif error ...: CCD component PRO not found!

leaving the shard with 0 scored ligands even though docking and the maxit CIF
conversion both succeeded.

We rebuild `ccd.pkl` from the per-component pickles already in `mols/`, restricted
to Boltz's standard biopolymer `tokens` (the 20 canonical amino acids + UNK +
RNA/DNA). Boltz-2 only ever predicts these standard residues for a receptor, so
this is sufficient for all targets; the ligand is always resolved from its own
per-ligand moldir. Small (~tens of components), fast to load once per shard, and
one file rather than 45k -- inode-friendly on the group filesystem.

Usage:
    $BOLTZINA_PY scripts/build_ccd_cache.py [--cache DIR] [--force]
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.environ.get("BOLTZ_CACHE"),
                    help="Boltz cache dir (defaults to $BOLTZ_CACHE)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not args.cache:
        ap.error("no cache dir: pass --cache or set BOLTZ_CACHE")
    cache = Path(args.cache)
    moldir = cache / "mols"
    out = cache / "ccd.pkl"

    if not moldir.is_dir():
        ap.error(f"{moldir} does not exist; is BOLTZ_CACHE populated?")
    if out.exists() and not args.force:
        print(f"{out} already exists ({out.stat().st_size:,} bytes); use --force to rebuild")
        return 0

    # RDKit strips atom/bond/mol properties when pickling unless this is set.
    # Boltz's mols/*.pkl carry per-atom "name"/"leaving_atom" props that
    # parse_mmcif reads (atom.GetProp("name")); without AllProps the round-trip
    # through pickle.dump drops them and parsing dies with KeyError: 'name'.
    from rdkit import Chem  # noqa: E402

    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

    # Boltz's standard biopolymer components. Import from the installed boltz so
    # the set tracks the model version rather than a hardcoded copy.
    from boltz.data import const  # noqa: E402

    wanted = [t for t in const.tokens if (moldir / f"{t}.pkl").exists()]
    missing_std = [t for t in const.canonical_tokens if not (moldir / f"{t}.pkl").exists()]
    if missing_std:
        # Canonical amino acids must all be present, or receptors won't parse.
        raise RuntimeError(f"canonical components missing from {moldir}: {missing_std}")

    ccd = {}
    for name in wanted:
        with (moldir / f"{name}.pkl").open("rb") as f:
            ccd[name] = pickle.load(f)

    tmp = out.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        pickle.dump(ccd, f)
    tmp.replace(out)

    print(f"wrote {out} with {len(ccd)} components: {sorted(ccd)}")
    print(f"size: {out.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
