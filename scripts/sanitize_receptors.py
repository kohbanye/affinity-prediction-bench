"""Pre-generate and validate the receptor PDB that Boltzina/Meeko dock into.

Boltzina docks into a Boltz-2-*predicted* holo structure (prepare_targets.py step
2). At run time Boltzina extracts a protein-only PDB from that prediction and hands
it to Meeko's `mk_prepare_receptor.py` to build the receptor PDBQT. Meeko perceives
inter-residue bonds by distance, so a predicted structure with a steric clash
between two non-adjacent residues makes Meeko raise

    matched with excess inter-residue bond(s): A:4
    RuntimeError: Expected 2 paddings for (A:4, A:216) with bonds [(21, 1)] ...

and the whole shard fails before a single ligand is scored. Of the 8 targets only
AID2097 hits this: its predicted structure places the ARG4 guanidinium (a
disordered N-terminal tail residue, pLDDT ~52) 1.44 A from the TYR216 backbone O
(pLDDT ~87), ~13 A from the grid centre and thus outside the 20 A docking box.

Because Boltzina's `extract_receptor_pdb` returns a pre-existing `_protein.pdb`
untouched if one is already there, we can fix this once, up front: extract the
receptor exactly as Boltzina would, validate it through Meeko, and -- only if Meeko
rejects it -- trim the disordered *terminal* residues involved in the spurious
bond, then re-validate. Interior residues are never trimmed (that would leave a gap
in the chain); if trimming the terminal partners does not clear the error we raise
rather than silently ship a broken or altered receptor. What was trimmed is
recorded in targets.json under `receptor_sanitize`.

Runs under the Boltzina interpreter (BOLTZINA_PY), which is the only env with both
`boltzina` and `meeko` installed:

    $BOLTZINA_PY scripts/sanitize_receptors.py [--aid AID ...] [--window N] [--force]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TARGET_DIR = REPO / "data" / "targets"

# Residue is considered a disordered "terminal tail" (safe to trim) if it lies
# within this many residues of a chain terminus. Boltz predictions routinely have
# a few low-confidence flapping residues at each terminus; 8 covers them without
# reaching into the folded core.
DEFAULT_WINDOW = 8

# chain:resnum tokens, e.g. "A:4" or "(A:4, A:216)".
_RES_TOKEN = re.compile(r"\b([A-Za-z0-9]):(-?\d+)\b")
# Lines Meeko emits about the offending bond(s).
_ERR_MARKERS = ("excess inter-residue bond", "paddings for")


def mk_prepare_bin() -> str:
    """Meeko's receptor-prep script, resolved next to the Boltzina CLI."""
    env = os.environ.get("BOLTZINA_MK_PREPARE_RECEPTOR_PATH")
    if env:
        return env
    bin_ = os.environ.get("BOLTZINA_BIN")
    if bin_:
        cand = Path(bin_).parent / "mk_prepare_receptor.py"
        if cand.exists():
            return str(cand)
    return "mk_prepare_receptor.py"


def run_meeko(pdb: Path, out_base: Path) -> tuple[bool, set[tuple[str, int]]]:
    """Return (ok, flagged_residues). flagged is parsed from Meeko's error text."""
    cmd = [mk_prepare_bin(), "--read_pdb", str(pdb), "-o", str(out_base), "-p"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0 and Path(str(out_base) + ".pdbqt").exists():
        return True, set()
    flagged: set[tuple[str, int]] = set()
    for line in (r.stdout + "\n" + r.stderr).splitlines():
        if any(m in line for m in _ERR_MARKERS):
            for ch, num in _RES_TOKEN.findall(line):
                flagged.add((ch, int(num)))
    return False, flagged


def parse_atoms(pdb: Path) -> list[str]:
    return pdb.read_text().splitlines(keepends=True)


def chain_residues(lines: list[str]) -> dict[str, list[int]]:
    """Sorted unique residue numbers per chain, from ATOM/HETATM records."""
    seen: dict[str, set[int]] = {}
    for l in lines:
        if l[:6].strip() in ("ATOM", "HETATM"):
            ch = l[21]
            num = int(l[22:26])
            seen.setdefault(ch, set()).add(num)
    return {ch: sorted(nums) for ch, nums in seen.items()}


def terminal_trim_ranges(
    flagged: set[tuple[str, int]],
    residues: dict[str, list[int]],
    window: int,
) -> tuple[dict[str, set[int]], list[tuple[str, int]]]:
    """Split flagged residues into terminal (trimmable) and interior (not).

    For a flagged residue within `window` of a terminus, the whole tail from that
    terminus up to and including the residue is trimmed -- the clash-prone tail is
    removed as a unit, not just the single flagged residue.
    """
    trim: dict[str, set[int]] = {}
    interior: list[tuple[str, int]] = []
    for ch, num in sorted(flagged):
        res = residues.get(ch, [])
        if not res or num not in res:
            interior.append((ch, num))
            continue
        idx = res.index(num)
        if idx < window:  # near N-terminus
            trim.setdefault(ch, set()).update(res[: idx + 1])
        elif idx >= len(res) - window:  # near C-terminus
            trim.setdefault(ch, set()).update(res[idx:])
        else:
            interior.append((ch, num))
    return trim, interior


def apply_trim(lines: list[str], trim: dict[str, set[int]]) -> list[str]:
    out = []
    for l in lines:
        if l[:6].strip() in ("ATOM", "HETATM", "ANISOU", "TER"):
            ch = l[21] if len(l) > 21 else " "
            try:
                num = int(l[22:26])
            except ValueError:
                out.append(l)
                continue
            if num in trim.get(ch, ()):  # drop trimmed residue's records
                continue
        out.append(l)
    return out


def sanitize_one(aid: str, window: int) -> dict:
    sys.path.insert(0, os.environ.get("BOLTZINA_REPO", "/gs/bs/tga-ohuelab/sakano/git/boltzina_repos_v2"))
    from boltzina.boltz_setup import extract_receptor_pdb  # noqa: E402

    work = REPO / "data" / "targets" / "_work" / f"target_{aid}" / f"boltz_results_{aid}"
    protein_pdb = work / "predictions" / aid / f"{aid}_model_0_protein.pdb"

    # Always regenerate from the CIF so a stale/partial _protein.pdb never masks
    # the real structure (extract_receptor_pdb short-circuits on an existing one).
    protein_pdb.unlink(missing_ok=True)
    rp = Path(extract_receptor_pdb(work, aid))

    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / f"meeko_check_{aid}"
    scratch.mkdir(parents=True, exist_ok=True)

    ok, flagged = run_meeko(rp, scratch / "r")
    prov: dict = {"ok_first_try": ok, "trimmed": {}, "window": window}
    if ok:
        return prov

    lines = parse_atoms(rp)
    residues = chain_residues(lines)
    trim, interior = terminal_trim_ranges(flagged, residues, window)

    if trim:
        lines = apply_trim(lines, trim)
        rp.write_text("".join(lines))
        prov["trimmed"] = {ch: sorted(nums) for ch, nums in trim.items()}

    ok2, flagged2 = run_meeko(rp, scratch / "r2")
    prov["ok_after_trim"] = ok2
    if not ok2:
        raise RuntimeError(
            f"AID {aid}: Meeko still rejects the receptor after trimming terminal "
            f"residues {prov['trimmed']}. Remaining flagged: {sorted(flagged2)}; "
            f"interior (un-trimmable) residues in the original error: {interior}. "
            "This needs manual inspection -- an interior clash is not safe to auto-fix."
        )
    return prov


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aid", action="append")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--force", action="store_true",
                    help="re-run even for targets already marked sanitized")
    args = ap.parse_args()

    path = TARGET_DIR / "targets.json"
    targets = json.loads(path.read_text())
    aids = args.aid or list(targets)

    failed = []
    for aid in aids:
        if not args.force and targets[aid].get("receptor_sanitize", {}).get("ok_after_trim") is not None:
            print(f"AID {aid}: already sanitized, skipping (use --force to redo)")
            continue
        print(f"=== AID {aid} ===", flush=True)
        try:
            prov = sanitize_one(aid, args.window)
            targets[aid]["receptor_sanitize"] = prov
            path.write_text(json.dumps(targets, indent=2))
            if prov["ok_first_try"]:
                print("  receptor valid, no trim needed")
            else:
                print(f"  trimmed terminal residues {prov['trimmed']} -> receptor now valid")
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
