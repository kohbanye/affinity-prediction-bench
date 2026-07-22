"""Resolve the 8 MF-PCBA benchmark targets to (sequence, reference ligand).

Following the Boltzina protocol (Furui & Ohue 2025, sec. 2.3): the docking grid
for each target is the centroid of the ligand in a *Boltz-2 predicted* holo
complex, not a crystal structure. The PDB entry therefore only supplies (a) the
construct sequence that was actually crystallised with a ligand bound, and (b)
the reference ligand used as the cofolding partner. For the two assays without a
suitable PDB complex, the reference ligand is instead the most potent MF-PCBA
binder, resolved later in build_testset.py.

Writes data/targets/targets.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data" / "targets"

RCSB_ENTRY = "https://data.rcsb.org/rest/v1/core/entry/{pdb}"
RCSB_ENTITY = "https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb}/{eid}"
RCSB_NONPOLY = "https://data.rcsb.org/rest/v1/core/nonpolymer_entity/{pdb}/{eid}"
RCSB_CHEMCOMP = "https://data.rcsb.org/rest/v1/core/chemcomp/{cid}"

# AID -> (target label, PDB ID for the reference complex or None, NCBI accession)
TARGETS = {
    "743445": ("NSD2", "6UE6", "NP_001035889.1"),
    "485317": ("ALR/GFER", "3MBG", "NP_005253.3"),
    "2097": ("GSK3B", "1J1B", "NP_002084.2"),
    "493091": ("SCP1/CTDSP1", "3PGL", "NP_067021.1"),
    "2650": ("GSK3A", "7SXF", "NP_063937.2"),
    "504329": ("Influenza A NS1A", None, "ACP44172.1"),
    "588689": ("Dengue-2 NS5 MTase", "3EVG", "3EVG_A"),
    "588549": ("M. tuberculosis FadD28", None, "CAB06100.1"),
}

# Crystallisation additives / buffer components that are never the cognate
# ligand. Anything in here is skipped when picking the reference ligand.
JUNK = {
    "HOH", "SO4", "PO4", "GOL", "EDO", "PEG", "MPD", "TRS", "ACT", "CL", "NA",
    "MG", "ZN", "CA", "K", "MN", "FE", "NI", "CD", "IOD", "BR", "DMS", "FMT",
    "ACY", "NO3", "CO3", "IMD", "BME", "EPE", "MES", "CIT", "TLA", "SIN",
    "PG4", "1PE", "P6G", "2PE", "PGE", "DTT", "GSH", "AZI", "CAC", "MLI",
}


def get(url: str, tries: int = 4) -> dict | None:
    for i in range(tries):
        try:
            r = requests.get(url, timeout=45)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(1.5 * (i + 1))
    return None


def ncbi_sequence(acc: str) -> str | None:
    """Fetch a protein sequence from NCBI by accession (FASTA)."""
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=protein&id={acc}&rettype=fasta&retmode=text"
    )
    for i in range(4):
        try:
            r = requests.get(url, timeout=45)
            if r.status_code == 200 and r.text.startswith(">"):
                return "".join(r.text.splitlines()[1:]).strip()
        except requests.RequestException:
            pass
        time.sleep(1.5 * (i + 1))
    return None


def pdb_info(pdb: str) -> dict:
    """Return the longest protein entity sequence and the best reference ligand."""
    entry = get(RCSB_ENTRY.format(pdb=pdb))
    if entry is None:
        raise RuntimeError(f"RCSB entry {pdb} not found")

    ids = entry.get("rcsb_entry_container_identifiers", {})
    out: dict = {"pdb_id": pdb, "title": entry.get("struct", {}).get("title")}

    # --- protein sequence: take the longest polymer entity ---
    best_seq, best_eid, best_chains = "", None, []
    for eid in ids.get("polymer_entity_ids", []):
        ent = get(RCSB_ENTITY.format(pdb=pdb, eid=eid))
        if not ent:
            continue
        poly = ent.get("entity_poly", {})
        if poly.get("rcsb_entity_polymer_type") != "Protein":
            continue
        seq = (poly.get("pdbx_seq_one_letter_code_can") or "").replace("\n", "")
        if len(seq) > len(best_seq):
            best_seq, best_eid = seq, eid
            best_chains = ent.get("rcsb_polymer_entity_container_identifiers", {}).get(
                "auth_asym_ids", []
            )
    out["sequence"] = best_seq
    out["entity_id"] = best_eid
    out["auth_chains"] = best_chains

    # --- reference ligand: largest non-junk nonpolymer entity ---
    cands = []
    for eid in ids.get("non_polymer_entity_ids", []):
        ent = get(RCSB_NONPOLY.format(pdb=pdb, eid=eid))
        if not ent:
            continue
        comp = ent.get("pdbx_entity_nonpoly", {})
        ccd = comp.get("comp_id")
        if not ccd or ccd in JUNK:
            continue
        cc = get(RCSB_CHEMCOMP.format(cid=ccd))
        if not cc:
            continue
        info = cc.get("chem_comp", {})
        smiles = None
        for d in cc.get("rcsb_chem_comp_descriptor", {}) or {}:
            pass
        # canonical SMILES lives in pdbx_chem_comp_descriptor entries
        for d in cc.get("pdbx_chem_comp_descriptor", []) or []:
            if d.get("type") == "SMILES_CANONICAL" and d.get("program") == "OpenEye OEToolkits":
                smiles = d.get("descriptor")
                break
        if smiles is None:
            for d in cc.get("pdbx_chem_comp_descriptor", []) or []:
                if d.get("type") == "SMILES":
                    smiles = d.get("descriptor")
                    break
        cands.append(
            {
                "ccd": ccd,
                "name": info.get("name"),
                "formula_weight": info.get("formula_weight") or 0.0,
                "smiles": smiles,
                "auth_chains": ent.get(
                    "rcsb_nonpolymer_entity_container_identifiers", {}
                ).get("auth_asym_ids", []),
            }
        )

    cands.sort(key=lambda c: c["formula_weight"], reverse=True)
    out["ligand_candidates"] = cands
    out["reference_ligand"] = cands[0] if cands else None
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    targets = {}

    for aid, (label, pdb, acc) in TARGETS.items():
        print(f"=== AID {aid}  {label} ===", flush=True)
        rec: dict = {"aid": aid, "label": label, "pdb_id": pdb, "ncbi_accession": acc}

        if pdb:
            info = pdb_info(pdb)
            rec["pdb"] = info
            rec["sequence"] = info["sequence"]
            rec["sequence_source"] = f"PDB {pdb} entity {info['entity_id']}"
            lig = info["reference_ligand"]
            rec["reference_ligand_smiles"] = lig["smiles"] if lig else None
            rec["reference_ligand_ccd"] = lig["ccd"] if lig else None
            rec["reference_ligand_source"] = f"PDB {pdb} ({lig['ccd']})" if lig else None
            print(f"  seq {len(info['sequence'])} aa from {rec['sequence_source']}")
            print(f"  ligands: {[(c['ccd'], round(c['formula_weight'])) for c in info['ligand_candidates']]}")
        else:
            seq = ncbi_sequence(acc)
            rec["sequence"] = seq
            rec["sequence_source"] = f"NCBI {acc}"
            # reference ligand is the most potent MF-PCBA binder; filled in later
            rec["reference_ligand_smiles"] = None
            rec["reference_ligand_source"] = "most potent MF-PCBA binder (TBD)"
            print(f"  seq {len(seq) if seq else 'FAILED'} aa from NCBI {acc}")

        # Always record the NCBI full-length sequence for reference/comparison.
        if pdb:
            full = ncbi_sequence(acc) if not acc.endswith("_A") else None
            rec["ncbi_sequence"] = full
            if full:
                print(f"  (NCBI full-length: {len(full)} aa)")

        targets[aid] = rec
        time.sleep(0.4)

    path = OUT / "targets.json"
    path.write_text(json.dumps(targets, indent=2))
    print(f"\nwrote {path}")

    print("\n--- summary ---")
    for aid, r in targets.items():
        n = len(r["sequence"]) if r.get("sequence") else 0
        print(f"AID {aid:>7}  {r['label']:<24} {n:>5} aa  ref={r.get('reference_ligand_ccd') or 'MF-PCBA'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
