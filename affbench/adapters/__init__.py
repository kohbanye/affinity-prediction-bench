"""Per-model inference adapters.

Every adapter exposes the same contract:

    run(ligands: pd.DataFrame, target: dict, workdir: Path, **opts) -> pd.DataFrame

`ligands` has columns `CID` and `canonical_smiles`; `target` is one entry of
data/targets/targets.json (sequence, MSA path, grid centre, ...); `workdir` is a
scratch directory that the caller guarantees is node-local and disposable.

The returned frame has one row per input ligand with at least:
    CID, affinity_probability_binary, affinity_pred_value, ok

Ranking for the hit-discovery metrics always uses `affinity_probability_binary`
(Boltz-2 docs: "should be used to detect binders from decoys ... in a
hit-discovery stage"); `affinity_pred_value` is recorded but is only meaningful
between actives and must not be used to rank actives against decoys.

Keeping every per-ligand artefact inside `workdir` matters: the full benchmark is
400,000 ligands per model, and writing each one's YAML plus output directory to
the shared Lustre filesystem would create millions of inodes. Only the aggregated
per-shard Parquet is written back to shared storage.
"""

from __future__ import annotations

AFFINITY_FIELDS = (
    "affinity_pred_value",
    "affinity_probability_binary",
)

__all__ = ["AFFINITY_FIELDS"]
