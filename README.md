# affinity-prediction-bench

Head-to-head comparison of three open-source binding-affinity predictors on the
MF-PCBA hit-discovery benchmark, measuring both **screening accuracy** and
**inference speed**:

| Model | Approach | Pocket needed | Reported speed (1×H100) |
|---|---|---|---|
| [Boltz-2](https://github.com/jwohlwend/boltz) | all-atom cofolding + affinity module | no (derived internally) | ~16.5 s/ligand |
| [Boltzina](https://github.com/ohuelab/boltzina) | AutoDock Vina pose → Boltz-2 affinity module | **yes** (docking grid) | ~2.3 s/ligand |
| [Nesso-1](https://github.com/recursionpharma/nesso) | coarse-grained cofolding, ESM-2 conditioned | no | ~1 s/ligand |

All three consume the same YAML schema (Nesso-1 mirrors Boltz-2's) and emit the
same `affinity_probability_binary` field, so the harness is model-agnostic.

## Benchmark definition

### Assays

The 10 MF-PCBA assays of the Boltz-2 test set are confirmed verbatim in Boltz-2
(bioRxiv v1, Appendix D.2.1): `743445, 485317, 2097, 493091, 2650, 485273,
504329, 489030, 588689, 588549`.

We run the **8** that Boltzina evaluates, since Boltzina cannot run the other
two: `AID489030` has no determinable binding pocket, and `AID485273`'s actives are
dominated by >60-heavy-atom molecules that AutoDock Vina cannot pose in
reasonable time. Running all three models on the same 8 keeps the comparison
head-to-head.

| AID | Target | Reference complex | Seq. length |
|---|---|---|---|
| 743445 | NSD2 | 6UE6 (PWWP1 domain) | 141 |
| 485317 | ALR / GFER | 3MBG (FAD site) | 139 |
| 2097 | GSK3β | 1J1B (ATP site, AMP-PNP) | 420 |
| 493091 | SCP1 / CTDSP1 | 3PGL (rabeprazole) | 180 |
| 2650 | GSK3α | 7SXF (BRD0705) | 345 |
| 504329 | Influenza A NS1A | most potent MF-PCBA binder | 219 |
| 588689 | Dengue-2 NS5 MTase | 3EVG (SAH site) | 275 |
| 588549 | *M. tuberculosis* FadD28 | most potent MF-PCBA binder | 580 |

⚠️ `6UE6` is the NSD2 **PWWP1 reader domain**, whereas AID 743445 assays the
catalytic SET-domain methyltransferase activity. This is Boltzina's published
choice (their Table 1) and we follow it for comparability, but predictions for
this assay are scored against a site the assay does not directly measure.

### Test-set construction

Boltz-2 documents only three steps (Appendix D.2.1):

> * We parse data directly from the MF-PCBA GitHub repository, adopting their
>   assay-specific subselection strategy (e.g., retaining only ligands labeled as
>   active in secondary confirmatory assays).
> * Each assay is randomly downsampled to 50,000 protein–ligand complexes.
> * We remove all compounds flagged as PAINS.

It does **not** specify the active/inactive rule, a deduplication step, or the
PAINS implementation. Our choices, and why:

| Step | Choice | Rationale |
|---|---|---|
| Candidate pool | all compounds in MF-PCBA `SD.csv` (primary screen) | the screening library |
| **Active** | present in `DR.csv` with confirmatory `Activity == "Active"` | literal reading of "active in secondary confirmatory assays" |
| Inactive | everything else in the primary screen | — |
| `Inconclusive` | treated as inactive | not "labeled as active" |
| PAINS | RDKit `FilterCatalog` PAINS_A+B+C | the standard implementation |
| Order | PAINS → sample 50,000 → dedup | Boltzina's fully-specified ordering |
| Dedup | canonical SMILES, actives kept preferentially | Boltz-2 omits this; without it duplicates leak |
| Seed | 42 | — |

### ⚠️ The active-definition discrepancy

Boltzina reports Boltz-2 mean AP = **0.084**; Boltz-2's own per-assay APs average
**0.0297** over the same 8 assays. Our reconstruction reproduces the *cause*: for
AID 743445 the strict rule yields 58 actives per 50k (0.12%) where Boltzina's
Table 1 has 144 (0.29%). AP scales with base rate, and 0.29/0.12 ≈ 2.5 closely
tracks 0.084/0.0297 ≈ 2.8.

We therefore keep the strict, Boltz-2-literal definition and **always report
per-assay hit rates next to AP**. For validation we lean on **AUROC**, which is
base-rate independent and published per assay by Boltz-2 (Figure 13) — making it
the one number that is directly comparable across reconstructions.

### Metrics

Per Boltz-2 Appendix D.2.2: Average Precision, Enrichment Factor at top
{0.5, 1, 2, 5}%, and AUROC, computed **per assay and averaged uniformly across
assays regardless of size**, plus a pooled `AUROC_global`. Ranking always uses
`affinity_probability_binary` — never `affinity_pred_value`, which is only
meaningful between actives.

Published reference values are in `affbench/metrics.py`
(`BOLTZ2_TABLE13`, `BOLTZ2_PER_ASSAY`).

### Model settings

Boltz-2 CLI defaults already equal the paper's affinity configuration (verified
in `src/boltz/main.py`): `recycling_steps=5` (hardcoded for the affinity pass),
`sampling_steps_affinity=200`, `diffusion_samples_affinity=5`, no steering, and
no MW correction (that applies only to the regression head). Boltzina docks with
a 20 Å box at exhaustiveness 8 and scores Vina's best pose. Nesso-1 runs at its
defaults (5 recycling steps, bf16, two-stage pocket refinement).

Per Boltzina sec. 2.3, the Boltzina receptor is *not* a crystal structure: for
each target one complex is cofolded with Boltz-2 from the reference ligand, and
the grid centre is that predicted ligand's centroid.

## Layout

```
affbench/            harness: metrics, test-set construction, model adapters
  adapters/          one module per model, all with the same run() contract
scripts/
  retrieve_mfpcba.py hardened MF-PCBA download (see note below)
  build_testset.py   PAINS → sample 50k → dedup
  fetch_targets.py   resolve 8 assays → sequence + reference ligand
  prepare_targets.py per-target MSA, holo structure, docking grid
  make_plan.py       array-job shard plan + cost estimate
  run_shard.py       one model × one shard  (the array-task unit)
  job_run.sh         TSUBAME array job wrapper
  env.sh             cache redirection (see note below)
data/                mfpcba_raw/, mfpcba_cache/, targets/, testset/
results/<model>/     one Parquet per shard
notebooks/           final analysis
```

### Two operational notes

**Upstream MF-PCBA has bit-rotted.** `pubchem_retrieve.py` (2023) breaks twice on
a current stack: PubChem now throttles enough that an unretried chunk gets parsed
as CSV and fails with `KeyError: PUBCHEM_CID`, and `pd.set_option('use_inf_as_na')`
was removed in pandas 2.0 — the latter fires *after* the whole download. Rather
than fork the curation (which defines the published datasets), `retrieve_mfpcba.py`
reuses it verbatim and monkeypatches only the HTTP layer, plus caches raw
downloads to `data/mfpcba_cache/` so a downstream bug costs seconds, not 20 min.

**Caches are redirected off `$HOME`.** `$HOME` is quota-limited and already near
its limit; Triton's JIT cache alone killed an early run with
`OSError: [Errno 122] Disk quota exceeded`. `scripts/env.sh` points Triton, HF,
torch and Nesso caches at the group filesystem. Likewise, all per-ligand
intermediates go to node-local `$T4TMPDIR`: 400,000 ligands × 3 models would
otherwise cost millions of inodes on a filesystem with ~50M free.
