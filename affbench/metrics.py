"""Hit-discovery metrics for the MF-PCBA screening benchmark.

Metric definitions follow Boltz-2 (Passaro et al. 2025), Appendix D.2.2
"Evaluation metrics", "Binary label Prediction":

    1. Average Precision (AP), the area under the precision-recall curve.
    2. Enrichment Factor (EF) at top 0.5%, 1%, 2% and 5% of the ranked list.
    3. AUROC, per assay.
    4. global AUROC, computed across all compounds and targets jointly.

and crucially:

    "we compute the metrics per assay and average them uniformly across assays
     regardless of size"

i.e. the headline numbers are an *unweighted* macro-average over assays. (This
differs from the regression benchmarks in the same paper, which are weighted by
compound count -- do not carry that convention over.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# Top-K percentiles used by both Boltz-2 and Boltzina.
EF_PERCENTILES: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)


def enrichment_factor(y_true: np.ndarray, score: np.ndarray, pct: float) -> float:
    """EF at the top `pct` percent of the ranked list.

    EF = (hit rate in the top pct%) / (hit rate overall). Higher score = more
    likely to be a binder, so ranking is descending.

    Ties are broken by the natural argsort order rather than being resolved
    fractionally; with continuous model scores ties are vanishingly rare, but
    this is worth knowing if a model ever emits saturated probabilities.
    """
    n = len(y_true)
    n_act = int(y_true.sum())
    if n == 0 or n_act == 0:
        return float("nan")

    k = int(np.ceil(n * pct / 100.0))
    k = max(1, min(k, n))

    order = np.argsort(-score, kind="stable")
    hits = int(y_true[order[:k]].sum())

    return (hits / k) / (n_act / n)


def max_enrichment_factor(y_true: np.ndarray, pct: float) -> float:
    """Ceiling on EF@pct given the base rate - EF cannot exceed this.

    Useful context when the top-K slice is smaller than the number of actives:
    an EF far below the ceiling means a genuinely poor ranking, whereas an EF
    at the ceiling means the metric saturated and cannot discriminate further.
    """
    n = len(y_true)
    n_act = int(y_true.sum())
    if n == 0 or n_act == 0:
        return float("nan")
    k = max(1, min(int(np.ceil(n * pct / 100.0)), n))
    return (min(k, n_act) / k) / (n_act / n)


def assay_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """All per-assay metrics for one assay."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)

    finite = np.isfinite(score)
    n_dropped = int((~finite).sum())
    y_true, score = y_true[finite], score[finite]

    n, n_act = len(y_true), int(y_true.sum())
    out: dict[str, float] = {
        "n": n,
        "n_active": n_act,
        "hit_rate": n_act / n if n else float("nan"),
        "n_nonfinite_score": n_dropped,
    }

    if n_act == 0 or n_act == n:
        # Degenerate assay: AP/AUROC undefined.
        out["AP"] = float("nan")
        out["AUROC"] = float("nan")
        for p in EF_PERCENTILES:
            out[f"EF@{p}%"] = float("nan")
        return out

    out["AP"] = float(average_precision_score(y_true, score))
    out["AUROC"] = float(roc_auc_score(y_true, score))
    for p in EF_PERCENTILES:
        out[f"EF@{p}%"] = enrichment_factor(y_true, score, p)
        out[f"EFmax@{p}%"] = max_enrichment_factor(y_true, p)
    return out


@dataclass
class BenchmarkResult:
    """Per-assay table plus the aggregates Boltz-2 reports."""

    per_assay: pd.DataFrame
    aggregate: dict[str, float] = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - display helper
        return f"BenchmarkResult(assays={len(self.per_assay)}, AP={self.aggregate.get('AP'):.4f})"


def evaluate(
    df: pd.DataFrame,
    *,
    score_col: str,
    label_col: str = "active",
    assay_col: str = "aid",
) -> BenchmarkResult:
    """Score one model over all assays.

    `df` must have one row per (assay, compound) with a binary `label_col` and
    a continuous `score_col` where higher = more likely to bind.

    Returns per-assay metrics and the unweighted macro-average across assays,
    plus `AUROC_global` pooled over every compound.
    """
    rows = []
    for aid, g in df.groupby(assay_col, sort=True):
        m = assay_metrics(g[label_col].to_numpy(), g[score_col].to_numpy())
        m[assay_col] = aid
        rows.append(m)

    per_assay = pd.DataFrame(rows).set_index(assay_col)

    # Unweighted macro-average across assays (Boltz-2 D.2.2).
    agg_cols = ["AP", "AUROC"] + [f"EF@{p}%" for p in EF_PERCENTILES]
    aggregate = {c: float(per_assay[c].mean(skipna=True)) for c in agg_cols if c in per_assay}

    # global AUROC: pooled across all compounds and targets jointly.
    finite = np.isfinite(df[score_col].to_numpy())
    y, s = df[label_col].to_numpy()[finite], df[score_col].to_numpy()[finite]
    aggregate["AUROC_global"] = (
        float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
    )
    aggregate["n_assays"] = len(per_assay)
    aggregate["n_total"] = int(per_assay["n"].sum())
    aggregate["n_active_total"] = int(per_assay["n_active"].sum())

    return BenchmarkResult(per_assay=per_assay, aggregate=aggregate)


# --- published reference values ----------------------------------------------
# Boltz-2 bioRxiv v1 (2025.06.14.659707), Table 13 -- "target avg." over the
# full 10-assay MF-PCBA test set. Reproduced here so the notebook can show our
# reconstruction next to the published numbers.
BOLTZ2_TABLE13 = {
    "Boltz-2":      dict(AP=0.0248, EF05=18.3916, EF1=13.9540, EF2=10.5706, EF5=7.0448, AUROC=0.8122, AUROC_global=0.8056),
    "Chemgauss4":   dict(AP=0.0051, EF05=1.9969,  EF1=2.2257,  EF2=2.1136,  EF5=1.6462, AUROC=0.5450, AUROC_global=0.5706),
    "Boltz-2 ipTM": dict(AP=0.0046, EF05=2.4242,  EF1=3.1728,  EF2=2.6881,  EF5=2.2263, AUROC=0.5657, AUROC_global=0.6134),
    "GAT":          dict(AP=0.0133, EF05=11.1179, EF1=8.9897,  EF2=7.5630,  EF5=5.9055, AUROC=0.7928, AUROC_global=0.7867),
    "BACPI":        dict(AP=0.0131, EF05=9.4818,  EF1=9.2397,  EF2=7.3983,  EF5=5.5533, AUROC=0.7575, AUROC_global=0.7205),
}

# Boltz-2 per-assay AUROC / AP, read off Figure 13 annotations of the same
# preprint. These are the only published per-assay numbers and are the tightest
# available check on a reconstruction of the test set.
BOLTZ2_PER_ASSAY = {
    "2097":   dict(AUROC=0.91, AP=0.0781),
    "2650":   dict(AUROC=0.87, AP=0.0376),
    "485273": dict(AUROC=0.70, AP=0.0018),  # excluded by Boltzina (large ligands)
    "485317": dict(AUROC=0.64, AP=0.0085),
    "489030": dict(AUROC=0.85, AP=0.0086),  # excluded by Boltzina (no pocket)
    "493091": dict(AUROC=0.76, AP=0.0125),
    "504329": dict(AUROC=0.83, AP=0.0169),
    "588549": dict(AUROC=0.78, AP=0.0025),
    "588689": dict(AUROC=0.92, AP=0.0549),
    "743445": dict(AUROC=0.87, AP=0.0262),
}

# The 8 assays this benchmark runs (Boltzina Table 1: the Boltz-2 ten minus
# AID489030, whose pocket is undetermined, and AID485273, whose actives are
# dominated by >60-heavy-atom molecules that Vina cannot pose).
BENCH_AIDS: tuple[str, ...] = (
    "743445", "485317", "2097", "493091", "2650", "504329", "588689", "588549",
)

# Boltzina Table 1 counts, for comparing our reconstruction's class balance.
BOLTZINA_TABLE1 = {
    "743445": dict(pdb="6UE6",        active=144, inactive=49851, failed=5),
    "485317": dict(pdb="3MBG",        active=976, inactive=49004, failed=20),
    "2097":   dict(pdb="1J1B",        active=522, inactive=49393, failed=8),
    "493091": dict(pdb="3PGL",        active=782, inactive=49203, failed=15),
    "2650":   dict(pdb="7SXF",        active=612, inactive=49270, failed=11),
    "504329": dict(pdb="CID1474141",  active=466, inactive=49516, failed=18),
    "588689": dict(pdb="3EVG",        active=486, inactive=49499, failed=15),
    "588549": dict(pdb="CID2277079",  active=159, inactive=49828, failed=11),
}


def boltz2_reference(aids: tuple[str, ...] = BENCH_AIDS) -> dict[str, float]:
    """Boltz-2's published per-assay AP/AUROC macro-averaged over `aids`.

    Over all 10 assays this reproduces Table 13 (AP 0.0248). Over the 8 assays
    used here it gives AP 0.0297 -- the number our Boltz-2 run should be
    compared against, not the 10-assay headline.
    """
    ap = float(np.mean([BOLTZ2_PER_ASSAY[a]["AP"] for a in aids]))
    auroc = float(np.mean([BOLTZ2_PER_ASSAY[a]["AUROC"] for a in aids]))
    return {"AP": ap, "AUROC": auroc, "n_assays": len(aids)}
