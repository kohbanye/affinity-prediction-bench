"""Robust MF-PCBA retrieval.

Upstream `third_party/mf-pcba/pubchem_retrieve.py` implements the curation that
defines the published MF-PCBA datasets (replicate aggregation, pXC50 transform,
largest-fragment filtering, stereoisomer collapsing, neutralisation). We reuse
that logic *verbatim* and replace only its HTTP layer, which has bit-rotted:

  * chunks are fetched with no retry and no status check, so a single throttled
    response gets parsed as CSV and explodes later with `KeyError: PUBCHEM_CID`;
  * PubChem's rate limit (~5 req/s per IP) is easily exceeded when several
    assays download concurrently.

This module monkeypatches `listkey_request` and `retrieve_csv_from_listkey`
with retrying, validating, rate-limited equivalents, then calls the upstream
`filter()` and writes the same `SD.csv` / `DR.csv` / `metadata.json` layout.

Usage:
    uv run python scripts/retrieve_mfpcba.py --aid 588689 [--save-dir ...]
    uv run python scripts/retrieve_mfpcba.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "third_party" / "mf-pcba"))

import pubchem_retrieve as pr  # noqa: E402

# --- assay table: taken verbatim from mf-pcba/retrieve-scripts/ ----------------
# AID -> dict(sd_cols, dr_cols, transform, aid_dr)
ASSAYS: dict[str, dict] = {
    "743445": dict(
        sd_cols=["REPLICATE_A_ACTIVITY_SCORE_12.48uM_(%)"],
        dr_cols=["pAC50_M"], transform="no", aid_dr="1053173",
    ),
    "485317": dict(
        sd_cols=["REPLICATE_A_ACTIVITY_SCORE", "REPLICATE_B_ACTIVITY_SCORE"],
        dr_cols=["pAC50_M"], transform="no", aid_dr="493248",
    ),
    "2097": dict(
        sd_cols=["REPLICATE_A_ACTIVITY_SCORE", "REPLICATE_B_ACTIVITY_SCORE"],
        dr_cols=["Log_EC50_M"], transform="minus", aid_dr="434954",
    ),
    "493091": dict(
        sd_cols=["%Inhibition at 20 uM"],
        dr_cols=["IC50"], transform="pXC50", aid_dr="540297",
    ),
    "2650": dict(
        sd_cols=["REPLICATE_A_ACTIVITY_SCORE", "REPLICATE_B_ACTIVITY_SCORE"],
        dr_cols=["Log_AC50_M"], transform="minus", aid_dr="463203",
    ),
    "504329": dict(
        sd_cols=[
            "Primary Screen Percent Inhibition @ 12.5 uM Rep 1",
            "Primary Screen Percent Inhibition @ 12.5 uM Rep 2",
            "Primary Screen Percent Inhibition @ 12.5 uM Rep 3",
        ],
        dr_cols=["IC50"], transform="pXC50", aid_dr=None,
    ),
    "588689": dict(
        sd_cols=[
            "Primary Screen % Inhibition @ 25 uM",
            "Pilot 10K Screen % Inhibition @ 25 uM Rep 1",
            "Pilot 10K Screen % Inhibition @ 25 uM Rep 2",
        ],
        dr_cols=["IC50"], transform="pXC50", aid_dr=None,
    ),
    "588549": dict(
        sd_cols=[
            "REPLICATE_A_ACTIVITY_SCORE_12.48uM_(%)",
            "REPLICATE_B_ACTIVITY_SCORE_12.48uM_(%)",
        ],
        dr_cols=["pAC50_M"], transform="no", aid_dr="624273",
    ),
}

# --- hardened HTTP layer ------------------------------------------------------

_RATE_LOCK = threading.Lock()
_LAST_CALL = [0.0]
MIN_INTERVAL = 0.25  # PubChem allows ~5 req/s; stay well under it.


def _throttle() -> None:
    with _RATE_LOCK:
        dt = time.monotonic() - _LAST_CALL[0]
        if dt < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - dt)
        _LAST_CALL[0] = time.monotonic()


def _get(url: str, tries: int = 8) -> requests.Response:
    last = None
    for i in range(tries):
        _throttle()
        try:
            r = requests.get(url, timeout=180)
            if r.status_code == 200:
                return r
            # 503 = PubChem throttling; back off hard.
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as e:  # noqa: PERF203
            last = repr(e)
        time.sleep(min(60, 2.0 * (2**i)))
    raise RuntimeError(f"GET failed after {tries} tries: {url}\n  last: {last}")


def listkey_request(aid, sids_or_cids):
    assert sids_or_cids in ["sids", "cids"]
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/"
        f"{aid}/{sids_or_cids}/JSON?list_return=listkey"
    )
    d = _get(url).json()
    return d["IdentifierList"]["ListKey"], d["IdentifierList"]["Size"]


def retrieve_csv_from_listkey(template, size, cid_col="PUBCHEM_CID"):
    """Chunked CSV download that validates every chunk before accepting it."""
    frames = []
    n_chunks = len(range(0, size + 1, 5000))
    for k, i in enumerate(range(0, size + 1, 5000)):
        url = template.format(iter_start=i)
        df = None
        for attempt in range(6):
            text = _get(url).text
            # A throttled/errored response is short plain text, not CSV.
            if text.lstrip().startswith("Status:") or len(text) < 40:
                time.sleep(5.0 * (attempt + 1))
                continue
            try:
                cand = pd.read_csv(StringIO(text), low_memory=False)
            except Exception:
                time.sleep(5.0 * (attempt + 1))
                continue
            cand = cand.rename(columns=lambda c: c.strip())
            if cid_col not in cand.columns:
                # Genuine schema problem, not a transient one - fail loudly.
                raise RuntimeError(
                    f"chunk {i} missing {cid_col!r}; got {list(cand.columns)[:12]}"
                )
            df = cand
            break
        if df is None:
            raise RuntimeError(f"chunk {i} of {url} unusable after retries")
        frames.append(df.dropna(subset=[cid_col]))
        if (k + 1) % 10 == 0 or k + 1 == n_chunks:
            print(f"    chunk {k + 1}/{n_chunks}", flush=True)

    return pd.concat(frames).reset_index(drop=True)


pr.listkey_request = listkey_request
pr.retrieve_csv_from_listkey = retrieve_csv_from_listkey


# `pd.set_option('use_inf_as_na', ...)` was removed in pandas 2.0. Upstream calls
# it near the *end* of filter(), after every download and curation step, purely
# so the Pearson-r metadata ignores infinities -- and the very next lines already
# do an explicit `.replace([inf, -inf], nan)`. Swallow just that key so a
# cosmetic option does not discard 20 minutes of work.
_real_set_option = pd.set_option


def _set_option(*args, **kwargs):
    if args and isinstance(args[0], str) and "use_inf_as_na" in args[0]:
        return None
    return _real_set_option(*args, **kwargs)


pd.set_option = _set_option
pr.pd.set_option = _set_option


# --- raw-download cache -------------------------------------------------------
# The curation code downstream of the download has proven fragile (two separate
# breakages so far). Cache the raw assay and SMILES tables so that fixing a
# curation bug costs seconds instead of re-pulling ~350k rows per assay.
CACHE_DIR = REPO / "data" / "mfpcba_cache"

_real_retrieve_aid = pr.retrieve_aid_as_csv
_real_get_smiles = pr.get_smiles_from_pubchem_by_cid


def _cached(kind: str, aid, fn):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{kind}_{aid}.parquet"
    if path.exists():
        print(f"  [cache] {kind} AID {aid}", flush=True)
        return pd.read_parquet(path)
    df = fn(aid)
    # PubChem tables mix types per column; stringify objects so Parquet accepts them.
    safe = df.copy()
    for c in safe.columns:
        if safe[c].dtype == object:
            safe[c] = safe[c].astype(str)
    safe.to_parquet(path, index=False)
    return df


def retrieve_aid_as_csv(aid):
    return _cached("assay", aid, _real_retrieve_aid)


def get_smiles_from_pubchem_by_cid(aid):
    return _cached("smiles", aid, _real_get_smiles)


pr.retrieve_aid_as_csv = retrieve_aid_as_csv
pr.get_smiles_from_pubchem_by_cid = get_smiles_from_pubchem_by_cid


def retrieve(aid: str, save_root: Path) -> Path:
    spec = ASSAYS[aid]
    aid_dr = spec["aid_dr"]
    out = save_root / (f"AID{aid_dr}-{aid}" if aid_dr else f"AID{aid}")
    if (out / "SD.csv").exists():
        print(f"AID {aid}: already present at {out}, skipping")
        return out

    print(f"=== AID {aid} (DR={aid_dr or 'same'}) ===", flush=True)
    main_df, dr_df, dr_not_in_sd_df, metadata = pr.filter(
        aid,
        list_of_sd_cols=spec["sd_cols"],
        list_of_dr_cols=spec["dr_cols"],
        transform_dr=spec["transform"],
        aid_dr=aid_dr,
        remove_if_multiple_fragments=True,
        fragment_smiles=None,
        remove_stereoisomers=True,
    )

    out.mkdir(parents=True, exist_ok=True)
    main_df.reset_index(drop=True).to_csv(out / "SD.csv", index=False)
    if aid_dr:
        dr_df.reset_index(drop=True).to_csv(out / "DR.csv", index=False)
    if dr_not_in_sd_df is not None and not dr_not_in_sd_df.empty:
        dr_not_in_sd_df.reset_index(drop=True).to_csv(out / "DR_not_in_SD.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"AID {aid}: SD={len(main_df)}"
          + (f" DR={len(dr_df)}" if aid_dr else "")
          + f" -> {out}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aid", action="append", help="AID to retrieve (repeatable)")
    ap.add_argument("--all", action="store_true", help="retrieve all 8 benchmark assays")
    ap.add_argument("--save-dir", default=str(REPO / "data" / "mfpcba_raw"))
    args = ap.parse_args()

    aids = list(ASSAYS) if args.all else (args.aid or [])
    if not aids:
        ap.error("give --aid AID (repeatable) or --all")

    save_root = Path(args.save_dir)
    save_root.mkdir(parents=True, exist_ok=True)

    failed = []
    for aid in aids:
        try:
            retrieve(aid, save_root)
        except Exception as e:
            print(f"!!! AID {aid} FAILED: {e}", flush=True)
            failed.append(aid)

    if failed:
        print(f"\nFAILED: {failed}")
        return 1
    print("\nall assays retrieved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
