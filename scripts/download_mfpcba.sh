#!/bin/bash
# Download the 8 MF-PCBA assays of the Boltz-2 / Boltzina MF-PCBA test set.
#
# Assay list and the SD/DR column arguments are taken verbatim from the upstream
# MF-PCBA `retrieve-scripts/` so the curation matches the published datasets.
# Each assay is an independent PubChem download, so they run in parallel; the
# largest (AID 504329, 335k primary-screen molecules) takes ~10 min.
#
# Usage: scripts/download_mfpcba.sh [save_dir]
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAVE_DIR="${1:-$REPO/data/mfpcba_raw}"
MFPCBA="$REPO/third_party/mf-pcba"
LOGS="$REPO/logs/download"

mkdir -p "$SAVE_DIR" "$LOGS"

# AID -> arguments for pubchem_retrieve.py (from retrieve-scripts/, unmodified).
run() {
    local aid="$1"; shift
    echo "[$(date +%T)] start AID $aid"
    (cd "$MFPCBA" && uv run --project "$REPO" python pubchem_retrieve.py \
        --AID "$aid" "$@" --save_dir "$SAVE_DIR") \
        >"$LOGS/$aid.log" 2>&1
    echo "[$(date +%T)] done  AID $aid (exit $?)"
}

run 743445 --list_of_sd_cols "REPLICATE_A_ACTIVITY_SCORE_12.48uM_(%)" \
    --list_of_dr_cols "pAC50_M" --transform_dr "no" --AID_DR "1053173" &

run 485317 --list_of_sd_cols "REPLICATE_A_ACTIVITY_SCORE" "REPLICATE_B_ACTIVITY_SCORE" \
    --list_of_dr_cols "pAC50_M" --transform_dr "no" --AID_DR "493248" &

run 2097 --list_of_sd_cols "REPLICATE_A_ACTIVITY_SCORE" "REPLICATE_B_ACTIVITY_SCORE" \
    --list_of_dr_cols "Log_EC50_M" --transform_dr "minus" --AID_DR "434954" &

run 493091 --list_of_sd_cols "%Inhibition at 20 uM" \
    --list_of_dr_cols "IC50" --transform_dr "pXC50" --AID_DR "540297" &

run 2650 --list_of_sd_cols "REPLICATE_A_ACTIVITY_SCORE" "REPLICATE_B_ACTIVITY_SCORE" \
    --list_of_dr_cols "Log_AC50_M" --transform_dr "minus" --AID_DR "463203" &

run 504329 --list_of_sd_cols "Primary Screen Percent Inhibition @ 12.5 uM Rep 1" \
    "Primary Screen Percent Inhibition @ 12.5 uM Rep 2" \
    "Primary Screen Percent Inhibition @ 12.5 uM Rep 3" \
    --list_of_dr_cols "IC50" --transform_dr "pXC50" &

run 588689 --list_of_sd_cols "Primary Screen % Inhibition @ 25 uM" \
    "Pilot 10K Screen % Inhibition @ 25 uM Rep 1" \
    "Pilot 10K Screen % Inhibition @ 25 uM Rep 2" \
    --list_of_dr_cols "IC50" --transform_dr "pXC50" &

run 588549 --list_of_sd_cols "REPLICATE_A_ACTIVITY_SCORE_12.48uM_(%)" \
    "REPLICATE_B_ACTIVITY_SCORE_12.48uM_(%)" \
    --list_of_dr_cols "pAC50_M" --transform_dr "no" --AID_DR "624273" &

wait
echo "[$(date +%T)] all downloads finished"
ls -la "$SAVE_DIR"
