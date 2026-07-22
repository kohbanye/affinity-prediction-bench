#!/bin/sh
#$ -cwd
#$ -N affbench
#$ -j y
#$ -o logs/jobs/
#
# Array task -> one shard of one assay for one model.
#
# The model and resource type are supplied at submit time, e.g.
#   qsub -g tga-ohuelab -l gpu_1=1 -l h_rt=6:00:00 -t 1-400 \
#        -v MODEL=boltz2 scripts/job_run.sh
#
# $SGE_TASK_ID indexes plans/$MODEL.txt, whose lines are "<aid> <start> <count>".
# Resource type per model (see scripts/make_plan.py):
#   boltz2   gpu_1   (GPU only; no docking)
#   nesso    gpu_1   (GPU only; no MSA, no docking)
#   boltzina node_q  (GPU + 48 cores; Vina docking runs 48-way parallel)

set -u

source "$HOME/.bashrc" 2>/dev/null || true
. ./scripts/env.sh

MODEL="${MODEL:?set MODEL=boltz2|boltzina|nesso}"
PLAN="${PLAN:-plans/${MODEL}.txt}"
OUT_ROOT="${OUT_ROOT:-results/${MODEL}}"

mkdir -p logs/jobs "$OUT_ROOT"

LINE=$(sed -n "${SGE_TASK_ID}p" "$PLAN")
if [ -z "$LINE" ]; then
    echo "no plan line for task $SGE_TASK_ID in $PLAN" >&2
    exit 1
fi

set -- $LINE
AID="$1"; START="$2"; COUNT="$3"

echo "=== task $SGE_TASK_ID | $MODEL | AID $AID | start $START | count $COUNT ==="
echo "host      : $(hostname)"
echo "scratch   : ${T4TMPDIR:-unset}"
echo "started   : $(date -Is)"

# Vina parallelism only makes sense where we actually reserved the cores.
EXTRA=""
if [ "$MODEL" = "boltzina" ]; then
    EXTRA="--num-workers 48"
fi

"$AFFBENCH_PY" scripts/run_shard.py \
    --model "$MODEL" \
    --aid "$AID" \
    --start "$START" \
    --count "$COUNT" \
    --out-root "$OUT_ROOT" \
    $EXTRA

RC=$?
echo "finished  : $(date -Is) (rc=$RC)"
exit $RC
