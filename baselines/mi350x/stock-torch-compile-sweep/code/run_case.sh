#!/bin/bash
# One case, every torch.compile config, graded one after another by the trusted evaluator.
#   sbatch ... run_case.sh CASE CONFIG...
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p mi3501x
#SBATCH -t 04:00:00
set -uo pipefail
HERE=<campaign-dir>/baselines
TRUSTED=<campaign-dir>/runs/run1/dense-step-qwen3-06b-b1-s128/trusted
IMAGE=<image-dir>/megabench-agent-rocm-44217c953368.sif
CASE=$1; shift
TIMEOUT=${BL_TIMEOUT:-2700}
echo "job $SLURM_JOB_ID on $(hostname): $CASE, configs $*"
for config in "$@"; do
    out=$HERE/results/$CASE.$config.json
    [ -s "$out" ] && grep -q '"candidate_timing"\|"status"' "$out" && { echo "$config: done before"; continue; }
    tmp=${TMPDIR:-/tmp}/bl-$SLURM_JOB_ID-$config; mkdir -p "$tmp/home"
    echo "$(date -Is) $CASE $config start"
    start=$(date +%s)
    apptainer exec --containall --cleanenv --no-mount hostfs,cwd,home --home /tmp \
        --rocm --net --network none --bind "$tmp:/tmp" \
        --bind "$TRUSTED:$TRUSTED:ro" --bind "$HERE:/bl:ro" \
        --env PYTHONPATH="$TRUSTED" --env MB_COMPILE_CONFIG="$config" \
        --env PATH=/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
        --env PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
        --pwd /tmp "$IMAGE" \
        bash -c 'python -m megabench evaluate --case "$1" --submission /bl/submission.py \
            --method "torch-compile-$2" --session-id "baseline-$2" --reps 20 --timeout "$3" \
            --output /tmp/result.jsonl >&2; cat /tmp/result.jsonl' \
        grade "$CASE" "$config" "$TIMEOUT" > "$out.tmp" 2> "$HERE/logs/$CASE.$config.log"
    rc=$?
    python3.12 - "$out.tmp" "$out" "$config" "$(( $(date +%s) - start ))" <<'PY'
import json, sys
lines = [l for l in open(sys.argv[1]) if l.strip().startswith("{")]
rec = json.loads(lines[-1]) if lines else {"status": "error", "reason": "no result"}
rec["baseline_config"], rec["wall_seconds"] = sys.argv[3], int(sys.argv[4])
json.dump(rec, open(sys.argv[2], "w"))
PY
    rm -f "$out.tmp"; rm -rf "$tmp"
    echo "$(date -Is) $CASE $config end rc=$rc"
done
