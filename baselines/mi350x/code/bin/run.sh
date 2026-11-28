#!/bin/bash
# Run one baseline item in the campaign image, on this job's GPU, with no network.
#   run.sh eval CASE SUBMISSION NAME [REPS=20] [TIMEOUT_S=2700]   -> results/CASE/NAME.jsonl + .log
#   run.sh micro OUTNAME SECTION...                                -> results/micro/OUTNAME.jsonl + .log
#   run.sh py OUTNAME SCRIPT [ARGS...]                             -> results/micro/OUTNAME.out (stdout+stderr)
#   run.sh opbench OUTNAME csm|pi05|wp                             -> results/micro/OUTNAME.jsonl + .log
# The trusted evaluator (the campaign's dense run snapshot) is mounted read-only; the kernel
# environment (AITER, flash-attn) is mounted read-only except AITER's JIT directory.
set -uo pipefail
K=<campaign-dir>/kbl
TRUSTED=<campaign-dir>/runs/run1/dense-step-qwen3-06b-b1-s128/trusted
IMAGE=<image-dir>/megabench-agent-rocm-44217c953368.sif
kind=$1; shift
tmp=${TMPDIR:-/tmp}/kbl-$$; mkdir -p "$tmp"
box() {
    timeout "${BOX_TIMEOUT:-3600}" apptainer exec --containall --cleanenv --no-mount hostfs,cwd,home --home /tmp \
        --rocm --net --network none --bind "$tmp:/tmp" \
        --bind "$TRUSTED:$TRUSTED:ro" --bind "$K:$K:ro" --bind "$K/env/jit:$K/env/jit" --bind "$K/agents:$K/agents" \
        --env PYTHONPATH="$TRUSTED:$K/env/site" --env AITER_JIT_DIR="$K/env/jit" \
        --env GPU_ARCHS=gfx950 --env FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
        --env PATH="$K/env/site/bin:/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin" \
        --env PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
        --pwd /tmp "$IMAGE" "$@"
}
case $kind in
eval)
    CASE=$1; SUB=$2; NAME=$3; REPS=${4:-20}; TO=${5:-2700}
    out=$K/results/$CASE; mkdir -p "$out"
    start=$(date +%s)
    BOX_TIMEOUT=$((TO + 600)) box python -m megabench evaluate --case "$CASE" --submission "$SUB" \
        --method "baseline-$NAME" --session-id "baseline-$NAME" --reps "$REPS" --timeout "$TO" \
        --output /tmp/result.jsonl > "$out/$NAME.log" 2>&1
    rc=$?
    python3.12 - "$tmp/result.jsonl" "$out/$NAME.jsonl" "$NAME" "$SUB" "$(( $(date +%s) - start ))" "$rc" <<'PY'
import json, sys, os
src, dst, name, sub, wall, rc = sys.argv[1:]
try:
    rec = json.loads([l for l in open(src) if l.strip().startswith("{")][-1])
except Exception:
    rec = {"status": "error", "reason": f"no result (exit {rc})"}
rec["baseline_variant"], rec["wall_seconds"], rec["exit"] = name, int(wall), int(rc)
json.dump(rec, open(dst, "w")); open(dst, "a").write("\n")
c = rec.get("correctness", {}).get("status"); t = rec.get("candidate_timing", {}).get("cuda_event_p50_ms")
r = rec.get("reference_timing", {}).get("cuda_event_p50_ms"); la = rec.get("launch_audit", {}).get("gpu_kernel_count")
print(f"{name}: {rec.get('status')} correctness={c} p50={t} ref={r} launches={la} wall={wall}s {str(rec.get('reason') or '')[:160]}")
PY
    ;;
micro)
    OUTNAME=$1; shift
    mkdir -p "$K/results/micro"
    BOX_TIMEOUT=3600 box python "$K/code/llm/tools/micro.py" "$@" > "$K/results/micro/$OUTNAME.jsonl" 2> "$K/results/micro/$OUTNAME.log"
    echo "micro $OUTNAME: exit $? ($(grep -c . "$K/results/micro/$OUTNAME.jsonl") records)"
    ;;
py)
    OUTNAME=$1; shift
    mkdir -p "$K/results/micro"
    BOX_TIMEOUT=5400 box bash -c 'df -h /tmp "$HOME" | sed "s/^/df: /"; exec python "$@"' py "$@" > "$K/results/micro/$OUTNAME.out" 2>&1
    echo "py $OUTNAME: exit $?"
    ;;
opbench)
    OUTNAME=$1; shift
    mkdir -p "$K/results/micro"
    BOX_TIMEOUT=3600 box python "$K/code/mm/lib/opbench.py" "$@" > "$K/results/micro/$OUTNAME.jsonl" 2> "$K/results/micro/$OUTNAME.log"
    echo "opbench $OUTNAME: exit $? ($(grep -c '^{' "$K/results/micro/$OUTNAME.jsonl") records)"
    ;;
*) echo "unknown kind $kind" >&2; exit 2 ;;
esac
rm -rf "$tmp"
