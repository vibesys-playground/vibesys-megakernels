#!/bin/bash
# Score one baseline submission with the trusted evaluator, exactly as the agents were graded
# (megabench evaluate: 3 fresh-seed correctness trials + input preservation, then timing),
# holding the GPU lock so no two timings overlap.
#   bl_eval.sh CASE SUBMISSION_PY NAME [REPS=20] [TIMEOUT_S=3600]
# Writes /root/bl/results/CASE/NAME.jsonl (one evaluate record) and NAME.log.
# A correct multi-launch baseline gets status non_megakernel; that is expected.
set -uo pipefail
CASE=$1; SUB=$2; NAME=$3; REPS=${4:-20}; TO=${5:-3600}
OUT=/root/bl/results/$CASE; mkdir -p "$OUT"
rm -f "$OUT/$NAME.jsonl"
cd /root/harness
flock /root/gpu.lock timeout $((TO + 300)) env PYTHONPATH=/root/harness PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    MEGABENCH_BASELINE_CACHE=/root/bl/baseline-cache \
    .venv/bin/python -m megabench evaluate --case "$CASE" --submission "$SUB" \
    --method "baseline-$NAME" --session-id "baseline-$NAME-$(date +%s)" \
    --reps "$REPS" --timeout "$TO" --output "$OUT/$NAME.jsonl" > "$OUT/$NAME.log" 2>&1
rc=$?
python3 - "$OUT/$NAME.jsonl" "$rc" <<'EOF'
import json, sys
path, rc = sys.argv[1], sys.argv[2]
try:
    d = json.loads(open(path).readline())
except Exception:
    print(f"NO RESULT (exit {rc})"); sys.exit()
c = d.get("correctness", {}).get("status")
t = d.get("candidate_timing", {}).get("cuda_event_p50_ms")
r = d.get("reference_timing", {}).get("cuda_event_p50_ms")
la = d.get("launch_audit", {})
print(f"{d.get('status')} correctness={c} p50={t} ref={r} launches={la.get('gpu_kernel_count')} err={str(d.get('error',''))[:200]}")
EOF
