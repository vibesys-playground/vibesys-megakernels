#!/bin/bash
# Per-layer implementation choices (variants.py) on top of torch.compile, one config at a time.
T=$(cd "$(dirname "$0")" && pwd)/run.sh
OUT=${OUT:-$HOME/megakernel/baselines/out-layers}
run() { local c=$1; shift; local todo=""
    for k in "$@"; do
        jq -e --arg k "$k" 'select(.baseline_config == $k)' "$OUT/$c.jsonl" >/dev/null 2>&1 || todo="$todo $k"
    done
    [ -n "$todo" ] && "$T" "$OUT" "$c" $todo; }
run dense-step-qwen3-06b-b1-s128-trn2-tp4 O2+nkilib O2+sdpa
run quant-step-gemma3-4b-w8-b1-s128-trn2-tp4 O2+sdpa O2+nkilib
run quant-step-gemma3-4b-w4-b1-s128-trn2-tp4 O2+sdpa O2+nkilib
run moe-step-qwen3-30b-a3b-b1-s128-trn2-tp4 O2+moe-dense O2+moe-dense+sdpa O2+moe-dense+nkilib
run tts-frame-step-csm-1b-b1-s128-trn2-nc1 O2+graphfix O2+graphfix+sdpa
run world-frame-step-waypoint15-1b-f128-trn2-nc1 O2+sdpa
echo "$(date -Is) sweep done"
