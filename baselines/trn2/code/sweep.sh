#!/bin/bash
# All 8 Trainium cases x the compile configs, one after another on the chip.
T=$(cd "$(dirname "$0")" && pwd)/run.sh
OUT=${OUT:-$HOME/megakernel/baselines/out}
CONFIGS="neuron-O1 neuron-O2 neuron-O3 neuron-O2-generic neuron-O2-wlo"
for c in dense-step-qwen3-06b-b1-s128-trn2-tp4 \
         quant-step-gemma3-4b-w8-b1-s128-trn2-tp4 quant-step-gemma3-4b-w4-b1-s128-trn2-tp4 \
         moe-step-qwen3-30b-a3b-b1-s128-trn2-tp4 tts-frame-step-csm-1b-b1-s128-trn2-nc1 \
         vla-action-step-pi05-b1-trn2-nc1 world-frame-step-waypoint15-1b-f128-trn2-nc1; do
    todo=""
    for k in $CONFIGS; do
        jq -e --arg k "$k" 'select(.baseline_config == $k)' "$OUT/$c.jsonl" >/dev/null 2>&1 || todo="$todo $k"
    done
    [ "$c" = world-frame-step-waypoint15-1b-f128-trn2-nc1 ] && todo="$todo eager"
    [ -n "$todo" ] && "$T" "$OUT" "$c" $todo
done
echo "$(date -Is) sweep done"
