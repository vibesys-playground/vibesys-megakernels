#!/bin/bash
# ev.sh CASE_SHORT NAME 'K-json' MODE PDL [REPS=5]  -> gen + bl_eval, appends summary to /root/bl/llm/summary.tsv
declare -A C=([dense]=dense-step-qwen3-06b-b1-s128 [moe]=moe-step-qwen3-30b-a3b-b1-s128 [w8]=quant-step-gemma3-4b-w8-b1-s128 [w4]=quant-step-gemma3-4b-w4-b1-s128)
cs=$1; name=$2; K=$3; mode=$4; pdl=$5; reps=${6:-5}
case=${C[$cs]}
sub=$(python3 /root/bl/llm/tools/gen.py "$cs" "$name" "$K" "$mode" "$pdl")
res=$(/root/bl/common/bl_eval.sh "$case" "$sub" "llm-$name" "$reps" 3600)
printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$(date -u +%H:%M:%S)" "$cs" "$name" "$K" "$mode" "$pdl" "$reps" "$res" >> /root/bl/llm/summary.tsv
echo "$cs $name: $res"
