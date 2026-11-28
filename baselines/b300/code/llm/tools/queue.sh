#!/bin/bash
# queue.sh FILE : each line "cs<TAB>name<TAB>K<TAB>mode<TAB>pdl[<TAB>reps]"; skips names with an existing result jsonl
declare -A C=([dense]=dense-step-qwen3-06b-b1-s128 [moe]=moe-step-qwen3-30b-a3b-b1-s128 [w8]=quant-step-gemma3-4b-w8-b1-s128 [w4]=quant-step-gemma3-4b-w4-b1-s128)
while IFS=$'\t' read -r cs name K mode pdl reps; do
  [ -z "$cs" ] && continue; [[ "$cs" == \#* ]] && continue
  [ -s "/root/bl/results/${C[$cs]}/llm-$name.jsonl" ] && { echo "skip $name"; continue; }
  /root/bl/llm/tools/ev.sh "$cs" "$name" "$K" "$mode" "$pdl" "${reps:-5}"
done < "$1"
echo QUEUE_DONE
