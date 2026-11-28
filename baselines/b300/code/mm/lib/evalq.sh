#!/bin/bash
# evalq.sh REPS name1 name2 ...  -> bl_eval each variant sequentially; summary to /root/bl/mm/evalq.log
REPS=$1; shift
cd /root/bl/mm/lib && /root/harness/.venv/bin/python variants.py gen
for n in "$@"; do
  c=$(/root/harness/.venv/bin/python variants.py list | awk -v n="$n" '$1==n{print $2}')
  [ -z "$c" ] && { echo "$(date +%T) $n UNKNOWN" >> /root/bl/mm/evalq.log; continue; }
  s=$(/root/bl/common/bl_eval.sh "$c" /root/bl/mm/variants/$n/submission.py "$n" "$REPS" 2400 2>&1 | tail -n 1)
  echo "$(date +%T) $n reps=$REPS $s" >> /root/bl/mm/evalq.log
done
