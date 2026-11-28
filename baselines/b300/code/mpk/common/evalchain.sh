#!/bin/bash
# evalchain.sh CASE SUB NAME [...]: bl_eval.sh REPS=5 sequentially
while [ $# -ge 3 ]; do
  echo "== $3 $(date -u +%T) $(/root/bl/common/bl_eval.sh $1 $2 $3 5 2400)" >> /root/bl/mpk/logs/evalchain.log
  shift 3
done
