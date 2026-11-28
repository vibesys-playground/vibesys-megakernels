#!/bin/bash
# relchain.sh REPS CASE SUB NAME [...]: relaxed_eval.py sequentially under the GPU lock
R=$1; shift
cd /root/harness
while [ $# -ge 3 ]; do
  echo "== $3 $1 $(date -u +%T) $(flock /root/gpu.lock timeout 2700 env PYTHONPATH=/root/harness:/root/bl/mpk/common .venv/bin/python /root/bl/mpk/common/relaxed_eval.py $1 $2 $3 $R 2>/root/bl/mpk/logs/rel_$3_$1.err | tail -1)" >> /root/bl/mpk/logs/relchain.log
  shift 3
done
