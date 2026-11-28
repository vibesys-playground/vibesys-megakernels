#!/bin/bash
# chain.sh NAME SUB CASE [NAME SUB CASE ...]: run probe.py for each under the GPU lock, sequentially
cd /root/harness
while [ $# -ge 3 ]; do
  N=$1; S=$2; C=$3; shift 3
  echo "== $N $(date -u +%T)" >> /root/bl/mpk/logs/chain.log
  flock /root/gpu.lock timeout 1500 env PYTHONPATH=/root/harness:/root/bl/mpk/common .venv/bin/python /root/bl/mpk/common/probe.py $S $C 20 > /root/bl/mpk/logs/probe_$N.log 2>&1
  echo "   exit $? $(date -u +%T)" >> /root/bl/mpk/logs/chain.log
  grep -E "^(RESULT|TIMING|CFG|first)|Error|error:" /root/bl/mpk/logs/probe_$N.log | tail -8 >> /root/bl/mpk/logs/chain.log
done
