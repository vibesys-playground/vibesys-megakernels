#!/bin/bash
# qq.sh LOGNAME CASE spec...  (quick test under lock)
log=$1; shift
flock /root/gpu.lock /root/harness/.venv/bin/python /root/bl/llm/tools/quick.py "$@" >> /root/bl/llm/logs/$log.log 2>&1
