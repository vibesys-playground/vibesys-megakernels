#!/bin/bash
for s in "$@"; do
  flock /root/gpu.lock /root/harness/.venv/bin/python /root/bl/llm/tools/micro.py $s >> /root/bl/llm/micro.jsonl 2>> /root/bl/llm/logs/micro.err
done
echo MICRO_DONE >> /root/bl/llm/logs/micro.err
