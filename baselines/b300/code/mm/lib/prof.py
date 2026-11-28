#!/usr/bin/env python3
"""prof.py CASE 'cfg json' -> top kernels by GPU time for one call (eager)."""
import json, sys
sys.path.insert(0, "/root/bl/mm/lib")
import torch
from megabench.cases import CASES
from megabench.tasks.workloads import make_inputs
from mmsub import build_runner
from torch.profiler import profile, ProfilerActivity

case = next(c for c in CASES if c.id == sys.argv[1])
cfg = json.loads(sys.argv[2])
with torch.inference_mode():
    inp = make_inputs(case, 1, "cuda")
    run = build_runner(case.to_dict(), cfg)
    for _ in range(3):
        run(inp)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run(inp)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=int(sys.argv[3]) if len(sys.argv) > 3 else 25, max_name_column_width=90))
