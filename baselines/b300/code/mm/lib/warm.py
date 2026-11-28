#!/usr/bin/env python3
"""warm.py dump            -> write /root/bl/mm/specs.json (needs GPU lock)
   warm.py CASE 'cfgs'     -> compile each cfg once on empty tensors of the right shapes
                              (populates the inductor caches; no timing)."""
import json, sys, time, traceback
sys.path.insert(0, "/root/bl/mm/lib")
import torch
from megabench.cases import CASES

SPEC = "/root/bl/mm/specs.json"
IDS = ["tts-frame-step-csm-1b-b1-s128", "vla-action-step-pi05-b1",
       "world-frame-step-waypoint15-1b-f128"]
if sys.argv[1] == "dump":
    from megabench.tasks.workloads import make_inputs
    out = {}
    for cid in IDS:
        case = next(c for c in CASES if c.id == cid)
        with torch.inference_mode():
            t = make_inputs(case, 1, "cuda")
        out[cid] = {k: [list(v.shape), str(v.dtype).replace("torch.", ""), list(v.stride())]
                    for k, v in t.items()}
        del t
    json.dump(out, open(SPEC, "w"), indent=1)
    sys.exit()

from mmsub import build_runner
cid = sys.argv[1]
case = next(c for c in CASES if c.id == cid)
spec = json.load(open(SPEC))[cid]
with torch.inference_mode():
    t = {}
    for k, (shape, dt, stride) in spec.items():
        dtype = getattr(torch, dt)
        if dtype == torch.bool:
            x = torch.ones(shape, dtype=dtype, device="cuda")
        elif dtype.is_floating_point:
            x = torch.randn(shape, device="cuda").mul_(0.02).to(dtype)
        else:
            x = torch.zeros(shape, dtype=dtype, device="cuda")
        t[k] = x
    for cfg in json.loads(sys.argv[2]):
        t0 = time.time()
        try:
            run = build_runner(case.to_dict(), cfg)
            run(t)
            torch.cuda.synchronize()
            print(f"WARM {json.dumps(cfg)} {time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            print(f"WARMFAIL {json.dumps(cfg)} {type(e).__name__}: {str(e)[:1500]}", flush=True)
            traceback.print_exc(limit=4)
