#!/usr/bin/env python3
"""Quick test: qt.py CASE 'json list of cfgs' [seed] -> band check vs oracle + timing.
Not the grader; use bl_eval.sh for real numbers."""
import json, sys, time, traceback
sys.path.insert(0, "/root/bl/mm/lib")
import torch
from megabench.cases import CASES
from megabench.tasks.workloads import make_inputs, reference, oracle
from megabench.harness.correctness import _compare
from megabench.harness.benchmark import _measure
from mmsub import build_runner

case_id = sys.argv[1]
cfgs = json.loads(sys.argv[2])
pos = [a for a in sys.argv[3:] if not a.startswith("-")]
seed = int(pos[0]) if pos else 1234
case = next(c for c in CASES if c.id == case_id)
dev = "cuda"
with torch.inference_mode():
    t0 = time.time()
    inp = make_inputs(case, seed, dev)
    exp = reference(case, inp)
    ex = oracle(case, inp)
    print(f"inputs+ref+oracle {time.time()-t0:.1f}s", flush=True)
    if "--ref" in sys.argv:
        r = _measure(lambda v: reference(case, v), inp, dev, 2, 5)
        print("reference p50", r["cuda_event_p50_ms"])
    for cfg in cfgs:
        try:
            t0 = time.time()
            run = build_runner(case.to_dict(), cfg)
            out = run(inp)
            torch.cuda.synchronize()
            first = time.time() - t0
            if case.family == "tts_frame_step":
                from megabench.harness.correctness import _teacher_forced
                exp2, ex2 = _teacher_forced(case, inp, exp, ex, out)
            else:
                exp2, ex2 = exp, ex
            try:
                det = _compare(exp2, out, case, dev, ex2)
                ok = "PASS"
            except AssertionError as e:
                det, ok = str(e)[:600], "FAIL"
            m = _measure(run, inp, dev, 3, 10)
            print(f"{ok} {json.dumps(cfg)} p50={m['cuda_event_p50_ms']:.3f} host={m['host_p50_ms']:.3f} first={first:.1f}s", flush=True)
            if ok == "FAIL" or "-v" in sys.argv:
                print("   ", det)
            del run, out
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"ERROR {json.dumps(cfg)} {type(e).__name__}: {str(e)[:800]}", flush=True)
            traceback.print_exc(limit=3)
