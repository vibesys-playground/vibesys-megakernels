#!/usr/bin/env python3
"""quick.py CASE_SHORT 'K-json' MODE PDL [more 'K|MODE|PDL' specs...]: one-trial correctness + timing (no reference timing).
Run under flock /root/gpu.lock."""
import json, sys, time, traceback
sys.path.insert(0, "/root/bl/llm/lib"); sys.path.insert(0, "/root/harness")
import torch
from megabench.cases import CASES
from megabench.tasks.workloads import make_inputs, reference, oracle
from megabench.harness.correctness import _compare
from megabench.harness.benchmark import _measure
C = dict(dense="dense-step-qwen3-06b-b1-s128", moe="moe-step-qwen3-30b-a3b-b1-s128",
         w8="quant-step-gemma3-4b-w8-b1-s128", w4="quant-step-gemma3-4b-w4-b1-s128",
         spec="spec-target-step-llama31-8b-k4")
cs = sys.argv[1]
case = next(c for c in CASES if c.id == C[cs])
specs = [a.split("|") for a in sys.argv[2:]]
from llmbl.runner import make_run
from llmbl.steps import build_step
with torch.inference_mode():
    inputs = make_inputs(case, 1234, "cuda")
    exp = reference(case, inputs); ex = oracle(case, inputs)
    for K, mode, pdl in specs:
        tag = f"{cs} K={K} mode={mode} pdl={pdl}"
        try:
            t0 = time.time()
            step, prep = build_step(case, json.loads(K), "cuda")
            Kd = json.loads(K); run = make_run(step, mode, pdl == "1", prep, Kd.get("inductor"))
            out = run(inputs); torch.cuda.synchronize()
            setup = time.time() - t0
            try:
                _compare(exp, out, case, "cuda", ex); ok = "PASS"
            except AssertionError as e:
                ok = "FAIL " + str(e)[:300]
            tm = _measure(run, inputs, "cuda", 3, 20)
            print(f"{tag}: {ok} p50={tm['cuda_event_p50_ms']:.4f} host={tm['host_p50_ms']:.4f} setup={setup:.1f}s", flush=True)
        except Exception as e:
            print(f"{tag}: ERROR {type(e).__name__}: {str(e)[:600]}", flush=True)
            traceback.print_exc(limit=3)
        torch._dynamo.reset()
