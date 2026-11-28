"""probe.py SUBMISSION.py CASE_ID [reps]: 1 correctness trial vs the MegaBench reference
(per-output mismatch count / max abs error with the case tolerances) + timings:
graph-only (MPK launch + wait, inputs already attached) and the full run(inputs) call."""
import importlib.util
import json
import secrets
import statistics
import sys
import time

sys.path.insert(0, "/root/bl/mpk/common")
import torch  # noqa: E402
from megabench.cases import select_cases  # noqa: E402
from megabench.tasks.workloads import make_inputs, reference  # noqa: E402

spec = importlib.util.spec_from_file_location("sub", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
case = select_cases("all", [sys.argv[2]])[0]
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 20
with torch.inference_mode():
    v = make_inputs(case, secrets.randbits(32), "cuda")
    t0 = time.perf_counter()
    run = mod.build(case.to_dict())
    out = run(v)
    torch.cuda.synchronize()
    print("first call (build+compile/load) s", round(time.perf_counter() - t0, 1), flush=True)
    exp = reference(case, v)
    res = {}
    for k, w in exp.items():
        g = out[k]
        if w.is_floating_point():
            d = (g.float() - w.float()).abs()
            rt = case.bf16_rtol if w.dtype == torch.bfloat16 else case.rtol
            mm = ~torch.isclose(g.float(), w.float(), atol=case.atol, rtol=rt)
            res[k] = dict(mismatch=int(mm.sum()), n=w.numel(), max_abs=round(float(d.max()), 6),
                          max_ref=round(float(w.float().abs().max()), 4), shape_ok=tuple(g.shape) == tuple(w.shape))
        else:
            res[k] = dict(equal=bool(torch.equal(g.reshape(-1).cpu(), w.reshape(-1).cpu())),
                          got=g.reshape(-1)[:6].tolist(), want=w.reshape(-1)[:6].tolist())
    print("RESULT", json.dumps(res))
    if "k_write" in exp and exp["k_write"].dim() >= 3:
        per = (out["k_write"].float() - exp["k_write"].float()).abs().flatten(1).amax(1)
        print("KWRITE_PER_LAYER_MAXABS", [round(float(x), 4) for x in per])
    inst = mod._instance()

    def tm(fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ev, hs = [], []
        for _ in range(reps):
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            h = time.perf_counter()
            a.record()
            fn()
            b.record()
            b.synchronize()
            ev.append(a.elapsed_time(b))
            hs.append((time.perf_counter() - h) * 1e3)
        return round(statistics.median(ev), 4), round(statistics.median(hs), 4)

    print("TIMING graph_only_ev_host_ms", tm(inst.launch), "full_call_ev_host_ms", tm(lambda: run(v)))
    print("CFG", getattr(inst, "cfg", None), "compile_s", getattr(inst, "compile_s", None), "dir", getattr(inst, "compile_dir", None))
