#!/usr/bin/env python3
"""Per-op microbenchmarks at the exact mm case shapes.

opbench.py [csm|pi05|wp|all] -> prints JSON lines {case, slot, backend, us, max_err, ref_err}
Timing: CUDA events around 50 back-to-back calls (warm), median of 5 such batches,
so launch gaps are included only as the GPU sees them. max_err is vs an FP32
computation of the same op from the same BF16 inputs.
"""
import json, math, sys, traceback
sys.path.insert(0, "/root/bl/mm/lib")
import torch
import torch.nn.functional as F
from mmcommon import fa4, fa4_used, fi_prefill, fi_prefill_mask, fi_decode, sdpa_thd

dev = "cuda"
torch.manual_seed(0)
OUT = []


MODE = {"graph": True}


def bench(fn, n=50, batches=5):
    """GPU time per call: n calls captured in one CUDA graph (host launch cost
    excluded); falls back to a host loop if capture fails."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    if MODE["graph"]:
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fn()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(n):
                    fn()
            g.replay(); torch.cuda.synchronize()
            ts = []
            for _ in range(batches):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); g.replay(); b.record(); b.synchronize()
                ts.append(a.elapsed_time(b) * 1000 / n)
            return sorted(ts)[len(ts) // 2]
        except Exception as e:
            torch.cuda.synchronize()
            print("graph capture failed, host loop:", type(e).__name__, str(e)[:100], flush=True)
    ts = []
    for _ in range(batches):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / n)
    return sorted(ts)[len(ts) // 2]


def rec(case, slot, backend, fn, exact=None, note=""):
    try:
        out = fn()
        err = None
        if exact is not None:
            err = float((out.float() - exact.float()).abs().max())
        us = bench(fn)
        MODE["graph"] = False
        try:
            host_us = bench(fn)
        finally:
            MODE["graph"] = True
        r = {"case": case, "slot": slot, "backend": backend, "us": round(us, 2),
             "host_loop_us": round(host_us, 2), "max_err": err, "note": note}
    except Exception as e:
        r = {"case": case, "slot": slot, "backend": backend, "us": None,
             "error": f"{type(e).__name__}: {str(e)[:300]}"}
    print(json.dumps(r), flush=True)
    OUT.append(r)


def attn_exact(q, k, v, mask=None):
    g = q.shape[1] // k.shape[1]
    kk, vv = k.float().repeat_interleave(g, 1), v.float().repeat_interleave(g, 1)
    s = torch.einsum("thd,shd->hts", q.float(), kk) * q.shape[-1] ** -0.5
    if mask is not None:
        s = s.masked_fill(~mask[None], -float("inf"))
    return torch.einsum("hts,shd->thd", s.softmax(-1), vv)


def attn_suite(case, slot, T, S, H, Hkv, d, mask=None, decode=False):
    q = torch.randn(T, H, d, device=dev, dtype=torch.bfloat16)
    k = torch.randn(S, Hkv, d, device=dev, dtype=torch.bfloat16)
    v = torch.randn(S, Hkv, d, device=dev, dtype=torch.bfloat16)
    sc = d ** -0.5
    ex = attn_exact(q, k, v, mask)
    from megabench.tasks.common import attention as ref_attention
    if mask is None:
        rec(case, slot, "eager-bf16-scores(ref)", lambda: ref_attention(q, k, v), ex)
    else:
        rec(case, slot, "eager-bf16-scores(ref)", lambda: ref_attention(q, k, v, allowed=mask), ex)
    bm = None if mask is None else mask[None, None]
    for b in ("math", "efficient", "flash", "cudnn"):
        rec(case, slot, f"sdpa-{b}", lambda b=b: sdpa_thd(q, k, v, b, sc, mask=bm), ex)
    if mask is None:
        for b in ("fa2", "fa3", "cudnn", "trtllm-gen", "auto"):
            rec(case, slot, f"flashinfer-single_prefill-{b}", lambda b=b: fi_prefill(q, k, v, sc, b), ex)
        rec(case, slot, "fa4-cute", lambda: fa4(q, k, v, sc), ex)
        if decode and T == 1:
            rec(case, slot, "flashinfer-single_decode", lambda: fi_decode(q[0], k, v, sc, False)[None], ex)
            rec(case, slot, "flashinfer-single_decode-tc", lambda: fi_decode(q[0], k, v, sc, True)[None], ex)
    else:
        rec(case, slot, "flashinfer-single_prefill-custom_mask(fa2)",
            lambda: fi_prefill_mask(q, k, v, mask, sc), ex)
        # key compaction (valid prefix + suffix contiguous) then FA4 seqused_k
        n_valid = int(mask[0].sum())
        idx = mask[0].nonzero().flatten()
        kc = torch.zeros_like(k); vc = torch.zeros_like(v)
        kc[:n_valid] = k[idx]; vc[:n_valid] = v[idx]
        used = torch.tensor([n_valid], dtype=torch.int32, device=dev)
        rec(case, slot, "fa4-cute-seqused_k(compacted)", lambda: fa4_used(q, kc, vc, used, sc), ex)
    # flex attention (compiled)
    try:
        from torch.nn.attention.flex_attention import flex_attention, create_block_mask
        fx = torch.compile(flex_attention, dynamic=False)
        qq, kk, vv = (x.transpose(0, 1)[None].contiguous() for x in (q, k, v))
        if mask is None:
            fn = lambda: fx(qq, kk, vv, scale=sc, enable_gqa=H != Hkv)[0].transpose(0, 1)
        else:
            m = mask

            def mm(b, h, qi, ki):
                return m[qi, ki]
            bmk = create_block_mask(mm, None, None, T, S, device=dev)
            fn = lambda: fx(qq, kk, vv, block_mask=bmk, scale=sc, enable_gqa=H != Hkv)[0].transpose(0, 1)
        rec(case, slot, "flex_attention(compiled)", fn, ex)
    except Exception as e:
        rec(case, slot, "flex_attention(compiled)", lambda: (_ for _ in ()).throw(e))


def lin_suite(case, slot, M, N, K, wT=False, dtype=torch.bfloat16):
    x = torch.randn(M, K, device=dev, dtype=dtype)
    w = (torch.randn(K, N, device=dev, dtype=dtype) if wT else torch.randn(N, K, device=dev, dtype=dtype)) * K ** -0.5
    ex = x.double() @ (w.double() if wT else w.double().T)
    f = (lambda: x @ w) if wT else (lambda: F.linear(x, w))
    rec(case, slot, f"cublas({dtype})", f, ex)
    try:
        import torch._inductor.config as ic
        g = torch.compile((lambda a, b: a @ b) if wT else (lambda a, b: F.linear(a, b)),
                          mode="max-autotune-no-cudagraphs", dynamic=False)
        rec(case, slot, "inductor-max-autotune", lambda: g(x, w), ex)
    except Exception as e:
        rec(case, slot, "inductor-max-autotune", lambda: (_ for _ in ()).throw(e))


def norm_suite(case, slot, M, N, weight=True):
    import flashinfer
    x = torch.randn(M, N, device=dev, dtype=torch.bfloat16)
    w = (1 + 0.1 * torch.randn(N, device=dev)).to(torch.bfloat16) if weight else torch.ones(N, device=dev, dtype=torch.bfloat16)
    eps = 1e-5
    ex = x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + eps) * w.double()

    def eager():
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * w
    rec(case, slot, "eager", eager, ex)
    rec(case, slot, "torch.compile", torch.compile(eager, dynamic=False), ex)
    rec(case, slot, "flashinfer.rmsnorm", lambda: flashinfer.rmsnorm(x, w, eps), ex)
    rec(case, slot, "flashinfer.rmsnorm(pdl)", lambda: flashinfer.rmsnorm(x, w, eps, enable_pdl=True), ex)
    rec(case, slot, "F.rms_norm", lambda: F.rms_norm(x, (N,), w, eps), ex)


def act_suite(case, slot, M, N, kind):
    import flashinfer
    gu = torch.randn(M, 2 * N, device=dev, dtype=torch.bfloat16)
    g, u = gu.double().chunk(2, -1)
    ex = (F.silu(g) if kind == "silu" else F.gelu(g, approximate="tanh")) * u

    def eager():
        a, b = gu.chunk(2, -1)
        return (F.silu(a) if kind == "silu" else F.gelu(a, approximate="tanh")) * b
    rec(case, slot, "eager", eager, ex)
    rec(case, slot, "torch.compile", torch.compile(eager, dynamic=False), ex)
    if kind == "silu":
        rec(case, slot, "flashinfer.silu_and_mul", lambda: flashinfer.silu_and_mul(gu), ex)
        rec(case, slot, "flashinfer.silu_and_mul(pdl)", lambda: flashinfer.silu_and_mul(gu, enable_pdl=True), ex)
    else:
        rec(case, slot, "flashinfer.gelu_tanh_and_mul", lambda: flashinfer.gelu_tanh_and_mul(gu), ex)
        rec(case, slot, "flashinfer.gelu_tanh_and_mul(pdl)", lambda: flashinfer.gelu_tanh_and_mul(gu, enable_pdl=True), ex)


which = sys.argv[1] if len(sys.argv) > 1 else "all"
suites = []
if which in ("csm", "all"):
    C = "csm"
    suites += [
        lambda C=C: attn_suite(C, "backbone attn decode 1x129 32/8 d64", 1, 129, 32, 8, 64, decode=True),
        lambda C=C: attn_suite(C, "depth attn decode 1x16 8/2 d128 (mid of 1..32)", 1, 16, 8, 2, 128, decode=True),
        lambda C=C: lin_suite(C, "backbone qkv gemv 1x3072x2048", 1, 3072, 2048),
        lambda C=C: lin_suite(C, "backbone gate/up gemv 1x16384x2048", 1, 16384, 2048),
        lambda C=C: lin_suite(C, "backbone down gemv 1x2048x8192", 1, 2048, 8192),
        lambda C=C: lin_suite(C, "depth gate/up gemv 1x16384x1024", 1, 16384, 1024),
        lambda C=C: lin_suite(C, "depth down gemv 1x1024x8192", 1, 1024, 8192),
        lambda C=C: lin_suite(C, "codebook head gemv 1x2051x1024 (x@W)", 1, 2051, 1024, wT=True),
        lambda C=C: norm_suite(C, "rmsnorm 1x2048", 1, 2048),
        lambda C=C: act_suite(C, "silu_and_mul 1x8192", 1, 8192, "silu"),
    ]
if which in ("pi05", "all"):
    C = "pi05"
    mask = torch.ones(50, 1018, dtype=torch.bool, device=dev)
    mask[:, 900:968] = False  # 900 valid prefix tokens of 968
    suites += [
        lambda C=C: attn_suite(C, "expert attn 50x1018 8/1 d256 masked", 50, 1018, 8, 1, 256, mask=mask),
        lambda C=C: lin_suite(C, "qkv 50x2560x1024", 50, 2560, 1024),
        lambda C=C: lin_suite(C, "gate/up 50x8192x1024", 50, 8192, 1024),
        lambda C=C: lin_suite(C, "down 50x1024x4096", 50, 1024, 4096),
        lambda C=C: lin_suite(C, "o_proj 50x1024x2048", 50, 1024, 2048),
        lambda C=C: lin_suite(C, "adaRMS mod fp32 1x3072x1024 (per step)", 1, 3072, 1024, dtype=torch.float32),
        lambda C=C: lin_suite(C, "adaRMS mod fp32 10x3072x1024 (hoisted)", 10, 3072, 1024, dtype=torch.float32),
        lambda C=C: act_suite(C, "gelu_tanh_and_mul 50x4096", 50, 4096, "gelu"),
    ]
if which in ("wp", "all"):
    C = "waypoint"
    suites += [
        lambda C=C: attn_suite(C, "attn 512x8192 32/16 d64 (all layers)", 512, 8192, 32, 16, 64),
        lambda C=C: lin_suite(C, "qkv 512x4096x2048", 512, 4096, 2048),
        lambda C=C: lin_suite(C, "o_proj 512x2048x2048", 512, 2048, 2048),
        lambda C=C: lin_suite(C, "fc1 512x8192x2048", 512, 8192, 2048),
        lambda C=C: lin_suite(C, "fc2 512x2048x8192", 512, 2048, 8192),
        lambda C=C: lin_suite(C, "cond mod 1x6144x2048 (per pass)", 1, 6144, 2048),
        lambda C=C: norm_suite(C, "rms (no weight) 512x2048", 512, 2048, weight=False),
        lambda C=C: norm_suite(C, "per-head rms (no weight) 16384x64", 512 * 32, 64, weight=False),
    ]
for s in suites:
    try:
        s()
    except Exception:
        traceback.print_exc()
json.dump(OUT, open(f"/root/bl/mm/opbench_{which}.json", "w"), indent=1)
