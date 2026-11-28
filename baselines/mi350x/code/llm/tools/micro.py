#!/usr/bin/env python3
"""Per-op microbenchmarks at each case's exact shapes.

micro.py SECTION [SECTION...]   sections: gemv-<case>, attn-<case>, norm-<case>, moe, quant-<w8|w4>
Each candidate runs once per layer over the real stacked per-layer weights (so the
weights stream from HBM, not L2), captured in one HIP graph; the reported time is
replay time / layers (us).  Error: max abs / relative-L2 vs an FP32 computation
of the same op on layer 0.  Prints JSON lines to stdout.  Ported to ROCm (AITER, flash-attn Triton, hipBLASLt/rocBLAS).
"""
import json, math, sys, time, traceback
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import torch
import torch.nn.functional as F
from megabench.cases import CASES

C = dict(dense="dense-step-qwen3-06b-b1-s128", moe="moe-step-qwen3-30b-a3b-b1-s128",
         w8="quant-step-gemma3-4b-w8-b1-s128", w4="quant-step-gemma3-4b-w4-b1-s128",
         spec="spec-target-step-llama31-8b-k4")
dev = "cuda"
torch.manual_seed(0)


def case_of(cs):
    return next(c for c in CASES if c.id == C[cs])


def gbench(fn, L, reps=20):
    """fn(l) for l in range(L), graph-captured; returns us per call and eager us per call."""
    for l in range(L):
        fn(l)
    torch.cuda.synchronize()
    # eager per-call (launch-bound) time
    t0 = time.perf_counter()
    for _ in range(3):
        for l in range(L):
            fn(l)
    torch.cuda.synchronize()
    eager_us = (time.perf_counter() - t0) / (3 * L) * 1e6
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for l in range(L):
            fn(l)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for l in range(L):
            fn(l)
    for _ in range(3):
        g.replay()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(); a.record(); g.replay(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2] * 1000 / L, eager_us


def err(out, ref):
    out, ref = out.double().flatten(), ref.double().flatten()
    return float((out - ref).abs().max()), float((out - ref).norm() / ref.norm().clamp_min(1e-30))


def emit(section, slot, shape, backend, fn, L, ref_fn=None, note=""):
    rec = {"section": section, "slot": slot, "shape": shape, "backend": backend, "note": note}
    try:
        if ref_fn is not None:
            o = fn(0); r = ref_fn(0)
            rec["max_abs_err"], rec["rel_l2_err"] = err(o, r)
        rec["graph_us"], rec["eager_us"] = gbench(fn, L)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    print(json.dumps(rec), flush=True)
    torch.cuda.empty_cache()


# --------------------------------------------------------------- GEMV (bf16)
def gemv_backends():
    from llmbl import ops
    comp = {}

    def compiled(W, x):
        key = (tuple(W.shape),)
        if key not in comp:
            comp[key] = torch.compile(lambda W, x: F.linear(x, W), mode="max-autotune-no-cudagraphs",
                                      dynamic=False)
        return comp[key](W, x)

    def blas(lib, f):
        def run(W, x):
            torch.backends.cuda.preferred_blas_library(lib)
            return f(W, x)
        return run

    lin = lambda W, x: F.linear(x, W)
    wx = lambda W, x: (W @ x[0])[None] if x.shape[0] == 1 else x @ W.T
    return {
        "hipblaslt(W@x)": blas("hipblaslt", wx),
        "hipblaslt(F.linear)": blas("hipblaslt", lin),
        "rocblas(F.linear)": blas("cublas", lin),
        "inductor-max-autotune": blas("hipblaslt", compiled),
        "aiter.tgemm": lambda W, x: ops.lib_mm(x, W, "tgemm"),
        "aiter.triton.gemm_a16w16": lambda W, x: ops.lib_mm(x, W, "tri"),
    }


def sec_gemv(cs):
    from megabench.tasks.workloads import make_inputs
    case = case_of(cs)
    p = case.params
    rows = p["draft_depth"] + 1 if cs == "spec" else 1
    t = make_inputs(case, 1, dev)
    mats = {}
    for n in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
        if n in t and t[n].dtype == torch.bfloat16:
            mats[n] = t[n]
    if "wq" in mats:
        mats["wqkv(fused)"] = torch.cat((t["wq"], t["wk"], t["wv"]), 1)
    if "wg" in mats and cs != "moe":
        mats["wgu(fused)"] = torch.cat((t["wg"], t["wu"]), 1)
    if cs == "moe":
        mats.pop("wg", None); mats.pop("wu", None); mats.pop("wd", None)
        mats["wrt(router)"] = t["wrt"]
    head = t.get("lm_head", t["embed"])
    mats["lm_head"] = head[None]
    for name, W in mats.items():
        L = W.shape[0]
        K = W.shape[2]
        x = (torch.randn(rows, K, device=dev) * 0.5).to(torch.bfloat16)
        for be, f in gemv_backends().items():
            emit(f"gemv-{cs}", name, [rows, *W.shape[1:]], be,
                 lambda l, f=f, W=W: f(W[l], x), L,
                 lambda l, W=W: x.float() @ W[l].float().T)
        del W
    del t, mats
    torch.cuda.empty_cache()


# --------------------------------------------------------------- attention
def sec_attn(cs):
    from llmbl import ops
    case = case_of(cs)
    p = case.params
    qh, kvh, d, ctx, L = p["q_heads"], p["kv_heads"], p["head_dim"], p["context"], p["layers"]
    rows = p["draft_depth"] + 1 if cs == "spec" else 1
    scale = (p.get("query_pre_attn_scalar", d) ** -0.5)
    kc = (torch.randn(L, ctx, kvh, d, device=dev) * 0.5).to(torch.bfloat16)
    vc = (torch.randn(L, ctx, kvh, d, device=dev) * 0.5).to(torch.bfloat16)
    shp = (rows, qh, d) if rows > 1 else (qh, d)
    kshp = (rows, kvh, d) if rows > 1 else (kvh, d)
    q = torch.randn(shp, device=dev).to(torch.bfloat16)
    k = torch.randn(kshp, device=dev).to(torch.bfloat16)
    v = torch.randn(kshp, device=dev).to(torch.bfloat16)
    mask = None
    if rows > 1:
        pos = torch.arange(ctx, ctx + rows, device=dev)
        mask = ~(torch.arange(ctx + rows, device=dev)[None, :] > pos[:, None])

    def ref(l):
        k3 = k[None] if rows == 1 else k
        v3 = v[None] if rows == 1 else v
        ks = torch.cat((kc[l], k3)).float(); vs = torch.cat((vc[l], v3)).float()
        qq = (q[None] if rows == 1 else q).float()
        g = qh // kvh
        ks = ks.repeat_interleave(g, 1); vs = vs.repeat_interleave(g, 1)
        s = torch.einsum("rhd,thd->hrt", qq, ks) * scale
        if mask is not None:
            s = s.masked_fill(~mask[None], -torch.inf)
        o = torch.einsum("hrt,thd->rhd", s.softmax(-1), vs)
        return o[0] if rows == 1 else o
    kinds = ["ref", "sdpa-auto", "sdpa-math", "sdpa-flash", "sdpa-efficient", "aiter", "aiter-tri", "fa2-tri"]
    for kind in kinds:
        emit(f"attn-{cs}", "attention", [rows, qh, kvh, d, ctx + rows], kind,
             lambda l, kind=kind: ops.attend(kind, q, k, v, kc[l], vc[l], scale, mask=mask), L, ref)
    # flex attention (compiled)
    try:
        from torch.nn.attention.flex_attention import flex_attention, create_block_mask
        flex = torch.compile(flex_attention, dynamic=False)
        T = ctx + rows

        def mm(b, h, qi, ki):
            return ki <= qi + ctx
        bm = create_block_mask(mm, 1, 1, rows, T, device=dev)

        def flexrun(l):
            k3 = k[None] if rows == 1 else k
            v3 = v[None] if rows == 1 else v
            ks = torch.cat((kc[l], k3)).transpose(0, 1)[None]
            vs = torch.cat((vc[l], v3)).transpose(0, 1)[None]
            qq = (q[None] if rows == 1 else q).transpose(0, 1)[None]
            o = flex(qq, ks, vs, block_mask=bm, scale=scale, enable_gqa=True)[0].transpose(0, 1)
            return o[0] if rows == 1 else o
        emit(f"attn-{cs}", "attention", [rows, qh, kvh, d, ctx + rows], "flex_attention(compiled)",
             flexrun, L, ref)
    except Exception as e:
        print(json.dumps({"section": f"attn-{cs}", "backend": "flex_attention", "error": str(e)[:300]}))


# --------------------------------------------------------------- norms
def sec_norm(cs):
    from llmbl import ops
    case = case_of(cs)
    p = case.params
    h, L = p["hidden"], p["layers"]
    gemma = cs in ("w8", "w4")
    rows = p["draft_depth"] + 1 if cs == "spec" else 1
    x = torch.randn(rows, h, device=dev).to(torch.bfloat16)
    w = (1 + 0.1 * torch.randn(L, h, device=dev)).to(torch.bfloat16)
    comp = torch.compile(lambda x, w: ops.rmsnorm("ref", x, w, 1e-6, gemma), dynamic=False)

    def ref(l):
        xf = x.float()
        n = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)
        return n * ((1 + w[l].float()) if gemma else w[l].float())
    for kind, f in (("ref(eager)", lambda l: ops.rmsnorm("ref", x, w[l], 1e-6, gemma)),
                    ("aiter", lambda l: ops.rmsnorm("aiter", x, w[l], 1e-6, gemma)),
                    ("inductor", lambda l: comp(x, w[l]))):
        emit(f"norm-{cs}", "rmsnorm", [rows, h], kind, f, L, ref)


# --------------------------------------------------------------- MoE
def sec_moe(nl=8):
    from llmbl.kernels import moe_triton, moe_aiter, moe_aiter_pack
    case = case_of("moe")
    p = case.params
    E, I, H, topk = p["experts"], p["intermediate"], p["hidden"], p["topk"]
    g = torch.Generator(device=dev).manual_seed(0)
    wg = (torch.randn(nl, E, I, H, device=dev, generator=g) * H ** -0.5).to(torch.bfloat16)
    wu = (torch.randn(nl, E, I, H, device=dev, generator=g) * H ** -0.5).to(torch.bfloat16)
    wd = (torch.randn(nl, E, H, I, device=dev, generator=g) * I ** -0.5).to(torch.bfloat16)
    xn = torch.randn(H, device=dev).to(torch.bfloat16)
    resid = torch.randn(H, device=dev).to(torch.bfloat16)
    ids = torch.randperm(E, device=dev)[:topk]
    probs = torch.softmax(torch.randn(topk, device=dev), -1)

    def ref(l):
        gate = wg[l][ids].float() @ xn.float(); up = wu[l][ids].float() @ xn.float()
        hdn = F.silu(gate) * up
        return resid.float() + ((wd[l][ids].float() @ hdn[:, :, None])[..., 0] * probs[:, None]).sum(0)

    def gather(l):
        gate = wg[l].index_select(0, ids) @ xn
        up = wu[l].index_select(0, ids) @ xn
        hidden = F.silu(gate) * up
        down = (wd[l].index_select(0, ids) @ hidden.unsqueeze(-1)).squeeze(-1)
        acc = torch.zeros_like(resid, dtype=torch.float32)
        for s in range(topk):
            acc = acc + down[s].float() * probs[s]
        return resid + acc.to(resid.dtype)
    sh = [1, E, topk, I, H]
    emit("moe", "experts", sh, "gather(index_select)+bmm", gather, nl, ref)
    emit("moe", "experts", sh, "triton-inplace(llmbl)", lambda l: moe_triton(xn, ids, probs, wg[l], wu[l], wd[l], resid), nl, ref)
    def grouped(l):
        order = torch.argsort(ids)
        ids_sorted = ids[order]
        counts = torch.zeros(E, device=dev, dtype=torch.int32).scatter_add_(0, ids_sorted, torch.ones_like(ids_sorted, dtype=torch.int32))
        offs = counts.cumsum(0, dtype=torch.int32)
        a = xn[None].expand(topk, -1).contiguous()
        gate = torch._grouped_mm(a, wg[l].transpose(1, 2), offs=offs)
        up = torch._grouped_mm(a, wu[l].transpose(1, 2), offs=offs)
        down = torch._grouped_mm(F.silu(gate) * up, wd[l].transpose(1, 2), offs=offs)
        ps = probs[order]
        acc = torch.zeros_like(resid, dtype=torch.float32)
        for s_ in range(topk):
            acc = acc + down[s_].float() * ps[s_]
        return resid + acc.to(resid.dtype)
    emit("moe", "experts", sh, "torch._grouped_mm", grouped, nl, ref)
    w13, w2s = moe_aiter_pack(wg, wu, wd)
    emit("moe", "experts", sh, "aiter.fused_moe(shuffled)", lambda l: resid + moe_aiter(xn, ids, probs, w13[l], w2s[l]), nl, ref)
    del w13, w2s
    # router: fp32 GEMV of [E, H] + topk + softmax
    wrt = (torch.randn(nl, E, H, device=dev, generator=g) * H ** -0.5).to(torch.bfloat16)

    def router(l):
        r = wrt[l].float() @ xn.float()
        v_, i_ = torch.topk(r, topk)
        return torch.softmax(v_, -1)
    emit("moe", "router", [E, H], "eager(fp32 gemv+topk+softmax)", router, nl)
    rc = torch.compile(router, mode="max-autotune-no-cudagraphs", dynamic=False)
    emit("moe", "router", [E, H], "inductor", rc, nl)


# --------------------------------------------------------------- quantized GEMV
def sec_quant(cs):
    from megabench.tasks.workloads import make_inputs
    from megabench.tasks.gemma import dequant
    from megabench.baselines import _w8a16_linear
    from llmbl.kernels import wq_gemv
    case = case_of(cs)
    bits = case.params["bits"]
    t = make_inputs(case, 1, dev)
    for name in ("wq", "wk", "wo", "wg", "wd"):
        W, S = t[name], t[f"{name}_scale"]
        L, N = W.shape[:2]
        K = W.shape[2] * (2 if bits == 4 else 1)
        x = torch.randn(K, device=dev).to(torch.bfloat16)
        ref = lambda l, W=W, S=S: dequant(W[l], S[l], bits) @ x.float()
        shape = [1, N, K]
        emit(f"quant-{cs}", name, shape, "dequant+cublas (reference math)",
             lambda l, W=W, S=S: dequant(W[l], S[l], bits).to(torch.bfloat16) @ x, L, ref)
        emit(f"quant-{cs}", name, shape, "triton-gemv(llmbl)",
             lambda l, W=W, S=S: wq_gemv(x, W[l], S[l], bits), L, ref)
        if bits == 8:
            emit(f"quant-{cs}", name, shape, "triton-w8a16(harness)",
                 lambda l, W=W, S=S: _w8a16_linear(x[None], W[l], S[l])[0], L, ref)
            S16 = S.to(torch.bfloat16)
            emit(f"quant-{cs}", name, shape, "torch._weight_int8pack_mm (bf16 scales)",
                 lambda l, W=W: torch._weight_int8pack_mm(x[None], W[l], S16[l])[0], L, ref)
            Wd = (W.float() * S[..., None]).to(torch.bfloat16) if W.numel() < 2**31 else None
            if Wd is not None:
                emit(f"quant-{cs}", name, shape, "prepacked bf16 dequant + cublas (NOT W8A16 traffic)",
                     lambda l: Wd[l] @ x, L, ref)
                del Wd
        else:
            # torch int4pack: needs [N, K/2] uint8 in its own nibble order, repacked once
            try:
                lo = (W & 15).to(torch.int32); hi = (W >> 4).to(torch.int32)
                q = torch.stack((lo, hi), -1).flatten(-2)  # [L, N, K] values 0..15 (value-8 = int)
                packs, sz = [], []
                gs = 128
                for l in range(L):
                    packed = torch._convert_weight_to_int4pack(
                        ((q[l][:, ::2] << 4) | q[l][:, 1::2]).to(torch.uint8), 8)
                    packs.append(packed)
                    s = S[l].to(torch.bfloat16)[None, :, None].expand(K // gs, N, 1)
                    z = torch.zeros_like(s)
                    sz.append(torch.cat((s, z), -1).contiguous())
                emit(f"quant-{cs}", name, shape, "torch._weight_int4pack_mm (tinygemm, g128, bf16 scales)",
                     lambda l: torch._weight_int4pack_mm(x[None], packs[l], gs, sz[l])[0], L, ref)
                del packs, sz, q
            except Exception as e:
                print(json.dumps({"section": f"quant-{cs}", "slot": name, "backend": "int4pack", "error": str(e)[:300]}))
        torch.cuda.empty_cache()
    del t
    torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode():
        for sec in sys.argv[1:]:
            kind, _, cs = sec.partition("-")
            try:
                {"gemv": sec_gemv, "attn": sec_attn, "norm": sec_norm, "quant": sec_quant}[kind](cs) \
                    if kind != "moe" else sec_moe()
            except Exception as e:
                print(json.dumps({"section": sec, "error": f"{type(e).__name__}: {str(e)[:500]}"}))
                traceback.print_exc(limit=4)
