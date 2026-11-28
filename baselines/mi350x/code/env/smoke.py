"""Smoke test of the ROCm kernel libraries for the per-layer baselines: does each op build
(AITER JIT), run on this GPU, and match the PyTorch reference? Prints one line per op."""
import time, traceback, torch, torch.nn.functional as F

dev = "cuda"
torch.manual_seed(0)
print("device", torch.cuda.get_device_name(), torch.__version__, flush=True)


def t_ms(fn, n=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(n):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / n * 1000  # us


def check(name, fn, ref):
    t0 = time.time()
    try:
        out = fn()
        torch.cuda.synchronize()
        built = time.time() - t0
        r = ref()
        err = ((out.float() - r.float()).norm() / r.float().norm()).item()
        print(f"OK   {name:40s} build+first {built:7.1f}s  rel_err {err:.2e}  "
              f"{t_ms(fn):8.1f} us (torch {t_ms(ref):8.1f} us)", flush=True)
    except Exception as exc:
        print(f"FAIL {name:40s} {type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}", flush=True)
        traceback.print_exc(limit=3)


import aiter  # noqa: E402

x = torch.randn(1, 1024, device=dev, dtype=torch.bfloat16)
w = torch.randn(1024, device=dev, dtype=torch.bfloat16)
check("aiter.rms_norm", lambda: aiter.rms_norm(x, w, 1e-6), lambda: F.rms_norm(x, (1024,), w, 1e-6))

# decode attention, GQA 16/8, d=128, ctx 129
q = torch.randn(1, 1, 16, 128, device=dev, dtype=torch.bfloat16)
k = torch.randn(1, 129, 8, 128, device=dev, dtype=torch.bfloat16)
v = torch.randn(1, 129, 8, 128, device=dev, dtype=torch.bfloat16)
sdpa = lambda: F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), enable_gqa=True).transpose(1, 2)
check("aiter.flash_attn_func (CK) decode", lambda: aiter.flash_attn_func(q, k, v, causal=False), sdpa)
qp = torch.randn(1, 5, 32, 128, device=dev, dtype=torch.bfloat16)
kp = torch.randn(1, 133, 8, 128, device=dev, dtype=torch.bfloat16)
vp = torch.randn(1, 133, 8, 128, device=dev, dtype=torch.bfloat16)
check("aiter.flash_attn_func (CK) causal k=5", lambda: aiter.flash_attn_func(qp, kp, vp, causal=True),
      lambda: F.scaled_dot_product_attention(qp.transpose(1, 2), kp.transpose(1, 2), vp.transpose(1, 2), enable_gqa=True,
                                             attn_mask=torch.ones(5, 133, dtype=torch.bool, device=dev).tril(128)).transpose(1, 2))
try:
    from flash_attn import flash_attn_func as fa_func
    check("flash_attn (triton amd) decode", lambda: fa_func(q, k, v, causal=False), sdpa)
except Exception as exc:
    print("FAIL flash_attn import", exc)
try:
    from aiter.ops.triton.mha import flash_attn_func as tri_fa
    check("aiter.ops.triton.mha decode", lambda: tri_fa(q, k, v, causal=False), sdpa)
except Exception as exc:
    print("FAIL aiter triton mha import", exc)

for be in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH"):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    def run(be=be):
        with sdpa_kernel(getattr(SDPBackend, be)):
            return sdpa()
    check(f"sdpa[{be}] decode", run, sdpa)

# GEMV / GEMM
a = torch.randn(1, 1024, device=dev, dtype=torch.bfloat16)
W = torch.randn(4096, 1024, device=dev, dtype=torch.bfloat16)
try:
    from aiter.tuned_gemm import tgemm
    check("aiter tgemm.mm 1x1024x4096", lambda: tgemm.mm(a, W), lambda: F.linear(a, W))
except Exception as exc:
    print("FAIL tgemm import", exc)
try:
    from aiter.ops.triton.gemm_a16w16 import gemm_a16w16
    check("aiter triton gemm_a16w16", lambda: gemm_a16w16(a, W), lambda: F.linear(a, W))
except Exception as exc:
    print("FAIL gemm_a16w16 import", exc)
for lib in ("hipblaslt", "cublas"):
    try:
        torch.backends.cuda.preferred_blas_library(lib)
        check(f"F.linear [{lib}]", lambda: F.linear(a, W), lambda: a.float() @ W.float().t())
    except Exception as exc:
        print("FAIL blas", lib, exc)
torch.backends.cuda.preferred_blas_library("hipblaslt")

# W8A16 weight-only (int8 weight, per-channel scale)
Wq = torch.randint(-127, 127, (4096, 1024), device=dev, dtype=torch.int8)
sc = torch.rand(4096, device=dev, dtype=torch.bfloat16) * 0.01
ref8 = lambda: F.linear(a, (Wq.to(torch.bfloat16) * sc[:, None]))
check("torch._weight_int8pack_mm", lambda: torch._weight_int8pack_mm(a, Wq, sc), ref8)
try:
    from aiter.ops.triton.gemm_a16w8 import gemm_a16w8  # may not exist
    check("aiter triton gemm_a16w8", lambda: gemm_a16w8(a, Wq, sc), ref8)
except Exception as exc:
    print("INFO no aiter gemm_a16w8:", type(exc).__name__, str(exc)[:120])

# MoE: 128 experts, top-8, hidden 2048, inter 768 (Qwen3-30B-A3B)
E, topk, H, I = 128, 8, 2048, 768
xm = torch.randn(1, H, device=dev, dtype=torch.bfloat16)
w1 = torch.randn(E, 2 * I, H, device=dev, dtype=torch.bfloat16) * 0.02
w2 = torch.randn(E, H, I, device=dev, dtype=torch.bfloat16) * 0.02
logits = torch.randn(1, E, device=dev)
tw, ti = torch.topk(logits.softmax(-1), topk)
tw = (tw / tw.sum(-1, keepdim=True)).float()
ti = ti.to(torch.int32)


def moe_ref():
    out = torch.zeros(1, H, device=dev, dtype=torch.float32)
    for j in range(topk):
        e = ti[0, j].item()
        g, u = (xm @ w1[e].t()).chunk(2, -1)
        out += tw[0, j] * (F.silu(g) * u) @ w2[e].t()
    return out.to(torch.bfloat16)


try:
    from aiter.fused_moe import fused_moe
    check("aiter.fused_moe bf16", lambda: fused_moe(xm, w1, w2, tw, ti), moe_ref)
except Exception as exc:
    print("FAIL fused_moe import", exc); traceback.print_exc(limit=3)
try:
    check("torch._grouped_mm", lambda: torch._grouped_mm(xm.expand(topk, H).contiguous().view(topk, 1, H), w1[ti[0].long()].transpose(1, 2)).sum(0),
          lambda: torch.stack([xm @ w1[e].t() for e in ti[0].tolist()]).sum(0))
except Exception as exc:
    print("FAIL grouped_mm", exc)

# rope
try:
    from aiter.ops.triton.rope import rope_fwd  # noqa: F401
    print("OK   aiter triton rope importable")
except Exception as exc:
    print("INFO aiter triton rope:", type(exc).__name__, str(exc)[:120])
print("done", flush=True)
