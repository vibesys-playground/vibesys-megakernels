"""Per-op backends for ROCm (MI350X).  Each op slot has several implementations selectable by name.

Ported from the B300 baselines (megakernel-experiments-lor), with the NVIDIA libraries replaced
by their ROCm counterparts:

  FlashInfer rmsnorm         -> AITER ``rms_norm`` (CK)
  FlashInfer decode/prefill  -> AITER ``flash_attn_func`` (CK / asm FAv3), AITER Triton MHA,
                                flash-attention 2.8.3 (Triton AMD backend)
  FlashInfer mm_bf16         -> AITER ``tgemm`` (tuned: hipBLASLt / skinny wvSplitK / asm),
                                AITER Triton ``gemm_a16w16``
  cuBLAS                     -> hipBLASLt (default) or rocBLAS (``torch.backends.cuda.preferred_blas_library``)

Library calls are wrapped as torch custom ops so torch.compile traces around them.
AMD has no PDL, so there is no PDL switch.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from megabench.tasks.common import attention as ref_attention
from megabench.tasks.common import rms as ref_rms


# ---------------------------------------------------------------- RMSNorm
@torch.library.custom_op("llmbl::aiter_rmsnorm", mutates_args=())
def aiter_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, gemma: bool) -> torch.Tensor:
    import aiter
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    weight = (w.float() + 1.0).to(w.dtype) if gemma else w
    return aiter.rms_norm(x2, weight, eps).view(shape)


@aiter_rmsnorm.register_fake
def _(x, w, eps, gemma):
    return torch.empty_like(x)


def rmsnorm(kind: str, x, w, eps=1e-6, gemma=False):
    if kind == "aiter":
        return aiter_rmsnorm(x, w, eps, gemma)
    if kind == "frms" and not gemma:
        return F.rms_norm(x, (x.shape[-1],), w, eps)
    return ref_rms(x, w, eps, gemma=gemma)


# ---------------------------------------------------------------- attention
# Decode: q [qh, d] (or [rows, qh, d]), kcache/vcache [ctx, kvh, d] (cached part),
# k, v [kvh, d] (or [rows, kvh, d]) new keys.  Output [rows?, qh, d].
# Multi-row (spec verify) is causal with the rows at the end of the keys, which is the
# bottom-right-aligned causal mask of flash-attention when seqlen_q < seqlen_k.

@torch.library.custom_op("llmbl::fa_lib", mutates_args=())
def fa_lib(q: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor, sm_scale: float, causal: bool,
           lib: str) -> torch.Tensor:
    """q [rows, qh, d], ks/vs [T, kvh, d] -> [rows, qh, d]."""
    qq, kk, vv = q[None].contiguous(), ks[None].contiguous(), vs[None].contiguous()
    if lib == "aiter":
        import aiter
        o = aiter.flash_attn_func(qq, kk, vv, softmax_scale=sm_scale, causal=causal)
    elif lib == "aiter-tri":
        from aiter.ops.triton.mha import flash_attn_func
        o = flash_attn_func(qq, kk, vv, softmax_scale=sm_scale, causal=causal)
    elif lib == "fa2-tri":
        from flash_attn import flash_attn_func
        o = flash_attn_func(qq, kk, vv, softmax_scale=sm_scale, causal=causal)
    else:
        raise ValueError(lib)
    if isinstance(o, (tuple, list)):
        o = o[0]
    return o[0]


@fa_lib.register_fake
def _(q, ks, vs, sm_scale, causal, lib):
    return torch.empty_like(q)


def _sdpa(q, ks, vs, scale, backend, mask=None):
    """q [rows, qh, d], ks [T, kvh, d] -> [rows, qh, d]."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if backend == "auto":
        qq, kk, vv = q.transpose(0, 1)[None], ks.transpose(0, 1)[None], vs.transpose(0, 1)[None]
        o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, scale=scale,
                                           enable_gqa=kk.shape[1] != qq.shape[1])
        return o[0].transpose(0, 1)
    b = {"math": SDPBackend.MATH, "flash": SDPBackend.FLASH_ATTENTION,
         "efficient": SDPBackend.EFFICIENT_ATTENTION}[backend]
    qq = q.transpose(0, 1)[None]
    kk = ks.transpose(0, 1)[None]
    vv = vs.transpose(0, 1)[None]
    if backend != "math" and kk.shape[1] != qq.shape[1]:
        g = qq.shape[1] // kk.shape[1]
        kk = kk.repeat_interleave(g, dim=1)
        vv = vv.repeat_interleave(g, dim=1)
        gqa = False
    else:
        gqa = kk.shape[1] != qq.shape[1]
    with sdpa_kernel([b]):
        o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, scale=scale,
                                           enable_gqa=gqa)
    return o[0].transpose(0, 1)


def attend(kind: str, q, k, v, kcache, vcache, scale, causal_rows: int = 0, mask=None):
    """kind: ref | sdpa-<auto|math|flash|efficient> | aiter | aiter-tri | fa2-tri.

    Single-token decode when q is 2-D; multi-row (causal on the last rows) when 3-D.
    ``mask`` is the boolean visible mask for multi-row ref/sdpa.
    """
    single = q.dim() == 2
    k3 = k[None] if single else k
    v3 = v[None] if single else v
    ks = torch.cat((kcache, k3), 0)
    vs = torch.cat((vcache, v3), 0)
    if kind == "ref":
        return ref_attention(q, ks, vs, scale=scale, allowed=mask)
    if kind.startswith("sdpa-"):
        q3 = q[None] if single else q
        o = _sdpa(q3, ks, vs, scale, kind[5:], None if single else mask)
        return o[0] if single else o
    if kind in ("aiter", "aiter-tri", "fa2-tri"):
        q3 = q[None] if single else q
        o = fa_lib(q3, ks, vs, scale, not single, kind)
        return o[0] if single else o
    raise ValueError(kind)


# ---------------------------------------------------------------- GEMV / small-M GEMM
@torch.library.custom_op("llmbl::lib_mm", mutates_args=())
def lib_mm(x: torch.Tensor, w: torch.Tensor, backend: str) -> torch.Tensor:
    """x [M, K] @ w[N, K].T with a library GEMM."""
    if backend == "tgemm":
        from aiter.tuned_gemm import tgemm
        return tgemm.mm(x.contiguous(), w)
    if backend == "tri":
        from aiter.ops.triton.gemm_a16w16 import gemm_a16w16
        return gemm_a16w16(x.contiguous(), w)
    raise ValueError(backend)


@lib_mm.register_fake
def _(x, w, backend):
    return x.new_empty((x.shape[0], w.shape[0]))


def mv(kind: str, w, x):
    """w [N, K] times x [K] -> [N].  kind: blas | aiter-tgemm | aiter-tri."""
    if kind.startswith("aiter-"):
        return lib_mm(x[None], w, kind[6:])[0]
    return w @ x


def mm(kind: str, x, w):
    """x [M, K] @ w[N, K].T -> [M, N]."""
    if kind.startswith("aiter-"):
        return lib_mm(x, w, kind[6:])
    return x @ w.T
