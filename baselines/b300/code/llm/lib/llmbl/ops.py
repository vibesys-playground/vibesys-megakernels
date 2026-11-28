"""Per-op backends.  Each op slot has several implementations selectable by name.

FlashInfer calls are wrapped as torch custom ops so torch.compile can trace
around them; they read ``runner.PDL`` for ``enable_pdl`` where offered.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from megabench.tasks.common import attention as ref_attention
from megabench.tasks.common import rms as ref_rms

from .runner import PDL


def _pdl():
    return bool(PDL["on"])


# ---------------------------------------------------------------- RMSNorm
@torch.library.custom_op("llmbl::fi_rmsnorm", mutates_args=())
def fi_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, gemma: bool) -> torch.Tensor:
    import flashinfer
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).contiguous()
    if gemma:
        out = flashinfer.gemma_rmsnorm(x2, w, eps, enable_pdl=_pdl())
    else:
        out = flashinfer.rmsnorm(x2, w, eps, enable_pdl=_pdl())
    return out.view(shape)


@fi_rmsnorm.register_fake
def _(x, w, eps, gemma):
    return torch.empty_like(x)


def rmsnorm(kind: str, x, w, eps=1e-6, gemma=False):
    if kind == "fi":
        return fi_rmsnorm(x, w, eps, gemma)
    return ref_rms(x, w, eps, gemma=gemma)


# ---------------------------------------------------------------- attention
# Decode: q [qh, d] (or [rows, qh, d]), kcache/vcache [ctx, kvh, d] (cached part),
# k, v [kvh, d] (or [rows, kvh, d]) new keys.  Output [rows?, qh, d].

@torch.library.custom_op("llmbl::fi_decode", mutates_args=())
def fi_decode(q: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor, sm_scale: float,
              tensor_cores: bool) -> torch.Tensor:
    import flashinfer
    return flashinfer.single_decode_with_kv_cache(q, ks, vs, kv_layout="NHD",
                                                  use_tensor_cores=tensor_cores, sm_scale=sm_scale)


@fi_decode.register_fake
def _(q, ks, vs, sm_scale, tensor_cores):
    return torch.empty_like(q)


@torch.library.custom_op("llmbl::fi_prefill", mutates_args=())
def fi_prefill(q: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor, sm_scale: float,
               backend: str) -> torch.Tensor:
    import flashinfer
    return flashinfer.single_prefill_with_kv_cache(q, ks, vs, causal=True, kv_layout="NHD",
                                                   sm_scale=sm_scale, backend=backend)


@fi_prefill.register_fake
def _(q, ks, vs, sm_scale, backend):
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
         "efficient": SDPBackend.EFFICIENT_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}[backend]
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
    """kind: ref | sdpa-<backend> | fi | fi-tc | fi-prefill-<backend>.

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
    if kind in ("fi", "fi-tc"):
        assert single
        return fi_decode(q, ks, vs, scale, kind == "fi-tc")
    if kind.startswith("fi-prefill"):
        backend = kind.split("-", 2)[2] if kind.count("-") >= 2 else "auto"
        q3 = q[None] if single else q
        o = fi_prefill(q3.contiguous(), ks, vs, scale, backend)
        return o[0] if single else o
    raise ValueError(kind)


# ---------------------------------------------------------------- GEMV / small-M GEMM
@torch.library.custom_op("llmbl::fi_mm", mutates_args=())
def fi_mm(x: torch.Tensor, w: torch.Tensor, backend: str) -> torch.Tensor:
    """x [M, K] @ w[N, K].T via flashinfer.mm_bf16."""
    import flashinfer
    return flashinfer.mm_bf16(x.contiguous(), w.T, pdl=_pdl(), backend=backend)


@fi_mm.register_fake
def _(x, w, backend):
    return x.new_empty((x.shape[0], w.shape[0]))


def mv(kind: str, w, x):
    """w [N, K] times x [K] -> [N]."""
    if kind.startswith("fi-"):
        return fi_mm(x[None], w, kind[3:])[0]
    return w @ x


def mm(kind: str, x, w):
    """x [M, K] @ w[N, K].T -> [M, N]."""
    if kind.startswith("fi-"):
        return fi_mm(x, w, kind[3:])
    return x @ w.T
