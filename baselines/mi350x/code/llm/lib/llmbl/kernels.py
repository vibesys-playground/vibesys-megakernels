"""Triton kernels for batch-one decode (vendored-style, pure Triton).

* ``wq_gemv``: y[n] = scale[n] * sum_k x[k] q[n, k] for INT8 rows or packed
  INT4 rows (byte j = element 2j low nibble, 2j+1 high nibble, value - 8).
  Output BF16, FP32 accumulation; rows split across programs, no atomics.
* ``moe_gate_up`` / ``moe_down``: the top-k experts of one token read in place
  from the stacked ``[E, I, H]`` / ``[E, H, I]`` expert weights by device
  expert ids (the role of vLLM/SGLang ``fused_moe`` at M=1).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_GEMV_CONFIGS = [triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=s)
                 for bn, bk, w, s in ((4, 512, 4, 3), (8, 512, 4, 3), (16, 256, 4, 3),
                                      (8, 1024, 8, 3), (16, 512, 8, 3), (4, 1024, 4, 4),
                                      (32, 256, 8, 3), (2, 1024, 4, 4))]


@triton.autotune(configs=_GEMV_CONFIGS, key=["N", "K", "BITS"])
@triton.jit
def _wq_gemv_kernel(x, w, scale, out, N, K, BITS: tl.constexpr, BN: tl.constexpr,
                    BK: tl.constexpr):
    pid = tl.program_id(0)
    rn = pid * BN + tl.arange(0, BN)
    nmask = rn < N
    if BITS == 8:
        acc = tl.zeros((BN, BK), dtype=tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            kmask = rk < K
            xv = tl.load(x + rk, mask=kmask, other=0.0).to(tl.float32)
            wv = tl.load(w + rn[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :],
                         other=0).to(tl.float32)
            acc += wv * xv[None, :]
        y = tl.sum(acc, axis=1)
    else:
        KB = K // 2
        acc4 = tl.zeros((BN, BK // 2), dtype=tl.float32)
        for k0 in range(0, KB, BK // 2):
            rb = k0 + tl.arange(0, BK // 2)
            bmask = rb < KB
            byte = tl.load(w + rn[:, None] * KB + rb[None, :],
                           mask=nmask[:, None] & bmask[None, :], other=0x88).to(tl.int32)
            lo = ((byte & 15) - 8).to(tl.float32)
            hi = ((byte >> 4) - 8).to(tl.float32)
            xlo = tl.load(x + 2 * rb, mask=bmask, other=0.0).to(tl.float32)
            xhi = tl.load(x + 2 * rb + 1, mask=bmask, other=0.0).to(tl.float32)
            acc4 += lo * xlo[None, :] + hi * xhi[None, :]
        y = tl.sum(acc4, axis=1)
    y = y * tl.load(scale + rn, mask=nmask, other=0.0)
    tl.store(out + rn, y.to(tl.bfloat16), mask=nmask)


@torch.library.custom_op("llmbl::wq_gemv", mutates_args=())
def wq_gemv(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    """x [K] (or [1, K]) bf16 -> [N] (or [1, N]) bf16."""
    N = w.shape[0]
    K = w.shape[1] * (2 if bits == 4 else 1)
    out = torch.empty(x.shape[:-1] + (N,), device=x.device, dtype=torch.bfloat16)
    grid = lambda meta: (triton.cdiv(N, meta["BN"]),)
    _wq_gemv_kernel[grid](x.contiguous(), w, scale, out, N, K, BITS=bits)
    return out


@wq_gemv.register_fake
def _(x, w, scale, bits):
    return x.new_empty(x.shape[:-1] + (w.shape[0],))


_MOE_CONFIGS = [triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=s)
                for bn, bk, w, s in ((8, 256, 4, 3), (16, 256, 4, 3), (8, 512, 4, 3),
                                     (16, 512, 8, 3), (32, 256, 8, 3), (4, 512, 4, 3),
                                     (4, 1024, 4, 3), (8, 1024, 8, 3))]


@triton.autotune(configs=_MOE_CONFIGS, key=["I", "H"])
@triton.jit
def _moe_gate_up_kernel(x, ids, wg, wu, hidden, I, H, BN: tl.constexpr, BK: tl.constexpr):
    slot = tl.program_id(0)
    pid = tl.program_id(1)
    e = tl.load(ids + slot).to(tl.int64)
    rn = pid * BN + tl.arange(0, BN)
    nmask = rn < I
    accg = tl.zeros((BN, BK), dtype=tl.float32)
    accu = tl.zeros((BN, BK), dtype=tl.float32)
    base = e * I * H
    for k0 in range(0, H, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < H
        xv = tl.load(x + rk, mask=kmask, other=0.0).to(tl.float32)
        off = base + rn[:, None] * H + rk[None, :]
        m2 = nmask[:, None] & kmask[None, :]
        accg += tl.load(wg + off, mask=m2, other=0.0).to(tl.float32) * xv[None, :]
        accu += tl.load(wu + off, mask=m2, other=0.0).to(tl.float32) * xv[None, :]
    g = tl.sum(accg, axis=1).to(tl.bfloat16).to(tl.float32)
    u = tl.sum(accu, axis=1).to(tl.bfloat16).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    tl.store(hidden + slot * I + rn, (s * u).to(tl.bfloat16), mask=nmask)


@triton.autotune(configs=_MOE_CONFIGS, key=["I", "H", "TOPK"])
@triton.jit
def _moe_down_kernel(hidden, ids, probs, wd, resid, out, I, H, TOPK: tl.constexpr,
                     BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rn = pid * BN + tl.arange(0, BN)
    nmask = rn < H
    total = tl.zeros((BN,), dtype=tl.float32)
    for slot in range(TOPK):
        e = tl.load(ids + slot).to(tl.int64)
        p = tl.load(probs + slot)
        acc = tl.zeros((BN, BK), dtype=tl.float32)
        for k0 in range(0, I, BK):
            rk = k0 + tl.arange(0, BK)
            kmask = rk < I
            hv = tl.load(hidden + slot * I + rk, mask=kmask, other=0.0).to(tl.float32)
            wv = tl.load(wd + e * H * I + rn[:, None] * I + rk[None, :],
                         mask=nmask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
            acc += wv * hv[None, :]
        d = tl.sum(acc, axis=1).to(tl.bfloat16).to(tl.float32)
        total += d * p
    r = tl.load(resid + rn, mask=nmask, other=0.0).to(tl.float32)
    y = r + total.to(tl.bfloat16).to(tl.float32)
    tl.store(out + rn, y.to(tl.bfloat16), mask=nmask)


@torch.library.custom_op("llmbl::moe_triton", mutates_args=())
def moe_triton(xn: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor, wg: torch.Tensor,
               wu: torch.Tensor, wd: torch.Tensor, resid: torch.Tensor) -> torch.Tensor:
    """resid + sum_s probs[s] * down_e(silu(gate_e xn) * up_e xn) for the top-k experts."""
    E, I, H = wg.shape
    topk = ids.shape[0]
    hidden = torch.empty((topk, I), device=xn.device, dtype=torch.bfloat16)
    _moe_gate_up_kernel[lambda m: (topk, triton.cdiv(I, m["BN"]))](
        xn.contiguous(), ids, wg, wu, hidden, I, H)
    out = torch.empty_like(resid)
    _moe_down_kernel[lambda m: (triton.cdiv(H, m["BN"]),)](
        hidden, ids, probs.float().contiguous(), wd, resid.contiguous(), out, I, H, TOPK=topk)
    return out


@moe_triton.register_fake
def _(xn, ids, probs, wg, wu, wd, resid):
    return torch.empty_like(resid)


@torch.library.custom_op("llmbl::moe_aiter", mutates_args=())
def moe_aiter(xn: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor, w13: torch.Tensor,
              w2: torch.Tensor) -> torch.Tensor:
    """sum_s probs[s] * down_e(silu(gate_e xn) * up_e xn) by AITER fused_moe (one token).

    w13 / w2 must be pre-shuffled with ``aiter.ops.shuffle.shuffle_weight(w, (16, 16))`` (see
    ``moe_aiter_pack``): on this AITER the CK 2-stage kernel without pre-shuffle returns wrong
    results for these shapes (probe: rel. err 1.4 unshuffled, 4e-3 shuffled)."""
    from aiter.fused_moe import fused_moe
    w13.is_shuffled = True  # the per-layer slice loses the attribute set by shuffle_weight
    w2.is_shuffled = True
    out = fused_moe(xn[None].contiguous(), w13, w2, probs[None].float().contiguous(),
                    ids[None].to(torch.int32).contiguous())
    return out[0].to(xn.dtype)


@moe_aiter.register_fake
def _(xn, ids, probs, w13, w2):
    return torch.empty_like(xn)


def moe_aiter_pack(wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor):
    """[.., E, I, H] gate/up and [.., E, H, I] down -> AITER's shuffled w13 [.., E, 2I, H], w2."""
    from aiter.ops.shuffle import shuffle_weight
    return shuffle_weight(torch.cat((wg, wu), dim=-2), (16, 16)), shuffle_weight(wd, (16, 16))
