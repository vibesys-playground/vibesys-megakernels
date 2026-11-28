"""Feasibility probe: decode attention variants under torch.compile(backend="neuron").

    python nki_probe_attn.py [--layers 28 --q-heads 4 --kv-heads 2 --context 128 --tokens 1]

One TP4 rank of the dense case by default: one new token attending to a 128-token cache
plus itself, GQA. Variants (all compiled, 28 layers chained):

- ``manual``: the harness baseline's ``attention`` (repeat_interleave GQA, BF16 scores,
  FP32 softmax).
- ``sdpa``: ``F.scaled_dot_product_attention(..., enable_gqa=True)``.
- ``nki_sdpa``: torch-neuronx's built-in NKI flash-attention op
  (``nki_kernels.scaled_dot_product_attention_kernel``).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

import torch
import torch.nn.functional as F


def timed(fn, *args, reps=50):
    for _ in range(3):
        out = fn(*args)
    torch.neuron.synchronize()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        out = fn(*args)
        torch.neuron.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    times.sort()
    return out, times[len(times) // 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=28)
    p.add_argument("--q-heads", type=int, default=4)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--tokens", type=int, default=1)
    a = p.parse_args()

    import sys
    sys.path.insert(0, "/harness")
    from megabench.tasks.common import attention

    dev, bf = "neuron", torch.bfloat16
    L, qh, kvh, d, ctx, S = a.layers, a.q_heads, a.kv_heads, a.head_dim, a.context, a.tokens
    torch.manual_seed(0)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape) * scale).to(bf).to(dev)

    q0 = rnd(S, qh, d)
    kc, vc = rnd(L, ctx + S, kvh, d), rnd(L, ctx + S, kvh, d)   # cache + this step's K/V
    mix = rnd(L, qh * d, qh * d, scale=0.02)  # keeps layers dependent, not CSE-able
    allowed = None
    if S > 1:
        pos = torch.arange(ctx, ctx + S, device=dev)
        allowed = ~(torch.arange(ctx + S, device=dev)[None, :] > pos[:, None])

    def chain(attn_fn):
        def run(q0, kc, vc, mix):
            q = q0
            for l in range(L):
                o = attn_fn(q, kc[l], vc[l]).reshape(S, qh * d)
                q = (o @ mix[l]).reshape(S, qh, d)
            return q
        return run

    def manual(q, k, v):
        return attention(q, k, v, allowed=allowed)

    def sdpa(q, k, v):
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
            attn_mask=allowed, enable_gqa=True)
        return out[0].transpose(0, 1)

    def nki_sdpa(q, k, v):
        from torch_neuronx.python_ops.nki_kernels.scaled_dot_product_attention import (
            scaled_dot_product_attention_kernel)
        groups = qh // kvh
        kk = k.repeat_interleave(groups, dim=1)
        vv = v.repeat_interleave(groups, dim=1)
        out = scaled_dot_product_attention_kernel(
            q.transpose(0, 1)[None].contiguous(), kk.transpose(0, 1)[None].contiguous(),
            vv.transpose(0, 1)[None].contiguous(), is_causal=False)
        return out[0].transpose(0, 1)

    ref = None
    for name, fn in (("manual", manual), ("sdpa", sdpa), ("nki_sdpa", nki_sdpa)):
        if S > 1 and name == "nki_sdpa":
            continue  # the op takes no explicit mask
        rec = {"variant": name, "layers": L, "tokens": S}
        try:
            out, ms = timed(torch.compile(chain(fn), backend="neuron", dynamic=False),
                            q0, kc, vc, mix)
            rec["ms"] = round(ms, 4)
            if ref is None:
                ref = out
            else:
                err = (out.float() - ref.float()).abs().max().item()
                rec["rel_err_vs_manual"] = err / max(ref.float().abs().max().item(), 1e-9)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"[:1500]
            traceback.print_exc()
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
