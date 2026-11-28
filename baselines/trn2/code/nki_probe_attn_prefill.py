"""Probe: prefill-style attention (Waypoint frame) variants under torch.compile(backend="neuron").

    python nki_probe_attn_prefill.py [--layers 24 --tokens 512 --keys 8192]

Waypoint-1.5-1B shapes: 512 query tokens, 32 Q / 16 KV heads, head_dim 64, ~16 cached
frames of 512 tokens as keys. Variants, 24 layers chained:
- ``manual_fp32``: the reference's ``waypoint._attention`` (FP32 scores and softmax).
- ``sdpa``: ``F.scaled_dot_product_attention(..., enable_gqa=True)`` on BF16.
- ``nki_sdpa``: torch-neuronx's built-in NKI flash attention (nkilib ``attention_cte``).
"""
import argparse, json, sys, time, traceback
import torch
import torch.nn.functional as F


def timed(fn, *args, reps=10):
    for _ in range(2):
        out = fn(*args)
    torch.neuron.synchronize()
    times = []
    for _ in range(reps):
        start = time.perf_counter(); out = fn(*args); torch.neuron.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    times.sort()
    return out, times[len(times) // 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=24)
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--keys", type=int, default=8192)
    p.add_argument("--variants", default="manual_fp32,sdpa,nki_sdpa")
    a = p.parse_args()
    sys.path.insert(0, "/harness")
    from megabench.tasks.waypoint import _attention
    from torch_neuronx.python_ops.nki_kernels.scaled_dot_product_attention import (
        scaled_dot_product_attention_kernel)
    dev, bf = "neuron", torch.bfloat16
    L, T, S, H, KV, d = a.layers, a.tokens, a.keys, 32, 16, 64
    torch.manual_seed(0)
    q0 = torch.randn(T, H, d).to(bf).to(dev)
    kc = torch.randn(L, S, KV, d).to(bf).to(dev)
    vc = torch.randn(L, S, KV, d).to(bf).to(dev)
    mix = (torch.randn(L, H * d, H * d) * 0.02).to(bf).to(dev)

    def sdpa(q, k, v):
        return F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                              v.transpose(0, 1)[None], enable_gqa=True)[0].transpose(0, 1)

    def nki_sdpa(q, k, v):
        g = H // KV
        kk, vv = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
        out = scaled_dot_product_attention_kernel(
            q.transpose(0, 1)[None].contiguous(), kk.transpose(0, 1)[None].contiguous(),
            vv.transpose(0, 1)[None].contiguous(), is_causal=False)
        return out[0].transpose(0, 1)

    fns = {"manual_fp32": _attention, "sdpa": sdpa, "nki_sdpa": nki_sdpa}

    def chain(fn):
        def run(q0, kc, vc, mix):
            q = q0
            for l in range(L):
                o = fn(q, kc[l], vc[l]).reshape(T, H * d)
                q = (o @ mix[l]).reshape(T, H, d)
            return q
        return run

    ref = None
    for name in a.variants.split(","):
        rec = {"variant": name, "layers": L, "tokens": T, "keys": S}
        try:
            t0 = time.time()
            out, ms = timed(torch.compile(chain(fns[name]), backend="neuron", dynamic=False), q0, kc, vc, mix)
            rec.update(ms=round(ms, 3), compile_s=round(time.time() - t0, 1))
            if ref is None:
                ref = out
            else:
                rec["rel_err_vs_first"] = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"[:1500]; traceback.print_exc()
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
