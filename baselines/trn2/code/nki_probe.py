"""Feasibility probe: nkilib decode kernels inside torch.compile(backend="neuron").

    python nki_probe.py [--hidden 1024 --q-heads 4 --kv-heads 2 --head-dim 128 --inter 768]

Defaults are one TP4 rank of the dense case (Qwen3-0.6B). For each kernel, compares the
nkilib call with the plain torch math (both compiled, both on weights given in the
harness's [out, in] layout, so the kernel pays for its relayout) and prints max error and
median time over 50 calls.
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


def rms(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--q-heads", type=int, default=4)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--inter", type=int, default=768)
    p.add_argument("--tokens", type=int, default=1)
    p.add_argument("--layers", type=int, default=28)
    p.add_argument("--grid", type=int, default=2)
    a = p.parse_args()

    from nkilib.core.mlp.mlp import mlp
    from nkilib.core.output_projection.output_projection_tkg import output_projection_tkg
    from nkilib.core.qkv.qkv import qkv
    from nkilib.core.utils.common_types import ActFnType, NormType, QKVOutputLayout
    from torch_neuronx.nki_hop import wrap_nki

    if a.grid > 1:  # launch over both physical cores of the logical NeuronCore
        qkv, mlp, output_projection_tkg = (wrap_nki(k)[(a.grid,)] for k in
                                           (qkv, mlp, output_projection_tkg))

    dev, bf = "neuron", torch.bfloat16
    torch.manual_seed(0)
    H, qh, kvh, d, inter, S = a.hidden, a.q_heads, a.kv_heads, a.head_dim, a.inter, a.tokens
    out_dim = (qh + 2 * kvh) * d

    def rnd(*shape, scale=0.02):
        return (torch.randn(*shape) * scale).to(bf).to(dev)

    L = a.layers
    x = rnd(1, S, H, scale=1.0)
    ln = (1 + rnd(L, H, scale=0.1)).contiguous()
    wq, wk, wv = rnd(L, qh * d, H), rnd(L, kvh * d, H), rnd(L, kvh * d, H)
    wo = rnd(L, H, qh * d)
    wg, wu, wd = rnd(L, inter, H), rnd(L, inter, H), rnd(L, H, inter)
    # Kernel layouts, prepared once (the "pre" variants skip the per-call relayout).
    qkv_pre = torch.cat((wq, wk, wv), dim=1).transpose(1, 2).contiguous()
    wgT, wuT, wdT = (w.transpose(1, 2).contiguous() for w in (wg, wu, wd))
    woT = wo.transpose(1, 2).contiguous()
    results = []

    def compare(name, ref_fn, variants, args):
        rec = {"kernel": name, "layers": L}
        try:
            ref, t_ref = timed(torch.compile(ref_fn, backend="neuron", dynamic=False), *args)
            rec["torch_ms"] = round(t_ref, 4)
            for label, fn, fargs in variants:
                got, t = timed(torch.compile(fn, backend="neuron", dynamic=False), *fargs)
                err = (got.float().reshape(ref.shape) - ref.float()).abs().max().item()
                rec[f"{label}_ms"] = round(t, 4)
                rec[f"{label}_rel_err"] = err / max(ref.float().abs().max().item(), 1e-9)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"[:1500]
            traceback.print_exc()
        print(json.dumps(rec), flush=True)
        results.append(rec)

    # Every layer reads its own weights; outputs are summed so nothing is dead code.
    def qkv_ref(x, ln, wq, wk, wv):
        acc = 0
        for l in range(L):
            xn = rms(x, ln[l])
            acc = acc + torch.cat((xn @ wq[l].T, xn @ wk[l].T, xn @ wv[l].T), dim=-1)
        return acc

    def _qkv(x, ln_l, fused):
        return qkv(x, fused, output_layout=QKVOutputLayout.BSD,
                   fused_norm_type=NormType.RMS_NORM, gamma_norm_weights=ln_l.reshape(1, H),
                   norm_eps=1e-6, d_head=d, num_q_heads=qh, num_kv_heads=kvh)

    def qkv_nki(x, ln, wq, wk, wv):
        acc = 0
        for l in range(L):
            acc = acc + _qkv(x, ln[l], torch.cat((wq[l], wk[l], wv[l]), dim=0).T.contiguous())
        return acc

    def qkv_nki_pre(x, ln, fused):
        acc = 0
        for l in range(L):
            acc = acc + _qkv(x, ln[l], fused[l])
        return acc

    compare("qkv(rmsnorm)", qkv_ref, [("nki", qkv_nki, (x, ln, wq, wk, wv)),
                                      ("nki_prelayout", qkv_nki_pre, (x, ln, qkv_pre))],
            (x, ln, wq, wk, wv))

    def mlp_ref(x, ln, wg, wu, wd):
        acc = x
        for l in range(L):
            xn = rms(acc, ln[l])
            acc = acc + (F.silu(xn @ wg[l].T) * (xn @ wu[l].T)) @ wd[l].T
        return acc

    def _mlp(x, ln_l, g, u, dn):
        out = mlp(x, g, u, dn, normalization_weights_tensor=ln_l.reshape(1, H),
                  activation_fn=ActFnType.SiLU, normalization_type=NormType.RMS_NORM, eps=1e-6)
        return out[0] if isinstance(out, (list, tuple)) else out

    def mlp_nki(x, ln, wg, wu, wd):
        acc = x
        for l in range(L):
            acc = acc + _mlp(acc, ln[l], wg[l].T.contiguous(), wu[l].T.contiguous(),
                             wd[l].T.contiguous())
        return acc

    def mlp_nki_pre(x, ln, g, u, dn):
        acc = x
        for l in range(L):
            acc = acc + _mlp(acc, ln[l], g[l], u[l], dn[l])
        return acc

    compare("mlp(rmsnorm,silu)", mlp_ref, [("nki", mlp_nki, (x, ln, wg, wu, wd)),
                                           ("nki_prelayout", mlp_nki_pre, (x, ln, wgT, wuT, wdT))],
            (x, ln, wg, wu, wd))

    att = rnd(d, 1, qh, S, scale=1.0)

    def oproj_ref(att, wo):
        flat = att.permute(1, 3, 2, 0).reshape(S, qh * d)
        acc = 0
        for l in range(L):
            acc = acc + flat @ wo[l].T
        return acc

    def oproj_nki(att, wo):
        acc = 0
        for l in range(L):
            acc = acc + output_projection_tkg(att, wo[l].T.contiguous())
        return acc

    def oproj_nki_pre(att, woT):
        acc = 0
        for l in range(L):
            acc = acc + output_projection_tkg(att, woT[l])
        return acc

    compare("output_projection_tkg", oproj_ref, [("nki", oproj_nki, (att, wo)),
                                                 ("nki_prelayout", oproj_nki_pre, (att, woT))],
            (att, wo))
    print("SUMMARY " + json.dumps(results))


if __name__ == "__main__":
    main()
