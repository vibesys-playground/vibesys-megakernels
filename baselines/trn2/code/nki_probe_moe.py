"""Feasibility probe: MoE decode routing variants under torch.compile(backend="neuron").

    python nki_probe_moe.py [--layers 48]

One TP4 rank of the MoE case (Qwen3-30B-A3B): hidden 2048, 32 local experts of 128,
top-8, expert intermediate 768, one token. Weights in the harness layout [L, E, I, H] /
[L, E, H, I]. Variants, all compiled:

- ``hostsync``: the baseline's loop (``top_i.tolist()``, one graph break per layer).
- ``gather``: device-side routing; gather the 8 routed experts (non-local ones masked to 0).
- ``gather_nki``: as ``gather`` but the expert MLPs run in nkilib ``moe_tkg`` (selective)
  on the gathered, relaid-out experts.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

import torch
import torch.nn.functional as F


def timed(fn, *args, reps=20):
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
    p.add_argument("--layers", type=int, default=48)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--variants", default="gather,gather_nki,hostsync")
    a = p.parse_args()

    dev, bf = "neuron", torch.bfloat16
    L, E, EL, K, H, I = a.layers, 128, 32, 8, 2048, 768
    rank = a.rank
    torch.manual_seed(0)

    def rnd(*shape, scale=0.02):
        return (torch.randn(*shape) * scale).to(bf).to(dev)

    x = rnd(1, H, scale=1.0)
    wrt = rnd(L, E, H)
    wg, wu, wd = rnd(L, EL, I, H), rnd(L, EL, I, H), rnd(L, EL, H, I)

    def route(xn, layer):
        router = xn.float() @ wrt[layer].float().T
        top_v, top_i = torch.topk(router[0], K)
        return torch.softmax(top_v, dim=-1), top_i

    def hostsync(x, wrt, wg, wu, wd):
        for layer in range(L):
            xn = x
            probs, top_i = route(xn, layer)
            acc = torch.zeros_like(x, dtype=torch.float32)
            for slot, expert in enumerate(top_i.tolist()):
                if rank * EL <= expert < (rank + 1) * EL:
                    e = expert - rank * EL
                    gate = xn @ wg[layer, e].T
                    up = xn @ wu[layer, e].T
                    acc = acc + (F.silu(gate) * up @ wd[layer, e].T).float() * probs[slot]
            x = x + acc.to(x.dtype)
        return x

    def local(top_i, probs):
        is_local = (top_i >= rank * EL) & (top_i < (rank + 1) * EL)
        return (top_i - rank * EL).clamp(0, EL - 1), probs * is_local

    def gather(x, wrt, wg, wu, wd):
        for layer in range(L):
            xn = x
            probs, top_i = route(xn, layer)
            li, weight = local(top_i, probs)
            g = wg[layer].index_select(0, li)          # [K, I, H]
            u = wu[layer].index_select(0, li)
            dn = wd[layer].index_select(0, li)         # [K, H, I]
            act = F.silu(torch.einsum("h,kih->ki", xn[0], g)) * torch.einsum("h,kih->ki", xn[0], u)
            out = torch.einsum("ki,khi->kh", act, dn).float()
            x = x + (out * weight[:, None]).sum(0, keepdim=True).to(x.dtype)
        return x

    def gather_nki(x, wrt, wg, wu, wd):
        from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
        for layer in range(L):
            xn = x
            probs, top_i = route(xn, layer)
            li, weight = local(top_i, probs)
            g = wg[layer].index_select(0, li).transpose(1, 2)    # [K, H, I]
            u = wu[layer].index_select(0, li).transpose(1, 2)
            gate_up = torch.stack((g, u), dim=2).contiguous()     # [K, H, 2, I]
            down = wd[layer].index_select(0, li).transpose(1, 2).contiguous()  # [K, I, H]
            affin = weight.to(torch.float32)[None, :]             # [T, E_L=K]
            index = torch.arange(K, device=x.device, dtype=torch.int32)[None, :]
            out = moe_tkg(xn, gate_up, down, affin, index, is_all_expert=False,
                          expert_affinities_scaling_mode=_post_scale())
            x = x + out.reshape(1, H).to(x.dtype)
        return x

    def _post_scale():
        from nkilib.core.utils.common_types import ExpertAffinityScaleMode
        return ExpertAffinityScaleMode.POST_SCALE

    def router_only(x, wrt, wg, wu, wd):
        for layer in range(L):
            probs, top_i = route(x, layer)
            x = x + (probs.sum() + top_i.sum().to(probs.dtype)).to(x.dtype) * 1e-3
        return x

    def dense(x, wrt, wg, wu, wd):
        # All 32 local experts, no gather; unrouted experts get weight 0.
        for layer in range(L):
            xn = x
            probs, top_i = route(xn, layer)
            li, weight = local(top_i, probs)
            full = torch.zeros(EL, device=x.device, dtype=probs.dtype).index_add(0, li, weight)
            act = F.silu(torch.einsum("h,eih->ei", xn[0], wg[layer])) * \
                torch.einsum("h,eih->ei", xn[0], wu[layer])
            out = torch.einsum("ei,ehi->eh", act, wd[layer]).float()
            x = x + (out * full[:, None]).sum(0, keepdim=True).to(x.dtype)
        return x

    def slots(x, wrt, wg, wu, wd):
        # Per-slot dynamic slice (wg[layer, i]) instead of one index_select.
        for layer in range(L):
            xn = x
            probs, top_i = route(xn, layer)
            li, weight = local(top_i, probs)
            acc = torch.zeros_like(x, dtype=torch.float32)
            for k in range(K):
                e = li[k]
                g = torch.index_select(wg[layer], 0, e.reshape(1))[0]
                u = torch.index_select(wu[layer], 0, e.reshape(1))[0]
                dn = torch.index_select(wd[layer], 0, e.reshape(1))[0]
                acc = acc + (F.silu(xn @ g.T) * (xn @ u.T) @ dn.T).float() * weight[k]
            x = x + acc.to(x.dtype)
        return x

    fns = {"hostsync": hostsync, "gather": gather, "gather_nki": gather_nki,
           "router_only": router_only, "dense": dense, "slots": slots}
    ref = None
    for name in a.variants.split(","):
        rec = {"variant": name, "layers": L}
        try:
            t0 = time.time()
            out, ms = timed(torch.compile(fns[name], backend="neuron", dynamic=False),
                            x, wrt, wg, wu, wd)
            rec["ms"] = round(ms, 3)
            rec["compile_and_run_s"] = round(time.time() - t0, 1)
            if ref is None:
                ref = out
            else:
                err = (out.float() - ref.float()).abs().max().item()
                rec["rel_err_vs_first"] = err / max(ref.float().abs().max().item(), 1e-9)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"[:1500]
            traceback.print_exc()
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
