"""Capture-safe pi0.5 action-chunk step (megabench vla_action_step).

Same math as megabench/tasks/pi05.py. Time embeddings of the 10 Euler steps
are host constants (built with the reference's ops on device); the prefix
length stays on device (no .tolist()/.item()).

cfg:
  attn: ref | sdpa-math | sdpa-efficient | sdpa-cudnn | fi | fa4  (fa4 uses key compaction + seqused_k)
  fuse: fuse QKV and gate/up weights (prepacked)
  hoist: time MLP and all adaRMS modulations of the 10 steps as batched GEMMs once per call
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from mmcommon import Prepack, fa4_used, fi_prefill_mask, sdpa_thd

MIN_PERIOD, MAX_PERIOD = 4e-3, 4.0
EPS = 1e-6


def build_step(case: dict, cfg: dict, device="cuda"):
    p = case["params"]
    steps, horizon, W = p["denoise_steps"], p["horizon"], p["expert_hidden"]
    L, qh, kvh, d = p["layers"], p["q_heads"], p["kv_heads"], p["head_dim"]
    P = p["images"] * p["image_tokens"] + p["text_tokens"]
    dt = -1.0 / steps
    # time embeddings, exactly as the reference builds them
    embs = []
    for s in range(steps):
        time = torch.full((1,), 1.0 + s * dt, dtype=torch.float32, device=device)
        frac = torch.linspace(0.0, 1.0, W // 2, dtype=torch.float64, device=device)
        period = MIN_PERIOD * (MAX_PERIOD / MIN_PERIOD) ** frac
        ph = time[..., None] * (1.0 / period * 2 * math.pi)
        embs.append(torch.cat((ph.sin(), ph.cos()), -1).to(time.dtype))
    embs = torch.cat(embs)  # [steps, W] fp32
    inv = (1.0 / (10_000.0 ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d))).to(device)
    ar = torch.arange(horizon, device=device)
    attn_kind = cfg.get("attn", "ref")
    fuse, hoist = cfg.get("fuse", True), cfg.get("hoist", True)
    from megabench.tasks.common import attention as ref_attention
    scale = d ** -0.5
    ones_hh = torch.ones((horizon, horizon), dtype=torch.bool, device=device)

    def pre(t):
        return {"wqkv": torch.cat((t["wq"], t["wk"], t["wv"]), 1).contiguous(),
                "wgu": torch.cat((t["wg"], t["wu"]), 1).contiguous()}

    prepack = Prepack(pre, ("wq", "wk", "wv", "wg", "wu")) if fuse else None

    kv_cat = cfg.get("kv", "buf") == "cat"
    fi_ops = cfg.get("ops", "torch") == "fi"
    pdl = bool(cfg.get("pdl", False))
    if fi_ops:
        import flashinfer
        allpos = torch.arange(P + horizon, device=device).float()
        ph_all = allpos[:, None] * inv[None, :]
        cs_cache = torch.cat((ph_all.cos(), ph_all.sin()), -1).contiguous()

    def ada(x, mod):
        n = x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + EPS)
        sc, sh, g = mod.chunk(3, -1)
        return (n * (1 + sc.float()) + sh.float()).to(x.dtype), g.to(x.dtype)

    def step(t):
        mask = t["prefix_mask"]
        valid = mask.sum()
        pos = valid + ar
        ph = pos.float()[:, None] * inv[None, :]
        ph = torch.cat((ph, ph), -1)
        cos, sin = ph.cos().to(torch.bfloat16)[:, None], ph.sin().to(torch.bfloat16)[:, None]

        def rope(x):
            half = d // 2
            return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin

        allowed = torch.cat((mask[None, :].expand(horizon, -1), ones_hh), 1)
        if not kv_cat:
            kb = torch.empty((L, P + horizon, kvh, d), dtype=torch.bfloat16, device=device)
            vb = torch.empty_like(kb)
            kb[:, :P].copy_(t["prefix_k"])
            vb[:, :P].copy_(t["prefix_v"])
        if attn_kind == "fa4":
            rows = valid + ar
            used = (valid + horizon).to(torch.int32).reshape(1)

        def cond_of(e):
            c = F.silu(F.linear(e, t["time_in_weight"], t["time_in_bias"]))
            return F.silu(F.linear(c, t["time_out_weight"], t["time_out_bias"]))

        if hoist:
            conds = cond_of(embs)  # [steps, W]
            amod = torch.baddbmm(t["attn_norm_bias"][:, None], conds[None].expand(L, -1, -1),
                                 t["attn_norm_weight"].transpose(1, 2))  # [L, steps, 3W]
            fmod = torch.baddbmm(t["ffn_norm_bias"][:, None], conds[None].expand(L, -1, -1),
                                 t["ffn_norm_weight"].transpose(1, 2))
            finmod = F.linear(conds, t["final_norm_weight"], t["final_norm_bias"])

        def attend(l, q, k, v):
            if kv_cat:  # functional K/V (no buffer mutation): better for torch.compile
                kl = torch.cat((t["prefix_k"][l], k))
                vl = torch.cat((t["prefix_v"][l], v))
                if attn_kind == "fa4":
                    kl = kl.index_copy(0, rows, k)
                    vl = vl.index_copy(0, rows, v)
                    return fa4_used(q, kl, vl, used, scale)
                if attn_kind == "fi":
                    return fi_prefill_mask(q, kl, vl, allowed, scale)
                if attn_kind.startswith("sdpa-"):
                    return sdpa_thd(q, kl, vl, attn_kind[5:], scale, mask=allowed[None, None])
                return ref_attention(q, kl, vl, allowed=allowed)
            if attn_kind == "fa4":
                kb[l].index_copy_(0, rows, k)
                vb[l].index_copy_(0, rows, v)
                return fa4_used(q, kb[l], vb[l], used, scale)
            kb[l, P:].copy_(k)
            vb[l, P:].copy_(v)
            if attn_kind == "ref":
                return ref_attention(q, kb[l], vb[l], allowed=allowed)
            if attn_kind == "fi":
                return fi_prefill_mask(q, kb[l], vb[l], allowed, scale)
            if attn_kind.startswith("sdpa-"):
                return sdpa_thd(q, kb[l], vb[l], attn_kind[5:], scale, mask=allowed[None, None])
            raise ValueError(attn_kind)

        x = t["noise"]
        for s in range(steps):
            if hoist:
                c = None
            else:
                c = cond_of(embs[s:s + 1])
            h = F.linear(x, t["action_in_weight"], t["action_in_bias"]).to(torch.bfloat16)
            for l in range(L):
                m = amod[l, s] if hoist else F.linear(c, t["attn_norm_weight"][l], t["attn_norm_bias"][l])
                n, gate = ada(h, m)
                if fuse:
                    q, k, v = (n @ t["wqkv"][l].T).split((qh * d, kvh * d, kvh * d), -1)
                else:
                    q, k, v = n @ t["wq"][l].T, n @ t["wk"][l].T, n @ t["wv"][l].T
                if fi_ops:
                    q, k = flashinfer.apply_rope_with_cos_sin_cache(pos, q.contiguous(), k.contiguous(), d, cs_cache, is_neox=True)
                    q, k = q.reshape(horizon, qh, d), k.reshape(horizon, kvh, d)
                else:
                    q = rope(q.reshape(horizon, qh, d))
                    k = rope(k.reshape(horizon, kvh, d))
                v = v.reshape(horizon, kvh, d)
                o = attend(l, q, k, v).reshape(horizon, qh * d)
                h = h + (o @ t["wo"][l].T) * gate
                m = fmod[l, s] if hoist else F.linear(c, t["ffn_norm_weight"][l], t["ffn_norm_bias"][l])
                n, gate = ada(h, m)
                if fi_ops:
                    a = flashinfer.gelu_tanh_and_mul(n @ t["wgu"][l].T, enable_pdl=pdl)
                    h = h + (a @ t["wd"][l].T) * gate
                    continue
                if fuse:
                    g, u = (n @ t["wgu"][l].T).chunk(2, -1)
                else:
                    g, u = n @ t["wg"][l].T, n @ t["wu"][l].T
                h = h + ((F.gelu(g, approximate="tanh") * u) @ t["wd"][l].T) * gate
            m = finmod[s] if hoist else F.linear(c, t["final_norm_weight"], t["final_norm_bias"])
            h = ada(h, m)[0]
            vel = F.linear(h.float(), t["action_out_weight"], t["action_out_bias"])
            x = x + dt * vel
        return {"actions": x}

    return step, prepack
