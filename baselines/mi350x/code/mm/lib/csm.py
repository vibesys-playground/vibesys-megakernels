"""Capture-safe CSM-1B frame step (megabench tts_frame_step).

Same math as megabench/tasks/csm.py with every code index on device; RoPE
rows are host constants built with the reference's ops on the device.

cfg:
  attn: ref | sdpa-<default|math|efficient|flash> | ck | aiter-tri | fa2-tri
  fuse: fuse QKV and gate/up weights (prepacked)
  norm: torch | aiter  (AITER CK rms_norm)
  ops:  torch | aiter  (AITER fused add+RMSNorm and silu_and_mul; needs fuse)
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from mmcommon import FA_KINDS, Prepack, aiter_act_mul, aiter_add_rms, aiter_rms, fa, sdpa_thd

ROPE_THETA = 500_000.0
BACKBONE_ROPE = {"factor": 32.0, "low_freq_factor": 0.125, "high_freq_factor": 0.5,
                 "original_max_position_embeddings": 1024}
DEPTH_ROPE = {"factor": 32.0, "low_freq_factor": 0.001953125,
              "high_freq_factor": 0.0078125, "original_max_position_embeddings": 16}
EPS = 1e-5
NAMES = ("ln1", "wq", "wk", "wv", "wo", "ln2", "wg", "wu", "wd")


def _inv_freq(width, s):
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, width, 2, dtype=torch.int64).float() / width))
    factor, low, high = s["factor"], s["low_freq_factor"], s["high_freq_factor"]
    old = s["original_max_position_embeddings"]
    wl = 2 * math.pi / inv
    scaled = torch.where(wl > old / low, inv / factor, inv)
    smooth = (old / wl - low) / (high - low)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    medium = ~(wl < old / high) * ~(wl > old / low)
    return torch.where(medium, smoothed, scaled)


def _cos_sin(width, position, s, device):
    inv = _inv_freq(width, s).to(device)
    ph = inv * float(position)
    ph = torch.cat((ph, ph))
    return ph.cos().to(torch.bfloat16), ph.sin().to(torch.bfloat16)


def build_step(case: dict, cfg: dict, device="cuda"):
    p = case["params"]
    books, vocab, ctx = p["codebooks"], p["audio_vocab"], p["context"]
    qh, kvh, d = p["q_heads"], p["kv_heads"], p["head_dim"]
    dqh, dkvh, dd = p["depth_q_heads"], p["depth_kv_heads"], p["depth_head_dim"]
    nl, ndl = p["layers"], p["depth_layers"]
    bb_rope = _cos_sin(d, ctx, BACKBONE_ROPE, device)
    dp_rope = [_cos_sin(dd, pos, DEPTH_ROPE, device) for pos in range(books)]
    offsets = torch.arange(books, device=device) * vocab
    attn_kind = cfg.get("attn", "ref")
    fuse = cfg.get("fuse", True)
    use_ai_norm = cfg.get("norm", "torch") == "aiter"
    from megabench.tasks.common import attention as ref_attention

    if use_ai_norm:
        def rms(x, w):
            return aiter_rms(x[None], w, EPS)[0]
    else:
        def rms(x, w):
            xf = x.float()
            n = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS)
            return n.to(x.dtype) * w.to(x.dtype)

    def rotate(x, cs):
        cos, sin = cs
        half = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin

    def attention(q, k, v):
        sc = q.shape[-1] ** -0.5
        if attn_kind == "ref":
            return ref_attention(q, k, v)
        if attn_kind.startswith("sdpa-"):
            return sdpa_thd(q[None], k, v, attn_kind[5:], sc)[0]
        if attn_kind in FA_KINDS:
            return fa(q[None], k, v, sc, attn_kind)[0]
        raise ValueError(attn_kind)

    def pre(t):
        out = {}
        for pr in ("", "depth_"):
            out[pr + "wqkv"] = torch.cat((t[pr + "wq"], t[pr + "wk"], t[pr + "wv"]), 1).contiguous()
            out[pr + "wgu"] = torch.cat((t[pr + "wg"], t[pr + "wu"]), 1).contiguous()
        return out

    deps = tuple(pr + n for pr in ("", "depth_") for n in ("wq", "wk", "wv", "wg", "wu"))
    prepack = Prepack(pre, deps) if fuse else None

    def layer(x, t, pr, l, heads, cs, kslot, vslot, keys, vals):
        h_, kv_, dh = heads
        xn = rms(x, t[pr + "ln1"][l])
        if fuse:
            qkv = xn @ t[pr + "wqkv"][l].T
            q, k, v = qkv.split((h_ * dh, kv_ * dh, kv_ * dh))
        else:
            q, k, v = xn @ t[pr + "wq"][l].T, xn @ t[pr + "wk"][l].T, xn @ t[pr + "wv"][l].T
        q = rotate(q.view(h_, dh), cs)
        k = rotate(k.view(kv_, dh), cs)
        v = v.view(kv_, dh)
        kslot.copy_(k)
        vslot.copy_(v)
        x = x + attention(q, keys, vals).reshape(h_ * dh) @ t[pr + "wo"][l].T
        xn = rms(x, t[pr + "ln2"][l])
        if fuse:
            g, u = (xn @ t[pr + "wgu"][l].T).chunk(2)
        else:
            g, u = xn @ t[pr + "wg"][l].T, xn @ t[pr + "wu"][l].T
        return x + (F.silu(g) * u) @ t[pr + "wd"][l].T

    if cfg.get("ops", "torch") == "aiter":
        def ai_layer(x, xn, t, pr, l, heads, cs, kslot, vslot, keys, vals, next_w):
            """x: residual [1, D], xn: rms(x)*ln1 for this layer.
            Returns (x_out, rms(x_out)*next_w) for the next layer / final norm."""
            h_, kv_, dh = heads
            q, k, v = (xn @ t[pr + "wqkv"][l].T)[0].split((h_ * dh, kv_ * dh, kv_ * dh))
            q = rotate(q.view(h_, dh), cs)
            k = rotate(k.view(kv_, dh), cs)
            kslot.copy_(k)
            vslot.copy_(v.view(kv_, dh))
            o = attention(q, keys, vals).reshape(1, h_ * dh) @ t[pr + "wo"][l].T
            on, x = aiter_add_rms(o, x, t[pr + "ln2"][l], EPS)
            m = aiter_act_mul(on @ t[pr + "wgu"][l].T, "silu") @ t[pr + "wd"][l].T
            mn, x = aiter_add_rms(m, x, next_w, EPS)
            return x, mn

        def step(t):
            x = t["embed_audio"].index_select(0, t["prev_codes"] + offsets).sum(0)[None].contiguous()
            kb = torch.empty((nl, ctx + 1, kvh, d), dtype=torch.bfloat16, device=device)
            vb = torch.empty_like(kb)
            kb[:, :ctx].copy_(t["kcache"])
            vb[:, :ctx].copy_(t["vcache"])
            xn = aiter_rms(x, t["ln1"][0], EPS)
            for l in range(nl):
                nw = t["ln1"][l + 1] if l + 1 < nl else t["fnorm"]
                x, xn = ai_layer(x, xn, t, "", l, (qh, kvh, d), bb_rope, kb[l, ctx], vb[l, ctx],
                                 kb[l], vb[l], nw)
            hidden = xn
            logits = [(hidden @ t["lm_head"].T)[0]]
            codes = [logits[0].argmax()]
            dk = torch.empty((ndl, books, dkvh, dd), dtype=torch.bfloat16, device=device)
            dv = torch.empty_like(dk)
            for pos in range(books):
                if pos == 0:
                    emb = hidden
                else:
                    emb = t["embed_audio"].index_select(0, (codes[pos - 1] + offsets[pos - 1]).reshape(1))
                y = (emb @ t["depth_proj"].T).contiguous()
                yn = aiter_rms(y, t["depth_ln1"][0], EPS)
                for l in range(ndl):
                    nw = t["depth_ln1"][l + 1] if l + 1 < ndl else t["depth_fnorm"]
                    y, yn = ai_layer(y, yn, t, "depth_", l, (dqh, dkvh, dd), dp_rope[pos],
                                     dk[l, pos], dv[l, pos], dk[l, :pos + 1], dv[l, :pos + 1], nw)
                if pos > 0:
                    logits.append((yn @ t["codebooks_head"][pos - 1])[0])
                    codes.append(logits[-1].argmax())
            return {"codes": torch.stack(codes).to(torch.int64),
                    "logits": torch.stack(logits).float(),
                    "k_write": kb[:, ctx].contiguous(), "v_write": vb[:, ctx].contiguous()}

        assert fuse, "ops=aiter needs fuse=True"
        return step, prepack

    def step(t):
        x = t["embed_audio"].index_select(0, t["prev_codes"] + offsets).sum(0)
        kb = torch.empty((nl, ctx + 1, kvh, d), dtype=torch.bfloat16, device=device)
        vb = torch.empty_like(kb)
        kb[:, :ctx].copy_(t["kcache"])
        vb[:, :ctx].copy_(t["vcache"])
        for l in range(nl):
            x = layer(x, t, "", l, (qh, kvh, d), bb_rope, kb[l, ctx], vb[l, ctx], kb[l], vb[l])
        hidden = rms(x, t["fnorm"])
        logits = [hidden @ t["lm_head"].T]
        codes = [logits[0].argmax()]
        dk = torch.empty((ndl, books, dkvh, dd), dtype=torch.bfloat16, device=device)
        dv = torch.empty_like(dk)
        for pos in range(books):
            if pos == 0:
                emb = hidden
            else:
                emb = t["embed_audio"].index_select(0, (codes[pos - 1] + offsets[pos - 1]).reshape(1))[0]
            y = emb @ t["depth_proj"].T
            for l in range(ndl):
                y = layer(y, t, "depth_", l, (dqh, dkvh, dd), dp_rope[pos], dk[l, pos], dv[l, pos],
                          dk[l, :pos + 1], dv[l, :pos + 1])
            if pos > 0:
                y = rms(y, t["depth_fnorm"])
                logits.append(y @ t["codebooks_head"][pos - 1])
                codes.append(logits[-1].argmax())
        return {"codes": torch.stack(codes).to(torch.int64),
                "logits": torch.stack(logits).float(),
                "k_write": kb[:, ctx].contiguous(), "v_write": vb[:, ctx].contiguous()}

    return step, prepack
