"""Capture-safe Waypoint-1.5-1B frame step (megabench world_frame_step).

Same math as megabench/tasks/waypoint.py; host constants (visible slots, RoPE
table, Fourier features) are prepared in build; each call builds one K/V buffer
per layer [visible cache slots ; own frame] that the five passes reuse.

cfg:
  attn: ref | sdpa-flash | sdpa-efficient | sdpa-cudnn | sdpa-math | fi-fa2 | fi-fa3 | fi-cudnn | fi-auto | fa4
  fuse_qkv: fused QKV weight (prepacked)
  hoist: compute adaLN conditions of all 5 passes in one batched GEMM per call
  norm: torch | fi  (FlashInfer rmsnorm for the weightless RMS, ones weight)
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from mmcommon import Prepack, fa4, fi_prefill, sdpa_thd

SIGMAS = (1.0, 0.8984375, 0.75, 0.30078125, 0.0)
RMS_EPS = torch.finfo(torch.float32).eps


def _ring(p, layer):
    period = p["global_period"]
    if (layer - (-1 % period)) % period == 0:
        return p["global_window"] // p["global_dilation"], p["global_dilation"]
    return p["local_window"], 1


def _visible(p, layer, frame):
    slots, dil = _ring(p, layer)
    held = [None] * slots
    first = max(0, (frame - 1) // dil - slots + 1) * dil
    for g in range(first, frame, dil):
        held[(g // dil) % slots] = g
    hidden = None if frame % dil else (frame // dil) % slots
    return [s for s, g in enumerate(held) if g is not None and s != hidden]


def _rope_table(p, device):
    d = p["head_dim"]
    gh, gw = p["latent_height"] // p["patch"], p["latent_width"] // p["patch"]
    d_xy, d_t = d // 8, d // 4
    max_freq = min(gh, gw) * 0.8
    xy = (torch.linspace(1.0, max_freq / 2, (d_xy + 1) // 2, dtype=torch.float32, device=device)
          * torch.pi).repeat_interleave(2)[:d_xy]
    inv_t = 1.0 / (10000.0 ** (torch.arange(0, d_t, 2, dtype=torch.float32, device=device) / d_t))
    inv_t = inv_t.repeat_interleave(2)
    token = torch.arange(p["tokens_per_frame"], device=device)
    xs = (2.0 * (token % gw).float() + 1.0) / gw - 1.0
    ys = (2.0 * (token // gw).float() + 1.0) / gh - 1.0
    ts = torch.full_like(xs, float(p["frame_index"]))
    phase = torch.cat((xs[:, None] * xy, ys[:, None] * xy, ts[:, None] * inv_t), -1)
    return phase.cos()[:, None].contiguous(), phase.sin()[:, None].contiguous()


def build_step(case: dict, cfg: dict, device="cuda"):
    p = case["params"]
    L, H, Hkv, d = p["layers"], p["q_heads"], p["kv_heads"], p["head_dim"]
    D, T = p["hidden"], p["tokens_per_frame"]
    gh, gw = p["latent_height"] // p["patch"], p["latent_width"] // p["patch"]
    frame = p["frame_index"]
    fusion = {l: i for i, l in enumerate(l for l in range(L) if l % p["control_period"] == 0)}
    vis = [_visible(p, l, frame) for l in range(L)]
    nslots = max(len(v) for v in vis) + 1
    cos, sin = _rope_table(p, device)
    half = 512 // 2
    freq = torch.logspace(0, -1, steps=half, base=10000.0, dtype=torch.float32, device=device)
    fourier = []
    for s in SIGMAS:
        sv = torch.full((1,), s, dtype=torch.bfloat16, device=device).float() * 1000
        ph = sv[:, None] * freq[None, :]
        fourier.append(torch.cat((ph.sin(), ph.cos()), -1) * 2 ** 0.5)
    fourier = torch.cat(fourier)  # [5, 512] fp32
    scale = d ** -0.5
    attn_kind = cfg.get("attn", "ref")
    use_fi_norm = cfg.get("norm", "torch") == "fi"
    pdl = bool(cfg.get("pdl", False))
    ones_d = torch.ones(d, dtype=torch.bfloat16, device=device)
    ones_D = torch.ones(D, dtype=torch.bfloat16, device=device)

    if use_fi_norm:
        import flashinfer

        def rms(x):
            w = ones_d if x.shape[-1] == d else ones_D
            shp = x.shape
            return flashinfer.rmsnorm(x.reshape(-1, shp[-1]), w, eps=RMS_EPS,
                                      enable_pdl=pdl).view(shp)
    elif cfg.get("norm") == "frms":
        def rms(x):
            return F.rms_norm(x, (x.shape[-1],), eps=RMS_EPS)
    else:
        def rms(x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + RMS_EPS)).to(x.dtype)

    def rope(x):
        xf = x.float()
        ev, od = xf[..., 0::2], xf[..., 1::2]
        return torch.cat((ev * cos - od * sin, od * cos + ev * sin), -1).to(x.dtype)

    def attention(q, k, v):
        if attn_kind == "ref":
            heads = q.shape[1]
            group = heads // Hkv
            qh = q.float().permute(1, 0, 2).reshape(Hkv, group * T, d)
            sc = qh @ k.float().permute(1, 2, 0) * scale
            pr = torch.softmax(sc, -1)
            out = (pr @ v.float().permute(1, 0, 2)).to(q.dtype)
            return out.reshape(heads, T, d).permute(1, 0, 2)
        if attn_kind.startswith("sdpa-"):
            return sdpa_thd(q, k, v, attn_kind[5:], scale)
        if attn_kind.startswith("fi-"):
            return fi_prefill(q, k, v, scale, attn_kind[3:])
        if attn_kind == "fa4":
            return fa4(q, k, v, scale)
        raise ValueError(attn_kind)

    def pre(t):
        out = {}
        if cfg.get("fuse_qkv", True):
            out["wqkv"] = torch.cat((t["wq"], t["wk"], t["wv"]), 1).contiguous()
        return out

    prepack = Prepack(pre, ("wq", "wk", "wv")) if cfg.get("fuse_qkv", True) else None
    hoist = cfg.get("hoist", True)
    patch_gemm = cfg.get("patch", "conv") == "gemm"
    kv_cat = cfg.get("kv", "buf") == "cat"
    assert all(v == list(range(v[0], v[0] + len(v))) for v in vis) or not kv_cat
    C, P_ = p["latent_channels"], p["patch"]

    def step(t):
        # Conditioning (FP32 noise MLP), BF16 result per sigma.
        emb = F.silu(fourier @ t["noise_fc1"].T) @ t["noise_fc2"].T
        conds = emb.to(torch.bfloat16)  # [5, D]
        ctrl = torch.cat((t["mouse"], t["button"], t["scroll"]))
        ctrl = F.silu(ctrl @ t["ctrl_fc1"].T) @ t["ctrl_fc2"].T
        ctrl_n = rms(ctrl)
        fuse_c = [ctrl_n @ t["fuse_c"][i].T for i in range(len(fusion))]
        if hoist:
            ah = F.silu(conds[None] + t["attn_cond_bias"][:, None])           # [L,5,D]
            mh = F.silu(conds[None] + t["mlp_cond_bias"][:, None])
            amod = torch.bmm(ah, t["attn_cond_w"].reshape(L, 3 * D, D).transpose(1, 2))
            mmod = torch.bmm(mh, t["mlp_cond_w"].reshape(L, 3 * D, D).transpose(1, 2))
        # K/V buffers: visible slots once per call, own frame in the last slot.
        kbuf = vbuf = None
        for l in ([] if kv_cat else range(L)):
            if kbuf is None:
                kbuf = torch.empty((L, nslots, T, Hkv, d), dtype=torch.bfloat16, device=device)
                vbuf = torch.empty_like(kbuf)
            idx = vis[l]
            n = len(idx)
            if idx == list(range(idx[0], idx[0] + n)):
                kbuf[l, :n].copy_(t["k_cache"][l, idx[0]:idx[0] + n])
                vbuf[l, :n].copy_(t["v_cache"][l, idx[0]:idx[0] + n])
            else:
                kbuf[l, :n].copy_(t["k_cache"][l, idx])
                vbuf[l, :n].copy_(t["v_cache"][l, idx])
        assert all(len(v) == nslots - 1 for v in vis)
        k_list, v_list = [], []

        def mods(l, si):
            if hoist:
                a, m = amod[l, si], mmod[l, si]
                return a[:D], a[D:2 * D], a[2 * D:], m[:D], m[D:2 * D], m[2 * D:]
            c = conds[si]
            ah1 = F.silu(c + t["attn_cond_bias"][l])
            mh1 = F.silu(c + t["mlp_cond_bias"][l])
            return tuple(ah1 @ t["attn_cond_w"][l, i].T for i in range(3)) + \
                tuple(mh1 @ t["mlp_cond_w"][l, i].T for i in range(3))

        def forward(latent, si, kv_only):
            if patch_gemm:
                pt = latent.view(C, gh, P_, gw, P_).permute(1, 3, 0, 2, 4).reshape(T, C * P_ * P_)
                x = F.linear(pt, t["patch_w"].view(D, C * P_ * P_))
            else:
                x = F.conv2d(latent[None], t["patch_w"], stride=p["patch"]).flatten(2)[0].T
            v_first = None
            for l in range(L):
                s0, b0, g0, s1, b1, g1 = mods(l, si)
                h = rms(x) * (1 + s0) + b0
                if "wqkv" in t:
                    qkv = h @ t["wqkv"][l].T
                    q, k, v = qkv.split((H * d, Hkv * d, Hkv * d), -1)
                    q, k, v = q.view(T, H, d), k.view(T, Hkv, d), v.view(T, Hkv, d)
                else:
                    q = (h @ t["wq"][l].T).view(T, H, d)
                    k = (h @ t["wk"][l].T).view(T, Hkv, d)
                    v = (h @ t["wv"][l].T).view(T, Hkv, d)
                if v_first is None:
                    v_first = v
                v = torch.lerp(v, v_first, t["v_lamb"][l])
                q, k = rope(rms(q)), rope(rms(k))
                if kv_only:
                    k_list.append(k)
                    v_list.append(v)
                    if l == L - 1:
                        return None
                if kv_cat:  # functional (no buffer mutation): better for torch.compile
                    i0, n = vis[l][0], len(vis[l])
                    keys = torch.cat((t["k_cache"][l, i0:i0 + n].reshape(-1, Hkv, d), k))
                    vals = torch.cat((t["v_cache"][l, i0:i0 + n].reshape(-1, Hkv, d), v))
                    a = attention(q, keys, vals)
                else:
                    kbuf[l, nslots - 1].copy_(k)
                    vbuf[l, nslots - 1].copy_(v)
                    a = attention(q, kbuf[l].view(-1, Hkv, d), vbuf[l].view(-1, Hkv, d))
                x = (a.reshape(T, H * d) @ t["wo"][l].T) * g0 + x
                if l in fusion:
                    i = fusion[l]
                    fu = F.silu(rms(x) @ t["fuse_x"][i].T + fuse_c[i])
                    x = fu @ t["fuse_out"][i].T + x
                mlp = F.silu((rms(x) * (1 + s1) + b1) @ t["fc1"][l].T) @ t["fc2"][l].T
                x = mlp * g1 + x
            a_, c_ = (F.silu(conds[si]) @ t["out_norm_w"].T).chunk(2)
            x = F.silu(rms(x) * (1 + a_) + c_)
            if patch_gemm:
                o = F.linear(x, t["unpatch_w"].view(D, C * P_ * P_).t(),
                             t["unpatch_b"].repeat_interleave(P_ * P_))
                return o.view(gh, gw, C, P_, P_).permute(2, 0, 3, 1, 4).reshape(C, gh * P_, gw * P_)
            grid = x.T.reshape(1, D, gh, gw)
            return F.conv_transpose2d(grid, t["unpatch_w"], t["unpatch_b"], stride=p["patch"])[0]

        x = t["noise"]
        for si in range(len(SIGMAS) - 1):
            vel = forward(x, si, False)
            x = x + (SIGMAS[si + 1] - SIGMAS[si]) * vel
        forward(x, len(SIGMAS) - 1, True)
        return {"latent": x, "k_write": torch.stack(k_list), "v_write": torch.stack(v_list)}

    return step, prepack
