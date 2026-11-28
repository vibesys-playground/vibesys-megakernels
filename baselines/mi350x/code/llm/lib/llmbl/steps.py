"""Configurable capture-safe decode steps for the five LLM cases.

Each builder mirrors the matching ``megabench.baselines`` builder (same math,
indices on device, host constants built before capture) and swaps the
backend of each op slot by name.  ``K`` is the composition:

  norm:  ref | aiter | frms           (RMSNorm; AITER CK rms_norm; F.rms_norm)
  gemv:  blas | aiter-tgemm | aiter-tri  (hipBLASLt/rocBLAS per K["blas"]; AITER tuned GEMM; AITER Triton)
  fuse:  True -> prepacked QKV and gate|up weights
  attn:  ref | sdpa-<auto|math|flash|efficient> | aiter | aiter-tri | fa2-tri
  moe:   gather | triton | grouped_mm | aiter  (index_select + bmm | Triton in-place expert GEMV |
         torch._grouped_mm | AITER fused_moe (CK/asm))
  quant: dequant | harness | triton | int8pack | int4pack
  builder: True -> use megabench.baselines.build(case) unchanged
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from megabench.baselines import _row, _rope_row, _w8a16_linear
from megabench.tasks.references.qwen3 import _rot_half

from . import ops


def _kv(K, name, default):
    return K.get(name, default)


# ------------------------------------------------------------------ Qwen3 dense / MoE
def qwen(case, K, device):
    p = case.params
    if case.family == "dense_step":
        from megabench.tasks.dense import _qwen3_config
        cfg = _qwen3_config(case)
        moe = False
    else:
        from megabench.tasks.moe import config
        cfg = config(case)
        moe = True
    qh, kvh, d, eps = cfg.q_heads, cfg.kv_heads, cfg.head_dim, cfg.eps
    layers = cfg.layers
    cos, sin = _rope_row(cfg, p["context"], device)
    cb, sb = cos.to(torch.bfloat16), sin.to(torch.bfloat16)
    norm, gemv, attn = _kv(K, "norm", "ref"), _kv(K, "gemv", "cublas"), _kv(K, "attn", "ref")
    moe_kind = _kv(K, "moe", "gather")
    fused = gemv == "fused" or K.get("fuse", False)
    gk = "cublas" if gemv == "fused" else gemv
    M = lambda w, x: ops.mv(gk, w, x)
    scale = d ** -0.5

    def prepare(t):
        out = {}
        if fused:
            out["_wqkv"] = torch.cat((t["wq"], t["wk"], t["wv"]), dim=1)
            if not moe:
                out["_wgu"] = torch.cat((t["wg"], t["wu"]), dim=1)
        if moe and moe_kind == "aiter":
            # AITER fused_moe takes w1 = [E, 2I, H] (gate rows then up rows) and w2 = [E, H, I],
            # both pre-shuffled.
            from .kernels import moe_aiter_pack
            out["_w13"], out["_w2"] = moe_aiter_pack(t["wg"], t["wu"], t["wd"])
        return out

    def step(t):
        x = _row(t["embed"], t["token"])
        k_writes, v_writes = [], []
        for layer in range(layers):
            xn = ops.rmsnorm(norm, x, t["ln1"][layer], eps)
            if fused:
                q, k, v = M(t["_wqkv"][layer], xn).split((qh * d, kvh * d, kvh * d))
            else:
                q, k, v = M(t["wq"][layer], xn), M(t["wk"][layer], xn), M(t["wv"][layer], xn)
            q = ops.rmsnorm(norm, q.view(qh, d), t["qn"][layer], eps)
            k = ops.rmsnorm(norm, k.view(kvh, d), t["kn"][layer], eps)
            v = v.view(kvh, d)
            q = q * cb + _rot_half(q) * sb
            k = k * cb + _rot_half(k) * sb
            k_writes.append(k)
            v_writes.append(v)
            o = ops.attend(attn, q, k, v, t["kcache"][layer], t["vcache"][layer], scale)
            x = x + M(t["wo"][layer], o.reshape(qh * d))
            xn = ops.rmsnorm(norm, x, t["ln2"][layer], eps)
            if not moe:
                if fused:
                    gate, up = M(t["_wgu"][layer], xn).split((cfg.inter, cfg.inter))
                else:
                    gate, up = M(t["wg"][layer], xn), M(t["wu"][layer], xn)
                x = x + M(t["wd"][layer], F.silu(gate) * up)
                continue
            router = t["wrt"][layer].float() @ xn.float()
            top_v, top_i = torch.topk(router, cfg.topk)
            probs = torch.softmax(top_v, dim=-1)
            if moe_kind == "aiter":
                from .kernels import moe_aiter
                x = x + moe_aiter(xn, top_i, probs, t["_w13"][layer], t["_w2"][layer])
                continue
            if moe_kind == "triton":
                from .kernels import moe_triton
                x = moe_triton(xn, top_i, probs, t["wg"][layer], t["wu"][layer],
                               t["wd"][layer], x)
                continue
            if moe_kind == "grouped_mm":
                # torch._grouped_mm over all experts; one row per selected expert,
                # rows sorted by expert id, empty groups for the others.
                order = torch.argsort(top_i)
                ids_sorted = top_i[order]
                counts = torch.zeros(cfg.experts, device=xn.device, dtype=torch.int32).scatter_add_(
                    0, ids_sorted, torch.ones_like(ids_sorted, dtype=torch.int32))
                offs = counts.cumsum(0, dtype=torch.int32)
                a = xn[None].expand(cfg.topk, -1).contiguous()
                gate = torch._grouped_mm(a, t["wg"][layer].transpose(1, 2), offs=offs)
                up = torch._grouped_mm(a, t["wu"][layer].transpose(1, 2), offs=offs)
                hidden = F.silu(gate) * up
                down = torch._grouped_mm(hidden, t["wd"][layer].transpose(1, 2), offs=offs)
                ps = probs[order]
                acc = torch.zeros_like(x, dtype=torch.float32)
                for slot in range(cfg.topk):
                    acc = acc + down[slot].float() * ps[slot]
                x = x + acc.to(x.dtype)
                continue
            gate = t["wg"][layer].index_select(0, top_i) @ xn
            up = t["wu"][layer].index_select(0, top_i) @ xn
            hidden = F.silu(gate) * up
            down = (t["wd"][layer].index_select(0, top_i) @ hidden.unsqueeze(-1)).squeeze(-1)
            acc = torch.zeros_like(x, dtype=torch.float32)
            for slot in range(cfg.topk):
                acc = acc + down[slot].float() * probs[slot]
            x = x + acc.to(x.dtype)
        head = t["lm_head"] if moe else t["embed"]
        logits = M(head, ops.rmsnorm(norm, x, t["fnorm"], eps)).float()
        return {"logits": logits, "next_token": logits.argmax().to(torch.int64),
                "k_write": torch.stack(k_writes), "v_write": torch.stack(v_writes)}

    return step, prepare


# ------------------------------------------------------------------ Llama-3.1-8B EAGLE3 verify
def eagle3(case, K, device):
    p = case.params
    depth, context, d = p["draft_depth"], p["context"], p["head_dim"]
    qh, kvh, layers = p["q_heads"], p["kv_heads"], p["layers"]
    steps = depth + 1
    positions = torch.arange(context, context + steps, device=device)
    future_mask = (torch.arange(context + steps, device=device)[None, :] > positions[:, None])
    allowed = ~future_mask
    slots = torch.arange(steps, device=device)
    feature_layers = (max(0, layers // 4 - 1), max(0, layers // 2 - 1), layers - 1)
    # rope(x, positions, 500000) tables, built once (same float64 math as tasks.common.rope)
    inv = 500_000.0 ** (-torch.arange(0, d, 2, device=device, dtype=torch.float64) / d)
    phase = torch.outer(positions.to(torch.float64), inv)
    phase = torch.cat((phase, phase), dim=-1)
    cb = phase.cos().float().to(torch.bfloat16)[:, None]
    sb = phase.sin().float().to(torch.bfloat16)[:, None]
    norm, gemv, attn = _kv(K, "norm", "ref"), _kv(K, "gemv", "cublas"), _kv(K, "attn", "ref")
    fused = gemv == "fused" or K.get("fuse", False)
    gk = "cublas" if gemv == "fused" else gemv
    MM = lambda x, w: ops.mm(gk, x, w)
    scale = d ** -0.5

    def prepare(t):
        if not fused:
            return {}
        return {"_wqkv": torch.cat((t["wq"], t["wk"], t["wv"]), dim=1),
                "_wgu": torch.cat((t["wg"], t["wu"]), dim=1)}

    def step(t):
        drafts = t["draft_tokens"]
        token_ids = torch.cat((t["token"].reshape(1), drafts))
        x = t["embed"].index_select(0, token_ids)
        k_writes, v_writes, features = [], [], {}
        for layer in range(layers):
            xn = ops.rmsnorm(norm, x, t["ln1"][layer], 1e-5)
            if fused:
                q, k, v = MM(xn, t["_wqkv"][layer]).split((qh * d, kvh * d, kvh * d), dim=-1)
            else:
                q, k, v = MM(xn, t["wq"][layer]), MM(xn, t["wk"][layer]), MM(xn, t["wv"][layer])
            q, k, v = q.reshape(steps, qh, d), k.reshape(steps, kvh, d), v.reshape(steps, kvh, d)
            q = q * cb + _rot_half(q) * sb
            k = k * cb + _rot_half(k) * sb
            k_writes.append(k)
            v_writes.append(v)
            o = ops.attend(attn, q, k, v, t["kcache"][layer], t["vcache"][layer], scale,
                           mask=allowed)
            x = x + MM(o.reshape(steps, qh * d), t["wo"][layer])
            xn = ops.rmsnorm(norm, x, t["ln2"][layer], 1e-5)
            if fused:
                gate, up = MM(xn, t["_wgu"][layer]).split((p["intermediate"],) * 2, dim=-1)
            else:
                gate, up = MM(xn, t["wg"][layer]), MM(xn, t["wu"][layer])
            x = x + MM(F.silu(gate) * up, t["wd"][layer])
            if layer in feature_layers:
                features[layer] = x
        logits = MM(ops.rmsnorm(norm, x, t["fnorm"], 1e-5), t["lm_head"])
        greedy = logits.argmax(-1)
        accepted = (greedy[:depth] == drafts).to(torch.int64).cumprod(0).sum()
        padded = torch.cat((drafts, drafts.new_full((1,), -1)))
        committed = torch.where(slots < accepted, padded, padded.new_full((), -1))
        committed = torch.where(slots == accepted, greedy, committed)
        keep = (slots <= accepted)[None, :, None, None]
        target_features = torch.stack(
            [_row(features[index], accepted) for index in feature_layers]).to(torch.bfloat16)
        return {
            "logits": logits.float(),
            "accepted_count": accepted.to(torch.int64),
            "committed_count": (accepted + 1).to(torch.int64),
            "committed_tokens": committed,
            "cache_length": (accepted + context + 1).to(torch.int64),
            "target_features": target_features,
            "k_write": torch.stack(k_writes).masked_fill(~keep, 0),
            "v_write": torch.stack(v_writes).masked_fill(~keep, 0),
        }

    return step, prepare


# ------------------------------------------------------------------ Gemma 3 4B W8/W4 decode (b1)
def gemma(case, K, device):
    from megabench.tasks.gemma import dequant
    p = case.params
    h, d, context, bits, window = (p["hidden"], p["head_dim"], p["context"], p["bits"],
                                   p["local_window"])
    qh, kvh = p["q_heads"], p["kv_heads"]
    assert p["batch"] == 1 and not case.contexts and p.get("tokens", 1) == 1
    # Every cached position is inside the local window at this context, so local and
    # global layers attend the same positions (they differ only in RoPE).
    assert context + 1 <= window
    attn_scale = p.get("query_pre_attn_scalar", d) ** -0.5
    embed_scale = torch.full((), math.sqrt(h), device=device, dtype=torch.bfloat16)
    norm, attn, quant = _kv(K, "norm", "ref"), _kv(K, "attn", "ref"), _kv(K, "quant", "dequant")

    def tables(theta, factor):
        inv = theta ** (-torch.arange(0, d, 2, device=device, dtype=torch.float64) / d)
        phase = torch.outer(torch.tensor([context], device=device, dtype=torch.float64) / factor, inv)
        phase = torch.cat((phase, phase), dim=-1)
        return phase.cos().float().to(torch.bfloat16), phase.sin().float().to(torch.bfloat16)

    rope_t = {True: tables(10_000.0, 1.0), False: tables(1_000_000.0, 8.0)}

    def prepare(t):
        out = {}
        if quant == "int8pack":
            for n in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                out[f"_{n}_s16"] = t[f"{n}_scale"].to(torch.bfloat16)
        if quant == "int4pack":
            # tinygemm layout, group size 128, scale replicated per group, zero 0:
            # w = (q - 8) * scale, q = stored nibble (value + 8).
            for n in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                W, S = t[n], t[f"{n}_scale"]
                N, KB = W.shape[1:]
                Kd = KB * 2
                packs, szs = [], []
                for l in range(W.shape[0]):
                    lo, hi = W[l] & 15, W[l] >> 4
                    q = torch.stack((lo, hi), -1).flatten(-2)
                    packs.append(torch._convert_weight_to_int4pack(
                        ((q[:, ::2] << 4) | q[:, 1::2]).to(torch.uint8), 8))
                    sc = S[l].to(torch.bfloat16)[None, :, None].expand(Kd // 128, N, 1)
                    szs.append(torch.cat((sc, torch.zeros_like(sc)), -1).contiguous())
                out[f"_{n}_i4"] = torch.stack(packs)
                out[f"_{n}_sz"] = torch.stack(szs)
        return out

    def linear(t, name, layer, x):  # x [K] -> [N]
        w, s = t[name][layer], t[f"{name}_scale"][layer]
        if quant == "dequant":
            return dequant(w, s, bits).to(x.dtype) @ x
        if quant == "harness":
            assert bits == 8
            return _w8a16_linear(x[None], w, s)[0]
        if quant == "triton":
            from .kernels import wq_gemv
            return wq_gemv(x, w, s, bits)
        if quant == "int8pack":
            assert bits == 8
            return torch._weight_int8pack_mm(x[None], w, t[f"_{name}_s16"][layer])[0]
        if quant == "int4pack":
            assert bits == 4
            return torch._weight_int4pack_mm(x[None], t[f"_{name}_i4"][layer], 128,
                                             t[f"_{name}_sz"][layer])[0]
        raise ValueError(quant)

    def rotate(x, table):
        c, s_ = table
        half = d // 2
        return x * c + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * s_

    def step(t):
        x = _row(t["embed"], t["token"]) * embed_scale
        k_writes, v_writes = [], []
        for layer in range(p["layers"]):
            xn = ops.rmsnorm(norm, x, t["ln1"][layer], gemma=True)
            q = ops.rmsnorm(norm, linear(t, "wq", layer, xn).view(qh, d), t["qn"][layer], gemma=True)
            k = ops.rmsnorm(norm, linear(t, "wk", layer, xn).view(kvh, d), t["kn"][layer], gemma=True)
            v = linear(t, "wv", layer, xn).view(kvh, d)
            local = (layer + 1) % 6 != 0
            q, k = rotate(q, rope_t[local]), rotate(k, rope_t[local])
            k_writes.append(k)
            v_writes.append(v)
            o = ops.attend(attn, q, k, v, t["kcache"][layer], t["vcache"][layer], attn_scale)
            x = x + ops.rmsnorm(norm, linear(t, "wo", layer, o.reshape(qh * d)),
                                t["ln2"][layer], gemma=True)
            xn = ops.rmsnorm(norm, x, t["ln3"][layer], gemma=True)
            gate = linear(t, "wg", layer, xn)
            up = linear(t, "wu", layer, xn)
            mlp = linear(t, "wd", layer, F.gelu(gate, approximate="tanh") * up)
            x = x + ops.rmsnorm(norm, mlp, t["ln4"][layer], gemma=True)
        logits = (t["embed"] @ ops.rmsnorm(norm, x, t["fnorm"], gemma=True)).float()
        return {"logits": logits, "next_token": logits.argmax().to(torch.int64),
                "k_write": torch.stack(k_writes), "v_write": torch.stack(v_writes)}

    return step, prepare


def build_step(case, K, device="cuda"):
    if K.get("builder"):
        from megabench.baselines import build
        return build(case, device), None
    fam = case.family
    if fam in ("dense_step", "moe_step"):
        return qwen(case, K, device)
    if fam == "spec_target_step":
        return eagle3(case, K, device)
    if fam == "quant_step":
        return gemma(case, K, device)
    raise NotImplementedError(fam)
