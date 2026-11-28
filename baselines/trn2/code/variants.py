"""Per-layer implementation choices for the compiled baselines.

The math is the harness's eager baseline (``megabench/baselines_neuron.py`` for the TP4 cases,
the single-device references for the -nc1 cases); only how a layer is computed changes:

- ``attn``: ``manual`` (the harness's ``attention``: GQA by repeat_interleave, BF16 scores,
  FP32 softmax) or ``sdpa`` (``F.scaled_dot_product_attention``, which on Neuron lowers to
  the NKI flash-attention kernel for unmasked calls).
- ``proj``: ``torch`` (``x @ W.T``) or ``nkilib`` (nkilib ``qkv`` for the fused Q/K/V
  projection, ``output_projection_tkg`` for O, ``mlp`` for gate/up/down). The harness gives
  weights as [out, in] and fresh every trial, so the nkilib path relays them out inside the
  timed call.
- ``moe``: ``loop`` (the baseline: ``top_i.tolist()`` and a Python loop over the routed
  experts, one host sync and graph break per layer) or ``dense`` (device-side routing: all
  local experts are computed and unrouted ones get weight 0; no host sync).
- ``graphfix``: remove the remaining host syncs that split the compiled graph
  (spec-target's ``accepted.item()``; CSM's 0-d embedding index).

Everything else (norms, RoPE, collectives, greedy) is the baseline's code.
"""
from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.distributed as dist
import torch.nn.functional as F


# --- layer implementations ---------------------------------------------------------------

def attention_sdpa(query, key, value, *, scale=None, allowed=None):
    """Same contract as ``megabench.tasks.common.attention`` via F.sdpa."""
    single = query.ndim == 2
    if single:
        query = query.unsqueeze(0)
    q, k, v = (t.transpose(0, 1)[None] for t in (query, key, value))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, scale=scale,
                                         enable_gqa=True)[0].transpose(0, 1)
    return out.squeeze(0) if single else out


def _nki():
    from nkilib.core.mlp.mlp import mlp
    from nkilib.core.output_projection.output_projection_tkg import output_projection_tkg
    from nkilib.core.qkv.qkv import qkv
    from nkilib.core.utils.common_types import ActFnType, NormType, QKVOutputLayout
    return mlp, output_projection_tkg, qkv, ActFnType, NormType, QKVOutputLayout


def nki_qkv(xn, wq, wk, wv, qh, kvh, d):
    _, _, qkv, _, NormType, QKVOutputLayout = _nki()
    fused = torch.cat((wq, wk, wv), dim=0).T.contiguous()          # [H, (qh+2kvh)d]
    out = qkv(xn[None].contiguous(), fused, output_layout=QKVOutputLayout.BSD,
              fused_norm_type=NormType.NO_NORM, d_head=d, num_q_heads=qh, num_kv_heads=kvh)
    out = out.reshape(xn.shape[0], -1)
    return out.split((qh * d, kvh * d, kvh * d), dim=-1)


def nki_oproj(o, wo, qh, d):
    _, output_projection_tkg, *_ = _nki()
    steps = o.shape[0]
    att = o.reshape(steps, qh, d).permute(2, 0, 1)[:, None].permute(0, 1, 3, 2)  # [d,1,qh,S]
    return output_projection_tkg(att.contiguous(), wo.T.contiguous()).reshape(steps, -1)


def nki_mlp(xn, wg, wu, wd, gelu):
    mlp, _, _, ActFnType, NormType, _ = _nki()
    act = ActFnType.GELU_Tanh_Approx if gelu else ActFnType.SiLU
    out = mlp(xn[None].contiguous(), wg.T.contiguous(), wu.T.contiguous(), wd.T.contiguous(),
              activation_fn=act, normalization_type=NormType.NO_NORM)
    out = out[0] if isinstance(out, (list, tuple)) else out
    return out.reshape(xn.shape)


# --- TP4 baseline with switchable layers -------------------------------------------------

def build_tp_variant(case, execution: dict, slots: dict):
    """``megabench.baselines_neuron.build_tp_baseline`` with the layer choices in ``slots``."""
    from megabench.baselines_neuron import _all_reduce, _greedy
    from megabench.tasks.common import attention, rms, rope
    from megabench.tasks.gemma import dequant

    attn_fn = attention_sdpa if slots.get("attn") == "sdpa" else attention
    use_nki = slots.get("proj") == "nkilib"
    dense_moe = slots.get("moe") == "dense"
    graphfix = bool(slots.get("graphfix"))

    family, p = case.family, case.params
    world, rank, group = execution["world_size"], execution["tp_rank"], execution["tp_group"]
    qh, kvh, d, h = p["q_heads"] // world, p["kv_heads"] // world, p["head_dim"], p["hidden"]
    context, vocab = p["context"], p["vocab"] // world
    gemma, spec, moe = family == "quant_step", family == "spec_target_step", family == "moe_step"
    qk_norm = family in ("dense_step", "moe_step", "quant_step")
    eps = 1e-5 if spec else 1e-6
    theta = 500_000.0 if spec else 1_000_000.0
    experts = p.get("experts", world) // world

    def norm(x, weight):
        return rms(x, weight, eps, gemma=gemma)

    def run(values):
        def weight(name, layer, dtype):
            matrix = values[name][layer]
            if gemma:
                matrix = dequant(matrix, values[f"{name}_scale"][layer], p["bits"]).to(dtype)
            return matrix

        def linear(name, layer, x):
            return x @ weight(name, layer, x.dtype).T

        if spec:
            ids = torch.cat((values["token"].reshape(1), values["draft_tokens"]))
            steps = p["draft_depth"] + 1
        else:
            ids, steps = values["token"].reshape(1), 1
        x = values["embed"][ids]
        if gemma:
            x = x * torch.tensor(math.sqrt(h), device=x.device, dtype=torch.bfloat16)
        positions = torch.arange(context, context + steps, device=x.device)
        allowed = None
        if spec:
            allowed = ~(torch.arange(context + steps, device=x.device)[None, :] > positions[:, None])
        k_writes, v_writes, hidden = [], [], []
        for layer in range(p["layers"]):
            xn = norm(x, values["ln1"][layer])
            if use_nki:
                q, k, v = nki_qkv(xn, *(weight(n, layer, xn.dtype) for n in ("wq", "wk", "wv")),
                                  qh, kvh, d)
                q, k, v = q.reshape(steps, qh, d), k.reshape(steps, kvh, d), v.reshape(steps, kvh, d)
            else:
                q = linear("wq", layer, xn).view(steps, qh, d)
                k = linear("wk", layer, xn).view(steps, kvh, d)
                v = linear("wv", layer, xn).view(steps, kvh, d)
            if qk_norm:
                q, k = norm(q, values["qn"][layer]), norm(k, values["kn"][layer])
            if gemma:
                local = (layer + 1) % 6 != 0
                q = rope(q, positions, 10_000.0 if local else 1_000_000.0, factor=1.0 if local else 8.0)
                k = rope(k, positions, 10_000.0 if local else 1_000_000.0, factor=1.0 if local else 8.0)
            else:
                q, k = rope(q, positions, theta), rope(k, positions, theta)
            k_writes.append(k.to(torch.bfloat16))
            v_writes.append(v.to(torch.bfloat16))
            start = max(0, context + 1 - p["local_window"]) if gemma and (layer + 1) % 6 else 0
            keys = torch.cat((values["kcache"][layer, start:], k), dim=0)
            vals = torch.cat((values["vcache"][layer, start:], v), dim=0)
            scale = p.get("query_pre_attn_scalar", d) ** -0.5 if gemma else None
            o = attn_fn(q, keys, vals, scale=scale, allowed=allowed).reshape(steps, qh * d)
            if use_nki:
                proj = nki_oproj(o, weight("wo", layer, o.dtype), qh, d).to(o.dtype)
            else:
                proj = linear("wo", layer, o)
            out = _all_reduce(proj, group)
            x = x + (norm(out, values["ln2"][layer]) if gemma else out)
            xn = norm(x, values["ln3" if gemma else "ln2"][layer])
            if moe:
                router = xn.float() @ values["wrt"][layer].float().T
                top_v, top_i = torch.topk(router[0], p["topk"])
                probs = torch.softmax(top_v, dim=-1)
                if dense_moe:
                    lo = rank * experts
                    is_local = (top_i >= lo) & (top_i < lo + experts)
                    full = torch.zeros(experts, device=x.device, dtype=probs.dtype).index_add(
                        0, (top_i - lo).clamp(0, experts - 1), probs * is_local)
                    gate = torch.einsum("sh,eih->sei", xn, values["wg"][layer])
                    up = torch.einsum("sh,eih->sei", xn, values["wu"][layer])
                    each = torch.einsum("sei,ehi->seh", F.silu(gate) * up, values["wd"][layer])
                    acc = (each.float() * full[None, :, None]).sum(1)
                else:
                    acc = torch.zeros_like(x, dtype=torch.float32)
                    for slot, expert in enumerate(top_i.tolist()):
                        if rank * experts <= expert < (rank + 1) * experts:
                            e = expert - rank * experts
                            gate = xn @ values["wg"][layer, e].T
                            up = xn @ values["wu"][layer, e].T
                            acc = acc + (F.silu(gate) * up @ values["wd"][layer, e].T).float() * probs[slot]
                dist.all_reduce(acc, group=group)
                x = x + acc.to(x.dtype)
            else:
                if use_nki:
                    mlp = nki_mlp(xn, *(weight(n, layer, xn.dtype) for n in ("wg", "wu", "wd")),
                                  gelu=gemma).to(xn.dtype)
                else:
                    gate, up = linear("wg", layer, xn), linear("wu", layer, xn)
                    act = F.gelu(gate, approximate="tanh") if gemma else F.silu(gate)
                    mlp = linear("wd", layer, act * up)
                mlp = _all_reduce(mlp, group)
                x = x + (norm(mlp, values["ln4"][layer]) if gemma else mlp)
            hidden.append(x)
        head = values["lm_head"] if "lm_head" in values else values["embed"][rank * vocab:(rank + 1) * vocab]
        logits = (norm(x, values["fnorm"]) @ head.T).float()
        greedy = _greedy(logits, rank * vocab, group)
        k_write, v_write = torch.stack(k_writes), torch.stack(v_writes)
        if not spec:
            return {"logits": logits[0], "next_token": greedy[0],
                    "k_write": k_write[:, 0].contiguous(), "v_write": v_write[:, 0].contiguous()}
        depth = p["draft_depth"]
        accepted = (greedy[:depth] == values["draft_tokens"]).to(torch.int64).cumprod(0).sum()
        feature_layers = (max(0, p["layers"] // 4 - 1), max(0, p["layers"] // 2 - 1), p["layers"] - 1)
        idx = torch.arange(steps, device=x.device)
        if graphfix:
            # Same outputs as the baseline, without accepted.item().
            drafts = torch.cat((values["draft_tokens"], values["draft_tokens"][:1]))
            committed = torch.where(idx < accepted, drafts, torch.full_like(drafts, -1))
            committed = torch.where(idx == accepted, greedy, committed)
            feats = torch.stack([hidden[i] for i in feature_layers])          # [3, steps, H]
            target = feats.index_select(1, accepted.reshape(1))[:, 0]
        else:
            count = int(accepted.item())
            committed = torch.full((steps,), -1, dtype=torch.int64, device=x.device)
            if count:
                committed[:count] = values["draft_tokens"][:count]
            committed[count] = greedy[count]
            target = torch.stack([hidden[i][count] for i in feature_layers])
        keep = (idx <= accepted)[None, :, None, None]
        return {"logits": logits, "accepted_count": accepted,
                "committed_count": accepted + 1, "committed_tokens": committed,
                "cache_length": accepted + context + 1,
                "target_features": target.to(torch.bfloat16),
                "k_write": k_write.masked_fill(~keep, 0), "v_write": v_write.masked_fill(~keep, 0)}

    return run


# --- single-core (-nc1) references with switchable layers --------------------------------

def build_nc1_variant(case, slots: dict):
    single = replace(case, gpus=1, tp=1, backend="cuda")
    if case.family == "world_frame_step" and slots.get("attn") == "sdpa":
        from megabench.tasks import waypoint

        def _attention(q, k, v):  # waypoint._attention via F.sdpa on BF16 (NKI flash kernel)
            out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                                 v.transpose(0, 1)[None], enable_gqa=True)
            return out[0].transpose(0, 1).to(q.dtype)
        waypoint._attention = _attention
    if case.family == "tts_frame_step":
        from megabench.tasks import csm
        if slots.get("attn") == "sdpa":
            csm.attention = attention_sdpa
        if slots.get("graphfix"):
            return lambda values: csm_reference_graphfix(single, values)
        return lambda values: csm.reference(single, values)
    from megabench.tasks.workloads import _module
    module = _module(single)
    return lambda values: module.reference(single, values)


def csm_reference_graphfix(case, t):
    """``megabench.tasks.csm.reference`` (forced_codes=None) with 1-element embedding indices.

    Indexing the embedding with a 0-d argmax tensor makes dynamo treat it as ``.item()`` and
    split the graph; ``index_select`` with a [1] index keeps one graph. Same math.
    """
    from megabench.tasks import csm
    from megabench.tasks.common import rms

    p = case.params
    books, vocab, context = p["codebooks"], p["audio_vocab"], p["context"]
    device = t["prev_codes"].device
    offsets = torch.arange(books, device=device) * vocab
    x = t["embed_audio"][t["prev_codes"] + offsets].sum(0)
    backbone = {name: t[name] for name in csm.LAYER_NAMES}
    heads = (p["q_heads"], p["kv_heads"], p["head_dim"])
    k_writes, v_writes = [], []
    for layer in range(p["layers"]):
        x, k, v = csm._layer(x, backbone, layer, t["kcache"][layer], t["vcache"][layer],
                             context, heads, csm.BACKBONE_ROPE)
        k_writes.append(k)
        v_writes.append(v)
    hidden = rms(x, t["fnorm"], csm.RMS_EPS)
    logits = [hidden @ t["lm_head"].T]
    depth = {name: t["depth_" + name] for name in csm.LAYER_NAMES}
    dheads = (p["depth_q_heads"], p["depth_kv_heads"], p["depth_head_dim"])
    dlayers, dd = p["depth_layers"], p["depth_head_dim"]
    keys = [hidden.new_empty((0, dheads[1], dd)) for _ in range(dlayers)]
    vals = [hidden.new_empty((0, dheads[1], dd)) for _ in range(dlayers)]
    codes = [logits[0].argmax().reshape(1)]
    for position in range(books):
        if position == 0:
            embedded = hidden
        else:
            row = codes[position - 1] + offsets[position - 1]
            embedded = t["embed_audio"].index_select(0, row)[0]
        y = embedded @ t["depth_proj"].T
        for layer in range(dlayers):
            y, k, v = csm._layer(y, depth, layer, keys[layer], vals[layer], position,
                                 dheads, csm.DEPTH_ROPE)
            keys[layer] = torch.cat((keys[layer], k[None]))
            vals[layer] = torch.cat((vals[layer], v[None]))
        if position > 0:
            y = rms(y, t["depth_fnorm"], csm.RMS_EPS)
            logits.append(y @ t["codebooks_head"][position - 1])
            codes.append(logits[-1].argmax().reshape(1))
    return {
        "codes": torch.cat(codes).to(torch.int64),
        "logits": torch.stack(logits).float(),
        "k_write": torch.stack(k_writes).to(torch.bfloat16),
        "v_write": torch.stack(v_writes).to(torch.bfloat16),
    }
