"""moe_diag.py: is the native MPK MoE divergence routing near-ties (numerics) or a bug?
Runs the MPK graph once, then a copy of MegaBench's MoeRefDecoder step that
records the per-layer residual, with the router either FP32 (as MegaBench) or
BF16 (as MPK), and also *forced* to MPK's expert choice per layer is not
observable, so we report: per-layer max |x_mpk - x_ref| for both routers, and the
per-layer top-k sets of both references (how often fp32 vs bf16 routing differ)."""
import importlib.util
import json
import secrets
import sys

sys.path.insert(0, "/root/bl/mpk/common")
import torch  # noqa: E402
from megabench.cases import select_cases  # noqa: E402
from megabench.tasks.workloads import make_inputs  # noqa: E402
from megabench.tasks.references.qwen3 import _rms, _rot_half, rope_tables  # noqa: E402
from megabench.tasks.common import attention  # noqa: E402
from megabench.tasks.moe import config  # noqa: E402

spec = importlib.util.spec_from_file_location("sub", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
case = select_cases("all", ["moe-step-qwen3-30b-a3b-b1-s128"])[0]


def ref_layers(cfg, w, kc, vc, token, pos, router_fp32=True, teacher=None):
    cos, sin = rope_tables(cfg, "cuda")
    D, QH, KVH = cfg.head_dim, cfg.q_heads, cfg.kv_heads
    x = w["embed"][token]
    xs, tops = [], []
    for l in range(cfg.layers):
        if teacher is not None and l > 0:
            x = teacher[l - 1].to(torch.bfloat16)
        xn = _rms(x, w["ln1"][l], cfg.eps)
        q = _rms((w["wq"][l] @ xn).view(QH, D), w["qn"][l], cfg.eps)
        k = _rms((w["wk"][l] @ xn).view(KVH, D), w["kn"][l], cfg.eps)
        v = (w["wv"][l] @ xn).view(KVH, D)
        q = q * cos[pos].to(q.dtype) + _rot_half(q) * sin[pos].to(q.dtype)
        k = k * cos[pos].to(k.dtype) + _rot_half(k) * sin[pos].to(k.dtype)
        ks = torch.cat((kc[l], k[None]))
        vs = torch.cat((vc[l], v[None]))
        x = x + w["wo"][l] @ attention(q, ks, vs).reshape(QH * D)
        xn = _rms(x, w["ln2"][l], cfg.eps)
        logits = (w["wrt"][l].float() @ xn.float()) if router_fp32 else (w["wrt"][l] @ xn).float()
        top_v, top_i = torch.topk(logits, cfg.topk)
        tops.append(sorted(top_i.tolist()))
        probs = torch.softmax(top_v, -1)
        acc = torch.zeros_like(x, dtype=torch.float32)
        for s in range(cfg.topk):
            e = int(top_i[s])
            h = torch.nn.functional.silu(w["wg"][l, e] @ xn) * (w["wu"][l, e] @ xn)
            acc = acc + (w["wd"][l, e] @ h).float() * probs[s]
        x = x + acc.to(x.dtype)
        xs.append(x.clone())
    return xs, tops


with torch.inference_mode():
    v = make_inputs(case, secrets.randbits(32), "cuda")
    run = mod.build(case.to_dict())
    run(v)
    torch.cuda.synchronize()
    inst = mod._instance()
    cfg = config(case)
    ctx = case.params["context"]
    tok = int(v["token"].item())
    mpk_x = [inst.xs[2 * l + 1][0].float() for l in range(cfg.layers)]
    out = {}
    for name, f32, tf in (("router_fp32", True, None), ("router_bf16", False, None),
                          ("teacher_forced_fp32", True, mpk_x), ("teacher_forced_bf16", False, mpk_x)):
        xs, tops = ref_layers(cfg, v, v["kcache"], v["vcache"], tok, ctx, f32, tf)
        out[name] = {"x_maxabs_per_layer": [round(float((a - b.float()).abs().max()), 4) for a, b in zip(mpk_x, xs)],
                     "tops": tops}
    diff = [int(a != b) for a, b in zip(out["router_fp32"]["tops"], out["router_bf16"]["tops"])]
    print("ROUTING_SET_DIFFERS_fp32_vs_bf16_per_layer", diff)
    for k in out:
        print(k, "x_maxabs_per_layer", out[k]["x_maxabs_per_layer"])
    print("last-layer MPK routing indices mask:", inst.a["mask"].tolist()[:8], "topw", inst.a["topw"].tolist())
    print("ref fp32 last-layer top set", out["router_fp32"]["tops"][-1])
