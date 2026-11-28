"""Which convention does AITER fused_moe use? Compare against several reference variants."""
import torch, torch.nn.functional as F
from aiter.fused_moe import fused_moe

dev = "cuda"
torch.manual_seed(0)
E, topk, H, I = 128, 8, 2048, 768
xm = torch.randn(1, H, device=dev, dtype=torch.bfloat16)
w1 = (torch.randn(E, 2 * I, H, device=dev) * H ** -0.5).to(torch.bfloat16)
w2 = (torch.randn(E, H, I, device=dev) * I ** -0.5).to(torch.bfloat16)
tw, ti = torch.topk(torch.randn(1, E, device=dev).softmax(-1), topk)
tw = (tw / tw.sum(-1, keepdim=True)).float()
ti = ti.to(torch.int32)


def ref(order="gu", weighted=True):
    out = torch.zeros(1, H, device=dev, dtype=torch.float32)
    for j in range(topk):
        e = ti[0, j].item()
        a, b = (xm.float() @ w1[e].float().t()).chunk(2, -1)
        g, u = (a, b) if order == "gu" else (b, a)
        y = (F.silu(g) * u) @ w2[e].float().t()
        out += (tw[0, j] if weighted else 1.0) * y
    return out


for kw in ({}, {"activation": None}):
    try:
        import aiter
        args = dict(kw)
        if "activation" in args:
            args["activation"] = aiter.ActivationType.Silu
        o = fused_moe(xm, w1, w2, tw, ti, **args).float()
    except Exception as exc:
        print("call", kw, "failed:", type(exc).__name__, str(exc)[:200]); continue
    for order in ("gu", "ug"):
        for weighted in (True, False):
            r = ref(order, weighted)
            print(f"call={kw} order={order} weighted={weighted} rel_err={((o - r).norm() / r.norm()).item():.3e}")
print("out norm", o.norm().item(), "ref norm", ref().norm().item())

from aiter.ops.shuffle import shuffle_weight
for layout in ((16, 16), (32, 16)):
    try:
        w1s, w2s = shuffle_weight(w1, layout), shuffle_weight(w2, layout)
        o = fused_moe(xm, w1s, w2s, tw, ti).float()
        for order in ("gu", "ug"):
            r = ref(order, True)
            print(f"shuffled{layout} order={order} rel_err={((o - r).norm() / r.norm()).item():.3e}")
    except Exception as exc:
        print("shuffled", layout, "failed:", type(exc).__name__, str(exc)[:200])
# vary token count: does M=1 break it?
for M in (2, 16):
    xs = xm.expand(M, H).contiguous()
    tws, tis = tw.expand(M, topk).contiguous(), ti.expand(M, topk).contiguous()
    o = fused_moe(xs, w1, w2, tws, tis).float()[0:1]
    print(f"M={M} unshuffled order=gu rel_err={((o - ref()).norm() / ref().norm()).item():.3e}")
