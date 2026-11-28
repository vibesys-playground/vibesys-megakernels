"""Shared helpers for the mm baselines: cache keys, prepack cache, attention
backends registered as custom ops, and execution-mode wrappers.

Every cache is keyed on (data_ptr, _version, shape, dtype) of the tensors it
depends on, as required by the baseline contract.
"""
from __future__ import annotations

import os
from typing import Callable

import torch
import torch.nn.functional as F

Inputs = dict[str, torch.Tensor]


def tkey(t: torch.Tensor):
    try:
        ver = t._version
    except Exception:  # inference tensors have no version counter
        ver = -1
    return (t.data_ptr(), ver, tuple(t.shape), t.dtype)


def dict_key(t: Inputs, names=None):
    """Identity+version key. Inference tensors have no version counter, so the
    key also holds id(); callers keep the keyed tensors alive (see ``refs``) so
    a freed tensor's address/id cannot be reused by a new input while cached."""
    names = sorted(t) if names is None else names
    return tuple((n, id(t[n]), tkey(t[n])) for n in names)


class Prepack:
    """Cache derived tensors keyed on the identity/version of their sources."""

    def __init__(self, fn: Callable[[Inputs], Inputs], deps: tuple[str, ...]):
        self.fn, self.deps, self.key, self.val = fn, deps, None, None

    def __call__(self, t: Inputs) -> Inputs:
        k = dict_key(t, self.deps)
        if k != self.key:
            self.val = None
            with torch.no_grad():
                self.val = self.fn(t)
            self.key = k
            self.refs = [t[n] for n in self.deps]  # keep sources alive
        return self.val


# ---------------------------------------------------------------- attention ops (ROCm)
# The B300 version used FlashInfer and FlashAttention-4 (CuTe DSL). Here the flash-style kernels
# are AITER's CK/asm flash attention, AITER's Triton MHA, and flash-attention 2.8.3 on its Triton
# AMD backend. ``lib`` picks one: "ck" | "aiter-tri" | "fa2-tri".
FA_KINDS = ("ck", "aiter-tri", "fa2-tri")


def _fa_mod(lib):
    if lib == "ck":
        import aiter
        return aiter.flash_attn_func, aiter.flash_attn_varlen_func
    if lib == "aiter-tri":
        from aiter.ops.triton.mha import flash_attn_func, flash_attn_varlen_func
        return flash_attn_func, flash_attn_varlen_func
    if lib == "fa2-tri":
        from flash_attn import flash_attn_func, flash_attn_varlen_func
        return flash_attn_func, flash_attn_varlen_func
    raise ValueError(lib)


def _first(o):
    return o[0] if isinstance(o, (tuple, list)) else o


@torch.library.custom_op("mm::fa", mutates_args=())
def fa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, lib: str) -> torch.Tensor:
    """q [T,H,d], k/v [S,Hkv,d] -> [T,H,d] (non-causal)."""
    f, _ = _fa_mod(lib)
    return _first(f(q[None].contiguous(), k[None].contiguous(), v[None].contiguous(),
                    softmax_scale=scale, causal=False))[0]


@fa.register_fake
def _(q, k, v, scale, lib):
    return torch.empty_like(q)


@torch.library.custom_op("mm::fa_used", mutates_args=())
def fa_used(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, used: torch.Tensor,
            scale: float, lib: str) -> torch.Tensor:
    """Keys k[:used] only (used: int32 [1] on device), as a one-sequence varlen call."""
    _, f = _fa_mod(lib)
    T, S = q.shape[0], k.shape[0]
    zero = torch.zeros(1, dtype=torch.int32, device=q.device)
    cu_q = torch.cat((zero, zero + T))
    cu_k = torch.cat((zero, used.to(torch.int32)))
    return _first(f(q.contiguous(), k.contiguous(), v.contiguous(), cu_q, cu_k, T, S,
                    softmax_scale=scale, causal=False))


@fa_used.register_fake
def _(q, k, v, used, scale, lib):
    return torch.empty_like(q)


# ---------------------------------------------------------------- AITER fused elementwise ops
@torch.library.custom_op("mm::aiter_rms", mutates_args=())
def aiter_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    import aiter
    shp = x.shape
    return aiter.rms_norm(x.reshape(-1, shp[-1]).contiguous(), w, eps).view(shp)


@aiter_rms.register_fake
def _(x, w, eps):
    return torch.empty_like(x)


@torch.library.custom_op("mm::aiter_add_rms", mutates_args=())
def aiter_add_rms(o: torch.Tensor, x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(rms(x + o) * w, x + o) in one CK kernel."""
    import aiter
    shp = x.shape
    o2, x2 = o.reshape(-1, shp[-1]).contiguous(), x.reshape(-1, shp[-1]).contiguous()
    out, res = torch.empty_like(x2), torch.empty_like(x2)
    aiter.rmsnorm2d_fwd_with_add(out, o2, x2, res, w, eps)
    return out.view(shp), res.view(shp)


@aiter_add_rms.register_fake
def _(o, x, w, eps):
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op("mm::aiter_act_mul", mutates_args=())
def aiter_act_mul(gu: torch.Tensor, act: str) -> torch.Tensor:
    """act(gu[..., :n]) * gu[..., n:] (silu or gelu_tanh)."""
    import aiter
    shp = gu.shape
    g2 = gu.reshape(-1, shp[-1]).contiguous()
    out = torch.empty((g2.shape[0], shp[-1] // 2), dtype=gu.dtype, device=gu.device)
    (aiter.silu_and_mul if act == "silu" else aiter.gelu_tanh_and_mul)(out, g2)
    return out.view(*shp[:-1], shp[-1] // 2)


@aiter_act_mul.register_fake
def _(gu, act):
    return gu.new_empty((*gu.shape[:-1], gu.shape[-1] // 2))


def sdpa_ctx(name: str):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    b = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
         "math": SDPBackend.MATH}[name]
    return sdpa_kernel([b])


def sdpa_thd(q, k, v, backend: str, scale: float, mask=None):
    """[T,H,d] x [S,Hkv,d] via F.scaled_dot_product_attention with one backend."""
    groups = q.shape[1] // k.shape[1]
    qq, kk, vv = (x.transpose(0, 1)[None] for x in (q, k, v))
    if backend == "default":  # plain PyTorch: let SDPA dispatch
        o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, scale=scale,
                                           enable_gqa=groups > 1)
        return o[0].transpose(0, 1)
    if backend != "math" and groups > 1:
        kk = kk.repeat_interleave(groups, 1)
        vv = vv.repeat_interleave(groups, 1)
        gqa = False
    else:
        gqa = groups > 1
    with sdpa_ctx(backend):
        o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, scale=scale,
                                           enable_gqa=gqa)
    return o[0].transpose(0, 1)


# ------------------------------------------------------------------ run modes
MODES = ("eager", "graph", "c-default", "c-ro", "c-ma", "c-manc",
         "c-default+graph", "c-manc+graph", "c-ro-static")


def _capture(fn, t, warm=3):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn(t)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(t)
    return g, out


def make_runner(step: Callable[[Inputs], Inputs], mode: str, pdl: bool,
                prepack: Prepack | None = None, fullgraph: bool = True) -> Callable:
    """Wrap ``step(merged_inputs)`` in one execution mode."""
    import torch._inductor.config as ic
    ic.fx_graph_cache = True
    fn = step
    base = mode.split("+")[0]
    if base.startswith("c-"):
        cmode = {"c-default": "default", "c-ro": "reduce-overhead", "c-ma": "max-autotune",
                 "c-manc": "max-autotune-no-cudagraphs",
                 "c-ro-static": "reduce-overhead"}[base]
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.accumulated_cache_size_limit = 512
        fn = torch.compile(step, mode=cmode, fullgraph=fullgraph, dynamic=False)
    use_graph = mode.endswith("+graph") or mode == "graph"
    state = {"key": None, "graph": None, "out": None}

    def merged(t):
        if prepack is None:
            return t
        return {**t, **prepack(t)}

    def run(t: Inputs) -> Inputs:
        if base == "c-ro-static":
            k = dict_key(t)
            if k != state["key"]:
                for v in t.values():
                    torch._dynamo.mark_static_address(v)
                state["key"] = k
            return fn(merged(t))
        if not use_graph:
            return fn(merged(t))
        k = dict_key(t)
        if k != state["key"]:
            state["graph"] = state["out"] = None
            torch.cuda.synchronize()
            m = merged(t)
            state["graph"], state["out"] = _capture(fn, m)
            state["m"] = m  # keeps the keyed input tensors alive
            state["key"] = k
        state["graph"].replay()
        return state["out"]

    return run


def cfg_from_env(defaults: dict) -> dict:
    cfg = dict(defaults)
    for k in list(cfg):
        e = os.environ.get("MM_" + k.upper())
        if e is not None:
            cfg[k] = type(defaults[k])(e) if not isinstance(defaults[k], bool) else e == "1"
    return cfg
