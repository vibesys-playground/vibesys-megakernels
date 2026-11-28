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


# ---------------------------------------------------------------- attention ops
_lib_defined = set()


def _fi():
    import flashinfer
    return flashinfer


@torch.library.custom_op("mm::fi_prefill", mutates_args=())
def fi_prefill(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
               backend: str) -> torch.Tensor:
    return _fi().single_prefill_with_kv_cache(q, k, v, causal=False, sm_scale=scale,
                                              kv_layout="NHD", backend=backend)


@fi_prefill.register_fake
def _(q, k, v, scale, backend):
    return torch.empty_like(q)


@torch.library.custom_op("mm::fi_prefill_mask", mutates_args=())
def fi_prefill_mask(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor,
                    scale: float) -> torch.Tensor:
    return _fi().single_prefill_with_kv_cache(q, k, v, custom_mask=mask, sm_scale=scale,
                                              kv_layout="NHD")


@fi_prefill_mask.register_fake
def _(q, k, v, mask, scale):
    return torch.empty_like(q)


@torch.library.custom_op("mm::fi_decode", mutates_args=())
def fi_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
              tc: bool) -> torch.Tensor:
    return _fi().single_decode_with_kv_cache(q, k, v, kv_layout="NHD", sm_scale=scale,
                                             use_tensor_cores=tc)


@fi_decode.register_fake
def _(q, k, v, scale, tc):
    return torch.empty_like(q)


@torch.library.custom_op("mm::fa4", mutates_args=())
def fa4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """q [T,H,d], k/v [S,Hkv,d] -> [T,H,d] (non-causal)."""
    from flash_attn.cute import flash_attn_func
    out = flash_attn_func(q[None], k[None], v[None], softmax_scale=scale, causal=False)
    if isinstance(out, tuple):
        out = out[0]
    return out[0]


@fa4.register_fake
def _(q, k, v, scale):
    return torch.empty_like(q)


@torch.library.custom_op("mm::fa4_used", mutates_args=())
def fa4_used(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, used: torch.Tensor,
             scale: float) -> torch.Tensor:
    """Keys k[:used] only (used: int32 [1] on device)."""
    from flash_attn.cute import flash_attn_varlen_func
    out = flash_attn_varlen_func(q[None], k[None], v[None], seqused_k=used,
                                 softmax_scale=scale, causal=False)
    if isinstance(out, tuple):
        out = out[0]
    return out[0]


@fa4_used.register_fake
def _(q, k, v, used, scale):
    return torch.empty_like(q)


def sdpa_ctx(name: str):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    b = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
         "cudnn": SDPBackend.CUDNN_ATTENTION, "math": SDPBackend.MATH}[name]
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
    if pdl:
        ic.triton.enable_pdl = True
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
