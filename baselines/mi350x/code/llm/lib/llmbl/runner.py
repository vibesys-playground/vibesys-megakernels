"""Execution-mode wrappers for baseline steps.

A step is ``step(t) -> outputs`` where ``t`` holds the harness inputs plus any
prepacked tensors (keys starting with ``_``).  ``make_run`` wraps it in one of
the execution modes and caches prepacked tensors / graphs / static-address
compiles keyed on the identity of the input tensors.
"""
from __future__ import annotations

import os

import torch

MODES = ("eager", "graph", "compile:default", "compile:default+graph",
         "compile:reduce-overhead", "compile:max-autotune",
         "compile:max-autotune-no-cudagraphs", "compile:max-autotune-no-cudagraphs+graph")

PDL = {"on": False}


def _version(t: torch.Tensor):
    try:
        return t._version
    except RuntimeError:  # inference tensors carry no version counter
        return None


def input_key(inputs: dict) -> tuple:
    return tuple((k, v.data_ptr(), _version(v), tuple(v.shape), str(v.dtype))
                 for k, v in sorted(inputs.items()) if isinstance(v, torch.Tensor))


def _capture(fn, t):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(t)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static = fn(t)
    return graph, static


def make_run(step, mode: str, pdl: bool, prepare=None, inductor=None):
    """prepare(inputs) -> dict of prepacked tensors (cached per input identity)."""
    PDL["on"] = bool(pdl)
    import torch._inductor.config as icfg
    import torch._dynamo
    if hasattr(icfg.triton, "enable_pdl"):
        icfg.triton.enable_pdl = bool(pdl)
    for name, value in (inductor or {}).items():
        obj = icfg
        parts = name.split(".")
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], value)
    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.accumulated_cache_size_limit = 4096
    graph_wrap = mode == "graph" or mode.endswith("+graph")
    cmode = None
    if mode.startswith("compile:"):
        cmode = mode[len("compile:"):].removesuffix("+graph")
    static_inputs = cmode in ("reduce-overhead", "max-autotune")
    fn = step
    if cmode is not None:
        fn = torch.compile(step, mode=cmode, fullgraph=os.environ.get("LLMBL_FULLGRAPH", "1") == "1",
                           dynamic=False)
    state = {"key": None}

    def run(inputs: dict) -> dict:
        key = input_key(inputs)
        if state["key"] != key:
            state.clear()
            state["key"] = key
            t = dict(inputs)
            if prepare is not None:
                t.update(prepare(inputs))
            if static_inputs:
                for v in t.values():
                    if isinstance(v, torch.Tensor):
                        torch._dynamo.mark_static_address(v)
            state["t"] = t
            if graph_wrap:
                state["graph"], state["static"] = _capture(fn, t)
        if graph_wrap:
            state["graph"].replay()
            return state["static"]
        if static_inputs:
            torch.compiler.cudagraph_mark_step_begin()
        return fn(state["t"])

    return run
