"""Qwen3-0.6B decode step as one persistent HIP megakernel (see mk_kernel.hip).

The kernel is compiled with hipcc to a code object in build() and launched
through the HIP module API (ctypes) on torch's current stream: one launch per
step. Set MK_TIMELINE=1 to build an instrumented kernel that records per-block,
per-phase wall-clock timestamps (see tools/timeline.py).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
import weakref
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SRC = HERE / "mk_kernel.hip"
NTHREADS = 512
NLAYER = 28
TL_SLOTS = 1 + NLAYER * 5 + 2

_PARAM_NAMES = (
    "token", "ln1", "wq", "wk", "wv", "qn", "kn", "wo", "ln2", "wg", "wu", "wd",
    "fnorm", "embed", "kcache", "vcache", "logits", "next_token", "k_write",
    "v_write", "ws", "bar", "timeline",
)


class _Params(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in _PARAM_NAMES]


def _hip():
    lib = ctypes.CDLL("libamdhip64.so")
    lib.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    lib.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                         ctypes.c_char_p]
    lib.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
    lib.hipExtMallocWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                                          ctypes.c_uint]
    lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.hipFree.argtypes = [ctypes.c_void_p]
    return lib


HIP_DEVICE_MALLOC_UNCACHED = 0x3


def _cache_dir() -> Path:
    for d in (HERE / ".cache" / "mk", Path(tempfile.gettempdir()) / "mk_cache"):
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / ".probe"
            probe.write_text("x")
            probe.unlink()
            return d
        except OSError:
            continue
    return Path(tempfile.mkdtemp())


def _compile(timeline: bool) -> Path:
    flags = ["-O3", "--offload-arch=gfx950", "-std=c++17"]
    if timeline:
        flags.append("-DMK_TIMELINE")
    src = SRC.read_bytes()
    key = hashlib.sha256(src + " ".join(flags).encode()).hexdigest()[:16]
    out = _cache_dir() / f"mk_{key}.hsaco"
    if not out.exists():
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["hipcc", "--genco", *flags, str(SRC), "-o", str(tmp)], check=True)
        os.replace(tmp, out)
    return out


def build(case: dict, timeline: bool | None = None):
    p = case["params"]
    assert (p["batch"], p["context"], p["layers"], p["hidden"], p["q_heads"], p["kv_heads"],
            p["head_dim"], p["intermediate"], p["vocab"]) == (
                1, 128, 28, 1024, 16, 8, 128, 3072, 151936), "kernel is specialized"
    if timeline is None:
        timeline = os.environ.get("MK_TIMELINE", "0") == "1"
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.empty(1, device=dev)  # make sure the HIP context exists
    hip = _hip()
    module = ctypes.c_void_p()
    assert hip.hipModuleLoad(ctypes.byref(module), str(_compile(timeline)).encode()) == 0
    func = ctypes.c_void_p()
    assert hip.hipModuleGetFunction(ctypes.byref(func), module, b"mk_step") == 0
    grid = torch.cuda.get_device_properties(dev).multi_processor_count

    assert grid == 256, "kernel row maps assume 256 CUs (one block per CU)"
    # tagged activations: 28 layers x (qkv 4096 + att 2048 + x1 1024 + h 3072 + x 1024)
    # 64-bit words + per-block argmax partials. Zeroed once; tags are per-call epochs.
    ws_words = 28 * (4096 + 2048 + 1024 + 3072 + 1024) + 2 * grid + 64
    # Uncached (MTYPE UC) memory: every ws access is an agent-scope atomic, and
    # uncached tags become visible to pollers sooner than in coarse-grained memory.
    ws = ctypes.c_void_p()
    assert hip.hipSetDevice(dev.index) == 0
    assert hip.hipExtMallocWithFlags(ctypes.byref(ws), ws_words * 8,
                                     HIP_DEVICE_MALLOC_UNCACHED) == 0
    assert hip.hipMemset(ws, 0, ws_words * 8) == 0
    ws_ptr = ws.value
    bar = torch.zeros(16, device=dev, dtype=torch.int64)  # monotonic call counter, never reset
    tl = torch.zeros(2 * grid * TL_SLOTS if timeline else 1, device=dev, dtype=torch.int64)
    torch.cuda.synchronize(dev)

    vocab, L = p["vocab"], p["layers"]
    state = {"module": module, "func": func, "ws": ws, "bar": bar, "timeline": tl,
             "grid": grid}

    def run(inputs: dict) -> dict:
        logits = torch.empty(vocab, device=dev, dtype=torch.float32)
        next_token = torch.empty((), device=dev, dtype=torch.int64)
        k_write = torch.empty(L, 8, 128, device=dev, dtype=torch.bfloat16)
        v_write = torch.empty(L, 8, 128, device=dev, dtype=torch.bfloat16)
        ptrs = {name: inputs[name].data_ptr() for name in _PARAM_NAMES[:16]}
        for name in _PARAM_NAMES[1:16]:
            assert inputs[name].is_contiguous() and inputs[name].dtype == torch.bfloat16
        ptrs.update(logits=logits.data_ptr(), next_token=next_token.data_ptr(),
                    k_write=k_write.data_ptr(), v_write=v_write.data_ptr(),
                    ws=ws_ptr, bar=bar.data_ptr(), timeline=tl.data_ptr())
        params = _Params(**ptrs)
        args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(params), ctypes.c_void_p))
        stream = torch.cuda.current_stream(dev).cuda_stream
        rc = hip.hipModuleLaunchKernel(func, grid, 1, 1, NTHREADS, 1, 1, 0,
                                       ctypes.c_void_p(stream), args, None)
        if rc != 0:
            raise RuntimeError(f"hipModuleLaunchKernel failed: {rc}")
        return {"logits": logits, "next_token": next_token, "k_write": k_write,
                "v_write": v_write}

    run.state = state
    # free ws when run is collected (not at interpreter exit, after HIP teardown)
    weakref.finalize(run, hip.hipFree, ws_ptr).atexit = False
    return run
