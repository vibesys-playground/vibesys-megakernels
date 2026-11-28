"""Gemma-3-4B W4A16 decode step as one persistent CUDA megakernel launch.

build() compiles gemma_megakernel.cu with nvcc into a shared library (cached
by source hash) and allocates the kernel's scratch and grid-barrier state.
run() allocates the outputs with torch.empty (no GPU work) and launches the
kernel once, cooperatively, on the current stream.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "gemma_megakernel.cu")

GEOMETRY = {"batch": 1, "context": 128, "layers": 34, "hidden": 2560, "q_heads": 8,
            "kv_heads": 4, "head_dim": 256, "intermediate": 10240, "vocab": 262144,
            "bits": 4}


def _nvcc() -> str:
    for cand in (shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("nvcc not found")


def _compile() -> ctypes.CDLL:
    with open(SOURCE, "rb") as f:
        src = f.read()
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"
    flags = ["-O3", f"-arch={arch}", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
             "-Xptxas", "-v", "-lineinfo"]
    key = hashlib.sha256(src + " ".join(flags).encode()).hexdigest()[:16]
    out_dir = os.path.join(tempfile.gettempdir(), f"gemma_mk_{key}")
    os.makedirs(out_dir, exist_ok=True)
    lib = os.path.join(out_dir, "gemma_mk.so")
    if not os.path.exists(lib):
        tmp = f"{lib}.{os.getpid()}.tmp"
        proc = subprocess.run([_nvcc(), *flags, SOURCE, "-o", tmp],
                              capture_output=True, text=True)
        sys.stderr.write(proc.stdout + proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{proc.stderr}")
        os.replace(tmp, lib)
    return ctypes.CDLL(lib)


def build(case: dict):
    params = case["params"]
    for name, want in GEOMETRY.items():
        if params.get(name) != want:
            raise ValueError(f"megakernel is built for {name}={want}, got {params.get(name)}")
    if params.get("query_pre_attn_scalar", params["head_dim"]) != 256:
        raise ValueError("megakernel assumes query_pre_attn_scalar == 256")
    if params["local_window"] < params["context"] + 1:
        raise ValueError("megakernel assumes the local window covers the whole context")

    device = torch.device("cuda", torch.cuda.current_device())
    lib = _compile()
    lib.mk_launch.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_uint64]
    lib.mk_launch.restype = ctypes.c_int
    lib.mk_grid.argtypes = [ctypes.c_int]
    lib.mk_grid.restype = ctypes.c_int
    grid = lib.mk_grid(device.index)
    if grid <= 0:
        raise RuntimeError(f"mk_grid failed: {grid}")
    # RoPE inverse frequencies / pi (geometry only: theta, head_dim), as FP32
    # hi/lo pairs of the reference's FP64 values; the kernel multiplies by the
    # position and does the trig in FP32 every call.
    hd = params["head_dim"]
    inv = torch.stack([th ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
                       for th in (10_000.0, 1_000_000.0)]) / math.pi
    hi = inv.float()
    lo = (inv - hi.double()).float()
    rope = torch.stack((hi, lo), dim=-1).contiguous()
    lib.mk_set_rope.argtypes = [ctypes.c_void_p]
    lib.mk_set_rope.restype = ctypes.c_int
    err = lib.mk_set_rope(ctypes.c_void_p(rope.data_ptr()))
    if err != 0:
        raise RuntimeError(f"mk_set_rope failed with cudaError {err}")
    scratch = torch.zeros(lib.mk_scratch_floats(), dtype=torch.float32, device=device)
    barrier = torch.zeros(192, dtype=torch.int32, device=device)
    torch.cuda.synchronize(device)

    layers, kvh, hd = params["layers"], params["kv_heads"], params["head_dim"]
    vocab = params["vocab"]
    names = ("token", "embed", "ln1", "ln2", "ln3", "ln4", "qn", "kn", "fnorm",
             "wq", "wq_scale", "wk", "wk_scale", "wv", "wv_scale", "wo", "wo_scale",
             "wg", "wg_scale", "wu", "wu_scale", "wd", "wd_scale", "kcache", "vcache")

    def run(inputs: dict) -> dict:
        for name in names:
            t = inputs[name]
            if not t.is_contiguous() or t.device != device:
                raise ValueError(f"input {name} must be a contiguous tensor on {device}")
        logits = torch.empty(vocab, dtype=torch.float32, device=device)
        next_token = torch.empty((), dtype=torch.int64, device=device)
        k_write = torch.empty((layers, kvh, hd), dtype=torch.bfloat16, device=device)
        v_write = torch.empty((layers, kvh, hd), dtype=torch.bfloat16, device=device)
        ptrs = [inputs[n].data_ptr() for n in names]
        ptrs += [logits.data_ptr(), next_token.data_ptr(), k_write.data_ptr(),
                 v_write.data_ptr(), scratch.data_ptr(), barrier.data_ptr()]
        arr = (ctypes.c_uint64 * len(ptrs))(*ptrs)
        stream = torch.cuda.current_stream(device).cuda_stream
        err = lib.mk_launch(arr, grid, stream)
        if err != 0:
            raise RuntimeError(f"megakernel launch failed with cudaError {err}")
        return {"logits": logits, "next_token": next_token,
                "k_write": k_write, "v_write": v_write}

    return run
