"""Qwen3-30B-A3B decode step as one persistent CUDA megakernel (see megakernel.cu).

build(case) compiles megakernel.cu with nvcc for this GPU (cached by source hash),
allocates the cross-block scratch once, and returns run(inputs), which allocates the
outputs with torch.empty (no kernel) and makes exactly one cooperative kernel launch.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "megakernel.cu"

GEOMETRY = dict(batch=1, context=128, layers=48, hidden=2048, q_heads=32, kv_heads=4,
                head_dim=128, experts=128, topk=8, intermediate=768, vocab=151936)

_IN_ORDER = ("token", "ln1", "ln2", "fnorm", "wq", "wk", "wv", "wo", "qn", "kn", "wrt",
             "wg", "wu", "wd", "embed", "lm_head", "kcache", "vcache")
_N_PTRS = len(_IN_ORDER) + 4 + 7 + 2


def _nvcc() -> str:
    for cand in (shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("nvcc not found")


def _compile() -> ctypes.CDLL:
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    src = _SRC.read_bytes()
    key = hashlib.sha256(src + arch.encode()).hexdigest()[:16]
    cache = Path(os.environ.get("MEGAKERNEL_CACHE",
                                Path(tempfile.gettempdir()) / "moe_megakernel"))
    cache.mkdir(parents=True, exist_ok=True)
    so = cache / f"mk_{key}.so"
    if not so.exists():
        tmp = cache / f"mk_{key}.{os.getpid()}.so"
        cmd = [_nvcc(), "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
               f"-gencode=arch=compute_{arch},code=sm_{arch}", "-Xptxas", "-v",
               "-o", str(tmp), str(_SRC)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{proc.stdout}\n{proc.stderr}")
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    lib.mk_init.argtypes = [ctypes.c_int]
    lib.mk_init.restype = ctypes.c_int
    lib.mk_launch.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_int, ctypes.c_void_p]
    lib.mk_launch.restype = ctypes.c_int
    return lib


def build(case: dict):
    params = case["params"]
    for k, v in GEOMETRY.items():
        if params[k] != v:
            raise ValueError(f"megakernel is specialized to {k}={v}, got {params[k]}")
    dev = torch.device("cuda", torch.cuda.current_device())
    lib = _compile()
    grid = lib.mk_init(1)
    if grid <= 0:
        raise RuntimeError(f"mk_init failed: {grid}")

    L, H, QH, KVH, D = 48, 2048, 32, 4, 128
    E, TOPK, I, V = 128, 8, 768, 151936
    bf = torch.bfloat16
    scratch = dict(
        x=torch.zeros(H, dtype=bf, device=dev),
        qkv=torch.zeros(QH * D + 2 * KVH * D, dtype=bf, device=dev),
        attn=torch.zeros(QH * D, dtype=bf, device=dev),
        router=torch.zeros(E, dtype=torch.float32, device=dev),
        hbuf=torch.zeros(TOPK * I, dtype=bf, device=dev),
        amax_v=torch.zeros(1024, dtype=torch.float32, device=dev),
        amax_i=torch.zeros(1024, dtype=torch.int32, device=dev),
        bar=torch.zeros(64, dtype=torch.int32, device=dev),  # [0]=count, [32]=gen
    )
    torch.cuda.synchronize(dev)
    bar_ptr = scratch["bar"].data_ptr()
    scratch_ptrs = [scratch[n].data_ptr() for n in
                    ("x", "qkv", "attn", "router", "hbuf", "amax_v", "amax_i")]
    scratch_ptrs += [bar_ptr, bar_ptr + 128]
    ptr_arr = (ctypes.c_ulonglong * _N_PTRS)()

    def run(inputs: dict) -> dict:
        ins = [inputs[n] for n in _IN_ORDER]
        for name, t in zip(_IN_ORDER, ins):
            if t.device != dev or not t.is_contiguous():
                raise ValueError(f"input {name} must be contiguous on {dev}")
        logits = torch.empty(V, dtype=torch.float32, device=dev)
        next_token = torch.empty((), dtype=torch.int64, device=dev)
        k_write = torch.empty(L, KVH, D, dtype=bf, device=dev)
        v_write = torch.empty(L, KVH, D, dtype=bf, device=dev)
        ptrs = [t.data_ptr() for t in ins]
        ptrs += [logits.data_ptr(), next_token.data_ptr(), k_write.data_ptr(), v_write.data_ptr()]
        ptrs += scratch_ptrs
        ptr_arr[:] = ptrs
        stream = torch.cuda.current_stream(dev).cuda_stream
        rc = lib.mk_launch(ptr_arr, _N_PTRS, ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"megakernel launch failed: cuda error {rc}")
        return {"logits": logits, "next_token": next_token,
                "k_write": k_write, "v_write": v_write}

    run._keepalive = scratch  # scratch lives as long as run
    return run
