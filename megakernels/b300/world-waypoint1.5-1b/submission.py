"""Waypoint-1.5-1B latent-frame step as one persistent CUDA megakernel.

build() compiles wfs_megakernel.cu with nvcc (cached by source hash under
.cache/), allocates every scratch and output buffer once, and precomputes the
case-only constants (Fourier features of the sigma schedule, RoPE tables,
visible cache slots). run() issues exactly one cooperative kernel launch.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SRC = HERE / "wfs_megakernel.cu"

SIGMAS = (1.0, 0.8984375, 0.75, 0.30078125, 0.0)
ROPE_THETA = 10000.0
ROPE_NYQUIST_FRAC = 0.8
NOISE_FOURIER_DIM = 512
NOISE_FOURIER_BASE = 10000.0
GLOBAL_ATTN_OFFSET = -1
ATTN_UNITS = 16 * 8 * 4  # kv heads x q tiles x APARTS (wfs_megakernel.cu AUNITS)

INPUT_ORDER = (
    "noise", "mouse", "button", "scroll", "k_cache", "v_cache", "patch_w",
    "noise_fc1", "noise_fc2", "ctrl_fc1", "ctrl_fc2",
    "attn_cond_bias", "attn_cond_w", "mlp_cond_bias", "mlp_cond_w",
    "wq", "wk", "wv", "wo", "v_lamb", "fuse_x", "fuse_c", "fuse_out", "fc1", "fc2",
    "out_norm_w", "unpatch_w", "unpatch_b",
)


def _compile() -> Path:
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}a"  # "a" target: tcgen05 / TMEM need the arch-specific ISA
    src = SRC.read_bytes() + (HERE / "tc_gemm.cuh").read_bytes() + (HERE / "attn_tc.cuh").read_bytes()
    prof = os.environ.get("WFS_PROF") == "1"  # phase timeline instrumentation (local profiling only)
    extra = os.environ.get("WFS_DEFS", "").split()  # profiling variants only (e.g. -DTC_SQ_BN=64)
    key = hashlib.sha256(src + arch.encode() + (b"prof" if prof else b"") + " ".join(extra).encode()).hexdigest()[:16]
    out_dir = HERE / ".cache" / "wfs_build"
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = out_dir / f"wfs_{key}.so"
    if not lib.exists():
        nvcc = os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc")
        if not Path(nvcc).exists():
            nvcc = "nvcc"
        tmp = out_dir / f"wfs_{key}.{os.getpid()}.tmp.so"
        cmd = [nvcc, "-O3", "-std=c++17", "-gencode", f"arch=compute_{arch},code=sm_{arch}", "-shared", "-Xcompiler", "-fPIC",
               "--expt-relaxed-constexpr", "-Xptxas", "-v"] + (["-DWFS_PROF"] if prof else []) + extra + [ "-o", str(tmp), str(SRC)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{res.stdout}\n{res.stderr}")
        (out_dir / f"wfs_{key}.ptxas.txt").write_text(res.stderr)
        os.replace(tmp, lib)
    return lib


def _is_global(p, layer):
    period = p["global_period"]
    return (layer - (GLOBAL_ATTN_OFFSET % period)) % period == 0


def _visible_slots(p, layer, frame):
    if _is_global(p, layer):
        slots, dil = p["global_window"] // p["global_dilation"], p["global_dilation"]
    else:
        slots, dil = p["local_window"], 1
    hidden = None if frame % dil else (frame // dil) % slots
    held = [None] * slots
    first = max(0, (frame - 1) // dil - slots + 1) * dil
    for g in range(first, frame, dil):
        held[(g // dil) % slots] = g
    return [s for s, g in enumerate(held) if g is not None and s != hidden]


def build(case: dict):
    p = case["params"]
    expect = dict(batch=1, layers=24, hidden=2048, q_heads=32, kv_heads=16, head_dim=64,
                  mlp_ratio=4, latent_channels=32, latent_height=32, latent_width=64, patch=2,
                  tokens_per_frame=512, buttons=256, control_period=3, denoise_steps=4)
    for k, v in expect.items():
        assert p[k] == v, f"kernel specialised to {k}={v}, case has {p[k]}"
    dev = torch.device("cuda", torch.cuda.current_device())
    L, D, T = p["layers"], p["hidden"], p["tokens_per_frame"]
    frame = p["frame_index"]
    slots = max(p["local_window"], p["global_window"] // p["global_dilation"])
    assert slots == 16

    lib = ctypes.CDLL(str(_compile()))
    lib.wfs_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_int]
    lib.wfs_launch.restype = ctypes.c_int
    nptr = lib.wfs_nptr()
    grid, smem = ctypes.c_int(0), ctypes.c_int(0)
    torch.cuda.init()
    torch.zeros(1, device=dev)  # make sure the primary context exists
    rc = lib.wfs_init(ctypes.byref(grid), ctypes.byref(smem))
    if rc != 0:
        raise RuntimeError(f"wfs_init failed: {rc}" + (" (computed grid != compile-time NBLK)" if rc == -5 else ""))
    grid = grid.value

    # ---- case-only constants ----
    half = NOISE_FOURIER_DIM // 2
    freq = torch.logspace(0, -1, steps=half, base=NOISE_FOURIER_BASE, dtype=torch.float32, device=dev)
    four = []
    for sigma in SIGMAS:
        s = torch.full((1,), sigma, dtype=torch.bfloat16, device=dev).float() * 1000
        ph = s[:, None] * freq[None, :]
        four.append((torch.cat((ph.sin(), ph.cos()), -1) * 2 ** 0.5)[0])
    fourier = torch.stack(four).contiguous()

    d = p["head_dim"]
    gh, gw = p["latent_height"] // p["patch"], p["latent_width"] // p["patch"]
    d_xy, d_t = d // 8, d // 4
    max_freq = min(gh, gw) * ROPE_NYQUIST_FRAC
    xy = (torch.linspace(1.0, max_freq / 2, (d_xy + 1) // 2, dtype=torch.float32, device=dev)
          * torch.pi).repeat_interleave(2)[:d_xy]
    inv_t = 1.0 / (ROPE_THETA ** (torch.arange(0, d_t, 2, dtype=torch.float32, device=dev) / d_t))
    inv_t = inv_t.repeat_interleave(2)
    token = torch.arange(T, device=dev)
    xs = (2.0 * (token % gw).float() + 1.0) / gw - 1.0
    ys = (2.0 * (token // gw).float() + 1.0) / gh - 1.0
    ts = torch.full_like(xs, float(frame * 1))
    phase = torch.cat((xs[:, None] * xy, ys[:, None] * xy, ts[:, None] * inv_t), -1)
    rope_cos, rope_sin = phase.cos().contiguous(), phase.sin().contiguous()

    vis = torch.zeros((L, slots), dtype=torch.int32)
    nvis = torch.zeros(L, dtype=torch.int32)
    for layer in range(L):
        v = _visible_slots(p, layer, frame)
        vis[layer, :len(v)] = torch.tensor(v, dtype=torch.int32)
        nvis[layer] = len(v)
    vis, nvis = vis.to(dev), nvis.to(dev)
    fuse = [-1] * L
    for i, layer in enumerate(l for l in range(L) if l % p["control_period"] == 0):
        fuse[layer] = i
    assert sum(f >= 0 for f in fuse) == 8
    fuse_idx = torch.tensor(fuse, dtype=torch.int32, device=dev)
    dsig = (ctypes.c_float * 4)(*[SIGMAS[i + 1] - SIGMAS[i] for i in range(4)])

    bf = torch.bfloat16
    kvd = p["kv_heads"] * d

    def z(*shape, dtype=bf):
        return torch.zeros(shape, dtype=dtype, device=dev)

    outputs = {"latent": z(p["latent_channels"], p["latent_height"], p["latent_width"]),
               "k_write": z(L, T, p["kv_heads"], d), "v_write": z(L, T, p["kv_heads"], d)}
    scratch = [z(T, 128), z(T, D), z(T, D), z(T, D + 2 * kvd), z(T, D), z(T, kvd), z(T, kvd), z(T, kvd),
               z(T, D), z(T, D), z(T, 4 * D), z(128, D), z(5, 8192, dtype=torch.float32), z(8192),
               z(5, D), z(D), z(L, 5, D), z(L, 5, D), z(5, D), z(D), z(L, 5, 6, D), z(5, 2 * D), z(8, D),
               z(ATTN_UNITS, 128, 64, dtype=torch.float32), z(ATTN_UNITS, 128, 2, dtype=torch.float32), z(128, dtype=torch.int32),
               z(4, T, D, dtype=torch.float32), z(256, dtype=torch.int32), z(4, dtype=torch.int64)]
    const_ptrs = [t.data_ptr() for t in (outputs["latent"], outputs["k_write"], outputs["v_write"],
                                         fourier, rope_cos, rope_sin, vis, nvis, fuse_idx)]
    scratch_ptrs = [t.data_ptr() for t in scratch]
    assert len(INPUT_ORDER) + len(const_ptrs) + len(scratch_ptrs) == nptr, nptr
    keep = (outputs, scratch, fourier, rope_cos, rope_sin, vis, nvis, fuse_idx, lib, dsig)
    ptrs = (ctypes.c_ulonglong * nptr)()
    for i, v in enumerate(const_ptrs + scratch_ptrs):
        ptrs[len(INPUT_ORDER) + i] = v
    torch.cuda.synchronize()

    def run(inputs: dict) -> dict:
        for i, name in enumerate(INPUT_ORDER):
            t = inputs[name]
            assert t.is_cuda and t.is_contiguous(), name
            ptrs[i] = t.data_ptr()
        stream = torch.cuda.current_stream().cuda_stream
        rc = keep[8].wfs_launch(ptrs, dsig, stream, grid)
        if rc != 0:
            raise RuntimeError(f"megakernel launch failed: {rc}")
        return dict(outputs)

    run.grid = grid
    run.smem = smem.value
    return run
