"""Waypoint-1.5-1B latent_frame step as one persistent HIP kernel launch.

build(case) compiles waypoint_kernel.hip with hipcc (gfx950) into a shared
library, allocates scratch buffers and geometry-only constant tables (RoPE
cos/sin and the Fourier features of the fixed sigma schedule), and returns
run(inputs), which allocates the outputs with torch.empty (no kernel) and
launches the kernel once on the current stream.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import struct
import subprocess
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SRC = HERE / "waypoint_kernel.hip"

SIGMAS = (1.0, 0.8984375, 0.75, 0.30078125, 0.0)

INPUT_NAMES = [
    "noise", "mouse", "button", "scroll", "k_cache", "v_cache", "patch_w", "noise_fc1",
    "noise_fc2", "ctrl_fc1", "ctrl_fc2", "attn_cond_bias", "attn_cond_w", "mlp_cond_bias",
    "mlp_cond_w", "wq", "wk", "wv", "wo", "v_lamb", "fuse_x", "fuse_c", "fuse_out", "fc1",
    "fc2", "out_norm_w", "unpatch_w", "unpatch_b",
]
OUTPUT_NAMES = ["latent", "k_write", "v_write"]
CONST_NAMES = ["emb", "rope_cos", "rope_sin"]
SCRATCH = [  # name, numel, dtype
    ("x", 512 * 2048, torch.bfloat16), ("h", 512 * 2048, torch.bfloat16),
    ("qkv", 512 * 4096, torch.bfloat16), ("q", 512 * 2048, torch.bfloat16),
    ("attn", 512 * 2048, torch.bfloat16), ("mid", 512 * 8192, torch.bfloat16),
    ("ap", 512 * 128, torch.bfloat16), ("unT", 128 * 2048, torch.bfloat16),
    ("nh", 5 * 8192, torch.float32), ("cond", 5 * 2048, torch.bfloat16),
    ("ctrlh", 8192, torch.bfloat16), ("ctrl", 2048, torch.bfloat16),
    ("ctrln", 2048, torch.bfloat16), ("ah", 24 * 5 * 2048, torch.bfloat16),
    ("mh", 24 * 5 * 2048, torch.bfloat16), ("sc", 5 * 2048, torch.bfloat16),
    ("amod", 24 * 3 * 5 * 2048, torch.bfloat16), ("mmod", 24 * 3 * 5 * 2048, torch.bfloat16),
    ("outmod", 5 * 4096, torch.bfloat16), ("cvec", 8 * 2048, torch.bfloat16),
    ("ws", 4 * 512 * 2048, torch.float32), ("skcnt", 256, torch.int32),  # split-K
    ("rssp", 512 * 32, torch.float32), ("rbcnt", 2 * 8 * 16, torch.int32),  # fused rms (plan 8)
]
PHASE_NAMES = ["cond_fc1", "cond_fc2", "cond_act", "cond_mod", "patchify", "rms_mod_attn",
               "qkv_gemm", "qk_norm_rope_v", "attention", "wo_gemm_residual", "fuse_rms",
               "fuse_x_gemm", "fuse_out_gemm", "rms_mod_mlp", "mlp_fc1", "mlp_fc2",
               "out_rms_mod", "unpatch_update"]


def _compile(timeline: bool) -> Path:
    source = SRC.read_bytes()
    flags = ["-O3", "--offload-arch=gfx950", "-shared", "-fPIC", "-std=c++17"]
    if timeline:
        flags.append("-DVIBESYS_TIMELINE")
    key = hashlib.sha256(source + " ".join(flags).encode()).hexdigest()[:16]
    out_dir = HERE / ".cache"
    out_dir.mkdir(exist_ok=True)
    lib = out_dir / f"waypoint_{key}.so"
    if not lib.exists():
        tmp = out_dir / f"waypoint_{key}.{os.getpid()}.so"
        hipcc = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc")
        subprocess.run([hipcc, *flags, str(SRC), "-o", str(tmp)], check=True)
        os.replace(tmp, lib)
    return lib


def _visible_slots(case: dict, layer: int, frame: int) -> list[int]:
    p = case["params"]
    period = p["global_period"]
    is_global = (layer - (-1 % period)) % period == 0
    if is_global:
        slots, dilation = p["global_window"] // p["global_dilation"], p["global_dilation"]
    else:
        slots, dilation = p["local_window"], 1
    held = [None] * slots
    first = max(0, (frame - 1) // dilation - slots + 1) * dilation
    for g in range(first, frame, dilation):
        held[(g // dilation) % slots] = g
    hidden = None if frame % dilation else (frame // dilation) % slots
    return [s for s, g in enumerate(held) if g is not None and s != hidden]


def _tables(case: dict, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Geometry-only constants, computed with the reference's own formulas."""
    p = case["params"]
    grid_h, grid_w = p["latent_height"] // p["patch"], p["latent_width"] // p["patch"]
    d = p["head_dim"]
    d_xy, d_t = d // 8, d // 4
    max_freq = min(grid_h, grid_w) * 0.8
    xy = (torch.linspace(1.0, max_freq / 2, (d_xy + 1) // 2, dtype=torch.float32, device=device)
          * torch.pi).repeat_interleave(2)[:d_xy]
    inv_t = 1.0 / (10000.0 ** (torch.arange(0, d_t, 2, dtype=torch.float32, device=device) / d_t))
    inv_t = inv_t.repeat_interleave(2)
    token = torch.arange(p["tokens_per_frame"], device=device)
    xs = (2.0 * (token % grid_w).float() + 1.0) / grid_w - 1.0
    ys = (2.0 * (token // grid_w).float() + 1.0) / grid_h - 1.0
    ts = torch.full_like(xs, float(p["frame_index"]))
    phase = torch.cat((xs[:, None] * xy, ys[:, None] * xy, ts[:, None] * inv_t), -1)
    cos, sin = phase.cos().contiguous(), phase.sin().contiguous()
    freq = torch.logspace(0, -1, steps=256, base=10000.0, dtype=torch.float32, device=device)
    embs = []
    for sigma in SIGMAS:
        s = torch.full((1,), sigma, dtype=torch.bfloat16, device=device).float() * 1000
        ph = s[:, None] * freq[None, :]
        embs.append((torch.cat((ph.sin(), ph.cos()), -1) * 2 ** 0.5)[0])
    return torch.stack(embs).contiguous(), cos, sin


def _phase_list() -> list[dict]:
    """Mirror of the kernel's phase order (one entry per timeline instance)."""
    out = [{"phase": PHASE_NAMES[i], "layer": -1, "pass": -1} for i in range(4)]
    for ps in range(5):
        kv_only = ps == 4
        out.append({"phase": "patchify", "layer": -1, "pass": ps})
        for layer in range(24):
            ids = ([5] if layer == 0 else []) + [6]
            if not (kv_only and layer == 23):
                ids += [8, 9] + ([11, 12] if layer % 3 == 0 else []) + [14, 15]
            out += [{"phase": PHASE_NAMES[i], "layer": layer, "pass": ps} for i in ids]
            if kv_only and layer == 23:
                break
        if not kv_only:
            out += [{"phase": PHASE_NAMES[i], "layer": -1, "pass": ps} for i in (17,)]  # out_rms_mod: in fc2 (plan 23)
    return out


def build(case: dict):
    p = case["params"]
    assert (p["hidden"], p["q_heads"], p["kv_heads"], p["head_dim"], p["layers"],
            p["tokens_per_frame"], p["mlp_ratio"], p["latent_channels"]) == \
        (2048, 32, 16, 64, 24, 512, 4, 32), "kernel is specialized to this geometry"
    device = torch.device("cuda:0")
    timeline = os.environ.get("VIBESYS_TIMELINE") == "1"
    lib = ctypes.CDLL(str(_compile(timeline)))
    lib.waypoint_launch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.waypoint_launch.restype = ctypes.c_int
    psize = lib.waypoint_params_size()

    frame = p["frame_index"]
    vis = [_visible_slots(case, layer, frame) for layer in range(p["layers"])]
    assert all(len(v) == 15 for v in vis), "kernel assumes 15 visible slots per layer"
    dsig = [SIGMAS[i + 1] - SIGMAS[i] for i in range(4)]

    emb, cos, sin = _tables(case, device)
    consts = {"emb": emb, "rope_cos": cos, "rope_sin": sin}
    scratch = {name: torch.empty(n, dtype=dt, device=device) for name, n, dt in SCRATCH}
    scratch["skcnt"].zero_()  # split-K counters reset themselves after each use
    bar = torch.zeros(1024, dtype=torch.int32, device=device)
    lib.waypoint_occupancy.restype = ctypes.c_int
    num_cus = torch.cuda.get_device_properties(device).multi_processor_count
    occ = lib.waypoint_occupancy()
    # Every WG must be co-resident (software grid barrier): grid = CUs x the
    # real occupancy, capped at 2 WGs/CU, falling back to 1 WG/CU.
    nblocks = num_cus * (2 if occ >= 2 else 1)
    phases = _phase_list()
    tl = (torch.zeros((len(phases), nblocks, 2), dtype=torch.int64, device=device)
          if timeline else None)
    torch.cuda.synchronize()

    tail = struct.pack(f"<{24 * 15}i4f", *[s for v in vis for s in v], *dsig)
    shape = (p["latent_channels"], p["latent_height"], p["latent_width"])
    kv_shape = (p["layers"], p["tokens_per_frame"], p["kv_heads"], p["head_dim"])

    def run(inputs: dict) -> dict:
        latent = torch.empty(shape, dtype=torch.bfloat16, device=device)
        k_write = torch.empty(kv_shape, dtype=torch.bfloat16, device=device)
        v_write = torch.empty(kv_shape, dtype=torch.bfloat16, device=device)
        outs = {"latent": latent, "k_write": k_write, "v_write": v_write}
        ptrs = [inputs[n].data_ptr() for n in INPUT_NAMES]
        ptrs += [outs[n].data_ptr() for n in OUTPUT_NAMES]
        ptrs += [consts[n].data_ptr() for n in CONST_NAMES]
        ptrs += [scratch[n].data_ptr() for n, _, _ in SCRATCH]
        ptrs += [bar.data_ptr(), tl.data_ptr() if tl is not None else 0]
        blob = struct.pack(f"<{len(ptrs)}Q", *ptrs) + tail
        blob = blob.ljust(psize, b"\0")
        assert len(blob) == psize, (len(blob), psize)
        stream = torch.cuda.current_stream(device).cuda_stream
        err = lib.waypoint_launch(blob, nblocks, ctypes.c_void_p(stream))
        if err:
            raise RuntimeError(f"waypoint_step launch failed: hip error {err}")
        return outs

    run.timeline_buffer = tl
    run.timeline_phases = phases
    run.nblocks = nblocks
    return run
