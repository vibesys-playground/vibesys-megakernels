"""Qwen3-0.6B decode step (batch 1, context 128) as one persistent CUDA megakernel.

build() compiles megakernel/qwen3_step.cu for the device's own compute capability,
allocates all output and scratch buffers once (torch.empty: no kernel launch), and
returns run(), which issues exactly one cooperative kernel launch per step.
"""
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "megakernel" / "qwen3_step.cu"
_ext = None


def _load_ext():
    global _ext
    if _ext is not None:
        return _ext
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    # Pass the gencode explicitly; keep torch from adding its own arch flags.
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    build_dir = _HERE / ".torch_extensions" / f"sm{arch}"
    build_dir.mkdir(parents=True, exist_ok=True)
    _ext = load(
        name=f"qwen3_step_sm{arch}",
        sources=[str(_SRC)],
        extra_cuda_cflags=["-O3", "-lineinfo",
                           f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        extra_cflags=["-O3"],
        build_directory=str(build_dir),
        verbose=False,
    )
    return _ext


def _rope_tables(theta: float, head_dim: int, pos: int, device):
    # Same math as references/qwen3.rope_tables, row `pos`, cast to bf16 as the
    # reference does before use.
    inv = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    f = pos * inv
    emb = torch.cat([f, f])
    cos = emb.cos().float().to(torch.bfloat16)
    sin = emb.sin().float().to(torch.bfloat16)
    return cos.to(device), sin.to(device)


def build(case: dict):
    p = case["params"]
    assert (p["batch"], p["context"], p["layers"], p["hidden"], p["q_heads"], p["kv_heads"],
            p["head_dim"], p["intermediate"], p["vocab"]) == (
                1, 128, 28, 1024, 16, 8, 128, 3072, 151936), "kernel specialised to Qwen3-0.6B b1 s128"
    ext = _load_ext()
    dev = torch.device("cuda", torch.cuda.current_device())
    grid = int(ext.init(1))
    L, KVH, D, H = p["layers"], p["kv_heads"], p["head_dim"], p["hidden"]
    QD = p["q_heads"] * D
    bf = torch.bfloat16
    cos, sin = _rope_tables(1e6, D, p["context"], dev)
    out = {
        "logits": torch.empty(p["vocab"], dtype=torch.float32, device=dev),
        "next_token": torch.empty((), dtype=torch.int64, device=dev),
        "k_write": torch.empty(L, KVH, D, dtype=bf, device=dev),
        "v_write": torch.empty(L, KVH, D, dtype=bf, device=dev),
    }
    scratch = [
        torch.empty(H, dtype=bf, device=dev),                 # x
        torch.empty(QD + 2 * KVH * D, dtype=bf, device=dev),  # qkv
        torch.empty(QD, dtype=bf, device=dev),                # attn_o
        torch.empty(p["intermediate"], dtype=bf, device=dev),  # act
        torch.empty(grid, dtype=torch.float32, device=dev),   # blk_val
        torch.empty(grid, dtype=torch.int32, device=dev),     # blk_idx
        # barrier/arrival counters: zeroed once here (setup, not run()); the kernel
        # leaves them at zero when it exits
        torch.zeros(8192, dtype=torch.int32, device=dev),       # sync
        # attention partials [q_heads][9 splits][head_dim] fp32, and per-head arrival
        # counters: zeroed once here; the kernel resets each counter after its use.
        torch.empty(p["q_heads"] * 9 * D, dtype=torch.float32, device=dev),  # att_part
        torch.zeros(p["q_heads"], dtype=torch.int32, device=dev),            # att_cnt
    ]
    torch.cuda.synchronize()
    names = ("token", "ln1", "wq", "wk", "wv", "qn", "kn", "wo", "ln2", "wg", "wu", "wd",
             "fnorm", "embed", "kcache", "vcache")
    tail = [cos, sin, out["logits"], out["next_token"], out["k_write"], out["v_write"], *scratch]
    launch = ext.launch

    def run(inputs: dict):
        launch([inputs[n] for n in names] + tail)
        return out

    return run
