"""pi0.5 action_chunk step as one persistent cooperative CUDA kernel (pi05_kernel.cu)."""
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent

GEOMETRY = {"batch": 1, "images": 3, "image_tokens": 256, "text_tokens": 200, "layers": 18,
            "q_heads": 8, "kv_heads": 1, "head_dim": 256, "expert_hidden": 1024,
            "expert_intermediate": 4096, "horizon": 50, "action_dim": 32, "denoise_steps": 10}

_EXT = None


def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    build_dir = HERE / ".torch_extensions" / f"pi05_sm{arch}"
    build_dir.mkdir(parents=True, exist_ok=True)
    _EXT = load(name=f"pi05_mk_sm{arch}", sources=[str(HERE / "pi05_kernel.cu")],
                build_directory=str(build_dir),
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                                   "-lineinfo"],
                extra_cflags=["-O3"], verbose=False)
    return _EXT


def build(case: dict):
    params = case["params"]
    for key, value in GEOMETRY.items():
        if params[key] != value:
            raise ValueError(f"submission specialized to {key}={value}, got {params[key]}")
    ext = _load_ext()
    ext.setup()
    dev = torch.device("cuda", torch.cuda.current_device())
    f32, b16 = torch.float32, torch.bfloat16
    T, W, S, L = 50, 1024, 10, 18
    # Constant RoPE inverse frequencies, computed as the reference does (CPU FP32).
    inv = 1.0 / (10_000.0 ** (torch.arange(0, 256, 2, dtype=torch.int64).float() / 256))
    scratch = [
        inv.to(dev),                                   # inv_freq
    ]
    # Grid barrier counters (one 128 B line each, up to 32 groups + exit counter): zeroed once
    # here; the kernel returns them to 0 on exit.
    bar = torch.zeros(33 * 32, device=dev, dtype=torch.int32)
    work = [
        torch.empty(S * W, device=dev, dtype=f32),           # emb
        torch.empty(S * W, device=dev, dtype=f32),           # cond1
        torch.empty(S * W, device=dev, dtype=f32),           # cond
        torch.empty((2 * L + 1) * S * 3 * W, device=dev, dtype=f32),  # mod
        torch.empty(T * W, device=dev, dtype=f32),           # h
        torch.empty(T * 8 * 256, device=dev, dtype=b16),     # q
        torch.empty(T * 256, device=dev, dtype=b16),         # ks
        torch.empty(T * 256, device=dev, dtype=b16),         # vs
        torch.empty(T * 2048, device=dev, dtype=b16),        # attn_out
        torch.empty(T * 4096, device=dev, dtype=b16),        # gated
        torch.empty(25 * 4 * 16 * 256, device=dev, dtype=f32),  # apart
        torch.empty(25 * 4 * 16 * 2, device=dev, dtype=f32),    # aml
        torch.empty(4 * T * W, device=dev, dtype=f32),       # gpart
        torch.empty(512, device=dev, dtype=torch.int32),     # counters (zeroed in-kernel) + partial sums
        torch.empty(128, device=dev, dtype=f32),             # per-token sums of squares
        bar,                                                 # grid barrier word
        torch.empty((T + 1) * W, device=dev, dtype=b16),     # hb: pre-scaled bf16 norm input
        torch.empty(T * 128 * 2, device=dev, dtype=f32),     # RoPE (cos, sin) table, per call
    ]
    names = ["noise", "action_in_weight", "action_in_bias", "time_in_weight", "time_in_bias",
             "time_out_weight", "time_out_bias", "action_out_weight", "action_out_bias",
             "wq", "wk", "wv", "wo", "wg", "wu", "wd",
             "attn_norm_weight", "attn_norm_bias", "ffn_norm_weight", "ffn_norm_bias",
             "final_norm_weight", "final_norm_bias", "prefix_k", "prefix_v", "prefix_mask"]

    def run(inputs: dict) -> dict:
        tensors = []
        for name in names:
            t = inputs[name]
            if not t.is_contiguous() or t.device != dev:
                raise ValueError(f"{name} must be a contiguous tensor on {dev}")
            tensors.append(t)
        out = torch.empty((T, 32), device=dev, dtype=f32)
        ext.run(tensors + scratch + [out] + work)
        return {"actions": out}

    return run
