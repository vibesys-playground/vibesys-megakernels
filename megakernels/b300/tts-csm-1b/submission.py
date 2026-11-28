"""One sesame/csm-1b audio_frame step as a single persistent CUDA kernel.

build(case) compiles csm_kernel.cu for the case geometry, allocates outputs
and scratch once, and returns run(inputs), which launches exactly one
cooperative kernel per step (backbone decode, lm_head, 31 depth codebooks).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent

ROPE_THETA = 500_000.0
BACKBONE_ROPE = {"factor": 32.0, "low_freq_factor": 0.125, "high_freq_factor": 0.5,
                 "original_max_position_embeddings": 1024}
DEPTH_ROPE = {"factor": 32.0, "low_freq_factor": 0.001953125,
              "high_freq_factor": 0.0078125, "original_max_position_embeddings": 16}

# Copies of the down-projection split-K accumulator (csm_kernel.cu RED_REP).
RED_REP = int(os.environ.get("CSM_RED_REP", "2"))

LAYER = ("ln1", "wq", "wk", "wv", "wo", "ln2", "wg", "wu", "wd")
# Order of the pointer fields of struct Params in csm_kernel.cu.
INPUT_ORDER = (["prev_codes", "embed_audio", "fnorm", "lm_head", "depth_proj", "depth_fnorm",
                "codebooks_head"] + list(LAYER) + ["kcache", "vcache"]
               + ["depth_" + n for n in LAYER])


def _inv_freq(width: int, scaling: dict) -> torch.Tensor:
    # Llama-3 RoPE frequencies in FP32 on the host (HF _compute_llama3_parameters).
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, width, 2, dtype=torch.int64).float() / width))
    factor, low, high = (scaling["factor"], scaling["low_freq_factor"],
                         scaling["high_freq_factor"])
    old = scaling["original_max_position_embeddings"]
    wavelength = 2 * math.pi / inv
    scaled = torch.where(wavelength > old / low, inv / factor, inv)
    smooth = (old / wavelength - low) / (high - low)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    medium = ~(wavelength < old / high) * ~(wavelength > old / low)
    return torch.where(medium, smoothed, scaled)


def _cos_sin(width: int, positions, scaling: dict, device):
    inv = _inv_freq(width, scaling).to(device)
    cs, sn = [], []
    for pos in positions:
        phase = inv * float(pos)
        phase = torch.cat((phase, phase))
        cs.append(phase.cos().to(torch.bfloat16))
        sn.append(phase.sin().to(torch.bfloat16))
    return torch.stack(cs).contiguous(), torch.stack(sn).contiguous()


def _compile(p: dict):
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    defines = {
        "B_H": p["hidden"], "B_L": p["layers"], "B_NQ": p["q_heads"], "B_NKV": p["kv_heads"],
        "B_D": p["head_dim"], "B_I": p["intermediate"], "CSM_CTX": p["context"],
        "CSM_VOCAB": p["audio_vocab"], "CSM_BOOKS": p["codebooks"],
        "D_H": p["depth_hidden"], "D_L": p["depth_layers"], "D_NQ": p["depth_q_heads"],
        "D_NKV": p["depth_kv_heads"], "D_D": p["depth_head_dim"],
        "D_I": p["depth_intermediate"],
    }
    flags = [f"-D{k}={v}" for k, v in defines.items()]
    # Softmax scale as the reference applies it: a Python float cast to FP32.
    flags += [f"-DB_SCALE={float(p['head_dim']) ** -0.5!r}f",
              f"-DD_SCALE={float(p['depth_head_dim']) ** -0.5!r}f"]
    if os.environ.get("CSM_TIMELINE"):
        flags.append("-DMK_TIMELINE")
    flags.append(f"-DRED_REP={RED_REP}")
    flags += os.environ.get("CSM_EXTRA_FLAGS", "").split()
    build_dir = HERE / ".torch_extensions" / f"csm_sm{major}{minor}"
    build_dir.mkdir(parents=True, exist_ok=True)
    source = (HERE / "csm_kernel.cu").read_text()
    return load_inline(
        name=f"csm_step_sm{major}{minor}",
        cpp_sources="int64_t csm_init();\nvoid csm_launch(std::vector<int64_t> ptrs);\n",
        cuda_sources=source,
        functions=["csm_init", "csm_launch"],
        extra_cuda_cflags=["-O3", "-lineinfo"] + flags,
        build_directory=str(build_dir),
        verbose=False,
    )


def build(case: dict):
    p = case["params"]
    if p["batch"] != 1:
        raise NotImplementedError("batch one only")
    device = torch.device("cuda", torch.cuda.current_device())
    mod = _compile(p)
    mod.csm_init()

    books, vocab = p["codebooks"], p["audio_vocab"]
    bf = torch.bfloat16

    def empty(*shape, dtype=bf):
        return torch.empty(shape, dtype=dtype, device=device)

    b_cos, b_sin = _cos_sin(p["head_dim"], [p["context"]], BACKBONE_ROPE, device)
    d_cos, d_sin = _cos_sin(p["depth_head_dim"], range(books), DEPTH_ROPE, device)

    codes = empty(books, dtype=torch.int64)
    logits = empty(books, vocab, dtype=torch.float32)
    k_write = empty(p["layers"], p["kv_heads"], p["head_dim"])
    v_write = empty(p["layers"], p["kv_heads"], p["head_dim"])

    qkv_rows = max((p["q_heads"] + 2 * p["kv_heads"]) * p["head_dim"],
                   (p["depth_q_heads"] + 2 * p["depth_kv_heads"]) * p["depth_head_dim"])
    attn_rows = max(p["q_heads"] * p["head_dim"], p["depth_q_heads"] * p["depth_head_dim"])
    inter = max(p["intermediate"], p["depth_intermediate"])
    dcache = (p["depth_layers"], books, p["depth_kv_heads"], p["depth_head_dim"])
    scratch = [
        empty(p["hidden"]), empty(qkv_rows), empty(attn_rows), empty(inter), empty(p["hidden"]),
        empty(p["depth_hidden"]), empty(*dcache), empty(*dcache),
        empty((books * p["depth_layers"] * p["depth_hidden"] + p["layers"] * p["hidden"])
              * (1 + RED_REP), dtype=torch.float32),
    ]
    barrier = torch.zeros(64, dtype=torch.int32, device=device)
    timeline = None
    if os.environ.get("CSM_TIMELINE"):
        timeline = torch.zeros(torch.cuda.get_device_properties(device).multi_processor_count,
                               2048, dtype=torch.int64, device=device)
    fixed = ([t.data_ptr() for t in (b_cos, b_sin, d_cos, d_sin, codes, logits, k_write, v_write)]
             + [t.data_ptr() for t in scratch] + [barrier.data_ptr(),
                                                   timeline.data_ptr() if timeline is not None else 0])
    keep = (b_cos, b_sin, d_cos, d_sin, scratch, barrier, timeline)
    outputs = {"codes": codes, "logits": logits, "k_write": k_write, "v_write": v_write}
    launch = mod.csm_launch
    torch.cuda.synchronize(device)

    def run(inputs: dict) -> dict:
        _ = keep
        launch([inputs[name].data_ptr() for name in INPUT_ORDER] + fixed)
        return outputs

    run.timeline = timeline
    return run
