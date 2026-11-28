"""google/gemma-3-4b-it W8A16 decode step (batch 1, context 128) as one CUDA megakernel.

The whole step runs in one plain launch of `gemma_step_kernel` (gemma_step.cu) on torch's
current stream: one persistent block per SM, phases split by a hand-rolled grid barrier.
Output and scratch buffers are allocated once in build(); every value in them is
recomputed by the kernel on every call.

Set MK_TIMELINE=1 to build a variant that records per-block, per-phase globaltimer
stamps into `run.timeline` ([events, 2, grid] uint64); off by default.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "gemma_step.cu"
_EXPECTED = {
    "layers": 34, "hidden": 2560, "q_heads": 8, "kv_heads": 4, "head_dim": 256,
    "intermediate": 10240, "vocab": 262144, "bits": 8, "context": 128, "batch": 1,
}


def _load_extension(timeline: bool):
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    digest = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    name = f"gemma_step_{major}{minor}_{digest}" + ("_tl" if timeline else "")
    flags = ["-O3", "-std=c++17",
             "-lineinfo"]
    if timeline:
        flags.append("-DMK_TIMELINE")
    return load(name=name, sources=[str(_SRC)], extra_cuda_cflags=flags,
                extra_cflags=["-O3"], verbose=False)


def build(case: dict):
    params = case["params"]
    for key, value in _EXPECTED.items():
        if params.get(key) != value:
            raise ValueError(f"specialized to {key}={value}, got {params.get(key)}")
    if params.get("local_window", 1024) < params["context"] + 1:
        raise ValueError("kernel assumes the sliding window covers the whole context")
    timeline = os.environ.get("MK_TIMELINE", "0") == "1"
    ext = _load_extension(timeline)
    dev = torch.device("cuda", torch.cuda.current_device())
    layers, kvh, d, vocab = (params["layers"], params["kv_heads"], params["head_dim"],
                             params["vocab"])
    grid = ext.grid_size()
    logits = torch.empty(vocab, device=dev, dtype=torch.float32)
    next_token = torch.empty((), device=dev, dtype=torch.int64)
    k_write = torch.empty((layers, kvh, d), device=dev, dtype=torch.bfloat16)
    v_write = torch.empty((layers, kvh, d), device=dev, dtype=torch.bfloat16)
    # Zeroed once here: its first 8 bytes are the monotonic grid-barrier counter.
    scratch = torch.zeros(1 << 20, device=dev, dtype=torch.uint8)
    events = ext.timeline_events()
    tl = (torch.zeros((events, 2, grid), device=dev, dtype=torch.int64) if timeline
          else torch.empty(0, device=dev, dtype=torch.int64))
    # Reference: torch.tensor(math.sqrt(h), dtype=bfloat16), a host-side constant.
    embed_scale = float(torch.tensor(math.sqrt(params["hidden"]), dtype=torch.bfloat16))
    outputs = {"logits": logits, "next_token": next_token, "k_write": k_write,
               "v_write": v_write}
    tail = [logits, next_token, k_write, v_write, scratch, tl]
    launch = ext.launch

    def run(inputs: dict) -> dict:
        i = inputs
        launch([i["token"], i["embed"], i["ln1"], i["ln2"], i["ln3"], i["ln4"], i["qn"],
                i["kn"], i["fnorm"], i["wq"], i["wk"], i["wv"], i["wo"], i["wg"], i["wu"],
                i["wd"], i["wq_scale"], i["wk_scale"], i["wv_scale"], i["wo_scale"],
                i["wg_scale"], i["wu_scale"], i["wd_scale"], i["kcache"], i["vcache"],
                *tail], embed_scale)
        return outputs

    run.timeline = tl
    return run
