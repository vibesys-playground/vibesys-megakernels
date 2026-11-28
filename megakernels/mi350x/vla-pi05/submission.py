"""lerobot/pi05_base 10-step action chunk as one persistent HIP kernel (see pi05_kernel.hip).

build() compiles pi05_kernel.hip with hipcc (torch cpp_extension) and preallocates scratch;
run() launches exactly one kernel and allocates the output (no device work besides the kernel).
Set PI05_TIMELINE=1 when build() runs to compile per-block phase timestamps; the buffer is then
exposed as run.timeline (uint64 [grid, 914]); layout documented in pi05_kernel.hip.
"""
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent

_WEIGHTS = ("action_in_weight", "action_in_bias", "time_in_weight", "time_in_bias",
            "time_out_weight", "time_out_bias", "action_out_weight", "action_out_bias",
            "wq", "wk", "wv", "wo", "wg", "wu", "wd",
            "attn_norm_weight", "attn_norm_bias", "ffn_norm_weight", "ffn_norm_bias",
            "final_norm_weight", "final_norm_bias", "noise", "prefix_k", "prefix_v",
            "prefix_mask")


def _compile(timeline: bool):
    os.environ["PYTORCH_ROCM_ARCH"] = "gfx950"  # only build for MI350X
    from torch.utils.cpp_extension import load_inline
    src = (_HERE / "pi05_kernel.hip").read_text()
    name = "pi05_mk_v4" + ("_tl" if timeline else "")
    bdir = _HERE / ".torch_extensions" / name
    bdir.mkdir(parents=True, exist_ok=True)
    flags = ["-O3", "--offload-arch=gfx950"] + (["-DPI05_TIMELINE"] if timeline else [])
    return load_inline(name=name, cpp_sources="#include <vector>\n#include <cstdint>\n"
                       "void launch(std::vector<int64_t> ptrs, int64_t nblocks, int64_t stream);",
                       cuda_sources=src, functions=["launch"], extra_cuda_cflags=flags,
                       build_directory=str(bdir), verbose=False)


def build(case: dict):
    p = case["params"]
    assert (p["batch"], p["horizon"], p["action_dim"], p["expert_hidden"], p["layers"],
            p["q_heads"], p["kv_heads"], p["head_dim"], p["expert_intermediate"],
            p["denoise_steps"]) == (1, 50, 32, 1024, 18, 8, 1, 256, 4096, 10)
    assert p["images"] * p["image_tokens"] + p["text_tokens"] == 968
    timeline = os.environ.get("PI05_TIMELINE", "0") == "1"
    mod = _compile(timeline)
    dev = torch.device("cuda:0")
    nblocks = torch.cuda.get_device_properties(dev).multi_processor_count
    # ATTN merge units poll their peers' slots: all 256 units must be co-resident blocks
    if nblocks < 256:
        raise RuntimeError(f"pi05 kernel needs >= 256 co-resident blocks, device has {nblocks} CUs")
    f32, bf = torch.float32, torch.bfloat16
    T, H = 50, 1024
    scratch = dict(
        t1=torch.zeros(10 * H, dtype=f32, device=dev),
        cond=torch.zeros(10 * H, dtype=f32, device=dev),
        mod=torch.zeros(10 * 37 * 3072, dtype=f32, device=dev),
        h1=torch.zeros(T * H, dtype=bf, device=dev),
        h2=torch.zeros(T * H, dtype=bf, device=dev),
        acc_o=torch.zeros(T * H, dtype=f32, device=dev),
        acc_d=torch.zeros(T * H, dtype=f32, device=dev),
        qkv=torch.zeros(T * 2560, dtype=bf, device=dev),
        mixed=torch.zeros(T * 2048, dtype=bf, device=dev),
        act=torch.zeros(T * 4096, dtype=bf, device=dev),
        bar=torch.zeros(4096, dtype=torch.int32, device=dev),
        timeline=torch.zeros((nblocks, 914) if timeline else (1,), dtype=torch.int64, device=dev),
        rope=torch.zeros(T * 128 * 2, dtype=f32, device=dev),
        part_o=torch.zeros(32 * 8 * 16 * 256, dtype=f32, device=dev),
        part_ml=torch.zeros(32 * 8 * 8 * 16 * 2, dtype=f32, device=dev),
        cnt=torch.zeros(64, dtype=torch.int32, device=dev),
        ssq_part=torch.zeros(2 * 64 * 64, dtype=f32, device=dev),
        cnt2=torch.zeros(2 * 64 * 16, dtype=torch.int32, device=dev),
    )
    torch.cuda.synchronize(dev)
    order = ("t1", "cond", "mod", "h1", "h2", "acc_o", "acc_d", "qkv", "mixed", "act",
             "bar", "timeline", "rope", "part_o", "part_ml", "cnt",
             "ssq_part", "cnt2")

    def run(inputs: dict) -> dict:
        ptrs = []
        for k in _WEIGHTS:
            t = inputs[k]
            if not t.is_contiguous():
                raise ValueError(f"{k} must be contiguous")
            ptrs.append(t.data_ptr())
        out = torch.empty((T, 32), dtype=f32, device=inputs["noise"].device)
        # Params order: weights..., noise, pk, pv, mask, out, scratch...
        ptrs = ptrs[:21] + [ptrs[21], ptrs[22], ptrs[23], ptrs[24], out.data_ptr()] + \
            [scratch[k].data_ptr() for k in order]
        mod.launch(ptrs, nblocks, torch.cuda.current_stream().cuda_stream)
        return {"actions": out}

    run.timeline = scratch["timeline"]
    run.nblocks = nblocks
    return run
