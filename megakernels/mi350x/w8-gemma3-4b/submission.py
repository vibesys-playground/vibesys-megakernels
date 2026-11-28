"""google/gemma-3-4b-it W8A16 decode step (batch 1, context 128) as one HIP kernel.

The whole step is the persistent megakernel in mk_gemma.hip: one launch per
call, phases separated by a software grid barrier. See that file for the
phase structure. Set MK_TIMELINE=1 before build() to compile the instrumented
variant that records a per-phase, per-block timeline (tools/timeline.py).
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "mk_gemma.hip"

LINEARS = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")
NORMS = ("ln1", "ln2", "ln3", "ln4", "qn", "kn", "fnorm")

# Must match mk_gemma.hip
NQ, NSPLIT, HD = 8, 8, 256
TL_MAX = 256
NL = 34

_MODULES: dict[bool, object] = {}


def _load(timeline: bool):
    if timeline in _MODULES:
        return _MODULES[timeline]
    from torch.utils.cpp_extension import load_inline

    os.environ["PYTORCH_ROCM_ARCH"] = "gfx950"

    source = _SRC.read_text()
    flags = ["-O3", "--offload-arch=gfx950", "-std=c++17"]
    if timeline:
        flags.append("-DMK_TIMELINE")
    digest = hashlib.sha256((source + " ".join(flags)).encode()).hexdigest()[:12]
    name = f"mk_gemma_{'tl_' if timeline else ''}{digest}"
    module = load_inline(
        name=name,
        cpp_sources=["#include <vector>\n#include <cstdint>\n"
                     "void launch(std::vector<int64_t> ptrs, double emb_scale, int64_t epoch, int64_t seq, int64_t stream, int64_t grid);\n"
                     "int64_t timeline_max();\n"
                     "int64_t wall_clock_khz();\n"],
        cuda_sources=[source],
        functions=["launch", "timeline_max", "wall_clock_khz"],
        extra_cuda_cflags=flags,
        verbose=False,
    )
    _MODULES[timeline] = module
    return module


def build(case: dict, *, timeline: bool | None = None):
    p = case["params"]
    assert p["batch"] == 1 and p["bits"] == 8 and p.get("tokens", 1) == 1
    assert (p["hidden"], p["q_heads"], p["kv_heads"], p["head_dim"], p["intermediate"],
            p["vocab"], p["context"], p["layers"]) == (2560, 8, 4, 256, 10240, 262144, 128, 34)
    assert p["local_window"] >= p["context"] + 1  # every layer sees the whole cache
    if timeline is None:
        timeline = os.environ.get("MK_TIMELINE", "0") not in ("", "0")
    module = _load(timeline)
    assert module.timeline_max() == TL_MAX

    device = torch.device("cuda", torch.cuda.current_device())
    grid = torch.cuda.get_device_properties(device).multi_processor_count
    # O-proj is split by head over exactly 256 blocks (8 heads x 32 row slices).
    assert grid == 256, grid
    f32 = dict(device=device, dtype=torch.float32)
    scratch = {
        "qkv": torch.empty(4096, **f32),
        "part": torch.empty(NQ * NSPLIT * (HD + 2), **f32),
        "opart": torch.empty(NQ * 2560, **f32),
        "hbuf": torch.empty(10240, **f32),
        "dbuf": torch.empty(2560, **f32),
        "amax_v": torch.empty(grid, **f32),
        "amax_i": torch.empty(grid, device=device, dtype=torch.int32),
        # barrier: arrival flag of block b at [16*b].
        # Zeroed once here; each launch uses fresh values (epoch argument).
        "bar": torch.zeros(16 * grid, device=device, dtype=torch.int32),
        # dataflow counters (64 ints apart), zeroed once; never reset (targets derive
        # from the launch count, wrap-safe).
        "ctr": torch.zeros(64 * NL * (1 + NQ), device=device, dtype=torch.int32),
        # QKV-done flag of block b at [16*b], zeroed once; value seq*NL + l + 1
        # (wrap-safe, never reset).
        "qflag": torch.zeros(16 * grid, device=device, dtype=torch.int32),
        "timeline": torch.zeros((grid, TL_MAX, 3) if timeline else (1,),
                                device=device, dtype=torch.int64),
    }
    torch.cuda.synchronize(device)
    emb_scale = float(torch.tensor(math.sqrt(p["hidden"]), dtype=torch.bfloat16))
    layers = p["layers"]
    state = {"epoch": 0, "seq": 0}

    def run(inputs: dict) -> dict:
        names = ("token", "embed") + NORMS + LINEARS + tuple(f"{n}_scale" for n in LINEARS) + ("kcache", "vcache")
        for n in names:
            assert inputs[n].is_contiguous() and inputs[n].device == device, n
        logits = torch.empty(p["vocab"], **f32)
        next_token = torch.empty((), device=device, dtype=torch.int64)
        k_write = torch.empty((layers, 4, HD), device=device, dtype=torch.bfloat16)
        v_write = torch.empty((layers, 4, HD), device=device, dtype=torch.bfloat16)
        ptrs = [inputs[n].data_ptr() for n in names]
        ptrs += [logits.data_ptr(), next_token.data_ptr(), k_write.data_ptr(), v_write.data_ptr()]
        ptrs += [scratch[n].data_ptr() for n in
                 ("qkv", "part", "opart", "hbuf", "dbuf", "amax_v", "amax_i", "bar", "ctr", "qflag", "timeline")]
        state["epoch"] = state["epoch"] % 0xFFFFFF + 1
        state["seq"] = (state["seq"] + 1) & 0xFFFFFFFF
        module.launch(ptrs, emb_scale, state["epoch"], state["seq"], torch.cuda.current_stream(device).cuda_stream, grid)
        return {"logits": logits, "next_token": next_token, "k_write": k_write, "v_write": v_write}

    run.timeline = scratch["timeline"] if timeline else None
    run.grid = grid
    run.wall_clock_khz = module.wall_clock_khz()
    return run
