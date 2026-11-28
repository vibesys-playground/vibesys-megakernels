"""sesame/csm-1b audio_frame step as one cooperative HIP megakernel (see csm_mk.hip)."""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "csm_mk.hip"

ROPE_THETA = 500_000.0
BACKBONE_ROPE = {"factor": 32.0, "low_freq_factor": 0.125, "high_freq_factor": 0.5,
                 "original_max_position_embeddings": 1024}
DEPTH_ROPE = {"factor": 32.0, "low_freq_factor": 0.001953125,
              "high_freq_factor": 0.0078125, "original_max_position_embeddings": 16}

BACKBONE = ("ln1", "ln2", "wq", "wk", "wv", "wo", "wg", "wu", "wd")
EXPECTED = {"batch": 1, "context": 128, "layers": 16, "hidden": 2048, "q_heads": 32,
            "kv_heads": 8, "head_dim": 64, "intermediate": 8192, "codebooks": 32,
            "audio_vocab": 2051, "depth_layers": 4, "depth_hidden": 1024, "depth_q_heads": 8,
            "depth_kv_heads": 2, "depth_head_dim": 128, "depth_intermediate": 8192}
TIMELINE_EVENTS = 1024  # MK_MAXEV in csm_mk.hip


def compile_module(timeline: bool = False):
    from torch.utils.cpp_extension import load

    name = "csm_mk_tl" if timeline else "csm_mk"
    build_dir = HERE / ".torch_extensions" / name
    build_dir.mkdir(parents=True, exist_ok=True)
    src = build_dir / "csm_mk.hip"
    shutil.copyfile(SOURCE, src)  # keep hipify output out of the source tree
    flags = ["-O3", "--offload-arch=gfx950", "-munsafe-fp-atomics", "-std=c++17"]
    if timeline:
        flags.append("-DMK_TIMELINE")
    return load(name=name, sources=[str(src)], extra_cuda_cflags=flags,
                build_directory=str(build_dir), verbose=bool(os.environ.get("MK_VERBOSE")))


def _llama3_inv_freq(width: int, scaling: dict) -> torch.Tensor:
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, width, 2, dtype=torch.int64).float() / width))
    factor, low, high = (scaling["factor"], scaling["low_freq_factor"], scaling["high_freq_factor"])
    old = scaling["original_max_position_embeddings"]
    wavelength = 2 * math.pi / inv
    scaled = torch.where(wavelength > old / low, inv / factor, inv)
    smooth = (old / wavelength - low) / (high - low)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    medium = ~(wavelength < old / high) * ~(wavelength > old / low)
    return torch.where(medium, smoothed, scaled)


def _rope_table(width: int, position: int, scaling: dict, device) -> torch.Tensor:
    """[cos(width), sin(width)] as FP32 holding the BF16 values the reference uses."""
    inv = _llama3_inv_freq(width, scaling).to(device)
    phase = inv * float(position)
    phase = torch.cat((phase, phase))
    return torch.cat((phase.cos().to(torch.bfloat16), phase.sin().to(torch.bfloat16))).float()


class Step:
    def __init__(self, case: dict, timeline: bool = False):
        params = case["params"]
        for key, value in EXPECTED.items():
            if params[key] != value:
                raise NotImplementedError(f"{case['id']}: {key}={params[key]} unsupported")
        self.dev = torch.device("cuda:0")
        self.mod = compile_module(timeline)
        self.books, self.vocab = params["codebooks"], params["audio_vocab"]
        self.layers, self.kvh, self.hd = params["layers"], params["kv_heads"], params["head_dim"]
        self.rope_b = _rope_table(64, params["context"], BACKBONE_ROPE, self.dev)
        self.rope_d = torch.stack([_rope_table(128, p, DEPTH_ROPE, self.dev)
                                   for p in range(self.books)]).contiguous()
        # Scratch is fully rewritten by every launch; the barrier is left at zero by each launch.
        self.scratch = torch.empty(int(self.mod.scratch_floats()), device=self.dev, dtype=torch.float32)
        self.bar = torch.zeros(int(self.mod.bar_words()), device=self.dev, dtype=torch.int32)
        self.epoch = 0  # barrier epochs grow across launches (at most 1024 barriers per launch)
        self.grid = int(self.mod.grid_size())
        self.tl = (torch.zeros(self.grid * TIMELINE_EVENTS * 3, device=self.dev, dtype=torch.int64)
                   if timeline else None)
        torch.cuda.synchronize(self.dev)

    def __call__(self, t: dict) -> dict:
        codes = torch.empty(self.books, device=self.dev, dtype=torch.int64)
        logits = torch.empty((self.books, self.vocab), device=self.dev, dtype=torch.float32)
        k_write = torch.empty((self.layers, self.kvh, self.hd), device=self.dev, dtype=torch.bfloat16)
        v_write = torch.empty_like(k_write)
        names = (["prev_codes", "embed_audio", "fnorm", "lm_head", "depth_proj", "depth_fnorm",
                  "codebooks_head"] + list(BACKBONE) + ["depth_" + n for n in BACKBONE]
                 + ["kcache", "vcache"])
        ptrs = []
        for n in names:
            x = t[n]
            if not x.is_contiguous():
                raise ValueError(f"{n} must be contiguous")
            ptrs.append(x.data_ptr())
        ptrs += [self.rope_b.data_ptr(), self.rope_d.data_ptr(), codes.data_ptr(), logits.data_ptr(),
                 k_write.data_ptr(), v_write.data_ptr(), self.scratch.data_ptr(), self.bar.data_ptr(),
                 self.tl.data_ptr() if self.tl is not None else 0, self.epoch]
        self.epoch = (self.epoch + 1024) & 0xFFFFFFFF
        self.mod.launch(ptrs, torch.cuda.current_stream(self.dev).cuda_stream)
        return {"codes": codes, "logits": logits, "k_write": k_write, "v_write": v_write}


def build(case: dict):
    return Step(case)
