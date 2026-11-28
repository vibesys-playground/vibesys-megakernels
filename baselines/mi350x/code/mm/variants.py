#!/usr/bin/env python3
"""Variant registry for the multimodal baselines (CSM, pi0.5, Waypoint) on MI350X.

  variants.py queue REPS [GLOB]   -> writes subs/<name>/submission.py and prints run.sh lines

cfg keys are those of lib/csm.py, lib/pi05.py, lib/wp.py plus "mode" (lib/mmcommon.py MODES).
Extra variants: variants_extra.json as {name: [case, cfg, kernels description]}.
"""
from __future__ import annotations

import fnmatch
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CSM = "tts-frame-step-csm-1b-b1-s128"
PI = "vla-action-step-pi05-b1"
WP = "world-frame-step-waypoint15-1b-f128"
COMPILE_MODES = ("c-default", "c-ro", "c-ma", "c-manc", "c-default+graph", "c-manc+graph")

V: dict[str, tuple[str, dict, str]] = {}


def add(name, case, cfg, kernels):
    V[name] = (case, cfg, kernels)


# ---- CSM
k_stock = "attn: SDPA default dispatch (enable_gqa); GEMV: hipBLASLt (separate q/k/v, gate/up); norm/rope/act: eager torch"
k_ai = "attn: AITER CK flash attention; GEMV: hipBLASLt (fused QKV, fused gate/up); norm: AITER rms_norm + fused add+rms_norm; act: AITER silu_and_mul; rope: eager"
k_comp = "attn: AITER CK flash attention (custom op); GEMV: fused QKV/gate-up, inductor-chosen (hipBLASLt or Triton); norm/rope/act: inductor-fused"
for mode in ("eager", "graph"):
    add(f"mm-csm-stock-{mode}", CSM, {"attn": "sdpa-default", "fuse": False, "mode": mode}, k_stock)
    add(f"mm-csm-aiops-{mode}", CSM, {"attn": "ck", "ops": "aiter", "mode": mode}, k_ai)
for mode in COMPILE_MODES:
    add(f"mm-csm-comp-{mode.replace('+', '_')}", CSM, {"attn": "ck", "mode": mode}, k_comp)

# ---- pi0.5
k_stock = "attn: SDPA default dispatch with bool mask; GEMM: hipBLASLt (separate q/k/v, gate/up); adaRMS mods per step; norm/rope/act: eager torch"
k_ai = "attn: AITER CK flash attention varlen (keys compacted, device cu_seqlens_k); GEMM: hipBLASLt (fused QKV, gate/up); adaRMS mods+time MLP hoisted (batched over 10 steps); act: AITER gelu_tanh_and_mul; rope: eager"
k_comp = "attn: AITER CK flash attention varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused"
for mode in ("eager", "graph"):
    add(f"mm-pi05-stock-{mode}", PI, {"attn": "sdpa-default", "fuse": False, "hoist": False, "mode": mode}, k_stock)
    add(f"mm-pi05-aiops-{mode}", PI, {"attn": "ck", "ops": "aiter", "mode": mode}, k_ai)
for mode in COMPILE_MODES:
    add(f"mm-pi05-comp-{mode.replace('+', '_')}", PI, {"attn": "ck", "kv": "cat", "mode": mode}, k_comp)

# ---- Waypoint
k_stock = "attn: SDPA default dispatch (enable_gqa) over [visible slots; own] K/V; GEMM: hipBLASLt (separate q/k/v); cond mods per pass; patchify: MIOpen conv; norm/rope: eager torch"
k_best = "attn: AITER CK flash attention; GEMM: hipBLASLt (fused QKV); cond mods hoisted (one bmm for 5 passes); patchify/unpatchify as GEMM; norm: F.rms_norm; rope: eager"
k_comp = "attn: AITER CK flash attention (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused"
for mode in ("eager", "graph"):
    add(f"mm-wp-stock-{mode}", WP, {"attn": "sdpa-default", "fuse_qkv": False, "hoist": False, "mode": mode}, k_stock)
    add(f"mm-wp-best-{mode}", WP, {"attn": "ck", "norm": "frms", "patch": "gemm", "mode": mode}, k_best)
for mode in COMPILE_MODES:
    add(f"mm-wp-comp-{mode.replace('+', '_')}", WP, {"attn": "ck", "patch": "gemm", "kv": "cat", "mode": mode}, k_comp)

EXTRA = os.path.join(HERE, "variants_extra.json")
if os.path.exists(EXTRA):
    for name, (case, cfg, kern) in json.load(open(EXTRA)).items():
        add(name, case, cfg, kern)


def sub_path(name):
    return os.path.join(HERE, "subs", name, "submission.py")


def gen():
    for name, (case, cfg, _) in V.items():
        path = sub_path(name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        text = (f'"""mm baseline variant {name} (MI350X)."""\nimport sys\n'
                f"sys.path.insert(0, {os.path.join(HERE, 'lib')!r})\n"
                f"from mmsub import build_runner\n\nCFG = {cfg!r}\n\n\n"
                f"def build(case):\n    return build_runner(case, CFG)\n")
        if not os.path.exists(path) or open(path).read() != text:
            open(path, "w").write(text)


if __name__ == "__main__":
    if sys.argv[1] == "queue":
        gen()
        pat = sys.argv[3] if len(sys.argv) > 3 else "*"
        for name, (case, _, _) in V.items():
            if fnmatch.fnmatch(name, pat):
                print(f"eval {case} {sub_path(name)} {name} {sys.argv[2]}")
    elif sys.argv[1] == "kernels":
        print(json.dumps({n: {"case": c, "cfg": cfg, "kernels": k} for n, (c, cfg, k) in V.items()}, indent=1))
