#!/usr/bin/env python3
"""Variant registry for the LLM-family baselines (dense, moe, w8, w4, spec) on MI350X.

  variants.py gen                 -> subs/<case>/<name>/submission.py for every variant
  variants.py queue REPS [GLOB]   -> run.sh lines (eval CASE SUB NAME REPS) for matching variants

A variant is (case, K, mode): K picks one backend per op slot (see lib/llmbl/steps.py), mode is
an execution mode of lib/llmbl/runner.py. Extra variants can be added in variants_extra.json as
{name: [case_short, K, mode]}.
"""
from __future__ import annotations

import fnmatch
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = dict(dense="dense-step-qwen3-06b-b1-s128", moe="moe-step-qwen3-30b-a3b-b1-s128",
             w8="quant-step-gemma3-4b-w8-b1-s128", w4="quant-step-gemma3-4b-w4-b1-s128",
             spec="spec-target-step-llama31-8b-k4")
MODE_TAG = {"eager": "eager", "graph": "graph", "compile:reduce-overhead": "cro",
            "compile:max-autotune": "cma", "compile:max-autotune-no-cudagraphs": "cmanc",
            "compile:max-autotune-no-cudagraphs+graph": "cmancg", "compile:default+graph": "cdg"}

V: dict[str, tuple[str, dict, str]] = {}


def add(short, tag, K, mode):
    V[f"{short}-{tag}-{MODE_TAG[mode]}"] = (short, K, mode)


for short in CASES:
    # stock PyTorch: SDPA default dispatch + hipBLASLt + eager ops, in eager / graph / compile
    stock = {"attn": "sdpa-auto"}
    if short in ("w8", "w4"):
        stock["quant"] = "dequant"
    for mode in ("eager", "graph", "compile:max-autotune-no-cudagraphs+graph"):
        add(short, "stock", stock, mode)
    add(short, "harness", {"builder": True}, "graph")

# per-op library picks (from tools/micro.py at the case shapes), in graph and compile modes
LIB = {
    "dense": {"lib": {"attn": "sdpa-auto", "fuse": True, "norm": "aiter"},
              "ck": {"attn": "aiter", "fuse": True, "norm": "aiter"}},
    "moe": {"tri": {"attn": "sdpa-auto", "fuse": True, "norm": "aiter", "moe": "triton"},
            "aiter": {"attn": "sdpa-auto", "fuse": True, "norm": "aiter", "moe": "aiter"}},
    "w8": {"tri": {"attn": "sdpa-auto", "quant": "triton"},
           "hw8a16": {"attn": "sdpa-auto", "quant": "harness"}},
    "w4": {"tri": {"attn": "sdpa-auto", "quant": "triton"},
           "i4pack": {"attn": "sdpa-auto", "quant": "int4pack"}},
    "spec": {"ck": {"attn": "aiter", "fuse": True, "norm": "aiter"},
             "eff": {"attn": "sdpa-efficient", "fuse": True, "norm": "aiter"}},
}
for short, picks in LIB.items():
    for tag, K in picks.items():
        for mode in ("graph", "compile:max-autotune-no-cudagraphs+graph", "compile:reduce-overhead",
                     "compile:max-autotune"):
            add(short, tag, K, mode)

EXTRA = os.path.join(HERE, "variants_extra.json")
if os.path.exists(EXTRA):
    for name, (short, K, mode) in json.load(open(EXTRA)).items():
        V[name] = (short, K, mode)


def sub_path(name):
    short = V[name][0]
    return os.path.join(HERE, "subs", short, name, "submission.py")


def gen():
    for name, (short, K, mode) in V.items():
        path = sub_path(name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        text = (f'"""LLM baseline variant {name} (MI350X)."""\n'
                f"import sys\nsys.path.insert(0, {os.path.join(HERE, 'lib')!r})\n"
                f"from llmbl.entry import make_build\n\n"
                f"K = {K!r}\nMODE = {mode!r}\nbuild = make_build(K, MODE, False)\n")
        if not os.path.exists(path) or open(path).read() != text:
            open(path, "w").write(text)


def queue(reps, pattern="*"):
    for name, (short, _, _) in V.items():
        if fnmatch.fnmatch(name, pattern):
            print(f"eval {CASES[short]} {sub_path(name)} {name} {reps}")


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen()
    elif sys.argv[1] == "queue":
        gen()
        queue(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "*")
