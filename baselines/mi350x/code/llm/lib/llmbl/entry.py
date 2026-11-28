"""Submission entry: build(case_dict) -> run(inputs)."""
from __future__ import annotations

import os
import torch


def make_build(K: dict, mode: str, pdl: bool):
    def build(case_dict: dict):
        from megabench.cases import CASES
        case = next(c for c in CASES if c.id == case_dict["id"])
        torch.backends.cuda.preferred_blas_library(K.get("blas", "hipblaslt"))
        from .runner import make_run
        from .steps import build_step
        step, prepare = build_step(case, K, "cuda")
        return make_run(step, mode, pdl, prepare, K.get("inductor"))
    return build
