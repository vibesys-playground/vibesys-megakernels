"""A MegaBench submission that is the case's eager PyTorch reference, optionally under torch.compile.

Not an agent's work and not a megakernel: the same function the evaluator times as the eager
baseline (``megabench.tasks.workloads.reference``), wrapped in ``torch.compile`` with the config
named by ``MB_COMPILE_CONFIG``. The trusted evaluator grades and times it like any candidate.

- ``eager``: no compile.
- ``inductor``: ``torch.compile`` defaults (Inductor, Triton kernels for ROCm).
- ``max-autotune-no-cudagraphs``: Inductor with GEMM/conv autotuning, no graph capture.
- ``max-autotune``: the same plus HIP graph capture (Inductor's ``cudagraphs``).
- ``reduce-overhead``: Inductor with HIP graph capture, no autotuning.
"""
from __future__ import annotations

import os

CONFIGS = {
    "eager": None,
    "inductor": "default",
    "max-autotune-no-cudagraphs": "max-autotune-no-cudagraphs",
    "max-autotune": "max-autotune",
    "reduce-overhead": "reduce-overhead",
}


def build(case: dict, timeline=None):
    import torch

    from megabench.cases import Case
    from megabench.tasks.workloads import reference

    spec = Case(**{k: v for k, v in case.items() if k != "execution"})
    eager = lambda values: reference(spec, values)  # noqa: E731
    mode = CONFIGS[os.environ.get("MB_COMPILE_CONFIG", "eager")]
    if mode is None:
        return eager
    return torch.compile(eager, mode=mode, dynamic=False)
