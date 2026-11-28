"""A MegaBench submission that is the case's eager PyTorch baseline, optionally under torch.compile.

Not an agent's work and not a megakernel: the same math the evaluator times as the eager
baseline (``megabench/baselines_neuron.py`` for the TP4 cases, the single-device reference on
one NeuronCore for the -nc1 cases), wrapped in ``torch.compile`` with the config named by
``MB_COMPILE_CONFIG``. The trusted evaluator grades and times it like any candidate.

On torch-neuronx 2.14 only ``backend="neuron"`` compiles for the device (Inductor has no
Neuron code generator), so the configs vary that backend's knobs:

- ``eager``: no compile.
- ``neuron-O1`` / ``-O2`` / ``-O3``: ``backend="neuron"``, neuronx-cc at that level
  (``-O1`` is the backend's default; ``NEURON_CC_FLAGS`` is appended after it, so it wins).
- ``neuron-O2-generic``: ``-O2`` with ``--model-type=generic`` instead of ``transformer``.
- ``neuron-O2-wlo``: ``-O2`` with the backend's weight layout optimization.
- ``<level>+<choice>+...``: that neuronx-cc level with per-layer implementation choices from
  ``variants.py``: ``sdpa`` (attention), ``nkilib`` (Q/K/V, O and MLP projections in nkilib
  kernels), ``moe-dense`` (device-side MoE routing), ``graphfix`` (no host syncs).
"""
from __future__ import annotations

import os
from dataclasses import replace

CONFIGS = {
    "eager": None,
    "neuron-O1": {"flags": "-O1"},
    "neuron-O2": {"flags": "-O2"},
    "neuron-O3": {"flags": "-O3"},
    "neuron-O2-generic": {"flags": "-O2 --model-type=generic"},
    "neuron-O2-wlo": {"flags": "-O2", "options": {"weight_layout_optimization": True}},
}
_CHOICES = {"sdpa": ("attn", "sdpa"), "nkilib": ("proj", "nkilib"),
            "moe-dense": ("moe", "dense"), "graphfix": ("graphfix", True)}
for _name in ("O2+sdpa", "O2+nkilib", "O2+moe-dense", "O2+moe-dense+sdpa",
              "O2+moe-dense+nkilib", "O2+graphfix", "O2+graphfix+sdpa", "O3+graphfix",
              "O3+graphfix+sdpa", "O3+graphfix+nkilib"):
    _level, *_picks = _name.split("+")
    CONFIGS[_name] = {"flags": f"-{_level}", "slots": dict(_CHOICES[c] for c in _picks)}


def _eager(case, execution):
    from megabench.baselines_neuron import build_tp_baseline
    from megabench.tasks.sharding import TP_FAMILIES

    if execution["world_size"] == 1 and case.family not in TP_FAMILIES:
        from megabench.tasks.workloads import reference

        single = replace(case, gpus=1, tp=1, backend="cuda")
        return lambda values: reference(single, values)
    return build_tp_baseline(case, execution)


def build(contract: dict):
    import torch

    from megabench.cases import Case

    contract = dict(contract)
    execution = contract.pop("execution")
    case = Case(**contract)
    name = os.environ.get("MB_COMPILE_CONFIG", "eager")
    config = CONFIGS[name]
    if config is None:
        return _eager(case, execution)
    slots = config.get("slots")
    if slots:
        import sys
        from pathlib import Path

        for where in (str(Path(__file__).resolve().parent), "/tools"):
            if where not in sys.path:
                sys.path.insert(0, where)
        from variants import build_nc1_variant, build_tp_variant

        from megabench.tasks.sharding import TP_FAMILIES
        if execution["world_size"] == 1 and case.family not in TP_FAMILIES:
            eager = build_nc1_variant(case, slots)
        else:
            eager = build_tp_variant(case, execution, slots)
    else:
        eager = _eager(case, execution)
    os.environ["NEURON_CC_FLAGS"] = config["flags"]
    compiled = torch.compile(eager, backend="neuron", dynamic=False,
                             options=config.get("options"))
    return compiled
