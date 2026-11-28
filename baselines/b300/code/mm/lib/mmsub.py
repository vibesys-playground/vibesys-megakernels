"""Build a submission runner from (case, cfg, mode, pdl)."""
from __future__ import annotations

import torch

from mmcommon import make_runner


def build_runner(case: dict, cfg: dict):
    fam = case["family"]
    if fam == "world_frame_step":
        from wp import build_step
    elif fam == "tts_frame_step":
        from csm import build_step
    elif fam == "vla_action_step":
        from pi05 import build_step
    else:
        raise ValueError(fam)
    step, prepack = build_step(case, cfg)
    return make_runner(step, cfg.get("mode", "eager"), bool(cfg.get("pdl", False)),
                       prepack, fullgraph=cfg.get("fullgraph", True))
