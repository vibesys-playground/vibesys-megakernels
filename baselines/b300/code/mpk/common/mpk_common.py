"""Shared helpers for MegaBench <- Mirage MPK adapters (area tag mpk).

Mirage is the `mpk` branch built from source in /root/bl/mpk/mirage (separate
venv /root/bl/mpk/venv with the same torch 2.13.0+cu130 wheel). The harness venv
imports it through sys.path; torch always comes from the harness venv.
"""
from __future__ import annotations

import contextlib
import os
import sys
import tempfile

MIRAGE_SRC = os.environ.get("MPK_MIRAGE_SRC", "/root/bl/mpk/mirage")
_SITE = "/root/bl/mpk/venv/lib/python3.12/site-packages"
if os.path.join(MIRAGE_SRC, "python") not in sys.path:
    sys.path.insert(0, os.path.join(MIRAGE_SRC, "python"))
if _SITE not in sys.path:
    sys.path.append(_SITE)  # after harness site-packages: torch stays the harness one
os.environ.setdefault("MIRAGE_HOME", MIRAGE_SRC)
os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")

import torch  # noqa: E402

BUILD_ROOT = "/root/bl/mpk/build"


class TensorKey:
    """Identity+version key for cached preprocessing: (data_ptr, _version, shape,
    dtype) per tensor plus object identity through weakrefs (so a fresh tensor
    allocated at a recycled address never matches). Inference tensors (the
    harness creates inputs under inference_mode) carry no version counter;
    for them the object-identity check stands in for it."""

    def __init__(self, tensors):
        import weakref
        self.refs = [weakref.ref(t) for t in tensors]
        self.meta = [self._m(t) for t in tensors]

    @staticmethod
    def _m(t):
        v = -1 if t.is_inference() else t._version
        return (t.data_ptr(), v, tuple(t.shape), t.dtype)

    def matches(self, tensors) -> bool:
        if len(tensors) != len(self.refs):
            return False
        for r, m, t in zip(self.refs, self.meta, tensors):
            if r() is not t or self._m(t) != m:
                return False
        return True


def tensor_key(*tensors: torch.Tensor):
    return list(tensors)


def same_key(old, tensors) -> bool:
    return old is not None and old.matches(tensors)


@contextlib.contextmanager
def build_dir(tag: str):
    """MPK online modes compile into ./permanent_output_dir: never inside the harness."""
    os.makedirs(BUILD_ROOT, exist_ok=True)
    d = tempfile.mkdtemp(prefix=f"{tag}_", dir=BUILD_ROOT)
    old = os.getcwd()
    os.chdir(d)
    try:
        yield d
    finally:
        os.chdir(old)


KCACHE_ROOT = "/root/bl/mpk/kcache"


def compile_or_load(pk, tag: str, cfg: dict) -> str:
    """Compile the MPK launcher once per (tag, cfg) and reuse it across
    processes via upstream load_mpk_kernel (attached tensors are bound by
    name at init time, so the cached launcher uses this process's buffers).
    Set MPK_NO_KCACHE=1 to force a fresh compile."""
    import hashlib
    import json
    h = hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
    out = os.path.join(KCACHE_ROOT, f"{tag}_{h}")
    so = os.path.join(out, f"mpk_launcher_rank0.cpython-{sys.version_info.major}{sys.version_info.minor}-x86_64-linux-gnu.so")
    if os.path.exists(so) and os.environ.get("MPK_NO_KCACHE") != "1":
        pk.load_mpk_kernel(out)
        return out
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "cfg.json"), "w") as f:
        json.dump(cfg, f, sort_keys=True, default=str)
    with build_dir(tag):
        pk.compile(output_dir=out)
    return out


def rope_tables(length: int, dim: int, theta: float, device="cuda"):
    inv = theta ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    phase = torch.outer(torch.arange(length, dtype=torch.float64), inv)
    angles = torch.cat((phase, phase), dim=-1)
    return (angles.cos().to(device=device, dtype=torch.bfloat16)[None],
            angles.sin().to(device=device, dtype=torch.bfloat16)[None])


class _Props:
    def __init__(self, real, major, minor):
        self._real, self.major, self.minor = real, major, minor

    def __getattr__(self, k):
        return getattr(self._real, k)


@contextlib.contextmanager
def sm100_graph(pk, splitk: bool | None):
    """Upstream mpk branch selects SM100 task implementations only for
    target_cc == 100; on B300 (sm_103) it falls back to Ampere tasks that the
    Blackwell task header does not include, so nvcc fails. Build the task graph
    as SM100 (same task code; upstream compiles 100 and 103 identically) and
    restore 103 before compile so nvcc emits sm_103a.  `splitk` chooses the
    builders' B200-only split-K o_proj/down_proj path (None = leave 103)."""
    real_cc = pk.target_cc
    pk.target_cc = 100
    orig = torch.cuda.get_device_properties
    if splitk is not None:
        cc = (10, 0) if splitk else (10, 3)
        torch.cuda.get_device_properties = lambda d=None: _Props(orig(d), *cc)
    try:
        yield
    finally:
        torch.cuda.get_device_properties = orig
        pk.target_cc = real_cc


def opts() -> dict:
    """Latency options from the environment (set by the variant submission files)."""
    return {
        "workers": int(os.environ.get("MPK_WORKERS", "0")),      # 0 = MPK default
        "schedulers": int(os.environ.get("MPK_SCHEDULERS", "0")),
        "cutlass": os.environ.get("MPK_CUTLASS", "0") == "1",
        "splitk": os.environ.get("MPK_SPLITK", "auto"),           # auto|1|0
    }
