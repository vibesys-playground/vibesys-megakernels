"""Qwen3-30B-A3B decode step (batch 1, context 128) as one persistent HIP kernel.

build() compiles moe_megakernel.hip to a gfx950 code object (cached by source
hash), loads it through the HIP module API of the runtime torch already uses,
and allocates the scratch buffers and the grid-barrier counters once. run()
allocates the outputs with torch.empty (no launch) and makes exactly one
kernel launch on torch's current stream.

Timeline build (diagnostics only, never the default): with MK_TIMELINE=1 in
the environment when build() is called, the kernel is compiled with
-DMK_TIMELINE (its own cache key), which adds per-workgroup per-phase
s_memrealtime stamps written to a buffer allocated here; run._timeline holds
it. tools/phase_timeline.py drives it. Without the variable nothing changes.

Barrier placement guard (see the grid barrier comment in moe_megakernel.hip):
build() checks the grid arithmetic and the barrier buffer size, then runs the
xcc_probe kernel PROBE_LAUNCHES times (build() only, never in run()). Fewer
or more than 8 XCDs -> RuntimeError; a WG not on XCD blockIdx % 8 -> the
kernel is recompiled with -DMK_PLACEMENT_SAFE (every WG releases its own L2)
and a warning is emitted. Test hooks: MK_PLACEMENT_SAFE=1 forces the safe
build; MK_TEST_FORCE_MISMATCH=1 compiles the entry trap's negative control.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
import re
import tempfile
import warnings
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "moe_megakernel.hip"
ARCH = "gfx950"
HIPCC_FLAGS = ["-O3", f"--offload-arch={ARCH}"]
NTHREADS = 512

PTR_FIELDS = (
    "token", "ln1", "ln2", "fnorm", "wq", "wk", "wv", "wo", "qn", "kn", "wrt",
    "wg", "wu", "wd", "embed", "lm_head", "kcache", "vcache",
    "logits", "next_token", "k_write", "v_write",
    "x", "qkv", "attn", "router", "hbuf", "part_val", "part_idx", "bar", "rope",
    "attn_ll", "hbuf_ll", "qkv_ll", "xc_ll", "xf_ll", "router_ll",
)
INPUT_NAMES = PTR_FIELDS[:18]


class Params(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in PTR_FIELDS] + [("nlayers", ctypes.c_longlong)]


class TimelineParams(ctypes.Structure):
    """Params of the -DMK_TIMELINE build: the stamp buffer and a step sequence number."""
    _fields_ = Params._fields_ + [("stamps", ctypes.c_void_p), ("seq", ctypes.c_longlong)]


TIMELINE_HDR = 8  # u64 header slots of the stamp buffer (see moe_megakernel.hip)
BAR_WORDS = 1024  # grid barrier buffer (int32 words)
PROBE_LAUNCHES = 10


def _hip_define(name: str) -> int:
    """Integer value of a #define in the kernel source (keeps build()'s checks in sync)."""
    m = re.search(rf"^#define {name} (\d+)\b", SOURCE.read_text(), re.M)
    if m is None:
        raise RuntimeError(f"#define {name} not found in {SOURCE.name}")
    return int(m.group(1))


def _check_grid(grid: int, cus: int, per_cu: int) -> None:
    """The grid barrier's arithmetic: G/8 members per XCD counter (a power of
    two, used as a mask), G/64 XCD units per global unit, all WGs co-resident."""
    nxcd = _hip_define("NXCD")
    if grid <= 0 or grid & (grid - 1):
        raise RuntimeError(f"megakernel grid {grid} (= CUs {cus}) is not a power of two")
    if grid % (nxcd * nxcd):
        raise RuntimeError(f"megakernel grid {grid} is not a multiple of {nxcd * nxcd}")
    if grid > cus * per_cu:
        raise RuntimeError(f"megakernel grid {grid} exceeds co-resident WGs {cus} x {per_cu}")
    # Grid barrier lines (BAR_XCD, BAR_FLAG) and the router group barrier lines
    # (BAR_XL + 32*group, 8 groups), each 32 words apart.
    need = max(_hip_define("BAR_FLAG"), _hip_define("BAR_XCD"), _hip_define("BAR_XL")) + 32 * nxcd
    if BAR_WORDS < need:
        raise RuntimeError(f"barrier buffer {BAR_WORDS} words < {need}")


def _lds_bytes(hip, fn) -> int:
    v = ctypes.c_int()
    _check(hip.hipFuncGetAttribute(ctypes.byref(v), 1, fn),  # HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
           "hipFuncGetAttribute(SHARED_SIZE_BYTES)")
    return v.value


def _probe_placement(hip, module, grid: int, device, kernel=None) -> list[int]:
    """Launch xcc_probe PROBE_LAUNCHES times; return the WGs not on XCD w % 8.
    Raises unless exactly NXCD distinct XCC ids are seen, or when the probe's
    LDS footprint differs from the selected kernel's (moe_step or moe_step_grid)."""
    nxcd = _hip_define("NXCD")
    func = ctypes.c_void_p()
    _check(hip.hipModuleGetFunction(ctypes.byref(func), module, b"xcc_probe"),
           "hipModuleGetFunction(xcc_probe)")
    if kernel is not None and _lds_bytes(hip, func) != _lds_bytes(hip, kernel):
        raise RuntimeError(f"xcc_probe LDS {_lds_bytes(hip, func)} B != kernel LDS "
                           f"{_lds_bytes(hip, kernel)} B; the probe would not place like the kernel")
    out = torch.empty(grid, dtype=torch.int32, device=device)
    arg = ctypes.c_void_p(out.data_ptr())
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(arg), ctypes.c_void_p))
    stream = torch.cuda.current_stream(device).cuda_stream
    expect = torch.arange(grid, dtype=torch.int32, device=device) % nxcd
    bad: set[int] = set()
    for _ in range(PROBE_LAUNCHES):
        out.fill_(-1)
        _check(hip.hipModuleLaunchKernel(func, grid, 1, 1, NTHREADS, 1, 1, 0, stream, args, None),
               "hipModuleLaunchKernel(xcc_probe)")
        torch.cuda.synchronize(device)
        ids = set(out.unique().tolist())
        if len(ids) != nxcd or not ids <= set(range(nxcd)):
            raise RuntimeError(f"megakernel needs {nxcd} XCDs; probe saw XCC ids {sorted(ids)}")
        bad.update(torch.nonzero(out != expect).flatten().tolist())
    return sorted(bad)


def _cache_dir() -> Path:
    for base in (os.environ.get("MOE_MK_CACHE"), Path.home() / ".cache" / "moe_megakernel",
                 Path(tempfile.gettempdir()) / "moe_megakernel"):
        if not base:
            continue
        try:
            path = Path(base)
            path.mkdir(parents=True, exist_ok=True)
            if os.access(path, os.W_OK):
                return path
        except OSError:
            continue
    raise RuntimeError("no writable cache directory for the kernel build")


def _compile(flags: list[str] = HIPCC_FLAGS) -> Path:
    hipcc = os.environ.get("HIPCC", "/opt/rocm/bin/hipcc")
    src = SOURCE.read_bytes()
    key = hashlib.sha256(src + " ".join(flags).encode()).hexdigest()[:20]
    out = _cache_dir() / f"moe_megakernel_{key}.hsaco"
    if out.exists():
        return out
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    subprocess.run([hipcc, "--genco", *flags, str(SOURCE), "-o", str(tmp)], check=True)
    os.replace(tmp, out)
    return out


def _hip_runtime() -> ctypes.CDLL:
    """The libamdhip64 that torch itself loaded (same runtime, same streams)."""
    torch.cuda.init()
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libamdhip64.so" in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


def _check(err: int, what: str) -> None:
    if err != 0:
        raise RuntimeError(f"{what} failed with hipError {err}")


def _rope_row(position: int, head_dim: int, theta: float) -> torch.Tensor:
    """cos|sin at one position, as rope_tables() computes them, cast to bf16."""
    inv = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    f = float(position) * inv
    emb = torch.cat([f, f])
    return torch.cat([emb.cos().float(), emb.sin().float()]).to(torch.bfloat16)


def build(case: dict):
    p = case["params"]
    assert (p["batch"], p["context"], p["hidden"], p["q_heads"], p["kv_heads"], p["head_dim"],
            p["experts"], p["topk"], p["intermediate"], p["vocab"]) == (
        1, 128, 2048, 32, 4, 128, 128, 8, 768, 151936), "kernel is specialized to this geometry"
    layers_default = p["layers"]
    device = torch.device("cuda", torch.cuda.current_device())
    timeline = os.environ.get("MK_TIMELINE") == "1"
    flags = HIPCC_FLAGS + ["-DMK_TIMELINE"] if timeline else list(HIPCC_FLAGS)
    if os.environ.get("MK_TEST_FORCE_MISMATCH") == "1":
        flags = flags + ["-DMK_TEST_FORCE_MISMATCH"]
    force_safe = os.environ.get("MK_PLACEMENT_SAFE") == "1"

    hip = _hip_runtime()
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    # Router phase D in group form (moe_megakernel.hip group_router()): 8 groups of
    # grid/8 WGs, grid/8 a power of two dividing 128 with <= 8 rows per WG.
    members = cus // 8
    grouped = cus % 8 == 0 and members > 0 and members & (members - 1) == 0 and 128 % members == 0 \
        and 128 // members <= 8
    kname = b"moe_step" if grouped else b"moe_step_grid"

    def load(fl: list[str]):
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        _check(hip.hipModuleLoad(ctypes.byref(mod), str(_compile(fl)).encode()), "hipModuleLoad")
        _check(hip.hipModuleGetFunction(ctypes.byref(fn), mod, kname), "hipModuleGetFunction")
        return mod, fn

    module, func = load(flags + ["-DMK_PLACEMENT_SAFE"] if force_safe else flags)
    per_cu = ctypes.c_int()
    _check(hip.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(per_cu), func, NTHREADS, 0), "occupancy query")
    if per_cu.value < 1:
        raise RuntimeError("megakernel workgroup does not fit on a CU")
    grid = cus  # one workgroup per CU; all co-resident (grid barrier requirement)
    if grid * 20 < 5120:  # phase_qkv: each WG owns 20 QKV rows (prefetched into LDS)
        raise RuntimeError(f"megakernel needs >= 256 CUs, device has {grid}")
    _check_grid(grid, cus, per_cu.value)
    misplaced = _probe_placement(hip, module, grid, device, func)
    placement_safe = force_safe
    if misplaced and not force_safe:
        warnings.warn(f"megakernel: {len(misplaced)} WGs not on XCD blockIdx % 8 "
                      f"(first {misplaced[:8]}); using the per-WG-release MK_PLACEMENT_SAFE build")
        hip.hipModuleUnload(module)
        module, func = load(flags + ["-DMK_PLACEMENT_SAFE"])
        placement_safe = True

    bf16 = torch.bfloat16
    scratch = {
        "x": torch.empty(2048, dtype=bf16, device=device),
        "qkv": torch.empty(5120, dtype=bf16, device=device),
        "attn": torch.empty(4096, dtype=bf16, device=device),
        "router": torch.empty(8 * 128, dtype=torch.float32, device=device),  # one 128-logit slot per WG group
        "hbuf": torch.empty(8 * 768, dtype=bf16, device=device),
        "part_val": torch.empty(grid, dtype=torch.float32, device=device),
        "part_idx": torch.empty(grid, dtype=torch.int32, device=device),
        "bar": torch.zeros(BAR_WORDS, dtype=torch.int32, device=device),  # see _check_grid
        "rope": _rope_row(p["context"], p["head_dim"], 1e6).to(device),
        # tagged B -> C / E -> F handoffs: 8 replicas of 1536 / 2048 8-byte words,
        # zeroed (tag 0 never current); the epoch lives in bar[BAR_EP]
        "attn_ll": torch.zeros(8 * 1536, dtype=torch.int64, device=device),
        "hbuf_ll": torch.zeros(8 * 2048, dtype=torch.int64, device=device),
        "qkv_ll": torch.zeros(8 * 2048, dtype=torch.int64, device=device),  # tagged A -> B
        "xc_ll": torch.zeros(8 * 768, dtype=torch.int64, device=device),  # tagged C -> D (x)
        "xf_ll": torch.zeros(8 * 768, dtype=torch.int64, device=device),  # tagged F -> A (x)
        "router_ll": torch.zeros(8 * 128, dtype=torch.int64, device=device),  # tagged D -> E (logits)
    }
    torch.cuda.synchronize(device)
    launch = hip.hipModuleLaunchKernel
    launch.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                       ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    params = TimelineParams() if timeline else Params()
    for name, tensor in scratch.items():
        setattr(params, name, tensor.data_ptr())
    stamps = None
    if timeline:
        phases = 6 * layers_default + 1
        stamps = torch.zeros(TIMELINE_HDR + 2 * grid + phases * grid * 2, dtype=torch.int64,
                             device=device)
        params.stamps = stamps.data_ptr()
        params.seq = 0
    kernel_args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(params), ctypes.c_void_p))

    def run(inputs: dict) -> dict:
        layers = inputs["wq"].shape[0] if "wq" in inputs else layers_default
        for name in INPUT_NAMES:
            t = inputs[name]
            if not t.is_contiguous() or t.device != device:
                raise ValueError(f"{name} must be a contiguous tensor on {device}")
            setattr(params, name, t.data_ptr())
        out = {
            "logits": torch.empty(151936, dtype=torch.float32, device=device),
            "next_token": torch.empty((), dtype=torch.int64, device=device),
            "k_write": torch.empty(layers, 4, 128, dtype=bf16, device=device),
            "v_write": torch.empty(layers, 4, 128, dtype=bf16, device=device),
        }
        for name, tensor in out.items():
            setattr(params, name, tensor.data_ptr())
        params.nlayers = layers
        if timeline:
            if layers > layers_default:
                raise ValueError("timeline buffer sized for the case's layer count")
            params.seq += 1
        stream = torch.cuda.current_stream(device).cuda_stream
        _check(launch(func, grid, 1, 1, NTHREADS, 1, 1, 0, stream, kernel_args, None),
               "hipModuleLaunchKernel")
        return out

    run._keepalive = (hip, module, scratch, params, kernel_args, stamps)  # type: ignore[attr-defined]
    run._placement = {"safe": placement_safe, "misplaced": misplaced}  # type: ignore[attr-defined]
    if timeline:
        run._timeline = {"stamps": stamps, "grid": grid, "params": params,  # type: ignore[attr-defined]
                         "header": TIMELINE_HDR}
    return run
