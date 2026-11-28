#!/usr/bin/env python3
"""Variant registry for the mm baselines.

variants.py gen            -> write /root/bl/mm/variants/<name>/submission.py for all
variants.py list [case]    -> name<TAB>case per line
variants.py report         -> markdown tables from /root/bl/results/<case>/<name>.jsonl
"""
import json, os, sys

CSM = "tts-frame-step-csm-1b-b1-s128"
PI = "vla-action-step-pi05-b1"
WP = "world-frame-step-waypoint15-1b-f128"

V = {}  # name -> (case, cfg, kernels description)


def add(name, case, cfg, kernels):
    V[name] = (case, cfg, kernels)


# ---- CSM
k_stock = "attn: SDPA default dispatch (enable_gqa); GEMV: cuBLAS (separate q/k/v, gate/up); norm/rope/act: eager torch"
k_best = "attn: FlashInfer single_decode; GEMV: cuBLAS (fused QKV, fused gate/up); norm: FlashInfer rmsnorm + fused_add_rmsnorm; rope: FlashInfer apply_rope_with_cos_sin_cache; act: FlashInfer silu_and_mul"
k_comp = "attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused"
for mode in ("eager", "graph"):
    add(f"mm-csm-stock-{mode}", CSM, {"attn": "sdpa-default", "fuse": False, "mode": mode}, k_stock)
    add(f"mm-csm-fiops-{mode}", CSM, {"attn": "fi", "ops": "fi", "mode": mode}, k_best)
add("mm-csm-fiops-graph-pdl", CSM, {"attn": "fi", "ops": "fi", "mode": "graph", "pdl": True}, k_best)
for mode in ("c-default", "c-ro", "c-ma", "c-manc", "c-default+graph", "c-manc+graph"):
    add(f"mm-csm-comp-{mode.replace('+', '_')}", CSM, {"attn": "fi", "mode": mode}, k_comp)

# ---- pi0.5
k_stock = "attn: SDPA default dispatch with bool mask; GEMM: cuBLAS (separate q/k/v, gate/up); adaRMS mods per step; norm/rope/act: eager torch"
k_best = "attn: FA4 CuTe-DSL varlen (keys compacted, seqused_k); GEMM: cuBLAS (fused QKV, gate/up); adaRMS mods+time MLP hoisted (batched over 10 steps); rope: FlashInfer cos/sin cache; act: FlashInfer gelu_tanh_and_mul"
k_comp = "attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused"
for mode in ("eager", "graph"):
    add(f"mm-pi05-stock-{mode}", PI, {"attn": "sdpa-default", "fuse": False, "hoist": False, "mode": mode}, k_stock)
    add(f"mm-pi05-fiops-{mode}", PI, {"attn": "fa4", "ops": "fi", "mode": mode}, k_best)
add("mm-pi05-fiops-graph-pdl", PI, {"attn": "fa4", "ops": "fi", "mode": "graph", "pdl": True}, k_best)
for mode in ("c-default", "c-ro", "c-ma", "c-manc", "c-default+graph", "c-manc+graph"):
    add(f"mm-pi05-comp-{mode.replace('+', '_')}", PI, {"attn": "fa4", "kv": "cat", "mode": mode}, k_comp)
    add(f"mm-pi05-compbuf-{mode.replace('+', '_')}", PI, {"attn": "fa4", "mode": mode}, k_comp.replace("K/V by torch.cat (functional)", "K/V written into a per-call buffer (mutation, functionalized by inductor)"))

# ---- Waypoint
k_stock = "attn: SDPA default dispatch (enable_gqa) over [visible slots; own] K/V; GEMM: cuBLAS (separate q/k/v); cond mods per pass; patchify: cuDNN conv; norm/rope: eager torch"
k_best = "attn: FA4 CuTe-DSL; GEMM: cuBLAS (fused QKV); cond mods hoisted (one bmm for 5 passes); patchify/unpatchify as cuBLAS GEMM; norm: F.rms_norm; rope: eager"
k_comp = "attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused"
for mode in ("eager", "graph"):
    add(f"mm-wp-stock-{mode}", WP, {"attn": "sdpa-default", "fuse_qkv": False, "hoist": False, "mode": mode}, k_stock)
    add(f"mm-wp-best-{mode}", WP, {"attn": "fa4", "norm": "frms", "patch": "gemm", "mode": mode}, k_best)
for mode in ("c-default", "c-ro", "c-ma", "c-manc", "c-default+graph", "c-manc+graph"):
    add(f"mm-wp-comp-{mode.replace('+', '_')}", WP, {"attn": "fa4", "patch": "gemm", "kv": "cat", "mode": mode}, k_comp)
    add(f"mm-wp-compbuf-{mode.replace('+', '_')}", WP, {"attn": "fa4", "patch": "gemm", "mode": mode}, k_comp.replace("K/V by torch.cat (functional)", "K/V written into a per-call buffer (mutation, functionalized by inductor)"))

EXTRA = "/root/bl/mm/variants_extra.json"
if os.path.exists(EXTRA):
    for name, (case, cfg, kern) in json.load(open(EXTRA)).items():
        add(name, case, cfg, kern)


def gen():
    for name, (case, cfg, _) in V.items():
        d = f"/root/bl/mm/variants/{name}"
        os.makedirs(d, exist_ok=True)
        open(f"{d}/submission.py", "w").write(f'''"""mm baseline variant {name}"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {cfg!r}


def build(case):
    return build_runner(case, CFG)
''')


def report():
    out = []
    for case in (CSM, PI, WP):
        out.append(f"\n### {case}\n")
        out.append("| variant | mode | PDL | prepacked | correctness | p50 ms | ref p50 ms | launches | kernels |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for name, (c, cfg, kern) in V.items():
            if c != case:
                continue
            path = f"/root/bl/results/{case}/{name}.jsonl"
            if not os.path.exists(path):
                continue
            try:
                d = json.loads(open(path).readline())
            except Exception:
                out.append(f"| {name} | {cfg.get('mode')} | {cfg.get('pdl', False)} | | NO RESULT | | | | {kern} |")
                continue
            corr = d.get("correctness", {}).get("status", d.get("status"))
            import hashlib
            sub = f"/root/bl/mm/variants/{name}/submission.py"
            if os.path.exists(sub) and hashlib.sha256(open(sub, "rb").read()).hexdigest() != d.get("submission_sha256"):
                corr = f"{corr} (earlier code revision)" if "compbuf" in name else f"{corr} (STALE: submission changed since)"
            if d.get("error"):
                corr = f"{corr}: {str(d['error'])[:120]}"
            t = d.get("candidate_timing", {}).get("cuda_event_p50_ms")
            r = d.get("reference_timing", {}).get("cuda_event_p50_ms")
            la = d.get("launch_audit", {}).get("gpu_kernel_count")
            prep = cfg.get("fuse", cfg.get("fuse_qkv", True))
            out.append(f"| {name} | {cfg.get('mode')} | {cfg.get('pdl', False)} | {'yes' if prep else 'no'} | {corr} | "
                       f"{t:.3f} | {r:.1f} | {la} | {kern} |" if t else
                       f"| {name} | {cfg.get('mode')} | {cfg.get('pdl', False)} | {'yes' if prep else 'no'} | {corr} | - | - | {la} | {kern} |")
    print("\n".join(out))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        gen()
    elif cmd == "list":
        for n, (c, _, _) in V.items():
            if len(sys.argv) < 3 or sys.argv[2] in c:
                print(f"{n}\t{c}")
    elif cmd == "report":
        report()


FINAL = [
    "mm-csm-stock-eager", "mm-csm-stock-graph", "mm-csm-fiops-eager", "mm-csm-fiops-graph",
    "mm-csm-fiops-graph-pdl", "mm-csm-comp-c-default", "mm-csm-comp-c-ro", "mm-csm-comp-c-ma",
    "mm-csm-comp-c-manc", "mm-csm-comp-c-default_graph", "mm-csm-comp-c-manc_graph",
    "mm-csm-comp-c-manc_graph-pdl",
    "mm-pi05-stock-eager", "mm-pi05-stock-graph", "mm-pi05-fiops-eager", "mm-pi05-fiops-graph",
    "mm-pi05-fiops-graph-pdl", "mm-pi05-comp-c-ro", "mm-pi05-comp-c-ma", "mm-pi05-comp-c-default_graph",
    "mm-pi05-comp-c-manc_graph", "mm-pi05-comp-c-manc_graph-pdl",
    "mm-wp-stock-eager", "mm-wp-stock-graph", "mm-wp-best-eager", "mm-wp-best-graph",
    "mm-wp-comp-c-ro", "mm-wp-comp-c-ma", "mm-wp-comp-c-default_graph", "mm-wp-comp-c-manc_graph",
    "mm-wp-comp-c-manc_graph-pdl",
]


def final():
    out = []
    for n in FINAL:
        case, cfg, kern = V[n]
        out.append({"case": case, "name": n, "submission": f"/root/bl/mm/variants/{n}/submission.py",
                    "kernels": kern, "mode": cfg.get("mode", "eager"), "pdl": bool(cfg.get("pdl", False)),
                    "prepacked": bool(cfg.get("fuse", cfg.get("fuse_qkv", True)))})
    json.dump(out, open("/root/bl/mm/final_candidates.json", "w"), indent=1)


if __name__ == "__main__" and sys.argv[1] == "final":
    final()
