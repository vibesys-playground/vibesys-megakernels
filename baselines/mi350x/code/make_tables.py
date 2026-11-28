#!/usr/bin/env python3
"""Tables for the per-layer kernel baselines on MI350X.

  make_tables.py RESULTS_DIR [README]   -> prints the markdown, or replaces the block between
                                           <!-- tables:start --> and <!-- tables:end --> in README

A variant's record is results/<case>/final-<name>.jsonl when the quiet final pass graded it,
else results/<case>/<name>.jsonl (exploration, run alongside other jobs on sibling slices).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


llm_variants = _load("llm_variants", os.path.join(HERE, "llm", "variants.py"))
mm_variants = _load("mm_variants", os.path.join(HERE, "mm", "variants.py"))

ORDER = [("dense", "dense-step-qwen3-06b-b1-s128"), ("moe", "moe-step-qwen3-30b-a3b-b1-s128"),
         ("quant-w8", "quant-step-gemma3-4b-w8-b1-s128"), ("quant-w4", "quant-step-gemma3-4b-w4-b1-s128"),
         ("spec", "spec-target-step-llama31-8b-k4"), ("csm", "tts-frame-step-csm-1b-b1-s128"),
         ("pi05", "vla-action-step-pi05-b1"), ("waypoint", "world-frame-step-waypoint15-1b-f128")]
MODE_TEXT = {
    "eager": "eager", "graph": "HIP graph",
    "compile:reduce-overhead": "compile reduce-overhead", "compile:max-autotune": "compile max-autotune",
    "compile:max-autotune-no-cudagraphs": "compile max-autotune-no-cudagraphs",
    "compile:max-autotune-no-cudagraphs+graph": "compile max-autotune-no-cudagraphs + HIP graph",
    "compile:default+graph": "compile default + HIP graph",
    "c-default": "compile default", "c-ro": "compile reduce-overhead", "c-ma": "compile max-autotune",
    "c-manc": "compile max-autotune-no-cudagraphs", "c-default+graph": "compile default + HIP graph",
    "c-manc+graph": "compile max-autotune-no-cudagraphs + HIP graph", "agent": "agent megakernel (one launch)",
}
ATTN = {"sdpa-auto": "SDPA default dispatch", "sdpa-default": "SDPA default dispatch",
        "sdpa-efficient": "SDPA mem-efficient", "sdpa-flash": "SDPA flash", "sdpa-math": "SDPA math",
        "aiter": "AITER CK flash attention", "ck": "AITER CK flash attention",
        "aiter-tri": "AITER Triton MHA", "fa2-tri": "flash-attn 2.8.3 (Triton AMD)", "ref": "reference"}


def llm_kernels(K: dict) -> str:
    if K.get("builder"):
        return "megabench.baselines capture-safe builder (harness)"
    parts = [f"attn: {ATTN.get(K.get('attn', 'ref'), K.get('attn'))}"]
    g = K.get("gemv", "blas")
    parts.append("GEMV: " + {"blas": "hipBLASLt", "aiter-tgemm": "AITER tgemm", "aiter-tri": "AITER Triton"}[g]
                 + (" (fused QKV, gate/up)" if K.get("fuse") else ""))
    if K.get("norm") == "aiter":
        parts.append("norm: AITER CK rms_norm")
    if "moe" in K:
        parts.append("experts: " + {"triton": "Triton in-place top-k GEMV", "aiter": "AITER fused_moe (CK 2-stage, shuffled)",
                                    "gather": "gather + bmm", "grouped_mm": "torch._grouped_mm"}[K["moe"]])
    if "quant" in K:
        parts.append("quant GEMV: " + {"dequant": "dequant + hipBLASLt", "triton": "Triton W8/W4 GEMV",
                                        "harness": "harness Triton W8A16", "int8pack": "torch._weight_int8pack_mm",
                                        "int4pack": "torch._weight_int4pack_mm"}[K["quant"]])
    if K.get("inductor"):
        parts.append("inductor: " + ", ".join(f"{k}={v}" for k, v in K["inductor"].items()))
    return "; ".join(parts)


def variants_of(case):
    out = {}
    for name, (short, K, mode) in llm_variants.V.items():
        if llm_variants.CASES[short] == case:
            out[name] = (MODE_TEXT[mode], llm_kernels(K))
    for name, (c, cfg, kern) in mm_variants.V.items():
        if c == case:
            out[name] = (MODE_TEXT[cfg.get("mode", "eager")], kern)
    out["agent-dnc5h"] = (MODE_TEXT["agent"], "see the experiment directory")
    return out


def load(path):
    try:
        return json.loads(open(path).readline())
    except Exception:
        return None


def row_of(results, case, name):
    final = os.path.join(results, case, f"final-{name}.jsonl")
    explo = os.path.join(results, case, f"{name}.jsonl")
    path, tag = (final, "final") if os.path.exists(final) else (explo, "explore")
    rec = load(path) if os.path.exists(path) else None
    if rec is None:
        return None
    ok = rec.get("correctness", {}).get("status") == "pass"
    reason = rec.get("reason") or rec.get("status")
    t = rec.get("candidate_timing", {})
    return {"name": name, "ok": ok, "p50": t.get("cuda_event_p50_ms") if ok else None,
            "ref": rec.get("reference_timing", {}).get("cuda_event_p50_ms"),
            "launches": rec.get("launch_audit", {}).get("gpu_kernel_count"),
            "tag": tag, "path": os.path.relpath(path, results), "reason": str(reason or "")}


def tables(results):
    out, summary = [], []
    summary.append("| Case | Agent (Claude Code Opus 5.5 + VibeSys DnC, 5 h) | Best valid baseline | its variant | its mode | "
                   "Stock PyTorch eager → HIP graph | Agent vs best baseline |")
    summary.append("|---|---|---|---|---|---|---|")
    for short, case in ORDER:
        vs = variants_of(case)
        rows = [r for r in (row_of(results, case, n) for n in vs) if r]
        rows.sort(key=lambda r: (r["tag"] != "final", r["p50"] is None, r["p50"] or 0))
        out.append(f"\n### {short} (`{case}`)\n")
        out.append("| Variant | Mode | Kernels | Check | p50 ms | Launches | Run |")
        out.append("|---|---|---|---|---|---|---|")
        for r in rows:
            mode, kern = vs[r["name"]]
            check = "pass" if r["ok"] else "FAIL (" + r["reason"].split(":")[0][:40] + ")"
            p50 = f"{r['p50']:.3f}" if r["p50"] else "–"
            la = r["launches"] if r["ok"] and r["launches"] else ("–" if not r["ok"] else "0 (graph replay)")
            out.append(f"| [`{r['name']}`](results/{r['path']}) | {mode} | {kern} | {check} | {p50} | {la} | "
                       f"{'final pass' if r['tag'] == 'final' else 'exploration'} |")
        agent = next((r for r in rows if r["name"] == "agent-dnc5h" and r["ok"]), None)
        base = [r for r in rows if r["ok"] and r["name"] != "agent-dnc5h" and r["tag"] == "final"]
        best = base[0] if base else None
        se = next((r for r in rows if r["name"].endswith("stock-eager")), None)
        sg = next((r for r in rows if r["name"].endswith("stock-graph")), None)
        fmt = lambda r: f"{r['p50']:.3f}" if r and r["p50"] else "FAIL"
        st = f"{fmt(se)} → {fmt(sg)}"
        if best:
            summary.append(f"| {short} | **{agent['p50']:.3f}** | **{best['p50']:.3f}** | `{best['name']}` | "
                           f"{vs[best['name']][0]} | {st} | "
                           f"{best['p50'] / agent['p50']:.2f}x |" if agent else
                           f"| {short} | – | **{best['p50']:.3f}** | `{best['name']}` | {vs[best['name']][0]} | {st} | – |")
    return "\n".join(["## Summary\n", *summary, "\n## All variants", *out])


if __name__ == "__main__":
    text = tables(sys.argv[1])
    if len(sys.argv) > 2:
        readme = open(sys.argv[2]).read()
        a, b = readme.index("<!-- tables:start -->"), readme.index("<!-- tables:end -->")
        open(sys.argv[2], "w").write(readme[:a] + "<!-- tables:start -->\n" + text + "\n\n" + readme[b:])
    else:
        print(text)
