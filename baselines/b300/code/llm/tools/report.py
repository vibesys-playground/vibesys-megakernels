#!/usr/bin/env python3
"""report.py -> prints markdown tables from /root/bl/results/*/llm-*.jsonl and /root/bl/llm/micro.jsonl"""
import glob, json, os, re, sys

CASES = ["dense-step-qwen3-06b-b1-s128", "moe-step-qwen3-30b-a3b-b1-s128",
         "quant-step-gemma3-4b-w8-b1-s128", "quant-step-gemma3-4b-w4-b1-s128",
         "spec-target-step-llama31-8b-k4"]


def load_sub(path):
    K, mode, pdl = {}, "?", False
    try:
        src = open(path).read()
        K = eval(re.search(r"^K = (.*)$", src, re.M).group(1))
        mode = eval(re.search(r"^MODE = (.*)$", src, re.M).group(1))
        pdl = eval(re.search(r"^PDL = (.*)$", src, re.M).group(1))
    except Exception:
        pass
    return K, mode, pdl


def kernels(K, case):
    if K.get("builder"):
        return "harness megabench.baselines builder"
    parts = []
    if "quant" in case:
        parts.append(f"quant={K.get('quant', 'dequant')}")
    if "moe" in case:
        parts.append(f"moe={K.get('moe', 'gather')}")
    parts.append(f"attn={K.get('attn', 'ref')}")
    parts.append(f"gemv={K.get('gemv', 'cublas')}" + ("+fusedQKV/GU" if K.get("fuse") else ""))
    parts.append(f"norm={K.get('norm', 'ref')}")
    return ", ".join(parts)


def prepacked(K):
    return "yes" if K.get("gemv") == "fused" or K.get("fuse") or K.get("quant") in ("int8pack", "int4pack") or "fi-cutlass" in str(K.get("moe", "")) else "no"


rows_all = {}
for case in CASES:
    rows = []
    for f in sorted(glob.glob(f"/root/bl/results/{case}/llm-*.jsonl")):
        name = os.path.basename(f)[4:-6]
        try:
            d = json.loads(open(f).readline())
        except Exception:
            d = {}
        sub = d.get("submission") or f"/root/bl/llm/subs/?/{name}/submission.py"
        K, mode, pdl = load_sub(sub)
        corr = d.get("correctness", {}).get("status", "?")
        p50 = d.get("candidate_timing", {}).get("cuda_event_p50_ms")
        ref = d.get("reference_timing", {}).get("cuda_event_p50_ms")
        la = d.get("launch_audit", {}).get("gpu_kernel_count")
        err = str(d.get("error", "") or d.get("reason", "") or d.get("correctness", {}).get("error", "") or "")[:160].replace("|", "/").replace("\n", " ")
        if not d:
            log = f[:-6] + ".log"
            try:
                tail = open(log).read()[-3000:]
                m = re.findall(r"(\w+Error[^\n]*)", tail)
                err = (m[-1] if m else "no result")[:160].replace("|", "/")
            except Exception:
                err = "no result"
        rows.append(dict(name=name, kernels=kernels(K, case), mode=mode, pdl=pdl, prepacked=prepacked(K),
                         corr=corr, p50=p50, ref=ref, launches=la, err=err, sub=sub, K=K))
    rows_all[case] = rows

out = ["# LLM decode baselines (area `llm`)", ""]
for case, rows in rows_all.items():
    out += [f"## {case}", "", "| variant | kernels per op slot | mode | PDL | prepacked | correctness | p50 ms | launches | eager ref ms | notes |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["corr"] != "pass", r["p50"] or 1e9)):
        p = f"{r['p50']:.3f}" if r["p50"] else "-"
        rf = f"{r['ref']:.2f}" if r["ref"] else "-"
        out.append(f"| {r['name']} | {r['kernels']} | {r['mode']} | {r['pdl']} | {r['prepacked']} | {r['corr']} | {p} | {r['launches']} | {rf} | {r['err']} |")
    out.append("")
json.dump(rows_all, open("/root/bl/llm/e2e_rows.json", "w"), indent=1, default=str)

# quick mode-matrix results (tools/quick.py; one correctness trial on seed 1234, 20 timed reps)
qrows = []
for f in sorted(glob.glob("/root/bl/llm/logs/mm-*.log") + glob.glob("/root/bl/llm/logs/q-*.log")):
    for line in open(f):
        m = re.match(r"^(\w+) K=(\{.*?\}) mode=(\S+) pdl=(\d): (.*)$", line.strip())
        if not m:
            continue
        cs, K, mode, pdl, rest = m.groups()
        st = rest.split(" p50=")[0][:200].replace("|", "/")
        p50 = re.search(r"p50=([\d.]+)", rest)
        qrows.append((cs, json.loads(K), mode, pdl == "1", st, float(p50.group(1)) if p50 else None))
if qrows:
    out += ["## Mode matrix (quick screen: tools/quick.py, 1 correctness trial vs reference+FP32 oracle band, 20 timed reps; provisional)", ""]
    for cs in ["dense", "moe", "w8", "w4", "spec"]:
        rs = [r for r in qrows if r[0] == cs]
        if not rs:
            continue
        case = {"dense": CASES[0], "moe": CASES[1], "w8": CASES[2], "w4": CASES[3], "spec": CASES[4]}[cs]
        out += [f"### {case}", "", "| kernels per op slot | mode | PDL | prepacked | correctness | p50 ms |", "|---|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda r: (not r[4].startswith("PASS"), r[5] or 1e9)):
            out.append(f"| {kernels(r[1], case)} | {r[2]} | {r[3]} | {prepacked(r[1])} | {r[4]} | {r[5] if r[5] else '-'} |")
        out.append("")

if os.path.exists("/root/bl/llm/micro.jsonl"):
    out += ["## Op-level microbenchmarks", "",
            "Per-layer weights cycled over all layers in one CUDA graph (HBM-resident, not L2); time = graph replay / layers. eager_us = host-launched per-call time. Errors vs FP32 computation of the same op on layer 0.", ""]
    recs = []
    for l in open("/root/bl/llm/micro.jsonl"):
        if l.startswith("{"):
            try:
                recs.append(json.loads(l))
            except Exception:
                pass
    secs = []
    for r in recs:
        if r.get("section") not in secs:
            secs.append(r.get("section"))
    for s in secs:
        out += [f"### {s}", "", "| slot | shape | backend | graph us | eager us | max abs err | rel L2 err | note |", "|---|---|---|---|---|---|---|---|"]
        for r in recs:
            if r.get("section") != s:
                continue
            if "error" in r:
                out.append(f"| {r.get('slot','')} | {r.get('shape','')} | {r.get('backend','')} | FAIL | | | | {r['error'][:150].replace('|','/')} |")
            else:
                out.append(f"| {r['slot']} | {r['shape']} | {r['backend']} | {r['graph_us']:.2f} | {r['eager_us']:.1f} | {r.get('max_abs_err', float('nan')):.2e} | {r.get('rel_l2_err', float('nan')):.2e} | {r.get('note','')} |")
        out.append("")
print("\n".join(out))
