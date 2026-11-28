#!/usr/bin/env python3
"""Per-op microbenchmark tables from results/micro (LLM: tools/micro.py, mm: lib/opbench.py).

  op_tables.py RESULTS_DIR   -> markdown: one row per op slot, one column per backend (us per call
                                inside a HIP graph; "!" = rel. L2 error above 5%, "ERR" = failed)
"""
import json
import os
import sys

R = os.path.join(sys.argv[1], "micro")


def llm(name, title, moe_from=None):
    rows, cols = {}, []
    files = [name] + ([moe_from] if moe_from else [])
    for f in files:
        for line in open(os.path.join(R, f + ".jsonl")):
            r = json.loads(line)
            if "slot" not in r:
                continue
            if moe_from and f == name and r["section"] == "moe":
                continue  # superseded by the rerun with shuffled AITER weights
            key = (r["section"], r["slot"], str(r.get("shape")))
            b = r["backend"]
            if b not in cols:
                cols.append(b)
            if "error" in r:
                v = "ERR"
            else:
                e = r.get("rel_l2_err")
                v = f"{r['graph_us']:.1f}" + ("!" if e is not None and e > 0.05 else "")
            rows.setdefault(key, {})[b] = v
    out = [f"\n#### {title}\n"]
    groups = {}
    for (sec, slot, shape), vals in rows.items():
        groups.setdefault(sec, []).append((slot, shape, vals))
    for sec, items in groups.items():
        bs = [b for b in cols if any(b in v for _, _, v in items)]
        out.append(f"| {sec} | shape | " + " | ".join(f"`{b}`" for b in bs) + " |")
        out.append("|---|---|" + "---|" * len(bs))
        for slot, shape, vals in items:
            nums = {b: float(v.rstrip("!")) for b, v in vals.items() if v not in ("ERR",) and not v.endswith("!")}
            best = min(nums, key=nums.get) if nums else None
            cells = [(f"**{vals[b]}**" if b == best else vals.get(b, "")) for b in bs]
            out.append(f"| {slot} | {shape} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def mm(name, title):
    items = [json.loads(l) for l in open(os.path.join(R, name + ".jsonl")) if l.startswith("{")]
    out = [f"\n#### {title}\n", "| slot | backends (us per call in a HIP graph; best in bold) |", "|---|---|"]
    slots = {}
    for r in items:
        slots.setdefault(r["slot"], []).append(r)
    for slot, rs in slots.items():
        ok = [r for r in rs if r.get("us")]
        best = min(ok, key=lambda r: r["us"])["backend"] if ok else None
        cells = []
        for r in rs:
            v = f"{r['us']}" if r.get("us") else "ERR"
            cells.append(f"**`{r['backend']}` {v}**" if r["backend"] == best else f"`{r['backend']}` {v}")
        out.append(f"| {slot} | " + ", ".join(cells) + " |")
    return "\n".join(out)


print(llm("dense", "dense (Qwen3-0.6B)"))
print(llm("moe", "MoE (Qwen3-30B-A3B)", moe_from="moe2"))
print(llm("w8", "quant W8 (Gemma3-4B)"))
print(llm("w4", "quant W4 (Gemma3-4B)"))
print(llm("spec", "spec-target (Llama-3.1-8B, 5 rows)"))
print(mm("opbench-csm", "CSM-1B"))
print(mm("opbench-pi05", "pi0.5"))
print(mm("opbench-wp", "Waypoint-1.5-1B"))
