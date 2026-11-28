#!/usr/bin/env python3
"""Build the tables in baselines/README.md from baselines/results/*/*.jsonl.

Every result file is one `megabench evaluate` record (or, for MPK under the loose check, the
mpk agent's relaxed_eval record, which times the same way). A record counts as a valid baseline
when its correctness status is `pass` (MegaBench's own check, the one the agents were graded by).
Records from the final quiet pass (`final-*`, MPK `*-r20`, REPS=20) supersede the exploration
runs (REPS=5) of the same variant.
    make_tables.py BASELINES_DIR
"""
import glob, json, os, re, sys

B = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(__file__))
CASES = ["dense-step-qwen3-06b-b1-s128", "moe-step-qwen3-30b-a3b-b1-s128", "quant-step-gemma3-4b-w8-b1-s128",
         "quant-step-gemma3-4b-w4-b1-s128", "spec-target-step-llama31-8b-k4", "tts-frame-step-csm-1b-b1-s128",
         "vla-action-step-pi05-b1", "world-frame-step-waypoint15-1b-f128"]
SHORT = {c: s for c, s in zip(CASES, ["dense", "moe", "quant-w8", "quant-w4", "spec", "csm", "pi05", "waypoint"])}
GRADED_AGENT = {"dense": 0.487, "moe": 1.896, "quant-w8": 1.492, "quant-w4": 1.284, "spec": 3.583,
                "csm": 3.081, "pi05": 8.096, "waypoint": 19.142}

meta = {}
for area in ("llm", "mm", "mpk"):
    p = os.path.join(B, "code", area, "final_candidates.json")
    if os.path.exists(p):
        for x in json.load(open(p)):
            meta[(x["case"], x["name"])] = x | {"area": area}


def base_name(name):
    n = re.sub(r"^final-", "", name)
    return re.sub(r"-r20$", "", n)


def load(case):
    out = {}
    for f in sorted(glob.glob(os.path.join(B, "results", case, "*.jsonl"))):
        name = os.path.basename(f)[:-6]
        if "tokeneq" in name:
            continue
        try:
            d = json.loads([l for l in open(f) if l.strip()][-1])
        except Exception:
            continue
        if "relaxed_gate" in d:  # superseded token-equality gate (replaced by the 5x-band loose check)
            continue
        final = name.startswith("final-") or name.endswith("-r20")
        bn = base_name(name)
        ct = d.get("candidate_timing") or {}
        corr = d.get("correctness")
        corr = corr.get("status") if isinstance(corr, dict) else corr
        row = dict(name=bn, file=os.path.relpath(f, B), final=final, status=d.get("status"), correctness=corr,
                   p50=ct.get("cuda_event_p50_ms"), ref=(d.get("reference_timing") or {}).get("cuda_event_p50_ms"),
                   launches=(d.get("launch_audit") or {}).get("gpu_kernel_count") or d.get("launches"),
                   reps=len(ct.get("cuda_event_ms") or []) or d.get("reps"), check=d.get("check"),
                   strict=d.get("strict_megabench_band"), relaxed=d.get("relaxed_5x_band"))
        if bn not in out or final or not out[bn]["final"]:
            if not (bn in out and out[bn]["final"] and not final):
                out[bn] = row
    return out


def kind(row, case):
    n = row["name"]
    if n.startswith("agent"):
        return "agent"
    if n.startswith("mpk"):
        return "mpk"
    return "lib"


def valid(row):
    return row["correctness"] == "pass" and isinstance(row["p50"], (int, float))


def mpk_verdict(row):
    st = row["status"] or ""
    if st.startswith("pass_strict"):
        return "strict"
    if st.startswith("pass_relaxed"):
        return "loose"
    if st == "non_megakernel" and row["correctness"] == "pass":
        return "strict"
    return "fail"


MODES = {"c-manc": "compile max-autotune-no-cudagraphs", "c-ro": "compile reduce-overhead",
         "c-ma": "compile max-autotune", "c-default": "compile default"}


def norm_mode(m):
    m = (m or "").replace("compile:", "compile ")
    for k, v in MODES.items():
        if m == k or m.startswith(k + "+"):
            m = v + m[len(k):]
    m = m.replace("+graph", " + CUDA graph")
    return "CUDA graph" if m == "graph" else m


def fmt(v, d=3):
    return f"{v:.{d}f}" if isinstance(v, (int, float)) else "–"


def describe(case, row):
    m = meta.get((case, row["name"])) or {}
    k = m.get("kernels")
    if isinstance(k, dict):
        k = ", ".join(f"{a}: {b}" for a, b in k.items())
    mode = m.get("mode") or ""
    n = row["name"]
    pdl = m.get("pdl")
    if n.startswith("mpk"):
        mode = "MPK persistent kernel"
    if not mode:  # rows without finalist metadata: read the variant name
        for tag, md in (("-cmancg", "compile max-autotune-no-cudagraphs+graph"), ("-cro", "compile reduce-overhead"),
                        ("-cma", "compile max-autotune"), ("-eager", "eager"), ("-graph", "graph")):
            if tag in n:
                mode = md
                break
        if pdl is None and re.search(r"pdl([01])", n):
            pdl = re.search(r"pdl([01])", n).group(1) == "1"
    if not k:
        if "stock" in n:
            k = "stock PyTorch: SDPA + cuBLAS + eager ops"
        elif "harness" in n:
            k = "megabench.baselines capture-safe builder (harness)"
    return norm_mode(mode), pdl, (k or ""), m.get("prepacked")


lines_summary = ["| Case | Agent (Claude Code Opus 5.5 + VibeSys DnC, 5 h) | Best valid baseline | its mode | MPK | Stock PyTorch eager → CUDA graph | Agent vs best baseline |",
                 "|---|---|---|---|---|---|---|"]
detail = []
any_prov = False
for case in CASES:
    rows = load(case)
    if not rows:
        continue
    s = SHORT[case]
    agent = next((r for r in rows.values() if r["name"].startswith("agent")), None)
    agent_p50 = agent["p50"] if agent and valid(agent) else None
    agent_txt = f"**{fmt(agent_p50)}**" if agent_p50 else f"{GRADED_AGENT[s]:.3f} (grade)"
    libs = [r for r in rows.values() if kind(r, case) == "lib" and valid(r)]
    best = min(libs, key=lambda r: r["p50"]) if libs else None
    mpks = [r for r in rows.values() if kind(r, case) == "mpk" and isinstance(r["p50"], (int, float))]
    mpk_strict = [r for r in mpks if mpk_verdict(r) == "strict"]
    mpk_loose = [r for r in mpks if mpk_verdict(r) == "loose"]
    ms = min(mpk_strict, key=lambda r: r["p50"]) if mpk_strict else None
    ml = min(mpk_loose, key=lambda r: r["p50"]) if mpk_loose else None
    stock_e = next((r for n, r in rows.items() if "stock-eager" in n and valid(r)), None)
    stock_g = next((r for n, r in rows.items() if "stock-graph" in n), None)
    mode = describe(case, best)[0] if best else ""
    pdl = describe(case, best)[1] if best else None
    if best and not best["final"]:
        any_prov = True
    ratio = f"{best['p50'] / (agent_p50 or GRADED_AGENT[s]):.2f}x" if best else "–"
    parts = []
    if ms:
        parts.append(f"{fmt(ms['p50'])} (strict)")
    if ml and (not ms or ml["p50"] < ms["p50"]):
        parts.append(f"{fmt(ml['p50'])} (loose)")
    mpk_txt = "cannot express" if not mpks else (" / ".join(parts) or "fails check")
    lines_summary.append(
        f"| {s} | {agent_txt} | **{fmt(best['p50']) if best else '–'}**{'' if not best or best['final'] else ' *'} | "
        f"{mode}{' + PDL' if pdl else ''} | {mpk_txt} | {fmt(stock_e['p50']) if stock_e else '–'} → "
        f"{fmt(stock_g['p50']) if stock_g and valid(stock_g) else ('fails check' if stock_g else '–')} | {ratio} |")
    detail.append(f"### {s} (`{case}`)\n")
    detail.append("| Variant | Mode | PDL | Kernels | Check | p50 ms | Launches | Reps |")
    detail.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(rows.values(), key=lambda r: (not valid(r) and kind(r, case) != "mpk", r["p50"] if isinstance(r["p50"], (int, float)) else 1e9)):
        mode, pdl, kern, _ = describe(case, r)
        chk = mpk_verdict(r) if kind(r, case) == "mpk" else ("pass" if valid(r) else f"FAIL ({r['correctness'] or r['status']})")
        if kind(r, case) == "agent":
            mode, kern = "agent megakernel (one launch)", "see the experiment directory"
        detail.append(f"| [`{r['name']}`]({r['file']}) | {mode} | {'on' if pdl else ('off' if pdl is False else '')} | "
                      f"{kern[:160]} | {chk} | {fmt(r['p50'])} | {r['launches'] or '–'} | {r['reps'] or '–'} |")
    detail.append("")

readme = os.path.join(B, "README.md")
text = open(readme).read()
block = "\n".join(lines_summary) + ("\n\n\\* provisional (REPS=5 exploration run, three agents sharing the GPU); the quiet REPS=20 rerun replaces it." if any_prov else "") \
    + "\n\n## All variants\n\n" + "\n".join(detail)
start, end = "<!-- tables:start -->", "<!-- tables:end -->"
head, rest = text.split(start, 1)
_, tail = rest.split(end, 1)
open(readme, "w").write(head + start + "\n" + block + "\n" + end + tail)
print("tables written")
