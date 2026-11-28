import json, sys
for p in sys.argv[1:]:
    d = json.loads(open(p).readline())
    print("##", p.split("/")[-1], d.get("status"), "err:", d.get("error", "")[:300])
    c = d.get("correctness", {})
    for t in c.get("trials", []):
        o = t["outputs"]
        fl = {k: (round(v["vs_bf16_reference"]["max_abs"], 4), round(v["vs_bf16_reference"]["rel_l2"], 4), round(v["vs_fp32_oracle"]["rel_l2"], 4), round(v["vs_bf16_reference"]["out_of_tol_frac"], 3)) for k, v in o.items() if "vs_bf16_reference" in v}
        it = {k: (v["unmatched_elements"], v["got"][:5], v["want"][:5]) for k, v in o.items() if "unmatched_elements" in v}
        print(" ", t["scenario"], "relaxed", t.get("pass_relaxed"), "strict", t.get("strict_megabench_band", "")[:120], "\n    float(maxabs,relL2ref,relL2oracle,ootfrac):", fl, "\n    int:", it, t.get("failures"))
    for k in ("candidate_timing", "reference_timing", "mpk_graph_only_timing"):
        if k in d: print(" ", k, round(d[k]["cuda_event_p50_ms"], 4))
    if "launch_audit" in d: print("  launches", d["launch_audit"].get("gpu_kernel_count"))
