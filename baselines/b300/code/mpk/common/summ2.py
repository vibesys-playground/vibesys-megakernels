import json, sys
for p in sys.argv[1:]:
    d = json.loads(open(p).readline())
    print("##", p.split("/")[-1], d["status"], d.get("check"), d.get("error", "")[:200])
    print("  p50", round(d.get("candidate_timing", {}).get("cuda_event_p50_ms", -1), 4), "ref", round(d.get("reference_timing", {}).get("cuda_event_p50_ms", -1), 3),
          "graph", round(d.get("mpk_graph_only_timing", {}).get("cuda_event_p50_ms", -1), 4), "launches", d.get("launch_audit", {}).get("gpu_kernel_count"))
    for t in d.get("correctness", {}).get("trials", []):
        fl = {k: (round(v["vs_bf16_reference"]["max_abs"], 3), round(v["vs_bf16_reference"]["rel_l2"], 3), round(v["vs_fp32_oracle"]["rel_l2"], 3)) for k, v in t["outputs"].items() if "vs_bf16_reference" in v}
        print("  ", t["scenario"], "| strict:", t["strict_megabench_band"][:70], "| 5x:", t["relaxed_5x_band"][:150], "| offtop:", [(g["row"], round(g["gap_over_band"], 3)) for g in t["off_top_picks"]], "|", fl)
