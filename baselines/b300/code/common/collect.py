#!/usr/bin/env python3
"""On the baseline VM: one row per scored variant in /root/bl/results (newest record per file)."""
import glob, json, os, sys
rows = []
for f in sorted(glob.glob("/root/bl/results/*/*.jsonl")):
    case = os.path.basename(os.path.dirname(f)); name = os.path.basename(f)[:-6]
    try:
        lines = [l for l in open(f) if l.strip()]
        d = json.loads(lines[-1])
    except Exception:
        continue
    corr = d.get("correctness", {}).get("status") if isinstance(d.get("correctness"), dict) else d.get("correctness")
    t = (d.get("candidate_timing") or {}).get("cuda_event_p50_ms")
    r = (d.get("reference_timing") or {}).get("cuda_event_p50_ms")
    reps = len((d.get("candidate_timing") or {}).get("cuda_event_ms", []) or []) or d.get("reps")
    la = (d.get("launch_audit") or {}).get("gpu_kernel_count")
    rows.append(dict(case=case, name=name, status=d.get("status"), correctness=corr, p50=t, ref=r,
                     launches=la, reps=reps, check=d.get("check"),
                     strict=d.get("strict_megabench_band"), relaxed=d.get("relaxed_5x_band")))
if "--json" in sys.argv:
    print(json.dumps(rows)); sys.exit()
for x in rows:
    p = f"{x['p50']:.3f}" if isinstance(x['p50'], (int, float)) else "-"
    print(f"{x['case'][:22]:22} {x['name'][:52]:52} {str(x['status'])[:14]:14} {str(x['correctness'])[:6]:6} {p:>8} L={x['launches']} n={x['reps']} {x['check'] or ''}")
