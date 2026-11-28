#!/usr/bin/env python3
"""Final quiet pass: rerun the finalists of every area, the stock eager/graph rows and the 8 agent
megakernels at REPS=20, one at a time, on the otherwise idle GPU. Writes final-<name> results."""
import glob, json, os, re, subprocess, sys, time

REPS = int(os.environ.get("REPS", "20"))
LOG = "/root/bl/logs/final.log"
jobs = []  # (case, name, kind, payload)
for area in ("mpk", "llm", "mm"):
    for x in json.load(open(f"/root/bl/{area}/final_candidates.json")):
        if area == "mm" and x["name"].endswith("fiops-eager"):
            continue  # pruned: stock eager and fiops-graph bracket it
        if x.get("check") == "relaxed" and x.get("rerun_cmd"):
            jobs.append((x["case"], x["name"], "cmd", x["rerun_cmd"]))
        else:
            jobs.append((x["case"], x["name"], "sub", x["submission"]))
# stock eager / graph rows of the llm cases (not in its finalist list)
for f in glob.glob("/root/bl/results/*/llm-stock-eager-pdl0.jsonl") + glob.glob("/root/bl/results/*/llm-stock-graph-pdl0.jsonl"):
    case = os.path.basename(os.path.dirname(f)); name = os.path.basename(f)[:-6]
    sub = re.search(r'"submission": "([^"]+)"', open(f).read())
    if sub and not any(j[0] == case and j[1] == name for j in jobs):
        jobs.append((case, name, "sub", sub.group(1)))
for sub in sorted(glob.glob("/root/bl/agent/*/submission.py")):
    case = sub.split("/")[-2]
    if case == "dense":
        continue
    jobs.append((case, "agent-dnc5h", "sub", sub))
order = {"agent-dnc5h": 0}
jobs.sort(key=lambda j: (j[0], order.get(j[1], 1)))
done = set()
if os.path.exists(LOG):
    done = {l.split()[2] + "/" + l.split()[3] for l in open(LOG) if l.startswith("DONE")}
with open(LOG, "a") as log:
    log.write(f"START {time.strftime('%FT%TZ', time.gmtime())} {len(jobs)} jobs reps={REPS}\n"); log.flush()
    for case, name, kind, payload in jobs:
        if f"{case}/final-{name}" in done:
            continue
        t0 = time.time()
        if kind == "sub":
            cmd = ["/root/bl/common/bl_eval.sh", case, payload, f"final-{name}", str(REPS), "3600"]
            out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        else:
            # the mpk agent's relaxed rerun command already runs at reps 20 and names its output *-r20
            out = subprocess.run(["bash", "-c", payload], capture_output=True, text=True).stdout.strip()[-300:]
        log.write(f"DONE {time.strftime('%FT%TZ', time.gmtime())} {case} final-{name} {time.time() - t0:.0f}s {kind} :: {out.splitlines()[-1] if out else ''}\n"); log.flush()
    log.write(f"FINAL_DONE {time.strftime('%FT%TZ', time.gmtime())}\n")
