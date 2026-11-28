"""Count dynamo graph breaks in a case's single-device reference, on the chip.

    PYTHONPATH=/harness python graph_breaks.py <case-id>

Prints graphs, breaks, op count and the distinct break reasons (used to find the host
syncs behind the CSM, MoE and spec-target compile results)."""
import sys, json, torch, torch._dynamo
from dataclasses import replace
from megabench.cases import select_cases
from megabench.tasks.workloads import make_inputs, reference
case = select_cases("all", [sys.argv[1]])[0]
single = replace(case, gpus=1, tp=1, backend="cuda")
values = {k: v.to("neuron") for k, v in make_inputs(single, 1, device="cpu").items()}
ex = torch._dynamo.explain(lambda v: reference(single, v))(values)
reasons = {}
for b in ex.break_reasons:
    key = str(b.reason)[:160]
    reasons[key] = reasons.get(key, 0) + 1
print(json.dumps({"case": case.id, "graphs": ex.graph_count, "breaks": ex.graph_break_count,
                  "ops": ex.op_count, "reasons": reasons}))
