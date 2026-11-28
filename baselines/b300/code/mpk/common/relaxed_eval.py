"""relaxed_eval.py CASE SUBMISSION NAME [REPS=20] [TRIALS=3]

MPK baseline grading under the user's RELAXED check (2026-11-26):
* correctness trials exactly like megabench.harness.correctness.check_trials
  (fresh make_inputs seeds; spec trials cycle eagle3_raw / accept_full / accept_one),
* gate: every integer output (next_token; spec accepted/committed counts and
  tokens, cache_length) equals the BF16 reference or the FP32 oracle, inputs are
  preserved (harness fingerprints), float outputs are finite, shapes/dtypes match;
* recorded, not gated: per float output max abs error, relative L2 error and
  out-of-tolerance fraction (case atol / rtol, bf16_rtol for BF16) vs the BF16
  reference and vs the FP32 oracle, plus the harness's own strict band verdict;
* timing exactly like `megabench evaluate`: harness _measure(candidate,
  perf_inputs, warmup=2, reps) on fresh make_inputs, the eager reference timed
  in the same process, then the harness launch audit.
Writes /root/bl/results/CASE/NAME.jsonl (+ prints a summary line)."""
import dataclasses
import importlib.util
import json
import secrets
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/root/bl/mpk/common")
import torch  # noqa: E402
from megabench.cases import select_cases  # noqa: E402
from megabench.harness.benchmark import _audit_launches, _measure  # noqa: E402
from megabench.harness.correctness import _compare, _near_greedy, input_fingerprints, mutated_inputs  # noqa: E402
from megabench.tasks.workloads import make_inputs, oracle, reference, regrade, set_trial_scenario  # noqa: E402

case_id, sub, name = sys.argv[1], sys.argv[2], sys.argv[3]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 20
trials = int(sys.argv[5]) if len(sys.argv) > 5 else 3
case = select_cases("all", [case_id])[0]
out_dir = Path("/root/bl/results") / case_id
out_dir.mkdir(parents=True, exist_ok=True)
rec = {"case": case.to_dict(), "submission": sub, "method": f"baseline-{name}",
       "timestamp_utc": datetime.now(timezone.utc).isoformat(), "gpu": torch.cuda.get_device_name(0),
       "checks": {"strict_megabench_band": "megabench.harness.correctness._compare (as bl_eval)",
                  "relaxed_5x_band": "inputs preserved, finite floats, shapes/dtypes; every greedy pick that decides "
                                     "the outputs equals the BF16 ref/FP32 oracle top or is within 5x MegaBench's "
                                     "_near_greedy band; spec accounting consistent with the picks; no float error limit"},
       "warmup": 2, "reps": reps}


case5 = dataclasses.replace(case, noise_factor=case.noise_factor * 5)


def row_gap(token, want_logits, exact_logits):
    """FP32-oracle gap between `token` and the top, relative to MegaBench's band margin (_near_greedy)."""
    ex = exact_logits.double()
    err = want_logits.double() - ex
    rtol = case.bf16_rtol if want_logits.dtype == torch.bfloat16 else case.rtol
    peak = case.noise_factor * float(err.abs().max()) + case.atol + rtol * float(ex.abs().max())
    margin = max(case.noise_factor * float(err.square().mean().sqrt()), peak)
    gap = float(ex.max() - ex[token])
    return {"oracle_gap": gap, "band_margin": margin, "gap_over_band": gap / margin}


def stats(got, want, rtol):
    g, w = got.float(), want.float()
    d = (g - w).abs()
    close = torch.isclose(g, w, atol=case.atol, rtol=rtol)
    return {"max_abs": float(d.max()), "rel_l2": float((g - w).norm() / w.norm().clamp_min(1e-30)),
            "out_of_tol_frac": float((~close).float().mean())}


try:
    t0 = time.perf_counter()
    spec = importlib.util.spec_from_file_location("megabench_candidate", sub)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cand = mod.build(case.to_dict())
    rec["build_ms"] = (time.perf_counter() - t0) * 1000
    with torch.inference_mode():
        tr_out, ok_all = [], True
        for ti in range(trials):
            seed = secrets.randbits(32)
            inputs = make_inputs(case, seed, "cuda")
            scenario = "seeded"
            if case.family == "spec_target_step":
                scenario = ("eagle3_raw", "accept_full", "accept_one")[ti % 3]
                if scenario != "eagle3_raw":
                    from megabench.tasks.eagle3 import set_acceptance_scenario
                    set_acceptance_scenario(case, inputs, case.params["draft_depth"] if scenario == "accept_full" else 1)
            else:
                scenario = set_trial_scenario(case, inputs, ti)
            fp = input_fingerprints(inputs)
            expected = reference(case, inputs)
            exact = oracle(case, inputs)
            t1 = time.perf_counter()
            actual = cand(inputs)
            torch.cuda.synchronize()
            if ti == 0:
                rec["first_call_ms_including_jit"] = (time.perf_counter() - t1) * 1000
            expected, exact = regrade(case, inputs, expected, exact, actual)
            t = {"seed": seed, "scenario": scenario, "outputs": {}, "failures": []}
            mut = mutated_inputs(inputs, fp)
            if mut:
                t["failures"].append(f"mutated inputs {mut}")
            for k, want in expected.items():
                got = actual.get(k)
                if not isinstance(got, torch.Tensor) or got.shape != want.shape or got.dtype != want.dtype:
                    t["failures"].append(f"{k}: bad shape/dtype {None if got is None else (tuple(got.shape), got.dtype)}")
                    continue
                if want.is_floating_point():
                    rt = case.bf16_rtol if want.dtype == torch.bfloat16 else case.rtol
                    o = {"finite": bool(torch.isfinite(got).all()),
                         "vs_bf16_reference": stats(got, want, rt), "vs_fp32_oracle": stats(got, exact[k], rt)}
                    if not o["finite"]:
                        t["failures"].append(f"{k}: non-finite")
                else:
                    ow = exact[k].to(want.dtype)
                    unmatched = int(((got != want) & (got != ow)).sum())
                    o = {"equal_reference": bool(torch.equal(got, want)), "equal_oracle": bool(torch.equal(got, ow)),
                         "unmatched_elements": unmatched, "got": got.reshape(-1)[:8].tolist(),
                         "want": want.reshape(-1)[:8].tolist()}
                    if unmatched:
                        t["failures"].append(f"{k}: {unmatched} unmatched")
                t["outputs"][k] = o
            try:
                _compare(expected, actual, case, "cuda", exact)
                t["strict_megabench_band"] = "pass" if not mut else f"fail: mutated inputs {mut}"
            except AssertionError as e:
                t["strict_megabench_band"] = f"fail: {str(e)[:300]}"
            # relaxed_5x_band: MegaBench's greedy-token band widened 5x, no limit on float error
            inst = mod._instance() if hasattr(mod, "_instance") else None
            picks = (inst.meta["output_tokens"].reshape(-1).clone() if inst is not None
                     else actual["next_token"].reshape(-1))
            rows_ref = expected["logits"].reshape(-1, expected["logits"].shape[-1])
            rows_ex = exact["logits"].reshape(rows_ref.shape)
            if case.family == "spec_target_step":
                acc = int(actual["accepted_count"])
                rows = range(min(acc + 1, rows_ref.shape[0]))  # rows that decide MPK's own accounting
            else:
                rows = range(rows_ref.shape[0])
            relax_fail, gaps = list(t["failures"]), []
            relax_fail = [f for f in relax_fail if "unmatched" not in f]
            for r in rows:
                pk_ = int(picks[r])
                ref_top, ex_top = int(rows_ref[r].argmax()), int(rows_ex[r].float().argmax())
                if pk_ in (ref_top, ex_top):
                    continue
                g = row_gap(pk_, rows_ref[r], rows_ex[r])
                gaps.append({"row": r, "pick": pk_, "ref_top": ref_top, "oracle_top": ex_top, **g})
                if not _near_greedy(pk_, rows_ref[r], rows_ex[r], case5):
                    relax_fail.append(f"row {r}: pick {pk_} outside 5x band (gap/band={g['gap_over_band']:.2f})")
            if case.family == "spec_target_step":
                drafts = inputs["draft_tokens"].reshape(-1)
                d = drafts.numel()
                own = int((picks[:d] == drafts).to(torch.int64).cumprod(0).sum())
                if own != acc:
                    relax_fail.append(f"accepted_count {acc} inconsistent with MPK picks ({own})")
            t["off_top_picks"] = gaps
            t["relaxed_5x_band"] = "pass" if not relax_fail else f"fail: {relax_fail}"
            t["pass_relaxed"] = not relax_fail
            ok_all &= t["pass_relaxed"]
            tr_out.append(t)
            del inputs, expected, exact, actual
        rec["strict_megabench_band_all_trials"] = all(t["strict_megabench_band"] == "pass" for t in tr_out)
        rec["relaxed_5x_band_all_trials"] = ok_all
        rec["correctness"] = {"status": "pass" if rec["strict_megabench_band_all_trials"] else ("pass_relaxed_5x" if ok_all else "fail"),
                              "check": "strict" if rec["strict_megabench_band_all_trials"] else "relaxed", "trials": tr_out}
        perf = make_inputs(case, secrets.randbits(32), "cuda")
        rec["candidate_timing"] = _measure(cand, perf, "cuda", 2, reps)
        rec["reference_timing"] = _measure(lambda v: reference(case, v), perf, "cuda", 2, reps)
        rec["launch_audit"] = _audit_launches(cand, perf, "cuda", case.max_gpu_launches)
        inst = mod._instance() if hasattr(mod, "_instance") else None
        if inst is not None:
            rec["mpk_graph_only_timing"] = _measure(lambda _: inst.launch(), perf, "cuda", 2, reps)
            rec["mpk_graph_only_timing"]["scope"] = "MPK launch+wait, inputs already attached (diagnostic)"
            rec["mpk_config"] = getattr(inst, "cfg", None)
        rec["check"] = rec["correctness"]["check"]
        rec["status"] = {"pass": "pass_strict", "pass_relaxed_5x": "pass_relaxed_5x", "fail": "incorrect"}[rec["correctness"]["status"]]
        rec["speedup_vs_eager_cuda_event"] = (rec["reference_timing"]["cuda_event_p50_ms"] /
                                              rec["candidate_timing"]["cuda_event_p50_ms"])
except Exception as exc:  # noqa: BLE001
    rec["status"] = "error"
    rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["traceback"] = traceback.format_exc(limit=12)
(out_dir / f"{name}.jsonl").write_text(json.dumps(rec) + "\n")
ct = rec.get("candidate_timing", {})
print(f"\n{rec['status']} strict_band={rec.get('strict_megabench_band_all_trials')} relaxed5x={rec.get('relaxed_5x_band_all_trials')} "
      f"p50={ct.get('cuda_event_p50_ms')} ref={rec.get('reference_timing', {}).get('cuda_event_p50_ms')} "
      f"graph_only={rec.get('mpk_graph_only_timing', {}).get('cuda_event_p50_ms')} "
      f"launches={rec.get('launch_audit', {}).get('gpu_kernel_count')} err={rec.get('error', '')[:200]}")
