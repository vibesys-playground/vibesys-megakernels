# Mirage MPK baselines for MegaBench on 1x B300 (area `mpk`)

Run 2026-11-26 (UTC) on VM sbx_01M8AJVKJCJX8KHKA9YW36DRJ0 (B300 SXM6 AC, sm_103, gVisor, clocks unlocked;
other agents shared the GPU through /root/gpu.lock, so timings are provisional).
An earlier VM (sbx_01M89ZMR..., deleted 2026-11-25 19:16 UTC) gave the same dense numbers (graph 1.667 ms).

## Setup

- Mirage `mpk` branch HEAD **ed771bda** (2026-11-22, "Static megakernel: GLM-5.3-Flash ...") with submodules,
  built from source (`pip install -e . --no-build-isolation`, nice 19, make -j8) in a **separate venv**
  `/root/bl/mpk/venv` holding the same torch 2.13.0+cu130 wheel; z3-solver 4.16.0.0, cython 3.3.2, rust via rustup.
  `/root/harness/.venv` is untouched: submissions put `/root/bl/mpk/mirage/python` first and the MPK venv's
  site-packages *last* on sys.path, so torch is always the harness one (checked: 2.13.0+cu130 from the harness venv).
- **sm_103 fix (needed to run at all):** upstream selects SM100 task implementations only when
  `target_cc == 100` (persistent_kernel.py, ~20 places); on B300 (103) it falls back to Ampere tasks that the
  Blackwell task header does not include, and nvcc fails (`kernel::multitoken_paged_attention_task_impl`,
  `argmax_partial_kernel` undefined). Upstream's own compile path treats 100 and 103 identically
  ("same task code, arch-specific build"). Workaround in `common/mpk_common.py::sm100_graph`: build the task
  graph with `pk.target_cc = 100`, restore 103 before `compile()` so nvcc emits `sm_103a`. No MPK source edited.
- Mode: `online_notoken` one-pass (one decode step per `pk()`), `test_mode=True`, one KV page of 256 tokens
  holding the 128 MegaBench cache tokens; the MegaBench K/V write is read back from slot 128.
  `pk()` launches prepare_kernel + worker_kernel + scheduler_kernel (split worker/scheduler persistent kernels);
  the adapter then calls `wait_func()` because online_notoken does not join MPK's streams back.
- Prepacked weights (yes): fused QKV (kv-head interleave), gate/up interleave (dense), concatenated
  gate|up expert tensor (MoE), padded LM head (Qwen 153600 rows as upstream) are
  copied into MPK-attached buffers once per input identity (data_ptr, _version, shape, dtype + weakref
  object identity; harness inputs are inference tensors without a version counter); KV copied once per KV
  identity; token(s) copied every call. Compiled launcher cached per config under `/root/bl/mpk/kcache`
  (upstream `load_mpk_kernel`, tensors re-bound by name at init); compile itself takes ~25-30 s.
- Graphs: dense = upstream `Qwen3Builder` (`native-builder`) and an equivalent own graph from upstream
  layer APIs (`native-graph`, same timing); MoE = graph of upstream `demo/qwen3/demo_30B_A3B.py`
  (router linear, `moe_topk_softmax`, `moe_w13`, `moe_silu_mul`, `moe_w2`, `moe_mul_sum_add`);

## Correctness checks

MegaBench at da893c8 grades with a **band** check (correctness.py `_band`/`_near_greedy`): error vs the
FP32 oracle <= 2x the BF16 reference's own error + tol; a greedy token may be any token within that band
of the top. This is what bl_eval and the agents used (`strict_megabench_band`). The old isclose
tolerance in earlier B200 MPK docs is not the current grade. `relaxed_5x_band` (user, via parent):
same with the greedy band widened 5x and no limit on float error; inputs preserved, finite outputs.
`common/relaxed_eval.py` records both, plus max-abs / rel-L2 / out-of-tolerance fraction vs the BF16
reference and the FP32 oracle, and times exactly like `megabench evaluate` (harness `_measure`, warmup 2,
fresh perf inputs, eager reference timed in-process, harness launch audit).


## Results (p50 = CUDA-event p50 of the full `run(inputs)` call, timed like `megabench evaluate`; REPS=5 exploring)

Agent results for orientation (1 launch): dense 0.487, moe 1.896 ms.
"graph" = MPK launch+wait only, inputs already attached (diagnostic). Launches = harness launch audit
(MPK: memcpy/copies + prepare_kernel + worker_kernel + scheduler_kernel).

### dense-step-qwen3-06b-b1-s128 (upstream Qwen3Builder)

| variant (results/…/NAME.jsonl) | kernels | mode / options | PDL | prepacked | strict band | relaxed 5x | p50 ms | graph ms | launches | eval |
|---|---|---|---|---|---|---|---|---|---|---|
| mpk-native-builder | MPK SM100 tasks (linear_sm100, paged_attention_sm100, rmsnorm_hopper, argmax) | online_notoken, 128 workers / 80 sched (MPK default) | n/a | yes | **pass 3/3** | pass | 1.700 | 1.655 | 8 | bl_eval |
| mpk-native-builder-w128s40 | same | 128 w / 40 sched | n/a | yes | **pass 3/3** | – | 1.650 | 1.615 | 8 | bl_eval |
| **mpk-native-builder-w128s16** | same | 128 w / 16 sched | n/a | yes | **pass 3/3** | pass | **1.642** | 1.603 | 8 | relaxed_eval |
| mpk-native-builder-splitk-w128s40 | + splitk_linear_sm100 for o_proj/down (upstream B200 path) | 128 w / 40 sched | n/a | yes | fail 1/3 (logits rel-L2 0.095 > 0.071 allowed) | **pass 3/3** | **1.407** | 1.376 | 8 | relaxed_eval |
| probe only (1 trial, graph ms): w120s112 1.748, w96s80 1.686, w64s80 1.845, w136s48 1.631, w144s16 2.51 (noisy), cutlass=1 1.653, splitk w128s80 1.431, own graph (`native-graph`) 1.655 | | | | | | | | | | |

### moe-step-qwen3-30b-a3b-b1-s128 (graph of upstream demo_30B_A3B.py)

| variant | options | strict band | relaxed 5x | p50 ms | graph ms | launches | eval |
|---|---|---|---|---|---|---|---|
| mpk-native-graph | 128 w / 80 sched | **pass 3/3** | – | 5.289 | 5.268 | 8 | bl_eval |
| mpk-native-graph-w128s40 | 128 w / 40 sched | **pass 3/3** | pass | 5.297 | 5.246 | 8 | relaxed_eval |
| **mpk-native-graph-splitk-w128s40** | + split-K o_proj | **pass 3/3** | pass | **5.161** | 5.129 | 8 | relaxed_eval |

Caveat: MoE passes the strict band because the band is wide here: the BF16 eager reference itself is ~100%
rel-L2 away from the FP32 oracle (router near-ties flip experts and the error compounds over 48 layers),
so 2x that admits MPK's logits (rel-L2 ~1.3 vs the reference). MPK's greedy token differed from both the BF16
reference and FP32 oracle top in 3/3 trials, at 0.06-0.43 of the band margin. Teacher-forced check
(`common/moe_diag.py`, log `logs/moe_diag.log`): feeding MPK's own residual into each reference layer,
every MPK layer output is within 0.008-0.03 abs (1-2 bf16 ulp) of the reference, so the adapter is right
and the divergence is BF16 numerics + routing chaos (the FP32-router and BF16-router references also pick
different experts from layer 3 on).

### Not expressible in MPK (documented, not run)

| case | why |
|---|---|
| quant-step-gemma3-4b-w8-b1-s128 / -w4- | MPK (ed771bd) has no Gemma builder, no INT8/INT4 weight-only linear (only BF16 and FP8 linears / FP8 group GEMM), and no GELU(tanh) MLP activation (silu_mul / clamped_swiglu only); Gemma's (1+w) norm and sandwich norms could be emulated, the quantized projections and GELU cannot without new MPK kernels. Pre-dequantizing to BF16 would change the task. |
| tts-frame-step-csm-1b-b1-s128 | No CSM builder; backbone is Llama-like but the 31 sequential depth-decoder codebook steps with per-step sampling/argmax need a new model graph (out of scope: no existing builder). |
| vla-action-step-pi05-b1 | No PaliGemma/SigLIP/action-expert builder; needs vision tower (non-causal attention over 3x256 image tokens, GELU), prefix KV and a 10-step flow-matching loop. |
| world-frame-step-waypoint15-1b-f128 | No DiT builder; needs patch embedding/conv, adaLN modulation, dilated local/global windowed attention and 4 denoise passes. |
| hybrid probe (megabench.probes.mpk_relaxed_eval) | skipped per reduced scope (parent, 2026-11-26). |

## Failures and fixes along the way
- nvcc failure on sm_103 (Ampere task fallback) -> `sm100_graph` workaround (see Setup).
- online_notoken compiles into `./permanent_output_dir` relative to cwd -> adapters chdir into `/root/bl/mpk/build/...` so nothing is written into /root/harness.
- `t._version` raises on inference tensors (harness inputs) -> identity key uses weakref object identity + (ptr, shape, dtype).

## Files
- Adapters: `/root/bl/mpk/common/{mpk_common.py, mpk_dense.py, mpk_graph.py}`; variant submissions under
  `/root/bl/mpk/{dense,moe}/**/submission.py` (generated by `common/mksub.py`, options via env vars).
- Evaluators: `common/relaxed_eval.py` (strict + relaxed_5x verdicts, error stats, harness timing),
  `common/probe.py` (1-trial diagnostics, per-layer K error), `common/moe_diag.py`.
- Results: `/root/bl/results/<case>/mpk-*.jsonl` (bl_eval records have `.log`; relaxed_eval records have `check`).
- Logs: `/root/bl/mpk/logs/` (chain.log probe sweep, evalchain.log, relchain.log, moe_diag.log, build.log).

