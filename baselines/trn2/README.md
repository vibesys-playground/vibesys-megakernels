# `torch.compile` baselines (no agent, no megakernel)

What the 7 cases cost on this chip with stock PyTorch tooling and no agent:
- **Model:** the eager baseline the evaluator already times, unchanged.
- **Compiler:** wrapped in `torch.compile(backend="neuron")` under several neuronx-cc configs.
- **Grading:** by the same trusted evaluator as the campaign, with 3 correctness trials, 2 warm-up calls and 20 timed reps, on the same cores (TP4 over 4 logical NeuronCores, or 1 NeuronCore for `-nc1`).

Measured 2026-11-26 on the trn2.3xlarge used for the campaign. The harness was `dnc-trainium-campaign` @ `0b05749` with image `megabench-agent-neuron:78689e7e2640`, torch 2.14.0, torch-neuronx 2.14.3.

## Summary

| Case | Eager p50 (ms) | Best `torch.compile` p50 (ms) | Best config | Compile vs eager | Megakernel p50 (ms) | Megakernel vs best compile |
|---|---|---|---|---|---|---|
| dense Qwen3-0.6B (tp4) | 415.346 | **4.560** | O2-wlo | 91x | 2.970 | 1.54x |
| MoE Qwen3-30B-A3B (tp4) | 824.143 | **203.938** | O3 | 4.0x | 16.183 | 12.6x |
| quant W4 Gemma3-4B (tp4) | 33107.379 | **15.617** | O2-generic | 2120x | 6.449 | 2.42x |
| quant W8 Gemma3-4B (tp4) | 3597.181 | **12.988** | O2-wlo | 277x | 9.058 | 1.43x |
| TTS CSM-1B (nc1) | 600.519 | **441.599** | O2-wlo | 1.36x | 26.577 | 16.6x |
| VLA pi0.5 (nc1) | 1205.027 | **38.400** | O2-generic | 31x | 27.074 | 1.42x |
| world Waypoint-1.5-1B (nc1) | 1973.315 | 2620.337 | O2 | **0.75x (slower)** | 612.899 (rerun) | 4.28x |

- **Eager p50:** from the campaign grades. For Waypoint that is the rerun's grade; the first attempt's grade timed out, and this sweep's own `eager` config measured 1976.256 ms.
- **Megakernel p50:** from the campaign experiments in this repo. Waypoint's is from [`2026-11-26-dnc-5h-world-waypoint1.5-1b-nc1-rerun`](../../megakernels/trn2/world-waypoint1.5-1b/), whose agent was cut at about 4 h by a usage limit.
- **Speedups:** ratios of p50s.

## All configs

p50 / p95 in ms, device-synchronized, over 20 reps. ✗ means the config failed correctness.

| Case | neuron-O1 | neuron-O2 | neuron-O3 | neuron-O2-generic | neuron-O2-wlo |
|---|---|---|---|---|---|
| dense | 4.633 / 5.273 | 4.660 / 4.961 | 4.747 / 5.389 | 4.822 / 5.076 | **4.560** / 4.746 |
| MoE | 213.716 / 216.338 | 219.273 / 222.208 | **203.938** / 207.022 | 212.605 / 215.727 | 207.515 / 209.940 |
| W4 | 16.051 / 16.525 | 16.504 / 17.184 | 16.094 / 16.813 | **15.617** / 16.302 | 16.159 / 16.594 |
| W8 | 12.999 / 13.745 | 12.994 / 13.700 | 13.149 / 13.587 | 13.283 / 13.655 | **12.988** / 13.680 |
| CSM | 442.840 / 453.417 | 447.681 / 460.827 | 449.425 / 462.619 | 452.412 / 461.382 | **441.599** / 459.504 |
| pi0.5 | 54.580 / 54.704 | 41.594 / 41.634 | 41.690 / 41.756 | **38.400** / 38.546 | 41.651 / 41.758 |
| Waypoint | 2620.806 / 2621.124 | **2620.337** / 2620.827 | ✗ compiler OOM | 3490.650 / 3491.635 | 2620.955 / 2621.230 |

First call, which includes tracing and neuronx-cc compilation, and the wall time of the whole grade (compile, 3 trials, timing):

| Case | First call (s) | Wall per config (s) |
|---|---|---|
| dense | 71–73 | 205–213 |
| MoE | 331–337 | 1284–1422 |
| W4 | 196–202 | 405–413 |
| W8 | 141–142 | 293–297 |
| CSM | 197–198 | 278–281 |
| pi0.5 | 439–701 | 579–840 |
| Waypoint | 1943–2204 | 4249–4538 |

## Configs

On torch-neuronx 2.14.3 only `backend="neuron"` compiles for the device. The default Inductor backend fails with "no scheduling registered for device neuron", and so do its `max-autotune` and `reduce-overhead` modes. The configs therefore vary that backend's knobs, always with `dynamic=False`:

| Config | Setting |
|---|---|
| `neuron-O1` | `NEURON_CC_FLAGS=-O1`, the backend's default level |
| `neuron-O2` | `-O2` |
| `neuron-O3` | `-O3` |
| `neuron-O2-generic` | `-O2 --model-type=generic` (the backend's default is `transformer`) |
| `neuron-O2-wlo` | `-O2` with `options={"weight_layout_optimization": True}` |

`NEURON_CC_FLAGS` is appended after the backend's own flags, so it overrides them.

## Observations

- **The compiler level hardly matters.** For 5 of the 7 cases all configs land within about 5%. The exceptions:
  - **pi0.5:** O1 is 30% slower than the others.
  - **Waypoint:** `--model-type=generic` is 33% slower.
- **Compiling captures most of the eager gap on the LLM-style cases.**
  - On dense, W8 and pi0.5 the megakernel is only about 1.4–1.5x faster than `torch.compile`.
  - Most of the eager time on these cases is per-op dispatch, which compiling removes.
- **The megakernel clearly earns its keep where compiling doesn't help.**
  - **MoE:** compile is still 204 ms, so the megakernel is 12.6x faster.
  - **CSM:** compile gives only 1.36x over eager, so the megakernel is 16.6x faster.
  - **W4:** the megakernel is 2.4x faster.
- **Waypoint gets slower with `torch.compile`.** It goes from 1973 ms eager to 2620 ms, while the megakernel runs in 613 ms (4.28x faster than compile). Compiling takes 32–37 minutes per config. With `-O3`, neuronx-cc was killed for running out of host memory (`[F137] neuronx-cc was forcibly killed`) after 45 minutes. The case's slow CPU reference is also what timed out the first campaign grade; the rerun graded after a harness fix (`2b94b45`).
- **Status `non_megakernel`:** every passing config gets this status. That is expected, since these are not single-launch kernels. The evaluator's launch audit counts dispatched ops rather than compiled-graph launches (for example 3306 for dense), so launch counts are not reported here.

## Per-layer kernel choices (nkilib, SDPA) and graph fixes

Measured 2026-11-28, same harness, image and grading. This is the Trainium analogue of picking FlashInfer, FlashAttention or SDPA per layer on NVIDIA. The library options here are:
- [nkilib](https://github.com/aws-neuron/nki-library), shipped in the image: `qkv`, `mlp`, `output_projection_tkg`, `moe_tkg`, `router_topk`, `rope_hf`;
- torch-neuronx's built-in NKI flash attention, which `F.scaled_dot_product_attention` lowers to.

NKI kernels are called straight from the compiled model. torch-neuronx wraps them as a higher-order op, so they stay inside the `torch.compile` graph.

### Tuned results

p50 / p95 in ms, graded. Every listed config passed correctness.

| Case | Plain compile (best above) | Tuned configs | Best tuned | vs plain | Megakernel | Megakernel vs best tuned |
|---|---|---|---|---|---|---|
| dense | **4.560** | sdpa 4.748 / 5.415; nkilib 6.839 / 7.360 | 4.560 (plain) | – | 2.970 | 1.54x |
| MoE | 203.938 | moe-dense **32.813** / 33.141; + sdpa 33.035; + nkilib 38.385 | **32.813** | **6.2x** | 16.183 | 2.03x |
| W4 | **15.617** | sdpa 16.109 / 16.610; nkilib ✗ (kernel rejects head_dim 256) | 15.617 (plain) | – | 6.449 | 2.42x |
| W8 | **12.988** | sdpa 13.283 / 13.761; nkilib ✗ (same) | 12.988 (plain) | – | 9.058 | 1.43x |
| CSM | 441.599 | graphfix **35.612** / 35.808; + sdpa 35.696 | **35.612** | **12.4x** | 26.577 | 1.34x |
| pi0.5 | **38.400** | not swept (already one graph using `F.sdpa`) | 38.400 | – | 27.074 | 1.42x |
| Waypoint | 2620.337 | sdpa **470.537** / 471.318 | **470.537** | **5.6x** | 612.899 (rerun) | **0.77x (compile faster)** |

The tuned configs are all at `-O2`. The first call takes about as long as with plain compile (Waypoint 952 s, MoE about 350 s, CSM 437 s). Wall per config is in `sweep-layers.log`.

### What each choice does

| Choice | Change from the eager baseline |
|---|---|
| `sdpa` | Attention via `F.scaled_dot_product_attention(enable_gqa=True)` in place of the baseline's repeat-interleave/matmul/softmax. On Waypoint, q/k/v go into it as BF16; the reference does FP32 attention. It still passed the grader's band. |
| `nkilib` | Fused Q/K/V via nkilib `qkv`, O via `output_projection_tkg`, MLP via `mlp`. The weights are relaid out from the harness's `[out, in]` inside the timed call, because they are fresh every trial. |
| `moe-dense` | Routing stays on the device. All 32 local experts per rank are computed, and unrouted ones get weight 0. This replaces the baseline's `top_i.tolist()` host sync and Python loop in every layer. |
| `graphfix` | CSM: the depth decoder's embedding is indexed with a 1-element tensor rather than a 0-d one. The 0-d index made dynamo recompile on every value and hit its recompile limit, so most of the frame fell back to eager. |

On the -nc1 cases these are monkeypatches or a copy of the reference's step. On the TP4 cases they are slots in a copy of `build_tp_baseline`. Both live in `variants.py`.

### Microbenchmarks behind the choices

Each layer was compiled alone on one NeuronCore and chained over the case's layer count, with the median of 50 calls (20 for MoE). These runs are single-shot probes, not graded, so their raw output is not kept.

| Layer, shapes | Compiled torch | Library option |
|---|---|---|
| QKV + RMSNorm, dense rank, 28 layers | 0.30 ms | nkilib `qkv`: 1.78 ms (0.86 with weights pre-laid-out) |
| MLP + RMSNorm, dense rank, 28 layers | 0.92 ms | nkilib `mlp`: 3.02 ms (1.78 pre-laid-out) |
| O projection, dense rank, 28 layers | 0.22 ms | nkilib `output_projection_tkg`: 0.75 ms (0.37 pre-laid-out) |
| Decode attention, 1 token over 129 keys, 28 layers | manual 0.276 ms | `F.sdpa` 0.342 ms; NKI flash op 0.750 ms |
| Waypoint attention, 512 queries over 8192 keys, 24 layers | manual FP32 72.08 ms | `F.sdpa` 39.29 ms; NKI flash op 39.17 ms |
| MoE rank, 48 layers, top-8 of 128 experts | baseline host-sync loop 82.0 ms | gather 8 routed experts 65.5; gather + nkilib `moe_tkg` 73.6; dense masked **30.1**; router alone 1.5 |

Running the kernels over both physical cores of the logical NeuronCore (grid 2) gave the same times.

### Observations

- **nkilib loses at these decode shapes.**
  - Inside one compiled graph, neuronx-cc's own matmul codegen beats nkilib's QKV, MLP and O-projection kernels, by 2–3x even with the weight relayout taken out.
  - Graded, nkilib projections are slower everywhere: dense 4.56 → 6.84 ms and MoE 32.8 → 38.4 ms.
  - `output_projection_tkg` refuses Gemma's head_dim 256 (`D = 256 greater than 128`), so W4 and W8 have no nkilib run.
  - The kernels target batched, pre-laid-out serving; at batch 1, with fresh `[out, in]` weights, they have nothing to win.
- **SDPA only pays off where attention is large.**
  - At decode (129 keys) the manual attention is as fast or faster, and attention is a small share of each step. On dense, the 28 layers of attention cost about 0.28 ms of 4.56 ms.
  - On Waypoint (512 × 8192 per layer, 5 passes) the flash kernel halves attention time, and the frame goes from 2620 to 471 ms.
- **The big wins are graph breaks and host syncs, not kernels.**
  - **CSM:** plain compile ran mostly eager because of the recompile limit. The fix alone gives 12.4x.
  - **MoE:** dynamic expert gathers cost about 1.3 ms per layer in a compiled Neuron graph. Computing every local expert and masking is cheaper than gathering 8 of them, and removes the host sync. It gives 6.2x.
  - [`graph_breaks.py`](code/graph_breaks.py) found these. The CSM reference traced as 15 graphs with 14 breaks; pi0.5 and Waypoint each trace as 1 graph.
- **What this does to the megakernel comparison.**
  - **Waypoint:** tuned compile (471 ms) now beats the rerun megakernel (613 ms), whose agent was cut at about 4 h by a usage limit.
  - **MoE** drops from 12.6x to 2.0x, and **CSM** from 16.6x to 1.34x.
  - **Unchanged:** dense, W4, W8 and pi0.5.
- **These are source edits, not flags.**
  - `moe-dense` and `graphfix` are small hand rewrites of the baseline, made without an agent loop, that keep the same math.
  - The plain-compile table above stays the stock-tooling baseline; this section is a hand-tuned compiled baseline.

## Files

- **`results/<case>.jsonl`:** one full evaluator record per config, with timing arrays, correctness diagnostics and topology.
- **`results-layers/`, `sweep-layers.log`:** the same for the per-layer sweep.
- **`results/logs/`:** each config's stderr (`.log`) and raw output (`.log.json`).
- **`sweep.log`:** start and end of every config.
- **Tooling:** in [`tools/trn2/compiled_baselines/`](code/).
  - `submission.py`: the baseline as a MegaBench submission, with the configs.
  - `evaluate.py`: grades one config in the image.
  - `run.sh`: runs one container per config, holding the chip lock, with a 90-minute cap.
  - `sweep.sh`: the queue used here.
  - `variants.py`: the per-layer choices (`sdpa`, `nkilib`, `moe-dense`, `graphfix`).
  - `sweep_layers.sh`: their queue.
  - `nki_probe*.py`: the microbenchmarks.
  - `graph_breaks.py`: the graph-break counter.
