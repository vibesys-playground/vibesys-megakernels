# Non-agent baselines on 1x MI350X

How fast can the 7 cases go **without an agent**:
- library kernels chosen per layer;
- run under every reasonable execution mode.

This follows the B300 baselines in [megakernel-experiments-lor/baselines](../b300/), with the NVIDIA libraries replaced by their ROCm counterparts. Mirage MPK has no ROCm backend, so there is no MPK row.

Each baseline is a `submission.py` scored by the same trusted `megabench evaluate` (no network, `--reps 20`) that graded the agents:
- the correctness trials and input-preservation checks;
- HIP-event timing;
- the eager PyTorch reference timed in the same process.

A correct baseline reports `status: non_megakernel` because it uses many kernel launches. It counts as valid when its correctness check passes.

**Environment:**
- **Hardware:** one MI350X (gfx950) on the `mi3501x` partition.
- **Image:** the campaign image (ROCm 7.1.1, torch `2.10.0+rocm7.1.1`, Triton 3.6.0, hipBLASLt / rocBLAS).
- **Added libraries:** AITER `amd-aiter` 0.1.7.post2.dev18, whose CK/asm kernels were JIT-built once for gfx950, and flash-attention 2.8.3 on its Triton AMD backend.
- **Evaluator:** the campaign's trusted snapshot (harness `792442a` plus the AMD port, the AMD port of the harness).

**Status (2026-11-28): complete.**
- **What the summary uses:** every number there comes from the **final pass**. Each case's top 4 exploration variants, its best non-compiled variant, the stock eager and HIP-graph rows and the agent megakernel were regraded at REPS=20, one at a time.
- **Final-pass nodes:** mi350x-node-8, then v5 and v6. The pass was interrupted once when the project's shared `$WORK` quota filled, and resumed where it stopped.
- **Exploration runs:** they ran up to 5 jobs at a time on sibling slices of one server, so they are listed separately in the per-case tables.
- **Agent reruns match the campaign:** the agents' megakernels, rerun in the final pass, reproduce their campaign grades within 3% (for example dense 0.380 vs 0.386 ms, W4 1.588 vs 1.632 ms, Waypoint 37.74 vs 37.81 ms).

All times are p50 in ms unless noted.

<!-- tables:start -->
## Summary

| Case | Agent (Claude Code Opus 5.5 + VibeSys DnC, 5 h) | Best valid baseline | its variant | its mode | Stock PyTorch eager → HIP graph | Agent vs best baseline |
|---|---|---|---|---|---|---|
| dense | **0.380** | **1.595** | `dense-stockcd-cmancg` | compile max-autotune-no-cudagraphs + HIP graph | 11.100 → 6.524 | 4.20x |
| moe | **2.019** | **4.652** | `moe-stockcd-cmancg` | compile max-autotune-no-cudagraphs + HIP graph | 28.156 → 18.455 | 2.30x |
| quant-w8 | **1.492** | **3.519** | `w8-stock-cmancg` | compile max-autotune-no-cudagraphs + HIP graph | 27.839 → 27.084 | 2.36x |
| quant-w4 | **1.588** | **3.731** | `w4-tri-cmancg` | compile max-autotune-no-cudagraphs + HIP graph | 40.411 → 40.051 | 2.35x |
| csm | **6.620** | **6.792** | `mm-csm-compsd-c-manc_graph` | compile max-autotune-no-cudagraphs + HIP graph | 52.376 → 22.529 | 1.03x |
| pi05 | **8.066** | **16.682** | `mm-pi05-compref-c-manc_graph` | compile max-autotune-no-cudagraphs + HIP graph | 105.967 → 60.419 | 2.07x |
| waypoint | **37.739** | **38.427** | `mm-wp-compsd-c-manc` | compile max-autotune-no-cudagraphs | 91.185 → 77.722 | 1.02x |

## All variants

### dense (`dense-step-qwen3-06b-b1-s128`)

| Variant | Mode | Kernels | Check | p50 ms | Launches | Run |
|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/dense-step-qwen3-06b-b1-s128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) | see the experiment directory | pass | 0.380 | 1 | final pass |
| [`dense-stockcd-cmancg`](results/dense-step-qwen3-06b-b1-s128/final-dense-stockcd-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; inductor: coordinate_descent_tuning=True | pass | 1.595 | 339 | final pass |
| [`dense-fuse-cmancg`](results/dense-step-qwen3-06b-b1-s128/final-dense-fuse-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up) | pass | 1.678 | 330 | final pass |
| [`dense-stock-cmancg`](results/dense-step-qwen3-06b-b1-s128/final-dense-stock-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt | pass | 1.689 | 311 | final pass |
| [`dense-fuse-cro`](results/dense-step-qwen3-06b-b1-s128/final-dense-fuse-cro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up) | pass | 1.746 | 210 | final pass |
| [`dense-lib-graph`](results/dense-step-qwen3-06b-b1-s128/final-dense-lib-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm | pass | 3.117 | 0 (graph replay) | final pass |
| [`dense-stock-graph`](results/dense-step-qwen3-06b-b1-s128/final-dense-stock-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt | pass | 6.524 | 0 (graph replay) | final pass |
| [`dense-stock-eager`](results/dense-step-qwen3-06b-b1-s128/final-dense-stock-eager.jsonl) | eager | attn: SDPA default dispatch; GEMV: hipBLASLt | pass | 11.100 | 1809 | final pass |
| [`dense-lib-cro`](results/dense-step-qwen3-06b-b1-s128/dense-lib-cro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm | pass | 1.877 | 142 | exploration |
| [`dense-ck-cmancg`](results/dense-step-qwen3-06b-b1-s128/dense-ck-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: AITER CK flash attention; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm | pass | 1.940 | 0 (graph replay) | exploration |
| [`dense-lib-cmancg`](results/dense-step-qwen3-06b-b1-s128/dense-lib-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm | pass | 1.949 | 0 (graph replay) | exploration |
| [`dense-ck-cro`](results/dense-step-qwen3-06b-b1-s128/dense-ck-cro.jsonl) | compile reduce-overhead | attn: AITER CK flash attention; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm | pass | 1.960 | 2 | exploration |
| [`dense-lib-cma`](results/dense-step-qwen3-06b-b1-s128/dense-lib-cma.jsonl) | compile max-autotune | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm | pass | 2.092 | 2 | exploration |
| [`dense-ck-cma`](results/dense-step-qwen3-06b-b1-s128/dense-ck-cma.jsonl) | compile max-autotune | attn: AITER CK flash attention; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm | pass | 2.132 | 2 | exploration |
| [`dense-ck-graph`](results/dense-step-qwen3-06b-b1-s128/dense-ck-graph.jsonl) | HIP graph | attn: AITER CK flash attention; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm | pass | 3.260 | 0 (graph replay) | exploration |
| [`dense-harness-graph`](results/dense-step-qwen3-06b-b1-s128/dense-harness-graph.jsonl) | HIP graph | megabench.baselines capture-safe builder (harness) | pass | 7.815 | 0 (graph replay) | exploration |

### moe (`moe-step-qwen3-30b-a3b-b1-s128`)

| Variant | Mode | Kernels | Check | p50 ms | Launches | Run |
|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/moe-step-qwen3-30b-a3b-b1-s128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) | see the experiment directory | pass | 2.019 | 1 | final pass |
| [`moe-stockcd-cmancg`](results/moe-step-qwen3-30b-a3b-b1-s128/final-moe-stockcd-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; inductor: coordinate_descent_tuning=True | pass | 4.652 | 0 (graph replay) | final pass |
| [`moe-stock-cmancg`](results/moe-step-qwen3-30b-a3b-b1-s128/final-moe-stock-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt | pass | 5.061 | 0 (graph replay) | final pass |
| [`moe-trinorm-cro`](results/moe-step-qwen3-30b-a3b-b1-s128/final-moe-trinorm-cro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); experts: Triton in-place top-k GEMV | pass | 5.081 | 117 | final pass |
| [`moe-trinorm-cmancg`](results/moe-step-qwen3-30b-a3b-b1-s128/final-moe-trinorm-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); experts: Triton in-place top-k GEMV | pass | 5.201 | 0 (graph replay) | final pass |
| [`moe-aiter-graph`](results/moe-step-qwen3-30b-a3b-b1-s128/final-moe-aiter-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm; experts: AITER fused_moe (CK 2-stage, shuffled) | pass | 8.625 | 0 (graph replay) | final pass |
| [`moe-stock-graph`](results/moe-step-qwen3-30b-a3b-b1-s128/final-moe-stock-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt | pass | 18.455 | 0 (graph replay) | final pass |
| [`moe-stock-eager`](results/moe-step-qwen3-30b-a3b-b1-s128/final-moe-stock-eager.jsonl) | eager | attn: SDPA default dispatch; GEMV: hipBLASLt | pass | 28.156 | 4769 | final pass |
| [`moe-tri-cro`](results/moe-step-qwen3-30b-a3b-b1-s128/moe-tri-cro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm; experts: Triton in-place top-k GEMV | pass | 5.415 | 2 | exploration |
| [`moe-tri-cmancg`](results/moe-step-qwen3-30b-a3b-b1-s128/moe-tri-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm; experts: Triton in-place top-k GEMV | pass | 5.507 | 0 (graph replay) | exploration |
| [`moe-tri-cma`](results/moe-step-qwen3-30b-a3b-b1-s128/moe-tri-cma.jsonl) | compile max-autotune | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm; experts: Triton in-place top-k GEMV | pass | 5.680 | 2 | exploration |
| [`moe-aiter-cro`](results/moe-step-qwen3-30b-a3b-b1-s128/moe-aiter-cro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm; experts: AITER fused_moe (CK 2-stage, shuffled) | pass | 6.067 | 2 | exploration |
| [`moe-aiter-cmancg`](results/moe-step-qwen3-30b-a3b-b1-s128/moe-aiter-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm; experts: AITER fused_moe (CK 2-stage, shuffled) | pass | 6.160 | 0 (graph replay) | exploration |
| [`moe-aiter-cma`](results/moe-step-qwen3-30b-a3b-b1-s128/moe-aiter-cma.jsonl) | compile max-autotune | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm; experts: AITER fused_moe (CK 2-stage, shuffled) | pass | 6.329 | 2 | exploration |
| [`moe-harness-graph`](results/moe-step-qwen3-30b-a3b-b1-s128/moe-harness-graph.jsonl) | HIP graph | megabench.baselines capture-safe builder (harness) | pass | 20.339 | 0 (graph replay) | exploration |
| [`moe-tri-graph`](results/moe-step-qwen3-30b-a3b-b1-s128/moe-tri-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER CK rms_norm; experts: Triton in-place top-k GEMV | FAIL (AssertionError) | – | – | exploration |

### quant-w8 (`quant-step-gemma3-4b-w8-b1-s128`)

| Variant | Mode | Kernels | Check | p50 ms | Launches | Run |
|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/quant-step-gemma3-4b-w8-b1-s128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) | see the experiment directory | pass | 1.492 | 1 | final pass |
| [`w8-stock-cmancg`](results/quant-step-gemma3-4b-w8-b1-s128/final-w8-stock-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: dequant + hipBLASLt | pass | 3.519 | 317 | final pass |
| [`w8-stockcd-cmancg`](results/quant-step-gemma3-4b-w8-b1-s128/final-w8-stockcd-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: dequant + hipBLASLt; inductor: coordinate_descent_tuning=True | pass | 3.549 | 411 | final pass |
| [`w8-tri-cmancg`](results/quant-step-gemma3-4b-w8-b1-s128/final-w8-tri-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: Triton W8/W4 GEMV | pass | 3.756 | 0 (graph replay) | final pass |
| [`w8-tricd-cmancg`](results/quant-step-gemma3-4b-w8-b1-s128/final-w8-tricd-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: Triton W8/W4 GEMV; inductor: coordinate_descent_tuning=True | pass | 3.759 | 496 | final pass |
| [`w8-tri-graph`](results/quant-step-gemma3-4b-w8-b1-s128/final-w8-tri-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: Triton W8/W4 GEMV | pass | 10.927 | 0 (graph replay) | final pass |
| [`w8-stock-graph`](results/quant-step-gemma3-4b-w8-b1-s128/final-w8-stock-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: dequant + hipBLASLt | pass | 27.084 | 0 (graph replay) | final pass |
| [`w8-stock-eager`](results/quant-step-gemma3-4b-w8-b1-s128/final-w8-stock-eager.jsonl) | eager | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: dequant + hipBLASLt | pass | 27.839 | 3793 | final pass |
| [`w8-tri-cro`](results/quant-step-gemma3-4b-w8-b1-s128/w8-tri-cro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: Triton W8/W4 GEMV | pass | 3.894 | 429 | exploration |
| [`w8-tri-cma`](results/quant-step-gemma3-4b-w8-b1-s128/w8-tri-cma.jsonl) | compile max-autotune | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: Triton W8/W4 GEMV | pass | 3.929 | 546 | exploration |
| [`w8-hw8a16-cmancg`](results/quant-step-gemma3-4b-w8-b1-s128/w8-hw8a16-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: harness Triton W8A16 | pass | 4.763 | 0 (graph replay) | exploration |
| [`w8-hw8a16-cro`](results/quant-step-gemma3-4b-w8-b1-s128/w8-hw8a16-cro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: harness Triton W8A16 | pass | 4.817 | 171 | exploration |
| [`w8-hw8a16-cma`](results/quant-step-gemma3-4b-w8-b1-s128/w8-hw8a16-cma.jsonl) | compile max-autotune | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: harness Triton W8A16 | pass | 5.067 | 2 | exploration |
| [`w8-hw8a16-graph`](results/quant-step-gemma3-4b-w8-b1-s128/w8-hw8a16-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: harness Triton W8A16 | pass | 10.562 | 0 (graph replay) | exploration |
| [`w8-harness-graph`](results/quant-step-gemma3-4b-w8-b1-s128/w8-harness-graph.jsonl) | HIP graph | megabench.baselines capture-safe builder (harness) | FAIL (ModuleNotFoundError) | – | – | exploration |

### quant-w4 (`quant-step-gemma3-4b-w4-b1-s128`)

| Variant | Mode | Kernels | Check | p50 ms | Launches | Run |
|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/quant-step-gemma3-4b-w4-b1-s128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) | see the experiment directory | pass | 1.588 | 1 | final pass |
| [`w4-tri-cmancg`](results/quant-step-gemma3-4b-w4-b1-s128/final-w4-tri-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: Triton W8/W4 GEMV | pass | 3.731 | 547 | final pass |
| [`w4-tri-cro`](results/quant-step-gemma3-4b-w4-b1-s128/final-w4-tri-cro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: Triton W8/W4 GEMV | pass | 3.885 | 327 | final pass |
| [`w4-i4pack-cmancg`](results/quant-step-gemma3-4b-w4-b1-s128/final-w4-i4pack-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: torch._weight_int4pack_mm | pass | 4.111 | 0 (graph replay) | final pass |
| [`w4-tri-cma`](results/quant-step-gemma3-4b-w4-b1-s128/final-w4-tri-cma.jsonl) | compile max-autotune | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: Triton W8/W4 GEMV | pass | 4.143 | 233 | final pass |
| [`w4-i4pack-graph`](results/quant-step-gemma3-4b-w4-b1-s128/final-w4-i4pack-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: torch._weight_int4pack_mm | pass | 10.137 | 0 (graph replay) | final pass |
| [`w4-stock-graph`](results/quant-step-gemma3-4b-w4-b1-s128/final-w4-stock-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: dequant + hipBLASLt | pass | 40.051 | 0 (graph replay) | final pass |
| [`w4-stock-eager`](results/quant-step-gemma3-4b-w4-b1-s128/final-w4-stock-eager.jsonl) | eager | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: dequant + hipBLASLt | pass | 40.411 | 5459 | final pass |
| [`w4-i4pack-cro`](results/quant-step-gemma3-4b-w4-b1-s128/w4-i4pack-cro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: torch._weight_int4pack_mm | pass | 4.250 | 157 | exploration |
| [`w4-i4pack-cma`](results/quant-step-gemma3-4b-w4-b1-s128/w4-i4pack-cma.jsonl) | compile max-autotune | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: torch._weight_int4pack_mm | pass | 4.530 | 74 | exploration |
| [`w4-stockcd-cmancg`](results/quant-step-gemma3-4b-w4-b1-s128/w4-stockcd-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: dequant + hipBLASLt; inductor: coordinate_descent_tuning=True | pass | 5.686 | 419 | exploration |
| [`w4-stock-cmancg`](results/quant-step-gemma3-4b-w4-b1-s128/w4-stock-cmancg.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: dequant + hipBLASLt | pass | 5.699 | 224 | exploration |
| [`w4-tri-graph`](results/quant-step-gemma3-4b-w4-b1-s128/w4-tri-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt; quant GEMV: Triton W8/W4 GEMV | pass | 10.568 | 0 (graph replay) | exploration |
| [`w4-harness-graph`](results/quant-step-gemma3-4b-w4-b1-s128/w4-harness-graph.jsonl) | HIP graph | megabench.baselines capture-safe builder (harness) | FAIL (ModuleNotFoundError) | – | – | exploration |

### csm (`tts-frame-step-csm-1b-b1-s128`)

| Variant | Mode | Kernels | Check | p50 ms | Launches | Run |
|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/tts-frame-step-csm-1b-b1-s128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) | see the experiment directory | pass | 6.620 | 1 | final pass |
| [`mm-csm-compsd-c-manc_graph`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-compsd-c-manc_graph.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch (opbench: fastest decode attention here); GEMV: fused QKV/gate-up, inductor-chosen; norm/rope/act: inductor-fused | pass | 6.792 | 0 (graph replay) | final pass |
| [`mm-csm-comp-c-manc_graph`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-comp-c-manc_graph.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: AITER CK flash attention (custom op); GEMV: fused QKV/gate-up, inductor-chosen (hipBLASLt or Triton); norm/rope/act: inductor-fused | pass | 7.095 | 0 (graph replay) | final pass |
| [`mm-csm-comp-c-ma`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-comp-c-ma.jsonl) | compile max-autotune | attn: AITER CK flash attention (custom op); GEMV: fused QKV/gate-up, inductor-chosen (hipBLASLt or Triton); norm/rope/act: inductor-fused | pass | 8.375 | 89 | final pass |
| [`mm-csm-compsd-c-ma`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-compsd-c-ma.jsonl) | compile max-autotune | attn: SDPA default dispatch (opbench: fastest decode attention here); GEMV: fused QKV/gate-up, inductor-chosen; norm/rope/act: inductor-fused | pass | 8.418 | 89 | final pass |
| [`mm-csm-aiopssd-graph`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-aiopssd-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER rms_norm + fused add+rms_norm; act: AITER silu_and_mul; rope: eager | pass | 12.750 | 0 (graph replay) | final pass |
| [`mm-csm-stock-graph`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-stock-graph.jsonl) | HIP graph | attn: SDPA default dispatch (enable_gqa); GEMV: hipBLASLt (separate q/k/v, gate/up); norm/rope/act: eager torch | pass | 22.529 | 0 (graph replay) | final pass |
| [`mm-csm-stock-eager`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-stock-eager.jsonl) | eager | attn: SDPA default dispatch (enable_gqa); GEMV: hipBLASLt (separate q/k/v, gate/up); norm/rope/act: eager torch | pass | 52.376 | 6184 | final pass |
| [`mm-csm-comp-c-default_graph`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-comp-c-default_graph.jsonl) | compile default + HIP graph | attn: AITER CK flash attention (custom op); GEMV: fused QKV/gate-up, inductor-chosen (hipBLASLt or Triton); norm/rope/act: inductor-fused | pass | 9.631 | 0 (graph replay) | exploration |
| [`mm-csm-compsd-c-default_graph`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-compsd-c-default_graph.jsonl) | compile default + HIP graph | attn: SDPA default dispatch (opbench: fastest decode attention here); GEMV: fused QKV/gate-up, inductor-chosen; norm/rope/act: inductor-fused | pass | 9.741 | 0 (graph replay) | exploration |
| [`mm-csm-compsd-c-ro`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-compsd-c-ro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch (opbench: fastest decode attention here); GEMV: fused QKV/gate-up, inductor-chosen; norm/rope/act: inductor-fused | pass | 10.400 | 89 | exploration |
| [`mm-csm-aiops-graph`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-aiops-graph.jsonl) | HIP graph | attn: AITER CK flash attention; GEMV: hipBLASLt (fused QKV, fused gate/up); norm: AITER rms_norm + fused add+rms_norm; act: AITER silu_and_mul; rope: eager | pass | 13.393 | 0 (graph replay) | exploration |
| [`mm-csm-compsd-c-manc`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-compsd-c-manc.jsonl) | compile max-autotune-no-cudagraphs | attn: SDPA default dispatch (opbench: fastest decode attention here); GEMV: fused QKV/gate-up, inductor-chosen; norm/rope/act: inductor-fused | pass | 14.543 | 1739 | exploration |
| [`mm-csm-comp-c-manc`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-comp-c-manc.jsonl) | compile max-autotune-no-cudagraphs | attn: AITER CK flash attention (custom op); GEMV: fused QKV/gate-up, inductor-chosen (hipBLASLt or Triton); norm/rope/act: inductor-fused | pass | 20.755 | 1882 | exploration |
| [`mm-csm-compsd-c-default`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-compsd-c-default.jsonl) | compile default | attn: SDPA default dispatch (opbench: fastest decode attention here); GEMV: fused QKV/gate-up, inductor-chosen; norm/rope/act: inductor-fused | pass | 22.380 | 1915 | exploration |
| [`mm-csm-aiopssd-eager`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-aiopssd-eager.jsonl) | eager | attn: SDPA default dispatch; GEMV: hipBLASLt (fused QKV, gate/up); norm: AITER rms_norm + fused add+rms_norm; act: AITER silu_and_mul; rope: eager | pass | 38.133 | 3081 | exploration |
| [`mm-csm-aiops-eager`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-aiops-eager.jsonl) | eager | attn: AITER CK flash attention; GEMV: hipBLASLt (fused QKV, fused gate/up); norm: AITER rms_norm + fused add+rms_norm; act: AITER silu_and_mul; rope: eager | pass | 46.008 | 3225 | exploration |
| [`mm-csm-comp-c-default`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-comp-c-default.jsonl) | compile default | attn: AITER CK flash attention (custom op); GEMV: fused QKV/gate-up, inductor-chosen (hipBLASLt or Triton); norm/rope/act: inductor-fused | pass | 50.314 | 2058 | exploration |
| [`mm-csm-comp-c-ro`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-comp-c-ro.jsonl) | compile reduce-overhead | attn: AITER CK flash attention (custom op); GEMV: fused QKV/gate-up, inductor-chosen (hipBLASLt or Triton); norm/rope/act: inductor-fused | FAIL (AssertionError) | – | – | exploration |

### pi05 (`vla-action-step-pi05-b1`)

| Variant | Mode | Kernels | Check | p50 ms | Launches | Run |
|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/vla-action-step-pi05-b1/final-agent-dnc5h.jsonl) | agent megakernel (one launch) | see the experiment directory | pass | 8.066 | 1 | final pass |
| [`mm-pi05-compref-c-manc_graph`](results/vla-action-step-pi05-b1/final-mm-pi05-compref-c-manc_graph.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: reference masked attention (BF16 scores; opbench: fastest here), inductor-fused; GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat | pass | 16.682 | 0 (graph replay) | final pass |
| [`mm-pi05-compref-c-ma`](results/vla-action-step-pi05-b1/final-mm-pi05-compref-c-ma.jsonl) | compile max-autotune | attn: reference masked attention (BF16 scores; opbench: fastest here), inductor-fused; GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat | pass | 17.558 | 27 | final pass |
| [`mm-pi05-compref-c-default_graph`](results/vla-action-step-pi05-b1/final-mm-pi05-compref-c-default_graph.jsonl) | compile default + HIP graph | attn: reference masked attention (BF16 scores; opbench: fastest here), inductor-fused; GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat | pass | 19.033 | 0 (graph replay) | final pass |
| [`mm-pi05-compref-c-manc`](results/vla-action-step-pi05-b1/final-mm-pi05-compref-c-manc.jsonl) | compile max-autotune-no-cudagraphs | attn: reference masked attention (BF16 scores; opbench: fastest here), inductor-fused; GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat | pass | 24.669 | 2737 | final pass |
| [`mm-pi05-aiopsref-graph`](results/vla-action-step-pi05-b1/final-mm-pi05-aiopsref-graph.jsonl) | HIP graph | attn: reference masked attention (BF16 scores); GEMM: hipBLASLt (fused QKV, gate/up); adaRMS mods+time MLP hoisted; act: AITER gelu_tanh_and_mul; rope: eager | pass | 43.996 | 0 (graph replay) | final pass |
| [`mm-pi05-stock-graph`](results/vla-action-step-pi05-b1/final-mm-pi05-stock-graph.jsonl) | HIP graph | attn: SDPA default dispatch with bool mask; GEMM: hipBLASLt (separate q/k/v, gate/up); adaRMS mods per step; norm/rope/act: eager torch | pass | 60.419 | 0 (graph replay) | final pass |
| [`mm-pi05-stock-eager`](results/vla-action-step-pi05-b1/final-mm-pi05-stock-eager.jsonl) | eager | attn: SDPA default dispatch with bool mask; GEMM: hipBLASLt (separate q/k/v, gate/up); adaRMS mods per step; norm/rope/act: eager torch | pass | 105.967 | 13223 | final pass |
| [`mm-pi05-compref-c-ro`](results/vla-action-step-pi05-b1/mm-pi05-compref-c-ro.jsonl) | compile reduce-overhead | attn: reference masked attention (BF16 scores; opbench: fastest here), inductor-fused; GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat | pass | 19.556 | 27 | exploration |
| [`mm-pi05-comp-c-default_graph`](results/vla-action-step-pi05-b1/mm-pi05-comp-c-default_graph.jsonl) | compile default + HIP graph | attn: AITER CK flash attention varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 28.524 | 0 (graph replay) | exploration |
| [`mm-pi05-comp-c-ma`](results/vla-action-step-pi05-b1/mm-pi05-comp-c-ma.jsonl) | compile max-autotune | attn: AITER CK flash attention varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 29.488 | 26 | exploration |
| [`mm-pi05-compref-c-default`](results/vla-action-step-pi05-b1/mm-pi05-compref-c-default.jsonl) | compile default | attn: reference masked attention (BF16 scores; opbench: fastest here), inductor-fused; GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat | pass | 30.393 | 2751 | exploration |
| [`mm-pi05-comp-c-manc_graph`](results/vla-action-step-pi05-b1/mm-pi05-comp-c-manc_graph.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: AITER CK flash attention varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 30.676 | 0 (graph replay) | exploration |
| [`mm-pi05-comp-c-ro`](results/vla-action-step-pi05-b1/mm-pi05-comp-c-ro.jsonl) | compile reduce-overhead | attn: AITER CK flash attention varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 31.271 | 26 | exploration |
| [`mm-pi05-comp-c-manc`](results/vla-action-step-pi05-b1/mm-pi05-comp-c-manc.jsonl) | compile max-autotune-no-cudagraphs | attn: AITER CK flash attention varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 42.310 | 3436 | exploration |
| [`mm-pi05-comp-c-default`](results/vla-action-step-pi05-b1/mm-pi05-comp-c-default.jsonl) | compile default | attn: AITER CK flash attention varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 49.849 | 3270 | exploration |
| [`mm-pi05-aiops-graph`](results/vla-action-step-pi05-b1/mm-pi05-aiops-graph.jsonl) | HIP graph | attn: AITER CK flash attention varlen (keys compacted, device cu_seqlens_k); GEMM: hipBLASLt (fused QKV, gate/up); adaRMS mods+time MLP hoisted (batched over 10 steps); act: AITER gelu_tanh_and_mul; rope: eager | pass | 51.883 | 0 (graph replay) | exploration |
| [`mm-pi05-aiopsref-eager`](results/vla-action-step-pi05-b1/mm-pi05-aiopsref-eager.jsonl) | eager | attn: reference masked attention (BF16 scores); GEMM: hipBLASLt (fused QKV, gate/up); adaRMS mods+time MLP hoisted; act: AITER gelu_tanh_and_mul; rope: eager | pass | 96.573 | 10092 | exploration |
| [`mm-pi05-aiops-eager`](results/vla-action-step-pi05-b1/mm-pi05-aiops-eager.jsonl) | eager | attn: AITER CK flash attention varlen (keys compacted, device cu_seqlens_k); GEMM: hipBLASLt (fused QKV, gate/up); adaRMS mods+time MLP hoisted (batched over 10 steps); act: AITER gelu_tanh_and_mul; rope: eager | pass | 113.924 | 8835 | exploration |

### waypoint (`world-frame-step-waypoint15-1b-f128`)

| Variant | Mode | Kernels | Check | p50 ms | Launches | Run |
|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/world-frame-step-waypoint15-1b-f128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) | see the experiment directory | pass | 37.739 | 1 | final pass |
| [`mm-wp-compsd-c-manc`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-compsd-c-manc.jsonl) | compile max-autotune-no-cudagraphs | attn: SDPA default dispatch (opbench: fastest here); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat; elementwise: inductor-fused | pass | 38.427 | 1709 | final pass |
| [`mm-wp-compsd-c-manc_graph`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-compsd-c-manc_graph.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: SDPA default dispatch (opbench: fastest here); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat; elementwise: inductor-fused | pass | 38.592 | 0 (graph replay) | final pass |
| [`mm-wp-compsd-c-default`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-compsd-c-default.jsonl) | compile default | attn: SDPA default dispatch (opbench: fastest here); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat; elementwise: inductor-fused | pass | 39.014 | 1759 | final pass |
| [`mm-wp-compsd-c-default_graph`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-compsd-c-default_graph.jsonl) | compile default + HIP graph | attn: SDPA default dispatch (opbench: fastest here); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat; elementwise: inductor-fused | pass | 39.346 | 0 (graph replay) | final pass |
| [`mm-wp-bestsd-eager`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-bestsd-eager.jsonl) | eager | attn: SDPA default dispatch; GEMM: hipBLASLt (fused QKV); cond mods hoisted; patchify/unpatchify as GEMM; norm: F.rms_norm; rope: eager | pass | 57.179 | 5635 | final pass |
| [`mm-wp-stock-graph`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-stock-graph.jsonl) | HIP graph | attn: SDPA default dispatch (enable_gqa) over [visible slots; own] K/V; GEMM: hipBLASLt (separate q/k/v); cond mods per pass; patchify: MIOpen conv; norm/rope: eager torch | pass | 77.722 | 0 (graph replay) | final pass |
| [`mm-wp-stock-eager`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-stock-eager.jsonl) | eager | attn: SDPA default dispatch (enable_gqa) over [visible slots; own] K/V; GEMM: hipBLASLt (separate q/k/v); cond mods per pass; patchify: MIOpen conv; norm/rope: eager torch | pass | 91.185 | 10013 | final pass |
| [`mm-wp-compsd-c-ma`](results/world-frame-step-waypoint15-1b-f128/mm-wp-compsd-c-ma.jsonl) | compile max-autotune | attn: SDPA default dispatch (opbench: fastest here); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat; elementwise: inductor-fused | pass | 39.937 | 30 | exploration |
| [`mm-wp-comp-c-manc_graph`](results/world-frame-step-waypoint15-1b-f128/mm-wp-comp-c-manc_graph.jsonl) | compile max-autotune-no-cudagraphs + HIP graph | attn: AITER CK flash attention (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 40.234 | 0 (graph replay) | exploration |
| [`mm-wp-comp-c-manc`](results/world-frame-step-waypoint15-1b-f128/mm-wp-comp-c-manc.jsonl) | compile max-autotune-no-cudagraphs | attn: AITER CK flash attention (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 40.729 | 1590 | exploration |
| [`mm-wp-compsd-c-ro`](results/world-frame-step-waypoint15-1b-f128/mm-wp-compsd-c-ro.jsonl) | compile reduce-overhead | attn: SDPA default dispatch (opbench: fastest here); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat; elementwise: inductor-fused | pass | 41.030 | 30 | exploration |
| [`mm-wp-comp-c-default_graph`](results/world-frame-step-waypoint15-1b-f128/mm-wp-comp-c-default_graph.jsonl) | compile default + HIP graph | attn: AITER CK flash attention (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 41.194 | 0 (graph replay) | exploration |
| [`mm-wp-comp-c-ma`](results/world-frame-step-waypoint15-1b-f128/mm-wp-comp-c-ma.jsonl) | compile max-autotune | attn: AITER CK flash attention (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 43.300 | 30 | exploration |
| [`mm-wp-comp-c-default`](results/world-frame-step-waypoint15-1b-f128/mm-wp-comp-c-default.jsonl) | compile default | attn: AITER CK flash attention (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 43.511 | 1759 | exploration |
| [`mm-wp-comp-c-ro`](results/world-frame-step-waypoint15-1b-f128/mm-wp-comp-c-ro.jsonl) | compile reduce-overhead | attn: AITER CK flash attention (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 44.409 | 30 | exploration |
| [`mm-wp-bestsd-graph`](results/world-frame-step-waypoint15-1b-f128/mm-wp-bestsd-graph.jsonl) | HIP graph | attn: SDPA default dispatch; GEMM: hipBLASLt (fused QKV); cond mods hoisted; patchify/unpatchify as GEMM; norm: F.rms_norm; rope: eager | pass | 58.988 | 0 (graph replay) | exploration |
| [`mm-wp-best-eager`](results/world-frame-step-waypoint15-1b-f128/mm-wp-best-eager.jsonl) | eager | attn: AITER CK flash attention; GEMM: hipBLASLt (fused QKV); cond mods hoisted (one bmm for 5 passes); patchify/unpatchify as GEMM; norm: F.rms_norm; rope: eager | pass | 62.323 | 5635 | exploration |
| [`mm-wp-best-graph`](results/world-frame-step-waypoint15-1b-f128/mm-wp-best-graph.jsonl) | HIP graph | attn: AITER CK flash attention; GEMM: hipBLASLt (fused QKV); cond mods hoisted (one bmm for 5 passes); patchify/unpatchify as GEMM; norm: F.rms_norm; rope: eager | pass | 66.178 | 0 (graph replay) | exploration |

<!-- tables:end -->

## What was tried

The approach was kept deliberately simple: a few obvious options per op. Each option was first timed per op at the case's exact shapes (below), then end to end.

| Op slot | Options |
|---|---|
| Attention | PyTorch SDPA (default dispatch and its flash / mem-efficient / math backends); AITER CK/asm flash attention (`aiter.flash_attn_func`, `flash_attn_varlen_func` with device `cu_seqlens` for pi0.5's compacted keys); AITER Triton MHA; flash-attention 2.8.3 (Triton AMD backend); `flex_attention`; the reference math compiled by Inductor |
| Dense GEMV/GEMM | hipBLASLt and rocBLAS (`torch.backends.cuda.preferred_blas_library`); Inductor's Triton under `torch.compile`; AITER `tgemm` (tuned dispatch) and AITER Triton `gemm_a16w16`; fused QKV and gate/up weights |
| Quantized GEMV | dequant + hipBLASLt (the reference math); the harness Triton W8A16 kernel; a plain Triton W8/W4 GEMV (lor's kernel, unchanged); `torch._weight_int8pack_mm`; `torch._weight_int4pack_mm` (prepacked) |
| MoE experts | gather + bmm; lor's in-place Triton top-k expert GEMV; AITER `fused_moe` (CK 2-stage, pre-shuffled weights); `torch._grouped_mm` |
| Norms / activations | eager; AITER `rms_norm`, fused add + `rms_norm`, `silu_and_mul`, `gelu_tanh_and_mul`; Inductor fusion |
| Execution mode | eager; manual HIP graph (keyed on the input tensors); `torch.compile` default / `reduce-overhead` / `max-autotune` / `max-autotune-no-cudagraphs`, the last two also inside a manual HIP graph; Inductor `coordinate_descent_tuning`. AMD has no PDL. |

Weights that a serving system would preprocess once are cached, keyed on the identity of the input tensors, and rebuilt when the inputs change. That covers:
- fused QKV and gate/up concatenation;
- int4 repacking;
- AITER MoE weight shuffling;
- HIP graphs and compiled code.

## Main findings

- **The agent megakernel beats the best per-layer baseline on every case, by 1.02x to 4.2x.**
  - The largest gaps are dense (4.2x), the two quantized Gemma cases and MoE (2.3–2.4x), and pi0.5 (2.1x).
  - CSM (1.03x) and Waypoint (1.02x) are practically tied: there the best baseline (SDPA plus `torch.compile` max-autotune) is as fast as the agent.
  - On B300 the same comparison gave 0.92x to 2.15x, with the baseline ahead on Waypoint.
- **Execution mode matters far more than which library kernel is chosen.**
  - Every best baseline is `torch.compile` max-autotune-no-cudagraphs, inside a manual HIP graph except on Waypoint. That is the same winning mode as on B300.
  - Against the plain `torch.compile` sweep in [`../2026-11-26-torch-compile-baselines`](stock-torch-compile-sweep/), which used `torch.compile` modes over the reference and had no capture-safe step:

    | Case | Plain `torch.compile` best | Best per-layer baseline |
    |---|---|---|
    | MoE | 47.4 ms | 4.65 ms |
    | CSM | 98.6 ms | 6.79 ms |
    | Waypoint | 106 ms | 38.4 ms |
    | dense | 3.03 ms | 1.60 ms |

    Most of the gain comes from capture-safe steps: indices kept on device, no host syncs, K/V by `torch.cat`. Those let Inductor see one graph and let the whole step replay as one HIP graph.
- **HIP graphs work.** The evaluator's own graph baseline of the reference fails to capture (`hipErrorStreamCaptureUnsupported`), but capture-safe steps capture fine. That includes the harness's own `megabench.baselines` builder: dense, for example, runs at 7.8 ms under a manual graph.
- **Under `torch.compile`, library kernels mostly hurt or tie.**
  - Wrapping AITER or flash-attention kernels as custom ops breaks Inductor's fusion around them. Dense with AITER RMSNorm and fused weights, for example, ran at 1.88–1.95 ms against 1.67 ms for stock ops.
  - Inductor's Triton GEMVs beat hipBLASLt at batch 1 (2.7–5.2 µs vs 4.6–8 µs per layer GEMV). AITER `tgemm` dispatches to hipBLASLt for these shapes and gains nothing; rocBLAS is no faster.
- **Kernel choice matters where a single op is big or awkward:**
  - **MoE experts:** lor's in-place Triton kernel 29 µs vs AITER `fused_moe` 44 µs vs gather 178 µs per layer.
  - **Quantized GEMVs:** the Triton W8/W4 GEMV takes 3.8–14 µs. `torch._weight_int4pack_mm` works on ROCm and is close behind (5.2–18 µs). `torch._weight_int8pack_mm` is unusable at batch 1 (170–810 µs).
  - **pi0.5's masked attention:** the reference math, fused by Inductor, beats every flash kernel. Its 50 query rows against a ~1k key prefix are too small for them.
  - **Waypoint attention:** SDPA's default dispatch (163 µs) beats CK (183 µs) and the Triton kernels.

### Things that did not work on ROCm

- **AITER `fused_moe` needs pre-shuffled weights.** Without `shuffle_weight(w, (16, 16))`, the CK 2-stage kernel runs but returns wrong results for these shapes (relative error 1.4). With the shuffle it is correct (4e-3). See `code/env/moe_probe.py` and `results/micro/moe_probe.out`.
- **`torch._grouped_mm` cannot be captured in a HIP graph** (`operation not permitted when stream is capturing`), and it fails in the end-to-end step.
- **SDPA's mem-efficient backend has no kernel for CSM's decode shape**, and SDPA flash has none for pi0.5's masked 50x1018 d256 case.
- **The harness builder for the Gemma W8/W4 cases imports FlashInfer**, so `w8-harness-graph` and `w4-harness-graph` cannot run here.
- **`moe-tri-graph` failed correctness.** That is lor's Triton MoE inside a manual HIP graph without compile: its K/V writes are wrong. The same kernels under `torch.compile` (`moe-tri-*`, `moe-trinorm-*`) pass, so it is reported as a failure rather than investigated further.

## Per-op microbenchmarks

**LLM cases** (`code/llm/tools/micro.py`):
- Each candidate runs once per layer over the real stacked per-layer weights, so the weights stream from HBM, all captured in one HIP graph.
- The time is replay time / layers, in µs.
- `!` marks a relative L2 error above 5% against an FP32 computation of the same op.

**Multimodal cases** (`code/mm/lib/opbench.py`): 50 back-to-back calls in one HIP graph, median of 5 batches, in µs.

<!-- ops:start -->

#### dense (Qwen3-0.6B)

| gemv-dense | shape | `hipblaslt(W@x)` | `hipblaslt(F.linear)` | `rocblas(F.linear)` | `inductor-max-autotune` | `aiter.tgemm` | `aiter.triton.gemm_a16w16` |
|---|---|---|---|---|---|---|---|
| wq | [1, 2048, 1024] | 4.8 | 6.5 | 6.5 | **3.2** | 6.6 | 9.6 |
| wk | [1, 1024, 1024] | 4.9 | 6.7 | 6.5 | **2.7** | 6.4 | 9.2 |
| wv | [1, 1024, 1024] | 4.6 | 6.5 | 6.5 | **2.7** | 6.3 | 9.0 |
| wo | [1, 1024, 2048] | 5.8 | 8.5 | 8.6 | **2.9** | 8.5 | 17.3 |
| wg | [1, 3072, 1024] | 4.8 | 6.3 | 6.2 | **3.0** | 6.3 | 9.7 |
| wu | [1, 3072, 1024] | 4.7 | 6.3 | 6.3 | **3.0** | 6.3 | 9.7 |
| wd | [1, 1024, 3072] | 6.8 | 9.6 | 11.1 | **3.7** | 9.6 | 25.3 |
| wqkv(fused) | [1, 4096, 1024] | 4.9 | 6.4 | 6.4 | **3.5** | 6.4 | 9.8 |
| wgu(fused) | [1, 6144, 1024] | 6.5 | 8.4 | 8.4 | **4.3** | 8.4 | 10.0 |
| lm_head | [1, 151936, 1024] | 70.9 | 64.3 | 63.8 | **61.6** | 64.4 | 69.0 |

| attn-dense | shape | `ref` | `sdpa-auto` | `sdpa-math` | `sdpa-flash` | `sdpa-efficient` | `aiter` | `aiter-tri` | `fa2-tri` | `flex_attention(compiled)` |
|---|---|---|---|---|---|---|---|---|---|---|
| attention | [1, 16, 8, 128, 129] | 33.7 | **16.5** | 54.2 | 23.5 | 23.1 | 17.5 | 18.2 | 20.1 | 17.1 |

| norm-dense | shape | `aiter` | `ref(eager)` | `inductor` |
|---|---|---|---|---|
| rmsnorm | [1, 1024] | **2.2** | 20.0 | 2.2 |


#### MoE (Qwen3-30B-A3B)

| gemv-moe | shape | `hipblaslt(W@x)` | `hipblaslt(F.linear)` | `rocblas(F.linear)` | `inductor-max-autotune` | `aiter.tgemm` | `aiter.triton.gemm_a16w16` |
|---|---|---|---|---|---|---|---|
| wq | [1, 4096, 2048] | 8.0 | 12.0 | 12.0 | **5.2** | 12.0 | 17.6 |
| wk | [1, 512, 2048] | 5.4 | 8.4 | 8.4 | **3.4** | 8.5 | 17.0 |
| wv | [1, 512, 2048] | 5.4 | 8.4 | 8.4 | **3.4** | 8.4 | 17.2 |
| wo | [1, 2048, 4096] | 11.0 | 11.2 | 14.8 | **5.0** | 11.2 | 31.9 |
| wqkv(fused) | [1, 5120, 2048] | 8.5 | 11.8 | 13.4 | **6.2** | 11.7 | 18.2 |
| wrt(router) | [1, 128, 2048] | 4.9 | 6.9 | 5.4 | **2.9** | 6.9 | 16.2 |
| lm_head | [1, 151936, 2048] | 117.2 | 127.6 | 127.5 | **105.7** | 129.1 | 124.7 |

| attn-moe | shape | `ref` | `sdpa-auto` | `sdpa-math` | `sdpa-flash` | `sdpa-efficient` | `aiter` | `aiter-tri` | `fa2-tri` | `flex_attention(compiled)` |
|---|---|---|---|---|---|---|---|---|---|---|
| attention | [1, 32, 4, 128, 129] | 35.8 | **16.5** | 55.2 | 24.2 | 23.8 | 17.1 | 17.6 | 19.8 | 21.4 |

| moe | shape | `gather(index_select)+bmm` | `triton-inplace(llmbl)` | `torch._grouped_mm` | `aiter.fused_moe(shuffled)` | `eager(fp32 gemv+topk+softmax)` | `inductor` |
|---|---|---|---|---|---|---|---|
| experts | [1, 128, 8, 768, 2048] | 178.4 | **29.0** | ERR | 44.2 |  |  |
| router | [128, 2048] |  |  |  |  | 27.8 | **22.1** |


#### quant W8 (Gemma3-4B)

| quant-w8 | shape | `dequant+cublas (reference math)` | `triton-gemv(llmbl)` | `triton-w8a16(harness)` | `torch._weight_int8pack_mm (bf16 scales)` | `prepacked bf16 dequant + cublas (NOT W8A16 traffic)` |
|---|---|---|---|---|---|---|
| wq | [1, 2048, 2560] | 35.9 | **4.2** | 8.9 | 208.0 | 8.4 |
| wk | [1, 1024, 2560] | 30.3 | **3.8** | 8.9 | 209.1 | 6.3 |
| wo | [1, 2560, 2048] | 36.1 | **3.9** | 9.0 | 168.2 | 7.9 |
| wg | [1, 10240, 2560] | 134.2 | **10.2** | 13.6 | 244.8 | 14.8 |
| wd | [1, 2560, 10240] | 140.0 | **13.7** | 15.2 | 808.2 | 23.9 |

| attn-w8 | shape | `ref` | `sdpa-auto` | `sdpa-math` | `sdpa-flash` | `sdpa-efficient` | `aiter` | `aiter-tri` | `fa2-tri` | `flex_attention(compiled)` |
|---|---|---|---|---|---|---|---|---|---|---|
| attention | [1, 8, 4, 256, 129] | 39.8 | 22.2 | 62.3 | 29.8 | 29.5 | 32.4 | 35.9 | 24.7 | **21.2** |

| norm-w8 | shape | `aiter` | `ref(eager)` | `inductor` |
|---|---|---|---|---|
| rmsnorm | [1, 2560] | 9.3 | 25.0 | **2.4** |


#### quant W4 (Gemma3-4B)

| quant-w4 | shape | `dequant+cublas (reference math)` | `triton-gemv(llmbl)` | `torch._weight_int4pack_mm (tinygemm, g128, bf16 scales)` |
|---|---|---|---|---|
| wq | [1, 2048, 2560] | 72.8 | **5.1** | 5.8 |
| wk | [1, 1024, 2560] | 57.1 | **4.5** | 5.6 |
| wo | [1, 2560, 2048] | 73.3 | **4.3** | 5.2 |
| wg | [1, 10240, 2560] | 222.8 | **9.8** | 11.3 |
| wd | [1, 2560, 10240] | 231.6 | **14.4** | 18.0 |


#### CSM-1B

| slot | backends (us per call in a HIP graph; best in bold) |
|---|---|
| backbone attn decode 1x129 32/8 d64 | `eager-bf16-scores(ref)` 27.75, **`sdpa-default` 7.99**, `sdpa-math` 49.36, `sdpa-efficient` 15.1, `sdpa-flash` 15.17, `flash:ck` 9.95, `flash:aiter-tri` 9.66, `flash:fa2-tri` 12.24, `flex_attention(compiled)` 15.12 |
| depth attn decode 1x16 8/2 d128 (mid of 1..32) | `eager-bf16-scores(ref)` 24.82, **`sdpa-default` 3.98**, `sdpa-math` 42.05, `sdpa-efficient` 10.5, `sdpa-flash` 11.01, `flash:ck` 8.27, `flash:aiter-tri` 8.53, `flash:fa2-tri` 8.7, `flex_attention(compiled)` 24.51 |
| backbone qkv gemv 1x3072x2048 | `hipblaslt(torch.bfloat16)` 8.23, `rocblas(torch.bfloat16)` 6.47, `aiter.tgemm` 8.19, `aiter.triton.gemm_a16w16` 13.59, **`inductor-max-autotune` 3.26** |
| backbone gate/up gemv 1x16384x2048 | `hipblaslt(torch.bfloat16)` 12.88, `rocblas(torch.bfloat16)` 12.83, `aiter.tgemm` 12.81, `aiter.triton.gemm_a16w16` 19.59, **`inductor-max-autotune` 10.88** |
| backbone down gemv 1x2048x8192 | `hipblaslt(torch.bfloat16)` 13.48, `rocblas(torch.bfloat16)` 18.19, `aiter.tgemm` 13.45, `aiter.triton.gemm_a16w16` 53.49, **`inductor-max-autotune` 4.36** |
| depth gate/up gemv 1x16384x1024 | `hipblaslt(torch.bfloat16)` 8.66, `rocblas(torch.bfloat16)` 8.45, `aiter.tgemm` 8.45, `aiter.triton.gemm_a16w16` 9.64, **`inductor-max-autotune` 3.9** |
| depth down gemv 1x1024x8192 | `hipblaslt(torch.bfloat16)` 8.68, `rocblas(torch.bfloat16)` 8.67, `aiter.tgemm` 8.51, `aiter.triton.gemm_a16w16` 48.84, **`inductor-max-autotune` 3.6** |
| codebook head gemv 1x2051x1024 (x@W) | **`hipblaslt(torch.bfloat16)` 6.1**, `rocblas(torch.bfloat16)` 6.17, `inductor-max-autotune` 6.14 |
| rmsnorm 1x2048 | `eager` 18.37, `torch.compile` 2.68, **`aiter.rms_norm` 2.34**, `F.rms_norm` 3.59 |
| silu_and_mul 1x8192 | `eager` 4.98, **`torch.compile` 2.34**, `aiter.silu_and_mul` 2.42 |

#### pi0.5

| slot | backends (us per call in a HIP graph; best in bold) |
|---|---|
| expert attn 50x1018 8/1 d256 masked | **`eager-bf16-scores(ref)` 62.52**, `sdpa-default` 100.35, `sdpa-math` 101.23, `sdpa-efficient` 107.47, `sdpa-flash` ERR, `flash-varlen:ck(compacted)` 76.15, `flash-varlen:aiter-tri(compacted)` 94.8, `flash-varlen:fa2-tri(compacted)` 76.09, `flex_attention(compiled)` ERR |
| qkv 50x2560x1024 | `hipblaslt(torch.bfloat16)` 5.97, `rocblas(torch.bfloat16)` 6.02, `aiter.tgemm` 6.0, `aiter.triton.gemm_a16w16` 9.1, **`inductor-max-autotune` 4.35** |
| gate/up 50x8192x1024 | `hipblaslt(torch.bfloat16)` 7.29, `rocblas(torch.bfloat16)` 7.21, `aiter.tgemm` 7.16, `aiter.triton.gemm_a16w16` 10.07, **`inductor-max-autotune` 6.1** |
| down 50x1024x4096 | `hipblaslt(torch.bfloat16)` 9.22, **`rocblas(torch.bfloat16)` 8.24**, `aiter.tgemm` 9.4, `aiter.triton.gemm_a16w16` 26.95, `inductor-max-autotune` 10.2 |
| o_proj 50x1024x2048 | `hipblaslt(torch.bfloat16)` 8.29, `rocblas(torch.bfloat16)` 6.84, `aiter.tgemm` 8.51, `aiter.triton.gemm_a16w16` 14.81, **`inductor-max-autotune` 5.24** |
| adaRMS mod fp32 1x3072x1024 (per step) | `hipblaslt(torch.float32)` 6.13, `rocblas(torch.float32)` 18.38, **`inductor-max-autotune` 3.14** |
| adaRMS mod fp32 10x3072x1024 (hoisted) | **`hipblaslt(torch.float32)` 6.67**, `rocblas(torch.float32)` 18.5, `inductor-max-autotune` 9.08 |
| gelu_tanh_and_mul 50x4096 | `eager` 7.02, **`torch.compile` 2.53**, `aiter.gelu_tanh_and_mul` 2.69 |

#### Waypoint-1.5-1B

| slot | backends (us per call in a HIP graph; best in bold) |
|---|---|
| attn 512x8192 32/16 d64 (all layers) | `eager-bf16-scores(ref)` 855.36, **`sdpa-default` 163.02**, `sdpa-math` 1398.05, `sdpa-efficient` 203.24, `sdpa-flash` 204.51, `flash:ck` 182.66, `flash:aiter-tri` 170.72, `flash:fa2-tri` 298.1, `flex_attention(compiled)` 331.68 |
| qkv 512x4096x2048 | `hipblaslt(torch.bfloat16)` 22.95, **`rocblas(torch.bfloat16)` 21.11**, `aiter.tgemm` 22.84, `aiter.triton.gemm_a16w16` 65.04, `inductor-max-autotune` 21.17 |
| o_proj 512x2048x2048 | `hipblaslt(torch.bfloat16)` 12.48, `rocblas(torch.bfloat16)` 12.3, **`aiter.tgemm` 12.15**, `aiter.triton.gemm_a16w16` 60.31, `inductor-max-autotune` 13.88 |
| fc1 512x8192x2048 | `hipblaslt(torch.bfloat16)` 26.64, **`rocblas(torch.bfloat16)` 26.31**, `aiter.tgemm` 26.53, `aiter.triton.gemm_a16w16` 68.8, `inductor-max-autotune` 27.47 |
| fc2 512x2048x8192 | **`hipblaslt(torch.bfloat16)` 37.9**, `rocblas(torch.bfloat16)` 69.81, `aiter.tgemm` 38.2, `aiter.triton.gemm_a16w16` 243.81, `inductor-max-autotune` 38.55 |
| cond mod 1x6144x2048 (per pass) | `hipblaslt(torch.bfloat16)` 8.97, `rocblas(torch.bfloat16)` 7.87, `aiter.tgemm` 9.19, `aiter.triton.gemm_a16w16` 16.22, **`inductor-max-autotune` 4.11** |
| rms (no weight) 512x2048 | `eager` 29.66, **`torch.compile` 3.04**, `aiter.rms_norm` 3.13, `F.rms_norm` 3.86 |
| per-head rms (no weight) 16384x64 | `eager` 31.62, **`torch.compile` 2.46**, `aiter.rms_norm` 5.71, `F.rms_norm` 13.36 |

<!-- ops:end -->

## Layout

- **`results/<case>/<variant>.jsonl` (+ `.log`):** every scored record. `final-*` are the final-pass reruns; the rest are exploration runs (REPS=20 as well).
- **`results/micro/`:** the per-op benchmarks (`*.jsonl`) and the AITER smoke test and MoE probe outputs.
- **`code/llm/`:** dense, MoE, quant.
  - **`lib/llmbl/`:** the capture-safe decode steps (`steps.py`), per-op backends (`ops.py`), Triton kernels (`kernels.py`) and execution modes (`runner.py`).
  - **`variants.py` + `variants_extra.json`:** the variant registry; `subs/` holds the generated submissions.
  - **`tools/micro.py`:** the per-op benchmarks.
- **`code/mm/`:** CSM, pi0.5, Waypoint.
  - **`lib/`:** the capture-safe steps (`csm.py`, `pi05.py`, `wp.py`), ROCm attention and AITER ops (`mmcommon.py`) and `opbench.py`.
  - **`variants.py` + `variants_extra.json`:** the variant registry, with generated submissions in `subs/`.
- **`code/bin/`:** the Slurm job scripts.
  - `run.sh` grades one item in the campaign image, with no network and the trusted evaluator read-only.
  - `queue.sbatch` works through a queue file on one node and skips finished items.
  - `code/queues/` holds the queues that were run.
- **`code/env/`:** the AITER / flash-attention smoke test and the MoE convention probe.
- **Table generators:**
  - `code/make_tables.py` regenerates the summary and per-case tables above: `python3.12 code/make_tables.py results README.md`.
  - `code/op_tables.py` prints the per-op tables.

Paths in the scripts and generated submissions are the cluster paths the runs used. AITER and flash-attention were installed next to the image, not into it (`pip install --target`, mounted at grading time).
