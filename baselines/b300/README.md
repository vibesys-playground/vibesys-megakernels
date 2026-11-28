# Non-agent baselines on 1x B300

How fast can the 7 cases go **without an agent**: library kernels chosen per layer, run under every reasonable execution mode, plus Mirage MPK. Each baseline is a `submission.py` scored by the same trusted `megabench evaluate` (harness `the MegaBench harness@da893c8`) that graded the agents: 3 fresh-seed correctness trials with input-preservation checks, CUDA-event timing, and the eager PyTorch reference timed in the same process. A correct baseline reports `status: non_megakernel` because it uses many kernel launches; it counts as valid when its correctness check passes. All runs: one VM with 1x NVIDIA B300 SXM6 AC, torch 2.13.0+cu130, triton 3.7.1, flashinfer-python 0.7.6, flash-attn-4 4.0.0b41, Mirage `mpk` branch @ `ed771bd`.

**Status (2026-11-26):** complete. Every number in the summary comes from the quiet final pass at REPS=20 (finalists, stock rows and all 7 agent megakernels rerun one at a time on the same idle VM, log `code/common/final_pass.log`) unless starred; variants that only had REPS=5 exploration runs are listed with Reps=5 in the per-case tables. Variants that fail correctness in the final pass are shown as FAIL even if they passed during exploration (the MoE check is sensitive to BF16 near-ties).

## Summary

<!-- tables:start -->
| Case | Agent (Claude Code Opus 5.5 + VibeSys DnC, 5 h) | Best valid baseline | its mode | MPK | Stock PyTorch eager → CUDA graph | Agent vs best baseline |
|---|---|---|---|---|---|---|
| dense | **0.489** | **0.893** | compile max-autotune-no-cudagraphs + CUDA graph + PDL | 1.631 (strict) / 1.401 (loose) | 8.077 → 3.630 | 1.83x |
| moe | **1.891** | **3.299** | compile max-autotune-no-cudagraphs + CUDA graph | 5.280 (strict) | 21.700 → 16.116 | 1.74x |
| quant-w8 | **1.489** | **3.033** | compile max-autotune-no-cudagraphs + CUDA graph + PDL | cannot express | 27.581 → 25.884 | 2.04x |
| quant-w4 | **1.287** | **2.767** | compile max-autotune-no-cudagraphs + CUDA graph + PDL | cannot express | 42.925 → 39.976 | 2.15x |
| csm | **3.104** | **4.498** | compile max-autotune-no-cudagraphs + CUDA graph + PDL | cannot express | 35.929 → 12.736 | 1.45x |
| pi05 | **8.092** | **9.386** | compile max-autotune-no-cudagraphs + CUDA graph + PDL | cannot express | 74.802 → 37.431 | 1.16x |
| waypoint | **19.083** | **17.551** | compile max-autotune-no-cudagraphs + CUDA graph | cannot express | 46.651 → 42.313 | 0.92x |

## All variants

### dense (`dense-step-qwen3-06b-b1-s128`)

| Variant | Mode | PDL | Kernels | Check | p50 ms | Launches | Reps |
|---|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/dense-step-qwen3-06b-b1-s128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) |  | see the experiment directory | pass | 0.489 | 1 | 20 |
| [`llm-bestc-cmancg-pdl1`](results/dense-step-qwen3-06b-b1-s128/final-llm-bestc-cmancg-pdl1.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | on | fuse: True, attn: fi, gemv: fi-cute-dsl | pass | 0.893 | 367 | 20 |
| [`llm-bestc-cro-pdl1`](results/dense-step-qwen3-06b-b1-s128/final-llm-bestc-cro-pdl1.jsonl) | compile reduce-overhead | on | fuse: True, attn: fi, gemv: fi-cute-dsl | pass | 0.976 | 368 | 20 |
| [`llm-stock-cmancg-pdl0`](results/dense-step-qwen3-06b-b1-s128/final-llm-stock-cmancg-pdl0.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | off | attn: sdpa-auto | pass | 0.976 | 339 | 20 |
| [`mpk-native-builder-splitk-w128s40`](results/dense-step-qwen3-06b-b1-s128/mpk-native-builder-splitk-w128s40-r20.jsonl) | MPK persistent kernel | off | engine: Mirage MPK mpk-branch ed771bd (sm_103 via SM100 task graph), model_graph: Qwen3 dense (upstream Qwen3Builder), attention: MPK paged_attention_sm100 (onl | loose | 1.401 | 8 | 20 |
| [`llm-best-graph-pdl1`](results/dense-step-qwen3-06b-b1-s128/final-llm-best-graph-pdl1.jsonl) | CUDA graph | on | fuse: True, norm: fi, attn: fi, gemv: fi-cute-dsl | pass | 1.463 | 708 | 20 |
| [`mpk-native-builder-w128s16`](results/dense-step-qwen3-06b-b1-s128/final-mpk-native-builder-w128s16.jsonl) | MPK persistent kernel | off | engine: Mirage MPK mpk-branch ed771bd (sm_103 via SM100 task graph), model_graph: Qwen3 dense (upstream Qwen3Builder), attention: MPK paged_attention_sm100 (onl | strict | 1.631 | 8 | 20 |
| [`mpk-native-builder-w128s40`](results/dense-step-qwen3-06b-b1-s128/mpk-native-builder-w128s40.jsonl) | MPK persistent kernel |  |  | strict | 1.650 | 8 | 5 |
| [`mpk-native-builder`](results/dense-step-qwen3-06b-b1-s128/final-mpk-native-builder.jsonl) | MPK persistent kernel | off | engine: Mirage MPK mpk-branch ed771bd (sm_103 via SM100 task graph), model_graph: Qwen3 dense (upstream Qwen3Builder), attention: MPK paged_attention_sm100 (onl | strict | 1.695 | 8 | 20 |
| [`llm-stock-graph-pdl0`](results/dense-step-qwen3-06b-b1-s128/final-llm-stock-graph-pdl0.jsonl) | CUDA graph | off | stock PyTorch: SDPA + cuBLAS + eager ops | pass | 3.630 | 1809 | 20 |
| [`llm-harness-graph-pdl0`](results/dense-step-qwen3-06b-b1-s128/llm-harness-graph-pdl0.jsonl) | CUDA graph | off | megabench.baselines capture-safe builder (harness) | pass | 4.093 | 2117 | 5 |
| [`llm-stock-eager-pdl0`](results/dense-step-qwen3-06b-b1-s128/final-llm-stock-eager-pdl0.jsonl) | eager | off | stock PyTorch: SDPA + cuBLAS + eager ops | pass | 8.077 | 1809 | 20 |

### moe (`moe-step-qwen3-30b-a3b-b1-s128`)

| Variant | Mode | PDL | Kernels | Check | p50 ms | Launches | Reps |
|---|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/moe-step-qwen3-30b-a3b-b1-s128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) |  | see the experiment directory | pass | 1.891 | 1 | 20 |
| [`llm-stock-cmancg-pdl0`](results/moe-step-qwen3-30b-a3b-b1-s128/final-llm-stock-cmancg-pdl0.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | off | attn: sdpa-auto | pass | 3.299 | 771 | 20 |
| [`llm-bestg-cmancg-pdl1`](results/moe-step-qwen3-30b-a3b-b1-s128/final-llm-bestg-cmancg-pdl1.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | on | fuse: True, attn: fi, gemv: fi-cute-dsl, moe: gather | pass | 3.313 | 771 | 20 |
| [`llm-bestc-cmancg-pdl1`](results/moe-step-qwen3-30b-a3b-b1-s128/final-llm-bestc-cmancg-pdl1.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | on | fuse: True, attn: fi, moe: triton, gemv: fi-cute-dsl | pass | 3.607 | 771 | 20 |
| [`llm-best-graph-pdl1`](results/moe-step-qwen3-30b-a3b-b1-s128/final-llm-best-graph-pdl1.jsonl) | CUDA graph | on | fuse: True, norm: fi, attn: fi, moe: triton, gemv: fi-cute-dsl | pass | 4.544 | 1400 | 20 |
| [`mpk-native-graph`](results/moe-step-qwen3-30b-a3b-b1-s128/final-mpk-native-graph.jsonl) | MPK persistent kernel | off | engine: Mirage MPK mpk-branch ed771bd (sm_103 via SM100 task graph), model_graph: Qwen3-30B-A3B MoE (upstream demo_30B_A3B graph), attention: MPK paged_attentio | strict | 5.280 | 8 | 20 |
| [`mpk-native-graph-w128s40`](results/moe-step-qwen3-30b-a3b-b1-s128/mpk-native-graph-w128s40.jsonl) | MPK persistent kernel |  |  | strict | 5.297 | 8 | 5 |
| [`llm-stock-graph-pdl0`](results/moe-step-qwen3-30b-a3b-b1-s128/final-llm-stock-graph-pdl0.jsonl) | CUDA graph | off | stock PyTorch: SDPA + cuBLAS + eager ops | pass | 16.116 | 4961 | 20 |
| [`llm-harness-graph-pdl0`](results/moe-step-qwen3-30b-a3b-b1-s128/llm-harness-graph-pdl0.jsonl) | CUDA graph | off | megabench.baselines capture-safe builder (harness) | pass | 17.043 | 5489 | 5 |
| [`llm-stock-eager-pdl0`](results/moe-step-qwen3-30b-a3b-b1-s128/final-llm-stock-eager-pdl0.jsonl) | eager | off | stock PyTorch: SDPA + cuBLAS + eager ops | pass | 21.700 | 4961 | 20 |
| [`mpk-native-graph-splitk-w128s40`](results/moe-step-qwen3-30b-a3b-b1-s128/final-mpk-native-graph-splitk-w128s40.jsonl) | MPK persistent kernel | off | engine: Mirage MPK mpk-branch ed771bd (sm_103 via SM100 task graph), model_graph: Qwen3-30B-A3B MoE (upstream demo_30B_A3B graph), attention: MPK paged_attentio | fail | – | – | – |

### quant-w8 (`quant-step-gemma3-4b-w8-b1-s128`)

| Variant | Mode | PDL | Kernels | Check | p50 ms | Launches | Reps |
|---|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/quant-step-gemma3-4b-w8-b1-s128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) |  | see the experiment directory | pass | 1.489 | 1 | 20 |
| [`llm-bestc-cmancg-pdl1`](results/quant-step-gemma3-4b-w8-b1-s128/final-llm-bestc-cmancg-pdl1.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | on | quant: triton, attn: fi | pass | 3.033 | 547 | 20 |
| [`llm-stock-cmancg-pdl0`](results/quant-step-gemma3-4b-w8-b1-s128/final-llm-stock-cmancg-pdl0.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | off | quant: dequant, attn: sdpa-auto | pass | 3.095 | 445 | 20 |
| [`llm-best-graph-pdl0`](results/quant-step-gemma3-4b-w8-b1-s128/final-llm-best-graph-pdl0.jsonl) | CUDA graph | off | quant: triton, attn: fi, norm: fi | pass | 3.591 | 1029 | 20 |
| [`llm-bestc-cro-pdl1`](results/quant-step-gemma3-4b-w8-b1-s128/final-llm-bestc-cro-pdl1.jsonl) | compile reduce-overhead | on | quant: triton, attn: fi | pass | 3.694 | 548 | 20 |
| [`llm-harness-graph-pdl0`](results/quant-step-gemma3-4b-w8-b1-s128/llm-harness-graph-pdl0.jsonl) | CUDA graph | off | megabench.baselines capture-safe builder (harness) | pass | 7.888 | 4197 | 5 |
| [`llm-stock-graph-pdl0`](results/quant-step-gemma3-4b-w8-b1-s128/final-llm-stock-graph-pdl0.jsonl) | CUDA graph | off | stock PyTorch: SDPA + cuBLAS + eager ops | pass | 25.884 | 3929 | 20 |
| [`llm-stock-eager-pdl0`](results/quant-step-gemma3-4b-w8-b1-s128/final-llm-stock-eager-pdl0.jsonl) | eager | off | stock PyTorch: SDPA + cuBLAS + eager ops | pass | 27.581 | 3929 | 20 |

### quant-w4 (`quant-step-gemma3-4b-w4-b1-s128`)

| Variant | Mode | PDL | Kernels | Check | p50 ms | Launches | Reps |
|---|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/quant-step-gemma3-4b-w4-b1-s128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) |  | see the experiment directory | pass | 1.287 | 1 | 20 |
| [`llm-bestc-cmancg-pdl1`](results/quant-step-gemma3-4b-w4-b1-s128/final-llm-bestc-cmancg-pdl1.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | on | quant: int4pack, attn: fi | pass | 2.767 | 547 | 20 |
| [`llm-best-graph-pdl0`](results/quant-step-gemma3-4b-w4-b1-s128/final-llm-best-graph-pdl0.jsonl) | CUDA graph | off | quant: int4pack, attn: fi, norm: fi | pass | 3.314 | 1029 | 20 |
| [`llm-bestc-cro-pdl1`](results/quant-step-gemma3-4b-w4-b1-s128/final-llm-bestc-cro-pdl1.jsonl) | compile reduce-overhead | on | quant: int4pack, attn: fi | pass | 3.454 | 548 | 20 |
| [`llm-stock-cmancg-pdl0`](results/quant-step-gemma3-4b-w4-b1-s128/final-llm-stock-cmancg-pdl0.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | off | quant: dequant, attn: sdpa-auto | pass | 4.689 | 581 | 20 |
| [`llm-stock-graph-pdl0`](results/quant-step-gemma3-4b-w4-b1-s128/final-llm-stock-graph-pdl0.jsonl) | CUDA graph | off | stock PyTorch: SDPA + cuBLAS + eager ops | pass | 39.976 | 5595 | 20 |
| [`llm-harness-graph-pdl0`](results/quant-step-gemma3-4b-w4-b1-s128/llm-harness-graph-pdl0.jsonl) | CUDA graph | off | megabench.baselines capture-safe builder (harness) | pass | 41.421 | 6203 | 5 |
| [`llm-stock-eager-pdl0`](results/quant-step-gemma3-4b-w4-b1-s128/final-llm-stock-eager-pdl0.jsonl) | eager | off | stock PyTorch: SDPA + cuBLAS + eager ops | pass | 42.925 | 5595 | 20 |

### csm (`tts-frame-step-csm-1b-b1-s128`)

| Variant | Mode | PDL | Kernels | Check | p50 ms | Launches | Reps |
|---|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/tts-frame-step-csm-1b-b1-s128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) |  | see the experiment directory | pass | 3.104 | 1 | 20 |
| [`mm-csm-comp-c-manc_graph-pdl`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-comp-c-manc_graph-pdl.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | on | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen; norm/rope/act: inductor-fused; inductor triton.enable_pdl=True | pass | 4.498 | 1597 | 20 |
| [`mm-csm-comp-c-manc_graph`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-comp-c-manc_graph.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | off | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused | pass | 4.752 | 1597 | 20 |
| [`mm-csm-comp-c-manc`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-comp-c-manc.jsonl) | compile max-autotune-no-cudagraphs | off | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused | pass | 5.514 | 1597 | 20 |
| [`mm-csm-comp-c-ma`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-comp-c-ma.jsonl) | compile max-autotune | off | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused | pass | 5.727 | 1685 | 20 |
| [`mm-csm-fiops-graph-pdl`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-fiops-graph-pdl.jsonl) | CUDA graph | on | attn: FlashInfer single_decode; GEMV: cuBLAS (fused QKV, fused gate/up); norm: FlashInfer rmsnorm + fused_add_rmsnorm; rope: FlashInfer apply_rope_with_cos_sin_ | pass | 5.913 | 1929 | 20 |
| [`mm-csm-comp-c-default_graph`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-comp-c-default_graph.jsonl) | compile default + CUDA graph | off | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused | pass | 6.049 | 1915 | 20 |
| [`mm-csm-fiops-graph`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-fiops-graph.jsonl) | CUDA graph | off | attn: FlashInfer single_decode; GEMV: cuBLAS (fused QKV, fused gate/up); norm: FlashInfer rmsnorm + fused_add_rmsnorm; rope: FlashInfer apply_rope_with_cos_sin_ | pass | 6.236 | 1929 | 20 |
| [`mm-csm-comp-c-ro`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-comp-c-ro.jsonl) | compile reduce-overhead | off | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused | pass | 7.048 | 2003 | 20 |
| [`mm-csm-comp-c-default`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-comp-c-default.jsonl) | compile default | off | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused | pass | 9.173 | 1915 | 20 |
| [`mm-csm-stock-graph`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-stock-graph.jsonl) | CUDA graph | off | attn: SDPA default dispatch (enable_gqa); GEMV: cuBLAS (separate q/k/v, gate/up); norm/rope/act: eager torch | pass | 12.736 | 6360 | 20 |
| [`mm-csm-fiops-eager`](results/tts-frame-step-csm-1b-b1-s128/mm-csm-fiops-eager.jsonl) | eager | off | attn: FlashInfer single_decode; GEMV: cuBLAS (fused QKV, fused gate/up); norm: FlashInfer rmsnorm + fused_add_rmsnorm; rope: FlashInfer apply_rope_with_cos_sin_ | pass | 16.516 | 1929 | 5 |
| [`mm-csm-stock-eager`](results/tts-frame-step-csm-1b-b1-s128/final-mm-csm-stock-eager.jsonl) | eager | off | attn: SDPA default dispatch (enable_gqa); GEMV: cuBLAS (separate q/k/v, gate/up); norm/rope/act: eager torch | pass | 35.929 | 6360 | 20 |

### pi05 (`vla-action-step-pi05-b1`)

| Variant | Mode | PDL | Kernels | Check | p50 ms | Launches | Reps |
|---|---|---|---|---|---|---|---|
| [`agent-dnc5h`](results/vla-action-step-pi05-b1/final-agent-dnc5h.jsonl) | agent megakernel (one launch) |  | see the experiment directory | pass | 8.092 | 1 | 20 |
| [`mm-pi05-comp-c-manc_graph-pdl`](results/vla-action-step-pi05-b1/final-mm-pi05-comp-c-manc_graph-pdl.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | on | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; elementwise inductor-fused; inductor triton.enable_pdl=Tru | pass | 9.386 | 2741 | 20 |
| [`mm-pi05-comp-c-default_graph`](results/vla-action-step-pi05-b1/final-mm-pi05-comp-c-default_graph.jsonl) | compile default + CUDA graph | off | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 9.579 | 2561 | 20 |
| [`mm-pi05-comp-c-ro`](results/vla-action-step-pi05-b1/final-mm-pi05-comp-c-ro.jsonl) | compile reduce-overhead | off | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 9.935 | 2586 | 20 |
| [`mm-pi05-comp-c-manc_graph`](results/vla-action-step-pi05-b1/final-mm-pi05-comp-c-manc_graph.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | off | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 9.998 | 2741 | 20 |
| [`mm-pi05-compbuf-c-default_graph`](results/vla-action-step-pi05-b1/mm-pi05-compbuf-c-default_graph.jsonl) |  |  |  | pass | 10.226 | 2651 | 5 |
| [`mm-pi05-compbuf-c-manc_graph`](results/vla-action-step-pi05-b1/mm-pi05-compbuf-c-manc_graph.jsonl) |  |  |  | pass | 10.296 | 2651 | 5 |
| [`mm-pi05-comp-c-ma`](results/vla-action-step-pi05-b1/final-mm-pi05-comp-c-ma.jsonl) | compile max-autotune | off | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 10.374 | 2766 | 20 |
| [`mm-pi05-fiops-graph-pdl`](results/vla-action-step-pi05-b1/final-mm-pi05-fiops-graph-pdl.jsonl) | CUDA graph | on | attn: FA4 CuTe-DSL varlen (keys compacted, seqused_k); GEMM: cuBLAS (fused QKV, gate/up); adaRMS mods+time MLP hoisted (batched over 10 steps); rope: FlashInfer | pass | 19.618 | 6878 | 20 |
| [`mm-pi05-fiops-graph`](results/vla-action-step-pi05-b1/final-mm-pi05-fiops-graph.jsonl) | CUDA graph | off | attn: FA4 CuTe-DSL varlen (keys compacted, seqused_k); GEMM: cuBLAS (fused QKV, gate/up); adaRMS mods+time MLP hoisted (batched over 10 steps); rope: FlashInfer | pass | 19.678 | 6878 | 20 |
| [`mm-pi05-stock-graph`](results/vla-action-step-pi05-b1/final-mm-pi05-stock-graph.jsonl) | CUDA graph | off | attn: SDPA default dispatch with bool mask; GEMM: cuBLAS (separate q/k/v, gate/up); adaRMS mods per step; norm/rope/act: eager torch | pass | 37.431 | 12853 | 20 |
| [`mm-pi05-fiops-eager`](results/vla-action-step-pi05-b1/mm-pi05-fiops-eager.jsonl) | eager | off | attn: FA4 CuTe-DSL varlen (keys compacted, seqused_k); GEMM: cuBLAS (fused QKV, gate/up); adaRMS mods+time MLP hoisted (batched over 10 steps); rope: FlashInfer | pass | 50.557 | 6878 | 5 |
| [`mm-pi05-stock-eager`](results/vla-action-step-pi05-b1/final-mm-pi05-stock-eager.jsonl) | eager | off | attn: SDPA default dispatch with bool mask; GEMM: cuBLAS (separate q/k/v, gate/up); adaRMS mods per step; norm/rope/act: eager torch | pass | 74.802 | 12853 | 20 |

### waypoint (`world-frame-step-waypoint15-1b-f128`)

| Variant | Mode | PDL | Kernels | Check | p50 ms | Launches | Reps |
|---|---|---|---|---|---|---|---|
| [`mm-wp-comp-c-manc_graph`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-comp-c-manc_graph.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | off | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 17.551 | 1655 | 20 |
| [`mm-wp-comp-c-manc_graph-pdl`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-comp-c-manc_graph-pdl.jsonl) | compile max-autotune-no-cudagraphs + CUDA graph | on | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; elementwise inductor-fused; inductor triton.enable_pdl=True | pass | 17.589 | 1655 | 20 |
| [`mm-wp-comp-c-default_graph`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-comp-c-default_graph.jsonl) | compile default + CUDA graph | off | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 18.002 | 1668 | 20 |
| [`mm-wp-comp-c-ma`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-comp-c-ma.jsonl) | compile max-autotune | off | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 18.852 | 1684 | 20 |
| [`agent-dnc5h`](results/world-frame-step-waypoint15-1b-f128/final-agent-dnc5h.jsonl) | agent megakernel (one launch) |  | see the experiment directory | pass | 19.083 | 1 | 20 |
| [`mm-wp-comp-c-ro`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-comp-c-ro.jsonl) | compile reduce-overhead | off | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused | pass | 19.354 | 1697 | 20 |
| [`mm-wp-best-graph`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-best-graph.jsonl) | CUDA graph | off | attn: FA4 CuTe-DSL; GEMM: cuBLAS (fused QKV); cond mods hoisted (one bmm for 5 passes); patchify/unpatchify as cuBLAS GEMM; norm: F.rms_norm; rope: eager | pass | 28.185 | 5519 | 20 |
| [`mm-wp-best-eager`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-best-eager.jsonl) | eager | off | attn: FA4 CuTe-DSL; GEMM: cuBLAS (fused QKV); cond mods hoisted (one bmm for 5 passes); patchify/unpatchify as cuBLAS GEMM; norm: F.rms_norm; rope: eager | pass | 36.695 | 5519 | 20 |
| [`mm-wp-stock-graph`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-stock-graph.jsonl) | CUDA graph | off | attn: SDPA default dispatch (enable_gqa) over [visible slots; own] K/V; GEMM: cuBLAS (separate q/k/v); cond mods per pass; patchify: cuDNN conv; norm/rope: eage | pass | 42.313 | 9876 | 20 |
| [`mm-wp-stock-eager`](results/world-frame-step-waypoint15-1b-f128/final-mm-wp-stock-eager.jsonl) | eager | off | attn: SDPA default dispatch (enable_gqa) over [visible slots; own] K/V; GEMM: cuBLAS (separate q/k/v); cond mods per pass; patchify: cuDNN conv; norm/rope: eage | pass | 46.651 | 9876 | 20 |
| [`mm-wp-compbuf-c-manc_graph`](results/world-frame-step-waypoint15-1b-f128/mm-wp-compbuf-c-manc_graph.jsonl) |  |  |  | pass | 48.507 | 1662 | 5 |
| [`mm-wp-compbuf-c-default_graph`](results/world-frame-step-waypoint15-1b-f128/mm-wp-compbuf-c-default_graph.jsonl) |  |  |  | pass | 48.979 | 1675 | 5 |

<!-- tables:end -->

## What was tried (kept deliberately simple: a few obvious options per op)

| Op slot | Options |
|---|---|
| Attention | PyTorch SDPA (default dispatch, and its flash / cuDNN / efficient / math backends), FlashInfer (decode, prefill fa2, custom masks), FlashAttention-4 (CuTe DSL, SM100-family) for the multimodal cases, flex_attention |
| Dense GEMV/GEMM | cuBLAS (`F.linear`), inductor's Triton (under `torch.compile`), FlashInfer `mm_bf16` (cute-dsl backend); fused QKV and gate/up weights |
| Quantized GEMV | the harness Triton W8A16 kernel, a plain Triton W8/W4 GEMV, `torch._weight_int8pack_mm`, `torch._weight_int4pack_mm` (prepacked), inductor-fused dequant + matmul |
| MoE experts | the harness gather loop, `torch._grouped_mm`, an in-place Triton top-k expert GEMV (the role of vLLM/SGLang fused_moe at batch 1) |
| Norms / RoPE | eager, FlashInfer fused RMSNorm, inductor fusion |
| Execution mode | eager; manual CUDA graph (keyed on the input tensors); `torch.compile` default / `reduce-overhead` / `max-autotune` / `max-autotune-no-cudagraphs`, the latter also inside a manual CUDA graph; **PDL** on/off (`torch._inductor.config.triton.enable_pdl`, FlashInfer `enable_pdl`) |
| Mirage MPK | native whole-model persistent kernel where upstream has a builder (Qwen3 dense, Qwen3-30B-A3B); worker/scheduler counts, split-K; no PDL option in MPK |

Weights that a serving system would preprocess once (fused QKV / gate-up concatenation, int4 repacking, MPK weight attach, CUDA graphs, compiled code) are cached keyed on the identity of the input tensors and rebuilt when they change.

## Main findings
- **Launch overhead dominates.** Each kernel launch costs ~10-12 µs of host time on these VMs, so eager PyTorch is far from the GPU's capability; CUDA graphs and `torch.compile` fusion matter far more than which library kernel is chosen.
- **Kernel choice matters where a single op is big:** waypoint's windowed attention (FlashAttention-4 61 µs vs FlashInfer 111 µs vs SDPA-cuDNN 152 µs per call, 120 calls per step), pi05's masked attention (FA4 15 µs vs FlashInfer 18 µs vs SDPA-efficient 74 µs), MoE experts (in-place Triton 25 µs vs `torch._grouped_mm` 121 µs vs gather 195 µs per layer), small dense GEMVs (FlashInfer cute-dsl / inductor Triton 1.7-2.5x faster than cuBLAS, but cute-dsl only pays off inside a CUDA graph). `torch._weight_int8pack_mm` is unusable at batch 1 (43 ms end to end).
- **PDL** gives 3-7% on dense, csm and pi05 under compile + CUDA graph, nothing measurable on waypoint, and under 2% in graph-only mode.
- **MPK** runs the two supported LLMs, dense and MoE, natively in 8 launches. Dense and MoE (without split-K) pass MegaBench's own check; MoE with split-K passed during exploration and failed in the final pass. MPK cannot express the Gemma W8/W4 cases (no INT8/INT4 weight-only linear, no GELU MLP) or csm/pi05/waypoint (no builders). On B300 it needs a workaround (task graph built as SM100, compiled for sm_103a).

## Layout
- `results/<case>/<variant>.jsonl` (+ `.log`): every scored record. `final-*` and MPK `*-r20` are the quiet REPS=20 reruns; the rest are REPS=5 exploration runs. MPK loose-check records come from `code/mpk/common/relaxed_eval.py` and carry both verdicts (`strict_megabench_band`, `relaxed_5x_band`) and error statistics.
- `code/llm/` (dense, moe, quant), `code/mm/` (csm, pi05, waypoint: capture-safe steps written for these families), `code/mpk/` (MPK adapters, build script, sm_103 workaround): each with `REPORT.md` (per-op microbenchmarks, every variant, failures) and `final_candidates.json`. `code/common/` holds the scoring script (`bl_eval.sh`) and the final-pass driver.
- `make_tables.py` regenerates the tables above from `results/`.
