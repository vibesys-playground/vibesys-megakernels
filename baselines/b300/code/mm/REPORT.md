# mm baselines: non-agent baselines for csm / pi05 / waypoint (1x B300)

Area `mm`. Code: `/root/bl/mm/lib/` (`csm.py`, `pi05.py`, `wp.py` = capture-safe step functions;
`mmcommon.py` = attention custom ops, prepack cache, run modes; `variants.py` = variant registry
and this report's tables; `opbench.py` = per-op microbenchmarks). Each variant is
`/root/bl/mm/variants/<name>/submission.py` (a 10-line wrapper with a config dict).
Scored with `/root/bl/common/bl_eval.sh CASE SUB NAME 5` (REPS=5, exploration). All numbers are
provisional: the VM was shared by 3 agents (CPU compile load from others during eager runs), and the
parent reruns `final_candidates.json` at reps 20.

Software: torch 2.13.0+cu130, triton 3.7.1, flashinfer-python 0.7.6 (installed by llm agent),
flash-attn-4 4.0.0b41 (FA4 CuTe-DSL, installed by mm), cuDNN 9.20 (torch bundled).
FlashAttention-2 (`flash_attn` CUDA wheel) was not tried (no cu130/sm_103 wheel; source build is
long; FA4 is the SM100-family FlashAttention).

## How the steps are written (same math as the references)

* No host syncs: the pi05 prefix length (`prefix_mask.sum()`) and the CSM codes stay on device;
  RoPE rows, Waypoint visible slots (frame_index is a case constant), Fourier/time embeddings
  of the fixed sigma/time schedule are built in `build()` with the reference's own ops on device.
* K/V: one buffer per call per layer `[cache ; new rows]` (copied once per call, Waypoint reuses it
  for all 5 passes); no input is modified.
* Prepacked weights (column "prepacked"): fused QKV and fused gate/up weights (`torch.cat`), cached
  keyed on `(id, data_ptr, _version, shape, dtype)` of the source weights; the cache holds a
  reference to its sources so an address cannot be reused by a new input while cached
  (inference-mode inputs have no `_version`; without the reference the key collided across
  trials and gave stale weights - that was the cause of 3 early "incorrect" CSM results).
  CUDA graphs are keyed the same way on all inputs and recaptured when they change.
* "hoist" (pi05, Waypoint best/comp variants): the conditioning GEMMs that depend only on the fixed
  time/sigma schedule and the weights (pi05: time MLP + all adaRMS modulations of 10 steps;
  Waypoint: noise MLP + adaLN conditions of all 5 passes) are computed once per call as batched
  GEMMs instead of once per step. Pure re-association of the same per-call math (not cached
  across calls); stock variants do not hoist.

## Key observation

On this gVisor VM a host kernel launch costs ~10-12 us (host-loop column in the op table), so
every eager variant is host-launch-bound (CSM eager issues 6360 kernels). CUDA graphs remove the
launch cost, and inductor fusion then removes most of the remaining small kernels; that, not the
library kernel choice, decides the end-to-end time. Kernel choice matters for Waypoint attention
(FA4 61 us vs FlashInfer 111 us vs SDPA-cuDNN 152 us per layer-pass, 120 calls per step).

## End-to-end results (bl_eval, REPS=5)

prepacked = fused QKV / gate-up weights cached keyed on the source weights. Launches = launch audit GPU kernel count.

### tts-frame-step-csm-1b-b1-s128

| variant | mode | PDL | prepacked | correctness | p50 ms | ref p50 ms | launches | kernels |
|---|---|---|---|---|---|---|---|---|
| mm-csm-stock-eager | eager | False | no | pass | 31.560 | 66.2 | 6360 | attn: SDPA default dispatch (enable_gqa); GEMV: cuBLAS (separate q/k/v, gate/up); norm/rope/act: eager torch |
| mm-csm-fiops-eager | eager | False | yes | pass | 16.516 | 85.2 | 1929 | attn: FlashInfer single_decode; GEMV: cuBLAS (fused QKV, fused gate/up); norm: FlashInfer rmsnorm + fused_add_rmsnorm; rope: FlashInfer apply_rope_with_cos_sin_cache; act: FlashInfer silu_and_mul |
| mm-csm-stock-graph | graph | False | no | pass | 12.892 | 65.7 | 6360 | attn: SDPA default dispatch (enable_gqa); GEMV: cuBLAS (separate q/k/v, gate/up); norm/rope/act: eager torch |
| mm-csm-fiops-graph | graph | False | yes | pass | 6.231 | 65.7 | 1929 | attn: FlashInfer single_decode; GEMV: cuBLAS (fused QKV, fused gate/up); norm: FlashInfer rmsnorm + fused_add_rmsnorm; rope: FlashInfer apply_rope_with_cos_sin_cache; act: FlashInfer silu_and_mul |
| mm-csm-fiops-graph-pdl | graph | True | yes | pass | 5.921 | 67.2 | 1929 | attn: FlashInfer single_decode; GEMV: cuBLAS (fused QKV, fused gate/up); norm: FlashInfer rmsnorm + fused_add_rmsnorm; rope: FlashInfer apply_rope_with_cos_sin_cache; act: FlashInfer silu_and_mul |
| mm-csm-comp-c-default | c-default | False | yes | pass | 9.026 | 64.9 | 1915 | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused |
| mm-csm-comp-c-ro | c-ro | False | yes | pass | 7.059 | 66.3 | 2003 | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused |
| mm-csm-comp-c-ma | c-ma | False | yes | pass | 5.821 | 86.4 | 1685 | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused |
| mm-csm-comp-c-manc | c-manc | False | yes | pass | 5.527 | 65.7 | 1597 | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused |
| mm-csm-comp-c-default_graph | c-default+graph | False | yes | pass | 6.038 | 66.5 | 1915 | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused |
| mm-csm-comp-c-manc_graph | c-manc+graph | False | yes | pass | 4.793 | 66.2 | 1597 | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen (cuBLAS or Triton); norm/rope/act: inductor-fused |
| mm-csm-comp-c-manc_graph-pdl | c-manc+graph | True | yes | pass | 4.507 | 78.8 | 1597 | attn: FlashInfer single_decode (custom op); GEMV: fused QKV/gate-up, inductor-chosen; norm/rope/act: inductor-fused; inductor triton.enable_pdl=True |

### vla-action-step-pi05-b1

| variant | mode | PDL | prepacked | correctness | p50 ms | ref p50 ms | launches | kernels |
|---|---|---|---|---|---|---|---|---|
| mm-pi05-stock-eager | eager | False | no | pass | 68.728 | 82.5 | 12853 | attn: SDPA default dispatch with bool mask; GEMM: cuBLAS (separate q/k/v, gate/up); adaRMS mods per step; norm/rope/act: eager torch |
| mm-pi05-fiops-eager | eager | False | yes | pass | 50.557 | 81.3 | 6878 | attn: FA4 CuTe-DSL varlen (keys compacted, seqused_k); GEMM: cuBLAS (fused QKV, gate/up); adaRMS mods+time MLP hoisted (batched over 10 steps); rope: FlashInfer cos/sin cache; act: FlashInfer gelu_tanh_and_mul |
| mm-pi05-stock-graph | graph | False | no | pass | 37.418 | 81.4 | 12853 | attn: SDPA default dispatch with bool mask; GEMM: cuBLAS (separate q/k/v, gate/up); adaRMS mods per step; norm/rope/act: eager torch |
| mm-pi05-fiops-graph | graph | False | yes | pass | 19.811 | 81.6 | 6878 | attn: FA4 CuTe-DSL varlen (keys compacted, seqused_k); GEMM: cuBLAS (fused QKV, gate/up); adaRMS mods+time MLP hoisted (batched over 10 steps); rope: FlashInfer cos/sin cache; act: FlashInfer gelu_tanh_and_mul |
| mm-pi05-fiops-graph-pdl | graph | True | yes | pass | 19.594 | 95.4 | 6878 | attn: FA4 CuTe-DSL varlen (keys compacted, seqused_k); GEMM: cuBLAS (fused QKV, gate/up); adaRMS mods+time MLP hoisted (batched over 10 steps); rope: FlashInfer cos/sin cache; act: FlashInfer gelu_tanh_and_mul |
| mm-pi05-comp-c-ro | c-ro | False | yes | pass | 9.960 | 81.9 | 2586 | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused |
| mm-pi05-comp-c-ma | c-ma | False | yes | pass | 10.254 | 82.0 | 2766 | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused |
| mm-pi05-comp-c-default_graph | c-default+graph | False | yes | pass | 9.611 | 88.5 | 2561 | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused |
| mm-pi05-compbuf-c-default_graph | c-default+graph | False | yes | pass (earlier code revision) | 10.226 | 81.2 | 2651 | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V written into a per-call buffer (mutation, functionalized by inductor); elementwise: inductor-fused |
| mm-pi05-comp-c-manc_graph | c-manc+graph | False | yes | pass | 9.839 | 81.5 | 2741 | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V by torch.cat (functional); elementwise: inductor-fused |
| mm-pi05-compbuf-c-manc_graph | c-manc+graph | False | yes | pass (earlier code revision) | 10.296 | 89.3 | 2651 | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; K/V written into a per-call buffer (mutation, functionalized by inductor); elementwise: inductor-fused |
| mm-pi05-comp-c-manc_graph-pdl | c-manc+graph | True | yes | pass | 9.376 | 83.8 | 2741 | attn: FA4 CuTe-DSL varlen (custom op); GEMM: fused QKV/gate-up, inductor-chosen; adaRMS mods hoisted; elementwise inductor-fused; inductor triton.enable_pdl=True |

### world-frame-step-waypoint15-1b-f128

| variant | mode | PDL | prepacked | correctness | p50 ms | ref p50 ms | launches | kernels |
|---|---|---|---|---|---|---|---|---|
| mm-wp-stock-eager | eager | False | no | pass | 46.674 | 220.3 | 9922 | attn: SDPA default dispatch (enable_gqa) over [visible slots; own] K/V; GEMM: cuBLAS (separate q/k/v); cond mods per pass; patchify: cuDNN conv; norm/rope: eager torch |
| mm-wp-best-eager | eager | False | yes | pass | 36.517 | 234.1 | 5519 | attn: FA4 CuTe-DSL; GEMM: cuBLAS (fused QKV); cond mods hoisted (one bmm for 5 passes); patchify/unpatchify as cuBLAS GEMM; norm: F.rms_norm; rope: eager |
| mm-wp-stock-graph | graph | False | no | pass | 42.399 | 220.5 | 9922 | attn: SDPA default dispatch (enable_gqa) over [visible slots; own] K/V; GEMM: cuBLAS (separate q/k/v); cond mods per pass; patchify: cuDNN conv; norm/rope: eager torch |
| mm-wp-best-graph | graph | False | yes | pass | 28.215 | 244.7 | 5519 | attn: FA4 CuTe-DSL; GEMM: cuBLAS (fused QKV); cond mods hoisted (one bmm for 5 passes); patchify/unpatchify as cuBLAS GEMM; norm: F.rms_norm; rope: eager |
| mm-wp-comp-c-ro | c-ro | False | yes | pass | 19.350 | 220.6 | 1697 | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused |
| mm-wp-comp-c-ma | c-ma | False | yes | pass | 18.902 | 220.5 | 1684 | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused |
| mm-wp-comp-c-default_graph | c-default+graph | False | yes | pass | 18.001 | 220.6 | 1668 | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused |
| mm-wp-compbuf-c-default_graph | c-default+graph | False | yes | pass (earlier code revision) | 48.979 | 220.4 | 1675 | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V written into a per-call buffer (mutation, functionalized by inductor); elementwise: inductor-fused |
| mm-wp-comp-c-manc_graph | c-manc+graph | False | yes | pass | 17.594 | 220.5 | 1655 | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V by torch.cat (functional); elementwise: inductor-fused |
| mm-wp-compbuf-c-manc_graph | c-manc+graph | False | yes | pass (earlier code revision) | 48.507 | 220.4 | 1662 | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; K/V written into a per-call buffer (mutation, functionalized by inductor); elementwise: inductor-fused |
| mm-wp-comp-c-manc_graph-pdl | c-manc+graph | True | yes | pass | 17.575 | 220.4 | 1655 | attn: FA4 CuTe-DSL (custom op); GEMM: fused QKV, inductor-chosen; cond mods hoisted; patch GEMMs; elementwise inductor-fused; inductor triton.enable_pdl=True |


## Best valid variant per case (REPS=5, provisional)

| case | best variant | kernels | mode | PDL | p50 ms | launches | agent megakernel p50 (1 launch) | eager ref p50 (same runs) |
|---|---|---|---|---|---|---|---|---|
| csm | mm-csm-comp-c-manc_graph-pdl | FlashInfer single_decode attn (custom op), fused QKV/gate-up GEMVs chosen by inductor, inductor-fused norm/rope/act | torch.compile max-autotune-no-cudagraphs + manual CUDA graph | yes (inductor) | 4.51 | 1597 | 3.081 | 65-86 |
| pi05 | mm-pi05-comp-c-manc_graph-pdl | FA4 CuTe-DSL varlen attn (keys compacted, seqused_k), fused GEMMs chosen by inductor, adaRMS/time MLP hoisted, inductor-fused elementwise | max-autotune-no-cudagraphs + manual CUDA graph | yes (inductor) | 9.38 | 2741 | 8.096 | 81-95 |
| waypoint | mm-wp-comp-c-manc_graph-pdl | FA4 CuTe-DSL attn, fused QKV, cond hoisted, patchify/unpatchify as GEMMs, K/V by torch.cat, inductor-fused elementwise | max-autotune-no-cudagraphs + manual CUDA graph | yes (inductor) | 17.58 | 1655 | 19.142 | 220 |

PDL effect (same composition, PDL off -> on): csm 4.79 -> 4.51 ms (inductor) and 6.23 -> 5.92 ms
(FlashInfer ops, graph); pi05 9.84 -> 9.38 ms (inductor), 19.81 -> 19.59 (FlashInfer ops); waypoint
17.59 -> 17.58 ms (no effect: GEMM/attention-bound). Inductor PDL = `torch._inductor.config.triton.enable_pdl`
(present in torch 2.13, default False); it only affects Triton kernels; cuBLAS/FA4 launches are unchanged.
FlashInfer ops take `enable_pdl=True`.

## Failures and things not run

* SDPA flash / mem-efficient / cuDNN backends with a boolean mask (pi05) -> "No available kernel"
  (flash and cuDNN do not take this mask; efficient works when the mask is passed but is 5x slower
  than FA4). SDPA mem-efficient with `enable_gqa=True` -> "No available kernel" (fixed by expanding
  K/V heads). The "stock" variants use SDPA's default dispatch.
* FlashInfer `single_prefill_with_kv_cache` backend="fa3" fails on sm_103 (cudaError);
  backends "cudnn" and "trtllm-gen" are not offered by `single_prefill` in 0.7.6.
* flex_attention with a data-dependent block mask (pi05) failed to lower (NoValidChoicesError);
  dense flex (waypoint) works but is slower than FA4 (117 vs 61 us).
* FlashAttention-2 (CUDA wheel): not tried (no wheel for cu130/sm_103; FA4 covers SM100-family).
* Early compile variants for pi05/waypoint wrote the new K/V rows into a per-call buffer; inductor
  functionalizes that mutation into whole-buffer copies (waypoint 48.5 ms vs 17.6 ms with torch.cat).
  Kept in the tables as `*-compbuf-*` (earlier code revision; not candidates).
* Not run (pruned, dominated): non-graph torch.compile default / max-autotune-no-cudagraphs for pi05
  and waypoint (host-launch-bound, CSM shows them 1.5-2x slower than the same compile + manual graph),
  stock composition under torch.compile, c-ro-static (mark_static_address) variants.
* Three early CSM "incorrect" results (fiops-eager, comp-c-default, comp-c-ro) came from the prepack
  key collision described above; all three pass after the fix (rows above are the reruns).

## Caveats

* REPS=5 with three agents sharing the VM; the eager reference p50 drifted 65-95 ms for csm/pi05 between
  runs, so compare candidate p50s run close in time, and use the parent's quiet reps=20 rerun.
* torch.compile variants compile on the first call inside bl_eval. With a warm inductor cache
  (`/tmp/torchinductor_root` on this VM) that is seconds; cold, pi05 takes 10-15 min (whole 10-step
  graph, ~6k ops), close to the evaluator's 900 s first-call heartbeat. Rerun on this VM, or warm first
  with `warm.py` (`/root/bl/mm/lib/warm.py CASE '[cfg]'`, runs on dummy tensors).
* max-autotune variants were autotuned in warm runs without the GPU lock (GEMM choice could be
  noisier); no variant is faster from max-autotune than from max-autotune-no-cudagraphs.
* The op table below comes from the previous VM (same hardware/software, terminated mid-run); the
  GPU column is captured in a CUDA graph (50 calls) so it excludes host launch cost; GEMV rows run
  the same weights 50 times, so they are L2-hot (optimistic vs streaming weights).
* Mirage MPK: covered by the mpk agent (not for these families).

## Op-level microbenchmarks (exact case shapes)

| case | op slot | backend | GPU us/call (graph-captured) | host-loop us/call | max abs err vs FP32 |
|---|---|---|---|---|---|
| csm | backbone attn decode 1x129 32/8 d64 | eager-bf16-scores(ref) | 15.7 | 104.51 | 0.0027 |
| csm | backbone attn decode 1x129 32/8 d64 | sdpa-math | 32.27 | 184.22 | 0.00097 |
| csm | backbone attn decode 1x129 32/8 d64 | sdpa-efficient | 14.9 | 63.04 | 0.0018 |
| csm | backbone attn decode 1x129 32/8 d64 | sdpa-flash | 13.03 | 66.87 | 0.0018 |
| csm | backbone attn decode 1x129 32/8 d64 | sdpa-cudnn | 9.16 | 68.06 | 0.0018 |
| csm | backbone attn decode 1x129 32/8 d64 | flashinfer-single_prefill-fa2 | 3.53 | 33.94 | 0.0016 |
| csm | backbone attn decode 1x129 32/8 d64 | flashinfer-single_prefill-fa3 | n/a | n/a | RuntimeError: Check failed: (status == cudaSuccess) is false: single_prefill_with_kv_cache |
| csm | backbone attn decode 1x129 32/8 d64 | flashinfer-single_prefill-cudnn | n/a | n/a | ValueError: Invalid backend: cudnn |
| csm | backbone attn decode 1x129 32/8 d64 | flashinfer-single_prefill-trtllm-gen | n/a | n/a | ValueError: Invalid backend: trtllm-gen |
| csm | backbone attn decode 1x129 32/8 d64 | flashinfer-single_prefill-auto | 3.49 | 35.57 | 0.0016 |
| csm | backbone attn decode 1x129 32/8 d64 | fa4-cute | 3.91 | 119.51 | 0.0018 |
| csm | backbone attn decode 1x129 32/8 d64 | flashinfer-single_decode | 4.12 | 33.14 | 0.00097 |
| csm | backbone attn decode 1x129 32/8 d64 | flashinfer-single_decode-tc | 3.52 | 39.32 | 0.0016 |
| csm | backbone attn decode 1x129 32/8 d64 | flex_attention(compiled) | 12.0 | 98.41 | 0.0018 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | eager-bf16-scores(ref) | 13.2 | 108.06 | 0.0046 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | sdpa-math | 28.17 | 183.72 | 0.0031 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | sdpa-efficient | 10.62 | 63.16 | 0.0031 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | sdpa-flash | 9.73 | 67.28 | 0.0031 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | sdpa-cudnn | 7.27 | 67.79 | 0.0031 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | flashinfer-single_prefill-fa2 | 4.19 | 34.16 | 0.0031 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | flashinfer-single_prefill-fa3 | n/a | n/a | RuntimeError: Check failed: (status == cudaSuccess) is false: single_prefill_with_kv_cache |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | flashinfer-single_prefill-cudnn | n/a | n/a | ValueError: Invalid backend: cudnn |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | flashinfer-single_prefill-trtllm-gen | n/a | n/a | ValueError: Invalid backend: trtllm-gen |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | flashinfer-single_prefill-auto | 4.19 | 33.72 | 0.0031 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | fa4-cute | 3.91 | 120.49 | 0.0031 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | flashinfer-single_decode | 2.13 | 33.76 | 0.0031 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | flashinfer-single_decode-tc | 4.17 | 38.81 | 0.0031 |
| csm | depth attn decode 1x16 8/2 d128 (mid of 1..32) | flex_attention(compiled) | 13.72 | 119.18 | 0.0031 |
| csm | backbone qkv gemv 1x3072x2048 | cublas(torch.bfloat16) | 6.76 | 11.68 | 0.0077 |
| csm | backbone qkv gemv 1x3072x2048 | inductor-max-autotune | 3.13 | 39.68 | 0.0077 |
| csm | backbone gate/up gemv 1x16384x2048 | cublas(torch.bfloat16) | 7.28 | 12.43 | 0.0078 |
| csm | backbone gate/up gemv 1x16384x2048 | inductor-max-autotune | 8.54 | 39.75 | 0.0078 |
| csm | backbone down gemv 1x2048x8192 | cublas(torch.bfloat16) | 7.35 | 15.4 | 0.0076 |
| csm | backbone down gemv 1x2048x8192 | inductor-max-autotune | 6.3 | 40.07 | 0.0076 |
| csm | depth gate/up gemv 1x16384x1024 | cublas(torch.bfloat16) | 4.53 | 12.06 | 0.0078 |
| csm | depth gate/up gemv 1x16384x1024 | inductor-max-autotune | 5.12 | 38.94 | 0.0078 |
| csm | depth down gemv 1x1024x8192 | cublas(torch.bfloat16) | 7.92 | 15.96 | 0.0078 |
| csm | depth down gemv 1x1024x8192 | inductor-max-autotune | 3.05 | 39.45 | 0.0078 |
| csm | codebook head gemv 1x2051x1024 (x@W) | cublas(torch.bfloat16) | 4.21 | 9.24 | 0.0078 |
| csm | codebook head gemv 1x2051x1024 (x@W) | inductor-max-autotune | 4.26 | 47.25 | 0.0078 |
| csm | rmsnorm 1x2048 | eager | 12.57 | 58.79 | 0.013 |
| csm | rmsnorm 1x2048 | torch.compile | 1.76 | 38.97 | 0.0076 |
| csm | rmsnorm 1x2048 | flashinfer.rmsnorm | 1.48 | 16.6 | 0.0076 |
| csm | rmsnorm 1x2048 | flashinfer.rmsnorm(pdl) | 1.5 | 16.57 | 0.0076 |
| csm | rmsnorm 1x2048 | F.rms_norm | 2.7 | 9.19 | 0.0076 |
| csm | silu_and_mul 1x8192 | eager | 2.87 | 16.72 | 0.022 |
| csm | silu_and_mul 1x8192 | torch.compile | 1.34 | 38.3 | 0.013 |
| csm | silu_and_mul 1x8192 | flashinfer.silu_and_mul | 1.08 | 10.71 | 0.013 |
| csm | silu_and_mul 1x8192 | flashinfer.silu_and_mul(pdl) | 1.1 | 10.79 | 0.013 |
| pi05 | expert attn 50x1018 8/1 d256 masked | eager-bf16-scores(ref) | 43.72 | 135.38 | 0.0027 |
| pi05 | expert attn 50x1018 8/1 d256 masked | sdpa-math | 76.31 | 225.44 | 0.00049 |
| pi05 | expert attn 50x1018 8/1 d256 masked | sdpa-efficient | 73.9 | 103.06 | 0.00076 |
| pi05 | expert attn 50x1018 8/1 d256 masked | sdpa-flash | n/a | n/a | RuntimeError: No available kernel. Aborting execution. |
| pi05 | expert attn 50x1018 8/1 d256 masked | sdpa-cudnn | n/a | n/a | RuntimeError: No available kernel. Aborting execution. |
| pi05 | expert attn 50x1018 8/1 d256 masked | flashinfer-single_prefill-custom_mask(fa2) | 17.83 | 53.29 | 0.0011 |
| pi05 | expert attn 50x1018 8/1 d256 masked | fa4-cute-seqused_k(compacted) | 15.12 | 135.83 | 0.00087 |
| pi05 | expert attn 50x1018 8/1 d256 masked | flex_attention(compiled) | n/a | n/a | InductorError: LoweringException: NoValidChoicesError: No choices to select. Provided reas |
| pi05 | qkv 50x2560x1024 | cublas(torch.bfloat16) | 2.84 | 11.93 | 0.014 |
| pi05 | qkv 50x2560x1024 | inductor-max-autotune | 2.82 | 52.71 | 0.014 |
| pi05 | gate/up 50x8192x1024 | cublas(torch.bfloat16) | 3.62 | 11.96 | 0.016 |
| pi05 | gate/up 50x8192x1024 | inductor-max-autotune | 3.61 | 52.16 | 0.016 |
| pi05 | down 50x1024x4096 | cublas(torch.bfloat16) | 6.06 | 12.5 | 0.012 |
| pi05 | down 50x1024x4096 | inductor-max-autotune | 6.05 | 52.92 | 0.012 |
| pi05 | o_proj 50x1024x2048 | cublas(torch.bfloat16) | 3.81 | 11.84 | 0.0078 |
| pi05 | o_proj 50x1024x2048 | inductor-max-autotune | 3.81 | 36.69 | 0.0078 |
| pi05 | adaRMS mod fp32 1x3072x1024 (per step) | cublas(torch.float32) | 3.7 | 10.8 | 4.8e-07 |
| pi05 | adaRMS mod fp32 1x3072x1024 (per step) | inductor-max-autotune | 3.73 | 33.93 | 4.8e-07 |
| pi05 | adaRMS mod fp32 10x3072x1024 (hoisted) | cublas(torch.float32) | 14.14 | 14.97 | 7.2e-07 |
| pi05 | adaRMS mod fp32 10x3072x1024 (hoisted) | inductor-max-autotune | 14.15 | 34.05 | 7.2e-07 |
| pi05 | gelu_tanh_and_mul 50x4096 | eager | 4.85 | 18.02 | 0.037 |
| pi05 | gelu_tanh_and_mul 50x4096 | torch.compile | 1.59 | 39.28 | 0.031 |
| pi05 | gelu_tanh_and_mul 50x4096 | flashinfer.gelu_tanh_and_mul | 1.2 | 11.19 | 0.031 |
| pi05 | gelu_tanh_and_mul 50x4096 | flashinfer.gelu_tanh_and_mul(pdl) | 1.17 | 11.07 | 0.031 |
| waypoint | attn 512x8192 32/16 d64 (all layers) | eager-bf16-scores(ref) | 1175.97 | 1184.83 | 0.00093 |
| waypoint | attn 512x8192 32/16 d64 (all layers) | sdpa-math | 2109.58 | 2132.68 | 0.00024 |
| waypoint | attn 512x8192 32/16 d64 (all layers) | sdpa-efficient | 464.7 | 467.57 | 0.00032 |
| waypoint | attn 512x8192 32/16 d64 (all layers) | sdpa-flash | 213.06 | 215.93 | 0.00029 |
| waypoint | attn 512x8192 32/16 d64 (all layers) | sdpa-cudnn | 151.64 | 154.81 | 0.00038 |
| waypoint | attn 512x8192 32/16 d64 (all layers) | flashinfer-single_prefill-fa2 | 110.93 | 113.12 | 0.00046 |
| waypoint | attn 512x8192 32/16 d64 (all layers) | flashinfer-single_prefill-fa3 | n/a | n/a | RuntimeError: Check failed: (status == cudaSuccess) is false: single_prefill_with_kv_cache |
| waypoint | attn 512x8192 32/16 d64 (all layers) | flashinfer-single_prefill-cudnn | n/a | n/a | ValueError: Invalid backend: cudnn |
| waypoint | attn 512x8192 32/16 d64 (all layers) | flashinfer-single_prefill-trtllm-gen | n/a | n/a | ValueError: Invalid backend: trtllm-gen |
| waypoint | attn 512x8192 32/16 d64 (all layers) | flashinfer-single_prefill-auto | 110.9 | 113.16 | 0.00046 |
| waypoint | attn 512x8192 32/16 d64 (all layers) | fa4-cute | 60.88 | 128.86 | 0.00033 |
| waypoint | attn 512x8192 32/16 d64 (all layers) | flex_attention(compiled) | 116.6 | 119.47 | 0.00032 |
| waypoint | qkv 512x4096x2048 | cublas(torch.bfloat16) | 6.44 | 12.44 | 0.016 |
| waypoint | qkv 512x4096x2048 | inductor-max-autotune | 6.41 | 37.32 | 0.016 |
| waypoint | o_proj 512x2048x2048 | cublas(torch.bfloat16) | 5.37 | 12.33 | 0.016 |
| waypoint | o_proj 512x2048x2048 | inductor-max-autotune | 5.36 | 37.89 | 0.016 |
| waypoint | fc1 512x8192x2048 | cublas(torch.bfloat16) | 11.19 | 12.26 | 0.016 |
| waypoint | fc1 512x8192x2048 | inductor-max-autotune | 11.22 | 37.45 | 0.016 |
| waypoint | fc2 512x2048x8192 | cublas(torch.bfloat16) | 14.9 | 15.63 | 0.016 |
| waypoint | fc2 512x2048x8192 | inductor-max-autotune | 14.96 | 37.41 | 0.016 |
| waypoint | cond mod 1x6144x2048 (per pass) | cublas(torch.bfloat16) | 5.15 | 12.22 | 0.0077 |
| waypoint | cond mod 1x6144x2048 (per pass) | inductor-max-autotune | 5.06 | 38.03 | 0.0077 |
| waypoint | rms (no weight) 512x2048 | eager | 23.09 | 58.46 | 0.015 |
| waypoint | rms (no weight) 512x2048 | torch.compile | 2.36 | 41.0 | 0.015 |
| waypoint | rms (no weight) 512x2048 | flashinfer.rmsnorm | 1.94 | 17.91 | 0.015 |
| waypoint | rms (no weight) 512x2048 | flashinfer.rmsnorm(pdl) | 1.95 | 18.03 | 0.015 |
| waypoint | rms (no weight) 512x2048 | F.rms_norm | 3.17 | 9.91 | 0.015 |
| waypoint | per-head rms (no weight) 16384x64 | eager | 21.78 | 58.63 | 0.016 |
| waypoint | per-head rms (no weight) 16384x64 | torch.compile | 2.14 | 40.74 | 0.016 |
| waypoint | per-head rms (no weight) 16384x64 | flashinfer.rmsnorm | 2.18 | 17.78 | 0.016 |
| waypoint | per-head rms (no weight) 16384x64 | flashinfer.rmsnorm(pdl) | 2.17 | 17.71 | 0.016 |
| waypoint | per-head rms (no weight) 16384x64 | F.rms_norm | 11.9 | 12.7 | 0.016 |

Picks: csm attention FlashInfer decode (fastest with FA4 within 1 us); pi05 attention FA4 varlen (15.1 us) over FlashInfer custom mask (17.8) and SDPA-efficient (73.9); waypoint attention FA4 (60.9) over FlashInfer fa2 (110.9), flex (116.6), SDPA-cuDNN (151.6), SDPA-flash (213). GEMM/GEMV: cuBLAS and inductor max-autotune within noise except tiny GEMVs (inductor Triton faster at 1x3072x2048 and 1x1024x8192, L2-hot). Norm/act: FlashInfer or inductor fusion 5-10x faster than eager (multi-kernel) torch.
