# `torch.compile` baselines (no agent, no megakernel)

What the 7 cases cost on one MI350X with stock PyTorch tooling and no agent:
- **Model:** the eager reference the evaluator already times (`megabench.tasks.workloads.reference`), unchanged.
- **Compiler:** wrapped in `torch.compile(..., dynamic=False)` under the stock Inductor modes.
- **Grading:** by the same trusted evaluator as the campaign (`megabench evaluate --reps 20`, no network, in the campaign image), with the same correctness trials, warm-up and 20 timed reps.

Measured 2026-11-28 on `mi3501x` nodes (single-GPU MI350X slices, gfx950):
- **Jobs:** one Slurm job per case, with every config of the case graded one after another on that job's GPU.
- **Software:** image `megabench-agent-rocm:44217c953368` (ROCm 7.1.1, torch `2.10.0+rocm7.1.1`, Inductor with Triton for ROCm).
- **Evaluator:** the campaign's trusted copy (harness `792442a` plus `tools/mi350x/harness.diff`).

## Summary

| Case | Eager p50 (ms) | Best `torch.compile` p50 (ms) | Best config | Compile vs eager | Megakernel p50 (ms) | Megakernel vs best compile |
|---|---|---|---|---|---|---|
| dense Qwen3-0.6B | 14.95 | **3.03** | `max-autotune` | 4.9x | [0.386](../../../megakernels/mi350x/dense-qwen3-0.6b/) | 7.9x |
| MoE Qwen3-30B-A3B | 59.45 | **47.40** | `max-autotune-no-cudagraphs` | 1.3x | [2.017](../../../megakernels/mi350x/moe-qwen3-30b-a3b/) | 23.5x |
| quant W4 Gemma3-4B | 44.45 | **5.33** | `max-autotune-no-cudagraphs` | 8.3x | [1.632](../../../megakernels/mi350x/w4-gemma3-4b/) | 3.3x |
| quant W8 Gemma3-4B | 47.37 | **5.47** | `inductor` | 8.7x | [1.496](../../../megakernels/mi350x/w8-gemma3-4b/) | 3.7x |
| TTS CSM-1B | 107.70 | **98.55** | `inductor` | 1.1x | [6.662](../../../megakernels/mi350x/tts-csm-1b/) | 14.8x |
| VLA pi0.5 | 113.91 | **24.01** | `max-autotune` | 4.7x | [8.058](../../../megakernels/mi350x/vla-pi05/) | 3.0x |
| world Waypoint-1.5-1B | 174.61 | **106.22** | `max-autotune-no-cudagraphs` | 1.6x | [37.807](../../../megakernels/mi350x/world-waypoint1.5-1b/) | 2.8x |

- **Eager p50:** this sweep's own `eager` config, measured in the same job as the compiled configs. It can differ from the eager reference in each campaign grade (for example dense 17.12 ms), because eager timing here varies from node to node and job to job; see Observations.
- **Megakernel p50:** the final grade of each campaign experiment in this repo.
- **Speedups:** ratios of p50s.

## All configs

p50 / p95 in ms, device-synchronized (HIP events), over 20 reps. ✗ means the config failed correctness. The best passing compiled config is in bold.

| Case | eager | inductor | max-autotune-no-cudagraphs | reduce-overhead | max-autotune |
|---|---|---|---|---|---|
| dense Qwen3-0.6B | 14.95 / 15.11 | 6.47 / 7.70 | 4.85 / 5.26 | 3.14 / 3.29 | **3.03 / 3.12** |
| MoE Qwen3-30B-A3B | 59.45 / 60.54 | 52.82 / 53.76 | **47.40 / 47.71** | 60.33 / 60.76 | 53.45 / 53.71 |
| quant W4 Gemma3-4B | 44.45 / 44.50 | 8.70 / 8.72 | **5.33 / 5.73** | 9.72 / 9.75 | 6.53 / 6.62 |
| quant W8 Gemma3-4B | 47.37 / 49.29 | **5.47 / 5.49** | 6.97 / 7.09 | 7.35 / 7.41 | 6.30 / 6.41 |
| TTS CSM-1B | 107.70 / 116.03 | **98.55 / 100.81** | 104.12 / 105.86 | 138.44 / 145.95 | 132.39 / 138.92 |
| VLA pi0.5 | 113.91 / 114.21 | 56.46 / 57.30 | 41.25 / 44.57 | 30.96 / 30.98 | **24.01 / 24.06** |
| world Waypoint-1.5-1B | 174.61 / 174.77 | 118.29 / 118.49 | **106.22 / 106.35** | 116.30 / 116.96 | 107.36 / 107.59 |

The compiled configs' first call, which includes tracing, Inductor codegen and any autotuning, and the wall time of the whole grade (compile, correctness trials, timing):

| Case | First call (s) | Wall per config (s) |
|---|---|---|
| dense Qwen3-0.6B | 29–281 | 126–1051 |
| MoE Qwen3-30B-A3B | 6–12 | 25–33 |
| quant W4 Gemma3-4B | 52–881 | 67–899 |
| quant W8 Gemma3-4B | 54–1101 | 71–1118 |
| TTS CSM-1B | 14–115 | 37–142 |
| VLA pi0.5 | 199–431 | 239–468 |
| world Waypoint-1.5-1B | 128–362 | 183–427 |

The upper ends are the two `max-autotune` modes, which benchmark GEMM choices.

## Configs

All configs use `dynamic=False`:

| Config | Setting |
|---|---|
| `eager` | No compile: the evaluator's eager reference, graded as a submission |
| `inductor` | `torch.compile` defaults (Inductor, Triton kernels for ROCm) |
| `max-autotune-no-cudagraphs` | `mode="max-autotune-no-cudagraphs"`: GEMM/conv autotuning, no graph capture |
| `reduce-overhead` | `mode="reduce-overhead"`: HIP graph capture, no autotuning |
| `max-autotune` | `mode="max-autotune"`: autotuning plus HIP graph capture |

## Observations

- **HIP graphs work under `torch.compile`.**
  - The two graph modes, `reduce-overhead` and `max-autotune`, captured and passed on every case.
  - By contrast, the evaluator's own CUDA-graph baseline of the plain eager reference fails to capture on ROCm (`hipErrorStreamCaptureUnsupported`, recorded as `graph_baseline_unavailable` in every record). That is why the campaign's speedups are against eager only.
  - Graph capture is what wins on the launch-bound cases: dense (3.03 ms vs 4.85 ms without graphs) and pi0.5 (24.0 ms vs 41.3 ms).
  - It hurts on CSM (132–138 ms vs 98.6 ms) and is neutral to slightly worse on MoE, W4 and W8.
- **The megakernel beats the best compile on every case, by 1.9x to 23.5x.**
  - **Largest gaps:** MoE (23.5x), where compiling gains only 1.3x over eager; and CSM (14.8x), where compiling gains only 1.1x.
  - **Smallest gap:** Waypoint (2.8x).
  - The pattern matches Trainium2, where MoE and CSM were also the cases compiling helps least.
- **MoE barely benefits from compiling.** The compiled first call takes only 6–12 s, far less than the dense model's, so little of the step reaches Inductor as fusable graph. The per-expert routing stays essentially as eager.
- **Eager timing is noisy on these nodes, so compare p50s rather than "x over eager".**
  - Within one job the eager reference is stable (p95 within about 1% of p50 for most cases).
  - Across jobs and node slices it moves a lot: dense was 14.95 ms here but 14–25 ms across campaign grades.
  - These eager steps are bound by how fast the CPU issues kernels, so the host matters as much as the GPU. The compiled and megakernel times are much steadier.
- **Status `non_megakernel`:** every passing config gets this status, as expected, since none is a single launch. The launch audit counts what it sees per step (for example 2124 kernels for eager dense and 336 for `max-autotune` dense), so the counts are kept in the records but not compared here.

## Files

- **`results/<case>.<config>.json`:** one full evaluator record per config, with timing arrays, correctness diagnostics, launch audit and hardware. `baseline_config` and `wall_seconds` are added by the runner.
- **`results/logs/`:** each config's evaluator stderr (`<case>.<config>.log`) and each Slurm job's output (`<case>-<job>.out`).
- **`sweep.log`:** start and end of every config.
- **Tooling:** in [`tools/mi350x/compiled_baselines/`](code/).
  - `submission.py`: the baseline as a MegaBench submission, with the configs.
  - `run_case.sh`: the Slurm job for one case. It grades each config in its own container (no network, trusted evaluator mounted read-only, 45-minute cap per config) and skips configs already done.
  - The jobs were submitted as two `--dependency=singleton` chains of four cases each, so at most 2 nodes were in use.
