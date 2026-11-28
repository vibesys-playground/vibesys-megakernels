# VibeSys megakernels

Artifacts for the blog post
[Democratizing Megakernels for Any Workload with VibeSys](https://syfi.cs.washington.edu/blog/2026-11-25-megakernels/).

With VibeSys, coding agents wrote a single-launch megakernel for one inference step of seven workloads on three accelerators. This repository has:

- the final megakernel for each workload and chip;
- the non-agent baselines, with the code and every measured variant of the design-space search on each chip.

Agent transcripts and run logs are not included.

## Results

p50 step latency in ms, lower is better. Both columns of a row were graded by the same trusted evaluator on the same chip. Speedup is the best non-agent baseline's time divided by the megakernel's.

| Workload | Model | B300 megakernel | B300 best baseline | B300 speedup | MI350X megakernel | MI350X best baseline | MI350X speedup | Trainium2 megakernel | Trainium2 best baseline | Trainium2 speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | Qwen3-0.6B | 0.489 | 0.893 | 1.83× | 0.380 | 1.595 | 4.20× | 2.970 | 4.560 | 1.54× |
| MoE | Qwen3-30B-A3B | 1.891 | 3.299 | 1.74× | 2.019 | 4.652 | 2.30× | 16.183 | 32.813 | 2.03× |
| W8 | Gemma 3 4B, INT8 weights | 1.489 | 3.033 | 2.04× | 1.492 | 3.519 | 2.36× | 9.058 | 12.988 | 1.43× |
| W4 | Gemma 3 4B, INT4 weights | 1.287 | 2.767 | 2.15× | 1.588 | 3.731 | 2.35× | 6.449 | 15.617 | 2.42× |
| TTS | CSM-1B | 3.104 | 4.498 | 1.45× | 6.620 | 6.792 | 1.03× | 26.577 | 35.612 | 1.34× |
| VLA | pi0.5 | 8.092 | 9.386 | 1.16× | 8.066 | 16.682 | 2.07× | 27.074 | 38.400 | 1.42× |
| World model | Waypoint-1.5-1B | 19.083 | 17.551 | 0.92× | 37.739 | 38.427 | 1.02× | 612.899 | 470.537 | 0.77× |

Each step runs at batch 1. The LLM steps decode one token with 128 tokens in the KV cache. Weights and inputs are random, with each model's real geometry. On Trainium2, Dense, MoE, W8 and W4 run as four tensor-parallel ranks over the chip's logical NeuronCores; the other three run on one NeuronCore.

## Layout

```
megakernels/<hw>/<workload>/   the final megakernel (submission.py and its kernel sources)
baselines/b300/                per-layer library kernels x execution modes on B300, plus Mirage MPK
baselines/mi350x/              the same search ported to ROCm libraries on MI350X
baselines/mi350x/stock-torch-compile-sweep/   an earlier sweep of stock torch.compile modes on MI350X
baselines/trn2/                torch.compile (Neuron) configs, per-layer NKI/SDPA choices and graph fixes on Trainium2
```

`<hw>` is `b300`, `mi350x` or `trn2`.

### Megakernels

Each workload directory holds the graded tree of the agents' result branch, without the agents' scratch files:

- `submission.py` exports `build(case) -> run(inputs) -> outputs`; `build` compiles the kernel once, and every `run` is one kernel launch (one NKI kernel call per NeuronCore on Trainium2).
- The kernel sources: `.cu`/`.cuh` on B300, `.hip` on MI350X, NKI `.py` on Trainium2.
- `case.json` is the workload's geometry and tolerances, and `TASK.md` is the task statement the agents worked from. The B300 task statements name a B200; the runs used B300s.

### Baselines

Each `baselines/<hw>/README.md` describes that chip's search space, the per-workload tables of every variant with its correctness result and p50, and the best configuration. The `code/` directories hold the baseline implementations and the scripts that ran them, and `results/` holds the evaluator's raw records and logs. Machine-specific paths in them are replaced with placeholders such as `<campaign-dir>` and `<harness>`.

## Grading a kernel

The trusted evaluator and the tasks for all seven workloads ship with VibeSys in [`examples/kernels/megakernels`](https://github.com/uw-syfi/vibesys/tree/main/examples/kernels/megakernels). To grade a kernel from this repository on its chip, copy its directory over the matching candidate in that example and run the task's check or benchmark:

```bash
vibesys example new kernels/megakernels ~/work/megakernels
cp -r megakernels/b300/dense-qwen3-0.6b/. ~/work/megakernels/b300/dense-qwen3-0.6b/
cd ~/work/megakernels
python .vibesys/shared/evaluate.py accuracy --task dense-qwen3-0.6b-b300
python .vibesys/shared/evaluate.py benchmark --task dense-qwen3-0.6b-b300 --output-json result.json
```

The B300 runs used CUDA 13.1 and PyTorch 2.13; the MI350X runs ROCm 7.1 and PyTorch 2.10; the Trainium2 runs a trn2.3xlarge with PyTorch 2.14, torch-neuronx 2.14.3 and the Neuron SDK.

## Citation

```bibtex
@misc{kamahori2026megakernels,
  title        = {Democratizing Megakernels for Any Workload with VibeSys},
  author       = {Keisuke Kamahori and Garv Ghai and Xikai Meng and Landy Zhong and Yiqi Mei and Shihang Li and Baris Kasikci},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://syfi.cs.washington.edu/blog/2026-11-25-megakernels/}}
}
```
