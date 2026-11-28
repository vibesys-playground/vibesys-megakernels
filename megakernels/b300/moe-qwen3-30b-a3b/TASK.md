# moe-step-qwen3-30b-a3b-b1-s128

Implement one complete Qwen/Qwen3-30B-A3B decode step with the public geometry in `case.json`. Read `reference/megabench/tasks/moe.py` and its included helpers for input layouts and exact PyTorch math.

Edit `submission.py` and your own helper files. Export `build(case: dict) -> run(inputs: dict) -> outputs: dict`. Return `logits`, `next_token`, `k_write`, `v_write`. Compute from current runtime weights, token, KV cache, and any draft inputs; preserve all inputs. The complete step must use at most one GPU kernel launch per rank.

This repository is a VibeSys task: `.vibesys/tasks/moe-step-qwen3-30b-a3b-b1-s128/` holds its check (the outputs
against the PyTorch reference, on fresh inputs, and the launch budget) and its benchmark (the
step's kernel latency in milliseconds, lower is better). Both load a trusted, read-only copy of
the benchmark outside this repository. The machine has 1 NVIDIA B200 GPU(s) (sm_100a),
CUDA 13 with `nvcc` and Nsight Compute (`ncu`), and PyTorch in the default Python.

After the session a separate trusted evaluation grades `submission.py` as it stands at the head
of the branch `vibesys/result/moe-step-qwen3-30b-a3b-b1-s128`.
