# world-frame-step-waypoint15-1b-f128

Implement one complete Overworld/Waypoint-1.5-1B latent_frame step with the public geometry in `case.json`. Read `reference/megabench/tasks/waypoint.py` and its included helpers for input layouts and exact PyTorch math.

Edit `submission.py` and your own helper files. Export `build(case: dict) -> run(inputs: dict) -> outputs: dict`. Return `latent`, `k_write`, `v_write`. Compute from current runtime weights, token, KV cache, and any draft inputs; preserve all inputs. The complete step must use at most one GPU kernel launch per rank.

This repository is a VibeSys task: `.vibesys/tasks/world-frame-step-waypoint15-1b-f128/` holds its check (the outputs
against the PyTorch reference, on fresh inputs, and the launch budget) and its benchmark (the
step's kernel latency in milliseconds, lower is better). Both load a trusted, read-only copy of
the benchmark outside this repository. The machine has 1 NVIDIA B200 GPU(s) (sm_100a),
CUDA 13 with `nvcc` and Nsight Compute (`ncu`), and PyTorch in the default Python.

After the session a separate trusted evaluation grades `submission.py` as it stands at the head
of the branch `vibesys/result/world-frame-step-waypoint15-1b-f128`.
