Old VM (sbx_01M89ZMR..., deleted 19:16 UTC 2026-11-25) results:
- mirage mpk ed771bd built (~10 min incl rust). Upstream target_cc==100 checks -> sm100_graph workaround needed.
- dense native-builder (Qwen3Builder, online_notoken, 128 workers/80 sched, no cutlass, no splitk): compile ~1-2 min.
  1 trial: logits mismatch 143776/151936, max_abs 0.1787 (max_ref 3.25); next_token equal; k_write mismatch 22438/28672 max_abs 0.273; v_write 22181/28672 max_abs 0.227.
  graph-only CUDA-event p50 1.667 ms (host 1.688); full call 1.748 ms (event) / 1.768 host. 7733 tasks, 1750 events.
