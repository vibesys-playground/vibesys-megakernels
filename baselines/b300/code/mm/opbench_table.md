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