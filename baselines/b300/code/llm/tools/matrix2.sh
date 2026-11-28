#!/bin/bash
T=/root/bl/llm/tools/qq.sh
$T mm-w8 w8 '{"quant": "triton", "attn": "fi"}|compile:max-autotune-no-cudagraphs+graph|1' '{"quant": "triton", "attn": "fi"}|compile:reduce-overhead|1'
$T mm-w4 w4 '{"quant": "int4pack", "attn": "fi"}|compile:max-autotune-no-cudagraphs+graph|1' '{"quant": "int4pack", "attn": "fi"}|compile:reduce-overhead|1'
$T mm-spec spec '{"fuse": true, "attn": "fi-prefill-fa2", "gemv": "fi-cute-dsl"}|compile:max-autotune-no-cudagraphs+graph|1' '{"fuse": true, "attn": "fi-prefill-fa2", "gemv": "fi-cute-dsl"}|compile:reduce-overhead|1'
$T mm-moe moe '{"fuse": true, "attn": "fi", "moe": "triton", "gemv": "fi-cute-dsl"}|compile:max-autotune-no-cudagraphs+graph|1' '{"fuse": true, "attn": "fi", "moe": "triton", "gemv": "fi-cute-dsl"}|compile:reduce-overhead|1'
$T mm-dense dense '{"fuse": true, "attn": "fi", "gemv": "fi-cute-dsl"}|compile:reduce-overhead|1' '{"fuse": true, "attn": "fi", "gemv": "fi-cute-dsl"}|compile:reduce-overhead|0' '{"fuse": true, "attn": "fi", "gemv": "fi-cute-dsl"}|compile:default+graph|1' '{"fuse": true, "attn": "fi", "gemv": "fi-cute-dsl"}|compile:default|0'
$T mm-dense dense '{"fuse": true, "attn": "fi", "gemv": "fi-cute-dsl"}|compile:max-autotune|1' '{"fuse": true, "attn": "fi", "gemv": "fi-cute-dsl"}|compile:max-autotune-no-cudagraphs|1' '{"fuse": true, "attn": "fi", "gemv": "fi-cute-dsl"}|compile:max-autotune-no-cudagraphs+graph|0'
$T mm-w8 w8 '{"quant": "triton", "attn": "fi"}|compile:max-autotune-no-cudagraphs+graph|0' '{"quant": "triton", "attn": "fi"}|compile:default+graph|1'
$T mm-w4 w4 '{"quant": "int4pack", "attn": "fi"}|compile:max-autotune-no-cudagraphs+graph|0' '{"quant": "int4pack", "attn": "fi"}|compile:default+graph|1'
$T mm-spec spec '{"fuse": true, "attn": "fi-prefill-fa2", "gemv": "fi-cute-dsl"}|compile:max-autotune-no-cudagraphs+graph|0' '{"fuse": true, "attn": "fi-prefill-fa2", "gemv": "fi-cute-dsl"}|compile:default+graph|1' '{"fuse": true, "attn": "fi-prefill-fa2"}|compile:max-autotune-no-cudagraphs+graph|1'
$T mm-moe moe '{"fuse": true, "attn": "fi", "moe": "triton", "gemv": "fi-cute-dsl"}|compile:max-autotune-no-cudagraphs+graph|0' '{"fuse": true, "attn": "fi", "moe": "triton", "gemv": "fi-cute-dsl"}|compile:default+graph|1' '{"fuse": true, "attn": "fi", "moe": "triton"}|compile:max-autotune-no-cudagraphs+graph|1'
echo MATRIX2_DONE >> /root/bl/llm/logs/mm-dense.log
