#!/bin/bash
T=/root/bl/llm/tools/qq.sh
$T q-moe moe '{"attn":"fi","moe":"triton"}|graph|0' '{"attn":"fi","moe":"grouped_mm"}|graph|0' '{"attn":"fi","moe":"gather"}|graph|0' '{"fuse":true,"norm":"fi","attn":"fi","moe":"triton","gemv":"fi-cute-dsl"}|graph|1'
$T q-w8 w8 '{"quant":"harness","attn":"fi"}|graph|0' '{"quant":"triton","attn":"fi"}|graph|0' '{"quant":"int8pack","attn":"fi"}|graph|0' '{"quant":"triton","attn":"fi","norm":"fi"}|graph|1'
$T q-spec spec '{"attn":"fi-prefill-fa2"}|graph|0' '{"fuse":true,"norm":"fi","attn":"fi-prefill-fa2"}|graph|0' '{"fuse":true,"norm":"fi","attn":"fi-prefill-fa2","gemv":"fi-cute-dsl"}|graph|1' '{"fuse":true,"norm":"fi","attn":"sdpa-auto","gemv":"fi-cute-dsl"}|graph|1'
$T q-dense dense '{"fuse":true,"norm":"fi","attn":"fi","gemv":"fi-cute-dsl"}|compile:max-autotune-no-cudagraphs+graph|1' '{"fuse":true,"attn":"fi","gemv":"fi-cute-dsl"}|compile:max-autotune-no-cudagraphs+graph|1'
echo CHAIN1_DONE >> /root/bl/llm/logs/q-dense.log
