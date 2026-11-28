"""LLM baseline variant w8-hw8a16-cmancg (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/llm/lib')
from llmbl.entry import make_build

K = {'attn': 'sdpa-auto', 'quant': 'harness'}
MODE = 'compile:max-autotune-no-cudagraphs+graph'
build = make_build(K, MODE, False)
