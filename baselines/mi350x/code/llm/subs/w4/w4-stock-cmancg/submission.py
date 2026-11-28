"""LLM baseline variant w4-stock-cmancg (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/llm/lib')
from llmbl.entry import make_build

K = {'attn': 'sdpa-auto', 'quant': 'dequant'}
MODE = 'compile:max-autotune-no-cudagraphs+graph'
build = make_build(K, MODE, False)
