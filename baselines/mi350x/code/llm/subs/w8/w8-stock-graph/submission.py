"""LLM baseline variant w8-stock-graph (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/llm/lib')
from llmbl.entry import make_build

K = {'attn': 'sdpa-auto', 'quant': 'dequant'}
MODE = 'graph'
build = make_build(K, MODE, False)
