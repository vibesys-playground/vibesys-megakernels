"""LLM baseline variant w4-tri-graph (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/llm/lib')
from llmbl.entry import make_build

K = {'attn': 'sdpa-auto', 'quant': 'triton'}
MODE = 'graph'
build = make_build(K, MODE, False)
