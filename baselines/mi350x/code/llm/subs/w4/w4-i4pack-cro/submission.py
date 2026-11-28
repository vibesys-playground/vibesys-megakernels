"""LLM baseline variant w4-i4pack-cro (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/llm/lib')
from llmbl.entry import make_build

K = {'attn': 'sdpa-auto', 'quant': 'int4pack'}
MODE = 'compile:reduce-overhead'
build = make_build(K, MODE, False)
