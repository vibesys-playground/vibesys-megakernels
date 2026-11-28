"""LLM baseline variant w8-stock-eager (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/llm/lib')
from llmbl.entry import make_build

K = {'attn': 'sdpa-auto', 'quant': 'dequant'}
MODE = 'eager'
build = make_build(K, MODE, False)
