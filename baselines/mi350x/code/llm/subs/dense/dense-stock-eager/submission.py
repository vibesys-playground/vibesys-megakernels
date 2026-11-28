"""LLM baseline variant dense-stock-eager (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/llm/lib')
from llmbl.entry import make_build

K = {'attn': 'sdpa-auto'}
MODE = 'eager'
build = make_build(K, MODE, False)
