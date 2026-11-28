"""LLM baseline variant dense-ck-cro (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/llm/lib')
from llmbl.entry import make_build

K = {'attn': 'aiter', 'fuse': True, 'norm': 'aiter'}
MODE = 'compile:reduce-overhead'
build = make_build(K, MODE, False)
