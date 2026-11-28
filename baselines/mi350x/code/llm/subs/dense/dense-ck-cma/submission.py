"""LLM baseline variant dense-ck-cma (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/llm/lib')
from llmbl.entry import make_build

K = {'attn': 'aiter', 'fuse': True, 'norm': 'aiter'}
MODE = 'compile:max-autotune'
build = make_build(K, MODE, False)
