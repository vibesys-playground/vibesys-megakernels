"""LLM baseline variant dense-harness-graph (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/llm/lib')
from llmbl.entry import make_build

K = {'builder': True}
MODE = 'graph'
build = make_build(K, MODE, False)
