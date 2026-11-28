# baseline best-graph-pdl0
import sys
sys.path.insert(0, "/root/bl/llm/lib")
from llmbl.entry import make_build
K = {'quant': 'int4pack', 'attn': 'fi', 'norm': 'fi'}
MODE = 'graph'
PDL = False
build = make_build(K, MODE, PDL)
