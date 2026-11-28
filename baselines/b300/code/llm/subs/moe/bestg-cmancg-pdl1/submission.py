# baseline bestg-cmancg-pdl1
import sys
sys.path.insert(0, "/root/bl/llm/lib")
from llmbl.entry import make_build
K = {'fuse': True, 'attn': 'fi', 'gemv': 'fi-cute-dsl', 'moe': 'gather'}
MODE = 'compile:max-autotune-no-cudagraphs+graph'
PDL = True
build = make_build(K, MODE, PDL)
