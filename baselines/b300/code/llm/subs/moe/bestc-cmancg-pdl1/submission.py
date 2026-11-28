# baseline bestc-cmancg-pdl1
import sys
sys.path.insert(0, "/root/bl/llm/lib")
from llmbl.entry import make_build
K = {'fuse': True, 'attn': 'fi', 'moe': 'triton', 'gemv': 'fi-cute-dsl'}
MODE = 'compile:max-autotune-no-cudagraphs+graph'
PDL = True
build = make_build(K, MODE, PDL)
