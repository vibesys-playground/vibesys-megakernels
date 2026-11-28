# baseline bestc-cro-pdl1
import sys
sys.path.insert(0, "/root/bl/llm/lib")
from llmbl.entry import make_build
K = {'fuse': True, 'attn': 'fi', 'gemv': 'fi-cute-dsl'}
MODE = 'compile:reduce-overhead'
PDL = True
build = make_build(K, MODE, PDL)
