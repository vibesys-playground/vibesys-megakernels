"""mm baseline variant mm-pi05-compref-c-manc_graph (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/mm/lib')
from mmsub import build_runner

CFG = {'attn': 'ref', 'kv': 'cat', 'mode': 'c-manc+graph'}


def build(case):
    return build_runner(case, CFG)
