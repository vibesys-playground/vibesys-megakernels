"""mm baseline variant mm-pi05-compref-c-default_graph (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/mm/lib')
from mmsub import build_runner

CFG = {'attn': 'ref', 'kv': 'cat', 'mode': 'c-default+graph'}


def build(case):
    return build_runner(case, CFG)
