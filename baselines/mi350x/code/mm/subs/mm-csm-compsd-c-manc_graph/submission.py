"""mm baseline variant mm-csm-compsd-c-manc_graph (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/mm/lib')
from mmsub import build_runner

CFG = {'attn': 'sdpa-default', 'mode': 'c-manc+graph'}


def build(case):
    return build_runner(case, CFG)
