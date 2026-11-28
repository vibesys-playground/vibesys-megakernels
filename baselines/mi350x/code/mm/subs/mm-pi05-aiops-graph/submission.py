"""mm baseline variant mm-pi05-aiops-graph (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/mm/lib')
from mmsub import build_runner

CFG = {'attn': 'ck', 'ops': 'aiter', 'mode': 'graph'}


def build(case):
    return build_runner(case, CFG)
