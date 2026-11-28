"""mm baseline variant mm-csm-comp-c-ma (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/mm/lib')
from mmsub import build_runner

CFG = {'attn': 'ck', 'mode': 'c-ma'}


def build(case):
    return build_runner(case, CFG)
