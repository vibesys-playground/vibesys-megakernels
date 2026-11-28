"""mm baseline variant mm-wp-bestsd-graph (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/mm/lib')
from mmsub import build_runner

CFG = {'attn': 'sdpa-default', 'norm': 'frms', 'patch': 'gemm', 'mode': 'graph'}


def build(case):
    return build_runner(case, CFG)
