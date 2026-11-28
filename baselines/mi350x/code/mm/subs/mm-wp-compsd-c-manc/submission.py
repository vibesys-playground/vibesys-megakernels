"""mm baseline variant mm-wp-compsd-c-manc (MI350X)."""
import sys
sys.path.insert(0, '<campaign-dir>/kbl/code/mm/lib')
from mmsub import build_runner

CFG = {'attn': 'sdpa-default', 'patch': 'gemm', 'kv': 'cat', 'mode': 'c-manc'}


def build(case):
    return build_runner(case, CFG)
