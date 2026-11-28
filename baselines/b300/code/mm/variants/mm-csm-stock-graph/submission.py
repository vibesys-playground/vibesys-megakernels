"""mm baseline variant mm-csm-stock-graph"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'sdpa-default', 'fuse': False, 'mode': 'graph'}


def build(case):
    return build_runner(case, CFG)
