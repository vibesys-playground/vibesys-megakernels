"""mm baseline variant mm-csm-fiops-graph-pdl"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fi', 'ops': 'fi', 'mode': 'graph', 'pdl': True}


def build(case):
    return build_runner(case, CFG)
