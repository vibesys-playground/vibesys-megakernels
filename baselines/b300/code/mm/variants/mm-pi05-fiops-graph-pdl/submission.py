"""mm baseline variant mm-pi05-fiops-graph-pdl"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fa4', 'ops': 'fi', 'mode': 'graph', 'pdl': True}


def build(case):
    return build_runner(case, CFG)
