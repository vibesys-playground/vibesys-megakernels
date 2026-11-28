"""mm baseline variant mm-pi05-comp-c-manc_graph-pdl"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fa4', 'mode': 'c-manc+graph', 'pdl': True, 'kv': 'cat'}


def build(case):
    return build_runner(case, CFG)
