"""mm baseline variant mm-csm-comp-c-manc_graph"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fi', 'mode': 'c-manc+graph'}


def build(case):
    return build_runner(case, CFG)
