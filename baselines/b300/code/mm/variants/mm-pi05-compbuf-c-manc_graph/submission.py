"""mm baseline variant mm-pi05-compbuf-c-manc_graph"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fa4', 'mode': 'c-manc+graph'}


def build(case):
    return build_runner(case, CFG)
