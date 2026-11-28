"""mm baseline variant mm-csm-comp-c-ro"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fi', 'mode': 'c-ro'}


def build(case):
    return build_runner(case, CFG)
