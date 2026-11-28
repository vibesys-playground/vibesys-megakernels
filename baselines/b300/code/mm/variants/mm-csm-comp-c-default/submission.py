"""mm baseline variant mm-csm-comp-c-default"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fi', 'mode': 'c-default'}


def build(case):
    return build_runner(case, CFG)
