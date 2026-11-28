"""mm baseline variant mm-pi05-fiops-eager"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fa4', 'ops': 'fi', 'mode': 'eager'}


def build(case):
    return build_runner(case, CFG)
