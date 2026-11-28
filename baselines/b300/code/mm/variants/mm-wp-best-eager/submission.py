"""mm baseline variant mm-wp-best-eager"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fa4', 'norm': 'frms', 'patch': 'gemm', 'mode': 'eager'}


def build(case):
    return build_runner(case, CFG)
