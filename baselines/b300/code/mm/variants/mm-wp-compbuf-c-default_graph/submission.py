"""mm baseline variant mm-wp-compbuf-c-default_graph"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fa4', 'patch': 'gemm', 'mode': 'c-default+graph'}


def build(case):
    return build_runner(case, CFG)
