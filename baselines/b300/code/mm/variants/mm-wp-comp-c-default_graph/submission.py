"""mm baseline variant mm-wp-comp-c-default_graph"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fa4', 'patch': 'gemm', 'kv': 'cat', 'mode': 'c-default+graph'}


def build(case):
    return build_runner(case, CFG)
