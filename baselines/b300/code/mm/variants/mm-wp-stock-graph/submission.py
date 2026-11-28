"""mm baseline variant mm-wp-stock-graph"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'sdpa-default', 'fuse_qkv': False, 'hoist': False, 'mode': 'graph'}


def build(case):
    return build_runner(case, CFG)
