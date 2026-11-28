"""mm baseline variant mm-pi05-stock-eager"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'sdpa-default', 'fuse': False, 'hoist': False, 'mode': 'eager'}


def build(case):
    return build_runner(case, CFG)
