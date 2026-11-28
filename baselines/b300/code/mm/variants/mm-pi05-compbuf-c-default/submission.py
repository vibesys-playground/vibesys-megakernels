"""mm baseline variant mm-pi05-compbuf-c-default"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {'attn': 'fa4', 'mode': 'c-default'}


def build(case):
    return build_runner(case, CFG)
