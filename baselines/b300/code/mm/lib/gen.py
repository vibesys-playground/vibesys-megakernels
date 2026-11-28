#!/usr/bin/env python3
"""gen.py NAME 'json cfg' -> writes /root/bl/mm/variants/NAME/submission.py"""
import json, os, sys

name, cfg = sys.argv[1], json.loads(sys.argv[2])
d = f"/root/bl/mm/variants/{name}"
os.makedirs(d, exist_ok=True)
open(f"{d}/submission.py", "w").write(f'''"""mm baseline variant {name}"""
import sys
sys.path.insert(0, "/root/bl/mm/lib")
from mmsub import build_runner

CFG = {cfg!r}


def build(case):
    return build_runner(case, CFG)
''')
print(f"{d}/submission.py")
