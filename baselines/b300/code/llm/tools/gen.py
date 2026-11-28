#!/usr/bin/env python3
"""gen.py CASE_SHORT NAME 'K-json' MODE PDL -> writes /root/bl/llm/subs/CASE_SHORT/NAME/submission.py, prints path"""
import json, os, sys
cs, name, K, mode, pdl = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4], sys.argv[5] == "1"
d = f"/root/bl/llm/subs/{cs}/{name}"
os.makedirs(d, exist_ok=True)
open(f"{d}/submission.py", "w").write(f'''# baseline {name}
import sys
sys.path.insert(0, "/root/bl/llm/lib")
from llmbl.entry import make_build
K = {K!r}
MODE = {mode!r}
PDL = {pdl!r}
build = make_build(K, MODE, PDL)
''')
print(f"{d}/submission.py")
