import json, subprocess
M={"graph":"graph","cmancg":"compile:max-autotune-no-cudagraphs+graph","cro":"compile:reduce-overhead"}
C=dict(dense="dense-step-qwen3-06b-b1-s128", moe="moe-step-qwen3-30b-a3b-b1-s128", w8="quant-step-gemma3-4b-w8-b1-s128", w4="quant-step-gemma3-4b-w4-b1-s128", spec="spec-target-step-llama31-8b-k4")
F=[
("dense","bestc-cmancg-pdl1",{"fuse":True,"attn":"fi","gemv":"fi-cute-dsl"},"cmancg",1),
("dense","bestc-cro-pdl1",{"fuse":True,"attn":"fi","gemv":"fi-cute-dsl"},"cro",1),
("dense","best-graph-pdl1",{"fuse":True,"norm":"fi","attn":"fi","gemv":"fi-cute-dsl"},"graph",1),
("dense","stock-cmancg-pdl0",{"attn":"sdpa-auto"},"cmancg",0),
("w8","bestc-cmancg-pdl1",{"quant":"triton","attn":"fi"},"cmancg",1),
("w8","bestc-cro-pdl1",{"quant":"triton","attn":"fi"},"cro",1),
("w8","best-graph-pdl0",{"quant":"triton","attn":"fi","norm":"fi"},"graph",0),
("w8","stock-cmancg-pdl0",{"quant":"dequant","attn":"sdpa-auto"},"cmancg",0),
("w4","bestc-cmancg-pdl1",{"quant":"int4pack","attn":"fi"},"cmancg",1),
("w4","bestc-cro-pdl1",{"quant":"int4pack","attn":"fi"},"cro",1),
("w4","best-graph-pdl0",{"quant":"int4pack","attn":"fi","norm":"fi"},"graph",0),
("w4","stock-cmancg-pdl0",{"quant":"dequant","attn":"sdpa-auto"},"cmancg",0),
("spec","bestc-cmancg-pdl1",{"fuse":True,"attn":"fi-prefill-fa2","gemv":"fi-cute-dsl"},"cmancg",1),
("spec","best-graph-pdl1",{"fuse":True,"norm":"fi","attn":"fi-prefill-fa2","gemv":"fi-cute-dsl"},"graph",1),
("spec","stock-cmancg-pdl0",{"attn":"sdpa-auto"},"cmancg",0),
("moe","stock-cmancg-pdl0",{"attn":"sdpa-auto"},"cmancg",0),
("moe","bestg-cmancg-pdl1",{"fuse":True,"attn":"fi","gemv":"fi-cute-dsl","moe":"gather"},"cmancg",1),
("moe","bestc-cmancg-pdl1",{"fuse":True,"attn":"fi","moe":"triton","gemv":"fi-cute-dsl"},"cmancg",1),
("moe","best-graph-pdl1",{"fuse":True,"norm":"fi","attn":"fi","moe":"triton","gemv":"fi-cute-dsl"},"graph",1),
]
out=[]
for cs,name,K,m,p in F:
    path=subprocess.check_output(["python3","/root/bl/llm/tools/gen.py",cs,name,json.dumps(K),M[m],str(p)],text=True).strip()
    out.append({"case":C[cs],"name":"llm-"+name,"submission":path,"kernels":K,"mode":M[m],"pdl":bool(p),
                "prepacked":bool(K.get("fuse") or K.get("quant")=="int4pack")})
json.dump(out,open("/root/bl/llm/final_candidates.json","w"),indent=1)
print(len(out))
