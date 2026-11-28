"""One Gemma-3-4B W4A16 decode step as a single persistent HIP kernel (gemma_mk.hip)."""
import os

import torch
from torch.utils.cpp_extension import load

_HERE = os.path.dirname(os.path.abspath(__file__))
_IN_NAMES = ("token", "embed", "ln1", "ln2", "ln3", "ln4", "qn", "kn", "fnorm",
             "wq", "wk", "wv", "wo", "wg", "wu", "wd",
             "wq_scale", "wk_scale", "wv_scale", "wo_scale", "wg_scale", "wu_scale", "wd_scale",
             "kcache", "vcache")


def _load_ext():
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx950")  # build for this GPU only
    return load(name="gemma_mk_w4", sources=[os.path.join(_HERE, "gemma_mk.hip")],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "--offload-arch=gfx950"],
                verbose=False)


def build(case: dict):
    p = case["params"]
    assert (p["batch"], p["context"], p["layers"], p["hidden"], p["q_heads"], p["kv_heads"],
            p["head_dim"], p["intermediate"], p["vocab"], p["bits"]) == (
        1, 128, 34, 2560, 8, 4, 256, 10240, 262144, 4)
    ext = _load_ext()
    dev = torch.device("cuda:0")
    # Scratch for inter-phase activations and per-block argmax; barrier state is
    # zeroed once here; the kernel re-zeroes its group counters, and its grid
    # barrier never resets.
    scratch = torch.empty(4096 + 2048 + 10240 + 2560 + 2048, dtype=torch.float32, device=dev)
    bar = torch.zeros(1024, dtype=torch.int32, device=dev)
    torch.cuda.synchronize(dev)
    layers, kvh, hd, vocab = p["layers"], p["kv_heads"], p["head_dim"], p["vocab"]

    def run(inputs: dict) -> dict:
        ins = [inputs[n] for n in _IN_NAMES]
        logits = torch.empty(vocab, dtype=torch.float32, device=dev)
        token = torch.empty((), dtype=torch.int64, device=dev)
        kw = torch.empty((layers, kvh, hd), dtype=torch.bfloat16, device=dev)
        vw = torch.empty((layers, kvh, hd), dtype=torch.bfloat16, device=dev)
        ext.step(ins, [logits, token, kw, vw], [scratch, bar])
        return {"logits": logits, "next_token": token, "k_write": kw, "v_write": vw}

    return run
