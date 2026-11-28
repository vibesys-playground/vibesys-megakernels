"""Whole-model MPK task graphs for MegaBench decoder steps (area tag mpk).

Families: "qwen3" (dense, MegaBench dense case), "qwen3moe" (Qwen3-30B-A3B case),
"llama" (Llama-3.1-8B target verification of 5 tokens, spec case).
The graph mirrors upstream mpk-branch demos/builders (demo/qwen3/demo.py,
demo/qwen3/demo_30B_A3B.py, models/qwen3/builder.py) using only upstream MPK
layer APIs; it runs in MPK's online_notoken one-pass mode with the MegaBench
KV cache placed in one page.  Weights are repacked into MPK-attached buffers
once per input-tensor identity; KV once per identity; tokens every call.

Options (env, see mpk_common.opts): workers, schedulers, cutlass (MPK's
use_cutlass_kernel compile flag), splitk (SM100 split-K o_proj/down_proj as
upstream uses on B200).
"""
from __future__ import annotations

import os
import re
import time

import mpk_common as mc
import torch


def _grid_linear(rows: int) -> int:
    from mirage.mpk.models.utils import grid_for_rmsnorm_linear_layer
    return grid_for_rmsnorm_linear_layer(rows)


class MPKDecoder:
    def __init__(self, case: dict, first: dict, family: str):
        import mirage
        from mirage.mpk.models.utils import grid_for_splitk_linear_layer, shuffle_tensors
        from mirage.mpk.persistent_kernel import PersistentKernel

        o = mc.opts()
        p = case["params"]
        self.family, self.p = family, p
        self.shuffle = shuffle_tensors
        L, H = p["layers"], p["hidden"]
        QH, KVH, D = p["q_heads"], p["kv_heads"], p["head_dim"]
        self.L, self.H, self.QH, self.KVH, self.D = L, H, QH, KVH, D
        self.ctx = p["context"]
        self.T = p.get("draft_depth", 0) + 1 if family == "llama" else 1
        T = self.T
        self.vocab = p["vocab"]
        self.vpad = 153600 if family.startswith("qwen3") else ((self.vocab + 2047) // 2048) * 2048
        moe = family == "qwen3moe"
        self.moe = moe
        I = p["intermediate"]
        self.I = I
        theta = 500000.0 if family == "llama" else 1e6
        dev = "cuda"
        bf = dict(device=dev, dtype=torch.bfloat16)
        i32 = dict(device=dev, dtype=torch.int32)
        page = 256
        seq = self.ctx + T
        assert seq <= page

        # ---- buffers MPK reads (weights repacked here) ----
        qkv_rows = (QH + 2 * KVH) * D
        self.w = {
            "embed": torch.empty((self.vocab, H), **bf),
            "lm_head": torch.zeros((self.vpad, H), **bf),
            "fnorm": torch.empty((H,), **bf),
            "ln1": torch.empty((L, H), **bf), "ln2": torch.empty((L, H), **bf),
            "qkv": torch.empty((L, qkv_rows, H), **bf),
            "wo": torch.empty((L, H, QH * D), **bf),
        }
        if family != "llama":
            self.w["qn"] = torch.empty((L, D), **bf)
            self.w["kn"] = torch.empty((L, D), **bf)
        if moe:
            E = p["experts"]
            self.E, self.K = E, p["topk"]
            self.w["wrt"] = torch.empty((L, E, H), **bf)
            self.w["w13"] = torch.empty((L, E, 2 * I, H), **bf)
            self.w["wd"] = torch.empty((L, E, H, I), **bf)
        else:
            self.gu_groups = _grid_linear(2 * I) // 2
            self.w["gu"] = torch.empty((L, 2 * I, H), **bf)
            self.w["wd"] = torch.empty((L, H, I), **bf)
        self.kc = torch.zeros((L, 1, page, KVH, D), **bf)
        self.vc = torch.zeros_like(self.kc)
        cos, sin = mc.rope_tables(4096, D, theta)
        self.cos, self.sin = cos[0].contiguous(), sin[0].contiguous()
        self.ones_d = torch.ones((D,), **bf)

        # ---- activations (attached so outputs/features are readable) ----
        self.a = {
            "emb": torch.zeros((T, H), **bf), "nrm": torch.zeros((T, H), **bf),
            "attn_in": torch.zeros((T, qkv_rows), **bf),
            "attn_out": torch.zeros((T, QH * D), **bf),
            "logits": torch.zeros((T, self.vpad), **bf),
        }
        self.xs = [torch.zeros((T, H), **bf) for _ in range(2 * L)]
        if moe:
            self.a.update({
                "gate": torch.zeros((T, self.E), **bf),
                "topw": torch.zeros((T, self.K), device=dev, dtype=torch.float32),
                "ridx": torch.zeros((self.E, T), **i32),
                "mask": torch.zeros((self.E + 1,), **i32),
                "mid": torch.zeros((T, self.K, 2 * I), **bf),
                "silu": torch.zeros((T, self.K, I), **bf),
                "eout": torch.zeros((T, self.K, H), **bf),
            })
        else:
            self.a.update({"mid": torch.zeros((T, 2 * I), **bf), "silu": torch.zeros((T, I), **bf)})

        self.meta = {
            "step": torch.full((1,), self.ctx, **i32),
            "tokens": torch.zeros((1, seq), device=dev, dtype=torch.int64),
            "input_tokens": torch.zeros((T, 1), device=dev, dtype=torch.int64),
            "output_tokens": torch.zeros((T, 1), device=dev, dtype=torch.int64),
            "num_new_tokens": torch.full((1,), T, **i32),
            "prompt_lengths": torch.full((1,), self.ctx, **i32),
            "qo_indptr_buffer": torch.tensor([0, T], **i32),
            "paged_kv_indptr_buffer_0": torch.tensor([0, 1], **i32),
            "paged_kv_indices_buffer_0": torch.tensor([0], **i32),
            "paged_kv_last_page_len_buffer_0": torch.tensor([seq], **i32),
        }
        workers, scheds = mirage.get_configurations_from_gpu(0)
        workers = o["workers"] or workers
        scheds = o["schedulers"] or scheds
        splitk = o["splitk"] == "1"
        self.cfg = {"family": family, "workers": workers, "schedulers": scheds,
                    "cutlass": o["cutlass"], "splitk": splitk}
        params = PersistentKernel.get_default_init_parameters()
        params.update(mode="online_notoken", test_mode=True, num_workers=workers,
                      num_local_schedulers=scheds, max_seq_length=seq,
                      max_num_batched_tokens=T, max_num_batched_requests=1,
                      max_num_pages=1, page_size=page, meta_tensors=self.meta,
                      use_cutlass_kernel=o["cutlass"])
        pk = self.pk = PersistentKernel(**params)
        self.load_weights(first)

        t0 = time.perf_counter()
        A = lambda t, n: pk.attach_input(torch_tensor=t, name=n)  # noqa: E731
        with mc.sm100_graph(pk, None):
            tok = A(self.meta["input_tokens"], "input_token")
            cos_d, sin_d = A(self.cos, "cos_position_embedding"), A(self.sin, "sin_position_embedding")
            emb, nrm = A(self.a["emb"], "embed_out"), A(self.a["nrm"], "rmsnorm_out")
            attn_in, attn_out = A(self.a["attn_in"], "attn_in"), A(self.a["attn_out"], "attn_out")
            mid, silu = A(self.a["mid"], "mlp_mid"), A(self.a["silu"], "silu_mul_out")
            ones = A(self.ones_d, "dummy_norm")
            if moe:
                gate, topw = A(self.a["gate"], "moe_gate_out"), A(self.a["topw"], "moe_topk_weight")
                ridx, mask = A(self.a["ridx"], "moe_routing_indices"), A(self.a["mask"], "moe_mask")
                eout = A(self.a["eout"], "moe_expert_out")
            pk.embed_layer(input=tok, weight=A(self.w["embed"], "embed_tokens"), output=emb,
                           grid_dim=(1, 1, 1), block_dim=(128, 1, 1), input_source=1)
            x = emb
            for i in range(L):
                pk.rmsnorm_layer(input=x, weight=A(self.w["ln1"][i], f"layer_{i}_ln1"), output=nrm,
                                 grid_dim=(T, 1, 1), block_dim=(128, 1, 1))
                wqkv = A(self.w["qkv"][i], f"layer_{i}_qkv_proj")
                pk.linear_layer(input=nrm, weight=wqkv, output=attn_in,
                                grid_dim=(_grid_linear(qkv_rows), 1, 1), block_dim=(128, 1, 1))
                qk = family != "llama"
                pk.paged_attention_layer(
                    input=attn_in, k_cache=A(self.kc[i], f"layer_{i}_k_cache"),
                    v_cache=A(self.vc[i], f"layer_{i}_v_cache"),
                    q_norm=A(self.w["qn"][i], f"layer_{i}_q_norm") if qk else ones,
                    k_norm=A(self.w["kn"][i], f"layer_{i}_k_norm") if qk else ones,
                    cos_pos_embed=cos_d, sin_pos_embed=sin_d, output=attn_out,
                    grid_dim=(1, KVH, 1), block_dim=(128, 1, 1), enable_qk_norm=qk)
                wo = A(self.w["wo"][i], f"layer_{i}_o_proj")
                if splitk:
                    pk.splitk_linear_layer(input=attn_out, weight=wo, output=x,
                                           grid_dim=grid_for_splitk_linear_layer(H, QH * D),
                                           block_dim=(256, 1, 1))
                    xa = x
                else:
                    xa = A(self.xs[2 * i], f"layer_{i}_x_attn")
                    pk.linear_with_residual_layer(input=attn_out, weight=wo, residual=x, output=xa,
                                                  grid_dim=(H // 64, 1, 1), block_dim=(128, 1, 1))
                pk.rmsnorm_layer(input=xa, weight=A(self.w["ln2"][i], f"layer_{i}_ln2"), output=nrm,
                                 grid_dim=(T, 1, 1), block_dim=(128, 1, 1))
                xm = A(self.xs[2 * i + 1], f"layer_{i}_x_mlp")
                if moe:
                    pk.linear_layer(input=nrm, weight=A(self.w["wrt"][i], f"layer_{i}_moe_gate"),
                                    output=gate, grid_dim=(1, 1, 1), block_dim=(256, 1, 1))
                    pk.moe_topk_softmax_routing_layer(input=gate, output=(topw, ridx, mask),
                                                      grid_dim=(1, 1, 1), block_dim=(256, 1, 1))
                    pk.moe_w13_linear_layer(input=nrm, weight=A(self.w["w13"][i], f"layer_{i}_w13"),
                                            moe_routing_indices=ridx, moe_mask=mask, output=mid,
                                            grid_dim=(10, 2 * I // 128, 1), block_dim=(256, 1, 1))
                    pk.moe_silu_mul_layer(input=mid, output=silu, grid_dim=(T, self.K, 1),
                                          block_dim=(256, 1, 1))
                    pk.moe_w2_linear_layer(input=silu, weight=A(self.w["wd"][i], f"layer_{i}_w2"),
                                           moe_routing_indices=ridx, moe_mask=mask, output=eout,
                                           grid_dim=(8, 16, 1), block_dim=(256, 1, 1))
                    pk.moe_mul_sum_add_layer(input=eout, weight=topw, residual=xa, output=xm,
                                             grid_dim=(T, H // 256, 1), block_dim=(256, 1, 1))
                else:
                    ng = _grid_linear(2 * I)
                    pk.linear_layer(input=nrm, weight=A(self.w["gu"][i], f"layer_{i}_gatedup_proj"),
                                    output=mid, grid_dim=(ng, 1, 1), block_dim=(128, 1, 1))
                    pk.silu_mul_layer(input=mid, output=silu, grid_dim=(ng // 2, 1, 1),
                                      block_dim=(128, 1, 1))
                    wd = A(self.w["wd"][i], f"layer_{i}_down_proj")
                    if splitk:
                        pk.splitk_linear_layer(input=silu, weight=wd, output=xa,
                                               grid_dim=grid_for_splitk_linear_layer(H, I),
                                               block_dim=(256, 1, 1))
                        xm = xa
                    else:
                        pk.linear_with_residual_layer(input=silu, weight=wd, residual=xa, output=xm,
                                                      grid_dim=(H // 64, 1, 1), block_dim=(128, 1, 1))
                if splitk and family == "llama" and i in self._feat_layers():
                    # split-K accumulates in place; snapshot the residual for target_features
                    pk.copy_layer(input=xm, output=A(self.xs[2 * i + 1], f"layer_{i}_feat"),
                                  grid_dim=(1, 1, 1), block_dim=(128, 1, 1))
                x = xm
            self.x_after = None  # features read from xs (non-splitk) or not exported
            pk.rmsnorm_layer(input=x, weight=A(self.w["fnorm"], "model_norm_weight"), output=nrm,
                             grid_dim=(T, 1, 1), block_dim=(128, 1, 1))
            logits = A(self.a["logits"], "argmax_in")
            pk.linear_layer(input=nrm, weight=A(self.w["lm_head"], "lm_head"), output=logits,
                            grid_dim=(_grid_linear(self.vpad), 1, 1), block_dim=(128, 1, 1))
            pv = A(torch.zeros((T, workers), **bf), "argmax_part_value")
            pi = A(torch.zeros((T, workers), device=dev, dtype=torch.int64), "argmax_part_index")
            out = A(self.meta["output_tokens"], "output_token")
            pk.argmax_partial_layer(input=logits, output=(pv, pi), grid_dim=(workers, 1, 1),
                                    block_dim=(128, 1, 1), vocab_size=self.vocab)
            pk.argmax_reduce_layer(input=(pv, pi), output=out, grid_dim=(1, 1, 1), block_dim=(128, 1, 1))
        # Upstream codegen hard-codes RMSNorm eps=1e-6 (task_register.cc,
        # rms_norm_hopper_impl(..., 1e-6f)); Llama-3.1 uses 1e-5. With
        # MPK_RMS_EPS set, patch the generated CUDA source before nvcc.
        eps = os.environ.get("MPK_RMS_EPS")
        if eps:
            self.cfg["rms_eps_patch"] = eps
            orig_gen = pk.kn_graph.generate_task_graph

            def gen(*a, **k):
                r = orig_gen(*a, **k)
                code, n = re.subn(r"(rms_norm_hopper_impl<[^>]*>\([^;]*?)1e-6f\)", r"\g<1>" + eps + "f)", r["cuda_code"])
                assert n >= 1, "rmsnorm eps patch did not apply"
                r["cuda_code"] = code
                return r
            pk.kn_graph.generate_task_graph = gen
        self.compile_dir = mc.compile_or_load(pk, f"{family}", dict(self.cfg, case=case["id"], v=3))
        self.compile_s = time.perf_counter() - t0
        self.splitk = splitk
        self.wkey = self.kvkey = None

    def _feat_layers(self):
        L = self.L
        return (max(0, L // 4 - 1), max(0, L // 2 - 1), L - 1)

    # ---------------------------------------------------------------- inputs
    def weight_names(self):
        n = ["embed", "fnorm", "ln1", "ln2", "wq", "wk", "wv", "wo", "wg", "wu", "wd"]
        if self.family != "llama":
            n += ["qn", "kn"]
        if self.moe:
            n += ["wrt"]
        if self.family in ("llama", "qwen3moe"):
            n += ["lm_head"]
        return n

    def load_weights(self, v: dict) -> None:
        w = self.w
        w["embed"].copy_(v["embed"])
        w["lm_head"][: self.vocab].copy_(v["lm_head"] if "lm_head" in v else v["embed"])
        w["fnorm"].copy_(v["fnorm"])
        for k in ("ln1", "ln2", "wo") + (("qn", "kn") if self.family != "llama" else ()):
            w[k].copy_(v[k])
        for i in range(self.L):
            w["qkv"][i].copy_(self.shuffle([v["wq"][i], v["wk"][i], v["wv"][i]], self.KVH, 0))
        if self.moe:
            w["wrt"].copy_(v["wrt"])
            w["w13"][:, :, : self.I].copy_(v["wg"])
            w["w13"][:, :, self.I:].copy_(v["wu"])
            w["wd"].copy_(v["wd"])
        else:
            for i in range(self.L):
                w["gu"][i].copy_(self.shuffle([v["wg"][i], v["wu"][i]], self.gu_groups, 0))
            w["wd"].copy_(v["wd"])

    def prepare(self, v: dict) -> None:
        wts = mc.tensor_key(*(v[n] for n in self.weight_names()))
        if not mc.same_key(self.wkey, wts):
            self.load_weights(v)
            self.wkey = mc.TensorKey(wts)
        kvs = mc.tensor_key(v["kcache"], v["vcache"])
        if not mc.same_key(self.kvkey, kvs):
            self.kc[:, 0, : self.ctx].copy_(v["kcache"])
            self.vc[:, 0, : self.ctx].copy_(v["vcache"])
            self.kvkey = mc.TensorKey(kvs)
        it = self.meta["input_tokens"].view(-1)
        if self.T == 1:
            it.copy_(v["token"].reshape(-1))
        else:
            it[:1].copy_(v["token"].reshape(-1))
            it[1:].copy_(v["draft_tokens"].reshape(-1))

    def launch(self) -> None:
        self.pk()
        self.pk.wait_func()  # online_notoken does not join worker/scheduler streams

    def __call__(self, v: dict) -> dict:
        self.prepare(v)
        self.launch()
        ctx, T = self.ctx, self.T
        if self.family != "llama":
            return {"logits": self.a["logits"][0, : self.vocab].float(),
                    "next_token": self.meta["output_tokens"].reshape(()).clone(),
                    "k_write": self.kc[:, 0, ctx].clone(), "v_write": self.vc[:, 0, ctx].clone()}
        # Llama target verification epilogue (tiny torch ops on MPK outputs)
        depth = T - 1
        logits = self.a["logits"][:, : self.vocab].float()
        greedy = self.meta["output_tokens"].view(-1)
        drafts = v["draft_tokens"].reshape(-1)
        accepted = (greedy[:depth] == drafts).to(torch.int64).cumprod(0).sum()
        steps = torch.arange(T, device=logits.device)
        committed = torch.where(steps < accepted, torch.cat((drafts, drafts[:1])), -1)
        committed = torch.where(steps == accepted, greedy, committed)
        keep = (steps <= accepted)[None, :, None, None]
        Lr = self.L
        feats = (max(0, Lr // 4 - 1), max(0, Lr // 2 - 1), Lr - 1)
        if True:
            tf = torch.stack([self.xs[2 * f + 1].index_select(0, accepted.reshape(1))[0] for f in feats])
        return {
            "logits": logits, "accepted_count": accepted,
            "committed_count": accepted + 1, "committed_tokens": committed,
            "cache_length": accepted + ctx + 1, "target_features": tf,
            "k_write": self.kc[:, 0, ctx:ctx + T].masked_fill(~keep, 0),
            "v_write": self.vc[:, 0, ctx:ctx + T].masked_fill(~keep, 0),
        }


def make_build(family: str):
    inst = {}

    def build(case: dict):
        def run(inputs: dict) -> dict:
            with torch.inference_mode():
                if "m" not in inst:
                    inst["m"] = MPKDecoder(case, inputs, family)
                return inst["m"](inputs)
        return run
    return build, inst
