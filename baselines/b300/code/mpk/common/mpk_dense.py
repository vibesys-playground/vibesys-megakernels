"""Native whole-model MPK Qwen3 decode step for MegaBench dense-step-qwen3-06b-b1-s128.

Upstream Qwen3Builder (mirage mpk branch) in online_notoken one-pass mode, with the
MegaBench KV cache (128 tokens) placed in a single 256-token page. Weights are
repacked (fused QKV, interleaved gate/up, padded LM head) into MPK-attached
buffers once per weight identity (data_ptr, _version, shape, dtype); KV and the
token are copied in every call when their identity changes. The graph itself
is compiled once per process.
"""
from __future__ import annotations

import os
import time

import mpk_common as mc
import torch

NAMES = ("ln1", "wq", "wk", "wv", "qn", "kn", "wo", "ln2", "wg", "wu", "wd", "fnorm", "embed")


class NativeQwen3:
    def __init__(self, case: dict, first: dict, layers: int | None = None, graph: str = "builder"):
        import mirage
        from mirage.mpk.models.graph_builder import MirageModelConfig
        from mirage.mpk.models.qwen3.builder import Qwen3Builder
        from mirage.mpk.models.utils import grid_for_rmsnorm_linear_layer, shuffle_tensors
        from mirage.mpk.persistent_kernel import PersistentKernel

        o = mc.opts()
        p = case["params"]
        self.p = p
        self.layers = layers or p["layers"]
        L = self.layers
        self.ctx = p["context"]
        self.vocab = p["vocab"]
        self.shuffle = shuffle_tensors
        self.kvh, self.d = p["kv_heads"], p["head_dim"]
        self.gu_groups = grid_for_rmsnorm_linear_layer(2 * p["intermediate"]) // 2
        dev = "cuda"
        page = 256
        self.kcache = torch.zeros((L, 1, page, self.kvh, self.d), device=dev, dtype=torch.bfloat16)
        self.vcache = torch.zeros_like(self.kcache)
        h = p["hidden"]
        qkv_rows = (p["q_heads"] + 2 * self.kvh) * self.d
        bf = dict(device=dev, dtype=torch.bfloat16)
        self.state = {
            "model.embed_tokens.weight": torch.empty((self.vocab, h), **bf),
            "lm_head.weight": torch.empty((self.vocab, h), **bf),
            "model.norm.weight": torch.empty((h,), **bf),
        }
        for i in range(L):
            pre = f"model.layers.{i}."
            self.state[pre + "input_layernorm.weight"] = torch.empty((h,), **bf)
            self.state[pre + "self_attn.qkv_proj.weight"] = torch.empty((qkv_rows, h), **bf)
            self.state[pre + "self_attn.q_norm.weight"] = torch.empty((self.d,), **bf)
            self.state[pre + "self_attn.k_norm.weight"] = torch.empty((self.d,), **bf)
            self.state[pre + "self_attn.o_proj.weight"] = torch.empty((h, p["q_heads"] * self.d), **bf)
            self.state[pre + "post_attention_layernorm.weight"] = torch.empty((h,), **bf)
            self.state[pre + "mlp.gate_up_proj.weight"] = torch.empty((2 * p["intermediate"], h), **bf)
            self.state[pre + "mlp.down_proj.weight"] = torch.empty((h, p["intermediate"]), **bf)
        i32 = dict(device=dev, dtype=torch.int32)
        self.meta = {
            "step": torch.full((1,), self.ctx, **i32),
            "tokens": torch.zeros((1, self.ctx + 1), device=dev, dtype=torch.int64),
            "input_tokens": torch.zeros((1, 1), device=dev, dtype=torch.int64),
            "output_tokens": torch.zeros((1, 1), device=dev, dtype=torch.int64),
            "num_new_tokens": torch.ones((1,), **i32),
            "prompt_lengths": torch.full((1,), self.ctx, **i32),
            "qo_indptr_buffer": torch.tensor([0, 1], **i32),
            "paged_kv_indptr_buffer_0": torch.tensor([0, 1], **i32),
            "paged_kv_indices_buffer_0": torch.tensor([0], **i32),
            "paged_kv_last_page_len_buffer_0": torch.tensor([self.ctx + 1], **i32),
        }
        workers, scheds = mirage.get_configurations_from_gpu(0)
        if o["workers"]:
            workers = o["workers"]
        if o["schedulers"]:
            scheds = o["schedulers"]
        self.cfg = {"workers": workers, "schedulers": scheds, "cutlass": o["cutlass"]}
        params = PersistentKernel.get_default_init_parameters()
        params.update(mode="online_notoken", test_mode=True, num_workers=workers,
                      num_local_schedulers=scheds, max_seq_length=self.ctx + 1,
                      max_num_batched_tokens=1, max_num_batched_requests=1,
                      max_num_pages=1, page_size=page, meta_tensors=self.meta,
                      use_cutlass_kernel=o["cutlass"])
        self.pk = PersistentKernel(**params)

        class ExportBuilder(Qwen3Builder):
            def new_intermediate_tensors(b):
                super().new_intermediate_tensors()
                b.argmax_in_tensor = torch.zeros((1, b.padded_vocab_size), **bf)
                b.argmax_in = b.mpk.attach_input(b.argmax_in_tensor, name="argmax_in_export")
                b.argmax_part_value_tensor = torch.zeros((1, b.mpk.num_workers), **bf)
                b.argmax_part_value = b.mpk.attach_input(b.argmax_part_value_tensor, name="argmax_pv_export")
                b.argmax_part_index_tensor = torch.zeros((1, b.mpk.num_workers), device=dev, dtype=torch.int64)
                b.argmax_part_index = b.mpk.attach_input(b.argmax_part_index_tensor, name="argmax_pi_export")

        self.builder = ExportBuilder(self.pk)
        cos, sin = mc.rope_tables(4096, self.d, 1e6)
        self._rope = (cos, sin)
        config = MirageModelConfig(
            hidden_size=h, intermediate_size=p["intermediate"], vocab_size=self.vocab,
            local_num_q_heads=p["q_heads"], local_num_kv_heads=self.kvh, head_dim=self.d,
            num_layers=L, k_cache=self.kcache, v_cache=self.vcache,
            position_embeddings=(cos, sin), state_dict=self.state, with_lm_head=True)
        self.load_weights(first)
        t0 = time.perf_counter()
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            sk = {"auto": None, "1": True, "0": False}[o["splitk"]]
            self.cfg["splitk"] = o["splitk"]
            with mc.sm100_graph(self.pk, sk):
                self.builder.build_from_config(config)
        finally:
            torch.set_default_dtype(old)
        self.compile_dir = mc.compile_or_load(
            self.pk, "dense", dict(self.cfg, layers=L, case=case["id"], graph=graph))
        self.compile_s = time.perf_counter() - t0
        self.wkey = None
        self.kvkey = None

    def load_weights(self, v: dict) -> None:
        p = self.p
        L = self.layers
        s = self.state
        s["model.embed_tokens.weight"].copy_(v["embed"])
        s["lm_head.weight"].copy_(v["embed"])  # Qwen3-0.6B ties the LM head
        s["model.norm.weight"].copy_(v["fnorm"])
        if hasattr(self.builder, "lm_head_weight"):
            self.builder.lm_head_weight[: self.vocab].copy_(v["embed"])
        for i in range(L):
            pre = f"model.layers.{i}."
            for tgt, src in (("input_layernorm.weight", "ln1"), ("self_attn.q_norm.weight", "qn"),
                             ("self_attn.k_norm.weight", "kn"), ("self_attn.o_proj.weight", "wo"),
                             ("post_attention_layernorm.weight", "ln2"), ("mlp.down_proj.weight", "wd")):
                s[pre + tgt].copy_(v[src][i])
            s[pre + "self_attn.qkv_proj.weight"].copy_(
                self.shuffle([v["wq"][i], v["wk"][i], v["wv"][i]], self.kvh, 0))
            s[pre + "mlp.gate_up_proj.weight"].copy_(
                self.shuffle([v["wg"][i], v["wu"][i]], self.gu_groups, 0))

    def prepare(self, v: dict) -> None:
        wts = mc.tensor_key(*(v[n] for n in NAMES))
        if not mc.same_key(self.wkey, wts):
            self.load_weights(v)
            self.wkey = mc.TensorKey(wts)
        kvs = mc.tensor_key(v["kcache"], v["vcache"])
        if not mc.same_key(self.kvkey, kvs):
            self.kcache[:, 0, : self.ctx].copy_(v["kcache"][: self.layers])
            self.vcache[:, 0, : self.ctx].copy_(v["vcache"][: self.layers])
            self.kvkey = mc.TensorKey(kvs)
        self.meta["input_tokens"].view(-1).copy_(v["token"].reshape(-1))

    def launch(self) -> None:
        self.pk()
        # online_notoken does not join the worker/scheduler streams back.
        self.pk.wait_func()

    def __call__(self, v: dict) -> dict:
        self.prepare(v)
        self.launch()
        return {
            "logits": self.builder.argmax_in_tensor[0, : self.vocab].float(),
            "next_token": self.meta["output_tokens"].reshape(()).clone(),
            "k_write": self.kcache[:, 0, self.ctx].clone(),
            "v_write": self.vcache[:, 0, self.ctx].clone(),
        }


_INSTANCE = None


def build(case: dict):
    def run(inputs: dict) -> dict:
        global _INSTANCE
        with torch.inference_mode():
            if _INSTANCE is None:
                _INSTANCE = NativeQwen3(case, inputs)
            return _INSTANCE(inputs)
    return run
