import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
HY4_DIR = ROOT / "tools/hy4_flash"
QUANT_DIR = ROOT / "tools/quantize"
EXL3_ROOT = QUANT_DIR / "exl3_int8"
if str(HY4_DIR) not in sys.path:
    sys.path.insert(0, str(HY4_DIR))
if str(QUANT_DIR) not in sys.path:
    sys.path.insert(0, str(QUANT_DIR))

import decoder
import checkpoint as hy4_checkpoint
import linear as hy4_linear
import quantize as hy4_quantize
import validate_exl3


def _load_allocation():
    name = "_test_hy4_allocation_ref"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, str(EXL3_ROOT / "exllamav3/conversion/allocation.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _real_42layer_config() -> dict:
    layer_types = [
        "deepseek_sparse_attention" if (i == 0 or i % 4 == 1) else "sliding_attention"
        for i in range(42)
    ]
    mlp_types = ["dense"] + ["sparse"] * 41
    return {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "text_config": {
            "architectures": ["HYV4FlashForCausalLM"],
            "model_type": "hy_v4_flash",
            "num_hidden_layers": 42,
            "hidden_size": 3072,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "qk_head_dim": 256,
            "v_head_dim": 256,
            "num_attention_heads": 32,
            "swa_num_attention_heads": 64,
            "compressed_indexer_head_dim": 128,
            "compressed_indexer_num_attention_heads": 16,
            "intermediate_size": 13824,
            "routed_expert_hidden_size": 1536,
            "moe_intermediate_size": 1536,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "hc_mult": 4,
            "engram_layer_ids": [2, 12, 22, 32],
            "engram_n_embed_per_ngram": 768,
            "engram_n_head_per_ngram": 8,
            "engram_max_ngram_size": 3,
            "vocab_size": 120832,
            "layer_types": layer_types,
            "mlp_layer_types": mlp_types,
        },
    }


def _tiny_hy4_config() -> dict:
    return {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "text_config": {
            "architectures": ["HYV4FlashForCausalLM"],
            "model_type": "hy_v4_flash",
            "num_hidden_layers": 2,
            "hidden_size": 256,
            "q_lora_rank": 128,
            "kv_lora_rank": 128,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 64,
            "qk_head_dim": 128,
            "v_head_dim": 128,
            "num_attention_heads": 2,
            "swa_num_attention_heads": 2,
            "compressed_indexer_head_dim": 128,
            "compressed_indexer_num_attention_heads": 2,
            "compressed_indexer_candidate_topk": 64,
            "intermediate_size": 256,
            "routed_expert_hidden_size": 128,
            "moe_intermediate_size": 128,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scaling_factor": 2.0,
            "swiglu_limit": 10.0,
            "hc_mult": 4,
            "rms_norm_eps": 1e-5,
            "sliding_window": 16,
            "engram_layer_ids": [2],
            "engram_n_embed_per_ngram": 128,
            "engram_n_head_per_ngram": 2,
            "engram_max_ngram_size": 3,
            "engram_fp8_embedding": True,
            "engram_pad_id": 0,
            "engram_seed": 0,
            "engram_layer_head_vocab_sizes": {"2": [[7, 11], [13, 17]]},
            "vocab_size": 256,
            "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "rope_parameters": {
                "sliding_attention": {"rope_theta": 10000},
                "deepseek_sparse_attention": {"rope_theta": 10000000},
            },
        },
    }


def _pack_mock_exl3(name: str, k: int, n: int, bits: int, seed: int) -> dict[str, torch.Tensor]:
    pk, pn = hy4_quantize.pad128(k), hy4_quantize.pad128(n)
    gen = torch.Generator().manual_seed(seed & 0x7FFFFFFF)
    trellis = torch.randint(-32768, 32767, (pk // 16, pn // 16, 16 * bits), generator=gen, dtype=torch.int16)
    suh = torch.where(torch.randint(0, 2, (pk,), generator=gen) == 0, 1.0, -1.0).half()
    svh = (torch.randn(pn, generator=gen) * 0.05).half()
    mul1 = torch.tensor(hy4_quantize.MUL24_MULTIPLIER, dtype=torch.int32)
    return {
        f"{name}.trellis": trellis,
        f"{name}.suh": suh,
        f"{name}.svh": svh,
        f"{name}.mul1": mul1,
    }


def _make_mock_quantize_fn(calls: list, fail_on_prefix: str | None = None):
    def _fn(name, weight_kn, hessian, sample_count, bits, *, seed, sigma_reg, device):
        if fail_on_prefix is not None and name.startswith(fail_on_prefix):
            raise RuntimeError(f"simulated failure on {name}")
        if not torch.isfinite(hessian).all():
            raise AssertionError(f"non-finite hessian for {name}")
        calls.append((name, bits, tuple(weight_kn.shape), int(sample_count)))
        k, n = weight_kn.shape
        packed = _pack_mock_exl3(name, k, n, bits, seed)
        return packed

    return _fn


def _create_tiny_bf16_checkpoint(bf16_dir: Path, cfg: dict):
    bf16_dir.mkdir(parents=True, exist_ok=True)
    tc = cfg["text_config"]
    gen = torch.Generator().manual_seed(42)

    def rand_bf16(*shape, scale=0.02):
        return (torch.randn(*shape, generator=gen) * scale).bfloat16()

    tensors = {
        "model.embed_tokens.weight": rand_bf16(tc["vocab_size"], tc["hidden_size"]),
        "model.norm.weight": torch.ones(tc["hidden_size"], dtype=torch.bfloat16),
        "model.hc_head.hc_head_fn": rand_bf16(tc["hc_mult"], tc["hc_mult"] * tc["hidden_size"]),
        "model.hc_head.hc_head_scale": torch.ones(1, dtype=torch.bfloat16),
        "model.hc_head.hc_head_base": torch.zeros(1, tc["hc_mult"], dtype=torch.bfloat16),
    }

    specs = hy4_quantize.hy4_linear_specs(cfg)
    for stem, (k, n) in specs.items():
        tensors[stem + ".weight"] = rand_bf16(n, k)
        if ".engram_layer." in stem:
            tensors[stem + ".bias"] = rand_bf16(n, scale=0.01)

    for layer in range(tc["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        sliding = tc["layer_types"][layer] == "sliding_attention"
        heads = tc["swa_num_attention_heads"] if sliding else tc["num_attention_heads"]
        for hc_name in ("hc_attn_layer", "hc_mlp_layer"):
            hp = p + hc_name + ".hc_pre.hc_"
            tensors[hp + "fn"] = rand_bf16(2 * tc["hc_mult"], tc["hc_mult"] * tc["hidden_size"])
            tensors[hp + "scale"] = torch.ones(2, dtype=torch.bfloat16)
            tensors[hp + "base"] = torch.zeros(2, tc["hc_mult"], dtype=torch.bfloat16)
        tensors[p + "input_layernorm.weight"] = torch.ones(tc["hidden_size"], dtype=torch.bfloat16)
        tensors[p + "post_attention_layernorm.weight"] = torch.ones(tc["hidden_size"], dtype=torch.bfloat16)
        ap = p + "self_attn."
        tensors[ap + "q_a_layernorm.weight"] = torch.ones(tc["q_lora_rank"], dtype=torch.bfloat16)
        tensors[ap + "kv_a_layernorm.weight"] = torch.ones(tc["kv_lora_rank"], dtype=torch.bfloat16)
        tensors[ap + "learnable_sink_param"] = torch.zeros(heads, dtype=torch.bfloat16)
        tensors[ap + "post_proj_norm.weight"] = torch.ones(tc["hidden_size"], dtype=torch.bfloat16)
        if not sliding:
            ip = ap + "compressed_indexer."
            tensors[ip + "token_key_norm.weight"] = torch.ones(tc["compressed_indexer_head_dim"], dtype=torch.bfloat16)
            tensors[ip + "key_norm.weight"] = torch.ones(tc["compressed_indexer_head_dim"], dtype=torch.bfloat16)
            tensors[ip + "query_projection.weight"] = rand_bf16(
                tc["compressed_indexer_num_attention_heads"] * tc["compressed_indexer_head_dim"],
                tc["q_lora_rank"],
            )
            tensors[ip + "head_weight_projection.weight"] = rand_bf16(
                tc["compressed_indexer_num_attention_heads"], tc["hidden_size"]
            )
            tensors[ip + "key_gate_projection.weight"] = rand_bf16(1, tc["compressed_indexer_head_dim"])
            tensors[ip + "key_value_projection.weight"] = rand_bf16(
                tc["compressed_indexer_head_dim"], tc["compressed_indexer_head_dim"]
            )
            tensors[ip + "intra_group_ape"] = torch.zeros(4, 1, dtype=torch.bfloat16)
        if (layer + 1) in tc["engram_layer_ids"]:
            ep = p + "engram_layer."
            sizes = tc["engram_layer_head_vocab_sizes"][str(layer + 1)]
            total_rows = sum(sum(group) for group in sizes)
            head_dim = tc["engram_n_embed_per_ngram"] // tc["engram_n_head_per_ngram"]
            n_heads = (tc["engram_max_ngram_size"] - 1) * tc["engram_n_head_per_ngram"]
            tensors[ep + "multi_head_embedding.embedding.weight"] = rand_bf16(total_rows, head_dim)
            tensors[ep + "lookup_table"] = torch.arange(tc["vocab_size"], dtype=torch.int32)
            tensors[ep + "unified_pre_gamma"] = torch.ones(tc["hidden_size"], dtype=torch.bfloat16)
            for h in range(n_heads):
                tensors[ep + f"lookup_per_head_norms.{h}.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
            for h in range(tc["hc_mult"]):
                tensors[ep + f"norm_key.{h}.weight"] = torch.ones(tc["hidden_size"], dtype=torch.bfloat16)
                tensors[ep + f"norm_query.{h}.weight"] = torch.ones(tc["hidden_size"], dtype=torch.bfloat16)
                tensors[ep + f"unified_per_hc_scales.{h}"] = torch.ones(1, dtype=torch.bfloat16)
        if tc["mlp_layer_types"][layer] == "dense":
            tensors[p + "mlp.post_fc2_norm.weight"] = torch.ones(tc["hidden_size"], dtype=torch.bfloat16)
        else:
            tensors[p + "mlp.gate.weight"] = rand_bf16(tc["n_routed_experts"], tc["hidden_size"])
            tensors[p + "mlp.gate.e_score_correction_bias"] = torch.zeros(tc["n_routed_experts"], dtype=torch.bfloat16)
            tensors[p + "mlp.combine_output_norm.weight"] = torch.ones(tc["hidden_size"], dtype=torch.bfloat16)
            tensors[p + "mlp.experts.gate_up_proj"] = rand_bf16(
                tc["n_routed_experts"], 2 * tc["moe_intermediate_size"], tc["routed_expert_hidden_size"]
            )
            tensors[p + "mlp.experts.down_proj"] = rand_bf16(
                tc["n_routed_experts"], tc["routed_expert_hidden_size"], tc["moe_intermediate_size"]
            )

    save_file(tensors, str(bf16_dir / "model-00001-of-00001.safetensors"))
    wm = {k: "model-00001-of-00001.safetensors" for k in sorted(tensors)}
    hy4_quantize.atomic_json(bf16_dir / "model.safetensors.index.json", {"weight_map": wm}, indent=2)
    hy4_quantize.atomic_json(bf16_dir / "config.json", cfg, indent=2)
    (bf16_dir / "LICENSE").write_text("license\n", encoding="utf-8")
    hy4_quantize.atomic_json(bf16_dir / "generation_config.json", {"bos_token_id": 1}, indent=2)
    return tensors


def _create_tiny_reuse_checkpoint(
    bf16_dir: Path,
    bf16_tensors: dict,
    reuse_dir: Path,
    cfg: dict,
    *,
    bpw: float = 4.0,
    with_int8_embed: bool = True,
):
    from convert_engram import encode as encode_engram

    reuse_dir.mkdir(parents=True, exist_ok=True)
    tc = cfg["text_config"]
    specs = hy4_quantize.hy4_all_linear_specs(cfg)
    expert_bits = hy4_quantize.default_mixed_expert_bits(cfg) if bpw == 3.5 else None
    plan = hy4_quantize.build_hy4_bit_plan(
        specs.keys(),
        bpw,
        head_bits=6,
        min_attn_shared_5bit=False,
        expert_bits=expert_bits,
    )

    quant_weight_keys = {k + ".weight" for k in plan}
    quant_bias_keys = {k + ".bias" for k in plan}
    engram_table_key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"

    part_idx = 5
    raw_tensors = {}
    for k, v in sorted(bf16_tensors.items()):
        if k in quant_weight_keys or k in quant_bias_keys or ".mlp.experts." in k:
            continue
        if k == engram_table_key:
            codes, scales = encode_engram(v)
            save_file(
                {engram_table_key: codes, engram_table_key + ".scale": scales},
                str(reuse_dir / f"{engram_table_key}.fp8.safetensors"),
            )
            continue
        if with_int8_embed and k == "model.embed_tokens.weight":
            g = v.float().reshape(v.shape[0], v.shape[1] // 32, 32)
            scales = (g.abs().amax(-1).clamp_min(1e-8) / 127.0).half()
            codes = (g / scales.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).reshape_as(v)
            save_file(
                {"model.embed_tokens.int8_w32": codes, "model.embed_tokens.int8_w32_scales": scales},
                str(reuse_dir / f"part-{part_idx:05d}.safetensors"),
            )
            part_idx += 1
            continue
        raw_tensors[k] = v
    save_file(raw_tensors, str(reuse_dir / f"part-{part_idx:05d}.safetensors"))
    part_idx += 1

    for stem in sorted(k for k in plan if ".mlp.experts." not in k):
        k_dim, n_dim = specs[stem]
        packed = _pack_mock_exl3(stem, k_dim, n_dim, plan[stem], hy4_quantize.matrix_seed(7, stem))
        if (stem + ".bias") in bf16_tensors:
            packed[stem + ".bias"] = bf16_tensors[stem + ".bias"]
        save_file(packed, str(reuse_dir / f"part-{part_idx:05d}.safetensors"))
        part_idx += 1

    exp_bundle = {}
    for stem in sorted(k for k in plan if ".mlp.experts." in k):
        k_dim, n_dim = specs[stem]
        exp_bundle.update(_pack_mock_exl3(stem, k_dim, n_dim, plan[stem], hy4_quantize.matrix_seed(7, stem)))
    save_file(exp_bundle, str(reuse_dir / f"part-{part_idx:05d}.safetensors"))

    wm = {}
    shard_headers = {}
    shard_sha = {}
    total_bytes = 0
    for shard_path in sorted(reuse_dir.glob("*.safetensors")):
        header, _ = hy4_quantize.read_safetensors_header(shard_path)
        shard_headers[shard_path.name] = header
        shard_sha[shard_path.name] = hy4_quantize.file_sha256(shard_path)
        for tname, spec in header.items():
            if tname == "__metadata__":
                continue
            wm[tname] = shard_path.name
            total_bytes += spec["data_offsets"][1] - spec["data_offsets"][0]

    hy4_quantize.atomic_json(
        reuse_dir / "model.safetensors.index.json",
        {"metadata": {"total_size": total_bytes}, "weight_map": wm},
        indent=2,
    )

    tensor_storage = {}
    linear_storage = {}
    by_stem = {}
    for tname, shard in sorted(wm.items()):
        by_stem.setdefault(hy4_quantize._tensor_stem(tname), []).append((tname, shard_headers[shard][tname]))
    for stem, entries in sorted(by_stem.items()):
        stored = {
            tname: {
                "shape": spec["shape"],
                "n_bytes": spec["data_offsets"][1] - spec["data_offsets"][0],
                "dtype": hy4_quantize.ST_DTYPE_TO_TORCH[spec["dtype"]],
            }
            for tname, spec in entries
        }
        entry = {"stored_tensors": stored}
        if (stem + ".trellis") in stored:
            bits = stored[stem + ".trellis"]["shape"][2] // 16
            entry.update(quant_format="exl3", bits_per_weight=bits, mul1_multiplier=hy4_quantize.MUL24_MULTIPLIER)
            if ".mlp.experts." not in stem:
                k_dim, n_dim = specs[stem]
                linear_storage[stem + ".weight"] = {
                    "original_shape": [k_dim, n_dim],
                    "padded_shape": [hy4_quantize.pad128(k_dim), hy4_quantize.pad128(n_dim)],
                    "bits": bits,
                }
        tensor_storage[stem] = entry

    qc_common = {
        "quant_method": "exl3",
        "version": "1.5.0",
        "bits": float(bpw),
        "out_scales": "always",
        "calibration": {"rows": 2, "cols": 8},
        "codebook": "mul1",
        "mul1_multiplier": hy4_quantize.MUL24_MULTIPLIER,
        "head_bits": 6,
        "linear_storage": linear_storage,
        "engram_dtype": "BF16",
        "expert_layout": "split",
    }
    qc_full = dict(qc_common, tensor_storage=tensor_storage)
    hy4_quantize.atomic_json(reuse_dir / "quantization_config.json", qc_full, indent=2)
    out_cfg = dict(tc, exl3_text_only=True, quantization_config=qc_common)
    hy4_quantize.atomic_json(reuse_dir / "config.json", out_cfg, indent=2)
    hy4_quantize.atomic_json(
        reuse_dir / "conversion_report.json",
        {
            "tensor_bytes": total_bytes,
            "shards": len(shard_sha),
            "decoder_code_bpw": float(bpw),
            "head_bits": 6,
            "assembly_signature": {"settings_sha256": "source-sig"},
            "shard_sha256": shard_sha,
            "engram_fp8_embedding": {"format": "E4M3FN", "files": 1},
        },
        indent=2,
    )
    (reuse_dir / "LICENSE").write_text("license\n", encoding="utf-8")


def _make_cal_file(path: Path, rows: int = 2, cols: int = 8, vocab: int = 256):
    gen = torch.Generator().manual_seed(123)
    ids = torch.randint(1, vocab, (rows, cols), generator=gen, dtype=torch.int64)
    save_file({"input_ids": ids}, str(path))


class Hy4BitPlanTests(unittest.TestCase):
    def test_role_parity_with_allocation_on_full_42layer_model(self):
        alloc = _load_allocation()
        cfg = _real_42layer_config()
        specs = hy4_quantize.hy4_all_linear_specs(cfg)
        self.assertEqual(len(specs), 63469)
        for key in specs:
            self.assertEqual(hy4_quantize.is_protected_attn_key(key), alloc.is_attention_key(key))
            self.assertEqual(hy4_quantize.is_shared_expert_key(key), alloc.is_shared_expert_key(key))
            self.assertEqual(hy4_quantize.is_indexer_key(key), alloc.is_indexer_key(key))

    def test_full_42layer_default_5bit_protection_and_exclusions(self):
        cfg = _real_42layer_config()
        specs = hy4_quantize.hy4_all_linear_specs(cfg)
        plan = hy4_quantize.build_hy4_bit_plan(specs.keys(), 4.0)
        summary = hy4_quantize.summarize_bit_plan(plan, specs)

        self.assertEqual(summary["total_linears"], 63469)
        self.assertEqual(summary["decoder_quantized_weights"], 154735607808)
        self.assertEqual(summary["protected_attn"], 252)
        self.assertEqual(summary["protected_shared_experts"], 123)
        self.assertEqual(summary["protected_total"], 375)
        self.assertEqual(summary["routed_experts"], 62976)
        self.assertEqual(summary["by_bits"], {"4": 63093, "5": 375, "6": 1})

        five_bit_keys = {k for k, b in plan.items() if b == 5}
        self.assertEqual(len(five_bit_keys), 375)
        for i in range(42):
            for proj in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "linear_gate"):
                self.assertEqual(plan[f"model.layers.{i}.self_attn.{proj}"], 5)
        for i in range(1, 42):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                self.assertEqual(plan[f"model.layers.{i}.mlp.shared_experts.{proj}"], 5)

        for k, b in plan.items():
            if ".compressed_indexer." in k:
                self.assertEqual(b, 4)
            if ".mlp.experts." in k:
                self.assertEqual(b, 4)
            if ".routed_expert_down_proj" in k or ".routed_expert_up_proj" in k:
                self.assertEqual(b, 4)
            if k.startswith("model.layers.0.mlp."):
                self.assertEqual(b, 4)
            if ".engram_layer." in k:
                self.assertEqual(b, 4)
        self.assertEqual(plan["lm_head"], 6)

    def test_opt_out_high_bpw_and_35bpw(self):
        cfg = _real_42layer_config()
        specs = hy4_quantize.hy4_all_linear_specs(cfg)

        plan_opt_out = hy4_quantize.build_hy4_bit_plan(specs.keys(), 4.0, min_attn_shared_5bit=False)
        self.assertEqual(hy4_quantize.summarize_bit_plan(plan_opt_out, specs)["by_bits"], {"4": 63468, "6": 1})

        plan_5 = hy4_quantize.build_hy4_bit_plan(specs.keys(), 5.0, min_attn_shared_5bit=True)
        self.assertEqual(hy4_quantize.summarize_bit_plan(plan_5, specs)["by_bits"], {"5": 63468, "6": 1})

        plan_6 = hy4_quantize.build_hy4_bit_plan(specs.keys(), 6.0, min_attn_shared_5bit=True)
        self.assertEqual(hy4_quantize.summarize_bit_plan(plan_6, specs)["by_bits"], {"6": 63469})

        mixed_experts = hy4_quantize.default_mixed_expert_bits(cfg)
        plan_35 = hy4_quantize.build_hy4_bit_plan(
            specs.keys(), 3.5, min_attn_shared_5bit=True, expert_bits=mixed_experts
        )
        summary_35 = hy4_quantize.summarize_bit_plan(plan_35, specs)
        self.assertEqual(summary_35["by_bits"], {"3": 31488, "4": 31605, "5": 375, "6": 1})
        self.assertEqual(plan_35["model.layers.0.self_attn.compressed_indexer.token_key_projection"], 4)
        self.assertEqual(plan_35["model.layers.1.mlp.shared_experts.gate_proj"], 5)
        self.assertEqual(plan_35["model.layers.1.self_attn.linear_gate"], 5)

    def test_projection_bpw_precedence_and_validation(self):
        cfg = _tiny_hy4_config()
        specs = hy4_quantize.hy4_all_linear_specs(cfg)

        plan_kvo = hy4_quantize.build_hy4_bit_plan(specs.keys(), 4, projection_bpw={"attn_kvo": 6})
        self.assertEqual(plan_kvo["model.layers.0.self_attn.kv_a_proj_with_mqa"], 6)
        self.assertEqual(plan_kvo["model.layers.0.self_attn.kv_b_proj"], 6)
        self.assertEqual(plan_kvo["model.layers.0.self_attn.o_proj"], 6)
        self.assertEqual(plan_kvo["model.layers.0.self_attn.q_a_proj"], 5)
        self.assertEqual(plan_kvo["model.layers.0.self_attn.linear_gate"], 5)
        self.assertEqual(plan_kvo["model.layers.1.mlp.shared_experts.down_proj"], 5)
        self.assertEqual(plan_kvo["model.layers.0.self_attn.compressed_indexer.token_key_projection"], 4)

        plan_shared_4 = hy4_quantize.build_hy4_bit_plan(specs.keys(), 4, projection_bpw={"shared_expert": 4})
        self.assertEqual(plan_shared_4["model.layers.1.mlp.shared_experts.gate_proj"], 4)
        self.assertEqual(plan_shared_4["model.layers.1.self_attn.q_a_proj"], 5)

        plan_gate_3 = hy4_quantize.build_hy4_bit_plan(specs.keys(), 4, projection_bpw={"gate": 3})
        self.assertEqual(plan_gate_3["model.layers.0.mlp.gate_proj"], 3)
        self.assertEqual(plan_gate_3["model.layers.1.mlp.experts.0.gate_proj"], 3)
        self.assertEqual(plan_gate_3["model.layers.1.mlp.shared_experts.gate_proj"], 5)

        with self.assertRaises(ValueError):
            hy4_quantize.parse_projection_bpw(["unknown=5"])
        with self.assertRaises(ValueError):
            hy4_quantize.parse_projection_bpw(["attn=4.5"])
        with self.assertRaises(ValueError):
            hy4_quantize.parse_projection_bpw(["attn=5", "attn=6"])


class Hy4Projection5BitTests(unittest.TestCase):
    def test_projection_supports_5bit_and_matches_reference(self):
        packed = _pack_mock_exl3("w", 256, 256, 5, seed=99)
        proj = hy4_linear.Projection(
            packed["w.trellis"],
            packed["w.suh"],
            packed["w.svh"],
            packed["w.mul1"].item(),
            256,
        )
        self.assertEqual(proj.bits, 5)
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        y_cpu = proj.cpu(x)
        decoded = hy4_linear.unpack(packed["w.trellis"])
        ref = hy4_quantize._load_module("_hy4_test_int8_ref", EXL3_ROOT / "exllamav3/util/exl3_int8_ref.py")
        expected = ref.decode_q(packed["w.trellis"].numpy(), mult=ref.MUL24)
        self.assertTrue(torch.equal(decoded, torch.from_numpy(expected)))
        self.assertTrue(torch.equal(y_cpu, proj.apply_codes(x, decoded)))
        self.assertTrue(torch.isfinite(y_cpu).all())


class Hy4PartialReuseE2ETests(unittest.TestCase):
    def _verify_sha256sums(self, out_dir: Path):
        sums_path = out_dir / "SHA256SUMS.txt"
        self.assertTrue(sums_path.is_file())
        lines = [line.strip() for line in sums_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        listed = {}
        for line in lines:
            digest, fname = line.split("  ", 1)
            listed[fname] = digest
            self.assertEqual(hy4_quantize.file_sha256(out_dir / fname), digest)
        actual_files = {p.name for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt"}
        self.assertEqual(set(listed.keys()), actual_files)

    def test_partial_reuse_4bpw_to_5bit_e2e_and_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_hy4_config()
            bf16_dir = root / "bf16"
            reuse_dir = root / "reuse_4bpw"
            work_dir = root / "work"
            out_dir = root / "out_4bpw_5bit"
            cal_file = root / "cal.safetensors"

            bf16_tensors = _create_tiny_bf16_checkpoint(bf16_dir, cfg)
            _create_tiny_reuse_checkpoint(bf16_dir, bf16_tensors, reuse_dir, cfg, bpw=4.0, with_int8_embed=True)
            _make_cal_file(cal_file, rows=2, cols=8, vocab=256)

            calls = []
            args = hy4_quantize.build_parser().parse_args(
                [
                    "--model", str(bf16_dir),
                    "--reuse-exl3", str(reuse_dir),
                    "--work", str(work_dir),
                    "--output", str(out_dir),
                    "--bpw", "4",
                    "--calibration", str(cal_file),
                    "--cal-rows", "2",
                    "--cal-cols", "8",
                    "--device", "cpu",
                    "--threads", "1",
                ]
            )
            summary = hy4_quantize.run_quantize(args, quantize_fn=_make_mock_quantize_fn(calls))

            self.assertEqual(summary["protected_total"], 15)
            self.assertEqual(summary["reuse"]["reused_experts"], 12)
            self.assertEqual(summary["reuse"]["requantized_experts"], 0)
            self.assertEqual(summary["reuse"]["requantized_linears"], 15)
            self.assertEqual(len(calls), 15)
            self.assertTrue(all(bits == 5 for _, bits, _, _ in calls))
            called_names = {name for name, _, _, _ in calls}
            self.assertTrue(all(hy4_quantize.is_protected_hy4_key(name) for name in called_names))
            self.assertFalse(any(".mlp.experts." in name for name in called_names))
            self.assertFalse(any(".compressed_indexer." in name for name in called_names))
            self.assertFalse(any(".engram_layer." in name for name in called_names))
            self.assertNotIn("lm_head", called_names)

            validate_exl3.validate(out_dir, require_exl3=True)
            self._verify_sha256sums(out_dir)

            out_idx = hy4_quantize.read_json(out_dir / "model.safetensors.index.json")["weight_map"]
            reuse_idx = hy4_quantize.read_json(reuse_dir / "model.safetensors.index.json")["weight_map"]
            exp_shard = out_idx["model.layers.1.mlp.experts.0.gate_proj.trellis"]
            self.assertEqual(exp_shard, reuse_idx["model.layers.1.mlp.experts.0.gate_proj.trellis"])
            self.assertEqual(
                (out_dir / exp_shard).stat().st_ino,
                (reuse_dir / exp_shard).stat().st_ino,
            )
            engram_shard = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight.fp8.safetensors"
            self.assertEqual(
                (out_dir / engram_shard).stat().st_ino,
                (reuse_dir / engram_shard).stat().st_ino,
            )

            out_qc = hy4_quantize.read_json(out_dir / "quantization_config.json")
            out_cfg = hy4_quantize.read_json(out_dir / "config.json")
            out_rep = hy4_quantize.read_json(out_dir / "conversion_report.json")
            self.assertTrue(out_qc["min_attn_shared_5bit"])
            self.assertNotIn("tensor_storage", out_cfg["quantization_config"])
            self.assertEqual(
                out_qc["linear_storage"]["model.layers.0.self_attn.kv_a_proj_with_mqa.weight"],
                {"original_shape": [256, 192], "padded_shape": [256, 256], "bits": 5},
            )
            self.assertEqual(out_qc["linear_storage"]["model.layers.0.self_attn.q_a_proj.weight"]["bits"], 5)
            self.assertEqual(out_qc["linear_storage"]["model.layers.1.mlp.shared_experts.gate_proj.weight"]["bits"], 5)
            self.assertEqual(
                out_qc["linear_storage"]["model.layers.0.self_attn.compressed_indexer.token_key_projection.weight"]["bits"],
                4,
            )
            self.assertEqual(out_qc["linear_storage"]["lm_head.weight"]["bits"], 6)
            self.assertEqual(out_qc["tensor_storage"]["model.layers.0.self_attn.q_a_proj"]["bits_per_weight"], 5)
            self.assertEqual(out_rep["reuse_summary"]["reused_experts"], 12)
            self.assertEqual(out_rep["reuse_summary"]["requantized_linears"], 15)
            self.assertGreater(out_rep["decoder_code_bpw"], 4.0)
            self.assertEqual(len(out_rep["shard_sha256"]), out_rep["shards"])
            for shard, digest in out_rep["shard_sha256"].items():
                self.assertEqual(hy4_quantize.file_sha256(out_dir / shard), digest)

            with safe_open(out_dir / out_idx["model.layers.0.self_attn.q_a_proj.trellis"], framework="pt") as f:
                self.assertEqual(f.get_slice("model.layers.0.self_attn.q_a_proj.trellis").get_shape()[2], 80)

    def test_hidden_states_match_packed_decoder_with_mixed_expert_projections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, reuse, work, out = (root / name for name in ("model", "reuse", "work", "out"))
            cfg = _tiny_hy4_config()
            tc = cfg["text_config"]
            tc.update(kv_lora_rank=512, qk_nope_head_dim=192, qk_head_dim=256, v_head_dim=256,
                      n_routed_experts=20, num_experts_per_tok=16, routed_scaling_factor=3.998,
                      compressed_indexer_num_attention_heads=16, engram_n_embed_per_ngram=768,
                      engram_n_head_per_ngram=8, engram_layer_head_vocab_sizes={"2": [[7] * 8, [11] * 8]})
            tensors = _create_tiny_bf16_checkpoint(model, cfg)
            _create_tiny_reuse_checkpoint(model, tensors, reuse, cfg)
            qpath = reuse / "quantization_config.json"
            qc = hy4_quantize.read_json(qpath)
            qc["linear_storage"]["lm_head.weight"]["original_shape"][1] -= 1
            hy4_quantize.atomic_json(qpath, qc)
            _make_cal_file(root / "ids", rows=1)
            args = hy4_quantize.build_parser().parse_args([
                "--model", str(model), "--reuse-exl3", str(reuse), "--work", str(work), "--output", str(out),
                "--bpw", "4", "--projection-bpw", "up=3", "--calibration", str(root / "ids"),
                "--cal-rows", "1", "--cal-cols", "8", "--device", "cpu", "--threads", "1",
            ])
            recorded = {}
            pack = _make_mock_quantize_fn([])
            def capture(**kwargs):
                if kwargs["name"] == "model.layers.0.mlp.up_proj":
                    recorded["h"] = kwargs["hessian"].clone()
                return pack(**kwargs)
            hy4_quantize.run_quantize(args, quantize_fn=capture)
            w = hy4_checkpoint.Weights.__new__(hy4_checkpoint.Weights)
            w.config = tc
            w.model = w.engram = out
            w.work = w.owners = None
            w.device, w.devices, w.local = "cpu", ["cpu"], {}
            w.index = hy4_quantize.read_json(out / "model.safetensors.index.json")["weight_map"]
            w.shapes = hy4_quantize.hy4_linear_specs(cfg)
            ids = load_file(root / "ids")["input_ids"][0]
            codes = w.raw("model.embed_tokens.int8_w32")[ids].float()
            scales = w.raw("model.embed_tokens.int8_w32_scales")[ids].float().repeat_interleave(32, dim=-1)
            hidden = (codes * scales).bfloat16()[:, None].expand(-1, 4, -1)
            from types import SimpleNamespace
            teacher = SimpleNamespace(config=tc, device="cpu", require_layer=lambda _: None,
                                      raw=tensors.__getitem__,
                                      linear=lambda name, x: torch.nn.functional.linear(
                                          x.to(tensors[name + ".weight"].dtype), tensors[name + ".weight"]))
            dense = decoder.DecoderLayer(teacher, 0, len(ids))
            kv = []
            def append(latent, rotary):
                kv.append((latent, rotary))
                dense.cache.end += 1
            dense.cache.append = append
            dense.cache.get = lambda positions: tuple(torch.stack(col)[positions] for col in zip(*kv))
            prefix = "hc_attn_layer.hc_pre.hc_"
            merged, post = decoder.collapse(hidden, *(dense.raw(prefix + k) for k in ("fn", "scale", "base")))
            attn = dense.attention(decoder.rms(merged, dense.raw("input_layernorm.weight")))
            residual = (post[..., None] * attn[:, None].float() + hidden.float()).bfloat16()
            prefix = "hc_mlp_layer.hc_pre.hc_"
            merged, _ = decoder.collapse(residual, *(dense.raw(prefix + k) for k in ("fn", "scale", "base")))
            z = decoder.rms(merged, dense.raw("post_attention_layernorm.weight")).float()
            torch.testing.assert_close(recorded["h"], z.T @ z, rtol=0, atol=0)
            for layer in range(2):
                hidden = decoder.DecoderLayer(w, layer, len(ids))(hidden, [], ids.tolist())
                saved = load_file(work / f"layer-{layer:02d}/hidden.safetensors")["hidden"][0]
                torch.testing.assert_close(saved, hidden, rtol=0, atol=0)

    def test_partial_reuse_35bpw_preserves_mixed_experts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_hy4_config()
            bf16_dir = root / "bf16"
            reuse_dir = root / "reuse_35bpw"
            work_dir = root / "work"
            out_dir = root / "out_35bpw_5bit"
            cal_file = root / "cal.safetensors"

            bf16_tensors = _create_tiny_bf16_checkpoint(bf16_dir, cfg)
            _create_tiny_reuse_checkpoint(bf16_dir, bf16_tensors, reuse_dir, cfg, bpw=3.5, with_int8_embed=False)
            _make_cal_file(cal_file, rows=2, cols=8, vocab=256)

            calls = []
            args = hy4_quantize.build_parser().parse_args(
                [
                    "--model", str(bf16_dir),
                    "--reuse-exl3", str(reuse_dir),
                    "--work", str(work_dir),
                    "--output", str(out_dir),
                    "--bpw", "3.5",
                    "--calibration", str(cal_file),
                    "--cal-rows", "2",
                    "--cal-cols", "8",
                    "--device", "cpu",
                    "--threads", "1",
                ]
            )
            summary = hy4_quantize.run_quantize(args, quantize_fn=_make_mock_quantize_fn(calls))
            self.assertEqual(summary["reuse"]["reused_experts"], 12)
            self.assertEqual(summary["reuse"]["requantized_linears"], 15)
            self.assertEqual(len(calls), 15)

            validate_exl3.validate(out_dir, require_exl3=True)
            self._verify_sha256sums(out_dir)

            out_qc = hy4_quantize.read_json(out_dir / "quantization_config.json")
            self.assertEqual(out_qc["bits"], 3.5)
            self.assertEqual(out_qc["tensor_storage"]["model.layers.1.mlp.experts.0.gate_proj"]["bits_per_weight"], 4)
            self.assertEqual(out_qc["tensor_storage"]["model.layers.1.mlp.experts.1.gate_proj"]["bits_per_weight"], 3)
            self.assertEqual(out_qc["tensor_storage"]["model.layers.1.mlp.shared_experts.down_proj"]["bits_per_weight"], 5)

    def test_resume_after_layer0_and_reject_mismatched_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_hy4_config()
            bf16_dir = root / "bf16"
            reuse_dir = root / "reuse_4bpw"
            work_dir = root / "work"
            out_dir = root / "out"
            cal_file = root / "cal.safetensors"

            bf16_tensors = _create_tiny_bf16_checkpoint(bf16_dir, cfg)
            _create_tiny_reuse_checkpoint(bf16_dir, bf16_tensors, reuse_dir, cfg, bpw=4.0)
            _make_cal_file(cal_file, rows=2, cols=8, vocab=256)

            argv = [
                "--model", str(bf16_dir),
                "--reuse-exl3", str(reuse_dir),
                "--work", str(work_dir),
                "--output", str(out_dir),
                "--bpw", "4",
                "--calibration", str(cal_file),
                "--cal-rows", "2",
                "--cal-cols", "8",
                "--device", "cpu",
                "--threads", "1",
            ]
            calls_run1 = []
            with self.assertRaises(RuntimeError):
                hy4_quantize.run_quantize(
                    hy4_quantize.build_parser().parse_args(argv),
                    quantize_fn=_make_mock_quantize_fn(calls_run1, fail_on_prefix="model.layers.1."),
                )
            self.assertEqual(len(calls_run1), 6)
            self.assertTrue((work_dir / "layer-00/done.json").is_file())
            self.assertTrue((work_dir / "layer-00/hidden.safetensors").is_file())

            with self.assertRaises(ValueError):
                hy4_quantize.run_quantize(
                    hy4_quantize.build_parser().parse_args(argv + ["--no-min-attn-shared-5bit"]),
                    quantize_fn=_make_mock_quantize_fn([]),
                )

            calls_run2 = []
            hy4_quantize.run_quantize(
                hy4_quantize.build_parser().parse_args(argv),
                quantize_fn=_make_mock_quantize_fn(calls_run2),
            )
            self.assertEqual(len(calls_run2), 9)
            self.assertTrue(all(name.startswith("model.layers.1.") for name, _, _, _ in calls_run2))
            validate_exl3.validate(out_dir, require_exl3=True)
            self._verify_sha256sums(out_dir)

    def test_reuse_validation_rejects_bad_inputs_and_requants_bias_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_hy4_config()
            bf16_dir = root / "bf16"
            reuse_dir = root / "reuse_4bpw"
            work_dir = root / "work"
            out_dir = root / "out"
            cal_file = root / "cal.safetensors"

            bf16_tensors = _create_tiny_bf16_checkpoint(bf16_dir, cfg)
            _create_tiny_reuse_checkpoint(bf16_dir, bf16_tensors, reuse_dir, cfg, bpw=4.0)
            _make_cal_file(cal_file, rows=2, cols=8, vocab=256)

            with self.assertRaises(ValueError):
                hy4_quantize.validate_dirs(bf16_dir, work_dir, reuse_dir, reuse_exl3=reuse_dir)
            with self.assertRaises(ValueError):
                hy4_quantize.validate_dirs(bf16_dir, work_dir, bf16_dir / "sub")

            with self.assertRaises(ValueError):
                hy4_quantize.run_quantize(
                    hy4_quantize.build_parser().parse_args(
                        [
                            "--model", str(bf16_dir),
                            "--reuse-exl3", str(reuse_dir),
                            "--work", str(work_dir),
                            "--output", str(out_dir),
                            "--bpw", "3.5",
                            "--dry-run-plan",
                        ]
                    )
                )

            bias_key = "model.layers.1.engram_layer.value_proj.bias"
            wm = hy4_quantize.read_json(reuse_dir / "model.safetensors.index.json")["weight_map"]
            b_shard = reuse_dir / wm[bias_key]
            b_tensors = load_file(str(b_shard))
            b_tensors[bias_key] = b_tensors[bias_key] + 1.0
            save_file(b_tensors, str(b_shard))
            reuse_arch = hy4_quantize.inspect_reuse_dir(reuse_dir)
            specs = hy4_quantize.hy4_all_linear_specs(cfg)
            plan = hy4_quantize.build_hy4_bit_plan(specs.keys(), 4.0)
            bf16_idx = hy4_quantize.read_json(bf16_dir / "model.safetensors.index.json")["weight_map"]
            rplan = hy4_quantize.plan_hy4_reuse(specs, plan, reuse_arch, bf16_idx, bf16_dir)
            self.assertIn("model.layers.1.engram_layer.value_proj", rplan.requant)

            s0_dir = root / "reuse_s0"
            _create_tiny_reuse_checkpoint(bf16_dir, bf16_tensors, s0_dir, cfg, bpw=4.0)
            save_file({"bogus.s0": torch.zeros(1, dtype=torch.float16)}, str(s0_dir / "extra.safetensors"))
            with self.assertRaises(ValueError):
                hy4_quantize.inspect_reuse_dir(s0_dir)

            bad_mul1_dir = root / "reuse_bad_mul1"
            _create_tiny_reuse_checkpoint(bf16_dir, bf16_tensors, bad_mul1_dir, cfg, bpw=4.0)
            wm2 = hy4_quantize.read_json(bad_mul1_dir / "model.safetensors.index.json")["weight_map"]
            m_shard = bad_mul1_dir / wm2["lm_head.mul1"]
            m_tensors = load_file(str(m_shard))
            m_tensors["lm_head.mul1"] = torch.tensor(0x123456, dtype=torch.int32)
            save_file(m_tensors, str(m_shard))
            with self.assertRaises(ValueError):
                hy4_quantize.inspect_reuse_dir(bad_mul1_dir)

    def test_reuse_rejects_nonfinite_scales_and_matching_infinite_bias(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, reuse = Path(tmp) / "src", Path(tmp) / "reuse"
            cfg = _tiny_hy4_config()
            source = _create_tiny_bf16_checkpoint(src, cfg)
            _create_tiny_reuse_checkpoint(src, source, reuse, cfg)
            specs = hy4_quantize.hy4_all_linear_specs(cfg)
            index = hy4_quantize.read_json(src / "model.safetensors.index.json")["weight_map"]
            keys = [k for k in specs if ".mlp.experts." in k][:3]
            bias_key = "model.layers.1.engram_layer.value_proj"
            plan = {key: 4 for key in [*keys, bias_key]}

            def reuse_plan():
                archive = hy4_quantize.inspect_reuse_dir(reuse)
                return hy4_quantize.plan_hy4_reuse(specs, plan, archive, index, src)

            self.assertEqual(reuse_plan().reusable, set(plan))
            weights = hy4_quantize.read_json(reuse / "model.safetensors.index.json")["weight_map"]
            for folder, mapping, name, value in (
                (reuse, weights, keys[0] + ".suh", float("nan")),
                (reuse, weights, keys[1] + ".svh", float("-inf")),
                (reuse, weights, bias_key + ".bias", float("inf")),
                (src, index, bias_key + ".bias", float("inf")),
            ):
                path = folder / mapping[name]
                tensors = load_file(str(path))
                tensors[name] = tensors[name].clone()
                tensors[name][-1] = value
                save_file(tensors, str(path))
            result = reuse_plan()
            self.assertEqual(result.reusable, {keys[2]})
            self.assertEqual(result.requant, {keys[0], keys[1], bias_key})

    def test_reuse_header_validation_and_atomic_failure(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, reuse, work, out = (root / n for n in ("model", "reuse", "work", "out"))
            cfg = _tiny_hy4_config()
            tensors = _create_tiny_bf16_checkpoint(model, cfg)
            _create_tiny_reuse_checkpoint(model, tensors, reuse, cfg)
            archive = hy4_quantize.inspect_reuse_dir(reuse)
            tc = cfg["text_config"]
            specs = hy4_quantize.hy4_all_linear_specs(tc)
            index = hy4_quantize.read_json(model / "model.safetensors.index.json")["weight_map"]
            layout = hy4_quantize.source_layout(model, index, specs, tc)
            for key in ("model.embed_tokens.int8_w32_scales",
                        "model.layers.1.engram_layer.multi_head_embedding.embedding.weight.scale"):
                with patch.dict(archive.tensor_meta(key), shape=[1]):
                    with self.assertRaisesRegex(ValueError, key):
                        hy4_quantize.check_reuse_inputs(tc, archive, layout, specs)
            shard = reuse / archive.weight_map["lm_head.trellis"]
            digest = hy4_quantize.file_sha256(shard)
            with self.assertRaises(FileExistsError):
                hy4_quantize._link_or_copy(model / "config.json", shard, copy_only=False)
            _make_cal_file(root / "ids")
            args = hy4_quantize.build_parser().parse_args([
                "--model", str(model), "--reuse-exl3", str(reuse), "--work", str(work), "--output", str(out),
                "--bpw", "4", "--no-min-attn-shared-5bit", "--calibration", str(root / "ids"),
                "--cal-rows", "1", "--cal-cols", "8", "--device", "cpu",
            ])
            validator = hy4_quantize._load_module("_hy4_validate_exl3", QUANT_DIR / "validate_exl3.py")
            with patch.object(validator, "validate", side_effect=ValueError("検証失敗")):
                with self.assertRaisesRegex(ValueError, "検証失敗"):
                    hy4_quantize.run_quantize(args)
            self.assertFalse(out.exists())
            self.assertFalse(list(root.glob(".hy4-staging-*")))
            self.assertEqual(hy4_quantize.file_sha256(shard), digest)
            hy4_quantize.run_quantize(args)
            self._verify_sha256sums(out)

    def test_full_quantization_without_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_hy4_config()
            bf16_dir = root / "bf16"
            work_dir = root / "work"
            out_dir = root / "out_full"
            cal_file = root / "cal.safetensors"

            _create_tiny_bf16_checkpoint(bf16_dir, cfg)
            _make_cal_file(cal_file, rows=2, cols=8, vocab=256)

            calls = []
            args = hy4_quantize.build_parser().parse_args(
                [
                    "--model", str(bf16_dir),
                    "--work", str(work_dir),
                    "--output", str(out_dir),
                    "--bpw", "4",
                    "--calibration", str(cal_file),
                    "--cal-rows", "2",
                    "--cal-cols", "8",
                    "--device", "cpu",
                    "--threads", "1",
                ]
            )
            summary = hy4_quantize.run_quantize(args, quantize_fn=_make_mock_quantize_fn(calls))
            self.assertEqual(summary["total_linears"], len(calls))
            self.assertFalse(summary["reuse"]["enabled"])
            validate_exl3.validate(out_dir, require_exl3=True)
            self._verify_sha256sums(out_dir)

            out_qc = hy4_quantize.read_json(out_dir / "quantization_config.json")
            self.assertEqual(out_qc["linear_storage"]["model.layers.0.self_attn.q_a_proj.weight"]["bits"], 5)
            self.assertEqual(out_qc["linear_storage"]["model.layers.1.mlp.shared_experts.up_proj.weight"]["bits"], 5)
            self.assertEqual(out_qc["linear_storage"]["model.layers.0.mlp.gate_proj.weight"]["bits"], 4)
            self.assertEqual(out_qc["linear_storage"]["lm_head.weight"]["bits"], 6)
            self.assertEqual(out_qc["tensor_storage"]["model.layers.1.mlp.experts.0.down_proj"]["bits_per_weight"], 4)

    def test_shared_shard_merge_during_partial_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _tiny_hy4_config()
            bf16_dir = root / "bf16"
            reuse_dir = root / "reuse_shared_shard"
            work_dir = root / "work"
            out_dir = root / "out_shared_shard"
            cal_file = root / "cal.safetensors"

            bf16_tensors = _create_tiny_bf16_checkpoint(bf16_dir, cfg)
            _create_tiny_reuse_checkpoint(bf16_dir, bf16_tensors, reuse_dir, cfg, bpw=4.0)
            _make_cal_file(cal_file, rows=2, cols=8, vocab=256)

            idx_path = reuse_dir / "model.safetensors.index.json"
            idx = hy4_quantize.read_json(idx_path)
            wm = idx["weight_map"]
            qa_shard = wm["model.layers.0.self_attn.q_a_proj.trellis"]
            tk_shard = wm["model.layers.0.self_attn.compressed_indexer.token_key_projection.trellis"]
            self.assertNotEqual(qa_shard, tk_shard)
            combined = load_file(str(reuse_dir / qa_shard))
            tk_tensors = load_file(str(reuse_dir / tk_shard))
            moved = "model.layers.0.self_attn.q_a_proj.suh"
            split = "split.safetensors"
            save_file({moved: combined.pop(moved)}, reuse_dir / split)
            wm[moved] = split
            combined.update(tk_tensors)
            save_file(combined, str(reuse_dir / qa_shard))
            (reuse_dir / tk_shard).unlink()
            for tname in tk_tensors:
                wm[tname] = qa_shard
            hy4_quantize.atomic_json(idx_path, idx, indent=2)

            calls = []
            args = hy4_quantize.build_parser().parse_args(
                [
                    "--model", str(bf16_dir),
                    "--reuse-exl3", str(reuse_dir),
                    "--work", str(work_dir),
                    "--output", str(out_dir),
                    "--bpw", "4",
                    "--calibration", str(cal_file),
                    "--cal-rows", "2",
                    "--cal-cols", "8",
                    "--device", "cpu",
                    "--threads", "1",
                ]
            )
            hy4_quantize.run_quantize(args, quantize_fn=_make_mock_quantize_fn(calls))
            validate_exl3.validate(out_dir, require_exl3=True)
            self._verify_sha256sums(out_dir)
            merged_out = load_file(str(out_dir / qa_shard))
            self.assertEqual(merged_out["model.layers.0.self_attn.q_a_proj.trellis"].shape[2], 80)
            self.assertEqual(
                merged_out["model.layers.0.self_attn.compressed_indexer.token_key_projection.trellis"].shape[2], 64
            )
            self.assertTrue(
                torch.equal(
                    merged_out["model.layers.0.self_attn.compressed_indexer.token_key_projection.trellis"],
                    tk_tensors["model.layers.0.self_attn.compressed_indexer.token_key_projection.trellis"],
                )
            )


class Hy4CheckpointCompatTests(unittest.TestCase):
    def test_checkpoint_weights_accepts_3_to_6_bits_and_rejects_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _real_42layer_config()["text_config"]
            hy4_quantize.atomic_json(root / "model.safetensors.index.json", {"weight_map": {}}, indent=2)
            hy4_quantize.atomic_json(root / "conversion_report.json", {"decoder_code_bpw": 4.0358}, indent=2)
            for bits in (3, 3.5, 4, 5, 6):
                cur = dict(
                    cfg,
                    quantization_config={
                        "mul1_multiplier": hy4_quantize.MUL24_MULTIPLIER,
                        "bits": bits,
                        "head_bits": 6,
                        "linear_storage": {},
                    },
                )
                hy4_quantize.atomic_json(root / "config.json", cur, indent=2)
                w = hy4_checkpoint.Weights(root, root)
                self.assertEqual(w.config["quantization_config"]["bits"], bits)
            bad = dict(
                cfg,
                quantization_config={
                    "mul1_multiplier": hy4_quantize.MUL24_MULTIPLIER,
                    "bits": 2.5,
                    "head_bits": 6,
                    "linear_storage": {},
                },
            )
            hy4_quantize.atomic_json(root / "config.json", bad, indent=2)
            with self.assertRaises(ValueError):
                hy4_checkpoint.Weights(root, root)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
