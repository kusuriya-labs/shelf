#!/usr/bin/env python3
"""Synthetic Mistral 5 mini checkpoint generator (M-M*EMEM-) and independent PyTorch reference."""

from __future__ import annotations

import argparse
import base64
import json
import math
import struct
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

_E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def quantize_mxfp4_tensor(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D [N, K] tensor into OCP MXFP4 U8 codes [N, K//2] and UE8M0 scales [N, K//32]."""
    w = weight.detach().to(torch.float32).contiguous()
    n, k = w.shape
    assert k % 32 == 0, f"K={k} must be a multiple of 32"
    blocks = w.view(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    scales_u8 = torch.zeros((n, k // 32), dtype=torch.uint8)
    codes_u8 = torch.zeros((n, k // 2), dtype=torch.uint8)

    lut = torch.tensor(_E2M1_TABLE[:8], dtype=torch.float32)
    for r in range(n):
        for g in range(k // 32):
            am = float(amax[r, g].item())
            if am == 0.0:
                exp_byte = 0
                scale = 2.0 ** -127
            else:
                raw = am / 6.0
                bits = struct.unpack("<I", struct.pack("<f", raw))[0]
                exp_unb = ((bits >> 23) & 0xFF) - 127
                if (bits & 0x7FFFFF) != 0:
                    exp_unb += 1
                exp_byte = max(0, min(254, exp_unb + 127))
                scale = math.ldexp(1.0, exp_byte - 127)
            scales_u8[r, g] = exp_byte
            vals = blocks[r, g] / scale
            nibbles = []
            for v in vals.tolist():
                sign = 8 if v < 0.0 else 0
                av = abs(v)
                best_i = int(torch.argmin((lut - av).abs()).item())
                nibbles.append(sign | best_i)
            for p in range(16):
                codes_u8[r, g * 16 + p] = (nibbles[2 * p] & 0xF) | ((nibbles[2 * p + 1] & 0xF) << 4)
    return codes_u8, scales_u8


def dequantize_mxfp4_tensor(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    n, half_k = codes.shape
    k = half_k * 2
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32)
    low = lut[(codes & 0xF).to(torch.long)]
    high = lut[((codes >> 4) & 0xF).to(torch.long)]
    vals = torch.stack((low, high), dim=-1).reshape(n, k // 32, 32)
    sc_exp = scales.to(torch.int32) - 127
    sc = torch.pow(2.0, sc_exp.to(torch.float32)).unsqueeze(-1)
    return (vals * sc).reshape(n, k)


def compute_qscale_weight(weight: torch.Tensor, block_size_in: int = 32) -> torch.Tensor:
    w = weight.detach().to(torch.float32).contiguous()
    n, k = w.shape
    assert k % block_size_in == 0
    amax = w.view(n, k // block_size_in, block_size_in).abs().amax(dim=-1)
    raw = amax / 448.0
    out = torch.zeros_like(raw, dtype=torch.float32)
    flat_r = raw.reshape(-1).tolist()
    flat_o = []
    for v in flat_r:
        if v <= 0.0:
            flat_o.append(2.0 ** -126)
        else:
            bits = struct.unpack("<I", struct.pack("<f", v))[0]
            rounded = (bits + 0x7FFFFF) & 0x7F800000
            flat_o.append(struct.unpack("<f", struct.pack("<I", rounded))[0])
    out = torch.tensor(flat_o, dtype=torch.float32).reshape(n, k // block_size_in)
    return out


def build_synthetic_tekken_json(vocab_size: int = 384, num_special: int = 64) -> dict[str, Any]:
    special_names = {
        0: ("<unk>", True),
        1: ("<s>", True),
        2: ("</s>", True),
        3: ("[INST]", True),
        4: ("[/INST]", True),
        5: ("[AVAILABLE_TOOLS]", True),
        6: ("[/AVAILABLE_TOOLS]", True),
        7: ("[TOOL_RESULTS]", True),
        8: ("[/TOOL_RESULTS]", True),
        9: ("[TOOL_CALLS]", True),
        10: ("[IMG]", True),
        11: ("<pad>", True),
        12: ("[IMG_BREAK]", True),
        13: ("[IMG_END]", True),
        14: ("[PREFIX]", True),
        15: ("[MIDDLE]", True),
        16: ("[SUFFIX]", True),
        17: ("[SYSTEM_PROMPT]", True),
        18: ("[/SYSTEM_PROMPT]", True),
        19: ("[TOOL_CONTENT]", True),
        32: ("[ARGS]", True),
        33: ("[CALL_ID]", True),
        34: ("[THINK]", False),
        35: ("[/THINK]", False),
        36: ("[MODEL_SETTINGS]", True),
        37: ("[/MODEL_SETTINGS]", True),
    }
    special_tokens = []
    for r in range(num_special):
        name, is_ctrl = special_names.get(r, (f"<SPECIAL_{r}>", True))
        special_tokens.append({"rank": r, "token_str": name, "is_control": is_ctrl})

    num_vocab = vocab_size - num_special
    vocab = []
    # Include all printable ASCII + single-byte base vocab up to num_vocab
    merges = [b"th", b"he", b"in", b"er", b"an", b"re", b"on", b"at", b"en", b"nd",
              b"reasoning", b"effort", b"high", b"low", b"max", b"hello", b"world"]
    idx = 0
    for b in range(min(256, num_vocab)):
        raw = bytes([b])
        vocab.append({
            "rank": idx,
            "token_bytes": base64.b64encode(raw).decode("ascii"),
            "token_str": raw.decode("latin1"),
        })
        idx += 1
    for m in merges:
        if idx >= num_vocab:
            break
        vocab.append({
            "rank": idx,
            "token_bytes": base64.b64encode(m).decode("ascii"),
            "token_str": m.decode("utf-8", errors="replace"),
        })
        idx += 1
    while idx < num_vocab:
        raw = f"tok{idx}".encode("ascii")
        vocab.append({
            "rank": idx,
            "token_bytes": base64.b64encode(raw).decode("ascii"),
            "token_str": raw.decode("ascii"),
        })
        idx += 1

    return {
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            "num_vocab_tokens": vocab_size,
            "default_vocab_size": vocab_size,
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": special_tokens,
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": True,
                "default": "high",
                "values": ["low", "high", "max"],
            }
        },
    }


def build_mini_params(
    *,
    dim: int = 64,
    head_dim: int = 64,
    hidden_dim: int = 128,
    n_heads: int = 8,
    n_kv_heads: int = 1,
    vocab_size: int = 384,
    pattern: str = "M-M*EMEM-",
    dsa_topk: int = 4,
    dsa_heads: int = 4,
    dsa_head_dim: int = 32,
    num_experts: int = 16,
    num_experts_per_tok: int = 4,
    expert_hidden_dim: int = 128,
    expert_latent_dim: int = 64,
    gdp_heads: int = 8,
    gdp_qk_dim: int = 32,
    gdp_v_dim: int = 16,
    num_householder: int = 3,
    conv_kernel_size: int = 4,
    fp8_kv_cache: bool = False,
    include_mtp: bool = False,
) -> dict[str, Any]:
    sharing = ["full" if ch == "*" else "off" for ch in pattern]
    params: dict[str, Any] = {
        "dim": dim,
        "n_layers": len(pattern),
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "nope": "nope",
        "dsa": {
            "topk": dsa_topk,
            "n_heads": dsa_heads,
            "head_dim": dsa_head_dim,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": ",".join(sharing),
            "fp8_indexer": False,
            "fp8_kv_cache": fp8_kv_cache,
        },
        "moe": {
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": expert_hidden_dim,
            "num_shared_experts": 1,
            "expert_latent_dim": expert_latent_dim,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": gdp_heads,
            "n_v_heads": gdp_heads,
            "qk_head_dim": gdp_qk_dim,
            "v_head_dim": gdp_v_dim,
            "conv_kernel_size": conv_kernel_size,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": num_householder,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": False,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        },
        "converted": {
            "PackMxfp4RoutedExperts": True,
        },
    }
    if include_mtp:
        params["mtp"] = {
            "n_layers": 1,
            "depth": 3,
            "ragged_attention": None,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "dspark": None,
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": True,
            "dsa": {
                "topk": dsa_topk,
                "n_heads": dsa_heads,
                "head_dim": dsa_head_dim,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": None,
                "fp8_indexer": False,
                "fp8_kv_cache": False,
            },
        }
    return params


def parse_blocks(params: dict[str, Any]) -> list[dict[str, Any]]:
    pattern = params["hybrid_layer_pattern"]
    shortcut = bool(params["moe"]["shortcut_moe_pos1"])
    sharing = params["dsa"]["sharing"].split(",")
    blocks: list[dict[str, Any]] = []
    for i, ch in enumerate(pattern):
        if ch == "M":
            blocks.append({"layer_index": i, "mixer": "gdp", "ffn": None, "has_dsa": False})
        elif ch == "*":
            blocks.append({"layer_index": i, "mixer": "mqa", "ffn": None, "has_dsa": sharing[i] == "full"})
        elif ch == "-":
            blocks.append({"layer_index": i, "mixer": None, "ffn": "dense", "has_dsa": False})
        elif ch == "E":
            assert shortcut and blocks and blocks[-1]["mixer"] is not None
            blocks[-1]["ffn"] = "shortcut_moe"
            blocks[-1]["moe_sublayer_index"] = i
        else:
            raise ValueError(f"Unknown pattern char: {ch}")
    return blocks


def generate_mini_checkpoint(out_dir: str | Path, *, seed: int = 42, include_vision: bool = False, **param_overrides: Any) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    params = build_mini_params(**param_overrides)
    if include_vision:
        params["vision_encoder"] = {
            "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
            "hidden_size": 32, "intermediate_size": 96, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_channels": 3, "image_size": 112, "max_image_size": 112,
            "patch_size": 14, "spatial_merge_size": 2, "rope_theta": 10000.0,
            "mm_projector_id": "patch_merge", "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False, "projector_gelu_tanh_approximate": True,
        }
    (out_path / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    tekken = build_synthetic_tekken_json(vocab_size=params["vocab_size"], num_special=64)
    if include_vision:
        tekken["image"] = {"image_patch_size": 14, "max_image_size": 112, "spatial_merge_size": 2}
    (out_path / "tekken.json").write_text(json.dumps(tekken), encoding="utf-8")

    gen = torch.Generator().manual_seed(seed)

    def rand_bf16(shape: tuple[int, ...], scale: float = 0.08) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    def rand_norm_bf16(dim: int) -> torch.Tensor:
        return (1.0 + torch.randn((dim,), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    def rand_f32(shape: tuple[int, ...], scale: float = 0.2, bias: float = 0.0) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * scale + bias

    D = params["dim"]
    S = params["residual"]["wide_residual"]["num_residuals"]
    V = params["vocab_size"]
    tensors: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": rand_bf16((V, D), 0.15),
        "norm.weight": rand_norm_bf16(D),
        "output.weight": rand_bf16((V, D), 0.08),
        "wide_residual_readout.read_logit": rand_f32((S,), 0.2, 0.0),
    }

    def add_wide_conn(prefix: str) -> None:
        tensors[f"{prefix}.reader.read_logit"] = rand_f32((S,), 0.2, 0.0)
        tensors[f"{prefix}.writer.write_logit"] = rand_f32((S,), 0.2, -1.0)
        tensors[f"{prefix}.writer.discount.retention_logit"] = rand_f32((S,), 0.2, 2.0)

    def add_bf16_with_qscale(name: str, shape: tuple[int, ...], scale: float = 0.08) -> None:
        w = rand_bf16(shape, scale)
        tensors[name] = w
        tensors[name.replace(".weight", ".qscale_weight")] = compute_qscale_weight(w, 32)

    blocks = parse_blocks(params)
    gdp = params["gdp"]
    dsa = params["dsa"]
    moe = params["moe"]
    for b in blocks:
        li = b["layer_index"]
        p = f"layers.{li}"
        if b["mixer"] == "gdp":
            nh = gdp["num_householder"]
            qh = gdp["n_qk_heads"]
            vh = gdp["n_v_heads"]
            qd = gdp["qk_head_dim"]
            vd = gdp["v_head_dim"]
            ck = gdp["conv_kernel_size"]
            tensors[f"{p}.attention_norm.weight"] = rand_norm_bf16(D)
            add_wide_conn(f"{p}.attention_connection")
            tensors[f"{p}.attention.wq.weight"] = rand_bf16((qh * qd, D))
            tensors[f"{p}.attention.wk.weight"] = rand_bf16((qh * nh * qd, D))
            tensors[f"{p}.attention.wv.weight"] = rand_bf16((vh * nh * vd, D))
            tensors[f"{p}.attention.wo.weight"] = rand_bf16((D, vh * vd))
            tensors[f"{p}.attention.wo_gate.weight"] = rand_bf16((vh * vd, D))
            tensors[f"{p}.attention.w_beta.weight"] = rand_bf16((vh * nh, D))
            tensors[f"{p}.attention.w_decay.weight"] = rand_bf16((vh, D))
            tensors[f"{p}.attention.q_conv1d.weight"] = rand_bf16((qh * qd, ck), 0.2)
            tensors[f"{p}.attention.k_conv1d.weight"] = rand_bf16((qh * nh * qd, ck), 0.2)
            tensors[f"{p}.attention.v_conv1d.weight"] = rand_bf16((vh * nh * vd, ck), 0.2)
            tensors[f"{p}.attention.decay.A_log"] = rand_f32((vh,), 0.2, -0.5)
            tensors[f"{p}.attention.decay.dt_bias"] = rand_f32((vh,), 0.2, -0.2)
            tensors[f"{p}.attention.o_norm.weight"] = rand_norm_bf16(vh * vd)
        elif b["mixer"] == "mqa":
            tensors[f"{p}.attention_norm.weight"] = rand_norm_bf16(D)
            add_wide_conn(f"{p}.attention_connection")
            q_dim = params["n_heads"] * params["head_dim"]
            kv_dim = params["n_kv_heads"] * params["head_dim"]
            add_bf16_with_qscale(f"{p}.attention.wq.weight", (q_dim, D))
            add_bf16_with_qscale(f"{p}.attention.wk.weight", (kv_dim, D))
            add_bf16_with_qscale(f"{p}.attention.wv.weight", (kv_dim, D))
            add_bf16_with_qscale(f"{p}.attention.wo.weight", (D, q_dim))
            if b["has_dsa"]:
                ip = f"{p}.attention.indexer"
                tensors[f"{ip}.q_input_norm.weight"] = rand_norm_bf16(D)
                tensors[f"{ip}.q_input_norm.bias"] = rand_bf16((D,), 0.02)
                add_bf16_with_qscale(f"{ip}.wq_b.weight", (dsa["n_heads"] * dsa["head_dim"], D))
                tensors[f"{ip}.wk.weight"] = rand_bf16((dsa["head_dim"], D))
                tensors[f"{ip}.k_norm.weight"] = rand_norm_bf16(dsa["head_dim"])
                tensors[f"{ip}.k_norm.bias"] = rand_bf16((dsa["head_dim"],), 0.02)
                tensors[f"{ip}.weights_proj.weight"] = rand_bf16((dsa["n_heads"], D))

        if b["ffn"] == "dense":
            tensors[f"{p}.ffn_norm.weight"] = rand_norm_bf16(D)
            add_wide_conn(f"{p}.ffn_connection")
            add_bf16_with_qscale(f"{p}.ffn.ffn.w1.weight", (params["hidden_dim"], D))
            add_bf16_with_qscale(f"{p}.ffn.ffn.w2.weight", (D, params["hidden_dim"]))
        elif b["ffn"] == "shortcut_moe":
            tensors[f"{p}.ffn_norm.weight"] = rand_norm_bf16(D)
            add_wide_conn(f"{p}.ffn_connection")
            tensors[f"{p}.shortcut_moe_reader.read_logit"] = rand_f32((S,), 0.2, 0.0)
            tensors[f"{p}.shortcut_moe_pre_norm.weight"] = rand_norm_bf16(D)
            E = moe["num_experts"]
            LD = moe["expert_latent_dim"]
            FE = moe["expert_hidden_dim"]
            tensors[f"{p}.gate.weight"] = rand_bf16((E, D), 0.25)
            tensors[f"{p}.router_biases"] = rand_f32((E,), 0.35, 0.0)
            tensors[f"{p}.routed_expert_down_proj.weight"] = rand_bf16((LD, D))
            tensors[f"{p}.routed_expert_norm.weight"] = rand_norm_bf16(LD)
            tensors[f"{p}.routed_expert_up_proj.weight"] = rand_bf16((D, LD))
            add_bf16_with_qscale(f"{p}.shared_experts.w1.weight", (FE, D))
            add_bf16_with_qscale(f"{p}.shared_experts.w2.weight", (D, FE))
            for e in range(E):
                w1_c, w1_s = quantize_mxfp4_tensor(rand_bf16((FE, LD), 0.12))
                w2_c, w2_s = quantize_mxfp4_tensor(rand_bf16((LD, FE), 0.12))
                tensors[f"{p}.experts.{e}.w1.weight"] = w1_c
                tensors[f"{p}.experts.{e}.w1.weight_scale"] = w1_s
                tensors[f"{p}.experts.{e}.w2.weight"] = w2_c
                tensors[f"{p}.experts.{e}.w2.weight_scale"] = w2_s

    if "mtp" in params:
        mtp = params["mtp"]
        mdsa = mtp.get("dsa") or dsa
        tensors["mtp_norm_e.weight"] = rand_norm_bf16(D)
        tensors["mtp_norm_h.weight"] = rand_norm_bf16(D)
        add_bf16_with_qscale("mtp_linear.weight", (D, 2 * D))
        tensors["mtp_norm.weight"] = rand_norm_bf16(D)
        for mi in range(int(mtp["n_layers"])):
            mp = f"mtp_layers.{mi}"
            tensors[f"{mp}.attention_norm.weight"] = rand_norm_bf16(D)
            q_dim = params["n_heads"] * params["head_dim"]
            kv_dim = params["n_kv_heads"] * params["head_dim"]
            add_bf16_with_qscale(f"{mp}.attention.wq.weight", (q_dim, D))
            add_bf16_with_qscale(f"{mp}.attention.wk.weight", (kv_dim, D))
            add_bf16_with_qscale(f"{mp}.attention.wv.weight", (kv_dim, D))
            add_bf16_with_qscale(f"{mp}.attention.wo.weight", (D, q_dim))
            if mdsa:
                ip = f"{mp}.attention.indexer"
                tensors[f"{ip}.q_input_norm.weight"] = rand_norm_bf16(D)
                tensors[f"{ip}.q_input_norm.bias"] = rand_bf16((D,), 0.02)
                add_bf16_with_qscale(f"{ip}.wq_b.weight", (mdsa["n_heads"] * mdsa["head_dim"], D))
                tensors[f"{ip}.wk.weight"] = rand_bf16((mdsa["head_dim"], D))
                tensors[f"{ip}.k_norm.weight"] = rand_norm_bf16(mdsa["head_dim"])
                tensors[f"{ip}.k_norm.bias"] = rand_bf16((mdsa["head_dim"],), 0.02)
                tensors[f"{ip}.weights_proj.weight"] = rand_bf16((mdsa["n_heads"], D))
            tensors[f"{mp}.ffn_norm.weight"] = rand_norm_bf16(D)
            if mtp.get("is_moe", False):
                if mtp.get("shortcut_moe", False):
                    tensors[f"{mp}.shortcut_moe_pre_norm.weight"] = rand_norm_bf16(D)
                E = moe["num_experts"]
                LD = moe["expert_latent_dim"]
                FE = moe["expert_hidden_dim"]
                tensors[f"{mp}.gate.weight"] = rand_bf16((E, D), 0.25)
                tensors[f"{mp}.router_biases"] = rand_f32((E,), 0.35, 0.0)
                tensors[f"{mp}.routed_expert_down_proj.weight"] = rand_bf16((LD, D))
                tensors[f"{mp}.routed_expert_norm.weight"] = rand_norm_bf16(LD)
                tensors[f"{mp}.routed_expert_up_proj.weight"] = rand_bf16((D, LD))
                add_bf16_with_qscale(f"{mp}.shared_experts.w1.weight", (FE, D))
                add_bf16_with_qscale(f"{mp}.shared_experts.w2.weight", (D, FE))
                for e in range(E):
                    w1_c, w1_s = quantize_mxfp4_tensor(rand_bf16((FE, LD), 0.12))
                    w2_c, w2_s = quantize_mxfp4_tensor(rand_bf16((LD, FE), 0.12))
                    tensors[f"{mp}.experts.{e}.w1.weight"] = w1_c
                    tensors[f"{mp}.experts.{e}.w1.weight_scale"] = w1_s
                    tensors[f"{mp}.experts.{e}.w2.weight"] = w2_c
                    tensors[f"{mp}.experts.{e}.w2.weight_scale"] = w2_s
            else:
                add_bf16_with_qscale(f"{mp}.ffn.ffn.w1.weight", (params["hidden_dim"], D))
                add_bf16_with_qscale(f"{mp}.ffn.ffn.w2.weight", (D, params["hidden_dim"]))

    if include_vision:
        tensors["vision_encoder.patch_conv.weight"] = rand_bf16((32, 3, 14, 14), 0.04)
        tensors["vision_encoder.ln_pre.weight"] = rand_norm_bf16(32)
        for i in range(2):
            prefix = f"vision_encoder.transformer.layers.{i}."
            for name in ("attention_norm", "ffn_norm"):
                tensors[prefix + name + ".weight"] = rand_norm_bf16(32)
            for name in ("wq", "wk", "wv", "wo"):
                tensors[prefix + "attention." + name + ".weight"] = rand_bf16((32, 32), 0.16)
            for name in ("w1", "w2", "w3"):
                tensors[prefix + "feed_forward." + name + ".weight"] = rand_bf16(
                    (32, 96) if name == "w2" else (96, 32), 0.12)
        tensors["pre_mm_projector_norm.weight"] = rand_norm_bf16(32)
        tensors["patch_merger.merging_layer.weight"] = rand_bf16((32, 128))
        tensors["vision_language_adapter.w_in.weight"] = rand_bf16((D, 32), 0.16)
        tensors["vision_language_adapter.w_out.weight"] = rand_bf16((D, D), 0.1)

    # Split into 2 shards with consolidated.safetensors.index.json
    keys = sorted(tensors.keys())
    mid = len(keys) // 2
    shard_names = [
        "consolidated-00001-of-00002.safetensors",
        "consolidated-00002-of-00002.safetensors",
    ]
    shard_dicts = [
        {k: tensors[k] for k in keys[:mid]},
        {k: tensors[k] for k in keys[mid:]},
    ]
    weight_map: dict[str, str] = {}
    total_size = 0
    for sname, sdict in zip(shard_names, shard_dicts):
        save_file(sdict, str(out_path / sname))
        for k, t in sdict.items():
            weight_map[k] = sname
            total_size += t.numel() * t.element_size()

    index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (out_path / "consolidated.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2), encoding="utf-8"
    )
    return params


def _bf16_rt(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return _bf16_rt(xf * inv * w.to(torch.float32))


def _wide_read_rms(streams: torch.Tensor, read_logit: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    factors = torch.sigmoid(read_logit.to(torch.float32))
    mix = torch.einsum("s,tsd->td", factors, streams)
    return _rms_norm(_bf16_rt(mix), w, eps)


def _wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    w = 2.0 * torch.sigmoid(write_logit.to(torch.float32))
    ret = 1.0 - max_forget * torch.sigmoid(-retention_logit.to(torch.float32))
    return streams * ret[None, :, None] + update[:, None, :] * w[None, :, None]


def _clamped_relu2(x: torch.Tensor, scale: float) -> torch.Tensor:
    c = scale * torch.tanh(x.to(torch.float32) / scale)
    r = torch.clamp(c, min=0.0)
    return _bf16_rt(r * r)


def _causal_conv1d_silu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    t, c = x.shape
    k = weight.shape[-1]
    padded = F.pad(x.to(torch.float32).transpose(0, 1), (k - 1, 0))
    w = weight.to(torch.float32)
    y = F.conv1d(padded.unsqueeze(0), w.unsqueeze(1), groups=c).squeeze(0).transpose(0, 1)
    return _bf16_rt(F.silu(y))


def load_all_tensors(model_dir: Path) -> dict[str, torch.Tensor]:
    idx_path = model_dir / "consolidated.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        shards = sorted(set(idx["weight_map"].values()))
        out: dict[str, torch.Tensor] = {}
        for s in shards:
            out.update(load_file(str(model_dir / s)))
        return out
    return load_file(str(model_dir / "consolidated.safetensors"))


@torch.no_grad()
def reference_forward(model_dir: str | Path, token_ids: list[int]) -> torch.Tensor:
    """Independent PyTorch reference forward pass matching official Mistral 5 spec."""
    root = Path(model_dir)
    params = json.loads((root / "params.json").read_text(encoding="utf-8"))
    tensors = load_all_tensors(root)
    blocks = parse_blocks(params)

    D = params["dim"]
    S = params["residual"]["wide_residual"]["num_residuals"]
    max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
    eps = float(params["norm_eps"])
    clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    T = len(token_ids)

    emb = tensors["tok_embeddings.weight"].to(torch.float32)
    x0 = emb[torch.tensor(token_ids, dtype=torch.long)]
    streams = x0[:, None, :].repeat(1, S, 1).contiguous()

    gdp = params["gdp"]
    dsa = params["dsa"]
    moe = params["moe"]

    for b in blocks:
        li = b["layer_index"]
        p = f"layers.{li}"
        shortcut_in = None
        if b["ffn"] == "shortcut_moe":
            shortcut_in = _wide_read_rms(
                streams,
                tensors[f"{p}.shortcut_moe_reader.read_logit"],
                tensors[f"{p}.shortcut_moe_pre_norm.weight"],
                eps,
            )

        if b["mixer"] == "gdp":
            min_in = _wide_read_rms(
                streams,
                tensors[f"{p}.attention_connection.reader.read_logit"],
                tensors[f"{p}.attention_norm.weight"],
                eps,
            )
            q = _bf16_rt(min_in @ tensors[f"{p}.attention.wq.weight"].to(torch.float32).t())
            k = _bf16_rt(min_in @ tensors[f"{p}.attention.wk.weight"].to(torch.float32).t())
            v = _bf16_rt(min_in @ tensors[f"{p}.attention.wv.weight"].to(torch.float32).t())
            gate = _bf16_rt(min_in @ tensors[f"{p}.attention.wo_gate.weight"].to(torch.float32).t())
            d_log = _bf16_rt(min_in @ tensors[f"{p}.attention.w_decay.weight"].to(torch.float32).t())
            b_log = _bf16_rt(min_in @ tensors[f"{p}.attention.w_beta.weight"].to(torch.float32).t())

            q = _causal_conv1d_silu(q, tensors[f"{p}.attention.q_conv1d.weight"])
            k = _causal_conv1d_silu(k, tensors[f"{p}.attention.k_conv1d.weight"])
            v = _causal_conv1d_silu(v, tensors[f"{p}.attention.v_conv1d.weight"])

            qh = gdp["n_qk_heads"]
            vh = gdp["n_v_heads"]
            qd = gdp["qk_head_dim"]
            vd = gdp["v_head_dim"]
            nh = gdp["num_householder"]

            q = q.view(T, qh, qd)
            k = k.view(T, qh, nh, qd)
            v = v.view(T, vh, nh, vd)
            a_log = tensors[f"{p}.attention.decay.A_log"].to(torch.float32)
            dt_bias = tensors[f"{p}.attention.decay.dt_bias"].to(torch.float32)
            log_decay = -torch.exp(a_log)[None, :] * F.softplus(d_log + dt_bias[None, :])
            lb = gdp["decay"].get("lower_bound")
            if lb is not None:
                log_decay = log_decay.clamp_min(float(lb))
            beta = torch.sigmoid(b_log.view(T, vh, nh))

            state = torch.zeros((vh, vd, qd), dtype=torch.float32)
            rec = torch.zeros((T, vh, vd), dtype=torch.float32)
            q_scale = qd ** -0.5
            for t in range(T):
                state = state * torch.exp(log_decay[t])[:, None, None]
                for u in range(nh):
                    ku = k[t, :, u, :]
                    ku = ku * torch.rsqrt((ku * ku).sum(dim=-1, keepdim=True) + 1e-6)
                    sk = torch.einsum("hvk,hk->hv", state, ku)
                    delta = beta[t, :, u][:, None] * (v[t, :, u, :] - sk)
                    state = state + torch.einsum("hv,hk->hvk", delta, ku)
                qt = q[t]
                qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6) * q_scale
                rec[t] = _bf16_rt(torch.einsum("hvk,hk->hv", state, qt))

            gated = rec.reshape(T, vh, vd) * F.silu(gate.view(T, vh, vd))
            inv_rms = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + eps)
            o_norm_w = tensors[f"{p}.attention.o_norm.weight"].to(torch.float32).view(1, vh, vd)
            normed_o = _bf16_rt(gated * inv_rms * o_norm_w).reshape(T, vh * vd)
            mixer_out = _bf16_rt(normed_o @ tensors[f"{p}.attention.wo.weight"].to(torch.float32).t())
            streams = _wide_write(
                streams,
                mixer_out,
                tensors[f"{p}.attention_connection.writer.write_logit"],
                tensors[f"{p}.attention_connection.writer.discount.retention_logit"],
                max_forget,
            )

        elif b["mixer"] == "mqa":
            min_in = _wide_read_rms(
                streams,
                tensors[f"{p}.attention_connection.reader.read_logit"],
                tensors[f"{p}.attention_norm.weight"],
                eps,
            )
            nh_q = params["n_heads"]
            nh_kv = params["n_kv_heads"]
            hd = params["head_dim"]
            q = _bf16_rt(min_in @ tensors[f"{p}.attention.wq.weight"].to(torch.float32).t()).view(T, nh_q, hd)
            k = _bf16_rt(min_in @ tensors[f"{p}.attention.wk.weight"].to(torch.float32).t()).view(T, nh_kv, hd)
            v = _bf16_rt(min_in @ tensors[f"{p}.attention.wv.weight"].to(torch.float32).t()).view(T, nh_kv, hd)

            selected: list[list[int]] = []
            if b["has_dsa"]:
                ip = f"{p}.attention.indexer"
                ieps = float(dsa["norm_eps"])
                qn = _bf16_rt(F.layer_norm(
                    min_in, (D,),
                    tensors[f"{ip}.q_input_norm.weight"].to(torch.float32),
                    tensors[f"{ip}.q_input_norm.bias"].to(torch.float32),
                    ieps,
                ))
                dq = _bf16_rt(qn @ tensors[f"{ip}.wq_b.weight"].to(torch.float32).t()).view(T, dsa["n_heads"], dsa["head_dim"])
                dk = _bf16_rt(min_in @ tensors[f"{ip}.wk.weight"].to(torch.float32).t())
                dkn = _bf16_rt(F.layer_norm(
                    dk, (dsa["head_dim"],),
                    tensors[f"{ip}.k_norm.weight"].to(torch.float32),
                    tensors[f"{ip}.k_norm.bias"].to(torch.float32),
                    ieps,
                ))
                dw = _bf16_rt(min_in @ tensors[f"{ip}.weights_proj.weight"].to(torch.float32).t())
                w_scale = (dsa["n_heads"] * dsa["head_dim"]) ** -0.5
                topk = int(dsa["topk"])
                for t in range(T):
                    valid = t + 1
                    if valid <= topk:
                        selected.append(list(range(valid)))
                    else:
                        dots = torch.einsum("hd,jd->hj", dq[t], dkn[:valid])
                        scores = ((dw[t] * w_scale)[:, None] * F.relu(dots)).sum(dim=0)
                        pairs = sorted([(-float(scores[j].item()), j) for j in range(valid)])
                        selected.append([j for _, j in pairs[:topk]])
            else:
                selected = [list(range(t + 1)) for t in range(T)]

            attn_out = torch.zeros((T, nh_q, hd), dtype=torch.float32)
            scale = hd ** -0.5
            for t in range(T):
                idxs = selected[t]
                kt = k[idxs, 0, :]
                vt = v[idxs, 0, :]
                logits_t = (q[t] @ kt.t()) * scale
                probs_t = F.softmax(logits_t, dim=-1)
                attn_out[t] = _bf16_rt(probs_t @ vt)

            mixer_out = _bf16_rt(attn_out.reshape(T, nh_q * hd) @ tensors[f"{p}.attention.wo.weight"].to(torch.float32).t())
            streams = _wide_write(
                streams,
                mixer_out,
                tensors[f"{p}.attention_connection.writer.write_logit"],
                tensors[f"{p}.attention_connection.writer.discount.retention_logit"],
                max_forget,
            )

        if b["ffn"] == "dense":
            fin = _wide_read_rms(
                streams,
                tensors[f"{p}.ffn_connection.reader.read_logit"],
                tensors[f"{p}.ffn_norm.weight"],
                eps,
            )
            mid = _clamped_relu2(_bf16_rt(fin @ tensors[f"{p}.ffn.ffn.w1.weight"].to(torch.float32).t()), clamp_scale)
            fout = _bf16_rt(mid @ tensors[f"{p}.ffn.ffn.w2.weight"].to(torch.float32).t())
            streams = _wide_write(
                streams,
                fout,
                tensors[f"{p}.ffn_connection.writer.write_logit"],
                tensors[f"{p}.ffn_connection.writer.discount.retention_logit"],
                max_forget,
            )
        elif b["ffn"] == "shortcut_moe":
            fin = _wide_read_rms(
                streams,
                tensors[f"{p}.ffn_connection.reader.read_logit"],
                tensors[f"{p}.ffn_norm.weight"],
                eps,
            )
            assert shortcut_in is not None
            r_logits = shortcut_in @ tensors[f"{p}.gate.weight"].to(torch.float32).t()
            r_bias = tensors[f"{p}.router_biases"].to(torch.float32)
            keys = torch.sigmoid(r_logits) + r_bias[None, :]
            topk = int(moe["num_experts_per_tok"])
            LD = int(moe["expert_latent_dim"])
            latent_in = _bf16_rt(shortcut_in @ tensors[f"{p}.routed_expert_down_proj.weight"].to(torch.float32).t())
            latent_acc = torch.zeros((T, LD), dtype=torch.float32)

            for t in range(T):
                order = sorted([(-float(keys[t, e].item()), e) for e in range(moe["num_experts"])])
                chosen = [e for _, e in order[:topk]]
                ws = torch.sigmoid(r_logits[t, chosen])
                ws = ws / ws.sum() * float(moe["routed_scale"])
                acc = torch.zeros((LD,), dtype=torch.float32)
                for eid, wt in zip(chosen, ws.tolist()):
                    ew1 = dequantize_mxfp4_tensor(
                        tensors[f"{p}.experts.{eid}.w1.weight"],
                        tensors[f"{p}.experts.{eid}.w1.weight_scale"],
                    )
                    ew2 = dequantize_mxfp4_tensor(
                        tensors[f"{p}.experts.{eid}.w2.weight"],
                        tensors[f"{p}.experts.{eid}.w2.weight_scale"],
                    )
                    h = _clamped_relu2(_bf16_rt(latent_in[t] @ ew1.t()), clamp_scale)
                    o = _bf16_rt(h @ ew2.t())
                    acc += wt * o
                latent_acc[t] = _bf16_rt(acc)

            latent_normed = _rms_norm(latent_acc, tensors[f"{p}.routed_expert_norm.weight"], eps)
            routed_out = _bf16_rt(latent_normed @ tensors[f"{p}.routed_expert_up_proj.weight"].to(torch.float32).t())

            s_mid = _clamped_relu2(_bf16_rt(fin @ tensors[f"{p}.shared_experts.w1.weight"].to(torch.float32).t()), clamp_scale)
            shared_out = _bf16_rt(s_mid @ tensors[f"{p}.shared_experts.w2.weight"].to(torch.float32).t())
            total_out = _bf16_rt(shared_out + routed_out)
            streams = _wide_write(
                streams,
                total_out,
                tensors[f"{p}.ffn_connection.writer.write_logit"],
                tensors[f"{p}.ffn_connection.writer.discount.retention_logit"],
                max_forget,
            )

    final_h = _wide_read_rms(
        streams,
        tensors["wide_residual_readout.read_logit"],
        tensors["norm.weight"],
        eps,
    )
    logits = final_h[-1] @ tensors["output.weight"].to(torch.float32).t()
    return logits


@torch.no_grad()
def reference_forward_with_mtp(
    model_dir: str | Path,
    token_ids: list[int],
    depth: int = 3,
    history_proposal_rows: int | None = None,
    return_history: bool = False,
) -> dict[str, Any]:
    """Independent PyTorch reference forward for Target + autoregressive MTP (depth=1..3)."""
    root = Path(model_dir)
    params = json.loads((root / "params.json").read_text(encoding="utf-8"))
    tensors = load_all_tensors(root)
    blocks = parse_blocks(params)

    D = params["dim"]
    S = params["residual"]["wide_residual"]["num_residuals"]
    max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
    eps = float(params["norm_eps"])
    clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    T = len(token_ids)

    emb = tensors["tok_embeddings.weight"].to(torch.float32)
    x0 = emb[torch.tensor(token_ids, dtype=torch.long)]
    streams = x0[:, None, :].repeat(1, S, 1).contiguous()

    gdp = params["gdp"]
    dsa = params["dsa"]
    moe = params["moe"]

    for b in blocks:
        li = b["layer_index"]
        p = f"layers.{li}"
        shortcut_in = None
        if b["ffn"] == "shortcut_moe":
            shortcut_in = _wide_read_rms(
                streams,
                tensors[f"{p}.shortcut_moe_reader.read_logit"],
                tensors[f"{p}.shortcut_moe_pre_norm.weight"],
                eps,
            )
        if b["mixer"] == "gdp":
            min_in = _wide_read_rms(
                streams,
                tensors[f"{p}.attention_connection.reader.read_logit"],
                tensors[f"{p}.attention_norm.weight"],
                eps,
            )
            q = _bf16_rt(min_in @ tensors[f"{p}.attention.wq.weight"].to(torch.float32).t())
            k = _bf16_rt(min_in @ tensors[f"{p}.attention.wk.weight"].to(torch.float32).t())
            v = _bf16_rt(min_in @ tensors[f"{p}.attention.wv.weight"].to(torch.float32).t())
            gate = _bf16_rt(min_in @ tensors[f"{p}.attention.wo_gate.weight"].to(torch.float32).t())
            d_log = _bf16_rt(min_in @ tensors[f"{p}.attention.w_decay.weight"].to(torch.float32).t())
            b_log = _bf16_rt(min_in @ tensors[f"{p}.attention.w_beta.weight"].to(torch.float32).t())
            q = _causal_conv1d_silu(q, tensors[f"{p}.attention.q_conv1d.weight"])
            k = _causal_conv1d_silu(k, tensors[f"{p}.attention.k_conv1d.weight"])
            v = _causal_conv1d_silu(v, tensors[f"{p}.attention.v_conv1d.weight"])
            qh, vh = gdp["n_qk_heads"], gdp["n_v_heads"]
            qd, vd, nh = gdp["qk_head_dim"], gdp["v_head_dim"], gdp["num_householder"]
            q, k, v = q.view(T, qh, qd), k.view(T, qh, nh, qd), v.view(T, vh, nh, vd)
            a_log = tensors[f"{p}.attention.decay.A_log"].to(torch.float32)
            dt_bias = tensors[f"{p}.attention.decay.dt_bias"].to(torch.float32)
            log_decay = -torch.exp(a_log)[None, :] * F.softplus(d_log + dt_bias[None, :])
            if gdp["decay"].get("lower_bound") is not None:
                log_decay = log_decay.clamp_min(float(gdp["decay"]["lower_bound"]))
            beta = torch.sigmoid(b_log.view(T, vh, nh))
            state = torch.zeros((vh, vd, qd), dtype=torch.float32)
            rec = torch.zeros((T, vh, vd), dtype=torch.float32)
            q_scale = qd ** -0.5
            for t in range(T):
                state = state * torch.exp(log_decay[t])[:, None, None]
                for u in range(nh):
                    ku = k[t, :, u, :]
                    ku = ku * torch.rsqrt((ku * ku).sum(dim=-1, keepdim=True) + 1e-6)
                    sk = torch.einsum("hvk,hk->hv", state, ku)
                    delta = beta[t, :, u][:, None] * (v[t, :, u, :] - sk)
                    state = state + torch.einsum("hv,hk->hvk", delta, ku)
                qt = q[t] * torch.rsqrt((q[t] * q[t]).sum(dim=-1, keepdim=True) + 1e-6) * q_scale
                rec[t] = _bf16_rt(torch.einsum("hvk,hk->hv", state, qt))
            gated = rec.reshape(T, vh, vd) * F.silu(gate.view(T, vh, vd))
            inv_rms = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + eps)
            o_norm_w = tensors[f"{p}.attention.o_norm.weight"].to(torch.float32).view(1, vh, vd)
            normed_o = _bf16_rt(gated * inv_rms * o_norm_w).reshape(T, vh * vd)
            mixer_out = _bf16_rt(normed_o @ tensors[f"{p}.attention.wo.weight"].to(torch.float32).t())
            streams = _wide_write(
                streams, mixer_out,
                tensors[f"{p}.attention_connection.writer.write_logit"],
                tensors[f"{p}.attention_connection.writer.discount.retention_logit"],
                max_forget,
            )
        elif b["mixer"] == "mqa":
            min_in = _wide_read_rms(
                streams,
                tensors[f"{p}.attention_connection.reader.read_logit"],
                tensors[f"{p}.attention_norm.weight"],
                eps,
            )
            nh_q, nh_kv, hd = params["n_heads"], params["n_kv_heads"], params["head_dim"]
            q = _bf16_rt(min_in @ tensors[f"{p}.attention.wq.weight"].to(torch.float32).t()).view(T, nh_q, hd)
            k = _bf16_rt(min_in @ tensors[f"{p}.attention.wk.weight"].to(torch.float32).t()).view(T, nh_kv, hd)
            v = _bf16_rt(min_in @ tensors[f"{p}.attention.wv.weight"].to(torch.float32).t()).view(T, nh_kv, hd)
            selected: list[list[int]] = []
            if b["has_dsa"]:
                ip = f"{p}.attention.indexer"
                ieps = float(dsa["norm_eps"])
                qn = _bf16_rt(F.layer_norm(
                    min_in, (D,), tensors[f"{ip}.q_input_norm.weight"].to(torch.float32),
                    tensors[f"{ip}.q_input_norm.bias"].to(torch.float32), ieps,
                ))
                dq = _bf16_rt(qn @ tensors[f"{ip}.wq_b.weight"].to(torch.float32).t()).view(T, dsa["n_heads"], dsa["head_dim"])
                dk = _bf16_rt(min_in @ tensors[f"{ip}.wk.weight"].to(torch.float32).t())
                dkn = _bf16_rt(F.layer_norm(
                    dk, (dsa["head_dim"],), tensors[f"{ip}.k_norm.weight"].to(torch.float32),
                    tensors[f"{ip}.k_norm.bias"].to(torch.float32), ieps,
                ))
                dw = _bf16_rt(min_in @ tensors[f"{ip}.weights_proj.weight"].to(torch.float32).t())
                w_scale = (dsa["n_heads"] * dsa["head_dim"]) ** -0.5
                topk = int(dsa["topk"])
                for t in range(T):
                    valid = t + 1
                    if valid <= topk:
                        selected.append(list(range(valid)))
                    else:
                        dots = torch.einsum("hd,jd->hj", dq[t], dkn[:valid])
                        scores = ((dw[t] * w_scale)[:, None] * F.relu(dots)).sum(dim=0)
                        pairs = sorted([(-float(scores[j].item()), j) for j in range(valid)])
                        selected.append([j for _, j in pairs[:topk]])
            else:
                selected = [list(range(t + 1)) for t in range(T)]
            attn_out = torch.zeros((T, nh_q, hd), dtype=torch.float32)
            scale = hd ** -0.5
            for t in range(T):
                idxs = selected[t]
                logits_t = (q[t] @ k[idxs, 0, :].t()) * scale
                attn_out[t] = _bf16_rt(F.softmax(logits_t, dim=-1) @ v[idxs, 0, :])
            mixer_out = _bf16_rt(attn_out.reshape(T, nh_q * hd) @ tensors[f"{p}.attention.wo.weight"].to(torch.float32).t())
            streams = _wide_write(
                streams, mixer_out,
                tensors[f"{p}.attention_connection.writer.write_logit"],
                tensors[f"{p}.attention_connection.writer.discount.retention_logit"],
                max_forget,
            )
        if b["ffn"] == "dense":
            fin = _wide_read_rms(
                streams, tensors[f"{p}.ffn_connection.reader.read_logit"],
                tensors[f"{p}.ffn_norm.weight"], eps,
            )
            mid = _clamped_relu2(_bf16_rt(fin @ tensors[f"{p}.ffn.ffn.w1.weight"].to(torch.float32).t()), clamp_scale)
            fout = _bf16_rt(mid @ tensors[f"{p}.ffn.ffn.w2.weight"].to(torch.float32).t())
            streams = _wide_write(
                streams, fout,
                tensors[f"{p}.ffn_connection.writer.write_logit"],
                tensors[f"{p}.ffn_connection.writer.discount.retention_logit"],
                max_forget,
            )
        elif b["ffn"] == "shortcut_moe":
            fin = _wide_read_rms(
                streams, tensors[f"{p}.ffn_connection.reader.read_logit"],
                tensors[f"{p}.ffn_norm.weight"], eps,
            )
            assert shortcut_in is not None
            r_logits = shortcut_in @ tensors[f"{p}.gate.weight"].to(torch.float32).t()
            keys = torch.sigmoid(r_logits) + tensors[f"{p}.router_biases"].to(torch.float32)[None, :]
            topk = int(moe["num_experts_per_tok"])
            LD = int(moe["expert_latent_dim"])
            latent_in = _bf16_rt(shortcut_in @ tensors[f"{p}.routed_expert_down_proj.weight"].to(torch.float32).t())
            latent_acc = torch.zeros((T, LD), dtype=torch.float32)
            for t in range(T):
                order = sorted([(-float(keys[t, e].item()), e) for e in range(moe["num_experts"])])
                chosen = [e for _, e in order[:topk]]
                ws = torch.sigmoid(r_logits[t, chosen])
                ws = ws / ws.sum() * float(moe["routed_scale"])
                acc = torch.zeros((LD,), dtype=torch.float32)
                for eid, wt in zip(chosen, ws.tolist()):
                    ew1 = dequantize_mxfp4_tensor(
                        tensors[f"{p}.experts.{eid}.w1.weight"], tensors[f"{p}.experts.{eid}.w1.weight_scale"],
                    )
                    ew2 = dequantize_mxfp4_tensor(
                        tensors[f"{p}.experts.{eid}.w2.weight"], tensors[f"{p}.experts.{eid}.w2.weight_scale"],
                    )
                    h = _clamped_relu2(_bf16_rt(latent_in[t] @ ew1.t()), clamp_scale)
                    acc += wt * _bf16_rt(h @ ew2.t())
                latent_acc[t] = _bf16_rt(acc)
            latent_normed = _rms_norm(latent_acc, tensors[f"{p}.routed_expert_norm.weight"], eps)
            routed_out = _bf16_rt(latent_normed @ tensors[f"{p}.routed_expert_up_proj.weight"].to(torch.float32).t())
            s_mid = _clamped_relu2(_bf16_rt(fin @ tensors[f"{p}.shared_experts.w1.weight"].to(torch.float32).t()), clamp_scale)
            shared_out = _bf16_rt(s_mid @ tensors[f"{p}.shared_experts.w2.weight"].to(torch.float32).t())
            streams = _wide_write(
                streams, _bf16_rt(shared_out + routed_out),
                tensors[f"{p}.ffn_connection.writer.write_logit"],
                tensors[f"{p}.ffn_connection.writer.discount.retention_logit"],
                max_forget,
            )

    ro_factors = torch.sigmoid(tensors["wide_residual_readout.read_logit"].to(torch.float32))
    wide_readout = _bf16_rt(torch.einsum("s,tsd->td", ro_factors, streams))
    final_h = _rms_norm(wide_readout, tensors["norm.weight"], eps)
    target_logits = final_h[-1] @ tensors["output.weight"].to(torch.float32).t()
    first_tok = int(torch.argmax(target_logits).item())

    # Autoregressive MTP (depth 1..depth) using exact single-residual mtp_layers.0
    mtp = params["mtp"]
    mdsa = mtp.get("dsa") or dsa
    nh_q, nh_kv, hd = params["n_heads"], params["n_kv_heads"], params["head_dim"]

    mtp_k_cache: list[torch.Tensor] = []
    mtp_v_cache: list[torch.Tensor] = []
    mtp_dsa_k_cache: list[torch.Tensor] = []

    def run_mtp_tokens(
        toks_seq: list[int], h_seq: torch.Tensor, proposal_rows: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        n_rows = len(toks_seq)
        e_raw = emb[torch.tensor(toks_seq, dtype=torch.long)]
        e_in = _rms_norm(e_raw, tensors["mtp_norm_e.weight"], eps)
        h_in = _rms_norm(h_seq, tensors["mtp_norm_h.weight"], eps)
        x = _bf16_rt(torch.cat((e_in, h_in), dim=-1) @ tensors["mtp_linear.weight"].to(torch.float32).t())
        mp = "mtp_layers.0"
        shortcut_raw = x
        min_in = _rms_norm(x, tensors[f"{mp}.attention_norm.weight"], eps)
        q = _bf16_rt(min_in @ tensors[f"{mp}.attention.wq.weight"].to(torch.float32).t()).view(n_rows, nh_q, hd)
        k_new = _bf16_rt(min_in @ tensors[f"{mp}.attention.wk.weight"].to(torch.float32).t()).view(n_rows, nh_kv, hd)
        v_new = _bf16_rt(min_in @ tensors[f"{mp}.attention.wv.weight"].to(torch.float32).t()).view(n_rows, nh_kv, hd)
        base_pos = len(mtp_k_cache)
        for r in range(n_rows):
            mtp_k_cache.append(k_new[r])
            mtp_v_cache.append(v_new[r])
        k_all = torch.stack(mtp_k_cache, dim=0)
        v_all = torch.stack(mtp_v_cache, dim=0)

        if proposal_rows is not None and not 0 <= proposal_rows <= n_rows:
            raise ValueError("proposal_rows must be between zero and the history length")
        active = torch.arange(n_rows) if proposal_rows is None else torch.arange(n_rows - proposal_rows, n_rows)
        active_rows = active.numel()

        ip = f"{mp}.attention.indexer"
        ieps = float(mdsa["norm_eps"])
        dk = _bf16_rt(min_in @ tensors[f"{ip}.wk.weight"].to(torch.float32).t())
        dkn = _bf16_rt(F.layer_norm(
            dk, (mdsa["head_dim"],), tensors[f"{ip}.k_norm.weight"].to(torch.float32),
            tensors[f"{ip}.k_norm.bias"].to(torch.float32), ieps,
        ))
        for r in range(n_rows):
            mtp_dsa_k_cache.append(dkn[r])
        dkn_all = torch.stack(mtp_dsa_k_cache, dim=0)
        if proposal_rows == 0:
            return torch.zeros_like(x), torch.empty((0,), dtype=torch.float32), (k_all, v_all, dkn_all)

        qn = _bf16_rt(F.layer_norm(
            min_in[active], (D,), tensors[f"{ip}.q_input_norm.weight"].to(torch.float32),
            tensors[f"{ip}.q_input_norm.bias"].to(torch.float32), ieps,
        ))
        dq = _bf16_rt(qn @ tensors[f"{ip}.wq_b.weight"].to(torch.float32).t()).view(
            active_rows, mdsa["n_heads"], mdsa["head_dim"]
        )
        dw = _bf16_rt(min_in[active] @ tensors[f"{ip}.weights_proj.weight"].to(torch.float32).t())
        w_scale = (mdsa["n_heads"] * mdsa["head_dim"]) ** -0.5
        topk = int(mdsa["topk"])
        attn_out = torch.zeros((active_rows, nh_q, hd), dtype=torch.float32)
        scale = hd ** -0.5
        for active_row in range(active_rows):
            r = int(active[active_row].item())
            valid = base_pos + r + 1
            if valid <= topk:
                idxs = list(range(valid))
            else:
                dots = torch.einsum("hd,jd->hj", dq[active_row], dkn_all[:valid])
                scores = ((dw[active_row] * w_scale)[:, None] * F.relu(dots)).sum(dim=0)
                pairs = sorted([(-float(scores[j].item()), j) for j in range(valid)])
                idxs = [j for _, j in pairs[:topk]]
            logits_t = (q[r] @ k_all[idxs, 0, :].t()) * scale
            attn_out[active_row] = _bf16_rt(F.softmax(logits_t, dim=-1) @ v_all[idxs, 0, :])

        mixer_out = _bf16_rt(attn_out.reshape(active_rows, nh_q * hd) @ tensors[f"{mp}.attention.wo.weight"].to(torch.float32).t())
        residual_active = _bf16_rt(x[active] + mixer_out)
        routed_in = _rms_norm(shortcut_raw[active], tensors[f"{mp}.shortcut_moe_pre_norm.weight"], eps)
        shared_in = _rms_norm(residual_active, tensors[f"{mp}.ffn_norm.weight"], eps)

        r_logits = routed_in @ tensors[f"{mp}.gate.weight"].to(torch.float32).t()
        keys = torch.sigmoid(r_logits) + tensors[f"{mp}.router_biases"].to(torch.float32)[None, :]
        k_exp = int(moe["num_experts_per_tok"])
        LD = int(moe["expert_latent_dim"])
        latent_in = _bf16_rt(routed_in @ tensors[f"{mp}.routed_expert_down_proj.weight"].to(torch.float32).t())
        latent_acc = torch.zeros((active_rows, LD), dtype=torch.float32)
        for r in range(active_rows):
            order = sorted([(-float(keys[r, e].item()), e) for e in range(moe["num_experts"])])
            chosen = [e for _, e in order[:k_exp]]
            ws = torch.sigmoid(r_logits[r, chosen])
            ws = ws / ws.sum() * float(moe["routed_scale"])
            acc = torch.zeros((LD,), dtype=torch.float32)
            for eid, wt in zip(chosen, ws.tolist()):
                ew1 = dequantize_mxfp4_tensor(
                    tensors[f"{mp}.experts.{eid}.w1.weight"], tensors[f"{mp}.experts.{eid}.w1.weight_scale"],
                )
                ew2 = dequantize_mxfp4_tensor(
                    tensors[f"{mp}.experts.{eid}.w2.weight"], tensors[f"{mp}.experts.{eid}.w2.weight_scale"],
                )
                h = _clamped_relu2(_bf16_rt(latent_in[r] @ ew1.t()), clamp_scale)
                acc += wt * _bf16_rt(h @ ew2.t())
            latent_acc[r] = _bf16_rt(acc)
        latent_normed = _rms_norm(latent_acc, tensors[f"{mp}.routed_expert_norm.weight"], eps)
        routed_out = _bf16_rt(latent_normed @ tensors[f"{mp}.routed_expert_up_proj.weight"].to(torch.float32).t())
        s_mid = _clamped_relu2(_bf16_rt(shared_in @ tensors[f"{mp}.shared_experts.w1.weight"].to(torch.float32).t()), clamp_scale)
        shared_out = _bf16_rt(s_mid @ tensors[f"{mp}.shared_experts.w2.weight"].to(torch.float32).t())
        h_out_active = _rms_norm(
            _bf16_rt(residual_active + routed_out + shared_out), tensors["mtp_norm.weight"], eps
        )
        h_out = torch.zeros_like(x)
        h_out[active] = h_out_active
        out_logits = h_out_active[-1] @ tensors["output.weight"].to(torch.float32).t()
        return h_out, out_logits, (k_all, v_all, dkn_all)

    depth_logits: list[torch.Tensor] = []
    depth_tokens: list[int] = []
    seq_toks_1 = token_ids[1:] + [first_tok]
    h_out, l1, history = run_mtp_tokens(seq_toks_1, final_h, history_proposal_rows)
    history_hidden = h_out
    result: dict[str, Any] = {
        "target_logits": target_logits,
        "first_token": first_tok,
        "mtp_logits": depth_logits,
        "mtp_tokens": depth_tokens,
    }
    if history_proposal_rows == 0:
        if return_history:
            result["history"] = {
                "core_k": history[0],
                "core_v": history[1],
                "index_k": history[2],
                "hidden_out": history_hidden,
            }
        return result

    d_tok = int(torch.argmax(l1).item())
    depth_logits.append(l1)
    depth_tokens.append(d_tok)
    cur_h = h_out[-1:]

    for _ in range(1, depth):
        h_out, lk, _ = run_mtp_tokens([d_tok], cur_h)
        d_tok = int(torch.argmax(lk).item())
        depth_logits.append(lk)
        depth_tokens.append(d_tok)
        cur_h = h_out[-1:]

    if return_history:
        result["history"] = {
            "core_k": history[0],
            "core_v": history[1],
            "index_k": history[2],
            "hidden_out": history_hidden,
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Mistral 5 synthetic mini checkpoint and reference logits")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokens", default="1,65,66,67,68,69")
    parser.add_argument("--head-dim", type=int, default=64)
    args = parser.parse_args()

    out = Path(args.out_dir)
    generate_mini_checkpoint(out, seed=args.seed, head_dim=args.head_dim)
    toks = [int(x) for x in args.tokens.split(",") if x.strip()]
    logits = reference_forward(out, toks)
    (out / "reference_logits.bin").write_bytes(logits.to(torch.float32).numpy().tobytes())
    meta = {
        "tokens": toks,
        "argmax": int(torch.argmax(logits).item()),
        "max_logit": float(logits.max().item()),
        "min_logit": float(logits.min().item()),
    }
    (out / "reference_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
