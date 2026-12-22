#!/usr/bin/env python3
"""HeteroSim Fast Oracle style analytical ROI / VerifyBudget / GPU-MCU Ceiling / Long-Context predictor.

First-principles hardware-parameterized Roofline + Memory-Hierarchy + Coupon-Collector MoE
+ PCIe P2P collective + launch/sync overhead model for RDNA4 (gfx1201 / R9700).
Uses ONLY model architecture specs (config.json / exact safetensors headers / presets)
and the calibrated hardware profile (r9700_gfx1201.json) — zero per-model empirical curve fitting.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_PROFILE_PATH = HERE / "profiles" / "r9700_gfx1201.json"
MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class ExactWeightBreakdown:
    model_dir: str
    shards_read: int
    tensors_scanned: int
    attention_bytes: int = 0
    gdn_bytes: int = 0
    dense_ffn_bytes: int = 0
    moe_routed_total_bytes: int = 0
    moe_routed_layers: int = 0
    moe_routed_experts_per_layer: int = 0
    moe_shared_bytes: int = 0
    moe_router_latent_bytes: int = 0
    hyper_connection_bytes: int = 0
    ple_proj_bytes: int = 0
    qsa_indexer_bytes: int = 0
    lm_head_bytes: int = 0
    norm_misc_bytes: int = 0
    mtp_non_moe_bytes: int = 0
    mtp_moe_routed_bytes: int = 0
    mtp_moe_experts: int = 0
    external_drafter_bytes: int = 0
    external_drafter_layers: int = 0
    non_moe_mat_bytes_avg: float = 0.0
    single_expert_mat_bytes_avg: float = 0.0
    vision_excluded_bytes: int = 0
    embed_excluded_bytes: int = 0
    ple_ngram_table_excluded_bytes: int = 0
    drafter_codebook_excluded_bytes: int = 0


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hidden_size: int
    num_layers: int
    num_full_attn_layers: int
    num_swa_layers: int
    num_gdn_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    intermediate_size: int
    sliding_window: int = 0
    num_experts: int = 1
    num_experts_per_tok: int = 1
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    num_dense_ffn_layers: int = 0
    num_moe_layers: int = 0
    dense_ffn_matrices: int = 3
    expert_latent_dim: int = 0
    routed_expert_matrices: int = 3
    shared_expert_matrices: int = 3
    gdn_num_k_heads: int = 0
    gdn_num_v_heads: int = 0
    gdn_k_head_dim: int = 0
    gdn_v_head_dim: int = 0
    gdn_num_householder: int = 1
    has_attn_output_gate: bool = False
    dsa_topk: int = 0
    hc_streams: int = 1
    hc_lowrank: int = 0
    ple_num_layers: int = 0
    ple_embed_dim: int = 0
    indexer_n_heads: int = 0
    indexer_head_dim: int = 0
    indexer_kv_heads: int = 0
    bpw: float = 4.0
    head_bits: float = 6.0
    has_head_screen: bool = True
    tp: int = 1
    allreduce_ops_per_step: int = 0
    baseline_exec: str = "persistent_mk"
    spec_eager_baseline: bool = False
    spec_mode: str = "dflash2"
    drafter_weight_bytes: float = 0.0
    drafter_layers: int = 0
    drafter_default_k: int = 7
    drafter_min_rows: int = 3
    session_pool_slots: int | None = None
    expected_token_accept_rate: float = 0.72
    default_kv_dtype: str = "rotg4:k4v4"
    exact_weights: ExactWeightBreakdown | None = None


PRESET_MODELS: dict[str, ModelSpec] = {
    "qwen4-35b-a3b": ModelSpec(
        name="Qwen4-35B-A3B",
        hidden_size=2048,
        num_layers=40,
        num_full_attn_layers=10,
        num_swa_layers=0,
        num_gdn_layers=30,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=248320,
        intermediate_size=0,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_dense_ffn_layers=0,
        num_moe_layers=40,
        gdn_num_k_heads=16,
        gdn_num_v_heads=32,
        gdn_k_head_dim=128,
        gdn_v_head_dim=128,
        has_attn_output_gate=True,
        hc_streams=4,
        hc_lowrank=256,
        ple_num_layers=1,
        ple_embed_dim=2048,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_kv_heads=1,
        bpw=4.0,
        head_bits=6.0,
        has_head_screen=True,
        tp=1,
        baseline_exec="persistent_mk",
        spec_eager_baseline=True,
        spec_mode="mtp",
        drafter_weight_bytes=95e6,
        drafter_layers=1,
        drafter_default_k=2,
        drafter_min_rows=2,
        session_pool_slots=None,
        expected_token_accept_rate=0.72,
        default_kv_dtype="rotg4:k4v4",
    ),
    "qwen3.8-27b": ModelSpec(
        name="Qwen3.8-27B",
        hidden_size=5120,
        num_layers=64,
        num_full_attn_layers=16,
        num_swa_layers=0,
        num_gdn_layers=48,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim=256,
        vocab_size=248320,
        intermediate_size=17408,
        num_experts=1,
        num_experts_per_tok=1,
        num_dense_ffn_layers=64,
        num_moe_layers=0,
        gdn_num_k_heads=16,
        gdn_num_v_heads=48,
        gdn_k_head_dim=128,
        gdn_v_head_dim=128,
        has_attn_output_gate=True,
        bpw=4.5,
        head_bits=6.0,
        has_head_screen=True,
        tp=1,
        baseline_exec="persistent_mk",
        spec_mode="dflash2",
        drafter_weight_bytes=1.10e9,
        drafter_layers=5,
        drafter_default_k=7,
        drafter_min_rows=3,
        session_pool_slots=16,
        expected_token_accept_rate=0.78,
        default_kv_dtype="rotg4:k4v4",
    ),
    "museglimmer-1.5-30b": ModelSpec(
        name="MuseGlimmer-1.5-30B",
        hidden_size=6656,
        num_layers=52,
        num_full_attn_layers=13,
        num_swa_layers=39,
        num_gdn_layers=0,
        num_q_heads=32,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=202048,
        intermediate_size=19968,
        sliding_window=2048,
        num_experts=1,
        num_experts_per_tok=1,
        num_dense_ffn_layers=52,
        num_moe_layers=0,
        has_attn_output_gate=True,
        bpw=4.18,
        head_bits=6.0,
        has_head_screen=True,
        tp=1,
        baseline_exec="persistent_mk",
        spec_mode="dflash2",
        drafter_weight_bytes=1.38e9,
        drafter_layers=5,
        drafter_default_k=7,
        drafter_min_rows=3,
        session_pool_slots=8,
        expected_token_accept_rate=0.72,
        default_kv_dtype="rotg4:k5v4",
    ),
    "hy-mt3-1.8b": ModelSpec(
        name="Hy-MT3-1.8B",
        hidden_size=2048,
        num_layers=32,
        num_full_attn_layers=32,
        num_swa_layers=0,
        num_gdn_layers=0,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=120818,
        intermediate_size=6144,
        num_experts=1,
        num_experts_per_tok=1,
        num_dense_ffn_layers=32,
        num_moe_layers=0,
        has_attn_output_gate=False,
        bpw=4.0,
        head_bits=6.0,
        has_head_screen=True,
        tp=1,
        baseline_exec="persistent_mk",
        spec_mode="dflash2",
        drafter_weight_bytes=172.2e6,
        drafter_layers=4,
        drafter_default_k=7,
        drafter_min_rows=3,
        session_pool_slots=16,
        expected_token_accept_rate=0.66,
        default_kv_dtype="bf16",
    ),
    "mistral-5-95b": ModelSpec(
        name="Mistral-5-95B",
        hidden_size=3072,
        num_layers=44,
        num_full_attn_layers=8,
        num_swa_layers=0,
        num_gdn_layers=32,
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=256,
        vocab_size=262144,
        intermediate_size=12288,
        num_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=4096,
        shared_expert_intermediate_size=4096,
        num_dense_ffn_layers=4,
        num_moe_layers=28,
        dense_ffn_matrices=2,
        expert_latent_dim=768,
        routed_expert_matrices=2,
        shared_expert_matrices=2,
        gdn_num_k_heads=24,
        gdn_num_v_heads=24,
        gdn_k_head_dim=128,
        gdn_v_head_dim=64,
        gdn_num_householder=3,
        has_attn_output_gate=False,
        dsa_topk=2048,
        hc_streams=3,
        hc_lowrank=0,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_kv_heads=1,
        bpw=3.25,
        head_bits=8.0,
        has_head_screen=False,
        tp=2,
        allreduce_ops_per_step=44,
        baseline_exec="hip_graph_noncoop",
        spec_mode="mtp",
        drafter_weight_bytes=90e6,
        drafter_layers=1,
        drafter_default_k=2,
        drafter_min_rows=2,
        session_pool_slots=None,
        expected_token_accept_rate=0.62,
        default_kv_dtype="fp8",
    ),
    "qwen3.8-flash-next": ModelSpec(
        name="Qwen3.8-Flash-Next",
        hidden_size=2560,
        num_layers=48,
        num_full_attn_layers=12,
        num_swa_layers=0,
        num_gdn_layers=36,
        num_q_heads=24,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=248320,
        intermediate_size=0,
        num_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=640,
        shared_expert_intermediate_size=640,
        num_dense_ffn_layers=0,
        num_moe_layers=48,
        gdn_num_k_heads=16,
        gdn_num_v_heads=48,
        gdn_k_head_dim=128,
        gdn_v_head_dim=128,
        has_attn_output_gate=True,
        hc_streams=4,
        hc_lowrank=320,
        ple_num_layers=1,
        ple_embed_dim=2560,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_kv_heads=1,
        bpw=3.05,
        head_bits=6.0,
        has_head_screen=True,
        tp=2,
        allreduce_ops_per_step=96,
        baseline_exec="persistent_mk",
        spec_mode="mtp",
        drafter_weight_bytes=75e6,
        drafter_layers=1,
        drafter_default_k=2,
        drafter_min_rows=2,
        session_pool_slots=None,
        expected_token_accept_rate=0.68,
        default_kv_dtype="rotg4:k4v4",
    ),
}


def _read_safetensors_header(sf_path: Path) -> dict[str, Any]:
    file_size = sf_path.stat().st_size
    if file_size < 8:
        return {}
    with sf_path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            return {}
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES or hdr_len > (file_size - 8):
            raise ValueError(
                f"Invalid safetensors header length ({hdr_len}) in {sf_path.name} (file_size={file_size})"
            )
        hdr_bytes = f.read(hdr_len)
    if len(hdr_bytes) != hdr_len:
        raise ValueError(f"Truncated safetensors header in {sf_path.name}")
    try:
        doc = json.loads(hdr_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header in {sf_path.name}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"Safetensors header root must be a JSON object in {sf_path.name}")
    return doc


def _extract_index_after(key: str, token: str) -> int | None:
    pos = key.find(token)
    if pos < 0:
        return None
    start = pos + len(token)
    end = key.find(".", start)
    if end <= start:
        return None
    sub = key[start:end]
    return int(sub) if sub.isdigit() else None


def _is_primary_matrix_tensor(key: str) -> bool:
    return (
        key.endswith(".trellis")
        or key.endswith(".int8_w32")
        or key.endswith(".__shelf_codes")
        or key.endswith(".weight")
    )


def _iter_canonical_safetensors_headers(model_dir: Path) -> tuple[int, list[tuple[str, dict[str, Any]]]]:
    """Yield canonical (tensor_name, meta) reading ONLY JSON headers (never weight payloads)."""
    index_path = model_dir / "model.safetensors.index.json"
    entries: list[tuple[str, dict[str, Any]]] = []
    shards_read = 0
    if index_path.is_file():
        try:
            index_doc = json.loads(index_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed safetensors index JSON in {index_path.name}: {exc}") from exc
        if not isinstance(index_doc, dict):
            raise ValueError(f"Safetensors index root must be a JSON object in {index_path.name}")
        weight_map = index_doc.get("weight_map", {})
        if not isinstance(weight_map, dict):
            raise ValueError(f"weight_map must be a JSON object in {index_path.name}")
        shard_to_keys: dict[str, set[str]] = {}
        for k, sh in weight_map.items():
            if not isinstance(k, str) or not isinstance(sh, str) or not sh:
                raise ValueError(f"Invalid weight_map entry in {index_path.name}")
            sh_path = Path(sh)
            if sh_path.is_absolute() or ".." in sh_path.parts:
                raise ValueError(f"Unsafe shard path in {index_path.name}: {sh!r}")
            shard_to_keys.setdefault(sh, set()).add(k)
        for sh in sorted(shard_to_keys):
            sf_path = model_dir / sh
            if not sf_path.is_file():
                continue
            hdr = _read_safetensors_header(sf_path)
            shards_read += 1
            allowed = shard_to_keys[sh]
            for k, v in hdr.items():
                if k != "__metadata__" and k in allowed and isinstance(v, dict):
                    entries.append((k, v))
        return shards_read, entries

    for sf_path in sorted(model_dir.glob("*.safetensors")):
        if sf_path.name.startswith("table_"):
            continue
        hdr = _read_safetensors_header(sf_path)
        shards_read += 1
        for k, v in hdr.items():
            if k != "__metadata__" and isinstance(v, dict):
                entries.append((k, v))
    return shards_read, entries


def inspect_model_dir(
    model_dir: Path | str,
    drafter_dir: Path | str | None = None,
    config_raw: dict[str, Any] | None = None,
) -> ExactWeightBreakdown:
    """Inspect a local model directory by reading ONLY safetensors JSON headers (< 5ms for typical models)."""
    mdir = Path(model_dir)
    if config_raw is None:
        cfg_path = mdir / "config.json"
        if cfg_path.is_file():
            config_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            config_raw = {}

    mistral_gdp_layers: set[int] = set()
    if config_raw.get("model_type") == "mistral5" or "mistral5_params" in config_raw:
        pat = str(config_raw.get("hybrid_layer_pattern", ""))
        for li, ch in enumerate(pat):
            if ch == "M":
                mistral_gdp_layers.add(li)

    shards_read, entries = _iter_canonical_safetensors_headers(mdir)

    attention_bytes = 0
    gdn_bytes = 0
    dense_ffn_bytes = 0
    moe_routed_total_bytes = 0
    moe_shared_bytes = 0
    moe_router_latent_bytes = 0
    hyper_connection_bytes = 0
    ple_proj_bytes = 0
    qsa_indexer_bytes = 0
    lm_head_bytes = 0
    norm_misc_bytes = 0
    mtp_non_moe_bytes = 0
    mtp_moe_routed_bytes = 0
    vision_excluded_bytes = 0
    embed_excluded_bytes = 0
    ple_ngram_table_excluded_bytes = 0
    drafter_codebook_excluded_bytes = 0

    moe_layers_seen: set[int] = set()
    moe_experts_seen: set[int] = set()
    mtp_experts_seen: set[int] = set()

    non_moe_mat_bytes_sq_sum = 0.0
    non_moe_mat_bytes_sum = 0.0
    expert_mat_bytes_sum = 0.0
    expert_mat_count = 0

    for k, meta in entries:
        offs = meta.get("data_offsets")
        if not isinstance(offs, list) or len(offs) != 2:
            continue
        nb = int(offs[1]) - int(offs[0])
        if nb <= 0:
            continue

        if (
            "visual." in k
            or "vision_tower." in k
            or "vision_projection" in k
            or "vision_adapter" in k
            or "mm_projector" in k
        ):
            vision_excluded_bytes += nb
            continue
        if "embed_tokens" in k or "tok_embeddings" in k:
            embed_excluded_bytes += nb
            continue
        if "table_" in k:
            ple_ngram_table_excluded_bytes += nb
            continue
        if "candidate_selector." in k and "codebook" in k:
            drafter_codebook_excluded_bytes += nb
            continue

        if k.startswith("mtp.") or k.startswith("mtp_layers.") or k.startswith("mtp_linear"):
            if ".experts." in k:
                mtp_moe_routed_bytes += nb
                e_idx = _extract_index_after(k, ".experts.")
                if e_idx is not None:
                    mtp_experts_seen.add(e_idx)
            else:
                mtp_non_moe_bytes += nb
            continue

        if k.startswith("lm_head.") or k == "lm_head" or k.startswith("output.") or k == "output":
            lm_head_bytes += nb
            continue

        if "hyper_connection" in k or "attention_connection" in k:
            hyper_connection_bytes += nb
            if _is_primary_matrix_tensor(k) and nb >= 65536:
                non_moe_mat_bytes_sq_sum += float(nb) * float(nb)
                non_moe_mat_bytes_sum += float(nb)
            continue

        if ".ple." in k:
            ple_proj_bytes += nb
            continue

        if ".indexer." in k:
            qsa_indexer_bytes += nb
            continue

        if ".experts." in k:
            moe_routed_total_bytes += nb
            l_idx = _extract_index_after(k, "layers.")
            e_idx = _extract_index_after(k, ".experts.")
            if l_idx is not None:
                moe_layers_seen.add(l_idx)
            if e_idx is not None:
                moe_experts_seen.add(e_idx)
            if _is_primary_matrix_tensor(k) and nb >= 16384:
                expert_mat_bytes_sum += float(nb)
                expert_mat_count += 1
            continue

        if "shared_expert" in k:
            moe_shared_bytes += nb
            if _is_primary_matrix_tensor(k) and nb >= 65536:
                non_moe_mat_bytes_sq_sum += float(nb) * float(nb)
                non_moe_mat_bytes_sum += float(nb)
            continue

        if (
            ".mlp.gate." in k
            or "routed_expert_down_proj" in k
            or "routed_expert_up_proj" in k
            or (
                ".gate." in k
                and ".self_attn." not in k
                and ".attention." not in k
                and ".gate_proj." not in k
            )
        ):
            moe_router_latent_bytes += nb
            continue

        if ".linear_attn." in k:
            gdn_bytes += nb
            if _is_primary_matrix_tensor(k) and nb >= 65536:
                non_moe_mat_bytes_sq_sum += float(nb) * float(nb)
                non_moe_mat_bytes_sum += float(nb)
            continue

        if ".self_attn." in k or ".attention." in k:
            l_idx = _extract_index_after(k, "layers.")
            if l_idx is not None and l_idx in mistral_gdp_layers:
                gdn_bytes += nb
            else:
                attention_bytes += nb
            if _is_primary_matrix_tensor(k) and nb >= 65536:
                non_moe_mat_bytes_sq_sum += float(nb) * float(nb)
                non_moe_mat_bytes_sum += float(nb)
            continue

        if ".mlp." in k or ".ffn." in k:
            dense_ffn_bytes += nb
            if _is_primary_matrix_tensor(k) and nb >= 65536:
                non_moe_mat_bytes_sq_sum += float(nb) * float(nb)
                non_moe_mat_bytes_sum += float(nb)
            continue

        norm_misc_bytes += nb

    external_drafter_bytes = 0
    external_drafter_layers = 0
    if drafter_dir is not None:
        ddir = Path(drafter_dir)
        _, d_entries = _iter_canonical_safetensors_headers(ddir)
        d_layers: set[int] = set()
        for dk, dmeta in d_entries:
            offs = dmeta.get("data_offsets")
            if not isinstance(offs, list) or len(offs) != 2:
                continue
            nb = int(offs[1]) - int(offs[0])
            if nb <= 0:
                continue
            if "candidate_selector." in dk and "codebook" in dk:
                drafter_codebook_excluded_bytes += nb
                continue
            if "embed_tokens" in dk or "tok_embeddings" in dk or "visual." in dk or "vision_" in dk:
                continue
            external_drafter_bytes += nb
            dl = _extract_index_after(dk, "layers.")
            if dl is not None:
                d_layers.add(dl)
        external_drafter_layers = len(d_layers)

    non_moe_mat_avg = (non_moe_mat_bytes_sq_sum / non_moe_mat_bytes_sum) if non_moe_mat_bytes_sum > 0 else 0.0
    single_expert_mat_avg = (expert_mat_bytes_sum / expert_mat_count) if expert_mat_count > 0 else 0.0

    return ExactWeightBreakdown(
        model_dir=str(mdir),
        shards_read=shards_read,
        tensors_scanned=len(entries),
        attention_bytes=attention_bytes,
        gdn_bytes=gdn_bytes,
        dense_ffn_bytes=dense_ffn_bytes,
        moe_routed_total_bytes=moe_routed_total_bytes,
        moe_routed_layers=len(moe_layers_seen),
        moe_routed_experts_per_layer=len(moe_experts_seen),
        moe_shared_bytes=moe_shared_bytes,
        moe_router_latent_bytes=moe_router_latent_bytes,
        hyper_connection_bytes=hyper_connection_bytes,
        ple_proj_bytes=ple_proj_bytes,
        qsa_indexer_bytes=qsa_indexer_bytes,
        lm_head_bytes=lm_head_bytes,
        norm_misc_bytes=norm_misc_bytes,
        mtp_non_moe_bytes=mtp_non_moe_bytes,
        mtp_moe_routed_bytes=mtp_moe_routed_bytes,
        mtp_moe_experts=len(mtp_experts_seen),
        external_drafter_bytes=external_drafter_bytes,
        external_drafter_layers=external_drafter_layers,
        non_moe_mat_bytes_avg=round(non_moe_mat_avg, 1),
        single_expert_mat_bytes_avg=round(single_expert_mat_avg, 1),
        vision_excluded_bytes=vision_excluded_bytes,
        embed_excluded_bytes=embed_excluded_bytes,
        ple_ngram_table_excluded_bytes=ple_ngram_table_excluded_bytes,
        drafter_codebook_excluded_bytes=drafter_codebook_excluded_bytes,
    )


def load_model_spec_from_config(config_path: Path, tp: int = 1, bpw_override: float | None = None) -> ModelSpec:
    if tp < 1:
        raise ValueError(f"tp must be >= 1, got {tp}")
    if bpw_override is not None and (not math.isfinite(bpw_override) or bpw_override <= 0.0):
        raise ValueError(f"bpw must be finite and > 0, got {bpw_override}")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed config.json ({config_path}): {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"config.json root must be a JSON object ({config_path})")
    tc = raw.get("text_config", raw)
    if not isinstance(tc, dict):
        raise ValueError(f"text_config must be a JSON object ({config_path})")
    qcfg = raw.get("quantization_config", tc.get("quantization_config", {})) or {}

    if raw.get("model_type") == "mistral5" or "mistral5_params" in raw:
        mp = raw.get("mistral5_params", {})
        pat = str(raw.get("hybrid_layer_pattern", ""))
        n_gdp = pat.count("M")
        n_dsa = pat.count("*")
        n_dense = pat.count("-")
        n_moe = pat.count("E")
        moe = mp.get("moe", {})
        dsa = mp.get("dsa", {})
        gdp = mp.get("gdp", {})
        res = (mp.get("residual", {}) or {}).get("wide_residual", {}) or {}
        ffn_type = str(mp.get("ffn_type", "squared_relu")).lower()
        bpw = bpw_override if bpw_override is not None else float(qcfg.get("bits", 3.25))
        return ModelSpec(
            name=config_path.parent.name,
            hidden_size=int(mp.get("dim", raw.get("hidden_size", 3072))),
            num_layers=int(raw.get("num_hidden_layers", n_gdp + n_dsa + n_dense)),
            num_full_attn_layers=n_dsa,
            num_swa_layers=0,
            num_gdn_layers=n_gdp,
            num_q_heads=int(mp.get("n_heads", raw.get("num_attention_heads", 16))),
            num_kv_heads=int(mp.get("n_kv_heads", raw.get("num_key_value_heads", 1))),
            head_dim=int(mp.get("head_dim", raw.get("head_dim", 256))),
            vocab_size=int(mp.get("vocab_size", raw.get("vocab_size", 262144))),
            intermediate_size=int(mp.get("hidden_dim", raw.get("intermediate_size", 12288))),
            num_experts=int(moe.get("num_experts", 512)),
            num_experts_per_tok=int(moe.get("num_experts_per_tok", 10)),
            moe_intermediate_size=int(moe.get("expert_hidden_dim", 4096)),
            shared_expert_intermediate_size=int(moe.get("expert_hidden_dim", 4096)),
            num_dense_ffn_layers=n_dense,
            num_moe_layers=n_moe,
            dense_ffn_matrices=2 if "squared_relu" in ffn_type else 3,
            expert_latent_dim=int(moe.get("expert_latent_dim", 768)),
            routed_expert_matrices=2,
            shared_expert_matrices=2,
            gdn_num_k_heads=int(gdp.get("n_qk_heads", 24)),
            gdn_num_v_heads=int(gdp.get("n_v_heads", 24)),
            gdn_k_head_dim=int(gdp.get("qk_head_dim", 128)),
            gdn_v_head_dim=int(gdp.get("v_head_dim", 64)),
            gdn_num_householder=int(gdp.get("num_householder", 3)),
            dsa_topk=int(dsa.get("topk", 2048)),
            hc_streams=int(res.get("num_residuals", 3)),
            hc_lowrank=0,
            indexer_n_heads=int(dsa.get("n_heads", 4)),
            indexer_head_dim=int(dsa.get("head_dim", 128)),
            indexer_kv_heads=1,
            bpw=bpw,
            head_bits=8.0,
            has_head_screen=False,
            tp=tp,
            allreduce_ops_per_step=int(raw.get("num_hidden_layers", 44)) if tp > 1 else 0,
            baseline_exec="hip_graph_noncoop",
            spec_mode="mtp",
            drafter_layers=1,
            drafter_default_k=2,
            drafter_min_rows=2,
            expected_token_accept_rate=0.62,
            default_kv_dtype="fp8",
        )

    if "num_hidden_layers" not in tc or tc["num_hidden_layers"] is None:
        raise ValueError(f"Missing required key 'num_hidden_layers' in {config_path}")
    n_layers = int(tc["num_hidden_layers"])
    if n_layers <= 0:
        raise ValueError(f"num_hidden_layers must be >= 1, got {n_layers}")
    layer_types = tc.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == n_layers:
        n_full = sum(1 for t in layer_types if t == "full_attention")
        n_swa = sum(1 for t in layer_types if t == "sliding_attention")
        n_gdn = sum(1 for t in layer_types if t == "linear_attention")
    else:
        n_full = n_layers
        n_swa = 0
        n_gdn = 0

    num_experts = int(tc.get("num_experts") or tc.get("num_local_experts") or 1)
    top_k = int(tc.get("num_experts_per_tok") or 1)
    is_moe = num_experts > 1
    bpw = bpw_override if bpw_override is not None else float(qcfg.get("bits", 16.0 if not qcfg else 4.0))
    if not math.isfinite(bpw) or bpw <= 0.0:
        raise ValueError(f"bpw must be finite and > 0, got {bpw}")
    head_bits = float(qcfg.get("head_bits", min(8.0, bpw if bpw >= 6.0 else 6.0)))
    for req_key in ("hidden_size", "num_attention_heads"):
        if req_key not in tc or tc[req_key] is None:
            raise ValueError(f"Missing required key {req_key!r} in {config_path}")
    h = int(tc["hidden_size"])
    q_heads = int(tc["num_attention_heads"])
    if h <= 0 or q_heads <= 0:
        raise ValueError(f"hidden_size ({h}) and num_attention_heads ({q_heads}) must be > 0")
    kv_heads = int(tc.get("num_key_value_heads") or q_heads)
    head_dim = int(tc.get("head_dim") or (h // q_heads))
    if kv_heads <= 0 or head_dim <= 0:
        raise ValueError(f"num_key_value_heads ({kv_heads}) and head_dim ({head_dim}) must be > 0")

    mtype = str(tc.get("model_type", ""))
    hc_streams = int(tc.get("hc_count", 4 if mtype.startswith("qwen4") else 1))
    hc_lowrank = int(tc.get("hc_lowrank", 0))
    ple_ids = tc.get("ple_layer_ids")
    ple_num_layers = len(ple_ids) if isinstance(ple_ids, list) else 0
    ple_embed_dim = int(tc.get("ple_embed_dim", 0))
    indexer_n_heads = int(tc.get("indexer_n_heads", 0))
    indexer_head_dim = int(tc.get("indexer_head_dim", 0))
    indexer_kv_heads = int(tc.get("indexer_kv_heads", 0))
    has_mtp = int(tc.get("mtp_num_hidden_layers", 0) or 0) > 0
    is_qwen4_moe = mtype == "qwen4_moe_text"
    has_attn_gate = bool(
        tc.get(
            "attn_output_gate",
            tc.get("output_gate_type") is not None
            or mtype.startswith(("qwen4", "qwen3_5", "muse_glimmer")),
        )
    )

    return ModelSpec(
        name=config_path.parent.name,
        hidden_size=h,
        num_layers=n_layers,
        num_full_attn_layers=n_full,
        num_swa_layers=n_swa,
        num_gdn_layers=n_gdn,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=int(tc.get("vocab_size") or 151936),
        intermediate_size=int(tc.get("intermediate_size") or 0),
        sliding_window=int(tc.get("sliding_window") or 0),
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=int(tc.get("moe_intermediate_size") or 0),
        shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size") or 0),
        num_dense_ffn_layers=0 if is_moe else n_layers,
        num_moe_layers=n_layers if is_moe else 0,
        gdn_num_k_heads=int(tc.get("linear_num_key_heads", 0)),
        gdn_num_v_heads=int(tc.get("linear_num_value_heads", 0)),
        gdn_k_head_dim=int(tc.get("linear_key_head_dim", 0)),
        gdn_v_head_dim=int(tc.get("linear_value_head_dim", 0)),
        has_attn_output_gate=has_attn_gate,
        hc_streams=hc_streams,
        hc_lowrank=hc_lowrank,
        ple_num_layers=ple_num_layers,
        ple_embed_dim=ple_embed_dim,
        indexer_n_heads=indexer_n_heads,
        indexer_head_dim=indexer_head_dim,
        indexer_kv_heads=indexer_kv_heads,
        bpw=bpw,
        head_bits=head_bits,
        has_head_screen=True,
        tp=tp,
        allreduce_ops_per_step=2 * n_layers if tp > 1 else 0,
        baseline_exec="persistent_mk",
        spec_eager_baseline=is_qwen4_moe,
        spec_mode="mtp" if (has_mtp and is_moe) else "dflash2",
        drafter_layers=1 if (has_mtp and is_moe) else 5,
        drafter_default_k=2 if (has_mtp and is_moe) else 7,
        drafter_min_rows=2 if (has_mtp and is_moe) else 3,
        session_pool_slots=None if (has_mtp and is_moe) else (8 if n_swa > 0 else 16),
        default_kv_dtype="rotg4:k5v4" if n_swa > 0 else ("bf16" if n_gdn == 0 and n_full <= 32 and h <= 2048 else "rotg4:k4v4"),
    )


def load_model_spec_from_model_dir(
    model_dir: Path | str,
    *,
    drafter_dir: Path | str | None = None,
    tp: int = 1,
    bpw_override: float | None = None,
) -> ModelSpec:
    mdir = Path(model_dir)
    cfg_path = mdir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {mdir}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    spec = load_model_spec_from_config(cfg_path, tp=tp, bpw_override=bpw_override)
    ew = inspect_model_dir(mdir, drafter_dir=drafter_dir, config_raw=raw)

    drafter_bytes = spec.drafter_weight_bytes
    drafter_layers = spec.drafter_layers
    spec_mode = spec.spec_mode
    if ew.external_drafter_bytes > 0:
        drafter_bytes = float(ew.external_drafter_bytes)
        drafter_layers = max(1, ew.external_drafter_layers)
        spec_mode = "dflash2"
    elif (ew.mtp_non_moe_bytes + ew.mtp_moe_routed_bytes) > 0 and spec_mode == "mtp":
        active_mtp_routed = 0.0
        if ew.mtp_moe_routed_bytes > 0 and ew.mtp_moe_experts > 0:
            active_mtp_routed = ew.mtp_moe_routed_bytes * (
                float(spec.num_experts_per_tok) / float(ew.mtp_moe_experts)
            )
        drafter_bytes = float(ew.mtp_non_moe_bytes) + active_mtp_routed
        drafter_layers = 1

    return replace(
        spec,
        spec_mode=spec_mode,
        drafter_weight_bytes=drafter_bytes,
        drafter_layers=drafter_layers,
        exact_weights=ew,
    )


def load_hw_profile(profile_path: Path | str | None = None) -> dict[str, Any]:
    if profile_path is not None:
        p = Path(profile_path)
        if not p.is_file():
            raise FileNotFoundError(f"Hardware profile not found: {p}")
        return json.loads(p.read_text(encoding="utf-8"))
    if DEFAULT_PROFILE_PATH.is_file():
        return json.loads(DEFAULT_PROFILE_PATH.read_text(encoding="utf-8"))
    import importlib.util

    sp_path = HERE / "static_predictor.py"
    spec = importlib.util.spec_from_file_location("shelf_perf_model_static_predictor", sp_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load fallback profile from {sp_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    doc = json.loads(json.dumps(mod.FALLBACK_R9700_PROFILE))
    doc["pcie_p2p"] = {
        "same_switch_p2p_bw_gbps": 24.5,
        "cross_switch_p2p_bw_gbps": 18.0,
        "same_switch_oneway_lat_us": 2.4,
        "cross_switch_oneway_lat_us": 5.5,
        "allreduce_oneshot_sync_overhead_us": 4.2,
    }
    return doc


def interp_quant_gemv_bw_gbps(profile: dict[str, Any], batch_rows: int, mat_bytes: float) -> float:
    """2D log-space bilinear interpolation on calibrated R9700 quant_gemv_bw(M, footprint_mb)."""
    qbw = profile.get("quant_gemv_bw")
    hbm_read = float(profile["memory"]["hbm_read_gbps"])
    mat_mb = max(0.05, mat_bytes / (1024.0 * 1024.0))

    if not isinstance(qbw, dict) or "bw_gbps" not in qbw:
        # Fallback for older v1 profile without quant_gemv_bw table
        s_half_mb = 2.0
        eff = max(0.35, min(1.0, mat_mb / (mat_mb + s_half_mb)))
        return hbm_read * 0.80 * eff

    m_grid = [int(x) for x in qbw.get("m_values", [1, 4, 8, 16, 32])]
    fp_grid = [float(x) for x in qbw.get("footprint_mb", [0.5, 2.0, 8.0, 32.0])]
    table = qbw["bw_gbps"]
    s_half_mb = max(0.1, float(qbw.get("s_half_mb", 1.0)))

    def lookup(mi: int, fi: int) -> float:
        m_key = str(m_grid[mi])
        fp_key = f"{fp_grid[fi]:.1f}"
        row = table.get(m_key, {})
        val = row.get(fp_key)
        if val is None:
            val = row.get(str(fp_grid[fi]), hbm_read * 0.80)
        return max(1.0, float(val))

    m_clamped = max(float(m_grid[0]), min(float(m_grid[-1]), float(batch_rows)))
    fp_clamped = max(fp_grid[0], min(fp_grid[-1], mat_mb))

    def bracket(val: float, grid: list[float]) -> tuple[int, int, float]:
        if val <= grid[0]:
            return 0, 0, 0.0
        if val >= grid[-1]:
            last = len(grid) - 1
            return last, last, 0.0
        for i in range(len(grid) - 1):
            if grid[i] <= val <= grid[i + 1]:
                lv = math.log2(val)
                l0 = math.log2(grid[i])
                l1 = math.log2(grid[i + 1])
                t = (lv - l0) / max(1e-9, l1 - l0)
                return i, i + 1, t
        last = len(grid) - 1
        return last, last, 0.0

    m0, m1, tm = bracket(m_clamped, [float(x) for x in m_grid])
    f0, f1, tf = bracket(fp_clamped, fp_grid)

    v00 = lookup(m0, f0)
    v01 = lookup(m0, f1)
    v10 = lookup(m1, f0)
    v11 = lookup(m1, f1)
    v0 = v00 * (1.0 - tf) + v01 * tf
    v1 = v10 * (1.0 - tf) + v11 * tf
    bw = v0 * (1.0 - tm) + v1 * tm

    # Smooth physical extrapolation below minimum calibrated footprint using measured s_half_mb
    if mat_mb < fp_grid[0]:
        scale_at_min = fp_grid[0] / (fp_grid[0] + s_half_mb)
        scale_at_mat = mat_mb / (mat_mb + s_half_mb)
        bw *= max(0.35, scale_at_mat / max(1e-6, scale_at_min))

    return max(1.0, bw)


def get_coop_grid_barrier_us(profile: dict[str, Any], num_ctas: int = 128) -> float:
    gb = profile.get("coop_grid_barrier")
    if isinstance(gb, dict):
        key = "grid_barrier_64cta_us" if num_ctas <= 64 else "grid_barrier_128cta_us"
        val = float(gb.get(key, 0.0))
        if val > 0.0:
            return val
    # Fallback for v1 profile
    hbm_lat_us = float(profile["memory"].get("hbm_lat_ns", 260.0)) / 1000.0
    return hbm_lat_us * 12.0


def get_kv_decode_bw_gbps(profile: dict[str, Any], kv_dtype: str) -> float:
    kbw = profile.get("kv_decode_bw")
    dt = kv_dtype.lower().strip()
    if isinstance(kbw, dict):
        if dt.startswith("rotg4") and float(kbw.get("rotg4_k4v4_gbps", 0.0)) > 0.0:
            return float(kbw["rotg4_k4v4_gbps"])
        if (dt.startswith("fp8") or dt == "e4m3") and float(kbw.get("fp8_gbps", 0.0)) > 0.0:
            return float(kbw["fp8_gbps"])
        if float(kbw.get("bf16_gbps", 0.0)) > 0.0:
            return float(kbw["bf16_gbps"])
    hbm_read = float(profile["memory"]["hbm_read_gbps"])
    if dt.startswith("rotg4"):
        return hbm_read * 0.56
    if dt.startswith("fp8") or dt == "e4m3":
        return hbm_read * 0.72
    return hbm_read * 0.85


def kv_bytes_per_token_per_kv_head(kv_dtype: str, head_dim: int) -> float:
    dt = kv_dtype.lower().strip()
    if dt in ("bf16", "fp16", "f16"):
        return 4.0 * head_dim
    if dt in ("fp8", "fp8_e4m3", "e4m3"):
        return 2.0 * head_dim
    if dt == "rotg4:k4v4":
        if head_dim == 128:
            return 144.0
        if head_dim == 256:
            return 272.0
        return 1.125 * head_dim
    if dt == "rotg4:k5v4":
        if head_dim == 128:
            return 160.0
        if head_dim == 256:
            return 304.0
        return 1.25 * head_dim
    raise ValueError(f"Unsupported kv_dtype: {kv_dtype}")


def expected_unique_experts(num_experts: int, top_k: int, batch_rows: int) -> float:
    if num_experts <= 1:
        return 1.0
    p_not_picked = max(0.0, 1.0 - float(top_k) / float(num_experts))
    return float(num_experts) * (1.0 - (p_not_picked ** max(1, batch_rows)))


def _compute_weight_and_flop_breakdown(
    spec: ModelSpec,
    batch_rows: int,
    tp: int,
) -> dict[str, float]:
    """First-principles per-rank weight bytes (sharded vs replicated vs MoE), footprints, and FLOPs."""
    h = float(spec.hidden_size)
    tp_f = float(max(1, tp))
    bpe_body = (spec.bpw / 8.0) * 1.025 if spec.bpw < 16.0 else 2.0
    bpe_head = (spec.head_bits / 8.0) * 1.02 if spec.head_bits < 16.0 else 2.0

    n_attn = spec.num_full_attn_layers + spec.num_swa_layers
    q_dim = float(spec.num_q_heads * spec.head_dim)
    kv_dim = float(spec.num_kv_heads * spec.head_dim)
    gate_mult = 2.0 if spec.has_attn_output_gate else 1.0
    attn_params_per_layer = h * (gate_mult * q_dim + 2.0 * kv_dim + q_dim)
    total_attn_params = n_attn * attn_params_per_layer

    if spec.num_gdn_layers > 0:
        gk = float(spec.gdn_num_k_heads * spec.gdn_k_head_dim)
        gv = float(spec.gdn_num_v_heads * spec.gdn_v_head_dim)
        if spec.gdn_num_householder > 1:
            hh = float(spec.gdn_num_householder)
            gdn_params_per_layer = h * (gk + hh * gk + hh * gv + 2.0 * gv)
        else:
            gdn_params_per_layer = h * (2.0 * gk + 3.0 * gv)
        total_gdn_params = spec.num_gdn_layers * gdn_params_per_layer
    else:
        total_gdn_params = 0.0

    dense_ffn_params = spec.num_dense_ffn_layers * (float(spec.dense_ffn_matrices) * h * float(spec.intermediate_size))

    # Replicated architecture extension params (HyperConnection, PLE proj, QSA/DSA indexer)
    hc_params = 0.0
    if spec.hc_streams > 1 and spec.hc_lowrank > 0:
        stream_width = float(spec.hc_streams) * h
        # 2 blocks per layer (attn_hc + mlp_hc) + 1 global hc_mixer, each has down+up [hc_lowrank, stream_width]
        hc_params = float(2 * spec.num_layers + 1) * 2.0 * float(spec.hc_lowrank) * stream_width
    ple_params = 0.0
    if spec.ple_num_layers > 0 and spec.ple_embed_dim > 0:
        # key_proj [hc_streams*H, ple_embed_dim] + value_proj [H, ple_embed_dim]
        ple_params = float(spec.ple_num_layers) * float(spec.hc_streams + 1) * h * float(spec.ple_embed_dim)
    indexer_params = 0.0
    if spec.indexer_n_heads > 0 and spec.indexer_head_dim > 0 and spec.num_full_attn_layers > 0:
        idx_kv = max(1, spec.indexer_kv_heads)
        indexer_params = float(spec.num_full_attn_layers) * h * float((spec.indexer_n_heads + idx_kv) * spec.indexer_head_dim)

    e_unique = expected_unique_experts(spec.num_experts, spec.num_experts_per_tok, batch_rows) if (spec.num_moe_layers > 0 and spec.num_experts > 1) else 0.0

    if spec.num_moe_layers > 0 and spec.num_experts > 1:
        if spec.expert_latent_dim > 0:
            ld = float(spec.expert_latent_dim)
            eh = float(spec.moe_intermediate_size)
            router_latent_params = float(spec.num_moe_layers) * (h * float(spec.num_experts) + 2.0 * h * ld)
            shared_params = float(spec.num_moe_layers) * float(spec.shared_expert_matrices) * h * float(spec.shared_expert_intermediate_size)
            routed_loaded_params = float(spec.num_moe_layers) * e_unique * float(spec.routed_expert_matrices) * ld * eh
            routed_compute_params = float(spec.num_moe_layers) * float(spec.num_experts_per_tok) * float(spec.routed_expert_matrices) * ld * eh
            analytical_single_expert_mat_bytes = (ld * eh * bpe_body) / tp_f
        else:
            eh = float(spec.moe_intermediate_size)
            router_latent_params = float(spec.num_moe_layers) * (h * float(spec.num_experts))
            shared_params = float(spec.num_moe_layers) * float(spec.shared_expert_matrices) * h * float(spec.shared_expert_intermediate_size)
            routed_loaded_params = float(spec.num_moe_layers) * e_unique * float(spec.routed_expert_matrices) * h * eh
            routed_compute_params = float(spec.num_moe_layers) * float(spec.num_experts_per_tok) * float(spec.routed_expert_matrices) * h * eh
            analytical_single_expert_mat_bytes = (h * eh * bpe_body) / tp_f
    else:
        router_latent_params = 0.0
        shared_params = 0.0
        routed_loaded_params = 0.0
        routed_compute_params = 0.0
        analytical_single_expert_mat_bytes = 0.0

    lm_head_params = float(spec.vocab_size) * h
    head_screen_factor = 0.28 if (spec.has_head_screen and batch_rows <= 16) else 1.0

    ew = spec.exact_weights
    if ew is not None:
        # Exact safetensors header bytes (TP-sharded vs replicated per rank!)
        sharded_non_moe_bytes = (
            float(ew.attention_bytes + ew.gdn_bytes + ew.dense_ffn_bytes + ew.moe_shared_bytes)
            + float(ew.lm_head_bytes) * head_screen_factor
        ) / tp_f
        if ew.moe_routed_total_bytes > 0 and spec.num_experts > 1:
            n_exp = max(1, ew.moe_routed_experts_per_layer or spec.num_experts)
            moe_routed_bytes = (float(ew.moe_routed_total_bytes) * (e_unique / float(n_exp))) / tp_f
        else:
            moe_routed_bytes = 0.0
        replicated_f16_bytes = float(
            ew.hyper_connection_bytes
            + ew.ple_proj_bytes
            + ew.qsa_indexer_bytes
            + ew.moe_router_latent_bytes
            + ew.norm_misc_bytes
        )
        non_moe_mat_bytes = (ew.non_moe_mat_bytes_avg / tp_f) if ew.non_moe_mat_bytes_avg > 0 else (h * max(float(spec.intermediate_size), q_dim) * bpe_body) / tp_f
        single_expert_mat_bytes = (ew.single_expert_mat_bytes_avg / tp_f) if ew.single_expert_mat_bytes_avg > 0 else analytical_single_expert_mat_bytes
    else:
        sharded_non_moe_bytes = (
            (total_attn_params + total_gdn_params + dense_ffn_params + shared_params) * bpe_body
            + lm_head_params * bpe_head * head_screen_factor
        ) / tp_f
        moe_routed_bytes = (routed_loaded_params * bpe_body) / tp_f
        # Replicated F16/BF16 extensions (HyperConnection, PLE proj, QSA indexer, MoE router/latent)
        replicated_f16_bytes = (hc_params + ple_params + indexer_params + router_latent_params) * 2.0
        if spec.intermediate_size > 0 and spec.num_dense_ffn_layers > 0:
            non_moe_mat_bytes = (h * float(spec.intermediate_size) * bpe_body) / tp_f
        elif spec.num_gdn_layers > 0:
            non_moe_mat_bytes = (h * float(max(spec.gdn_num_v_heads * spec.gdn_v_head_dim, q_dim)) * bpe_body) / tp_f
        else:
            non_moe_mat_bytes = (h * q_dim * bpe_body) / tp_f
        single_expert_mat_bytes = analytical_single_expert_mat_bytes

    # Fused MoE kernel matrix footprint: all e_unique active experts execute in fused gate+up and fused down kernels
    if moe_routed_bytes > 0.0 and e_unique > 0.0:
        fused_mult = 1.5 if spec.routed_expert_matrices >= 3 else 1.0
        moe_kernel_mat_bytes = e_unique * fused_mult * max(16384.0, single_expert_mat_bytes)
    else:
        moe_kernel_mat_bytes = non_moe_mat_bytes

    # Representative matrix size for replicated F16 projections (HC / router / PLE)
    if spec.hc_streams > 1 and spec.hc_lowrank > 0:
        replicated_mat_bytes = float(spec.hc_lowrank) * float(spec.hc_streams) * h * 2.0
    elif spec.num_moe_layers > 0:
        replicated_mat_bytes = max(h * float(spec.num_experts) * 2.0, 2.0 * h * float(max(1, spec.expert_latent_dim)) * 2.0)
    else:
        replicated_mat_bytes = max(65536.0, non_moe_mat_bytes)

    total_loaded_bytes = sharded_non_moe_bytes + moe_routed_bytes + replicated_f16_bytes

    sharded_compute_params = (
        total_attn_params + total_gdn_params + dense_ffn_params + shared_params + routed_compute_params + lm_head_params * head_screen_factor
    ) / tp_f
    replicated_compute_params = hc_params + ple_params + indexer_params + router_latent_params
    total_flops = 2.0 * (sharded_compute_params + replicated_compute_params) * float(batch_rows)

    return {
        "sharded_non_moe_bytes": sharded_non_moe_bytes,
        "moe_routed_bytes": moe_routed_bytes,
        "replicated_f16_bytes": replicated_f16_bytes,
        "total_loaded_bytes": total_loaded_bytes,
        "non_moe_mat_bytes": max(65536.0, non_moe_mat_bytes),
        "moe_kernel_mat_bytes": max(65536.0, moe_kernel_mat_bytes),
        "replicated_mat_bytes": max(65536.0, replicated_mat_bytes),
        "total_flops": total_flops,
        "sharded_quant_bytes": sharded_non_moe_bytes + moe_routed_bytes,
        "e_unique": e_unique,
    }


def model_active_weight_bytes_and_flops(
    spec: ModelSpec,
    batch_rows: int,
    tp: int,
) -> tuple[float, float, float]:
    """Compute per-rank active weight bytes (loaded from HBM), total FLOPs, and effective matrix-size efficiency."""
    bd = _compute_weight_and_flop_breakdown(spec, batch_rows, tp)
    s_half_bytes = 1.0 * 1024.0 * 1024.0
    non_moe_eff = max(0.45, min(1.0, bd["non_moe_mat_bytes"] / (bd["non_moe_mat_bytes"] + s_half_bytes)))
    moe_eff = max(0.45, min(1.0, bd["moe_kernel_mat_bytes"] / (bd["moe_kernel_mat_bytes"] + s_half_bytes)))
    rep_eff = max(0.45, min(1.0, bd["replicated_mat_bytes"] / (bd["replicated_mat_bytes"] + s_half_bytes)))
    tot = bd["total_loaded_bytes"]
    if tot > 0.0:
        inv_eff = (
            bd["sharded_non_moe_bytes"] / non_moe_eff
            + bd["moe_routed_bytes"] / moe_eff
            + bd["replicated_f16_bytes"] / rep_eff
        ) / tot
        eff_mat_bw = min(1.0, 1.0 / inv_eff)
    else:
        eff_mat_bw = 1.0
    return tot, bd["total_flops"], eff_mat_bw


def predict_decode_step(
    spec: ModelSpec,
    profile: dict[str, Any],
    *,
    batch_rows: int = 1,
    num_sequences: int | None = None,
    ctx_len: int = 512,
    kv_dtype: str | None = None,
    tp: int | None = None,
    exec_mode: str | None = None,
) -> dict[str, Any]:
    """Predict single forward step latency (ms) for batch_rows tokens across num_sequences at ctx_len."""
    if batch_rows < 1:
        raise ValueError(f"batch_rows must be >= 1, got {batch_rows}")
    eff_tp = tp if tp is not None else spec.tp
    if eff_tp < 1:
        raise ValueError(f"tp must be >= 1, got {eff_tp}")
    if ctx_len < 0:
        raise ValueError(f"ctx_len must be >= 0, got {ctx_len}")
    eff_kv = kv_dtype if kv_dtype is not None else spec.default_kv_dtype
    eff_exec = exec_mode if exec_mode is not None else spec.baseline_exec
    eff_seqs = num_sequences if num_sequences is not None else batch_rows
    if eff_seqs < 1:
        raise ValueError(f"num_sequences must be >= 1, got {eff_seqs}")

    mem = profile["memory"]
    comp = profile["compute"]
    po = profile["pair_overlap"]
    ls = profile["launch_sync"]
    p2p = profile.get("pcie_p2p", {})
    qbw_sec = profile.get("quant_gemv_bw", {})

    hbm_read_gbps = float(mem["hbm_read_gbps"])
    hbm_copy_gbps = float(mem["hbm_copy_gbps"])
    wmma_i8_tops = float(comp["wmma_i8_tops"])
    wmma_bf16_tflops = float(comp["wmma_bf16_tflops"])
    valu_mul24_tops = float(comp.get("valu_int32_mul24_tops", comp["valu_fp32_tflops"]))
    alpha_wmma_hbm = float(po["wmma_hbm"]["alpha"])
    s_half_bytes = max(0.1, float(qbw_sec.get("s_half_mb", 1.0))) * 1024.0 * 1024.0

    bd = _compute_weight_and_flop_breakdown(spec, batch_rows, eff_tp)
    weight_bytes = bd["total_loaded_bytes"]
    matmul_flops = bd["total_flops"]

    # Calibrated quantized GEMV/small-GEMM effective bandwidth at M=1 (pure HBM+unpack floor) and at M
    if spec.bpw < 8.0:
        bw_non_moe_m1 = interp_quant_gemv_bw_gbps(profile, 1, bd["non_moe_mat_bytes"])
        bw_moe_m1 = interp_quant_gemv_bw_gbps(profile, 1, bd["moe_kernel_mat_bytes"])
        bw_non_moe_m = interp_quant_gemv_bw_gbps(profile, batch_rows, bd["non_moe_mat_bytes"])
        bw_moe_m = interp_quant_gemv_bw_gbps(profile, batch_rows, bd["moe_kernel_mat_bytes"])
    else:
        non_moe_sat = bd["non_moe_mat_bytes"] / (bd["non_moe_mat_bytes"] + s_half_bytes)
        moe_sat = bd["moe_kernel_mat_bytes"] / (bd["moe_kernel_mat_bytes"] + s_half_bytes)
        bw_non_moe_m1 = hbm_read_gbps * max(0.45, non_moe_sat)
        bw_moe_m1 = hbm_read_gbps * max(0.45, moe_sat)
        bw_non_moe_m = bw_non_moe_m1
        bw_moe_m = bw_moe_m1

    # Replicated F16/BF16 weights (HC, PLE, router, indexer) read at raw HBM * footprint saturation
    rep_sat = max(0.45, bd["replicated_mat_bytes"] / (bd["replicated_mat_bytes"] + s_half_bytes))
    bw_rep = hbm_read_gbps * rep_sat
    t_rep_hbm_ms = (bd["replicated_f16_bytes"] / 1e9) / max(1.0, bw_rep) * 1e3

    t_weight_hbm_m1_ms = (
        (bd["sharded_non_moe_bytes"] / 1e9) / max(1.0, bw_non_moe_m1) * 1e3
        + (bd["moe_routed_bytes"] / 1e9) / max(1.0, bw_moe_m1) * 1e3
        + t_rep_hbm_ms
    )
    t_weight_measured_m_ms = (
        (bd["sharded_non_moe_bytes"] / 1e9) / max(1.0, bw_non_moe_m) * 1e3
        + (bd["moe_routed_bytes"] / 1e9) / max(1.0, bw_moe_m) * 1e3
        + t_rep_hbm_ms
    )

    # Roofline compute floor:
    # For quantized EXL3-INT8 decode (bpw < 8), small-batch decode GEMM (M <= 32) is bounded by
    # RDNA4's VALU dequant + Hadamard + LDS staging pipeline (calibrated valu_fp32_tflops & wmma_lds.alpha),
    # whereas unquantized BF16/FP16 uses direct WMMA (wmma_bf16_tflops & wmma_hbm.alpha).
    alpha_wmma_lds = float(po.get("wmma_lds", {}).get("alpha", 0.48))
    if spec.bpw < 8.0:
        eff_decode_tflops = float(comp["valu_fp32_tflops"])
        t_matmul_comp_ms = (matmul_flops / 1e12) / max(1.0, eff_decode_tflops) * 1e3
        overlap_alpha = alpha_wmma_lds
    else:
        eff_decode_tflops = wmma_bf16_tflops * 0.70
        tile_util = min(1.0, (batch_rows + 3.0) / 16.0)
        t_matmul_comp_ms = (matmul_flops / 1e12) / max(1.0, eff_decode_tflops * tile_util) * 1e3
        overlap_alpha = alpha_wmma_hbm

    t_roofline_ms = (
        max(t_weight_hbm_m1_ms, t_matmul_comp_ms)
        + (1.0 - overlap_alpha) * min(t_weight_hbm_m1_ms, t_matmul_comp_ms)
    )
    if batch_rows <= 32 and spec.bpw < 8.0:
        t_weights_ms = max(t_weight_measured_m_ms, t_roofline_ms)
    else:
        t_weights_ms = t_roofline_ms

    # Per-layer structural sub-op phase latency (calibrated grid_barrier + graph_per_node on R9700!)
    grid_bar_us = get_coop_grid_barrier_us(profile, 128)
    graph_node_us = float(ls["hip_graph_per_node_us"])
    per_phase_us = grid_bar_us + graph_node_us
    n_l = float(max(1, spec.num_layers))
    gdn_frac = float(spec.num_gdn_layers) / n_l
    moe_frac = float(spec.num_moe_layers) / n_l
    # Structural sub-ops per layer: 8 base (norms/QKV/attn/O/FFN) + 2 GDN + 5 MoE + 6 HyperConnection (lowrank)
    phases_per_layer = 8.0 + 2.0 * gdn_frac + 5.0 * moe_frac
    if spec.hc_streams > 1 and spec.hc_lowrank > 0:
        phases_per_layer += 6.0
    batch_sync_scale = 1.0 + 0.04 * math.log2(max(1, batch_rows))
    per_layer_sync_us = phases_per_layer * per_phase_us * batch_sync_scale
    t_layer_fixed_ms = (float(spec.num_layers) * per_layer_sync_us) / 1e3

    # GDN / GDP recurrent state traffic (FP32 R+W once per active sequence per GDN layer)
    if spec.num_gdn_layers > 0:
        gdn_state_bytes_per_seq = (
            spec.num_gdn_layers
            * (float(spec.gdn_num_v_heads) / float(max(1, eff_tp)))
            * float(spec.gdn_k_head_dim * spec.gdn_v_head_dim)
            * 8.0
        )
        # Multi-token verify streams k+1 rows through the same resident state (tiny compute per extra row)
        extra_verify_rows = max(0, batch_rows - eff_seqs)
        t_gdn_ms = (gdn_state_bytes_per_seq * float(eff_seqs) / 1e9) / max(1.0, hbm_copy_gbps) * 1e3
        if extra_verify_rows > 0:
            t_gdn_ms += (gdn_state_bytes_per_seq * 0.12 * float(extra_verify_rows) / 1e9) / max(1.0, hbm_copy_gbps) * 1e3
    else:
        t_gdn_ms = 0.0

    # KV cache traffic (Full Attention + SWA + DSA) — uses calibrated R9700 kv_decode_bw!
    bpt_head = kv_bytes_per_token_per_kv_head(eff_kv, spec.head_dim)
    kv_heads_rank = max(1.0, float(spec.num_kv_heads) / float(max(1, eff_tp)))
    full_ctx = min(ctx_len, spec.dsa_topk) if spec.dsa_topk > 0 else ctx_len
    swa_ctx = min(ctx_len, spec.sliding_window) if spec.sliding_window > 0 else 0
    kv_bytes_per_seq = kv_heads_rank * bpt_head * (
        spec.num_full_attn_layers * full_ctx + spec.num_swa_layers * swa_ctx
    )
    kv_bw_gbps = get_kv_decode_bw_gbps(profile, eff_kv)
    # Independent sequences each read distinct KV pages; draft tokens of the SAME sequence share KV pages
    kv_total_bytes = kv_bytes_per_seq * float(eff_seqs)
    t_kv_hbm_ms = (kv_total_bytes / 1e9) / max(1.0, kv_bw_gbps) * 1e3
    # Extra query rows per sequence add modest attention dot-product compute on shared KV
    extra_q_per_seq = max(0.0, (float(batch_rows) / float(max(1, eff_seqs))) - 1.0)
    if extra_q_per_seq > 0.0:
        q_rank = float(spec.num_q_heads) / float(max(1, eff_tp))
        attn_extra_flops = 4.0 * q_rank * float(spec.head_dim) * float(eff_seqs) * extra_q_per_seq * (
            spec.num_full_attn_layers * full_ctx + spec.num_swa_layers * swa_ctx
        )
        t_kv_extra_comp_ms = (attn_extra_flops / 1e12) / max(1.0, wmma_bf16_tflops * 0.40) * 1e3
    else:
        t_kv_extra_comp_ms = 0.0
    n_attn_layers = spec.num_full_attn_layers + spec.num_swa_layers
    t_kv_fixed_ms = n_attn_layers * (grid_bar_us * (1.2 if ctx_len <= 2048 else 2.0)) / 1e3
    t_kv_ms = max(t_kv_hbm_ms, t_kv_extra_comp_ms) + t_kv_fixed_ms

    # Activation / RMSNorm / residual HBM traffic (scaled by hc_streams for HyperConnection / wide residual)
    act_bytes = float(spec.num_layers) * float(spec.hidden_size * spec.hc_streams) * 2.0 * 10.0 * float(batch_rows)
    t_act_ms = (act_bytes / 1e9) / max(1.0, hbm_copy_gbps) * 1e3 + t_layer_fixed_ms

    # PCIe P2P AllReduce communication for TP > 1
    if eff_tp > 1:
        n_ar = spec.allreduce_ops_per_step if spec.allreduce_ops_per_step > 0 else 2 * spec.num_layers
        if eff_tp == 2:
            p2p_bw = float(p2p.get("same_switch_p2p_bw_gbps", 24.5))
            p2p_lat = float(p2p.get("same_switch_oneway_lat_us", 2.4))
            sync_oh = float(p2p.get("allreduce_oneshot_sync_overhead_us", 4.2))
            hops = 1.0
        else:
            p2p_bw = float(p2p.get("cross_switch_p2p_bw_gbps", 18.0))
            p2p_lat = float(p2p.get("cross_switch_oneway_lat_us", 5.5))
            sync_oh = float(p2p.get("allreduce_oneshot_sync_overhead_us", 4.2)) * 1.5
            hops = 1.5
        payload_bytes = float(batch_rows * spec.hidden_size * 2)
        per_ar_us = sync_oh + p2p_lat * hops + (payload_bytes / (p2p_bw * 1e9)) * 1e6 * (eff_tp - 1)
        t_p2p_ms = (n_ar * per_ar_us) / 1e3
    else:
        t_p2p_ms = 0.0

    # Launch / Graph / Host-sync overhead
    empty_launch_us = float(ls["empty_launch_us"])
    sync_rt_us = float(ls["stream_sync_roundtrip_us"])
    graph_node_us = float(ls["hip_graph_per_node_us"])
    graph_1_us = float(ls.get("hip_graph_1node_sync_us", sync_rt_us))
    coop_async_us = float(ls.get("coop_launch_async_us", empty_launch_us * 1.4))

    if eff_exec == "persistent_mk":
        n_launches = 8.0
        t_overhead_ms = (coop_async_us + n_launches * empty_launch_us + sync_rt_us) / 1e3
    elif eff_exec == "hip_graph_noncoop":
        n_nodes = float(spec.num_layers) * 18.0
        t_overhead_ms = (graph_1_us + n_nodes * graph_node_us * 0.45) / 1e3
    elif eff_exec == "gpu_mcu":
        t_overhead_ms = (coop_async_us + 8.0) / 1e3
    else:
        n_nodes = float(spec.num_layers) * 14.0
        t_overhead_ms = (sync_rt_us + n_nodes * empty_launch_us * 0.55) / 1e3

    t_floor_ms = t_weights_ms + t_gdn_ms + t_kv_ms + t_act_ms + t_p2p_ms
    t_total_ms = t_floor_ms + t_overhead_ms
    tok_per_s = (float(batch_rows) / (t_total_ms / 1e3)) if t_total_ms > 0 else 0.0

    return {
        "batch_rows": batch_rows,
        "num_sequences": eff_seqs,
        "ctx_len": ctx_len,
        "kv_dtype": eff_kv,
        "tp": eff_tp,
        "exec_mode": eff_exec,
        "weight_source": "exact_safetensors" if spec.exact_weights is not None else "analytical_config",
        "active_weight_gb_per_rank": round(weight_bytes / 1e9, 4),
        "replicated_f16_gb_per_rank": round(bd["replicated_f16_bytes"] / 1e9, 4),
        "moe_kernel_footprint_mb": round(bd["moe_kernel_mat_bytes"] / (1024.0 * 1024.0), 3),
        "kv_traffic_gb_per_rank": round(kv_total_bytes / 1e9, 4),
        "t_weights_ms": round(t_weights_ms, 4),
        "t_weight_hbm_ms": round(t_weight_hbm_m1_ms, 4),
        "t_matmul_comp_ms": round(t_matmul_comp_ms, 4),
        "t_gdn_ms": round(t_gdn_ms, 4),
        "t_kv_ms": round(t_kv_ms, 4),
        "t_act_ms": round(t_act_ms, 4),
        "t_p2p_ms": round(t_p2p_ms, 4),
        "t_floor_ms": round(t_floor_ms, 4),
        "t_overhead_ms": round(t_overhead_ms, 4),
        "t_total_ms": round(t_total_ms, 4),
        "tok_per_s": round(tok_per_s, 2),
        "tok_per_s_per_user": round(tok_per_s / float(batch_rows), 2),
    }


def predict_prefill(
    spec: ModelSpec,
    profile: dict[str, Any],
    *,
    prompt_len: int = 2048,
    chunk_size: int = 2048,
    kv_dtype: str | None = None,
    tp: int | None = None,
) -> dict[str, Any]:
    eff_tp = tp if tp is not None else spec.tp
    eff_kv = kv_dtype if kv_dtype is not None else spec.default_kv_dtype
    comp = profile["compute"]
    mem = profile["memory"]

    wmma_i8_tops = float(comp["wmma_i8_tops"])
    wmma_bf16_tflops = float(comp["wmma_bf16_tflops"])
    hbm_read_gbps = float(mem["hbm_read_gbps"])

    n_chunks = max(1, math.ceil(prompt_len / float(chunk_size)))
    eff_chunk = min(prompt_len, chunk_size)
    weight_bytes, linear_flops, _ = model_active_weight_bytes_and_flops(spec, eff_chunk, eff_tp)

    eff_linear_tflops = (wmma_i8_tops * 0.58) if spec.bpw < 8.0 else (wmma_bf16_tflops * 0.65)
    t_linear_comp_ms = (linear_flops / 1e12) / max(1.0, eff_linear_tflops) * 1e3
    t_linear_mem_ms = (weight_bytes / 1e9) / max(1.0, hbm_read_gbps) * 1e3
    exl3_prefill_oh = 1.35 if spec.bpw < 8.0 else 1.08
    t_linear_chunk_ms = max(t_linear_comp_ms * exl3_prefill_oh, t_linear_mem_ms)

    total_attn_ms = 0.0
    eff_attn_tflops = wmma_bf16_tflops * 0.50
    for ci in range(n_chunks):
        pos_end = min(prompt_len, (ci + 1) * eff_chunk)
        full_avg = pos_end * 0.5
        swa_avg = min(full_avg, float(spec.sliding_window)) if spec.sliding_window > 0 else 0.0
        q_rank = float(spec.num_q_heads) / float(max(1, eff_tp))
        attn_flops = 4.0 * q_rank * float(spec.head_dim) * float(eff_chunk) * (
            spec.num_full_attn_layers * full_avg + spec.num_swa_layers * swa_avg
        )
        total_attn_ms += (attn_flops / 1e12) / max(1.0, eff_attn_tflops) * 1e3

    ttft_ms = n_chunks * t_linear_chunk_ms + total_attn_ms
    prefill_tps = (float(prompt_len) / (ttft_ms / 1e3)) if ttft_ms > 0 else 0.0
    return {
        "prompt_len": prompt_len,
        "chunk_size": eff_chunk,
        "kv_dtype": eff_kv,
        "tp": eff_tp,
        "ttft_ms": round(ttft_ms, 2),
        "prefill_tok_per_s": round(prefill_tps, 2),
    }


def predict_long_context_curve(
    spec: ModelSpec,
    profile: dict[str, Any],
    *,
    ctx_lengths: list[int] | None = None,
    kv_dtype: str | None = None,
    tp: int | None = None,
) -> list[dict[str, Any]]:
    lengths = ctx_lengths or [512, 16384, 65536, 131072]
    rows: list[dict[str, Any]] = []
    base_tps = 0.0
    for ctx in lengths:
        step = predict_decode_step(spec, profile, batch_rows=1, ctx_len=ctx, kv_dtype=kv_dtype, tp=tp)
        if base_tps == 0.0:
            base_tps = step["tok_per_s"]
        retention_pct = (step["tok_per_s"] / base_tps * 100.0) if base_tps > 0 else 0.0
        rows.append({
            "ctx_len": ctx,
            "tok_per_s": step["tok_per_s"],
            "retention_pct": round(retention_pct, 2),
            "t_total_ms": step["t_total_ms"],
            "t_kv_ms": step["t_kv_ms"],
            "kv_traffic_gb": step["kv_traffic_gb_per_rank"],
        })
    return rows


def predict_gpu_mcu_ceiling(
    spec: ModelSpec,
    profile: dict[str, Any],
    *,
    ctx_len: int = 512,
    kv_dtype: str | None = None,
    tp: int | None = None,
) -> dict[str, Any]:
    """Predict the physical upper bound (+Delta%) of GPU-MCU for AR and Speculative modes."""
    ls = profile["launch_sync"]
    empty_us = float(ls["empty_launch_us"])
    sync_us = float(ls["stream_sync_roundtrip_us"])
    graph_node_us = float(ls["hip_graph_per_node_us"])

    ar_base = predict_decode_step(
        spec, profile, batch_rows=1, ctx_len=ctx_len, kv_dtype=kv_dtype, tp=tp, exec_mode=spec.baseline_exec
    )
    t_floor = ar_base["t_floor_ms"]
    t_base = ar_base["t_total_ms"]
    drafter_hbm_ms = (spec.drafter_weight_bytes / 1e9) / float(profile["memory"]["hbm_read_gbps"]) * 1e3

    if spec.baseline_exec == "eager_graph":
        ar_saved_ms = max(0.0, ar_base["t_overhead_ms"] - 0.015)
        spec_saved_ms = (sync_us * 2.0 + float(spec.num_layers) * 14.0 * empty_us * 0.75) / 1e3
        spec_round_ms = t_floor * 1.18 + spec_saved_ms + drafter_hbm_ms
        notes = "Small active-weight floor + high launch/sync share -> GPU-MCU has high physical leverage."
    elif spec.baseline_exec == "persistent_mk":
        ar_saved_ms = (sync_us + 6.0 * empty_us) / 1e3
        if spec.spec_eager_baseline:
            # AR uses persistent MK (small remaining AR ceiling), while MTP/Sampling breaks graph -> high spec/sampling MCU leverage
            spec_saved_ms = (sync_us * 2.5 + float(spec.num_layers) * 14.0 * empty_us * 0.75) / 1e3
            spec_round_ms = t_floor * 1.18 + spec_saved_ms + drafter_hbm_ms
            notes = "AR already uses persistent MK (small AR ceiling), but MTP/Sampling breaks graph capture -> high speculative/sampling MCU leverage."
        else:
            spec_saved_ms = (sync_us * 2.5 + 35.0 * empty_us) / 1e3
            spec_round_ms = t_floor * 1.25 + spec_saved_ms + drafter_hbm_ms
            notes = "Persistent MK already eliminates intra-layer launches; MCU ceiling is bounded by remaining host sync + tail dispatch vs HBM/P2P floor."
    else:
        n_nodes = float(spec.num_layers) * 18.0
        fsm_penalty_us = n_nodes * max(0.05, graph_node_us * 0.18)
        ar_saved_ms = (sync_us - fsm_penalty_us) / 1e3
        spec_saved_ms = (sync_us * 2.0 + n_nodes * empty_us * 0.08) / 1e3
        spec_round_ms = t_floor * 1.25 + spec_saved_ms
        notes = "Non-cooperative MCU wrapping existing HIP Graph trades host sync against per-node FSM dispatch overhead (near-zero/negative on Greedy AR, positive on Sampling)."

    ar_ceiling_ms = max(t_floor, t_base - ar_saved_ms)
    ar_ceiling_pct = ((t_base / ar_ceiling_ms) - 1.0) * 100.0 if ar_ceiling_ms > 0 else 0.0

    spec_ceiling_ms = max(0.1, spec_round_ms - spec_saved_ms)
    spec_ceiling_pct = ((spec_round_ms / spec_ceiling_ms) - 1.0) * 100.0

    max_gain = max(ar_ceiling_pct, spec_ceiling_pct)
    if max_gain >= 10.0:
        roi_verdict = "HIGH_ROI"
    elif max_gain >= 3.0:
        roi_verdict = "MODERATE_ROI"
    else:
        roi_verdict = "LOW_ROI"

    return {
        "model": spec.name,
        "baseline_exec": spec.baseline_exec,
        "ar_base_ms": round(t_base, 3),
        "ar_floor_ms": round(t_floor, 3),
        "ar_floor_share_pct": round(100.0 * t_floor / max(1e-6, t_base), 2),
        "ar_mcu_saved_ms": round(ar_saved_ms, 3),
        "ar_mcu_ceiling_delta_pct": round(ar_ceiling_pct, 2),
        "spec_mcu_saved_ms": round(spec_saved_ms, 3),
        "spec_mcu_ceiling_delta_pct": round(spec_ceiling_pct, 2),
        "roi_verdict": roi_verdict,
        "notes": notes,
    }


def _expected_emitted_tokens(accept_rate: float, k: int) -> float:
    p = max(0.0, min(0.98, accept_rate))
    if p < 1e-6:
        return 1.0
    return (1.0 - (p ** (k + 1))) / (1.0 - p)


def predict_verify_budget(
    spec: ModelSpec,
    profile: dict[str, Any],
    *,
    ctx_len: int = 512,
    kv_dtype: str | None = None,
    tp: int | None = None,
    concurrencies: list[int] | None = None,
    accept_rate: float | None = None,
    session_pool_slots: int | None = -1,
    candidate_budget: int | None = None,
) -> dict[str, Any]:
    """Predict optimal VerifyBudget B* and AR crossover concurrency c*, plus mixed-batch split cliffs."""
    cs = concurrencies or [1, 2, 4, 6, 8, 9, 10, 12, 14, 15, 16, 20]
    p_acc = accept_rate if accept_rate is not None else spec.expected_token_accept_rate
    if not math.isfinite(p_acc) or not (0.0 <= p_acc <= 1.0):
        raise ValueError(f"accept_rate must be finite and in [0.0, 1.0], got {p_acc}")
    pool_slots = spec.session_pool_slots if session_pool_slots == -1 else session_pool_slots
    if pool_slots is not None and pool_slots < 0:
        raise ValueError(f"session_pool_slots must be >= 0 (or -1 for default), got {pool_slots}")
    k_min_rows = spec.drafter_min_rows
    k_default = spec.drafter_default_k
    hbm_read_gbps = float(profile["memory"]["hbm_read_gbps"])
    ls = profile["launch_sync"]

    def adaptive_k(c: int) -> int:
        if spec.spec_mode == "mtp":
            return min(k_default, 2 if c <= 8 else 1)
        if c <= 1:
            return k_default
        if c <= 2:
            return min(k_default, 7)
        if c <= 4:
            return min(k_default, 5)
        return max(k_min_rows - 1, min(k_default, 3))

    def drafter_ms(c: int, k: int) -> float:
        if spec.drafter_weight_bytes <= 0:
            return 0.4 + 0.05 * c
        eff_tp = tp if tp is not None else spec.tp
        if spec.spec_mode == "mtp":
            # MTP runs k sequential 1-layer steps; active MoE experts scale with coupon collector if MTP is MoE
            wt_bytes = spec.drafter_weight_bytes
            ew = spec.exact_weights
            if ew is not None and ew.mtp_moe_routed_bytes > 0 and ew.mtp_moe_experts > 0:
                e_u = expected_unique_experts(ew.mtp_moe_experts, spec.num_experts_per_tok, c)
                wt_bytes = float(ew.mtp_non_moe_bytes) + float(ew.mtp_moe_routed_bytes) * (e_u / float(ew.mtp_moe_experts))
            bw = interp_quant_gemv_bw_gbps(profile, c, max(0.5e6, wt_bytes / (float(max(1, eff_tp)) * 8.0)))
            per_step_ms = (wt_bytes / float(max(1, eff_tp)) / 1e9) / max(1.0, bw) * 1e3
            return k * (per_step_ms + float(ls["stream_sync_roundtrip_us"]) * 0.5 / 1e3 + 0.05)
        eff_rows = c * (k + 1)
        # DFlash-2 runs a single parallel forward pass of block_size=(k+1) rows per session
        d_mat_bytes = max(1.0e6, spec.drafter_weight_bytes / max(1.0, float(max(1, spec.drafter_layers)) * 7.0))
        bw_d = interp_quant_gemv_bw_gbps(profile, min(eff_rows, 32), d_mat_bytes)
        bw_ms = (spec.drafter_weight_bytes / 1e9) / max(1.0, bw_d) * 1e3
        # Compute scaling when eff_rows > 32
        extra_comp = max(1.0, eff_rows / 24.0) if eff_rows > 24 else (1.0 + 0.008 * eff_rows)
        return bw_ms * extra_comp + (float(ls["stream_sync_roundtrip_us"]) * 1.5 + 120.0 * c) / 1e3

    rows_table: list[dict[str, Any]] = []
    crossover_c: int | None = None
    split_cliff_cs: list[int] = []

    for c in cs:
        ar = predict_decode_step(spec, profile, batch_rows=c, num_sequences=c, ctx_len=ctx_len, kv_dtype=kv_dtype, tp=tp)
        ar_tps = ar["tok_per_s"]

        k = adaptive_k(c)
        emit = _expected_emitted_tokens(p_acc, k)
        m_rows = c * (k + 1)

        if pool_slots is not None and pool_slots > 0 and c > pool_slots:
            c_spec = pool_slots
            c_ar = c - pool_slots
            v_spec = predict_decode_step(
                spec, profile, batch_rows=c_spec * (k + 1), num_sequences=c_spec, ctx_len=ctx_len, kv_dtype=kv_dtype, tp=tp
            )
            v_ar = predict_decode_step(
                spec, profile, batch_rows=c_ar, num_sequences=c_ar, ctx_len=ctx_len, kv_dtype=kv_dtype, tp=tp
            )
            d_ms = drafter_ms(c_spec, k)
            round_ms = d_ms + v_spec["t_total_ms"] + v_ar["t_total_ms"]
            tot_emit = c_spec * emit + c_ar * 1.0
            spec_tps = tot_emit / (round_ms / 1e3)
            mixed_split = True
        elif pool_slots == 0:
            spec_tps = ar_tps
            mixed_split = False
        else:
            v_step = predict_decode_step(
                spec, profile, batch_rows=m_rows, num_sequences=c, ctx_len=ctx_len, kv_dtype=kv_dtype, tp=tp
            )
            d_ms = drafter_ms(c, k)
            commit_ms = (float(ls["stream_sync_roundtrip_us"]) * 2.0 + 18.0 * c) / 1e3
            round_ms = d_ms + v_step["t_total_ms"] + commit_ms
            spec_tps = (c * emit) / (round_ms / 1e3)
            mixed_split = False

        spec_vs_ar_pct = ((spec_tps / ar_tps) - 1.0) * 100.0 if ar_tps > 0 else 0.0
        if mixed_split and spec_tps < ar_tps:
            split_cliff_cs.append(c)
        if crossover_c is None and spec_tps < ar_tps:
            crossover_c = c

        rows_table.append({
            "c": c,
            "k": k,
            "verify_rows_m": m_rows,
            "expected_emit": round(emit, 3),
            "ar_tps": round(ar_tps, 2),
            "spec_tps": round(spec_tps, 2),
            "spec_vs_ar_pct": round(spec_vs_ar_pct, 2),
            "mixed_batch_split": mixed_split,
            "winner": "SPEC" if spec_tps >= ar_tps else "AR",
        })

    max_winning_c = 0
    for r in rows_table:
        if r["winner"] == "SPEC":
            max_winning_c = r["c"]
        else:
            break

    if pool_slots is not None:
        eff_max_c = min(max_winning_c, pool_slots)
    else:
        eff_max_c = max_winning_c
    optimal_budget = eff_max_c * k_min_rows

    warnings: list[str] = []
    if pool_slots is not None and candidate_budget is not None and candidate_budget > pool_slots * k_min_rows:
        cliff_lo = pool_slots + 1
        cliff_hi = candidate_budget // k_min_rows
        warnings.append(
            f"MIXED_BATCH_SPLIT_CLIFF: candidate budget B={candidate_budget} exceeds session_pool_slots*min_rows="
            f"{pool_slots * k_min_rows} (slots={pool_slots}); c={cliff_lo}..{cliff_hi} triggers 2-pass mixed-batch split cliff!"
        )
    elif split_cliff_cs:
        warnings.append(
            f"MIXED_BATCH_SPLIT_CLIFF: session_pool_slots={pool_slots} causes mixed-batch split cliff at c={split_cliff_cs}"
        )

    return {
        "model": spec.name,
        "spec_mode": spec.spec_mode,
        "min_rows_per_session": k_min_rows,
        "session_pool_slots": pool_slots,
        "accept_rate": p_acc,
        "max_spec_winning_c": max_winning_c,
        "crossover_c": crossover_c,
        "optimal_verify_budget_B": optimal_budget,
        "warnings": warnings,
        "curve": rows_table,
    }


def evaluate_model(
    spec: ModelSpec,
    profile: dict[str, Any],
    *,
    ctx_lengths: list[int] | None = None,
    concurrencies: list[int] | None = None,
    kv_dtype: str | None = None,
    tp: int | None = None,
    session_pool_slots: int | None = -1,
    candidate_budget: int | None = None,
) -> dict[str, Any]:
    ar_c1 = predict_decode_step(spec, profile, batch_rows=1, ctx_len=512, kv_dtype=kv_dtype, tp=tp)
    ar_curve = [
        predict_decode_step(spec, profile, batch_rows=c, ctx_len=512, kv_dtype=kv_dtype, tp=tp)
        for c in (concurrencies or [1, 2, 4, 8, 12, 16, 20, 32])
    ]
    prefill_2k = predict_prefill(spec, profile, prompt_len=2048, kv_dtype=kv_dtype, tp=tp)
    prefill_16k = predict_prefill(spec, profile, prompt_len=16384, kv_dtype=kv_dtype, tp=tp)
    long_ctx = predict_long_context_curve(spec, profile, ctx_lengths=ctx_lengths, kv_dtype=kv_dtype, tp=tp)
    mcu = predict_gpu_mcu_ceiling(spec, profile, ctx_len=512, kv_dtype=kv_dtype, tp=tp)
    vb = predict_verify_budget(
        spec,
        profile,
        ctx_len=512,
        kv_dtype=kv_dtype,
        tp=tp,
        concurrencies=concurrencies,
        session_pool_slots=session_pool_slots,
        candidate_budget=candidate_budget,
    )
    return {
        "model_spec": asdict(spec),
        "profile_provenance": profile.get("provenance", "unknown"),
        "ar_c1": ar_c1,
        "ar_concurrency_curve": ar_curve,
        "prefill": {"pp2048": prefill_2k, "pp16384": prefill_16k},
        "long_context": long_ctx,
        "gpu_mcu_ceiling": mcu,
        "verify_budget": vb,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="HeteroSim Fast Oracle style RDNA4 ROI / VerifyBudget / GPU-MCU Ceiling / Long-Context predictor"
    )
    ap.add_argument("--profile", type=Path, default=None, help="Hardware calibration JSON (default r9700_gfx1201.json)")
    ap.add_argument("--preset", choices=sorted(PRESET_MODELS), default=None, help="Built-in shelf model preset")
    ap.add_argument("--config", type=Path, default=None, help="Path to HuggingFace config.json")
    ap.add_argument("--model-dir", type=Path, default=None, help="Local model directory (reads ONLY safetensors JSON headers + config.json)")
    ap.add_argument("--drafter-dir", type=Path, default=None, help="Optional standalone DFlash-2 drafter directory (headers only)")
    ap.add_argument("--all-presets", action="store_true", help="Evaluate all 6 built-in shelf presets")
    ap.add_argument("--tp", type=int, default=None, help="Override TP degree (1, 2, 4)")
    ap.add_argument("--bpw", type=float, default=None, help="Override weight bits-per-weight")
    ap.add_argument("--kv-dtype", default=None, help="Override KV dtype (bf16, fp8, rotg4:k4v4, rotg4:k5v4)")
    ap.add_argument("--session-pool-slots", type=int, default=-1, help="Override DFlash2 session pool slots")
    ap.add_argument("--candidate-budget", type=int, default=None, help="Check a candidate VerifyBudget for cliff warnings")
    ap.add_argument("--json", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        if args.tp is not None and args.tp < 1:
            raise ValueError(f"--tp must be >= 1, got {args.tp}")
        if args.bpw is not None and (not math.isfinite(args.bpw) or args.bpw <= 0.0):
            raise ValueError(f"--bpw must be finite and > 0, got {args.bpw}")

        profile = load_hw_profile(args.profile)

        specs: list[ModelSpec] = []
        if args.all_presets:
            specs = [PRESET_MODELS[k] for k in sorted(PRESET_MODELS)]
        elif args.model_dir is not None:
            specs = [
                load_model_spec_from_model_dir(
                    args.model_dir,
                    drafter_dir=args.drafter_dir,
                    tp=args.tp or 1,
                    bpw_override=args.bpw,
                )
            ]
        elif args.preset is not None:
            specs = [PRESET_MODELS[args.preset]]
        elif args.config is not None:
            specs = [load_model_spec_from_config(args.config, tp=args.tp or 1, bpw_override=args.bpw)]
        else:
            ap.error("Specify --preset, --config, --model-dir, or --all-presets")

        results = [
            evaluate_model(
                s,
                profile,
                kv_dtype=args.kv_dtype,
                tp=args.tp,
                session_pool_slots=args.session_pool_slots,
                candidate_budget=args.candidate_budget,
            )
            for s in specs
        ]
    except (ValueError, FileNotFoundError, json.JSONDecodeError, KeyError, OSError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    if args.json:
        out = results[0] if len(results) == 1 and not args.all_presets else {"results": results}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    for r in results:
        s = r["model_spec"]
        c1 = r["ar_c1"]
        mcu = r["gpu_mcu_ceiling"]
        vb = r["verify_budget"]
        src_tag = "safetensors-hdr" if s.get("exact_weights") else "analytical"
        print(f"=== {s['name']} (TP={c1['tp']}, KV={c1['kv_dtype']}, bpw={s['bpw']}, src={src_tag}) ===")
        print(
            f"  AR c=1: {c1['tok_per_s']:.2f} tok/s ({c1['t_total_ms']:.2f} ms = "
            f"wt {c1['t_weights_ms']:.2f} + gdn {c1['t_gdn_ms']:.2f} + kv {c1['t_kv_ms']:.2f} "
            f"+ p2p {c1['t_p2p_ms']:.2f} + oh {c1['t_overhead_ms']:.2f} ms, active_wt={c1['active_weight_gb_per_rank']:.2f} GB, rep_f16={c1['replicated_f16_gb_per_rank']:.2f} GB)"
        )
        print(
            f"  Prefill: pp2048={r['prefill']['pp2048']['prefill_tok_per_s']:.0f} tok/s, "
            f"pp16384={r['prefill']['pp16384']['prefill_tok_per_s']:.0f} tok/s"
        )
        lctx = ", ".join(
            f"{x['ctx_len']//1024 if x['ctx_len']>=1024 else x['ctx_len']}{'K' if x['ctx_len']>=1024 else ''}:{x['tok_per_s']:.1f}({x['retention_pct']:.1f}%)"
            for x in r["long_context"]
        )
        print(f"  LongCtx AR: {lctx}")
        print(
            f"  GPU-MCU Ceiling: AR {mcu['ar_mcu_ceiling_delta_pct']:+.2f}%, "
            f"Spec {mcu['spec_mcu_ceiling_delta_pct']:+.2f}% -> {mcu['roi_verdict']} "
            f"(floor={mcu['ar_floor_share_pct']:.1f}%)"
        )
        print(
            f"  VerifyBudget: B*={vb['optimal_verify_budget_B']} "
            f"(max_spec_c={vb['max_spec_winning_c']}, crossover_c={vb['crossover_c']}, slots={vb['session_pool_slots']})"
        )
        for w in vb["warnings"]:
            print(f"  !! WARNING: {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
