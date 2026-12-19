#!/usr/bin/env python3
"""Shelf Server: OpenAI Chat Completions adapter over aiohttp.

    ./build/shelf-server --model-dir /path/to/model --port 8123

The server speaks an explicit subset of the OpenAI Chat Completions API and
drives ``shelf-compute --serve-stdio`` directly over JSONL. HTTP itself is
served here; there is no external frontend and no constrained decoding.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

from aiohttp import web

_HERE = Path(__file__).resolve().parent


def _bootstrap_paths() -> None:
    staged = _HERE / "shelf-server-lib"
    candidates = [
        _HERE.parent / "common",
        _HERE,
        staged / "common",
        staged,
    ]
    override = os.environ.get("SHELF_SERVER_LIB")
    if override:
        candidates.append(Path(override).resolve())
    for root in candidates:
        if root.is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))


_bootstrap_paths()

from shelf_chat import codec  # noqa: E402
from shelf_chat import inkling2  # noqa: E402
from shelf_chat import tekken  # noqa: E402

from serverlib import anthropic_protocol, openai_protocol, responses_protocol  # noqa: E402
from serverlib.anthropic_service import stream_anthropic_message  # noqa: E402
from serverlib.vision_encoder import (  # noqa: E402
    Qwen4VisionEncoder,
    detect_vision_config,
    require_vision_dependencies,
)
from serverlib.chat_service import ChatService, StreamDone, cleanup_mm_payload  # noqa: E402
from serverlib.responses_service import stream_response  # noqa: E402
from serverlib.systemone_protocol import SystemOneProtocolError  # noqa: E402
from serverlib.systemone_service import SystemOneService  # noqa: E402
from serverlib.compute_client import (
    AsyncComputeClient,
    ComputeError,
    ComputeUnavailableError,
)
from serverlib.replica_router import ReplicaRouter
from serverlib.openai_protocol import (
    DEFAULT_ANSWER_RESERVE_TOKENS,
    DEFAULT_REASONING_CLOSE_MODE,
    MIN_RECOMMENDED_REASONING_BUDGET_TOKENS,
    REASONING_CLOSE_MODES,
    ChatServiceError,
    OpenAIProtocolError,
    parse_chat_request,
    resolve_thinking_budget,
)


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _banner(label: str, value: str) -> str:
    return f"{label:<19} {value}"


def _resolve_compute_binary(explicit: str | None) -> str:
    if explicit:
        candidate = Path(explicit).resolve()
        if not candidate.is_file():
            raise SystemExit(f"shelf-compute not found: {candidate}")
        return str(candidate)
    env = os.environ.get("SHELF_COMPUTE")
    if env:
        return env
    candidate = _HERE / "shelf-compute"
    if candidate.is_file():
        return str(candidate)
    return "shelf-compute"


_QWEN4_MTP_AUTO2_TYPES = (
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen4_moe_vision",
    "qwen4_exp",
    "qwen4_exp_text",
)

_QWEN4_MODEL_TYPES = ("qwen4", "qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision")

_QWEN35_DENSE_MTP_TYPES = ("qwen3_5", "qwen3_5_text", "qwen3_5_qsa")

_QWEN35_MOE_MTP_TYPES = ("qwen3_5_moe", "qwen3_5_moe_text")

_ROTG4_KV_MODEL_TYPES = (
    *_QWEN4_MTP_AUTO2_TYPES,
    *_QWEN35_DENSE_MTP_TYPES,
    *_QWEN35_MOE_MTP_TYPES,
)

DEFAULT_AUTO_MAX_SEQ_LEN_CAP = 131072

QWEN4_DEFAULT_PRESENCE_PENALTY = 1.0


def _load_model_config(model_dir) -> dict:
    try:
        data = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        pass
    try:
        params = json.loads((Path(model_dir) / "params.json").read_text(encoding="utf-8"))
        if (isinstance(params, dict)
                and isinstance(params.get("hybrid_layer_pattern"), str)
                and isinstance(params.get("gdp"), dict)
                and isinstance(params.get("residual"), dict)
                and isinstance(params["residual"].get("wide_residual"), dict)):
            out = dict(params)
            out["model_type"] = "mistral5"
            return out
    except (OSError, ValueError):
        pass
    return {}


def resolve_default_parallelism(opts, devices: list[str]) -> tuple[int, int, int]:
    model_type = _load_model_config(opts.model_dir).get("model_type")
    if model_type == "inkling2_loop":
        raise ValueError("inkling2_loop does not support multi-GPU execution; use a single --device")
    if model_type in ("plamo3", "hunyuan_v1_dense"):
        raise ValueError(
            f"{model_type} does not support multi-GPU TP/EP; use a single --device or "
            f"specify --data-parallel {len(devices)} explicitly"
        )
    argv = [_resolve_compute_binary(opts.compute)]
    if model_type == "hy_v4_flash":
        argv += ["hy4", "serve", "--max-concurrent-requests", str(opts.max_concurrent_requests)]
        if opts.placement:
            argv += ["--placement", opts.placement]
    elif model_type == "mistral5":
        argv += ["mistral5", "serve"]
    elif opts.placement or opts.engram_dir or opts.dfly_dir:
        raise ValueError("Hy4-flash 以外では --placement / --dfly-dir / --engram-dir を指定できません")
    argv += ["--resolve-parallel", "--model-dir", opts.model_dir, "--device", ",".join(devices)]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise ValueError(f"shelf-compute --resolve-parallel: {exc}") from exc
    if result.returncode:
        raise ValueError(result.stderr.strip() or "shelf-compute --resolve-parallel failed")
    try:
        data = json.loads(result.stdout)
        tp, ep, bb = data["tensor_parallel"], data["expert_parallel"], data["backbone_tp"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("invalid shelf-compute --resolve-parallel response") from exc
    if (any(type(v) is not int for v in (tp, ep, bb)) or tp not in (1, 2, 4)
            or ep not in (1, 2, 3, 4) or bb not in (0, 1, 2) or tp * ep != len(devices)):
        raise ValueError("invalid shelf-compute parallel degrees")
    return tp, ep, bb


def _qwen_family(config: dict) -> str | None:
    model_type = config.get("model_type")
    if model_type not in _ROTG4_KV_MODEL_TYPES:
        return None
    text = config.get("text_config") or {}
    if not isinstance(text, dict):
        return None
    if "ple_layer_ids" in text and "hc_count" in text:
        return "qwen4"
    experts = text.get("num_experts")
    if isinstance(experts, int):
        return "moe" if experts > 0 else "dense"
    return "moe" if model_type in _QWEN35_MOE_MTP_TYPES else "dense"


def _model_supports_rotg4_kv(config: dict) -> bool:
    text = config.get("text_config", config)
    return (_qwen_family(config) is not None and isinstance(text, dict)
            and text.get("head_dim") == 256)


def resolve_default_kv_cache_dtype(
    config: dict,
    requested: str,
    *,
    is_hy4: bool = False,
    kv_tier_enabled: bool = False,
) -> tuple[str, bool]:
    if is_hy4 or config.get("model_type") == "hy_v4_flash":
        return "octave", requested == "auto"
    if config.get("model_type") == "mistral5":
        if requested != "auto":
            return requested, False
        dsa = config.get("dsa") or (config.get("mistral5_params") or {}).get("dsa") or {}
        return ("fp8" if dsa.get("fp8_kv_cache", True) else "bf16"), True
    if config.get("model_type") == "inkling2_loop":
        if requested != "auto":
            return requested, False
        return "rotg4", True
    if requested != "auto":
        return requested, False
    if _model_supports_rotg4_kv(config):
        return ("rotg4:k4v4:s0" if kv_tier_enabled else "rotg4:k4v4"), True
    return "bf16", True


def _safetensors_names(path: Path) -> set[str]:
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            return set()
        header_len = struct.unpack("<Q", raw_len)[0]
        if not 0 < header_len <= 64 * 1024 * 1024:
            return set()
        header = json.loads(handle.read(header_len))
    if not isinstance(header, dict):
        return set()
    return {k for k, v in header.items() if isinstance(v, dict) and k != "__metadata__"}


def _checkpoint_mtp_names(root: Path) -> set[str]:
    manifest = root / "shelf_quantization.json"
    payloads: dict[str, set[str]] = {}
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        tensors = data.get("tensors") if isinstance(data, dict) else None
        if not isinstance(tensors, dict):
            return set()
        for name, description in tensors.items():
            if not name.startswith("mtp.") or not isinstance(description, dict):
                continue
            refs = description.get("payloads", list(description.values()))
            if not isinstance(refs, list):
                return set()
            payloads[name] = {ref["tensor"] for ref in refs
                              if isinstance(ref, dict) and isinstance(ref.get("tensor"), str)}
            if not payloads[name]:
                return set()
        if not payloads:
            return set()
    index = root / "model.safetensors.index.json"
    if index.is_file():
        data = json.loads(index.read_text(encoding="utf-8"))
        weights = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weights, dict):
            return set()
        wanted = (set().union(*payloads.values()) if payloads else
                  {key for key in weights if key.startswith("mtp.")})
        shards: dict[str, set[str]] = {}
        for name in wanted:
            shard = weights.get(name)
            if not isinstance(shard, str) or Path(shard).is_absolute() or ".." in Path(shard).parts:
                return set()
            shards.setdefault(shard, set()).add(name)
        for shard, keys in shards.items():
            if not keys.issubset(_safetensors_names(root / shard)):
                return set()
        names = wanted
    else:
        names = _safetensors_names(root / "model.safetensors")
    if payloads:
        return {name for name, refs in payloads.items() if refs.issubset(names)}
    return {name for name in names if name.startswith("mtp.")}


def checkpoint_has_embedded_mtp(model_dir, config: dict) -> bool:
    family = _qwen_family(config)
    if family is None:
        return False
    try:
        names = _checkpoint_mtp_names(Path(model_dir))
    except (OSError, ValueError, RecursionError):
        return False
    projections = ("fc_hidden", "fc_embedding") if family == "qwen4" else ("fc",)
    if family == "dense":
        if any(k.startswith("mtp.layers.") and not k.startswith("mtp.layers.0.") for k in names):
            return False
        projections += ("norm", "layers.0.input_layernorm", "layers.0.post_attention_layernorm",
                        "layers.0.mlp.gate_proj", "layers.0.mlp.up_proj", "layers.0.mlp.down_proj",
                        "layers.0.self_attn.q_norm", "layers.0.self_attn.k_norm")
    projections += tuple(f"layers.0.self_attn.{p}_proj" for p in ("q", "k", "v", "o"))
    return (all(any(f"mtp.{key}.{suffix}" in names for suffix in ("weight", "trellis", "int8_w32"))
                for key in projections)
            and "mtp.pre_fc_norm_hidden.weight" in names
            and "mtp.pre_fc_norm_embedding.weight" in names)


def resolve_default_mtp(opts, config: dict, *, is_hy4: bool = False) -> tuple[bool, bool]:
    raw_mtp = getattr(opts, "mtp", None)
    if raw_mtp is True:
        return True, False
    if raw_mtp is False:
        return False, False
    if (is_hy4 or getattr(opts, "placement", None) or
            getattr(opts, "engram_dir", None) or getattr(opts, "dfly_dir", None)):
        return False, True
    if (getattr(opts, "dflash2_model_dir", None) or getattr(opts, "ngram", False)
            or getattr(opts, "mtp_dir", None) or getattr(opts, "dump_logits", None)):
        return False, True
    if getattr(opts, "pipeline_parallel", 1) != 1:
        return False, True
    if getattr(opts, "loop_adapter", None) and getattr(opts, "loop_depth", None) != 1:
        return False, True
    family = _qwen_family(config)
    tp = int(getattr(opts, "tensor_parallel", 1))
    ep = int(getattr(opts, "expert_parallel", 1))
    eligible = family == "qwen4" or (family in ("dense", "moe") and tp == ep == 1)
    if not eligible:
        return False, True
    return checkpoint_has_embedded_mtp(opts.model_dir, config), True


def _model_native_max_seq_len(config: dict, rope_factor: str = "auto") -> int | None:
    if not isinstance(config, dict):
        return None
    if config.get("model_type") == "plamo3":
        return min([2048] + [v for v in (config.get("window_size"), config.get("max_position_embeddings"))
                             if type(v) is int and v > 0])
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    mpe = text.get("max_position_embeddings", config.get("max_position_embeddings"))
    rp = text.get("rope_parameters")
    if not isinstance(rp, dict):
        rp = config.get("rope_parameters") if isinstance(config.get("rope_parameters"), dict) else {}
    orig = rp.get("original_max_position_embeddings")
    base = orig if isinstance(orig, (int, float)) and not isinstance(orig, bool) and orig > 0 else mpe
    if not isinstance(base, (int, float)) or isinstance(base, bool) or base <= 0:
        return None
    factor = 1.0
    if rope_factor in ("2", "4"):
        factor = float(rope_factor)
    elif rope_factor == "auto" and rp.get("rope_type") == "yarn":
        raw_factor = rp.get("factor")
        if isinstance(raw_factor, (int, float)) and not isinstance(raw_factor, bool) and 1.0 < raw_factor <= 2**32:
            factor = float(raw_factor)
    if base > 2**32 - 1 or not math.isfinite(base) or not math.isfinite(factor):
        return None
    return int(min(6291456, base * factor))


def resolve_default_max_seq_len_target(
    config: dict,
    requested,
    *,
    is_plamo: bool = False,
    rope_factor: str = "auto",
) -> tuple[int, bool]:
    if requested != "auto" and requested is not None:
        return int(requested), False
    if config.get("model_type") == "mistral5":
        m5_params = config.get("mistral5_params")
        native = _model_native_max_seq_len(config)
        if native is None and isinstance(m5_params, dict):
            native = _model_native_max_seq_len(m5_params)
        return min(native or 4096, 4096), True
    if config.get("model_type") == "inkling2_loop":
        native = _model_native_max_seq_len(config)
        return min(native or 32768, 32768), True
    if is_plamo:
        return min(_model_native_max_seq_len(config) or 2048, 2048), True
    native = _model_native_max_seq_len(config, rope_factor=rope_factor)
    if native is not None and native > 0:
        return min(native, DEFAULT_AUTO_MAX_SEQ_LEN_CAP), True
    return DEFAULT_AUTO_MAX_SEQ_LEN_CAP, True


def _sync_processor_max_seq_len(processor, max_seq_len: int) -> None:
    for target in (processor, getattr(processor, "tokenizer", None)):
        if target is not None:
            try:
                target.model_max_length = int(max_seq_len)
            except (AttributeError, TypeError):
                pass


def _is_qwen4_config(config: dict) -> bool:
    if not isinstance(config, dict):
        return False
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    return config.get("model_type", text.get("model_type")) in _QWEN4_MODEL_TYPES


def resolve_default_presence_penalty(
    config: dict,
    explicit: float | None,
    *,
    is_hy4: bool = False,
    non_reasoning: bool = False,
) -> float:
    if explicit is not None:
        val = float(explicit)
        return 0.0 if abs(val) <= 2.0 ** -150 else val
    if is_hy4 or non_reasoning:
        return 0.0
    return QWEN4_DEFAULT_PRESENCE_PENALTY if _is_qwen4_config(config) else 0.0


def _resolve_server_mtp_drafts(model_dir, mtp_drafts):
    if mtp_drafts is not None:
        return int(mtp_drafts)
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        mtypes = {cfg.get("model_type"), text.get("model_type")}
        if _qwen_family(cfg) == "qwen4" or mtypes.intersection(_QWEN4_MTP_AUTO2_TYPES):
            layers = text.get("mtp_num_hidden_layers")
            if layers is None and isinstance(text.get("mtp"), dict):
                layers = text["mtp"].get("num_hidden_layers")
            if layers is None:
                layers = cfg.get("mtp_num_hidden_layers")
            if layers is None and isinstance(cfg.get("mtp"), dict):
                layers = cfg["mtp"].get("num_hidden_layers")
            if layers == 1:
                return 2
    except OSError:
        pass
    except ValueError:
        pass
    return 4


def partition_replica_devices(devices: list[str], data_parallel: int, replica_width: int) -> list[str]:
    return [
        ",".join(devices[i * replica_width : (i + 1) * replica_width])
        for i in range(data_parallel)
    ]


def build_replica_compute_argvs(opts) -> list[list[str]]:
    dp = max(1, int(getattr(opts, "data_parallel", 1)))
    if dp == 1:
        return [build_compute_argv(opts)]
    devices = [part.strip() for part in str(opts.device).split(",") if part.strip()]
    replica_width = opts.pipeline_parallel * opts.expert_parallel * opts.tensor_parallel
    groups = partition_replica_devices(devices, dp, replica_width)
    argvs: list[list[str]] = []
    for group in groups:
        replica_opts = argparse.Namespace(**vars(opts))
        replica_opts.device = group
        argvs.append(build_compute_argv(replica_opts))
    return argvs


def _create_shared_ple_fd() -> int | None:
    if not hasattr(os, "memfd_create"):
        return None
    try:
        flags = getattr(os, "MFD_CLOEXEC", 0)
        return os.memfd_create("shelf_ple_table", flags)
    except OSError:
        return None


def _build_compute_client(opts, *, is_hy4: bool):
    dp = max(1, int(getattr(opts, "data_parallel", 1)))
    startup_timeout = 900.0 if is_hy4 else 300.0
    if dp == 1:
        return AsyncComputeClient(
            build_compute_argv(opts),
            max_inflight=opts.max_concurrent_requests,
            startup_timeout=startup_timeout,
        )
    argvs = build_replica_compute_argvs(opts)
    devices = [part.strip() for part in str(opts.device).split(",") if part.strip()]
    replica_width = opts.pipeline_parallel * opts.expert_parallel * opts.tensor_parallel
    groups = partition_replica_devices(devices, dp, replica_width)
    shared_ple_fd = _create_shared_ple_fd()
    env = None
    pass_fds: tuple[int, ...] = ()
    if shared_ple_fd is not None:
        env = dict(os.environ)
        env["SHELF_PLE_SHARED_FD"] = str(shared_ple_fd)
        pass_fds = (shared_ple_fd,)
    replicas = [
        AsyncComputeClient(
            argv,
            max_inflight=opts.max_concurrent_requests,
            startup_timeout=startup_timeout,
            env=env,
            pass_fds=pass_fds,
            log_prefix=f"[compute:r{idx}] ",
        )
        for idx, argv in enumerate(argvs)
    ]
    return ReplicaRouter(replicas, devices=groups, shared_ple_fd=shared_ple_fd)


def build_compute_argv(opts) -> list[str]:
    if (getattr(opts, "placement", None) or getattr(opts, "is_hy4", False) or
            getattr(opts, "engram_dir", None) or getattr(opts, "dfly_dir", None)):
        max_seq_arg = "auto" if opts.max_seq_len in (None, "auto") else str(opts.max_seq_len)
        argv = [opts.compute, "hy4", "serve", "--model-dir", opts.model_dir,
                "--engram-dir", opts.engram_dir or opts.model_dir,
                "--device", str(opts.device)]
        if getattr(opts, "placement", None):
            argv += ["--placement", opts.placement]
        argv += ["--max-seq-len", max_seq_arg, "--chunk", str(opts.prefill_chunk),
                 "--max-concurrent-requests", str(opts.max_concurrent_requests)]
        if getattr(opts, "moe_cpu", False):
            argv.append("--moe-cpu")
        if getattr(opts, "moe_host_experts", None) is not None:
            argv += ["--moe-host-experts", str(opts.moe_host_experts)]
        if opts.expert_parallel > 1 or opts.tensor_parallel > 1:
            argv += ["--expert-parallel", str(opts.expert_parallel)]
        if opts.tensor_parallel > 1:
            argv += ["--tensor-parallel", str(opts.tensor_parallel)]
        if opts.dfly_dir:
            argv += ["--dfly-dir", opts.dfly_dir, "--dfly-drafts", str(opts.dfly_drafts)]
            if opts.dfly_adaptive:
                argv.append("--dfly-adaptive")
        if getattr(opts, "spec_verify_budget", 0):
            argv += ["--spec-verify-budget", str(opts.spec_verify_budget)]
        if getattr(opts, "spec_budget_policy", "auto") != "auto":
            argv += ["--spec-budget-policy", opts.spec_budget_policy]
        if not opts.prefix_cache:
            argv += ["--prefix-cache", "0"]
        if getattr(opts, "kv_pool_tokens", None) is not None:
            argv += ["--kv-pool-tokens", str(opts.kv_pool_tokens)]
        if getattr(opts, "prefill_decode_interval", None) is not None:
            argv += ["--prefill-decode-interval", str(opts.prefill_decode_interval)]
        return argv
    config = _load_model_config(opts.model_dir)
    if config.get("model_type") == "mistral5":
        resolved_kv_dtype, _ = resolve_default_kv_cache_dtype(config, opts.kv_cache_dtype)
        max_seq_arg = str(resolve_default_max_seq_len_target(config, opts.max_seq_len)[0])
        argv = [
            opts.compute, "mistral5", "serve",
            "--model-dir", opts.model_dir,
            "--device", str(opts.device),
            "--max-seq-len", max_seq_arg,
            "--kv-cache-dtype", resolved_kv_dtype,
            "--mtp-drafts", "0",
        ]
        if opts.arena_gib not in (None, "auto"):
            argv += ["--arena-gib", str(opts.arena_gib)]
        return argv
    if config.get("model_type") == "inkling2_loop":
        resolved_kv_dtype, _ = resolve_default_kv_cache_dtype(config, opts.kv_cache_dtype)
        max_seq_arg = str(resolve_default_max_seq_len_target(config, opts.max_seq_len)[0])
        argv = [
            opts.compute, "inkling2", "serve",
            "--model-dir", opts.model_dir,
            "--device", str(opts.device),
            "--max-seq-len", max_seq_arg,
            "--kv-cache-dtype", resolved_kv_dtype,
            "--serve-stdio",
        ]
        if opts.arena_gib not in (None, "auto"):
            argv += ["--arena-gib", str(opts.arena_gib)]
        if getattr(opts, "sidecar_v5", None):
            argv += ["--sidecar-v5", opts.sidecar_v5]
        if getattr(opts, "sidecar_config", None):
            argv += ["--sidecar-config", opts.sidecar_config]
        return argv
    resolved_kv_dtype, _ = resolve_default_kv_cache_dtype(
        config,
        opts.kv_cache_dtype,
        is_hy4=False,
        kv_tier_enabled=bool(getattr(opts, "kv_tier_dir", None)),
    )
    resolved_mtp, _ = resolve_default_mtp(opts, config, is_hy4=False)
    is_plamo = config.get("model_type") == "plamo3"
    if opts.max_seq_len in (None, "auto"):
        max_seq_arg = str(_model_native_max_seq_len(config)) if is_plamo else "auto"
    else:
        max_seq_arg = str(opts.max_seq_len)
    argv = [
        opts.compute,
        "--model-dir", opts.model_dir,
        "--serve-stdio",
        "--max-seq-len", max_seq_arg,
        "--arena-gib", str(opts.arena_gib),
        "--page-tokens", str(opts.page_tokens),
        "--device", str(opts.device),
        "--kv-cache-dtype", resolved_kv_dtype,
        "--kv-l2-cache-mb", str(opts.kv_l2_cache_mb),
        "--max-concurrent-requests", str(opts.max_concurrent_requests),
        "--mtp-window", str(opts.mtp_window),
        "--mtp-sink", str(opts.mtp_sink),
        "--max-num-batched-tokens", str(opts.max_num_batched_tokens),
        "--working-set-reserve-gib", str(opts.working_set_reserve_gib),
        "--rope-factor", opts.rope_factor,
        "--prefix-cache", str(opts.prefix_cache),
        "--prefix-cache-checkpoints", str(opts.prefix_cache_checkpoints),
        "--prefix-cache-strategy", opts.prefix_cache_strategy if opts.prefix_cache_strategy != "off" else "radix",
        "--prefix-cache-policy", opts.prefix_cache_policy,
        "--prefix-cache-save-interval", str(opts.prefix_cache_save_interval),
    ]
    if opts.kv_vram_tokens is not None:
        argv += ["--kv-vram-tokens", str(opts.kv_vram_tokens)]
    if opts.kv_vram_sink_tokens is not None:
        argv += ["--kv-vram-sink-tokens", str(opts.kv_vram_sink_tokens)]
    if getattr(opts, "kv_tier_dir", None):
        argv += ["--kv-tier-dir", opts.kv_tier_dir]
    if getattr(opts, "kv_tier_l2_mib", None) is not None:
        argv += ["--kv-tier-l2-mib", str(opts.kv_tier_l2_mib)]
    if getattr(opts, "kv_tier_l3_mib", None) is not None:
        argv += ["--kv-tier-l3-mib", str(opts.kv_tier_l3_mib)]
    if opts.prefill_chunk is not None:
        argv += ["--prefill-chunk", str(opts.prefill_chunk)]
    if opts.prefill_decode_interval is not None:
        argv += ["--prefill-decode-interval", str(opts.prefill_decode_interval)]
    if opts.dflash2_model_dir:
        argv += [
            "--dflash2-model-dir", opts.dflash2_model_dir,
            "--dflash2-drafts", str(opts.dflash2_drafts),
        ]
        argv += ["--dflash2-tree-budget", str(opts.dflash2_tree_budget)]
        if opts.dflash2_adaptive:
            argv.append("--dflash2-adaptive")
        else:
            argv.append("--no-dflash2-adaptive")
        if opts.dflash2_max_sessions > 0:
            argv += ["--dflash2-max-sessions", str(opts.dflash2_max_sessions)]
        if opts.dflash2_prefill_rows is not None:
            argv += ["--dflash2-prefill-rows", str(opts.dflash2_prefill_rows)]
        if opts.dflash2_radix_topn is not None:
            argv += ["--dflash2-radix-topn", str(opts.dflash2_radix_topn)]
    if resolved_mtp:
        argv += ["--mtp", "--mtp-drafts", str(_resolve_server_mtp_drafts(opts.model_dir, opts.mtp_drafts))]
        if getattr(opts, "mtp_dir", None):
            argv += ["--mtp-dir", opts.mtp_dir]
    if getattr(opts, "spec_verify_budget", 0):
        argv += ["--spec-verify-budget", str(opts.spec_verify_budget)]
    if getattr(opts, "spec_budget_policy", "auto") != "auto":
        argv += ["--spec-budget-policy", opts.spec_budget_policy]
    single_gpu_mtp = (resolved_mtp and opts.tensor_parallel == 1 and
                      opts.expert_parallel == 1 and opts.pipeline_parallel == 1)
    if resolve_vision_enabled(opts):
        argv.append("--vision")
    elif getattr(opts, "no_vision", False) or os.environ.get("SHELF_DISABLE_VISION") == "1":
        argv.append("--no-vision")
    if opts.no_ngram:
        argv.append("--no-ngram")
    elif opts.ngram or single_gpu_mtp:
        if opts.ngram:
            argv.append("--ngram")
        if opts.ngram or opts.ngram_drafts != 15:
            argv += ["--ngram-drafts", str(opts.ngram_drafts)]
        if opts.ngram_min_match is not None:
            argv += ["--ngram-min-match", str(opts.ngram_min_match)]
        if opts.ngram_max_match is not None:
            argv += ["--ngram-max-match", str(opts.ngram_max_match)]
        if opts.ngram_stats is not None:
            argv += ["--ngram-stats", str(opts.ngram_stats)]
    if opts.tensor_parallel > 1:
        argv += ["--tensor-parallel", str(opts.tensor_parallel)]
    if opts.expert_parallel > 1:
        argv += ["--expert-parallel", str(opts.expert_parallel)]
    if opts.backbone_tp > 0:
        argv += ["--backbone-tp", str(opts.backbone_tp)]
    if opts.pipeline_parallel > 1:
        argv += ["--pipeline-parallel", str(opts.pipeline_parallel)]
    if opts.moe_cpu:
        argv.append("--moe-cpu")
    if opts.moe_host_experts is not None:
        argv += ["--moe-host-experts", str(opts.moe_host_experts)]
    if opts.lm_head_int8 is not None:
        argv += ["--lm-head-int8", str(opts.lm_head_int8)]
    if opts.pcie_frac is not None:
        argv += ["--pcie-frac", str(opts.pcie_frac)]
    if opts.pcie_gbps is not None:
        argv += ["--pcie-gbps", str(opts.pcie_gbps)]
    if opts.ple_prefetch is not None:
        argv += ["--ple-prefetch", str(opts.ple_prefetch)]
    if opts.ple_prefault is not None:
        argv += ["--ple-prefault", str(opts.ple_prefault)]
    if opts.ple_hot_cache_gib is not None:
        argv += ["--ple-hot-cache-gib", str(opts.ple_hot_cache_gib)]
    if opts.tp_transport is not None:
        argv += ["--tp-transport", opts.tp_transport]
    if opts.verify_weights:
        argv += ["--verify-weights", "1"]
    if opts.loop_adapter:
        argv += ["--loop-adapter", opts.loop_adapter]
    if opts.loop_depth is not None:
        argv += ["--loop-depth", str(opts.loop_depth)]
    if opts.loop_gate is not None:
        argv += ["--loop-gate", opts.loop_gate]
    if opts.loop_cd_alpha is not None:
        argv += ["--loop-cd-alpha", str(opts.loop_cd_alpha)]
    if opts.ja_langmix_guard:
        argv.append("--ja-langmix-guard")
    if opts.logit_bias_file:
        argv += ["--logit-bias-file", opts.logit_bias_file]
    return argv


def _systemone_json(raw: bytes):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("duplicate JSON key")
            out[key] = value
        return out

    body = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return body


async def handle_systemone(request: web.Request) -> web.Response:
    service: SystemOneService = request.app["systemone_service"]
    try:
        body = await _read_json(request, parse=_systemone_json, limit=1024 * 1024)
        req = service.parse_request(body)
        compute = request.app.get("compute")
        if isinstance(compute, ReplicaRouter) and not compute.is_alive():
            raise ComputeUnavailableError("no healthy compute replicas available")
        result = await service.decide(req)
        return web.json_response(result)
    except (OpenAIProtocolError, SystemOneProtocolError) as exc:
        return _error_response(exc)
    except ComputeUnavailableError as exc:
        return web.json_response(
            openai_protocol.error_body(str(exc), code="service_unavailable"),
            status=503)
    except ComputeError as exc:
        _log(f"systemone compute failure: {exc}")
        return web.json_response(
            openai_protocol.error_body("systemone compute failure", code="compute_error"),
            status=500)
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
        raise
    except Exception:
        _log(traceback.format_exc())
        return web.json_response(
            openai_protocol.error_body("internal error", code="internal_error"), status=500)


async def handle_models(request: web.Request) -> web.Response:
    service: ChatService = request.app["chat_service"]

    return web.json_response({
        "object": "list",
        "data": [
            {
                "id": service.model_name,
                "object": "model",
                "owned_by": "shelf",
                "context_length": service.max_seq_len,
                "capabilities": {
                    "vision": bool(getattr(service, "vision_supported", False)),
                },
            }
        ],
    })


def _error_response(exc) -> web.Response:
    return web.json_response(openai_protocol.error_body(
        exc.message, param=exc.param, code=exc.code), status=exc.status)


def _log_request(chat, result) -> None:
    path = os.environ.get("SHELF_SERVER_REQUEST_LOG")
    if not path:
        return
    summary = {
        "stream": chat.stream,
        "tool_choice": chat.tool_choice,
        "seed": chat.seed,
        "enable_thinking": chat.enable_thinking,
        "reasoning_effort": chat.reasoning_effort,
        "preserve_thinking": chat.preserve_thinking,
        "messages": [
            {
                "role": m.get("role"),
                "has_tool_calls": bool(m.get("tool_calls")),
            }
            for m in chat.messages
        ],
        "finish_reason": result,
    }
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(summary, ensure_ascii=False) + "\n")
    except OSError:
        pass


async def _complete_watching_disconnect(request: web.Request, service: ChatService,
                                        chat):
    """Run a non-stream completion and cancel it when the client goes away.

    A non-stream response writes nothing until the whole generation is done, so
    aiohttp cannot raise a broken pipe for us. Poll the transport and cancel the
    compute request instead of generating tokens nobody will receive.
    """
    task = asyncio.create_task(service.complete(chat))
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=0.25)
            if done:
                return task.result()
            transport = request.transport
            if transport is None or transport.is_closing():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                return None
    except asyncio.CancelledError:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        raise


async def _prepare_chat(service: ChatService, chat):
    prepare_async = getattr(service, "prepare_async", None)
    if prepare_async is not None:
        return await prepare_async(chat)
    return await asyncio.to_thread(service.prepare, chat)


async def handle_chat_completions(request: web.Request) -> web.Response:
    service: ChatService = request.app["chat_service"]

    try:
        body = await _read_json(request)
        chat = parse_chat_request(
            body, inference_budget_tokens=service.inference_budget_ceiling,
            supported_efforts=getattr(
                service, "supported_reasoning_efforts", codec.REASONING_EFFORTS),
            default_presence_penalty=getattr(service, "default_presence_penalty", 0.0),
            default_min_p=getattr(service, "default_min_p", 0.0),
            default_temperature=getattr(service, "default_temperature", 0.0),
            default_reasoning_effort=getattr(
                service, "default_reasoning_effort", codec.DEFAULT_REASONING_EFFORT))

        if chat.model != service.model_name:
            raise OpenAIProtocolError(
                f"model not found: {chat.model}",
                param="model",
                code="model_not_found",
                status=404,
            )

        if chat.stream:
            prepared = await _prepare_chat(service, chat)
            try:
                compute = request.app.get("compute")
                if isinstance(compute, ReplicaRouter) and not compute.is_alive():
                    raise ComputeUnavailableError("no healthy compute replicas available")
                return await handle_streaming(request, service, chat, prepared)
            except BaseException:
                cleanup_mm_payload(getattr(prepared, "mm_payload_path", None))
                raise

        result = await _complete_watching_disconnect(request, service, chat)
        if result is None:
            return web.Response(status=499)
        _log_request(chat, result.finish_reason)
        return web.json_response(openai_protocol.encode_chat_completion(chat, result))

    except OpenAIProtocolError as exc:
        return _error_response(exc)
    except ChatServiceError as exc:
        return web.json_response(
            openai_protocol.error_body(exc.message, code=exc.code),
            status=exc.status)
    except ComputeUnavailableError as exc:
        return web.json_response(
            openai_protocol.error_body(str(exc), code="service_unavailable"),
            status=503)
    except ComputeError as exc:
        return web.json_response(
            openai_protocol.error_body(str(exc), code="compute_error"),
            status=500)
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
        raise
    except Exception as exc:  # noqa: BLE001 - never leak a traceback to the client
        _log("unhandled chat completion failure:")
        _log(traceback.format_exc())
        return web.json_response(
            openai_protocol.error_body(f"internal error: {exc}",
                                       code="internal_error"),
            status=500)


async def handle_responses(request: web.Request) -> web.Response:
    service: ChatService = request.app["chat_service"]
    try:
        body = await _read_json(request)
        chat = responses_protocol.parse_responses_request(
            body, inference_budget_tokens=service.inference_budget_ceiling,
            supported_efforts=getattr(
                service, "supported_reasoning_efforts", codec.REASONING_EFFORTS),
            default_presence_penalty=getattr(service, "default_presence_penalty", 0.0))
        if chat.model != service.model_name:
            raise OpenAIProtocolError(
                f"model not found: {chat.model}", param="model",
                code="model_not_found", status=404)
        if chat.stream:
            prepared = await _prepare_chat(service, chat)
            try:
                compute = request.app.get("compute")
                if isinstance(compute, ReplicaRouter) and not compute.is_alive():
                    raise ComputeUnavailableError("no healthy compute replicas available")
                return await stream_response(request, service, chat, prepared)
            except BaseException:
                cleanup_mm_payload(getattr(prepared, "mm_payload_path", None))
                raise
        result = await _complete_watching_disconnect(request, service, chat)
        if result is None:
            return web.Response(status=499)
        _log_request(chat, result.finish_reason)
        return web.json_response(responses_protocol.encode_response(chat, result))
    except OpenAIProtocolError as exc:
        return _error_response(exc)
    except ChatServiceError as exc:
        return web.json_response(openai_protocol.error_body(exc.message, code=exc.code),
                                 status=exc.status)
    except ComputeUnavailableError as exc:
        return web.json_response(openai_protocol.error_body(str(exc), code="service_unavailable"),
                                 status=503)
    except ComputeError as exc:
        return web.json_response(openai_protocol.error_body(str(exc), code="compute_error"),
                                 status=500)
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
        raise
    except Exception as exc:
        _log("unhandled response failure:")
        _log(traceback.format_exc())
        return web.json_response(openai_protocol.error_body(
            f"internal error: {exc}", code="internal_error"), status=500)


_MAX_BODY_BYTES = 16 * 1024 * 1024
_JSON_OFFLOAD_BYTES = 256 * 1024


def _parse_json(raw: bytes):
    return json.loads(raw.decode("utf-8"))


async def _read_json(request: web.Request, *, parse=None, limit=None):
    if parse is None:
        parse = _parse_json
    try:
        if limit is None:
            if request.content_length is not None and request.content_length > _MAX_BODY_BYTES:
                raise OpenAIProtocolError("request body exceeds 16 MiB", status=413)
            raw = await request.read()
        else:
            raw = bytearray()
            async for chunk in request.content.iter_chunked(65536):
                if len(raw) + len(chunk) > limit:
                    raise OpenAIProtocolError("systemone request exceeds 1 MiB", status=400)
                raw.extend(chunk)
    except web.HTTPRequestEntityTooLarge as exc:
        raise OpenAIProtocolError("request body exceeds 16 MiB", status=413) from exc
    try:
        if len(raw) >= _JSON_OFFLOAD_BYTES:
            return await asyncio.to_thread(parse, raw)
        return parse(raw)
    except (ValueError, RecursionError) as exc:
        raise OpenAIProtocolError(
            f"request body is not valid UTF-8 JSON: {exc}") from exc


async def _finish_stream(response: web.StreamResponse, body: dict) -> None:
    """SSE error を送って stream を閉じる。transport が既に壊れている場合は黙って諦める。"""
    try:
        await response.write(openai_protocol.sse_data(body))
        await response.write(openai_protocol.DONE)
        await response.write_eof()
    except (ConnectionResetError, BrokenPipeError):
        pass


async def handle_messages(request: web.Request) -> web.Response:
    service: ChatService = request.app["chat_service"]
    try:
        body = await _read_json(request)
        chat = anthropic_protocol.parse_anthropic_request(
            body,
            inference_budget_tokens=service.inference_budget_ceiling,
            supported_efforts=getattr(
                service, "supported_reasoning_efforts", codec.REASONING_EFFORTS
            ),
            default_presence_penalty=getattr(service, "default_presence_penalty", 0.0),
        )
        if chat.model != service.model_name:
            raise OpenAIProtocolError(
                f"model not found: {chat.model}",
                param="model",
                code="model_not_found",
                status=404,
            )
        if chat.stream:
            prepared = await asyncio.to_thread(service.prepare, chat)
            compute = request.app.get("compute")
            if isinstance(compute, ReplicaRouter) and not compute.is_alive():
                raise ComputeUnavailableError("no healthy compute replicas available")
            return await stream_anthropic_message(request, service, chat, prepared)
        result = await _complete_watching_disconnect(request, service, chat)
        if result is None:
            return web.Response(status=499)
        _log_request(chat, result.finish_reason)
        return web.json_response(anthropic_protocol.encode_anthropic_message(chat, result))
    except OpenAIProtocolError as exc:
        return web.json_response(
            anthropic_protocol.anthropic_exception_body(exc),
            status=exc.status,
        )
    except ChatServiceError as exc:
        return web.json_response(
            anthropic_protocol.anthropic_exception_body(exc),
            status=exc.status,
        )
    except ComputeUnavailableError:
        return web.json_response(
            anthropic_protocol.anthropic_error_body(
                "service unavailable", error_type="overloaded_error"
            ),
            status=503,
        )
    except ComputeError:
        _log(traceback.format_exc())
        return web.json_response(
            anthropic_protocol.anthropic_error_body("generation failed", error_type="api_error"),
            status=500,
        )
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
        raise
    except Exception:
        _log("unhandled anthropic messages failure:")
        _log(traceback.format_exc())
        return web.json_response(
            anthropic_protocol.anthropic_error_body(
                "internal error", error_type="api_error"
            ),
            status=500,
        )


async def handle_streaming(request: web.Request, service: ChatService,
                           chat, prepared) -> web.StreamResponse:
    completion_id = openai_protocol.new_completion_id()
    created = int(time.time())

    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )

    events = None
    finish_reason = None
    try:
        await response.prepare(request)
        events = service.stream(chat, prepared)
        try:
            async for event in events:
                chunk = openai_protocol.encode_stream_event(
                    chat, event, completion_id=completion_id, created=created)

                if isinstance(event, StreamDone):
                    finish_reason = event.finish_reason

                if chunk is not None:
                    await response.write(openai_protocol.sse_data(chunk))

                if isinstance(event, StreamDone):
                    usage_chunk = openai_protocol.encode_stream_usage(
                        chat, event, completion_id=completion_id, created=created)
                    if usage_chunk is not None:
                        await response.write(openai_protocol.sse_data(usage_chunk))

            await response.write(openai_protocol.DONE)
            await response.write_eof()
        except (ConnectionResetError, BrokenPipeError):
            pass
        except OpenAIProtocolError as exc:
            await _finish_stream(
                response, openai_protocol.error_body(
                    exc.message, param=exc.param, code=exc.code))
        except ChatServiceError as exc:
            await _finish_stream(
                response, openai_protocol.error_body(
                    exc.message, code=exc.code))
        except ComputeError as exc:
            await _finish_stream(
                response, openai_protocol.error_body(
                    str(exc), code="compute_error"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - headers are already sent
            _log("unhandled streaming failure:")
            _log(traceback.format_exc())
            await _finish_stream(
                response, openai_protocol.error_body(
                    f"internal error: {exc}", code="internal_error"))
    finally:
        try:
            if events is not None:
                await events.aclose()
        finally:
            cleanup_mm_payload(getattr(prepared, "mm_payload_path", None))

    _log_request(chat, finish_reason)
    return response


async def handle_not_found(request: web.Request) -> web.Response:
    if request.path == "/v1/responses":
        return web.json_response(
            openai_protocol.error_body(
                "/v1/responses is not supported",
                code="unsupported_endpoint"),
            status=404)
    return web.json_response(
        openai_protocol.error_body(
            f"{request.path} not found",
            code="not_found"),
        status=404)


async def handle_meta(request: web.Request) -> web.Response:
    service: ChatService = request.app["chat_service"]
    compute: AsyncComputeClient = request.app["compute"]

    meta = dict(request.app["server_meta"])
    meta["prefix_cache"] = compute.capabilities.prefix_cache
    meta["systemone"] = bool(getattr(compute.capabilities, "systemone", False))
    meta["inflight"] = compute.inflight
    meta["queued"] = compute.queued
    if isinstance(compute, ReplicaRouter):
        meta["replicas"] = compute.health_summary()
    stale = False
    try:
        kv = await compute.kv_stats()
    except (ComputeError, asyncio.TimeoutError) as exc:
        kv = compute.last_kv_stats
        stale = kv is not None
        now = time.monotonic()
        if now - request.app.get("kv_stats_warn_at", 0.0) >= 60.0:
            _log(f"/v1/meta kv stats unavailable: {exc}")
            request.app["kv_stats_warn_at"] = now
    if kv is None:
        meta["kv_cache"] = None
    else:
        wire = kv.to_wire()
        wire["stale"] = stale
        meta["kv_cache"] = wire
        speculative = meta.get("speculative")
        if speculative and speculative["method"] == "dfly2" and kv.draft_slots is not None:
            meta["speculative"] = dict(speculative, slots=kv.draft_slots, stale=stale)
    return web.json_response(meta)


async def handle_health(request: web.Request) -> web.Response:
    compute = request.app["compute"]
    alive = compute.is_alive()
    payload: dict = {
        "status": "ok" if alive else "unhealthy",
        "healthy": alive,
        "ready": alive,
    }
    if isinstance(compute, ReplicaRouter):
        payload["data_parallel"] = compute.replica_count
        payload["healthy_replicas"] = compute.healthy_replica_count()
        payload["replicas"] = compute.health_summary()
    return web.json_response(payload, status=200 if alive else 503)


async def handle_readiness(request: web.Request) -> web.Response:
    compute = request.app["compute"]
    if not compute.is_alive():
        return web.json_response({"ready": False}, status=503)
    return web.json_response({"ready": True}, status=200)


def _extract_bearer_token(header: str | None) -> str | None:
    if not header or not header.isascii():
        return None
    parts = header.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1]:
        return parts[1]
    return None


def _valid_api_key(value: str) -> bool:
    return bool(value) and value.isascii() and value.isprintable() and " " not in value


def make_api_key_middleware(api_key: str):
    if not _valid_api_key(api_key):
        raise ValueError("API key must contain only visible ASCII characters")
    expected = api_key

    @web.middleware
    async def api_key_middleware(request: web.Request, handler):
        if request.method == "GET" and request.path in ("/health", "/readiness"):
            return await handler(request)

        bearer = _extract_bearer_token(request.headers.get("Authorization"))
        x_api_key = request.headers.get("x-api-key")
        authorized = (
            (bearer is not None and hmac.compare_digest(bearer, expected))
            or (x_api_key is not None and x_api_key.isascii() and hmac.compare_digest(x_api_key, expected))
        )
        if not authorized:
            if request.path.startswith("/v1/messages"):
                return web.json_response(
                    anthropic_protocol.anthropic_error_body(
                        "invalid x-api-key", error_type="authentication_error"
                    ),
                    status=401,
                )
            return web.json_response(
                {
                    "error": {
                        "message": "Invalid API key",
                        "type": "authentication_error",
                        "code": "invalid_api_key",
                    }
                },
                status=401,
            )
        return await handler(request)

    return api_key_middleware


def _http_runner(app: web.Application) -> web.AppRunner:
    return web.AppRunner(app, access_log=None, handler_cancellation=True)


def create_app(service: ChatService, compute,
               server_meta: dict | None = None,
               systemone_service: SystemOneService | None = None,
               *,
               api_key: str | None = None) -> web.Application:
    middlewares = [make_api_key_middleware(api_key)] if api_key is not None else []
    app = web.Application(
        client_max_size=_MAX_BODY_BYTES,
        middlewares=middlewares,
    )

    if systemone_service is None:
        systemone_service = SystemOneService(
            processor=getattr(service, "prompt_processor", getattr(service, "_prompt_processor", getattr(service, "_processor", None))),
            compute=compute,
            model_name=service.model_name,
            max_seq_len=service.max_seq_len,
        )

    app["chat_service"] = service
    app["systemone_service"] = systemone_service
    app["compute"] = compute
    app["server_meta"] = dict(server_meta or {})

    app.router.add_get("/health", handle_health)
    app.router.add_get("/readiness", handle_readiness)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/v1/meta", handle_meta)
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_get("/v1/responses", handle_not_found)
    app.router.add_post("/v1/responses", handle_responses)
    app.router.add_post("/v1/messages", handle_messages)
    app.router.add_post("/v1/systemone", handle_systemone)
    app.router.add_route("*", "/{tail:.*}", handle_not_found)

    app.cleanup_ctx.append(compute_cleanup)
    return app


async def compute_cleanup(app: web.Application):
    compute: AsyncComputeClient = app["compute"]
    try:
        yield
    finally:
        try:
            await compute.shutdown()
        except Exception as exc:  # noqa: BLE001 - teardown must not raise
            _log(f"compute shutdown failed: {exc}")


def arena_gib_value(text: str):
    if text == "auto":
        return "auto"
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected N, -N or auto") from exc
    if value == 0 or 0 < value <= 0.3 or value != value or value in (float("inf"), float("-inf")):
        raise argparse.ArgumentTypeError("expected N > 0.3, -N or auto")
    return int(value) if value.is_integer() else value


def kv_cache_dtype_value(text: str):
    if text in ("auto", "bf16", "fp8", "rotg4"):
        return text
    if re.fullmatch(r"rotg4:(?:k[45]v4(?::s(?:0|16))?|s(?:0|16))", text):
        return text
    raise argparse.ArgumentTypeError(
        "expected auto, bf16, fp8, rotg4, or a valid rotg4[:k4v4|k5v4][:s0|s16] format"
    )


def max_seq_len_value(text: str):
    if text == "auto":
        return "auto"
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected auto or an integer >= 1") from exc
    if not 1 <= value < 2**32 - 2:
        raise argparse.ArgumentTypeError("expected a positive context length within the supported range")
    return value


def tree_budget_value(text: str):
    if text == "auto":
        return text
    try:
        return int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer or auto") from exc


def prefix_cache_checkpoints_value(text: str):
    if text == "auto":
        return text
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected auto or an integer between 1 and 65535") from exc
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError("must be between 1 and 65535")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Shelf Server")
    parser.add_argument("--model-dir", required=True, help="model directory")
    parser.add_argument("--placement", help="Hy4 の expert 配置表")
    parser.add_argument("--engram-dir", help="Hy4 FP8 Engram のディレクトリ")
    parser.add_argument("--dfly-dir", help="Hy4 DFly2 のディレクトリ")
    parser.add_argument("--dfly-drafts", type=int, default=None, choices=(2, 3, 4, 5),
                        help="Hy4 DFly2 draft tokens per round (default 4)")
    parser.add_argument("--dfly-adaptive", action="store_true", default=None,
                        help="adaptively adjust Hy4 DFly2 draft tokens per round")
    parser.add_argument("--model", default="shelf",
                        help="model name reported by the API")
    parser.add_argument("--host", default="127.0.0.1",
                        help="listen address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000,
                        help="listen port (default 8000)")
    parser.add_argument("--api-key", default=os.environ.get("SHELF_API_KEY"),
                        help="API キー認証を有効にする（環境変数 SHELF_API_KEY より優先）")
    parser.add_argument("--vision", action="store_true",
                        help="Qwen4 Vision 画像入力を有効にする（既定 OFF、環境変数 SHELF_VISION=1 でも有効化可。Pillow と NumPy が必須・単一 GPU MTP 構成）")
    parser.add_argument("--no-vision", action="store_true",
                        help="Vision を明示的に無効にする（--vision / SHELF_VISION=1 を上書き）")
    parser.add_argument("--compute", default=None, help="shelf-compute path")

    parser.add_argument("--max-seq-len", type=max_seq_len_value, default="auto",
                        metavar="N|auto",
                        help="max sequence length: auto | N (default auto: sizes up to 131072 within model limit and available VRAM; PLaMo 3: 2048)")
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192,
                        help="1ステップのトークン数の上限。executor の行数もこの値から決まる（既定 8192）")
    parser.add_argument("--prefill-chunk", type=int, default=None,
                        help="1 ステップの prefill token 数と executor の行数上限（既定は 8192、Hy4 は 1024）")
    parser.add_argument("--kv-pool-tokens", type=int, default=None,
                        help="Hy4 共有 KV ページプールの総 token 容量（未指定時は VRAM から自動算出）")
    parser.add_argument("--max-concurrent-requests", type=int, default=4,
                        help="max in-flight requests per replica (default 4)")
    parser.add_argument("--prefill-decode-interval", type=int, default=None,
                        help="prefill が N 回連続したら decode を優先する（既定 1、0 で無効）")

    parser.add_argument("--inference-budget-tokens", type=int, default=32768,
                        help="max generated tokens per request (default 32768)")
    parser.add_argument("--large-context-tokens", type=int, default=262144,
                        help="prompt tokens above which the larger inference "
                             "budget applies (default 262144)")
    parser.add_argument("--large-context-inference-budget-tokens", type=int,
                        default=65536,
                        help="max generated tokens for a request whose prompt is "
                             "longer than --large-context-tokens (default 65536)")
    parser.add_argument("--default-presence-penalty", type=float, default=None,
                        help="default presence_penalty when omitted by client in [-2, 2] "
                             "(default: 1.0 on Qwen4, 0.0 on other models)")
    parser.add_argument("--reasoning-budget-tokens", type=int, default=0,
                        help="default max thinking tokens per request; 0 disables forced thinking stop "
                             "(default 0; values 1..4095 are deprecated)")
    parser.add_argument("--answer-reserve-tokens", type=int,
                        default=DEFAULT_ANSWER_RESERVE_TOKENS,
                        help="default answer token reserve kept when a thinking budget is active "
                             f"(default {DEFAULT_ANSWER_RESERVE_TOKENS})")
    parser.add_argument("--reasoning-close-mode",
                        default=DEFAULT_REASONING_CLOSE_MODE,
                        choices=REASONING_CLOSE_MODES,
                        help="how to close thinking at reasoning_budget_tokens: soft or hard "
                             f"(default {DEFAULT_REASONING_CLOSE_MODE})")

    parser.add_argument("--arena-gib", type=arena_gib_value, default="auto",
                        metavar="N|auto|-N",
                        help="arena GiB: N - 0.3 (N > 0.3); -N = total VRAM minus "
                             "(N + 0.3); auto = free VRAM minus 1.125 GiB (default auto)")
    parser.add_argument("--device", default=None,
                        help="comma separated GPU devices, one per rank; when parallel flags "
                             "are omitted and multiple GPUs are given, automatically selects "
                             "TP or EP on supported models; otherwise "
                             "count must match data_parallel * pipeline_parallel * "
                             "expert_parallel * tensor_parallel (default 0; "
                             "auto-assigned 0..N-1 when --data-parallel > 1)")
    parser.add_argument("--data-parallel", "--dp", dest="data_parallel", type=int, default=None,
                        metavar="N",
                        help="number of independent compute replicas routed by prefix affinity "
                             "and load (default 1)")
    parser.add_argument("--tensor-parallel", "--tp", type=int, default=None, choices=(1, 2, 4),
                        help="tensor parallel size forwarded to compute (default 1; auto on multi-GPU when omitted)")
    parser.add_argument("--expert-parallel", "--ep", type=int, default=None, choices=(1, 2, 3, 4),
                        help="expert parallel size forwarded to compute (default 1; 3 requires a Hy4 placement table)")
    parser.add_argument("--backbone-tp", type=int, default=None, choices=(0, 1, 2),
                        help="backbone TP size within EP stage (0 = auto, 1, 2)")
    parser.add_argument("--pipeline-parallel", "--pp", type=int, default=None, choices=(1, 2, 4),
                        help="pipeline parallel size forwarded to compute "
                             "(default 1)")
    parser.add_argument("--kv-cache-dtype", default="auto",
                        type=kv_cache_dtype_value,
                        help="KV cache dtype: auto | bf16 | fp8 | rotg4[:k4v4|k5v4][:s0|s16] (default auto: rotg4:k4v4 on supported models, rotg4:k4v4:s0 with --kv-tier-dir, bf16 otherwise)")
    parser.add_argument("--kv-vram-tokens", type=int, default=None,
                        help="cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0)")
    parser.add_argument("--kv-vram-sink-tokens", type=int, default=None,
                        help="leading sink tokens kept resident in VRAM when L2 offload is active")
    parser.add_argument("--kv-l2-cache-mb", default=os.environ.get("SHELF_KV_L2_CACHE_MB", "auto"),
                        help="persistent far VRAM 8-way LRU cache for L2 Host KV: auto | 0 | N (default auto)")
    parser.add_argument("--kv-tier-dir", default=None,
                        help="optional L2/L3 kv-tier NVMe cache directory (default disabled)")
    parser.add_argument("--kv-tier-l2-mib", type=int, default=None,
                        help="kv-tier L2 host RAM capacity in MiB (default 1024)")
    parser.add_argument("--kv-tier-l3-mib", type=int, default=None,
                        help="kv-tier L3 NVMe capacity in MiB (default 8192)")
    parser.add_argument("--page-tokens", type=int, default=16,
                        help="paged KV page size in tokens (default 16)")
    parser.add_argument("--mtp-window", type=int, default=4096,
                        help="MTP draft attention window in tokens (0 = full context)")
    parser.add_argument("--mtp-sink", type=int, default=64,
                        help="MTP draft attention sink tokens kept before the window")
    parser.add_argument("--working-set-reserve-gib", type=int, default=0,
                        help="arena headroom kept free for the working set "
                             "(0 = size it from the row bucket, default 0)")
    parser.add_argument("--rope-factor", default="auto", choices=("auto", "1", "2", "4"),
                        help="static YaRN rope factor forwarded to compute (default auto)")
    parser.add_argument("--prefix-cache", type=int, default=1, choices=(0, 1),
                        help="enable prefix cache (default 1)")
    parser.add_argument("--prefix-cache-checkpoints", type=prefix_cache_checkpoints_value,
                        default="auto", metavar="auto|N",
                        help="ホストに保存する prefix checkpoint 数: auto | 1..65535（既定 %(default)s）")
    parser.add_argument("--prefix-cache-strategy", default="radix",
                        choices=("radix", "slot", "off"),
                        help="prefix cache entry strategy (default radix)")
    parser.add_argument("--prefix-cache-policy", default="geometric",
                        choices=("geometric", "keep-all", "tip-only"),
                        help="prefix checkpoint retention policy: geometric | keep-all | tip-only (default geometric)")
    parser.add_argument("--prefix-cache-save-interval", type=int, default=4096,
                        help="periodic prefix checkpoint spacing in tokens; "
                             "0 disables periodic checkpoints (default 4096)")

    parser.add_argument("--dflash2-model-dir", default=None,
                        help="DFlash2 draft model directory (enables speculative decoding)")
    parser.add_argument("--dflash2-drafts", type=int, default=7,
                        help="speculative draft tokens per round (default 7)")
    parser.add_argument("--dflash2-tree-budget", type=tree_budget_value, default=None,
                        metavar="N|auto",
                        help="tree verify rows: auto uses 10 for one decoding request if speculative, "
                             "8 otherwise (default 0; 0 disables)")
    parser.add_argument("--dflash2-adaptive", action="store_true",
                        help="要求ごとの DFlash2 受理率と並列度コストに応じてドラフト数を調整する（既定 ON）")
    parser.add_argument("--no-dflash2-adaptive", action="store_true",
                        help="DFlash2 の動的ドラフト数調整を無効化し固定幅で実行する")
    parser.add_argument("--dflash2-max-sessions", type=int, default=0,
                        help="requests that may speculate at once; the rest decode "
                             "without speculation (0 = min(--max-concurrent-requests, 8))")
    parser.add_argument("--dflash2-prefill-rows", type=int, default=None,
                        help="drafter prefill rows（default は model 側）")
    parser.add_argument("--dflash2-radix-topn", type=int, default=None,
                        help="互換用の引数。現在は実行経路に影響しない")
    parser.add_argument("--mtp", action="store_const", const=True, default=None, dest="mtp",
                        help="checkpoint の MTP block を drafter として使う"
                             "（既定: 内蔵 MTP 重みがあり競合設定がない場合は自動有効）")
    parser.add_argument("--no-mtp", action="store_const", const=False, dest="mtp",
                        help="MTP 投機デコードを明示的に無効にする（AR 単独実行・開発比較用）")
    parser.add_argument("--mtp-dir", default=None,
                        help="load the qwen35moe MTP tensors from this checkpoint (requires --mtp on one device)")
    parser.add_argument("--mtp-drafts", type=int, default=None,
                        help="MTP の draft tokens per round（default 自動: 1 層 Qwen4 は 2、その他は 4）")
    parser.add_argument("--spec-verify-budget", type=int, default=0,
                        help="投機デコード（MTP / DFlash2 / DFly2）のステップ総 Verify 行予算 sum(1 + K_i) <= N（既定 0 = 自動）")
    parser.add_argument("--spec-budget-policy", default="auto",
                        choices=("auto", "concentrate", "balanced"),
                        help="Verify 行予算の割当ポリシー: auto | concentrate | balanced（既定 auto）")
    parser.add_argument("--ngram", action="store_true",
                        help="online n-gram / suffix 投機的デコードを有効にする"
                             "（単一 GPU の MTP 時は既定有効）")
    parser.add_argument("--no-ngram", action="store_true",
                        help="online n-gram ハイブリッド投機を無効にする")
    parser.add_argument("--ngram-drafts", type=int, default=15,
                        help="n-gram の提案長の上限（既定 15、単独時は一致長に応じて 3/7/15）")
    parser.add_argument("--ngram-min-match", type=int, default=None,
                        help="最小一致長（未指定時は自動: greedy 4 / stochastic 6）")
    parser.add_argument("--ngram-max-match", type=int, default=None,
                        help="最大一致長（default 32）")
    parser.add_argument("--ngram-stats", type=int, default=None, choices=(0, 1),
                        help="online n-gram 統計出力の有効化 0|1（default 1）")

    parser.add_argument("--moe-cpu", action="store_true", help="EXL3 のコールドエキスパートを CPU で実行する")
    parser.add_argument("--moe-host-experts", type=int, default=None,
                        help="層あたり host に退避する routed expert 数（default 0）")
    parser.add_argument("--lm-head-int8", type=int, default=None, choices=(0, 1),
                        help="lm head を load 時に INT8 W32 へ量子化する（default 1）")
    parser.add_argument("--pcie-frac", type=float, default=None,
                        help="runtime が使ってよい PCIe の割合（default 0.25）")
    parser.add_argument("--pcie-gbps", type=float, default=None,
                        help="想定する PCIe 帯域 GB/s（default 25）")
    parser.add_argument("--ple-prefetch", type=int, default=None, choices=(0, 1),
                        help="prefill 中に次の PLE 行を先読みする（default 1）")
    parser.add_argument("--ple-prefault", type=int, default=None, choices=(0, 1),
                        help="十分な空きホスト RAM がある場合にロード時に mmap PLE テーブルを事前フォールトする（default 1）")
    parser.add_argument("--ple-hot-cache-gib", type=int, default=None,
                        help="PLE の pinned host ブロックキャッシュ容量 GiB（default 0 = 全量常駐）")
    parser.add_argument("--tp-transport", default=None,
                        help="tensor parallel transport の選択")
    parser.add_argument("--verify-weights", action="store_true",
                        help="verify quantized payload CRC32 on load")
    parser.add_argument("--loop-adapter", default=None,
                        help="retrofitted looped Qwen adapter safetensors path or directory")
    parser.add_argument("--loop-depth", type=int, default=None,
                        help="recurrent middle-layer loop passes T >= 1")
    parser.add_argument("--loop-gate", default=None, choices=("think", "always", "off"),
                        help="LoopCD-Hidden gating mode (default think)")
    parser.add_argument("--loop-cd-alpha", type=float, default=None,
                        help="LoopCD-Hidden extrapolation alpha")
    parser.add_argument("--ja-langmix-guard", action="store_true",
                        help="`post-</think>` の日本語他言語混入抑止ガードを有効にする（既定 off）")
    parser.add_argument("--logit-bias-file", default=None,
                        help="トークン単位のカスタムロジットバイアスファイル（テキスト `id:bias` または JSON オブジェクト、-100 以下で禁止）")
    parser.add_argument("--sidecar-v5", default=None,
                        help="Inkling-2 GPU-MCU サイドカー v5 重みファイル（.bin、既定 OFF）")
    parser.add_argument("--sidecar-config", default=None,
                        help="Inkling-2 GPU-MCU サイドカー v5 設定 JSON（--sidecar-v5 と併用）")
    opts = parser.parse_args(argv)
    if opts.api_key is not None and not _valid_api_key(opts.api_key):
        parser.error("--api-key / SHELF_API_KEY must contain only visible ASCII characters")
    tp_explicit = opts.tensor_parallel is not None
    ep_explicit = opts.expert_parallel is not None
    pp_explicit = opts.pipeline_parallel is not None
    dp_explicit = opts.data_parallel is not None
    bb_explicit = opts.backbone_tp is not None
    opts.tensor_parallel = 1 if opts.tensor_parallel is None else opts.tensor_parallel
    opts.expert_parallel = 1 if opts.expert_parallel is None else opts.expert_parallel
    opts.pipeline_parallel = 1 if opts.pipeline_parallel is None else opts.pipeline_parallel
    opts.data_parallel = 1 if opts.data_parallel is None else opts.data_parallel
    opts.backbone_tp = 0 if opts.backbone_tp is None else opts.backbone_tp
    opts._parallel_explicit = (
        tp_explicit or ep_explicit or pp_explicit or dp_explicit or bb_explicit
    )
    opts._parallel_auto = False
    if opts.prefix_cache_strategy == "off":
        opts.prefix_cache = 0
    is_hy4_hint = bool(opts.placement or opts.engram_dir or opts.dfly_dir)
    opts._prefill_chunk_explicit = opts.prefill_chunk is not None
    if opts.prefill_chunk is None:
        opts.prefill_chunk = 1024 if is_hy4_hint else 8192
    if is_hy4_hint and opts.data_parallel > 1:
        parser.error("Hy4-flash は --data-parallel > 1 に対応していません")
    if is_hy4_hint and opts.backbone_tp:
        parser.error("--backbone-tp は Qwen4Exp 用のオプションです")
    if is_hy4_hint and opts.kv_cache_dtype.startswith("rotg4"):
        parser.error("Hy4-flash の MLA KV は RotG4 に対応していません")
    if is_hy4_hint and (opts.kv_tier_dir is not None or opts.kv_tier_l2_mib is not None or opts.kv_tier_l3_mib is not None):
        parser.error("Hy4-flash は --kv-tier-* に対応していません")
    if is_hy4_hint and opts.mtp_dir is not None:
        parser.error("Hy4-flash は --mtp-dir に対応していません")
    if is_hy4_hint and not 1 <= opts.prefill_chunk <= 4096:
        parser.error("Hy4 の --prefill-chunk は 1〜4096 で指定してください")

    if opts.data_parallel < 1:
        parser.error("--data-parallel must be >= 1")
    replica_width = (opts.pipeline_parallel * opts.expert_parallel *
                     opts.tensor_parallel)
    parallel_width = opts.data_parallel * replica_width
    if parallel_width > 65536:
        parser.error("parallel width exceeds the number of distinct --device entries")
    if opts.device is None:
        if opts.data_parallel > 1:
            devices = [str(idx) for idx in range(parallel_width)]
        else:
            devices = ["0"]
    else:
        devices = [part.strip(" \t\n\r\f\v") for part in opts.device.split(",")]
    if not devices or any(not device.isascii() or not device.isdecimal() for device in devices):
        parser.error(f"bad --device: {opts.device}")
    devices = [device.lstrip("0") or "0" for device in devices]
    if any(len(d) > 5 or int(d) > 65535 for d in devices):
        parser.error("--device entries must be between 0 and 65535")
    if len(set(devices)) != len(devices):
        parser.error(f"--device entries must be unique: {opts.device}")
    if len(devices) > 1 and not opts._parallel_explicit:
        try:
            auto_tp, auto_ep, auto_bb_tp = resolve_default_parallelism(opts, devices)
        except ValueError as exc:
            parser.error(str(exc))
        opts.tensor_parallel = auto_tp
        opts.expert_parallel = auto_ep
        opts.backbone_tp = auto_bb_tp
        opts._parallel_auto = True
        replica_width = (opts.pipeline_parallel * opts.expert_parallel *
                         opts.tensor_parallel)
        parallel_width = opts.data_parallel * replica_width
    if opts.expert_parallel == 3 and not opts.placement:
        parser.error("EP=3 には Hy4 の配置表が必要です")
    if opts.backbone_tp > 1 and (opts.tensor_parallel != 1 or opts.expert_parallel <= 1 or
                                 (opts.expert_parallel % opts.backbone_tp) != 0):
        parser.error("--backbone-tp > 1 requires --tensor-parallel 1 and --expert-parallel divisible by --backbone-tp")
    if len(devices) != parallel_width:
        if opts.data_parallel > 1:
            parser.error(f"--device expects {parallel_width} entries for "
                         f"--data-parallel {opts.data_parallel} * "
                         f"--pipeline-parallel {opts.pipeline_parallel} * "
                         f"--expert-parallel {opts.expert_parallel} * "
                         f"--tensor-parallel {opts.tensor_parallel}, "
                         f"got {len(devices)}")
        parser.error(f"--device expects {parallel_width} entries for "
                     f"--pipeline-parallel {opts.pipeline_parallel} * "
                     f"--expert-parallel {opts.expert_parallel} * "
                     f"--tensor-parallel {opts.tensor_parallel}, "
                     f"got {len(devices)}")
    opts.device = ",".join(devices)

    if opts.pipeline_parallel > 1 and opts.prefix_cache:
        parser.error("--pipeline-parallel does not support prefix cache")

    if opts.max_seq_len != "auto" and opts.max_seq_len is not None and opts.max_seq_len < 1:
        parser.error("--max-seq-len must be >= 1")
    if not 16 <= opts.max_num_batched_tokens <= 8192:
        parser.error("--max-num-batched-tokens must be between 16 and 8192")
    if not opts.placement and not 16 <= opts.prefill_chunk <= 8192:
        parser.error("--prefill-chunk must be between 16 and 8192")
    if opts.max_concurrent_requests < 1:
        parser.error("--max-concurrent-requests must be >= 1")
    if opts.kv_pool_tokens is not None and opts.kv_pool_tokens < 1:
        parser.error("--kv-pool-tokens must be >= 1")
    if opts.prefill_decode_interval is not None and (opts.prefill_decode_interval < 0 or
            (not opts.placement and opts.prefill_decode_interval > 1024)):
        if opts.placement:
            parser.error("--prefill-decode-interval must be >= 0")
        parser.error("--prefill-decode-interval must be between 0 and 1024")
    if opts.inference_budget_tokens < 1:
        parser.error("--inference-budget-tokens must be >= 1")
    if opts.default_presence_penalty is not None and (
            not math.isfinite(opts.default_presence_penalty) or
            abs(opts.default_presence_penalty) > 2.0):
        parser.error("--default-presence-penalty must be a finite number in [-2, 2]")
    if opts.reasoning_budget_tokens < 0 or opts.reasoning_budget_tokens > (1 << 32) - 1:
        parser.error("--reasoning-budget-tokens must be between 0 and 4294967295")
    if opts.answer_reserve_tokens < 0 or opts.answer_reserve_tokens > (1 << 32) - 1:
        parser.error("--answer-reserve-tokens must be between 0 and 4294967295")
    if opts.large_context_tokens < 0:
        parser.error("--large-context-tokens must be >= 0")
    if (opts.large_context_tokens > 0 and
            opts.large_context_inference_budget_tokens < opts.inference_budget_tokens):
        parser.error("--large-context-inference-budget-tokens must be >= "
                     "--inference-budget-tokens")
    if not 1 <= opts.page_tokens < 2**32:
        parser.error("--page-tokens must be >= 1")
    if opts.dflash2_adaptive and opts.no_dflash2_adaptive:
        parser.error("--dflash2-adaptive and --no-dflash2-adaptive are mutually exclusive")
    if opts.dflash2_adaptive and not opts.dflash2_model_dir:
        parser.error("--dflash2-adaptive requires --dflash2-model-dir")
    if opts.no_dflash2_adaptive and not opts.dflash2_model_dir:
        parser.error("--no-dflash2-adaptive requires --dflash2-model-dir")
    opts.dflash2_adaptive = bool(opts.dflash2_model_dir) and not opts.no_dflash2_adaptive
    if opts.dflash2_tree_budget is None:
        opts.dflash2_tree_budget = 0
    if opts.dflash2_tree_budget != "auto" and not 0 <= opts.dflash2_tree_budget <= 512:
        parser.error("--dflash2-tree-budget must be between 0 and 512")
    if opts.dflash2_tree_budget not in (0, "auto") and not opts.dflash2_model_dir:
        parser.error("--dflash2-tree-budget requires --dflash2-model-dir")
    if opts.prefix_cache_checkpoints != "auto" and not 1 <= opts.prefix_cache_checkpoints <= 65535:
        parser.error("--prefix-cache-checkpoints must be auto or between 1 and 65535")
    if not 0 <= opts.prefix_cache_save_interval <= 65536:
        parser.error("--prefix-cache-save-interval must be between 0 and 65536")
    if opts.kv_tier_dir is not None and not opts.kv_tier_dir.strip():
        parser.error("--kv-tier-dir must be a non-empty path")
    if opts.kv_tier_l2_mib is not None and opts.kv_tier_l2_mib < 1:
        parser.error("--kv-tier-l2-mib must be >= 1")
    if opts.kv_tier_l3_mib is not None and opts.kv_tier_l3_mib < 1:
        parser.error("--kv-tier-l3-mib must be >= 1")
    for mib in (opts.kv_tier_l2_mib, opts.kv_tier_l3_mib):
        if mib is not None:
            if mib >= 1 << 43:
                parser.error("kv-tier capacity exceeds the signed 64-bit byte range")
            if opts.kv_tier_dir is None:
                parser.error("--kv-tier-l2-mib / --kv-tier-l3-mib require --kv-tier-dir")
    if opts.kv_tier_dir is not None:
        if not opts.prefix_cache:
            parser.error("--kv-tier-dir requires --prefix-cache 1")
        if (opts.data_parallel != 1 or opts.tensor_parallel != 1 or
                opts.expert_parallel != 1 or opts.pipeline_parallel != 1):
            parser.error(
                "--kv-tier-dir requires single-rank single-replica execution "
                "(--data-parallel 1, --tensor-parallel 1, --expert-parallel 1, --pipeline-parallel 1)")
    if opts.mtp_dir is not None and not opts.mtp_dir.strip():
        parser.error("--mtp-dir must be a non-empty path")
    if opts.mtp_dir is not None and (
            opts.mtp is not True or opts.data_parallel != 1 or opts.tensor_parallel != 1 or
            opts.expert_parallel != 1 or opts.pipeline_parallel != 1):
        parser.error("--mtp-dir requires --mtp on one device")
    if not 1 <= opts.dflash2_drafts <= 15:
        parser.error("--dflash2-drafts must be between 1 and 15")
    if opts.dflash2_tree_budget not in (0, "auto") and not (
            opts.dflash2_drafts + 1 <= opts.dflash2_tree_budget <= 32):
        parser.error("serve tree budget must include all draft positions and be at most 32")
    if opts.dflash2_model_dir and opts.dflash2_tree_budget == "auto" and opts.dflash2_drafts != 7:
        parser.error("--dflash2-tree-budget auto requires 7 drafts")
    if opts.mtp_drafts is not None and opts.mtp_drafts < 1:
        parser.error("--mtp-drafts must be >= 1")
    if opts.spec_verify_budget < 0 or opts.spec_verify_budget > 8192:
        parser.error("--spec-verify-budget must be between 0 and 8192")
    if opts.mtp is True and opts.dflash2_model_dir:
        parser.error("--mtp and --dflash2-model-dir are mutually exclusive")
    if not 1 <= opts.ngram_drafts <= 64:
        parser.error("--ngram-drafts must be between 1 and 64")
    if opts.ngram_min_match is not None and (opts.ngram_min_match < 2 or opts.ngram_min_match > 32768):
        parser.error("--ngram-min-match must be between 2 and 32768")
    if opts.ngram_max_match is not None and (opts.ngram_max_match < 2 or opts.ngram_max_match > 32768):
        parser.error("--ngram-max-match must be between 2 and 32768")
    if (opts.ngram_min_match is not None and opts.ngram_max_match is not None and
            opts.ngram_max_match < opts.ngram_min_match):
        parser.error("--ngram-max-match must be >= --ngram-min-match")
    if opts.ngram and opts.no_ngram:
        parser.error("--ngram and --no-ngram are mutually exclusive")
    if opts.ngram and opts.pipeline_parallel > 1:
        parser.error("--ngram requires --pipeline-parallel 1")
    if opts.loop_cd_alpha is not None and (
            not math.isfinite(opts.loop_cd_alpha) or opts.loop_cd_alpha > 2):
        parser.error("--loop-cd-alpha must be finite and <= 2 (negative selects auto)")
    if opts.loop_adapter and (opts.placement or (opts.mtp is True and opts.loop_depth != 1)):
        parser.error("--loop-adapter requires single-GPU Qwen3.5 or Qwen3.8-Flash-Next; MTP is unsupported at T > 1")
    if opts.loop_depth is not None and not 1 <= opts.loop_depth <= 32:
        parser.error("--loop-depth must be between 1 and 32")
    if opts.loop_depth is not None and opts.loop_depth > 1 and not opts.loop_adapter:
        parser.error("--loop-depth > 1 requires --loop-adapter")
    if opts.loop_adapter and (
            opts.tensor_parallel != 1 or opts.pipeline_parallel != 1 or opts.expert_parallel != 1):
        parser.error(
            "--loop-adapter requires --tensor-parallel 1, --pipeline-parallel 1, "
            "and --expert-parallel 1")
    if opts.dfly_drafts is None:
        env_drafts = os.environ.get("SHELF_HY4_DFLY_DRAFTS")
        if env_drafts:
            try:
                opts.dfly_drafts = int(env_drafts)
            except ValueError:
                parser.error(f"invalid SHELF_HY4_DFLY_DRAFTS: {env_drafts}")
            if opts.dfly_drafts not in (2, 3, 4, 5):
                parser.error("SHELF_HY4_DFLY_DRAFTS must be 2, 3, 4, or 5")
        else:
            opts.dfly_drafts = 4
    if opts.dfly_adaptive is None:
        env_adaptive = os.environ.get("SHELF_HY4_DFLY_ADAPTIVE")
        if env_adaptive is None or env_adaptive == "" or env_adaptive == "0":
            opts.dfly_adaptive = False
        elif env_adaptive == "1":
            opts.dfly_adaptive = True
        else:
            parser.error("SHELF_HY4_DFLY_ADAPTIVE must be 0 or 1")
    env_qsa_index = os.environ.get("SHELF_QSA_INDEX_DTYPE")
    if env_qsa_index not in (None, "int8", "bf16"):
        parser.error("SHELF_QSA_INDEX_DTYPE must be int8 or bf16")
    return opts


def _validate_model_dirs(opts) -> None:
    model_dir = Path(opts.model_dir).resolve()
    if not model_dir.is_dir():
        raise SystemExit(f"model directory not found: {model_dir}")
    opts.model_dir = str(model_dir)

    if opts.dflash2_model_dir:
        dflash2_dir = Path(opts.dflash2_model_dir).resolve()
        if not dflash2_dir.is_dir():
            raise SystemExit(f"dflash2 model directory not found: {dflash2_dir}")
        opts.dflash2_model_dir = str(dflash2_dir)

    if opts.mtp_dir:
        mtp_dir = Path(opts.mtp_dir).resolve()
        if not mtp_dir.is_dir():
            raise SystemExit(f"mtp directory not found: {mtp_dir}")
        opts.mtp_dir = str(mtp_dir)

    if opts.kv_tier_dir:
        kv_tier_path = Path(opts.kv_tier_dir).resolve()
        if kv_tier_path.exists() and not kv_tier_path.is_dir():
            raise SystemExit(f"kv-tier path is not a directory: {kv_tier_path}")
        opts.kv_tier_dir = str(kv_tier_path)

    if opts.loop_adapter:
        loop_path = Path(opts.loop_adapter).resolve()
        if not loop_path.exists():
            raise SystemExit(f"loop adapter path not found: {loop_path}")
        opts.loop_adapter = str(loop_path)

    if opts.logit_bias_file is not None:
        if not opts.logit_bias_file:
            raise SystemExit("--logit-bias-file requires a non-empty path")
        bias_path = Path(opts.logit_bias_file).resolve()
        if not bias_path.is_file():
            raise SystemExit(f"logit bias file not found: {bias_path}")
        if not os.access(bias_path, os.R_OK):
            raise SystemExit(f"logit bias file is not readable: {bias_path}")
        opts.logit_bias_file = str(bias_path)

    if opts.sidecar_v5 is not None:
        sc_path = Path(opts.sidecar_v5).resolve()
        if not sc_path.is_file():
            raise SystemExit(f"sidecar v5 weights not found: {sc_path}")
        opts.sidecar_v5 = str(sc_path)

    if opts.sidecar_config is not None:
        if opts.sidecar_v5 is None:
            raise SystemExit("--sidecar-config requires --sidecar-v5")
        cfg_path = Path(opts.sidecar_config).resolve()
        if not cfg_path.is_file():
            raise SystemExit(f"sidecar config not found: {cfg_path}")
        opts.sidecar_config = str(cfg_path)

    if resolve_vision_enabled(opts):
        try:
            require_vision_dependencies()
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc


def resolve_vision_enabled(opts) -> bool:
    if getattr(opts, "no_vision", False) or os.environ.get("SHELF_DISABLE_VISION") == "1":
        return False
    return getattr(opts, "vision", False) or os.environ.get("SHELF_VISION") == "1"


def speculative_meta(opts) -> dict | None:
    if opts.dfly_dir and (opts.max_concurrent_requests == 1 or os.environ.get("SHELF_HY4_BATCH_DFLY") != "0"):
        return {"method": "dfly2", "drafts": opts.dfly_drafts, "adaptive": bool(opts.dfly_adaptive)}
    if opts.dflash2_model_dir:
        return {"method": "dflash2", "drafts": opts.dflash2_drafts}
    resolved_mtp = opts.mtp
    if resolved_mtp is None:
        config = _load_model_config(opts.model_dir)
        resolved_mtp, _ = resolve_default_mtp(
            opts, config, is_hy4=bool(getattr(opts, "is_hy4", False) or config.get("model_type") == "hy_v4_flash"))
    if resolved_mtp:
        single_gpu = (opts.tensor_parallel == 1 and
                      opts.expert_parallel == 1 and opts.pipeline_parallel == 1)
        ngram_on = bool(not getattr(opts, "no_ngram", False) and (
            getattr(opts, "ngram", False) or single_gpu))
        meta: dict = {
            "method": "mtp",
            "drafts": _resolve_server_mtp_drafts(opts.model_dir, opts.mtp_drafts),
            "ngram": ngram_on,
        }
        if getattr(opts, "mtp_dir", None):
            meta["mtp_dir"] = Path(opts.mtp_dir).name
        return meta
    if getattr(opts, "ngram", False) and not getattr(opts, "no_ngram", False):
        return {"method": "ngram", "drafts": opts.ngram_drafts}
    return None


async def _serve(opts) -> int:
    config = _load_model_config(opts.model_dir)
    model_type = config.get("model_type")
    is_plamo = model_type == "plamo3"
    is_hunyuan_dense = model_type == "hunyuan_v1_dense"
    non_reasoning = is_plamo or is_hunyuan_dense
    is_hy4 = model_type == "hy_v4_flash"
    is_mistral5 = model_type == "mistral5"
    is_inkling2 = model_type == "inkling2_loop"
    if (opts.sidecar_v5 or opts.sidecar_config) and not is_inkling2:
        raise SystemExit("--sidecar-v5 / --sidecar-config は Inkling-2 モデル専用です")
    if is_inkling2:
        if (opts.tensor_parallel != 1 or opts.expert_parallel != 1 or opts.pipeline_parallel != 1 or
                opts.backbone_tp or opts.ngram or opts.mtp is True or opts.mtp_dir or
                opts.dflash2_model_dir or opts.kv_tier_dir or opts.logit_bias_file or
                opts.ja_langmix_guard or opts.kv_cache_dtype not in ("auto", "rotg4", "bf16") or
                opts.reasoning_budget_tokens or opts.default_presence_penalty):
            raise SystemExit("Inkling-2 は単一 GPU と auto / rotg4 / bf16 KV によるテキスト・ツール生成に対応します")
        opts.max_concurrent_requests = 1
        opts.prefix_cache = 0
        opts.prefix_cache_strategy = "off"
        opts.mtp = False
    if is_mistral5:
        if (opts.expert_parallel != 1 or opts.pipeline_parallel != 1 or opts.backbone_tp or
                opts.ngram or opts.mtp is True or opts.mtp_dir or opts.dflash2_model_dir or
                opts.kv_tier_dir or opts.logit_bias_file or opts.ja_langmix_guard or
                opts.kv_cache_dtype not in ("auto", "fp8", "bf16") or opts.reasoning_budget_tokens or
                opts.default_presence_penalty):
            raise SystemExit("Mistral 5 は TP と auto / fp8 / bf16 KV によるテキスト生成に対応します")
        opts.max_concurrent_requests = 1
        opts.prefix_cache = 0
        opts.prefix_cache_strategy = "off"
        opts.mtp = False
    if opts.backbone_tp and (is_hy4 or non_reasoning):
        raise SystemExit("--backbone-tp は Qwen4Exp 用のオプションです")
    if is_hy4:
        if opts.data_parallel > 1:
            raise SystemExit("Hy4-flash は --data-parallel > 1 に対応していません")
        if (opts.expert_parallel > 1 or opts.tensor_parallel > 1) and not opts.placement:
            raise SystemExit("Hy4-flash の複数 GPU 構成には --placement が必要です")
        opts.is_hy4 = True
        if not getattr(opts, "_prefill_chunk_explicit", False):
            opts.prefill_chunk = 1024
        if not 1 <= opts.prefill_chunk <= 4096:
            raise SystemExit("Hy4 の --prefill-chunk は 1〜4096 で指定してください")
        if opts.kv_cache_dtype.startswith("rotg4"):
            raise SystemExit("Hy4-flash の MLA KV は RotG4 に対応していません")
    elif opts.placement or opts.dfly_dir or opts.engram_dir:
        raise SystemExit("Hy4-flash 以外では --placement / --dfly-dir / --engram-dir を指定できません")
    if is_hy4:
        if (opts.ngram or opts.mtp is True or opts.mtp_dir or opts.dflash2_model_dir or
                opts.pipeline_parallel != 1 or opts.ja_langmix_guard or opts.logit_bias_file):
            raise SystemExit("Hy4-flash は --dfly-dir に対応します（--ja-langmix-guard / --logit-bias-file は非対応）")
        if opts.kv_tier_dir is not None or opts.kv_tier_l2_mib is not None or opts.kv_tier_l3_mib is not None:
            raise SystemExit("Hy4-flash は --kv-tier-* に対応していません")
        if opts.default_presence_penalty is not None and opts.default_presence_penalty != 0.0:
            raise SystemExit("Hy4-flash は --default-presence-penalty に対応していません")
        if opts.reasoning_budget_tokens > 0:
            raise SystemExit("Hy4-flash は --reasoning-budget-tokens に対応していません")
        slot_limit = 16 if opts.tensor_parallel > 1 else 32
        if opts.max_concurrent_requests > slot_limit:
            raise SystemExit(f"Hy4-flash の同時リクエスト数は {slot_limit} 以下にしてください")
        opts.max_num_batched_tokens = opts.prefill_chunk
        opts.kv_cache_dtype, opts._kv_cache_dtype_auto = resolve_default_kv_cache_dtype(
            config, opts.kv_cache_dtype, is_hy4=True)
        opts.mtp, opts._mtp_auto = False, (opts.mtp is None)
        if not opts.prefix_cache or opts.prefix_cache_strategy == "off":
            opts.prefix_cache = 0
            opts.prefix_cache_strategy = "off"
            opts.prefix_cache_checkpoints = 0
            opts.prefix_cache_save_interval = 0
        else:
            opts.prefix_cache_strategy = "slot"
            opts.prefix_cache_checkpoints = opts.max_concurrent_requests
            opts.prefix_cache_save_interval = 0
    else:
        opts.kv_cache_dtype, opts._kv_cache_dtype_auto = resolve_default_kv_cache_dtype(
            config, opts.kv_cache_dtype, is_hy4=False,
            kv_tier_enabled=bool(opts.kv_tier_dir))
        opts.mtp, opts._mtp_auto = resolve_default_mtp(opts, config, is_hy4=False)

    initial_max_seq_len, opts._max_seq_len_auto = resolve_default_max_seq_len_target(
        config, opts.max_seq_len, is_plamo=is_plamo, rope_factor=opts.rope_factor)
    if is_plamo:
        if opts._max_seq_len_auto:
            opts.max_seq_len = initial_max_seq_len
        elif opts.max_seq_len > 2048:
            _log("PLaMo 3 requires --max-seq-len <= 2048")
            return 2
    processor = await asyncio.to_thread(
        codec.load_processor, opts.model_dir, max_seq_len=initial_max_seq_len)
    if is_hy4:
        processor._shelf_hy4 = True
        close_ids = processor.encode("</think:opensource>", add_special_tokens=False)
        if len(close_ids) != 1:
            raise SystemExit("Hy4 の思考終了 token が見つかりません")
        processor._shelf_reasoning_close_ids = tuple(close_ids)
        reasoning_capability = {"thinking": True, "effort": True, "close_token": -1}
    elif non_reasoning:
        reasoning_capability = {"thinking": False, "effort": False, "close_token": -1}
    else:
        reasoning_capability = await asyncio.to_thread(codec.reasoning_capability, processor)
    if not non_reasoning and not is_hy4 and not (reasoning_capability["thinking"] and reasoning_capability["effort"]):
        _log("Reasoning is part of the Chat Completions contract, but the "
             "loaded chat template does not support it.")
        _log(f"  probe: {reasoning_capability}")
        return 2

    if 1 <= opts.reasoning_budget_tokens < MIN_RECOMMENDED_REASONING_BUDGET_TOKENS:
        _log(
            f"warning: --reasoning-budget-tokens {opts.reasoning_budget_tokens} "
            f"(< {MIN_RECOMMENDED_REASONING_BUDGET_TOKENS}) degrades reasoning accuracy and is deprecated; "
            f"prefer presence_penalty (default {QWEN4_DEFAULT_PRESENCE_PENALTY} on Qwen4) + soft_close "
            f"with >= {MIN_RECOMMENDED_REASONING_BUDGET_TOKENS} tokens"
        )

    default_presence_penalty = resolve_default_presence_penalty(
        config, opts.default_presence_penalty, is_hy4=is_hy4, non_reasoning=non_reasoning
    )
    soft_close_tokens: tuple[int, ...] = ()
    if not non_reasoning and not is_hy4 and reasoning_capability["close_token"] >= 0:
        soft_close_tokens = await asyncio.to_thread(codec.reasoning_soft_close_ids, processor)

    prompt_processor = await asyncio.to_thread(
        codec.load_processor, opts.model_dir, max_seq_len=initial_max_seq_len)
    if is_hy4:
        prompt_processor._shelf_hy4 = True
    for attr in ("_shelf_reasoning_capability", "_shelf_reasoning_close_ids", "_shelf_reasoning_soft_close_ids"):
        cached = getattr(processor, attr, None)
        if cached is not None and codec.supports_parallel_prepare(prompt_processor):
            setattr(prompt_processor, attr, cached)

    compute = _build_compute_client(opts, is_hy4=is_hy4)
    await compute.start()

    raw_cap_max_seq = getattr(compute.capabilities, "max_seq_len", None)
    cap_max_seq = (
        raw_cap_max_seq
        if isinstance(raw_cap_max_seq, int) and not isinstance(raw_cap_max_seq, bool) and raw_cap_max_seq > 0
        else None
    )
    if opts._max_seq_len_auto:
        opts.max_seq_len = cap_max_seq if cap_max_seq is not None else initial_max_seq_len
        _sync_processor_max_seq_len(processor, opts.max_seq_len)
        _sync_processor_max_seq_len(prompt_processor, opts.max_seq_len)

    quant = config.get("quantization_config") or {}
    warm_plamo_exl3 = (is_plamo and config.get("hidden_size") == 2560
                       and config.get("num_hidden_layers") == 24
                       and quant.get("quant_method") == "exl3"
                       and quant.get("bits") == 4.05
                       and quant.get("head_bits") == 8)
    if (warm_plamo_exl3 and opts.max_concurrent_requests >= 8
            and opts.max_seq_len >= 257
            and opts.max_num_batched_tokens >= 256):
        started = time.monotonic()
        try:
            await compute.generate(list(range(256)), max_new_tokens=1)
        except ComputeError as exc:
            if not compute.is_alive():
                await compute.shutdown()
                raise
            _log(f"PLaMo EXL3 prefill warmup skipped: {exc}")
        else:
            _log(f"PLaMo EXL3 prefill warmup: {time.monotonic() - started:.2f}s")

    vision_encoder = None
    vision_backend = None
    if resolve_vision_enabled(opts):
        if getattr(compute.capabilities, "vision_supported", False):
            vcfg = detect_vision_config(opts.model_dir)
            if vcfg is not None:
                vision_gpu = bool(getattr(compute.capabilities, "vision_gpu", False))
                vision_encoder = Qwen4VisionEncoder(opts.model_dir, vcfg, gpu_mode=vision_gpu)
                vision_backend = "gpu_hip" if vision_gpu else "cpu"
                _log(
                    f"Vision enabled ({vision_backend}, max_pixels={vcfg.max_pixels}, "
                    f"mrope_section={list(vcfg.mrope_section)})"
                )
            else:
                _log("Vision requested, but model directory has no supported vision config/weights; disabled")
        else:
            _log("Vision requested, but compute reported vision_supported=false for this configuration; disabled")

    service = ChatService(
        processor=processor,
        prompt_processor=prompt_processor,
        compute=compute,
        model_name=opts.model,
        max_seq_len=opts.max_seq_len,
        inference_budget_tokens=opts.inference_budget_tokens,
        large_context_tokens=opts.large_context_tokens,
        large_context_inference_budget_tokens=(
            opts.large_context_inference_budget_tokens),
        reasoning_open_token=reasoning_capability.get("open_token", -1),
        reasoning_close_token=reasoning_capability["close_token"],
        supports_reasoning=not non_reasoning,
        vocab_size=int(config.get("text_config", config).get("vocab_size", 0)),
        supported_reasoning_efforts=(
            codec.accepted_reasoning_efforts(processor)
            if not non_reasoning and not is_hy4 else codec.REASONING_EFFORTS),
        default_presence_penalty=default_presence_penalty,
        default_min_p=(tekken.MISTRAL5_DEFAULT_MIN_P if is_mistral5 else 0.0),
        default_temperature=(tekken.MISTRAL5_DEFAULT_TEMPERATURE if is_mistral5 else 0.0),
        default_reasoning_effort=(
            str(reasoning_capability.get("default_effort", tekken.MISTRAL5_DEFAULT_REASONING_EFFORT))
            if is_mistral5
            else (
                str(reasoning_capability.get("default_effort", inkling2.INKLING2_DEFAULT_REASONING_EFFORT))
                if is_inkling2 else codec.DEFAULT_REASONING_EFFORT
            )),
        default_reasoning_budget_tokens=opts.reasoning_budget_tokens,
        default_answer_reserve_tokens=opts.answer_reserve_tokens,
        default_reasoning_close_mode=opts.reasoning_close_mode,
        reasoning_soft_close_tokens=soft_close_tokens,
        vision_encoder=vision_encoder,
    )

    if warm_plamo_exl3 and opts.max_seq_len >= 64:
        started = time.monotonic()
        try:
            chat = parse_chat_request({
                "model": opts.model,
                "messages": [{"role": "user", "content": "warmup"}],
                "max_tokens": 1,
                "chat_template_kwargs": {"source_lang": "en", "target_lang": "ja"},
            }, inference_budget_tokens=service.inference_budget_ceiling)
            await service.complete(chat)
        except (ComputeError, ChatServiceError, OpenAIProtocolError) as exc:
            if not compute.is_alive():
                await compute.shutdown()
                raise
            _log(f"PLaMo EXL3 chat warmup skipped: {exc}")
        else:
            _log(f"PLaMo EXL3 chat warmup: {time.monotonic() - started:.2f}s")

    speculative = speculative_meta(opts)

    can_enforce_thinking = (
        not is_hy4
        and not non_reasoning
        and bool(reasoning_capability["thinking"])
        and reasoning_capability["close_token"] >= 0
    )
    close_length = max(1, len(soft_close_tokens)) if opts.reasoning_close_mode == "soft" else 1
    resolved_thinking_budget, resolved_answer_reserve = (
        resolve_thinking_budget(
            opts.inference_budget_tokens,
            default_reasoning_budget=opts.reasoning_budget_tokens,
            default_answer_reserve=opts.answer_reserve_tokens,
            close_length=close_length,
        )
        if can_enforce_thinking else (0, 0)
    )
    auto_post_thinking_pp = (
        0.0
        if (default_presence_penalty != 0.0 and can_enforce_thinking)
        else default_presence_penalty
    )

    raw_cap_checkpoints = getattr(compute.capabilities, "prefix_cache_checkpoints", None)
    cap_checkpoints = (
        raw_cap_checkpoints
        if isinstance(raw_cap_checkpoints, int) and not isinstance(raw_cap_checkpoints, bool)
        else None
    )
    raw_cap_policy = getattr(compute.capabilities, "prefix_cache_policy", None)
    cap_policy = (
        raw_cap_policy
        if isinstance(raw_cap_policy, str) and raw_cap_policy
        else None
    )
    raw_cap_host_bytes = getattr(compute.capabilities, "prefix_cache_host_bytes", None)
    cap_host_bytes = (
        raw_cap_host_bytes
        if isinstance(raw_cap_host_bytes, int) and not isinstance(raw_cap_host_bytes, bool)
        else 0
    )
    resolved_prefix_checkpoints = (
        cap_checkpoints
        if cap_checkpoints is not None
        else (0 if not compute.capabilities.prefix_cache else opts.prefix_cache_checkpoints)
    )
    resolved_prefix_policy = (
        cap_policy if cap_policy is not None else (
            "keep-all" if opts.prefix_cache_strategy == "slot" else opts.prefix_cache_policy)
    )
    resolved_prefix_host_bytes = cap_host_bytes
    auto_checkpoints = getattr(compute.capabilities, "prefix_cache_checkpoints_auto", None)
    if not isinstance(auto_checkpoints, bool):
        auto_checkpoints = opts.prefix_cache_checkpoints == "auto"
    prefix_checkpoints_mode = "auto" if auto_checkpoints else "explicit"
    prefix_checkpoints_display = (
        f"auto -> {resolved_prefix_checkpoints}"
        if (compute.capabilities.prefix_cache and prefix_checkpoints_mode == "auto"
            and isinstance(resolved_prefix_checkpoints, int))
        else str(resolved_prefix_checkpoints)
    )
    prefix_host_ram_desc = (
        f"{resolved_prefix_host_bytes / (1024 ** 3):.2f} GiB"
        if resolved_prefix_host_bytes >= 1024 ** 3
        else f"{resolved_prefix_host_bytes / (1024 ** 2):.1f} MiB"
    )

    server_meta = {
        "model": opts.model,
        "max_seq_len": opts.max_seq_len,
        "max_seq_len_mode": "auto" if opts._max_seq_len_auto else "explicit",
        "max_concurrent_requests": opts.max_concurrent_requests,
        "max_num_batched_tokens": opts.max_num_batched_tokens,
        "inference_budget": {
            "tokens": opts.inference_budget_tokens,
            "large_context_tokens": opts.large_context_tokens,
            "large_context_inference_budget_tokens":
                opts.large_context_inference_budget_tokens,
            "reasoning_budget_tokens": resolved_thinking_budget,
            "answer_reserve_tokens": resolved_answer_reserve,
            "thinking_budget_tokens": resolved_thinking_budget,
            "reasoning_close_mode": opts.reasoning_close_mode,
        },
        "sampling": {
            "default_presence_penalty": default_presence_penalty,
            "default_post_thinking_presence_penalty": auto_post_thinking_pp,
        },
        "arena_gib": opts.arena_gib,
        "device": opts.device,
        "data_parallel": opts.data_parallel,
        "total_max_concurrent_requests": opts.max_concurrent_requests * opts.data_parallel,
        "tensor_parallel": opts.tensor_parallel,
        "expert_parallel": opts.expert_parallel,
        "backbone_tp": opts.backbone_tp,
        "pipeline_parallel": opts.pipeline_parallel,
        "parallel_mode": "auto" if getattr(opts, "_parallel_auto", False) else "explicit",
        "kv_cache_dtype": opts.kv_cache_dtype,
        "kv_cache_dtype_mode": "auto" if opts._kv_cache_dtype_auto else "explicit",
        "working_set_reserve_gib": opts.working_set_reserve_gib,
        "prefix_cache_strategy": opts.prefix_cache_strategy,
        "prefix_cache_policy": resolved_prefix_policy,
        "prefix_cache_checkpoints": resolved_prefix_checkpoints,
        "prefix_cache_checkpoints_mode": prefix_checkpoints_mode,
        "prefix_cache_checkpoints_display": prefix_checkpoints_display,
        "prefix_cache_host_bytes": resolved_prefix_host_bytes,
        "prefix_cache_save_interval": opts.prefix_cache_save_interval,
        "vision": bool(getattr(service, "vision_supported", vision_encoder is not None)),
        "vision_backend": vision_backend,
        "sidecar_v5": bool(getattr(opts, "sidecar_v5", None)),
        "speculative": speculative,
        "speculative_mode": (
            "explicit"
            if (opts.dflash2_model_dir or opts.dfly_dir or opts.ngram or not opts._mtp_auto)
            else "auto"
        ),
        "reasoning": {
            "enabled": bool(reasoning_capability["thinking"]),
            "default_enable_thinking": bool(reasoning_capability["thinking"]),
            "default_reasoning_effort": (
                reasoning_capability.get("default_effort", codec.DEFAULT_REASONING_EFFORT)
                if reasoning_capability["thinking"] else None),
            "default_preserve_thinking": bool(reasoning_capability["thinking"]),
            "default_reasoning_budget_tokens": resolved_thinking_budget,
            "default_answer_reserve_tokens": opts.answer_reserve_tokens if can_enforce_thinking else 0,
            "default_reasoning_close_mode": opts.reasoning_close_mode,
            "soft_close_tokens": len(soft_close_tokens) if len(soft_close_tokens) >= 2 else 0,
            "reasoning_efforts": (
                list(service.supported_reasoning_efforts)
                if reasoning_capability["thinking"] else []),
        },
    }

    if is_hy4:
        server_meta["reasoning"]["default_reasoning_effort"] = "medium"
        server_meta["reasoning"]["default_native_effort"] = "high"
        server_meta["inference_budget"]["reasoning_budget_tokens"] = 0
        server_meta["inference_budget"]["answer_reserve_tokens"] = 0
        server_meta["inference_budget"]["thinking_budget_tokens"] = 0
    app = create_app(service, compute, server_meta, api_key=opts.api_key)
    runner = _http_runner(app)
    await runner.setup()
    site = web.TCPSite(runner, opts.host, opts.port)
    await site.start()

    address = f"http://{opts.host}:{opts.port}"
    _log("")
    _log("Shelf Server")
    _log("")
    _log(_banner("Model:", f"{opts.model} ({Path(opts.model_dir).name})"))
    _log(_banner("Endpoint:", f"{address}/v1"))
    context_display = f"{opts.max_seq_len} (auto)" if opts._max_seq_len_auto else str(opts.max_seq_len)
    _log(_banner("Context:", context_display))
    replica_width = opts.pipeline_parallel * opts.expert_parallel * opts.tensor_parallel
    if replica_width > 1:
        parallel_parts = []
        if opts.pipeline_parallel > 1:
            parallel_parts.append(f"PP={opts.pipeline_parallel}")
        if opts.expert_parallel > 1 or opts.tensor_parallel > 1:
            parallel_parts.append(f"TP={opts.tensor_parallel}")
            parallel_parts.append(f"EP={opts.expert_parallel}")
        if opts.backbone_tp > 0:
            parallel_parts.append(f"BB-TP={opts.backbone_tp}")
        parallel_suffix = " (auto)" if getattr(opts, "_parallel_auto", False) else ""
        _log(_banner("Parallel:", f"{', '.join(parallel_parts)} (devices: {opts.device}){parallel_suffix}"))
    if opts.data_parallel > 1:
        groups = partition_replica_devices(opts.device.split(","), opts.data_parallel, replica_width)
        group_desc = ", ".join(f"[{g}]" for g in groups)
        _log(_banner("Data parallel:", f"{opts.data_parallel} replicas (devices: {group_desc})"))
        _log(_banner("Concurrency:",
                     f"{opts.max_concurrent_requests} / replica "
                     f"({opts.max_concurrent_requests * opts.data_parallel} cluster total)"))
    else:
        _log(_banner("Concurrency:", str(opts.max_concurrent_requests)))
    _log(_banner("Token budget:", str(opts.max_num_batched_tokens)))
    kv_dtype_display = (
        f"{opts.kv_cache_dtype} (auto)" if opts._kv_cache_dtype_auto else opts.kv_cache_dtype
    )
    _log(_banner("KV dtype:", kv_dtype_display))
    _log(_banner("Prefix cache:",
                 f"{'enabled' if compute.capabilities.prefix_cache else 'disabled'} "
                 f"(strategy={opts.prefix_cache_strategy}, "
                 f"policy={resolved_prefix_policy}, "
                 f"checkpoints={prefix_checkpoints_display}, "
                 f"host_ram={prefix_host_ram_desc}, "
                 f"save_interval={opts.prefix_cache_save_interval}, "
                 f"capabilities.prefix_cache="
                 f"{str(compute.capabilities.prefix_cache).lower()})"))
    if opts.dflash2_model_dir:
        _log(_banner("Speculative:", f"DFlash2 ({opts.dflash2_drafts} drafts)"))
        _log(_banner("Draft model:", Path(opts.dflash2_model_dir).name))
    elif opts.mtp:
        mtp_drafts = (speculative["drafts"] if speculative
                      else _resolve_server_mtp_drafts(opts.model_dir, opts.mtp_drafts))
        parts = [f"{mtp_drafts} drafts"]
        if speculative and speculative.get("ngram"):
            parts.append("ngram=on")
        if opts._mtp_auto:
            parts.append("auto")
        _log(_banner("Speculative:", f"MTP ({', '.join(parts)})"))
        if getattr(opts, "mtp_dir", None):
            _log(_banner("MTP drafter:", Path(opts.mtp_dir).name))
    elif speculative and speculative.get("method") == "dfly2":
        adaptive_suffix = ", adaptive" if speculative.get("adaptive") else ""
        _log(_banner("Speculative:", f"DFly2 ({speculative['drafts']} drafts{adaptive_suffix})"))
        _log(_banner("Draft model:", Path(opts.dfly_dir).name))
    elif speculative and speculative.get("method") == "ngram":
        _log(_banner("Speculative:", f"N-gram ({speculative['drafts']} drafts)"))
    else:
        spec_off = "off (--no-mtp)" if (not opts._mtp_auto and opts.mtp is False) else "off"
        _log(_banner("Speculative:", spec_off))
    if getattr(opts, "kv_tier_dir", None):
        l2_desc = opts.kv_tier_l2_mib if opts.kv_tier_l2_mib is not None else 1024
        l3_desc = opts.kv_tier_l3_mib if opts.kv_tier_l3_mib is not None else 8192
        _log(_banner("KV tier:", f"{opts.kv_tier_dir} (L2={l2_desc} MiB, L3={l3_desc} MiB)"))
    thinking_desc = (
        f"thinking {resolved_thinking_budget}, answer reserve {resolved_answer_reserve}, "
        f"close={opts.reasoning_close_mode}"
        if resolved_thinking_budget > 0
        else f"thinking unlimited, default answer reserve {opts.answer_reserve_tokens}, "
             f"close={opts.reasoning_close_mode}"
    )
    _log(_banner("Inference budget:",
                 f"{opts.inference_budget_tokens} tokens ({thinking_desc})"))
    if opts.large_context_tokens > 0 and not is_hy4:
        large_thinking, _ = (
            resolve_thinking_budget(
                opts.large_context_inference_budget_tokens,
                default_reasoning_budget=opts.reasoning_budget_tokens,
                default_answer_reserve=opts.answer_reserve_tokens,
                close_length=close_length,
            )
            if can_enforce_thinking else (0, 0)
        )
        large_desc = f"thinking {large_thinking}" if large_thinking > 0 else "thinking unlimited"
        _log(_banner(f"  prompt > {opts.large_context_tokens}:",
                     f"{opts.large_context_inference_budget_tokens} tokens ({large_desc})"))
    if default_presence_penalty != 0.0 and can_enforce_thinking:
        _log(_banner("Presence penalty:",
                     f"{default_presence_penalty:g} (default; post_thinking 0.0)"))
    else:
        _log(_banner("Presence penalty:", f"{default_presence_penalty:g} (default)"))
    if not is_hy4 and reasoning_capability["thinking"] and reasoning_capability["close_token"] < 0:
        _log("  thinking budget is not enforced "
             "(the reasoning close tag is not one token)")
    if reasoning_capability["thinking"]:
        _log(_banner("Reasoning:",
                     f"enabled (thinking on, effort "
                     f"{server_meta['reasoning']['default_reasoning_effort']}, preserve_thinking on)"))
        _log(_banner("Efforts:", ", ".join(server_meta["reasoning"]["reasoning_efforts"])))
    else:
        _log(_banner("Reasoning:", "disabled"))
    _log("")
    if is_hy4:
        _log(_banner("Hy4-flash:", f"DFly2={bool(speculative)}"
                     f"{' (adaptive)' if opts.dfly_adaptive and speculative else ''}, SSE"))
    elif is_plamo:
        _log(_banner("Supported:",
                     "Chat Completions, Responses, SSE, translation, sampling, "
                     "concurrency, cancel"))
        _log(_banner("Unsupported:", "structured output, strict tools"))
    elif is_inkling2:
        sc_desc = f"enabled ({Path(opts.sidecar_v5).name})" if opts.sidecar_v5 else "off"
        _log(_banner("Sidecar v5:", sc_desc))
        _log(_banner("Supported:",
                     "Chat Completions, Responses, SSE, tools, reasoning, sampling, cancel"))
        _log(_banner("Unsupported:", "structured output, strict tools, presence_penalty"))
    else:
        _log(_banner("Supported:",
                     "Chat Completions, Responses, SSE, tools, reasoning, sampling, "
                     "concurrency, cancel"))
        _log(_banner("Structured output:",
                     "json_object, json_schema, strict tools (requires xgrammar)"))
    _log("")
    _log("Ready.")

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError, ValueError):
            pass

    await stop.wait()
    _log("Shelf Server shutting down...")
    await runner.cleanup()
    return 0


def main(argv=None) -> int:
    opts = parse_args(argv)
    _validate_model_dirs(opts)
    opts.compute = _resolve_compute_binary(opts.compute)
    if not Path(opts.compute).is_file():
        _log(f"shelf-compute not found: {opts.compute}")
        return 2
    try:
        return asyncio.run(_serve(opts))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
