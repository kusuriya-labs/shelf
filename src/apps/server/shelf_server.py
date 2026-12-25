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

from serverlib import anthropic_protocol, muse_glimmer, openai_protocol, responses_protocol  # noqa: E402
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


_QWEN4_MODEL_TYPES = (
    "qwen4", "qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision",
    "qwen4_exp", "qwen4_exp_text",
)

DEFAULT_AUTO_MAX_SEQ_LEN_CAP = 131072

QWEN4_DEFAULT_PRESENCE_PENALTY = 1.5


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


def resolve_default_parallelism(opts, devices: list[str]) -> int:
    model_type = _load_model_config(opts.model_dir).get("model_type")
    if model_type == "inkling2_loop":
        raise ValueError("inkling2_loop does not support multi-GPU execution; use a single --device")
    if model_type in ("plamo3", "hunyuan_v1_dense"):
        raise ValueError(
            f"{model_type} does not support multi-GPU TP; use a single --device or "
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
        tp = data["tensor_parallel"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("invalid shelf-compute --resolve-parallel response") from exc
    if type(tp) is not int or tp < 1 or tp & (tp - 1) or tp != len(devices):
        raise ValueError("invalid shelf-compute parallel degrees")
    return tp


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
    replica_width = opts.tensor_parallel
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
    replica_width = opts.tensor_parallel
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
        if getattr(opts, "kv_cache_dtype", "auto") != "auto":
            argv += ["--kv-cache-dtype", opts.kv_cache_dtype]
        if getattr(opts, "mtp", None) is False:
            argv.append("--no-mtp")
        if getattr(opts, "moe_cpu", False):
            argv.append("--moe-cpu")
        if getattr(opts, "moe_host_experts", None) is not None:
            argv += ["--moe-host-experts", str(opts.moe_host_experts)]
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
    vision_device = getattr(opts, "vision_device", os.environ.get("SHELF_VISION_DEVICE", "auto"))
    if config.get("model_type") == "mistral5":
        max_seq_arg = "auto" if opts.max_seq_len in (None, "auto") else str(opts.max_seq_len)
        max_conc = int(getattr(opts, "max_concurrent_requests", 1))
        requested_drafts = getattr(opts, "mtp_drafts", None)
        if not 1 <= max_conc <= 32 or (requested_drafts is not None and not 0 <= requested_drafts <= 3):
            raise SystemExit("Mistral 5 の同時要求数は 1〜32、下書き数は 0〜3 で指定してください")
        argv = [
            opts.compute, "mistral5", "serve",
            "--model-dir", opts.model_dir,
            "--device", str(opts.device),
            "--max-seq-len", max_seq_arg,
            "--kv-cache-dtype", opts.kv_cache_dtype,
            "--max-concurrent-requests", str(max_conc),
            "--prefix-cache", str(getattr(opts, "prefix_cache", 1)),
            "--prefix-cache-save-interval", str(getattr(opts, "prefix_cache_save_interval", 4096)),
            "--prefix-cache-max-entries", str(128 if getattr(opts, "prefix_cache_max_entries", "auto") == "auto" else opts.prefix_cache_max_entries),
        ]
        if resolve_vision_enabled(opts):
            argv.append("--vision")
            argv += ["--vision-device", vision_device]
        if getattr(opts, "mtp", None) is True:
            argv.append("--mtp")
        elif getattr(opts, "mtp", None) is False and requested_drafts is None:
            argv.append("--no-mtp")
        if requested_drafts is not None:
            argv += ["--mtp-drafts", str(requested_drafts)]
        if getattr(opts, "spec_verify_budget", 0):
            argv += ["--spec-verify-budget", str(opts.spec_verify_budget)]
        if getattr(opts, "spec_budget_policy", "auto") != "auto":
            argv += ["--spec-budget-policy", opts.spec_budget_policy]
        if getattr(opts, "mtp_kv_cache_dtype", "auto") != "auto":
            argv += ["--mtp-kv-cache-dtype", opts.mtp_kv_cache_dtype]
        if opts.arena_gib not in (None, "auto"):
            argv += ["--arena-gib", str(opts.arena_gib)]
        return argv
    if config.get("model_type") == "inkling2_loop":
        resolved_kv_dtype = "rotg4" if opts.kv_cache_dtype == "auto" else opts.kv_cache_dtype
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
    max_seq_arg = "auto" if opts.max_seq_len in (None, "auto") else str(opts.max_seq_len)
    argv = [
        opts.compute,
        "--model-dir", opts.model_dir,
        "--serve-stdio",
        "--max-seq-len", max_seq_arg,
        "--arena-gib", str(opts.arena_gib),
        "--page-tokens", str(opts.page_tokens),
        "--device", str(opts.device),
        "--kv-cache-dtype", opts.kv_cache_dtype,
        "--kv-l2-cache-mb", str(opts.kv_l2_cache_mb),
        "--max-concurrent-requests", str(opts.max_concurrent_requests),
        "--max-num-batched-tokens", str(opts.max_num_batched_tokens),
        "--working-set-reserve-gib", str(opts.working_set_reserve_gib),
        "--rope-factor", opts.rope_factor,
        "--prefix-cache", str(opts.prefix_cache),
        "--prefix-cache-max-entries", str(opts.prefix_cache_max_entries),
        "--prefix-cache-policy", opts.prefix_cache_policy,
        "--prefix-cache-save-interval", str(opts.prefix_cache_save_interval),
    ]
    sidecar_reserve_mb = int(getattr(opts, "_sidecar_vram_reserve_mb", 0) or 0)
    if sidecar_reserve_mb > 0:
        argv += ["--sidecar-vram-reserve-mb", str(sidecar_reserve_mb)]
    if opts.kv_vram_tokens is not None:
        argv += ["--kv-vram-tokens", str(opts.kv_vram_tokens)]
    if getattr(opts, "kv_tier_dir", None):
        argv += ["--kv-tier-dir", opts.kv_tier_dir]
    if opts.prefill_chunk is not None:
        argv += ["--prefill-chunk", str(opts.prefill_chunk)]
    if opts.prefill_decode_interval is not None:
        argv += ["--prefill-decode-interval", str(opts.prefill_decode_interval)]
    if opts.dflash2_model_dir:
        argv += ["--dflash2-model-dir", opts.dflash2_model_dir]
        if opts.dflash2_drafts is not None:
            argv += ["--dflash2-drafts", str(opts.dflash2_drafts)]
        argv += ["--dflash2-tree-budget", str(opts.dflash2_tree_budget)]
        if opts.dflash2_adaptive:
            argv.append("--dflash2-adaptive")
        else:
            argv.append("--no-dflash2-adaptive")
        if opts.dflash2_max_sessions > 0:
            argv += ["--dflash2-max-sessions", str(opts.dflash2_max_sessions)]
    if opts.mtp is True:
        argv.append("--mtp")
    elif opts.mtp is False and getattr(opts, "mtp_drafts", None) is None:
        argv.append("--no-mtp")
    if getattr(opts, "mtp_drafts", None) is not None:
        argv += ["--mtp-drafts", str(opts.mtp_drafts)]
    if getattr(opts, "spec_verify_budget", 0):
        argv += ["--spec-verify-budget", str(opts.spec_verify_budget)]
    if getattr(opts, "spec_budget_policy", "auto") != "auto":
        argv += ["--spec-budget-policy", opts.spec_budget_policy]
    if resolve_vision_enabled(opts):
        argv.append("--vision")
        argv += ["--vision-device", vision_device]
    elif getattr(opts, "no_vision", False):
        argv.append("--no-vision")
    if opts.no_ngram:
        argv.append("--no-ngram")
    elif opts.ngram:
        argv.append("--ngram-cache" if getattr(opts, "ngram_cache", False) else "--ngram")
    if opts.tensor_parallel > 1:
        argv += ["--tensor-parallel", str(opts.tensor_parallel)]
    if opts.moe_cpu:
        argv.append("--moe-cpu")
    if opts.moe_host_experts is not None:
        argv += ["--moe-host-experts", str(opts.moe_host_experts)]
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
                service, "default_reasoning_effort", codec.DEFAULT_REASONING_EFFORT),
            allow_namespaces=getattr(service, "muse_glimmer", False))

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
            prepared = await _prepare_chat(service, chat)
            try:
                compute = request.app.get("compute")
                if isinstance(compute, ReplicaRouter) and not compute.is_alive():
                    raise ComputeUnavailableError("no healthy compute replicas available")
                return await stream_anthropic_message(request, service, chat, prepared)
            finally:
                cleanup_mm_payload(getattr(prepared, "mm_payload_path", None))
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
    meta["vision_supported"] = bool(getattr(service, "vision_supported", False))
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
    alive = getattr(compute, "fatal_error", None) is None and compute.is_alive()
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
    if getattr(compute, "fatal_error", None) is not None or not compute.is_alive():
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


async def handle_sidecar_v7_status(request: web.Request) -> web.Response:
    compute = request.app["compute"]
    out = {}
    if hasattr(compute, "sidecar_v6"):
        try:
            out["sidecar_v6"] = await compute.sidecar_v6("status")
        except Exception as exc:
            out["sidecar_v6_error"] = str(exc)
    if hasattr(compute, "sidecar_v7"):
        try:
            out["qsa"] = await compute.sidecar_v7("qsa_stats")
        except Exception as exc:
            out["qsa_error"] = str(exc)
        try:
            out["ple"] = await compute.sidecar_v7("ple_stats")
        except Exception as exc:
            out["ple_error"] = str(exc)
    last_act = float(request.app.get("last_activity_ts", time.monotonic()))
    out["idle_sec"] = round(max(0.0, time.monotonic() - last_act), 2)
    out["inflight_requests"] = int(request.app.get("inflight_requests", 0))
    trainer_info = request.app.get("sidecar_v7_trainer_info")
    if trainer_info is not None:
        proc = trainer_info.get("process")
        work_dir = trainer_info.get("work_dir")
        sleep_state = None
        if work_dir:
            sp = Path(work_dir) / "sleep_state.json"
            if sp.is_file():
                try:
                    sleep_state = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    sleep_state = None
        out["online_trainer"] = {
            "enabled": bool(trainer_info.get("enabled", False)),
            "running": bool(proc is not None and proc.poll() is None),
            "pid": proc.pid if (proc is not None and proc.poll() is None) else None,
            "train_gpus": trainer_info.get("train_gpus", []),
            "telemetry_dir": trainer_info.get("telemetry_dir"),
            "work_dir": work_dir,
            "sleep_state": sleep_state,
        }
    return web.json_response({"ok": True, "status": out})


async def handle_kv_bank_status(request: web.Request) -> web.Response:
    compute = request.app["compute"]
    if not hasattr(compute, "kv_bank"):
        return web.json_response({"ok": False, "error": "kv_bank unavailable"}, status=501)
    try:
        st = await compute.kv_bank("status")
        lst = await compute.kv_bank("list")
    except Exception as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=500)
    return web.json_response({
        "ok": True,
        "path": request.app.get("kv_bank_path"),
        "status": st,
        "chunks": lst.get("chunks", []),
    })


async def handle_kv_bank_tombstone(request: web.Request) -> web.Response:
    compute = request.app["compute"]
    if not hasattr(compute, "kv_bank"):
        return web.json_response({"ok": False, "error": "kv_bank unavailable"}, status=501)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "invalid json"}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"ok": False, "error": "json object required"}, status=400)
    kw = {"tombstone": bool(body.get("tombstone", True))}
    if "role" in body and body["role"]:
        kw["role"] = str(body["role"])
    if "tag" in body and body["tag"]:
        kw["tag"] = str(body["tag"])
    elif "chunk_id" in body:
        kw["chunk_id"] = int(body["chunk_id"])
    else:
        return web.json_response({"ok": False, "error": "chunk_id or tag required"}, status=400)
    try:
        res = await compute.kv_bank("tombstone", **kw)
    except Exception as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=500)
    return web.json_response({"ok": True, "result": res})


async def handle_kv_bank_compact(request: web.Request) -> web.Response:
    compute = request.app["compute"]
    if not hasattr(compute, "kv_bank"):
        return web.json_response({"ok": False, "error": "kv_bank unavailable"}, status=501)
    kw: dict[str, Any] = {"max_pages": 0}
    try:
        body = await request.json()
        if isinstance(body, dict):
            if "max_pages" in body:
                kw["max_pages"] = int(body["max_pages"])
            if "redundancy_qsa_th" in body:
                kw["redundancy_qsa_th"] = float(body["redundancy_qsa_th"])
    except Exception:
        pass
    try:
        res = await compute.kv_bank("compact", **kw)
    except Exception as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=500)
    return web.json_response({"ok": True, "result": res})


async def handle_kv_bank_save(request: web.Request) -> web.Response:
    compute = request.app["compute"]
    if not hasattr(compute, "kv_bank"):
        return web.json_response({"ok": False, "error": "kv_bank unavailable"}, status=501)
    path = request.app.get("kv_bank_path")
    try:
        body = await request.json()
        if isinstance(body, dict) and body.get("path"):
            path = str(body["path"])
    except Exception:
        pass
    if not path:
        return web.json_response({"ok": False, "error": "kv_bank path not configured"}, status=400)
    try:
        res = await compute.kv_bank("save", path=path)
    except Exception as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=500)
    return web.json_response({"ok": True, "result": res})


async def handle_kv_bank_hot(request: web.Request) -> web.Response:
    compute = request.app["compute"]
    if not hasattr(compute, "kv_bank"):
        return web.json_response({"ok": False, "error": "kv_bank unavailable"}, status=501)
    min_hits = int(request.query.get("min_hits", "2"))
    max_chunks = int(request.query.get("max_chunks", "64"))
    try:
        res = await compute.kv_bank("export_hot", min_hits=min_hits, max_chunks=max_chunks)
    except Exception as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=500)
    return web.json_response({
        "ok": True,
        "hot_count": res.get("hot_count", 0),
        "hot_chunks": res.get("hot_chunks", []),
    })


async def handle_kv_bank_export_hot(request: web.Request) -> web.Response:
    compute = request.app["compute"]
    if not hasattr(compute, "kv_bank"):
        return web.json_response({"ok": False, "error": "kv_bank unavailable"}, status=501)
    min_hits = 2
    max_chunks = 64
    out_path = ""
    try:
        body = await request.json()
        if isinstance(body, dict):
            min_hits = int(body.get("min_hits", min_hits))
            max_chunks = int(body.get("max_chunks", max_chunks))
            if body.get("out_path"):
                out_path = str(body["out_path"])
    except Exception:
        pass
    kw = {"min_hits": min_hits, "max_chunks": max_chunks}
    if out_path:
        kw["out_path"] = out_path
    try:
        res = await compute.kv_bank("export_hot", **kw)
    except Exception as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=500)
    return web.json_response({"ok": True, "result": res})


async def handle_sidecar_v7_sleep(request: web.Request) -> web.Response:
    trainer_info = request.app.get("sidecar_v7_trainer_info")
    work_dir = trainer_info.get("work_dir") if isinstance(trainer_info, dict) else None
    if not work_dir:
        return web.json_response({"ok": False, "error": "sidecar_v7 work_dir not configured"}, status=400)
    reason = "manual_api"
    try:
        body = await request.json()
        if isinstance(body, dict) and body.get("reason"):
            reason = str(body["reason"])
    except Exception:
        pass
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    trig = wd / "sleep_now.trigger"
    trig.write_text(json.dumps({"reason": reason, "ts": time.time()}), encoding="utf-8")
    return web.json_response({"ok": True, "triggered": True, "trigger_file": str(trig), "reason": reason})


async def handle_sidecar_v7_reload(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "invalid json"}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"ok": False, "error": "json object required"}, status=400)
    compute = request.app["compute"]
    applied = {}
    try:
        if "qsa_path" in body or "fallback_mass_th" in body or "qsa_enabled" in body:
            qkw = {}
            if "qsa_path" in body and body["qsa_path"]:
                qkw["qsa_path"] = str(body["qsa_path"])
            if "qsa_enabled" in body:
                qkw["enabled"] = bool(body["qsa_enabled"])
            if "fallback_mass_th" in body:
                qkw["fallback_mass_th"] = float(body["fallback_mass_th"])
            if "pin_recent_tokens" in body:
                qkw["pin_recent_tokens"] = int(body["pin_recent_tokens"])
            if "sparse_prefill" in body:
                qkw["sparse_prefill"] = bool(body["sparse_prefill"])
            if qkw:
                applied["qsa"] = await compute.sidecar_v7("qsa_set", **qkw)
        ple_keys = (
            "shallow_ple_path", "shallow_ple_enabled", "shallow_ple_shuffled", "shallow_ple_alpha",
        )
        if any(k in body for k in ple_keys):
            pkw = {}
            if "shallow_ple_path" in body and body["shallow_ple_path"]:
                pkw["shallow_ple_path"] = str(body["shallow_ple_path"])
                pkw.setdefault("shallow_ple_enabled", True)
            if "shallow_ple_enabled" in body:
                pkw["shallow_ple_enabled"] = bool(body["shallow_ple_enabled"])
            if "shallow_ple_shuffled" in body:
                pkw["shallow_ple_shuffled"] = bool(body["shallow_ple_shuffled"])
            if "shallow_ple_alpha" in body:
                pkw["shallow_ple_alpha"] = float(body["shallow_ple_alpha"])
            if pkw:
                applied["shallow_ple"] = await compute.sidecar_v7("ple_set", **pkw)
        sv6_keys = ("weights_path", "loop_lora_path", "sleep_lora_path",
                    "loop_lora_scale", "sleep_lora_scale", "harness_guard",
                    "surgical_loop_mode", "surgical_margin_th",
                    "surgical_tap_cos_th", "loop_cooldown_steps",
                    "loop_budget_cutoff", "loop_max_extra_passes",
                    "stop_to_answer_enabled", "stop_hard_budget_ratio",
                    "stop_min_answer_reserve", "stop_repeat_trigger",
                    "rollback_enabled", "rollback_anchor_step",
                    "rollback_min_step", "rollback_max_step",
                    "rollback_max_events", "rollback_temp_boost",
                    "rollback_boost_steps")
        if any(k in body for k in sv6_keys):
            skw = {}
            if any(k in body for k in ("weights_path", "loop_lora_path", "sleep_lora_path", "surgical_loop_mode")):
                skw["enabled"] = True
            for k in sv6_keys:
                if k in body and body[k] is not None:
                    skw[k] = body[k]
            applied["sidecar_v6"] = await compute.sidecar_v6("set", **skw)
        dlora_keys = ("dflash_lora_path", "dflash_lora_enabled", "dflash_lora_alpha")
        if any(k in body for k in dlora_keys):
            dkw = {}
            if "dflash_lora_path" in body and body["dflash_lora_path"]:
                dkw["path"] = str(body["dflash_lora_path"])
                dkw.setdefault("enabled", True)
            if "dflash_lora_enabled" in body:
                dkw["enabled"] = bool(body["dflash_lora_enabled"])
            if "dflash_lora_alpha" in body:
                dkw["alpha"] = float(body["dflash_lora_alpha"])
            if dkw:
                applied["dflash_lora"] = await compute.sidecar_v7("dflash_lora_set", **dkw)
        ds_keys = ("dstreamer_path", "dstreamer_enabled", "dstreamer_draft_tokens", "dstreamer_alpha")
        if any(k in body for k in ds_keys):
            dskw = {}
            if "dstreamer_path" in body and body["dstreamer_path"]:
                dskw["path"] = str(body["dstreamer_path"])
                dskw.setdefault("enabled", True)
            if "dstreamer_enabled" in body:
                dskw["enabled"] = bool(body["dstreamer_enabled"])
            if "dstreamer_draft_tokens" in body:
                dskw["draft_tokens"] = int(body["dstreamer_draft_tokens"])
            if "dstreamer_alpha" in body:
                dskw["alpha"] = float(body["dstreamer_alpha"])
            if dskw:
                applied["dstreamer"] = await compute.sidecar_v7("dstreamer_set", **dskw)
    except Exception as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=500)
    return web.json_response({"ok": True, "applied": applied})


def create_app(service: ChatService, compute,
               server_meta: dict | None = None,
               systemone_service: SystemOneService | None = None,
               *,
               api_key: str | None = None) -> web.Application:
    @web.middleware
    async def activity_middleware(request: web.Request, handler):
        path = request.path
        tracked = path in ("/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/systemone")
        if tracked:
            request.app["inflight_requests"] = int(request.app.get("inflight_requests", 0)) + 1
            request.app["last_activity_ts"] = time.monotonic()
        try:
            return await handler(request)
        finally:
            if tracked:
                request.app["inflight_requests"] = max(0, int(request.app.get("inflight_requests", 1)) - 1)
                request.app["last_activity_ts"] = time.monotonic()

    middlewares = [activity_middleware]
    if api_key is not None:
        middlewares.append(make_api_key_middleware(api_key))
    app = web.Application(
        client_max_size=_MAX_BODY_BYTES,
        middlewares=middlewares,
    )
    app["last_activity_ts"] = time.monotonic()
    app["inflight_requests"] = 0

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
    app.router.add_get("/v1/sidecar_v7/status", handle_sidecar_v7_status)
    app.router.add_post("/v1/sidecar_v7/sleep", handle_sidecar_v7_sleep)
    app.router.add_post("/v1/sidecar_v7/reload", handle_sidecar_v7_reload)
    app.router.add_get("/v1/kv_bank/status", handle_kv_bank_status)
    app.router.add_post("/v1/kv_bank/tombstone", handle_kv_bank_tombstone)
    app.router.add_post("/v1/kv_bank/compact", handle_kv_bank_compact)
    app.router.add_post("/v1/kv_bank/save", handle_kv_bank_save)
    app.router.add_get("/v1/kv_bank/hot", handle_kv_bank_hot)
    app.router.add_post("/v1/kv_bank/export_hot", handle_kv_bank_export_hot)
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
    if text in ("auto", "bf16", "fp8", "octave", "rotg4"):
        return text
    if re.fullmatch(r"rotg4:(?:k[45]v4(?::s16)?|s16)", text):
        return text
    raise argparse.ArgumentTypeError(
        "expected auto, bf16, fp8, octave, rotg4, or a valid rotg4[:k4v4|k5v4][:s16] format"
    )


def mtp_kv_cache_dtype_value(text: str):
    if text == "octave":
        raise argparse.ArgumentTypeError("Mistral 5 の MTP KV は octave に対応していません")
    return kv_cache_dtype_value(text)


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


def power_of_two_value(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if parsed < 1 or parsed & (parsed - 1):
        raise argparse.ArgumentTypeError("expected a power of two: 1, 2, 4, 8, ...")
    return parsed


_SERVER_BASIC_OPTIONS = frozenset({
    "--model-dir", "--model", "--host", "--port", "--api-key",
    "--vision", "--no-vision", "--vision-device", "--max-seq-len", "--max-num-batched-tokens",
    "--prefill-chunk", "--max-concurrent-requests", "--inference-budget-tokens",
    "--default-presence-penalty", "--arena-gib", "--device", "--data-parallel",
    "--tensor-parallel", "--kv-cache-dtype", "--page-tokens", "--prefix-cache",
    "--mtp", "--no-mtp", "--mtp-drafts", "--spec-verify-budget", "--compute",
    "--help", "--help-all",
})
_SERVER_DEBUG_OPTIONS = frozenset({
    "--ja-langmix-guard",
})
_SERVER_TIER_TITLES = {
    "basic": "Basic options",
    "advanced": "Advanced options",
    "debug": "Debug / experimental options",
}


class _ServerHelpAction(argparse.Action):
    def __init__(self, option_strings, dest, all_tiers: bool = False, **kwargs):
        kwargs.setdefault("default", argparse.SUPPRESS)
        super().__init__(option_strings, dest, nargs=0, **kwargs)
        self.all_tiers = all_tiers

    def __call__(self, parser, namespace, values, option_string=None):
        if self.all_tiers:
            if parser._basic_only:
                build_server_parser().print_help()
            else:
                parser.print_help()
        elif parser._basic_only:
            parser.print_help()
        else:
            build_server_parser(basic_only=True).print_help()
        parser.exit()


class _ServerArgumentParser(argparse.ArgumentParser):
    def __init__(self, basic_only: bool):
        epilog = "Use --help-all to show Basic, Advanced, and Debug / experimental options." if basic_only else None
        super().__init__(description="Shelf Server", add_help=False, epilog=epilog)
        self._basic_only = basic_only
        self._tier_groups = {
            tier: self.add_argument_group(title)
            for tier, title in _SERVER_TIER_TITLES.items()
            if not basic_only or tier == "basic"
        }

    def add_argument(self, *args, **kwargs):
        option = next((arg for arg in args if arg.startswith("--")), args[0])
        if option in _SERVER_BASIC_OPTIONS:
            tier = "basic"
        elif option in _SERVER_DEBUG_OPTIONS:
            tier = "debug"
        else:
            tier = "advanced"
        if self._basic_only and tier != "basic":
            return None
        return self._tier_groups[tier].add_argument(*args, **kwargs)


def build_server_parser(basic_only: bool = False):
    parser = _ServerArgumentParser(basic_only=basic_only)
    parser.add_argument("-h", "--help", action=_ServerHelpAction, help="show Basic options")
    parser.add_argument("--help-all", action=_ServerHelpAction, all_tiers=True,
                        help="show all help tiers")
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
                        help="Qwen4 / Mistral 5 / MuseGlimmer 1.5 の画像入力を有効にする（既定 OFF、SHELF_VISION=1 でも有効化可）")
    parser.add_argument("--no-vision", action="store_true",
                        help="Vision を明示的に無効にする（--vision / SHELF_VISION=1 を上書き）")
    parser.add_argument("--vision-device", choices=("auto", "gpu", "cpu"),
                        default=os.environ.get("SHELF_VISION_DEVICE", "auto"),
                        help="Vision 実行場所: auto | gpu | cpu（既定 auto、SHELF_VISION_DEVICE も可）")
    parser.add_argument("--vision-cpu-dtype", choices=("auto", "fp32", "int8", "bf16"),
                        default=os.environ.get("SHELF_VISION_CPU_DTYPE", "auto"),
                        help="CPU ViT の計算形式: auto | fp32 | int8 | bf16（既定 auto）")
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
    parser.add_argument("--default-presence-penalty", type=float, default=None,
                        help="default presence_penalty when omitted by client in [-2, 2] "
                             f"(default: {QWEN4_DEFAULT_PRESENCE_PENALTY:g} on Qwen4 / Qwen3.8-Flash-Next, 0.0 on other models)")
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
                             "TP on supported models; otherwise "
                             "count must match data_parallel * tensor_parallel "
                             "(default 0; "
                             "auto-assigned 0..N-1 when --data-parallel > 1)")
    parser.add_argument("--data-parallel", dest="data_parallel", type=int, default=None,
                        metavar="N",
                        help="number of independent compute replicas routed by prefix affinity "
                             "and load (default 1)")
    parser.add_argument("--tensor-parallel", type=power_of_two_value, default=None,
                        metavar="N",
                        help="tensor parallel size: a power of two (1, 2, 4, 8, ...); forwarded to compute (default 1; auto on multi-GPU when omitted)")
    parser.add_argument("--kv-cache-dtype", default="auto",
                        type=kv_cache_dtype_value,
                        help="KV cache dtype: auto | bf16 | fp8 | octave | rotg4[:k4v4|k5v4][:s16] (default auto; resolved by shelf-compute)")
    parser.add_argument("--mtp-kv-cache-dtype", default="auto", type=mtp_kv_cache_dtype_value,
                        help="Mistral 5 MTP KV cache dtype: auto | bf16 | fp8 | rotg4[:k4v4|k5v4][:s16]")
    parser.add_argument("--kv-vram-tokens", type=int, default=None,
                        help="cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0)")
    parser.add_argument("--kv-l2-cache-mb", default="auto",
                        help="persistent far VRAM 8-way LRU cache for L2 Host KV: auto | 0 | N (default auto)")
    parser.add_argument("--kv-tier-dir", default=None,
                        help="optional L2/L3 kv-tier NVMe cache directory (default disabled)")
    parser.add_argument("--page-tokens", type=int, default=16,
                        help="paged KV page size in tokens (default 16)")
    parser.add_argument("--working-set-reserve-gib", type=int, default=0,
                        help="arena headroom kept free for the working set "
                             "(0 = size it from the row bucket, default 0)")
    parser.add_argument("--rope-factor", default="auto", choices=("auto", "1", "2", "4"),
                        help="static YaRN rope factor forwarded to compute (default auto)")
    parser.add_argument("--prefix-cache", type=int, default=1, choices=(0, 1),
                        help="enable prefix cache (default 1)")
    parser.add_argument("--prefix-cache-max-entries", type=prefix_cache_checkpoints_value,
                        default="auto", metavar="auto|N",
                        help="ホストに保存する prefix checkpoint 数: auto | 1..65535（既定 %(default)s、Mistral 5 の auto は 128）")
    parser.add_argument("--prefix-cache-policy", default="geometric",
                        choices=("geometric", "keep-all", "tip-only"),
                        help="prefix checkpoint retention policy: geometric | keep-all | tip-only (default geometric)")
    parser.add_argument("--prefix-cache-save-interval", type=int, default=4096,
                        help="periodic prefix checkpoint spacing in tokens; "
                             "0 disables periodic checkpoints (default 4096)")

    parser.add_argument("--dflash2-model-dir", default=None,
                        help="DFlash2 draft model directory (enables speculative decoding)")
    parser.add_argument("--dflash2-drafts", type=int, default=None,
                        help="speculative draft tokens per round (default: model default resolved by shelf-compute)")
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
    parser.add_argument("--mtp", action="store_const", const=True, default=None, dest="mtp",
                        help="checkpoint の MTP block を drafter として強制有効化する"
                             "（既定 auto: shelf-compute が内蔵 MTP 重みと競合設定を判定）")
    parser.add_argument("--no-mtp", action="store_const", const=False, dest="mtp",
                        help="MTP 投機デコードを明示的に無効にする（AR 単独実行・開発比較用）")
    parser.add_argument("--mtp-drafts", type=int, default=None,
                        help="MTP の draft tokens per round（0 で MTP 無効、1 以上で MTP 強制有効、未指定時は shelf-compute のモデル既定）")
    parser.add_argument("--spec-verify-budget", type=int, default=0,
                        help="投機デコード（MTP / DFlash2 / DFly2）のステップ総 Verify 行予算 sum(1 + K_i) <= N（既定 0 = 自動）")
    parser.add_argument("--spec-budget-policy", default="auto",
                        choices=("auto", "concentrate", "balanced"),
                        help="Verify 行予算の割当ポリシー: auto | concentrate | balanced（既定 auto）")
    parser.add_argument("--ngram-cache", action="store_true",
                        help="MTP や DFlash2 と併用せず、オンライン N-gram 単独で投機する")
    parser.add_argument("--ngram", action="store_true",
                        help="online n-gram / suffix 投機的デコードを有効にする"
                             "（単一 GPU の MTP 時は既定有効）")
    parser.add_argument("--no-ngram", action="store_true",
                        help="online n-gram ハイブリッド投機を無効にする")

    parser.add_argument("--moe-cpu", action="store_true", help="EXL3 のコールドエキスパートを CPU で実行する")
    parser.add_argument("--moe-host-experts", type=int, default=None,
                        help="層あたり host に退避する routed expert 数（default 0）")
    parser.add_argument("--ja-langmix-guard", action="store_true",
                        help="`post-</think>` の日本語他言語混入抑止ガードを有効にする（既定 off）")
    parser.add_argument("--logit-bias-file", default=None,
                        help="トークン単位のカスタムロジットバイアスファイル（テキスト `id:bias` または JSON オブジェクト、-100 以下で禁止）")
    parser.add_argument("--sidecar-v7-weights", default=None,
                        help="MuseGlimmer SidecarV7 の 122KB 重みファイル（.sfsv6、既定 OFF）")
    parser.add_argument("--sidecar-v7-qsa", default=None,
                        help="MuseGlimmer SidecarV7 の QSA v2 インデクサ重みファイル（.sfqsa、既定 ON・自動検出）")
    parser.add_argument("--no-sidecar-v7-qsa", dest="sidecar_v7_qsa_enabled", action="store_false", default=True,
                        help="MuseGlimmer QSA v2 疎アテンションの既定自動有効化を無効化")
    parser.add_argument("--sidecar-v7-profile", default="observe",
                        choices=("observe", "default", "harness_guard", "experimental"),
                        help="SidecarV7 制御プロファイル: observe/default/harness_guard（既定: 無介入観測＋abstain ガードのみ、動的ループ/神経修飾/ロールバック OFF） | experimental（動的ループ・神経修飾・分岐を明示有効化）")
    parser.add_argument("--sidecar-v7-qsa-budget", type=int, default=512,
                        help="QSA 遠距離ブロック予算（4 トークン/ブロック、既定 512 = 2048 tok）")
    parser.add_argument("--sidecar-v7-qsa-fallback-th", type=float, default=0.88,
                        help="QSA 層別 GA ロールバック閾値（Top-K 質量比、既定 0.88）")
    parser.add_argument("--sidecar-v7-qsa-pin-recent", type=int, default=2048,
                        help="QSA 生成ウィンドウの直近ピン留めトークン数（既定 2048、0 で最小 512）")
    parser.add_argument("--sidecar-v7-qsa-sparse-prefill", action="store_true", default=True,
                        help="QSA ガイド付き Sparse Prefill を有効化（既定 ON）")
    parser.add_argument("--no-sidecar-v7-qsa-sparse-prefill", dest="sidecar_v7_qsa_sparse_prefill", action="store_false",
                        help="QSA ガイド付き Sparse Prefill を無効化")
    parser.add_argument("--sidecar-v7-shallow-ple", default=None,
                        help="Phase 3 浅層 Mip0/Mip1 PLE テーブル（.sfmp、既定 ON・自動検出）")
    parser.add_argument("--no-sidecar-v7-shallow-ple", dest="sidecar_v7_shallow_ple_enabled", action="store_false", default=True,
                        help="Phase 3 浅層 PLE の既定自動有効化を無効化")
    parser.add_argument("--sidecar-v7-loop-lora", default=None,
                        help="Layer 24-36 層内分散 Loop-LoRA 重みファイル（.sflr、--sidecar-v7-profile experimental 時のみ有効）")
    parser.add_argument("--sidecar-v7-sleep-lora", default=None,
                        help="L2 意味・手順記憶 SwiGLU-LoRA 重みファイル（.sflr、既定 ON・自動検出）")
    parser.add_argument("--no-sidecar-v7-sleep-lora", dest="sidecar_v7_sleep_lora_enabled", action="store_false", default=True,
                        help="L2 睡眠 SwiGLU-LoRA の既定自動有効化を無効化")
    parser.add_argument("--sidecar-v7-dflash-lora", default=None,
                        help="DFlash-2 オンライン追従 SwiGLU-LoRA 重みファイル（.sfdl、既定 OFF）")
    parser.add_argument("--sidecar-v7-dstreamer", default=None,
                        help="MuseGlimmer モデル内蔵 DStreamer 重みファイル（.sfds、既定 OFF）")
    parser.add_argument("--sidecar-v7-data-dir", default=None,
                        help="SidecarV7 継続学習のデータ基底ディレクトリ（既定: <model_dir>/.shelf_sidecar）")
    parser.add_argument("--sidecar-v7-telemetry-dir", default=None,
                        help="オンライン・睡眠継続学習用の軽量テレメトリ書出しディレクトリ（既定 ON: <data_dir>/telemetry）")
    parser.add_argument("--no-sidecar-v7-telemetry", dest="sidecar_v7_telemetry_enabled", action="store_false", default=True,
                        help="オンライン・睡眠継続学習用のテレメトリ書出しを無効化")
    parser.add_argument("--sidecar-v7-online-train", action="store_true", default=True,
                        help="オンライン・睡眠継続学習ワーカーを空き GPU で自動起動する（既定 ON）")
    parser.add_argument("--no-sidecar-v7-online-train", dest="sidecar_v7_online_train", action="store_false",
                        help="オンライン・睡眠継続学習ワーカーの自動起動を無効化")
    parser.add_argument("--sidecar-v7-train-gpus", default=None,
                        help="オンライン・睡眠継続学習へ割り当てる GPU 番号（カンマ区切り、未指定時は推論未使用 GPU を自動選択）")
    parser.add_argument("--sidecar-v7-train-poll-sec", type=float, default=30.0,
                        help="オンライン・睡眠継続学習ワーカーのポーリング間隔（秒、既定 30.0）")
    parser.add_argument("--sidecar-v7-sleep-idle-sec", type=float, default=300.0,
                        help="深層睡眠学習（後半 4 層 SwiGLU-LoRA .sflr）を自動開始するアイドル秒数（既定 300.0）")
    parser.add_argument("--sidecar-v7-sleep-interval-sec", type=float, default=3600.0,
                        help="新規概念・ルール蓄積時に深層睡眠学習を定期実行する最大間隔秒（既定 3600.0）")
    parser.add_argument("--muse-stop-to-answer", action="store_true", default=None,
                        help="MuseGlimmer の思考自動停止・回答橋渡し（StopToAnswer）を有効化")
    parser.add_argument("--no-muse-stop-to-answer", dest="muse_stop_to_answer", action="store_false",
                        help="MuseGlimmer の StopToAnswer を無効化")
    parser.add_argument("--muse-rollback", action="store_true", default=False,
                        help="MuseGlimmer の Anchor 巻き戻し分岐（ROLLBACK、既定 OFF）を有効化")
    parser.add_argument("--muse-kv-fork", dest="muse_kv_fork_enabled", action="store_true", default=True,
                        help="MuseGlimmer TP=1/TP=2 難問並列探索（B=2 非対称 KV-Fork + S0-2_mass）を有効化（既定 ON）")
    parser.add_argument("--no-muse-kv-fork", dest="muse_kv_fork_enabled", action="store_false",
                        help="MuseGlimmer 難問並列探索（KV-Fork）の既定自動有効化を無効化")
    parser.add_argument("--muse-kv-fork-step", type=int, default=2400,
                        help="MuseGlimmer 難問並列探索の分岐・NoPE 結晶化発火ステップ数（既定 2400）")
    parser.add_argument("--kv-bank", default=None,
                        help="MuseGlimmer NoPE Global 13 層 長期 KV バンクファイル（.sfkvbank、既定 ON: <data_dir>/work/memory.sfkvbank）")
    parser.add_argument("--no-kv-bank", dest="kv_bank_enabled", action="store_false", default=True,
                        help="MuseGlimmer 長期 KV バンク（.sfkvbank）の既定自動有効化を無効化")
    parser.add_argument("--kv-bank-auto-capture", dest="kv_bank_auto_capture", action="store_true", default=True,
                        help="ユーザー発話の情報提供ターンを自動的に .sfkvbank へ記録する（既定 ON）")
    parser.add_argument("--no-kv-bank-auto-capture", dest="kv_bank_auto_capture", action="store_false",
                        help="KV バンクの自動記録を無効化（既存バンクの検索マウントのみ継続）")
    parser.add_argument("--kv-bank-top-k", type=int, default=4,
                        help="KV バンク検索でマウントする最大チャンク数（既定 4）")
    parser.add_argument("--kv-bank-min-score", type=float, default=1.25,
                        help="KV バンクのゼロ発火ゲート閾値（既定 1.25、未満時はアンマウントでベースライン一致）")
    parser.add_argument("--kv-bank-max-mount-pages", type=int, default=64,
                        help="1 リクエストで VRAM へマウントする最大 KV ページ数（既定 64 = 1024 tok）")
    parser.add_argument("--kv-bank-max-pages", type=int, default=4096,
                        help="KV バンク自動コンパクションの上限ページ数（既定 4096 = 65536 tok）")
    parser.add_argument("--sidecar-v5", default=None,
                        help="Inkling-2 GPU-MCU サイドカー v5 重みファイル（.bin、既定 OFF）")
    parser.add_argument("--sidecar-config", default=None,
                        help="Inkling-2 GPU-MCU サイドカー v5 設定 JSON（--sidecar-v5 と併用）")
    return parser


def _env_flag_disabled(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return False
    return raw.strip().lower() in ("0", "false", "no", "off")


def detect_available_rocm_gpu_indices() -> list[int]:
    for env_name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        raw = os.environ.get(env_name)
        if raw is not None:
            tokens = [tok.strip() for tok in raw.split(",") if tok.strip() and tok.strip() != "-1"]
            return list(range(len(tokens)))
    kfd_root = Path("/sys/class/kfd/kfd/topology/nodes")
    if kfd_root.is_dir():
        gpu_count = 0
        for props in sorted(kfd_root.glob("*/properties")):
            try:
                text = props.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            simd_match = re.search(r"^simd_count\s+(\d+)", text, re.MULTILINE)
            if simd_match and int(simd_match.group(1)) > 0:
                gpu_count += 1
        if gpu_count > 0:
            return list(range(gpu_count))
    dri_root = Path("/dev/dri")
    if dri_root.is_dir():
        renders = sorted(dri_root.glob("renderD*"))
        if renders:
            return list(range(len(renders)))
    return []


def resolve_sidecar_v7_data_dir(model_dir: str, explicit_data_dir: str | None) -> Path:
    if explicit_data_dir:
        return Path(explicit_data_dir).expanduser()
    env_dir = os.environ.get("SHELF_SIDECAR_V7_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    model_path = Path(model_dir)
    preferred = model_path / ".shelf_sidecar"
    if preferred.exists():
        if os.access(preferred, os.W_OK):
            return preferred
    elif model_path.is_dir() and os.access(model_path, os.W_OK):
        return preferred
    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local/share"))
    return xdg_data / "shelf/sidecar" / (model_path.name or "default")


def _discover_sidecar_file(
    search_dirs: list[Path],
    exact_names: tuple[str, ...],
    patterns: tuple[str, ...],
    *,
    exclude_substrings: tuple[str, ...] = (),
) -> str | None:
    def allowed(path: Path) -> bool:
        if not path.is_file():
            return False
        lower = path.name.lower()
        return not any(bad in lower for bad in exclude_substrings)

    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for name in exact_names:
            cand = directory / name
            if allowed(cand):
                return str(cand)
        for pat in patterns:
            matches = sorted(p for p in directory.glob(pat) if allowed(p))
            if matches:
                return str(matches[0])
    return None


def _parse_gpu_index_list(spec: str | None) -> list[int]:
    if not spec:
        return []
    out: list[int] = []
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            idx = int(tok)
        except ValueError:
            continue
        if idx >= 0 and idx not in out:
            out.append(idx)
    return out


def resolve_muse_sidecar_v7_defaults(
    opts,
    model_dir: str,
    *,
    is_muse_glimmer: bool,
    available_gpu_indices: list[int] | None = None,
) -> dict:
    empty = {
        "qsa_path": None,
        "qsa_sparse_prefill": False,
        "qsa_pin_recent": 0,
        "sleep_lora_path": None,
        "shallow_ple_path": None,
        "data_dir": None,
        "work_dir": None,
        "telemetry_dir": None,
        "online_train_enabled": False,
        "train_gpus": [],
        "kv_bank_path": None,
        "kv_bank_auto_capture": False,
        "kv_fork_enabled": False,
        "kv_fork_step": 2400,
    }
    if not is_muse_glimmer:
        return empty

    data_dir = resolve_sidecar_v7_data_dir(model_dir, getattr(opts, "sidecar_v7_data_dir", None))
    work_dir = data_dir / "work"
    model_path = Path(model_dir)
    search_dirs = [work_dir, model_path / "sidecar", model_path]

    qsa_enabled = bool(getattr(opts, "sidecar_v7_qsa_enabled", True)) and not _env_flag_disabled("SHELF_SIDECAR_V7_QSA")
    qsa_path = None
    if qsa_enabled:
        explicit_qsa = getattr(opts, "sidecar_v7_qsa", None) or os.environ.get("SHELF_SIDECAR_V7_QSA")
        if explicit_qsa and explicit_qsa.strip().lower() not in ("1", "true", "yes", "on"):
            qsa_path = explicit_qsa
        else:
            qsa_path = _discover_sidecar_file(
                search_dirs,
                ("active_online.sfqsa", "muse_glimmer_qsa_v7_scaled_i8.sfqsa"),
                ("*.sfqsa",),
                exclude_substrings=(".bak_",),
            )

    sleep_lora_enabled = (
        bool(getattr(opts, "sidecar_v7_sleep_lora_enabled", True))
        and not _env_flag_disabled("SHELF_SIDECAR_V7_SLEEP_LORA")
    )
    sleep_lora_path = None
    if sleep_lora_enabled:
        explicit_sleep = getattr(opts, "sidecar_v7_sleep_lora", None) or os.environ.get("SHELF_SIDECAR_V7_SLEEP_LORA")
        if explicit_sleep and explicit_sleep.strip().lower() not in ("1", "true", "yes", "on"):
            sleep_lora_path = explicit_sleep
        else:
            sleep_lora_path = _discover_sidecar_file(
                search_dirs,
                ("active_sleep_lora.sflr", "muse_30b_l2_swiglu_lora_4layer.sflr", "sleep_lora.sflr"),
                ("*sleep*.sflr", "*swiglu*.sflr"),
                exclude_substrings=("loop", ".bak_"),
            )

    shallow_enabled = (
        bool(getattr(opts, "sidecar_v7_shallow_ple_enabled", True))
        and not _env_flag_disabled("SHELF_SIDECAR_V7_SHALLOW_PLE")
    )
    shallow_ple_path = None
    if shallow_enabled:
        explicit_shallow = getattr(opts, "sidecar_v7_shallow_ple", None) or os.environ.get("SHELF_SIDECAR_V7_SHALLOW_PLE")
        if explicit_shallow and explicit_shallow.strip().lower() not in ("1", "true", "yes", "on"):
            shallow_ple_path = explicit_shallow
        else:
            shallow_ple_path = _discover_sidecar_file(
                search_dirs,
                ("active_shallow.sfmp", "shallow_ple.sfmp"),
                ("*.sfmp",),
                exclude_substrings=(".bak_", "candidate_"),
            )

    telemetry_enabled = (
        bool(getattr(opts, "sidecar_v7_telemetry_enabled", True))
        and not _env_flag_disabled("SHELF_SIDECAR_V7_TELEMETRY")
    )
    telemetry_dir = None
    if telemetry_enabled:
        explicit_tel = getattr(opts, "sidecar_v7_telemetry_dir", None)
        telemetry_dir = str(Path(explicit_tel).expanduser()) if explicit_tel else str(data_dir / "telemetry")

    online_train_enabled = (
        bool(getattr(opts, "sidecar_v7_online_train", True))
        and not _env_flag_disabled("SHELF_SIDECAR_V7_ONLINE_TRAIN")
        and telemetry_dir is not None
    )
    train_gpus: list[int] = []
    if online_train_enabled:
        explicit_train_gpus = getattr(opts, "sidecar_v7_train_gpus", None) or os.environ.get("SHELF_SIDECAR_V7_TRAIN_GPUS")
        if explicit_train_gpus:
            train_gpus = _parse_gpu_index_list(explicit_train_gpus)
        else:
            used_gpus = set(_parse_gpu_index_list(getattr(opts, "device", "0")))
            all_gpus = detect_available_rocm_gpu_indices() if available_gpu_indices is None else list(available_gpu_indices)
            spare_gpus = [g for g in all_gpus if g not in used_gpus]
            train_gpus = spare_gpus[:2]

    tp_size = int(getattr(opts, "tensor_parallel", 1) or 1)
    dp_size = int(getattr(opts, "data_parallel", 1) or 1)

    kv_bank_enabled = (
        tp_size <= 2
        and dp_size == 1
        and bool(getattr(opts, "kv_bank_enabled", True))
        and not _env_flag_disabled("SHELF_MUSE_KV_BANK")
    )
    kv_bank_path = None
    if kv_bank_enabled:
        explicit_kv_bank = getattr(opts, "kv_bank", None) or os.environ.get("SHELF_MUSE_KV_BANK")
        if explicit_kv_bank and explicit_kv_bank.strip().lower() not in ("1", "true", "yes", "on"):
            kv_bank_path = str(Path(explicit_kv_bank).expanduser())
        else:
            kv_bank_path = str(work_dir / "memory.sfkvbank")
    kv_bank_auto_capture = bool(
        kv_bank_enabled
        and getattr(opts, "kv_bank_auto_capture", True)
        and not _env_flag_disabled("SHELF_MUSE_KV_BANK_AUTO_CAPTURE")
    )

    kv_fork_step = max(256, int(getattr(opts, "muse_kv_fork_step", 2400) or 2400))
    kv_fork_enabled = bool(
        tp_size <= 2
        and dp_size == 1
        and getattr(opts, "muse_kv_fork_enabled", True)
        and not _env_flag_disabled("SHELF_MUSE_KV_FORK")
    )

    return {
        "qsa_path": qsa_path,
        "qsa_sparse_prefill": bool(getattr(opts, "sidecar_v7_qsa_sparse_prefill", True)),
        "qsa_pin_recent": int(getattr(opts, "sidecar_v7_qsa_pin_recent", 2048)),
        "sleep_lora_path": sleep_lora_path,
        "shallow_ple_path": shallow_ple_path,
        "data_dir": str(data_dir),
        "work_dir": str(work_dir),
        "telemetry_dir": telemetry_dir,
        "online_train_enabled": online_train_enabled,
        "train_gpus": train_gpus,
        "kv_bank_path": kv_bank_path,
        "kv_bank_auto_capture": kv_bank_auto_capture,
        "kv_fork_enabled": kv_fork_enabled,
        "kv_fork_step": kv_fork_step,
    }


def estimate_muse_sidecar_vram_reserve_mb(
    opts,
    sv7_defaults: dict,
    target_max_seq_len: int,
) -> int:
    qsa_path = sv7_defaults.get("qsa_path")
    has_memory_or_online = bool(
        sv7_defaults.get("sleep_lora_path")
        or sv7_defaults.get("shallow_ple_path")
        or sv7_defaults.get("online_train_enabled")
        or sv7_defaults.get("kv_bank_path")
        or getattr(opts, "sidecar_v7_weights", None)
        or getattr(opts, "sidecar_v7_loop_lora", None)
        or getattr(opts, "sidecar_v7_dflash_lora", None)
        or getattr(opts, "sidecar_v7_dstreamer", None)
    )
    if not qsa_path and not has_memory_or_online:
        return 0
    total_bytes = 0
    if qsa_path:
        max_conc = max(1, int(getattr(opts, "max_concurrent_requests", 4) or 4))
        seq_len = max(4096, int(target_max_seq_len or 131072))
        req_blocks = min(524288, max(1024, (seq_len + 3) // 4))
        k_cache_bytes = max_conc * 13 * req_blocks * 132
        prefill_rows = max(
            2048,
            int(getattr(opts, "prefill_chunk", None) or getattr(opts, "max_num_batched_tokens", 2048) or 2048),
        )
        prefill_norm_bytes = prefill_rows * 6656 * 2
        sparse_pf_bytes = (128 if seq_len > 131072 else 64) * 1024 * 1024 if sv7_defaults.get("qsa_sparse_prefill", True) else 0
        total_bytes += (64 * 1024 * 1024) + k_cache_bytes + prefill_norm_bytes + sparse_pf_bytes + (128 * 1024 * 1024)
    if has_memory_or_online:
        total_bytes += 128 * 1024 * 1024
    mb = (total_bytes + (1024 * 1024) - 1) // (1024 * 1024)
    return ((mb + 63) // 64) * 64


def _resolve_sidecar_trainer_script() -> Path | None:
    candidates = [
        _HERE.parents[2] / "tools/sidecar_v7_online_trainer.py",
        Path.cwd() / "tools/sidecar_v7_online_trainer.py",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _stop_subprocess_gracefully(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass


def parse_args(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = build_server_parser()
    opts = parser.parse_args(args)
    if resolve_vision_enabled(opts):
        if opts.vision_device not in ("auto", "gpu", "cpu"):
            parser.error("SHELF_VISION_DEVICE must be auto, gpu, or cpu")
        if opts.vision_cpu_dtype not in ("auto", "fp32", "int8", "bf16"):
            parser.error("SHELF_VISION_CPU_DTYPE must be auto, fp32, int8, or bf16")
    if opts.api_key is not None and not _valid_api_key(opts.api_key):
        parser.error("--api-key / SHELF_API_KEY must contain only visible ASCII characters")
    tp_explicit = opts.tensor_parallel is not None
    dp_explicit = opts.data_parallel is not None
    opts.tensor_parallel = 1 if opts.tensor_parallel is None else opts.tensor_parallel
    opts.data_parallel = 1 if opts.data_parallel is None else opts.data_parallel
    opts._parallel_explicit = (
        tp_explicit or dp_explicit
    )
    opts._parallel_auto = False
    is_hy4_hint = bool(opts.placement or opts.engram_dir or opts.dfly_dir)
    opts._prefill_chunk_explicit = opts.prefill_chunk is not None
    if opts.prefill_chunk is None:
        opts.prefill_chunk = 1024 if is_hy4_hint else 8192
    if is_hy4_hint and opts.data_parallel > 1:
        parser.error("Hy4-flash は --data-parallel > 1 に対応していません")
    if is_hy4_hint and opts.kv_cache_dtype.startswith("rotg4"):
        parser.error("Hy4-flash の MLA KV は RotG4 に対応していません")
    if is_hy4_hint and opts.kv_tier_dir is not None:
        parser.error("Hy4-flash は --kv-tier-dir に対応していません")
    if is_hy4_hint and not 1 <= opts.prefill_chunk <= 4096:
        parser.error("Hy4 の --prefill-chunk は 1〜4096 で指定してください")

    if opts.data_parallel < 1:
        parser.error("--data-parallel must be >= 1")
    replica_width = opts.tensor_parallel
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
            auto_tp = resolve_default_parallelism(opts, devices)
        except ValueError as exc:
            parser.error(str(exc))
        opts.tensor_parallel = auto_tp
        opts._parallel_auto = True
        replica_width = opts.tensor_parallel
        parallel_width = opts.data_parallel * replica_width
    if len(devices) != parallel_width:
        if opts.data_parallel > 1:
            parser.error(f"--device expects {parallel_width} entries for "
                         f"--data-parallel {opts.data_parallel} * "
                         f"--tensor-parallel {opts.tensor_parallel}, "
                         f"got {len(devices)}")
        parser.error(f"--device expects {parallel_width} entries for "
                     f"--tensor-parallel {opts.tensor_parallel}, "
                     f"got {len(devices)}")
    opts.device = ",".join(devices)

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
    if opts.prefix_cache_max_entries != "auto" and not 1 <= opts.prefix_cache_max_entries <= 65535:
        parser.error("--prefix-cache-max-entries must be auto or between 1 and 65535")
    if not 0 <= opts.prefix_cache_save_interval <= 65536:
        parser.error("--prefix-cache-save-interval must be between 0 and 65536")
    if opts.kv_tier_dir is not None and not opts.kv_tier_dir.strip():
        parser.error("--kv-tier-dir must be a non-empty path")
    if opts.kv_tier_dir is not None:
        if not opts.prefix_cache:
            parser.error("--kv-tier-dir requires --prefix-cache 1")
        if opts.data_parallel != 1 or opts.tensor_parallel != 1:
            parser.error(
                "--kv-tier-dir requires single-rank single-replica execution "
                "(--data-parallel 1, --tensor-parallel 1)")
    if opts.mtp_drafts is not None and opts.mtp_drafts < 0:
        parser.error("--mtp-drafts must be >= 0")
    if opts.mtp_drafts == 0:
        if opts.mtp is True:
            parser.error("--mtp and --mtp-drafts 0 are mutually exclusive")
        opts.mtp = False
    elif opts.mtp_drafts is not None and opts.mtp_drafts > 0:
        if opts.mtp is False:
            parser.error("--no-mtp and --mtp-drafts > 0 are mutually exclusive")
        if opts.mtp is None:
            opts.mtp = True
    if opts.dflash2_drafts is not None and not 1 <= opts.dflash2_drafts <= 15:
        parser.error("--dflash2-drafts must be between 1 and 15")
    if opts.dflash2_tree_budget not in (0, "auto"):
        eff_drafts = opts.dflash2_drafts if opts.dflash2_drafts is not None else 7
        if not (eff_drafts + 1 <= opts.dflash2_tree_budget <= 32):
            parser.error("serve tree budget must include all draft positions and be at most 32")
    if opts.dflash2_model_dir and opts.dflash2_tree_budget == "auto" and opts.dflash2_drafts not in (None, 7):
        parser.error("--dflash2-tree-budget auto requires 7 drafts")
    if opts.spec_verify_budget < 0 or opts.spec_verify_budget > 8192:
        parser.error("--spec-verify-budget must be between 0 and 8192")
    if opts.ngram_cache:
        if opts.mtp is True or opts.dflash2_model_dir:
            parser.error("--ngram-cache is mutually exclusive with --mtp and --dflash2-model-dir")
        opts.ngram = True
    if opts.mtp is True and opts.dflash2_model_dir:
        parser.error("--mtp and --dflash2-model-dir are mutually exclusive")
    if opts.ngram and opts.no_ngram:
        parser.error("--ngram and --no-ngram are mutually exclusive")
    if opts.dfly_drafts is None:
        opts.dfly_drafts = 4
    if opts.dfly_adaptive is None:
        opts.dfly_adaptive = False
    if opts.muse_kv_fork_step < 256:
        parser.error("--muse-kv-fork-step must be >= 256")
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

    if opts.kv_tier_dir:
        kv_tier_path = Path(opts.kv_tier_dir).resolve()
        if kv_tier_path.exists() and not kv_tier_path.is_dir():
            raise SystemExit(f"kv-tier path is not a directory: {kv_tier_path}")
        opts.kv_tier_dir = str(kv_tier_path)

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
            require_vision_dependencies(cpu=getattr(opts, "vision_device", "auto") == "cpu")
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc


def resolve_vision_enabled(opts) -> bool:
    if getattr(opts, "no_vision", False):
        return False
    return getattr(opts, "vision", False) or os.environ.get("SHELF_VISION") == "1"


def speculative_meta(opts, capabilities=None) -> dict | None:
    cap_mode = getattr(capabilities, "spec_mode", None) if capabilities is not None else None
    if isinstance(cap_mode, str) and cap_mode:
        if cap_mode == "off":
            return None
        if cap_mode == "dfly2":
            drafts = getattr(capabilities, "spec_drafts", None)
            adaptive = getattr(capabilities, "spec_adaptive", None)
            return {
                "method": "dfly2",
                "drafts": drafts if drafts is not None else opts.dfly_drafts,
                "adaptive": bool(opts.dfly_adaptive) if adaptive is None else bool(adaptive),
            }
        if cap_mode == "dflash2":
            drafts = getattr(capabilities, "spec_drafts", None)
            return {
                "method": "dflash2",
                "drafts": drafts if drafts is not None else (opts.dflash2_drafts if opts.dflash2_drafts is not None else 7),
            }
        if cap_mode == "mtp":
            drafts = getattr(capabilities, "mtp_drafts", None)
            if drafts is None:
                drafts = getattr(capabilities, "spec_drafts", None)
            ngram_on = getattr(capabilities, "ngram_enabled", None)
            if ngram_on is None:
                single_gpu = opts.tensor_parallel == 1
                ngram_on = bool(not getattr(opts, "no_ngram", False) and (
                    getattr(opts, "ngram", False) or single_gpu))
            meta: dict = {
                "method": "mtp",
                "drafts": int(drafts or 0),
                "ngram": bool(ngram_on),
            }
            c1_auto = getattr(capabilities, "mtp_c1_auto_drafts", None)
            c1_dyn = getattr(capabilities, "mtp_c1_dyn_k", None)
            if c1_dyn and c1_auto:
                meta["c1_auto_drafts"] = int(c1_auto)
                meta["c1_dyn_k"] = True
            return meta
        if cap_mode == "ngram":
            drafts = getattr(capabilities, "spec_drafts", None)
            return {
                "method": "ngram",
                "drafts": drafts if drafts is not None else 15,
            }
    if opts.dfly_dir:
        return {"method": "dfly2", "drafts": opts.dfly_drafts, "adaptive": bool(opts.dfly_adaptive)}
    if opts.dflash2_model_dir:
        return {"method": "dflash2", "drafts": opts.dflash2_drafts if opts.dflash2_drafts is not None else 7}
    if opts.mtp is True:
        single_gpu = opts.tensor_parallel == 1
        ngram_on = bool(not getattr(opts, "no_ngram", False) and (
            getattr(opts, "ngram", False) or single_gpu))
        meta = {
            "method": "mtp",
            "drafts": int(opts.mtp_drafts) if opts.mtp_drafts is not None else 0,
            "ngram": ngram_on,
        }
        return meta
    if getattr(opts, "ngram", False) and not getattr(opts, "no_ngram", False):
        return {"method": "ngram", "drafts": 15}
    return None


async def _watch_compute(compute, stop: asyncio.Event) -> bool:
    while True:
        await asyncio.sleep(0.1)
        try:
            fatal = getattr(compute, "fatal_error", None)
            if fatal is not None:
                _log(f"compute fatal error: {fatal}; shutting down")
                stop.set()
                return True
            if not compute.is_alive():
                _log("compute process exited; shutting down")
                stop.set()
                return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _log(f"compute watcher failed: {exc}; shutting down")
            stop.set()
            return True


async def _serve(opts) -> int:
    config = _load_model_config(opts.model_dir)
    model_type = config.get("model_type")
    is_plamo = model_type == "plamo3"
    is_hunyuan_dense = model_type == "hunyuan_v1_dense"
    non_reasoning = is_plamo or is_hunyuan_dense
    is_hy4 = model_type == "hy_v4_flash"
    is_mistral5 = model_type == "mistral5"
    is_muse_glimmer = muse_glimmer.is_muse_glimmer_config(config)
    if not is_mistral5 and opts.mtp_kv_cache_dtype != "auto":
        raise SystemExit("--mtp-kv-cache-dtype は Mistral 5 専用です")
    is_inkling2 = model_type == "inkling2_loop"
    if (opts.sidecar_v5 or opts.sidecar_config) and not is_inkling2:
        raise SystemExit("--sidecar-v5 / --sidecar-config は Inkling-2 モデル専用です")
    if is_inkling2:
        if (opts.tensor_parallel != 1 or opts.ngram or opts.mtp is True or opts.mtp_dir or
                opts.dflash2_model_dir or opts.kv_tier_dir or opts.logit_bias_file or
                opts.ja_langmix_guard or opts.kv_cache_dtype not in ("auto", "rotg4", "bf16") or
                opts.reasoning_budget_tokens or opts.default_presence_penalty):
            raise SystemExit("Inkling-2 は単一 GPU と auto / rotg4 / bf16 KV によるテキスト・ツール生成に対応します")
        opts.max_concurrent_requests = 1
        opts.prefix_cache = 0
        opts.prefix_cache_strategy = "off"
        opts.mtp = False
    if is_mistral5:
        kv_ok = (opts.kv_cache_dtype in ("auto", "fp8", "bf16") or
                 opts.kv_cache_dtype.startswith("rotg4"))
        if (opts.ngram or opts.dflash2_model_dir or
                opts.kv_tier_dir or opts.logit_bias_file or opts.ja_langmix_guard or
                not kv_ok):
            raise SystemExit("Mistral 5 は TP と auto / fp8 / bf16 / rotg4 KV によるテキスト生成に対応します")
        if opts.max_concurrent_requests > 32:
            raise SystemExit("Mistral 5 の同時リクエスト数は 32 以下にしてください")
        if opts.prefix_cache_save_interval % 16:
            raise SystemExit("Mistral 5 の保存間隔は 16 の倍数にしてください")
        if opts.mtp_drafts is not None and opts.mtp_drafts > 3:
            raise SystemExit("Mistral 5 の下書き数は 0〜3 で指定してください")
    if is_hy4:
        if opts.data_parallel > 1:
            raise SystemExit("Hy4-flash は --data-parallel > 1 に対応していません")
        if (opts.tensor_parallel > 1) and not opts.placement:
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
        if (opts.ngram or opts.mtp is True or opts.dflash2_model_dir or
                opts.ja_langmix_guard or opts.logit_bias_file):
            raise SystemExit("Hy4-flash は --dfly-dir に対応します（--ja-langmix-guard / --logit-bias-file は非対応）")
        if opts.kv_tier_dir is not None:
            raise SystemExit("Hy4-flash は --kv-tier-dir に対応していません")
        if opts.default_presence_penalty is not None and opts.default_presence_penalty != 0.0:
            raise SystemExit("Hy4-flash は --default-presence-penalty に対応していません")
        if opts.reasoning_budget_tokens > 0:
            raise SystemExit("Hy4-flash は --reasoning-budget-tokens に対応していません")
        slot_limit = 16 if opts.tensor_parallel > 1 else 32
        if opts.max_concurrent_requests > slot_limit:
            raise SystemExit(f"Hy4-flash の同時リクエスト数は {slot_limit} 以下にしてください")
        opts.max_num_batched_tokens = opts.prefill_chunk
        opts._kv_cache_dtype_auto = (opts.kv_cache_dtype == "auto")
        opts._mtp_auto = (opts.mtp is None)
        if not opts.prefix_cache:
            opts.prefix_cache = 0
            opts.prefix_cache_max_entries = 0
            opts.prefix_cache_save_interval = 0
        else:
            opts.prefix_cache_max_entries = opts.max_concurrent_requests
            opts.prefix_cache_save_interval = 0
    else:
        opts._kv_cache_dtype_auto = (opts.kv_cache_dtype == "auto")
        opts._mtp_auto = (opts.mtp is None)

    initial_max_seq_len, opts._max_seq_len_auto = resolve_default_max_seq_len_target(
        config, opts.max_seq_len, is_plamo=is_plamo, rope_factor=opts.rope_factor)
    if is_plamo and not opts._max_seq_len_auto and opts.max_seq_len > 2048:
        _log("PLaMo 3 requires --max-seq-len <= 2048")
        return 2
    processor = await asyncio.to_thread(
        codec.load_processor, opts.model_dir, max_seq_len=initial_max_seq_len)
    if is_muse_glimmer:
        processor._shelf_muse_glimmer = True
    if is_hy4:
        processor._shelf_hy4 = True
        close_ids = processor.encode("</think:opensource>", add_special_tokens=False)
        if len(close_ids) != 1:
            raise SystemExit("Hy4 の思考終了 token が見つかりません")
        processor._shelf_reasoning_close_ids = tuple(close_ids)
        reasoning_capability = {"thinking": True, "effort": True, "close_token": -1}
    elif is_muse_glimmer:
        reasoning_capability = muse_glimmer.reasoning_capability()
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
    if is_muse_glimmer:
        prompt_processor._shelf_muse_glimmer = True
    for attr in ("_shelf_reasoning_capability", "_shelf_reasoning_close_ids", "_shelf_reasoning_soft_close_ids"):
        cached = getattr(processor, attr, None)
        if cached is not None and codec.supports_parallel_prepare(prompt_processor):
            setattr(prompt_processor, attr, cached)

    sv7_defaults = resolve_muse_sidecar_v7_defaults(
        opts,
        str(opts.model_dir),
        is_muse_glimmer=is_muse_glimmer,
    )
    if is_muse_glimmer and sv7_defaults.get("kv_fork_enabled") and opts.max_concurrent_requests < 2:
        _log(
            f"MuseGlimmer KV-Fork requires at least 2 sequence slots; raising "
            f"--max-concurrent-requests from {opts.max_concurrent_requests} to 2"
        )
        opts.max_concurrent_requests = 2
    opts._sidecar_vram_reserve_mb = (
        estimate_muse_sidecar_vram_reserve_mb(opts, sv7_defaults, initial_max_seq_len)
        if is_muse_glimmer
        else 0
    )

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
    cap_kv_dtype = getattr(compute.capabilities, "kv_cache_dtype", None)
    if isinstance(cap_kv_dtype, str) and cap_kv_dtype:
        opts.kv_cache_dtype = cap_kv_dtype
    elif is_hy4 and opts.kv_cache_dtype == "auto":
        opts.kv_cache_dtype = "octave"
    cap_kv_auto = getattr(compute.capabilities, "kv_cache_dtype_auto", None)
    if isinstance(cap_kv_auto, bool):
        opts._kv_cache_dtype_auto = cap_kv_auto
    cap_mtp_auto = getattr(compute.capabilities, "mtp_auto", None)
    if isinstance(cap_mtp_auto, bool):
        opts._mtp_auto = cap_mtp_auto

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
        if is_mistral5 and compute.capabilities.vision_supported:
            from serverlib.mistral5_vision import Mistral5VisionEncoder
            try:
                first_gpu = int(str(opts.device).split(",")[0].strip())
            except (TypeError, ValueError, IndexError):
                first_gpu = 0
            try:
                vision_encoder = await asyncio.to_thread(
                    Mistral5VisionEncoder, opts.model_dir, processor,
                    getattr(opts, "vision_cpu_dtype", "auto"),
                    device=getattr(opts, "vision_device", "auto"),
                    gpu_device_index=first_gpu)
            except Exception:
                await compute.shutdown()
                raise
            vision_backend = vision_encoder.backend
            if vision_backend.startswith("gpu"):
                _log(f"Mistral 5 Vision enabled (PyTorch GPU cuda:{first_gpu}, BF16 streaming, SHLFMM01)")
            else:
                _log("Mistral 5 Vision enabled (PyTorch CPU, SHLFMM01)")
        elif is_muse_glimmer and getattr(compute.capabilities, "vision_supported", False):
            from serverlib.muse_glimmer_vision import (
                MuseGlimmerVisionEncoder,
                detect_muse_glimmer_vision_config,
            )
            mvcfg = detect_muse_glimmer_vision_config(opts.model_dir)
            if mvcfg is not None:
                vision_gpu = bool(getattr(compute.capabilities, "vision_gpu", False))
                vision_encoder = MuseGlimmerVisionEncoder(
                    opts.model_dir, mvcfg, gpu_mode=vision_gpu,
                    cpu_dtype=getattr(opts, "vision_cpu_dtype", "auto"))
                vision_backend = "gpu_hip" if vision_gpu else "cpu"
                _log(
                    f"MuseGlimmer Vision enabled ({vision_backend}, "
                    f"max_image_tokens={mvcfg.max_image_tokens}, "
                    f"use_ij_pos_encoding={mvcfg.use_ij_pos_encoding})"
                )
            else:
                _log("Vision requested, but MuseGlimmer directory has no supported vision config/weights; disabled")
        elif getattr(compute.capabilities, "vision_supported", False):
            vcfg = detect_vision_config(opts.model_dir)
            if vcfg is not None:
                vision_gpu = bool(getattr(compute.capabilities, "vision_gpu", False))
                vision_encoder = Qwen4VisionEncoder(
                    opts.model_dir, vcfg, gpu_mode=vision_gpu,
                    cpu_dtype=getattr(opts, "vision_cpu_dtype", "auto"))
                vision_backend = "gpu_hip" if vision_gpu else "cpu"
                _log(
                    f"Vision enabled ({vision_backend}, max_pixels={vcfg.max_pixels}, "
                    f"mrope_section={list(vcfg.mrope_section)})"
                )
            else:
                _log("Vision requested, but model directory has no supported vision config/weights; disabled")
        else:
            _log("Vision requested, but compute reported vision_supported=false for this configuration; disabled")

    resolved_qsa_path = sv7_defaults["qsa_path"]
    resolved_sleep_lora_path = sv7_defaults["sleep_lora_path"]
    resolved_shallow_ple_path = sv7_defaults["shallow_ple_path"]
    resolved_telemetry_dir = sv7_defaults["telemetry_dir"]

    sidecar_v7_enabled = bool(
        is_muse_glimmer and (
            getattr(opts, "sidecar_v7_weights", None)
            or resolved_qsa_path
            or resolved_shallow_ple_path
            or getattr(opts, "sidecar_v7_loop_lora", None)
            or resolved_sleep_lora_path
            or getattr(opts, "sidecar_v7_dflash_lora", None)
            or getattr(opts, "sidecar_v7_dstreamer", None)
            or resolved_telemetry_dir
            or getattr(opts, "muse_stop_to_answer", None) is not None
            or getattr(opts, "muse_rollback", False)
        )
    )
    if sidecar_v7_enabled:
        sv7_profile = getattr(opts, "sidecar_v7_profile", "observe")
        sv7_experimental = (sv7_profile == "experimental")
        if (getattr(opts, "sidecar_v7_weights", None) or
                (sv7_experimental and getattr(opts, "sidecar_v7_loop_lora", None)) or
                resolved_sleep_lora_path or
                getattr(opts, "muse_stop_to_answer", None) is not None or
                getattr(opts, "muse_rollback", False)):
            sv6_kwargs = {
                "enabled": bool(
                    getattr(opts, "sidecar_v7_weights", None)
                    or (sv7_experimental and getattr(opts, "sidecar_v7_loop_lora", None))
                    or resolved_sleep_lora_path
                ),
                "neuromod_auto": bool(sv7_experimental and getattr(opts, "sidecar_v7_weights", None)),
                "dynamic_loop_auto": bool(sv7_experimental and getattr(opts, "sidecar_v7_weights", None)),
                "autonomous_fsm": bool(getattr(opts, "sidecar_v7_weights", None)),
                "harness_guard": (not sv7_experimental),
            }
            if getattr(opts, "muse_stop_to_answer", None) is not None:
                sv6_kwargs["stop_to_answer_enabled"] = bool(opts.muse_stop_to_answer)
            if getattr(opts, "muse_rollback", False):
                sv6_kwargs["rollback_enabled"] = True
            if getattr(opts, "sidecar_v7_weights", None):
                sv6_kwargs["weights_path"] = opts.sidecar_v7_weights
            if sv7_experimental and getattr(opts, "sidecar_v7_loop_lora", None):
                sv6_kwargs["loop_lora_path"] = opts.sidecar_v7_loop_lora
            if resolved_sleep_lora_path:
                sv6_kwargs["sleep_lora_path"] = resolved_sleep_lora_path
            await compute.sidecar_v6("set", **sv6_kwargs)
            _log(
                f"MuseGlimmer SidecarV7 enabled (profile={sv7_profile}, "
                f"experimental={sv7_experimental}, "
                f"weights={opts.sidecar_v7_weights}, sleep_lora={resolved_sleep_lora_path}, "
                f"loop_lora={opts.sidecar_v7_loop_lora if sv7_experimental else None})"
            )
        if resolved_qsa_path:
            await compute.sidecar_v7(
                "qsa_set",
                enabled=True,
                qsa_path=resolved_qsa_path,
                budget_blocks=int(getattr(opts, "sidecar_v7_qsa_budget", 512)),
                fallback_mass_th=float(getattr(opts, "sidecar_v7_qsa_fallback_th", 0.88)),
                pin_recent_tokens=int(sv7_defaults["qsa_pin_recent"]),
                sparse_prefill=bool(sv7_defaults["qsa_sparse_prefill"]),
            )
            _log(
                f"MuseGlimmer QSA v2 sidecar enabled (qsa={resolved_qsa_path}, "
                f"budget={opts.sidecar_v7_qsa_budget}, fallback_th={opts.sidecar_v7_qsa_fallback_th}, "
                f"pin_recent={sv7_defaults['qsa_pin_recent']}, sparse_prefill={sv7_defaults['qsa_sparse_prefill']})"
            )
        if resolved_shallow_ple_path:
            await compute.sidecar_v7(
                "ple_set",
                shallow_ple_path=resolved_shallow_ple_path,
                shallow_ple_enabled=True,
            )
            _log(f"MuseGlimmer Shallow PLE sidecar enabled (shallow_ple={resolved_shallow_ple_path})")
        if getattr(opts, "sidecar_v7_dflash_lora", None):
            await compute.sidecar_v7(
                "dflash_lora_set",
                path=opts.sidecar_v7_dflash_lora,
                enabled=True,
            )
            _log(f"MuseGlimmer DFlash-2 online LoRA enabled (path={opts.sidecar_v7_dflash_lora})")
        if getattr(opts, "sidecar_v7_dstreamer", None):
            await compute.sidecar_v7(
                "dstreamer_set",
                path=opts.sidecar_v7_dstreamer,
                enabled=True,
            )
            _log(f"MuseGlimmer In-Model DStreamer enabled (path={opts.sidecar_v7_dstreamer})")

    resolved_kv_bank_path = sv7_defaults["kv_bank_path"] if is_muse_glimmer else None
    resolved_kv_bank_auto_capture = bool(sv7_defaults["kv_bank_auto_capture"]) if is_muse_glimmer else False
    resolved_kv_fork_enabled = bool(sv7_defaults["kv_fork_enabled"]) if is_muse_glimmer else False
    resolved_kv_fork_step = int(sv7_defaults["kv_fork_step"]) if is_muse_glimmer else 2400
    if is_muse_glimmer and resolved_kv_bank_path and hasattr(compute, "kv_bank") and Path(resolved_kv_bank_path).is_file():
        kb_res = await compute.kv_bank("load", path=resolved_kv_bank_path)
        _log(
            f"MuseGlimmer KV Bank loaded (path={resolved_kv_bank_path}, "
            f"live_chunks={kb_res.get('live_chunks', 0)}, live_pages={kb_res.get('live_pages', 0)})"
        )

    large_context_tokens = 262144
    large_context_inference_budget_tokens = max(65536, opts.inference_budget_tokens)
    service = ChatService(
        processor=processor,
        prompt_processor=prompt_processor,
        compute=compute,
        model_name=opts.model,
        max_seq_len=opts.max_seq_len,
        inference_budget_tokens=opts.inference_budget_tokens,
        large_context_tokens=large_context_tokens,
        large_context_inference_budget_tokens=large_context_inference_budget_tokens,
        reasoning_open_token=reasoning_capability.get("open_token", -1),
        reasoning_close_token=reasoning_capability["close_token"],
        supports_reasoning=not non_reasoning,
        vocab_size=int(config.get("text_config", config).get("vocab_size", 0)),
        supported_reasoning_efforts=(
            muse_glimmer.REASONING_EFFORTS if is_muse_glimmer else
            codec.accepted_reasoning_efforts(processor)
            if not non_reasoning and not is_hy4 else codec.REASONING_EFFORTS),
        default_presence_penalty=default_presence_penalty,
        default_min_p=(tekken.MISTRAL5_DEFAULT_MIN_P if is_mistral5 else 0.0),
        default_temperature=(tekken.MISTRAL5_DEFAULT_TEMPERATURE if is_mistral5 else 0.0),
        default_reasoning_effort=(
            str(reasoning_capability.get("default_effort", tekken.MISTRAL5_DEFAULT_REASONING_EFFORT))
            if is_mistral5
            else muse_glimmer.DEFAULT_REASONING_EFFORT if is_muse_glimmer
            else (
                str(reasoning_capability.get("default_effort", inkling2.INKLING2_DEFAULT_REASONING_EFFORT))
                if is_inkling2 else codec.DEFAULT_REASONING_EFFORT
            )),
        default_reasoning_budget_tokens=opts.reasoning_budget_tokens,
        default_answer_reserve_tokens=opts.answer_reserve_tokens,
        default_reasoning_close_mode=opts.reasoning_close_mode,
        reasoning_soft_close_tokens=soft_close_tokens,
        vision_encoder=vision_encoder,
        muse_glimmer=is_muse_glimmer,
        sidecar_v7_enabled=sidecar_v7_enabled,
        sidecar_v7_profile=getattr(opts, "sidecar_v7_profile", "observe"),
        sidecar_v7_telemetry_dir=resolved_telemetry_dir,
        kv_bank_path=resolved_kv_bank_path,
        kv_bank_auto_capture=resolved_kv_bank_auto_capture,
        kv_bank_top_k=int(getattr(opts, "kv_bank_top_k", 4)),
        kv_bank_min_score=float(getattr(opts, "kv_bank_min_score", 1.25)),
        kv_bank_max_mount_pages=int(getattr(opts, "kv_bank_max_mount_pages", 64)),
        kv_bank_max_pages=int(getattr(opts, "kv_bank_max_pages", 4096)),
        kv_fork_enabled=resolved_kv_fork_enabled,
        kv_fork_step=resolved_kv_fork_step,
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

    speculative = speculative_meta(opts, compute.capabilities)
    cap_mtp_enabled = getattr(compute.capabilities, "mtp_enabled", None)
    resolved_mtp_enabled = (
        cap_mtp_enabled
        if isinstance(cap_mtp_enabled, bool)
        else (speculative is not None and speculative.get("method") == "mtp")
    )

    can_enforce_thinking = (
        not is_hy4
        and not is_muse_glimmer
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
    prefix_cache_strategy = ("off" if not opts.prefix_cache else ("slot" if is_hy4 else "radix"))
    resolved_prefix_checkpoints = (
        cap_checkpoints
        if cap_checkpoints is not None
        else (0 if not compute.capabilities.prefix_cache else opts.prefix_cache_max_entries)
    )
    resolved_prefix_policy = (
        cap_policy if cap_policy is not None else (
            "keep-all" if prefix_cache_strategy == "slot" else opts.prefix_cache_policy)
    )
    resolved_prefix_host_bytes = cap_host_bytes
    auto_checkpoints = getattr(compute.capabilities, "prefix_cache_checkpoints_auto", None)
    if not isinstance(auto_checkpoints, bool):
        auto_checkpoints = opts.prefix_cache_max_entries == "auto"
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
            "large_context_tokens": large_context_tokens,
            "large_context_inference_budget_tokens":
                large_context_inference_budget_tokens,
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
        "parallel_mode": "auto" if getattr(opts, "_parallel_auto", False) else "explicit",
        "kv_cache_dtype": opts.kv_cache_dtype,
        **({"mtp_kv_cache_dtype": getattr(compute.capabilities, "mtp_kv_cache_dtype", None),
            "spec_verify_budget": getattr(compute.capabilities, "spec_verify_budget", None),
            "spec_budget_policy": getattr(compute.capabilities, "spec_budget_policy", None)}
           if is_mistral5 else {}),
        "kv_cache_dtype_mode": "auto" if opts._kv_cache_dtype_auto else "explicit",
        "working_set_reserve_gib": opts.working_set_reserve_gib,
        "prefix_cache_strategy": prefix_cache_strategy,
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
    trainer_proc: subprocess.Popen | None = None
    trainer_info = {
        "enabled": bool(sv7_defaults["online_train_enabled"]),
        "process": None,
        "train_gpus": list(sv7_defaults["train_gpus"]),
        "telemetry_dir": resolved_telemetry_dir,
        "work_dir": sv7_defaults["work_dir"],
    }
    app = create_app(service, compute, server_meta, api_key=opts.api_key)
    if app is not None:
        app["sidecar_v7_trainer_info"] = trainer_info
        app["kv_bank_path"] = resolved_kv_bank_path
    runner = _http_runner(app)
    await runner.setup()
    site = web.TCPSite(runner, opts.host, opts.port)
    await site.start()

    if is_muse_glimmer and sv7_defaults["online_train_enabled"]:
        trainer_script = _resolve_sidecar_trainer_script()
        if trainer_script is not None and sv7_defaults["train_gpus"]:
            loopback_host = "127.0.0.1" if opts.host in ("0.0.0.0", "::", "") else opts.host
            trainer_cmd = [
                sys.executable,
                str(trainer_script),
                "--model-dir", str(opts.model_dir),
                "--telemetry-dir", str(resolved_telemetry_dir),
                "--work-dir", str(sv7_defaults["work_dir"]),
                "--train-gpus", ",".join(str(g) for g in sv7_defaults["train_gpus"]),
                "--server-url", f"http://{loopback_host}:{opts.port}",
                "--poll-sec", str(float(getattr(opts, "sidecar_v7_train_poll_sec", 30.0))),
                "--sleep-idle-sec", str(float(getattr(opts, "sidecar_v7_sleep_idle_sec", 300.0))),
                "--sleep-interval-sec", str(float(getattr(opts, "sidecar_v7_sleep_interval_sec", 3600.0))),
            ]
            if resolved_qsa_path:
                trainer_cmd.extend(["--base-sfqsa", str(resolved_qsa_path)])
            if resolved_sleep_lora_path:
                trainer_cmd.extend(["--base-sleep-lora", str(resolved_sleep_lora_path)])
            if resolved_kv_bank_path:
                trainer_cmd.extend(["--kv-bank", str(resolved_kv_bank_path)])
            try:
                Path(resolved_telemetry_dir).mkdir(parents=True, exist_ok=True)
                Path(sv7_defaults["work_dir"]).mkdir(parents=True, exist_ok=True)
                trainer_log_path = Path(sv7_defaults["work_dir"]) / "online_trainer.log"
                trainer_log = trainer_log_path.open("a", encoding="utf-8")
                trainer_proc = subprocess.Popen(
                    trainer_cmd,
                    stdout=trainer_log,
                    stderr=subprocess.STDOUT,
                )
                trainer_log.close()
                trainer_info["process"] = trainer_proc
            except Exception as exc:
                _log(f"MuseGlimmer online/sleep trainer failed to start: {exc}")
        elif not sv7_defaults["train_gpus"]:
            _log(
                "MuseGlimmer online/sleep trainer: telemetry active, no spare GPU detected "
                "(pass --sidecar-v7-train-gpus to assign explicitly)"
            )

    address = f"http://{opts.host}:{opts.port}"
    _log("")
    _log("Shelf Server")
    _log("")
    _log(_banner("Model:", f"{opts.model} ({Path(opts.model_dir).name})"))
    _log(_banner("Endpoint:", f"{address}/v1"))
    context_display = f"{opts.max_seq_len} (auto)" if opts._max_seq_len_auto else str(opts.max_seq_len)
    _log(_banner("Context:", context_display))
    replica_width = opts.tensor_parallel
    if replica_width > 1:
        parallel_parts = []
        if opts.tensor_parallel > 1:
            parallel_parts.append(f"TP={opts.tensor_parallel}")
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
                 f"(strategy={prefix_cache_strategy}, "
                 f"policy={resolved_prefix_policy}, "
                 f"checkpoints={prefix_checkpoints_display}, "
                 f"host_ram={prefix_host_ram_desc}, "
                 f"save_interval={opts.prefix_cache_save_interval}, "
                 f"capabilities.prefix_cache="
                 f"{str(compute.capabilities.prefix_cache).lower()})"))
    if speculative and speculative.get("method") == "dflash2":
        _log(_banner("Speculative:", f"DFlash2 ({speculative['drafts']} drafts)"))
        if opts.dflash2_model_dir:
            _log(_banner("Draft model:", Path(opts.dflash2_model_dir).name))
    elif resolved_mtp_enabled:
        mtp_drafts = speculative["drafts"] if speculative else 0
        parts = [f"{mtp_drafts} drafts"]
        if speculative and speculative.get("c1_dyn_k"):
            parts.append(f"c1={speculative.get('c1_auto_drafts', 4)}(dyn-k)")
        if speculative and speculative.get("ngram"):
            parts.append("ngram=on")
        if opts._mtp_auto:
            parts.append("auto")
        _log(_banner("Speculative:", f"MTP ({', '.join(parts)})"))
    elif speculative and speculative.get("method") == "dfly2":
        adaptive_suffix = ", adaptive" if speculative.get("adaptive") else ""
        _log(_banner("Speculative:", f"DFly2 ({speculative['drafts']} drafts{adaptive_suffix})"))
        if opts.dfly_dir:
            _log(_banner("Draft model:", Path(opts.dfly_dir).name))
    elif speculative and speculative.get("method") == "ngram":
        _log(_banner("Speculative:", f"N-gram ({speculative['drafts']} drafts)"))
    else:
        spec_off = "off (--no-mtp)" if (not opts._mtp_auto and opts.mtp is False) else "off"
        _log(_banner("Speculative:", spec_off))
    if getattr(opts, "kv_tier_dir", None):
        _log(_banner("KV tier:", f"{opts.kv_tier_dir} (L2=1024 MiB, L3=8192 MiB)"))
    if is_muse_glimmer:
        sv7_parts = []
        sv7_parts.append(
            f"QSA={'on' if resolved_qsa_path else 'auto(no-file)'}"
            f"(sp={int(sv7_defaults['qsa_sparse_prefill'])},pin={sv7_defaults['qsa_pin_recent']})"
        )
        mem_parts = []
        if resolved_sleep_lora_path:
            mem_parts.append("L2-SwiGLU")
        if resolved_shallow_ple_path:
            mem_parts.append("Shallow")
        sv7_parts.append(f"Memory={'+'.join(mem_parts) if mem_parts else 'auto(no-file)'}")
        if resolved_kv_bank_path:
            sv7_parts.append(f"KV-Bank=on({'auto-cap' if resolved_kv_bank_auto_capture else 'read-only'})")
        elif opts.tensor_parallel > 2:
            sv7_parts.append("KV-Bank=off(tp>2)")
        elif opts.data_parallel > 1:
            sv7_parts.append("KV-Bank=off(dp>1)")
        else:
            sv7_parts.append("KV-Bank=off")
        if resolved_kv_fork_enabled:
            sv7_parts.append(f"KV-Fork=on(@{resolved_kv_fork_step})")
        elif opts.tensor_parallel > 2:
            sv7_parts.append("KV-Fork=off(tp>2)")
        elif opts.data_parallel > 1:
            sv7_parts.append("KV-Fork=off(dp>1)")
        else:
            sv7_parts.append("KV-Fork=off")
        if sv7_defaults["online_train_enabled"]:
            if trainer_proc is not None and trainer_proc.poll() is None:
                sv7_parts.append(f"Online/Sleep=on(gpus={','.join(str(g) for g in sv7_defaults['train_gpus'])})")
            else:
                sv7_parts.append("Online/Sleep=telemetry-only(no-spare-gpu)")
        else:
            sv7_parts.append("Online/Sleep=off")
        _log(_banner("SidecarV7:", ", ".join(sv7_parts)))
    thinking_desc = (
        f"thinking {resolved_thinking_budget}, answer reserve {resolved_answer_reserve}, "
        f"close={opts.reasoning_close_mode}"
        if resolved_thinking_budget > 0
        else f"thinking unlimited, default answer reserve {opts.answer_reserve_tokens}, "
             f"close={opts.reasoning_close_mode}"
    )
    _log(_banner("Inference budget:",
                 f"{opts.inference_budget_tokens} tokens ({thinking_desc})"))
    if large_context_tokens > 0 and not is_hy4:
        large_thinking, _ = (
            resolve_thinking_budget(
                large_context_inference_budget_tokens,
                default_reasoning_budget=opts.reasoning_budget_tokens,
                default_answer_reserve=opts.answer_reserve_tokens,
                close_length=close_length,
            )
            if can_enforce_thinking else (0, 0)
        )
        large_desc = f"thinking {large_thinking}" if large_thinking > 0 else "thinking unlimited"
        _log(_banner(f"  prompt > {large_context_tokens}:",
                     f"{large_context_inference_budget_tokens} tokens ({large_desc})"))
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

    watcher = asyncio.create_task(_watch_compute(compute, stop))
    compute_failed = False
    try:
        await stop.wait()
        compute_failed = (
            getattr(compute, "fatal_error", None) is not None or not compute.is_alive()
        )
        if not compute_failed and watcher.done() and not watcher.cancelled():
            compute_failed = bool(watcher.result())
    finally:
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass
    _log("Shelf Server shutting down...")
    if resolved_kv_bank_path and hasattr(compute, "kv_bank") and compute.is_alive():
        try:
            kb_st = await compute.kv_bank("status")
            if int(kb_st.get("live_chunks", 0)) > 0 or Path(resolved_kv_bank_path).is_file():
                Path(resolved_kv_bank_path).parent.mkdir(parents=True, exist_ok=True)
                await compute.kv_bank("save", path=resolved_kv_bank_path)
                _log(f"MuseGlimmer KV Bank saved (path={resolved_kv_bank_path})")
        except Exception as exc:
            _log(f"MuseGlimmer KV Bank save failed: {exc}")
    _stop_subprocess_gracefully(trainer_proc)
    await runner.cleanup()
    if vision_encoder is not None and hasattr(vision_encoder, "close"):
        vision_encoder.close()
    return 1 if compute_failed else 0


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
