"""OpenAI ChatRequest to Shelf compute and back.

ChatService owns the transformation chain and nothing else:

    OpenAI ChatRequest
          -> HF messages
          -> HF chat template
          -> token IDs
          -> AsyncComputeClient
          -> generated token IDs
          -> モデルごとの応答解析（思考、本文、ツール呼び出し）
          -> internal assistant response

HTTP concerns live in ``shelf_server.py``; wire encoding lives in
``openai_protocol.py``.
"""

from __future__ import annotations

import array
import asyncio
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from shelf_chat import codec, reasoning

from . import muse_glimmer as muse_codec
from .vision_encoder import cleanup_mm_payload
from .compute_client import (
    ComputeCancelled,
    ComputeError,
    ComputeInvalidArgument,
    ComputeUnavailableError,
    new_random_seed,
)
from .openai_protocol import (
    DEFAULT_ANSWER_RESERVE_TOKENS,
    DEFAULT_REASONING_CLOSE_MODE,
    ChatRequest,
    ChatServiceError,
    OpenAIProtocolError,
    PostThinkingSampling,
    openai_messages_to_hf_multimodal_with_types,
    resolve_thinking_budget,
)

_FINISH_REASON_MAP = {
    "stop": "stop",
    "length": "length",
}


class _PrepareCancelled(Exception):
    pass


@dataclass(frozen=True)
class PreparedChat:
    prompt_ids: list[int]
    tools: Optional[list[dict]]
    max_new_tokens: int
    enable_thinking: bool = True
    reasoning_budget_tokens: int = 0
    reasoning_close_token: int = -1
    reasoning_soft_close_tokens: tuple[int, ...] = ()
    tool_prefix: str = ""
    grammar: Any = None
    reasoning_open_token: int = -1
    post_thinking: Optional[PostThinkingSampling] = None
    prefix_cache_save_hint: int = 0
    mm_payload_path: Optional[str] = None
    mrope_delta: int = 0
    channel_prefix: str = ""


@dataclass(frozen=True)
class AssistantResult:
    content: str
    tool_calls: list[dict]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: Optional[int] = None
    reasoning_content: str = ""
    reasoning_tokens: int = 0
    stop_sequence: Optional[str] = None


@dataclass(frozen=True)
class ReasoningDelta:
    text: str


@dataclass(frozen=True)
class ContentDelta:
    text: str


@dataclass(frozen=True)
class ToolCallDelta:
    index: int
    call_id: str
    name: Optional[str] = None
    arguments: str = ""


@dataclass(frozen=True)
class StreamDone:
    finish_reason: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    speculative_stats: Optional[dict] = None
    reasoning_tokens: int = 0
    stop_sequence: Optional[str] = None


def _cached_tokens(done: dict) -> Optional[int]:
    value = done.get("restored_tokens")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def map_finish_reason(raw: str, *, has_tool_calls: bool) -> str:
    mapped = _FINISH_REASON_MAP.get(raw)
    if mapped is None:
        raise ChatServiceError(
            f"unsupported compute finish reason: {raw!r}",
            code="compute_error",
        )
    return "tool_calls" if mapped == "stop" and has_tool_calls else mapped


def _complete_tool_text(text: str) -> tuple[str, bool]:
    ink_open = "<|content_invoke_tool_json|>"
    ink_close = "<|end_message|>"
    ink_start = text.rfind(ink_open)
    if ink_start != -1 and ink_start > text.rfind(ink_close):
        return text[:ink_start], False
    for size in range(len(ink_open) - 1, 4, -1):
        if text.endswith(ink_open[:size]):
            return text[:-size], False
    start = text.rfind("<tool_call>")
    if start > text.rfind("</tool_call>"):
        return text[:start], False
    marker = "<tool_call>"
    for size in range(len(marker) - 1, 4, -1):
        if text.endswith(marker[:size]):
            return text[:-size], False
    return text, True


def log_tokens(generated_ids) -> None:
    path = os.environ.get("SHELF_SERVER_TOKEN_LOG")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(",".join(str(int(t)) for t in generated_ids) + "\n")
    except OSError:
        pass


_PREPARE_CONCURRENCY = min(6, max(2, os.cpu_count() or 4))


class ChatService:
    def __init__(self, processor, compute, model_name: str, max_seq_len: int,
                 inference_budget_tokens: int = 32768,
                 large_context_tokens: int = 0,
                 large_context_inference_budget_tokens: int = 0,
                 reasoning_close_token: int = -1, vocab_size: int = 0,
                 supports_reasoning: bool = True, prompt_processor=None,
                 supported_reasoning_efforts: Optional[tuple[str, ...]] = None,
                 reasoning_open_token: int = -1,
                 default_presence_penalty: float = 0.0,
                 default_min_p: float = 0.0,
                 default_temperature: float = 0.0,
                 default_reasoning_effort: str = codec.DEFAULT_REASONING_EFFORT,
                 default_reasoning_budget_tokens: int = 0,
                 default_answer_reserve_tokens: int = DEFAULT_ANSWER_RESERVE_TOKENS,
                 default_reasoning_close_mode: str = DEFAULT_REASONING_CLOSE_MODE,
                 reasoning_soft_close_tokens: tuple[int, ...] | None = None,
                 vision_encoder: Any = None,
                 muse_glimmer: bool | None = None,
                 sidecar_v7_enabled: bool = False,
                 sidecar_v7_profile: str = "default",
                 sidecar_v7_telemetry_dir: str | None = None,
                 kv_bank_path: str | None = None,
                 kv_bank_auto_capture: bool = False,
                 kv_bank_top_k: int = 4,
                 kv_bank_min_score: float = 1.25,
                 kv_bank_max_mount_pages: int = 64,
                 kv_bank_max_pages: int = 4096,
                 kv_fork_enabled: bool = False,
                 kv_fork_step: int = 2400):
        self._processor = processor
        self._muse_glimmer = (muse_codec.is_muse_glimmer_processor(processor)
                              if muse_glimmer is None else bool(muse_glimmer))
        self._sidecar_v7_enabled = bool(sidecar_v7_enabled and self._muse_glimmer)
        self._sidecar_v7_profile = str(sidecar_v7_profile)
        self._sidecar_v7_telemetry_dir = str(sidecar_v7_telemetry_dir) if sidecar_v7_telemetry_dir else None
        self._kv_bank_path = str(kv_bank_path) if kv_bank_path else None
        self._kv_bank_auto_capture = bool(kv_bank_auto_capture and self._muse_glimmer)
        self._kv_bank_enabled = bool((self._kv_bank_path or self._kv_bank_auto_capture) and self._muse_glimmer)
        self._kv_bank_top_k = max(1, int(kv_bank_top_k))
        self._kv_bank_min_score = float(kv_bank_min_score)
        self._kv_bank_max_mount_pages = max(1, int(kv_bank_max_mount_pages))
        self._kv_bank_max_pages = max(0, int(kv_bank_max_pages))
        self._kv_fork_enabled = bool(kv_fork_enabled and self._muse_glimmer)
        self._kv_fork_step = max(256, int(kv_fork_step))
        self._kv_fork_judge_cache: tuple[list[int], list[int], list[int]] | None = None
        tokenizer = getattr(processor, "tokenizer", processor)
        self._tekken = tokenizer if getattr(tokenizer, "_shelf_mistral5", False) else None
        self._prompt_processor = processor if prompt_processor is None else prompt_processor
        if codec.supports_parallel_prepare(self._prompt_processor):
            if (not getattr(self._prompt_processor, "_shelf_hy4", False)
                    and not self._muse_glimmer):
                codec.reasoning_capability(self._prompt_processor)
            self._prepare_lock = threading.BoundedSemaphore(_PREPARE_CONCURRENCY)
        else:
            self._prepare_lock = threading.Lock()
        self._compute = compute
        self._model_name = model_name
        self._max_seq_len = max_seq_len
        self._inference_budget_tokens = inference_budget_tokens
        self._large_context_tokens = large_context_tokens
        self._large_context_inference_budget_tokens = (
            large_context_inference_budget_tokens)
        self._reasoning_open_token = reasoning_open_token
        self._reasoning_close_token = reasoning_close_token
        self._supports_reasoning = bool(supports_reasoning)
        self._default_presence_penalty = float(default_presence_penalty)
        self._default_min_p = float(default_min_p)
        self._default_temperature = float(default_temperature)
        self._default_reasoning_effort = str(default_reasoning_effort)
        self._default_reasoning_budget_tokens = int(default_reasoning_budget_tokens)
        self._default_answer_reserve_tokens = int(default_answer_reserve_tokens)
        self._default_reasoning_close_mode = str(default_reasoning_close_mode)
        if (reasoning_soft_close_tokens is None and reasoning_close_token >= 0
                and not self._muse_glimmer):
            reasoning_soft_close_tokens = codec.reasoning_soft_close_ids(self._prompt_processor)
        self._reasoning_soft_close_tokens = tuple(reasoning_soft_close_tokens or ())
        self._supported_reasoning_efforts = (
            tuple(supported_reasoning_efforts)
            if supported_reasoning_efforts is not None
            else (muse_codec.REASONING_EFFORTS if self._muse_glimmer else codec.REASONING_EFFORTS)
        )
        from .structured_output import GrammarFactory
        self._grammar_factory = GrammarFactory(self._prompt_processor, vocab_size)
        self._vision_encoder = vision_encoder
        self._prefix_hint_lock = threading.Lock()
        self._prefix_hint_cache: OrderedDict[bytes, tuple[int, bytes]] = OrderedDict()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def muse_glimmer(self) -> bool:
        return getattr(self, "_muse_glimmer", False)

    @property
    def inference_budget_tokens(self) -> int:
        return self._inference_budget_tokens

    @property
    def large_context_tokens(self) -> int:
        return self._large_context_tokens

    @property
    def large_context_inference_budget_tokens(self) -> int:
        return self._large_context_inference_budget_tokens

    @property
    def inference_budget_ceiling(self) -> int:
        return max(self._inference_budget_tokens,
                   self._large_context_inference_budget_tokens)

    @property
    def reasoning_close_token(self) -> int:
        return self._reasoning_close_token

    @property
    def default_presence_penalty(self) -> float:
        return self._default_presence_penalty

    @property
    def default_min_p(self) -> float:
        return self._default_min_p

    @property
    def default_temperature(self) -> float:
        return self._default_temperature

    @property
    def default_reasoning_effort(self) -> str:
        return self._default_reasoning_effort

    @property
    def default_reasoning_budget_tokens(self) -> int:
        return self._default_reasoning_budget_tokens

    @property
    def default_answer_reserve_tokens(self) -> int:
        return self._default_answer_reserve_tokens

    @property
    def default_reasoning_close_mode(self) -> str:
        return self._default_reasoning_close_mode

    @property
    def reasoning_soft_close_tokens(self) -> tuple[int, ...]:
        return self._reasoning_soft_close_tokens

    @property
    def supported_reasoning_efforts(self) -> tuple[str, ...]:
        return self._supported_reasoning_efforts

    def inference_budget_for(self, prompt_tokens: int) -> int:
        if (self._large_context_inference_budget_tokens > 0 and
                self._large_context_tokens > 0 and
                prompt_tokens > self._large_context_tokens):
            return self._large_context_inference_budget_tokens
        return self._inference_budget_tokens

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    @property
    def compute(self):
        return self._compute

    @property
    def vision_supported(self) -> bool:
        if self._vision_encoder is None:
            return False
        caps = getattr(self._compute, "capabilities", None)
        if caps is not None and hasattr(caps, "vision_supported"):
            return bool(caps.vision_supported)
        return True

    # ------------------------------------------------------------------ prepare

    def prepare(
        self,
        request: ChatRequest,
        *,
        cancel_event: Optional[threading.Event] = None,
        register_mm_path: Any = None,
    ) -> PreparedChat:
        if getattr(self, "_muse_glimmer", False):
            with self._prepare_lock:
                return self._prepare_muse_glimmer(
                    request, cancel_event=cancel_event, register_mm_path=register_mm_path)
        with self._prepare_lock:
            return self._prepare(
                request,
                cancel_event=cancel_event,
                register_mm_path=register_mm_path,
            )

    async def prepare_async(self, request: ChatRequest) -> PreparedChat:
        cancel_event = threading.Event()
        created_paths: list[str] = []
        lock = threading.Lock()

        def register_path(path: str) -> None:
            with lock:
                if cancel_event.is_set():
                    cleanup_mm_payload(path)
                    raise _PrepareCancelled("request cancelled during prepare")
                created_paths.append(path)

        try:
            return await asyncio.to_thread(
                self.prepare,
                request,
                cancel_event=cancel_event,
                register_mm_path=register_path,
            )
        except BaseException:
            cancel_event.set()
            with lock:
                for p in created_paths:
                    cleanup_mm_payload(p)
                created_paths.clear()
            raise

    def _compute_prefix_save_hint(
        self,
        messages: list[dict],
        tools: Optional[list[dict]],
        request: ChatRequest,
        template_kwargs: Optional[dict[str, Any]],
        prompt_ids: list[int],
    ) -> int:
        sys_end = 0
        while sys_end < len(messages) and messages[sys_end].get("role") in ("system", "developer"):
            sys_end += 1
        if sys_end == 0 or sys_end >= len(messages):
            return 0
        key = hashlib.sha256(json.dumps(
            (messages[:sys_end], tools, request.enable_thinking, request.reasoning_effort,
             request.preserve_thinking, template_kwargs),
            separators=(",", ":"),
        ).encode()).digest()

        def fingerprint(length: int) -> bytes:
            return hashlib.sha256(array.array("I", prompt_ids[:length])).digest()

        with self._prefix_hint_lock:
            cached = self._prefix_hint_cache.get(key)
            if cached is not None:
                self._prefix_hint_cache.move_to_end(key)
        if cached is not None:
            length, digest = cached
            if length < len(prompt_ids) and fingerprint(length) == digest:
                return length
        try:
            prefix = codec.prefix_ids(
                self._prompt_processor,
                messages[:sys_end],
                tools=tools,
                enable_thinking=request.enable_thinking,
                reasoning_effort=(request.reasoning_effort if request.enable_thinking else None),
                preserve_thinking=request.preserve_thinking,
                template_kwargs=template_kwargs,
            )
        except Exception:
            return 0
        limit = min(len(prefix), len(prompt_ids) - 1)
        if limit <= 0:
            return 0
        if len(prefix) <= limit and prompt_ids[:len(prefix)] == prefix:
            lcp = len(prefix)
        else:
            lcp = 0
            while lcp < limit and prompt_ids[lcp] == prefix[lcp]:
                lcp += 1
        if lcp <= 0:
            return 0
        digest = fingerprint(lcp)
        with self._prefix_hint_lock:
            self._prefix_hint_cache[key] = (lcp, digest)
            self._prefix_hint_cache.move_to_end(key)
            while len(self._prefix_hint_cache) > 64:
                self._prefix_hint_cache.popitem(last=False)
        return lcp

    def _prepare(
        self,
        request: ChatRequest,
        *,
        cancel_event: Optional[threading.Event] = None,
        register_mm_path: Any = None,
    ) -> PreparedChat:
        messages, raw_images = openai_messages_to_hf_multimodal_with_types(request.messages)

        tokenizer = getattr(self._prompt_processor, "tokenizer", self._prompt_processor)
        mistral5 = getattr(tokenizer, "_shelf_mistral5", False)
        tools = request.tools if request.tool_choice != "none" else None
        strict_tools = bool(tools and any(t["function"].get("strict") for t in tools))
        choose_tool_name = request.tool_choice == "required" and len(tools or ()) > 1
        grammar_tools = strict_tools or (choose_tool_name and not mistral5)
        if request.ignore_eos and (request.response_schema is not None or grammar_tools):
            raise OpenAIProtocolError("ignore_eos is incompatible with structured output",
                                      param="ignore_eos", code="unsupported_parameter")
        if strict_tools and request.stop:
            raise OpenAIProtocolError("strict tools do not support stop", param="stop", code="unsupported_parameter")
        if raw_images:
            if not self.vision_supported:
                raise OpenAIProtocolError(
                    "image input is not supported for this server configuration",
                    param="messages",
                    code="unsupported_parameter",
                )
            if request.response_schema is not None or grammar_tools:
                raise OpenAIProtocolError(
                    "structured output grammar is not supported with image inputs",
                    param="response_format" if request.response_schema is not None else "tools",
                    code="unsupported_parameter",
                )
        translation = type(tokenizer).__name__ == "Plamo3Tokenizer"
        if request.template_kwargs and not translation:
            raise OpenAIProtocolError(
                "translation template arguments require a PLaMo 3 tokenizer",
                param="chat_template_kwargs", code="unsupported_parameter")
        if translation and (request.response_schema is not None or grammar_tools):
            raise OpenAIProtocolError(
                "structured output is not supported by PLaMo 3 translation models",
                param="response_format" if request.response_schema is not None else "tools",
                code="unsupported_parameter")

        template_kwargs = request.template_kwargs
        if getattr(tokenizer, "_shelf_inkling2", False):
            if (request.response_schema is not None or grammar_tools or request.post_thinking is not None
                    or request.presence_penalty or request.reasoning_budget_tokens):
                raise OpenAIProtocolError(
                    "Inkling-2 は構造化出力、post_thinking、presence_penalty、思考予算に対応していません",
                    code="unsupported_parameter")
        if getattr(tokenizer, "_shelf_hy4", False):
            if tools or request.response_schema is not None:
                raise OpenAIProtocolError("Hy4 はテキスト生成に対応します")
            if request.post_thinking is not None:
                raise OpenAIProtocolError(
                    "Hy4 は post_thinking に対応していません",
                    param="post_thinking",
                    code="unsupported_parameter",
                )
            if request.presence_penalty != 0.0:
                raise OpenAIProtocolError(
                    "Hy4 は presence_penalty に対応していません",
                    param="presence_penalty",
                    code="unsupported_parameter",
                )
            if request.reasoning_budget_tokens is not None and request.reasoning_budget_tokens > 0:
                raise OpenAIProtocolError(
                    "Hy4 は reasoning_budget_tokens に対応していません",
                    param="reasoning_budget_tokens",
                    code="unsupported_parameter",
                )
            if request.min_p or request.top_k > 64 or (request.temperature > 0 and request.top_p < 1 and not request.top_k):
                raise OpenAIProtocolError("Hy4 の sampling は top_k 0〜64、top_p を使う場合は top_k が必要です")
            effort = "max" if request.effort_given and request.reasoning_effort == "xhigh" else "high"
            template_kwargs = {"reasoning_effort": effort if request.enable_thinking else "no_think",
                               "preserved_thinking": request.preserve_thinking}
        try:
            prompt_ids = codec.prompt_ids(
                self._prompt_processor,
                messages,
                tools=tools,
                enable_thinking=request.enable_thinking,
                reasoning_effort=(request.reasoning_effort
                                  if request.enable_thinking else None),
                preserve_thinking=request.preserve_thinking,
                template_kwargs=template_kwargs,
            )
        except OpenAIProtocolError:
            raise
        except Exception as exc:
            raise OpenAIProtocolError(
                f"chat template failed: {exc}",
                param="messages",
            ) from exc

        tool_prefix = ""
        if request.tool_choice in ("required", "named") and not strict_tools:
            if getattr(tokenizer, "_shelf_inkling2", False):
                name = request.forced_tool_name or tools[0]["function"]["name"]
                tool_prefix = "<|content_invoke_tool_json|>"
                prefix = name + tool_prefix
                prompt_ids += list(tokenizer.encode(prefix, add_special_tokens=False))
            else:
                tool_prefix = "[TOOL_CALLS]" if mistral5 else "<tool_call>\n<function="
                if not choose_tool_name:
                    name = request.forced_tool_name or tools[0]["function"]["name"]
                    tool_prefix += name + ("[ARGS]" if mistral5 else ">\n")
                close = "[/THINK]" if mistral5 else "</think>\n\n"
                prefix = (close if request.enable_thinking else "") + tool_prefix
                prompt_ids += list(tokenizer.encode(prefix, add_special_tokens=False))

        expanded_prompt_len = len(prompt_ids)
        if raw_images:
            try:
                vision_plan = self._vision_encoder.inspect_images(raw_images)
            except OpenAIProtocolError:
                raise
            except ValueError as exc:
                raise OpenAIProtocolError(str(exc), param="messages") from exc
            except Exception as exc:
                raise ChatServiceError("vision inspection failed", code="compute_error") from exc
            img_tok = self._vision_encoder.config.image_token_id
            placeholder_count = sum(1 for tid in prompt_ids if int(tid) == img_tok)
            if placeholder_count != len(vision_plan.tokens_per_image):
                raise OpenAIProtocolError(
                    f"prompt had {placeholder_count} image placeholders, expected {len(vision_plan.tokens_per_image)}",
                    param="messages",
                )
            expanded_prompt_len = (
                len(prompt_ids) - placeholder_count + sum(vision_plan.tokens_per_image)
            )

        if expanded_prompt_len >= self._max_seq_len:
            raise OpenAIProtocolError(
                "context length exceeded",
                param="messages",
            )

        remaining = self._max_seq_len - expanded_prompt_len

        budget = self.inference_budget_for(expanded_prompt_len)
        max_new_tokens = min(request.max_new_tokens, budget, remaining)

        effective_thinking = (
            bool(request.enable_thinking)
            and self._supports_reasoning
            and not translation
            and not tool_prefix
        )
        if request.reasoning_budget_tokens is not None and request.reasoning_budget_tokens > 0:
            if not self._supports_reasoning or translation:
                raise OpenAIProtocolError(
                    "reasoning_budget_tokens requires a reasoning model",
                    param="reasoning_budget_tokens",
                    code="unsupported_parameter",
                )
        reasoning_budget_tokens = 0
        reasoning_soft_close_tokens: tuple[int, ...] = ()
        if effective_thinking and self._reasoning_close_token >= 0:
            close_mode = request.reasoning_close_mode or self._default_reasoning_close_mode
            candidate = self._reasoning_soft_close_tokens if close_mode == "soft" else ()
            reasoning_budget_tokens, reserve = resolve_thinking_budget(
                max_new_tokens,
                requested_reasoning_budget=request.reasoning_budget_tokens,
                default_reasoning_budget=self._default_reasoning_budget_tokens,
                requested_answer_reserve=request.answer_reserve_tokens,
                default_answer_reserve=self._default_answer_reserve_tokens,
                reserve_answer_tokens=request.reserve_answer_tokens,
                close_length=max(1, len(candidate)),
            )
            if reasoning_budget_tokens and candidate and (
                reserve == 0 or reasoning_budget_tokens + len(candidate) + reserve <= max_new_tokens
            ):
                reasoning_soft_close_tokens = candidate

        effective_post_thinking = request.post_thinking
        if request.post_thinking is not None:
            if not self._supports_reasoning or translation:
                raise OpenAIProtocolError(
                    "post_thinking requires a reasoning model",
                    param="post_thinking",
                    code="unsupported_parameter",
                )
            if self._reasoning_close_token < 0:
                raise OpenAIProtocolError(
                    "post_thinking requires a single reasoning close token",
                    param="post_thinking",
                    code="unsupported_parameter",
                )
        if (not request.presence_penalty_given
                and request.presence_penalty != 0.0
                and effective_thinking
                and self._reasoning_close_token >= 0):
            if effective_post_thinking is None:
                effective_post_thinking = PostThinkingSampling(
                    temperature=request.temperature,
                    top_p=request.top_p,
                    min_p=request.min_p,
                    top_k=request.top_k,
                    presence_penalty=0.0,
                )
            elif not request.post_thinking_presence_penalty_given:
                effective_post_thinking = PostThinkingSampling(
                    temperature=effective_post_thinking.temperature,
                    top_p=effective_post_thinking.top_p,
                    min_p=effective_post_thinking.min_p,
                    top_k=effective_post_thinking.top_k,
                    presence_penalty=0.0,
                )

        if (request.response_schema is not None or strict_tools) and effective_thinking and self._reasoning_close_token < 0:
            raise OpenAIProtocolError("structured output with thinking requires a single close token", param="response_format", code="unsupported_parameter")
        grammar = (self._grammar_factory.create(request.response_schema)
                   if request.response_schema is not None else None)
        if grammar_tools:
            from .structured_output import tool_structural_tag
            tag = (tokenizer.tool_grammar(tools, request.tool_choice, request.forced_tool_name)
                   if mistral5 else tool_structural_tag(tools, request.tool_choice, request.forced_tool_name,
                                                       prompt_prefix=tool_prefix))
            grammar = self._grammar_factory.create(tag, tools=True)
        if grammar is not None:
            grammar.after_reasoning = effective_thinking

        mm_payload_path: Optional[str] = None
        mrope_delta = 0
        if raw_images:
            if cancel_event is not None and cancel_event.is_set():
                raise _PrepareCancelled("request cancelled before vision encode")
            try:
                encoded_vision = self._vision_encoder.encode_image_bytes(raw_images)
                if cancel_event is not None and cancel_event.is_set():
                    raise _PrepareCancelled("request cancelled before writing vision payload")
                prompt_ids, mm_payload_path, mrope_delta = (
                    self._vision_encoder.expand_prompt_and_write_payload(
                        prompt_ids, encoded_vision
                    )
                )
                if register_mm_path is not None and mm_payload_path is not None:
                    register_mm_path(mm_payload_path)
            except _PrepareCancelled:
                cleanup_mm_payload(mm_payload_path)
                raise
            except OpenAIProtocolError:
                cleanup_mm_payload(mm_payload_path)
                raise
            except ValueError as exc:
                cleanup_mm_payload(mm_payload_path)
                raise OpenAIProtocolError(str(exc), param="messages") from exc
            except Exception as exc:
                cleanup_mm_payload(mm_payload_path)
                raise ChatServiceError("vision encoding failed", code="compute_error") from exc

        prefix_save_hint = 0
        caps = getattr(self._compute, "capabilities", None)
        if (not mm_payload_path
                and not getattr(tokenizer, "_shelf_hy4", False) and not translation
                and getattr(caps, "prefix_cache", True)):
            prefix_save_hint = self._compute_prefix_save_hint(
                messages, tools, request, template_kwargs, prompt_ids
            )

        return PreparedChat(
            prompt_ids=prompt_ids,
            tools=tools,
            max_new_tokens=max_new_tokens,
            enable_thinking=effective_thinking,
            tool_prefix=tool_prefix,
            reasoning_budget_tokens=reasoning_budget_tokens,
            reasoning_open_token=self._reasoning_open_token,
            reasoning_close_token=self._reasoning_close_token,
            reasoning_soft_close_tokens=reasoning_soft_close_tokens,
            grammar=grammar,
            post_thinking=effective_post_thinking,
            prefix_cache_save_hint=prefix_save_hint,
            mm_payload_path=mm_payload_path,
            mrope_delta=mrope_delta,
        )

    def _prepare_muse_glimmer(self, request: ChatRequest, *,
                              cancel_event: Optional[threading.Event] = None,
                              register_mm_path: Any = None) -> PreparedChat:
        messages, raw_images = openai_messages_to_hf_multimodal_with_types(request.messages)
        if not request.enable_thinking or not request.preserve_thinking:
            for message in messages:
                if message.get("role") == "assistant":
                    message.pop("reasoning_content", None)
                    message.pop("reasoning", None)
        tokenizer = getattr(self._prompt_processor, "tokenizer", self._prompt_processor)
        tools = request.tools if request.tool_choice != "none" else None
        functions = muse_codec.iter_function_tools(tools)
        strict_tools = any(function.get("strict") for _, function in functions)
        if request.ignore_eos and (request.response_schema is not None or request.tool_choice in ("required", "named")):
            raise OpenAIProtocolError("ignore_eos is incompatible with structured or forced tools",
                                      param="ignore_eos", code="unsupported_parameter")
        if strict_tools and request.stop:
            raise OpenAIProtocolError("strict tools do not support stop", param="stop", code="unsupported_parameter")
        if raw_images:
            if not self.vision_supported:
                raise OpenAIProtocolError("image input is not supported for this server configuration",
                                          param="messages", code="unsupported_parameter")
            if request.response_schema is not None or strict_tools:
                raise OpenAIProtocolError("structured output grammar is not supported with image inputs",
                                          param="response_format" if request.response_schema is not None else "tools",
                                          code="unsupported_parameter")
        if request.template_kwargs:
            raise OpenAIProtocolError("MuseGlimmer does not support translation template arguments",
                                      param="chat_template_kwargs", code="unsupported_parameter")
        if request.reasoning_budget_tokens is not None and request.reasoning_budget_tokens > 0:
            raise OpenAIProtocolError("MuseGlimmer reasoning_budget_tokens is not supported; use reasoning_effort",
                                      param="reasoning_budget_tokens", code="unsupported_parameter")
        if request.post_thinking is not None:
            raise OpenAIProtocolError("MuseGlimmer post_thinking is not supported",
                                      param="post_thinking", code="unsupported_parameter")
        if request.response_schema is not None and request.enable_thinking and self._supports_reasoning:
            raise OpenAIProtocolError(
                "MuseGlimmer structured output requires enable_thinking=false because multiple channels share one grammar",
                param="response_format", code="unsupported_parameter")
        template_kwargs = {}
        if request.response_schema is not None:
            response_format = request.response_format or {"type": "json_schema"}
            template_kwargs["response_format"] = (
                {"type": "json_object"} if response_format.get("type") == "json_object"
                else {"type": "json_schema", "json_schema": {"schema": request.response_schema}}
            )
        try:
            prompt_ids = muse_codec.prompt_ids(
                self._prompt_processor, messages, tools=tools,
                enable_thinking=request.enable_thinking,
                reasoning_effort=request.reasoning_effort if request.enable_thinking else None,
                preserve_thinking=request.preserve_thinking, template_kwargs=template_kwargs)
        except OpenAIProtocolError:
            raise
        except Exception as exc:
            raise OpenAIProtocolError(f"chat template failed: {exc}", param="messages") from exc
        if any(int(token) == muse_codec.VIDEO_TOKEN_ID for token in prompt_ids):
            raise OpenAIProtocolError("video input is not supported",
                                      param="messages", code="unsupported_parameter")
        tool_prefix = ""
        channel_prefix = ""
        if request.response_schema is not None:
            channel_prefix = muse_codec.USER_CHANNEL_PREFIX
        elif request.tool_choice in ("required", "named") and functions and (
                request.forced_tool_name is not None or len(functions) == 1):
            name = request.forced_tool_name or functions[0][0]
            tool_prefix = muse_codec.forced_tool_prefix(name)
        elif not tools and not request.enable_thinking:
            channel_prefix = muse_codec.USER_CHANNEL_PREFIX
        if tool_prefix or channel_prefix:
            prompt_ids += muse_codec.encode_text(tokenizer, tool_prefix or channel_prefix)
        effective_thinking = bool(request.enable_thinking and self._supports_reasoning and not tool_prefix)
        expanded_prompt_len = len(prompt_ids)
        if raw_images:
            try:
                vision_plan = self._vision_encoder.inspect_images(raw_images)
            except OpenAIProtocolError:
                raise
            except ValueError as exc:
                raise OpenAIProtocolError(str(exc), param="messages") from exc
            placeholder_count = sum(1 for token in prompt_ids if int(token) == self._vision_encoder.config.image_token_id)
            if placeholder_count != len(vision_plan.tokens_per_image):
                raise OpenAIProtocolError("prompt image placeholder count mismatch", param="messages")
            expanded_prompt_len = len(prompt_ids) - placeholder_count + sum(vision_plan.tokens_per_image)
        if expanded_prompt_len >= self._max_seq_len:
            raise OpenAIProtocolError("context length exceeded", param="messages")
        remaining = self._max_seq_len - expanded_prompt_len
        max_new_tokens = min(request.max_new_tokens, self.inference_budget_for(expanded_prompt_len), remaining)
        grammar = self._grammar_factory.create(request.response_schema) if request.response_schema is not None else None
        if grammar is not None:
            grammar.after_reasoning = False
        mm_payload_path = None
        mrope_delta = 0
        if raw_images:
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise _PrepareCancelled("request cancelled before vision encode")
                encoded_vision = self._vision_encoder.encode_image_bytes(raw_images)
                prompt_ids, mm_payload_path, mrope_delta = self._vision_encoder.expand_prompt_and_write_payload(
                    prompt_ids, encoded_vision)
                if register_mm_path is not None and mm_payload_path is not None:
                    register_mm_path(mm_payload_path)
            except BaseException:
                cleanup_mm_payload(mm_payload_path)
                raise
        return PreparedChat(
            prompt_ids=prompt_ids, tools=tools, max_new_tokens=max_new_tokens,
            enable_thinking=effective_thinking, tool_prefix=tool_prefix, channel_prefix=channel_prefix,
            reasoning_open_token=-1, reasoning_close_token=-1, grammar=grammar,
            mm_payload_path=mm_payload_path, mrope_delta=mrope_delta)

    # ----------------------------------------------------------------- non-stream

    async def complete(self, request: ChatRequest) -> AssistantResult:
        if getattr(self, "_muse_glimmer", False):
            return await self._complete_muse_glimmer(request)
        prepared = await self.prepare_async(request)
        try:
            if (request.stop or prepared.grammar is not None
                    or (prepared.tool_prefix and self._tekken is None)):
                content, reasoning_parts, calls = [], [], []
                done = None
                async for event in self.stream(request, prepared):
                    if isinstance(event, ContentDelta):
                        content.append(event.text)
                    elif isinstance(event, ReasoningDelta):
                        reasoning_parts.append(event.text)
                    elif isinstance(event, ToolCallDelta):
                        calls.append({"type": "function", "function": {
                            "name": event.name, "arguments": event.arguments}})
                    elif isinstance(event, StreamDone):
                        done = event
                if done is None:
                    raise ChatServiceError("compute ended without a done event", code="compute_error")
                return AssistantResult(
                    content="".join(content), tool_calls=calls,
                    finish_reason=done.finish_reason, prompt_tokens=done.prompt_tokens,
                    completion_tokens=done.completion_tokens, cached_tokens=done.cached_tokens,
                    reasoning_content="".join(reasoning_parts),
                    reasoning_tokens=done.reasoning_tokens,
                    stop_sequence=done.stop_sequence)

            done = await self._generate(prepared, request)
        finally:
            cleanup_mm_payload(prepared.mm_payload_path)

        generated_ids = [int(x) for x in done.get("generated_ids", [])]
        log_tokens(generated_ids)

        if self._tekken is not None:
            parser = self._tekken_parser(prepared, request)
            parser.feed_ids(generated_ids)
            message, _ = self._finalize_tekken(parser, request, done)
            return AssistantResult(
                content=message["content"], tool_calls=message["tool_calls"],
                finish_reason=map_finish_reason(
                    str(done.get("finish_reason", "")), has_tool_calls=bool(message["tool_calls"])),
                prompt_tokens=len(prepared.prompt_ids), completion_tokens=len(generated_ids),
                cached_tokens=_cached_tokens(done), reasoning_content=message["reasoning_content"],
                reasoning_tokens=parser.reasoning_tokens)

        split = codec.split_generation(
            self._processor, generated_ids,
            thinking=prepared.enable_thinking)

        answer = prepared.tool_prefix + split.answer
        if prepared.tools:
            answer, complete = _complete_tool_text(answer)
            if not complete and done.get("finish_reason") != "length":
                raise ChatServiceError("incomplete tool call", code="tool_parse_failure")
        try:
            parsed = codec.parse_answer(
                self._processor,
                answer,
                tools=prepared.tools,
            )
        except codec.ToolParseError as exc:
            raise ChatServiceError(
                f"tool call parse failure: {exc}",
                code="tool_parse_failure",
            ) from exc
        except codec.ToolCallingUnavailable as exc:
            raise ChatServiceError(
                str(exc),
                code="tool_calling_unavailable",
                status=400,
            ) from exc

        tool_calls = parsed["tool_calls"]
        self._validate_forced_calls(request, tool_calls, str(done.get("finish_reason", "")))

        return AssistantResult(
            content=parsed["content"],
            tool_calls=tool_calls,
            finish_reason=map_finish_reason(
                str(done.get("finish_reason", "")), has_tool_calls=bool(tool_calls)),
            prompt_tokens=len(prepared.prompt_ids),
            completion_tokens=len(generated_ids),
            cached_tokens=_cached_tokens(done),
            reasoning_content=split.reasoning,
            reasoning_tokens=split.reasoning_tokens,
        )

    def _new_muse_parser(self, prepared: PreparedChat, request: ChatRequest):
        return muse_codec.MuseGlimmerParser(
            self._processor, tools=prepared.tools, tool_choice=request.tool_choice,
            forced_tool_name=request.forced_tool_name, enable_thinking=prepared.enable_thinking,
            parse_tools=bool(prepared.tools or prepared.tool_prefix or request.tool_choice in ("required", "named")),
            prefix=prepared.tool_prefix or prepared.channel_prefix, ignore_eos=request.ignore_eos)

    @staticmethod
    def _message_text(msg: dict) -> str:
        content = msg.get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            return "\n".join(p for p in parts if p).strip()
        return ""

    def _extract_last_user_text(self, request: ChatRequest) -> str:
        for msg in reversed(getattr(request, "messages", []) or []):
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            return self._message_text(msg)
        return ""

    def _extract_last_capture_source(self, request: ChatRequest) -> tuple[str, str]:
        for msg in reversed(getattr(request, "messages", []) or []):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role not in ("user", "tool"):
                continue
            text = self._message_text(msg)
            if text:
                return role, text
        return "user", ""

    @staticmethod
    def _extract_kv_bank_entity_keys(text: str) -> list[str]:
        if not text:
            return []
        keys: set[str] = set()
        for m in re.finditer(r"([A-Za-z0-9_./-]{2,64}|[^\s,:：=「」『』()\[\]{}<>?!]{2,24})[ \t]*[:：=][ \t]*[^\s\r\n]", text):
            cand = m.group(1).strip(" ,;\"'`()[]{}<>?!:.").lower()
            if len(cand) >= 2 and cand not in ("http", "https") and not cand.isdigit():
                keys.add(cand[:128])
        for m in re.finditer(r"(?:https?://)?([A-Za-z0-9_.-]+):(\d{2,5})\b", text):
            host = m.group(1).lower()
            port = m.group(2)
            if len(host) >= 2:
                keys.add(host[:128])
                keys.add(f"{host}:{port}"[:128])
            keys.add(port)
        for m in re.finditer(r"(?<![A-Za-z0-9_.-])(?:\.?/)?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+", text):
            p = m.group(0).strip(".").lower()
            if len(p) >= 3:
                keys.add(p[:128])
        for m in re.finditer(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text):
            keys.add(m.group(0))
        for m in re.finditer(r"\b\d{4,5}\b", text):
            keys.add(m.group(0))
        for m in re.finditer(r"\b[A-Za-z0-9_.-]{3,64}\b", text):
            tok = m.group(0)
            low = tok.lower()
            if any(c in tok for c in ("_", "-")) or (any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok)):
                keys.add(low[:128])
        return sorted(keys)[:64]

    def _encode_muse_query(self, text: str) -> list[int]:
        if not text:
            return []
        tok = getattr(self._processor, "tokenizer", self._processor)
        if tok is None or not hasattr(tok, "encode"):
            return []
        try:
            enc = tok.encode(text, add_special_tokens=False)
        except TypeError:
            enc = tok.encode(text)
        if hasattr(enc, "ids"):
            return [int(x) for x in enc.ids]
        return [int(x) for x in enc]

    @staticmethod
    def _should_auto_capture(user_text: str, user_ids: list[int]) -> bool:
        if len(user_ids) < 16:
            return False
        stripped = user_text.strip()
        if not stripped:
            return False
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(lines) >= 2:
            return True
        if "?" in stripped or "？" in stripped:
            return False
        low = stripped.lower()
        question_cues = (
            "what ", "how ", "why ", "when ", "where ", "which ", "who ",
            "explain ", "summarize ", "reply only", "ですか", "ますか", "教えて",
            "答えて", "何番", "いくつ", "どちら",
        )
        if any(cue in low for cue in question_cues):
            return False
        return len(user_ids) >= 24 or any(ch in stripped for ch in (":", "：", "=", "=>", "→"))

    async def _prepare_muse_kv_bank(self, request: ChatRequest, prepared: PreparedChat) -> tuple[bool, bool]:
        if not getattr(self, "_kv_bank_enabled", False) or not hasattr(self._compute, "kv_bank"):
            return False, False
        cap_role, cap_text = self._extract_last_capture_source(request)
        cap_ids = self._encode_muse_query(cap_text)
        if self._kv_bank_auto_capture and cap_ids and self._should_auto_capture(cap_text, cap_ids):
            prompt_ids = list(prepared.prompt_ids)
            needle = cap_ids[:min(8, len(cap_ids))]
            u_off = 0
            if needle:
                for i in range(0, max(0, len(prompt_ids) - len(needle) + 1)):
                    if prompt_ids[i:i + len(needle)] == needle:
                        u_off = i
                        break
            start_page = u_off // 16
            end_tok = min(len(prompt_ids), u_off + len(cap_ids))
            total_prompt_pages = max(1, (len(prompt_ids) + 15) // 16)
            end_page = min(total_prompt_pages, max(start_page + 1, (end_tok + 15) // 16))
            num_pages = min(64, max(1, end_page - start_page))
            entity_keys = self._extract_kv_bank_entity_keys(cap_text)
            try:
                await self._compute.kv_bank("unmount")
                await self._compute.kv_bank(
                    "arm_capture",
                    start_page=start_page,
                    num_pages=num_pages,
                    append=True,
                    token_ids=cap_ids,
                    role=cap_role,
                    entity_keys=entity_keys,
                    auto_tombstone_qsa_th=0.88 if entity_keys else 0.0,
                    auto_tombstone_require_key_match=bool(entity_keys),
                )
                return True, False
            except ComputeError:
                return False, False
        user_text = self._extract_last_user_text(request)
        user_ids = self._encode_muse_query(user_text)
        if not user_ids:
            return False, False
        try:
            res = await self._compute.kv_bank(
                "select_mount",
                query_token_ids=user_ids,
                top_k=self._kv_bank_top_k,
                min_score=self._kv_bank_min_score,
                max_pages=self._kv_bank_max_mount_pages,
            )
            mounted = isinstance(res, dict) and not bool(res.get("zero_fired", True))
            return False, mounted
        except ComputeError:
            return False, False

    async def _finalize_muse_kv_bank(self, captured: bool) -> None:
        if not captured or not getattr(self, "_kv_bank_enabled", False):
            return
        if not hasattr(self._compute, "kv_bank"):
            return
        try:
            await self._compute.kv_bank("disarm")
            if self._kv_bank_max_pages > 0:
                st = await self._compute.kv_bank("status")
                if int(st.get("live_pages", 0)) > self._kv_bank_max_pages:
                    await self._compute.kv_bank("compact", max_pages=self._kv_bank_max_pages)
            if self._kv_bank_path:
                Path(self._kv_bank_path).parent.mkdir(parents=True, exist_ok=True)
                await self._compute.kv_bank("save", path=self._kv_bank_path)
        except (ComputeError, OSError):
            pass

    def _get_muse_kv_fork_judge_ids(self) -> tuple[list[int], list[int], list[int]]:
        cached = getattr(self, "_kv_fork_judge_cache", None)
        if cached is not None:
            return cached
        prompt_text = (
            "<|eot|><|start|>user<|message|>"
            "Does the final solution above have any bug, missing edge case, wrong logic, or incomplete code? "
            "Answer strictly Yes or No."
            "<|eot|><|start|>assistant to=user<|message|>"
        )
        prompt_ids = self._encode_muse_query(prompt_text)
        yes_ids: list[int] = []
        no_ids: list[int] = []
        for s in ("Yes", " Yes", "yes", " yes"):
            ids = self._encode_muse_query(s)
            if len(ids) == 1 and ids[0] not in yes_ids:
                yes_ids.append(ids[0])
        for s in ("No", " No", "no", " no"):
            ids = self._encode_muse_query(s)
            if len(ids) == 1 and ids[0] not in no_ids:
                no_ids.append(ids[0])
        self._kv_fork_judge_cache = (prompt_ids, yes_ids, no_ids)
        return self._kv_fork_judge_cache

    def _should_use_muse_kv_fork(
        self,
        request: ChatRequest,
        prepared: PreparedChat,
        kv_captured: bool,
        kv_mounted: bool,
    ) -> bool:
        if not getattr(self, "_kv_fork_enabled", False):
            return False
        if not hasattr(self._compute, "kv_fork_generate"):
            return False
        if not prepared.enable_thinking or kv_captured or kv_mounted:
            return False
        if (prepared.mm_payload_path or prepared.grammar is not None
                or request.tool_choice in ("required", "named")
                or request.stop
                or request.ignore_eos or request.presence_penalty != 0.0
                or request.min_p != 0.0):
            return False
        if request.post_thinking is not None:
            pt = request.post_thinking
            if (pt.top_p != request.top_p or pt.top_k != request.top_k
                    or pt.min_p != request.min_p
                    or pt.presence_penalty != request.presence_penalty):
                return False
        fork_step = int(getattr(self, "_kv_fork_step", 2400))
        avail = self._max_seq_len - len(prepared.prompt_ids) - 64
        effective_max_new = min(int(prepared.max_new_tokens), avail)
        if effective_max_new < fork_step + 512:
            return False
        return True

    def _build_muse_kv_fork_payload(self, request: ChatRequest, prepared: PreparedChat) -> dict[str, Any]:
        judge_prompt_ids, judge_yes_ids, judge_no_ids = self._get_muse_kv_fork_judge_ids()
        fork_step = int(getattr(self, "_kv_fork_step", 2400))
        seed = (int(request.seed) if request.seed is not None else new_random_seed()) & 0xFFFFFFFFFFFFFFFF
        post_thinking_temp = (
            float(request.post_thinking.temperature)
            if request.post_thinking is not None
            else -1.0
        )
        avail = max(1, self._max_seq_len - len(prepared.prompt_ids) - 64)
        max_new = min(int(prepared.max_new_tokens), avail)
        payload: dict[str, Any] = {
            "input_ids": list(prepared.prompt_ids),
            "max_new_tokens": max_new,
            "max_branches": 2,
            "asymmetric_crystal": True,
            "use_dflash2": True,
            "crystal_fork_step": fork_step,
            "crystal_keep_ratio": 0.10,
            "crystal_w_keep": 192,
            "crystal_w_obs": 64,
            "crystal_mass_bias_scale": 1.0,
            "stop_answer_reserve": 1024,
            "temperature": float(request.temperature),
            "top_p": float(request.top_p),
            "top_k": int(request.top_k),
            "post_thinking_temperature": post_thinking_temp,
            "crystal_same_seed": False,
            "seed": seed,
            "repeat_ngram": 32,
            "repeat_hits": 64,
            "repeat_max_unique_4gram_ratio": 0.40,
        }
        if judge_prompt_ids and judge_yes_ids and judge_no_ids:
            payload["judge_prompt_ids"] = judge_prompt_ids
            payload["judge_yes_ids"] = judge_yes_ids
            payload["judge_no_ids"] = judge_no_ids
        return payload

    @staticmethod
    def _extract_kv_fork_winner(event: dict) -> tuple[list[int], str]:
        branches = event.get("branches") or []
        if not branches:
            return [], "length"
        winner_idx = int(event.get("winner_index", 0))
        if winner_idx < 0 or winner_idx >= len(branches):
            winner_idx = 0
        winner = branches[winner_idx]
        gen_ids = [int(x) for x in winner.get("generated_ids", [])]
        raw_finish = str(winner.get("finish_reason", "length"))
        finish = "stop" if raw_finish == "stop" else "length"
        return gen_ids, finish

    async def _try_muse_kv_fork(self, request: ChatRequest, prepared: PreparedChat) -> Optional[dict]:
        payload = self._build_muse_kv_fork_payload(request, prepared)
        try:
            event = await self._compute.kv_fork_generate(payload)
        except ComputeInvalidArgument as exc:
            raise OpenAIProtocolError(str(exc), param=None) from exc
        except ComputeUnavailableError as exc:
            raise ChatServiceError(str(exc), code="service_unavailable", status=503) from exc
        except ComputeCancelled as exc:
            raise ChatServiceError(str(exc), code="cancelled") from exc
        except ComputeError as exc:
            raise ChatServiceError(str(exc), code="compute_error") from exc
        if event is None:
            return None
        gen_ids, finish = self._extract_kv_fork_winner(event)
        cached_toks = int(event.get("cached_tokens", event.get("restored_tokens", 0)) or 0)
        pf_rounds = int(event.get("post_fork_dflash_rounds", 0) or 0)
        pf_acc = int(event.get("post_fork_dflash_accepted", 0) or 0)
        pf_drf = int(event.get("post_fork_dflash_drafted", 0) or 0)
        pf_toks = int(event.get("post_fork_dflash_tokens", 0) or 0)
        sys.stderr.write(
            f"MUSE_KV_FORK_EVENT prompt={len(prepared.prompt_ids)} cached={cached_toks} gen={len(gen_ids)} "
            f"forked={int(bool(event.get('forked', False)))} "
            f"gear_shifted={int(bool(event.get('dflash_gear_shifted', False)))} "
            f"pf_df={pf_rounds}({pf_acc}/{pf_drf},{pf_toks}t) "
            f"winner={int(event.get('winner_index', 0))} "
            f"reason={event.get('selection_reason', '')} "
            f"tools={int(bool(prepared.tools or request.tools))} "
            f"finish={finish} total_ms={float(event.get('total_ms', 0.0)):.1f}\n"
        )
        sys.stderr.flush()
        return {"generated_ids": gen_ids, "finish_reason": finish, "cached_tokens": cached_toks}

    async def _complete_muse_glimmer(self, request: ChatRequest) -> AssistantResult:
        prepared = await self.prepare_async(request)
        try:
            if getattr(self, "_sidecar_v7_enabled", False) and hasattr(self._compute, "sidecar_v6"):
                try:
                    await self._compute.sidecar_v6("reset_episode", keep_inertia=True)
                except ComputeError:
                    pass
            if request.stop:
                content = []
                reasoning = []
                calls = []
                done = None
                async for event in self.stream(request, prepared):
                    if isinstance(event, ContentDelta):
                        content.append(event.text)
                    elif isinstance(event, ReasoningDelta):
                        reasoning.append(event.text)
                    elif isinstance(event, ToolCallDelta):
                        calls.append({"type": "function", "function": {"name": event.name, "arguments": event.arguments}})
                    elif isinstance(event, StreamDone):
                        done = event
                if done is None:
                    raise ChatServiceError("compute ended without a done event", code="compute_error")
                self._validate_forced_calls(request, calls, done.finish_reason)
                return AssistantResult(
                    content="".join(content), tool_calls=calls, finish_reason=done.finish_reason,
                    prompt_tokens=done.prompt_tokens or len(prepared.prompt_ids),
                    completion_tokens=done.completion_tokens or 0, cached_tokens=done.cached_tokens,
                    reasoning_content="".join(reasoning), reasoning_tokens=done.reasoning_tokens,
                    stop_sequence=done.stop_sequence)
            kv_captured, kv_mounted = await self._prepare_muse_kv_bank(request, prepared)
            done = None
            if self._should_use_muse_kv_fork(request, prepared, kv_captured, kv_mounted):
                done = await self._try_muse_kv_fork(request, prepared)
            if done is None:
                done = await self._generate(prepared, request)
            await self._finalize_muse_kv_bank(kv_captured)
            generated_ids = [int(value) for value in done.get("generated_ids", [])]
            log_tokens(generated_ids)
            parser = self._new_muse_parser(prepared, request)
            try:
                parser.feed_ids(generated_ids)
                message, _ = parser.finalize(finish_reason=str(done.get("finish_reason", "")))
            except muse_codec.ToolParseError as exc:
                raise ChatServiceError(f"tool call parse failure: {exc}", code="tool_parse_failure") from exc
            calls = message["tool_calls"]
            self._validate_forced_calls(request, calls, str(done.get("finish_reason", "")))
            result = AssistantResult(
                content=message["content"], tool_calls=calls,
                finish_reason=map_finish_reason(str(done.get("finish_reason", "")), has_tool_calls=bool(calls)),
                prompt_tokens=len(prepared.prompt_ids), completion_tokens=len(generated_ids),
                cached_tokens=_cached_tokens(done), reasoning_content=message["reasoning_content"],
                reasoning_tokens=parser.reasoning_tokens)
            await self._emit_sidecar_v7_telemetry(request, result)
            return result
        finally:
            cleanup_mm_payload(prepared.mm_payload_path)

    async def _emit_sidecar_v7_telemetry(self, request: ChatRequest, result: AssistantResult) -> None:
        tdir = getattr(self, "_sidecar_v7_telemetry_dir", None)
        if not tdir:
            return
        try:
            qsa_stats = None
            if hasattr(self._compute, "sidecar_v7"):
                try:
                    qsa_stats = (await self._compute.sidecar_v7("qsa_stats")).get("qsa")
                except Exception:
                    qsa_stats = None
            msgs = []
            for m in getattr(request, "messages", []) or []:
                if isinstance(m, dict):
                    role = str(m.get("role", ""))
                    content = m.get("content", "")
                    if isinstance(content, str):
                        msgs.append({"role": role, "content": content})
            rec = {
                "ts": time.time(),
                "messages": msgs,
                "assistant": result.content,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "qsa_stats": qsa_stats,
            }
            p = Path(tdir)
            p.mkdir(parents=True, exist_ok=True)
            with (p / "dialog_events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    async def _generate(self, prepared: PreparedChat, request: ChatRequest) -> dict:
        extra: dict[str, Any] = {}
        if request.presence_penalty != 0.0:
            extra["presence_penalty"] = request.presence_penalty
        if prepared.post_thinking is not None:
            extra["post_thinking"] = prepared.post_thinking.to_wire()
            extra["reasoning_open_token"] = prepared.reasoning_open_token
        if prepared.reasoning_soft_close_tokens:
            extra["reasoning_soft_close_tokens"] = prepared.reasoning_soft_close_tokens
        if prepared.prefix_cache_save_hint > 0:
            extra["prefix_cache_save_hint"] = prepared.prefix_cache_save_hint
        if prepared.mm_payload_path:
            extra["mm_payload_path"] = prepared.mm_payload_path
            extra["mrope_delta"] = prepared.mrope_delta
        try:
            return await self._compute.generate(
                prepared.prompt_ids,
                prepared.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                min_p=request.min_p,
                top_k=request.top_k,
                seed=request.seed,
                prefix_cache_checkpoint_position=0,
                reasoning_budget_tokens=prepared.reasoning_budget_tokens,
                reasoning_close_token=prepared.reasoning_close_token,
                ignore_eos=request.ignore_eos,
                **extra,
            )
        except ComputeInvalidArgument as exc:
            raise OpenAIProtocolError(str(exc), param=None) from exc
        except ComputeUnavailableError as exc:
            raise ChatServiceError(str(exc), code="service_unavailable", status=503) from exc
        except ComputeCancelled as exc:
            raise ChatServiceError(str(exc), code="cancelled") from exc
        except ComputeError as exc:
            raise ChatServiceError(str(exc), code="compute_error") from exc

    # ------------------------------------------------------------------- streaming

    async def stream(self, request: ChatRequest,
                     prepared: Optional[PreparedChat] = None) -> AsyncIterator[Any]:
        if prepared is None:
            prepared = await self.prepare_async(request)
        inner = self._stream_impl(prepared, request)
        try:
            async for event in inner:
                yield event
        finally:
            try:
                await inner.aclose()
            finally:
                cleanup_mm_payload(prepared.mm_payload_path)

    async def _stream_impl(self, prepared: PreparedChat,
                           request: ChatRequest) -> AsyncIterator[Any]:
        tracker = {"tokens": 0, "reasoning_tokens": 0}
        strict = bool(prepared.tools and any(
            function.get("strict") for _, function in muse_codec.iter_function_tools(prepared.tools)
        )) if getattr(self, "_muse_glimmer", False) else bool(prepared.tools and any(t["function"].get("strict") for t in prepared.tools))
        inner = (self._stream_muse_glimmer(prepared, request, tracker) if getattr(self, "_muse_glimmer", False)
                 else self._stream_tools(prepared, request, tracker) if self._tekken is not None
                 else self._stream_strict_tools(prepared, request, tracker) if strict
                 else self._stream_forced_tools(prepared, request, tracker) if prepared.tool_prefix
                 else self._stream_tools(prepared, request, tracker) if prepared.tools
                 else self._stream_text(prepared, request, tracker))
        pending = ""
        try:
            async for event in inner:
                if isinstance(event, ContentDelta) and request.stop:
                    pending += event.text
                    found = [
                        (pos, idx, stop)
                        for idx, stop in enumerate(request.stop)
                        if (pos := pending.find(stop)) >= 0
                    ]
                    if found:
                        best_pos, _, matched_stop = min(found, key=lambda item: (item[0], item[1]))
                        prefix = pending[:best_pos]
                        await inner.aclose()
                        if prefix:
                            yield ContentDelta(prefix)
                        yield StreamDone("stop", prompt_tokens=len(prepared.prompt_ids),
                                         completion_tokens=tracker["tokens"],
                                         reasoning_tokens=tracker["reasoning_tokens"],
                                         stop_sequence=matched_stop)
                        return
                    hold = max((size for stop in request.stop
                                for size in range(1, min(len(stop) - 1, len(pending)) + 1)
                                if pending.endswith(stop[:size])), default=0)
                    ready = pending[:-hold] if hold else pending
                    pending = pending[-hold:] if hold else ""
                    if ready:
                        yield ContentDelta(ready)
                else:
                    if pending and isinstance(event, (ToolCallDelta, StreamDone)):
                        yield ContentDelta(pending)
                        pending = ""
                    yield event
        finally:
            await inner.aclose()

    def _stream_open(self, prepared: PreparedChat, request: ChatRequest):
        kwargs: dict[str, Any] = {"grammar": prepared.grammar} if prepared.grammar is not None else {}
        if request.presence_penalty != 0.0:
            kwargs["presence_penalty"] = request.presence_penalty
        if prepared.post_thinking is not None:
            kwargs["post_thinking"] = prepared.post_thinking.to_wire()
            kwargs["reasoning_open_token"] = prepared.reasoning_open_token
        if prepared.reasoning_soft_close_tokens:
            kwargs["reasoning_soft_close_tokens"] = prepared.reasoning_soft_close_tokens
        if prepared.prefix_cache_save_hint > 0:
            kwargs["prefix_cache_save_hint"] = prepared.prefix_cache_save_hint
        if prepared.mm_payload_path:
            kwargs["mm_payload_path"] = prepared.mm_payload_path
            kwargs["mrope_delta"] = prepared.mrope_delta
        opener = (
            self._compute.generate_stream_batched
            if not request.stop and prepared.grammar is None
            and hasattr(self._compute, "generate_stream_batched")
            else self._compute.generate_stream
        )
        return opener(
            prepared.prompt_ids,
            prepared.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            min_p=request.min_p,
            top_k=request.top_k,
            seed=request.seed,
            prefix_cache_checkpoint_position=0,
            reasoning_budget_tokens=prepared.reasoning_budget_tokens,
            reasoning_close_token=prepared.reasoning_close_token,
            ignore_eos=request.ignore_eos,
            **kwargs,
        )

    def _muse_feed_events(self, events, state: dict):
        for event in events:
            kind = event.get("type")
            if kind == "region_chunk" and event.get("field") in ("content", "reasoning_content"):
                text = event.get("text", "")
                if not text:
                    continue
                if event["field"] == "content":
                    state["content_parts"].append(text)
                    yield ContentDelta(text)
                else:
                    state["reasoning_parts"].append(text)
                    yield ReasoningDelta(text)
            elif kind == "region_close" and event.get("field") == "tool_calls":
                delta = _tool_call_delta(event.get("value"), state["calls"])
                if delta is not None:
                    state["calls"] += 1
                    yield delta

    def _finalize_muse_message(self, message: dict, state: dict):
        for field, key, delta_type in (
                ("content", "content_parts", ContentDelta),
                ("reasoning_content", "reasoning_parts", ReasoningDelta)):
            expected = message.get(field) or ""
            emitted = "".join(state[key])
            if not expected.startswith(emitted):
                raise ChatServiceError("compute token stream diverged from parsed MuseGlimmer content",
                                       code="compute_error")
            tail = expected[len(emitted):]
            if tail:
                state[key].append(tail)
                yield delta_type(tail)
        for call in (message.get("tool_calls") or [])[state["calls"]:]:
            delta = _tool_call_delta(call, state["calls"])
            if delta is not None:
                state["calls"] += 1
                yield delta

    async def _stream_muse_glimmer(self, prepared: PreparedChat,
                                   request: ChatRequest, tracker: dict) -> AsyncIterator[Any]:
        parser = self._new_muse_parser(prepared, request)
        state = {"content_parts": [], "reasoning_parts": [], "calls": 0}
        forced = request.tool_choice in ("required", "named")
        pending = []

        def collect(events):
            items = list(self._muse_feed_events(events, state))
            if forced:
                pending.extend(items)
            return items

        generated = []
        kv_captured, kv_mounted = await self._prepare_muse_kv_bank(request, prepared)
        if self._should_use_muse_kv_fork(request, prepared, kv_captured, kv_mounted):
            fk_done = await self._try_muse_kv_fork(request, prepared)
            if fk_done is not None:
                final_ids = [int(value) for value in fk_done.get("generated_ids", [])]
                log_tokens(final_ids)
                tracker["tokens"] = len(final_ids)
                try:
                    events = parser.feed_ids(final_ids)
                    for item in collect(events):
                        if not forced:
                            yield item
                    message, final_events = parser.finalize(finish_reason=str(fk_done.get("finish_reason", "")))
                    for item in collect(final_events):
                        if not forced:
                            yield item
                    for item in self._finalize_muse_message(message, state):
                        if forced:
                            pending.extend([item])
                        else:
                            yield item
                except muse_codec.ToolParseError as exc:
                    raise ChatServiceError(f"tool call parse failure: {exc}", code="tool_parse_failure") from exc
                calls = message["tool_calls"]
                self._validate_forced_calls(request, calls, str(fk_done.get("finish_reason", "")))
                if not forced or calls:
                    for item in pending:
                        yield item
                tracker["reasoning_tokens"] = parser.reasoning_tokens
                stream_result = AssistantResult(
                    content=message["content"], tool_calls=calls,
                    finish_reason=map_finish_reason(str(fk_done.get("finish_reason", "")), has_tool_calls=bool(calls)),
                    prompt_tokens=len(prepared.prompt_ids), completion_tokens=len(final_ids),
                    cached_tokens=None, reasoning_content=message["reasoning_content"],
                    reasoning_tokens=parser.reasoning_tokens)
                await self._emit_sidecar_v7_telemetry(request, stream_result)
                yield StreamDone(
                    stream_result.finish_reason,
                    prompt_tokens=len(prepared.prompt_ids), completion_tokens=len(final_ids),
                    cached_tokens=None, speculative_stats=None,
                    reasoning_tokens=parser.reasoning_tokens)
                return
        stream = self._stream_open(prepared, request)
        try:
            async for event in stream:
                if "token_ids" in event or "token_id" in event:
                    batch = event["token_ids"] if "token_ids" in event else (int(event["token_id"]),)
                    generated.extend(int(token) for token in batch)
                    tracker["tokens"] = len(generated)
                    events = parser.feed_ids(batch)
                    tracker["reasoning_tokens"] = parser.reasoning_tokens
                    items = collect(events)
                    if not forced:
                        for item in items:
                            yield item
                elif "done" in event:
                    await self._finalize_muse_kv_bank(kv_captured)
                    kv_captured = False
                    done = event["done"]
                    final_ids = [int(value) for value in done.get("generated_ids", generated)]
                    if final_ids[:len(generated)] != generated:
                        raise ChatServiceError("compute token stream diverged from done.generated_ids",
                                               code="compute_error")
                    log_tokens(final_ids)
                    tracker["tokens"] = len(final_ids)
                    try:
                        events = parser.feed_ids(final_ids[len(generated):])
                        items = collect(events)
                        if not forced:
                            for item in items:
                                yield item
                        message, final_events = parser.finalize(finish_reason=str(done.get("finish_reason", "")))
                        items = collect(final_events)
                        if not forced:
                            for item in items:
                                yield item
                        items = list(self._finalize_muse_message(message, state))
                        if forced:
                            pending.extend(items)
                        else:
                            for item in items:
                                yield item
                    except muse_codec.ToolParseError as exc:
                        raise ChatServiceError(f"tool call parse failure: {exc}", code="tool_parse_failure") from exc
                    calls = message["tool_calls"]
                    self._validate_forced_calls(request, calls, str(done.get("finish_reason", "")))
                    if not forced or calls:
                        for item in pending:
                            yield item
                    tracker["reasoning_tokens"] = parser.reasoning_tokens
                    stream_result = AssistantResult(
                        content=message["content"], tool_calls=calls,
                        finish_reason=map_finish_reason(str(done.get("finish_reason", "")), has_tool_calls=bool(calls)),
                        prompt_tokens=len(prepared.prompt_ids), completion_tokens=len(final_ids),
                        cached_tokens=_cached_tokens(done), reasoning_content=message["reasoning_content"],
                        reasoning_tokens=parser.reasoning_tokens)
                    await self._emit_sidecar_v7_telemetry(request, stream_result)
                    yield StreamDone(
                        stream_result.finish_reason,
                        prompt_tokens=len(prepared.prompt_ids), completion_tokens=len(final_ids),
                        cached_tokens=_cached_tokens(done), speculative_stats=done.get("speculative_stats"),
                        reasoning_tokens=parser.reasoning_tokens)
                    return
        except muse_codec.ToolParseError as exc:
            raise ChatServiceError(f"tool call parse failure: {exc}", code="tool_parse_failure") from exc
        except ComputeInvalidArgument as exc:
            raise OpenAIProtocolError(str(exc)) from exc
        except ComputeUnavailableError as exc:
            raise ChatServiceError(str(exc), code="service_unavailable", status=503) from exc
        except ComputeError as exc:
            raise ChatServiceError(str(exc), code="compute_error") from exc
        finally:
            await stream.aclose()
        raise ChatServiceError("compute ended without a done event", code="compute_error")

    async def _stream_text(self, prepared: PreparedChat,
                           request: ChatRequest, tracker: dict) -> AsyncIterator[Any]:
        regions = codec.new_region_parser(
            self._processor, thinking=prepared.enable_thinking)
        generated: list[int] = []

        stream = self._stream_open(prepared, request)
        try:
            async for event in stream:
                if "token_ids" in event or "token_id" in event:
                    batch = event["token_ids"] if "token_ids" in event else (int(event["token_id"]),)
                    generated.extend(batch)
                    tracker["tokens"] = len(generated)
                    for delta in regions.feed(batch):
                        tracker["reasoning_tokens"] = regions.reasoning_tokens
                        yield _region_event(delta)
                elif "done" in event:
                    done = event["done"]
                    final_ids = [int(x) for x in done.get("generated_ids", generated)]
                    log_tokens(final_ids)
                    tracker["tokens"] = len(final_ids)
                    reasoning_tokens, tail = self._region_tail(regions, generated, final_ids)
                    tracker["reasoning_tokens"] = reasoning_tokens
                    for delta in tail:
                        yield _region_event(delta)
                    yield StreamDone(map_finish_reason(
                        str(done.get("finish_reason", "")), has_tool_calls=False),
                        prompt_tokens=len(prepared.prompt_ids),
                        completion_tokens=len(final_ids),
                        cached_tokens=_cached_tokens(done), speculative_stats=done.get("speculative_stats"),
                        reasoning_tokens=reasoning_tokens)
                    return
        except ComputeInvalidArgument as exc:
            raise OpenAIProtocolError(str(exc)) from exc
        except ComputeUnavailableError as exc:
            raise ChatServiceError(str(exc), code="service_unavailable", status=503) from exc
        except ComputeError as exc:
            raise ChatServiceError(str(exc), code="compute_error") from exc
        finally:
            await stream.aclose()

    async def _stream_strict_tools(self, prepared: PreparedChat,
                                   request: ChatRequest, tracker: dict) -> AsyncIterator[Any]:
        # Buffer until a complete call is available: the generic incremental
        # parser strips parameter whitespace and emits untyped values.
        from .structured_output import parse_qwen_strict_arguments
        generated, done = [], None
        stream = self._stream_open(prepared, request)
        try:
            async for event in stream:
                if "token_ids" in event:
                    generated.extend(int(t) for t in event["token_ids"])
                    tracker["tokens"] = len(generated)
                elif "token_id" in event:
                    generated.append(int(event["token_id"]))
                    tracker["tokens"] = len(generated)
                elif "done" in event:
                    done = event["done"]
                    break
        except ComputeInvalidArgument as exc:
            raise OpenAIProtocolError(str(exc)) from exc
        except ComputeUnavailableError as exc:
            raise ChatServiceError(str(exc), code="service_unavailable", status=503) from exc
        except ComputeError as exc:
            raise ChatServiceError(str(exc), code="compute_error") from exc
        finally:
            await stream.aclose()
        if done is None:
            raise ChatServiceError("compute ended without a done event", code="compute_error")
        final_ids = [int(x) for x in done.get("generated_ids", generated)]
        tracker["tokens"] = len(final_ids)
        log_tokens(final_ids)
        split = codec.split_generation(self._processor, final_ids, thinking=prepared.enable_thinking)
        tracker["reasoning_tokens"] = split.reasoning_tokens
        if split.reasoning:
            yield ReasoningDelta(split.reasoning)
        answer, complete = _complete_tool_text(split.answer)
        finish = str(done.get("finish_reason", ""))
        if not complete and finish != "length":
            raise ChatServiceError("incomplete tool call", code="tool_parse_failure")
        functions = {t["function"]["name"]: t["function"] for t in prepared.tools}
        calls, position = [], 0
        pattern = r"<tool_call>\n<function=([^>]+)>\n(.*?)\n</function>\n</tool_call>"
        for match in re.finditer(pattern, answer, re.DOTALL):
            if match.start() > position:
                yield ContentDelta(answer[position:match.start()])
            name, body = match.groups()
            function = functions.get(name)
            try:
                if function and function.get("strict"):
                    arguments = parse_qwen_strict_arguments(body, function["parameters"])
                    call = {"function": {"name": name, "arguments": arguments}}
                else:
                    parsed = codec.parse_answer(self._processor, match.group(), tools=prepared.tools)
                    call = parsed["tool_calls"][0]
            except (ValueError, IndexError, codec.ToolParseError) as exc:
                raise ChatServiceError(f"tool call parse failure: {exc}", code="tool_parse_failure") from exc
            calls.append(call)
            delta = _tool_call_delta(call, len(calls) - 1)
            if delta is not None:
                yield delta
            position = match.end()
        if answer[position:]:
            yield ContentDelta(answer[position:])
        self._validate_forced_calls(request, calls, finish)
        yield StreamDone(map_finish_reason(finish, has_tool_calls=bool(calls)),
                         prompt_tokens=len(prepared.prompt_ids), completion_tokens=len(final_ids),
                         cached_tokens=_cached_tokens(done), speculative_stats=done.get("speculative_stats"),
                         reasoning_tokens=split.reasoning_tokens)

    async def _stream_forced_tools(self, prepared: PreparedChat,
                                   request: ChatRequest, tracker: dict) -> AsyncIterator[Any]:
        generated = []
        done = None
        stream = self._stream_open(prepared, request)
        try:
            async for event in stream:
                if "token_ids" in event:
                    generated.extend(int(t) for t in event["token_ids"])
                    tracker["tokens"] = len(generated)
                elif "token_id" in event:
                    generated.append(int(event["token_id"]))
                    tracker["tokens"] = len(generated)
                elif "done" in event:
                    done = event["done"]
                    break
        except ComputeInvalidArgument as exc:
            raise OpenAIProtocolError(str(exc)) from exc
        except ComputeUnavailableError as exc:
            raise ChatServiceError(str(exc), code="service_unavailable", status=503) from exc
        except ComputeError as exc:
            raise ChatServiceError(str(exc), code="compute_error") from exc
        finally:
            await stream.aclose()
        if done is None:
            raise ChatServiceError("compute ended without a done event", code="compute_error")
        final_ids = [int(x) for x in done.get("generated_ids", generated)]
        tracker["tokens"] = len(final_ids)
        log_tokens(final_ids)
        split = codec.split_generation(
            self._processor, final_ids, thinking=False)
        tracker["reasoning_tokens"] = split.reasoning_tokens
        answer = prepared.tool_prefix + split.answer
        calls = []
        if getattr(getattr(self._processor, "tokenizer", self._processor), "_shelf_inkling2", False):
            close = answer.rfind("<|end_message|>")
            complete = answer[:close + len("<|end_message|>")] if close >= 0 else answer
            try:
                calls = codec.parse_answer(self._processor, complete, tools=prepared.tools)["tool_calls"]
            except codec.ToolParseError as exc:
                raise ChatServiceError(f"tool call parse failure: {exc}", code="tool_parse_failure") from exc
        else:
            close = answer.rfind("</tool_call>")
            if close >= 0:
                complete = answer[:close + len("</tool_call>")]
                if "</function>" not in complete:
                    raise ChatServiceError("incomplete tool call", code="tool_parse_failure")
                try:
                    calls = codec.parse_answer(self._processor, complete, tools=prepared.tools)["tool_calls"]
                except codec.ToolParseError as exc:
                    raise ChatServiceError(f"tool call parse failure: {exc}", code="tool_parse_failure") from exc
        finish = str(done.get("finish_reason", ""))
        self._validate_forced_calls(request, calls, finish)
        for index, call in enumerate(calls):
            delta = _tool_call_delta(call, index)
            if delta is not None:
                yield delta
        yield StreamDone(map_finish_reason(finish, has_tool_calls=bool(calls)),
            prompt_tokens=len(prepared.prompt_ids), completion_tokens=len(final_ids),
            cached_tokens=_cached_tokens(done), speculative_stats=done.get("speculative_stats"),
            reasoning_tokens=split.reasoning_tokens)

    def _tekken_parser(self, prepared: PreparedChat, request: ChatRequest):
        return self._tekken.get_response_parser(
            prefix=prepared.tool_prefix,
            thinking=prepared.enable_thinking and not prepared.tool_prefix,
            parse_tools=bool(prepared.tools or prepared.tool_prefix),
            ignore_eos=request.ignore_eos)

    def _finalize_tekken(self, parser, request: ChatRequest, done: dict, events=()):
        message, final_events = parser.finalize()
        self._validate_forced_calls(request, message["tool_calls"], done.get("finish_reason"))
        all_events = list(events) + final_events
        if request.tool_choice in ("required", "named") and not message["tool_calls"]:
            message["content"] = ""
            all_events = [event for event in all_events if event.get("field") != "content"]
        return message, all_events

    async def _stream_tools(self, prepared: PreparedChat,
                            request: ChatRequest, tracker: dict) -> AsyncIterator[Any]:
        if self._tekken is not None:
            parser = self._tekken_parser(prepared, request)
        else:
            regions = codec.new_region_parser(self._processor, thinking=prepared.enable_thinking)
            parser = codec.new_response_parser(self._processor)
        state: dict[str, Any] = {"content_parts": [], "calls": 0, "answer_parts": []}
        generated: list[int] = []
        done: dict | None = None

        stream = self._stream_open(prepared, request)
        try:
            async for event in stream:
                if "token_ids" in event or "token_id" in event:
                    batch = event["token_ids"] if "token_ids" in event else (int(event["token_id"]),)
                    generated.extend(batch)
                    tracker["tokens"] = len(generated)
                    if self._tekken is not None:
                        events = parser.feed_ids(batch)
                        tracker["reasoning_tokens"] = parser.reasoning_tokens
                        if not prepared.tool_prefix:
                            for item in self._feed_parser(parser, "", state, events):
                                yield item
                        continue
                    for delta in regions.feed(batch):
                        tracker["reasoning_tokens"] = regions.reasoning_tokens
                        for item in self._consume_region(delta, parser, state):
                            yield item
                elif "done" in event:
                    done = event["done"]
                    final_ids = [int(x) for x in done.get("generated_ids", generated)]
                    log_tokens(final_ids)
                    tracker["tokens"] = len(final_ids)
                    if self._tekken is not None:
                        if final_ids[:len(generated)] != generated:
                            raise ChatServiceError("compute token stream diverged from done.generated_ids",
                                                   code="compute_error")
                        events = parser.feed_ids(final_ids[len(generated):])
                        message, final_events = self._finalize_tekken(parser, request, done, events)
                        reasoning_tokens = tracker["reasoning_tokens"] = parser.reasoning_tokens
                        for item in self._feed_parser(parser, "", state, final_events):
                            yield item
                        for item in self._finalize_tool_calls(message, state):
                            yield item
                        break
                    reasoning_tokens, tail = self._region_tail(regions, generated, final_ids)
                    tracker["reasoning_tokens"] = reasoning_tokens
                    for delta in tail:
                        for item in self._consume_region(delta, parser, state):
                            yield item

                    try:
                        message, final_events = parser.finalize()
                    except Exception as exc:
                        raise ChatServiceError(
                            f"streaming tool parse failed: {exc}",
                            code="tool_parse_failure",
                        ) from exc

                    _, complete = _complete_tool_text("".join(state["answer_parts"]))
                    if not complete:
                        if done.get("finish_reason") != "length":
                            raise ChatServiceError("incomplete tool call", code="tool_parse_failure")
                        final_events = []
                        message = {"content": "".join(state["content_parts"]), "tool_calls": []}
                    if final_events:
                        for item in self._feed_parser(parser, "", state,
                                                      events=final_events):
                            yield item
                    for item in self._finalize_tool_calls(message, state):
                        yield item
                    break
        except ComputeInvalidArgument as exc:
            raise OpenAIProtocolError(str(exc)) from exc
        except ComputeUnavailableError as exc:
            raise ChatServiceError(str(exc), code="service_unavailable", status=503) from exc
        except ComputeError as exc:
            raise ChatServiceError(str(exc), code="compute_error") from exc
        finally:
            await stream.aclose()

        if done is None:
            raise ChatServiceError("compute ended without a done event",
                                   code="compute_error")
        final_ids = [int(x) for x in done.get("generated_ids", generated)]
        yield StreamDone(map_finish_reason(
            str(done.get("finish_reason", "")), has_tool_calls=state["calls"] > 0),
            prompt_tokens=len(prepared.prompt_ids),
            completion_tokens=len(final_ids),
            cached_tokens=_cached_tokens(done), speculative_stats=done.get("speculative_stats"),
            reasoning_tokens=reasoning_tokens)

    def _region_tail(self, regions, generated: list[int],
                     final_ids: list[int]):
        """Flush the incremental parser against the authoritative done tokens."""
        if final_ids[:len(generated)] == generated:
            deltas = regions.feed(final_ids[len(generated):])
            deltas.extend(regions.finalize())
            return regions.reasoning_tokens, deltas

        split = codec.split_generation(
            self._processor, final_ids, thinking=regions.thinking)
        deltas = []
        for region, text in ((codec.REASONING, split.reasoning),
                             (codec.ANSWER, split.answer)):
            emitted = regions.emitted(region)
            if not text.startswith(emitted):
                raise ChatServiceError(
                    "compute token stream diverged from done.generated_ids",
                    code="compute_error")
            tail = text[len(emitted):]
            if tail:
                deltas.append(reasoning.RegionDelta(region, tail))
        return split.reasoning_tokens, deltas

    def _consume_region(self, delta, parser, state: dict):
        if delta.region == codec.REASONING:
            yield ReasoningDelta(delta.text)
            return
        state["answer_parts"].append(delta.text)
        for item in self._feed_parser(parser, delta.text, state):
            yield item

    def _feed_parser(self, parser, text: str, state: dict, events=None):
        if events is None:
            events = parser.feed(text) if text else []
        for event in events:
            kind = event.get("type")
            if kind == "region_chunk" and event.get("field") == "reasoning_content":
                yield ReasoningDelta(event["text"])
            elif kind == "region_chunk" and event.get("field") == "content" \
                    and not event.get("dirty"):
                chunk = event.get("text", "")
                if not chunk:
                    continue
                delta = self._content_delta(state, chunk)
                if delta:
                    yield ContentDelta(delta)
            elif kind == "region_close" and event.get("field") == "tool_calls":
                call = _tool_call_delta(event.get("value"), state["calls"])
                if call is not None:
                    state["calls"] += 1
                    yield call

    def _validate_forced_name(self, request, name):
        if request is not None and request.tool_choice in ("required", "named"):
            allowed = ({tool_name for tool_name, _ in muse_codec.iter_function_tools(request.tools)}
                       if getattr(self, "_muse_glimmer", False) else {tool["function"]["name"] for tool in request.tools})
            if name not in allowed or (request.forced_tool_name is not None and name != request.forced_tool_name):
                raise ChatServiceError(f"unknown function in required tool call: {name}", code="tool_parse_failure")

    def _validate_forced_calls(self, request, calls, finish):
        if request.tool_choice in ("required", "named"):
            if not calls and finish != "length":
                raise ChatServiceError("required tool call was not generated", code="tool_parse_failure")
            for call in calls:
                self._validate_forced_name(request, call["function"]["name"])

    def _content_delta(self, state: dict, chunk: str) -> str:
        state["content_parts"].append(chunk)
        return chunk

    def _finalize_tool_calls(self, message, state: dict):
        tool_calls = message.get("tool_calls") or []
        for call in tool_calls[state["calls"]:]:
            delta = _tool_call_delta(call, state["calls"])
            if delta is not None:
                state["calls"] += 1
                yield delta
        content = message.get("content") or ""
        emitted = "".join(state["content_parts"])
        if content.startswith(emitted):
            tail = content[len(emitted):]
            if tail:
                state["content_parts"].append(tail)
                yield ContentDelta(tail)


def _region_event(delta) -> Any:
    if delta.region == codec.REASONING:
        return ReasoningDelta(delta.text)
    return ContentDelta(delta.text)


def _tool_call_delta(value, index: int) -> Optional[ToolCallDelta]:
    if not isinstance(value, dict):
        return None
    function = value.get("function")
    if not isinstance(function, dict):
        return None
    name = function.get("name")
    if not name:
        return None
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        payload = arguments
    else:
        payload = json.dumps(
            {} if arguments is None else arguments,
            separators=(",", ":"),
            ensure_ascii=False,
        )
    return ToolCallDelta(
        index=index,
        call_id=f"call_{index}",
        name=str(name),
        arguments=payload,
    )
