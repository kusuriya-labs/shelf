"""Shelf shared chat codec.

Bridges the Hugging Face Qwen processor (tokenizer + chat template) and the
Shelf compute engine's raw token-ID contract.

This module is the single source of truth for:

* processor loading
* chat-template prompt construction (system / user / assistant / tool)
* generation decoding
* tool-call response parsing

It is imported by ``shelf-server`` so that the
token sequence sent to ``shelf-compute`` never diverges between the two
entry points.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional

from . import inkling2
from . import reasoning
from . import tekken

__all__ = [
    "ANSWER",
    "REASONING",
    "REASONING_EFFORTS",
    "DEFAULT_REASONING_EFFORT",
    "DEFAULT_SOFT_CLOSE_PHRASE",
    "ToolParseError",
    "ToolCallingUnavailable",
    "TOOL_RESPONSE_TEMPLATE",
    "load_processor",
    "prompt_ids",
    "prefix_ids",
    "decode_generated",
    "tool_calling_available",
    "streaming_tool_calling_available",
    "probe_tool_calling",
    "probe_reasoning",
    "reasoning_available",
    "reasoning_capability",
    "supported_reasoning_efforts",
    "accepted_reasoning_efforts",
    "resolve_reasoning_effort",
    "reasoning_close_ids",
    "reasoning_soft_close_ids",
    "new_region_parser",
    "split_generation",
    "new_response_parser",
    "parse_answer",
    "strip_tool_markup",
]

ANSWER = reasoning.ANSWER
REASONING = reasoning.REASONING

REASONING_EFFORTS = ("low", "medium", "xhigh")
DEFAULT_REASONING_EFFORT = "xhigh"
_CANDIDATE_REASONING_EFFORTS = ("low", "medium", "high", "xhigh")
DEFAULT_SOFT_CLOSE_PHRASE = (
    "\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
)
MAX_SOFT_CLOSE_TOKENS = 64


class ToolParseError(RuntimeError):
    """Raised when a tool-calling generation cannot be parsed."""


class ToolCallingUnavailable(RuntimeError):
    """Raised when the active Transformers install cannot parse tool calls."""


# Qwen3.5 emits tool calls as::
#
#     <tool_call>
#     <function=NAME>
#     <parameter=KEY>
#     VALUE
#     </parameter>
#     </function>
#     </tool_call>
#
# This declarative response template is consumed by Transformers'
# ``parse_response``. It is intentionally a template (not a hand-written
# regex loop): the parser in transformers.utils.chat_parsing owns the scanning,
# overlap handling, and structured-value coercion.
# The parser is fed the already separated ANSWER region and is created with an
# empty ``prefix``, so the ``start_anchor`` below is not used to truncate a
# Prompt anymore. It is kept because a response template must declare one.
_THINK_CLOSE = "".join(
    chr(code) for code in (0x3C, 0x2F, 0x74, 0x68, 0x69, 0x6E, 0x6B, 0x3E))
_THINK_OPEN = "".join(
    chr(code) for code in (0x3C, 0x74, 0x68, 0x69, 0x6E, 0x6B, 0x3E))

TOOL_RESPONSE_TEMPLATE: dict[str, Any] = {
    "version": 1,
    "start_anchor": _THINK_CLOSE,
    "defaults": {"role": "assistant", "content": ""},
    "fields": {
        "content": {"content": "text"},
        "tool_calls": {
            "open_pattern": r"<tool_call>\s*<function=(?P<name>[^>\s]+)>",
            "close": "</tool_call>",
            "content": "xml-inline",
            "content_args": {
                "tag_pattern": r"<parameter=(?P<key>[^>\s]+)>\s*(?P<value>.*?)\s*</parameter>",
            },
            "repeats": True,
            "transform": {
                "type": "function",
                "function": {"name": "{name}", "arguments": "{content}"},
            },
        },
    },
}

_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"


def load_processor(model_dir: str, trust_remote_code: bool = True,
                   max_seq_len: int = 0):
    """テキスト生成に必要な tokenizer と chat template を読み込む。

    ``max_seq_len`` はサーバが実際に受け付ける context 長である。tokenizer の
    ``model_max_length`` は checkpoint の 262144 のままだと、rope scale で
    524288 まで使う構成でも長い prompt ごとに警告を出すため、実効値へ合わせる。
    """
    if tekken.has_tekken_tokenizer(model_dir) and tekken.is_mistral5_model_dir(model_dir):
        return tekken.TekkenV15Tokenizer.from_dir(model_dir, max_seq_len=max_seq_len)
    if inkling2.is_inkling2_model_dir(model_dir):
        return inkling2.Inkling2Tokenizer.from_dir(model_dir, max_seq_len=max_seq_len)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=trust_remote_code)
    if max_seq_len > 0:
        tokenizer.model_max_length = int(max_seq_len)
    return tokenizer


def _flatten_ids(ids: Any) -> list[int]:
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        return list(ids[0])
    return list(ids)


def prompt_ids(
    processor,
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    enable_thinking: bool = True,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    preserve_thinking: bool = True,
    template_kwargs: Optional[dict[str, Any]] = None,
) -> list[int]:
    """Render ``messages`` through the model chat template and return token IDs.

    ``tools`` is passed through to the chat template unchanged; no Prompt-magic
    or tool-description synthesis is performed here. ``enable_thinking``,
    ``reasoning_effort`` and ``preserve_thinking`` are forwarded to the model's
    own chat template, which is the source of truth for how a thinking level is
    expressed in the Prompt.
    """
    return _render(
        processor, messages, tools, enable_thinking, True,
        reasoning_effort, preserve_thinking, template_kwargs)


def prefix_ids(
    processor,
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    enable_thinking: bool = True,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    preserve_thinking: bool = True,
    template_kwargs: Optional[dict[str, Any]] = None,
) -> list[int]:
    return _render(
        processor, messages, tools, enable_thinking, False,
        reasoning_effort, preserve_thinking, template_kwargs)


def _render(processor, messages, tools, enable_thinking, add_generation_prompt,
            reasoning_effort, preserve_thinking, template_kwargs=None,
            *, map_effort: bool = True):
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
        "enable_thinking": enable_thinking,
        "preserve_thinking": preserve_thinking,
    }
    explicit_effort = bool(template_kwargs and "reasoning_effort" in template_kwargs)
    if not explicit_effort:
        if enable_thinking:
            effective_effort = (
                resolve_reasoning_effort(
                    processor, reasoning_effort, enable_thinking=True)
                if map_effort else reasoning_effort
            )
            if effective_effort is not None:
                kwargs["reasoning_effort"] = effective_effort
        elif reasoning_effort == "off":
            kwargs["reasoning_effort"] = "off"
    if tools is not None:
        kwargs["tools"] = tools
    if template_kwargs:
        kwargs.update(template_kwargs)
    try:
        ids = processor.apply_chat_template(messages, **kwargs)
    except Exception:
        if not enable_thinking and not explicit_effort and "reasoning_effort" not in kwargs:
            kwargs["reasoning_effort"] = "off"
            ids = processor.apply_chat_template(messages, **kwargs)
        else:
            raise
    return _flatten_ids(ids)


def _original_method(obj, name, module, qualname):
    method = getattr(obj, name, None)
    code = getattr(method, "__code__", None)
    return (name not in vars(obj) and getattr(method, "__module__", None) == module
            and getattr(code, "co_qualname", None) == qualname)


def _tokenizer_family(tok):
    cls = type(tok)
    if cls.__module__.startswith("transformers_modules."):
        if cls.__module__.endswith(".tokenization_qwen4") and cls.__name__ == "Qwen4Tokenizer":
            return "qwen4"
        if cls.__module__.endswith(".tokenization_plamo") and cls.__name__ == "Plamo3Tokenizer":
            return "plamo3"
    if (cls.__module__, cls.__name__) in (
        ("transformers.tokenization_utils_tokenizers", "TokenizersBackend"),
        ("transformers.models.qwen2.tokenization_qwen2", "Qwen2Tokenizer"),
    ):
        return "fast"
    return None


def supports_parallel_prepare(tok):
    if getattr(tok, "_shelf_mistral5", False) or getattr(tok, "_shelf_inkling2", False):
        return True
    family = _tokenizer_family(tok)
    if family == "qwen4":
        module = type(tok).__module__
        return all(_original_method(tok, name, module, "Qwen4Tokenizer." + name)
                   for name in ("apply_chat_template", "encode"))
    if family == "fast":
        module = "transformers.tokenization_utils_base"
        backend = tok.backend_tokenizer
        return (backend.truncation is None and backend.padding is None
                and backend.encode_special_tokens == tok.split_special_tokens
                and all(_original_method(tok, name, module, "PreTrainedTokenizerBase." + name)
                        for name in ("apply_chat_template", "encode")))
    return False


def _single_tag_id(tok, tag: str) -> Optional[int]:
    convert = getattr(tok, "convert_tokens_to_ids", None)
    if callable(convert):
        try:
            tid = convert(tag)
            unk = getattr(tok, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                return int(tid)
        except Exception:
            pass
    encode = getattr(tok, "encode", None)
    if callable(encode):
        try:
            ids = _flatten_ids(encode(tag, add_special_tokens=False))
            if len(ids) == 1:
                return int(ids[0])
        except Exception:
            pass
    return None


def _stripped_tool_tag_ids(processor) -> dict[int, str]:
    cached = getattr(processor, "_shelf_stripped_tool_tag_ids", None)
    if cached is not None:
        return cached
    tok = _tokenizer(processor)
    stripped: dict[int, str] = {}
    for tag in (_TOOL_OPEN, _TOOL_CLOSE):
        tid = _single_tag_id(tok, tag)
        if tid is None:
            continue
        try:
            skipped = processor.decode([tid], skip_special_tokens=True)
            raw = _decode_raw(processor, [tid])
        except Exception:
            continue
        if skipped != tag and raw == tag:
            stripped[tid] = tag
    try:
        processor._shelf_stripped_tool_tag_ids = stripped
    except Exception:
        pass
    return stripped


def _stream_token_bytes(tok):
    if getattr(tok, "_shelf_mistral5", False) or getattr(tok, "_shelf_inkling2", False):
        return tok.token_bytes
    family = _tokenizer_family(tok)
    if family is None or tok.clean_up_tokenization_spaces:
        return None
    base = "transformers.tokenization_utils_base"
    module = type(tok).__module__
    if family == "qwen4":
        if not _original_method(tok, "decode", module, "Qwen4Tokenizer.decode"):
            return None
    elif not _original_method(tok, "decode", base, "PreTrainedTokenizerBase.decode"):
        return None
    tool_tag_bytes = {
        token: tag.encode("utf-8")
        for token, tag in _stripped_tool_tag_ids(tok).items()
    }
    if family == "fast":
        from tokenizers.decoders import ByteLevel
        from transformers.convert_slow_tokenizer import bytes_to_unicode

        backend = tok.backend_tokenizer
        if (type(backend.decoder) is not ByteLevel or not _original_method(
                tok, "_decode", "transformers.tokenization_utils_tokenizers", "TokenizersBackend._decode")):
            return None
        special = {i for i, token in backend.get_added_tokens_decoder().items() if token.special}
        byte_map = {char: value for value, char in bytes_to_unicode().items()}

        def token_bytes(token):
            raw = tool_tag_bytes.get(token)
            if raw is not None:
                return raw
            piece = backend.id_to_token(token) if token not in special else None
            if piece is None:
                return b""
            try:
                return bytes(byte_map[char] for char in piece)
            except KeyError:
                return piece.encode("utf-8")
        return token_bytes

    if not (_original_method(tok, "_decode", "transformers.tokenization_python", "PythonBackend._decode")
            and _original_method(tok, "convert_tokens_to_string", module,
                                 type(tok).__name__ + ".convert_tokens_to_string")
            and _original_method(tok, "convert_ids_to_tokens", "transformers.tokenization_python",
                                 "PythonBackend.convert_ids_to_tokens")):
        return None
    special = set(tok.all_special_ids)

    def token_bytes(token):
        raw = tool_tag_bytes.get(token)
        if raw is not None:
            return raw
        if token in special:
            return b""
        piece = tok.convert_ids_to_tokens(token)
        if family == "qwen4":
            return bytes(tok.byte_decoder[char] for char in piece)
        if piece.startswith("<0x"):
            return bytes([int(piece[3:5], 16)])
        return piece.encode("utf-8")
    return token_bytes


def decode_generated(processor, generated_ids: Iterable[int]) -> str:
    """Decode generated token IDs exactly like the Shelf CLI does."""
    ids = list(generated_ids)
    stripped = _stripped_tool_tag_ids(processor)
    if not stripped or not any(token in stripped for token in ids):
        return processor.decode(ids, skip_special_tokens=True)
    parts: list[str] = []
    start = 0
    for index, token in enumerate(ids):
        tag = stripped.get(token)
        if tag is None:
            continue
        if index > start:
            parts.append(processor.decode(ids[start:index], skip_special_tokens=True))
        parts.append(tag)
        start = index + 1
    if start < len(ids):
        parts.append(processor.decode(ids[start:], skip_special_tokens=True))
    return "".join(parts)


def _decode_raw(processor, generated_ids: Iterable[int]) -> str:
    try:
        return processor.decode(list(generated_ids), skip_special_tokens=False)
    except TypeError:
        return processor.decode(list(generated_ids))


def _tokenizer(processor):
    return getattr(processor, "tokenizer", processor)


def _render_probe_thinking(processor, messages: list[dict]) -> list[int]:
    for candidate in (DEFAULT_REASONING_EFFORT, None, *_CANDIDATE_REASONING_EFFORTS):
        try:
            return _render(
                processor, messages, None, True, True,
                candidate, True, map_effort=False)
        except Exception:  # noqa: BLE001 - try next candidate effort
            continue
    return _render(
        processor, messages, None, True, True,
        DEFAULT_REASONING_EFFORT, True, map_effort=False)


def _tag_ids_from_prompt(processor, text: str, *, thinking: bool) -> tuple[int, ...]:
    """Find the token span the chat template itself uses for ``text``."""
    probe_messages = [{"role": "user", "content": "probe"}]
    if thinking:
        ids = _render_probe_thinking(processor, probe_messages)
    else:
        ids = _render(
            processor, probe_messages, None, False, True,
            None, True, map_effort=False)
    for width in range(1, 5):
        if width > len(ids):
            break
        for start in range(len(ids) - width + 1):
            window = ids[start:start + width]
            if (decode_generated(processor, window) == text
                    or _decode_raw(processor, window) == text):
                return tuple(int(token) for token in window)
    return ()


def reasoning_close_ids(processor) -> tuple[int, ...]:
    """Token IDs the tokenizer assigns to the reasoning close tag.

    The tokenizer encoding is used when it round-trips through decode; the
    rendered chat Prompt is the fallback, because that Prompt is what the model
    actually continues from.
    """
    cached = getattr(processor, "_shelf_reasoning_close_ids", None)
    if cached is not None:
        return cached

    tok = _tokenizer(processor)
    if getattr(tok, "_shelf_mistral5", False):
        close = (int(tok.think_close_id),)
        try:
            processor._shelf_reasoning_close_ids = close
        except Exception:
            pass
        return close
    if getattr(tok, "_shelf_inkling2", False):
        close = (int(tok.end_message_id),)
        try:
            processor._shelf_reasoning_close_ids = close
        except Exception:
            pass
        return close

    ids = tok.encode(_THINK_CLOSE, add_special_tokens=False)
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    close = tuple(int(token) for token in ids) if ids else ()
    if not close or (
        decode_generated(processor, close) != _THINK_CLOSE
        and _decode_raw(processor, close) != _THINK_CLOSE
    ):
        close = _tag_ids_from_prompt(processor, _THINK_CLOSE, thinking=False)
    if not close:
        raise ToolCallingUnavailable(
            "tokenizer produced no tokens for the reasoning close tag")
    try:
        processor._shelf_reasoning_close_ids = close
    except Exception:
        pass
    return close


def _special_stop_ids(tok) -> set[int]:
    ids: set[int] = set()
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, int) and not isinstance(eos, bool):
        ids.add(int(eos))
    elif isinstance(eos, (list, tuple, set)):
        for item in eos:
            if isinstance(item, int) and not isinstance(item, bool):
                ids.add(int(item))
    return ids


def reasoning_soft_close_ids(
    processor,
    phrase: str = DEFAULT_SOFT_CLOSE_PHRASE,
) -> tuple[int, ...]:
    use_cache = phrase == DEFAULT_SOFT_CLOSE_PHRASE
    if use_cache:
        cached = getattr(processor, "_shelf_reasoning_soft_close_ids", None)
        if cached is not None:
            return cached
    try:
        close_ids = reasoning_close_ids(processor)
    except Exception:
        return ()
    if len(close_ids) != 1:
        return ()
    close_id = int(close_ids[0])
    tok = _tokenizer(processor)
    open_id = _single_tag_id(tok, _THINK_OPEN)
    stop_ids = _special_stop_ids(tok)
    prefix_ids: list[int] = []
    if phrase:
        try:
            raw = tok.encode(phrase, add_special_tokens=False)
            flat = [int(t) for t in _flatten_ids(raw)]
        except Exception:
            flat = []
        valid = (
            bool(flat)
            and len(flat) + 1 <= MAX_SOFT_CLOSE_TOKENS
            and all(
                token >= 0
                and token != close_id
                and (open_id is None or token != open_id)
                and token not in stop_ids
                for token in flat
            )
        )
        if valid:
            prefix_ids = flat
    result = tuple(prefix_ids + [close_id])
    if use_cache:
        try:
            processor._shelf_reasoning_soft_close_ids = result
        except Exception:
            pass
    return result


def new_region_parser(processor, *, thinking: bool):
    """Create the per-request reasoning/answer splitter."""
    tok = _tokenizer(processor)
    if getattr(tok, "_shelf_inkling2", False):
        return inkling2.Inkling2RegionParser(tok, thinking=thinking)
    return reasoning.GenerationRegionParser(
        lambda ids: decode_generated(processor, ids),
        reasoning_close_ids(processor) if thinking else (),
        thinking=thinking,
        token_bytes=_stream_token_bytes(processor),
    )


def split_generation(processor, generated_ids: Iterable[int], *,
                     thinking: bool) -> reasoning.RegionText:
    """Split one complete generation into reasoning and answer text."""
    ids = [int(token) for token in generated_ids]
    tok = _tokenizer(processor)
    if getattr(tok, "_shelf_inkling2", False):
        return inkling2.split_inkling2_generation(tok, ids, thinking=thinking)
    return reasoning.split_regions(
        lambda ids: decode_generated(processor, ids),
        ids,
        reasoning_close_ids(processor) if thinking else (),
        thinking=thinking,
    )


def strip_tool_markup(text: str) -> str:
    """Remove Qwen tool-call markup that leaked into plain content."""
    if text and inkling2.TOOL_JSON_OPEN in text:
        text = inkling2.strip_inkling2_tool_markup(text)
    if not text or _TOOL_OPEN not in text:
        return text
    out = []
    i = 0
    while True:
        start = text.find(_TOOL_OPEN, i)
        if start == -1:
            out.append(text[i:])
            break
        end = text.find(_TOOL_CLOSE, start)
        if end == -1:
            out.append(text[i:start])
            break
        out.append(text[i:start])
        i = end + len(_TOOL_CLOSE)
    return "".join(out).strip()


def _parse_response(processor, text: str | list[int]) -> dict[str, Any]:
    return processor.parse_response(text, TOOL_RESPONSE_TEMPLATE, prefix="")


def _response_parser_factory(processor):
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None and hasattr(tokenizer, "get_response_parser"):
        return tokenizer
    if hasattr(processor, "get_response_parser"):
        return processor
    raise AttributeError("processor has no get_response_parser")


def new_response_parser(processor):
    """Create one stateful streaming parser for a single generation.

    A parser must never be shared across requests: it carries the region state
    (and captured function names) of exactly one assistant turn.

    The parser is fed the already separated ANSWER region only, so it is built
    with an empty prefix. That is what removes the old dependency on the chat
    Prompt carrying a ``</think>`` start anchor: with thinking enabled the close
    tag is generated, not pre-filled.
    """
    factory = _response_parser_factory(processor)
    return factory.get_response_parser(
        response_template=TOOL_RESPONSE_TEMPLATE, prefix="")


def probe_tool_calling(processor) -> dict[str, Any]:
    """使用するモデルのツール呼び出しとストリーミング対応を調べる。

    非対応の機能と理由は戻り値で通知する。
    """
    capability = {
        "chat_template_tools": False,
        "response_parser": False,
        "streaming_response_parser": False,
        "detail": "",
    }

    def note(message: str) -> None:
        capability["detail"] = (capability["detail"] + "; " if capability["detail"] else "") + message

    probe_tools = [
        {
            "type": "function",
            "function": {
                "name": "probe",
                "description": "noop",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                    "required": ["x"],
                },
            },
        }
    ]
    try:
        prompt_ids(
            processor, [{"role": "user", "content": "ping"}], tools=probe_tools)
        capability["chat_template_tools"] = True
    except Exception as exc:  # noqa: BLE001 - capability probe reports, never raises
        note(f"chat template tools: {exc}")

    if getattr(_tokenizer(processor), "_shelf_inkling2", False):
        probe_text = (
            f'{inkling2.TOOL_JSON_OPEN}{{"name":"probe","args":{{"x":"1"}}}}'
            f'{inkling2.TOOL_END_MARKER}'
        )
    else:
        probe_text = (
            "<tool_call>\n<function=probe>\n<parameter=x>\n1\n</parameter>\n"
            "</function>\n</tool_call>")

    tokenizer = _tokenizer(processor)
    if getattr(tokenizer, "_shelf_mistral5", False):
        probe_text = tokenizer.encode('[TOOL_CALLS]probe[ARGS]{"x":"1"}')
        processor = tokenizer

    try:
        parsed = _parse_response(processor, probe_text)
        capability["response_parser"] = bool(parsed.get("tool_calls"))
    except Exception as exc:  # noqa: BLE001
        note(f"response parser: {exc}")

    try:
        parser = new_response_parser(processor)
        events = (parser.feed(probe_text) if isinstance(probe_text, str)
                  else parser.feed_ids(probe_text))
        message, final_events = parser.finalize()
        events = list(events) + list(final_events)
        names = []
        args_ok = True
        for event in events:
            if event.get("type") == "region_close" and event.get("field") == "tool_calls":
                function = (event.get("value") or {}).get("function") or {}
                if function.get("name"):
                    names.append(function["name"])
                if not isinstance(function.get("arguments"), dict):
                    args_ok = False
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name"):
                names.append(function["name"])
        capability["streaming_response_parser"] = bool(names) and args_ok
    except Exception as exc:  # noqa: BLE001
        note(f"streaming response parser: {exc}")

    return capability


def _capability(processor) -> dict[str, Any]:
    cached = getattr(processor, "_shelf_tool_capability", None)
    if cached is None:
        cached = probe_tool_calling(processor)
        try:
            processor._shelf_tool_capability = cached
        except Exception:  # noqa: BLE001 - best-effort cache only
            pass
    return cached


def tool_calling_available(processor) -> bool:
    cached = _capability(processor)
    return bool(cached["chat_template_tools"] and cached["response_parser"])


def streaming_tool_calling_available(processor) -> bool:
    cached = _capability(processor)
    return bool(
        cached["chat_template_tools"] and cached["streaming_response_parser"])


def _parse_tool_calls(processor, final_text: str):
    """Parse tool calls from the final ANSWER region text.

    Returns ``(tool_calls, content)``. Raises ``ToolParseError`` when tool-call
    markup is present but could not be parsed into a call.
    """
    if not tool_calling_available(processor):
        raise ToolCallingUnavailable(
            "installed Transformers cannot parse Qwen3.5 tool calls")

    try:
        parsed = _parse_response(processor, final_text)
    except Exception as exc:  # noqa: BLE001
        if _TOOL_OPEN in final_text:
            raise ToolParseError(f"failed to parse tool call: {exc}") from exc
        return [], strip_tool_markup(final_text)

    tool_calls = []
    for call in parsed.get("tool_calls") or []:
        fn = call.get("function") or {}
        name = fn.get("name")
        arguments = fn.get("arguments")
        if not name:
            if _TOOL_OPEN in final_text:
                raise ToolParseError("parsed tool call is missing a function name")
            continue
        if not isinstance(arguments, dict):
            arguments = {} if arguments is None else {"value": arguments}
        tool_calls.append(
            {"type": "function", "function": {"name": name, "arguments": arguments}}
        )

    if not tool_calls and _TOOL_OPEN in final_text:
        raise ToolParseError("tool-call markup present but no tool call parsed")

    return tool_calls, strip_tool_markup(parsed.get("content", ""))


def parse_answer(
    processor,
    answer_text: str,
    tools: Optional[list[dict]] = None,
) -> dict[str, Any]:
    """Parse one already separated ANSWER region.

    The reasoning region is never passed here, so tool markup produced while
    thinking cannot be promoted to a tool call. Returns
    ``{"content": str, "tool_calls": list}`` where each tool call uses the
    OpenAI shape ``{"type": "function", "function": {"name", "arguments"}}``.

    Raises ``ToolParseError`` when a tool request produced tool-call-like output
    that the response template could not parse. Raw markup is never silently
    promoted to ``content``.
    """
    if not tools:
        return {"content": strip_tool_markup(answer_text), "tool_calls": []}
    if getattr(_tokenizer(processor), "_shelf_mistral5", False):
        tool_calls, content = tekken.parse_mistral5_tool_calls(answer_text)
        return {"content": content, "tool_calls": tool_calls}
    if getattr(_tokenizer(processor), "_shelf_inkling2", False):
        try:
            tool_calls, content = inkling2.parse_inkling2_tool_calls(answer_text)
        except ValueError as exc:
            raise ToolParseError(str(exc)) from exc
        return {"content": content, "tool_calls": tool_calls}
    tool_calls, content = _parse_tool_calls(processor, answer_text)
    return {"content": content, "tool_calls": tool_calls}


def probe_reasoning(processor) -> dict[str, Any]:
    """Probe the loaded chat template for reasoning support.

    A template that honours ``enable_thinking`` leaves the assistant turn inside
    ``<think>`` when thinking is enabled, and closes the block in the Prompt when
    it is disabled. ``reasoning_effort`` support is reported when the rendered
    Prompt changes between two accepted effort levels.
    """
    capability: dict[str, Any] = {
        "thinking": False,
        "effort": False,
        "open_token": -1,
        "close_token": -1,
        "efforts": (),
        "default_effort": DEFAULT_REASONING_EFFORT,
        "detail": "",
    }

    def note(message: str) -> None:
        detail = capability["detail"]
        capability["detail"] = (detail + "; " if detail else "") + message

    messages = [{"role": "user", "content": "ping"}]
    tok = _tokenizer(processor)
    if getattr(tok, "_shelf_mistral5", False):
        return {
            "thinking": True,
            "effort": True,
            "open_token": int(tok.think_open_id),
            "close_token": int(tok.think_close_id),
            "efforts": tuple(tok.reasoning_efforts),
            "default_effort": str(tok.default_reasoning_effort),
            "detail": "",
        }
    if getattr(tok, "_shelf_inkling2", False):
        return {
            "thinking": True,
            "effort": True,
            "open_token": int(tok.think_open_id),
            "close_token": -1,
            "efforts": tuple(tok.reasoning_efforts),
            "default_effort": str(tok.default_reasoning_effort),
            "detail": "",
        }
    try:
        close_ids = reasoning_close_ids(processor)
        open_ids = _tag_ids_from_prompt(processor, _THINK_OPEN, thinking=True)

        thinking_ids = _render_probe_thinking(processor, messages)
        answer_ids = _render(
            processor, messages, None, False, True,
            None, True, map_effort=False)

        def contains(ids, pattern) -> bool:
            width = len(pattern)
            if width == 0:
                return False
            return any(tuple(ids[index:index + width]) == pattern
                       for index in range(len(ids) - width + 1))

        capability["thinking"] = (
            bool(close_ids)
            and bool(open_ids)
            and contains(thinking_ids, open_ids)
            and not contains(thinking_ids, close_ids)
            and contains(answer_ids, close_ids)
        )
        if not capability["thinking"]:
            note("chat template does not open <think> for generation")

        if len(open_ids) == 1:
            capability["open_token"] = int(open_ids[0])

        if len(close_ids) == 1:
            capability["close_token"] = int(close_ids[0])
        else:
            note(f"reasoning close tag is {len(close_ids)} tokens; "
                 "the thinking budget cannot be enforced")

        rendered: dict[str, list[int]] = {}
        effort_errors: dict[str, str] = {}
        for effort in _CANDIDATE_REASONING_EFFORTS:
            try:
                rendered[effort] = _render(
                    processor, messages, None, True, True,
                    effort, True, map_effort=False)
            except Exception as exc:  # noqa: BLE001
                effort_errors[effort] = str(exc)

        accepted = tuple(rendered.keys())
        capability["effort"] = len({tuple(ids) for ids in rendered.values()}) > 1
        if capability["effort"]:
            capability["efforts"] = accepted
            if DEFAULT_REASONING_EFFORT in accepted:
                capability["default_effort"] = DEFAULT_REASONING_EFFORT
            elif accepted:
                capability["default_effort"] = accepted[-1]
        else:
            capability["efforts"] = ()
            if not rendered and effort_errors:
                note("; ".join(f"{k}: {v}" for k, v in effort_errors.items()))
            else:
                note("chat template ignores reasoning_effort")
    except Exception as exc:  # noqa: BLE001 - capability probe reports, never raises
        note(str(exc))

    return capability


def reasoning_available(processor) -> bool:
    cached = reasoning_capability(processor)
    return bool(cached["thinking"] and cached["effort"])


def reasoning_capability(processor) -> dict[str, Any]:
    cached = getattr(processor, "_shelf_reasoning_capability", None)
    if cached is None:
        cached = probe_reasoning(processor)
        try:
            processor._shelf_reasoning_capability = cached
        except Exception:  # noqa: BLE001 - best-effort cache only
            pass
    return cached


def supported_reasoning_efforts(processor) -> tuple[str, ...]:
    """Return the native thinking efforts accepted by ``processor``."""
    return tuple(reasoning_capability(processor).get("efforts") or ())


def accepted_reasoning_efforts(processor) -> tuple[str, ...]:
    """Return OpenAI-API ``reasoning_effort`` values accepted for ``processor``.

    Models such as Qwen4 accept ``("low", "high", "xhigh")`` natively and map
    ``"medium"`` to ``"high"``, whereas Qwen3.8 accepts ``("low", "medium",
    "xhigh")`` and rejects ``"high"``.
    """
    efforts = supported_reasoning_efforts(processor)
    if not efforts:
        return REASONING_EFFORTS
    if getattr(_tokenizer(processor), "_shelf_mistral5", False) or getattr(_tokenizer(processor), "_shelf_inkling2", False):
        return efforts
    if "high" in efforts and "medium" not in efforts:
        return tuple(
            effort for effort in _CANDIDATE_REASONING_EFFORTS
            if effort in efforts or effort == "medium"
        )
    return efforts


def resolve_reasoning_effort(
    processor,
    reasoning_effort: Optional[str],
    *,
    enable_thinking: bool = True,
) -> Optional[str]:
    """Resolve one request effort value to the processor's native effort."""
    if not enable_thinking:
        return "off" if reasoning_effort == "off" else None
    efforts = supported_reasoning_efforts(processor)
    if reasoning_effort is None:
        cap = reasoning_capability(processor)
        return str(cap.get("default_effort") or DEFAULT_REASONING_EFFORT)
    if efforts:
        if reasoning_effort in efforts:
            return reasoning_effort
        if reasoning_effort == "medium" and "high" in efforts:
            return "high"
    return reasoning_effort
