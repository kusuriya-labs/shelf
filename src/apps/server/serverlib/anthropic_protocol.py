"""Anthropic Messages API (/v1/messages) input validation and response encoding.

Translates Anthropic Messages requests into Shelf's internal ``ChatRequest``
and encodes ``AssistantResult`` responses back to the Anthropic Messages wire
format.  Harmless client metadata fields (``metadata``, ``anthropic_version``,
``service_tier``, and ``cache_control`` on content/system/tool blocks) are
accepted and ignored.  Unknown top-level parameters are rejected with HTTP 400.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import replace
from typing import Any

from .openai_protocol import (
    DEFAULT_MAX_NEW_TOKENS,
    OpenAIProtocolError,
    parse_chat_request,
)

_ALLOWED_TOP_LEVEL = frozenset({
    "model",
    "max_tokens",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "stream",
    "thinking",
    "metadata",
    "anthropic_version",
    "service_tier",
})

_MAX_STOP_SEQUENCES = 64


def anthropic_error_type(status: int, code: str | None = None) -> str:
    if status == 401:
        return "authentication_error"
    if status == 403:
        return "permission_error"
    if status == 404:
        return "not_found_error"
    if status == 429:
        return "rate_limit_error"
    if status == 503 or code == "service_unavailable":
        return "overloaded_error"
    if status >= 500:
        return "api_error"
    return "invalid_request_error"


def anthropic_error_body(
    message: str,
    *,
    error_type: str = "invalid_request_error",
) -> dict[str, Any]:
    return {
        "type": "error",
        "error": {
            "type": error_type,
            "message": message,
        },
    }


def anthropic_exception_body(exc: Any) -> dict[str, Any]:
    status = getattr(exc, "status", 400)
    code = getattr(exc, "code", None)
    message = getattr(exc, "message", str(exc))
    return anthropic_error_body(
        message,
        error_type=anthropic_error_type(status, code),
    )


def _reject(param: str, message: str | None = None) -> None:
    raise OpenAIProtocolError(
        message or f"{param} is not supported",
        param=param,
        code="unsupported_parameter",
    )


def parse_anthropic_image_block(block: dict[str, Any], param: str) -> dict[str, Any]:
    """Hook for Anthropic ``image`` content blocks (wired in Vision phase).

    Raises HTTP 400 until the vision backend is enabled.
    """
    raise OpenAIProtocolError(
        "image content blocks are not supported yet (vision backend is not enabled)",
        param=param,
        code="unsupported_parameter",
        status=400,
    )


def _parse_system(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise OpenAIProtocolError(
            "system must be a string or an array of text blocks",
            param="system",
        )
    parts: list[str] = []
    for index, block in enumerate(value):
        p = f"system[{index}]"
        if not isinstance(block, dict):
            raise OpenAIProtocolError(f"{p} must be an object", param=p)
        btype = block.get("type")
        if btype != "text":
            _reject(f"{p}.type", f"unsupported system block type: {btype!r}")
        text = block.get("text")
        if not isinstance(text, str):
            raise OpenAIProtocolError(f"{p}.text must be a string", param=f"{p}.text")
        parts.append(text)
    return "\n\n".join(parts) if parts else None


def _parse_tool_result_content(value: Any, param: str) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise OpenAIProtocolError(
            f"{param} must be a string or an array of content blocks",
            param=param,
        )
    parts: list[str] = []
    for index, block in enumerate(value):
        p = f"{param}[{index}]"
        if not isinstance(block, dict):
            raise OpenAIProtocolError(f"{p} must be an object", param=p)
        btype = block.get("type")
        if btype == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise OpenAIProtocolError(f"{p}.text must be a string", param=f"{p}.text")
            parts.append(text)
        elif btype == "image":
            parse_anthropic_image_block(block, p)
        else:
            _reject(f"{p}.type", f"unsupported tool_result content block type: {btype!r}")
    return "\n".join(parts)


def _parse_messages(raw_messages: Any, system_text: str | None) -> list[dict[str, Any]]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise OpenAIProtocolError(
            "messages must be a non-empty array",
            param="messages",
        )

    messages: list[dict[str, Any]] = []
    if system_text is not None:
        messages.append({"role": "system", "content": system_text})

    for index, msg in enumerate(raw_messages):
        p = f"messages[{index}]"
        if not isinstance(msg, dict):
            raise OpenAIProtocolError(f"{p} must be an object", param=p)
        role = msg.get("role")
        if role not in ("user", "assistant"):
            raise OpenAIProtocolError(
                f"{p}.role must be 'user' or 'assistant'",
                param=f"{p}.role",
            )
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise OpenAIProtocolError(
                f"{p}.content must be a string or an array of content blocks",
                param=f"{p}.content",
            )

        if role == "assistant":
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for bi, block in enumerate(content):
                bp = f"{p}.content[{bi}]"
                if not isinstance(block, dict):
                    raise OpenAIProtocolError(f"{bp} must be an object", param=bp)
                btype = block.get("type")
                if btype == "text":
                    text = block.get("text")
                    if not isinstance(text, str):
                        raise OpenAIProtocolError(f"{bp}.text must be a string", param=f"{bp}.text")
                    text_parts.append(text)
                elif btype == "thinking":
                    thinking = block.get("thinking")
                    if not isinstance(thinking, str):
                        raise OpenAIProtocolError(
                            f"{bp}.thinking must be a string",
                            param=f"{bp}.thinking",
                        )
                    thinking_parts.append(thinking)
                elif btype == "tool_use":
                    tid = block.get("id")
                    name = block.get("name")
                    tool_input = block.get("input")
                    if not isinstance(tid, str) or not tid:
                        raise OpenAIProtocolError(f"{bp}.id must be a non-empty string", param=f"{bp}.id")
                    if not isinstance(name, str) or not name:
                        raise OpenAIProtocolError(f"{bp}.name must be a non-empty string", param=f"{bp}.name")
                    if not isinstance(tool_input, dict):
                        raise OpenAIProtocolError(f"{bp}.input must be an object", param=f"{bp}.input")
                    tool_calls.append({
                        "id": tid,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(
                                tool_input,
                                separators=(",", ":"),
                                ensure_ascii=False,
                            ),
                        },
                    })
                elif btype == "image":
                    parse_anthropic_image_block(block, bp)
                elif btype == "tool_result":
                    raise OpenAIProtocolError(
                        "tool_result blocks are only allowed in user messages",
                        param=bp,
                    )
                else:
                    _reject(f"{bp}.type", f"unsupported content block type: {btype!r}")

            out: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            if thinking_parts:
                out["reasoning_content"] = "".join(thinking_parts)
            if tool_calls:
                out["tool_calls"] = tool_calls
            messages.append(out)
        else:
            # User message: may contain text blocks, tool_result blocks, or both.
            # Preserve exact ordering by flushing contiguous text blocks as user
            # messages and emitting each tool_result as an OpenAI tool message.
            pending_text: list[str] = []
            emitted_any = False

            def _flush_user_text() -> None:
                nonlocal emitted_any
                if pending_text:
                    messages.append({"role": "user", "content": "".join(pending_text)})
                    pending_text.clear()
                    emitted_any = True

            for bi, block in enumerate(content):
                bp = f"{p}.content[{bi}]"
                if not isinstance(block, dict):
                    raise OpenAIProtocolError(f"{bp} must be an object", param=bp)
                btype = block.get("type")
                if btype == "text":
                    text = block.get("text")
                    if not isinstance(text, str):
                        raise OpenAIProtocolError(f"{bp}.text must be a string", param=f"{bp}.text")
                    pending_text.append(text)
                elif btype == "tool_result":
                    _flush_user_text()
                    tid = block.get("tool_use_id")
                    if not isinstance(tid, str) or not tid:
                        raise OpenAIProtocolError(
                            f"{bp}.tool_use_id must be a non-empty string",
                            param=f"{bp}.tool_use_id",
                        )
                    is_error = block.get("is_error")
                    if is_error is not None and not isinstance(is_error, bool):
                        raise OpenAIProtocolError(
                            f"{bp}.is_error must be a boolean",
                            param=f"{bp}.is_error",
                        )
                    result_text = _parse_tool_result_content(
                        block.get("content"), f"{bp}.content"
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tid,
                        "content": result_text,
                    })
                    emitted_any = True
                elif btype == "image":
                    parse_anthropic_image_block(block, bp)
                elif btype in ("thinking", "tool_use"):
                    raise OpenAIProtocolError(
                        f"{btype} blocks are only allowed in assistant messages",
                        param=bp,
                    )
                else:
                    _reject(f"{bp}.type", f"unsupported content block type: {btype!r}")

            _flush_user_text()
            if not emitted_any:
                messages.append({"role": "user", "content": ""})

    return messages


def _parse_tools(raw_tools: Any) -> list[dict[str, Any]] | None:
    if raw_tools is None:
        return None
    if not isinstance(raw_tools, list):
        raise OpenAIProtocolError("tools must be an array", param="tools")
    if not raw_tools:
        return None
    converted: list[dict[str, Any]] = []
    for index, tool in enumerate(raw_tools):
        p = f"tools[{index}]"
        if not isinstance(tool, dict):
            raise OpenAIProtocolError(f"{p} must be an object", param=p)
        ttype = tool.get("type")
        if ttype is not None and ttype != "custom":
            _reject(f"{p}.type", f"unsupported tool type: {ttype!r}")
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise OpenAIProtocolError(f"{p}.name must be a non-empty string", param=f"{p}.name")
        description = tool.get("description")
        if description is not None and not isinstance(description, str):
            raise OpenAIProtocolError(f"{p}.description must be a string", param=f"{p}.description")
        schema = tool.get("input_schema")
        if not isinstance(schema, dict):
            raise OpenAIProtocolError(f"{p}.input_schema must be an object", param=f"{p}.input_schema")
        fn: dict[str, Any] = {"name": name, "parameters": schema}
        if description is not None:
            fn["description"] = description
        converted.append({"type": "function", "function": fn})
    return converted


def _parse_tool_choice(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise OpenAIProtocolError("tool_choice must be an object", param="tool_choice")
    allowed = {"type", "name", "disable_parallel_tool_use"}
    for key in value:
        if key not in allowed:
            _reject(f"tool_choice.{key}")
    disable_parallel = value.get("disable_parallel_tool_use")
    if disable_parallel is not None and not isinstance(disable_parallel, bool):
        raise OpenAIProtocolError(
            "tool_choice.disable_parallel_tool_use must be a boolean",
            param="tool_choice.disable_parallel_tool_use",
        )
    kind = value.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool":
        name = value.get("name")
        if not isinstance(name, str) or not name:
            raise OpenAIProtocolError(
                "tool_choice.name must be a non-empty string",
                param="tool_choice.name",
            )
        return {"type": "function", "function": {"name": name}}
    raise OpenAIProtocolError(
        "tool_choice.type must be one of auto, any, none, tool",
        param="tool_choice.type",
    )


def _parse_thinking(value: Any) -> tuple[bool | None, int | None]:
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise OpenAIProtocolError("thinking must be an object", param="thinking")
    for key in value:
        if key not in ("type", "budget_tokens"):
            _reject(f"thinking.{key}")
    kind = value.get("type")
    if kind == "disabled":
        if value.get("budget_tokens") is not None:
            raise OpenAIProtocolError(
                "thinking.budget_tokens is not allowed when thinking.type is disabled",
                param="thinking.budget_tokens",
            )
        return False, None
    if kind == "enabled":
        budget = value.get("budget_tokens")
        if budget is not None:
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
                raise OpenAIProtocolError(
                    "thinking.budget_tokens must be a positive integer",
                    param="thinking.budget_tokens",
                )
        return True, budget
    raise OpenAIProtocolError(
        "thinking.type must be 'enabled' or 'disabled'",
        param="thinking.type",
    )


def _parse_stop_sequences(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise OpenAIProtocolError(
            "stop_sequences must be an array of non-empty strings",
            param="stop_sequences",
        )
    if len(value) > _MAX_STOP_SEQUENCES:
        raise OpenAIProtocolError(
            f"stop_sequences supports at most {_MAX_STOP_SEQUENCES} entries",
            param="stop_sequences",
        )
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise OpenAIProtocolError(
                "stop_sequences entries must be non-empty strings",
                param=f"stop_sequences[{index}]",
            )
    return tuple(value)


def parse_anthropic_request(
    body: Any,
    *,
    inference_budget_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    supported_efforts: tuple[str, ...] | None = None,
    default_presence_penalty: float = 0.0,
):
    if not isinstance(body, dict):
        raise OpenAIProtocolError("request body must be a JSON object")

    for key in body:
        if key not in _ALLOWED_TOP_LEVEL:
            _reject(key)

    max_tokens = body.get("max_tokens")
    if max_tokens is None:
        raise OpenAIProtocolError("max_tokens is required", param="max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise OpenAIProtocolError("max_tokens must be a positive integer", param="max_tokens")

    metadata = body.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise OpenAIProtocolError("metadata must be an object", param="metadata")

    system_text = _parse_system(body.get("system"))
    messages = _parse_messages(body.get("messages"), system_text)
    tools = _parse_tools(body.get("tools"))
    tool_choice = _parse_tool_choice(body.get("tool_choice"))
    enable_thinking, reasoning_budget = _parse_thinking(body.get("thinking"))
    stop_sequences = _parse_stop_sequences(body.get("stop_sequences"))

    chat_body: dict[str, Any] = {
        "model": body.get("model"),
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if tools is not None:
        chat_body["tools"] = tools
    if tool_choice is not None:
        chat_body["tool_choice"] = tool_choice
    for key in ("temperature", "top_p", "top_k", "stream"):
        if body.get(key) is not None:
            chat_body[key] = body[key]
    if enable_thinking is not None:
        chat_body["enable_thinking"] = enable_thinking
    if reasoning_budget is not None:
        chat_body["reasoning_budget_tokens"] = reasoning_budget
    if stop_sequences and len(stop_sequences) <= 4:
        chat_body["stop"] = list(stop_sequences)

    kwargs: dict[str, Any] = {
        "inference_budget_tokens": inference_budget_tokens,
        "default_presence_penalty": default_presence_penalty,
    }
    if supported_efforts is not None:
        kwargs["supported_efforts"] = supported_efforts

    chat = parse_chat_request(chat_body, **kwargs)
    if len(stop_sequences) > 4:
        chat = replace(chat, stop=stop_sequences)
    return chat


def new_message_id() -> str:
    return f"msg_{uuid.uuid4().hex}"


def new_tool_use_id() -> str:
    return f"toolu_{uuid.uuid4().hex[:24]}"


def map_stop_reason(
    finish_reason: str,
    *,
    has_tool_calls: bool = False,
    stop_sequence: str | None = None,
) -> tuple[str, str | None]:
    if stop_sequence is not None:
        return "stop_sequence", stop_sequence
    if finish_reason == "tool_calls" or (finish_reason == "stop" and has_tool_calls):
        return "tool_use", None
    if finish_reason == "length":
        return "max_tokens", None
    return "end_turn", None


def _decode_tool_input(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return {}


def encode_anthropic_message(
    request,
    result,
    *,
    message_id: str | None = None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if result.reasoning_content:
        content.append({
            "type": "thinking",
            "thinking": result.reasoning_content,
        })
    if result.content or (not result.reasoning_content and not result.tool_calls):
        content.append({
            "type": "text",
            "text": result.content or "",
        })
    for call in result.tool_calls or ():
        fn = call["function"]
        content.append({
            "type": "tool_use",
            "id": call.get("id") or new_tool_use_id(),
            "name": fn["name"],
            "input": _decode_tool_input(fn.get("arguments")),
        })

    stop_reason, stop_sequence = map_stop_reason(
        result.finish_reason,
        has_tool_calls=bool(result.tool_calls),
        stop_sequence=getattr(result, "stop_sequence", None),
    )

    return {
        "id": message_id or new_message_id(),
        "type": "message",
        "role": "assistant",
        "model": request.model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": {
            "input_tokens": int(result.prompt_tokens or 0),
            "output_tokens": int(result.completion_tokens or 0),
        },
    }
