"""OpenAI Chat Completions の入力検証と応答エンコード。

対応するパラメータは明示的に列挙し、未対応・未知のキーは拒否する。
user、metadata、service_tier と parallel_tool_calls=true は受理するが使用しない。
store=true には対応しない。
非 strict の required と関数名指定は生成 prompt に tool call の開始部分を補う。
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from shelf_chat.codec import DEFAULT_REASONING_EFFORT, REASONING_EFFORTS

from .compute_client import new_random_seed
from .vision_encoder import parse_data_url_image, validate_data_url_image_syntax

CHAT_TEMPLATE_KWARGS = ("enable_thinking", "preserve_thinking")
TRANSLATION_TEMPLATE_KWARGS = ("target_lang", "source_lang", "context", "glossary", "form")
MESSAGE_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})

DEFAULT_MAX_NEW_TOKENS = 4096

DONE = b"data: [DONE]\n\n"


class OpenAIProtocolError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        code: str = "invalid_request",
        status: int = 400,
    ):
        super().__init__(message)
        self.message = message
        self.param = param
        self.code = code
        self.status = status


class ChatServiceError(RuntimeError):
    def __init__(self, message: str, *, code: str = "internal_error", status: int = 500):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


@dataclass(frozen=True)
class PostThinkingSampling:
    temperature: float
    top_p: float
    min_p: float
    top_k: int
    presence_penalty: float = 0.0

    def to_wire(self) -> dict[str, Any]:
        return {
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "min_p": float(self.min_p),
            "presence_penalty": float(self.presence_penalty),
            "top_k": int(self.top_k),
        }


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    tool_choice: str
    stream: bool

    max_new_tokens: int
    temperature: float
    top_p: float
    min_p: float
    top_k: int
    seed: int
    presence_penalty: float = 0.0
    presence_penalty_given: bool = False
    stop: tuple[str, ...] = ()
    include_usage: bool = False
    ignore_eos: bool = False
    enable_thinking: bool = True
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    preserve_thinking: bool = True
    forced_tool_name: str | None = None
    response_schema: dict | None = None
    template_kwargs: dict[str, Any] | None = None
    reserve_answer_tokens: bool | None = None
    reasoning_budget_tokens: int | None = None
    answer_reserve_tokens: int | None = None
    reasoning_close_mode: str | None = None
    effort_given: bool = False
    post_thinking: PostThinkingSampling | None = None
    post_thinking_presence_penalty_given: bool = False
    response_format: dict | None = None


def error_body(message: str, *, param: str | None = None,
               code: str = "invalid_request",
               error_type: str = "invalid_request_error") -> dict:
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


def exception_body(exc) -> dict:
    return error_body(exc.message, param=exc.param, code=exc.code)


def sse_data(payload: dict) -> bytes:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"data: {text}\n\n".encode("utf-8")


def _reject(body: dict, key: str, message: str, code: str = "unsupported_parameter") -> None:
    if body.get(key) is not None:
        raise OpenAIProtocolError(message, param=key, code=code)


def reject_unsupported(body: dict) -> None:
    allowed = {
        "model", "messages", "tools", "tool_choice", "stream", "stream_options",
        "max_tokens", "max_completion_tokens", "temperature", "top_p", "min_p",
        "top_k", "seed", "post_thinking", "chat_template_kwargs", "enable_thinking",
        "reasoning_effort",
        "reserve_answer_tokens", "reasoning_budget_tokens", "answer_reserve_tokens",
        "reasoning_close_mode", "n",
        "user", "store", "metadata", "service_tier", "parallel_tool_calls",
        "frequency_penalty", "presence_penalty", "stop", "response_format",
        "ignore_eos",
    }
    for key in body:
        if key not in allowed:
            raise OpenAIProtocolError(
                f"{key} is not supported", param=key, code="unsupported_parameter")
    if body.get("store") is not None and not isinstance(body["store"], bool):
        raise OpenAIProtocolError("store must be a boolean", param="store")
    if body.get("store") is True:
        raise OpenAIProtocolError("store=true is not supported", param="store", code="unsupported_parameter")
    freq = body.get("frequency_penalty")
    if freq is not None and (isinstance(freq, bool) or
                             not isinstance(freq, (int, float)) or freq != 0):
        raise OpenAIProtocolError(
            "only frequency_penalty=0 is supported",
            param="frequency_penalty",
            code="unsupported_parameter",
        )
    _reject(body, "reasoning", "reasoning is not supported")
    _reject(body, "text", "text is not supported")
    _reject(body, "logit_bias", "logit_bias is not supported")
    _reject(body, "logprobs", "logprobs is not supported")

    if body.get("parallel_tool_calls") is not None and body["parallel_tool_calls"] is not True:
        raise OpenAIProtocolError(
            "parallel_tool_calls=false is not supported",
            param="parallel_tool_calls",
            code="unsupported_parameter",
        )

    n = body.get("n")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n != 1):
        raise OpenAIProtocolError(
            "only n=1 is supported",
            param="n",
            code="unsupported_parameter",
        )


def _max_new_tokens(body: dict, inference_budget_tokens: int) -> int:
    old = _integer(body, "max_tokens", None, low=1, high=(1 << 63) - 1)
    new = _integer(body, "max_completion_tokens", None, low=1, high=(1 << 63) - 1)
    if old is not None and new is not None and old != new:
        raise OpenAIProtocolError(
            "max_tokens and max_completion_tokens disagree",
            param="max_completion_tokens",
        )
    value = new if new is not None else old
    return min(value, int(inference_budget_tokens)) if value is not None else int(inference_budget_tokens)


DEFAULT_ANSWER_RESERVE_TOKENS = 2048
MIN_RECOMMENDED_REASONING_BUDGET_TOKENS = 4096
REASONING_CLOSE_MODES = ("soft", "hard")
DEFAULT_REASONING_CLOSE_MODE = "soft"


def resolve_thinking_budget(
    max_new_tokens: int,
    *,
    requested_reasoning_budget: int | None = None,
    default_reasoning_budget: int = 0,
    requested_answer_reserve: int | None = None,
    default_answer_reserve: int = DEFAULT_ANSWER_RESERVE_TOKENS,
    reserve_answer_tokens: bool | None = None,
    close_length: int = 1,
) -> tuple[int, int]:
    if max_new_tokens <= 0:
        return 0, 0
    cap = requested_reasoning_budget
    if cap is None:
        if reserve_answer_tokens is False:
            return 0, 0
        cap = default_reasoning_budget
    reserve = requested_answer_reserve
    if cap == 0 and requested_reasoning_budget is None and reserve_answer_tokens is True:
        if reserve is None:
            reserve = max(default_answer_reserve, DEFAULT_ANSWER_RESERVE_TOKENS)
        if max_new_tokens <= reserve:
            return 0, 0
        cap = max_new_tokens
    if cap <= 0:
        return 0, 0
    if reserve is None:
        reserve = min(default_answer_reserve, max_new_tokens // 2)
    if reserve == 0:
        return min(cap, max_new_tokens), 0
    reserve = min(reserve, max(0, max_new_tokens - 2))
    room = max_new_tokens - reserve
    delimiter = close_length if close_length < room else 1
    return min(cap, max(1, room - delimiter)), reserve


def parse_reasoning_close_mode(body: dict) -> str | None:
    value = body.get("reasoning_close_mode")
    if value is None:
        return None
    expected = ", ".join(REASONING_CLOSE_MODES)
    if isinstance(value, bool) or not isinstance(value, str) or value not in REASONING_CLOSE_MODES:
        raise OpenAIProtocolError(
            f"reasoning_close_mode must be one of {expected}",
            param="reasoning_close_mode",
            code="unsupported_parameter",
        )
    return value


def parse_tool_choice(value, *, allow_namespaces: bool = False) -> tuple[str, str | None]:
    if value is None:
        return "auto", None
    if isinstance(value, str) and value in ("auto", "none", "required"):
        return value, None
    if isinstance(value, dict) and set(value) == {"type", "function"} and value.get("type") == "function":
        function = value.get("function")
        if isinstance(function, dict) and set(function) == {"name"} and isinstance(function["name"], str) and function["name"]:
            name = function["name"]
            pattern = r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*" if allow_namespaces else r"[A-Za-z0-9_-]{1,64}"
            if re.fullmatch(pattern, name):
                return "named", name
    raise OpenAIProtocolError("invalid tool_choice", param="tool_choice")


def tool_function_entries(tools) -> list[tuple[str, dict]]:
    entries = []
    for tool in tools or []:
        if tool.get("type") == "namespace":
            for member in tool.get("tools") or []:
                function = member.get("function") if isinstance(member, dict) and "function" in member else member
                if isinstance(function, dict) and isinstance(function.get("name"), str):
                    entries.append((f"{tool.get('name', '')}.{function['name']}", function))
        elif isinstance(tool.get("function"), dict) and isinstance(tool["function"].get("name"), str):
            entries.append((tool["function"]["name"], tool["function"]))
    return entries


def _normalize_function(tool, index: int, *, namespaces: bool = False):
    fn = tool.get("function") if isinstance(tool, dict) and "function" in tool else tool
    if fn is tool and isinstance(fn, dict):
        fn = {key: value for key, value in fn.items() if key != "type"}
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
        raise OpenAIProtocolError("tool function name is required", param=f"tools[{index}].function.name")
    if fn.get("strict") is not None and not isinstance(fn.get("strict"), bool):
        raise OpenAIProtocolError("strict must be a boolean", param=f"tools[{index}].function.strict",
                                  code="unsupported_parameter")
    normalized = {"type": "function", "function": dict(fn)}
    if fn.get("strict") is True:
        from .structured_output import validate_tool_schema
        pattern = r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*" if namespaces else r"[A-Za-z0-9_-]{1,64}"
        if re.fullmatch(pattern, fn["name"]) is None:
            raise OpenAIProtocolError("invalid function name", param=f"tools[{index}].function.name")
        validate_tool_schema(fn.get("parameters"), f"tools[{index}].function.parameters")
    else:
        normalized["function"].pop("strict", None)
    return normalized


def normalize_tools(raw_tools, *, required=False, allow_namespaces: bool = False) -> list[dict] | None:
    if raw_tools is None:
        return None
    if not isinstance(raw_tools, list):
        raise OpenAIProtocolError("tools must be an array", param="tools")
    result = []
    for index, tool in enumerate(raw_tools):
        if not isinstance(tool, dict):
            raise OpenAIProtocolError("tool must be an object", param=f"tools[{index}]")
        if tool.get("type") == "namespace" and allow_namespaces:
            name = tool.get("name")
            members = tool.get("tools")
            if not isinstance(name, str) or not name or not isinstance(members, list) or not members:
                raise OpenAIProtocolError("invalid namespace tool", param=f"tools[{index}]")
            if tool.get("description") is not None and not isinstance(tool["description"], str):
                raise OpenAIProtocolError("namespace description must be a string", param=f"tools[{index}].description")
            if tool.get("defer_loading") is not None and not isinstance(tool["defer_loading"], bool):
                raise OpenAIProtocolError("defer_loading must be a boolean", param=f"tools[{index}].defer_loading")
            normalized_members = []
            for member in members:
                if not isinstance(member, dict):
                    raise OpenAIProtocolError("namespace member must be an object", param=f"tools[{index}].tools")
                normalized_members.append(_normalize_function(member, index, namespaces=True))
            normalized = {"type": "namespace", "name": name, "tools": normalized_members}
            for key in ("description", "defer_loading"):
                if key in tool:
                    normalized[key] = tool[key]
            result.append(normalized)
            continue
        if tool.get("type") != "function":
            raise OpenAIProtocolError("only function tools are supported", param=f"tools[{index}].type")
        result.append(_normalize_function(tool, index))
    if not result:
        raise OpenAIProtocolError("tools must not be empty", param="tools")
    entries = tool_function_entries(result)
    if required or any(function.get("strict") for _, function in entries):
        pattern = r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*" if allow_namespaces else r"[A-Za-z0-9_-]{1,64}"
        names = [name for name, _ in entries]
        if any(re.fullmatch(pattern, name) is None for name in names) or len(set(names)) != len(names):
            raise OpenAIProtocolError("function names must be unique and valid", param="tools", code="unsupported_parameter")
    return result


def _number(body: dict, key: str, default: float, *, low: float | None = None,
            high: float | None = None, param: str | None = None) -> float:
    field = param or key
    value = body.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OpenAIProtocolError(f"{field} must be a number", param=field)
    try:
        value = float(value)
    except OverflowError:
        raise OpenAIProtocolError(f"{field} must be finite", param=field) from None
    if not math.isfinite(value) or abs(value) > 3.4028234663852886e38:
        raise OpenAIProtocolError(f"{field} must be a finite float32", param=field)
    if low is not None and value < low:
        raise OpenAIProtocolError(f"{field} must be >= {low}", param=field)
    if high is not None and value > high:
        raise OpenAIProtocolError(f"{field} must be <= {high}", param=field)
    if key in ("temperature", "top_p", "min_p") and 0.0 < value <= 2.0 ** -150:
        raise OpenAIProtocolError(f"{field} is too small for float32", param=field)
    return value


def _integer(body: dict, key: str, default: int | None, *, low: int | None = None,
             high: int | None = None, param: str | None = None) -> int | None:
    field = param or key
    value = body.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise OpenAIProtocolError(f"{field} must be an integer", param=field)
    if low is not None and value < low:
        raise OpenAIProtocolError(f"{field} must be >= {low}", param=field)
    if high is not None and value > high:
        raise OpenAIProtocolError(f"{field} must be <= {high}", param=field)
    return value


def _presence_penalty(body: dict, default: float = 0.0, *, param: str = "presence_penalty") -> float:
    value = _number(body, "presence_penalty", default, low=-2.0, high=2.0, param=param)
    return 0.0 if abs(value) <= 2.0 ** -150 else value


def parse_post_thinking(
    body: dict,
    *,
    base_temperature: float,
    base_top_p: float,
    base_min_p: float,
    base_top_k: int,
    base_presence_penalty: float = 0.0,
) -> PostThinkingSampling | None:
    raw = body.get("post_thinking")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise OpenAIProtocolError("post_thinking must be an object", param="post_thinking")
    allowed = {"temperature", "top_p", "min_p", "presence_penalty", "top_k"}
    for key in raw:
        if key not in allowed:
            raise OpenAIProtocolError(
                f"post_thinking.{key} is not supported",
                param=f"post_thinking.{key}",
                code="unsupported_parameter",
            )
    if not raw:
        raise OpenAIProtocolError(
            "post_thinking must specify at least one of temperature, top_p, min_p, presence_penalty, top_k",
            param="post_thinking",
        )
    for key, value in raw.items():
        if value is None and key != "presence_penalty":
            raise OpenAIProtocolError(f"post_thinking.{key} must be numeric", param=f"post_thinking.{key}")
    temperature = _number(
        raw, "temperature", base_temperature, low=0.0, param="post_thinking.temperature"
    )
    top_p = _number(
        raw, "top_p", base_top_p, low=0.0, high=1.0, param="post_thinking.top_p"
    )
    if top_p == 0.0:
        raise OpenAIProtocolError(
            "post_thinking.top_p must be > 0", param="post_thinking.top_p"
        )
    min_p = _number(
        raw, "min_p", base_min_p, low=0.0, high=1.0, param="post_thinking.min_p"
    )
    presence_penalty = _presence_penalty(
        raw, base_presence_penalty if "presence_penalty" not in raw else 0.0,
        param="post_thinking.presence_penalty"
    )
    top_k = _integer(
        raw, "top_k", base_top_k, low=0, high=(1 << 32) - 1, param="post_thinking.top_k"
    )
    assert top_k is not None
    return PostThinkingSampling(
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        top_k=top_k,
        presence_penalty=presence_penalty,
    )


def parse_reasoning_effort(
    body: dict,
    supported_efforts: tuple[str, ...] = REASONING_EFFORTS,
    default_effort: str = DEFAULT_REASONING_EFFORT,
) -> tuple[str, bool]:
    """Return ``(effort, explicitly_requested)``.

    An unsupported value is an error, never a silent fallback to the default.
    """
    value = body.get("reasoning_effort")
    if value is None:
        return default_effort, False
    expected = ", ".join(supported_efforts)
    if isinstance(value, bool) or not isinstance(value, str):
        raise OpenAIProtocolError(
            f"reasoning_effort must be one of {expected}",
            param="reasoning_effort",
            code="unsupported_parameter",
        )
    if value not in supported_efforts:
        raise OpenAIProtocolError(
            f"reasoning_effort={value!r} is not supported; "
            f"expected one of {expected}",
            param="reasoning_effort",
            code="unsupported_parameter",
        )
    return value, True


def parse_chat_template_kwargs(body: dict) -> tuple[bool, bool]:
    """Return ``(enable_thinking, preserve_thinking)``.

    ``chat_template_kwargs`` is an explicit allow-list: a key that the server
    would ignore is rejected instead of silently dropped.  A top-level boolean
    ``enable_thinking`` is also accepted and must not conflict with
    ``chat_template_kwargs.enable_thinking``.
    """
    top_enable = body.get("enable_thinking")
    if top_enable is not None and not isinstance(top_enable, bool):
        raise OpenAIProtocolError(
            "enable_thinking must be a boolean",
            param="enable_thinking",
        )

    raw = body.get("chat_template_kwargs")
    if raw is None:
        return (True if top_enable is None else top_enable), True
    if not isinstance(raw, dict):
        raise OpenAIProtocolError(
            "chat_template_kwargs must be an object",
            param="chat_template_kwargs",
        )

    for key in raw:
        if key not in CHAT_TEMPLATE_KWARGS + TRANSLATION_TEMPLATE_KWARGS:
            raise OpenAIProtocolError(
                f"chat_template_kwargs.{key} is not supported",
                param=f"chat_template_kwargs.{key}",
                code="unsupported_parameter",
            )

    if "enable_thinking" in raw:
        raw_enable = raw["enable_thinking"]
        if not isinstance(raw_enable, bool):
            raise OpenAIProtocolError(
                "chat_template_kwargs.enable_thinking must be a boolean",
                param="chat_template_kwargs.enable_thinking",
            )
        if top_enable is not None and top_enable is not raw_enable:
            raise OpenAIProtocolError(
                "enable_thinking conflicts with chat_template_kwargs.enable_thinking",
                param="enable_thinking",
            )
        enable_thinking = raw_enable
    else:
        enable_thinking = True if top_enable is None else top_enable

    preserve_thinking = raw.get("preserve_thinking", True)
    if not isinstance(preserve_thinking, bool):
        raise OpenAIProtocolError(
            "chat_template_kwargs.preserve_thinking must be a boolean",
            param="chat_template_kwargs.preserve_thinking",
        )

    return enable_thinking, preserve_thinking


def _stream_options_include_usage(body: dict) -> bool:
    options = body.get("stream_options")
    if options is None:
        return False

    if not isinstance(options, dict):
        raise OpenAIProtocolError(
            "stream_options must be an object", param="stream_options")

    for key in options:
        if key != "include_usage":
            raise OpenAIProtocolError(
                f"stream_options.{key} is not supported",
                param=f"stream_options.{key}",
                code="unsupported_parameter",
            )

    flag = options.get("include_usage", False)
    if not isinstance(flag, bool):
        raise OpenAIProtocolError(
            "stream_options.include_usage must be a boolean",
            param="stream_options.include_usage",
        )
    return flag


def parse_stop(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if (not isinstance(value, list) or not 1 <= len(value) <= 4 or
            any(not isinstance(item, str) or not item for item in value)):
        raise OpenAIProtocolError("stop must be a non-empty string or an array of 1 to 4 non-empty strings", param="stop")
    return tuple(value)


def _validate_message_tool_calls(message: dict) -> list[dict]:
    calls = message.get("tool_calls") or []
    if not calls:
        return []
    if not isinstance(calls, list):
        raise OpenAIProtocolError(
            "assistant tool_calls must be an array",
            param="messages",
        )
    for call in calls:
        if not isinstance(call, dict):
            raise OpenAIProtocolError(
                "assistant tool call must be an object",
                param="messages",
            )
        fn = call.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name:
            raise OpenAIProtocolError(
                "assistant tool call is missing function.name",
                param="messages",
            )
    return calls


def parse_chat_request(body: Any,
                       *,
                       inference_budget_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                       supported_efforts: tuple[str, ...] = REASONING_EFFORTS,
                       default_presence_penalty: float = 0.0,
                       default_min_p: float = 0.0,
                       default_temperature: float = 0.0,
                       default_reasoning_effort: str = DEFAULT_REASONING_EFFORT,
                       allow_namespaces: bool = False) -> ChatRequest:
    if not isinstance(body, dict):
        raise OpenAIProtocolError("request body must be a JSON object")

    reject_unsupported(body)

    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise OpenAIProtocolError("model is required", param="model")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise OpenAIProtocolError("messages must be a non-empty array", param="messages")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise OpenAIProtocolError(
                "message must be an object", param=f"messages[{index}]")
        role = message.get("role")
        if not isinstance(role, str) or role not in MESSAGE_ROLES:
            raise OpenAIProtocolError(
                f"unsupported message role: {role!r}",
                param=f"messages[{index}].role",
            )
        if role == "user":
            parse_user_content(message.get("content"), param="messages", decode_images=False)
        else:
            content_to_text(message.get("content"))
        if role == "assistant":
            _validate_message_tool_calls(message)

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise OpenAIProtocolError("stream must be a boolean", param="stream")

    tool_choice, forced_tool_name = parse_tool_choice(body.get("tool_choice"), allow_namespaces=allow_namespaces)
    tools = normalize_tools(body.get("tools"), required=tool_choice == "required", allow_namespaces=allow_namespaces)
    if tool_choice in ("required", "named"):
        available_names = {name for name, _ in tool_function_entries(tools)}
        if not tools or (forced_tool_name is not None and forced_tool_name not in available_names):
            raise OpenAIProtocolError("tool_choice requires a matching function in tools", param="tool_choice", code="unsupported_parameter")
        if forced_tool_name is not None:
            pattern = r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*" if allow_namespaces else r"[A-Za-z0-9_-]{1,64}"
            if re.fullmatch(pattern, forced_tool_name) is None:
                raise OpenAIProtocolError("invalid function name", param="tool_choice")
    max_new_tokens = _max_new_tokens(body, inference_budget_tokens)

    temperature = _number(body, "temperature", default_temperature, low=0.0)
    top_p = _number(body, "top_p", 1.0, low=0.0, high=1.0)
    if top_p == 0.0:
        raise OpenAIProtocolError("top_p must be > 0", param="top_p")
    min_p = _number(body, "min_p", default_min_p, low=0.0, high=1.0)
    presence_penalty_given = "presence_penalty" in body and body["presence_penalty"] is not None
    presence_penalty = _presence_penalty(body, default_presence_penalty)
    top_k = _integer(body, "top_k", 0, low=0, high=(1 << 32) - 1)
    seed = _integer(body, "seed", None, low=-(1 << 63), high=(1 << 63) - 1)
    if seed is None:
        seed = new_random_seed()
    raw_post_thinking = body.get("post_thinking")
    post_thinking_presence_penalty_given = (
        isinstance(raw_post_thinking, dict) and "presence_penalty" in raw_post_thinking
    )
    post_thinking = parse_post_thinking(
        body,
        base_temperature=temperature,
        base_top_p=top_p,
        base_min_p=min_p,
        base_top_k=top_k,
        base_presence_penalty=presence_penalty,
    )
    include_usage = _stream_options_include_usage(body)
    ignore_eos = body.get("ignore_eos", False)
    if not isinstance(ignore_eos, bool):
        raise OpenAIProtocolError("ignore_eos must be a boolean", param="ignore_eos")

    enable_thinking, preserve_thinking = parse_chat_template_kwargs(body)
    response_schema = None
    fmt = body.get("response_format")
    if fmt is not None:
        if not isinstance(fmt, dict) or fmt.get("type") not in ("text", "json_object", "json_schema"):
            raise OpenAIProtocolError("invalid response_format", param="response_format", code="unsupported_parameter")
        kind = fmt["type"]
        if set(fmt) != ({"type", "json_schema"} if kind == "json_schema" else {"type"}):
            raise OpenAIProtocolError("unsupported response_format fields", param="response_format", code="unsupported_parameter")
        if kind == "json_object":
            response_schema = {"type": "object"}
        elif kind == "json_schema":
            spec = fmt["json_schema"]
            if (not isinstance(spec, dict) or set(spec) - {"name", "description", "schema", "strict"}
                or not isinstance(spec.get("name"), str) or not spec["name"]
                or not isinstance(spec.get("schema"), dict)
                or ("strict" in spec and not isinstance(spec["strict"], bool))
                or ("description" in spec and not isinstance(spec["description"], str))):
                raise OpenAIProtocolError("invalid json_schema format", param="response_format", code="unsupported_parameter")
            response_schema = spec["schema"]
            from .structured_output import validate_schema
            validate_schema(response_schema)
        if response_schema is not None and (tools or body.get("stop") is not None):
            raise OpenAIProtocolError("structured output does not support tools or stop", param="response_format", code="unsupported_parameter")
    template_kwargs = {key: value for key, value in
                       (body.get("chat_template_kwargs") or {}).items()
                       if key in TRANSLATION_TEMPLATE_KWARGS}
    reserve_answer_tokens = body.get("reserve_answer_tokens")
    if reserve_answer_tokens is not None and not isinstance(reserve_answer_tokens, bool):
        raise OpenAIProtocolError("reserve_answer_tokens must be a boolean", param="reserve_answer_tokens")
    reasoning_budget_tokens = _integer(
        body, "reasoning_budget_tokens", None, low=0, high=(1 << 32) - 1
    )
    answer_reserve_tokens_req = _integer(
        body, "answer_reserve_tokens", None, low=0, high=(1 << 32) - 1
    )
    reasoning_close_mode = parse_reasoning_close_mode(body)
    reasoning_effort, effort_given = parse_reasoning_effort(
        body,
        supported_efforts=supported_efforts,
        default_effort=default_reasoning_effort)
    if effort_given and not enable_thinking:
        raise OpenAIProtocolError(
            "reasoning_effort cannot be combined with "
            "chat_template_kwargs.enable_thinking=false",
            param="reasoning_effort",
        )
    if reasoning_budget_tokens is not None and reasoning_budget_tokens > 0 and not enable_thinking:
        raise OpenAIProtocolError(
            "reasoning_budget_tokens cannot be combined with "
            "chat_template_kwargs.enable_thinking=false",
            param="reasoning_budget_tokens",
        )
    if post_thinking is not None and not enable_thinking:
        raise OpenAIProtocolError(
            "post_thinking cannot be combined with "
            "chat_template_kwargs.enable_thinking=false",
            param="post_thinking",
        )

    return ChatRequest(
        model=model,
        messages=list(messages),
        tools=tools,
        tool_choice=tool_choice,
        forced_tool_name=forced_tool_name,
        stream=stream,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        top_k=top_k,
        seed=seed,
        presence_penalty=presence_penalty,
        presence_penalty_given=presence_penalty_given,
        post_thinking=post_thinking,
        post_thinking_presence_penalty_given=post_thinking_presence_penalty_given,
        stop=parse_stop(body.get("stop")),
        include_usage=include_usage,
        ignore_eos=ignore_eos,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        reserve_answer_tokens=reserve_answer_tokens,
        reasoning_budget_tokens=reasoning_budget_tokens,
        answer_reserve_tokens=answer_reserve_tokens_req,
        reasoning_close_mode=reasoning_close_mode,
        effort_given=effort_given,
        preserve_thinking=preserve_thinking,
        response_schema=response_schema,
        template_kwargs=template_kwargs,
        response_format=fmt,
    )


def content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                text = item["text"]
                if not isinstance(text, str):
                    raise OpenAIProtocolError(
                        "message content part text must be a string",
                        param="messages",
                    )
                parts.append(text)
            else:
                raise OpenAIProtocolError(
                    "only text message content is supported",
                    param="messages",
                )
        return "".join(parts)
    raise OpenAIProtocolError(
        "message content must be a string or an array of text parts",
        param="messages",
    )


def _parse_user_content_impl(
    content: Any,
    *,
    param: str = "messages",
    decode_images: bool = True,
) -> tuple[str | list[dict[str, Any]], list[tuple[str, bytes]]]:
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        images: list[tuple[str, bytes]] = []
        has_images = False
        for item in content:
            if not isinstance(item, dict):
                raise OpenAIProtocolError(
                    "only text and image_url message content are supported",
                    param=param,
                )
            item_type = item.get("type")
            if item_type == "image_url" or (item_type is None and "image_url" in item):
                img_spec = item.get("image_url")
                if isinstance(img_spec, dict):
                    url = img_spec.get("url")
                elif isinstance(img_spec, str):
                    url = img_spec
                else:
                    raise OpenAIProtocolError(
                        "image_url must be an object with a base64 data url",
                        param=param,
                    )
                try:
                    if decode_images:
                        media_type, raw_bytes = parse_data_url_image(url)
                        images.append((media_type, raw_bytes))
                    else:
                        validate_data_url_image_syntax(url)
                except ValueError as exc:
                    raise OpenAIProtocolError(str(exc), param=param) from exc
                has_images = True
                parts.append({"type": "image"})
            elif item_type in ("video", "input_video", "video_url") or (
                item_type is None and "video_url" in item
            ):
                raise OpenAIProtocolError(
                    "video input is not supported",
                    param=param,
                    code="unsupported_parameter",
                )
            elif "text" in item and item_type in (None, "text", "input_text"):
                text = item["text"]
                if not isinstance(text, str):
                    raise OpenAIProtocolError(
                        "message content part text must be a string",
                        param=param,
                    )
                parts.append({"type": "text", "text": text})
            else:
                raise OpenAIProtocolError(
                    "only text and image_url message content are supported",
                    param=param,
                )
        if not has_images:
            return "".join(p["text"] for p in parts), []
        return parts, images
    raise OpenAIProtocolError(
        "message content must be a string or an array of text parts",
        param=param,
    )


def parse_user_content(
    content: Any,
    *,
    param: str = "messages",
    decode_images: bool = True,
) -> tuple[str | list[dict[str, Any]], list[bytes]]:
    """Parse OpenAI user content supporting text/input_text and base64 ``image_url`` parts."""
    normalized, typed_images = _parse_user_content_impl(
        content, param=param, decode_images=decode_images
    )
    return normalized, [raw for _, raw in typed_images]


def _assistant_reasoning(message: dict) -> str | None:
    """Normalize an assistant history reasoning field.

    ``reasoning_content`` is the Shelf wire name. The ``reasoning`` alias
    some clients echo is accepted when both are absent or agree; a conflicting
    pair is rejected instead of silently preferring one.
    """
    primary = message.get("reasoning_content")
    alias = message.get("reasoning")

    for key, value in (("reasoning_content", primary), ("reasoning", alias)):
        if value is not None and not isinstance(value, str):
            raise OpenAIProtocolError(
                f"assistant {key} must be a string",
                param="messages",
            )

    if primary is not None and alias is not None and primary != alias:
        raise OpenAIProtocolError(
            "assistant reasoning_content and reasoning disagree",
            param="messages",
        )

    return primary if primary is not None else alias


def openai_messages_to_hf_multimodal_with_types(
    messages: list[dict],
) -> tuple[list[dict], list[tuple[str, bytes]]]:
    result = []
    system_parts = []
    raw_images: list[tuple[str, bytes]] = []

    tool_names: dict[str, str] = {}

    for message in messages:
        role = message.get("role")

        if not isinstance(role, str) or role not in MESSAGE_ROLES:
            raise OpenAIProtocolError(
                f"unsupported message role: {role!r}",
                param="messages",
            )

        if role == "user":
            user_content, msg_images = _parse_user_content_impl(
                message.get("content"), param="messages", decode_images=True
            )
            raw_images.extend(msg_images)
            result.append({
                "role": "user",
                "content": user_content,
            })
            continue

        content = content_to_text(message.get("content"))

        if role in ("system", "developer"):
            if content:
                system_parts.append(content)
            continue

        if role == "assistant":
            hf = {
                "role": "assistant",
                "content": content,
            }

            reasoning_content = _assistant_reasoning(message)
            if reasoning_content is not None:
                hf["reasoning_content"] = reasoning_content

            calls = _validate_message_tool_calls(message)

            if calls:
                converted = []

                for call in calls:
                    call_id = str(call.get("id") or "")
                    fn = call["function"]
                    name = fn["name"]
                    args = fn.get("arguments", "{}")

                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except json.JSONDecodeError as exc:
                            raise OpenAIProtocolError(
                                f"invalid tool arguments: {exc}",
                                param="messages",
                            ) from exc

                    if not isinstance(args, dict):
                        raise OpenAIProtocolError(
                            "tool call arguments must decode to a JSON object",
                            param="messages",
                        )

                    converted.append({
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args,
                        },
                    })

                    if call_id:
                        tool_names[call_id] = name

                hf["tool_calls"] = converted

            result.append(hf)
            continue

        if role == "tool":
            hf = {
                "role": "tool",
                "content": content,
            }

            call_id = message.get("tool_call_id")
            name = message.get("name")

            if not name and call_id:
                name = tool_names.get(str(call_id))

            if name:
                hf["name"] = str(name)

            result.append(hf)
            continue

        result.append({
            "role": role,
            "content": content,
        })

    if system_parts:
        result.insert(0, {
            "role": "system",
            "content": "\n\n".join(system_parts),
        })

    return result, raw_images


def openai_messages_to_hf_multimodal(messages: list[dict]) -> tuple[list[dict], list[bytes]]:
    hf_messages, typed_images = openai_messages_to_hf_multimodal_with_types(messages)
    return hf_messages, [raw for _, raw in typed_images]


def openai_messages_to_hf(messages: list[dict]) -> list[dict]:
    hf_messages, _ = openai_messages_to_hf_multimodal_with_types(messages)
    return hf_messages


def wire_tool_calls(calls: list[dict]) -> list[dict]:
    result = []

    for index, call in enumerate(calls):
        fn = call["function"]
        arguments = fn["arguments"]
        if not isinstance(arguments, str):
            arguments = json.dumps(
                arguments,
                separators=(",", ":"),
                ensure_ascii=False,
            )

        result.append({
            "id": f"call_{index}",
            "type": "function",
            "function": {
                "name": fn["name"],
                "arguments": arguments,
            },
        })

    return result


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


def encode_chat_completion(request: ChatRequest, result,
                           *, completion_id: str | None = None,
                           created: int | None = None) -> dict:
    message: dict[str, Any] = {"role": "assistant"}
    if result.tool_calls:
        message["content"] = result.content or None
        message["tool_calls"] = wire_tool_calls(result.tool_calls)
    else:
        message["content"] = result.content
    if result.reasoning_content:
        message["reasoning_content"] = result.reasoning_content

    usage: dict[str, Any] = {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.prompt_tokens + result.completion_tokens,
    }
    if result.cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": result.cached_tokens}
    reasoning_tokens = getattr(result, "reasoning_tokens", None)
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}

    return {
        "id": completion_id or new_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()) if created is None else created,
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": usage,
    }


def encode_stream_usage(request: ChatRequest, event,
                        *, completion_id: str, created: int) -> dict | None:
    from .chat_service import StreamDone

    if not request.include_usage:
        return None
    if not isinstance(event, StreamDone):
        return None
    if event.prompt_tokens is None or event.completion_tokens is None:
        return None

    usage: dict[str, Any] = {
        "prompt_tokens": event.prompt_tokens,
        "completion_tokens": event.completion_tokens,
        "total_tokens": event.prompt_tokens + event.completion_tokens,
    }
    if event.cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": event.cached_tokens}
    reasoning_tokens = getattr(event, "reasoning_tokens", None)
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}

    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": request.model,
        "choices": [],
        "usage": usage,
    }


def encode_stream_event(request: ChatRequest, event,
                        *, completion_id: str, created: int) -> dict | None:
    from .chat_service import (
        ContentDelta,
        ReasoningDelta,
        StreamDone,
        ToolCallDelta,
    )

    if isinstance(event, ReasoningDelta):
        if not event.text:
            return None
        delta: dict[str, Any] = {"reasoning_content": event.text}
    elif isinstance(event, ContentDelta):
        if not event.text:
            return None
        delta = {"content": event.text}
    elif isinstance(event, ToolCallDelta):
        entry: dict[str, Any] = {
            "index": event.index,
            "id": event.call_id,
            "type": "function",
            "function": {
                "name": event.name or "",
                "arguments": event.arguments,
            },
        }
        delta = {"tool_calls": [entry]}
    elif isinstance(event, StreamDone):
        return {
            **({"speculative_stats": event.speculative_stats} if event.speculative_stats is not None else {}),
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": event.finish_reason,
                }
            ],
        }
    else:
        return None

    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": None,
            }
        ],
    }
