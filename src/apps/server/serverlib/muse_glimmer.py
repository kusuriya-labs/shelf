"""MuseGlimmer chat-template and OpenAI response codec."""
from __future__ import annotations

import html
import json
import math
import re
from typing import Any, Iterable

MODEL_TYPE = "muse_glimmer"
ARCHITECTURE = "MuseGlimmerForConditionalGeneration"
REASONING_EFFORTS = ("low", "medium", "high", "xhigh")
REASONING_EFFORT_MAP = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
DEFAULT_REASONING_EFFORT = "xhigh"
START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
EOS = "<|end_of_text|>"
ASSISTANT_START = "<|start|>assistant"
FUNCTION_CALLS = "<atem:function_calls>"
USER_CHANNEL_PREFIX = " to=user<|message|>"
EOS_TOKEN_ID = 200001
EOM_TOKEN_ID = 200007
EOT_TOKEN_ID = 200008
IMAGE_TOKEN_ID = 200092
VIDEO_TOKEN_ID = 200091
STOP_TOKEN_IDS = (EOS_TOKEN_ID, EOT_TOKEN_ID)


class ToolParseError(RuntimeError):
    pass


def is_muse_glimmer_config(config: Any) -> bool:
    if not isinstance(config, dict):
        return False
    architectures = config.get("architectures")
    return config.get("model_type") == MODEL_TYPE or (
        isinstance(architectures, list) and ARCHITECTURE in architectures
    )


def is_muse_glimmer_processor(processor: Any) -> bool:
    if getattr(processor, "_shelf_muse_glimmer", False):
        return True
    for target in (processor, getattr(processor, "tokenizer", None)):
        if target is None:
            continue
        if getattr(target, "model_type", None) == MODEL_TYPE:
            return True
        if is_muse_glimmer_config(getattr(target, "config", None)):
            return True
        template = getattr(target, "chat_template", None)
        if isinstance(template, str) and FUNCTION_CALLS in template and "to=self" in template:
            return True
    return False


def reasoning_capability() -> dict[str, Any]:
    return {"thinking": True, "effort": True, "open_token": -1, "close_token": -1,
            "efforts": REASONING_EFFORTS, "default_effort": DEFAULT_REASONING_EFFORT}


def _flatten_ids(ids: Any) -> list[int]:
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(value) for value in ids]


def _tokenizer(processor: Any) -> Any:
    return getattr(processor, "tokenizer", processor)


def encode_text(processor: Any, text: str) -> list[int]:
    return _flatten_ids(_tokenizer(processor).encode(text, add_special_tokens=False))


def prompt_ids(processor: Any, messages: list[dict], tools: list[dict] | None = None,
               enable_thinking: bool = True, reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
               preserve_thinking: bool = True, template_kwargs: dict[str, Any] | None = None,
               *, add_generation_prompt: bool = True) -> list[int]:
    if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORT_MAP:
        raise ValueError(f"Unsupported reasoning_effort: {reasoning_effort}")
    kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": add_generation_prompt}
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if template_kwargs:
        kwargs.update(template_kwargs)
    if kwargs.get("reasoning_effort") not in (None, *REASONING_EFFORT_MAP):
        raise ValueError(f"Unsupported reasoning_effort: {kwargs['reasoning_effort']}")
    kwargs["enable_thinking"] = bool(enable_thinking)
    kwargs["preserve_thinking"] = bool(preserve_thinking)
    if tools is not None:
        kwargs["tools"] = tools
    renderer = getattr(processor, "apply_chat_template", None)
    if not callable(renderer):
        renderer = getattr(_tokenizer(processor), "apply_chat_template", None)
    if not callable(renderer):
        raise TypeError("MuseGlimmer processor has no apply_chat_template method")
    return _flatten_ids(renderer(messages, **kwargs))


def iter_function_tools(tools: Iterable[dict] | None) -> list[tuple[str, dict]]:
    result = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "namespace":
            for member in tool.get("tools") or []:
                function = member.get("function") if isinstance(member, dict) and "function" in member else member
                if isinstance(function, dict) and isinstance(function.get("name"), str):
                    result.append((f"{tool.get('name', '')}.{function['name']}", function))
        elif isinstance(tool.get("function"), dict) and isinstance(tool["function"].get("name"), str):
            result.append((tool["function"]["name"], tool["function"]))
    return result


def forced_tool_prefix(name: str) -> str:
    escaped = html.escape(name, quote=True)
    return f" to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{escaped}\">\n"


def _invalid_json_constant(value: str) -> None:
    raise ValueError(value)


def _parse_value(value: str) -> Any:
    try:
        parsed = json.loads(value, parse_constant=_invalid_json_constant)
        pending = [parsed]
        while pending:
            current = pending.pop()
            if isinstance(current, float) and not math.isfinite(current):
                return value
            if isinstance(current, dict):
                pending.extend(current.values())
            elif isinstance(current, list):
                pending.extend(current)
        return parsed
    except (ValueError, TypeError, RecursionError):
        return value


def _validate_value(value: Any, schema: dict, path: str) -> None:
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise ToolParseError(f"{path} must be an object")
        properties = schema.get("properties") or {}
        if any(key not in value for key in schema.get("required") or []):
            raise ToolParseError(f"{path} is missing a required parameter")
        if schema.get("additionalProperties") is False and set(value) - set(properties):
            raise ToolParseError(f"{path} has an unexpected parameter")
        for key, child in properties.items():
            if key in value:
                _validate_value(value[key], child, f"{path}.{key}")
    elif kind == "array":
        if not isinstance(value, list):
            raise ToolParseError(f"{path} must be an array")
        for index, item in enumerate(value):
            _validate_value(item, schema.get("items") or {}, f"{path}[{index}]")
    elif kind == "string" and not isinstance(value, str):
        raise ToolParseError(f"{path} must be a string")
    elif kind == "boolean" and not isinstance(value, bool):
        raise ToolParseError(f"{path} must be a boolean")
    elif kind == "null" and value is not None:
        raise ToolParseError(f"{path} must be null")
    elif kind in ("number", "integer"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolParseError(f"{path} must be numeric")
        if kind == "integer" and isinstance(value, float) and not value.is_integer():
            raise ToolParseError(f"{path} must be an integer")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolParseError(f"{path} is outside the enum")


def parse_atem(text: str, recipient: str = "") -> list[dict]:
    outer_re = re.compile(r"<atem:function_calls>(?P<body>.*?)</atem:function_calls>", re.DOTALL)
    invoke_re = re.compile(r"<atem:invoke\b[^>]*?\bname=\"(?P<name>[^\"]+)\"[^>]*>(?P<body>.*?)</atem:invoke>", re.DOTALL)
    parameter_re = re.compile(r"<atem:parameter\b[^>]*?\bname=\"(?P<key>[^\"]+)\"[^>]*?>(?P<value>.*?)</atem:parameter>", re.DOTALL)
    matches = list(outer_re.finditer(text))
    if not matches and "<atem:invoke" in text:
        text = f"<atem:function_calls>{text}</atem:function_calls>"
        matches = list(outer_re.finditer(text))
    if not matches:
        raise ToolParseError("ATEM function_calls block is missing")
    calls = []
    position = 0
    for outer in matches:
        if text[position:outer.start()].strip():
            raise ToolParseError("unexpected text around ATEM block")
        position = outer.end()
        invokes = list(invoke_re.finditer(outer.group("body")))
        if not invokes:
            raise ToolParseError("ATEM invoke is missing")
        inner_position = 0
        body = outer.group("body")
        for invoke in invokes:
            if body[inner_position:invoke.start()].strip():
                raise ToolParseError("unexpected text around ATEM invoke")
            inner_position = invoke.end()
            name = html.unescape(invoke.group("name"))
            if recipient and name != recipient:
                raise ToolParseError("tool recipient and invoke name disagree")
            arguments = {}
            parameter_position = 0
            invoke_body = invoke.group("body")
            for parameter in parameter_re.finditer(invoke_body):
                if invoke_body[parameter_position:parameter.start()].strip():
                    raise ToolParseError("unexpected text around ATEM parameter")
                parameter_position = parameter.end()
                key = html.unescape(parameter.group("key"))
                if key in arguments:
                    raise ToolParseError("duplicate ATEM parameter")
                arguments[key] = _parse_value(parameter.group("value"))
            if invoke_body[parameter_position:].strip():
                raise ToolParseError("unexpected text after ATEM parameters")
            calls.append({"type": "function", "function": {"name": name, "arguments": arguments}})
        if body[inner_position:].strip():
            raise ToolParseError("unexpected text after ATEM invoke")
    if text[position:].strip():
        raise ToolParseError("unexpected text after ATEM block")
    return calls


class MuseGlimmerParser:
    def __init__(self, processor: Any, *, tools: list[dict] | None = None,
                 tool_choice: str = "auto", forced_tool_name: str | None = None,
                 enable_thinking: bool = True, parse_tools: bool = True,
                 prefix: str = "", ignore_eos: bool = False):
        self.processor = processor
        self.tools = tools
        self.tool_choice = tool_choice
        self.forced_tool_name = forced_tool_name
        self.enable_thinking = bool(enable_thinking)
        self.parse_tools = bool(parse_tools)
        self.ignore_eos = bool(ignore_eos)
        self.functions = dict(iter_function_tools(tools))
        self.buffer = ""
        self.channel = None
        self.recipient = ""
        self.tool_body = ""
        self.tool_error = None
        self.content_parts = []
        self.commentary_parts = []
        self.reasoning_parts = []
        self.tool_calls = []
        self.ended = False
        self.finalized = False
        self.reasoning_tokens = 0
        if prefix:
            self._feed_text(prefix, emit=False)

    def _decode_token(self, token: int) -> str:
        decoder = getattr(self.processor, "decode", None)
        if not callable(decoder):
            decoder = getattr(_tokenizer(self.processor), "decode", None)
        if callable(decoder):
            try:
                text = decoder([token], skip_special_tokens=False)
            except TypeError:
                text = decoder([token])
            if isinstance(text, str) and text:
                return text
        convert = getattr(_tokenizer(self.processor), "convert_ids_to_tokens", None)
        if callable(convert):
            piece = convert(token)
            if isinstance(piece, str):
                return piece
        return ""

    @staticmethod
    def _marker_hold(text: str, *, final: bool = False) -> int:
        markers = (EOM, EOT, EOS)
        best = 0
        for size in range(1, min(len(text), max(map(len, markers)) - 1) + 1):
            suffix = text[-size:]
            if final and not suffix.startswith("<|"):
                continue
            if any(marker.startswith(suffix) for marker in markers):
                best = size
        return best

    @staticmethod
    def _header_prefix(text: str) -> bool:
        candidates = (" to=", "to=", ASSISTANT_START, FUNCTION_CALLS)
        return any(candidate.startswith(text) for candidate in candidates)

    def _set_channel(self, recipient: str) -> None:
        self.recipient = recipient
        if recipient == "self":
            self.channel = "self"
        elif recipient == "commentary":
            self.channel = "commentary"
        elif recipient == "user":
            self.channel = "user"
        else:
            self.channel = "tool" if self.parse_tools else "user"

    def _advance_header(self, final: bool, events: list, emit: bool) -> bool:
        text = self.buffer
        if not text:
            return False
        if text.startswith(ASSISTANT_START):
            self.buffer = text[len(ASSISTANT_START):]
            return True
        if not final and ASSISTANT_START.startswith(text):
            return False
        if text.startswith(FUNCTION_CALLS) or text.startswith("<atem:invoke"):
            self.channel = "tool" if self.parse_tools else "user"
            self.recipient = ""
            return True
        prefix_length = 4 if text.startswith(" to=") else 3 if text.startswith("to=") else 0
        if prefix_length:
            end = text.find(MESSAGE, prefix_length)
            if end < 0:
                return False
            self.buffer = text[end + len(MESSAGE):]
            self._set_channel(text[prefix_length:end])
            return True
        if not final and self._header_prefix(text):
            return False
        if text.startswith("<") and not final:
            return False
        if final:
            return False
        self._set_channel("user")
        return True

    def _consume_body(self, text: str, events: list, emit: bool) -> None:
        if not text:
            return
        if self.channel == "tool":
            self.tool_body += text
            return
        if self.channel == "self":
            if not self.enable_thinking:
                return
            self.reasoning_parts.append(text)
            if emit:
                events.append({"type": "region_chunk", "field": "reasoning_content", "text": text})
            return
        self.content_parts.append(text)
        if self.channel == "commentary":
            self.commentary_parts.append(text)
        if emit:
            events.append({"type": "region_chunk", "field": "content", "text": text})

    def _validate_call(self, call: dict) -> None:
        function = call["function"]
        name = function["name"]
        if self.tools is not None and name not in self.functions:
            raise ToolParseError(f"unknown tool function: {name}")
        if self.tool_choice in ("required", "named"):
            allowed = set(self.functions)
            if name not in allowed or (self.forced_tool_name and name != self.forced_tool_name):
                raise ToolParseError(f"function is not allowed by tool_choice: {name}")
        if name in self.functions and self.functions[name].get("strict"):
            _validate_value(function["arguments"], self.functions[name].get("parameters") or {}, name)

    def _close_tool(self, events: list, emit: bool) -> None:
        text = self.tool_body
        self.tool_body = ""
        calls = parse_atem(text, self.recipient)
        for call in calls:
            self._validate_call(call)
        for call in calls:
            self.tool_calls.append(call)
            if emit:
                events.append({"type": "region_close", "field": "tool_calls", "value": call})

    def _advance_body(self, final: bool, events: list, emit: bool) -> bool:
        markers = (EOM, EOT, EOS)
        found = [(self.buffer.find(marker), marker) for marker in markers if marker in self.buffer]
        if found:
            position, marker = min(found, key=lambda item: item[0])
            body = self.buffer[:position]
            self.buffer = self.buffer[position + len(marker):]
            self._consume_body(body, events, emit)
            if self.channel == "tool":
                try:
                    self._close_tool(events, emit)
                except ToolParseError as exc:
                    self.tool_error = exc
            if marker == EOM or self.ignore_eos:
                self.channel = None
                self.recipient = ""
            elif marker in (EOT, EOS):
                self.ended = True
                self.channel = None
                self.recipient = ""
            return True
        hold = self._marker_hold(self.buffer, final=final)
        safe_end = len(self.buffer) - hold
        if safe_end == 0:
            return False
        piece = self.buffer[:safe_end]
        self.buffer = self.buffer[safe_end:]
        self._consume_body(piece, events, emit)
        return True

    def _process(self, events: list, *, final: bool, emit: bool) -> None:
        while not self.ended:
            if self.channel is None:
                if not self._advance_header(final, events, emit):
                    break
            elif not self._advance_body(final, events, emit):
                break

    def _feed_text(self, text: str, *, emit: bool = True) -> list[dict]:
        self.buffer += text
        events = []
        self._process(events, final=False, emit=emit)
        return events

    def feed(self, text: str) -> list[dict]:
        if self.finalized:
            raise RuntimeError("MuseGlimmer parser already finalized")
        return self._feed_text(text)

    def _token_is_reasoning(self, previous: str | None, text: str) -> bool:
        if not self.enable_thinking or not text:
            return False
        markers = (EOM, EOT, EOS)
        if previous == "self":
            body = text
            for marker in markers:
                body = body.split(marker, 1)[0]
            return bool(body) and not any(marker.startswith(body) for marker in markers)
        match = re.search(r"to=self<\|message\|>", text)
        if match is None:
            return False
        body = text[match.end():]
        for marker in markers:
            body = body.split(marker, 1)[0]
        return bool(body) and not any(marker.startswith(body) for marker in markers)

    def feed_ids(self, token_ids: Iterable[int]) -> list[dict]:
        if self.finalized:
            raise RuntimeError("MuseGlimmer parser already finalized")
        events = []
        for raw in token_ids:
            token = int(raw)
            text = self._decode_token(token)
            previous = self.channel
            events.extend(self._feed_text(text))
            if self._token_is_reasoning(previous, text):
                self.reasoning_tokens += 1
        return events

    def finalize(self, finish_reason: str = "stop") -> tuple[dict, list[dict]]:
        if self.finalized:
            raise RuntimeError("MuseGlimmer parser already finalized")
        events = []
        if self.ended:
            self.buffer = ""
        self._process(events, final=True, emit=True)
        if self.tool_error is not None and finish_reason != "length":
            raise self.tool_error
        if self.buffer:
            partial = self._marker_hold(self.buffer, final=True) == len(self.buffer)
            structural = FUNCTION_CALLS in self.buffer or ASSISTANT_START in self.buffer or "to=" in self.buffer
            if partial or (structural and self.channel is None):
                if finish_reason != "length":
                    raise ToolParseError("incomplete MuseGlimmer control sequence")
                self.buffer = ""
            elif self.channel is None:
                raw = self.buffer
                self.buffer = ""
                self._set_channel("user")
                self._consume_body(raw, events, True)
        if self.channel == "tool":
            try:
                self._close_tool(events, True)
            except ToolParseError:
                if finish_reason != "length":
                    raise
                self.tool_body = ""
        elif self.channel is not None:
            self.channel = None
        self.finalized = True
        message = {
            "role": "assistant",
            "content": "".join(self.content_parts),
            "commentary_content": "".join(self.commentary_parts),
            "reasoning_content": "".join(self.reasoning_parts),
            "tool_calls": self.tool_calls,
        }
        return message, events


def parse_generation(processor: Any, generated: str | Iterable[int], **kwargs: Any) -> tuple[dict, int, list[dict]]:
    finish_reason = kwargs.pop("finish_reason", "stop")
    parser = MuseGlimmerParser(processor, **kwargs)
    events = parser.feed(generated) if isinstance(generated, str) else parser.feed_ids(generated)
    message, final_events = parser.finalize(finish_reason=finish_reason)
    events.extend(final_events)
    return message, parser.reasoning_tokens, events
