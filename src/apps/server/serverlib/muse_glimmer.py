"""MuseGlimmer chat-template and OpenAI response codec."""
from __future__ import annotations

import codecs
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
CONTROL_TOKEN_IDS = range(200000, 202048)
_CONTROL = (
    r"<\|(?:begin_of_text|end_of_text|eom|eot|start|message|finetune_right_pad|image_start|image_end|vid_start"
    r"|vid_end|vid_frame_separator|image|video|patch|reserved_special_token_\d+)\|>"
)
_CONTROL_RE = re.compile(f"({_CONTROL})")
_WRITTEN_CONTROL_RE = re.compile(f"(?<=<)(?={_CONTROL[1:]})")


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


def _bytelevel_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTELEVEL_MAP = _bytelevel_unicode_to_byte()


def _build_token_byte_decoder(processor: Any):
    tokenizer = _tokenizer(processor)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not callable(getattr(backend, "id_to_token", None)):
        return None
    try:
        from tokenizers.decoders import ByteLevel
    except ImportError:
        return None
    if type(getattr(backend, "decoder", None)) is not ByteLevel:
        return None
    added = (
        backend.get_added_tokens_decoder()
        if callable(getattr(backend, "get_added_tokens_decoder", None))
        else {}
    )
    special_ids = {
        int(token_id) for token_id, info in added.items() if getattr(info, "special", False)
    }

    def token_info(token: int) -> tuple[bool, bytes]:
        piece = backend.id_to_token(token)
        if not isinstance(piece, str):
            return False, b""
        if token in special_ids or (token in added and bool(_CONTROL_RE.fullmatch(piece))):
            return True, piece.encode("utf-8")
        if token in added:
            return False, piece.encode("utf-8")
        try:
            return False, bytes(_BYTELEVEL_MAP[char] for char in piece)
        except KeyError:
            return False, piece.encode("utf-8")

    return token_info


def encode_text(processor: Any, text: str) -> list[int]:
    return _flatten_ids(_tokenizer(processor).encode(text, add_special_tokens=False))


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _mark(value: Any, mark: str) -> Any:
    if isinstance(value, str):
        return value.replace("<", "<" + mark)
    if isinstance(value, dict):
        return {_mark(key, mark): _mark(item, mark) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mark(item, mark) for item in value]
    return value


def _restore_marked(text: str, mark: str) -> str:
    return (
        text.replace("<" + mark, "<")
        .replace("\\u003c" + mark, "\\u003c")
        .replace("&lt;" + mark, "&lt;")
    )


def _encode_rendered(processor: Any, rendered: str, mark: str, *, strict_restore: bool = True) -> list[int]:
    ids = []
    for index, piece in enumerate(_CONTROL_RE.split(rendered)):
        if index % 2:
            ids += encode_text(processor, piece)
            continue
        restored = _restore_marked(piece, mark) if strict_restore else piece.replace(mark, "")
        for text in _WRITTEN_CONTROL_RE.split(restored):
            if text:
                ids += encode_text(processor, text)
    return ids


def prompt_ids(processor: Any, messages: list[dict], tools: list[dict] | None = None,
               enable_thinking: bool = True, reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
               preserve_thinking: bool = True, template_kwargs: dict[str, Any] | None = None,
               *, add_generation_prompt: bool = True) -> list[int]:
    if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORT_MAP:
        raise ValueError(f"Unsupported reasoning_effort: {reasoning_effort}")
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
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
    orig_kwargs = dict(kwargs)
    texts = list(_strings([messages, kwargs]))
    number = 0
    rendered = ""
    mark = ""
    for _ in range(4):
        while any(f"__shelf_lt_{number}__" in text for text in texts):
            number += 1
        mark = f"__shelf_lt_{number}__"
        render_kwargs = dict(kwargs)
        for key in ("tools", "response_format"):
            if render_kwargs.get(key) is not None:
                render_kwargs[key] = _mark(render_kwargs[key], mark)
        rendered = renderer(_mark(messages, mark), **render_kwargs)
        if not isinstance(rendered, str):
            return _flatten_ids(renderer(messages, **orig_kwargs))
        if mark not in _restore_marked(rendered, mark):
            return _encode_rendered(processor, rendered, mark, strict_restore=True)
        number += 1
    return _encode_rendered(processor, rendered, mark, strict_restore=False)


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


def _declared_types(schema: Any, depth: int = 0) -> set[str]:
    if depth >= 16 or not isinstance(schema, dict):
        return set()
    kind = schema.get("type")
    if kind is not None:
        kinds = {item for item in (kind if isinstance(kind, list) else [kind]) if isinstance(item, str)}
    else:
        options = schema.get("anyOf") or schema.get("oneOf")
        found = [_declared_types(option, depth + 1) for option in options] if isinstance(options, list) else []
        kinds = set().union(*found) if found and all(found) else set()
    return kinds | {"null"} if kinds and schema.get("nullable") is True else kinds


def _parse_argument(text: str, schema: Any) -> Any:
    kinds = _declared_types(schema)
    if kinds - {"null"} != {"string"}:
        return _parse_value(text)
    return None if text == "null" and "null" in kinds else text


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


def parse_atem(text: str, recipient: str = "", functions: dict[str, dict] | None = None) -> list[dict]:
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
            fn_spec = (functions or {}).get(name)
            params = fn_spec.get("parameters") if isinstance(fn_spec, dict) else None
            raw_props = params.get("properties") if isinstance(params, dict) else None
            properties = raw_props if isinstance(raw_props, dict) else {}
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
                arguments[key] = _parse_argument(parameter.group("value"), properties.get(key))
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
        self._saw_channel = False
        self._token_bytes = _build_token_byte_decoder(processor)
        self._utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        self._pending_start = False
        self._extra_special_ids = self._collect_special_ids(processor)
        if prefix:
            self._feed_text(prefix, emit=False)

    @staticmethod
    def _collect_special_ids(processor: Any) -> set[int]:
        ids: set[int] = set()
        for target in (processor, _tokenizer(processor)):
            raw = getattr(target, "all_special_ids", None)
            if isinstance(raw, (list, tuple, set)):
                for item in raw:
                    if isinstance(item, int):
                        ids.add(item)
        return ids

    def _is_control_token_id(self, token: int) -> bool:
        return token in CONTROL_TOKEN_IDS or token in self._extra_special_ids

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
    def _header_prefix(text: str, *, allow_control: bool = True, allow_start: bool = True) -> bool:
        candidates = ["to=", FUNCTION_CALLS, "<atem:invoke"]
        if allow_start:
            candidates.append(ASSISTANT_START)
        if allow_control:
            candidates.extend((EOM, EOT, EOS))
        return any(candidate.startswith(text) for candidate in candidates)

    def _set_channel(self, recipient: str) -> None:
        self._saw_channel = True
        self._pending_start = False
        self.recipient = recipient
        if recipient == "self":
            self.channel = "self"
        elif recipient == "commentary":
            self.channel = "commentary"
        elif recipient == "user":
            self.channel = "user"
        else:
            self.channel = "tool" if self.parse_tools else "user"

    def _advance_header(self, final: bool, events: list, emit: bool,
                        *, allow_control: bool = True) -> bool:
        text = self.buffer
        if not text:
            return False
        stripped = text.lstrip(" \t\r\n")
        if not stripped:
            if final:
                self.buffer = ""
            return False
        if allow_control:
            if stripped.startswith(EOM):
                self.buffer = stripped[len(EOM):]
                self._pending_start = False
                return True
            if stripped.startswith(EOT) or stripped.startswith(EOS):
                marker = EOT if stripped.startswith(EOT) else EOS
                self.buffer = stripped[len(marker):]
                self._pending_start = False
                if not self.ignore_eos:
                    self.ended = True
                return True
        allow_start = allow_control or self._pending_start
        if allow_start and stripped.startswith(ASSISTANT_START):
            self.buffer = stripped[len(ASSISTANT_START):]
            self._pending_start = False
            return True
        if allow_start and not final and ASSISTANT_START.startswith(stripped):
            return False
        if stripped.startswith(FUNCTION_CALLS) or stripped.startswith("<atem:invoke"):
            self.buffer = stripped
            self._saw_channel = True
            self._pending_start = False
            self.channel = "tool" if self.parse_tools else "user"
            self.recipient = ""
            return True
        if stripped.startswith("to="):
            if allow_control:
                end = stripped.find(MESSAGE, 3)
                if end >= 0:
                    self.buffer = stripped[end + len(MESSAGE):]
                    self._set_channel(stripped[3:end])
                    return True
            nl = min((pos for pos in (stripped.find("\n", 3), stripped.find("\r", 3)) if pos >= 0), default=-1)
            if nl >= 0:
                self._set_channel("user")
                return True
            return False
        if not final and self._header_prefix(stripped, allow_control=allow_control, allow_start=allow_start):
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
        calls = parse_atem(text, self.recipient, self.functions)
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
                self._close_tool(events, emit)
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

    def _feed_plain(self, text: str, *, emit: bool = True) -> list[dict]:
        if not text:
            return []
        events: list[dict] = []
        if self.channel is not None:
            piece = self.buffer + text if self.buffer else text
            self.buffer = ""
            self._consume_body(piece, events, emit)
            return events
        self.buffer += text
        while not self.ended and self.channel is None:
            if not self._advance_header(False, events, emit, allow_control=False):
                break
        if not self.ended and self.channel is not None and self.buffer:
            piece = self.buffer
            self.buffer = ""
            self._consume_body(piece, events, emit)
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
            return bool(body) and body not in markers
        match = re.search(r"to=self<\|message\|>", text)
        if match is None:
            return False
        body = text[match.end():]
        for marker in markers:
            body = body.split(marker, 1)[0]
        return bool(body) and body not in markers

    def feed_ids(self, token_ids: Iterable[int]) -> list[dict]:
        if self.finalized:
            raise RuntimeError("MuseGlimmer parser already finalized")
        events = []
        for raw in token_ids:
            if self.ended:
                break
            token = int(raw)
            previous = self.channel
            if self._token_bytes is not None:
                is_special, payload = self._token_bytes(token)
                if is_special:
                    flushed = self._utf8.decode(b"", final=True)
                    self._utf8.reset()
                    if flushed:
                        events.extend(self._feed_plain(flushed))
                    special_text = payload.decode("utf-8", "replace")
                    if not self.ended and self.channel is None and special_text == START:
                        self._pending_start = True
                    events.extend(self._feed_text(special_text))
                else:
                    text = self._utf8.decode(payload, final=False)
                    if text:
                        events.extend(self._feed_plain(text))
                    if self.enable_thinking and previous == "self" and bool(payload):
                        self.reasoning_tokens += 1
            else:
                text = self._decode_token(token)
                if self._is_control_token_id(token):
                    if self.channel is None and text == START:
                        self._pending_start = True
                    events.extend(self._feed_text(text))
                else:
                    if text:
                        events.extend(self._feed_plain(text))
                    if self.enable_thinking and previous == "self" and bool(text):
                        self.reasoning_tokens += 1
                    elif self._token_is_reasoning(previous, text):
                        self.reasoning_tokens += 1
        return events

    def finalize(self, finish_reason: str = "stop") -> tuple[dict, list[dict]]:
        if self.finalized:
            raise RuntimeError("MuseGlimmer parser already finalized")
        events = []
        if self._token_bytes is not None and not self.ended:
            flushed = self._utf8.decode(b"", final=True)
            self._utf8.reset()
            if flushed:
                self.buffer += flushed
        if self.ended:
            self.buffer = ""
        self._process(events, final=True, emit=True)
        if self.tool_error is not None and finish_reason != "length":
            raise self.tool_error
        if self.buffer:
            partial = self._marker_hold(self.buffer, final=True) == len(self.buffer)
            structural = (
                FUNCTION_CALLS in self.buffer
                or "<atem:invoke" in self.buffer
                or ASSISTANT_START in self.buffer
                or "to=" in self.buffer
            )
            if partial or (structural and self.channel is None):
                if finish_reason != "length":
                    raise ToolParseError("incomplete MuseGlimmer control sequence")
                self.buffer = ""
            elif self.channel is None:
                raw = self.buffer
                self.buffer = ""
                if not (self._saw_channel and not raw.strip()):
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
