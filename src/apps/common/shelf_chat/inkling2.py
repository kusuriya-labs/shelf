from __future__ import annotations

from codecs import getincrementaldecoder
import copy
import json
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from . import reasoning

INKLING2_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
INKLING2_DEFAULT_REASONING_EFFORT = "low"

TOK_ENDOFTEXT = 199999
TOK_MESSAGE_USER = 200000
TOK_MESSAGE_MODEL = 200001
TOK_MESSAGE_SYSTEM = 200002
TOK_MESSAGE_TOOL = 200003
TOK_CONTENT_TEXT = 200004
TOK_CONTENT_IMAGE = 200005
TOK_EOS = 200006
TOK_CONTENT_THINKING = 200008
TOK_END_MESSAGE = 200010
TOK_CONTENT_TOOL_ERROR = 200022
TOK_CONTENT_XML = 200024
TOK_BOS = 200028
TOK_INVOKE_TOOL_JSON = 200049
TOK_INVOKE_TOOL_TEXT = 200057

TOOL_JSON_OPEN = "<|content_invoke_tool_json|>"
TOOL_END_MARKER = "<|end_message|>"


def _bytes_to_unicode() -> dict[int, str]:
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
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_DECODER: dict[str, int] = {v: k for k, v in _bytes_to_unicode().items()}


def is_inkling2_model_dir(model_dir: str | Path) -> bool:
    model_path = Path(model_dir)
    cfg_path = model_path / "config.json"
    if not cfg_path.is_file() or not (model_path / "tokenizer.json").is_file():
        return False
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("model_type") == "inkling2_loop"


def _make_jinja_env():
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class _GenerationExtension(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body, lineno=lineno)

    def _raise_exception(message: str):
        raise ValueError(str(message))

    def _tojson(value: Any, *, sort_keys: bool = False, separators=None, ensure_ascii: bool = False) -> str:
        return json.dumps(
            value,
            sort_keys=bool(sort_keys),
            separators=separators,
            ensure_ascii=bool(ensure_ascii),
        )

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[_GenerationExtension],
    )
    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = _tojson
    return env


def _normalize_tool_arguments(raw: Any) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {"raw": raw}
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}
    return {"value": raw}


def _normalize_messages(
    messages: list[dict[str, Any]],
    *,
    preserve_thinking: bool,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        item = copy.deepcopy(msg)
        role = item.get("role")
        if role == "developer":
            item["role"] = "system"
            role = "system"
        if role == "assistant":
            if not preserve_thinking:
                item.pop("reasoning_content", None)
                item.pop("reasoning", None)
            elif not item.get("reasoning_content") and item.get("reasoning"):
                item["reasoning_content"] = item.pop("reasoning")
            tool_calls = item.get("tool_calls")
            if isinstance(tool_calls, list):
                norm_calls = []
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    tc_copy = copy.deepcopy(tc)
                    fn = tc_copy.get("function")
                    if isinstance(fn, dict):
                        fn["arguments"] = _normalize_tool_arguments(fn.get("arguments"))
                    norm_calls.append(tc_copy)
                item["tool_calls"] = norm_calls
        out.append(item)
    return out


class Inkling2Tokenizer:
    _shelf_inkling2 = True

    def __init__(self, model_dir: str | Path, *, max_seq_len: int = 0) -> None:
        from tokenizers import Tokenizer

        root = Path(model_dir)
        self._backend = Tokenizer.from_file(str(root / "tokenizer.json"))
        template_path = root / "chat_template.jinja"
        if not template_path.is_file():
            raise ValueError(f"missing chat_template.jinja in {root}")
        env = _make_jinja_env()
        self._template = env.from_string(template_path.read_text(encoding="utf-8"))
        self.model_max_length = int(max_seq_len) if max_seq_len > 0 else 131072
        self.reasoning_efforts = INKLING2_REASONING_EFFORTS
        self.default_reasoning_effort = INKLING2_DEFAULT_REASONING_EFFORT
        self.eos_token_id = TOK_EOS
        self.think_open_id = TOK_CONTENT_THINKING
        self.end_message_id = TOK_END_MESSAGE
        self.text_open_id = TOK_CONTENT_TEXT
        self.message_model_id = TOK_MESSAGE_MODEL
        self.tool_json_open_id = TOK_INVOKE_TOOL_JSON
        self.unk_token_id = None
        added = self._backend.get_added_tokens_decoder()
        self._special_ids: set[int] = {
            int(tid) for tid, tok in added.items() if getattr(tok, "special", False)
        }
        self._special_ids.update({
            TOK_ENDOFTEXT,
            TOK_MESSAGE_USER,
            TOK_MESSAGE_MODEL,
            TOK_MESSAGE_SYSTEM,
            TOK_MESSAGE_TOOL,
            TOK_CONTENT_TEXT,
            TOK_CONTENT_IMAGE,
            TOK_EOS,
            TOK_CONTENT_THINKING,
            TOK_END_MESSAGE,
            TOK_CONTENT_TOOL_ERROR,
            TOK_CONTENT_XML,
            TOK_BOS,
            TOK_INVOKE_TOOL_JSON,
            TOK_INVOKE_TOOL_TEXT,
        })
        self._special_str_to_id: dict[str, int] = {}
        for tid in self._special_ids:
            piece = self._backend.id_to_token(tid)
            if isinstance(piece, str) and piece:
                self._special_str_to_id[piece] = tid

    @classmethod
    def from_dir(cls, model_dir: str | Path, *, max_seq_len: int = 0) -> "Inkling2Tokenizer":
        return cls(model_dir, max_seq_len=max_seq_len)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        if text in self._special_str_to_id:
            return [self._special_str_to_id[text]]
        return [int(t) for t in self._backend.encode(text, add_special_tokens=bool(add_special_tokens)).ids]

    def convert_tokens_to_ids(self, token: str) -> Optional[int]:
        tid = self._backend.token_to_id(token)
        return int(tid) if tid is not None else None

    def token_bytes(self, token_id: int) -> bytes:
        tid = int(token_id)
        if tid in self._special_ids:
            return b""
        piece = self._backend.id_to_token(tid)
        if not piece:
            return b""
        try:
            return bytes(_BYTE_DECODER[ch] for ch in piece)
        except KeyError:
            return piece.encode("utf-8")

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        ids = [int(t) for t in token_ids]
        if not ids:
            return ""
        return self._backend.decode(ids, skip_special_tokens=bool(skip_special_tokens))

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: bool = True,
        **_: Any,
    ) -> list[int] | str:
        if not enable_thinking or reasoning_effort in ("none", "off"):
            effort = "none"
        else:
            effort = self.default_reasoning_effort if reasoning_effort is None else str(reasoning_effort)
            if effort not in self.reasoning_efforts:
                raise ValueError(f"unsupported reasoning_effort: {effort!r}")
        norm_messages = _normalize_messages(messages, preserve_thinking=preserve_thinking)
        rendered = self._template.render(
            messages=norm_messages,
            tools=tools if tools else None,
            reasoning_effort=effort,
        )
        if add_generation_prompt:
            rendered += "<|message_model|>"
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)

    def get_response_parser(self, response_template: Any = None, prefix: str = ""):
        return Inkling2ResponseParser()

    def parse_response(self, text: str, response_template: Any = None, prefix: str = "") -> dict[str, Any]:
        tool_calls, content = parse_inkling2_tool_calls(text)
        return {"role": "assistant", "content": content, "tool_calls": tool_calls}


class Inkling2RegionParser:
    def __init__(self, tokenizer: Inkling2Tokenizer, *, thinking: bool = True) -> None:
        self._tokenizer = tokenizer
        self._thinking = bool(thinking)
        self._state = "header"
        self._header_buf: list[int] = []
        self._r_utf8 = getincrementaldecoder("utf-8")("replace")
        self._a_utf8 = getincrementaldecoder("utf-8")("replace")
        self._r_parts: list[str] = []
        self._a_parts: list[str] = []
        self._reasoning_tokens = 0
        self._answer_tokens = 0
        self._total_tokens = 0
        self._closed = not self._thinking
        self._finalized = False

    @property
    def thinking(self) -> bool:
        return self._thinking

    @property
    def reasoning(self) -> str:
        if len(self._r_parts) > 1:
            self._r_parts = ["".join(self._r_parts)]
        return self._r_parts[0] if self._r_parts else ""

    @property
    def answer(self) -> str:
        if len(self._a_parts) > 1:
            self._a_parts = ["".join(self._a_parts)]
        return self._a_parts[0] if self._a_parts else ""

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def token_count(self) -> int:
        return self._total_tokens

    @property
    def reasoning_tokens(self) -> int:
        return self._reasoning_tokens

    @property
    def answer_tokens(self) -> int:
        return self._answer_tokens

    def text(self, region: str) -> str:
        return self.reasoning if region == reasoning.REASONING else self.answer

    def emitted(self, region: str) -> str:
        return self.text(region)

    def _emit(self, deltas: list[reasoning.RegionDelta], region: str, text: str) -> None:
        if not text:
            return
        if region == reasoning.REASONING:
            self._r_parts.append(text)
        else:
            self._a_parts.append(text)
        if deltas and deltas[-1].region == region:
            deltas[-1] = reasoning.RegionDelta(region=region, text=deltas[-1].text + text)
        else:
            deltas.append(reasoning.RegionDelta(region=region, text=text))

    def _flush_utf8(self, deltas: list[reasoning.RegionDelta], region: str) -> None:
        dec = self._r_utf8 if region == reasoning.REASONING else self._a_utf8
        tail = dec.decode(b"", final=True)
        dec.reset()
        if tail:
            self._emit(deltas, region, tail)

    def feed(self, token_ids: Sequence[int]) -> list[reasoning.RegionDelta]:
        if self._finalized:
            raise RuntimeError("generation region parser already finalized")
        deltas: list[reasoning.RegionDelta] = []
        tok_bytes = self._tokenizer.token_bytes
        for raw_tid in token_ids:
            tid = int(raw_tid)
            self._total_tokens += 1
            if tid in (TOK_EOS, TOK_ENDOFTEXT):
                if self._state == "thinking":
                    self._flush_utf8(deltas, reasoning.REASONING)
                    self._closed = True
                elif self._state == "text":
                    self._flush_utf8(deltas, reasoning.ANSWER)
                elif self._state == "tool_json":
                    self._flush_utf8(deltas, reasoning.ANSWER)
                self._state = "done"
                continue
            if self._state == "done":
                continue
            if self._state == "header":
                if tid == TOK_CONTENT_THINKING:
                    self._header_buf.clear()
                    self._state = "thinking"
                elif tid == TOK_CONTENT_TEXT:
                    self._header_buf.clear()
                    self._closed = True
                    self._state = "text"
                elif tid in (TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT):
                    self._header_buf.clear()
                    self._closed = True
                    self._state = "tool_json"
                    self._emit(deltas, reasoning.ANSWER, TOOL_JSON_OPEN)
                elif tid in (TOK_MESSAGE_MODEL, TOK_END_MESSAGE):
                    self._header_buf.clear()
                else:
                    self._header_buf.append(tid)
                continue
            if self._state == "thinking":
                if tid == TOK_END_MESSAGE:
                    self._flush_utf8(deltas, reasoning.REASONING)
                    self._closed = True
                    self._state = "between"
                elif tid == TOK_CONTENT_TEXT:
                    self._flush_utf8(deltas, reasoning.REASONING)
                    self._closed = True
                    self._state = "text"
                elif tid in (TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT):
                    self._flush_utf8(deltas, reasoning.REASONING)
                    self._closed = True
                    self._state = "tool_json"
                    self._emit(deltas, reasoning.ANSWER, TOOL_JSON_OPEN)
                else:
                    self._reasoning_tokens += 1
                    chunk = self._r_utf8.decode(tok_bytes(tid), final=False)
                    self._emit(deltas, reasoning.REASONING, chunk)
                continue
            if self._state == "text":
                if tid == TOK_END_MESSAGE:
                    self._flush_utf8(deltas, reasoning.ANSWER)
                    self._state = "between"
                elif tid in (TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT):
                    self._flush_utf8(deltas, reasoning.ANSWER)
                    self._state = "tool_json"
                    self._emit(deltas, reasoning.ANSWER, TOOL_JSON_OPEN)
                else:
                    self._answer_tokens += 1
                    chunk = self._a_utf8.decode(tok_bytes(tid), final=False)
                    self._emit(deltas, reasoning.ANSWER, chunk)
                continue
            if self._state == "tool_json":
                if tid == TOK_END_MESSAGE:
                    self._flush_utf8(deltas, reasoning.ANSWER)
                    self._emit(deltas, reasoning.ANSWER, TOOL_END_MARKER)
                    self._state = "between"
                else:
                    self._answer_tokens += 1
                    chunk = self._a_utf8.decode(tok_bytes(tid), final=False)
                    self._emit(deltas, reasoning.ANSWER, chunk)
                continue
            if self._state == "between":
                if tid == TOK_MESSAGE_MODEL:
                    self._header_buf.clear()
                    self._state = "header"
                elif tid == TOK_CONTENT_THINKING:
                    self._header_buf.clear()
                    self._state = "thinking"
                elif tid == TOK_CONTENT_TEXT:
                    self._header_buf.clear()
                    self._closed = True
                    self._state = "text"
                elif tid in (TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT):
                    self._header_buf.clear()
                    self._closed = True
                    self._state = "tool_json"
                    self._emit(deltas, reasoning.ANSWER, TOOL_JSON_OPEN)
                elif tid == TOK_END_MESSAGE:
                    pass
                else:
                    self._header_buf = [tid]
                    self._state = "header"
        return deltas

    def finalize(self) -> list[reasoning.RegionDelta]:
        if self._finalized:
            raise RuntimeError("generation region parser already finalized")
        self._finalized = True
        deltas: list[reasoning.RegionDelta] = []
        if self._state == "header" and self._header_buf:
            raw = b"".join(self._tokenizer.token_bytes(tid) for tid in self._header_buf)
            self._answer_tokens += len(self._header_buf)
            self._header_buf.clear()
            text = self._a_utf8.decode(raw, final=False)
            self._emit(deltas, reasoning.ANSWER, text)
            self._closed = True
        self._flush_utf8(deltas, reasoning.REASONING)
        self._flush_utf8(deltas, reasoning.ANSWER)
        return deltas

    def result(self) -> reasoning.RegionText:
        return reasoning.RegionText(
            reasoning=self.reasoning,
            answer=self.answer,
            closed=self._closed,
            reasoning_tokens=self._reasoning_tokens,
            answer_tokens=self._answer_tokens,
        )


def split_inkling2_generation(
    tokenizer: Inkling2Tokenizer,
    generated_ids: Iterable[int],
    *,
    thinking: bool = True,
) -> reasoning.RegionText:
    parser = Inkling2RegionParser(tokenizer, thinking=thinking)
    parser.feed([int(t) for t in generated_ids])
    parser.finalize()
    return parser.result()


def _parse_single_tool_payload(raw_json: str) -> Optional[dict[str, Any]]:
    payload = raw_json.strip()
    if not payload:
        return None
    try:
        obj = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None
    if "args" in obj:
        raw_args = obj["args"]
    elif "arguments" in obj:
        raw_args = obj["arguments"]
    else:
        raw_args = {}
    args = _normalize_tool_arguments(raw_args)
    return {"type": "function", "function": {"name": name, "arguments": args}}


def strip_inkling2_tool_markup(text: str) -> str:
    if not text or TOOL_JSON_OPEN not in text:
        return text
    out: list[str] = []
    pos = 0
    while True:
        start = text.find(TOOL_JSON_OPEN, pos)
        if start == -1:
            out.append(text[pos:])
            break
        out.append(text[pos:start])
        end = text.find(TOOL_END_MARKER, start + len(TOOL_JSON_OPEN))
        if end == -1:
            break
        pos = end + len(TOOL_END_MARKER)
    return "".join(out).strip()


def parse_inkling2_tool_calls(answer_text: str) -> tuple[list[dict[str, Any]], str]:
    if not answer_text or TOOL_JSON_OPEN not in answer_text:
        return [], answer_text
    tool_calls: list[dict[str, Any]] = []
    content_parts: list[str] = []
    pos = 0
    while True:
        start = answer_text.find(TOOL_JSON_OPEN, pos)
        if start == -1:
            content_parts.append(answer_text[pos:])
            break
        if start > pos:
            content_parts.append(answer_text[pos:start])
        body_start = start + len(TOOL_JSON_OPEN)
        end = answer_text.find(TOOL_END_MARKER, body_start)
        if end == -1:
            raw_body = answer_text[body_start:]
            call = _parse_single_tool_payload(raw_body)
            if call is not None:
                tool_calls.append(call)
            break
        raw_body = answer_text[body_start:end]
        call = _parse_single_tool_payload(raw_body)
        if call is None:
            raise ValueError(f"failed to parse Inkling-2 tool call payload: {raw_body!r}")
        tool_calls.append(call)
        pos = end + len(TOOL_END_MARKER)
    return tool_calls, "".join(content_parts).strip()


class Inkling2ResponseParser:
    def __init__(self) -> None:
        self._in_tool = False
        self._buf = ""
        self._content_parts: list[str] = []
        self._tool_calls: list[dict[str, Any]] = []

    def feed(self, text: str) -> list[dict[str, Any]]:
        if not text:
            return []
        self._buf += text
        events: list[dict[str, Any]] = []
        while self._buf:
            if not self._in_tool:
                idx = self._buf.find(TOOL_JSON_OPEN)
                if idx != -1:
                    if idx > 0:
                        chunk = self._buf[:idx]
                        self._content_parts.append(chunk)
                        events.append({"type": "region_chunk", "field": "content", "text": chunk, "dirty": False})
                    self._buf = self._buf[idx + len(TOOL_JSON_OPEN):]
                    self._in_tool = True
                    continue
                hold = 0
                max_hold = min(len(TOOL_JSON_OPEN) - 1, len(self._buf))
                for size in range(max_hold, 0, -1):
                    if self._buf.endswith(TOOL_JSON_OPEN[:size]):
                        hold = size
                        break
                ready = self._buf[:-hold] if hold else self._buf
                self._buf = self._buf[-hold:] if hold else ""
                if ready:
                    self._content_parts.append(ready)
                    events.append({"type": "region_chunk", "field": "content", "text": ready, "dirty": False})
                break
            end = self._buf.find(TOOL_END_MARKER)
            if end == -1:
                break
            raw_body = self._buf[:end]
            self._buf = self._buf[end + len(TOOL_END_MARKER):]
            self._in_tool = False
            call = _parse_single_tool_payload(raw_body)
            if call is None:
                raise ValueError(f"failed to parse Inkling-2 tool call payload: {raw_body!r}")
            self._tool_calls.append(call)
            events.append({"type": "region_close", "field": "tool_calls", "value": call})
        return events

    def finalize(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        events: list[dict[str, Any]] = []
        if not self._in_tool and self._buf:
            chunk = self._buf
            self._buf = ""
            self._content_parts.append(chunk)
            events.append({"type": "region_chunk", "field": "content", "text": chunk, "dirty": False})
        elif self._in_tool and self._buf.strip():
            raw_body = self._buf
            self._buf = ""
            self._in_tool = False
            call = _parse_single_tool_payload(raw_body)
            if call is not None:
                self._tool_calls.append(call)
                events.append({"type": "region_close", "field": "tool_calls", "value": call})
        message = {
            "role": "assistant",
            "content": "".join(self._content_parts),
            "tool_calls": list(self._tool_calls),
        }
        return message, events
