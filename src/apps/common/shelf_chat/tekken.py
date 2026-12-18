"""Tekken v15 (n4-v6) tokenizer and Mistral 5 Instruct V15 chat codec."""

from __future__ import annotations

import base64
import json
import re
from codecs import getincrementaldecoder
from pathlib import Path
from typing import Any, Optional, Sequence

try:
    import regex as _regex_mod
except ImportError:
    _regex_mod = None

MISTRAL5_REASONING_EFFORTS = ("low", "high", "max")
MISTRAL5_DEFAULT_REASONING_EFFORT = "high"
MISTRAL5_DEFAULT_MIN_P = 0.005
MISTRAL5_DEFAULT_TEMPERATURE = 1.0
MISTRAL5_DEFAULT_TOP_P = 1.0

def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate Tekken JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON number: {value}")


def is_mistral5_model_dir(model_dir: str | Path) -> bool:
    model_path = Path(model_dir)
    for fname in ("params.json", "config.json"):
        p = model_path / fname
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("model_type") == "mistral5":
            return True
        if isinstance(data.get("mistral5_params"), dict):
            data = data["mistral5_params"]
        if not isinstance(data.get("hybrid_layer_pattern"), str):
            continue
        residual = data.get("residual")
        if (
            isinstance(data.get("gdp"), dict)
            and isinstance(residual, dict)
            and isinstance(residual.get("wide_residual"), dict)
        ):
            return True
    return False


def has_tekken_tokenizer(model_dir: str | Path) -> bool:
    return (Path(model_dir) / "tekken.json").is_file()


def _bpe_merge_bytes(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    if not piece:
        return []
    direct = ranks.get(piece)
    if direct is not None:
        return [direct]
    parts = [piece[i:i + 1] for i in range(len(piece))]
    while len(parts) > 1:
        best_rank = None
        best_idx = -1
        for i in range(len(parts) - 1):
            merged = parts[i] + parts[i + 1]
            r = ranks.get(merged)
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_idx = i
        if best_idx < 0:
            break
        parts[best_idx:best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
    out: list[int] = []
    for p in parts:
        r = ranks.get(p)
        if r is not None:
            out.append(r)
        else:
            for b in p:
                out.append(ranks.get(bytes([b]), 0))
    return out


def pixtral_size(h: int, w: int, maximum: int, factor: int) -> tuple[int, int]:
    ratio = max(h, w) / maximum
    if ratio > 1:
        h, w = max(1, round(h / ratio)), max(1, round(w / ratio))
    return ((h - 1) // factor + 1) * factor, ((w - 1) // factor + 1) * factor


def _data_url_grid(item, config):
    from io import BytesIO
    from PIL import Image

    url = item.get("url") if isinstance(item, dict) else item
    if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
        raise ValueError("expected a base64 image data URL")
    raw = base64.b64decode("".join(url.split(";base64,", 1)[1].split()), validate=True)
    patch = config["image_patch_size"]
    with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "WEBP", "GIF", "BMP")) as image:
        h, w = pixtral_size(image.height, image.width, config["max_image_size"],
                             patch * config["spatial_merge_size"])
    return 1, h // patch, w // patch


def expand_image_tokens(ids: Sequence[int], grids: Sequence[tuple[int, int, int]],
                        merge: int) -> list[int]:
    if ids.count(10) != len(grids):
        raise ValueError("image placeholder count mismatch")
    expanded = []
    images = iter(grids)
    for token in ids:
        if token != 10:
            expanded.append(token)
            continue
        t, height, width = next(images)
        if t != 1 or min(height, width, merge) <= 0 or height % merge or width % merge:
            raise ValueError("invalid Pixtral patch grid")
        expanded.extend(([10] * (width // merge) + [12]) * (height // merge))
        expanded[-1] = 13
    return expanded


class TekkenV15Tokenizer:
    """Pure-Python Tekken v15 (n4-v6) byte-level BPE tokenizer and V15 chat template."""

    _shelf_mistral5 = True

    def __init__(self, data: dict[str, Any], *, max_seq_len: int = 0) -> None:
        if not isinstance(data, dict) or not isinstance(data.get("config"), dict):
            raise ValueError("missing Tekken configuration")
        cfg = data["config"]
        self.image_config = data.get("image")
        self.version = cfg.get("version")
        self.num_special_tokens = cfg.get("default_num_special_tokens")
        self.vocab_size = cfg.get("default_vocab_size")
        specials = data.get("special_tokens")
        vocab = data.get("vocab")
        if (self.version != "v15" or type(self.num_special_tokens) is not int
                or type(self.vocab_size) is not int or not isinstance(specials, list)
                or not isinstance(vocab, list) or len(specials) != self.num_special_tokens
                or len(vocab) + len(specials) != self.vocab_size or len(vocab) < 256):
            raise ValueError("invalid Tekken v15 vocabulary sizes")
        self.model_max_length = int(max_seq_len) if max_seq_len > 0 else 1048576
        pattern = cfg.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("missing Tekken pattern")
        if _regex_mod is None:
            raise ImportError("Tekken v15 requires the regex package")
        try:
            self._pattern = _regex_mod.compile(pattern)
        except _regex_mod.error as exc:
            raise ValueError("invalid Tekken pattern") from exc

        self.special_id_to_str: dict[int, str] = {}
        self.special_str_to_id: dict[str, int] = {}
        self.control_ids: set[int] = set()
        for entry in specials:
            if not isinstance(entry, dict):
                raise ValueError("invalid special token")
            rank = entry.get("rank")
            token = entry.get("token_str")
            if (type(rank) is not int or not 0 <= rank < len(specials)
                    or not isinstance(token, str) or not token
                    or type(entry.get("is_control")) is not bool
                    or rank in self.special_id_to_str or token in self.special_str_to_id):
                raise ValueError("invalid or duplicate special token")
            token.encode("utf-8")
            self.special_id_to_str[rank] = token
            self.special_str_to_id[token] = rank
            if entry["is_control"]:
                self.control_ids.add(rank)
        required = {1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]",
                    6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]",
                    9: "[TOOL_CALLS]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]",
                    32: "[ARGS]", 34: "[THINK]", 35: "[/THINK]",
                    36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"}
        if self.image_config:
            required.update({10: "[IMG]", 12: "[IMG_BREAK]", 13: "[IMG_END]"})
            if not {10, 12, 13}.issubset(self.control_ids):
                raise ValueError("invalid Tekken image control tokens")
        if (any(self.special_id_to_str.get(k) != v for k, v in required.items())
                or not {1, 2}.issubset(self.control_ids)):
            raise ValueError("invalid Tekken v15 special token mapping")

        self.bytes_to_rank: dict[bytes, int] = {}
        self.rank_to_bytes = [b""] * len(vocab)
        for entry in vocab:
            if not isinstance(entry, dict) or not isinstance(entry.get("token_bytes"), str):
                raise ValueError("invalid vocabulary entry")
            rank = entry.get("rank")
            raw = base64.b64decode(entry["token_bytes"], validate=True)
            if (type(rank) is not int or not 0 <= rank < len(vocab)
                    or self.rank_to_bytes[rank] or not raw or raw in self.bytes_to_rank):
                raise ValueError("invalid or duplicate vocabulary token")
            self.rank_to_bytes[rank] = raw
            self.bytes_to_rank[raw] = rank
        if any(bytes([b]) not in self.bytes_to_rank for b in range(256)):
            raise ValueError("incomplete byte vocabulary")

        self.model_settings_builder = data.get("model_settings_builder", {})
        if not isinstance(self.model_settings_builder, dict):
            raise ValueError("invalid model_settings_builder")
        re_cfg = self.model_settings_builder.get("reasoning_effort", {})
        if not isinstance(re_cfg, dict):
            raise ValueError("invalid reasoning_effort configuration")
        values = re_cfg.get("values", list(MISTRAL5_REASONING_EFFORTS))
        self.default_reasoning_effort = re_cfg.get("default", MISTRAL5_DEFAULT_REASONING_EFFORT)
        if (not isinstance(values, list) or not values
                or any(v not in MISTRAL5_REASONING_EFFORTS for v in values)
                or self.default_reasoning_effort not in values):
            raise ValueError("invalid reasoning_effort values")
        self.reasoning_efforts = tuple(values)

        self.unk_token_id: int = self.special_str_to_id.get("<unk>", 0)
        self.bos_token_id: int = self.special_str_to_id.get("<s>", 1)
        self.eos_token_id: int = self.special_str_to_id.get("</s>", 2)
        self.pad_token_id: int = self.special_str_to_id.get("<pad>", 11)
        self.inst_open_id: int = self.special_str_to_id.get("[INST]", 3)
        self.inst_close_id: int = self.special_str_to_id.get("[/INST]", 4)
        self.avail_tools_open_id: int = self.special_str_to_id.get("[AVAILABLE_TOOLS]", 5)
        self.avail_tools_close_id: int = self.special_str_to_id.get("[/AVAILABLE_TOOLS]", 6)
        self.tool_results_open_id: int = self.special_str_to_id.get("[TOOL_RESULTS]", 7)
        self.tool_results_close_id: int = self.special_str_to_id.get("[/TOOL_RESULTS]", 8)
        self.tool_calls_id: int = self.special_str_to_id.get("[TOOL_CALLS]", 9)
        self.system_open_id: int = self.special_str_to_id.get("[SYSTEM_PROMPT]", 17)
        self.system_close_id: int = self.special_str_to_id.get("[/SYSTEM_PROMPT]", 18)
        self.args_id: int = self.special_str_to_id.get("[ARGS]", 32)
        self.think_open_id: int = self.special_str_to_id.get("[THINK]", 34)
        self.think_close_id: int = self.special_str_to_id.get("[/THINK]", 35)
        self.settings_open_id: int = self.special_str_to_id.get("[MODEL_SETTINGS]", 36)
        self.settings_close_id: int = self.special_str_to_id.get("[/MODEL_SETTINGS]", 37)

        non_control_specials = sorted(
            (s for s in self.special_str_to_id if s in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]")),
            key=len,
            reverse=True,
        )
        self._inline_special_re = (
            re.compile("|".join(re.escape(s) for s in non_control_specials))
            if non_control_specials
            else None
        )
        self._bpe_cache: dict[bytes, tuple[int, ...]] = {}

    @classmethod
    def from_file(cls, path: str | Path, *, max_seq_len: int = 0) -> "TekkenV15Tokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_json_object,
                          parse_constant=_invalid_constant)
        return cls(data, max_seq_len=max_seq_len)

    @classmethod
    def from_dir(cls, model_dir: str | Path, *, max_seq_len: int = 0) -> "TekkenV15Tokenizer":
        return cls.from_file(Path(model_dir) / "tekken.json", max_seq_len=max_seq_len)

    def _encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        offset = self.num_special_tokens
        end = 0
        for match in self._pattern.finditer(text):
            if match.start() != end or match.end() <= end:
                raise ValueError("Tekken pattern skipped text")
            end = match.end()
            piece = match.group(0).encode("utf-8")
            cached = self._bpe_cache.get(piece)
            if cached is None:
                merged = tuple(offset + r for r in _bpe_merge_bytes(piece, self.bytes_to_rank))
                if len(self._bpe_cache) < 65536:
                    self._bpe_cache[piece] = merged
                cached = merged
            out.extend(cached)
        if end != len(text):
            raise ValueError("Tekken pattern skipped text")
        return out

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return [self.bos_token_id] if add_special_tokens else []
        if text in self.special_str_to_id:
            tok = self.special_str_to_id[text]
            return [self.bos_token_id, tok] if add_special_tokens else [tok]
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        if self._inline_special_re is None:
            ids.extend(self._encode_plain(text))
            return ids
        pos = 0
        for m in self._inline_special_re.finditer(text):
            if m.start() > pos:
                ids.extend(self._encode_plain(text[pos:m.start()]))
            ids.append(self.special_str_to_id[m.group(0)])
            pos = m.end()
        if pos < len(text):
            ids.extend(self._encode_plain(text[pos:]))
        return ids

    def grammar_tokenizer_info(self, xgr, vocab_size: int):
        if vocab_size != self.vocab_size:
            raise ValueError("Tekken and model vocabulary sizes differ")
        raw = [b""] * self.num_special_tokens + self.rank_to_bytes
        for token in (self.tool_calls_id, self.args_id):
            raw[token] = self.token_bytes(token)
        return xgr.TokenizerInfo(raw, vocab_type=xgr.VocabType.RAW, vocab_size=vocab_size,
                                 stop_token_ids=[self.eos_token_id])

    def tool_grammar(self, tools, choice, forced_name):
        alternatives = []
        for tool in tools:
            fn = tool["function"]
            if forced_name is not None and fn["name"] != forced_name:
                continue
            schema = fn["parameters"] if fn.get("strict") else {"type": "object", "additionalProperties": True}
            alternatives.append({"type": "sequence", "elements": [
                {"type": "const_string", "value": fn["name"]},
                {"type": "token", "token": self.args_id},
                {"type": "json_schema", "json_schema": schema},
            ]})
        if not alternatives:
            raise ValueError("no matching tool")
        body = alternatives[0] if len(alternatives) == 1 else {"type": "or", "elements": alternatives}
        if choice == "auto":
            fmt = {"type": "token_dispatch", "rules": [[self.tool_calls_id, body]], "loop": False,
                   "exclude_tokens": [i for i in range(self.num_special_tokens)
                                      if i not in (self.tool_calls_id, self.eos_token_id)]}
        else:
            fmt = {"type": "sequence", "elements": [{"type": "token", "token": self.tool_calls_id}, body]}
        return {"type": "structural_tag", "format": fmt}

    def token_bytes(self, token_id: int) -> bytes:
        tid = int(token_id)
        if tid < self.num_special_tokens:
            if tid in self.control_ids and tid not in (self.tool_calls_id, self.args_id):
                return b""
            s = self.special_id_to_str.get(tid, "")
            return s.encode("utf-8")
        rank = tid - self.num_special_tokens
        if 0 <= rank < len(self.rank_to_bytes):
            return self.rank_to_bytes[rank]
        return b""

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        buf = bytearray()
        for tid_raw in token_ids:
            tid = int(tid_raw)
            if tid < self.num_special_tokens:
                if skip_special_tokens and tid in self.control_ids and tid not in (self.tool_calls_id, self.args_id):
                    continue
                if skip_special_tokens and tid in (self.think_open_id, self.think_close_id):
                    continue
                s = self.special_id_to_str.get(tid, "")
                buf.extend(s.encode("utf-8"))
            else:
                rank = tid - self.num_special_tokens
                if 0 <= rank < len(self.rank_to_bytes):
                    buf.extend(self.rank_to_bytes[rank])
        return buf.decode("utf-8", errors="replace")

    def get_response_parser(self, response_template=None, prefix: str = "", *,
                            thinking: bool = False, parse_tools: bool = True,
                            ignore_eos: bool = False):
        return _Mistral5ResponseParser(self, prefix, thinking, parse_tools, ignore_eos)

    def parse_response(self, response, response_template=None, prefix: str = "", **kwargs):
        parser = self.get_response_parser(response_template, prefix, **kwargs)
        if isinstance(response, str):
            parser.feed(response)
        else:
            parser.feed_ids(response)
        return parser.finalize()[0]

    def _encode_settings(self, reasoning_effort: Optional[str]) -> list[int]:
        if reasoning_effort is None or reasoning_effort == "off":
            return []
        if reasoning_effort not in self.reasoning_efforts:
            raise ValueError(
                f"reasoning_effort={reasoning_effort!r} is not supported; "
                f"expected one of {self.reasoning_efforts}"
            )
        payload = json.dumps({"reasoning_effort": reasoning_effort}, ensure_ascii=False)
        return [
            self.settings_open_id,
            *self._encode_plain(payload),
            self.settings_close_id,
        ]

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
        image_grids: Optional[Sequence[tuple[int, int, int]]] = None,
        **_: Any,
    ) -> list[int] | str:
        effort: Optional[str] = None
        if enable_thinking:
            effort = reasoning_effort if reasoning_effort is not None else self.default_reasoning_effort
            if effort == "medium":
                effort = "high"
            elif effort == "xhigh":
                effort = "max"
            if effort not in self.reasoning_efforts:
                raise ValueError(f"unsupported reasoning_effort: {effort!r}")

        tokens: list[int] = [self.bos_token_id]
        system_chunks: list[str] = []
        body_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "system":
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = "".join(
                        p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                    )
                if content:
                    system_chunks.append(str(content))
            else:
                body_messages.append(msg)

        if system_chunks:
            tokens.append(self.system_open_id)
            tokens.extend(self._encode_plain("\n\n".join(system_chunks)))
            tokens.append(self.system_close_id)

        url_grids = []
        first_user_seen = False
        for msg in body_messages:
            role = msg.get("role")
            content = msg.get("content")
            if isinstance(content, list):
                text = "".join(
                    p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                )
            else:
                text = "" if content is None else str(content)

            if role == "user":
                if not first_user_seen:
                    first_user_seen = True
                    if tools:
                        tokens.append(self.avail_tools_open_id)
                        tokens.extend(self._encode_plain(json.dumps(tools, ensure_ascii=False)))
                        tokens.append(self.avail_tools_close_id)
                    if effort is not None:
                        tokens.extend(self._encode_settings(effort))
                tokens.append(self.inst_open_id)
                if isinstance(content, list) and any(p.get("type") in ("image", "image_url") for p in content):
                    if not self.image_config:
                        raise ValueError("Tekken has no image configuration")
                    if content[-1].get("type") in ("image", "image_url") and all(
                            p.get("type") == "text" for p in content[:-1]):
                        content = [content[-1], *content[:-1]]
                    for part in content:
                        if part.get("type") in ("image", "image_url"):
                            if part.get("type") == "image_url" and image_grids is None:
                                url_grids.append(_data_url_grid(part.get("image_url"), self.image_config))
                            tokens.append(10)
                        elif part.get("type") == "text":
                            tokens.extend(self._encode_plain(part["text"]))
                        else:
                            raise ValueError("unsupported Tekken content part")
                else:
                    tokens.extend(self._encode_plain(text))
                tokens.append(self.inst_close_id)
            elif role == "assistant":
                reasoning_text = msg.get("reasoning_content") or msg.get("reasoning")
                if reasoning_text and preserve_thinking:
                    tokens.append(self.think_open_id)
                    tokens.extend(self._encode_plain(str(reasoning_text)))
                    tokens.append(self.think_close_id)
                if text:
                    tokens.extend(self._encode_plain(text))
                for call in msg.get("tool_calls") or []:
                    fn = call.get("function") or {}
                    name = str(fn.get("name") or "")
                    args = fn.get("arguments")
                    if not isinstance(args, str):
                        args = json.dumps(args or {}, ensure_ascii=False)
                    tokens.append(self.tool_calls_id)
                    tokens.extend(self._encode_plain(name))
                    tokens.append(self.args_id)
                    tokens.extend(self._encode_plain(args))
                tokens.append(self.eos_token_id)
            elif role == "tool":
                tokens.append(self.tool_results_open_id)
                tokens.extend(self._encode_plain(text))
                tokens.append(self.tool_results_close_id)

        if add_generation_prompt:
            if enable_thinking:
                tokens.append(self.think_open_id)
            else:
                tokens.append(self.think_open_id)
                tokens.append(self.think_close_id)

        if image_grids is not None or url_grids:
            if not self.image_config:
                raise ValueError("Tekken has no image configuration")
            tokens = expand_image_tokens(tokens, image_grids if image_grids is not None else url_grids,
                                         self.image_config["spatial_merge_size"])
        if tokenize:
            return tokens
        return self.decode(tokens, skip_special_tokens=False)


_TOOL_HEADER = re.compile(r"\[TOOL_CALLS\]\s*([^\s\[\]]+)\s*(\[ARGS\])\s*")
_TEXT_MARKERS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>")
_TEXT_MARKER_RE = re.compile("|".join(map(re.escape, _TEXT_MARKERS)))
_TEXT_PREFIXES = {tag[:n] for tag in _TEXT_MARKERS for n in range(1, len(tag))}


def _parse_tool_section(text: str, special_offsets: Optional[set[int]]) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder(parse_constant=_invalid_constant)
    calls = []
    pos = 0
    while pos < len(text):
        header = _TOOL_HEADER.match(text, pos)
        if header is None or (special_offsets is not None and
                              (pos not in special_offsets or header.start(2) not in special_offsets)):
            return []
        try:
            args, pos = decoder.raw_decode(text, header.end())
            if not isinstance(args, dict):
                return []
            json.dumps(args, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, RecursionError):
            return []
        calls.append({"type": "function", "function": {"name": header[1], "arguments": args}})
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return calls


class _Mistral5ResponseParser:
    def __init__(self, tokenizer: TekkenV15Tokenizer, prefix: str, thinking: bool,
                 parse_tools: bool, ignore_eos: bool):
        self._tok = tokenizer
        self._thinking = thinking
        self._parse_tools = parse_tools
        self._ignore_eos = ignore_eos
        self._ended = False
        self._decoder = getincrementaldecoder("utf-8")("replace")
        self._pending = ""
        self._text_eos_offset = None
        self._parts = {"content": [], "reasoning_content": []}
        self._tools: list[str] = []
        self._tool_size = 0
        self._special_offsets: set[int] = set()
        self.reasoning_tokens = 0
        if prefix:
            self.feed_ids(tokenizer.encode(prefix))

    def _consume(self, text: str, marker: bool, events: list) -> None:
        if not text or self._ended:
            return
        if marker and text == "</s>":
            self._ended = not self._ignore_eos
            return
        if self._tools or (marker and text == "[TOOL_CALLS]" and self._parse_tools
                           and not self._thinking):
            if marker:
                self._special_offsets.add(self._tool_size)
            self._tools.append(text)
            self._tool_size += len(text)
            return
        if marker and text in ("[THINK]", "[/THINK]"):
            self._thinking = text == "[THINK]"
            return
        field = "reasoning_content" if self._thinking else "content"
        self._parts[field].append(text)
        events.append({"type": "region_chunk", "field": field, "text": text})

    def feed_ids(self, token_ids: Sequence[int]) -> list[dict[str, Any]]:
        events = []
        tok = self._tok
        raw = bytearray()
        for token in token_ids:
            if self._ended:
                break
            token = int(token)
            if token in (tok.think_open_id, tok.think_close_id, tok.tool_calls_id,
                         tok.args_id, tok.eos_token_id):
                self._consume(self._decoder.decode(raw, final=True), False, events)
                raw.clear()
                self._decoder.reset()
                self._consume(tok.special_id_to_str[token], True, events)
            else:
                raw.extend(tok.token_bytes(token))
            if self._thinking and not self._ended and token != tok.think_open_id:
                self.reasoning_tokens += 1
        self._consume(self._decoder.decode(raw), False, events)
        return events

    def feed(self, text: str) -> list[dict[str, Any]]:
        events = []
        text = self._pending + text
        pos = 0
        for match in _TEXT_MARKER_RE.finditer(text):
            self._consume(text[pos:match.start()], False, events)
            if self._tools and match[0] == "</s>":
                self._text_eos_offset = self._tool_size
                self._consume(match[0], False, events)
            else:
                self._consume(match[0], True, events)
            pos = match.end()
        tail = text[pos:]
        start = max(tail.rfind("["), tail.rfind("<"))
        if start >= 0 and tail[start:] in _TEXT_PREFIXES:
            tail, self._pending = tail[:start], tail[start:]
        else:
            self._pending = ""
        self._consume(tail, False, events)
        return events

    def finalize(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        events = []
        self._consume(self._decoder.decode(b"", final=True) + self._pending, False, events)
        raw = "".join(self._tools)
        if self._text_eos_offset is not None and raw[self._text_eos_offset:].strip() == "</s>":
            raw = raw[:self._text_eos_offset]
        calls = _parse_tool_section(raw, self._special_offsets)
        if raw and not calls:
            self._parts["content"].append(raw)
            events.append({"type": "region_chunk", "field": "content", "text": raw})
        return {
            "role": "assistant",
            "content": "".join(self._parts["content"]),
            "reasoning_content": "".join(self._parts["reasoning_content"]),
            "tool_calls": calls,
        }, events


def parse_mistral5_tool_calls(answer_text: str) -> tuple[list[dict[str, Any]], str]:
    pos = answer_text.find("[TOOL_CALLS]")
    if pos < 0:
        return [], answer_text
    calls = _parse_tool_section(answer_text[pos:], None)
    return (calls, answer_text[:pos].strip()) if calls else ([], answer_text)
