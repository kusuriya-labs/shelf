from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/apps/server"))
sys.path.insert(0, str(ROOT / "src/apps/common"))

from shelf_chat import codec, reasoning
from serverlib.chat_service import (
    ChatService,
    ChatServiceError,
    ContentDelta,
    ReasoningDelta,
    StreamDone,
    ToolCallDelta,
    _complete_tool_text,
)
from serverlib.openai_protocol import OpenAIProtocolError, parse_chat_request
from serverlib.structured_output import parse_qwen_strict_arguments

TAG_OPEN_THINK = 248068
TAG_CLOSE_THINK = 248069
TAG_TOOL_OPEN = 248058
TAG_TOOL_CLOSE = 248059
TAG_IM_END = 248046
FRAG_CLOSE_1 = 248100
FRAG_CLOSE_2 = 248101
FRAG_CLOSE_3 = 248102


class _SyntheticToolResponseParser:
    _CALL_RE = re.compile(
        r"<tool_call>\s*<function=(?P<name>[^>\s]+)>(?P<body>.*?)</tool_call>",
        re.DOTALL,
    )
    _PARAM_RE = re.compile(
        r"<parameter=(?P<key>[^>\s]+)>\s*(?P<value>.*?)\s*</parameter>",
        re.DOTALL,
    )

    def __init__(self) -> None:
        self._buf = ""
        self._emitted_content = 0
        self._emitted_calls = 0

    @classmethod
    def parse_full(cls, text: str) -> dict:
        content_parts: list[str] = []
        calls: list[dict] = []
        pos = 0
        for m in cls._CALL_RE.finditer(text):
            if m.start() > pos:
                content_parts.append(text[pos:m.start()])
            body = m.group("body")
            if "</function>" not in body:
                raise ValueError("missing </function> inside tool call")
            inner = body.split("</function>", 1)[0]
            args: dict = {}
            for pm in cls._PARAM_RE.finditer(inner):
                key = pm.group("key")
                raw = pm.group("value")
                try:
                    val = json.loads(raw)
                except Exception:
                    val = raw
                args[key] = val
            calls.append(
                {
                    "type": "function",
                    "function": {"name": m.group("name"), "arguments": args},
                }
            )
            pos = m.end()
        if pos < len(text):
            content_parts.append(text[pos:])
        return {"role": "assistant", "content": "".join(content_parts), "tool_calls": calls}

    def feed(self, text: str) -> list[dict]:
        self._buf += text
        events: list[dict] = []
        if "<tool_call>" not in self._buf:
            safe_len = len(self._buf)
            marker = "<tool_call>"
            for size in range(len(marker) - 1, 0, -1):
                if self._buf.endswith(marker[:size]):
                    safe_len -= size
                    break
            if safe_len > self._emitted_content:
                chunk = self._buf[self._emitted_content:safe_len]
                self._emitted_content = safe_len
                events.append({"type": "region_chunk", "field": "content", "text": chunk})
            return events
        first_call = self._buf.find("<tool_call>")
        if first_call > self._emitted_content:
            chunk = self._buf[self._emitted_content:first_call]
            self._emitted_content = first_call
            events.append({"type": "region_chunk", "field": "content", "text": chunk})
        parsed = self.parse_full(self._buf)
        calls = parsed["tool_calls"]
        while self._emitted_calls < len(calls):
            events.append(
                {
                    "type": "region_close",
                    "field": "tool_calls",
                    "value": calls[self._emitted_calls],
                }
            )
            self._emitted_calls += 1
        return events

    def finalize(self) -> tuple[dict, list[dict]]:
        parsed = self.parse_full(self._buf)
        return parsed, []


class _SyntheticByteProcessor:
    def __init__(
        self,
        *,
        strip_special_tags: bool = True,
        close_fragments: tuple[str, ...] | None = None,
    ) -> None:
        self.strip_special_tags = strip_special_tags
        self.close_fragments = close_fragments
        self.specials: dict[str, int] = {
            "<|im_end|>": TAG_IM_END,
            "<tool_call>": TAG_TOOL_OPEN,
            "</tool_call>": TAG_TOOL_CLOSE,
            "<think>": TAG_OPEN_THINK,
        }
        if close_fragments is None:
            self.specials["</think>"] = TAG_CLOSE_THINK
        else:
            self._frag_ids = tuple(FRAG_CLOSE_1 + i for i in range(len(close_fragments)))
            self._frag_text = dict(zip(self._frag_ids, close_fragments))
        self.inv_specials = {v: k for k, v in self.specials.items()}

    def convert_tokens_to_ids(self, token: str) -> int:
        if token in self.specials:
            return self.specials[token]
        return -1

    def encode(self, text: str, add_special_tokens: bool = False, **_kwargs) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        i = 0
        while i < len(text):
            if self.close_fragments is not None and text.startswith("</think>", i):
                out.extend(self._frag_ids)
                i += len("</think>")
                continue
            matched = None
            for tok, tid in self.specials.items():
                if text.startswith(tok, i):
                    matched = (tok, tid)
                    break
            if matched is not None:
                out.append(matched[1])
                i += len(matched[0])
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, token_ids, skip_special_tokens: bool = True, **_kwargs) -> str:
        buf = bytearray()
        parts: list[str] = []
        for raw_tid in token_ids:
            tid = int(raw_tid)
            if self.close_fragments is not None and tid in self._frag_text:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append(self._frag_text[tid])
            elif tid in self.inv_specials:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                tok = self.inv_specials[tid]
                if not (skip_special_tokens and self.strip_special_tags):
                    parts.append(tok)
            elif 0 <= tid < 256:
                buf.append(tid)
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        tools=None,
        **_kwargs,
    ):
        chunks = [f"{m['role']}:{m.get('content', '')}\n" for m in messages]
        if tools:
            chunks.append(f"tools:{len(tools)}\n")
        if add_generation_prompt:
            chunks.append("<think>" if enable_thinking else "<think></think>")
        rendered = "".join(chunks)
        return self.encode(rendered) if tokenize else rendered

    def parse_response(self, text: str, _template, prefix: str = "") -> dict:
        del prefix
        return _SyntheticToolResponseParser.parse_full(text)

    def get_response_parser(self, response_template=None, prefix: str = ""):
        del response_template, prefix
        return _SyntheticToolResponseParser()


class _StubCompute:
    def __init__(self, generated_ids: list[int], finish_reason: str = "stop") -> None:
        self.generated_ids = list(generated_ids)
        self.finish_reason = finish_reason

    async def generate(self, prompt_ids: list[int], *_args, **_kwargs) -> dict:
        del prompt_ids
        return {
            "generated_ids": list(self.generated_ids),
            "finish_reason": self.finish_reason,
            "restored_tokens": 0,
        }

    async def generate_stream(self, prompt_ids: list[int], *_args, **_kwargs):
        del prompt_ids
        for tid in self.generated_ids:
            yield {"token_id": tid}
        yield {
            "done": {
                "generated_ids": list(self.generated_ids),
                "finish_reason": self.finish_reason,
                "restored_tokens": 0,
            }
        }


def _byte_decode(ids) -> str:
    return bytes(int(i) for i in ids if 0 <= int(i) < 256).decode("utf-8", errors="replace")


def _byte_token_bytes(token: int) -> bytes:
    return bytes([token]) if 0 <= token < 256 else b""


def _run_chunks(
    ids: list[int],
    close_ids: tuple[int, ...],
    chunk_sizes: list[int],
    *,
    thinking: bool = True,
    with_token_bytes: bool = True,
):
    parser = reasoning.GenerationRegionParser(
        _byte_decode,
        close_ids,
        thinking=thinking,
        token_bytes=_byte_token_bytes if with_token_bytes else None,
    )
    deltas = []
    pos = 0
    for size in chunk_sizes:
        if pos >= len(ids):
            break
        deltas.extend(parser.feed(ids[pos:pos + size]))
        pos += size
    if pos < len(ids):
        deltas.extend(parser.feed(ids[pos:]))
    deltas.extend(parser.finalize())
    return parser, deltas


def _collect(deltas, region: str) -> str:
    return "".join(d.text for d in deltas if d.region == region)


class Utf8AndReplacementContractTests(unittest.TestCase):
    def test_multibyte_boundaries_across_1_2_3_4_byte_splits(self):
        samples = [
            "a",
            "éα",
            "漢字テスト▲▼",
            "😀🫧𠮷",
            "混在:é漢🫧𠮷end",
        ]
        close_id = (TAG_CLOSE_THINK,)
        for text in samples:
            raw = list(text.encode("utf-8"))
            full_ids = raw + [TAG_CLOSE_THINK] + list(" \n\t".encode("utf-8")) + raw
            ref = reasoning.split_regions(_byte_decode, full_ids, close_id, thinking=True)
            for step in (1, 2, 3, 4):
                with self.subTest(text=text, step=step):
                    chunks = [step] * ((len(full_ids) + step - 1) // step)
                    parser, deltas = _run_chunks(full_ids, close_id, chunks)
                    self.assertEqual(parser.reasoning, ref.reasoning)
                    self.assertEqual(parser.answer, ref.answer)
                    self.assertEqual(_collect(deltas, reasoning.REASONING), text)
                    self.assertEqual(_collect(deltas, reasoning.ANSWER), text)
                    for d in deltas:
                        self.assertNotIn("\ufffd", d.text)

    def test_literal_fffd_split_byte_by_byte_not_confused_with_invalid_utf8(self):
        fffd_bytes = list("\ufffd".encode("utf-8"))
        self.assertEqual(fffd_bytes, [0xEF, 0xBF, 0xBD])
        close_id = (TAG_CLOSE_THINK,)
        parser = reasoning.GenerationRegionParser(
            _byte_decode, close_id, thinking=True, token_bytes=_byte_token_bytes
        )
        self.assertEqual(parser.feed([0xEF]), [])
        self.assertEqual(parser.feed([0xBF]), [])
        emitted = parser.feed([0xBD])
        self.assertEqual([d.text for d in emitted], ["\ufffd"])
        self.assertEqual(emitted[0].region, reasoning.REASONING)
        self.assertEqual(parser.feed([TAG_CLOSE_THINK, ord(" "), 0xEF]), [])
        self.assertEqual(parser.feed([0xBF]), [])
        ans_emitted = parser.feed([0xBD])
        self.assertEqual([d.text for d in ans_emitted], ["\ufffd"])
        self.assertEqual(ans_emitted[0].region, reasoning.ANSWER)
        self.assertEqual(parser.finalize(), [])
        self.assertEqual(parser.reasoning, "\ufffd")
        self.assertEqual(parser.answer, "\ufffd")

    def test_invalid_utf8_sequences_and_truncated_tails_match_batch(self):
        close_id = (TAG_CLOSE_THINK,)
        cases = [
            [0x80] + list("ok".encode("utf-8")) + [TAG_CLOSE_THINK] + [0xFF] + list("漢".encode("utf-8")),
            list("前".encode("utf-8")) + [0xE6, 0xBC] + [TAG_CLOSE_THINK] + [0xF0, 0x9F, 0xAB] + list("後".encode("utf-8")),
            [0xC0, 0xAF] + list("\ufffd".encode("utf-8")) + [TAG_CLOSE_THINK] + list("🫧".encode("utf-8")) + [0xE4],
            list("思考".encode("utf-8")) + [0xF0, 0x9F],
        ]
        for idx, ids in enumerate(cases):
            for with_tb in (True, False):
                with self.subTest(case=idx, with_token_bytes=with_tb):
                    ref = reasoning.split_regions(_byte_decode, ids, close_id, thinking=True)
                    parser, deltas = _run_chunks(
                        ids, close_id, [1] * len(ids), with_token_bytes=with_tb
                    )
                    self.assertEqual(parser.reasoning, ref.reasoning)
                    self.assertEqual(parser.answer, ref.answer)
                    self.assertEqual(_collect(deltas, reasoning.REASONING), ref.reasoning)
                    self.assertEqual(_collect(deltas, reasoning.ANSWER), ref.answer)

    def test_fallback_decoder_never_emits_premature_fffd(self):
        emoji = list("🫧".encode("utf-8"))
        parser = reasoning.GenerationRegionParser(
            _byte_decode, (TAG_CLOSE_THINK,), thinking=True, token_bytes=None
        )
        for b in emoji[:-1]:
            self.assertEqual(parser.feed([b]), [])
        mid = parser.feed([emoji[-1], TAG_CLOSE_THINK] + emoji[:2])
        self.assertEqual(mid, [reasoning.RegionDelta(reasoning.REASONING, "🫧")])
        tail = parser.feed(emoji[2:]) + parser.finalize()
        self.assertEqual(tail, [reasoning.RegionDelta(reasoning.ANSWER, "🫧")])
        self.assertEqual(parser.reasoning, "🫧")
        self.assertEqual(parser.answer, "🫧")


class ThinkFragmentStreamingContractTests(unittest.TestCase):
    def test_arbitrary_close_tag_fragmentation_no_leak_or_loss(self):
        splits = [
            ("</", "thi", "nk>"),
            ("<", "/", "think", ">"),
            ("</th", "ink>"),
            tuple("</think>"),
        ]
        for parts in splits:
            for strip_special in (False, True):
                proc = _SyntheticByteProcessor(
                    strip_special_tags=strip_special, close_fragments=parts
                )
                close_ids = codec.reasoning_close_ids(proc)
                self.assertEqual(len(close_ids), len(parts))
                reason_txt = "推論中🫧 </thi 誤警報 <think> 入れ子"
                expected_reason = (
                    reason_txt.replace("<think>", "") if strip_special else reason_txt
                )
                answer_txt = "最終回答😀 </think> 本文内の2回目"
                ids = proc.encode(reason_txt + "</think>\n\n" + answer_txt)
                ref = codec.split_generation(proc, ids, thinking=True)
                self.assertEqual(ref.reasoning, expected_reason)
                self.assertEqual(ref.answer, answer_txt)
                for chunk in (1, 2, 3, 5):
                    with self.subTest(parts=parts, strip_special=strip_special, chunk=chunk):
                        parser = codec.new_region_parser(proc, thinking=True)
                        deltas = []
                        for pos in range(0, len(ids), chunk):
                            deltas.extend(parser.feed(ids[pos:pos + chunk]))
                        deltas.extend(parser.finalize())
                        self.assertTrue(parser.closed)
                        self.assertEqual(_collect(deltas, codec.REASONING), expected_reason)
                        self.assertEqual(_collect(deltas, codec.ANSWER), answer_txt)
                        self.assertEqual(parser.reasoning, expected_reason)
                        self.assertEqual(parser.answer, answer_txt)

    def test_utf8_split_adjacent_to_fragmented_close_tag(self):
        close_bytes = tuple(b"</think>")
        ids = (
            list("境界🫧".encode("utf-8"))
            + list(close_bytes)
            + list("  \n𠮷回答".encode("utf-8"))
        )
        for split_point in range(1, len(ids)):
            with self.subTest(split_point=split_point):
                parser, deltas = _run_chunks(ids, close_bytes, [split_point, len(ids) - split_point])
                self.assertTrue(parser.closed)
                self.assertEqual(_collect(deltas, reasoning.REASONING), "境界🫧")
                self.assertEqual(_collect(deltas, reasoning.ANSWER), "𠮷回答")

    def test_unclosed_partial_close_fragments_flush_cleanly_on_finalize(self):
        close_bytes = tuple(b"</think>")
        for tail in ("</", "</thi", "</think"):
            text = "思考テキスト " + tail
            ids = list(text.encode("utf-8"))
            with self.subTest(tail=tail):
                parser, deltas = _run_chunks(ids, close_bytes, [1] * len(ids))
                self.assertFalse(parser.closed)
                self.assertEqual(_collect(deltas, reasoning.REASONING), text)
                self.assertEqual(_collect(deltas, reasoning.ANSWER), "")


class ToolCallParserContractTests(unittest.IsolatedAsyncioTestCase):
    NESTED_SCHEMA = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "payload": {
                "type": "object",
                "properties": {
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "meta": {
                        "type": "object",
                        "properties": {
                            "depth": {"type": "integer"},
                            "score": {"type": "number"},
                        },
                        "required": ["depth", "score"],
                        "additionalProperties": False,
                    },
                },
                "required": ["tags", "meta"],
                "additionalProperties": False,
            },
            "mode": {"type": "string", "enum": ["fast", "exact"]},
        },
        "required": ["query", "payload", "mode"],
        "additionalProperties": False,
    }

    def test_strict_arguments_nested_json_japanese_escapes_and_rejections(self):
        body = (
            '<parameter=query>  日本語 "引用" \\パス\\n改行  </parameter>\n'
            '<parameter=payload>{"tags":["日本語","a\\"b","line\\n2"],"meta":{"depth":3,"score":0.75}}</parameter>\n'
            '<parameter=mode>  exact  </parameter>'
        )
        parsed = parse_qwen_strict_arguments(body, self.NESTED_SCHEMA)
        self.assertEqual(parsed["query"], '  日本語 "引用" \\パス\\n改行  ')
        self.assertEqual(
            parsed["payload"],
            {"tags": ["日本語", 'a"b', "line\n2"], "meta": {"depth": 3, "score": 0.75}},
        )
        self.assertEqual(parsed["mode"], "exact")

        for bad_body in (
            '<parameter=query>x</parameter><parameter=query>y</parameter>'
            '<parameter=payload>{"tags":[],"meta":{"depth":1,"score":1}}</parameter><parameter=mode>fast</parameter>',
            '<parameter=query>x</parameter>'
            '<parameter=payload>{"tags":[],"meta":{"depth":1,"score":1e500}}</parameter><parameter=mode>fast</parameter>',
            '<parameter=query>x</parameter>'
            '<parameter=payload>{"tags":[],"meta":{"depth":1,"score":1}}</parameter><parameter=mode>bad</parameter>',
            '<parameter=query>x</parameter><parameter=extra>1</parameter>'
            '<parameter=payload>{"tags":[],"meta":{"depth":1,"score":1}}</parameter><parameter=mode>fast</parameter>',
            '<parameter=query>x</parameter>',
        ):
            with self.subTest(bad_body=bad_body[:40]):
                with self.assertRaises(ValueError):
                    parse_qwen_strict_arguments(bad_body, self.NESTED_SCHEMA)

    def test_complete_tool_text_and_strip_tool_markup_boundaries(self):
        full = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
        self.assertEqual(_complete_tool_text(full), (full, True))
        self.assertEqual(_complete_tool_text(full + "<tool_call>\n<function=g>"), (full, False))
        self.assertEqual(_complete_tool_text("hello <tool_ca"), ("hello ", False))
        self.assertEqual(_complete_tool_text("hello <too"), ("hello <too", True))
        self.assertEqual(
            codec.strip_tool_markup("前" + full + "中<tool_call>未完"),
            "前中",
        )

    async def test_multi_tool_nested_json_and_think_boundary_stream_and_complete(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string"},
                            "filter": {"type": "object"},
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_note",
                    "description": "Write",
                    "parameters": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                    },
                },
            },
        ]
        reasoning_with_fake_tool = (
            "推論中の仮タグ <tool_call>\n<function=search>\n"
            "<parameter=pattern>ignore_me</parameter>\n</function>\n</tool_call> は無視"
        )
        answer_multi = (
            '<tool_call>\n<function=search>\n'
            '<parameter=pattern>\n▲|▼ "日本語"\n</parameter>\n'
            '<parameter=filter>\n{"dirs":["src","tests"],"nested":{"escape":"a\\nb"}}\n</parameter>\n'
            '</function>\n</tool_call>\n'
            '<tool_call>\n<function=write_note>\n'
            '<parameter=text>\n在高・𠮷・完了\n</parameter>\n'
            '</function>\n</tool_call>'
        )
        expected_calls = [
            (
                "search",
                {
                    "pattern": '▲|▼ "日本語"',
                    "filter": {"dirs": ["src", "tests"], "nested": {"escape": "a\nb"}},
                },
            ),
            ("write_note", {"text": "在高・𠮷・完了"}),
        ]

        for frags in (None, ("</", "thi", "nk>")):
            with self.subTest(close_fragments=frags):
                proc = _SyntheticByteProcessor(strip_special_tags=True, close_fragments=frags)
                gen_ids = proc.encode(reasoning_with_fake_tool + "</think>" + answer_multi + "<|im_end|>")
                compute = _StubCompute(gen_ids)
                close_tok = TAG_CLOSE_THINK if frags is None else -1
                service = ChatService(
                    processor=proc,
                    compute=compute,
                    model_name="shelf",
                    max_seq_len=4096,
                    reasoning_close_token=close_tok,
                    supports_reasoning=True,
                )
                req = parse_chat_request(
                    {
                        "model": "shelf",
                        "messages": [{"role": "user", "content": "検索と記録"}],
                        "tools": tools,
                        "max_tokens": 256,
                    }
                )
                res = await service.complete(req)
                self.assertEqual(res.finish_reason, "tool_calls")
                self.assertEqual(res.reasoning_content, reasoning_with_fake_tool)
                self.assertEqual(res.content.strip(), "")
                self.assertEqual(
                    [(c["function"]["name"], c["function"]["arguments"]) for c in res.tool_calls],
                    expected_calls,
                )

                stream_req = parse_chat_request(
                    {
                        "model": "shelf",
                        "messages": [{"role": "user", "content": "検索と記録"}],
                        "tools": tools,
                        "stream": True,
                        "max_tokens": 256,
                    }
                )
                s_reasoning, s_content, s_calls = [], [], []
                done = None
                async for ev in service.stream(stream_req):
                    self.assertIsNone(done, "stream emitted an event after StreamDone")
                    if isinstance(ev, ReasoningDelta):
                        s_reasoning.append(ev.text)
                    elif isinstance(ev, ContentDelta):
                        s_content.append(ev.text)
                    elif isinstance(ev, ToolCallDelta):
                        s_calls.append((ev.name, json.loads(ev.arguments)))
                    elif isinstance(ev, StreamDone):
                        done = ev
                self.assertIsNotNone(done)
                self.assertEqual(done.finish_reason, "tool_calls")
                self.assertEqual("".join(s_reasoning), reasoning_with_fake_tool)
                self.assertEqual("".join(s_content).strip(), "")
                self.assertEqual(s_calls, expected_calls)

    async def test_incomplete_tool_call_stop_rejects_and_length_tolerates(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                },
            }
        ]
        proc = _SyntheticByteProcessor(strip_special_tags=True)
        incomplete = "plan</think><tool_call>\n<function=search>\n<parameter=q>unclosed"
        req = parse_chat_request(
            {
                "model": "shelf",
                "messages": [{"role": "user", "content": "x"}],
                "tools": tools,
                "max_tokens": 64,
            }
        )
        service_stop = ChatService(
            processor=proc,
            compute=_StubCompute(proc.encode(incomplete), finish_reason="stop"),
            model_name="shelf",
            max_seq_len=4096,
            reasoning_close_token=TAG_CLOSE_THINK,
            supports_reasoning=True,
        )
        with self.assertRaises(ChatServiceError) as ctx:
            await service_stop.complete(req)
        self.assertEqual(ctx.exception.code, "tool_parse_failure")

        with self.assertRaises(ChatServiceError) as sctx:
            async for _ in service_stop.stream(req):
                pass
        self.assertEqual(sctx.exception.code, "tool_parse_failure")

        service_len = ChatService(
            processor=proc,
            compute=_StubCompute(proc.encode(incomplete), finish_reason="length"),
            model_name="shelf",
            max_seq_len=4096,
            reasoning_close_token=TAG_CLOSE_THINK,
            supports_reasoning=True,
        )
        res_len = await service_len.complete(req)
        self.assertEqual(res_len.finish_reason, "length")
        self.assertEqual(res_len.tool_calls, [])
        self.assertNotIn("<tool_call>", res_len.content)

        s_events = [ev async for ev in service_len.stream(req)]
        self.assertFalse(any(isinstance(ev, ToolCallDelta) for ev in s_events))
        self.assertEqual(sum(isinstance(ev, StreamDone) for ev in s_events), 1)
        self.assertIsInstance(s_events[-1], StreamDone)
        self.assertEqual(s_events[-1].finish_reason, "length")


class ProtocolSamplingBoundaryTests(unittest.TestCase):
    def test_sampling_and_stop_boundaries(self):
        base = {"model": "shelf", "messages": [{"role": "user", "content": "hi"}]}
        r0 = parse_chat_request({**base, "temperature": 0.0, "top_p": 1.0, "presence_penalty": -2.0})
        self.assertEqual((r0.temperature, r0.top_p, r0.presence_penalty), (0.0, 1.0, -2.0))
        r1 = parse_chat_request({**base, "presence_penalty": 2.0, "stop": ["a", "b", "c", "d"]})
        self.assertEqual(r1.presence_penalty, 2.0)
        self.assertEqual(r1.stop, ("a", "b", "c", "d"))
        for penalty in (-0.25, 0.0):
            request = parse_chat_request({**base, "temperature": 2.0 ** -149, "top_p": 1.0,
                                          "min_p": 0.0, "presence_penalty": penalty})
            self.assertEqual((request.temperature, request.top_p, request.min_p, request.presence_penalty),
                             (2.0 ** -149, 1.0, 0.0, penalty))
        rtiny = parse_chat_request({**base, "presence_penalty": 2.0 ** -151})
        self.assertEqual(rtiny.presence_penalty, 0.0)

        for bad in (
            {"temperature": 3.4028235e38},
            {"temperature": -0.01},
            {"temperature": 2.0 ** -150},
            {"top_p": 0.0},
            {"top_p": 1.00000001},
            {"top_p": 2.0 ** -150},
            {"min_p": -0.01},
            {"min_p": 1.00000001},
            {"min_p": 2.0 ** -150},
            {"presence_penalty": -2.01},
            {"presence_penalty": 2.01},
            {"stop": []},
            {"stop": ["1", "2", "3", "4", "5"]},
            {"stop": [""]},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(OpenAIProtocolError):
                    parse_chat_request({**base, **bad})


if __name__ == "__main__":
    unittest.main()
