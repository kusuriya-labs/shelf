"""Tekken v15 のトークン列を HTTP の両応答形式で照合する。"""

import base64
import importlib.util
import json
import tempfile
import sys
import unittest
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("src/apps/server", "src/apps/common", "tools")]
from mistral5_mini_fixture import build_synthetic_tekken_json
from serverlib.chat_service import (
    ChatService, ChatServiceError, ContentDelta, PreparedChat, ReasoningDelta,
    StreamDone, ToolCallDelta)
from serverlib.openai_protocol import parse_chat_request
from shelf_chat.tekken import TekkenV15Tokenizer
from shelf_server import build_compute_argv, create_app, parse_args
from serverlib.compute_client import ComputeCapabilities
from serverlib.structured_output import GrammarFactory


class Compute:
    finish = "stop"
    ids = []
    width = 1
    tail = 0
    stream_requests = 0

    async def shutdown(self):
        pass

    async def generate(self, prompt, *args, **kwargs):
        self.prompt = prompt
        return {"generated_ids": self.ids, "finish_reason": self.finish}

    async def generate_stream(self, prompt, *args, **kwargs):
        self.stream_requests += 1
        self.options = kwargs
        grammar = kwargs.get("grammar")
        if grammar is not None:
            after = self.ids.index(35) + 1 if grammar.after_reasoning else 0
            for token in self.ids[after:]:
                mask = base64.b64decode(grammar.next_mask())
                assert mask[token // 8] & (1 << (token % 8))
                grammar.accept(token)
        end = len(self.ids) - self.tail
        for i in range(0, end, self.width):
            batch = self.ids[i:min(i + self.width, end)]
            yield {"token_id": batch[0]} if self.width == 1 else {"token_ids": tuple(batch)}
        yield {"done": await self.generate(prompt)}


class Mistral5StreamTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tok = TekkenV15Tokenizer(build_synthetic_tekken_json())
        self.compute = Compute()
        self.service = ChatService(
            self.tok, self.compute, "shelf", 8192,
            supported_reasoning_efforts=self.tok.reasoning_efforts,
            default_reasoning_effort="high", reasoning_close_token=35,
            reasoning_open_token=34, vocab_size=self.tok.vocab_size)
        self.client = TestClient(TestServer(create_app(self.service, self.compute)))
        await self.client.start_server()
        self.body = {
            "model": "shelf", "messages": [{"role": "user", "content": "実行"}],
            "tools": [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
                      for name in ("read", "write_file")],
            "tool_choice": "auto", "max_tokens": 2048,
        }

    async def asyncTearDown(self):
        await self.client.close()

    async def _post(self, stream):
        response = await self.client.post("/v1/chat/completions", json=dict(self.body, stream=stream))
        text = await response.text()
        self.assertEqual(response.status, 200, text)
        if not stream:
            return json.loads(text)["choices"][0]
        self.assertEqual(response.content_type, "text/event-stream")
        lines = [line for line in text.splitlines() if line]
        self.assertEqual(lines.pop(), "data: [DONE]")
        chunks = [json.loads(line.removeprefix("data: ")) for line in lines]
        self.assertFalse(any("error" in chunk for chunk in chunks), chunks)
        return [chunk["choices"][0] for chunk in chunks]

    async def _assert_tool_parse_failure(self, stream):
        response = await self.client.post("/v1/chat/completions", json=dict(self.body, stream=stream))
        text = await response.text()
        if stream:
            self.assertEqual(response.status, 200, text)
            lines = [line for line in text.splitlines() if line]
            self.assertEqual(len(lines), 2, text)
            self.assertEqual(lines[-1], "data: [DONE]")
            payload = json.loads(lines[0].removeprefix("data: "))
        else:
            self.assertEqual(response.status, 500, text)
            payload = json.loads(text)
        self.assertEqual(payload["error"]["code"], "tool_parse_failure")

    async def _check(self, content="", reasoning="", calls=()):
        chunks = await self._post(True)
        choice = await self._post(False)
        finish = "length" if self.compute.finish == "length" else "tool_calls" if calls else "stop"
        self.assertEqual(chunks[-1]["finish_reason"], finish)
        self.assertEqual(choice["finish_reason"], finish)
        for field, expected in (("content", content), ("reasoning_content", reasoning)):
            parts = [chunk["delta"][field] for chunk in chunks if field in chunk["delta"]]
            self.assertEqual("".join(parts), expected)
            self.assertEqual(choice["message"].get(field) or "", expected)
        streamed = [call for chunk in chunks for call in chunk["delta"].get("tool_calls", [])]
        self.assertEqual([call.pop("index") for call in streamed], list(range(len(calls))))
        self.assertEqual(streamed, choice["message"].get("tool_calls", []))
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"]))
                          for c in streamed], list(calls))
        return chunks

    async def test_literal_markers_in_reasoning_and_content(self):
        think = '検討 "[TOOL_CALLS]" [TOOL_CALLS]read[ARGS]{} [/THINK]'
        content = '本文 <tool_call> [THINK] </s> [TOOL_CALLS]read[ARGS]{}'
        self.compute.ids = self.tok._encode_plain(think) + [35] + self.tok._encode_plain(content) + [2]
        chunks = await self._check(content, think)
        for field in ("content", "reasoning_content"):
            self.assertGreater(sum(field in c["delta"] for c in chunks), 1)

    async def test_calls_with_code_and_done_tail(self):
        args = {"text": '"[TOOL_CALLS]foo[ARGS]{}" [THINK] </s> <tool_call> \\ 🐈',
                "more": [True, None, {"value": "水"}]}
        self.compute.ids = ([34] + self.tok.encode("考察[TOOL_CALLS][/THINK]本文[TOOL_CALLS]write_file[ARGS]")
                            + self.tok._encode_plain(json.dumps(args, ensure_ascii=False))
                            + self.tok.encode('[TOOL_CALLS]read[ARGS]{"n":1}') + [2])
        for width, tail in ((1, 0), (7, 13), (64, len(self.compute.ids))):
            with self.subTest(width=width, tail=tail):
                self.compute.width, self.compute.tail = width, tail
                await self._check("本文", "考察[TOOL_CALLS]", [("write_file", args), ("read", {"n": 1})])

    async def test_forced_prefix(self):
        named_write = {"type": "function", "function": {"name": "write_file"}}
        named_read = {"type": "function", "function": {"name": "read"}}
        tools = self.body["tools"]
        for choice, candidates, prefix, generated, name in (
            ("required", tools, "[TOOL_CALLS]", "write_file[ARGS]{}", "write_file"),
            ("required", tools[1:], "[TOOL_CALLS]write_file[ARGS]", "{}", "write_file"),
            (named_write, tools, "[TOOL_CALLS]write_file[ARGS]", "{}", "write_file"),
            (named_read, tools, "[TOOL_CALLS]read[ARGS]", "{}", "read"),
        ):
            for thinking in (False, True):
                with self.subTest(choice=choice, thinking=thinking, prefix=prefix):
                    self.body.update(tool_choice=choice, tools=candidates, enable_thinking=thinking)
                    self.compute.ids = self.tok.encode(generated)
                    await self._check(calls=[(name, {})])
                    suffix = [34, 35] + self.tok.encode(prefix)
                    self.assertEqual(self.compute.prompt[-len(suffix):], suffix)

    def test_forced_prefix_parser_closes_thinking(self):
        self.body.update(tool_choice="required", enable_thinking=True, reasoning_effort="high")
        request = parse_chat_request(
            self.body, supported_efforts=self.tok.reasoning_efforts,
            default_reasoning_effort="high")
        prepared = PreparedChat(
            prompt_ids=self.tok.encode(""), tools=self.body["tools"], max_new_tokens=2048,
            enable_thinking=True, tool_prefix="[TOOL_CALLS]read[ARGS]")
        parser = self.service._tekken_parser(prepared, request)
        events = parser.feed_ids(self.tok.encode('{"path":"/tmp/a"}'))
        message, final_events = parser.finalize()
        self.assertEqual(message["tool_calls"], [{
            "type": "function",
            "function": {"name": "read", "arguments": {"path": "/tmp/a"}},
        }])
        self.assertEqual(message["reasoning_content"], "")
        self.assertEqual(parser.reasoning_tokens, 0)
        self.assertEqual(events + final_events, [])

    async def test_forced_prefix_stream_closes_thinking(self):
        self.body.update(
            tool_choice={"type": "function", "function": {"name": "read"}},
            enable_thinking=True, reasoning_effort="high")
        request = parse_chat_request(
            self.body, supported_efforts=self.tok.reasoning_efforts,
            default_reasoning_effort="high")
        prepared = PreparedChat(
            prompt_ids=self.tok.encode(""), tools=self.body["tools"], max_new_tokens=2048,
            enable_thinking=True, tool_prefix="[TOOL_CALLS]read[ARGS]")
        self.compute.ids = self.tok.encode('{"x":1}')
        events = [event async for event in self.service.stream(request, prepared)]
        self.assertFalse(any(isinstance(event, (ContentDelta, ReasoningDelta)) for event in events))
        calls = [event for event in events if isinstance(event, ToolCallDelta)]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "read")
        self.assertEqual(json.loads(calls[0].arguments), {"x": 1})
        done = next(event for event in events if isinstance(event, StreamDone))
        self.assertEqual(done.reasoning_tokens, 0)

    async def test_forced_prefix_thinking_reasoning_tokens(self):
        named_read = {"type": "function", "function": {"name": "read"}}
        for choice, generated in (("required", "read[ARGS]{}"), (named_read, "{}")):
            with self.subTest(choice=choice):
                self.body.update(
                    tool_choice=choice, enable_thinking=True, reasoning_effort="high")
                self.compute.ids = self.tok.encode(generated)
                request = parse_chat_request(
                    self.body, supported_efforts=self.tok.reasoning_efforts,
                    default_reasoning_effort="high")
                result = await self.service.complete(request)
                self.assertEqual(result.reasoning_content, "")
                self.assertEqual(result.reasoning_tokens, 0)
                self.assertEqual(
                    [(call["function"]["name"], call["function"]["arguments"])
                     for call in result.tool_calls], [("read", {})])
                events = [event async for event in self.service.stream(request)]
                self.assertFalse(any(
                    isinstance(event, (ContentDelta, ReasoningDelta)) for event in events))
                calls = [event for event in events if isinstance(event, ToolCallDelta)]
                self.assertEqual([call.name for call in calls], ["read"])
                done = next(event for event in events if isinstance(event, StreamDone))
                self.assertEqual(done.reasoning_tokens, 0)

    async def test_forced_prefix_suppresses_early_and_tail_region_chunks(self):
        self.body.update(
            tool_choice={"type": "function", "function": {"name": "read"}},
            enable_thinking=True, reasoning_effort="high")
        request = parse_chat_request(
            self.body, supported_efforts=self.tok.reasoning_efforts,
            default_reasoning_effort="high")
        self.compute.ids = self.tok.encode("[THINK]secret[/THINK]")
        self.compute.width = 1
        self.compute.tail = 0
        prepared_with_tools = PreparedChat(
            prompt_ids=self.tok.encode(""), tools=self.body["tools"], max_new_tokens=2048,
            enable_thinking=True, tool_prefix="[TOOL_CALLS]read[ARGS]")
        prepared_no_tools = PreparedChat(
            prompt_ids=self.tok.encode(""), tools=[], max_new_tokens=2048,
            enable_thinking=True, tool_prefix="[TOOL_CALLS]read[ARGS]")
        for label, prepared in (("think_tokens", prepared_with_tools), ("no_tools", prepared_no_tools)):
            for finish in ("length", "stop"):
                with self.subTest(case=label, finish=finish):
                    self.compute.finish = finish
                    for tail in (0, len(self.compute.ids)):
                        self.compute.tail = tail
                        events = []
                        if finish == "stop":
                            with self.assertRaises(ChatServiceError) as ctx:
                                async for event in self.service.stream(request, prepared):
                                    events.append(event)
                            self.assertEqual(ctx.exception.code, "tool_parse_failure")
                            self.assertFalse(any(
                                isinstance(event, (ContentDelta, ReasoningDelta, ToolCallDelta))
                                for event in events))
                        else:
                            events = [event async for event in self.service.stream(request, prepared)]
                            self.assertFalse(any(
                                isinstance(event, (ContentDelta, ReasoningDelta, ToolCallDelta))
                                for event in events))
                            done = next(event for event in events if isinstance(event, StreamDone))
                            self.assertEqual(done.finish_reason, "length")
                            self.assertEqual(done.reasoning_tokens, 0)

        # Strict mode (empty tool_prefix): forced empty tool calls strip tail content while keeping reasoning.
        self.compute.finish = "length"
        self.compute.ids = self.tok.encode("検討[/THINK]前置き")
        self.compute.tail = len(self.compute.ids)
        prepared_strict = PreparedChat(
            prompt_ids=self.tok.encode(""), tools=self.body["tools"], max_new_tokens=2048,
            enable_thinking=True, tool_prefix="")
        events = [event async for event in self.service.stream(request, prepared_strict)]
        self.assertEqual(
            "".join(e.text for e in events if isinstance(e, ReasoningDelta)), "検討")
        self.assertFalse(any(isinstance(e, (ContentDelta, ToolCallDelta)) for e in events))
        done = next(e for e in events if isinstance(e, StreamDone))
        self.assertEqual(done.finish_reason, "length")
        self.assertGreater(done.reasoning_tokens, 0)

    async def test_malformed_and_truncated(self):
        self.body["enable_thinking"] = False
        for finish, args in (("stop", "[]"), ("stop", "{oops}"), ("length", '{"key":"')):
            with self.subTest(finish=finish, args=args):
                self.compute.finish = finish
                text = "[TOOL_CALLS]read[ARGS]" + args
                self.compute.ids = self.tok.encode(text)
                await self._check(content=text)

    async def test_forced_invalid_calls(self):
        self.body.update(enable_thinking=True, reasoning_effort="high")
        named = {"type": "function", "function": {"name": "read"}}
        for mode, generated, finish in (
            ("required", "", "stop"),
            ("required", "read[ARGS]{oops}", "stop"),
            ("required", "other[ARGS]{}", "stop"),
            ("required", "other[ARGS]{}", "length"),
            (named, "[]", "stop"),
            (named, "{}[TOOL_CALLS]write_file[ARGS]{}", "stop"),
        ):
            self.body["tool_choice"] = mode
            self.compute.ids = self.tok.encode(generated)
            self.compute.finish = finish
            for stream in (True, False):
                with self.subTest(mode=mode, generated=generated, finish=finish, stream=stream):
                    await self._assert_tool_parse_failure(stream)

    async def test_forced_length(self):
        self.body.update(enable_thinking=True, reasoning_effort="high")
        named = {"type": "function", "function": {"name": "read"}}
        self.compute.finish = "length"
        for mode, generated, calls in (
            ("required", "", []),
            ("required", "read[ARGS]{", []),
            (named, '{"x":', []),
            (named, '{"x":1}', [("read", {"x": 1})]),
        ):
            with self.subTest(mode=mode, generated=generated):
                self.body["tool_choice"] = mode
                self.compute.ids = self.tok.encode(generated)
                await self._check(calls=calls)
                request = parse_chat_request(
                    self.body, supported_efforts=self.tok.reasoning_efforts,
                    default_reasoning_effort="high")
                result = await self.service.complete(request)
                self.assertEqual(result.reasoning_tokens, 0)
                self.assertEqual(result.reasoning_content, "")
                events = [event async for event in self.service.stream(request)]
                done = next(event for event in events if isinstance(event, StreamDone))
                self.assertEqual(done.reasoning_tokens, 0)
                self.assertFalse(any(isinstance(event, (ContentDelta, ReasoningDelta)) for event in events))

    async def test_forced_nonstream_dispatch(self):
        self.body["tool_choice"] = "required"
        self.compute.ids = self.tok.encode("read[ARGS]{")
        self.compute.finish = "length"
        for stop, expected_streams in ((None, 0), ("[TOOL_CALLS]", 1)):
            with self.subTest(stop=stop):
                if stop:
                    self.body["stop"] = stop
                choice = await self._post(False)
                self.assertEqual(self.compute.stream_requests, expected_streams)
                self.assertEqual(choice["finish_reason"], "length")
                self.assertEqual(choice["message"]["content"], "")

    @unittest.skipUnless(importlib.util.find_spec("xgrammar"), "xgrammar が必要")
    async def test_strict_forced_truncation_keeps_reasoning(self):
        self.body.update(tool_choice="required", enable_thinking=True)
        for tool in self.body["tools"]:
            tool["function"]["strict"] = True
            tool["function"]["parameters"]["additionalProperties"] = False
        self.compute.finish = "length"
        self.compute.ids = self.tok.encode("検討[/THINK][TOOL_CALLS]read[ARGS]{")
        for tail in (0, len(self.compute.ids)):
            with self.subTest(tail=tail):
                self.compute.tail = tail
                await self._check(reasoning="検討")

    async def test_none_keeps_markers_as_text(self):
        self.body.update(tool_choice="none", enable_thinking=False)
        text = "[TOOL_CALLS]read[ARGS]{}"
        self.compute.ids = self.tok.encode(text)
        await self._check(content=text)

    async def test_budget_and_sampling(self):
        self.body.update(reasoning_budget_tokens=2, reasoning_close_mode="hard",
                         presence_penalty=0.75, post_thinking={"temperature": 0.2, "presence_penalty": -1})
        self.compute.ids = self.tok.encode("ab[/THINK]ok") + [2]
        await self._check("ok", "ab")
        opts = self.compute.options
        self.assertEqual((opts["reasoning_budget_tokens"], opts["reasoning_open_token"],
                          opts["reasoning_close_token"]), (2, 34, 35))
        self.assertEqual(opts["presence_penalty"], 0.75)
        self.assertEqual(opts["post_thinking"]["presence_penalty"], -1)
        self.assertEqual(opts["post_thinking"]["temperature"], 0.2)
        self.body["reasoning_close_mode"] = "soft"
        await self._post(True)
        self.assertEqual(self.compute.options["reasoning_soft_close_tokens"][-1], 35)
        for key, val in (("presence_penalty", 2.01), ("reasoning_budget_tokens", -1),
                         ("post_thinking", {"presence_penalty": -3})):
            r = await self.client.post("/v1/chat/completions", json={**self.body, key: val})
            self.assertEqual(r.status, 400, await r.text())

    @unittest.skipUnless(importlib.util.find_spec("xgrammar"), "xgrammar が必要")
    async def test_structured_outputs(self):
        schema = {"type": "object", "properties": {"x": {"type": "integer", "enum": [1]}},
                  "required": ["x"], "additionalProperties": False}
        self.body.pop("tools")
        self.body.pop("tool_choice")
        self.compute.ids = self.tok.encode('abc[/THINK]{"x":1}') + [2]
        for fmt in ({"type": "json_object"},
                    {"type": "json_schema", "json_schema": {"name": "test", "schema": schema}}):
            self.body["response_format"] = fmt
            await self._check('{"x":1}', "abc")
            self.assertTrue(self.compute.options["grammar"].after_reasoning)
        self.body.pop("response_format")
        self.body.update(enable_thinking=False, tools=[{"type": "function", "function": {
            "name": name, "strict": True, "parameters": schema}} for name in ("read", "write")])
        self.compute.ids = self.tok.encode('[TOOL_CALLS]read[ARGS]{"x":1}') + [2]
        for mode in ("auto", "required", {"type": "function", "function": {"name": "read"}}):
            self.body["tool_choice"] = mode
            await self._check(calls=[("read", {"x": 1})])
            self.assertFalse(self.compute.options["grammar"].after_reasoning)
        self.body["ignore_eos"] = True
        r = await self.client.post("/v1/chat/completions", json=self.body)
        self.assertEqual(r.status, 400, await r.text())


class TekkenContractTests(unittest.TestCase):
    def test_verify_budget(self):
        with tempfile.TemporaryDirectory() as path:
            (Path(path) / "config.json").write_text('{"model_type":"mistral5"}')
            opts = parse_args(["--model-dir", path, "--spec-verify-budget", "5",
                               "--spec-budget-policy", "balanced"])
            args = build_compute_argv(opts)
            self.assertEqual(args[args.index("--spec-verify-budget") + 1], "5")
            self.assertEqual(args[args.index("--spec-budget-policy") + 1], "balanced")
            caps = ComputeCapabilities.from_pong({"capabilities": {
                "spec_verify_budget": 5, "spec_budget_policy": "balanced"}})
            self.assertEqual((caps.spec_verify_budget, caps.spec_budget_policy), (5, "balanced"))
            opts.spec_verify_budget = 0
            self.assertNotIn("--spec-verify-budget", build_compute_argv(opts))

    @unittest.skipUnless(importlib.util.find_spec("xgrammar"), "xgrammar が必要")
    def test_large_vocab_masks(self):
        schema = {"type": "object", "properties": {"x": {"type": "integer", "enum": [1]}},
                  "required": ["x"], "additionalProperties": False}
        for vocab in (131072, 262144):
            tokenizer = TekkenV15Tokenizer(build_synthetic_tekken_json(vocab))
            factory = GrammarFactory(tokenizer, vocab)
            tools = [{"function": {"name": "read", "strict": True, "parameters": schema}}]
            grammar = factory.create(tokenizer.tool_grammar(tools, "required", None), tools=True)
            mask = base64.b64decode(grammar.next_mask())
            self.assertEqual(len(mask), vocab // 8)
            self.assertEqual(int.from_bytes(mask, "little"), 1 << 9)
            for token in tokenizer.encode('[TOOL_CALLS]read[ARGS]{"x":'):
                self.assertTrue(grammar.accept(token))
            mask = base64.b64decode(grammar.next_mask())
            for text, allowed in (("1", True), ("2", False)):
                token, = tokenizer.encode(text)
                self.assertEqual(bool(mask[token // 8] & (1 << (token % 8))), allowed)
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                tokenizer.grammar_tokenizer_info(None, vocab // 2)
