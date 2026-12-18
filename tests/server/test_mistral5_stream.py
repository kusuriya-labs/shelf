"""Tekken v15 のトークン列を HTTP の両応答形式で照合する。"""

import json
import sys
import unittest
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("src/apps/server", "src/apps/common", "tools")]
from mistral5_mini_fixture import build_synthetic_tekken_json
from serverlib.chat_service import ChatService
from shelf_chat.tekken import TekkenV15Tokenizer
from shelf_server import create_app


class Compute:
    finish = "stop"
    ids = []
    width = 1
    tail = 0

    async def shutdown(self):
        pass

    async def generate(self, prompt, *args, **kwargs):
        self.prompt = prompt
        return {"generated_ids": self.ids, "finish_reason": self.finish}

    async def generate_stream(self, prompt, *args, **kwargs):
        end = len(self.ids) - self.tail
        for i in range(0, end, self.width):
            batch = self.ids[i:min(i + self.width, end)]
            yield {"token_id": batch[0]} if self.width == 1 else {"token_ids": tuple(batch)}
        yield {"done": await self.generate(prompt)}


class Mistral5StreamTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tok = TekkenV15Tokenizer(build_synthetic_tekken_json())
        self.compute = Compute()
        service = ChatService(self.tok, self.compute, "shelf", 8192,
                              supported_reasoning_efforts=self.tok.reasoning_efforts,
                              default_reasoning_effort="high", reasoning_close_token=35)
        self.client = TestClient(TestServer(create_app(service, self.compute)))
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
        named = {"type": "function", "function": {"name": "write_file"}}
        tools = self.body["tools"]
        for choice, candidates, prefix, generated in (
            ("required", tools, "[TOOL_CALLS]", "write_file[ARGS]{}"),
            ("required", tools[1:], "[TOOL_CALLS]write_file[ARGS]", "{}"),
            (named, tools, "[TOOL_CALLS]write_file[ARGS]", "{}"),
        ):
            for thinking in (False, True):
                with self.subTest(choice=choice, thinking=thinking, prefix=prefix):
                    self.body.update(tool_choice=choice, tools=candidates, enable_thinking=thinking)
                    self.compute.ids = self.tok.encode(generated)
                    await self._check(calls=[("write_file", {})])
                    suffix = [34, 35] + self.tok.encode(prefix)
                    self.assertEqual(self.compute.prompt[-len(suffix):], suffix)

    async def test_malformed_and_truncated(self):
        self.body["enable_thinking"] = False
        for finish, args in (("stop", "[]"), ("stop", "{oops}"), ("length", '{"key":"')):
            self.compute.finish = finish
            text = "[TOOL_CALLS]read[ARGS]" + args
            self.compute.ids = self.tok.encode(text)
            await self._check(content=text)
        self.body["tool_choice"] = "required"
        self.compute.ids = self.tok.encode("read[ARGS]{")
        await self._check()

    async def test_required_rejects_unknown_name(self):
        self.body["tool_choice"] = "required"
        self.compute.ids = self.tok.encode("other[ARGS]{}")
        response = await self.client.post("/v1/chat/completions", json=dict(self.body, stream=True))
        data = (await response.text()).strip().split("\n\n")
        self.assertEqual(data[-1], "data: [DONE]")
        self.assertEqual(json.loads(data[0].removeprefix("data: "))["error"]["code"], "tool_parse_failure")

    async def test_none_keeps_markers_as_text(self):
        self.body.update(tool_choice="none", enable_thinking=False)
        text = "[TOOL_CALLS]read[ARGS]{}"
        self.compute.ids = self.tok.encode(text)
        await self._check(content=text)
