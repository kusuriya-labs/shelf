"""API キー認証と Messages API の回帰テスト。"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src/apps/server"))
sys.path.insert(0, str(root / "src/apps/common"))

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient as HTTPClient, TestServer as HTTPServer

import shelf_server
from shelf_server import create_app, parse_args
from serverlib.anthropic_protocol import (
    encode_anthropic_message,
    parse_anthropic_request,
)
from serverlib.chat_service import (
    AssistantResult,
    ContentDelta,
    ReasoningDelta,
    StreamDone,
    ToolCallDelta,
)
from serverlib.compute_client import ComputeUnavailableError
from serverlib.openai_protocol import (
    OpenAIProtocolError,
    openai_messages_to_hf,
    parse_chat_request,
)


def parse_sse_frames(raw_text: str) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: "):]
            elif line.startswith("data: "):
                data_lines.append(line[len("data: "):])
        frames.append((event_name, json.loads("\n".join(data_lines))))
    return frames


class FakeCompute:
    def __init__(self, alive: bool = True):
        self.alive = alive

    def is_alive(self) -> bool:
        return self.alive

    async def shutdown(self) -> None:
        pass


class FakeService:
    model_name = "shelf-test"
    inference_budget_ceiling = 2048
    max_seq_len = 8192

    def __init__(self):
        self.request = None
        self.tool = False
        self.thinking = True
        self.length = False
        self.stop_sequence: str | None = None
        self.stream_error = False
        self.unavailable = False

    def prepare(self, chat):
        self.request = chat
        openai_messages_to_hf(chat.messages)
        if self.unavailable:
            raise ComputeUnavailableError("backend overloaded")
        return SimpleNamespace(prompt_ids=[1, 2, 3, 4, 5, 6, 7])

    async def complete(self, chat):
        self.prepare(chat)
        calls = (
            [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}]
            if self.tool
            else []
        )
        finish = "length" if self.length else ("tool_calls" if calls else "stop")
        return AssistantResult(
            content="" if calls else "Hello from Shelf!",
            tool_calls=calls,
            finish_reason=finish,
            prompt_tokens=7,
            completion_tokens=11,
            cached_tokens=2,
            reasoning_content="Let me think." if (self.thinking and chat.enable_thinking) else "",
            reasoning_tokens=3 if (self.thinking and chat.enable_thinking) else 0,
            stop_sequence=self.stop_sequence,
        )

    async def stream(self, chat, prepared):
        if self.thinking and chat.enable_thinking:
            yield ReasoningDelta("Step 1. ")
            yield ReasoningDelta("Step 2.")
        if self.stream_error:
            raise RuntimeError("boom during stream")
        if self.tool:
            yield ToolCallDelta(0, "call_0", "get_weather", '{"city":')
            yield ToolCallDelta(0, "call_0", None, '"Tokyo"}')
            yield StreamDone("tool_calls", prompt_tokens=7, completion_tokens=9)
            return
        yield ContentDelta("Hello, ")
        yield ContentDelta("world!")
        finish = "length" if self.length else "stop"
        yield StreamDone(
            finish,
            prompt_tokens=7,
            completion_tokens=5,
            stop_sequence=self.stop_sequence,
        )


class TestTopLevelEnableThinking(unittest.TestCase):
    def _base(self, **extra):
        body = {
            "model": "shelf-test",
            "messages": [{"role": "user", "content": "hi"}],
        }
        body.update(extra)
        return body

    def test_top_level_false_and_true(self):
        req_false = parse_chat_request(self._base(enable_thinking=False))
        self.assertFalse(req_false.enable_thinking)
        req_true = parse_chat_request(self._base(enable_thinking=True))
        self.assertTrue(req_true.enable_thinking)

    def test_top_level_agrees_with_chat_template_kwargs(self):
        req = parse_chat_request(
            self._base(
                enable_thinking=False,
                chat_template_kwargs={"enable_thinking": False, "preserve_thinking": False},
            )
        )
        self.assertFalse(req.enable_thinking)
        self.assertFalse(req.preserve_thinking)

    def test_top_level_conflicts_with_chat_template_kwargs(self):
        with self.assertRaises(OpenAIProtocolError) as ctx:
            parse_chat_request(
                self._base(
                    enable_thinking=True,
                    chat_template_kwargs={"enable_thinking": False},
                )
            )
        self.assertEqual(ctx.exception.param, "enable_thinking")

    def test_top_level_non_bool_rejected(self):
        for bad in ("false", 0, 1, [], {}):
            with self.subTest(bad=bad):
                with self.assertRaises(OpenAIProtocolError) as ctx:
                    parse_chat_request(self._base(enable_thinking=bad))
                self.assertEqual(ctx.exception.param, "enable_thinking")


class TestAnthropicProtocolParsing(unittest.TestCase):
    def test_system_string_and_blocks_with_cache_control(self):
        req1 = parse_anthropic_request({
            "model": "shelf-test",
            "max_tokens": 64,
            "system": "Be concise.",
            "messages": [{"role": "user", "content": "Hi"}],
        })
        self.assertEqual(req1.messages[0], {"role": "system", "content": "Be concise."})
        self.assertEqual(req1.messages[1], {"role": "user", "content": "Hi"})

        req2 = parse_anthropic_request({
            "model": "shelf-test",
            "max_tokens": 64,
            "system": [
                {"type": "text", "text": "Part A", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Part B"},
            ],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi", "cache_control": {"type": "ephemeral"}}]}],
            "metadata": {"user_id": "u-1"},
            "anthropic_version": "2023-06-01",
        })
        self.assertEqual(req2.messages[0], {"role": "system", "content": "Part A\n\nPart B"})
        self.assertEqual(req2.messages[1], {"role": "user", "content": "Hi"})

    def test_thinking_config(self):
        req_on = parse_anthropic_request({
            "model": "shelf-test",
            "max_tokens": 512,
            "messages": [{"role": "user", "content": "Solve 2+2"}],
            "thinking": {"type": "enabled", "budget_tokens": 256},
        })
        self.assertTrue(req_on.enable_thinking)
        self.assertEqual(req_on.reasoning_budget_tokens, 256)

        req_off = parse_anthropic_request({
            "model": "shelf-test",
            "max_tokens": 512,
            "messages": [{"role": "user", "content": "Solve 2+2"}],
            "thinking": {"type": "disabled"},
        })
        self.assertFalse(req_off.enable_thinking)
        self.assertIsNone(req_off.reasoning_budget_tokens)

        with self.assertRaises(OpenAIProtocolError):
            parse_anthropic_request({
                "model": "shelf-test",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled", "budget_tokens": 100},
            })

    def test_tools_tool_choice_and_multi_turn_tool_result(self):
        body = {
            "model": "shelf-test",
            "max_tokens": 256,
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Look up weather",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "stop_sequences": ["END_A", "END_B", "END_C", "END_D", "END_E"],
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 40,
            "messages": [
                {"role": "user", "content": "Weather in Tokyo?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Need weather tool."},
                        {"type": "text", "text": "Checking..."},
                        {"type": "tool_use", "id": "toolu_abc", "name": "get_weather", "input": {"city": "Tokyo"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_abc",
                            "content": [{"type": "text", "text": "22C sunny"}],
                            "is_error": False,
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "text", "text": "Thanks! Summarize."},
                    ],
                },
            ],
        }
        req = parse_anthropic_request(body)
        self.assertEqual(req.tool_choice, "named")
        self.assertEqual(req.forced_tool_name, "get_weather")
        self.assertEqual(req.stop, ("END_A", "END_B", "END_C", "END_D", "END_E"))
        self.assertAlmostEqual(req.temperature, 0.2)
        self.assertAlmostEqual(req.top_p, 0.9)
        self.assertEqual(req.top_k, 40)
        self.assertEqual(req.tools[0]["function"]["name"], "get_weather")
        self.assertEqual(req.tools[0]["function"]["parameters"]["required"], ["city"])

        hf = openai_messages_to_hf(req.messages)
        self.assertEqual([m["role"] for m in hf], ["user", "assistant", "tool", "user"])
        self.assertEqual(hf[1]["reasoning_content"], "Need weather tool.")
        self.assertEqual(hf[2]["name"], "get_weather")
        self.assertEqual(hf[2]["content"], "22C sunny")
        self.assertEqual(hf[3]["content"], "Thanks! Summarize.")

    def test_tool_choice_variants(self):
        tools = [{"name": "ping", "input_schema": {"type": "object"}}]
        base = {"model": "shelf-test", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}], "tools": tools}
        self.assertEqual(parse_anthropic_request({**base, "tool_choice": {"type": "auto"}}).tool_choice, "auto")
        self.assertEqual(parse_anthropic_request({**base, "tool_choice": {"type": "any"}}).tool_choice, "required")
        self.assertEqual(parse_anthropic_request({**base, "tool_choice": {"type": "none"}}).tool_choice, "none")

    def test_thinking_and_tool_constraints(self):
        base = {"model": "shelf-test", "max_tokens": 32,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"name": "ping", "input_schema": {"type": "object"}}]}
        self.assertFalse(parse_anthropic_request(base).enable_thinking)
        for extra in (
            {"thinking": {"type": "enabled"}},
            {"thinking": {"type": "enabled", "budget_tokens": 32}},
            {"thinking": {"type": "enabled", "budget_tokens": True}},
            {"thinking": {"type": "enabled", "budget_tokens": 8}, "tool_choice": {"type": "any"}},
            {"tool_choice": {"type": "auto", "name": "ping"}},
            {"tool_choice": {"type": "tool", "name": "missing"}},
            {"tools": [{"name": "ping", "input_schema": {}, "defer_loading": True}]},
            {"messages": [{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "x", "signature": "opaque"}]}]},
        ):
            with self.subTest(extra=extra), self.assertRaises(OpenAIProtocolError) as ctx:
                parse_anthropic_request({**base, **extra})
            self.assertEqual(ctx.exception.status, 400)

    def test_tool_result_matching(self):
        call = {"type": "tool_use", "id": "one", "name": "ping", "input": {}}
        result = {"type": "tool_result", "tool_use_id": "one", "is_error": True, "content": "timeout"}
        assistant = {"role": "assistant", "content": [call]}
        user = {"role": "user", "content": [result]}
        base = {"model": "shelf-test", "max_tokens": 32}
        chat = parse_anthropic_request({**base, "messages": [assistant, user]})
        self.assertEqual(chat.messages[-1]["content"], "Error: timeout")
        for messages in ([user], [assistant], [assistant, {**user, "content": [result, result]}],
                         [{**assistant, "content": [call, call]}, user],
                         [assistant, {**user, "content": [{"type": "text", "text": "x"}, result]}]):
            with self.subTest(messages=messages), self.assertRaises(OpenAIProtocolError):
                parse_anthropic_request({**base, "messages": messages})

    def test_malformed_tool_input_is_not_replaced(self):
        for arguments in ("invalid", "[]", "null"):
            result = AssistantResult("", [{"function": {"name": "ping", "arguments": arguments}}],
                                     "tool_calls", 7, 3)
            with self.assertRaises(ValueError):
                encode_anthropic_message(SimpleNamespace(model="shelf-test"), result)

    def test_image_block_base64_converts_to_image_url_part(self):
        png_data = base64.b64encode(bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000001000000010804000000b51c0c02"
            "0000000b4944415478da6364f80f00010501012718e3660000000049454e44ae426082"
        )).decode("ascii")
        req = parse_anthropic_request({
            "model": "shelf-test",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": png_data},
                    },
                    {"type": "text", "text": "describe"},
                ],
            }],
        })
        self.assertEqual(len(req.messages), 1)
        content = req.messages[0]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(content[0], {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{png_data}"},
        })
        self.assertEqual(content[1], {"type": "text", "text": "describe"})

    def test_image_block_rejects_url_invalid_media_and_non_user_roles(self):
        bad_cases = [
            [{
                "role": "user",
                "content": [{
                    "type": "image",
                    "source": {"type": "url", "url": "https://example.com/a.png"},
                }],
            }],
            [{
                "role": "user",
                "content": [{
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/svg+xml", "data": "AAAA"},
                }],
            }],
            [{
                "role": "user",
                "content": [{
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "!!!not-base64!!!"},
                }],
            }],
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [{
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                    }],
                },
                {"role": "user", "content": "next"},
            ],
        ]
        for messages in bad_cases:
            with self.subTest(messages=messages):
                with self.assertRaises(OpenAIProtocolError) as ctx:
                    parse_anthropic_request({
                        "model": "shelf-test",
                        "max_tokens": 64,
                        "messages": messages,
                    })
                self.assertEqual(ctx.exception.status, 400)
                self.assertIn("image", ctx.exception.message.lower())

    def test_missing_or_invalid_max_tokens_rejected(self):
        for extra in ({}, {"max_tokens": 0}, {"max_tokens": -5}, {"max_tokens": True}):
            with self.subTest(extra=extra):
                with self.assertRaises(OpenAIProtocolError) as ctx:
                    parse_anthropic_request({
                        "model": "shelf-test",
                        "messages": [{"role": "user", "content": "hi"}],
                        **extra,
                    })
                self.assertEqual(ctx.exception.param, "max_tokens")

    def test_encode_non_streaming_stop_reasons(self):
        req = parse_anthropic_request({
            "model": "shelf-test",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        })
        res_stop_seq = AssistantResult("abc", [], "stop", 5, 3, stop_sequence="END")
        out_seq = encode_anthropic_message(req, res_stop_seq)
        self.assertEqual(out_seq["stop_reason"], "stop_sequence")
        self.assertEqual(out_seq["stop_sequence"], "END")

        res_len = AssistantResult("abc", [], "length", 5, 64)
        out_len = encode_anthropic_message(req, res_len)
        self.assertEqual(out_len["stop_reason"], "max_tokens")
        self.assertIsNone(out_len["stop_sequence"])


class TestCliApiKey(unittest.TestCase):
    def test_cli_api_key_default_env_and_override(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SHELF_API_KEY", None)
            opts = parse_args(["--model-dir", "models/unused"])
            self.assertIsNone(opts.api_key)

        with patch.dict(os.environ, {"SHELF_API_KEY": "env-key-1"}):
            opts = parse_args(["--model-dir", "models/unused"])
            self.assertEqual(opts.api_key, "env-key-1")

            opts_cli = parse_args(["--model-dir", "models/unused", "--api-key", "cli-key-2"])
            self.assertEqual(opts_cli.api_key, "cli-key-2")


class TestAuthAndAnthropicHTTP(unittest.IsolatedAsyncioTestCase):
    async def _make_client(self, *, api_key: str | None = None):
        service = FakeService()
        compute = FakeCompute()
        app = create_app(service, compute, api_key=api_key)
        client = HTTPClient(HTTPServer(app))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client, service, app

    async def test_client_max_size_is_16_mib(self):
        _, _, app = await self._make_client()
        self.assertEqual(app._client_max_size, 16 * 1024 * 1024)

    async def test_key_configuration_and_header_errors(self):
        for key in ("", " ", "a b", "非ASCII"):
            with self.assertRaises(ValueError):
                create_app(FakeService(), FakeCompute(), api_key=key)
        for value in ("", "   ", "a b", "非ASCII"):
            with patch.dict(os.environ, {"SHELF_API_KEY": "configured"}), self.assertRaises(SystemExit):
                parse_args(["--model-dir", "models/unused", "--api-key", value])
            with patch.dict(os.environ, {"SHELF_API_KEY": value}), self.assertRaises(SystemExit):
                parse_args(["--model-dir", "models/unused"])
        client, _, _ = await self._make_client(api_key="configured")
        for header in ({"x-api-key": "非ASCII"}, {"Authorization": "Bearer 非ASCII"}):
            response = await client.get("/v1/models", headers=header)
            self.assertEqual(response.status, 401)

    async def test_disconnect_while_waiting_for_first_token(self):
        for path in ("/v1/messages", "/v1/chat/completions", "/v1/responses"):
            with self.subTest(path=path):
                started, closed = asyncio.Event(), asyncio.Event()

                async def stalled(chat, prepared):
                    try:
                        started.set()
                        await asyncio.Future()
                        yield ContentDelta("unreachable")
                    finally:
                        closed.set()

                service = FakeService()
                service.stream = stalled
                runner = shelf_server._http_runner(create_app(service, FakeCompute()))
                await runner.setup()
                try:
                    site = web.TCPSite(runner, "127.0.0.1", 0)
                    await site.start()
                    url = f"http://127.0.0.1:{runner.addresses[0][1]}{path}"
                    payload = {"input": "x"} if path == "/v1/responses" else {
                        "messages": [{"role": "user", "content": "x"}], "max_tokens": 32}
                    async with ClientSession() as client:
                        async with asyncio.timeout(3):
                            response = await client.post(url, json={**payload, "model": "shelf-test", "stream": True})
                            self.assertEqual(response.status, 200)
                            await started.wait()
                            response.close()
                            await closed.wait()
                finally:
                    await runner.cleanup()

    async def test_oversize_rejected_before_body_and_during_chunked_read(self):
        client, service, _ = await self._make_client()
        reader, writer = await asyncio.open_connection(client.server.host, client.server.port)
        try:
            writer.write(b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 62914560\r\n\r\n")
            await writer.drain()
            self.assertIn(b" 413 ", await asyncio.wait_for(reader.readline(), 2))
        finally:
            writer.close()
            await writer.wait_closed()

        async def chunks():
            chunk = b" " * 65536
            for _ in range(257):
                yield chunk

        response = await client.post("/v1/messages", data=chunks())
        self.assertEqual(response.status, 413)
        self.assertIsNone(service.request)

    async def test_messages_size_error(self):
        client, _, _ = await self._make_client()
        r = await client.post("/v1/messages", data=io.BytesIO(b" " * (16 * 1024 * 1024 + 1)))
        self.assertEqual(r.status, 413)
        error = (await r.json())["error"]
        self.assertEqual(error["type"], "request_too_large")
        self.assertIn("16 MiB", error["message"])

    async def test_unsupported_tool_guarantees(self):
        base = {"model": "shelf-test", "max_tokens": 4,
                "messages": [{"role": "user", "content": "x"}]}
        for extra in ({"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
                      {"tools": [{"name": "f", "input_schema": {"type": "object"}, "strict": True}]}):
            with self.assertRaises(OpenAIProtocolError):
                parse_anthropic_request({**base, **extra})

    async def test_no_api_key_allows_unauthenticated_requests(self):
        client, _, _ = await self._make_client(api_key=None)
        r_health = await client.get("/health")
        self.assertEqual(r_health.status, 200)

        r_chat = await client.post("/v1/chat/completions", json={
            "model": "shelf-test",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": False,
        })
        self.assertEqual(r_chat.status, 200)

        r_msg = await client.post("/v1/messages", json={
            "model": "shelf-test",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(r_msg.status, 200)

    async def test_api_key_middleware_enforcement_and_bypass(self):
        secret = "test-secret-key-123"
        client, _, _ = await self._make_client(api_key=secret)

        self.assertEqual((await client.get("/health")).status, 200)
        self.assertEqual((await client.get("/readiness")).status, 200)

        self.assertEqual((await client.post("/health")).status, 401)

        for headers in ({}, {"Authorization": "Bearer wrong"}, {"x-api-key": "wrong"}, {"Authorization": "Basic abc"}):
            resp = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "shelf-test", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(resp.status, 401)
            body = await resp.json()
            self.assertEqual(body, {
                "error": {
                    "message": "Invalid API key",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            })

        for headers in ({}, {"x-api-key": "wrong"}, {"Authorization": "Bearer wrong"}):
            resp = await client.post(
                "/v1/messages",
                headers=headers,
                json={"model": "shelf-test", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(resp.status, 401)
            body = await resp.json()
            self.assertEqual(body, {
                "type": "error",
                "error": {
                    "type": "authentication_error",
                    "message": "invalid x-api-key",
                },
            })

        for headers in ({"Authorization": f"Bearer {secret}"}, {"x-api-key": secret}):
            r_chat = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "shelf-test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "enable_thinking": False,
                },
            )
            self.assertEqual(r_chat.status, 200)

            r_msg = await client.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": "shelf-test",
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            self.assertEqual(r_msg.status, 200)

    async def test_anthropic_non_streaming_text_and_thinking(self):
        client, service, _ = await self._make_client()
        resp = await client.post("/v1/messages", json={
            "model": "shelf-test",
            "max_tokens": 128,
            "system": "Be helpful.",
            "thinking": {"type": "enabled", "budget_tokens": 64},
            "messages": [{"role": "user", "content": "Hi"}],
        })
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertTrue(data["id"].startswith("msg_"))
        self.assertEqual(data["type"], "message")
        self.assertEqual(data["role"], "assistant")
        self.assertEqual(data["model"], "shelf-test")
        self.assertEqual(data["stop_reason"], "end_turn")
        self.assertIsNone(data["stop_sequence"])
        self.assertEqual(data["usage"], {"input_tokens": 7, "output_tokens": 11})
        self.assertEqual(data["content"], [
            {"type": "thinking", "thinking": "Let me think."},
            {"type": "text", "text": "Hello from Shelf!"},
        ])
        self.assertEqual(service.request.reasoning_budget_tokens, 64)

    async def test_anthropic_non_streaming_tool_use(self):
        client, service, _ = await self._make_client()
        service.tool = True
        service.thinking = False
        resp = await client.post("/v1/messages", json={
            "model": "shelf-test",
            "max_tokens": 128,
            "tools": [{
                "name": "get_weather",
                "description": "Weather lookup",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }],
            "messages": [{"role": "user", "content": "Tokyo weather"}],
        })
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertEqual(data["stop_reason"], "tool_use")
        self.assertEqual(len(data["content"]), 1)
        block = data["content"][0]
        self.assertEqual(block["type"], "tool_use")
        self.assertTrue(block["id"].startswith("toolu_"))
        self.assertEqual(block["name"], "get_weather")
        self.assertEqual(block["input"], {"city": "Tokyo"})

    async def test_anthropic_streaming_thinking_and_text(self):
        client, _, _ = await self._make_client()
        resp = await client.post("/v1/messages", json={
            "model": "shelf-test",
            "max_tokens": 128,
            "thinking": {"type": "enabled", "budget_tokens": 64},
            "stream": True,
            "messages": [{"role": "user", "content": "Hi"}],
        })
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.headers["Content-Type"], "text/event-stream")
        frames = parse_sse_frames(await resp.text())
        names = [name for name, _ in frames]
        self.assertEqual(names, [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ])
        self.assertEqual(frames[0][1]["message"]["usage"]["input_tokens"], 7)
        self.assertEqual(frames[1][1]["content_block"], {"type": "thinking", "thinking": ""})
        self.assertEqual(frames[2][1]["delta"], {"type": "thinking_delta", "thinking": "Step 1. "})
        self.assertEqual(frames[3][1]["delta"], {"type": "thinking_delta", "thinking": "Step 2."})
        self.assertEqual(frames[4][1]["index"], 0)
        self.assertEqual(frames[5][1]["index"], 1)
        self.assertEqual(frames[5][1]["content_block"], {"type": "text", "text": ""})
        self.assertEqual(frames[6][1]["delta"], {"type": "text_delta", "text": "Hello, "})
        self.assertEqual(frames[7][1]["delta"], {"type": "text_delta", "text": "world!"})
        self.assertEqual(frames[8][1]["index"], 1)
        self.assertEqual(frames[9][1]["delta"], {"stop_reason": "end_turn", "stop_sequence": None})
        self.assertEqual(frames[9][1]["usage"]["output_tokens"], 5)
        self.assertEqual(frames[10][1], {"type": "message_stop"})

    async def test_anthropic_streaming_tool_use_and_stop_sequence(self):
        client, service, _ = await self._make_client()
        service.tool = True
        service.thinking = False
        resp = await client.post("/v1/messages", json={
            "model": "shelf-test",
            "max_tokens": 128,
            "stream": True,
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "Weather"}],
        })
        self.assertEqual(resp.status, 200)
        frames = parse_sse_frames(await resp.text())
        names = [name for name, _ in frames]
        self.assertEqual(names, [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ])
        start_block = frames[1][1]["content_block"]
        self.assertEqual(start_block["type"], "tool_use")
        self.assertTrue(start_block["id"].startswith("toolu_"))
        self.assertEqual(start_block["name"], "get_weather")
        self.assertEqual(start_block["input"], {})
        partial = frames[2][1]["delta"]["partial_json"] + frames[3][1]["delta"]["partial_json"]
        self.assertEqual(json.loads(partial), {"city": "Tokyo"})
        self.assertEqual(frames[5][1]["delta"], {"stop_reason": "tool_use", "stop_sequence": None})

        service.tool = False
        service.stop_sequence = "STOP_HERE"
        resp2 = await client.post("/v1/messages", json={
            "model": "shelf-test",
            "max_tokens": 128,
            "stream": True,
            "stop_sequences": ["STOP_HERE"],
            "messages": [{"role": "user", "content": "Say stop"}],
        })
        frames2 = parse_sse_frames(await resp2.text())
        msg_delta = [payload for name, payload in frames2 if name == "message_delta"][0]
        self.assertEqual(msg_delta["delta"], {"stop_reason": "stop_sequence", "stop_sequence": "STOP_HERE"})

    async def test_anthropic_error_responses(self):
        client, service, _ = await self._make_client()

        r404 = await client.post("/v1/messages", json={
            "model": "wrong-model",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(r404.status, 404)
        self.assertEqual((await r404.json())["error"]["type"], "not_found_error")

        r400 = await client.post("/v1/messages", json={
            "model": "shelf-test",
            "max_tokens": 32,
            "messages": [{
                "role": "user",
                "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}],
            }],
        })
        self.assertEqual(r400.status, 400)
        self.assertEqual((await r400.json())["error"]["type"], "invalid_request_error")

        service.unavailable = True
        r503 = await client.post("/v1/messages", json={
            "model": "shelf-test",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(r503.status, 503)
        self.assertEqual((await r503.json())["error"]["type"], "overloaded_error")

        service.unavailable = False
        service.stream_error = True
        r_err = await client.post("/v1/messages", json={
            "model": "shelf-test",
            "max_tokens": 32,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        })
        frames = parse_sse_frames(await r_err.text())
        self.assertEqual(frames[-1][0], "error")
        self.assertEqual(frames[-1][1]["type"], "error")
        self.assertEqual(frames[-1][1]["error"]["type"], "api_error")
        self.assertNotIn("boom", str(frames))


if __name__ == "__main__":
    unittest.main()
