#!/usr/bin/env python3
"""Chat Completions / Responses 入力型・空文字検証の HTTP 400 回帰テスト（GPU / model 不要）。"""

from __future__ import annotations

import site
import sys
import unittest
from pathlib import Path

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/apps/server"))
sys.path.insert(0, str(ROOT / "src/apps/common"))

from aiohttp.test_utils import TestClient, TestServer
from shelf_server import create_app
from serverlib.chat_service import AssistantResult, ContentDelta, StreamDone
from serverlib.openai_protocol import (
    OpenAIProtocolError,
    normalize_tools,
    openai_messages_to_hf,
    parse_chat_request,
)
from serverlib.responses_protocol import parse_responses_request


class FakeService:
    model_name = "shelf"
    inference_budget_ceiling = 128
    max_seq_len = 1024

    def prepare(self, chat):
        openai_messages_to_hf(chat.messages)
        return None

    async def complete(self, chat):
        self.prepare(chat)
        return AssistantResult("ok", [], "stop", 4, 2, 0)

    async def stream(self, chat, prepared):
        yield ContentDelta("ok")
        yield StreamDone("stop", 4, 2, 0)

    async def shutdown(self):
        pass


INVALID_NAMES = ("", None, 123, True, ["f"], {"x": 1})
INVALID_ROLES = (["user"], {"role": "user"}, 123, True, None, "", "moderator")


class ServerInputTypeValidationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.service = FakeService()
        self.client = TestClient(TestServer(create_app(self.service, self.service)))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    async def assert_400(self, path, payload):
        for stream in (False, True):
            response = await self.client.post(path, json={**payload, "stream": stream})
            text = await response.text()
            self.assertEqual(response.status, 400, text)
            data = await response.json()
            self.assertEqual(data["error"]["type"], "invalid_request_error", text)

    async def test_valid_inputs_preserved(self):
        chat_payload = {
            "model": "shelf",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "developer", "content": "dev"},
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": '{"temp":20}'},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {"type": "object"}},
                },
                {
                    "type": "function",
                    "function": {
                        "name": "strict_fn",
                        "strict": True,
                        "parameters": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "additionalProperties": False,
                        },
                    },
                },
            ],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        }
        non_strict_chat = {
            "model": "shelf",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "mcp.weather", "strict": False, "parameters": {"type": "object"}},
                }
            ],
            "tool_choice": "auto",
        }
        responses_payload = {
            "model": "shelf",
            "instructions": "sys",
            "input": [
                {"role": "developer", "content": "dev"},
                {"role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
                {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
            ],
            "tools": [
                {"type": "function", "name": "mcp.weather", "strict": False, "parameters": {"type": "object"}},
                {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            ],
            "tool_choice": {"type": "function", "name": "get_weather"},
        }
        for path, payload in (
            ("/v1/chat/completions", chat_payload),
            ("/v1/chat/completions", non_strict_chat),
            ("/v1/responses", responses_payload),
        ):
            for stream in (False, True):
                response = await self.client.post(path, json={**payload, "stream": stream})
                self.assertEqual(response.status, 200, await response.text())
                await response.read()

    async def test_rejects_invalid_roles(self):
        for bad_role in INVALID_ROLES:
            with self.subTest(endpoint="chat", role=bad_role):
                await self.assert_400("/v1/chat/completions", {
                    "model": "shelf",
                    "messages": [{"role": bad_role, "content": "hi"}],
                })
        for bad_role in (*INVALID_ROLES, "tool"):
            with self.subTest(endpoint="responses", role=bad_role):
                await self.assert_400("/v1/responses", {
                    "model": "shelf",
                    "input": [{"role": bad_role, "content": "hi"}],
                })

    async def test_chat_rejects_invalid_function_names(self):
        for bad_name in INVALID_NAMES:
            with self.subTest(name=bad_name):
                for choice in ("auto", {"type": "function", "function": {"name": "f"}}):
                    await self.assert_400("/v1/chat/completions", {
                        "model": "shelf",
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": [{"type": "function", "function": {"name": bad_name}}],
                        "tool_choice": choice,
                    })
                await self.assert_400("/v1/chat/completions", {
                    "model": "shelf",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [
                        {"type": "function", "function": {"name": "f"}},
                        {"type": "function", "function": {"name": bad_name, "strict": False}},
                    ],
                    "tool_choice": {"type": "function", "function": {"name": "f"}},
                })
                await self.assert_400("/v1/chat/completions", {
                    "model": "shelf",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "f"}}],
                    "tool_choice": {"type": "function", "function": {"name": bad_name}},
                })
                await self.assert_400("/v1/chat/completions", {
                    "model": "shelf",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": bad_name, "arguments": "{}"}}
                            ],
                        },
                    ],
                })
        for bad_fn in ({}, ["not_dict"]):
            await self.assert_400("/v1/chat/completions", {
                "model": "shelf",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": bad_fn}],
            })
        await self.assert_400("/v1/chat/completions", {
            "model": "shelf",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": ["not_dict"]}],
                },
            ],
        })

    async def test_responses_rejects_invalid_function_names(self):
        for bad_name in INVALID_NAMES:
            with self.subTest(name=bad_name):
                for choice in (None, {"type": "function", "name": "f"}):
                    extra = {"tool_choice": choice} if choice is not None else {}
                    await self.assert_400("/v1/responses", {
                        "model": "shelf",
                        "input": "hi",
                        "tools": [{"type": "function", "name": bad_name}],
                        **extra,
                    })
                await self.assert_400("/v1/responses", {
                    "model": "shelf",
                    "input": "hi",
                    "tools": [
                        {"type": "function", "name": "f"},
                        {"type": "function", "name": bad_name, "strict": False},
                    ],
                    "tool_choice": {"type": "function", "name": "f"},
                })
                await self.assert_400("/v1/responses", {
                    "model": "shelf",
                    "input": "hi",
                    "tools": [{"type": "function", "name": "f"}],
                    "tool_choice": {"type": "function", "name": bad_name},
                })
                await self.assert_400("/v1/responses", {
                    "model": "shelf",
                    "input": [
                        {"type": "function_call", "call_id": "c1", "name": bad_name, "arguments": "{}"}
                    ],
                })
        await self.assert_400("/v1/responses", {
            "model": "shelf",
            "input": "hi",
            "tools": [{"type": "function"}],
        })

    def test_protocol_helpers_contract(self):
        for bad_role in INVALID_ROLES:
            with self.assertRaises(OpenAIProtocolError) as ctx:
                parse_chat_request({"model": "shelf", "messages": [{"role": bad_role, "content": "hi"}]})
            self.assertEqual(ctx.exception.status, 400)
            with self.assertRaises(OpenAIProtocolError) as ctx:
                openai_messages_to_hf([{"role": bad_role, "content": "hi"}])
            self.assertEqual(ctx.exception.status, 400)

        for bad_name in INVALID_NAMES:
            with self.assertRaises(OpenAIProtocolError) as ctx:
                normalize_tools([{"type": "function", "function": {"name": bad_name}}])
            self.assertEqual(ctx.exception.status, 400)
            with self.assertRaises(OpenAIProtocolError) as ctx:
                parse_chat_request({
                    "model": "shelf",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": bad_name}}],
                        },
                    ],
                })
            self.assertEqual(ctx.exception.status, 400)
            with self.assertRaises(OpenAIProtocolError) as ctx:
                openai_messages_to_hf([
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": bad_name}}],
                    }
                ])
            self.assertEqual(ctx.exception.status, 400)
            with self.assertRaises(OpenAIProtocolError) as ctx:
                parse_responses_request(
                    {
                        "model": "shelf",
                        "input": "hi",
                        "tools": [{"type": "function", "name": bad_name}],
                    },
                    inference_budget_tokens=128,
                )
            self.assertEqual(ctx.exception.status, 400)


if __name__ == "__main__":
    unittest.main()
