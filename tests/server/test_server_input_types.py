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
    parse_stop,
    parse_tool_choice,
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

    async def test_required_names_are_valid_and_unique(self):
        for names in (["bad>name"], ["x" * 65], ["valid", "bad name"], ["same", "same"]):
            functions = [{"name": name} for name in names]
            with self.subTest(names=names):
                await self.assert_400("/v1/chat/completions", {
                    "model": "shelf", "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": f} for f in functions],
                    "tool_choice": "required",
                })
                await self.assert_400("/v1/responses", {
                    "model": "shelf", "input": "hi",
                    "tools": [{"type": "function", **f} for f in functions],
                    "tool_choice": "required",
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


class ProtocolBoundaryUnitTests(unittest.TestCase):
    BASE = {"model": "shelf", "messages": [{"role": "user", "content": "hi"}]}

    def test_parse_stop_boundaries(self):
        self.assertEqual(parse_stop(None), ())
        self.assertEqual(parse_stop("STOP"), ("STOP",))
        self.assertEqual(parse_stop(["a", "b", "c", "d"]), ("a", "b", "c", "d"))
        for bad in ("", [], ["a"] * 5, [""], [1], ["a", 2]):
            with self.subTest(stop=bad):
                with self.assertRaises(OpenAIProtocolError):
                    parse_stop(bad)

    def test_parse_tool_choice_boundaries(self):
        self.assertEqual(parse_tool_choice(None), ("auto", None))
        self.assertEqual(parse_tool_choice("required"), ("required", None))
        self.assertEqual(
            parse_tool_choice({"type": "function", "function": {"name": "f"}}),
            ("named", "f"))
        for bad in ("forced", {"type": "function"},
                    {"type": "function", "function": {"name": ""}},
                    {"type": "function", "function": {"name": "f", "extra": 1}},
                    {"type": "other", "function": {"name": "f"}},
                    {"type": "function", "function": "f"}, 42):
            with self.subTest(choice=bad):
                with self.assertRaises(OpenAIProtocolError):
                    parse_tool_choice(bad)

    def test_normalize_tools_rejects_invalid_structure(self):
        valid = {"type": "function", "function": {"name": "f"}}
        for tools, param in (
            ("not-an-array", "tools"),
            (42, "tools"),
            (valid, "tools"),
            ([], "tools"),
            ([valid, "not-an-object"], "tools[1]"),
            ([{"type": "web_search", "function": {"name": "f"}}], "tools[0].type"),
            ([{"type": "function", "function": []}], "tools[0].function.name"),
            ([{"type": "function", "function": {}}], "tools[0].function.name"),
            ([{"type": "function", "function": {"name": ""}}], "tools[0].function.name"),
            ([{"type": "function", "function": {"name": None}}], "tools[0].function.name"),
        ):
            with self.subTest(tools=tools):
                with self.assertRaises(OpenAIProtocolError) as ctx:
                    normalize_tools(tools)
                self.assertEqual(ctx.exception.status, 400)
                self.assertEqual(ctx.exception.param, param)

    def test_normalize_tools_rejects_invalid_strict_fields(self):
        for fields, param in (
            ({"strict": "yes"}, "tools[0].function.strict"),
            ({"strict": 1}, "tools[0].function.strict"),
            ({"strict": True, "parameters": []}, "tools[0].function.parameters"),
        ):
            with self.subTest(fields=fields):
                with self.assertRaises(OpenAIProtocolError) as ctx:
                    normalize_tools([{"type": "function", "function": {"name": "f", **fields}}])
                self.assertEqual(ctx.exception.status, 400)
                self.assertEqual(ctx.exception.param, param)
                self.assertEqual(ctx.exception.code, "unsupported_parameter")

    def test_normalize_tools_preserves_only_enabled_strict(self):
        schema = {"type": "object", "additionalProperties": False}
        normalized = normalize_tools([
            {"type": "function", "function": {"name": "f", "description": "d"}},
            {"type": "function", "function": {"name": "g", "strict": False}},
            {"type": "function", "function": {"name": "h", "strict": True, "parameters": schema}},
        ])
        self.assertEqual(normalized, [
            {"type": "function", "function": {"name": "f", "description": "d"}},
            {"type": "function", "function": {"name": "g"}},
            {"type": "function", "function": {"name": "h", "strict": True, "parameters": schema}},
        ])

    def test_sampling_number_boundaries(self):
        for key, bad in (("temperature", -1), ("temperature", True),
                         ("temperature", float("nan")), ("temperature", float("inf")),
                         ("temperature", 1e39), ("temperature", "0.5"),
                         ("top_p", 0), ("top_p", 1.5), ("top_p", -0.1),
                         ("min_p", 2), ("top_k", -1)):
            with self.subTest(key=key, bad=bad):
                with self.assertRaises(OpenAIProtocolError):
                    parse_chat_request({**self.BASE, key: bad})

    def test_float32_underflow_boundary(self):
        for key in ("temperature", "top_p", "min_p"):
            for nested in (False, True):
                def request(value):
                    settings = {key: value}
                    return parse_chat_request({**self.BASE, **({"post_thinking": settings} if nested else settings)})

                with self.subTest(key=key, nested=nested):
                    with self.assertRaises(OpenAIProtocolError) as ctx:
                        request(2 ** -150)
                    self.assertEqual(ctx.exception.param, f"post_thinking.{key}" if nested else key)
                    parsed = request(2 ** -149)
                    self.assertEqual(getattr(parsed.post_thinking if nested else parsed, key), 2 ** -149)

    def test_seed_integer_boundaries(self):
        for bad in (True, 1.5, 2 ** 63, -(2 ** 63) - 1):
            with self.subTest(seed=bad):
                with self.assertRaises(OpenAIProtocolError):
                    parse_chat_request({**self.BASE, "seed": bad})
        self.assertEqual(parse_chat_request({**self.BASE, "seed": 0}).seed, 0)
        self.assertEqual(parse_chat_request({**self.BASE, "seed": -(2 ** 63)}).seed,
                         -(2 ** 63))

    def test_max_new_tokens_boundaries(self):
        for bad in (0, -1, 1.5, 2 ** 63, "8", True):
            with self.subTest(max_tokens=bad):
                with self.assertRaises(OpenAIProtocolError):
                    parse_chat_request({**self.BASE, "max_tokens": bad},
                                       inference_budget_tokens=128)
        with self.assertRaises(OpenAIProtocolError):
            parse_chat_request({**self.BASE, "max_tokens": 8,
                                "max_completion_tokens": 16},
                               inference_budget_tokens=128)
        self.assertEqual(
            parse_chat_request({**self.BASE, "max_completion_tokens": 1000},
                               inference_budget_tokens=128).max_new_tokens, 128)

    def test_numeric_acceptance_boundaries(self):
        self.assertEqual(parse_chat_request({**self.BASE, "seed": 2 ** 63 - 1}).seed,
                         2 ** 63 - 1)
        for top_k in (0, 2 ** 32 - 1):
            with self.subTest(top_k=top_k):
                self.assertEqual(
                    parse_chat_request({**self.BASE, "top_k": top_k}).top_k, top_k)
        self.assertEqual(
            parse_chat_request({**self.BASE, "max_completion_tokens": 2 ** 63 - 1},
                               inference_budget_tokens=128).max_new_tokens, 128)
        self.assertEqual(
            parse_chat_request({**self.BASE, "max_tokens": 16,
                                "max_completion_tokens": 16},
                               inference_budget_tokens=128).max_new_tokens, 16)

    def test_assistant_reasoning_field_contract(self):
        def hf(**extra):
            return openai_messages_to_hf(
                [{"role": "assistant", "content": "x", **extra}])

        with self.assertRaises(OpenAIProtocolError) as ctx:
            hf(reasoning_content="a", reasoning="b")
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.param, "messages")

        for bad in (5, True, ["a"], {"a": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(OpenAIProtocolError):
                    hf(reasoning_content=bad)
                with self.assertRaises(OpenAIProtocolError):
                    hf(reasoning=bad)

        self.assertEqual(hf(reasoning_content="same", reasoning="same")[0]["reasoning_content"],
                         "same")
        self.assertEqual(hf(reasoning="alias")[0]["reasoning_content"], "alias")
        self.assertNotIn("reasoning_content", hf()[0])

    def test_tool_call_arguments_json_boundaries(self):
        def hf(arguments):
            return openai_messages_to_hf(
                [{"role": "assistant", "content": "",
                  "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "f", "arguments": arguments}}]}])

        for bad in ("not json", "[1, 2]", "null", "42"):
            with self.subTest(arguments=bad):
                with self.assertRaises(OpenAIProtocolError) as ctx:
                    hf(bad)
                self.assertEqual(ctx.exception.status, 400)
                self.assertEqual(ctx.exception.param, "messages")
        for empty in ("", "   "):
            with self.subTest(arguments=empty):
                self.assertEqual(hf(empty)[0]["tool_calls"][0]["function"]["arguments"], {})
        self.assertEqual(hf({"a": 1})[0]["tool_calls"][0]["function"]["arguments"],
                         {"a": 1})


if __name__ == "__main__":
    unittest.main()
