import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/apps/server"))
sys.path.insert(0, str(ROOT / "src/apps/common"))

from serverlib.chat_service import ChatService
from serverlib.compute_client import AsyncComputeClient
from serverlib.openai_protocol import (
    OpenAIProtocolError,
    PostThinkingSampling,
    parse_chat_request,
)
from serverlib.responses_protocol import parse_responses_request
from shelf_server import create_app, resolve_default_presence_penalty


class FakeTokenizer:
    def __init__(self, *, hy4=False):
        self._shelf_hy4 = hy4

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
        **kwargs,
    ):
        return [1, 248068, 2] if enable_thinking else [1, 248068, 248069, 2]

    def encode(self, text, add_special_tokens=False):
        if text == "<think>":
            return [248068]
        if text == "</think>":
            return [248069]
        return [10]

    def decode(self, ids, skip_special_tokens=False):
        mapping = {248068: "<think>", 248069: "</think>", 10: "ok"}
        return "".join(mapping.get(int(i), "x") for i in ids)


class FakeCompute:
    def __init__(self):
        self.generate_calls = []
        self.stream_calls = []

    async def generate(self, *args, **kwargs):
        self.generate_calls.append((args, kwargs))
        return {"generated_ids": [248069, 10], "finish_reason": "stop"}

    async def generate_stream(self, *args, **kwargs):
        self.stream_calls.append((args, kwargs))
        yield {"token_id": 248069}
        yield {"token_id": 10}
        yield {"done": {"generated_ids": [248069, 10], "finish_reason": "stop"}}


class ServerPresencePenaltyTest(unittest.TestCase):
    def _chat(self, **extra):
        body = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "seed": 42,
        }
        body.update(extra)
        return body

    def _responses(self, **extra):
        body = {
            "model": "qwen4",
            "input": "hi",
            "seed": 42,
        }
        body.update(extra)
        return body

    def test_chat_valid_values(self):
        self.assertEqual(parse_chat_request(self._chat()).presence_penalty, 0.0)
        self.assertEqual(parse_chat_request(self._chat(presence_penalty=None)).presence_penalty, 0.0)
        self.assertEqual(parse_chat_request(self._chat(presence_penalty=0)).presence_penalty, 0.0)
        self.assertEqual(parse_chat_request(self._chat(presence_penalty=-0.0)).presence_penalty, 0.0)
        for val in (-2, -2.0, -1.25, -0.5, 0.5, 1.5, 2, 2.0):
            req = parse_chat_request(self._chat(presence_penalty=val))
            self.assertEqual(req.presence_penalty, float(val))

    def test_chat_invalid_values(self):
        bad_values = [
            True,
            False,
            "0.5",
            [],
            {},
            float("nan"),
            float("inf"),
            float("-inf"),
            -2.0001,
            2.0001,
            -10,
            10,
        ]
        for val in bad_values:
            with self.assertRaises(OpenAIProtocolError) as ctx:
                parse_chat_request(self._chat(presence_penalty=val))
            self.assertEqual(ctx.exception.status, 400)
            self.assertEqual(ctx.exception.param, "presence_penalty")

    def test_responses_valid_and_invalid_values(self):
        req_default = parse_responses_request(self._responses(), inference_budget_tokens=4096)
        self.assertEqual(req_default.presence_penalty, 0.0)
        req_null = parse_responses_request(
            self._responses(presence_penalty=None), inference_budget_tokens=4096
        )
        self.assertEqual(req_null.presence_penalty, 0.0)
        for val in (-2.0, -0.75, 0.0, 1.25, 2.0):
            req = parse_responses_request(
                self._responses(presence_penalty=val), inference_budget_tokens=4096
            )
            self.assertEqual(req.presence_penalty, float(val))

        for val in (True, "1.0", float("nan"), float("inf"), -2.5, 2.5):
            with self.assertRaises(OpenAIProtocolError) as ctx:
                parse_responses_request(
                    self._responses(presence_penalty=val), inference_budget_tokens=4096
                )
            self.assertEqual(ctx.exception.status, 400)
            self.assertEqual(ctx.exception.param, "presence_penalty")

    def test_post_thinking_presence_penalty(self):
        req_inherit = parse_chat_request(
            self._chat(presence_penalty=1.2, post_thinking={"temperature": 0.6})
        )
        self.assertEqual(
            req_inherit.post_thinking,
            PostThinkingSampling(
                temperature=0.6, top_p=1.0, min_p=0.0, top_k=0, presence_penalty=1.2
            ),
        )
        self.assertEqual(req_inherit.post_thinking.to_wire()["presence_penalty"], 1.2)

        req_override_zero = parse_chat_request(
            self._chat(presence_penalty=1.2, post_thinking={"presence_penalty": 0.0})
        )
        self.assertEqual(req_override_zero.post_thinking.presence_penalty, 0.0)
        self.assertEqual(req_override_zero.post_thinking.to_wire()["presence_penalty"], 0.0)

        req_null = parse_chat_request(
            self._chat(presence_penalty=1.2, post_thinking={"presence_penalty": None})
        )
        self.assertEqual(req_null.post_thinking.presence_penalty, 0.0)
        self.assertEqual(parse_chat_request(self._chat(presence_penalty=1e-70)).presence_penalty, 0.0)
        for bad in (True, "0.5", float("nan"), float("inf"), -2.1, 2.1):
            with self.assertRaises(OpenAIProtocolError) as ctx:
                parse_chat_request(self._chat(post_thinking={"presence_penalty": bad}))
            self.assertEqual(ctx.exception.status, 400)
            self.assertEqual(ctx.exception.param, "post_thinking.presence_penalty")

    def test_service_and_wire_plumbing(self):
        tok = FakeTokenizer()
        compute = FakeCompute()
        service = ChatService(
            processor=tok,
            compute=compute,
            model_name="qwen4",
            max_seq_len=1024,
            reasoning_open_token=248068,
            reasoning_close_token=248069,
            supports_reasoning=True,
        )

        req_zero = parse_chat_request(self._chat())
        asyncio.run(service.complete(req_zero))
        self.assertNotIn("presence_penalty", compute.generate_calls[0][1])

        req_pos = parse_chat_request(self._chat(presence_penalty=0.8))
        asyncio.run(service.complete(req_pos))
        self.assertEqual(compute.generate_calls[1][1]["presence_penalty"], 0.8)

        async def drain(req):
            items = []
            async for ev in service.stream(req):
                items.append(ev)
            return items

        asyncio.run(drain(req_zero))
        self.assertNotIn("presence_penalty", compute.stream_calls[0][1])
        asyncio.run(drain(req_pos))
        self.assertEqual(compute.stream_calls[1][1]["presence_penalty"], 0.8)

        hy4_service = ChatService(
            processor=FakeTokenizer(hy4=True),
            compute=compute,
            model_name="hy4",
            max_seq_len=1024,
            reasoning_close_token=-1,
            supports_reasoning=True,
        )
        hy4_service.prepare(req_zero)
        with self.assertRaises(OpenAIProtocolError) as ctx:
            hy4_service.prepare(req_pos)
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.param, "presence_penalty")
        self.assertEqual(ctx.exception.code, "unsupported_parameter")

    def test_compute_client_wire_payload(self):
        client = AsyncComputeClient(["/bin/true"])
        sent = []

        async def capture(payload):
            sent.append(payload)

        client._send = capture

        asyncio.run(client._send_generate(1, [1, 2], 8, 0.0, 1.0, 0.0, 0, 42))
        self.assertNotIn("presence_penalty", sent[0])

        asyncio.run(
            client._send_generate(2, [1, 2], 8, 0.7, 0.95, 0.0, 20, 42, presence_penalty=-1.25)
        )
        self.assertEqual(sent[1]["presence_penalty"], -1.25)

    def test_qwen4_default_presence_penalty_resolution(self):
        for cfg in (
            {"model_type": "qwen4"},
            {"model_type": "qwen4_moe"},
            {"model_type": "qwen4_moe_text"},
            {"model_type": "qwen4_moe_vision"},
            {"text_config": {"model_type": "qwen4_moe_text"}},
            {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]},
            {"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForConditionalGeneration"],
             "text_config": {"model_type": "qwen4_exp_text"}},
            {"model_type": "qwen4_exp_text"},
            {"text_config": {"model_type": "qwen4_exp_text"}},
        ):
            self.assertEqual(resolve_default_presence_penalty(cfg, None), 1.5)
            self.assertEqual(resolve_default_presence_penalty(cfg, 0.0), 0.0)
            self.assertEqual(resolve_default_presence_penalty(cfg, 0.5), 0.5)
        for cfg in (
            {"model_type": "qwen3_5"},
            {"model_type": "plamo3"},
            {"model_type": "hy_v4_flash"},
            {},
        ):
            self.assertEqual(resolve_default_presence_penalty(cfg, None), 0.0)
        self.assertEqual(
            resolve_default_presence_penalty({"model_type": "qwen3_5"}, 0.75), 0.75
        )
        self.assertEqual(
            resolve_default_presence_penalty({"model_type": "qwen4_moe"}, None, non_reasoning=True),
            0.0,
        )
        self.assertEqual(
            resolve_default_presence_penalty({"model_type": "qwen4_moe"}, None, is_hy4=True),
            0.0,
        )

    def test_qwen4_default_auto_post_thinking_zero(self):
        tok = FakeTokenizer()
        compute = FakeCompute()
        service = ChatService(
            processor=tok,
            compute=compute,
            model_name="qwen4",
            max_seq_len=1024,
            reasoning_open_token=248068,
            reasoning_close_token=248069,
            supports_reasoning=True,
            default_presence_penalty=1.5,
        )

        req_omitted = parse_chat_request(self._chat(), default_presence_penalty=1.5)
        self.assertEqual(req_omitted.presence_penalty, 1.5)
        self.assertFalse(req_omitted.presence_penalty_given)
        prepared = service.prepare(req_omitted)
        self.assertEqual(
            prepared.post_thinking,
            PostThinkingSampling(
                temperature=0.0, top_p=1.0, min_p=0.0, top_k=0, presence_penalty=0.0
            ),
        )
        asyncio.run(service.complete(req_omitted))
        self.assertEqual(compute.generate_calls[-1][1]["presence_penalty"], 1.5)
        self.assertEqual(
            compute.generate_calls[-1][1]["post_thinking"]["presence_penalty"], 0.0
        )

        req_null = parse_chat_request(
            self._chat(presence_penalty=None), default_presence_penalty=1.5
        )
        prepared_null = service.prepare(req_null)
        self.assertEqual(req_null.presence_penalty, 1.5)
        self.assertEqual(prepared_null.post_thinking.presence_penalty, 0.0)

        req_explicit_zero = parse_chat_request(
            self._chat(presence_penalty=0.0), default_presence_penalty=1.5
        )
        self.assertEqual(req_explicit_zero.presence_penalty, 0.0)
        self.assertTrue(req_explicit_zero.presence_penalty_given)
        prepared_zero = service.prepare(req_explicit_zero)
        self.assertIsNone(prepared_zero.post_thinking)
        asyncio.run(service.complete(req_explicit_zero))
        self.assertNotIn("presence_penalty", compute.generate_calls[-1][1])
        self.assertNotIn("post_thinking", compute.generate_calls[-1][1])

        req_pt_temp = parse_chat_request(
            self._chat(temperature=1.0, post_thinking={"temperature": 0.6}),
            default_presence_penalty=1.5,
        )
        prepared_pt_temp = service.prepare(req_pt_temp)
        self.assertEqual(prepared_pt_temp.post_thinking.temperature, 0.6)
        self.assertEqual(prepared_pt_temp.post_thinking.presence_penalty, 0.0)

        req_pt_explicit_pp = parse_chat_request(
            self._chat(post_thinking={"presence_penalty": 0.5}),
            default_presence_penalty=1.5,
        )
        prepared_pt_explicit_pp = service.prepare(req_pt_explicit_pp)
        self.assertEqual(prepared_pt_explicit_pp.post_thinking.presence_penalty, 0.5)

        req_explicit_pp_inherit = parse_chat_request(
            self._chat(presence_penalty=1.2, post_thinking={"temperature": 0.6}),
            default_presence_penalty=1.5,
        )
        prepared_inherit = service.prepare(req_explicit_pp_inherit)
        self.assertEqual(prepared_inherit.post_thinking.presence_penalty, 1.2)

        req_nothink = parse_chat_request(
            self._chat(chat_template_kwargs={"enable_thinking": False}),
            default_presence_penalty=1.5,
        )
        prepared_nothink = service.prepare(req_nothink)
        self.assertEqual(req_nothink.temperature, 0.0)
        asyncio.run(service.complete(req_nothink))
        self.assertEqual(compute.generate_calls[-1][1]["presence_penalty"], 1.5)
        self.assertEqual(req_nothink.presence_penalty, 1.5)
        self.assertIsNone(prepared_nothink.post_thinking)


class RecordingComputeClient(AsyncComputeClient):
    def __init__(self):
        super().__init__(["/bin/true"], max_inflight=4)
        self.sent_payloads = []

    def is_alive(self) -> bool:
        return True

    async def _send(self, payload: dict) -> None:
        self.sent_payloads.append(dict(payload))
        request_id = payload.get("request_id")
        if request_id is None:
            return
        mailbox = self._mailboxes.get(int(request_id))
        if mailbox is None:
            return
        mailbox.put_nowait({"event": "token", "request_id": request_id, "token_id": 10})
        mailbox.put_nowait(
            {
                "event": "done",
                "request_id": request_id,
                "generated_ids": [10],
                "finish_reason": "stop",
                "restored_tokens": 0,
            }
        )


class ServerEndToEndPresencePenaltyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.compute = RecordingComputeClient()
        self.service = ChatService(
            FakeTokenizer(), self.compute, "shelf", 128, inference_budget_tokens=32
        )
        self.client = TestClient(TestServer(create_app(self.service, self.compute)))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    def _payload(self, endpoint: str, **extra) -> dict:
        if endpoint == "/v1/chat/completions":
            return {
                "model": "shelf",
                "messages": [{"role": "user", "content": "hello"}],
                "seed": 7,
                **extra,
            }
        return {"model": "shelf", "input": "hello", "seed": 7, **extra}

    async def test_http_forwarding_streaming_and_non_streaming(self):
        split_result = SimpleNamespace(answer="ok", reasoning="", reasoning_tokens=0)
        delta_result = SimpleNamespace(region="answer", text="ok")
        region_parser = SimpleNamespace(
            thinking=False,
            reasoning_tokens=0,
            feed=lambda tokens: [delta_result] if tokens else [],
            finalize=lambda: [],
        )
        with patch("serverlib.chat_service.codec.prompt_ids", return_value=[1, 2, 3]), \
             patch("serverlib.chat_service.codec.split_generation", return_value=split_result), \
             patch("serverlib.chat_service.codec.parse_answer", return_value={"content": "ok", "tool_calls": []}), \
             patch("serverlib.chat_service.codec.new_region_parser", return_value=region_parser):
            for endpoint in ("/v1/chat/completions", "/v1/responses"):
                for stream in (False, True):
                    self.compute.sent_payloads.clear()
                    r_zero = await self.client.post(
                        endpoint, json=self._payload(endpoint, stream=stream)
                    )
                    self.assertEqual(r_zero.status, 200, await r_zero.text())
                    await r_zero.read()
                    self.assertNotIn("presence_penalty", self.compute.sent_payloads[-1])

                    r_pos = await self.client.post(
                        endpoint,
                        json=self._payload(endpoint, stream=stream, presence_penalty=1.5),
                    )
                    self.assertEqual(r_pos.status, 200, await r_pos.text())
                    await r_pos.read()
                    self.assertEqual(self.compute.sent_payloads[-1]["presence_penalty"], 1.5)

    async def test_http_400_on_invalid_presence_penalty(self):
        for endpoint in ("/v1/chat/completions", "/v1/responses"):
            for bad in (True, False, "0.5", float("nan"), float("inf"), float("-inf"), -2.5, 2.5):
                resp = await self.client.post(
                    endpoint, json=self._payload(endpoint, presence_penalty=bad)
                )
                self.assertEqual(resp.status, 400)
                body = await resp.json()
                self.assertEqual(body["error"]["param"], "presence_penalty")


if __name__ == "__main__":
    unittest.main()
