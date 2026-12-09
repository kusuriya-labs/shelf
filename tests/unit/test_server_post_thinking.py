import asyncio
from pathlib import Path
import sys
import unittest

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
from shelf_chat import codec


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
        if enable_thinking:
            return [1, 248068, 2]
        return [1, 248068, 248069, 2]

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


class ServerPostThinkingTest(unittest.TestCase):
    def _base_chat_body(self, **extra):
        body = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 1.0,
            "top_p": 0.95,
            "min_p": 0.0,
            "top_k": 20,
            "seed": 42,
        }
        body.update(extra)
        return body

    def test_chat_default_off(self):
        req = parse_chat_request(self._base_chat_body())
        self.assertIsNone(req.post_thinking)
        req_null = parse_chat_request(self._base_chat_body(post_thinking=None))
        self.assertIsNone(req_null.post_thinking)

    def test_chat_partial_and_full_override(self):
        req = parse_chat_request(
            self._base_chat_body(post_thinking={"temperature": 0.6})
        )
        self.assertEqual(
            req.post_thinking,
            PostThinkingSampling(temperature=0.6, top_p=0.95, min_p=0.0, top_k=20),
        )
        req_full = parse_chat_request(
            self._base_chat_body(
                post_thinking={"temperature": 0.5, "top_p": 0.85, "min_p": 0.05, "top_k": 10}
            )
        )
        self.assertEqual(
            req_full.post_thinking,
            PostThinkingSampling(temperature=0.5, top_p=0.85, min_p=0.05, top_k=10),
        )

    def test_responses_forwards_post_thinking(self):
        req = parse_responses_request(
            {
                "model": "qwen4",
                "input": "hi",
                "temperature": 1.0,
                "top_p": 0.95,
                "seed": 7,
                "post_thinking": {"temperature": 0.6, "top_k": 20},
            },
            inference_budget_tokens=4096,
        )
        self.assertEqual(
            req.post_thinking,
            PostThinkingSampling(temperature=0.6, top_p=0.95, min_p=0.0, top_k=20),
        )

    def test_chat_validation_rejections(self):
        bad_payloads = [
            {"post_thinking": {}},
            {"post_thinking": "0.6"},
            {"post_thinking": {"temperature": None}},
            {"post_thinking": {"seed": 1}},
            {"post_thinking": {"temperature": -0.1}},
            {"post_thinking": {"temperature": True}},
            {"post_thinking": {"top_p": 0.0}},
            {"post_thinking": {"top_p": 1.2}},
            {"post_thinking": {"min_p": -0.1}},
            {"post_thinking": {"min_p": 1.1}},
            {"post_thinking": {"temperature": float("nan")}},
            {"post_thinking": {"temperature": float("inf")}},
            {"post_thinking": {"top_p": 1e-70}},
            {"post_thinking": {"top_k": 1 << 32}},
            {"post_thinking": {"top_p": None, "top_k": 1}},
            {"post_thinking": {"top_k": -1}},
            {"post_thinking": {"top_k": 1.5}},
            {
                "post_thinking": {"temperature": 0.6},
                "chat_template_kwargs": {"enable_thinking": False},
            },
        ]
        for extra in bad_payloads:
            with self.assertRaises(OpenAIProtocolError):
                parse_chat_request(self._base_chat_body(**extra))

    def test_chat_service_validation_and_forwarding(self):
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

        req_off = parse_chat_request(self._base_chat_body())
        asyncio.run(service.complete(req_off))
        self.assertEqual(len(compute.generate_calls), 1)
        self.assertNotIn("post_thinking", compute.generate_calls[0][1])

        req_on = parse_chat_request(
            self._base_chat_body(post_thinking={"temperature": 0.6})
        )
        asyncio.run(service.complete(req_on))
        self.assertEqual(len(compute.generate_calls), 2)
        kwargs = compute.generate_calls[1][1]
        self.assertEqual(
            kwargs["post_thinking"],
            {"temperature": 0.6, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0, "top_k": 20},
        )
        self.assertEqual(kwargs["reasoning_close_token"], 248069)
        self.assertEqual(kwargs["reasoning_open_token"], 248068)

        async def collect_stream():
            items = []
            async for ev in service.stream(req_on):
                items.append(ev)
            return items

        asyncio.run(collect_stream())
        self.assertEqual(len(compute.stream_calls), 1)
        self.assertEqual(
            compute.stream_calls[0][1]["post_thinking"],
            {"temperature": 0.6, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0, "top_k": 20},
        )
        self.assertEqual(compute.stream_calls[0][1]["reasoning_open_token"], 248068)

        non_reasoning = ChatService(
            processor=tok,
            compute=compute,
            model_name="plain",
            max_seq_len=1024,
            reasoning_close_token=-1,
            supports_reasoning=False,
        )
        with self.assertRaises(OpenAIProtocolError):
            non_reasoning.prepare(req_on)

        no_close = ChatService(
            processor=tok,
            compute=compute,
            model_name="multi",
            max_seq_len=1024,
            reasoning_close_token=-1,
            supports_reasoning=True,
        )
        with self.assertRaises(OpenAIProtocolError):
            no_close.prepare(req_on)

        hy4_service = ChatService(
            processor=FakeTokenizer(hy4=True),
            compute=compute,
            model_name="hy4",
            max_seq_len=1024,
            reasoning_close_token=-1,
            supports_reasoning=True,
        )
        with self.assertRaises(OpenAIProtocolError):
            hy4_service.prepare(req_on)

    def test_compute_client_wire_payload(self):
        client = AsyncComputeClient(["/bin/true"])
        sent = []

        async def capture(payload):
            sent.append(payload)

        client._send = capture

        asyncio.run(
            client._send_generate(
                1,
                [1, 248068],
                16,
                1.0,
                0.95,
                0.0,
                20,
                42,
            )
        )
        self.assertNotIn("post_thinking", sent[0])
        self.assertNotIn("reasoning_open_token", sent[0])
        self.assertNotIn("reasoning_close_token", sent[0])

        asyncio.run(
            client._send_generate(
                2,
                [1, 248068],
                16,
                1.0,
                0.95,
                0.0,
                20,
                42,
                reasoning_close_token=248069,
                post_thinking={"temperature": 0.6, "top_p": 0.95, "min_p": 0.0, "top_k": 20},
                reasoning_open_token=248068,
            )
        )
        self.assertEqual(
            sent[1]["post_thinking"],
            {"temperature": 0.6, "top_p": 0.95, "min_p": 0.0, "top_k": 20},
        )
        self.assertEqual(sent[1]["reasoning_close_token"], 248069)
        self.assertEqual(sent[1]["reasoning_open_token"], 248068)

    def test_probe_reasoning_exposes_open_token(self):
        cap = codec.probe_reasoning(FakeTokenizer())
        self.assertEqual(cap["open_token"], 248068)
        self.assertEqual(cap["close_token"], 248069)


if __name__ == "__main__":
    unittest.main()
