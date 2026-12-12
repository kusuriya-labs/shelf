#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src/apps/server"))
sys.path.insert(0, str(root / "src/apps/common"))

from serverlib.chat_service import ChatService
from serverlib.compute_client import AsyncComputeClient, ComputeInvalidArgument
from serverlib.openai_protocol import parse_chat_request
from serverlib.replica_router import ReplicaRouter


class ChatTemplateStub:
    def __init__(self):
        self.calls: list[tuple[int, bool]] = []

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        self.calls.append((len(messages), bool(add_generation_prompt)))
        parts: list[str] = []
        for msg in messages:
            parts.append(f"<{msg['role']}>:{msg['content']}")
        if tools:
            parts.append("<tools>:" + json.dumps(tools, sort_keys=True))
        if add_generation_prompt:
            parts.append("<assistant>:")
        text = "|".join(parts) + "|"
        return [ord(ch) for ch in text]

    def encode(self, text: str, add_special_tokens: bool = False):
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens: bool = True):
        return "".join(chr(int(i)) for i in ids)


class RecordingCompute:
    def __init__(self):
        self.generate_calls: list[dict] = []
        self.stream_calls: list[dict] = []

    async def generate(self, input_ids, max_new_tokens, **kwargs):
        self.generate_calls.append({"input_ids": list(input_ids), "max_new_tokens": max_new_tokens, **kwargs})
        return {"generated_ids": [65], "finish_reason": "stop", "restored_tokens": 0}

    async def generate_stream(self, input_ids, max_new_tokens, **kwargs):
        self.stream_calls.append({"input_ids": list(input_ids), "max_new_tokens": max_new_tokens, **kwargs})
        yield {"token_id": 65}
        yield {"done": {"generated_ids": [65], "finish_reason": "stop", "restored_tokens": 0}}


class PrefixSaveHintTests(unittest.IsolatedAsyncioTestCase):
    async def test_shared_system_prompt_hint_and_lru_cache(self):
        tok = ChatTemplateStub()
        compute = RecordingCompute()
        service = ChatService(tok, compute, "shelf", 4096, supports_reasoning=False)

        sys_text = "S" * 120
        req_a = parse_chat_request({
            "model": "shelf",
            "messages": [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": "question A"},
            ],
            "max_tokens": 8,
        })
        req_b = parse_chat_request({
            "model": "shelf",
            "messages": [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": "question B different"},
            ],
            "max_tokens": 8,
        })

        prep_a = service.prepare(req_a)
        expected_sys_len = len(tok.apply_chat_template([{"role": "system", "content": sys_text}], add_generation_prompt=False))
        self.assertEqual(prep_a.prefix_cache_save_hint, expected_sys_len)
        self.assertLess(prep_a.prefix_cache_save_hint, len(prep_a.prompt_ids))

        prefix_calls_after_a = sum(1 for _, gen in tok.calls if not gen)
        prep_b = service.prepare(req_b)
        prefix_calls_after_b = sum(1 for _, gen in tok.calls if not gen)
        self.assertEqual(prep_b.prefix_cache_save_hint, expected_sys_len)
        self.assertEqual(prefix_calls_after_a, prefix_calls_after_b)

        await service.complete(req_a)
        self.assertEqual(compute.generate_calls[-1]["prefix_cache_checkpoint_position"], 0)
        self.assertEqual(compute.generate_calls[-1]["prefix_cache_save_hint"], expected_sys_len)

        _ = [ev async for ev in service.stream(req_b, prep_b)]
        self.assertEqual(compute.stream_calls[-1]["prefix_cache_checkpoint_position"], 0)
        self.assertEqual(compute.stream_calls[-1]["prefix_cache_save_hint"], expected_sys_len)

    async def test_combined_instructions_across_turns(self):
        service = ChatService(ChatTemplateStub(), RecordingCompute(), "shelf", 4096,
                              supports_reasoning=False)
        messages = [{"role": "system", "content": "A" * 96},
                    {"role": "developer", "content": "B" * 64},
                    {"role": "user", "content": "first"}]
        def prepare():
            return service.prepare(parse_chat_request({"model": "shelf", "messages": messages}))
        first = prepare()
        self.assertGreater(first.prefix_cache_save_hint, 160)
        messages.extend([{"role": "assistant", "content": "ok"},
                         {"role": "user", "content": "next"}])
        self.assertEqual(prepare().prefix_cache_save_hint, first.prefix_cache_save_hint)
        messages[1]["content"] += "different"
        self.assertGreater(prepare().prefix_cache_save_hint, first.prefix_cache_save_hint)

    async def test_ordered_tools_and_full_prefix_are_checked(self):
        tok = ChatTemplateStub()
        service = ChatService(tok, RecordingCompute(), "shelf", 4096, supports_reasoning=False)
        messages = [{"role": "system", "content": "A" * 96}, {"role": "user", "content": "x"}]
        req = parse_chat_request({"model": "shelf", "messages": messages})
        ids = tok.apply_chat_template(messages)
        hint = service._compute_prefix_save_hint(messages, [{"x": 1, "y": 2}], req, None, ids)
        self.assertGreater(hint, 64)
        service._compute_prefix_save_hint(messages, [{"y": 2, "x": 1}], req, None, ids)
        self.assertEqual(len(service._prefix_hint_cache), 2)
        ids[40] += 1
        self.assertEqual(service._compute_prefix_save_hint(
            messages, [{"x": 1, "y": 2}], req, None, ids), 40)
        for i in range(65):
            service._compute_prefix_save_hint(messages, [{"x": i}], req, None, ids)
        self.assertEqual(len(service._prefix_hint_cache), 64)

    async def test_user_only_and_hy4_do_not_emit_hint(self):
        tok = ChatTemplateStub()
        compute = RecordingCompute()
        service = ChatService(tok, compute, "shelf", 4096, supports_reasoning=False)
        req = parse_chat_request({
            "model": "shelf",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
        })
        prep = service.prepare(req)
        self.assertEqual(prep.prefix_cache_save_hint, 0)
        await service.complete(req)
        self.assertNotIn("prefix_cache_save_hint", compute.generate_calls[-1])

        hy4_tok = ChatTemplateStub()
        hy4_tok._shelf_hy4 = True
        hy4_service = ChatService(hy4_tok, compute, "shelf", 4096, supports_reasoning=False)
        req_sys = parse_chat_request({
            "model": "shelf",
            "messages": [
                {"role": "system", "content": "S" * 120},
                {"role": "user", "content": "hello"},
            ],
            "max_tokens": 8,
        })
        prep_hy4 = hy4_service.prepare(req_sys)
        self.assertEqual(prep_hy4.prefix_cache_save_hint, 0)

    async def test_compute_client_wire_payload_hint_inclusion(self):
        client = AsyncComputeClient(["/bin/true"])
        sent_payloads: list[dict] = []

        async def fake_send(payload: dict) -> None:
            sent_payloads.append(payload)

        client._send = fake_send
        await client._send_generate(1, [1, 2, 3], 8, 0.0, 1.0, 0.0, 0, 42, prefix_cache_save_hint=0)
        await client._send_generate(2, [1, 2, 3, 4], 8, 0.0, 1.0, 0.0, 0, 42, prefix_cache_save_hint=3)
        self.assertNotIn("prefix_cache_save_hint", sent_payloads[0])
        self.assertEqual(sent_payloads[1]["prefix_cache_save_hint"], 3)
        for bad in (-1, 4, True, 1.5):
            with self.assertRaises(ComputeInvalidArgument):
                await client._send_generate(3, [1, 2, 3, 4], 8, 0.0, 1.0, 0.0, 0, 42, prefix_cache_save_hint=bad)
        self.assertEqual(sent_payloads[1]["prefix_cache_checkpoint_position"], 0)

    async def test_replica_router_forwards_save_hint(self):
        class StubReplica:
            max_inflight = 4
            inflight = 0
            queued = 0

            def __init__(self):
                self.capabilities = type("Caps", (), {"prefix_cache": True})()
                self.hints: list[int] = []

            async def start(self):
                pass

            def is_alive(self):
                return True

            async def generate_stream(self, input_ids, max_new_tokens, **kwargs):
                self.hints.append(kwargs.get("prefix_cache_save_hint", 0))
                yield {"done": {"finish_reason": "stop", "generated_ids": [1]}}

            async def shutdown(self, timeout=10.0):
                pass

        r0 = StubReplica()
        router = ReplicaRouter([r0], devices=["0"], prefix_block_tokens=16)
        await router.start()
        await router.generate(list(range(100)), 4, prefix_cache_save_hint=64)
        self.assertEqual(r0.hints, [64])
        await router.shutdown()


if __name__ == "__main__":
    unittest.main()
