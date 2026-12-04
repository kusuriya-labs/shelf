#!/usr/bin/env python3
"""CPU-only unit tests for per-request random seed generation in shelf-server."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/apps/server"))
sys.path.insert(0, str(ROOT / "src/apps/common"))

from aiohttp.test_utils import TestClient, TestServer
from shelf_server import create_app
from serverlib.chat_service import ChatService
from serverlib.compute_client import AsyncComputeClient
from serverlib.openai_protocol import OpenAIProtocolError, parse_chat_request
from serverlib.responses_protocol import parse_responses_request

SEED_MAX = (1 << 63) - 1
SEED_MIN_EXPLICIT = -(1 << 63)


class RecordingComputeClient(AsyncComputeClient):
    def __init__(self):
        super().__init__([])
        self.sent_payloads: list[dict] = []

    async def _begin_request(self):
        mailbox: asyncio.Queue = asyncio.Queue()
        mailbox.put_nowait({"event": "token", "token_id": 7})
        mailbox.put_nowait({"event": "done", "generated_ids": [7], "finish_reason": "stop", "restored_tokens": 0})
        request_id = self._next_request_id
        self._next_request_id += 1
        return request_id, mailbox

    async def _end_request(self, request_id: int) -> None:
        return None

    async def _send(self, payload: dict) -> None:
        self.sent_payloads.append(payload)


def _assert_valid_random_seed(testcase: unittest.TestCase, seed: int) -> None:
    testcase.assertIs(type(seed), int)
    testcase.assertGreaterEqual(seed, 1)
    testcase.assertLessEqual(seed, SEED_MAX)


class ProtocolSeedTests(unittest.TestCase):
    def _chat_body(self, **extra):
        return {
            "model": "shelf",
            "messages": [{"role": "user", "content": "hello"}],
            **extra,
        }

    def _responses_body(self, **extra):
        return {
            "model": "shelf",
            "input": "hello",
            **extra,
        }

    def test_omitted_and_null_seed_generate_distinct_valid_seeds(self):
        for parser, builder in (
            (parse_chat_request, self._chat_body),
            (lambda body: parse_responses_request(body, inference_budget_tokens=4096), self._responses_body),
        ):
            for extra in ({}, {"seed": None}):
                with self.subTest(parser=parser.__name__, extra=extra):
                    req1 = parser(builder(**extra))
                    req2 = parser(builder(**extra))
                    _assert_valid_random_seed(self, req1.seed)
                    _assert_valid_random_seed(self, req2.seed)
                    self.assertNotEqual(req1.seed, req2.seed)

    def test_explicit_seed_values_including_zero_are_preserved(self):
        valid_seeds = (0, 1, 42, -1, -42, SEED_MIN_EXPLICIT, SEED_MAX)
        for parser, builder in (
            (parse_chat_request, self._chat_body),
            (lambda body: parse_responses_request(body, inference_budget_tokens=4096), self._responses_body),
        ):
            for seed in valid_seeds:
                with self.subTest(parser=parser.__name__, seed=seed):
                    req = parser(builder(seed=seed))
                    self.assertIs(type(req.seed), int)
                    self.assertEqual(req.seed, seed)

    def test_invalid_seed_values_are_rejected(self):
        invalid_seeds = (True, False, 1.5, "1", "", SEED_MIN_EXPLICIT - 1, SEED_MAX + 1, [], {})
        for parser, builder in (
            (parse_chat_request, self._chat_body),
            (lambda body: parse_responses_request(body, inference_budget_tokens=4096), self._responses_body),
        ):
            for bad_seed in invalid_seeds:
                with self.subTest(parser=parser.__name__, bad_seed=bad_seed):
                    with self.assertRaises(OpenAIProtocolError) as ctx:
                        parser(builder(seed=bad_seed))
                    self.assertEqual(ctx.exception.param, "seed")


class ComputeClientSeedTests(unittest.IsolatedAsyncioTestCase):
    async def test_direct_compute_client_seed_handling(self):
        client = RecordingComputeClient()
        await client.generate([1, 2], 4, temperature=0.7)
        await client.generate([1, 2], 4, temperature=0.7, seed=None)
        await client.generate([1, 2], 4, temperature=0.7, seed=0)
        await client.generate([1, 2], 4, temperature=0.7, seed=42)
        _ = [event async for event in client.generate_stream([1, 2], 4, temperature=0.7)]
        _ = [event async for event in client.generate_stream([1, 2], 4, temperature=0.7, seed=0)]

        seeds = [payload["seed"] for payload in client.sent_payloads]
        _assert_valid_random_seed(self, seeds[0])
        _assert_valid_random_seed(self, seeds[1])
        self.assertNotEqual(seeds[0], seeds[1])
        self.assertEqual(seeds[2], 0)
        self.assertEqual(seeds[3], 42)
        _assert_valid_random_seed(self, seeds[4])
        self.assertNotEqual(seeds[4], seeds[0])
        self.assertEqual(seeds[5], 0)


class ServerEndToEndSeedTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.compute = RecordingComputeClient()
        self.service = ChatService(object(), self.compute, "shelf", 128, inference_budget_tokens=32)
        self.client = TestClient(TestServer(create_app(self.service, self.compute)))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    def _payload(self, endpoint: str, **extra) -> dict:
        if endpoint == "/v1/chat/completions":
            return {"model": "shelf", "messages": [{"role": "user", "content": "hello"}], **extra}
        return {"model": "shelf", "input": "hello", **extra}

    async def test_endpoints_forward_random_and_explicit_seeds(self):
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
                    for temperature in (0.0, 0.7):
                        with self.subTest(endpoint=endpoint, stream=stream, temperature=temperature):
                            self.compute.sent_payloads.clear()
                            r1 = await self.client.post(endpoint, json=self._payload(endpoint, stream=stream, temperature=temperature))
                            self.assertEqual(r1.status, 200, await r1.text())
                            await r1.read()

                            r2 = await self.client.post(endpoint, json=self._payload(endpoint, stream=stream, temperature=temperature))
                            self.assertEqual(r2.status, 200, await r2.text())
                            await r2.read()

                            r3 = await self.client.post(endpoint, json=self._payload(endpoint, stream=stream, temperature=temperature, seed=None))
                            self.assertEqual(r3.status, 200, await r3.text())
                            await r3.read()

                            r4 = await self.client.post(endpoint, json=self._payload(endpoint, stream=stream, temperature=temperature, seed=0))
                            self.assertEqual(r4.status, 200, await r4.text())
                            await r4.read()

                            r5 = await self.client.post(endpoint, json=self._payload(endpoint, stream=stream, temperature=temperature, seed=42))
                            self.assertEqual(r5.status, 200, await r5.text())
                            await r5.read()

                            seeds = [p["seed"] for p in self.compute.sent_payloads]
                            self.assertEqual(len(seeds), 5)
                            _assert_valid_random_seed(self, seeds[0])
                            _assert_valid_random_seed(self, seeds[1])
                            _assert_valid_random_seed(self, seeds[2])
                            self.assertNotEqual(seeds[0], seeds[1])
                            self.assertNotEqual(seeds[1], seeds[2])
                            self.assertEqual(seeds[3], 0)
                            self.assertEqual(seeds[4], 42)

    async def test_endpoints_reject_invalid_seed(self):
        for endpoint in ("/v1/chat/completions", "/v1/responses"):
            for bad_seed in (True, False, 1.5, "1", SEED_MIN_EXPLICIT - 1, SEED_MAX + 1):
                with self.subTest(endpoint=endpoint, bad_seed=bad_seed):
                    resp = await self.client.post(endpoint, json=self._payload(endpoint, seed=bad_seed))
                    self.assertEqual(resp.status, 400)
                    err = (await resp.json())["error"]
                    self.assertEqual(err["param"], "seed")

    async def test_request_log_records_resolved_seed(self):
        split_result = SimpleNamespace(answer="ok", reasoning="", reasoning_tokens=0)
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "requests.jsonl"
            with patch.dict(os.environ, {"SHELF_SERVER_REQUEST_LOG": str(log_path)}), \
                 patch("serverlib.chat_service.codec.prompt_ids", return_value=[1, 2, 3]), \
                 patch("serverlib.chat_service.codec.split_generation", return_value=split_result), \
                 patch("serverlib.chat_service.codec.parse_answer", return_value={"content": "ok", "tool_calls": []}):
                r_omitted = await self.client.post("/v1/chat/completions", json=self._payload("/v1/chat/completions", temperature=0.7))
                self.assertEqual(r_omitted.status, 200)
                await r_omitted.read()
                r_zero = await self.client.post("/v1/chat/completions", json=self._payload("/v1/chat/completions", temperature=0.7, seed=0))
                self.assertEqual(r_zero.status, 200)
                await r_zero.read()
                r_resp = await self.client.post("/v1/responses", json=self._payload("/v1/responses", temperature=0.7, seed=42))
                self.assertEqual(r_resp.status, 200)
                await r_resp.read()

            entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(entries), 3)
            _assert_valid_random_seed(self, entries[0]["seed"])
            self.assertEqual(entries[0]["seed"], self.compute.sent_payloads[0]["seed"])
            self.assertEqual(entries[1]["seed"], 0)
            self.assertEqual(entries[2]["seed"], 42)


if __name__ == "__main__":
    unittest.main()
