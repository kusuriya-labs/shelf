import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/apps/server"))
sys.path.insert(0, str(ROOT / "src/apps/common"))

from shelf_chat import codec
from serverlib.chat_service import ChatService
from serverlib.compute_client import AsyncComputeClient
from serverlib.openai_protocol import OpenAIProtocolError, parse_chat_request
import shelf_server


class FakeSoftCloseTokenizer:
    def __init__(self, *, hy4=False):
        self._shelf_hy4 = hy4
        self.eos_token_id = 999
        self._vocab = {
            248068: "<think>",
            248069: "</think>",
            10: "thought",
            20: "\nConsidering ",
            21: "giving answer.\n",
            30: "\n",
            31: "42",
        }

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
        if text == codec.DEFAULT_SOFT_CLOSE_PHRASE:
            return [20, 21]
        return [10]

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for token in ids:
            tid = int(token)
            if skip_special_tokens and tid in (248068, 248069):
                continue
            out.append(self._vocab.get(tid, ""))
        return "".join(out)


class RecordingSoftCloseCompute(AsyncComputeClient):
    def __init__(self, generated_ids):
        super().__init__(["/bin/true"], max_inflight=4)
        self.sent_payloads = []
        self._generated_ids = list(generated_ids)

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
        for tid in self._generated_ids:
            mailbox.put_nowait({"event": "token", "request_id": request_id, "token_id": tid})
        mailbox.put_nowait(
            {
                "event": "done",
                "request_id": request_id,
                "generated_ids": list(self._generated_ids),
                "finish_reason": "stop",
                "restored_tokens": 0,
            }
        )


class ServerThinkingSoftCloseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tokenizer = FakeSoftCloseTokenizer()
        self.soft_close_ids = codec.reasoning_soft_close_ids(self.tokenizer)
        self.compute = RecordingSoftCloseCompute([10, 20, 21, 248069, 30, 31])
        self.service = ChatService(
            processor=self.tokenizer,
            compute=self.compute,
            model_name="qwen4",
            max_seq_len=32768,
            inference_budget_tokens=32768,
            reasoning_open_token=248068,
            reasoning_close_token=248069,
            supports_reasoning=True,
            default_presence_penalty=1.0,
            default_reasoning_budget_tokens=0,
            default_answer_reserve_tokens=2048,
            default_reasoning_close_mode="soft",
            reasoning_soft_close_tokens=self.soft_close_ids,
        )
        self.client = TestClient(TestServer(shelf_server.create_app(self.service, self.compute)))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    def _payload(self, endpoint: str, **extra) -> dict:
        if endpoint == "/v1/chat/completions":
            return {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "solve"}],
                "seed": 11,
                **extra,
            }
        return {
            "model": "qwen4",
            "input": "solve",
            "seed": 11,
            **extra,
        }

    async def test_qwen4_default_pp_and_no_implicit_cutoff_both_endpoints(self):
        for endpoint in ("/v1/chat/completions", "/v1/responses"):
            for stream in (False, True):
                self.compute.sent_payloads.clear()
                resp = await self.client.post(
                    endpoint, json=self._payload(endpoint, stream=stream)
                )
                self.assertEqual(resp.status, 200, await resp.text())
                await resp.read()
                wire = self.compute.sent_payloads[-1]
                self.assertEqual(wire["presence_penalty"], 1.0)
                self.assertEqual(wire["post_thinking"]["presence_penalty"], 0.0)
                self.assertNotIn("reasoning_budget_tokens", wire)
                self.assertNotIn("reasoning_soft_close_tokens", wire)

    async def test_explicit_zero_presence_penalty_omits_penalty_and_post_thinking(self):
        for endpoint in ("/v1/chat/completions", "/v1/responses"):
            self.compute.sent_payloads.clear()
            resp = await self.client.post(
                endpoint, json=self._payload(endpoint, presence_penalty=0.0)
            )
            self.assertEqual(resp.status, 200, await resp.text())
            await resp.read()
            wire = self.compute.sent_payloads[-1]
            self.assertNotIn("presence_penalty", wire)
            self.assertNotIn("post_thinking", wire)

    async def test_reserve_accounts_for_entire_close_sequence(self):
        for total, budget, suffix in ((12, 3, [20, 21, 248069]), (8, 1, None)):
            request = self._payload("/v1/chat/completions", max_tokens=total,
                                    reasoning_budget_tokens=32, answer_reserve_tokens=6)
            resp = await self.client.post("/v1/chat/completions", json=request)
            self.assertEqual(resp.status, 200, await resp.text())
            wire = self.compute.sent_payloads[-1]
            self.assertEqual(wire["reasoning_budget_tokens"], budget)
            self.assertEqual(wire.get("reasoning_soft_close_tokens"), suffix)

    async def test_soft_and_hard_close_wire_and_region_parity(self):
        self.assertEqual(self.soft_close_ids, (20, 21, 248069))
        for endpoint in ("/v1/chat/completions", "/v1/responses"):
            self.compute.sent_payloads.clear()
            resp = await self.client.post(
                endpoint,
                json=self._payload(
                    endpoint,
                    reasoning_budget_tokens=4096,
                    answer_reserve_tokens=2048,
                ),
            )
            self.assertEqual(resp.status, 200, await resp.text())
            body = await resp.json()
            wire = self.compute.sent_payloads[-1]
            self.assertEqual(wire["reasoning_budget_tokens"], 4096)
            self.assertEqual(wire["reasoning_close_token"], 248069)
            self.assertEqual(wire["reasoning_soft_close_tokens"], [20, 21, 248069])
            self.assertEqual(wire["presence_penalty"], 1.0)
            self.assertEqual(wire["post_thinking"]["presence_penalty"], 0.0)
            if endpoint == "/v1/chat/completions":
                msg = body["choices"][0]["message"]
                self.assertEqual(msg["reasoning_content"], "thought\nConsidering giving answer.\n")
                self.assertEqual(msg["content"], "42")

            self.compute.sent_payloads.clear()
            resp_hard = await self.client.post(
                endpoint,
                json=self._payload(
                    endpoint,
                    reasoning_budget_tokens=4096,
                    reasoning_close_mode="hard",
                ),
            )
            self.assertEqual(resp_hard.status, 200, await resp_hard.text())
            await resp_hard.read()
            wire_hard = self.compute.sent_payloads[-1]
            self.assertEqual(wire_hard["reasoning_budget_tokens"], 4096)
            self.assertEqual(wire_hard["reasoning_close_token"], 248069)
            self.assertNotIn("reasoning_soft_close_tokens", wire_hard)

        stream_resp = await self.client.post(
            "/v1/chat/completions",
            json=self._payload("/v1/chat/completions", stream=True, reasoning_budget_tokens=4096),
        )
        self.assertEqual(stream_resp.status, 200)
        raw_sse = await stream_resp.text()
        reasoning_chunks = []
        content_chunks = []
        for line in raw_sse.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            delta = chunk["choices"][0]["delta"]
            if "reasoning_content" in delta:
                reasoning_chunks.append(delta["reasoning_content"])
            if "content" in delta:
                content_chunks.append(delta["content"])
        self.assertEqual("".join(reasoning_chunks), "thought\nConsidering giving answer.\n")
        self.assertEqual("".join(content_chunks), "42")

    async def test_non_reasoning_and_hy4_reject_reasoning_budget(self):
        non_reasoning = ChatService(
            processor=self.tokenizer,
            compute=self.compute,
            model_name="plain",
            max_seq_len=1024,
            reasoning_close_token=-1,
            supports_reasoning=False,
        )
        req = parse_chat_request(
            self._payload("/v1/chat/completions", reasoning_budget_tokens=4096)
        )
        with self.assertRaises(OpenAIProtocolError) as ctx:
            non_reasoning.prepare(req)
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.param, "reasoning_budget_tokens")

        hy4_service = ChatService(
            processor=FakeSoftCloseTokenizer(hy4=True),
            compute=self.compute,
            model_name="hy4",
            max_seq_len=1024,
            reasoning_close_token=-1,
            supports_reasoning=True,
        )
        with self.assertRaises(OpenAIProtocolError) as ctx_hy4:
            hy4_service.prepare(req)
        self.assertEqual(ctx_hy4.exception.status, 400)
        self.assertEqual(ctx_hy4.exception.param, "reasoning_budget_tokens")

    async def test_small_reasoning_budget_cli_warning_and_hy4_startup_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "config.json").write_text('{"model_type":"hy_v4_flash"}')
            hy4_pp = shelf_server.parse_args(["--model-dir", td, "--default-presence-penalty", "1.0"])
            with self.assertRaises(SystemExit) as ctx_pp:
                await shelf_server._serve(hy4_pp)
            self.assertIn("default-presence-penalty", str(ctx_pp.exception))

            hy4_rb = shelf_server.parse_args(["--model-dir", td, "--reasoning-budget-tokens", "4096"])
            with self.assertRaises(SystemExit) as ctx_rb:
                await shelf_server._serve(hy4_rb)
            self.assertIn("reasoning-budget-tokens", str(ctx_rb.exception))

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "config.json").write_text('{"model_type":"qwen4_moe"}')
            opts = shelf_server.parse_args(["--model-dir", td, "--reasoning-budget-tokens", "2048"])
            buf = io.StringIO()
            with patch.object(shelf_server.codec, "load_processor", return_value=self.tokenizer), \
                 patch.object(
                     shelf_server.codec,
                     "reasoning_capability",
                     return_value={"thinking": True, "effort": True, "open_token": 248068, "close_token": 248069, "efforts": ("low", "high", "xhigh")},
                 ), \
                 patch.object(shelf_server.AsyncComputeClient, "start", side_effect=RuntimeError("stop_after_warn")), \
                 patch.object(shelf_server.sys, "stderr", buf):
                with self.assertRaises(RuntimeError):
                    await shelf_server._serve(opts)
            self.assertIn("deprecated", buf.getvalue())
            self.assertIn("4096", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
