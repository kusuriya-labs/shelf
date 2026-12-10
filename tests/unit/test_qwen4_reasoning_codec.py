#!/usr/bin/env python3
"""CPU-only unit & regression tests for Qwen4 / Qwen3.8 / Qwen3.5 reasoning codec."""

from __future__ import annotations

import json
import os
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/apps/server"))
sys.path.insert(0, str(ROOT / "src/apps/common"))

from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
from shelf_chat import codec  # noqa: E402
from serverlib.chat_service import ChatService  # noqa: E402
from serverlib.openai_protocol import OpenAIProtocolError, parse_chat_request  # noqa: E402
from serverlib.responses_protocol import parse_responses_request  # noqa: E402
import shelf_server
from shelf_server import create_app  # noqa: E402


class _BaseFakeTokenizer:
    """Minimal byte-level tokenizer with <think>, </think>, and <|im_*|> control IDs."""

    SPECIALS = {
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<tool_call>": 248058,
        "</tool_call>": 248059,
        "<think>": 248068,
        "</think>": 248069,
    }
    INV_SPECIALS = {v: k for k, v in SPECIALS.items()}

    def __init__(self, *, strip_special_tags: bool = False) -> None:
        self.strip_special_tags = strip_special_tags

    def encode(self, text: str, add_special_tokens: bool = False, **_kwargs) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = None
            for tok, tid in self.SPECIALS.items():
                if text.startswith(tok, i):
                    matched = (tok, tid)
                    break
            if matched is not None:
                out.append(matched[1])
                i += len(matched[0])
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, token_ids, skip_special_tokens: bool = True, **_kwargs) -> str:
        buf = bytearray()
        parts: list[str] = []
        for tid in token_ids:
            tid = int(tid)
            if tid in self.INV_SPECIALS:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                tok = self.INV_SPECIALS[tid]
                if not (skip_special_tokens and self.strip_special_tags and tok in (
                    "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"
                )):
                    parts.append(tok)
            elif 0 <= tid < 256:
                buf.append(tid)
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)


class SyntheticQwen4Processor(_BaseFakeTokenizer):
    """Mimics Qwen4Tokenizer + Qwen4ChatEncoder thinking/effort rules."""

    SUPPORTED_EFFORTS = ("xhigh", "high", "low", "off")
    THINKING_MAPPING = {
        (None, None): "high",
        (None, "off"): "off",
        (None, "low"): "low",
        (None, "high"): "high",
        (None, "xhigh"): "xhigh",
        (False, None): "off",
        (False, "off"): "off",
        (False, "low"): None,
        (False, "high"): None,
        (False, "xhigh"): None,
        (True, None): "high",
        (True, "off"): None,
        (True, "low"): "low",
        (True, "high"): "high",
        (True, "xhigh"): "xhigh",
    }

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
        tools=None,
        **_kwargs,
    ):
        del preserve_thinking, tools
        if reasoning_effort is not None and reasoning_effort not in self.SUPPORTED_EFFORTS:
            raise ValueError(
                f"unsupported reasoning_effort value: {reasoning_effort!r}, "
                f"expected one of {self.SUPPORTED_EFFORTS}"
            )
        effective = self.THINKING_MAPPING.get((enable_thinking, reasoning_effort))
        if effective is None:
            raise ValueError(
                f"conflict thinking settings: {enable_thinking=} {reasoning_effort=} "
            )
        chunks = [f"<|im_start|>system\nReasoning effort is set to {effective}.<|im_end|>\n"]
        for m in messages:
            chunks.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n<think>")
            if effective == "off":
                chunks.append("</think>")
        rendered = "".join(chunks)
        return self.encode(rendered) if tokenize else rendered


class SyntheticQwen38Processor(_BaseFakeTokenizer):
    """Mimics Qwen3.8 chat_template.jinja thinking/effort rules."""

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        reasoning_effort: str = "xhigh",
        preserve_thinking: bool = True,
        tools=None,
        **_kwargs,
    ):
        del preserve_thinking, tools
        chunks: list[str] = []
        if enable_thinking:
            if reasoning_effort not in ("xhigh", "medium", "low"):
                raise ValueError(
                    f"Unexpected reasoning effort {reasoning_effort}. "
                    "Supported types are xhigh (default), medium, and low."
                )
            if reasoning_effort != "medium":
                chunks.append(
                    f"<|im_start|>system\nReasoning effort is set to {reasoning_effort}.<|im_end|>\n"
                )
        for m in messages:
            chunks.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
            chunks.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
        rendered = "".join(chunks)
        return self.encode(rendered) if tokenize else rendered


class SyntheticQwen35Processor(_BaseFakeTokenizer):
    """Mimics Qwen3.5 / Qwen3.6 (thinking on/off, ignores reasoning_effort)."""

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        **_kwargs,
    ):
        chunks = [f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
            chunks.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
        rendered = "".join(chunks)
        return self.encode(rendered) if tokenize else rendered


class SyntheticNonThinkingProcessor(_BaseFakeTokenizer):
    """Template that never opens a <think> block."""

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **_kwargs,
    ):
        chunks = [f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
        rendered = "".join(chunks)
        return self.encode(rendered) if tokenize else rendered


class _StubCompute:
    def __init__(self, generated_ids: list[int]) -> None:
        self.generated_ids = generated_ids
        self.prompts: list[list[int]] = []

    async def shutdown(self) -> None:
        return None

    async def generate(self, prompt_ids: list[int], *_args, **_kwargs) -> dict:
        self.prompts.append(list(prompt_ids))
        return {
            "generated_ids": list(self.generated_ids),
            "finish_reason": "stop",
            "restored_tokens": 0,
        }

    async def generate_stream(self, prompt_ids: list[int], *_args, **_kwargs):
        self.prompts.append(list(prompt_ids))
        for tid in self.generated_ids:
            yield {"token_id": tid}
        yield {
            "done": {
                "generated_ids": list(self.generated_ids),
                "finish_reason": "stop",
                "restored_tokens": 0,
            }
        }


class CodecProbeTests(unittest.TestCase):
    MESSAGES = [{"role": "user", "content": "ping"}]

    def test_qwen4_probe_and_mapping(self):
        proc = SyntheticQwen4Processor()
        cap = codec.reasoning_capability(proc)
        self.assertTrue(cap["thinking"], cap)
        self.assertTrue(cap["effort"], cap)
        self.assertEqual(cap["close_token"], 248069)
        self.assertEqual(cap["efforts"], ("low", "high", "xhigh"))
        self.assertTrue(codec.reasoning_available(proc))
        self.assertEqual(
            codec.accepted_reasoning_efforts(proc),
            ("low", "medium", "high", "xhigh"),
        )

        off_default = codec.prompt_ids(proc, self.MESSAGES, enable_thinking=False)
        off_explicit = codec.prompt_ids(
            proc, self.MESSAGES, enable_thinking=False, reasoning_effort="off"
        )
        self.assertEqual(off_default, off_explicit)
        self.assertIn(248069, off_default)
        self.assertIn("Reasoning effort is set to off.", proc.decode(off_default, skip_special_tokens=False))

        low_ids = codec.prompt_ids(proc, self.MESSAGES, enable_thinking=True, reasoning_effort="low")
        med_ids = codec.prompt_ids(proc, self.MESSAGES, enable_thinking=True, reasoning_effort="medium")
        high_ids = codec.prompt_ids(proc, self.MESSAGES, enable_thinking=True, reasoning_effort="high")
        xhigh_ids = codec.prompt_ids(proc, self.MESSAGES, enable_thinking=True, reasoning_effort="xhigh")
        self.assertEqual(med_ids, high_ids)
        self.assertEqual(len({tuple(low_ids), tuple(high_ids), tuple(xhigh_ids)}), 3)
        self.assertNotIn(248069, xhigh_ids)

    def test_qwen4_special_tag_stripping_tokenizer_still_probes(self):
        proc = SyntheticQwen4Processor(strip_special_tags=True)
        cap = codec.reasoning_capability(proc)
        self.assertTrue(cap["thinking"], cap)
        self.assertTrue(cap["effort"], cap)
        self.assertEqual(cap["close_token"], 248069)

    def test_qwen4_special_tool_tags_preserved_in_decode_and_split(self):
        proc = SyntheticQwen4Processor(strip_special_tags=True)
        tool_text = (
            "<tool_call>\n<function=grep>\n<parameter=include>\n*.cs\n</parameter>\n"
            "<parameter=pattern>\n▲|▼\n</parameter>\n</function>\n</tool_call>"
        )
        ids = proc.encode("plan") + [248069] + proc.encode("\n\n" + tool_text + "<|im_end|>")
        self.assertNotIn("<tool_call>", proc.decode(ids, skip_special_tokens=True))
        decoded = codec.decode_generated(proc, ids)
        self.assertIn("<tool_call>", decoded)
        self.assertIn("</tool_call>", decoded)
        self.assertNotIn("<|im_end|>", decoded)
        self.assertNotIn("</think>", decoded)

        split = codec.split_generation(proc, ids, thinking=True)
        self.assertEqual(split.reasoning, "plan")
        self.assertEqual(split.answer, tool_text)

        parser = codec.new_region_parser(proc, thinking=True)
        r_parts, a_parts = [], []
        for token in ids:
            for delta in parser.feed((token,)):
                (r_parts if delta.region == codec.REASONING else a_parts).append(delta.text)
        for delta in parser.finalize():
            (r_parts if delta.region == codec.REASONING else a_parts).append(delta.text)
        self.assertEqual("".join(r_parts), split.reasoning)
        self.assertEqual("".join(a_parts), split.answer)

    def test_qwen38_behavior_unchanged(self):
        proc = SyntheticQwen38Processor()
        cap = codec.reasoning_capability(proc)
        self.assertTrue(cap["thinking"], cap)
        self.assertTrue(cap["effort"], cap)
        self.assertEqual(cap["efforts"], ("low", "medium", "xhigh"))
        self.assertEqual(codec.accepted_reasoning_efforts(proc), ("low", "medium", "xhigh"))

        with self.assertRaises(ValueError):
            codec.prompt_ids(proc, self.MESSAGES, enable_thinking=True, reasoning_effort="high")
        with self.assertRaises(OpenAIProtocolError):
            parse_chat_request({"model": "shelf", "messages": self.MESSAGES, "reasoning_effort": "high"})

        off_ids = codec.prompt_ids(proc, self.MESSAGES, enable_thinking=False)
        self.assertIn(248069, off_ids)

    def test_qwen35_and_non_thinking_unchanged(self):
        q35 = SyntheticQwen35Processor()
        cap35 = codec.reasoning_capability(q35)
        self.assertTrue(cap35["thinking"], cap35)
        self.assertFalse(cap35["effort"], cap35)
        self.assertEqual(cap35["efforts"], ())
        self.assertFalse(codec.reasoning_available(q35))

        plain = SyntheticNonThinkingProcessor()
        cap_plain = codec.reasoning_capability(plain)
        self.assertFalse(cap_plain["thinking"], cap_plain)


class ServerQwen4IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_startup_advertises_accepted_efforts(self):
        with TemporaryDirectory() as model_dir:
            (Path(model_dir) / "config.json").write_text('{"model_type":"qwen4"}')
            opts = shelf_server.parse_args(["--model-dir", model_dir])
            opts.compute = "unused"
            with (
                patch.object(codec, "load_processor", return_value=SyntheticQwen4Processor()),
                patch.object(shelf_server, "AsyncComputeClient", return_value=AsyncMock()),
                patch.object(shelf_server.web, "AppRunner", side_effect=RuntimeError("app ready")) as runner,
                self.assertRaisesRegex(RuntimeError, "app ready"),
            ):
                await shelf_server._serve(opts)
        app = runner.call_args.args[0]
        efforts = app["server_meta"]["reasoning"]["reasoning_efforts"]
        self.assertEqual(efforts, ["low", "medium", "high", "xhigh"])
        self.assertEqual(efforts, list(app["chat_service"].supported_reasoning_efforts))

    async def test_chat_and_responses_with_qwen4_efforts_and_enable_thinking(self):
        proc = SyntheticQwen4Processor()
        cap = codec.reasoning_capability(proc)
        accepted = codec.accepted_reasoning_efforts(proc)
        gen_think = proc.encode("step1") + [cap["close_token"]] + proc.encode("42")
        compute = _StubCompute(gen_think)
        service = ChatService(
            processor=proc,
            compute=compute,
            model_name="shelf",
            max_seq_len=4096,
            reasoning_close_token=cap["close_token"],
            supports_reasoning=True,
            supported_reasoning_efforts=accepted,
        )

        req_high = parse_chat_request(
            {"model": "shelf", "messages": [{"role": "user", "content": "2+2?"}], "reasoning_effort": "high"},
            supported_efforts=accepted,
        )
        self.assertEqual(req_high.reasoning_effort, "high")
        req_resp = parse_responses_request(
            {"model": "shelf", "input": "2+2?", "reasoning": {"effort": "high"}},
            inference_budget_tokens=4096,
            supported_efforts=accepted,
        )
        self.assertEqual(req_resp.reasoning_effort, "high")
        with self.assertRaises(OpenAIProtocolError):
            parse_chat_request(
                {"model": "shelf", "messages": [{"role": "user", "content": "2+2?"}], "reasoning_effort": "minimal"},
                supported_efforts=accepted,
            )

        app = create_app(service, compute)
        async with TestClient(TestServer(app)) as client:
            for eff in ("low", "medium", "high", "xhigh"):
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "shelf",
                        "messages": [{"role": "user", "content": "2+2?"}],
                        "reasoning_effort": eff,
                        "max_tokens": 16,
                    },
                )
                self.assertEqual(resp.status, 200, await resp.text())
                body = await resp.json()
                self.assertEqual(body["choices"][0]["message"]["content"], "42")
                self.assertEqual(body["choices"][0]["message"]["reasoning_content"], "step1")

            compute.generated_ids = proc.encode("42")
            resp_off = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "shelf",
                    "messages": [{"role": "user", "content": "2+2?"}],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 16,
                },
            )
            self.assertEqual(resp_off.status, 200, await resp_off.text())
            body_off = await resp_off.json()
            self.assertEqual(body_off["choices"][0]["message"]["content"], "42")
            self.assertNotIn("reasoning_content", body_off["choices"][0]["message"])

            compute.generated_ids = gen_think
            resp_r = await client.post(
                "/v1/responses",
                json={"model": "shelf", "input": "2+2?", "reasoning": {"effort": "high"}},
            )
            self.assertEqual(resp_r.status, 200, await resp_r.text())

            resp_bad = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "shelf",
                    "messages": [{"role": "user", "content": "2+2?"}],
                    "reasoning_effort": "minimal",
                },
            )
            self.assertEqual(resp_bad.status, 400)


def _parse_sse_chunks(raw_text: str) -> list[dict]:
    chunks = []
    for line in raw_text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            break
        chunks.append(json.loads(payload))
    return chunks


class RealQwen4TokenizerTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(
        os.environ.get("SHELF_QWEN4_MODEL_DIR"),
        "SHELF_QWEN4_MODEL_DIR not set",
    )
    async def test_real_qwen4_tokenizer_probe_and_server_prepare(self):
        model_path = Path(os.environ["SHELF_QWEN4_MODEL_DIR"])
        processor = codec.load_processor(str(model_path))
        cap = codec.reasoning_capability(processor)
        self.assertTrue(cap["thinking"], cap)
        self.assertTrue(cap["effort"], cap)
        self.assertGreaterEqual(cap["close_token"], 0, cap)
        self.assertEqual(cap["efforts"], ("low", "high", "xhigh"))

        msgs = [{"role": "user", "content": "2+2は？"}]
        off_ids = codec.prompt_ids(processor, msgs, enable_thinking=False)
        off_explicit = codec.prompt_ids(
            processor, msgs, enable_thinking=False, reasoning_effort="off"
        )
        self.assertEqual(off_ids, off_explicit)
        self.assertIn(cap["close_token"], off_ids)

        med_ids = codec.prompt_ids(processor, msgs, enable_thinking=True, reasoning_effort="medium")
        high_ids = codec.prompt_ids(processor, msgs, enable_thinking=True, reasoning_effort="high")
        low_ids = codec.prompt_ids(processor, msgs, enable_thinking=True, reasoning_effort="low")
        xhigh_ids = codec.prompt_ids(processor, msgs, enable_thinking=True, reasoning_effort="xhigh")
        self.assertEqual(med_ids, high_ids)
        self.assertEqual(len({tuple(low_ids), tuple(high_ids), tuple(xhigh_ids)}), 3)

        accepted = codec.accepted_reasoning_efforts(processor)
        compute = _StubCompute(processor.encode("thinking") + [cap["close_token"]] + processor.encode("4"))
        service = ChatService(
            processor=processor,
            compute=compute,
            model_name="shelf",
            max_seq_len=4096,
            reasoning_close_token=cap["close_token"],
            supports_reasoning=True,
            supported_reasoning_efforts=accepted,
        )
        async with TestClient(TestServer(create_app(service, compute))) as client:
            for payload in (
                {"model": "shelf", "messages": msgs, "reasoning_effort": "low", "max_tokens": 16},
                {"model": "shelf", "messages": msgs, "reasoning_effort": "medium", "max_tokens": 16},
                {"model": "shelf", "messages": msgs, "reasoning_effort": "high", "max_tokens": 16},
                {"model": "shelf", "messages": msgs, "reasoning_effort": "xhigh", "max_tokens": 16},
                {"model": "shelf", "messages": msgs, "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 16},
            ):
                resp = await client.post("/v1/chat/completions", json=payload)
                self.assertEqual(resp.status, 200, f"{payload}: {await resp.text()}")

        mixed_r = processor.encode("思考プロセス: 日本語と🫧絵文字とコード `x = 1`\n" * 8)
        mixed_a = processor.encode("\n\n  最終回答: 🫧😀 def f(x): return x + 1\n" * 12)
        full_ids = mixed_r + [cap["close_token"]] + mixed_a
        ref = codec.split_generation(processor, full_ids, thinking=True)
        parser = codec.new_region_parser(processor, thinking=True)
        r_parts, a_parts = [], []
        for tok in full_ids:
            for d in parser.feed((tok,)):
                (r_parts if d.region == codec.REASONING else a_parts).append(d.text)
        for d in parser.finalize():
            (r_parts if d.region == codec.REASONING else a_parts).append(d.text)
        self.assertEqual("".join(r_parts), ref.reasoning)
        self.assertEqual("".join(a_parts), ref.answer)
        self.assertEqual(ref.reasoning, processor.decode(mixed_r, skip_special_tokens=True))
        self.assertEqual(ref.answer, processor.decode(mixed_a, skip_special_tokens=True).lstrip())

        self.assertTrue(parser.closed)
        live = codec.new_region_parser(processor, thinking=False)
        self.assertEqual("".join(d.text for d in live.feed(processor.encode("abc"))), "abc")
        self.assertEqual(live.finalize(), [])

        from unittest.mock import patch
        def rewrite(ids, **kwargs):
            return "changed" + str(len(ids))

        for obj in (processor, type(processor)):
            replacement = rewrite if obj is processor else staticmethod(rewrite)
            with patch.object(obj, "decode", replacement):
                live = codec.new_region_parser(processor, thinking=False)
                parts = live.feed([1]) + live.feed([2]) + live.finalize()
                self.assertEqual("".join(d.text for d in parts), "changed2")

        processor.add_tokens(["added_test_word"])
        processor.add_special_tokens({"additional_special_tokens": ["<added_test_control>"]})
        extra = processor.convert_tokens_to_ids(["added_test_word", "<added_test_control>"])
        ids = mixed_a + extra + mixed_r
        live = codec.new_region_parser(processor, thinking=False)
        parts = [d.text for token in ids for d in live.feed([token])]
        parts.extend(d.text for d in live.finalize())
        self.assertEqual("".join(parts), processor.decode(ids, skip_special_tokens=True).lstrip())
        self.assertEqual(codec._decode_raw(processor, extra), processor.decode(extra, skip_special_tokens=False))

        import concurrent.futures
        prompt_reqs = [
            parse_chat_request(
                {"model": "shelf", "messages": [{"role": "user", "content": f"並列テスト #{i} 🫧 " * 64}]},
                supported_efforts=accepted,
            )
            for i in range(16)
        ]
        seq_ids = [service.prepare(r).prompt_ids for r in prompt_reqs]
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            par_ids = [p.prompt_ids for p in pool.map(service.prepare, prompt_reqs)]
        self.assertEqual(par_ids, seq_ids)

    @unittest.skipUnless(
        os.environ.get("SHELF_QWEN4_MODEL_DIR"),
        "SHELF_QWEN4_MODEL_DIR not set",
    )
    async def test_real_qwen4_tool_calls_streaming_and_non_streaming(self):
        model_path = Path(os.environ["SHELF_QWEN4_MODEL_DIR"])
        processor = codec.load_processor(str(model_path))
        cap = codec.reasoning_capability(processor)
        accepted = codec.accepted_reasoning_efforts(processor)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "grep",
                    "description": "Search files",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "include": {"type": "string"},
                            "pattern": {"type": "string"},
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "skill",
                    "description": "Load skill",
                    "parameters": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                        "required": ["id"],
                    },
                },
            },
        ]
        multi_tool = (
            "\n\n<tool_call>\n<function=grep>\n<parameter=include>\n*.cs\n</parameter>\n"
            "<parameter=pattern>\n▲|▼\n</parameter>\n</function>\n</tool_call>\n\n"
            "<tool_call>\n<function=grep>\n<parameter=include>\n*.xaml\n</parameter>\n"
            "<parameter=pattern>\n在高\n</parameter>\n</function>\n</tool_call>"
        )
        gen_multi = (
            processor.encode("まず検索する。", add_special_tokens=False)
            + [cap["close_token"]]
            + processor.encode(multi_tool, add_special_tokens=False)
        )
        compute = _StubCompute(gen_multi)
        service = ChatService(
            processor=processor,
            compute=compute,
            model_name="shelf",
            max_seq_len=4096,
            reasoning_close_token=cap["close_token"],
            supports_reasoning=True,
            supported_reasoning_efforts=accepted,
        )
        expected_multi = [
            ("grep", {"include": "*.cs", "pattern": "▲|▼"}),
            ("grep", {"include": "*.xaml", "pattern": "在高"}),
        ]

        async with TestClient(TestServer(create_app(service, compute))) as client:
            base_req = {
                "model": "shelf",
                "messages": [{"role": "user", "content": "検索して"}],
                "tools": tools,
                "max_tokens": 128,
            }
            resp = await client.post("/v1/chat/completions", json=base_req)
            self.assertEqual(resp.status, 200, await resp.text())
            body = await resp.json()
            choice = body["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertIsNone(choice["message"]["content"])
            self.assertEqual(choice["message"]["reasoning_content"], "まず検索する。")
            self.assertEqual(
                [(c["function"]["name"], json.loads(c["function"]["arguments"]))
                 for c in choice["message"]["tool_calls"]],
                expected_multi,
            )

            resp_s = await client.post("/v1/chat/completions", json={**base_req, "stream": True})
            self.assertEqual(resp_s.status, 200)
            chunks = _parse_sse_chunks(await resp_s.text())
            stream_content = []
            stream_reasoning = []
            stream_calls: dict[int, dict] = {}
            finish_reason = None
            for chunk in chunks:
                ch = chunk["choices"][0]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    stream_content.append(delta["content"])
                if delta.get("reasoning_content"):
                    stream_reasoning.append(delta["reasoning_content"])
                for tc in delta.get("tool_calls") or []:
                    idx = tc["index"]
                    entry = stream_calls.setdefault(idx, {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]
                if ch.get("finish_reason") is not None:
                    finish_reason = ch["finish_reason"]
            self.assertEqual(finish_reason, "tool_calls")
            self.assertEqual("".join(stream_content).strip(), "")
            self.assertEqual("".join(stream_reasoning), "まず検索する。")
            self.assertEqual(
                [(stream_calls[i]["name"], json.loads(stream_calls[i]["arguments"]))
                 for i in sorted(stream_calls)],
                expected_multi,
            )

            forced_tail = "<parameter=id>\nopencode\n</parameter>\n</function>\n</tool_call>"
            compute.generated_ids = processor.encode(forced_tail, add_special_tokens=False)
            forced_req = {
                **base_req,
                "tool_choice": {"type": "function", "function": {"name": "skill"}},
            }
            resp_f = await client.post("/v1/chat/completions", json=forced_req)
            self.assertEqual(resp_f.status, 200, await resp_f.text())
            f_choice = (await resp_f.json())["choices"][0]
            self.assertEqual(f_choice["finish_reason"], "tool_calls")
            self.assertEqual(
                [(c["function"]["name"], json.loads(c["function"]["arguments"]))
                 for c in f_choice["message"]["tool_calls"]],
                [("skill", {"id": "opencode"})],
            )

            compute.generated_ids = gen_multi
            resp_r = await client.post(
                "/v1/responses",
                json={
                    "model": "shelf",
                    "input": "検索して",
                    "tools": [
                        {
                            "type": "function",
                            "name": "grep",
                            "description": "Search files",
                            "parameters": tools[0]["function"]["parameters"],
                        }
                    ],
                },
            )
            self.assertEqual(resp_r.status, 200, await resp_r.text())
            r_body = await resp_r.json()
            fn_items = [item for item in r_body["output"] if item.get("type") == "function_call"]
            self.assertEqual(
                [(item["name"], json.loads(item["arguments"])) for item in fn_items],
                expected_multi,
            )


if __name__ == "__main__":
    unittest.main()
