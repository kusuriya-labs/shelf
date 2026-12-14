#!/usr/bin/env python3
"""Batch stdio frame & async detokenize tests for AsyncComputeClient and ChatService."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "apps" / "common"))
sys.path.insert(0, str(ROOT / "src" / "apps" / "server"))

from serverlib import chat_service, compute_client, openai_protocol  # noqa: E402


FAKE_BATCH_COMPUTE = r'''
import json
import sys

mode = sys.argv[1]
batch_frames = False
active = {}
round_idx = 0

def flush_events(events):
    if not events:
        return
    if mode == "envelope" and len(events) > 1:
        sys.stdout.write(json.dumps({"event": "batch", "events": events}) + "\n")
    elif batch_frames and len(events) > 1:
        sys.stdout.write(json.dumps(events) + "\n")
    else:
        for ev in events:
            sys.stdout.write(json.dumps(ev) + "\n")
    sys.stdout.flush()

for raw in sys.stdin:
    req = json.loads(raw)
    op = req.get("op")
    if op == "ping":
        if isinstance(req.get("batch_frames"), bool):
            batch_frames = req["batch_frames"]
        sys.stdout.write(json.dumps({
            "event": "pong",
            "protocol_version": 1,
            "capabilities": {"prefix_cache": True, "batch_frames": True},
        }) + "\n")
        sys.stdout.flush()
    elif op == "generate":
        rid = req["request_id"]
        target_tokens = list(req["input_ids"])
        if mode == "malformed_array":
            sys.stdout.write("[123, \"bad\"]\n")
            sys.stdout.flush()
            continue
        if mode == "malformed_envelope":
            sys.stdout.write(json.dumps({"event": "batch", "events": "not-a-list"}) + "\n")
            sys.stdout.flush()
            continue
        if mode == "grammar":
            assert req["grammar"] and req["bitmask"] == "start"
            flush_events([{"event": "draft", "request_id": rid, "round_id": 0, "draft_tokens": [1, 2]},
                          {"event": "token", "request_id": rid, "token_id": 1, "need_mask": False},
                          {"event": "token", "request_id": rid, "token_id": 2}])
            continue
        if mode == "mixed_error":
            events = []
            if rid % 2 == 0:
                events.append({"event": "error", "request_id": rid, "code": "invalid_argument", "message": f"bad-{rid}"})
            else:
                for t in target_tokens:
                    events.append({"event": "token", "request_id": rid, "token_id": t})
                events.append({
                    "event": "done",
                    "request_id": rid,
                    "generated_ids": target_tokens,
                    "finish_reason": "stop",
                })
            flush_events(events)
            continue
        if mode == "c16_rounds":
            active[rid] = {"tokens": target_tokens, "pos": 0}
            if len(active) == int(sys.argv[2]):
                while active:
                    events = []
                    done_ids = []
                    for r_id in sorted(active.keys()):
                        st = active[r_id]
                        chunk = st["tokens"][st["pos"]:st["pos"] + 3]
                        st["pos"] += len(chunk)
                        for tok in chunk:
                            events.append({"event": "token", "request_id": r_id, "token_id": tok})
                        if st["pos"] >= len(st["tokens"]):
                            events.append({
                                "event": "done",
                                "request_id": r_id,
                                "generated_ids": st["tokens"],
                                "finish_reason": "stop",
                            })
                            done_ids.append(r_id)
                    flush_events(events)
                    for r_id in done_ids:
                        del active[r_id]
            continue
        events = [{"event": "token", "request_id": rid, "token_id": t} for t in target_tokens]
        events.append({
            "event": "done",
            "request_id": rid,
            "generated_ids": target_tokens,
            "finish_reason": "stop",
        })
        flush_events(events)
    elif op == "draft_masks":
        assert req["valid_prefix"] == 2 and req["bitmasks"] == ["a", "b"]
        assert req["round_id"] == 0
        mask_ready = True
    elif op == "mask":
        assert mask_ready and req["bitmask"] == "next"
        flush_events([{"event": "done", "request_id": req["request_id"],
                       "generated_ids": [1, 2], "finish_reason": "stop"}])
    elif op == "cancel":
        rid = req["request_id"]
        active.pop(rid, None)
        sys.stdout.write(json.dumps({
            "event": "done",
            "request_id": rid,
            "generated_ids": [],
            "finish_reason": "cancelled",
        }) + "\n")
        sys.stdout.flush()
    elif op == "shutdown":
        sys.stdout.write(json.dumps({"event": "shutdown"}) + "\n")
        sys.stdout.flush()
        break
'''


class ByteSplitTokenizer:
    """Tokenizer where multi-byte UTF-8 characters span multiple token IDs."""

    def __init__(self):
        self._table = {
            1: b"Hello ",
            2: b"\xe6",
            3: b"\x97",
            4: b"\xa5",
            5: b"\xe6\x9c",
            6: b"\xac\xe8\xaa",
            7: b"\x9e",
            8: b"\xf0\x9f",
            9: b"\x9a\x80",
            10: b" ST",
            11: b"OP_",
            12: b"HERE tail",
            99: b"</think>",
        }
        self.all_special_ids = []
        self.eos_token_id = 0

    def apply_chat_template(self, messages, **_kwargs):
        return [1]

    def encode(self, text: str, add_special_tokens: bool = False):
        if text == "</think>":
            return [99]
        return [1]

    def decode(self, ids, skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False):
        raw = b"".join(self._table.get(int(i), b"") for i in ids)
        return raw.decode("utf-8", errors="replace")

    def convert_ids_to_tokens(self, ids):
        return [self._table.get(int(i), b"").decode("latin1") for i in ids]


class TestComputeClientBatchFrame(unittest.TestCase):
    def test_c16_array_batch_frames_and_batched_stream(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp) / "fake.py"
                script.write_text(FAKE_BATCH_COMPUTE, encoding="utf-8")
                client = compute_client.AsyncComputeClient(
                    [sys.executable, "-I", str(script), "c16_rounds", "16"],
                    max_inflight=16,
                )
                await client.start()
                try:
                    self.assertTrue(client.capabilities.batch_frames)

                    async def consume_batched(seq):
                        got = []
                        chunks = 0
                        done = None
                        async for ev in client.generate_stream_batched(seq, len(seq)):
                            if "token_ids" in ev:
                                got.extend(ev["token_ids"])
                                chunks += 1
                            elif "done" in ev:
                                done = ev["done"]
                        return got, chunks, done

                    seqs = [[100 * i + k for k in range(1, 10)] for i in range(16)]
                    results = await asyncio.gather(*(consume_batched(s) for s in seqs))
                    for seq, (got, chunks, done) in zip(seqs, results):
                        self.assertEqual(got, seq)
                        self.assertLessEqual(chunks, len(seq))
                        self.assertEqual(done["generated_ids"], seq)
                        self.assertEqual(done["finish_reason"], "stop")
                    self.assertEqual(client.inflight, 0)
                finally:
                    await client.shutdown()

        asyncio.run(run())

    def test_envelope_and_single_event_backward_compat(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp) / "fake.py"
                script.write_text(FAKE_BATCH_COMPUTE, encoding="utf-8")
                for mode in ("envelope", "array"):
                    client = compute_client.AsyncComputeClient(
                        [sys.executable, "-I", str(script), mode],
                        max_inflight=4,
                    )
                    await client.start()
                    try:
                        seq = [11, 22, 33, 44, 55]
                        single_tokens = []
                        done = None
                        async for ev in client.generate_stream(seq, len(seq)):
                            if "token_id" in ev:
                                single_tokens.append(ev["token_id"])
                            elif "done" in ev:
                                done = ev["done"]
                        self.assertEqual(single_tokens, seq)
                        self.assertEqual(done["generated_ids"], seq)
                    finally:
                        await client.shutdown()

        asyncio.run(run())

    def test_mixed_error_and_malformed_frames(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp) / "fake.py"
                script.write_text(FAKE_BATCH_COMPUTE, encoding="utf-8")

                mixed = compute_client.AsyncComputeClient(
                    [sys.executable, "-I", str(script), "mixed_error"],
                    max_inflight=4,
                )
                await mixed.start()
                try:
                    r1 = await mixed.generate([5, 6], 2)
                    self.assertEqual(r1["generated_ids"], [5, 6])
                    with self.assertRaises(compute_client.ComputeInvalidArgument):
                        await mixed.generate([7, 8], 2)
                    r3 = await mixed.generate([9], 1)
                    self.assertEqual(r3["generated_ids"], [9])
                    self.assertEqual(mixed.inflight, 0)
                finally:
                    await mixed.shutdown()

                for bad_mode in ("malformed_array", "malformed_envelope"):
                    bad = compute_client.AsyncComputeClient(
                        [sys.executable, "-I", str(script), bad_mode],
                        max_inflight=2,
                    )
                    await bad.start()
                    try:
                        with self.assertRaises(compute_client.ComputeProtocolError):
                            await bad.generate([1, 2], 2)
                        self.assertFalse(bad.is_alive())
                        self.assertEqual(bad.inflight, 0)
                    finally:
                        await bad.shutdown()

        asyncio.run(run())

    def test_cancel_mid_batch_preserves_other_streams(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp) / "fake.py"
                script.write_text(FAKE_BATCH_COMPUTE, encoding="utf-8")
                client = compute_client.AsyncComputeClient(
                    [sys.executable, "-I", str(script), "c16_rounds", "4"],
                    max_inflight=4,
                )
                await client.start()
                try:
                    async def cancel_after_first(seq):
                        stream = client.generate_stream_batched(seq, len(seq))
                        try:
                            first = await anext(stream)
                            self.assertIn("token_ids", first)
                        finally:
                            await stream.aclose()
                        return "cancelled"

                    async def finish_all(seq):
                        got = []
                        async for ev in client.generate_stream_batched(seq, len(seq)):
                            if "token_ids" in ev:
                                got.extend(ev["token_ids"])
                        return got

                    seqs = [[10 * i + k for k in range(1, 10)] for i in range(4)]
                    res = await asyncio.gather(
                        cancel_after_first(seqs[0]),
                        finish_all(seqs[1]),
                        finish_all(seqs[2]),
                        finish_all(seqs[3]),
                    )
                    self.assertEqual(res[0], "cancelled")
                    self.assertEqual(res[1], seqs[1])
                    self.assertEqual(res[2], seqs[2])
                    self.assertEqual(res[3], seqs[3])
                    self.assertEqual(client.inflight, 0)
                finally:
                    await client.shutdown()

        asyncio.run(run())

    def test_chat_service_utf8_multibyte_and_stop_equivalence(self):
        async def run():
            tok = ByteSplitTokenizer()
            seq = [1, 2, 3, 4, 5, 6, 7, 8, 9]

            with tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp) / "fake.py"
                script.write_text(FAKE_BATCH_COMPUTE, encoding="utf-8")
                client = compute_client.AsyncComputeClient(
                    [sys.executable, "-I", str(script), "array"],
                    max_inflight=4,
                )
                await client.start()
                try:
                    svc = chat_service.ChatService(
                        tok, client, model_name="test-model", max_seq_len=128,
                        supports_reasoning=False,
                    )
                    req = openai_protocol.ChatRequest(
                        model="test-model",
                        messages=[{"role": "user", "content": "hi"}],
                        tools=None,
                        tool_choice="auto",
                        max_new_tokens=32,
                        temperature=0.0,
                        top_p=1.0,
                        min_p=0.0,
                        top_k=0,
                        seed=1,
                        enable_thinking=False,
                        stream=True,
                    )
                    prepared = chat_service.PreparedChat(
                        prompt_ids=seq, tools=None, max_new_tokens=32, enable_thinking=False,
                    )
                    parts = []
                    done_ev = None
                    async for ev in svc.stream(req, prepared):
                        if isinstance(ev, chat_service.ContentDelta):
                            parts.append(ev.text)
                        elif isinstance(ev, chat_service.StreamDone):
                            done_ev = ev
                    self.assertEqual("".join(parts), "Hello 日本語🚀")
                    self.assertIsNotNone(done_ev)
                    self.assertEqual(done_ev.completion_tokens, len(seq))

                    stop_seq = [1, 2, 3, 4, 10, 11, 12, 1, 1]
                    stop_req = openai_protocol.ChatRequest(
                        model="test-model",
                        messages=[{"role": "user", "content": "hi"}],
                        tools=None,
                        tool_choice="auto",
                        max_new_tokens=32,
                        temperature=0.0,
                        top_p=1.0,
                        min_p=0.0,
                        top_k=0,
                        seed=1,
                        enable_thinking=False,
                        stream=True,
                        stop=("STOP_HERE",),
                    )
                    stop_prepared = chat_service.PreparedChat(
                        prompt_ids=stop_seq, tools=None, max_new_tokens=32, enable_thinking=False,
                    )
                    stop_parts = []
                    stop_done = None
                    async for ev in svc.stream(stop_req, stop_prepared):
                        if isinstance(ev, chat_service.ContentDelta):
                            stop_parts.append(ev.text)
                        elif isinstance(ev, chat_service.StreamDone):
                            stop_done = ev
                    self.assertEqual("".join(stop_parts), "Hello 日 ")
                    self.assertIsNotNone(stop_done)
                    self.assertEqual(stop_done.finish_reason, "stop")
                    self.assertEqual(stop_done.completion_tokens, 7)
                    self.assertEqual(client.inflight, 0)
                finally:
                    await client.shutdown()

        with patch.object(chat_service.codec, "_stream_token_bytes", lambda tok: tok._table.__getitem__):
            asyncio.run(run())

    def test_grammar_draft_masks_and_json_tokens(self):
        class Grammar:
            after_reasoning = False

            def __init__(self):
                self.accepted = []

            def accept(self, token):
                self.accepted.append(token)
                return True

            def next_mask(self):
                return "next" if self.accepted else "start"

            def draft_masks(self, tokens):
                self.draft = tokens
                return len(tokens), ["a", "b"]

        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp) / "fake.py"
                script.write_text(FAKE_BATCH_COMPUTE, encoding="utf-8")
                client = compute_client.AsyncComputeClient([sys.executable, "-I", str(script), "grammar"])
                await client.start()
                try:
                    grammar = Grammar()
                    events = [ev async for ev in client.generate_stream_batched([7], 2, grammar=grammar)]
                    self.assertEqual(grammar.accepted, [1, 2])
                    self.assertEqual(grammar.draft, [1, 2])
                    self.assertEqual(events[:2], [{"token_ids": (1,)}, {"token_ids": (2,)}])
                    self.assertEqual(events[-1]["done"]["generated_ids"], [1, 2])
                    self.assertEqual(client.inflight, 0)
                finally:
                    await client.shutdown()

        asyncio.run(asyncio.wait_for(run(), 10))


if __name__ == "__main__":
    unittest.main()
