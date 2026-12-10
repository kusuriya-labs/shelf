#!/usr/bin/env python3
"""AsyncComputeClient の stdout reader 契約.

64 KiB を超える done 行が reader を殺さないこと、reader が死んだ場合は
保留中の stream をハングさせずエラーで終端することを、偽 compute で確認する。
GPU と model は不要。
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from support import Checker  # noqa: E402

SERVER_SRC = Path(__file__).resolve().parents[2] / "src" / "apps" / "server"
sys.path.insert(0, str(SERVER_SRC))

from serverlib import compute_client  # noqa: E402

PROMPT = [1, 2, 3]

FAKE_COMPUTE = r'''
import json
import sys
import time

mode = sys.argv[1]
for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    if op == "ping":
        if mode == "delayed": time.sleep(0.15)
        event = {"event": "pong", "capabilities": {"prefix_cache": True}}
        sys.stdout.write(json.dumps(event) + "\n")
    elif op == "generate":
        rid = request["request_id"]
        sys.stdout.write(json.dumps(
            {"event": "token", "request_id": rid, "token_id": 7}) + "\n")
        if mode == "huge":
            payload = {"event": "done", "request_id": rid,
                       "generated_ids": list(range(30000)),
                       "finish_reason": "length"}
        elif mode == "echo_input":
            ids = request["input_ids"]
            payload = {"event": "done", "request_id": rid,
                       "generated_ids": ids,
                       "finish_reason": "stop"}
        else:
            payload = {"event": "token", "request_id": [], "token_id": 7}
        sys.stdout.write(json.dumps(payload) + "\n")
    elif op == "cancel":
        rid = request["request_id"]
        sys.stdout.write(json.dumps(
            {"event": "done", "request_id": rid,
             "finish_reason": "cancelled"}) + "\n")
    elif op == "shutdown":
        sys.stdout.write(json.dumps({"event": "shutdown"}) + "\n")
        sys.stdout.flush()
        break
    sys.stdout.flush()
'''


async def collect(client, timeout: float):
    stream = client.generate_stream(PROMPT, 10)
    events = []
    try:
        async def drive():
            async for event in stream:
                events.append(event)
                if "done" in event:
                    return

        await asyncio.wait_for(drive(), timeout=timeout)
    finally:
        await stream.aclose()
    return events


async def delayed_grammar_test(checker: Checker) -> None:
    class Grammar:
        after_reasoning = True
        def __init__(self):
            self.tokens = []
        def next_mask(self):
            return "initial" if not self.tokens else "next"
        def accept(self, token):
            self.tokens.append(token)
            return True

    client = compute_client.AsyncComputeClient([sys.executable])
    sent = []
    mailbox = asyncio.Queue()
    for event in ({"event": "token", "token_id": 10},
                  {"event": "token", "token_id": 99},
                  {"event": "token", "token_id": 20},
                  {"event": "done", "finish_reason": "length"}):
        mailbox.put_nowait(event)
    async def begin(): return 1, mailbox
    async def end(_): pass
    async def send(payload): sent.append(payload)
    client._begin_request = begin
    client._end_request = end
    client._send = send
    grammar = Grammar()
    events = [event async for event in client.generate_stream(
        PROMPT, 10, reasoning_close_token=99, grammar=grammar)]
    checker.check("delayed-grammar-transitions",
                  [event.get("token_id") for event in events[:-1]] == [10, 99, 20]
                  and grammar.tokens == [20]
                  and sent[0].get("grammar_after_reasoning") is True
                  and sent[0].get("reasoning_close_token") == 99
                  and [item["bitmask"] for item in sent[1:]] == ["initial", "next"], repr(sent))


async def cancellation_during_send(checker):
    client = compute_client.AsyncComputeClient([])
    draining = asyncio.Event()
    resume = asyncio.Event()
    written = []

    class Pipe:
        async def drain(self):
            draining.set()
            await resume.wait()

        def write(self, line):
            payload = json.loads(line)
            written.append(payload["op"])
            if payload["op"] == "cancel":
                client._mailboxes[payload["request_id"]].put_nowait({"event": "done"})

    client._proc = SimpleNamespace(stdin=Pipe())
    task = asyncio.create_task(client.generate(PROMPT, 10))
    await draining.wait()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    checker.check("cancel-before-write", written == [] and client.inflight == 0)
    resume.set()
    task = asyncio.create_task(client.generate(PROMPT, 10))
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    checker.check("cancel-after-write", written == ["generate", "cancel"] and client.inflight == 0)


async def run(checker: Checker) -> None:
    for code, raw, expected, error_type in (
        ("invalid_argument", "input is invalid", "input is invalid", compute_client.ComputeInvalidArgument),
        ("invalid_argument", "src/example.cpp:17: invalid argument: bad input", "bad input",
         compute_client.ComputeInvalidArgument),
        ("internal", "/build/src/example.cpp:18: invalid state: worker stopped", "invalid state: worker stopped",
         compute_client.ComputeError),
        ("internal", "example.cpp:19: worker stopped", "worker stopped", compute_client.ComputeError),
    ):
        error = compute_client.AsyncComputeClient._error_from_event({"code": code, "message": raw})
        checker.check(f"client-error-{expected}", type(error) is error_type and str(error) == expected, str(error))

    await delayed_grammar_test(checker)
    await cancellation_during_send(checker)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "fake_compute.py"
        script.write_text(FAKE_COMPUTE, encoding="utf-8")

        delayed = compute_client.AsyncComputeClient(
            [sys.executable, "-I", str(script), "delayed"], startup_timeout=1.0)
        await delayed.start()
        checker.check("startup-timeout-allows-delayed-pong", delayed.is_alive())
        await delayed.shutdown()
        impatient = compute_client.AsyncComputeClient(
            [sys.executable, "-I", str(script), "delayed"], startup_timeout=0.01)
        try:
            await impatient.start()
            checker.check("startup-timeout-rejects-delayed-pong", False)
        except compute_client.ComputeProtocolError:
            checker.check("startup-timeout-rejects-delayed-pong", True)

        huge = compute_client.AsyncComputeClient(
            [sys.executable, "-I", str(script), "huge"], max_inflight=1)
        await huge.start()
        try:
            events = await collect(huge, 10.0)
            done = events[-1].get("done") or {}
            checker.check("huge-done-delivered",
                          len(done.get("generated_ids", [])) == 30000,
                          repr(done)[:200])
            checker.check("huge-inflight-released", huge.inflight == 0,
                          f"inflight={huge.inflight}")
        except Exception as exc:  # noqa: BLE001
            checker.check("huge-done-delivered", False, repr(exc))
        finally:
            await huge.shutdown()

        echo = compute_client.AsyncComputeClient(
            [sys.executable, "-I", str(script), "echo_input"], max_inflight=16)
        await echo.start()
        try:
            sizes = [1, 8191, 8192, 8193, 20000, 32768, 65536, 100000] * 2
            prompts = [list(range(i, i + size)) for i, size in enumerate(sizes)]
            replies = await asyncio.wait_for(asyncio.gather(
                *(echo.generate(ids, 4) for ids in prompts)), timeout=15)
            checker.check("concurrent-json-lines", all(
                done["generated_ids"] == ids for done, ids in zip(replies, prompts)),
                f"sizes={sizes}")
        finally:
            await echo.shutdown()

        fault = compute_client.AsyncComputeClient(
            [sys.executable, "-I", str(script), "fault"], max_inflight=1)
        await fault.start()
        try:
            stream = fault.generate_stream(PROMPT, 10)
            first = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            queued = asyncio.create_task(collect(fault, 2))
            await asyncio.wait_for(first, 2)
            # 最初のストリームが枠を保持していても待機者は reader の障害を受け取る。
            try:
                await queued
                raise AssertionError("queued request survived reader failure")
            except compute_client.ComputeProtocolError as exc:
                cause = str(exc)
            try:
                await asyncio.wait_for(anext(stream), 2)
                raise AssertionError("active stream survived reader failure")
            except compute_client.ComputeProtocolError as exc:
                checker.check("reader-fault-ends-active-and-queued", str(exc) == cause)
            checker.check("reader-fault-unready", not fault.is_alive())
            try:
                await collect(fault, 2)
                checker.check("reader-fault-rejects-late-request", False)
            except compute_client.ComputeProtocolError as exc:
                checker.check("reader-fault-rejects-late-request", str(exc) == cause)
            checker.check("reader-fault-releases-slots", fault.inflight == 0 and fault.queued == 0)
        finally:
            await fault.shutdown()


def main() -> int:
    checker = Checker("compute-client-reader")
    asyncio.run(run(checker))
    return checker.done()


if __name__ == "__main__":
    sys.exit(main())
