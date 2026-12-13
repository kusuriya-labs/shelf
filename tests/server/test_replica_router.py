#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import site
import sys
from typing import Any, AsyncIterator, Optional

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

SERVER_DIR = Path(__file__).resolve().parents[2] / "src" / "apps" / "server"
sys.path.insert(0, str(SERVER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aiohttp.test_utils import TestClient, TestServer

import shelf_server
from serverlib.chat_service import ChatService
from serverlib.compute_client import (
    AsyncComputeClient,
    ComputeCapabilities,
    ComputeError,
    ComputeKVStats,
    ComputeUnavailableError,
)
from serverlib.replica_router import ReplicaRouter
from support import Checker


class FakeReplicaClient:
    def __init__(
        self,
        replica_id: int,
        max_inflight: int = 4,
        *,
        delay: float = 0.0,
        kv_pages: int = 100,
        prefix_cache: bool = True,
    ):
        self.replica_id = replica_id
        self.max_inflight = max_inflight
        self.delay = delay
        self.kv_pages = kv_pages
        self.capabilities = ComputeCapabilities(prefix_cache=prefix_cache)
        self.alive = False
        self.started = False
        self.shutdown_called = False
        self.inflight = 0
        self.queued = 0
        self.requests: list[list[int]] = []
        self.cancelled_count = 0
        self.block_event: Optional[asyncio.Event] = None
        self.last_kv_stats: Optional[ComputeKVStats] = None

    async def start(self) -> None:
        self.started = True
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    async def kv_stats(self, timeout: float = 5.0) -> Optional[ComputeKVStats]:
        if not self.alive:
            return None
        stats = ComputeKVStats(
            page_tokens=16,
            total_pages=self.kv_pages,
            used_pages=self.inflight * 2,
            free_pages=self.kv_pages - self.inflight * 2,
            capacity_tokens=self.kv_pages * 16,
            free_tokens=(self.kv_pages - self.inflight * 2) * 16,
            active_requests=self.inflight,
            queued_requests=self.queued,
            banker_safe=True,
            overcommit_pages=0,
        )
        self.last_kv_stats = stats
        return stats

    async def generate_stream(self, input_ids: list[int], max_new_tokens: int, **kwargs) -> AsyncIterator[dict]:
        if not self.alive:
            raise ComputeError("replica down")
        self.inflight += 1
        self.requests.append(list(input_ids))
        completed = False
        try:
            if self.block_event is not None:
                await self.block_event.wait()
            if self.delay > 0:
                await asyncio.sleep(self.delay)
            yield {"token_id": 100 + self.replica_id}
            if self.delay > 0:
                await asyncio.sleep(self.delay)
            completed = True
            yield {
                "done": {
                    "event": "done",
                    "finish_reason": "stop",
                    "generated_ids": [100 + self.replica_id],
                    "restored_tokens": 0,
                }
            }
        finally:
            if not completed:
                self.cancelled_count += 1
            self.inflight -= 1

    async def shutdown(self, timeout: float = 10.0) -> None:
        self.alive = False
        self.shutdown_called = True


class DummyTokenizer:
    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        text = "|".join(f"{m.get('role')}:{m.get('content')}" for m in messages)
        if tokenize:
            return [ord(ch) for ch in text]
        return text

    def encode(self, text: str, add_special_tokens: bool = False):
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens: bool = True):
        return "".join(f"r{int(i) - 100}" for i in ids)


async def run_async_tests(checker: Checker) -> None:
    r0 = FakeReplicaClient(0, max_inflight=4)
    r1 = FakeReplicaClient(1, max_inflight=4)
    r0.capabilities = ComputeCapabilities(prefix_cache=True, max_seq_len=131072)
    r1.capabilities = ComputeCapabilities(prefix_cache=True, max_seq_len=69632)
    router = ReplicaRouter([r0, r1], devices=["0,1", "2,3"], prefix_block_tokens=16)
    await router.start()
    checker.check("router-started", router.is_alive() and r0.started and r1.started)
    checker.check("router-prefix-cap", router.capabilities.prefix_cache is True)
    checker.check("router-context-minimum", router.capabilities.max_seq_len == 69632)

    shared_prefix = list(range(1, 65))
    done1 = await router.generate(shared_prefix + [901, 902], max_new_tokens=4)
    done2 = await router.generate(shared_prefix + [903, 904], max_new_tokens=4)
    checker.check("prefix-affinity-same-replica",
                  done1["generated_ids"] == [100] and done2["generated_ids"] == [100],
                  f"{done1} vs {done2}")
    summary = router.health_summary()
    checker.check("prefix-hit-recorded", summary[0]["prefix_hits"] == 1 and summary[0]["total_routed"] == 2,
                  repr(summary))

    unique_b = list(range(500, 564))
    done3 = await router.generate(unique_b, max_new_tokens=4)
    checker.check("unique-prompt-rr-balances", done3["generated_ids"] == [101], repr(done3))

    gate = asyncio.Event()
    r0.block_event = gate
    r1.block_event = gate
    t1 = asyncio.create_task(router.generate(shared_prefix + [1001], max_new_tokens=4))
    t2 = asyncio.create_task(router.generate(shared_prefix + [1002], max_new_tokens=4))
    t3 = asyncio.create_task(router.generate(shared_prefix + [1003], max_new_tokens=4))
    t4 = asyncio.create_task(router.generate(shared_prefix + [1004], max_new_tokens=4))
    await asyncio.sleep(0.02)
    mid_summary = router.health_summary()
    checker.check("imbalance-spillover-uses-both",
                  mid_summary[0]["inflight_requests"] > 0 and mid_summary[1]["inflight_requests"] > 0,
                  repr(mid_summary))
    gate.set()
    await asyncio.gather(t1, t2, t3, t4)
    r0.block_event = None
    r1.block_event = None

    kv = await router.kv_stats()
    checker.check("kv-stats-aggregated",
                  kv is not None and kv.total_pages == 200 and kv.capacity_tokens == 3200,
                  repr(kv))

    r0.alive = False
    done_failover = await router.generate(shared_prefix + [2001], max_new_tokens=4)
    checker.check("failover-to-healthy-replica", done_failover["generated_ids"] == [101],
                  repr(done_failover))
    checker.check("healthy-count-degraded", router.healthy_replica_count() == 1)

    r1.alive = False
    checker.check("all-down-not-alive", not router.is_alive())
    try:
        await router.generate(shared_prefix, max_new_tokens=4)
        checker.check("all-down-raises-unavailable", False, "expected ComputeUnavailableError")
    except ComputeUnavailableError:
        checker.check("all-down-raises-unavailable", True)

    r0.alive = True
    r1.alive = True
    r0.delay = 0.2
    r1.delay = 0.2
    stream = router.generate_stream(shared_prefix + [3001], max_new_tokens=4)
    first = await stream.__anext__()
    checker.check("stream-first-token", "token_id" in first, repr(first))
    owner_id = int(first["token_id"]) - 100
    await stream.aclose()
    expected_r0 = 1 if owner_id == 0 else 0
    expected_r1 = 1 if owner_id == 1 else 0
    checker.check("stream-cancel-propagated",
                  r0.cancelled_count == expected_r0 and r1.cancelled_count == expected_r1
                  and router.health_summary()[owner_id]["inflight_requests"] == 0,
                  f"owner={owner_id} r0_cancel={r0.cancelled_count} r1_cancel={r1.cancelled_count} {router.health_summary()}")
    r0.delay = 0.0
    r1.delay = 0.0

    def fail_stream(*args, **kwargs):
        raise RuntimeError("stream construction failed")

    for client in (r0, r1):
        client.generate_stream = fail_stream
    try:
        await router.generate([1, 2], 1)
    except RuntimeError:
        pass
    checker.check("stream-construction-releases-accounting",
                  all(s["inflight_requests"] == 0 and s["inflight_prompt_tokens"] == 0
                      for s in router.health_summary()))

    await router.shutdown()
    checker.check("router-shutdown-all", r0.shutdown_called and r1.shutdown_called)

    c0 = FakeReplicaClient(0, max_inflight=4)
    c1 = FakeReplicaClient(1, max_inflight=4)
    cancel_router = ReplicaRouter([c0, c1], devices=["0", "1"], prefix_block_tokens=16)
    await cancel_router.start()

    c0.delay = 0.2
    cancel_prefix = list(range(7000, 7064))
    stream = cancel_router.generate_stream(cancel_prefix + [1], max_new_tokens=4)
    first = await stream.__anext__()
    checker.check("cancel-no-record-first-token", first["token_id"] == 100, repr(first))
    await stream.aclose()
    c0.delay = 0.0
    after_cancel = await cancel_router.generate(cancel_prefix + [2], max_new_tokens=4)
    checker.check("cancelled-stream-does-not-record-prefix",
                  after_cancel["generated_ids"] == [101]
                  and cancel_router.health_summary()[0]["prefix_hits"] == 0,
                  f"{after_cancel} {cancel_router.health_summary()}")

    err_prefix = list(range(8000, 8064))
    orig_c0_stream = c0.generate_stream

    async def failing_stream(input_ids, max_new_tokens, **kwargs):
        raise ComputeError("prefill failed")
        yield {}

    c0.generate_stream = failing_stream
    try:
        await cancel_router.generate(err_prefix + [1], max_new_tokens=4)
        checker.check("error-stream-raises", False, "expected ComputeError")
    except ComputeError:
        checker.check("error-stream-raises", True)
    c0.generate_stream = orig_c0_stream
    after_error = await cancel_router.generate(err_prefix + [2], max_new_tokens=4)
    checker.check("failed-stream-does-not-record-prefix",
                  after_error["generated_ids"] == [101]
                  and cancel_router.health_summary()[0]["prefix_hits"] == 0,
                  f"{after_error} {cancel_router.health_summary()}")

    done_cancel_prefix = list(range(9000, 9064))

    async def cancelled_done_stream(input_ids, max_new_tokens, **kwargs):
        yield {"done": {"event": "done", "finish_reason": "cancelled", "generated_ids": []}}

    c0.generate_stream = cancelled_done_stream
    events_cancelled = [e async for e in cancel_router.generate_stream(done_cancel_prefix + [1], max_new_tokens=4)]
    checker.check("cancelled-done-event-yielded",
                  len(events_cancelled) == 1 and events_cancelled[0]["done"]["finish_reason"] == "cancelled",
                  repr(events_cancelled))
    c0.generate_stream = orig_c0_stream
    after_done_cancel = await cancel_router.generate(done_cancel_prefix + [2], max_new_tokens=4)
    checker.check("cancelled-finish-reason-does-not-record-prefix",
                  after_done_cancel["generated_ids"] == [101]
                  and cancel_router.health_summary()[0]["prefix_hits"] == 0,
                  f"{after_done_cancel} {cancel_router.health_summary()}")

    after_done_cancel_hit = await cancel_router.generate(done_cancel_prefix + [3], max_new_tokens=4)
    checker.check("completed-request-records-prefix",
                  after_done_cancel_hit["generated_ids"] == [101]
                  and cancel_router.health_summary()[1]["prefix_hits"] == 1,
                  f"{after_done_cancel_hit} {cancel_router.health_summary()}")

    async def stats_with_slots(timeout: float = 5.0):
        return ComputeKVStats(
            page_tokens=16, total_pages=10, used_pages=1, free_pages=9,
            capacity_tokens=160, free_tokens=144, active_requests=1, queued_requests=0,
            banker_safe=True, overcommit_pages=0, draft_slots=[{"slot": 0, "draft_tokens": 4}],
        )

    c0.kv_stats = stats_with_slots
    merged_slots_kv = await cancel_router.kv_stats()
    checker.check("kv-stats-preserves-draft-slots",
                  merged_slots_kv is not None and merged_slots_kv.draft_slots == [{"slot": 0, "draft_tokens": 4}],
                  repr(merged_slots_kv))
    async def timed_out_stats(timeout=5.0):
        raise asyncio.TimeoutError

    c1.kv_stats = timed_out_stats
    try:
        await cancel_router.kv_stats()
    except asyncio.TimeoutError:
        checker.check("partial-stats-do-not-replace-total", cancel_router.last_kv_stats is merged_slots_kv)
    else:
        checker.check("partial-stats-rejected", False)

    for reason in ("error", "timeout", "none", None, "late_error"):
        async def failed_terminal(*args, **kwargs):
            yield {"done": {"finish_reason": "stop" if reason == "late_error" else reason}}
            if reason == "late_error":
                raise asyncio.TimeoutError

        c0.generate_stream = c1.generate_stream = failed_terminal
        before = list(cancel_router._prefix_lru)
        try:
            await cancel_router.generate(list(range(12000, 12064)), 2)
        except asyncio.TimeoutError:
            checker.check("late-timeout-propagated", reason == "late_error")
        checker.check(f"no-affinity-{reason}", list(cancel_router._prefix_lru) == before)
    await cancel_router.shutdown()

    h0 = FakeReplicaClient(0, max_inflight=8)
    h1 = FakeReplicaClient(1, max_inflight=8)
    http_router = ReplicaRouter([h0, h1], devices=["0,1", "2,3"], prefix_block_tokens=16)
    await http_router.start()
    tok = DummyTokenizer()
    service = ChatService(
        processor=tok,
        compute=http_router,
        model_name="test-dp",
        max_seq_len=4096,
        supports_reasoning=False,
    )
    app = shelf_server.create_app(
        service,
        http_router,
        {
            "model": "test-dp",
            "data_parallel": 2,
            "max_concurrent_requests": 8,
            "total_max_concurrent_requests": 16,
        },
    )
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/health")
        body = await resp.json()
        checker.check("http-health-200",
                      resp.status == 200 and body["healthy"] is True
                      and body["data_parallel"] == 2 and body["healthy_replicas"] == 2
                      and len(body["replicas"]) == 2,
                      repr(body))
        readiness = await client.get("/readiness")
        checker.check("http-readiness-200", readiness.status == 200)
        meta = await (await client.get("/v1/meta")).json()
        checker.check("http-meta-dp",
                      meta.get("data_parallel") == 2 and len(meta.get("replicas", [])) == 2
                      and meta["kv_cache"]["total_pages"] == 200,
                      repr(meta))

        chat_resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "test-dp",
                "messages": [{"role": "user", "content": "A" * 80}],
                "max_tokens": 4,
            },
        )
        chat_body = await chat_resp.json()
        checker.check("http-chat-dp-200",
                      chat_resp.status == 200
                      and chat_body["choices"][0]["message"]["content"] == "r0",
                      repr(chat_body))

        h0.alive = False
        h1.alive = False
        down_health = await client.get("/health")
        checker.check("http-health-503-when-all-down", down_health.status == 503)
        down_chat = await client.post(
            "/v1/chat/completions",
            json={
                "model": "test-dp",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            },
        )
        checker.check("http-chat-503-when-all-down", down_chat.status == 503,
                      str(down_chat.status))
        down_stream = await client.post(
            "/v1/chat/completions",
            json={
                "model": "test-dp",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "stream": True,
            },
        )
        checker.check("http-stream-503-when-all-down", down_stream.status == 503,
                      str(down_stream.status))
        down_resp = await client.post(
            "/v1/responses",
            json={
                "model": "test-dp",
                "input": "hi",
                "max_output_tokens": 4,
            },
        )
        checker.check("http-responses-503-when-all-down", down_resp.status == 503,
                      str(down_resp.status))

    if hasattr(os, "memfd_create"):
        worker_code = (
            "import json, os, sys\n"
            "fd = int(os.environ['SHELF_PLE_SHARED_FD'])\n"
            "os.lseek(fd, 0, os.SEEK_SET)\n"
            "data = os.read(fd, 16)\n"
            "for line in sys.stdin:\n"
            "    msg = json.loads(line)\n"
            "    op = msg.get('op')\n"
            "    if op == 'ping':\n"
            "        print(json.dumps({'event':'pong','capabilities':{'prefix_cache':True},'mem':data.decode()}), flush=True)\n"
            "    elif op == 'shutdown':\n"
            "        print(json.dumps({'event':'shutdown'}), flush=True)\n"
            "        break\n"
        )
        ple_fd = shelf_server._create_shared_ple_fd()
        checker.check("memfd-created", ple_fd is not None)
        assert ple_fd is not None
        os.pwrite(ple_fd, b"SHELF_PLE_OK", 0)
        env = dict(os.environ, SHELF_PLE_SHARED_FD=str(ple_fd))
        c0 = AsyncComputeClient(
            [sys.executable, "-c", worker_code],
            env=env,
            pass_fds=(ple_fd,),
            log_prefix="[compute:r0] ",
        )
        c1 = AsyncComputeClient(
            [sys.executable, "-c", worker_code],
            env=env,
            pass_fds=(ple_fd,),
            log_prefix="[compute:r1] ",
        )
        real_router = ReplicaRouter([c0, c1], devices=["0", "1"], shared_ple_fd=ple_fd)
        await real_router.start()
        pids = [c0._proc.pid, c1._proc.pid]
        checker.check("memfd-children-started", real_router.is_alive() and all(p is not None for p in pids))
        await real_router.shutdown()
        orphan = False
        for pid in pids:
            try:
                os.kill(pid, 0)
                orphan = True
            except ProcessLookupError:
                pass
        checker.check("memfd-children-no-orphans", not orphan, repr(pids))


def main() -> int:
    checker = Checker("replica-router")
    asyncio.run(run_async_tests(checker))
    return checker.done()


if __name__ == "__main__":
    sys.exit(main())
