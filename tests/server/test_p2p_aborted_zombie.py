#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import site
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

SERVER_DIR = Path(__file__).resolve().parents[2] / "src" / "apps" / "server"
sys.path.insert(0, str(SERVER_DIR))

from aiohttp.test_utils import TestClient, TestServer

import shelf_server
from serverlib.compute_client import (
    AsyncComputeClient,
    ComputeCapabilities,
    ComputeFatalError,
    ComputeInvalidArgument,
)
from serverlib.replica_router import ReplicaRouter


FAKE_COMPUTE = r'''
import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    if op == "ping":
        event = {"event": "pong", "capabilities": {"prefix_cache": False}}
    elif op == "generate":
        event = {
            "event": "error",
            "request_id": request["request_id"],
            "message": "src/tp_team.hip:42: invalid state: mistral5: P2P team aborted",
        }
    elif op == "shutdown":
        event = {"event": "shutdown"}
    else:
        continue
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()
    if op == "generate":
        sys.exit(3)
    if op == "shutdown":
        break
'''


DELAYED_FATAL_COMPUTE = r'''
import json
import signal
import sys
import time


def terminate(signum, frame):
    sys.exit(99)


signal.signal(signal.SIGTERM, terminate)

for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    if op == "ping":
        event = {"event": "pong", "capabilities": {"prefix_cache": False}}
    elif op == "generate":
        event = {
            "event": "error",
            "request_id": request["request_id"],
            "message": "src/tp_team.hip:42: invalid state: mistral5: P2P team aborted",
        }
    elif op == "shutdown":
        event = {"event": "shutdown"}
    else:
        continue
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()
    if op == "generate":
        time.sleep(0.2)
        sys.exit(3)
    if op == "shutdown":
        break
'''


ORDINARY_ERROR_COMPUTE = r'''
import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    if op == "ping":
        event = {"event": "pong", "capabilities": {"prefix_cache": False}}
    elif op == "generate":
        event = {
            "event": "error",
            "request_id": request["request_id"],
            "code": "context_length_exceeded",
            "message": "invalid prompt or context length",
        }
    elif op == "shutdown":
        event = {"event": "shutdown"}
    else:
        continue
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()
    if op == "shutdown":
        break
'''


HUNG_FATAL_COMPUTE = r'''
import json
import signal
import sys
import time

signal.signal(signal.SIGTERM, lambda signum, frame: None)

for line in sys.stdin:
    request = json.loads(line)
    op = request.get("op")
    if op == "ping":
        event = {"event": "pong", "capabilities": {"prefix_cache": False}}
    elif op == "generate":
        event = {
            "event": "error",
            "request_id": request["request_id"],
            "message": "mistral5: P2P team aborted",
        }
    elif op == "shutdown":
        event = {"event": "shutdown"}
    else:
        continue
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()
    if op == "generate":
        time.sleep(60)
'''


class P2PAbortedZombieTests(unittest.IsolatedAsyncioTestCase):
    async def test_fatal_event_makes_health_unhealthy(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_compute.py"
            script.write_text(FAKE_COMPUTE, encoding="utf-8")
            compute = AsyncComputeClient(
                [sys.executable, "-I", str(script)], startup_timeout=2.0)
            await compute.start()
            service = SimpleNamespace(
                model_name="mistral5-test",
                max_seq_len=4096,
                prompt_processor=None,
                inference_budget_ceiling=1024,
                supported_reasoning_efforts=(),
                vision_supported=False,
            )
            app = shelf_server.create_app(service, compute)
            try:
                async with TestClient(TestServer(app)) as client:
                    response = await client.get("/health")
                    self.assertEqual(response.status, 200)
                    with self.assertRaises(ComputeFatalError):
                        await compute.generate([1, 2, 3], 1)
                    self.assertFalse(compute.is_alive())
                    self.assertIsInstance(compute.fatal_error, ComputeFatalError)
                    proc = compute._proc
                    self.assertIsNotNone(proc)
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                    self.assertEqual(proc.returncode, 3)
                    response = await client.get("/health")
                    body = await response.json()
                    self.assertEqual(response.status, 503)
                    self.assertEqual(body["status"], "unhealthy")
                    self.assertFalse(body["healthy"])
                    self.assertFalse(body["ready"])
                    response = await client.get("/readiness")
                    self.assertEqual(response.status, 503)
                    self.assertFalse((await response.json())["ready"])
            finally:
                await compute.shutdown()

    async def test_fatal_shutdown_waits_for_natural_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_compute.py"
            script.write_text(DELAYED_FATAL_COMPUTE, encoding="utf-8")
            compute = AsyncComputeClient(
                [sys.executable, "-I", str(script)], startup_timeout=2.0)
            await compute.start()
            proc = compute._proc
            self.assertIsNotNone(proc)
            try:
                with self.assertRaises(ComputeFatalError):
                    await compute.generate([1, 2, 3], 1)
                await compute.shutdown(timeout=2.0)
                self.assertEqual(proc.returncode, 3)
            finally:
                await compute.shutdown()

    async def test_ordinary_request_error_is_not_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_compute.py"
            script.write_text(ORDINARY_ERROR_COMPUTE, encoding="utf-8")
            compute = AsyncComputeClient(
                [sys.executable, "-I", str(script)], startup_timeout=2.0)
            await compute.start()
            try:
                with self.assertRaises(ComputeInvalidArgument):
                    await compute.generate([1, 2, 3], 1)
                self.assertIsNone(compute.fatal_error)
                self.assertTrue(compute.is_alive())
                self.assertEqual((await compute.ping())["event"], "pong")
            finally:
                await compute.shutdown()

    async def test_fatal_shutdown_escalates_to_sigkill(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_compute.py"
            script.write_text(HUNG_FATAL_COMPUTE, encoding="utf-8")
            compute = AsyncComputeClient(
                [sys.executable, "-I", str(script)], startup_timeout=2.0)
            await compute.start()
            proc = compute._proc
            self.assertIsNotNone(proc)
            try:
                with self.assertRaises(ComputeFatalError):
                    await compute.generate([1, 2, 3], 1)
                await asyncio.wait_for(compute.shutdown(timeout=0.2), timeout=2.0)
                self.assertIsNotNone(proc.returncode)
                self.assertEqual(proc.returncode, -9)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
                await compute.shutdown()

    async def test_serve_exits_and_cleans_up_after_compute_failure(self):
        compute = _FakeCompute()
        runner = _FakeRunner()

        def make_runner(app):
            runner.app = app
            return runner

        stop_event = asyncio.Event()
        site = _FakeSite(compute, stop_event)
        service = _FakeService()
        processor = SimpleNamespace(model_max_length=0)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text(
                json.dumps({"model_type": "qwen4"}), encoding="utf-8")
            opts = shelf_server.parse_args(["--model-dir", tmp])
            opts.compute = "unused"
            with (
                patch.object(shelf_server.asyncio, "Event", return_value=stop_event),
                patch.object(shelf_server, "_build_compute_client", return_value=compute),
                patch.object(shelf_server.codec, "load_processor", return_value=processor),
                patch.object(shelf_server.codec, "reasoning_capability", return_value={
                    "thinking": True,
                    "effort": True,
                    "open_token": 9,
                    "close_token": 10,
                    "default_effort": "medium",
                }),
                patch.object(shelf_server.codec, "reasoning_soft_close_ids", return_value=(10,)),
                patch.object(shelf_server.codec, "accepted_reasoning_efforts",
                             return_value=("low", "medium", "high", "max")),
                patch.object(shelf_server, "ChatService", return_value=service),
                patch.object(shelf_server, "_http_runner", side_effect=make_runner),
                patch.object(shelf_server.web, "TCPSite", return_value=site),
            ):
                rc = await asyncio.wait_for(shelf_server._serve(opts), timeout=3.0)
        self.assertEqual(rc, 1)
        self.assertTrue(runner.cleaned)
        self.assertTrue(compute.closed)

    async def test_replica_router_excludes_fatal_client(self):
        fatal = _FakeCompute()
        healthy = _FakeCompute()
        fatal.fatal_error = ComputeFatalError("mistral5: P2P team aborted")
        router = ReplicaRouter([fatal, healthy])
        for state in router._states:
            state.ready = True
        self.assertTrue(router.is_alive())
        self.assertIsNone(router.fatal_error)
        selected, _, _ = router._select_replica([1, 2, 3])
        self.assertEqual(selected.replica_id, 1)
        self.assertFalse(router.health_summary()[0]["healthy"])
        self.assertTrue(router.health_summary()[1]["healthy"])
        healthy.fatal_error = ComputeFatalError("mistral5: P2P team aborted")
        self.assertFalse(router.is_alive())
        self.assertIsInstance(router.fatal_error, ComputeFatalError)

    async def test_dp_health_is_503_only_when_no_replica_is_healthy(self):
        fatal = _FakeCompute()
        healthy = _FakeCompute()
        fatal.fatal_error = ComputeFatalError("mistral5: P2P team aborted")
        router = ReplicaRouter([fatal, healthy])
        for state in router._states:
            state.ready = True
        app = shelf_server.create_app(_FakeService(), router)
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/health")
            self.assertEqual(response.status, 200)
            body = await response.json()
            self.assertEqual(body["healthy_replicas"], 1)
            self.assertFalse(body["replicas"][0]["healthy"])
            self.assertEqual((await client.get("/readiness")).status, 200)
            healthy.fatal_error = ComputeFatalError("mistral5: P2P team aborted")
            self.assertEqual((await client.get("/health")).status, 503)
            self.assertEqual((await client.get("/readiness")).status, 503)


class _FakeCompute:
    def __init__(self):
        self.capabilities = ComputeCapabilities(prefix_cache=False)
        self.alive = True
        self.fatal_error = None
        self.closed = False
        self.inflight = 0
        self.queued = 0
        self.last_kv_stats = None

    async def start(self):
        pass

    def is_alive(self):
        return self.alive

    async def shutdown(self, timeout=10.0):
        self.closed = True
        self.alive = False


class _FakeService:
    inference_budget_ceiling = 32768
    supported_reasoning_efforts = ("low", "medium", "high", "max")
    vision_supported = False
    model_name = "mistral5-test"
    max_seq_len = 4096
    prompt_processor = None

    def __init__(self, **kwargs):
        pass


class _FakeRunner:
    def __init__(self):
        self.cleaned = False
        self.app = None

    async def setup(self):
        pass

    async def cleanup(self):
        self.cleaned = True
        if self.app is not None:
            await self.app["compute"].shutdown()


class _FakeSite:
    def __init__(self, compute, stop_event=None):
        self.compute = compute
        self.stop_event = stop_event

    async def start(self):
        self.compute.fatal_error = ComputeFatalError("mistral5: P2P team aborted")
        self.compute.alive = False
        if self.stop_event is not None:
            self.stop_event.set()


if __name__ == "__main__":
    unittest.main()
