from __future__ import annotations

import asyncio
import base64
import io
import json
import stat
import struct
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("tools", "src/apps/server", "src/apps/common")]

from mistral5_mini_fixture import generate_mini_checkpoint
from serverlib.chat_service import ChatService
from serverlib.compute_client import ComputeCapabilities
from serverlib.mistral5_vision import Mistral5VisionEncoder
from serverlib.replica_router import ReplicaRouter
from serverlib.vision_encoder import (
    MM_HEADER_STRUCT,
    MM_HEADER_V2_STRUCT,
    Qwen4VisionEncoder,
    VisionConfig,
    cleanup_mm_payload,
)
from shelf_chat.tekken import TekkenV15Tokenizer
from shelf_server import _http_runner, create_app, handle_messages


def _png(color=(255, 0, 0), size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _image_block(raw: bytes, media_type: str = "image/png") -> dict:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media_type,
            "data": base64.b64encode(raw).decode("ascii"),
        },
    }


def _request(model: str, images: list[bytes], stream: bool) -> dict:
    content = [{"type": "text", "text": "before"}]
    for index, raw in enumerate(images):
        content.extend([
            _image_block(raw),
            {"type": "text", "text": f"between-{index}"},
        ])
    return {
        "model": model,
        "max_tokens": 2,
        "stream": stream,
        "messages": [{"role": "user", "content": content}],
    }


class _QwenTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        ids = [1, 2]
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "image":
                        ids.extend([248053, 248056, 248054])
                    else:
                        ids.extend([10, 11])
            else:
                ids.extend([10, 11])
        return ids

    def encode(self, text, add_special_tokens=False):
        return [12] * max(1, len(text) // 4)

    def decode(self, ids, skip_special_tokens=False):
        return "ok"


def _qwen_config() -> VisionConfig:
    return VisionConfig(
        depth=27,
        hidden_size=1152,
        intermediate_size=4304,
        num_heads=16,
        num_position_embeddings=2304,
        out_hidden_size=2048,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        in_channels=3,
        image_token_id=248056,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
        mrope_section=(11, 11, 10),
        min_pixels=65536,
        max_pixels=1003520,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
    )


class _Compute:
    def __init__(self, model):
        self.capabilities = ComputeCapabilities(
            vision_supported=True,
            vision_gpu=model == "qwen4",
            vision_payload_format="SHLFMM02" if model == "qwen4" else "SHLFMM01",
        )
        self.inflight = 0
        self.queued = 0
        self.calls = []

    def is_alive(self) -> bool:
        return True

    async def shutdown(self):
        pass

    def _record(self, prompt_ids, kwargs):
        self.calls.append({"prompt_ids": list(prompt_ids), "kwargs": dict(kwargs)})
        path = Path(kwargs["mm_payload_path"])
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        qwen = self.capabilities.vision_gpu
        header = MM_HEADER_V2_STRUCT if qwen else MM_HEADER_STRUCT
        with path.open("rb") as payload:
            magic, version, count, _, length, *_ = header.unpack(payload.read(header.size))
            assert magic == self.capabilities.vision_payload_format.encode()
            assert version == (2 if qwen else 1)
            assert length == len(prompt_ids)
            positions = [i for i, token in enumerate(prompt_ids) if token == (248056 if qwen else 10)]
            assert count == len(positions) > 0
            assert struct.unpack(f"<{count}I", payload.read(4 * count)) == tuple(positions)

    async def generate(self, prompt_ids, max_new_tokens, **kwargs):
        self._record(prompt_ids, kwargs)
        return {"generated_ids": [129], "finish_reason": "stop"}

    async def generate_stream(self, prompt_ids, max_new_tokens, **kwargs):
        self._record(prompt_ids, kwargs)
        yield {"token_id": 129}
        yield {"done": {"generated_ids": [129], "finish_reason": "stop"}}

    async def generate_stream_batched(self, prompt_ids, max_new_tokens, **kwargs):
        async for event in self.generate_stream(prompt_ids, max_new_tokens, **kwargs):
            yield event


@pytest.fixture(scope="module")
def mistral_mini(tmp_path_factory):
    root = tmp_path_factory.mktemp("anthropic-pixtral")
    generate_mini_checkpoint(root, include_vision=True, num_experts=2, num_experts_per_tok=1)
    return root, TekkenV15Tokenizer.from_dir(root)


@pytest.fixture(params=["qwen4", "mistral5"])
def backend(request, tmp_path, monkeypatch):
    if request.param == "qwen4":
        tokenizer = _QwenTokenizer()
        encoder = Qwen4VisionEncoder("/nonexistent", _qwen_config(), gpu_mode=True)
        model = "qwen4"
    else:
        pytest.importorskip("cv2")
        root, tokenizer = request.getfixturevalue("mistral_mini")
        encoder = Mistral5VisionEncoder(root, tokenizer)
        model = "mistral5"
    compute = _Compute(model)
    if model == "mistral5":
        service = ChatService(
            tokenizer,
            compute,
            model,
            max_seq_len=4096,
            supported_reasoning_efforts=tokenizer.reasoning_efforts,
            default_reasoning_effort="high",
            vocab_size=tokenizer.vocab_size,
            vision_encoder=encoder,
        )
    else:
        service = ChatService(
            tokenizer,
            compute,
            model,
            max_seq_len=4096,
            supports_reasoning=False,
            vision_encoder=encoder,
        )

    def private_dir(*, prefix, dir):
        return tempfile.mkdtemp(prefix=prefix, dir=tmp_path)

    monkeypatch.setattr("serverlib.vision_encoder.tempfile", SimpleNamespace(mkdtemp=private_dir))
    return SimpleNamespace(
        service=service,
        compute=compute,
        encoder=encoder,
        model=model,
        tmp_path=tmp_path,
    )


def _raw_images(items):
    return [item[1] if isinstance(item, tuple) else item for item in items]


def test_anthropic_messages_real_png_stream_modes_and_image_order(backend):
    first = _png((255, 0, 0), (64, 64))
    second = _png((0, 0, 255), (80, 48))
    seen = []
    original_encode = backend.encoder.encode_image_bytes

    def recording_encode(raw_images):
        seen.append(_raw_images(raw_images))
        return original_encode(raw_images)

    backend.encoder.encode_image_bytes = recording_encode

    async def check():
        app = create_app(backend.service, backend.compute)
        async with TestClient(TestServer(app)) as client:
            for stream in (False, True):
                response = await client.post(
                    "/v1/messages",
                    json=_request(backend.model, [first, second], stream),
                )
                body = await response.text()
                assert response.status == 200, body
                if stream:
                    assert response.content_type == "text/event-stream"
                    assert "event: message_start" in body
                    assert "event: message_stop" in body
                    assert "event: error" not in body
                else:
                    assert json.loads(body)["type"] == "message"
                assert list(backend.tmp_path.iterdir()) == []

    with mock.patch("serverlib.vision_encoder.base64.b64decode", wraps=base64.b64decode) as decode:
        asyncio.run(check())
        assert decode.call_count == 4
    assert len(backend.compute.calls) == 2
    assert seen == [[first, second], [first, second]]


def test_anthropic_messages_reject_svg_mime_spoof_and_bad_base64(backend):
    raw = _png()
    svg = b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"
    blocks = [
        _image_block(svg, "image/svg+xml"),
        _image_block(svg, "image/png"),
        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
        _image_block(raw, "image/jpeg"),
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "!!!not-base64!!!",
            },
        },
    ]

    async def check():
        app = create_app(backend.service, backend.compute)
        async with TestClient(TestServer(app)) as client:
            for block in blocks:
                for stream in (False, True):
                    body = _request(backend.model, [raw], stream)
                    body["messages"][0]["content"] = [block]
                    response = await client.post("/v1/messages", json=body)
                    assert response.status == 400, await response.text()
                    assert response.content_type == "application/json"
                    assert list(backend.tmp_path.iterdir()) == []

    asyncio.run(check())


def test_anthropic_messages_reject_images_when_vision_is_disabled(backend):
    backend.compute.capabilities = ComputeCapabilities(
        vision_supported=False,
        vision_gpu=False,
        vision_payload_format="none",
    )
    raw = _png()

    async def check():
        app = create_app(backend.service, backend.compute)
        async with TestClient(TestServer(app)) as client:
            for stream in (False, True):
                response = await client.post(
                    "/v1/messages",
                    json=_request(backend.model, [raw], stream),
                )
                assert response.status == 400, await response.text()
                assert response.content_type == "application/json"
                assert list(backend.tmp_path.iterdir()) == []

    asyncio.run(check())


def test_messages_reject_assistant_and_tool_result_images(backend):
    image = _image_block(_png())
    user = {"role": "user", "content": "describe"}
    tool = {"type": "tool_use", "id": "t", "name": "read", "input": {}}
    result = {"type": "tool_result", "tool_use_id": "t", "content": [image]}
    cases = [
        ([user, {"role": "assistant", "content": [image]}, user], "user messages"),
        ([user, {"role": "assistant", "content": [tool]},
          {"role": "user", "content": [result]}], "image blocks in tool_result"),
    ]

    async def check():
        app = create_app(backend.service, backend.compute)
        async with TestClient(TestServer(app)) as client:
            for messages, reason in cases:
                for stream in (False, True):
                    body = _request(backend.model, [], stream)
                    body["messages"] = messages
                    response = await client.post("/v1/messages", json=body)
                    assert response.status == 400
                    assert reason in (await response.json())["error"]["message"]
        assert not backend.compute.calls
        assert not list(backend.tmp_path.iterdir())

    asyncio.run(check())


def test_messages_png_body_limit(backend):
    async def check():
        app = create_app(backend.service, backend.compute)
        async with TestClient(TestServer(app)) as client:
            for stream in (False, True):
                body = json.dumps(_request(backend.model, [_png()], stream)).encode()
                limit = body.ljust(16 * 1024 * 1024)
                response = await client.post("/v1/messages", data=io.BytesIO(limit))
                assert response.status == 200, await response.text()
                await response.read()
                response = await client.post("/v1/messages", data=io.BytesIO(limit + b" "))
                assert response.status == 413
                assert (await response.json())["error"]["type"] == "request_too_large"
        assert len(backend.compute.calls) == 2
        assert not list(backend.tmp_path.iterdir())

    asyncio.run(check())


def _stream_request(backend, compute=None):
    app = create_app(backend.service, backend.compute if compute is None else compute)
    request = make_mocked_request("POST", "/v1/messages", app=app)
    body = _request(backend.model, [_png()], True)
    request.read = mock.AsyncMock(return_value=json.dumps(body).encode())
    return request


@pytest.mark.parametrize("registered", [False, True])
def test_cancel_during_payload_registration(backend, registered):
    ready = threading.Event()
    release = threading.Event()
    prepare = backend.service.prepare

    def delayed_prepare(chat, *, cancel_event, register_mm_path):
        def register(path):
            if registered:
                register_mm_path(path)
            ready.set()
            assert release.wait(10)
            if not registered:
                register_mm_path(path)

        return prepare(chat, cancel_event=cancel_event, register_mm_path=register)

    backend.service.prepare = delayed_prepare

    async def check():
        task = asyncio.create_task(handle_messages(_stream_request(backend)))
        try:
            assert await asyncio.to_thread(ready.wait, 5)
            path, = backend.tmp_path.glob("*/*.bin")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            if registered:
                assert not path.parent.exists()
        finally:
            release.set()

    asyncio.run(check())
    assert not list(backend.tmp_path.iterdir())
    assert not backend.compute.calls


@pytest.mark.parametrize("failure", ["unavailable", "prepare", "first_write"])
def test_payload_cleanup_before_stream_iteration(backend, failure):
    async def check():
        if failure == "unavailable":
            router = mock.Mock(spec=ReplicaRouter)
            router.is_alive.return_value = False
            request = _stream_request(backend, router)
            assert (await handle_messages(request)).status == 503
        elif failure == "prepare":
            with mock.patch.object(web.StreamResponse, "prepare", side_effect=ConnectionResetError):
                with pytest.raises(ConnectionResetError):
                    await handle_messages(_stream_request(backend))
        else:
            with (
                mock.patch.object(web.StreamResponse, "prepare", return_value=None),
                mock.patch.object(web.StreamResponse, "write", side_effect=BrokenPipeError) as write,
            ):
                await handle_messages(_stream_request(backend))
                write.assert_awaited_once()
        assert not backend.compute.calls
        assert not list(backend.tmp_path.iterdir())

    with mock.patch("shelf_server.cleanup_mm_payload", wraps=cleanup_mm_payload) as cleanup:
        asyncio.run(check())
        cleanup.assert_called_once()
        assert cleanup.call_args.args[0]


def test_messages_disconnect_waiting_for_first_token(backend):
    async def check():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def stalled(prompt_ids, max_new_tokens, **kwargs):
            backend.compute._record(prompt_ids, kwargs)
            started.set()
            try:
                await asyncio.Future()
                yield {}
            finally:
                cancelled.set()

        backend.compute.generate_stream_batched = stalled
        runner = _http_runner(create_app(backend.service, backend.compute))
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/messages"
            async with ClientSession() as client, asyncio.timeout(5):
                response = await client.post(url, json=_request(backend.model, [_png()], True))
                assert response.status == 200
                await started.wait()
                path, = backend.tmp_path.glob("*/*.bin")
                response.close()
                await cancelled.wait()
                while path.parent.exists():
                    await asyncio.sleep(0.01)
        finally:
            await runner.cleanup()
        assert not list(backend.tmp_path.iterdir())

    asyncio.run(check())
