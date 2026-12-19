from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("tools", "src/apps/server", "src/apps/common")]

from mistral5_mini_fixture import generate_mini_checkpoint
from serverlib.chat_service import ChatService
from serverlib.compute_client import ComputeCapabilities
from serverlib.mistral5_vision import Mistral5VisionEncoder
from serverlib.vision_encoder import Qwen4VisionEncoder, VisionConfig
from shelf_chat.tekken import TekkenV15Tokenizer
from shelf_server import create_app, handle_messages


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
    def __init__(self, vision_supported: bool = True):
        self.capabilities = ComputeCapabilities(
            vision_supported=vision_supported,
            vision_gpu=vision_supported,
            vision_payload_format="SHLFMM02" if vision_supported else "none",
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
        path = kwargs.get("mm_payload_path")
        if path:
            assert Path(path).is_file()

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
def backend(request, tmp_path):
    if request.param == "qwen4":
        tokenizer = _QwenTokenizer()
        encoder = Qwen4VisionEncoder("/nonexistent", _qwen_config(), gpu_mode=True)
        model = "qwen4"
    else:
        pytest.importorskip("cv2")
        root, tokenizer = request.getfixturevalue("mistral_mini")
        encoder = Mistral5VisionEncoder(root, tokenizer)
        model = "mistral5"
    compute = _Compute()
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
    original_write = encoder.expand_prompt_and_write_payload

    def write_in_tmp(ids, encoded, *, shm_dir=None):
        return original_write(ids, encoded, shm_dir=str(tmp_path))

    encoder.expand_prompt_and_write_payload = write_in_tmp
    yield SimpleNamespace(
        service=service,
        compute=compute,
        encoder=encoder,
        tokenizer=tokenizer,
        model=model,
        tmp_path=tmp_path,
        original_write=original_write,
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
                    assert "message_start" in body
                    assert "message_stop" in body
                else:
                    assert json.loads(body)["type"] == "message"
                assert list(backend.tmp_path.iterdir()) == []

    asyncio.run(check())
    assert seen == [[first, second], [first, second]]


def test_anthropic_messages_reject_svg_mime_spoof_and_bad_base64(backend):
    raw = _png()
    svg = b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"
    blocks = [
        _image_block(svg, "image/svg+xml"),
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


def test_b77_1_cancel_during_prepare_and_response_prepare_failure(tmp_path):
    tokenizer = _QwenTokenizer()
    compute = _Compute()
    encoder = Qwen4VisionEncoder("/nonexistent", _qwen_config(), gpu_mode=True)
    service = ChatService(
        tokenizer,
        compute,
        "qwen4",
        max_seq_len=4096,
        supports_reasoning=False,
        vision_encoder=encoder,
    )
    raw = _png()
    payload_paths = []
    original_write = encoder.expand_prompt_and_write_payload

    def recording_write(ids, encoded, *, shm_dir=None):
        private_dir = tempfile.mkdtemp(
            prefix=f"shelf_mm_{os.getuid()}_{os.getpid()}_",
            dir=tmp_path,
        )
        result = original_write(ids, encoded, shm_dir=private_dir)
        payload_paths.append(result[1])
        return result

    encoder.expand_prompt_and_write_payload = recording_write
    prepared_ready = threading.Event()
    release_prepare = threading.Event()
    prepare_done = threading.Event()
    original_prepare = service.prepare

    def delayed_prepare(chat, **kwargs):
        prepared = original_prepare(chat, **kwargs)
        prepared_ready.set()
        try:
            release_prepare.wait(timeout=5)
        finally:
            prepare_done.set()
        return prepared

    service.prepare = delayed_prepare
    body = _request("qwen4", [raw], True)

    async def check():
        app = create_app(service, compute)
        request = make_mocked_request("POST", "/v1/messages", app=app)
        request.read = mock.AsyncMock(return_value=json.dumps(body).encode("utf-8"))
        task = asyncio.create_task(handle_messages(request))
        async with asyncio.timeout(5):
            while not prepared_ready.is_set():
                await asyncio.sleep(0.005)
        assert payload_paths
        assert Path(payload_paths[0]).is_file()
        try:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release_prepare.set()
        assert await asyncio.to_thread(prepare_done.wait, 5)
        await asyncio.sleep(0.1)
        assert list(tmp_path.iterdir()) == []

        service.prepare = original_prepare
        request = make_mocked_request("POST", "/v1/messages", app=app)
        request.read = mock.AsyncMock(return_value=json.dumps(body).encode("utf-8"))
        with mock.patch.object(
            web.StreamResponse,
            "prepare",
            side_effect=ConnectionResetError("client closed"),
        ):
            with pytest.raises(ConnectionResetError):
                await handle_messages(request)
        assert len(payload_paths) == 2
        for path in payload_paths:
            assert not Path(path).exists()
            assert not Path(path).parent.exists()
        assert list(tmp_path.iterdir()) == []

    asyncio.run(check())
