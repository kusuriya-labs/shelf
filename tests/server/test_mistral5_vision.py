"""Pixtral の画像列、数値参照、HTTP 境界の検証。"""

import asyncio
import base64
import io
import json
import struct
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("tools", "src/apps/server", "src/apps/common")]
from mistral5_mini_fixture import generate_mini_checkpoint, load_all_tensors
from serverlib.chat_service import ChatService
from serverlib.compute_client import ComputeCapabilities
from serverlib.mistral5_vision import Mistral5VisionEncoder, PixtralConfig, encode_pixels
from serverlib.vision_encoder import BlockPerChannelInt8Linear, cleanup_mm_payload
from shelf_chat.tekken import TekkenV15Tokenizer, expand_image_tokens
from shelf_server import create_app


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    root = tmp_path_factory.mktemp("pixtral")
    generate_mini_checkpoint(root, include_vision=True, num_experts=2, num_experts_per_tok=1)
    return root, TekkenV15Tokenizer.from_dir(root)


def png(size=(29, 31), color="red"):
    raw = io.BytesIO()
    Image.new("RGBA", size, color).save(raw, format="PNG")
    return raw.getvalue()


def test_grid_and_tekken(mini):
    root, tok = mini
    cfg = PixtralConfig.read(root, tok)
    assert cfg.resize(1, 3000) == (28, 112)
    assert cfg.resize(225, 113) == (112, 56)
    assert cfg.resize(29, 30) == (56, 56)
    text = {"type": "text", "text": "A[IMG]"}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png()).decode()}}
    a = tok._encode_plain(text["text"])
    assert 10 not in a
    ids = tok.apply_chat_template([{"role": "user", "content": [text, image]}],
                                  enable_thinking=False)
    assert ids == [1, 3, 10, 10, 12, 10, 10, 13, *a, 4, 34, 35]
    ids = tok.apply_chat_template([{"role": "user", "content": [text, image, text, image]}],
                                  enable_thinking=False, image_grids=[(1, 2, 2), (1, 4, 2)])
    assert ids == [1, 3, *a, 10, 13, *a, 10, 12, 10, 13, 4, 34, 35]
    for grids in ([], [(1, 3, 4)], [(1, 0, 2)], [(2, 4, 4)]):
        with pytest.raises(ValueError):
            expand_image_tokens([10], grids, 2)


def test_pixtral_reference(mini):
    root, tok = mini
    cfg = PixtralConfig.read(root, tok)
    w = {k: v.float() for k, v in load_all_tensors(root).items()}
    pixels = torch.randn(3, 56, 84, generator=torch.Generator().manual_seed(11))
    actual = encode_pixels(pixels, cfg, w)

    def norm(x, key):
        return x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * w[key + ".weight"]

    tiles = pixels.reshape(3, 4, 14, 6, 14).permute(1, 3, 0, 2, 4).reshape(24, -1)
    x = norm(tiles @ w["vision_encoder.patch_conv.weight"].flatten(1).T, "vision_encoder.ln_pre")
    theta = torch.tensor([[y, y / 100, z / 10, z / 1000] for y in range(4) for z in range(6)])

    def rotate(q):
        a, b = q[..., ::2], q[..., 1::2]
        c, s = theta.cos(), theta.sin()
        return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)

    for i in range(2):
        p = f"vision_encoder.transformer.layers.{i}."
        h = norm(x, p + "attention_norm")
        q, k, v = [(h @ w[p + "attention.w" + t + ".weight"].T).reshape(24, 4, 8).transpose(0, 1)
                   for t in "qkv"]
        att = (rotate(q) @ rotate(k).transpose(1, 2) / 8 ** 0.5).softmax(-1) @ v
        x = x + att.transpose(0, 1).reshape(24, 32) @ w[p + "attention.wo.weight"].T
        h = norm(x, p + "ffn_norm")
        a, b, c = [w[p + f"feed_forward.w{j}.weight"].T for j in (1, 2, 3)]
        x = x + ((h @ a) * torch.sigmoid(h @ a) * (h @ c)) @ b
    x = norm(x, "pre_mm_projector_norm").reshape(2, 2, 3, 2, 32)
    x = x.permute(0, 2, 4, 1, 3).reshape(6, -1) @ w["patch_merger.merging_layer.weight"].T
    x = x @ w["vision_language_adapter.w_in.weight"].T
    x = 0.5 * x * (1 + torch.tanh((2 / torch.pi) ** 0.5 * (x + 0.044715 * x ** 3)))
    ref = x @ w["vision_language_adapter.w_out.weight"].T
    print("Pixtral max_abs_diff", float((actual - ref).abs().max()))
    torch.testing.assert_close(actual, ref, atol=4e-6, rtol=2e-5)


def test_int8_bf16_parity_and_speed(mini):
    root, tok = mini
    cfg = PixtralConfig.read(root, tok)
    weights = {k: v.float() for k, v in load_all_tensors(root).items()}
    pixels = torch.randn(3, 56, 84, generator=torch.Generator().manual_seed(11))
    reference = encode_pixels(pixels, cfg, weights)
    linears = {}
    nonlinear = {}
    for key, value in weights.items():
        if value.ndim == 2:
            linears[key.replace(".", "_")] = BlockPerChannelInt8Linear(value, block_size=128)
        else:
            nonlinear[key] = value
    quantized = encode_pixels(pixels, cfg, nonlinear, linears)
    cosine = torch.nn.functional.cosine_similarity(
        reference.flatten(), quantized.flatten(), dim=0).item()
    rmse = (reference - quantized).square().mean().sqrt().item()
    assert cosine >= 0.995
    assert rmse < 0.1
    bf16_weights = {k: v.bfloat16() for k, v in weights.items()}
    bf16 = encode_pixels(pixels.bfloat16(), cfg, bf16_weights)
    bf16_cosine = torch.nn.functional.cosine_similarity(
        reference.flatten(), bf16.float().flatten(), dim=0).item()
    assert bf16_cosine >= 0.995
    timings = {}
    for name, fn in (("fp32", lambda: encode_pixels(pixels, cfg, weights)),
                     ("int8", lambda: encode_pixels(pixels, cfg, nonlinear, linears))):
        for _ in range(2):
            fn()
        started = time.perf_counter()
        for _ in range(5):
            fn()
        timings[name] = (time.perf_counter() - started) * 200.0
    print("Mistral5 mini ViT fp32_ms=%.3f int8_ms=%.3f cos=%.6f rmse=%.6f bf16_cos=%.6f" % (
        timings["fp32"], timings["int8"], cosine, rmse, bf16_cosine))


def test_pixels_and_payload(mini, tmp_path):
    pytest.importorskip("cv2")
    enc = Mistral5VisionEncoder(*mini)
    assert enc._weights is None
    images = [png(), png((19, 29), (8, 99, 11, 0))]
    plan = enc.inspect_images(images)
    assert plan.tokens_per_image == [6, 4] and enc._weights is None
    out = enc.encode_image_bytes(images)
    white = enc.encode_image_bytes([png((19, 29), "white")])
    torch.testing.assert_close(white.image_embeds, out.image_embeds[4:])
    ids, path, delta = enc.expand_prompt_and_write_payload([1, 10, 3, 10, 4], out, shm_dir=str(tmp_path))
    try:
        data = Path(path).read_bytes()
        assert delta == 0 and ids == [1, 10, 10, 12, 10, 10, 13, 3, 10, 12, 10, 13, 4]
        assert struct.unpack_from("<8sIIII", data) == (b"SHLFMM01", 1, 6, 64, len(ids))
        assert struct.unpack_from("<6I", data, 40) == (1, 2, 4, 5, 8, 10)
        actual = np.frombuffer(data, dtype="<u2", offset=40 + 24 + len(ids) * 12)
        np.testing.assert_array_equal(actual, out.image_embeds.bfloat16().view(torch.uint16).numpy().ravel())
    finally:
        cleanup_mm_payload(path)
    assert not Path(path).exists()


def _cosine(a, b):
    return torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0).item()


def test_mistral5_vision_invalid_device_and_cuda_unavailable(mini):
    with pytest.raises(ValueError):
        Mistral5VisionEncoder(*mini, device="invalid")
    with mock.patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError):
            Mistral5VisionEncoder(*mini, device="gpu")
        enc = Mistral5VisionEncoder(*mini, device="auto")
        assert enc.device == "cpu"
        assert enc.backend == "cpu"


def test_mistral5_vision_gpu_resident_parity(mini):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    pytest.importorskip("cv2")
    cpu_enc = Mistral5VisionEncoder(*mini)
    reference = cpu_enc.encode_image_bytes([png()])
    gpu_enc = Mistral5VisionEncoder(*mini, device="gpu")
    try:
        with mock.patch("torch.cuda.mem_get_info",
                        return_value=(32 * 1024 ** 3, 32 * 1024 ** 3)):
            out = gpu_enc.encode_image_bytes([png()])
        assert gpu_enc.backend == "gpu-resident"
        assert _cosine(out.image_embeds, reference.image_embeds) >= 0.995
    finally:
        gpu_enc.close()


def test_mistral5_vision_gpu_stream_parity(mini):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    pytest.importorskip("cv2")
    cpu_enc = Mistral5VisionEncoder(*mini)
    reference = cpu_enc.encode_image_bytes([png()])
    gpu_enc = Mistral5VisionEncoder(*mini, device="gpu")
    try:
        with mock.patch("torch.cuda.mem_get_info",
                        return_value=(256 * 1024 * 1024, 32 * 1024 ** 3)):
            out = gpu_enc.encode_image_bytes([png()])
        assert gpu_enc.backend == "gpu-stream"
        assert len(gpu_enc._gpu_slots) == 2
        assert _cosine(out.image_embeds, reference.image_embeds) >= 0.995
    finally:
        gpu_enc.close()


def test_mistral5_vision_gpu_oom_shrinks_to_one_slot(mini):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    pytest.importorskip("cv2")
    gpu_enc = Mistral5VisionEncoder(*mini, device="gpu")
    original = Mistral5VisionEncoder._encode_pixels_gpu
    state = {"calls": 0}

    def flaky(self, pixels):
        state["calls"] += 1
        if state["calls"] == 1:
            raise torch.cuda.OutOfMemoryError("mock OOM")
        return original(self, pixels)

    try:
        with mock.patch("torch.cuda.mem_get_info",
                        return_value=(256 * 1024 * 1024, 32 * 1024 ** 3)), \
             mock.patch.object(Mistral5VisionEncoder, "_encode_pixels_gpu", flaky):
            out = gpu_enc.encode_image_bytes([png()])
        assert gpu_enc.backend == "gpu-stream"
        assert len(gpu_enc._gpu_slots) == 1
        assert out.image_embeds.shape[0] > 0
    finally:
        gpu_enc.close()


def test_mistral5_vision_gpu_persistent_oom_falls_back_to_cpu(mini):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    pytest.importorskip("cv2")
    cpu_enc = Mistral5VisionEncoder(*mini)
    reference = cpu_enc.encode_image_bytes([png()])
    gpu_enc = Mistral5VisionEncoder(*mini, device="gpu")

    def always_oom(self, pixels):
        raise torch.cuda.OutOfMemoryError("mock OOM")

    try:
        with mock.patch.object(Mistral5VisionEncoder, "_encode_pixels_gpu", always_oom):
            out = gpu_enc.encode_image_bytes([png()])
        assert gpu_enc.device == "cpu"
        assert gpu_enc.backend == "cpu"
        assert _cosine(out.image_embeds, reference.image_embeds) >= 0.995
    finally:
        gpu_enc.close()


def test_mistral5_vision_gpu_close_releases_buffers(mini):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    pytest.importorskip("cv2")
    gpu_enc = Mistral5VisionEncoder(*mini, device="gpu")
    gpu_enc.encode_image_bytes([png()])
    gpu_enc.close()
    assert gpu_enc._gpu_resident_weights is None
    assert gpu_enc._gpu_slots is None
    assert gpu_enc._gpu_slot_views is None
    assert gpu_enc._gpu_pinned_static is None
    assert gpu_enc._gpu_pinned_layers is None
    assert gpu_enc._gpu_copy_stream is None
    assert gpu_enc._gpu_ready_events is None
    assert gpu_enc._gpu_done_events is None
    assert gpu_enc._gpu_ready is False
    assert gpu_enc._gpu_resident is False


class Compute:
    inflight = queued = 0
    path = None

    async def kv_stats(self):
        return None

    async def shutdown(self):
        pass

    async def generate(self, ids, *args, **kwargs):
        self.path = Path(kwargs["mm_payload_path"])
        assert self.path.is_file() and kwargs["mrope_delta"] == 0
        assert ids.count(10) == 8 and ids.count(12) == ids.count(13) == 2
        return {"generated_ids": [129], "finish_reason": "length"}

    async def generate_stream(self, *args, **kwargs):
        done = await self.generate(*args, **kwargs)
        yield {"token_id": 129}
        yield {"done": done}


def test_vision_http(mini):
    pytest.importorskip("cv2")
    enc = Mistral5VisionEncoder(*mini)
    tok = mini[1]
    url = "data:image/png;base64," + base64.b64encode(png()).decode()

    async def check(enabled, limit):
        compute = Compute()
        compute.capabilities = ComputeCapabilities(vision_supported=enabled)
        service = ChatService(tok, compute, "shelf", limit, supported_reasoning_efforts=tok.reasoning_efforts,
                              default_reasoning_effort="high", vocab_size=tok.vocab_size, vision_encoder=enc)
        async with TestClient(TestServer(create_app(service, compute))) as client:
            assert (await (await client.get("/v1/meta")).json())["vision_supported"] == enabled
            for stream in (False, True):
                for data in (url, "http://localhost", "data:image/png;base64,YWJj", url.replace("png", "jpeg")):
                    part = {"type": "image_url", "image_url": {"url": data}}
                    req = {"model": "shelf", "messages": [{"role": "user", "content": [part, part]}],
                           "max_tokens": 2, "stream": stream, "enable_thinking": False}
                    response = await client.post("/v1/chat/completions", json=req)
                    body = await response.text()
                    if enabled and limit > 17 and data == url:
                        assert response.status == 200, body
                        assert ("[DONE]" in body if stream else json.loads(body)["usage"]["prompt_tokens"] == 17)
                        assert not compute.path.exists()
                    else:
                        assert response.status == 400, body
                        assert response.content_type == "application/json"
            if not enabled or limit == 17:
                assert compute.path is None

    for enabled, limit in ((True, 128), (False, 128), (True, 17)):
        asyncio.run(check(enabled, limit))
