#!/usr/bin/env python3
"""Unit and regression tests for Qwen4 Vision frontend, protocol, security, lifecycle, and HF parity."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image, ImageDraw
from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, make_mocked_request

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "src/apps/server"),
    str(ROOT / "src/apps/common"),
]

import shelf_server  # noqa: E402
from serverlib.chat_service import ChatService, PreparedChat  # noqa: E402
from serverlib.compute_client import ComputeCapabilities  # noqa: E402
from serverlib.openai_protocol import (  # noqa: E402
    OpenAIProtocolError,
    openai_messages_to_hf,
    openai_messages_to_hf_multimodal,
    parse_chat_request,
    parse_user_content,
)
from serverlib.replica_router import ReplicaRouter  # noqa: E402
from serverlib.vision_encoder import (  # noqa: E402
    MM_HEADER_STRUCT,
    MM_HEADER_V2_STRUCT,
    MM_PAYLOAD_MAGIC,
    MM_PAYLOAD_V2_MAGIC,
    MM_PAYLOAD_V2_VERSION,
    MM_PAYLOAD_VERSION,
    Qwen4VisionEncoder,
    VisionConfig,
    _Qwen4VisionTower,
    cleanup_mm_payload,
    compute_mrope_positions,
    detect_vision_config,
    float32_to_bf16_u16,
    inspect_image_bytes,
    parse_data_url_image,
    preprocess_image_bytes_numpy,
    preprocess_images,
    preprocess_images_numpy,
    resolve_vision_cpu_dtype,
    smart_resize,
    write_mm_payload,
    write_mm_payload_v2,
)


def _make_image_b64(size=(64, 64), color=(255, 0, 0), fmt="PNG") -> tuple[bytes, str]:
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    draw.rectangle((8, 8, max(9, size[0] - 8), max(9, size[1] - 8)), fill=(0, 0, 255))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    raw = buf.getvalue()
    return raw, base64.b64encode(raw).decode("ascii")


def _make_animated_gif_b64() -> tuple[bytes, str, bytes]:
    f0 = Image.new("RGB", (64, 64), (240, 10, 10))
    f1 = Image.new("RGB", (64, 64), (10, 240, 10))
    buf = io.BytesIO()
    f0.save(buf, format="GIF", save_all=True, append_images=[f1], duration=50, loop=0)
    raw_anim = buf.getvalue()
    buf0 = io.BytesIO()
    f0.save(buf0, format="GIF")
    raw_f0 = buf0.getvalue()
    return raw_anim, base64.b64encode(raw_anim).decode("ascii"), raw_f0


def _default_vcfg() -> VisionConfig:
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


class _DummyTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        ids = [1, 2]
        for msg in messages:
            content = msg.get("content")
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


class _DummyCompute:
    def __init__(self, *, vision_supported: bool = True, vision_gpu: bool = True):
        self.capabilities = ComputeCapabilities(
            vision_supported=vision_supported,
            vision_gpu=vision_gpu,
            vision_payload_format="SHLFMM02" if vision_gpu else "none",
        )
        self.calls: list[dict] = []

    def is_alive(self) -> bool:
        return True

    @property
    def inflight(self) -> int:
        return 0

    @property
    def queued(self) -> int:
        return 0

    @property
    def last_kv_stats(self):
        return None

    async def generate(self, prompt_ids, max_new_tokens, **kwargs):
        self.calls.append({"prompt_ids": list(prompt_ids), "kwargs": dict(kwargs)})
        mm_path = kwargs.get("mm_payload_path")
        if mm_path:
            assert os.path.isfile(mm_path), f"payload missing during generate: {mm_path}"
        return {"generated_ids": [100], "finish_reason": "stop"}

    async def generate_stream(self, prompt_ids, max_new_tokens, **kwargs):
        self.calls.append({"prompt_ids": list(prompt_ids), "kwargs": dict(kwargs)})
        yield {"token_id": 100}
        yield {"done": {"generated_ids": [100], "finish_reason": "stop"}}

    async def generate_stream_batched(self, prompt_ids, max_new_tokens, **kwargs):
        async for ev in self.generate_stream(prompt_ids, max_new_tokens, **kwargs):
            yield ev


class VisionProtocolAndMathTests(unittest.TestCase):
    def test_openai_image_url_base64_and_ssrf_rejection(self):
        raw, b64 = _make_image_b64()
        data_url = f"data:image/png;base64,{b64}"
        req = parse_chat_request({
            "model": "qwen4",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
        })
        hf_msgs, imgs = openai_messages_to_hf_multimodal(req.messages)
        self.assertEqual(len(imgs), 1)
        self.assertEqual(imgs[0], raw)
        self.assertEqual(
            hf_msgs[0]["content"],
            [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image"},
            ],
        )
        self.assertEqual(openai_messages_to_hf(req.messages), hf_msgs)

        for bad_url in (
            "https://example.com/a.png",
            "http://127.0.0.1:8082/secret",
            "file:///etc/passwd",
            "data:text/plain;base64,AAAA",
            "data:image/png;base64,NOT_VALID_BASE64!!!",
            "data:image/png;base64,ABC",
        ):
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(OpenAIProtocolError) as ctx:
                    parse_chat_request({
                        "model": "qwen4",
                        "messages": [{
                            "role": "user",
                            "content": [{"type": "image_url", "image_url": {"url": bad_url}}],
                        }],
                    })
                self.assertEqual(ctx.exception.status, 400)

    def test_single_base64_decode_and_input_text_compat(self):
        _, b64 = _make_image_b64()
        body = {
            "model": "qwen4",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Hello "},
                    {"type": "text", "text": "world"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }],
        }
        with mock.patch("serverlib.vision_encoder.base64.b64decode", wraps=base64.b64decode) as spy:
            req = parse_chat_request(body)
            self.assertEqual(spy.call_count, 0)
            hf_msgs, imgs = openai_messages_to_hf_multimodal(req.messages)
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(len(imgs), 1)
            self.assertEqual(hf_msgs[0]["content"][0], {"type": "text", "text": "Hello "})

        # Text-only with input_text remains plain string
        text_only = parse_chat_request({
            "model": "qwen4",
            "messages": [{
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            }],
        })
        self.assertEqual(openai_messages_to_hf(text_only.messages), [{"role": "user", "content": "hello"}])

    def test_mime_spoofing_rejection_and_animated_first_frame(self):
        png_raw, _ = _make_image_b64(fmt="PNG")
        with self.assertRaises(ValueError) as ctx:
            inspect_image_bytes([("image/jpeg", png_raw)])
        self.assertIn("mismatch", str(ctx.exception).lower())

        # Valid matching MIME passes
        plan = inspect_image_bytes([("image/png", png_raw)])
        self.assertEqual(plan.grids, [(1, 16, 16)])

        # Animated GIF uses frame 0 deterministically
        anim_raw, _, f0_raw = _make_animated_gif_b64()
        pv_anim, g_anim = preprocess_image_bytes_numpy([("image/gif", anim_raw)])
        pv_f0, g_f0 = preprocess_image_bytes_numpy([("image/gif", f0_raw)])
        self.assertEqual(g_anim, g_f0)
        np.testing.assert_array_equal(pv_anim, pv_f0)

    def test_predecode_dos_limits_and_decompression_bomb_400(self):
        png_raw, png_b64 = _make_image_b64(size=(64, 64))
        with mock.patch.dict(os.environ, {"SHELF_VISION_MAX_IMAGES": "2"}):
            with self.assertRaises(ValueError):
                inspect_image_bytes([png_raw, png_raw, png_raw])

        with mock.patch.dict(os.environ, {"SHELF_VISION_MAX_IMAGE_SOURCE_PIXELS": "1000"}):
            with self.assertRaises(ValueError):
                inspect_image_bytes([png_raw])

        with mock.patch.dict(os.environ, {"SHELF_VISION_MAX_PATCHES": "100"}):
            with self.assertRaises(ValueError):
                inspect_image_bytes([png_raw])

        # Pillow DecompressionBombError must become OpenAIProtocolError (HTTP 400), never 500
        tok = _DummyTokenizer()
        compute = _DummyCompute(vision_supported=True, vision_gpu=True)
        enc = Qwen4VisionEncoder("/nonexistent", _default_vcfg(), gpu_mode=True)
        service = ChatService(tok, compute, "qwen4", max_seq_len=4096, vision_encoder=enc)
        req = parse_chat_request({
            "model": "qwen4",
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}],
            }],
        })
        orig_max = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = 100
            with self.assertRaises(OpenAIProtocolError) as ctx:
                service.prepare(req)
            self.assertEqual(ctx.exception.status, 400)
        finally:
            Image.MAX_IMAGE_PIXELS = orig_max

    def test_mm_directory_lifetime_and_exclusive_creation(self):
        args = dict(embed_positions=np.array([1], dtype=np.uint32),
                    pos_3d=np.zeros((3, 3), dtype=np.uint32), grid_thw=[(1, 2, 2)],
                    pixel_values_bf16_u16=np.zeros((4, 1536), dtype="<u2"))
        path = Path(write_mm_payload_v2(**args))
        try:
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        finally:
            cleanup_mm_payload(str(path))
        self.assertFalse(path.parent.exists())
        path = Path(write_mm_payload_v2(**args))
        path.unlink()
        with self.assertNoLogs(level="ERROR"):
            cleanup_mm_payload(str(path))
            cleanup_mm_payload(str(path))
        self.assertFalse(path.parent.exists())
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "shelf_mm_existing.bin.tmp"
            marker.write_bytes(b"keep")
            with mock.patch("serverlib.vision_encoder.uuid.uuid4") as uid:
                uid.return_value.hex = "existing"
                with self.assertRaises(FileExistsError):
                    write_mm_payload_v2(**args, shm_dir=tmp)
            self.assertEqual(marker.read_bytes(), b"keep")
            link = Path(tmp) / "link"
            link.symlink_to(tmp)
            with self.assertRaises(RuntimeError):
                write_mm_payload_v2(**args, shm_dir=str(link))

    def test_private_shm_permissions_and_write_error_cleanup(self):
        seq_len = 16
        embed_positions = np.arange(2, 6, dtype=np.uint32)
        pos_3d = np.zeros((3, seq_len), dtype=np.uint32)
        pv = np.zeros((16, 1536), dtype="<u2")
        with tempfile.TemporaryDirectory() as tmp:
            priv_sub = os.path.join(tmp, "priv")
            path = write_mm_payload_v2(
                embed_positions=embed_positions,
                pos_3d=pos_3d,
                grid_thw=[(1, 4, 4)],
                pixel_values_bf16_u16=pv,
                shm_dir=priv_sub,
            )
            try:
                mode = stat.S_IMODE(os.lstat(path).st_mode)
                self.assertEqual(mode, 0o600)
            finally:
                if os.path.exists(path):
                    os.unlink(path)

            # v1 write failure cleans up tmp file
            embeds = torch.zeros((4, 2048), dtype=torch.bfloat16)
            with mock.patch("os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    write_mm_payload(
                        embed_positions=embed_positions,
                        pos_3d=pos_3d,
                        embeds_bf16=embeds,
                        shm_dir=priv_sub,
                    )
            self.assertEqual(os.listdir(priv_sub), [])

            # v2 write failure cleans up tmp file
            with mock.patch("os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    write_mm_payload_v2(
                        embed_positions=embed_positions,
                        pos_3d=pos_3d,
                        grid_thw=[(1, 4, 4)],
                        pixel_values_bf16_u16=pv,
                        shm_dir=priv_sub,
                    )
            self.assertEqual(os.listdir(priv_sub), [])

    def test_zero_temp_file_leaks_on_validation_cancel_and_http_errors(self):
        _, png_b64 = _make_image_b64(size=(64, 64))
        tok = _DummyTokenizer()
        vcfg = _default_vcfg()

        with tempfile.TemporaryDirectory() as shm_dir:
            enc = Qwen4VisionEncoder("/nonexistent", vcfg, gpu_mode=True)
            orig_write = enc.expand_prompt_and_write_payload

            def _write_in_tmp(ids, encoded):
                return orig_write(ids, encoded, shm_dir=shm_dir)

            enc.expand_prompt_and_write_payload = _write_in_tmp  # type: ignore[method-assign]

            # 1. Reasoning rejection leaves 0 files (validation runs BEFORE writing temp file)
            compute = _DummyCompute(vision_supported=True, vision_gpu=True)
            service_no_reason = ChatService(
                tok, compute, "qwen4", max_seq_len=4096,
                supports_reasoning=False, vision_encoder=enc,
            )
            req_reason = parse_chat_request({
                "model": "qwen4",
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}],
                }],
                "reasoning_budget_tokens": 128,
            })
            with self.assertRaises(OpenAIProtocolError):
                service_no_reason.prepare(req_reason)
            self.assertEqual(os.listdir(shm_dir), [])

            # 2. Context length exceeded leaves 0 files (checked BEFORE encoding)
            service_tiny_ctx = ChatService(
                tok, compute, "qwen4", max_seq_len=32, vision_encoder=enc,
            )
            req_ok = parse_chat_request({
                "model": "qwen4",
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}],
                }],
            })
            with self.assertRaises(OpenAIProtocolError):
                service_tiny_ctx.prepare(req_ok)
            self.assertEqual(os.listdir(shm_dir), [])

            # 3. Normal completion leaves 0 files
            service = ChatService(
                tok, compute, "qwen4", max_seq_len=4096,
                supports_reasoning=False, vision_encoder=enc,
            )
            asyncio.run(service.complete(req_ok))
            self.assertEqual(os.listdir(shm_dir), [])

            # 4. Cancellation DURING prepare_async leaves 0 files even after worker finishes!
            entered = threading.Event()
            release = threading.Event()
            orig_encode = enc.encode_image_bytes

            def _slow_encode(raw_images):
                entered.set()
                release.wait(timeout=5.0)
                return orig_encode(raw_images)

            enc.encode_image_bytes = _slow_encode  # type: ignore[method-assign]

            async def _run_cancel():
                task = asyncio.create_task(service.prepare_async(req_ok))
                while not entered.is_set():
                    await asyncio.sleep(0.005)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                release.set()
                await asyncio.sleep(0.05)

            asyncio.run(_run_cancel())
            self.assertEqual(os.listdir(shm_dir), [])

            # Restore fast encode for HTTP tests
            enc.encode_image_bytes = orig_encode  # type: ignore[method-assign]

            # 5. Unavailable ReplicaRouter and SSE response.prepare failure leave 0 files
            class _DeadReplica:
                capabilities = ComputeCapabilities(vision_supported=True, vision_gpu=True)
                max_inflight = 1
                inflight = 0
                queued = 0

                def is_alive(self):
                    return False

            router = ReplicaRouter([_DeadReplica()])
            router.capabilities = ComputeCapabilities(vision_supported=True, vision_gpu=True)
            service_dead = ChatService(tok, router, "qwen4", max_seq_len=4096, vision_encoder=enc)

            async def _run_http_checks():
                app = shelf_server.create_app(service_dead, router)
                req_stream = {
                    "model": "qwen4",
                    "stream": True,
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}],
                    }],
                }

                # Replica unavailable -> 503 and 0 temp files
                mock_req = make_mocked_request("POST", "/v1/chat/completions", app=app)
                mock_req.read = mock.AsyncMock(return_value=json.dumps(req_stream).encode("utf-8"))
                resp = await shelf_server.handle_chat_completions(mock_req)
                self.assertEqual(resp.status, 503)
                self.assertEqual(os.listdir(shm_dir), [])

                # SSE response.prepare failure -> 0 temp files
                app_live = shelf_server.create_app(service, compute)
                mock_req2 = make_mocked_request("POST", "/v1/chat/completions", app=app_live)
                mock_req2.read = mock.AsyncMock(return_value=json.dumps(req_stream).encode("utf-8"))
                with mock.patch.object(
                    web.StreamResponse, "prepare", side_effect=ConnectionResetError("client closed")
                ):
                    with self.assertRaises(ConnectionResetError):
                        await shelf_server.handle_chat_completions(mock_req2)
                self.assertEqual(os.listdir(shm_dir), [])

            asyncio.run(_run_http_checks())

    def test_non_mtp_or_unsupported_vision_rejected_before_sse_and_models_cap(self):
        _, png_b64 = _make_image_b64(size=(64, 64))
        tok = _DummyTokenizer()
        compute_off = _DummyCompute(vision_supported=False, vision_gpu=False)
        enc = Qwen4VisionEncoder("/nonexistent", _default_vcfg(), gpu_mode=True)
        service_off = ChatService(tok, compute_off, "qwen4", max_seq_len=4096, vision_encoder=enc)

        async def _check():
            app = shelf_server.create_app(service_off, compute_off)
            # /v1/models reflects actual compute vision_supported=False
            mreq = make_mocked_request("GET", "/v1/models", app=app)
            mresp = await shelf_server.handle_models(mreq)
            mdata = json.loads(mresp.body.decode("utf-8"))
            self.assertFalse(mdata["data"][0]["capabilities"]["vision"])

            # Streaming image request MUST return HTTP 400 BEFORE SSE headers!
            creq = make_mocked_request("POST", "/v1/chat/completions", app=app)
            creq.read = mock.AsyncMock(return_value=json.dumps({
                "model": "qwen4",
                "stream": True,
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}],
                }],
            }).encode("utf-8"))
            cresp = await shelf_server.handle_chat_completions(creq)
            self.assertEqual(cresp.status, 400)
            self.assertNotEqual(cresp.content_type, "text/event-stream")

            # When vision_supported=True, /v1/models advertises capabilities.vision=True
            compute_on = _DummyCompute(vision_supported=True, vision_gpu=True)
            service_on = ChatService(tok, compute_on, "qwen4", max_seq_len=4096, vision_encoder=enc)
            app_on = shelf_server.create_app(service_on, compute_on)
            mresp_on = await shelf_server.handle_models(make_mocked_request("GET", "/v1/models", app=app_on))
            mdata_on = json.loads(mresp_on.body.decode("utf-8"))
            self.assertTrue(mdata_on["data"][0]["capabilities"]["vision"])

        asyncio.run(_check())

    def test_vision_cli_opt_in_and_no_pillow_help_smoke(self):
        with tempfile.TemporaryDirectory() as mdir:
            (Path(mdir) / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SHELF_VISION", None)
                os.environ.pop("SHELF_DISABLE_VISION", None)
                opts_default = shelf_server.parse_args(["--model-dir", mdir])
                self.assertFalse(shelf_server.resolve_vision_enabled(opts_default))
                argv_default = shelf_server.build_compute_argv(opts_default)
                self.assertNotIn("--vision", argv_default)
                self.assertNotIn("--vision-device", argv_default)
                for key in ("SHELF_VISION_DEVICE", "SHELF_VISION_CPU_DTYPE"):
                    with mock.patch.dict(os.environ, {key: "invalid"}), self.assertRaises(SystemExit):
                        shelf_server.parse_args(["--model-dir", mdir, "--vision"])
                with mock.patch.dict(os.environ, {"SHELF_VISION_DEVICE": "cpu"}):
                    cpu = shelf_server.parse_args(["--model-dir", mdir, "--vision"])
                    with mock.patch.dict(sys.modules, {"torch": None}), self.assertRaisesRegex(SystemExit, "PyTorch"):
                        shelf_server._validate_model_dirs(cpu)

                opts_on = shelf_server.parse_args(["--model-dir", mdir, "--vision"])
                self.assertTrue(shelf_server.resolve_vision_enabled(opts_on))
                self.assertIn("--vision", shelf_server.build_compute_argv(opts_on))
                with mock.patch.dict(os.environ, {"SHELF_DISABLE_VISION": "1"}):
                    self.assertFalse(shelf_server.resolve_vision_enabled(opts_on))
                    self.assertIn("--no-vision", shelf_server.build_compute_argv(opts_on))
                with mock.patch.dict(sys.modules, {"numpy": None}):
                    with self.assertRaisesRegex(SystemExit, "numpy"):
                        shelf_server._validate_model_dirs(opts_on)

                opts_override = shelf_server.parse_args(["--model-dir", mdir, "--vision", "--no-vision"])
                self.assertFalse(shelf_server.resolve_vision_enabled(opts_override))
                self.assertIn("--no-vision", shelf_server.build_compute_argv(opts_override))

            with mock.patch.dict(os.environ, {"SHELF_VISION": "1"}):
                opts_env = shelf_server.parse_args(["--model-dir", mdir])
                self.assertTrue(shelf_server.resolve_vision_enabled(opts_env))
                opts_env_off = shelf_server.parse_args(["--model-dir", mdir, "--no-vision"])
                self.assertFalse(shelf_server.resolve_vision_enabled(opts_env_off))

        # Verify shelf_server.py --help and text-only protocol work when PIL is completely blocked
        probe = (
            "import sys\n"
            "class _BlockPIL:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname == 'PIL' or fullname.startswith('PIL.'):\n"
            "            raise ModuleNotFoundError('No module named PIL')\n"
            "sys.meta_path.insert(0, _BlockPIL())\n"
            f"sys.path[:0] = [{str(ROOT / 'src/apps/server')!r}, {str(ROOT / 'src/apps/common')!r}]\n"
            "import shelf_server\n"
            "from serverlib.openai_protocol import parse_chat_request\n"
            "parse_chat_request({'model': 'm', 'messages': [{'role': 'user', 'content': 'hi'}]})\n"
            "try:\n"
            "    shelf_server.parse_args(['--help'])\n"
            "except SystemExit as e:\n"
            "    sys.exit(e.code)\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--vision", proc.stdout)

    def test_detect_vision_config_unified_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # language_model_only -> None
            (root / "config.json").write_text(json.dumps({
                "language_model_only": True,
                "vision_config": {"model_type": "qwen4_moe_vision"},
            }))
            self.assertIsNone(detect_vision_config(str(root)))

            # head_dim > 80 -> None
            (root / "config.json").write_text(json.dumps({
                "vision_config": {"model_type": "qwen4_moe_vision", "hidden_size": 1536, "num_heads": 16},
            }))
            self.assertIsNone(detect_vision_config(str(root)))

            # unsupported model_type -> None
            (root / "config.json").write_text(json.dumps({
                "vision_config": {"model_type": "qwen3_vl_vision"},
            }))
            self.assertIsNone(detect_vision_config(str(root)))

    def test_numpy_preprocess_bf16_and_shlfmm02_format(self):
        img1 = Image.new("RGB", (512, 512), (200, 10, 10))
        draw1 = ImageDraw.Draw(img1)
        draw1.ellipse((80, 80, 240, 240), fill=(10, 200, 20))
        img2 = Image.new("RGB", (320, 256), (30, 40, 220))

        pv_pt, grids_pt = preprocess_images([img1, img2])
        pv_np, grids_np = preprocess_images_numpy([img1, img2])
        self.assertEqual(grids_np, grids_pt)
        np.testing.assert_allclose(pv_np, pv_pt.numpy(), rtol=1e-6, atol=1e-6)

        bf16_np = float32_to_bf16_u16(pv_np)
        bf16_pt = pv_pt.to(torch.bfloat16).view(torch.uint16).numpy()
        np.testing.assert_array_equal(bf16_np, bf16_pt)

        vcfg = _default_vcfg()
        enc = Qwen4VisionEncoder("/nonexistent", vcfg, gpu_mode=True)
        res = enc.encode_pil_images([img1, img2])
        self.assertIsNone(res.image_embeds)
        self.assertIsNotNone(res.pixel_values_bf16_u16)
        self.assertEqual(res.tokens_per_image, [256, 80])

        prompt_ids = [1, 248053, 248056, 248054, 10, 248053, 248056, 248054, 20]
        with tempfile.TemporaryDirectory() as tmp:
            expanded, path, delta = enc.expand_prompt_and_write_payload(prompt_ids, res, shm_dir=tmp)
            try:
                self.assertEqual(len(expanded), 7 + 256 + 80)
                raw = Path(path).read_bytes()
                hdr = MM_HEADER_V2_STRUCT.unpack_from(raw, 0)
                self.assertEqual(hdr[0], MM_PAYLOAD_V2_MAGIC)
                self.assertEqual(hdr[1], MM_PAYLOAD_V2_VERSION)
                self.assertEqual(hdr[2], 336)
                self.assertEqual(hdr[3], 2048)
                self.assertEqual(hdr[4], len(expanded))
                self.assertEqual(hdr[5:8], (11, 11, 10))
                self.assertEqual(hdr[8], 2)
                self.assertEqual(hdr[9], int(bf16_np.shape[0]))
                self.assertEqual(hdr[10], 1536)
                expected_len = (
                    MM_HEADER_V2_STRUCT.size
                    + 336 * 4
                    + 3 * len(expanded) * 4
                    + 2 * 3 * 4
                    + int(bf16_np.shape[0]) * 1536 * 2
                )
                self.assertEqual(len(raw), expected_len)
            finally:
                if os.path.exists(path):
                    os.unlink(path)

    def test_hf_reference_mrope_and_independent_image_processor(self):
        require_hf = os.environ.get("SHELF_REQUIRE_HF_VISION_REF") == "1"
        try:
            try:
                from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
                    Qwen2VLImageProcessorPil as HFImageProcessor,
                )
            except ImportError:
                from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
                    Qwen2VLImageProcessor as HFImageProcessor,
                )
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
        except Exception as exc:
            if require_hf:
                raise
            self.skipTest(f"transformers reference unavailable in this environment: {exc}")

        # 1. Independent HF Qwen2VL image processor comparison (multi-image non-square)
        img1 = Image.new("RGB", (320, 256), (180, 40, 20))
        ImageDraw.Draw(img1).rectangle((20, 20, 160, 120), fill=(20, 200, 100))
        img2 = Image.new("RGB", (192, 320), (30, 60, 210))
        hf_proc = HFImageProcessor(
            patch_size=16,
            temporal_patch_size=2,
            merge_size=2,
            size={"shortest_edge": 65536, "longest_edge": 1003520},
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
        )
        hf_out = hf_proc(images=[img1, img2], return_tensors="np")
        pv_np, grids_np = preprocess_images_numpy([img1, img2])
        hf_grids = [tuple(int(x) for x in row) for row in hf_out["image_grid_thw"]]
        self.assertEqual(grids_np, hf_grids)
        np.testing.assert_allclose(pv_np, hf_out["pixel_values"], rtol=1e-5, atol=1e-5)

        # 2. Independent HF get_rope_index comparison
        class _Ref:
            def __init__(self):
                self.config = type(
                    "C",
                    (),
                    {"vision_config": type("V", (), {"spatial_merge_size": 2})()},
                )()

            get_vision_position_ids = Qwen3_5Model.get_vision_position_ids
            get_rope_index = Qwen3_5Model.get_rope_index

        ref = _Ref()
        ids = (
            [1, 2, 248053]
            + [248056] * (16 * 16)
            + [248054, 10, 11, 248053]
            + [248056] * (8 * 12)
            + [248054, 20, 21, 22]
        )
        mm_types = [1 if t == 248056 else 0 for t in ids]
        grids = [(1, 32, 32), (1, 16, 24)]
        hf_pos, hf_delta = ref.get_rope_index(
            torch.tensor([ids], dtype=torch.long),
            torch.tensor([mm_types], dtype=torch.int32),
            image_grid_thw=torch.tensor(grids, dtype=torch.long),
        )
        our_pos, embed_positions, our_delta = compute_mrope_positions(ids, grids)
        np.testing.assert_array_equal(our_pos, hf_pos[:, 0, :].numpy().astype(np.uint32))
        self.assertEqual(our_delta, int(hf_delta.item()))
        self.assertEqual(len(embed_positions), 256 + 96)

    def test_qwen4_cpu_int8_parity_speed_and_cli(self):
        torch.manual_seed(3)
        hidden = 8
        intermediate = 16
        side = 4
        merged = hidden * 4
        cfg = VisionConfig(
            depth=1, hidden_size=hidden, intermediate_size=intermediate, num_heads=2,
            num_position_embeddings=side * side, out_hidden_size=hidden, patch_size=2,
            spatial_merge_size=2, temporal_patch_size=1, in_channels=3,
            image_token_id=10, vision_start_token_id=11, vision_end_token_id=12,
            mrope_section=(1, 1, 0), min_pixels=1, max_pixels=100,
            image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5),
        )

        def linear(out_features, in_features):
            return torch.randn(out_features, in_features) * 0.08, torch.randn(out_features) * 0.08

        weights = {}
        weights["patch_embed.proj.weight"], weights["patch_embed.proj.bias"] = linear(hidden, 12)
        weights["pos_embed.weight"] = torch.randn(side * side, hidden) * 0.08
        for name in ("norm1", "norm2"):
            weights[f"blocks.0.{name}.weight"] = torch.ones(hidden)
            weights[f"blocks.0.{name}.bias"] = torch.zeros(hidden)
        for prefix, out_features, in_features in (
            ("attn.qkv", 3 * hidden, hidden), ("attn.proj", hidden, hidden),
            ("mlp.linear_fc1", intermediate, hidden), ("mlp.linear_fc2", hidden, intermediate),
        ):
            weights[f"blocks.0.{prefix}.weight"], weights[f"blocks.0.{prefix}.bias"] = linear(
                out_features, in_features)
        weights["merger.norm.weight"] = torch.ones(hidden)
        weights["merger.norm.bias"] = torch.zeros(hidden)
        weights["merger.linear_fc1.weight"], weights["merger.linear_fc1.bias"] = linear(merged, merged)
        weights["merger.linear_fc2.weight"], weights["merger.linear_fc2.bias"] = linear(hidden, merged)
        pixels = torch.randn(side * side, 12)
        grids = [(1, side, side)]
        reference = _Qwen4VisionTower(cfg, weights, torch.float32)(pixels, grids).float()
        quantized = _Qwen4VisionTower(cfg, weights, "int8")(pixels, grids).float()
        cosine = torch.nn.functional.cosine_similarity(
            reference.flatten(), quantized.flatten(), dim=0).item()
        rmse = (reference - quantized).square().mean().sqrt().item()
        self.assertGreaterEqual(cosine, 0.995)
        self.assertLess(rmse, 0.05)
        timings = {}
        for name, tower in (("fp32", _Qwen4VisionTower(cfg, weights, torch.float32)),
                            ("int8", _Qwen4VisionTower(cfg, weights, "int8"))):
            for _ in range(3):
                tower(pixels, grids)
            started = time.perf_counter()
            for _ in range(10):
                tower(pixels, grids)
            timings[name] = (time.perf_counter() - started) * 100.0
        print("Qwen4 tiny ViT fp32_ms=%.3f int8_ms=%.3f cos=%.6f rmse=%.6f" % (
            timings["fp32"], timings["int8"], cosine, rmse))

        with tempfile.TemporaryDirectory() as model_dir:
            (Path(model_dir) / "config.json").write_text(
                json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
            opts = shelf_server.parse_args([
                "--model-dir", model_dir, "--vision", "--vision-device", "cpu",
                "--vision-cpu-dtype", "int8",
            ])
            argv = shelf_server.build_compute_argv(opts)
            self.assertIn("--vision-device", argv)
            self.assertEqual(argv[argv.index("--vision-device") + 1], "cpu")

    def test_vision_cpu_dtype_resolution_and_mistral5_device_argv(self):
        with mock.patch("serverlib.vision_encoder.Path.read_text", return_value="flags: avx512bf16"):
            self.assertEqual(resolve_vision_cpu_dtype("auto"), "bf16")
        with mock.patch("serverlib.vision_encoder.Path.read_text", return_value="flags: avx512_bf16"):
            self.assertEqual(resolve_vision_cpu_dtype("auto"), "bf16")
        for flags in ("flags: avx512_bf16\nflags: avx2", "flags: avx512_vnni", "flags: avx2"):
            with mock.patch("serverlib.vision_encoder.Path.read_text", return_value=flags):
                self.assertEqual(resolve_vision_cpu_dtype("auto"), "fp32")
        with mock.patch("serverlib.vision_encoder.Path.read_text", return_value="flags: avx512f"):
            self.assertEqual(resolve_vision_cpu_dtype("auto"), "fp32")
        self.assertEqual(resolve_vision_cpu_dtype("auto", mistral5=True), "fp32")

        with tempfile.TemporaryDirectory() as model_dir:
            (Path(model_dir) / "config.json").write_text(
                json.dumps({"model_type": "mistral5"}), encoding="utf-8")
            opts = shelf_server.parse_args([
                "--model-dir", model_dir, "--vision", "--vision-device", "cpu",
            ])
            argv = shelf_server.build_compute_argv(opts)
            self.assertEqual(argv[argv.index("--vision-device") + 1], "cpu")
            gpu_opts = shelf_server.parse_args([
                "--model-dir", model_dir, "--vision", "--vision-device", "gpu",
            ])
            with self.assertRaises(SystemExit):
                shelf_server.build_compute_argv(gpu_opts)


if __name__ == "__main__":
    unittest.main()
