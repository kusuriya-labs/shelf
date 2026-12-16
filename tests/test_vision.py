#!/usr/bin/env python3
"""Unit tests for Qwen4 Vision sidecar, 3D M-RoPE math, SHM payload, and OpenAI image protocol."""

from __future__ import annotations

import base64
import io
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "src/apps/server"),
    str(ROOT / "src/apps/common"),
]

from serverlib.openai_protocol import (  # noqa: E402
    OpenAIProtocolError,
    openai_messages_to_hf_multimodal,
    parse_chat_request,
    parse_user_content,
)
from serverlib.vision_encoder import (  # noqa: E402
    MM_HEADER_STRUCT,
    MM_HEADER_V2_STRUCT,
    MM_PAYLOAD_MAGIC,
    MM_PAYLOAD_V2_MAGIC,
    MM_PAYLOAD_V2_VERSION,
    MM_PAYLOAD_VERSION,
    Qwen4VisionEncoder,
    VisionConfig,
    compute_mrope_positions,
    float32_to_bf16_u16,
    parse_data_url_image,
    preprocess_images,
    preprocess_images_numpy,
    smart_resize,
    write_mm_payload,
    write_mm_payload_v2,
)


def _make_png_b64(size=(64, 64), color=(255, 0, 0)) -> tuple[bytes, str]:
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    draw.rectangle((8, 8, size[0] - 8, size[1] - 8), fill=(0, 0, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    return raw, base64.b64encode(raw).decode("ascii")


class VisionProtocolAndMathTests(unittest.TestCase):
    def test_openai_image_url_base64_and_ssrf_rejection(self):
        raw, b64 = _make_png_b64()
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

        # Reject remote HTTP/HTTPS/file URLs (no SSRF)
        for bad_url in (
            "https://example.com/a.png",
            "http://127.0.0.1:8082/secret",
            "file:///etc/passwd",
            "data:text/plain;base64,AAAA",
            "data:image/png;base64,NOT_VALID_BASE64!!!",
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

    def test_text_only_user_content_remains_plain_string(self):
        content, imgs = parse_user_content([
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world"},
        ])
        self.assertEqual(content, "Hello world")
        self.assertEqual(imgs, [])

    def test_mrope_positions_match_hf_reference(self):
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeModel

        class _Ref:
            def __init__(self):
                self.config = type(
                    "C",
                    (),
                    {"vision_config": type("V", (), {"spatial_merge_size": 2})()},
                )()

            get_vision_position_ids = Qwen3_5MoeModel.get_vision_position_ids
            get_rope_index = Qwen3_5MoeModel.get_rope_index

        ref = _Ref()
        # 2 images of different non-square shapes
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
        self.assertEqual(int(embed_positions[0]), 3)
        self.assertEqual(int(embed_positions[255]), 258)

    def test_preprocess_and_binary_shm_payload_format(self):
        img = Image.new("RGB", (512, 512), (200, 10, 10))
        pv, grids = preprocess_images([img])
        self.assertEqual(grids, [(1, 32, 32)])
        self.assertEqual(tuple(pv.shape), (32 * 32, 3 * 2 * 16 * 16))
        self.assertEqual(smart_resize(512, 512), (512, 512))

        seq_len = 266
        embed_positions = np.arange(5, 261, dtype=np.uint32)
        pos_3d = np.zeros((3, seq_len), dtype=np.uint32)
        pos_3d[0] = np.arange(seq_len, dtype=np.uint32)
        pos_3d[1] = np.arange(seq_len, dtype=np.uint32) + 1
        pos_3d[2] = np.arange(seq_len, dtype=np.uint32) + 2
        embeds = torch.randn((256, 2048), dtype=torch.bfloat16)

        with tempfile.TemporaryDirectory() as tmp:
            path = write_mm_payload(
                embed_positions=embed_positions,
                pos_3d=pos_3d,
                embeds_bf16=embeds,
                mrope_section=(11, 11, 10),
                shm_dir=tmp,
            )
            try:
                raw = Path(path).read_bytes()
                hdr = MM_HEADER_STRUCT.unpack_from(raw, 0)
                self.assertEqual(hdr[0], MM_PAYLOAD_MAGIC)
                self.assertEqual(hdr[1], MM_PAYLOAD_VERSION)
                self.assertEqual(hdr[2], 256)
                self.assertEqual(hdr[3], 2048)
                self.assertEqual(hdr[4], seq_len)
                self.assertEqual(hdr[5:8], (11, 11, 10))
                expected_len = (
                    MM_HEADER_STRUCT.size
                    + 256 * 4
                    + 3 * seq_len * 4
                    + 256 * 2048 * 2
                )
                self.assertEqual(len(raw), expected_len)
            finally:
                if os.path.exists(path):
                    os.unlink(path)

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

        # Verify SHLFMM02 binary payload header & exact byte length
        vcfg = VisionConfig(
            depth=27, hidden_size=1152, intermediate_size=4304, num_heads=16,
            num_position_embeddings=2304, out_hidden_size=2048, patch_size=16,
            spatial_merge_size=2, temporal_patch_size=2, in_channels=3,
            image_token_id=248056, vision_start_token_id=248053,
            vision_end_token_id=248054, mrope_section=(11, 11, 10),
            min_pixels=65536, max_pixels=1003520,
            image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5),
        )
        enc = Qwen4VisionEncoder("/nonexistent", vcfg, gpu_mode=True)
        res = enc.encode_pil_images([img1, img2])
        self.assertIsNone(res.image_embeds)
        self.assertIsNotNone(res.pixel_values_bf16_u16)
        self.assertEqual(res.tokens_per_image, [256, 80])

        prompt_ids = [1, 248053, 248056, 248054, 10, 248053, 248056, 248054, 20]
        expanded, path, delta = enc.expand_prompt_and_write_payload(prompt_ids, res)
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


if __name__ == "__main__":
    unittest.main()
