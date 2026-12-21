"""CPU unit tests for MuseGlimmer 1.5 Vision frontend, CPU ViT parity, video rejection,
and ChatService streaming / non-streaming integration."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src" / "apps" / "server", ROOT / "src" / "apps" / "common"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from serverlib import muse_glimmer as muse_codec  # noqa: E402
from serverlib.chat_service import ChatService, ContentDelta, StreamDone  # noqa: E402
from serverlib.muse_glimmer_vision import (  # noqa: E402
    DEFAULT_IMAGE_END_TOKEN_ID,
    DEFAULT_IMAGE_START_TOKEN_ID,
    DEFAULT_IMAGE_TOKEN_ID,
    DEFAULT_VIDEO_TOKEN_ID,
    MuseGlimmerVisionEncoder,
    _MuseGlimmerVisionTower,
    detect_muse_glimmer_vision_config,
    muse_smart_resize,
    preprocess_muse_image_bytes_numpy,
)
from serverlib.openai_protocol import (  # noqa: E402
    OpenAIProtocolError,
    parse_chat_request,
    parse_user_content,
)
from serverlib.vision_encoder import (  # noqa: E402
    MM_HEADER_STRUCT,
    MM_HEADER_V2_STRUCT,
    MM_PAYLOAD_MAGIC,
    MM_PAYLOAD_V2_MAGIC,
    cleanup_mm_payload,
)


def _png_bytes(width: int, height: int, color=(120, 40, 200)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _write_mini_muse_dir(tmp_path: Path, *, use_ij: bool = True) -> tuple[Path, dict[str, torch.Tensor]]:
    torch.manual_seed(42)
    h = 32
    inter = 64
    heads = 4  # head_dim = 8
    ps = 4
    pt = 2
    merge = 2
    pos_h, pos_w = 4, 4
    out_h = h * merge * merge  # 128
    proj_h = 48
    text_h = 64
    layers = 2
    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "image_token_id": DEFAULT_IMAGE_TOKEN_ID,
        "video_token_id": DEFAULT_VIDEO_TOKEN_ID,
        "out_hidden_size": out_h,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": proj_h,
        "text_config": {"hidden_size": text_h, "rms_norm_eps": 1e-5},
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_act": "gelu",
            "hidden_size": h,
            "intermediate_size": inter,
            "layer_norm_eps": 1e-5,
            "layer_types": ["window_attention", "full_attention"],
            "max_position_embeddings": pos_h * pos_w,
            "merge_size": merge,
            "num_attention_heads": heads,
            "num_hidden_layers": layers,
            "patch_size": ps,
            "patch_temporal": pt,
            "pos_emb_height": pos_h,
            "pos_emb_width": pos_w,
            "rope_parameters": {"rope_theta": 10000.0},
            "use_ij_pos_encoding": use_ij,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "processor_config.json").write_text(
        json.dumps({
            "image_processor": {
                "patch_size": ps,
                "temporal_patch_size": pt,
                "merge_size": merge,
                "max_image_tokens": 64,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "resample": 1,
                "rescale_factor": 1.0 / 255.0,
            }
        }),
        encoding="utf-8",
    )

    patch_dim = 3 * pt * ps * ps
    tensors: dict[str, torch.Tensor] = {
        "model.vision_tower.patch_embedder.patch_embedding.weight": (torch.randn(h, patch_dim) * 0.1).to(torch.bfloat16),
        "model.vision_tower.patch_embedder.position_embedding_table.weight": (torch.randn(pos_h * pos_w, h) * 0.1).to(torch.bfloat16),
        "model.vision_tower.ln_pre.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.vision_tower.ln_pre.bias": torch.zeros(h, dtype=torch.bfloat16),
        "model.vision_tower.ln_post.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.vision_tower.ln_post.bias": torch.zeros(h, dtype=torch.bfloat16),
        "model.vision_adapter.fc1.weight": (torch.randn(proj_h, out_h) * 0.1).to(torch.bfloat16),
        "model.vision_adapter.fc2.weight": (torch.randn(proj_h, proj_h) * 0.1).to(torch.bfloat16),
        "model.vision_projection.weight": (torch.randn(text_h, proj_h) * 0.1).to(torch.bfloat16),
    }
    for i in range(layers):
        bp = f"model.vision_tower.layers.{i}"
        tensors[f"{bp}.norm1.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{bp}.norm1.bias"] = torch.zeros(h, dtype=torch.bfloat16)
        tensors[f"{bp}.norm2.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{bp}.norm2.bias"] = torch.zeros(h, dtype=torch.bfloat16)
        for sub in ("q_proj", "k_proj", "v_proj", "proj"):
            tensors[f"{bp}.attn.{sub}.weight"] = (torch.randn(h, h) * 0.1).to(torch.bfloat16)
            tensors[f"{bp}.attn.{sub}.bias"] = (torch.randn(h) * 0.02).to(torch.bfloat16)
        tensors[f"{bp}.mlp.fc1.weight"] = (torch.randn(inter, h) * 0.1).to(torch.bfloat16)
        tensors[f"{bp}.mlp.fc1.bias"] = (torch.randn(inter) * 0.02).to(torch.bfloat16)
        tensors[f"{bp}.mlp.fc2.weight"] = (torch.randn(h, inter) * 0.1).to(torch.bfloat16)
        tensors[f"{bp}.mlp.fc2.bias"] = (torch.randn(h) * 0.02).to(torch.bfloat16)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return tmp_path, tensors


def test_muse_smart_resize_boundaries():
    # Exact multiple of 28
    assert muse_smart_resize(280, 280) == (280, 280)
    # Non-square aspect ratio preserved
    rh, rw = muse_smart_resize(400, 800)
    assert rh % 28 == 0 and rw % 28 == 0
    assert abs((rh / rw) - 0.5) < 0.05
    # Very large image capped under max_tokens=4096
    rh, rw = muse_smart_resize(4000, 3000, max_tokens=4096)
    assert rh % 28 == 0 and rw % 28 == 0
    assert (rh // 28) * (rw // 28) <= 4096
    # Tiny image gets at least 1x1 merged token (28x28)
    assert muse_smart_resize(3, 5) == (28, 28)
    # Extreme aspect ratio rejected
    with pytest.raises(ValueError, match="aspect ratio"):
        muse_smart_resize(1, 500)


def test_video_parts_explicitly_rejected():
    for bad in (
        [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}],
        [{"type": "input_video", "video": "foo"}],
        [{"type": "video", "video": "foo"}],
    ):
        with pytest.raises(OpenAIProtocolError) as exc_info:
            parse_user_content(bad)
        assert exc_info.value.code == "unsupported_parameter"
        assert "video" in str(exc_info.value).lower()


def test_gpu_and_cpu_payload_expansion(tmp_path: Path):
    model_dir, _ = _write_mini_muse_dir(tmp_path, use_ij=True)
    vcfg = detect_muse_glimmer_vision_config(str(model_dir))
    assert vcfg is not None
    assert vcfg.use_ij_pos_encoding is True
    assert vcfg.text_hidden_size == 64

    img1 = _png_bytes(24, 16, (255, 0, 0))  # -> 16x24 => gh=4, gw=6 => 6 merged tokens
    img2 = _png_bytes(16, 16, (0, 255, 0))  # -> 16x16 => gh=4, gw=4 => 4 merged tokens

    # GPU mode (SHLFMM02)
    gpu_enc = MuseGlimmerVisionEncoder(str(model_dir), vcfg, gpu_mode=True)
    plan = gpu_enc.inspect_images([("image/png", img1), ("image/png", img2)])
    assert plan.grids == [(1, 4, 6), (1, 4, 4)]
    assert plan.tokens_per_image == [6 + 2, 4 + 2]  # includes <|image_start|> and <|image_end|>

    encoded = gpu_enc.encode_image_bytes([("image/png", img1), ("image/png", img2)])
    assert encoded.pixel_values_bf16_u16 is not None
    assert encoded.pixel_values_bf16_u16.shape == (40, vcfg.patch_dim)
    assert encoded.tokens_per_image == [6, 4]

    unexpanded = [10, DEFAULT_IMAGE_TOKEN_ID, 11, DEFAULT_IMAGE_TOKEN_ID, 12]
    expanded, path_v2, delta = gpu_enc.expand_prompt_and_write_payload(unexpanded, encoded)
    try:
        assert delta == 0
        expected = (
            [10, DEFAULT_IMAGE_START_TOKEN_ID] + [DEFAULT_IMAGE_TOKEN_ID] * 6 + [DEFAULT_IMAGE_END_TOKEN_ID, 11]
            + [DEFAULT_IMAGE_START_TOKEN_ID] + [DEFAULT_IMAGE_TOKEN_ID] * 4 + [DEFAULT_IMAGE_END_TOKEN_ID, 12]
        )
        assert expanded == expected
        raw = Path(path_v2).read_bytes()
        hdr = MM_HEADER_V2_STRUCT.unpack_from(raw, 0)
        assert hdr[0] == MM_PAYLOAD_V2_MAGIC
        assert hdr[2] == 10  # num_embeds
        assert hdr[3] == 64  # text_hidden_size
        assert hdr[4] == len(expanded)
        assert hdr[8] == 2  # num_images
        assert hdr[9] == 40  # num_patches
        assert hdr[10] == vcfg.patch_dim
    finally:
        cleanup_mm_payload(path_v2)
        assert not Path(path_v2).exists()

    # CPU mode (SHLFMM01)
    cpu_enc = MuseGlimmerVisionEncoder(str(model_dir), vcfg, gpu_mode=False, cpu_dtype="fp32")
    encoded_cpu = cpu_enc.encode_image_bytes([("image/png", img1), ("image/png", img2)])
    assert encoded_cpu.image_embeds is not None
    assert tuple(encoded_cpu.image_embeds.shape) == (10, 64)
    # Check perception_emb_norm unit RMS (~1.0)
    rms = encoded_cpu.image_embeds.float().pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2)

    expanded_cpu, path_v1, delta_cpu = cpu_enc.expand_prompt_and_write_payload(unexpanded, encoded_cpu)
    try:
        assert delta_cpu == 0
        assert expanded_cpu == expanded
        raw1 = Path(path_v1).read_bytes()
        hdr1 = MM_HEADER_STRUCT.unpack_from(raw1, 0)
        assert hdr1[0] == MM_PAYLOAD_MAGIC
        assert hdr1[2] == 10
        assert hdr1[3] == 64
    finally:
        cleanup_mm_payload(path_v1)


def test_chat_service_muse_glimmer_vision_stream_and_complete(tmp_path: Path):
    model_dir, _ = _write_mini_muse_dir(tmp_path, use_ij=True)
    vcfg = detect_muse_glimmer_vision_config(str(model_dir))
    assert vcfg is not None
    enc = MuseGlimmerVisionEncoder(str(model_dir), vcfg, gpu_mode=True)

    class _FakeTokenizer:
        _shelf_muse_glimmer = True
        vocab_size = 202048

        def apply_chat_template(self, messages, **_kwargs):
            ids = [200000]
            for msg in messages:
                content = msg.get("content")
                if isinstance(content, list):
                    for part in content:
                        if part.get("type") == "image":
                            ids.append(DEFAULT_IMAGE_TOKEN_ID)
                        elif part.get("type") == "video":
                            ids.append(DEFAULT_VIDEO_TOKEN_ID)
                        else:
                            ids.append(100)
                else:
                    ids.append(100)
            return ids

        def encode(self, text, add_special_tokens=False):
            return [200, 201]

        def decode(self, ids, skip_special_tokens=False):
            mapping = {
                300: "to=user<|message|>",
                301: "A red ",
                302: "square.",
                muse_codec.EOT_TOKEN_ID: "<|eot|>",
            }
            return "".join(mapping.get(int(i), "") for i in ids)

    seen_payloads: list[tuple[list[int], str | None, int]] = []

    class _FakeCompute:
        capabilities = SimpleNamespace(vision_supported=True, vision_gpu=True)

        async def generate(self, input_ids, max_new_tokens, *, mm_payload_path=None, mrope_delta=0, **_kwargs):
            seen_payloads.append((list(input_ids), mm_payload_path, mrope_delta))
            assert mm_payload_path is not None and Path(mm_payload_path).is_file()
            return {
                "generated_ids": [300, 301, 302, muse_codec.EOT_TOKEN_ID],
                "finish_reason": "stop",
                "completion_tokens": 4,
                "prompt_tokens": len(input_ids),
            }

        async def generate_stream(self, input_ids, max_new_tokens, *, mm_payload_path=None, mrope_delta=0, **_kwargs):
            seen_payloads.append((list(input_ids), mm_payload_path, mrope_delta))
            assert mm_payload_path is not None and Path(mm_payload_path).is_file()
            toks = [300, 301, 302, muse_codec.EOT_TOKEN_ID]
            for tok in toks:
                yield {"token_id": tok}
            yield {"done": {"generated_ids": toks, "finish_reason": "stop", "completion_tokens": 4, "prompt_tokens": len(input_ids)}}

    tok = _FakeTokenizer()
    compute = _FakeCompute()
    svc = ChatService(
        processor=tok,
        compute=compute,
        model_name="muse-glimmer",
        max_seq_len=4096,
        supports_reasoning=True,
        vocab_size=202048,
        vision_encoder=enc,
        muse_glimmer=True,
    )

    raw_img = _png_bytes(16, 16, (255, 0, 0))
    req = parse_chat_request({
        "model": "muse-glimmer",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _data_url(raw_img)}},
                    {"type": "text", "text": "What color is this?"},
                ],
            }
        ],
        "max_tokens": 32,
    })

    async def _run():
        res = await svc.complete(req)
        streamed = []
        done = None
        async for ev in svc.stream(req):
            if isinstance(ev, ContentDelta):
                streamed.append(ev.text)
            elif isinstance(ev, StreamDone):
                done = ev
        return res, "".join(streamed), done

    res, streamed_text, done = asyncio.run(_run())
    assert res.content == "A red square."
    assert streamed_text == res.content
    assert done is not None
    assert len(seen_payloads) == 2
    for ids, payload_path, delta in seen_payloads:
        assert delta == 0
        assert DEFAULT_IMAGE_START_TOKEN_ID in ids
        assert DEFAULT_IMAGE_END_TOKEN_ID in ids
        assert ids.count(DEFAULT_IMAGE_TOKEN_ID) == 4
        # Temporary payload file must be deterministically removed after completion
        assert payload_path is not None and not Path(payload_path).exists()


def test_muse_glimmer_config_and_grid_t_guards(tmp_path: Path):
    model_dir, _ = _write_mini_muse_dir(tmp_path, use_ij=True)
    cfg_path = model_dir / "config.json"
    orig_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    bad_eps = json.loads(json.dumps(orig_cfg))
    bad_eps["vision_config"]["layer_norm_eps"] = 0.0
    cfg_path.write_text(json.dumps(bad_eps), encoding="utf-8")
    assert detect_muse_glimmer_vision_config(str(model_dir)) is None

    bad_rope = json.loads(json.dumps(orig_cfg))
    bad_rope["vision_config"]["rope_parameters"] = "not-a-dict"
    cfg_path.write_text(json.dumps(bad_rope), encoding="utf-8")
    assert detect_muse_glimmer_vision_config(str(model_dir)) is None

    cfg_path.write_text(json.dumps(orig_cfg), encoding="utf-8")
    vcfg = detect_muse_glimmer_vision_config(str(model_dir))
    assert vcfg is not None
    enc = MuseGlimmerVisionEncoder(str(model_dir), vcfg, gpu_mode=True)
    fake_encoded = SimpleNamespace(
        pixel_values_bf16_u16=np.zeros((32, vcfg.patch_dim), dtype=np.uint16),
        image_embeds=None,
        grid_thw=[(2, 4, 4)],
        tokens_per_image=[8],
    )
    with pytest.raises(ValueError, match="grid_t > 1"):
        enc.expand_prompt_and_write_payload([10, DEFAULT_IMAGE_TOKEN_ID, 11], fake_encoded)
