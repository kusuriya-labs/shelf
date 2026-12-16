"""CPU-only Qwen4 Vision Encoder + 3D Interleaved M-RoPE + binary SHM payload writer.

Zero VRAM overhead on GPU:
- Dequantizes EXL3 6-bit ``model.visual.*`` weights once on CPU into a cached
  BF16 safetensors file under ``~/.cache/shelf/vision/`` (or
  ``SHELF_VISION_CACHE_DIR``), leaving the model checkpoint directory untouched.
- Runs the exact Qwen4 / Qwen3.5 ViT + PatchMerger forward pass on CPU.
- Accepts ONLY base64-encoded image payloads (``data:image/...;base64,...`` or
  Anthropic base64 image sources); never fetches remote URLs (no SSRF).
- Writes compact binary multimodal payloads under ``/dev/shm/`` for zero-copy
  ingestion by ``shelf-compute``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import math
import os
import re
import struct
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError


def _require_torch():
    import torch
    import torch.nn.functional as F
    return torch, F


def _require_safetensors():
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file as save_safetensors
        return safe_open, save_safetensors
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("safetensors package is required for CPU Qwen4 vision fallback") from exc


# Binary payload v1 header (40 bytes, precomputed BF16 embeddings):
#   magic[8]          = b"SHLFMM01"
#   version           = uint32 (1)
#   num_embeds        = uint32
#   hidden_size       = uint32
#   seq_len           = uint32
#   mrope_section[3]  = 3 * uint32 (e.g. 11, 11, 10)
#   reserved          = uint32 (0)
MM_PAYLOAD_MAGIC = b"SHLFMM01"
MM_PAYLOAD_VERSION = 1
MM_HEADER_STRUCT = struct.Struct("<8sIIIIIIII")

# Binary payload v2 header (48 bytes, raw BF16 patches for native GPU ViT):
#   magic[8]          = b"SHLFMM02"
#   version           = uint32 (2)
#   num_embeds        = uint32
#   hidden_size       = uint32
#   seq_len           = uint32
#   mrope_section[3]  = 3 * uint32 (e.g. 11, 11, 10)
#   num_images        = uint32
#   num_patches       = uint32
#   patch_dim         = uint32 (e.g. 1536)
MM_PAYLOAD_V2_MAGIC = b"SHLFMM02"
MM_PAYLOAD_V2_VERSION = 2
MM_HEADER_V2_STRUCT = struct.Struct("<8sIIIIIIIIII")

INT8_FIXED_S0 = 4.0 * 887.0 / 131072.0
EXL3_MUL24_MULT = 0xDCD12D
MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MiB decoded safety limit
DEFAULT_MAX_PIXELS = 1003520  # ~1000x1000 (~980 merged tokens; 512x512 = 256 tokens)
DEFAULT_MIN_PIXELS = 65536
ALLOWED_IMAGE_MEDIA_TYPES = frozenset({
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/gif",
    "image/bmp",
})

_DATA_URL_RE = re.compile(
    r"^data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)$",
    re.DOTALL,
)

_HADAMARD_128: Any = None
_HADAMARD_LOCK = threading.Lock()


def _get_hadamard_128():
    torch, _ = _require_torch()
    global _HADAMARD_128
    if _HADAMARD_128 is None:
        with _HADAMARD_LOCK:
            if _HADAMARD_128 is None:
                h = torch.tensor([[1.0]], dtype=torch.float32)
                while h.shape[0] < 128:
                    h = torch.cat(
                        [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
                        dim=0,
                    )
                _HADAMARD_128 = (h / math.sqrt(128.0)).contiguous()
    return _HADAMARD_128


def dequant_exl3_cpu(
    trellis,
    suh,
    svh,
    mul1: int = EXL3_MUL24_MULT,
):
    """Dequantize an EXL3-INT8 mul24 trellis weight on CPU -> [out_features, in_features] float32."""
    torch, _ = _require_torch()
    if (int(mul1) & 0xFFFFFFFF) != EXL3_MUL24_MULT:
        raise ValueError(
            f"Unsupported EXL3 mul1 multiplier {int(mul1) & 0xFFFFFFFF:#x}; "
            f"expected {EXL3_MUL24_MULT:#x}"
        )
    if trellis.ndim != 3:
        raise ValueError(f"Expected 3D trellis tensor, got shape {tuple(trellis.shape)}")
    k_tiles, n_tiles, stride16 = trellis.shape
    if stride16 % 16 != 0:
        raise ValueError(f"Unsupported half-bit trellis stride {stride16}")
    in_features = k_tiles * 16
    out_features = n_tiles * 16
    k_bits = stride16 // 16
    rate = 2 * k_bits

    w = torch.empty((in_features, out_features), dtype=torch.float32)
    t = torch.arange(256, dtype=torch.long)
    start = ((t + 1) * rate // 2 - 16) % (128 * rate)
    word_idx0 = start // 32
    word_idx1 = (word_idx0 + 1) % (4 * rate)
    shift_r = 48 - (start % 32)

    for kt in range(0, k_tiles, 8):
        tiles = trellis[kt : kt + 8].contiguous()
        words = tiles.view(torch.int32).long() & 0xFFFFFFFF
        pair = (words[..., word_idx0] << 32) | words[..., word_idx1]
        state = (pair >> shift_r) & 0xFFFF
        product = state * EXL3_MUL24_MULT
        total = (
            (product & 255)
            + ((product >> 8) & 255)
            + ((product >> 16) & 255)
            + ((product >> 24) & 255)
        )
        value = ((total - 509) >> 2).float() * INT8_FIXED_S0
        value = value.reshape(*tiles.shape[:2], 2, 16, 8).permute(0, 2, 4, 1, 3)
        w[16 * kt : 16 * (kt + tiles.shape[0])] = value.reshape(-1, out_features)

    h128 = _get_hadamard_128()
    w = (h128 @ w.view(-1, 128, out_features)).view(in_features, out_features)
    w *= suh.float().unsqueeze(1)
    w = (w.view(in_features, -1, 128) @ h128).view(in_features, out_features)
    w *= svh.float().unsqueeze(0)
    return w.T.contiguous()


def parse_data_url_image(url: str) -> tuple[str, bytes]:
    """Validate and decode a ``data:image/...;base64,...`` URL. Rejects remote URLs."""
    if not isinstance(url, str) or not url:
        raise ValueError("image_url.url must be a non-empty string")
    if not url.startswith("data:"):
        raise ValueError(
            "only base64 data URLs (data:image/...;base64,...) are supported; "
            "external HTTP/HTTPS/file URLs are not permitted"
        )
    match = _DATA_URL_RE.match(url)
    if not match:
        raise ValueError(
            "image_url.url must be a valid base64 data URL (data:image/<type>;base64,...)"
        )
    media_type = match.group(1).lower()
    if media_type not in ALLOWED_IMAGE_MEDIA_TYPES:
        raise ValueError(f"unsupported image media_type: {media_type!r}")
    return media_type, decode_base64_image_bytes(match.group(2))


def decode_base64_image_bytes(data_b64: str) -> bytes:
    """Decode base64 image bytes with strict size limit."""
    if not isinstance(data_b64, str) or not data_b64.strip():
        raise ValueError("base64 image data must be a non-empty string")
    compact = "".join(data_b64.split())
    if (len(compact) * 3) // 4 > MAX_IMAGE_BYTES + 4:
        raise ValueError(f"image exceeds maximum decoded size of {MAX_IMAGE_BYTES} bytes")
    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64 image data: {exc}") from exc
    if not raw:
        raise ValueError("decoded image payload is empty")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f"image exceeds maximum decoded size of {MAX_IMAGE_BYTES} bytes")
    return raw


def decode_pil_image(raw_bytes: bytes) -> Image.Image:
    """Decode image bytes to an RGB PIL Image."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"failed to decode image: {exc}") from exc


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    """Exact Qwen2-VL / Qwen4 smart_resize."""
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image dimensions: {width}x{height}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"image aspect ratio {max(height, width) / min(height, width):.1f} exceeds 200"
        )
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def float32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert finite float32 NumPy array to IEEE-754 BF16 uint16 (round-to-nearest-even)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + (np.uint32(0x7FFF) + lsb)
    return np.ascontiguousarray((rounded >> np.uint32(16)).astype("<u2"))


def preprocess_images_numpy(
    images: Sequence[Image.Image],
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    image_mean: Sequence[float] = (0.5, 0.5, 0.5),
    image_std: Sequence[float] = (0.5, 0.5, 0.5),
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Pure-NumPy Qwen4 image preprocessing (ZERO PyTorch import)."""
    factor = patch_size * merge_size
    mean = np.asarray(image_mean, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(image_std, dtype=np.float32).reshape(3, 1, 1)

    patch_chunks: list[np.ndarray] = []
    grids: list[tuple[int, int, int]] = []

    for img in images:
        rgb = img.convert("RGB") if img.mode != "RGB" else img
        w, h = rgb.size
        rh, rw = smart_resize(
            h, w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
        )
        if (rw, rh) != (w, h):
            rgb = rgb.resize((rw, rh), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / np.float32(255.0)
        arr = (arr - mean) / std

        grid_h = rh // patch_size
        grid_w = rw // patch_size
        patches = arr.reshape(
            3,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        # [grid_h//m, grid_w//m, m, m, C, patch, patch]
        patches = patches.transpose(1, 4, 2, 5, 0, 3, 6)
        # Expand temporal dimension (T=2 identical frames for still images)
        expanded = np.broadcast_to(
            patches[:, :, :, :, :, None, :, :],
            patches.shape[:5] + (temporal_patch_size,) + patches.shape[5:],
        )
        flatten_patches = np.ascontiguousarray(
            expanded.reshape(
                grid_h * grid_w,
                3 * temporal_patch_size * patch_size * patch_size,
            ),
            dtype=np.float32,
        )
        patch_chunks.append(flatten_patches)
        grids.append((1, grid_h, grid_w))

    pixel_values = np.concatenate(patch_chunks, axis=0) if len(patch_chunks) > 1 else patch_chunks[0]
    return np.ascontiguousarray(pixel_values, dtype=np.float32), grids


def preprocess_images(
    images: Sequence[Image.Image],
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    image_mean: Sequence[float] = (0.5, 0.5, 0.5),
    image_std: Sequence[float] = (0.5, 0.5, 0.5),
):
    """Preprocess RGB PIL images into Qwen4 ``pixel_values`` torch.Tensor and ``grid_thw``."""
    torch, _ = _require_torch()
    pv_np, grids = preprocess_images_numpy(
        images,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        image_mean=image_mean,
        image_std=image_std,
    )
    return torch.from_numpy(pv_np), grids


def compute_mrope_positions(
    input_ids: Sequence[int],
    image_grid_thw: Sequence[tuple[int, int, int]],
    *,
    image_token_id: int = 248056,
    spatial_merge_size: int = 2,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact Qwen4 3D M-RoPE positions matching HF ``get_rope_index``.

    Returns:
        pos_3d: ``np.ndarray`` of shape ``(3, seq_len)``, dtype ``uint32``
        embed_positions: ``np.ndarray`` of shape ``(num_image_tokens,)``, dtype ``uint32``
        mrope_delta: ``int`` scalar offset for subsequent decode tokens
    """
    seq_len = len(input_ids)
    pos_3d = np.zeros((3, seq_len), dtype=np.uint32)
    embed_positions: list[int] = []

    grid_idx = 0
    current_pos = 0
    i = 0
    while i < seq_len:
        if int(input_ids[i]) != image_token_id:
            start = i
            while i < seq_len and int(input_ids[i]) != image_token_id:
                i += 1
            text_len = i - start
            ar = np.arange(current_pos, current_pos + text_len, dtype=np.uint32)
            pos_3d[0, start:i] = ar
            pos_3d[1, start:i] = ar
            pos_3d[2, start:i] = ar
            current_pos += text_len
        else:
            start = i
            while i < seq_len and int(input_ids[i]) == image_token_id:
                i += 1
            run_len = i - start
            consumed = 0
            while consumed < run_len:
                if grid_idx >= len(image_grid_thw):
                    raise ValueError(
                        f"more image token runs than image_grid_thw entries ({len(image_grid_thw)})"
                    )
                t, h, w = image_grid_thw[grid_idx]
                grid_idx += 1
                llm_t = int(t)
                llm_h = int(h) // spatial_merge_size
                llm_w = int(w) // spatial_merge_size
                img_tokens = llm_t * llm_h * llm_w
                if consumed + img_tokens > run_len:
                    raise ValueError(
                        f"image token run length {run_len} does not match grid {(t, h, w)} "
                        f"(expected {img_tokens} tokens)"
                    )
                t_grid, h_grid, w_grid = np.meshgrid(
                    np.arange(llm_t, dtype=np.uint32),
                    np.arange(llm_h, dtype=np.uint32),
                    np.arange(llm_w, dtype=np.uint32),
                    indexing="ij",
                )
                seg_start = start + consumed
                seg_end = seg_start + img_tokens
                pos_3d[0, seg_start:seg_end] = t_grid.reshape(-1) + current_pos
                pos_3d[1, seg_start:seg_end] = h_grid.reshape(-1) + current_pos
                pos_3d[2, seg_start:seg_end] = w_grid.reshape(-1) + current_pos
                embed_positions.extend(range(seg_start, seg_end))
                current_pos += max(llm_h, llm_w)
                consumed += img_tokens

    if grid_idx != len(image_grid_thw):
        raise ValueError(
            f"unused image_grid_thw entries: consumed {grid_idx} of {len(image_grid_thw)}"
        )

    max_pos = int(pos_3d.max()) if seq_len > 0 else -1
    mrope_delta = (max_pos + 1) - seq_len
    return pos_3d, np.asarray(embed_positions, dtype=np.uint32), int(mrope_delta)


def write_mm_payload_v2(
    *,
    embed_positions: np.ndarray,
    pos_3d: np.ndarray,
    grid_thw: Sequence[tuple[int, int, int]],
    pixel_values_bf16_u16: np.ndarray,
    hidden_size: int = 2048,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    shm_dir: str = "/dev/shm",
) -> str:
    """Serialize raw BF16 patches + grid_thw + 3D M-RoPE positions (SHLFMM02) for native GPU ViT."""
    if pos_3d.ndim != 2 or pos_3d.shape[0] != 3:
        raise ValueError(f"pos_3d must have shape (3, seq_len), got {pos_3d.shape}")
    if pixel_values_bf16_u16.ndim != 2:
        raise ValueError(f"pixel_values_bf16_u16 must be 2D, got {pixel_values_bf16_u16.shape}")
    seq_len = int(pos_3d.shape[1])
    num_embeds = int(embed_positions.shape[0])
    num_images = len(grid_thw)
    num_patches = int(pixel_values_bf16_u16.shape[0])
    patch_dim = int(pixel_values_bf16_u16.shape[1])

    header = MM_HEADER_V2_STRUCT.pack(
        MM_PAYLOAD_V2_MAGIC,
        MM_PAYLOAD_V2_VERSION,
        num_embeds,
        int(hidden_size),
        seq_len,
        int(mrope_section[0]),
        int(mrope_section[1]),
        int(mrope_section[2]),
        num_images,
        num_patches,
        patch_dim,
    )
    pos_u32 = np.ascontiguousarray(embed_positions, dtype="<u4")
    mrope_u32 = np.ascontiguousarray(pos_3d, dtype="<u4")
    grid_u32 = np.ascontiguousarray(np.asarray(grid_thw, dtype="<u4").reshape(-1))
    pix_u16 = np.ascontiguousarray(pixel_values_bf16_u16, dtype="<u2")

    target_dir = shm_dir if os.path.isdir(shm_dir) and os.access(shm_dir, os.W_OK) else "/tmp"
    path = os.path.join(target_dir, f"shelf_mm_{uuid.uuid4().hex}.bin")
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "wb") as f:
            f.write(header)
            f.write(pos_u32.tobytes())
            f.write(mrope_u32.tobytes())
            f.write(grid_u32.tobytes())
            f.write(pix_u16.tobytes())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return path


def write_mm_payload(
    *,
    embed_positions: np.ndarray,
    pos_3d: np.ndarray,
    embeds_bf16,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    shm_dir: str = "/dev/shm",
) -> str:
    """Serialize multimodal embeddings + 3D M-RoPE positions (SHLFMM01) to a binary SHM file."""
    torch, _ = _require_torch()
    if pos_3d.ndim != 2 or pos_3d.shape[0] != 3:
        raise ValueError(f"pos_3d must have shape (3, seq_len), got {pos_3d.shape}")
    seq_len = int(pos_3d.shape[1])
    num_embeds = int(embed_positions.shape[0])
    if embeds_bf16.ndim != 2 or embeds_bf16.shape[0] != num_embeds:
        raise ValueError(
            f"embeds shape {tuple(embeds_bf16.shape)} does not match {num_embeds} embed positions"
        )
    hidden_size = int(embeds_bf16.shape[1])

    header = MM_HEADER_STRUCT.pack(
        MM_PAYLOAD_MAGIC,
        MM_PAYLOAD_VERSION,
        num_embeds,
        hidden_size,
        seq_len,
        int(mrope_section[0]),
        int(mrope_section[1]),
        int(mrope_section[2]),
        0,
    )
    pos_u32 = np.ascontiguousarray(embed_positions, dtype="<u4")
    mrope_u32 = np.ascontiguousarray(pos_3d, dtype="<u4")
    emb_u16 = (
        embeds_bf16.detach()
        .to(device="cpu", dtype=torch.bfloat16)
        .contiguous()
        .view(torch.uint16)
        .numpy()
    )
    emb_u16 = np.ascontiguousarray(emb_u16, dtype="<u2")

    target_dir = shm_dir if os.path.isdir(shm_dir) and os.access(shm_dir, os.W_OK) else "/tmp"
    path = os.path.join(target_dir, f"shelf_mm_{uuid.uuid4().hex}.bin")
    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(pos_u32.tobytes())
        f.write(mrope_u32.tobytes())
        f.write(emb_u16.tobytes())
    os.replace(tmp_path, path)
    return path


@dataclass(frozen=True)
class VisionConfig:
    depth: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_position_embeddings: int
    out_hidden_size: int
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int
    in_channels: int
    image_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    mrope_section: tuple[int, int, int]
    min_pixels: int
    max_pixels: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]


def detect_vision_config(model_dir: str) -> VisionConfig | None:
    """Return VisionConfig if ``model_dir`` contains a supported Qwen4 vision tower."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    vcfg = cfg.get("vision_config")
    if not isinstance(vcfg, dict) or cfg.get("language_model_only", False):
        return None
    vtype = str(vcfg.get("model_type") or "")
    if vtype not in ("qwen4_moe_vision", "qwen3_5_moe_vision", "qwen3_vl_vision"):
        return None

    if not _find_visual_shard_paths(model_dir):
        return None

    tcfg = cfg.get("text_config") or {}
    rparams = tcfg.get("rope_parameters") or {}
    raw_sec = rparams.get("mrope_section") or [11, 11, 10]
    mrope_section = (int(raw_sec[0]), int(raw_sec[1]), int(raw_sec[2]))

    min_pixels = DEFAULT_MIN_PIXELS
    max_pixels = DEFAULT_MAX_PIXELS
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)
    prep_path = Path(model_dir) / "preprocessor_config.json"
    if prep_path.is_file():
        try:
            prep = json.loads(prep_path.read_text(encoding="utf-8"))
            size = prep.get("size") or {}
            if isinstance(size.get("shortest_edge"), int):
                min_pixels = int(size["shortest_edge"])
            if isinstance(size.get("longest_edge"), int):
                max_pixels = min(int(size["longest_edge"]), DEFAULT_MAX_PIXELS)
            if isinstance(prep.get("image_mean"), list) and len(prep["image_mean"]) == 3:
                image_mean = tuple(float(x) for x in prep["image_mean"])  # type: ignore[assignment]
            if isinstance(prep.get("image_std"), list) and len(prep["image_std"]) == 3:
                image_std = tuple(float(x) for x in prep["image_std"])  # type: ignore[assignment]
        except Exception:
            pass

    env_max = os.environ.get("SHELF_VISION_MAX_PIXELS")
    if env_max:
        try:
            max_pixels = max(min_pixels, int(env_max))
        except ValueError:
            pass

    return VisionConfig(
        depth=int(vcfg.get("depth", 27)),
        hidden_size=int(vcfg.get("hidden_size", 1152)),
        intermediate_size=int(vcfg.get("intermediate_size", 4304)),
        num_heads=int(vcfg.get("num_heads", 16)),
        num_position_embeddings=int(vcfg.get("num_position_embeddings", 2304)),
        out_hidden_size=int(vcfg.get("out_hidden_size", 2048)),
        patch_size=int(vcfg.get("patch_size", 16)),
        spatial_merge_size=int(vcfg.get("spatial_merge_size", 2)),
        temporal_patch_size=int(vcfg.get("temporal_patch_size", 2)),
        in_channels=int(vcfg.get("in_channels", 3)),
        image_token_id=int(cfg.get("image_token_id", 248056)),
        vision_start_token_id=int(cfg.get("vision_start_token_id", 248053)),
        vision_end_token_id=int(cfg.get("vision_end_token_id", 248054)),
        mrope_section=mrope_section,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        image_mean=image_mean,
        image_std=image_std,
    )


def _find_visual_shard_paths(model_dir: str) -> dict[str, Path]:
    """Map ``model.visual.*`` tensor key -> safetensors file path."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            wmap = idx.get("weight_map") or {}
            found = {
                k: root / fname
                for k, fname in wmap.items()
                if k.startswith("model.visual.") and (root / fname).is_file()
            }
            if found:
                return found
        except Exception:
            pass
    found: dict[str, Path] = {}
    for shard in sorted(root.glob("model*.safetensors")):
        try:
            with open(shard, "rb") as f:
                raw_len = f.read(8)
                if len(raw_len) < 8:
                    continue
                hlen = struct.unpack("<Q", raw_len)[0]
                if hlen == 0 or hlen > 128 * 1024 * 1024:
                    continue
                hdr = json.loads(f.read(hlen))
                for k in hdr.keys():
                    if k.startswith("model.visual."):
                        found[k] = shard
        except Exception:
            continue
    return found


def _vision_cache_path(model_dir: str, shard_paths: Sequence[Path]) -> Path:
    cache_root = Path(
        os.environ.get("SHELF_VISION_CACHE_DIR")
        or (Path.home() / ".cache" / "shelf" / "vision")
    )
    h = hashlib.sha256()
    h.update(os.path.realpath(model_dir).encode("utf-8"))
    for p in sorted(set(shard_paths)):
        st = p.stat()
        h.update(f"|{p.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    return cache_root / f"qwen4_vision_bf16_{h.hexdigest()[:16]}.safetensors"


def extract_or_load_vision_weights(
    model_dir: str,
    vcfg: VisionConfig,
) -> dict[str, Any]:
    """Load cached BF16 vision weights on CPU, extracting from EXL3 shards once if needed."""
    torch, _ = _require_torch()
    safe_open, save_safetensors = _require_safetensors()
    key_to_shard = _find_visual_shard_paths(model_dir)
    if not key_to_shard:
        raise RuntimeError(f"No model.visual.* weights found in {model_dir}")

    cache_path = _vision_cache_path(model_dir, list(key_to_shard.values()))
    if cache_path.is_file():
        weights: dict[str, torch.Tensor] = {}
        with safe_open(str(cache_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                weights[k] = f.get_tensor(k)
        return weights

    unique_shards = sorted(set(key_to_shard.values()))
    handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in unique_shards}
    try:
        def has_key(k: str) -> bool:
            return k in key_to_shard

        def get_t(k: str) -> torch.Tensor:
            return handles[key_to_shard[k]].get_tensor(k)

        def load_linear(
            prefix: str,
            out_dim: int | None = None,
            in_dim: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if has_key(prefix + ".weight"):
                w = get_t(prefix + ".weight").to(torch.bfloat16)
            elif has_key(prefix + ".trellis"):
                mul1_val = (
                    int(get_t(prefix + ".mul1").item())
                    if has_key(prefix + ".mul1")
                    else EXL3_MUL24_MULT
                )
                w = dequant_exl3_cpu(
                    get_t(prefix + ".trellis"),
                    get_t(prefix + ".suh"),
                    get_t(prefix + ".svh"),
                    mul1=mul1_val,
                ).to(torch.bfloat16)
            else:
                raise KeyError(f"Missing weight or trellis for {prefix}")
            b = get_t(prefix + ".bias").to(torch.bfloat16)
            if out_dim is not None:
                w = w[:out_dim, :]
                b = b[:out_dim]
            if in_dim is not None:
                w = w[:, :in_dim]
            return w.contiguous(), b.contiguous()

        out: dict[str, torch.Tensor] = {}
        out["patch_embed.proj.weight"] = (
            get_t("model.visual.patch_embed.proj.weight").to(torch.bfloat16).contiguous()
        )
        out["patch_embed.proj.bias"] = (
            get_t("model.visual.patch_embed.proj.bias").to(torch.bfloat16).contiguous()
        )
        out["pos_embed.weight"] = (
            get_t("model.visual.pos_embed.weight").to(torch.bfloat16).contiguous()
        )

        for i in range(vcfg.depth):
            bp = f"model.visual.blocks.{i}"
            out[f"blocks.{i}.norm1.weight"] = get_t(f"{bp}.norm1.weight").to(torch.bfloat16).contiguous()
            out[f"blocks.{i}.norm1.bias"] = get_t(f"{bp}.norm1.bias").to(torch.bfloat16).contiguous()
            out[f"blocks.{i}.norm2.weight"] = get_t(f"{bp}.norm2.weight").to(torch.bfloat16).contiguous()
            out[f"blocks.{i}.norm2.bias"] = get_t(f"{bp}.norm2.bias").to(torch.bfloat16).contiguous()

            if has_key(f"{bp}.attn.qkv.weight") and has_key(f"{bp}.attn.qkv.bias"):
                out[f"blocks.{i}.attn.qkv.weight"] = (
                    get_t(f"{bp}.attn.qkv.weight").to(torch.bfloat16).contiguous()
                )
                out[f"blocks.{i}.attn.qkv.bias"] = (
                    get_t(f"{bp}.attn.qkv.bias").to(torch.bfloat16).contiguous()
                )
            else:
                qw, qb = load_linear(f"{bp}.attn.q_proj", out_dim=vcfg.hidden_size, in_dim=vcfg.hidden_size)
                kw, kb = load_linear(f"{bp}.attn.k_proj", out_dim=vcfg.hidden_size, in_dim=vcfg.hidden_size)
                vw, vb = load_linear(f"{bp}.attn.v_proj", out_dim=vcfg.hidden_size, in_dim=vcfg.hidden_size)
                out[f"blocks.{i}.attn.qkv.weight"] = torch.cat([qw, kw, vw], dim=0).contiguous()
                out[f"blocks.{i}.attn.qkv.bias"] = torch.cat([qb, kb, vb], dim=0).contiguous()

            pw, pb = load_linear(f"{bp}.attn.proj", out_dim=vcfg.hidden_size, in_dim=vcfg.hidden_size)
            out[f"blocks.{i}.attn.proj.weight"] = pw
            out[f"blocks.{i}.attn.proj.bias"] = pb

            fc1w, fc1b = load_linear(
                f"{bp}.mlp.linear_fc1", out_dim=vcfg.intermediate_size, in_dim=vcfg.hidden_size
            )
            out[f"blocks.{i}.mlp.linear_fc1.weight"] = fc1w
            out[f"blocks.{i}.mlp.linear_fc1.bias"] = fc1b

            fc2w, fc2b = load_linear(
                f"{bp}.mlp.linear_fc2", out_dim=vcfg.hidden_size, in_dim=vcfg.intermediate_size
            )
            out[f"blocks.{i}.mlp.linear_fc2.weight"] = fc2w
            out[f"blocks.{i}.mlp.linear_fc2.bias"] = fc2b

        out["merger.norm.weight"] = get_t("model.visual.merger.norm.weight").to(torch.bfloat16).contiguous()
        out["merger.norm.bias"] = get_t("model.visual.merger.norm.bias").to(torch.bfloat16).contiguous()
        merged_dim = vcfg.hidden_size * (vcfg.spatial_merge_size ** 2)
        m1w, m1b = load_linear("model.visual.merger.linear_fc1", out_dim=merged_dim, in_dim=merged_dim)
        out["merger.linear_fc1.weight"] = m1w
        out["merger.linear_fc1.bias"] = m1b
        m2w, m2b = load_linear("model.visual.merger.linear_fc2", out_dim=vcfg.out_hidden_size, in_dim=merged_dim)
        out["merger.linear_fc2.weight"] = m2w
        out["merger.linear_fc2.bias"] = m2b

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(f".{os.getpid()}.tmp")
        save_safetensors(out, str(tmp_path))
        os.replace(tmp_path, cache_path)
        return out
    finally:
        handles.clear()


def _rotate_half(x):
    torch, _ = _require_torch()
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb_vision(q, k, cos, sin):
    orig_dtype = q.dtype
    qf, kf = q.float(), k.float()
    cos_u = cos.unsqueeze(-2).float()
    sin_u = sin.unsqueeze(-2).float()
    q_embed = (qf * cos_u) + (_rotate_half(qf) * sin_u)
    k_embed = (kf * cos_u) + (_rotate_half(kf) * sin_u)
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


def _vision_bilinear_indices_and_weights(
    grid_thw: Sequence[tuple[int, int, int]],
    num_grid_per_side: int,
    merge_size: int,
):
    torch, _ = _require_torch()
    side = num_grid_per_side
    idx_parts: list[list[torch.Tensor]] = [[] for _ in range(4)]
    weight_parts: list[list[torch.Tensor]] = [[] for _ in range(4)]

    for t, h, w in grid_thw:
        t, h, w = int(t), int(h), int(w)
        h_grid = torch.linspace(0, side - 1, h)
        w_grid = torch.linspace(0, side - 1, w)
        h_floor = h_grid.int()
        w_floor = w_grid.int()
        h_ceil = (h_floor + 1).clamp(max=side - 1)
        w_ceil = (w_floor + 1).clamp(max=side - 1)
        h_frac = h_grid - h_floor
        w_frac = w_grid - w_floor

        h_floor_offset = h_floor * side
        h_ceil_offset = h_ceil * side

        corner_indices = [
            (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
            (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
        ]
        corner_weights = [
            ((1 - h_frac)[:, None] * (1 - w_frac)[None, :]).flatten(),
            ((1 - h_frac)[:, None] * w_frac[None, :]).flatten(),
            (h_frac[:, None] * (1 - w_frac)[None, :]).flatten(),
            (h_frac[:, None] * w_frac[None, :]).flatten(),
        ]
        h_idx = torch.arange(h).view(h // merge_size, merge_size)
        w_idx = torch.arange(w).view(w // merge_size, merge_size)
        reorder = (
            (h_idx[:, :, None, None] * w + w_idx[None, None, :, :])
            .transpose(1, 2)
            .flatten()
            .repeat(t)
        )

        for ci in range(4):
            idx_parts[ci].append(corner_indices[ci][reorder])
            weight_parts[ci].append(corner_weights[ci][reorder])

    return (
        torch.stack([torch.cat(p) for p in idx_parts]).long(),
        torch.stack([torch.cat(p) for p in weight_parts]),
    )


def _vision_position_ids(
    grid_thw: Sequence[tuple[int, int, int]],
    merge_size: int,
):
    torch, _ = _require_torch()
    parts = []
    for t, h, w in grid_thw:
        t, h, w = int(t), int(h), int(w)
        hpos, wpos = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        block_shape = (h // merge_size, merge_size, w // merge_size, merge_size)
        hpos = hpos.reshape(block_shape).transpose(1, 2).flatten()
        wpos = wpos.reshape(block_shape).transpose(1, 2).flatten()
        parts.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
    return torch.cat(parts, dim=0)


class _Qwen4VisionTower:
    """Exact CPU Qwen4 / Qwen3.5 ViT + PatchMerger (fallback when native GPU ViT is unavailable)."""

    def __init__(self, vcfg: VisionConfig, weights: dict[str, Any], dtype):
        torch, _ = _require_torch()
        self.vcfg = vcfg
        self.dtype = dtype
        self.num_heads = vcfg.num_heads
        self.head_dim = vcfg.hidden_size // vcfg.num_heads
        self.num_grid_per_side = int(round(vcfg.num_position_embeddings ** 0.5))
        self.merged_dim = vcfg.hidden_size * (vcfg.spatial_merge_size ** 2)

        rot_dim = self.head_dim // 2
        self.inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))

        self.patch_w = weights["patch_embed.proj.weight"].reshape(vcfg.hidden_size, -1).to(dtype).contiguous()
        self.patch_b = weights["patch_embed.proj.bias"].to(dtype).contiguous()
        self.pos_embed = weights["pos_embed.weight"].to(dtype).contiguous()

        self.blocks: list[dict[str, torch.Tensor]] = []
        for i in range(vcfg.depth):
            self.blocks.append({
                "norm1_w": weights[f"blocks.{i}.norm1.weight"].to(dtype).contiguous(),
                "norm1_b": weights[f"blocks.{i}.norm1.bias"].to(dtype).contiguous(),
                "norm2_w": weights[f"blocks.{i}.norm2.weight"].to(dtype).contiguous(),
                "norm2_b": weights[f"blocks.{i}.norm2.bias"].to(dtype).contiguous(),
                "qkv_w": weights[f"blocks.{i}.attn.qkv.weight"].to(dtype).contiguous(),
                "qkv_b": weights[f"blocks.{i}.attn.qkv.bias"].to(dtype).contiguous(),
                "proj_w": weights[f"blocks.{i}.attn.proj.weight"].to(dtype).contiguous(),
                "proj_b": weights[f"blocks.{i}.attn.proj.bias"].to(dtype).contiguous(),
                "fc1_w": weights[f"blocks.{i}.mlp.linear_fc1.weight"].to(dtype).contiguous(),
                "fc1_b": weights[f"blocks.{i}.mlp.linear_fc1.bias"].to(dtype).contiguous(),
                "fc2_w": weights[f"blocks.{i}.mlp.linear_fc2.weight"].to(dtype).contiguous(),
                "fc2_b": weights[f"blocks.{i}.mlp.linear_fc2.bias"].to(dtype).contiguous(),
            })

        self.merger_norm_w = weights["merger.norm.weight"].to(dtype).contiguous()
        self.merger_norm_b = weights["merger.norm.bias"].to(dtype).contiguous()
        self.merger_fc1_w = weights["merger.linear_fc1.weight"].to(dtype).contiguous()
        self.merger_fc1_b = weights["merger.linear_fc1.bias"].to(dtype).contiguous()
        self.merger_fc2_w = weights["merger.linear_fc2.weight"].to(dtype).contiguous()
        self.merger_fc2_b = weights["merger.linear_fc2.bias"].to(dtype).contiguous()

    def __call__(self, pixel_values, grid_thw: Sequence[tuple[int, int, int]]):
        return self.forward(pixel_values, grid_thw)

    def forward(
        self,
        pixel_values,
        grid_thw: Sequence[tuple[int, int, int]],
    ):
        torch, F = _require_torch()
        with torch.inference_mode():
            return self._forward_impl(pixel_values, grid_thw, torch, F)

    def _forward_impl(self, pixel_values, grid_thw, torch, F):
        hidden_states = F.linear(pixel_values.to(self.dtype), self.patch_w, self.patch_b)

        b_idx, b_w = _vision_bilinear_indices_and_weights(
            grid_thw, self.num_grid_per_side, self.vcfg.spatial_merge_size
        )
        pos_emb = (self.pos_embed[b_idx] * b_w[:, :, None].to(self.dtype)).sum(0)
        hidden_states = hidden_states + pos_emb

        pos_ids = _vision_position_ids(grid_thw, self.vcfg.spatial_merge_size)
        rotary = (pos_ids.unsqueeze(-1).float() * self.inv_freq).flatten(1)
        emb = torch.cat((rotary, rotary), dim=-1)
        cos = emb.cos()
        sin = emb.sin()

        lengths = [int(h) * int(w) for t, h, w in grid_thw for _ in range(int(t))]
        seq_len = hidden_states.shape[0]
        h_dim = self.vcfg.hidden_size

        for blk in self.blocks:
            normed = F.layer_norm(hidden_states, (h_dim,), blk["norm1_w"], blk["norm1_b"], eps=1e-6)
            qkv = F.linear(normed, blk["qkv_w"], blk["qkv_b"])
            q, k, v = (
                qkv.reshape(seq_len, 3, self.num_heads, self.head_dim)
                .permute(1, 0, 2, 3)
                .unbind(0)
            )
            q, k = _apply_rotary_pos_emb_vision(q, k, cos, sin)

            q = q.transpose(0, 1).unsqueeze(0)
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)

            if len(lengths) == 1:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            else:
                q_splits = torch.split(q, lengths, dim=2)
                k_splits = torch.split(k, lengths, dim=2)
                v_splits = torch.split(v, lengths, dim=2)
                attn_out = torch.cat(
                    [
                        F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)
                        for qs, ks, vs in zip(q_splits, k_splits, v_splits)
                    ],
                    dim=2,
                )
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(seq_len, h_dim)
            hidden_states = hidden_states + F.linear(attn_out, blk["proj_w"], blk["proj_b"])

            normed2 = F.layer_norm(hidden_states, (h_dim,), blk["norm2_w"], blk["norm2_b"], eps=1e-6)
            mlp_h = F.gelu(F.linear(normed2, blk["fc1_w"], blk["fc1_b"]), approximate="tanh")
            hidden_states = hidden_states + F.linear(mlp_h, blk["fc2_w"], blk["fc2_b"])

        merged = F.layer_norm(
            hidden_states, (h_dim,), self.merger_norm_w, self.merger_norm_b, eps=1e-6
        ).reshape(-1, self.merged_dim)
        merged = F.linear(merged, self.merger_fc1_w, self.merger_fc1_b)
        merged = F.gelu(merged, approximate="none")
        merged = F.linear(merged, self.merger_fc2_w, self.merger_fc2_b)
        return merged.to(torch.bfloat16).contiguous()


@dataclass
class EncodedVisionResult:
    image_embeds: Any
    grid_thw: list[tuple[int, int, int]]
    tokens_per_image: list[int]
    encode_ms: float
    pixel_values_bf16_u16: np.ndarray | None = None


class Qwen4VisionEncoder:
    """Qwen4 vision frontend: lightweight PIL+NumPy (gpu_mode=True) or lazy CPU ViT fallback."""

    def __init__(
        self,
        model_dir: str,
        config: VisionConfig,
        dtype=None,
        *,
        gpu_mode: bool = False,
    ):
        self.model_dir = model_dir
        self.config = config
        self.gpu_mode = bool(gpu_mode)
        self._explicit_dtype = dtype
        self._lock = threading.Lock()
        self._tower: _Qwen4VisionTower | None = None

    def ensure_loaded(self) -> _Qwen4VisionTower:
        if self._tower is not None:
            return self._tower
        with self._lock:
            if self._tower is None:
                torch, _ = _require_torch()
                dt = self._explicit_dtype
                if dt is None:
                    env_dt = (os.environ.get("SHELF_VISION_DTYPE") or "bf16").lower()
                    dt = torch.float32 if env_dt in ("fp32", "float32", "f32") else torch.bfloat16
                weights = extract_or_load_vision_weights(self.model_dir, self.config)
                self._tower = _Qwen4VisionTower(self.config, weights, dt)
        return self._tower

    def encode_pil_images(self, images: Sequence[Image.Image]) -> EncodedVisionResult:
        if not images:
            raise ValueError("images list must be non-empty")
        t0 = time.perf_counter()
        m2 = self.config.spatial_merge_size ** 2
        if self.gpu_mode:
            pv_f32, grids = preprocess_images_numpy(
                images,
                patch_size=self.config.patch_size,
                temporal_patch_size=self.config.temporal_patch_size,
                merge_size=self.config.spatial_merge_size,
                min_pixels=self.config.min_pixels,
                max_pixels=self.config.max_pixels,
                image_mean=self.config.image_mean,
                image_std=self.config.image_std,
            )
            pv_bf16_u16 = float32_to_bf16_u16(pv_f32)
            ms = (time.perf_counter() - t0) * 1000.0
            tokens_per_image = [(t * h * w) // m2 for t, h, w in grids]
            return EncodedVisionResult(
                image_embeds=None,
                grid_thw=grids,
                tokens_per_image=tokens_per_image,
                encode_ms=ms,
                pixel_values_bf16_u16=pv_bf16_u16,
            )

        tower = self.ensure_loaded()
        pixel_values, grids = preprocess_images(
            images,
            patch_size=self.config.patch_size,
            temporal_patch_size=self.config.temporal_patch_size,
            merge_size=self.config.spatial_merge_size,
            min_pixels=self.config.min_pixels,
            max_pixels=self.config.max_pixels,
            image_mean=self.config.image_mean,
            image_std=self.config.image_std,
        )
        embeds = tower(pixel_values, grids)
        ms = (time.perf_counter() - t0) * 1000.0
        tokens_per_image = [(t * h * w) // m2 for t, h, w in grids]
        return EncodedVisionResult(
            image_embeds=embeds,
            grid_thw=grids,
            tokens_per_image=tokens_per_image,
            encode_ms=ms,
        )

    def encode_image_bytes(self, raw_images: Sequence[bytes]) -> EncodedVisionResult:
        pil_images = [decode_pil_image(b) for b in raw_images]
        return self.encode_pil_images(pil_images)

    def expand_prompt_and_write_payload(
        self,
        unexpanded_input_ids: Sequence[int],
        encoded: EncodedVisionResult,
    ) -> tuple[list[int], str, int]:
        """Expand single <|image_pad|> placeholders to N_i pads, compute 3D M-RoPE, write SHM payload."""
        img_tok = self.config.image_token_id
        expanded: list[int] = []
        img_idx = 0
        for tid in unexpanded_input_ids:
            tid_i = int(tid)
            if tid_i == img_tok:
                if img_idx >= len(encoded.tokens_per_image):
                    raise ValueError(
                        "prompt has more <|image_pad|> placeholders than encoded images"
                    )
                expanded.extend([img_tok] * encoded.tokens_per_image[img_idx])
                img_idx += 1
            else:
                expanded.append(tid_i)
        if img_idx != len(encoded.tokens_per_image):
            raise ValueError(
                f"prompt had {img_idx} <|image_pad|> placeholders, expected {len(encoded.tokens_per_image)}"
            )
        pos_3d, embed_positions, mrope_delta = compute_mrope_positions(
            expanded,
            encoded.grid_thw,
            image_token_id=img_tok,
            spatial_merge_size=self.config.spatial_merge_size,
        )
        if encoded.pixel_values_bf16_u16 is not None:
            payload_path = write_mm_payload_v2(
                embed_positions=embed_positions,
                pos_3d=pos_3d,
                grid_thw=encoded.grid_thw,
                pixel_values_bf16_u16=encoded.pixel_values_bf16_u16,
                hidden_size=self.config.out_hidden_size,
                mrope_section=self.config.mrope_section,
            )
        else:
            payload_path = write_mm_payload(
                embed_positions=embed_positions,
                pos_3d=pos_3d,
                embeds_bf16=encoded.image_embeds,
                mrope_section=self.config.mrope_section,
            )
        return expanded, payload_path, mrope_delta
