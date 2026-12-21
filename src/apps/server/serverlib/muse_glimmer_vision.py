"""MuseGlimmer 1.5 Vision frontend: image preprocessing (smart_resize + patchify),
SHLFMM02 raw patch payload writer for native GPU HIP ViT, and optional CPU PyTorch ViT
fallback (SHLFMM01).

- Supports both BF16 and 6-bit EXL3-INT8 (`mul24`) vision checkpoints.
- Respects `use_ij_pos_encoding` (true on MuseGlimmer 1.5; false on 1.0),
  sparse 32x32 window attention + global full attention, 2D 1-indexed [w, h] RoPE,
  exact erf GELU, pixel-shuffle merge_size=2 (channel-outer), vision_adapter,
  vision_projection, and trailing scaleless perception_emb_norm.
- Video inputs (grid_t > 1 / video_token_id) are explicitly rejected rather than
  silently ignored, while keeping a clean extension point for temporal frame arrays.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import struct
import threading
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

from . import vision_encoder as vision

MUSE_GLIMMER_VISION_MODEL_TYPE = "muse_glimmer_vision"
MAX_MUSE_VISION_HEAD_DIM = 96
DEFAULT_MAX_IMAGE_TOKENS = 4096
DEFAULT_IMAGE_TOKEN_ID = 200092
DEFAULT_VIDEO_TOKEN_ID = 200091
DEFAULT_IMAGE_START_TOKEN_ID = 200080
DEFAULT_IMAGE_END_TOKEN_ID = 200081

_REQUIRED_MUSE_VISION_TENSORS = (
    "model.vision_tower.patch_embedder.patch_embedding.weight",
    "model.vision_tower.patch_embedder.position_embedding_table.weight",
    "model.vision_tower.ln_pre.weight",
    "model.vision_tower.ln_pre.bias",
    "model.vision_tower.ln_post.weight",
    "model.vision_tower.ln_post.bias",
    "model.vision_tower.layers.0.norm1.weight",
)


@dataclass(frozen=True)
class MuseGlimmerVisionConfig:
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    patch_size: int
    patch_temporal: int
    merge_size: int
    pos_emb_height: int
    pos_emb_width: int
    max_position_embeddings: int
    out_hidden_size: int
    projector_hidden_size: int
    text_hidden_size: int
    layer_norm_eps: float
    text_rms_norm_eps: float
    rope_theta: float
    use_ij_pos_encoding: bool
    layer_types: tuple[str, ...]
    image_token_id: int
    video_token_id: int
    image_start_token_id: int
    image_end_token_id: int
    max_image_tokens: int
    resample: int
    rescale_factor: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]

    @property
    def spatial_merge_size(self) -> int:
        return self.merge_size

    @property
    def patch_dim(self) -> int:
        return 3 * self.patch_temporal * self.patch_size * self.patch_size

    def resize(self, height: int, width: int) -> tuple[int, int]:
        return muse_smart_resize(
            height,
            width,
            patch_size=self.patch_size,
            merge_size=self.merge_size,
            max_tokens=self.max_image_tokens,
        )


def muse_smart_resize(
    height: int,
    width: int,
    *,
    patch_size: int = 14,
    merge_size: int = 2,
    max_tokens: int = DEFAULT_MAX_IMAGE_TOKENS,
) -> tuple[int, int]:
    """Aspect-ratio-preserving resize matching HF MuseGlimmerImageProcessor.

    Returns ``(target_height, target_width)`` in pixels, both multiples of
    ``patch_size * merge_size``.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image dimensions: {width}x{height}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"image aspect ratio {max(height, width) / min(height, width):.1f} exceeds 200"
        )
    patch_hw = patch_size * merge_size
    if patch_hw <= 0 or max_tokens <= 0:
        raise ValueError("invalid patch_size / merge_size / max_tokens")

    ideal_h = height / patch_hw
    ideal_w = width / patch_hw
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = math.sqrt(max_tokens / ratio)
        ideal_w = ideal_h * ratio

    raw_candidates = set(
        itertools.product(
            (math.floor(ideal_h), math.ceil(ideal_h)),
            (math.floor(ideal_w), math.ceil(ideal_w)),
        )
    )
    candidates = [
        (ph, pw)
        for ph, pw in raw_candidates
        if ph >= 1 and pw >= 1 and ph * pw <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]

    target_ar = height / width
    ph, pw = min(
        candidates,
        key=lambda grid: (abs(grid[0] / grid[1] - target_ar), -(grid[0] * grid[1])),
    )
    return int(ph * patch_hw), int(pw * patch_hw)


def _find_muse_vision_shard_paths(model_dir: str) -> dict[str, Path]:
    root = Path(model_dir)
    prefixes = (
        "model.vision_tower.",
        "model.vision_adapter.",
        "model.vision_projection.",
    )
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            wmap = idx.get("weight_map") or {}
            found: dict[str, Path] = {}
            for k, fname in wmap.items():
                if not k.startswith(prefixes):
                    continue
                path = Path(fname)
                if path.is_absolute() or ".." in path.parts:
                    return {}
                if (root / path).is_file():
                    found[k] = root / path
            if found:
                return found
        except Exception:
            pass
    found = {}
    for shard in sorted(root.glob("*.safetensors")):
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
                    if k.startswith(prefixes):
                        found[k] = shard
        except Exception:
            continue
    return found


def _read_special_image_token_ids(model_dir: str) -> tuple[int, int]:
    start_id = DEFAULT_IMAGE_START_TOKEN_ID
    end_id = DEFAULT_IMAGE_END_TOKEN_ID
    tok_path = Path(model_dir) / "tokenizer.json"
    if tok_path.is_file():
        try:
            tj = json.loads(tok_path.read_text(encoding="utf-8"))
            for item in tj.get("added_tokens") or ():
                content = item.get("content")
                if content == "<|image_start|>":
                    start_id = int(item["id"])
                elif content == "<|image_end|>":
                    end_id = int(item["id"])
        except Exception:
            pass
    return start_id, end_id


def detect_muse_glimmer_vision_config(model_dir: str) -> MuseGlimmerVisionConfig | None:
    """Return MuseGlimmerVisionConfig if ``model_dir`` contains MuseGlimmer vision weights."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(cfg, dict) or cfg.get("language_model_only", False):
        return None
    vcfg = cfg.get("vision_config")
    if not isinstance(vcfg, dict):
        return None
    if str(vcfg.get("model_type") or "") != MUSE_GLIMMER_VISION_MODEL_TYPE:
        return None
    if str(vcfg.get("hidden_act", "gelu")) != "gelu":
        return None
    if str(cfg.get("projector_hidden_act", "gelu")) != "gelu":
        return None

    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    num_layers = int(vcfg.get("num_hidden_layers", 50))
    hidden_size = int(vcfg.get("hidden_size", 1536))
    intermediate_size = int(vcfg.get("intermediate_size", 8960))
    num_heads = int(vcfg.get("num_attention_heads", 16))
    patch_size = int(vcfg.get("patch_size", 14))
    patch_temporal = int(vcfg.get("patch_temporal", 2))
    merge_size = int(vcfg.get("merge_size", 2))
    pos_h = int(vcfg.get("pos_emb_height", 32))
    pos_w = int(vcfg.get("pos_emb_width", 32))
    max_pos = int(vcfg.get("max_position_embeddings", pos_h * pos_w))
    out_hidden = int(cfg.get("out_hidden_size", hidden_size * merge_size * merge_size))
    proj_hidden = int(cfg.get("projector_hidden_size", 4096))
    text_hidden = int(tcfg.get("hidden_size", 6656))
    ln_eps = float(vcfg.get("layer_norm_eps", 1e-5))
    text_rms_eps = float(tcfg.get("rms_norm_eps", 1e-5))
    rparams = vcfg.get("rope_parameters")
    if rparams is not None and not isinstance(rparams, dict):
        return None
    rope_theta = float((rparams or {}).get("rope_theta", vcfg.get("rope_theta", 10000.0)))
    if (
        not math.isfinite(ln_eps)
        or ln_eps <= 0.0
        or not math.isfinite(text_rms_eps)
        or text_rms_eps <= 0.0
        or not math.isfinite(rope_theta)
        or rope_theta <= 0.0
    ):
        return None
    use_ij = bool(vcfg.get("use_ij_pos_encoding", False))
    raw_layer_types = vcfg.get("layer_types")
    if not isinstance(raw_layer_types, list) or len(raw_layer_types) != num_layers:
        return None
    layer_types = tuple(str(x) for x in raw_layer_types)
    if any(lt not in ("window_attention", "full_attention") for lt in layer_types):
        return None

    if (
        num_layers <= 0
        or hidden_size <= 0
        or intermediate_size <= 0
        or num_heads <= 0
        or patch_size <= 0
        or patch_temporal <= 0
        or merge_size <= 0
        or merge_size > 4
        or pos_h <= 0
        or pos_w <= 0
        or pos_h * pos_w != max_pos
        or hidden_size % num_heads != 0
        or out_hidden != hidden_size * merge_size * merge_size
        or proj_hidden <= 0
        or text_hidden <= 0
    ):
        return None
    head_dim = hidden_size // num_heads
    if head_dim <= 0 or head_dim > MAX_MUSE_VISION_HEAD_DIM or (head_dim % 4) != 0:
        return None

    shards = _find_muse_vision_shard_paths(model_dir)
    if not all(k in shards for k in _REQUIRED_MUSE_VISION_TENSORS):
        return None
    for prefix in ("model.vision_adapter.fc1", "model.vision_adapter.fc2", "model.vision_projection"):
        if not (f"{prefix}.weight" in shards or f"{prefix}.trellis" in shards):
            return None

    max_image_tokens = DEFAULT_MAX_IMAGE_TOKENS
    resample = 1
    rescale_factor = 1.0 / 255.0
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)
    proc_path = Path(model_dir) / "processor_config.json"
    if proc_path.is_file():
        try:
            proc = json.loads(proc_path.read_text(encoding="utf-8"))
            ip = proc.get("image_processor") or {}
            if isinstance(ip.get("max_image_tokens"), int) and ip["max_image_tokens"] > 0:
                max_image_tokens = int(ip["max_image_tokens"])
            if isinstance(ip.get("resample"), int):
                resample = int(ip["resample"])
            if isinstance(ip.get("rescale_factor"), (int, float)) and ip["rescale_factor"] > 0:
                rescale_factor = float(ip["rescale_factor"])
            if isinstance(ip.get("image_mean"), list) and len(ip["image_mean"]) == 3:
                image_mean = tuple(float(x) for x in ip["image_mean"])  # type: ignore[assignment]
            if isinstance(ip.get("image_std"), list) and len(ip["image_std"]) == 3:
                image_std = tuple(float(x) for x in ip["image_std"])  # type: ignore[assignment]
        except Exception:
            pass

    image_start_id, image_end_id = _read_special_image_token_ids(model_dir)
    return MuseGlimmerVisionConfig(
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        patch_size=patch_size,
        patch_temporal=patch_temporal,
        merge_size=merge_size,
        pos_emb_height=pos_h,
        pos_emb_width=pos_w,
        max_position_embeddings=max_pos,
        out_hidden_size=out_hidden,
        projector_hidden_size=proj_hidden,
        text_hidden_size=text_hidden,
        layer_norm_eps=ln_eps,
        text_rms_norm_eps=text_rms_eps,
        rope_theta=rope_theta,
        use_ij_pos_encoding=use_ij,
        layer_types=layer_types,
        image_token_id=int(cfg.get("image_token_id", DEFAULT_IMAGE_TOKEN_ID)),
        video_token_id=int(cfg.get("video_token_id", DEFAULT_VIDEO_TOKEN_ID)),
        image_start_token_id=image_start_id,
        image_end_token_id=image_end_id,
        max_image_tokens=max_image_tokens,
        resample=resample,
        rescale_factor=rescale_factor,
        image_mean=image_mean,
        image_std=image_std,
    )


def _pil_to_muse_patches_numpy(img: Any, cfg: MuseGlimmerVisionConfig, mean, std):
    np = vision._require_numpy()
    Image, _ = vision.require_pil()
    if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
        img.seek(0)
    rgb = img.convert("RGB") if img.mode != "RGB" else img
    w, h = rgb.size
    rh, rw = cfg.resize(h, w)
    if (rw, rh) != (w, h):
        rgb = rgb.resize((rw, rh), resample=Image.Resampling(cfg.resample))
    arr = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) * np.float32(cfg.rescale_factor)
    arr = (arr - mean) / std

    ps = cfg.patch_size
    grid_h = rh // ps
    grid_w = rw // ps
    # Raster patch order, flattened as (temporal, channel, py, px)
    patches = arr.reshape(3, grid_h, ps, grid_w, ps).transpose(1, 3, 0, 2, 4)
    flat = patches.reshape(grid_h * grid_w, 3 * ps * ps)
    flat = np.tile(flat, (1, cfg.patch_temporal))
    return np.ascontiguousarray(flat, dtype=np.float32), (1, grid_h, grid_w)


def preprocess_muse_images_numpy(
    images: Sequence[Any],
    cfg: MuseGlimmerVisionConfig,
):
    np = vision._require_numpy()
    if not images:
        raise ValueError("images list must be non-empty")
    img_limit = vision.max_images_per_request()
    if len(images) > img_limit:
        raise ValueError(f"too many images: {len(images)} exceeds limit of {img_limit}")
    per_img_pix_limit = vision.max_source_pixels_per_image()
    total_pix_limit = vision.max_total_source_pixels()
    total_patch_limit = vision.max_total_patches()
    total_src_pix = 0
    total_patches = 0
    for img in images:
        w, h = img.size
        if w <= 0 or h <= 0:
            raise ValueError(f"invalid image dimensions: {w}x{h}")
        if w * h > per_img_pix_limit:
            raise ValueError(f"image dimensions {w}x{h} exceed per-image limit {per_img_pix_limit}")
        total_src_pix += w * h
        if total_src_pix > total_pix_limit:
            raise ValueError(
                f"total source image pixels ({total_src_pix}) exceed limit {total_pix_limit}"
            )
        rh, rw = cfg.resize(h, w)
        total_patches += (rh // cfg.patch_size) * (rw // cfg.patch_size)
        if total_patches > total_patch_limit:
            raise ValueError(
                f"total vision patches ({total_patches}) exceed limit {total_patch_limit}"
            )

    mean = np.asarray(cfg.image_mean, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(cfg.image_std, dtype=np.float32).reshape(3, 1, 1)

    chunks = []
    grids: list[tuple[int, int, int]] = []
    for img in images:
        flat, grid = _pil_to_muse_patches_numpy(img, cfg, mean, std)
        chunks.append(flat)
        grids.append(grid)
    pv = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
    return np.ascontiguousarray(pv, dtype=np.float32), grids


def preprocess_muse_image_bytes_numpy(
    raw_images: Sequence[bytes | tuple[str | None, bytes]],
    cfg: MuseGlimmerVisionConfig,
):
    np = vision._require_numpy()
    vision.inspect_image_bytes(
        raw_images,
        patch_size=cfg.patch_size,
        merge_size=cfg.merge_size,
        resize=cfg.resize,
    )
    mean = np.asarray(cfg.image_mean, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(cfg.image_std, dtype=np.float32).reshape(3, 1, 1)

    chunks = []
    grids: list[tuple[int, int, int]] = []
    for item in raw_images:
        declared_mime, raw = vision._normalize_image_item(item)
        img = vision.decode_pil_image(raw, declared_media_type=declared_mime)
        try:
            flat, grid = _pil_to_muse_patches_numpy(img, cfg, mean, std)
        finally:
            img.close()
        chunks.append(flat)
        grids.append(grid)
    pv = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
    return np.ascontiguousarray(pv, dtype=np.float32), grids


def _muse_vision_cache_path(model_dir: str, shard_paths: Sequence[Path]) -> Path:
    cache_root = Path.home() / ".cache" / "shelf" / "vision"
    h = hashlib.sha256()
    h.update(os.path.realpath(model_dir).encode("utf-8"))
    for p in sorted(set(shard_paths)):
        st = p.stat()
        h.update(f"|{p.name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return cache_root / f"muse_glimmer_vision_bf16_{h.hexdigest()[:16]}.safetensors"


def extract_or_load_muse_vision_weights(
    model_dir: str,
    vcfg: MuseGlimmerVisionConfig,
) -> dict[str, Any]:
    """Load cached BF16 MuseGlimmer vision weights on CPU (dequantizing EXL3 once if needed)."""
    torch, _ = vision._require_torch()
    safe_open, save_safetensors = vision._require_safetensors()
    key_to_shard = _find_muse_vision_shard_paths(model_dir)
    if not key_to_shard:
        raise RuntimeError(f"No MuseGlimmer vision weights found in {model_dir}")

    cache_path = _muse_vision_cache_path(model_dir, list(key_to_shard.values()))
    if cache_path.is_file():
        weights: dict[str, Any] = {}
        with safe_open(str(cache_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                weights[k] = f.get_tensor(k)
        return weights

    unique_shards = sorted(set(key_to_shard.values()))
    handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in unique_shards}
    try:
        def has_key(k: str) -> bool:
            return k in key_to_shard

        def get_t(k: str):
            return handles[key_to_shard[k]].get_tensor(k)

        def load_linear(
            prefix: str,
            out_dim: int,
            in_dim: int,
            *,
            has_bias: bool,
        ):
            if has_key(prefix + ".weight"):
                w = get_t(prefix + ".weight").to(torch.bfloat16)
            elif has_key(prefix + ".trellis"):
                mul1_val = (
                    int(get_t(prefix + ".mul1").item())
                    if has_key(prefix + ".mul1")
                    else vision.EXL3_MUL24_MULT
                )
                w = vision.dequant_exl3_cpu(
                    get_t(prefix + ".trellis"),
                    get_t(prefix + ".suh"),
                    get_t(prefix + ".svh"),
                    mul1=mul1_val,
                ).to(torch.bfloat16)
            else:
                raise KeyError(f"Missing weight or trellis for {prefix}")
            w = w[:out_dim, :in_dim].contiguous()
            b = None
            if has_bias:
                b = get_t(prefix + ".bias").to(torch.bfloat16)[:out_dim].contiguous()
            return w, b

        out: dict[str, Any] = {}
        out["patch_embedding.weight"] = (
            get_t("model.vision_tower.patch_embedder.patch_embedding.weight")
            .to(torch.bfloat16)
            .contiguous()
        )
        out["position_embedding_table.weight"] = (
            get_t("model.vision_tower.patch_embedder.position_embedding_table.weight")
            .to(torch.bfloat16)
            .contiguous()
        )
        for name in ("ln_pre", "ln_post"):
            out[f"{name}.weight"] = get_t(f"model.vision_tower.{name}.weight").to(torch.bfloat16).contiguous()
            out[f"{name}.bias"] = get_t(f"model.vision_tower.{name}.bias").to(torch.bfloat16).contiguous()

        h = vcfg.hidden_size
        inter = vcfg.intermediate_size
        for i in range(vcfg.num_hidden_layers):
            bp = f"model.vision_tower.layers.{i}"
            for norm in ("norm1", "norm2"):
                out[f"layers.{i}.{norm}.weight"] = get_t(f"{bp}.{norm}.weight").to(torch.bfloat16).contiguous()
                out[f"layers.{i}.{norm}.bias"] = get_t(f"{bp}.{norm}.bias").to(torch.bfloat16).contiguous()
            for proj in ("q_proj", "k_proj", "v_proj", "proj"):
                w, b = load_linear(f"{bp}.attn.{proj}", h, h, has_bias=True)
                out[f"layers.{i}.attn.{proj}.weight"] = w
                out[f"layers.{i}.attn.{proj}.bias"] = b
            fc1w, fc1b = load_linear(f"{bp}.mlp.fc1", inter, h, has_bias=True)
            out[f"layers.{i}.mlp.fc1.weight"] = fc1w
            out[f"layers.{i}.mlp.fc1.bias"] = fc1b
            fc2w, fc2b = load_linear(f"{bp}.mlp.fc2", h, inter, has_bias=True)
            out[f"layers.{i}.mlp.fc2.weight"] = fc2w
            out[f"layers.{i}.mlp.fc2.bias"] = fc2b

        a1w, _ = load_linear("model.vision_adapter.fc1", vcfg.projector_hidden_size, vcfg.out_hidden_size, has_bias=False)
        a2w, _ = load_linear("model.vision_adapter.fc2", vcfg.projector_hidden_size, vcfg.projector_hidden_size, has_bias=False)
        vpw, _ = load_linear("model.vision_projection", vcfg.text_hidden_size, vcfg.projector_hidden_size, has_bias=False)
        out["vision_adapter.fc1.weight"] = a1w
        out["vision_adapter.fc2.weight"] = a2w
        out["vision_projection.weight"] = vpw

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            save_safetensors(out, str(tmp_path))
            os.replace(tmp_path, cache_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return out
    finally:
        handles.clear()


def _muse_bilinear_pos_emb(
    grid_h: int,
    grid_w: int,
    pos_h: int,
    pos_w: int,
    use_ij: bool,
):
    torch, _ = vision._require_torch()
    eff_h, eff_w = (grid_h, grid_w) if use_ij else (grid_w, grid_h)
    h_grid = (torch.arange(eff_h, dtype=torch.float32) + 0.5) * (pos_h / eff_h) - 0.5
    w_grid = (torch.arange(eff_w, dtype=torch.float32) + 0.5) * (pos_w / eff_w) - 0.5

    h_floor = torch.floor(h_grid).long()
    w_floor = torch.floor(w_grid).long()
    h_ceil = h_floor + 1
    w_ceil = w_floor + 1
    h_frac = h_grid - h_floor.float()
    w_frac = w_grid - w_floor.float()

    h_floor_valid = (h_floor >= 0) & (h_floor < pos_h)
    h_ceil_valid = (h_ceil >= 0) & (h_ceil < pos_h)
    w_floor_valid = (w_floor >= 0) & (w_floor < pos_w)
    w_ceil_valid = (w_ceil >= 0) & (w_ceil < pos_w)

    h_floor = h_floor.clamp(0, pos_h - 1)
    h_ceil = h_ceil.clamp(0, pos_h - 1)
    w_floor = w_floor.clamp(0, pos_w - 1)
    w_ceil = w_ceil.clamp(0, pos_w - 1)

    h_floor_off = h_floor * pos_w
    h_ceil_off = h_ceil * pos_w
    indices = torch.stack([
        (h_floor_off[:, None] + w_floor[None, :]).reshape(-1),
        (h_floor_off[:, None] + w_ceil[None, :]).reshape(-1),
        (h_ceil_off[:, None] + w_floor[None, :]).reshape(-1),
        (h_ceil_off[:, None] + w_ceil[None, :]).reshape(-1),
    ])
    weights = torch.stack([
        ((1.0 - h_frac)[:, None] * (1.0 - w_frac)[None, :] * (h_floor_valid[:, None] & w_floor_valid[None, :])).reshape(-1),
        ((1.0 - h_frac)[:, None] * w_frac[None, :] * (h_floor_valid[:, None] & w_ceil_valid[None, :])).reshape(-1),
        (h_frac[:, None] * (1.0 - w_frac)[None, :] * (h_ceil_valid[:, None] & w_floor_valid[None, :])).reshape(-1),
        (h_frac[:, None] * w_frac[None, :] * (h_ceil_valid[:, None] & w_ceil_valid[None, :])).reshape(-1),
    ])
    return indices, weights


def _muse_sparse_window_perm(grid_h: int, grid_w: int, win_h: int, win_w: int):
    perm: list[int] = []
    seg_lens: list[int] = []
    nwin_h = (grid_h + win_h - 1) // win_h
    nwin_w = (grid_w + win_w - 1) // win_w
    for wy in range(nwin_h):
        for wx in range(nwin_w):
            cnt = 0
            for hh in range(win_h):
                gy = wy * win_h + hh
                if gy >= grid_h:
                    break
                for ww in range(win_w):
                    gx = wx * win_w + ww
                    if gx >= grid_w:
                        break
                    perm.append(gy * grid_w + gx)
                    cnt += 1
            if cnt > 0:
                seg_lens.append(cnt)
    return perm, seg_lens


class _MuseGlimmerVisionTower:
    """CPU MuseGlimmer 1.5 ViT + PixelShuffle + Adapter + Projection + RMSNorm."""

    def __init__(self, vcfg: MuseGlimmerVisionConfig, weights: dict[str, Any], dtype):
        torch, _ = vision._require_torch()
        quantized = isinstance(dtype, str) and dtype.lower() == "int8"
        self.vcfg = vcfg
        self.dtype = torch.float32 if quantized else dtype
        self.int8_linears: dict[str, vision.PerChannelInt8Linear] | None = {} if quantized else None
        self.num_heads = vcfg.num_attention_heads
        self.head_dim = vcfg.hidden_size // vcfg.num_attention_heads

        spatial_dim = self.head_dim // 2
        self.inv_freq = 1.0 / (
            vcfg.rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
        )

        self.patch_w = weights["patch_embedding.weight"].to(self.dtype).contiguous()
        self.pos_embed = weights["position_embedding_table.weight"].to(torch.float32).contiguous()
        self.ln_pre_w = weights["ln_pre.weight"].to(self.dtype).contiguous()
        self.ln_pre_b = weights["ln_pre.bias"].to(self.dtype).contiguous()
        self.ln_post_w = weights["ln_post.weight"].to(self.dtype).contiguous()
        self.ln_post_b = weights["ln_post.bias"].to(self.dtype).contiguous()

        def prep_lin(key: str, w, b=None):
            if quantized:
                assert self.int8_linears is not None
                self.int8_linears[key] = vision.PerChannelInt8Linear(w, b)
                return None, None
            return w.to(self.dtype).contiguous(), (None if b is None else b.to(self.dtype).contiguous())

        self.blocks: list[dict[str, Any]] = []
        for i in range(vcfg.num_hidden_layers):
            blk: dict[str, Any] = {
                "norm1_w": weights[f"layers.{i}.norm1.weight"].to(self.dtype).contiguous(),
                "norm1_b": weights[f"layers.{i}.norm1.bias"].to(self.dtype).contiguous(),
                "norm2_w": weights[f"layers.{i}.norm2.weight"].to(self.dtype).contiguous(),
                "norm2_b": weights[f"layers.{i}.norm2.bias"].to(self.dtype).contiguous(),
            }
            for sub in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1", "mlp.fc2"):
                w, b = prep_lin(
                    f"layer_{i}_{sub}",
                    weights[f"layers.{i}.{sub}.weight"],
                    weights[f"layers.{i}.{sub}.bias"],
                )
                blk[f"{sub}.w"] = w
                blk[f"{sub}.b"] = b
            self.blocks.append(blk)

        self.a1_w, _ = prep_lin("adapter_fc1", weights["vision_adapter.fc1.weight"])
        self.a2_w, _ = prep_lin("adapter_fc2", weights["vision_adapter.fc2.weight"])
        self.vp_w, _ = prep_lin("vision_projection", weights["vision_projection.weight"])

    def __call__(self, pixel_values, grid_thw: Sequence[tuple[int, int, int]]):
        torch, F = vision._require_torch()
        with torch.inference_mode():
            return self._forward_impl(pixel_values, grid_thw, torch, F)

    def _linear(self, key: str, x, weight, bias=None):
        _, F = vision._require_torch()
        if self.int8_linears is not None and key in self.int8_linears:
            return self.int8_linears[key](x)
        return F.linear(x, weight, bias)

    def _forward_impl(self, pixel_values, grid_thw, torch, F):
        vcfg = self.vcfg
        h_dim = vcfg.hidden_size
        merge = vcfg.merge_size
        m2 = merge * merge

        for gt, gh, gw in grid_thw:
            if int(gt) != 1:
                raise ValueError("MuseGlimmer vision video frames (grid_t > 1) are not supported")
            if int(gh) <= 0 or int(gw) <= 0 or int(gh) % merge != 0 or int(gw) % merge != 0:
                raise ValueError(f"invalid MuseGlimmer grid_thw {(gt, gh, gw)}")

        hidden = F.linear(pixel_values.to(self.dtype), self.patch_w)

        pos_parts = []
        sp_perm_all: list[int] = []
        win_lens: list[int] = []
        full_lens: list[int] = []
        w_coords_all = []
        h_coords_all = []
        offset = 0
        for _, gh, gw in grid_thw:
            gh, gw = int(gh), int(gw)
            b_idx, b_w = _muse_bilinear_pos_emb(
                gh, gw, vcfg.pos_emb_height, vcfg.pos_emb_width, vcfg.use_ij_pos_encoding
            )
            pos_emb = (self.pos_embed[b_idx] * b_w[:, :, None]).sum(0).to(self.dtype)
            pos_parts.append(pos_emb)

            local_perm, local_wlens = _muse_sparse_window_perm(
                gh, gw, vcfg.pos_emb_height, vcfg.pos_emb_width
            )
            sp_perm_all.extend(offset + idx for idx in local_perm)
            win_lens.extend(local_wlens)
            full_lens.append(gh * gw)

            rows = torch.arange(gh, dtype=torch.float32).unsqueeze(1).expand(gh, gw).reshape(-1) + 1.0
            cols = torch.arange(gw, dtype=torch.float32).unsqueeze(0).expand(gh, gw).reshape(-1) + 1.0
            w_coords_all.append(cols)
            h_coords_all.append(rows)
            offset += gh * gw

        hidden = hidden + torch.cat(pos_parts, dim=0)
        hidden = F.layer_norm(hidden, (h_dim,), self.ln_pre_w, self.ln_pre_b, eps=vcfg.layer_norm_eps)

        perm_t = torch.tensor(sp_perm_all, dtype=torch.long)
        inv_perm = torch.argsort(perm_t)
        hidden = hidden[perm_t]

        w_coords = torch.cat(w_coords_all, dim=0)[perm_t]
        h_coords = torch.cat(h_coords_all, dim=0)[perm_t]
        freqs = torch.cat([torch.outer(w_coords, self.inv_freq), torch.outer(h_coords, self.inv_freq)], dim=-1)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos()
        sin = emb.sin()

        seq_len = hidden.shape[0]
        for i, blk in enumerate(self.blocks):
            normed = F.layer_norm(hidden, (h_dim,), blk["norm1_w"], blk["norm1_b"], eps=vcfg.layer_norm_eps)
            q = self._linear(f"layer_{i}_attn.q_proj", normed, blk["attn.q_proj.w"], blk["attn.q_proj.b"])
            k = self._linear(f"layer_{i}_attn.k_proj", normed, blk["attn.k_proj.w"], blk["attn.k_proj.b"])
            v = self._linear(f"layer_{i}_attn.v_proj", normed, blk["attn.v_proj.w"], blk["attn.v_proj.b"])

            q = q.reshape(seq_len, self.num_heads, self.head_dim)
            k = k.reshape(seq_len, self.num_heads, self.head_dim)
            v = v.reshape(seq_len, self.num_heads, self.head_dim)
            q, k = vision._apply_rotary_pos_emb_vision(q, k, cos, sin)

            q = q.transpose(0, 1).unsqueeze(0)
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)

            seg_lens = full_lens if vcfg.layer_types[i] == "full_attention" else win_lens
            if len(seg_lens) == 1:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            else:
                attn_out = torch.cat(
                    [
                        F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)
                        for qs, ks, vs in zip(
                            torch.split(q, seg_lens, dim=2),
                            torch.split(k, seg_lens, dim=2),
                            torch.split(v, seg_lens, dim=2),
                        )
                    ],
                    dim=2,
                )
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(seq_len, h_dim)
            hidden = hidden + self._linear(
                f"layer_{i}_attn.proj", attn_out, blk["attn.proj.w"], blk["attn.proj.b"]
            )

            normed2 = F.layer_norm(hidden, (h_dim,), blk["norm2_w"], blk["norm2_b"], eps=vcfg.layer_norm_eps)
            mlp_h = F.gelu(
                self._linear(f"layer_{i}_mlp.fc1", normed2, blk["mlp.fc1.w"], blk["mlp.fc1.b"]),
                approximate="none",
            )
            hidden = hidden + self._linear(
                f"layer_{i}_mlp.fc2", mlp_h, blk["mlp.fc2.w"], blk["mlp.fc2.b"]
            )

        hidden = hidden[inv_perm]
        hidden = F.layer_norm(hidden, (h_dim,), self.ln_post_w, self.ln_post_b, eps=vcfg.layer_norm_eps)

        # Pixel-shuffle downsample (channel-outer, spatial-inner)
        merged_chunks = []
        offset = 0
        for _, gh, gw in grid_thw:
            gh, gw = int(gh), int(gw)
            n_tok = gh * gw
            chunk = hidden[offset : offset + n_tok]
            ds_perm = (
                torch.arange(n_tok, dtype=torch.long)
                .view(gh // merge, merge, gw // merge, merge)
                .permute(0, 2, 1, 3)
                .reshape(-1)
            )
            chunk = chunk[ds_perm].view(n_tok // m2, m2, h_dim).permute(0, 2, 1).contiguous()
            merged_chunks.append(chunk.view(n_tok // m2, h_dim * m2))
            offset += n_tok
        merged = torch.cat(merged_chunks, dim=0)

        y = F.gelu(self._linear("adapter_fc1", merged, self.a1_w), approximate="none")
        y = F.gelu(self._linear("adapter_fc2", y, self.a2_w), approximate="none")
        y = self._linear("vision_projection", y, self.vp_w)
        # perception_emb_norm: scaleless RMSNorm in FP32
        yf = y.float()
        y = (yf * torch.rsqrt(yf.pow(2).mean(dim=-1, keepdim=True) + vcfg.text_rms_norm_eps)).to(
            torch.bfloat16
        )
        return y.contiguous()


class MuseGlimmerVisionEncoder:
    """MuseGlimmer 1.5 vision frontend: native GPU (SHLFMM02) or CPU fallback (SHLFMM01)."""

    def __init__(
        self,
        model_dir: str,
        config: MuseGlimmerVisionConfig,
        dtype=None,
        *,
        gpu_mode: bool = False,
        cpu_dtype: str = "auto",
    ):
        self.model_dir = model_dir
        self.config = config
        self.gpu_mode = bool(gpu_mode)
        self._explicit_dtype = dtype
        self.cpu_dtype = cpu_dtype
        self._lock = threading.Lock()
        self._tower: _MuseGlimmerVisionTower | None = None

    def ensure_loaded(self) -> _MuseGlimmerVisionTower:
        if self._tower is not None:
            return self._tower
        with self._lock:
            if self._tower is None:
                torch, _ = vision._require_torch()
                dt = self._explicit_dtype
                if isinstance(dt, str):
                    mode = dt
                elif dt is None:
                    mode = self.cpu_dtype
                else:
                    mode = None
                if mode is not None:
                    resolved = vision.resolve_vision_cpu_dtype(mode)
                    if resolved == "int8":
                        dt = "int8"
                    else:
                        dt = torch.bfloat16 if resolved == "bf16" else torch.float32
                weights = extract_or_load_muse_vision_weights(self.model_dir, self.config)
                self._tower = _MuseGlimmerVisionTower(self.config, weights, dt)
        return self._tower

    def inspect_images(
        self,
        raw_images: Sequence[bytes | tuple[str | None, bytes]],
    ) -> vision.VisionImagePlan:
        plan = vision.inspect_image_bytes(
            raw_images,
            patch_size=self.config.patch_size,
            merge_size=self.config.merge_size,
            resize=self.config.resize,
        )
        # Each image expands <|patch|> -> <|image_start|> + N_i * <|patch|> + <|image_end|>
        return replace(plan, tokens_per_image=[t + 2 for t in plan.tokens_per_image])

    def encode_pil_images(self, images: Sequence[Any]) -> vision.EncodedVisionResult:
        if not images:
            raise ValueError("images list must be non-empty")
        t0 = time.perf_counter()
        m2 = self.config.merge_size ** 2
        pv_f32, grids = preprocess_muse_images_numpy(images, self.config)
        embed_counts = [(t * h * w) // m2 for t, h, w in grids]
        if self.gpu_mode:
            pv_bf16_u16 = vision.float32_to_bf16_u16(pv_f32)
            ms = (time.perf_counter() - t0) * 1000.0
            return vision.EncodedVisionResult(
                image_embeds=None,
                grid_thw=grids,
                tokens_per_image=embed_counts,
                encode_ms=ms,
                pixel_values_bf16_u16=pv_bf16_u16,
            )
        torch, _ = vision._require_torch()
        tower = self.ensure_loaded()
        embeds = tower(torch.from_numpy(pv_f32), grids)
        ms = (time.perf_counter() - t0) * 1000.0
        return vision.EncodedVisionResult(
            image_embeds=embeds,
            grid_thw=grids,
            tokens_per_image=embed_counts,
            encode_ms=ms,
        )

    def encode_image_bytes(
        self,
        raw_images: Sequence[bytes | tuple[str | None, bytes]],
    ) -> vision.EncodedVisionResult:
        if not raw_images:
            raise ValueError("images list must be non-empty")
        t0 = time.perf_counter()
        m2 = self.config.merge_size ** 2
        pv_f32, grids = preprocess_muse_image_bytes_numpy(raw_images, self.config)
        embed_counts = [(t * h * w) // m2 for t, h, w in grids]
        if self.gpu_mode:
            pv_bf16_u16 = vision.float32_to_bf16_u16(pv_f32)
            ms = (time.perf_counter() - t0) * 1000.0
            return vision.EncodedVisionResult(
                image_embeds=None,
                grid_thw=grids,
                tokens_per_image=embed_counts,
                encode_ms=ms,
                pixel_values_bf16_u16=pv_bf16_u16,
            )
        torch, _ = vision._require_torch()
        tower = self.ensure_loaded()
        embeds = tower(torch.from_numpy(pv_f32), grids)
        ms = (time.perf_counter() - t0) * 1000.0
        return vision.EncodedVisionResult(
            image_embeds=embeds,
            grid_thw=grids,
            tokens_per_image=embed_counts,
            encode_ms=ms,
        )

    def expand_prompt_and_write_payload(
        self,
        unexpanded_input_ids: Sequence[int],
        encoded: vision.EncodedVisionResult,
        *,
        shm_dir: str | None = None,
    ) -> tuple[list[int], str, int]:
        """Expand each <|patch|> -> <|image_start|> + N_i*<|patch|> + <|image_end|> and write payload."""
        np = vision._require_numpy()
        img_tok = self.config.image_token_id
        vid_tok = self.config.video_token_id
        start_tok = self.config.image_start_token_id
        end_tok = self.config.image_end_token_id

        expanded: list[int] = []
        embed_positions: list[int] = []
        img_idx = 0
        for tid in unexpanded_input_ids:
            tid_i = int(tid)
            if tid_i == vid_tok:
                raise ValueError("MuseGlimmer video input is not supported")
            if tid_i == img_tok:
                if img_idx >= len(encoded.tokens_per_image):
                    raise ValueError(
                        "prompt has more <|patch|> placeholders than encoded images"
                    )
                n_emb = int(encoded.tokens_per_image[img_idx])
                expanded.append(start_tok)
                pos0 = len(expanded)
                expanded.extend([img_tok] * n_emb)
                embed_positions.extend(range(pos0, pos0 + n_emb))
                expanded.append(end_tok)
                img_idx += 1
            else:
                expanded.append(tid_i)
        if img_idx != len(encoded.tokens_per_image):
            raise ValueError(
                f"prompt had {img_idx} <|patch|> placeholders, expected {len(encoded.tokens_per_image)}"
            )

        seq_len = len(expanded)
        pos_u32 = np.asarray(embed_positions, dtype=np.uint32)
        pos_3d = np.broadcast_to(np.arange(seq_len, dtype=np.uint32), (3, seq_len))

        if encoded.pixel_values_bf16_u16 is not None:
            if any(int(gt) != 1 for gt, _, _ in encoded.grid_thw):
                raise ValueError("MuseGlimmer vision video frames (grid_t > 1) are not supported")
            payload_path = vision.write_mm_payload_v2(
                embed_positions=pos_u32,
                pos_3d=pos_3d,
                grid_thw=encoded.grid_thw,
                pixel_values_bf16_u16=encoded.pixel_values_bf16_u16,
                hidden_size=self.config.text_hidden_size,
                mrope_section=(1, 0, 0),
                shm_dir=shm_dir,
            )
        else:
            payload_path = vision.write_mm_payload(
                embed_positions=pos_u32,
                pos_3d=pos_3d,
                embeds_bf16=encoded.image_embeds,
                mrope_section=(1, 0, 0),
                shm_dir=shm_dir,
            )
        return expanded, payload_path, 0
