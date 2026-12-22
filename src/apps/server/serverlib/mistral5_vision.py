"""Mistral 5 の Pixtral エンコーダーと SHLFMM01 への変換。"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from shelf_chat.tekken import expand_image_tokens, pixtral_size
from . import vision_encoder as vision


@dataclass(frozen=True)
class PixtralConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    patch_size: int
    spatial_merge_size: int
    max_image_size: int
    rope_theta: float
    out_hidden_size: int
    image_token_id: int = 10

    @classmethod
    def read(cls, root, tokenizer):
        path = root / "params.json"
        data = json.loads((path if path.exists() else root / "config.json").read_text())
        params = data.get("mistral5_params", data)
        v = params["vision_encoder"]
        expected = dict(image_token_id=10, image_break_token_id=12, image_end_token_id=13,
                        num_channels=3, mm_projector_id="patch_merge", adapter_bias=False,
                        add_pre_mm_projector_layer_norm=True, projector_gelu_tanh_approximate=True)
        if any(v.get(k) != value for k, value in expected.items()):
            raise ValueError("unsupported Mistral 5 vision projector")
        cfg = cls(**{k: v[k] for k in cls.__annotations__ if k != "out_hidden_size"},
                  out_hidden_size=params["dim"])
        if (any(type(x) is not int or x <= 0 for x in (
                cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_hidden_layers,
                cfg.patch_size, cfg.spatial_merge_size, cfg.max_image_size, cfg.out_hidden_size))
                or cfg.hidden_size % (4 * cfg.num_attention_heads)
                or not math.isfinite(cfg.rope_theta) or cfg.rope_theta <= 0
                or cfg.max_image_size % (cfg.patch_size * cfg.spatial_merge_size)):
            raise ValueError("invalid Pixtral dimensions")
        for key, value in (("image_patch_size", cfg.patch_size), ("spatial_merge_size", cfg.spatial_merge_size),
                           ("max_image_size", cfg.max_image_size)):
            if (tokenizer.image_config or {}).get(key) != value:
                raise ValueError(f"Tekken and Pixtral disagree on {key}")
        return cfg

    def shapes(self):
        h, f, d = self.hidden_size, self.intermediate_size, self.out_hidden_size
        yield "vision_encoder.patch_conv.weight", (h, 3, self.patch_size, self.patch_size)
        yield "vision_encoder.ln_pre.weight", (h,)
        for i in range(self.num_hidden_layers):
            prefix = f"vision_encoder.transformer.layers.{i}."
            for name in ("attention_norm", "ffn_norm"):
                yield prefix + name + ".weight", (h,)
            for name in ("wq", "wk", "wv", "wo"):
                yield prefix + "attention." + name + ".weight", (h, h)
            for name in ("w1", "w2", "w3"):
                yield prefix + "feed_forward." + name + ".weight", (h, f) if name == "w2" else (f, h)
        yield "pre_mm_projector_norm.weight", (h,)
        yield "patch_merger.merging_layer.weight", (h, h * self.spatial_merge_size ** 2)
        yield "vision_language_adapter.w_in.weight", (d, h)
        yield "vision_language_adapter.w_out.weight", (d, d)

    def resize(self, h, w):
        return pixtral_size(h, w, self.max_image_size, self.patch_size * self.spatial_merge_size)


def _weight_paths(root, config):
    from safetensors import safe_open

    shapes = dict(config.shapes())
    files = {}
    for name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        if (root / name).is_file():
            index = json.loads((root / name).read_text())["weight_map"]
            for key in shapes:
                path = Path(index[key])
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("invalid vision shard path")
                files.setdefault(root / path, []).append(key)
            break
    else:
        for name in ("model.safetensors", "consolidated.safetensors"):
            if (root / name).is_file():
                files[root / name] = list(shapes)
                break
    if not files:
        raise ValueError("missing vision weights")
    for path, keys in files.items():
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key in keys:
                tensor = shard.get_slice(key)
                if tuple(tensor.get_shape()) != shapes[key] or tensor.get_dtype() not in ("BF16", "F16", "F32"):
                    raise ValueError(f"invalid Pixtral tensor {key}")
    return files


def _pixels(image, size):
    import cv2
    import numpy as np
    import torch

    rgb = cv2.resize(np.asarray(image, dtype=np.float32), size[::-1], interpolation=cv2.INTER_AREA)
    rgb /= 255.0
    rgb -= np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    rgb /= np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()


def encode_pixels(pixels, c, weights, linears=None):
    import torch
    import torch.nn.functional as F

    def norm(x, key):
        return F.rms_norm(x, (c.hidden_size,), weights[key + ".weight"], eps=1e-5)

    def linear(key, x):
        if linears is not None:
            module = linears.get(key.replace(".", "_"))
            if module is not None:
                return module(x)
        return F.linear(x, weights[key])

    patches = F.conv2d(pixels.unsqueeze(0), weights["vision_encoder.patch_conv.weight"], stride=c.patch_size)
    height, width = patches.shape[-2:]
    x = norm(patches.flatten(2)[0].T.contiguous(), "vision_encoder.ln_pre")
    heads = c.num_attention_heads
    dim = c.hidden_size // heads
    freq = c.rope_theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    y = torch.arange(height).repeat_interleave(width)
    z = torch.arange(width).repeat(height)
    angles = torch.cat((torch.outer(y, freq[::2]), torch.outer(z, freq[1::2])), dim=1)
    phase = torch.polar(torch.ones_like(angles), angles)

    def rotate(t):
        pairs = torch.view_as_complex(t.to(torch.float32).reshape(-1, heads, dim // 2, 2))
        return torch.view_as_real(pairs * phase[:, None]).flatten(2).transpose(0, 1).to(t.dtype)

    for i in range(c.num_hidden_layers):
        prefix = f"vision_encoder.transformer.layers.{i}."
        h = norm(x, prefix + "attention_norm")
        att = prefix + "attention."
        q, k, v = (linear(att + key + ".weight", h) for key in ("wq", "wk", "wv"))
        v = v.view(-1, heads, dim).transpose(0, 1)
        a = F.scaled_dot_product_attention(rotate(q)[None], rotate(k)[None], v[None])
        x = x + linear(att + "wo.weight", a[0].transpose(0, 1).flatten(1))
        h = norm(x, prefix + "ffn_norm")
        ff = prefix + "feed_forward."
        gated = F.silu(linear(ff + "w1.weight", h)) * linear(ff + "w3.weight", h)
        x = x + linear(ff + "w2.weight", gated)

    m = c.spatial_merge_size
    x = norm(x, "pre_mm_projector_norm").T.reshape(1, c.hidden_size, height, width)
    x = F.unfold(x, kernel_size=m, stride=m)[0].T
    x = linear("patch_merger.merging_layer.weight", x)
    x = F.gelu(linear("vision_language_adapter.w_in.weight", x), approximate="tanh")
    return linear("vision_language_adapter.w_out.weight", x)


_LAYER_SUBKEYS = (
    "attention_norm.weight",
    "attention.wq.weight",
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.wo.weight",
    "ffn_norm.weight",
    "feed_forward.w1.weight",
    "feed_forward.w2.weight",
    "feed_forward.w3.weight",
)


def _rotate_2d_fp32(t, cos, sin, heads, dim, chunk_size=1024):
    import torch

    chunks = []
    for start in range(0, t.shape[0], chunk_size):
        chunk = t[start:start + chunk_size].to(torch.float32).reshape(-1, heads, dim // 2, 2)
        t0 = chunk[..., 0]
        t1 = chunk[..., 1]
        c = cos[start:start + chunk_size]
        s = sin[start:start + chunk_size]
        real = t0 * c - t1 * s
        imag = t0 * s + t1 * c
        chunks.append(torch.stack((real, imag), dim=-1).flatten(2).transpose(0, 1).to(t.dtype))
    return torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]


class Mistral5VisionEncoder:
    def __init__(self, model_dir, tokenizer, cpu_dtype="auto", *, device="cpu", gpu_device_index=0):
        import torch

        if not isinstance(device, str) or device.lower() not in ("auto", "gpu", "cpu"):
            raise ValueError(f"unsupported vision device: {device}")
        device = device.lower()
        self._gpu_index = int(gpu_device_index)
        gpu_ok = False
        if device in ("auto", "gpu"):
            gpu_ok = bool(torch.cuda.is_available()
                          and 0 <= self._gpu_index < torch.cuda.device_count())
        if device == "gpu" and not gpu_ok:
            raise RuntimeError("CUDA is not available for Mistral 5 GPU vision")
        root = Path(model_dir)
        self.config = PixtralConfig.read(root, tokenizer)
        self._files = _weight_paths(root, self.config)
        self.cpu_dtype = vision.resolve_vision_cpu_dtype(cpu_dtype, mistral5=True)
        self._int8_fp32_layers = (
            1 if self.cpu_dtype == "int8" and self.config.num_hidden_layers >= 8 else 0)
        self._weights = None
        self._linears = None
        self.device = f"cuda:{self._gpu_index}" if gpu_ok else "cpu"
        self.backend = "gpu" if gpu_ok else "cpu"
        self._gpu_ready = False
        self._gpu_resident = False
        self._gpu_pinned_static = None
        self._gpu_pinned_layers = None
        self._gpu_layer_layout = None
        self._gpu_layer_numel = None
        self._gpu_slots = None
        self._gpu_slot_views = None
        self._gpu_resident_weights = None
        self._gpu_copy_stream = None
        self._gpu_ready_events = None
        self._gpu_done_events = None
        self._lock = threading.Lock()

    def _ensure_cpu_weights(self):
        import torch
        from safetensors import safe_open

        if self._weights is not None:
            return
        weights = {}
        linears = {} if self.cpu_dtype == "int8" else None
        for path, keys in self._files.items():
            with safe_open(path, framework="pt", device="cpu") as shard:
                for key in keys:
                    tensor = shard.get_tensor(key).to(
                        torch.bfloat16 if self.cpu_dtype == "bf16" else torch.float32)
                    if linears is not None and tensor.ndim == 2:
                        layer_index = None
                        marker = "vision_encoder.transformer.layers."
                        if key.startswith(marker):
                            layer_index = int(key[len(marker):].split(".", 1)[0])
                        if layer_index is not None and layer_index < self._int8_fp32_layers:
                            weights[key] = tensor
                        else:
                            linears[key.replace(".", "_")] = vision.BlockPerChannelInt8Linear(
                                tensor, block_size=128)
                    else:
                        weights[key] = tensor
        self._weights = weights
        self._linears = linears

    def _ensure_gpu_weights(self, *, force_streaming=False):
        import torch
        from safetensors import safe_open

        if self._gpu_ready:
            return
        c = self.config
        dev = torch.device(f"cuda:{self._gpu_index}")
        shapes = dict(c.shapes())
        layer_prefix = "vision_encoder.transformer.layers."
        layout = []
        offset = 0
        for sub in _LAYER_SUBKEYS:
            shape = shapes[f"{layer_prefix}0.{sub}"]
            numel = math.prod(shape)
            layout.append((sub, offset, numel, shape))
            offset = (offset + numel + 15) & ~15
        layer_numel = offset
        total_weight_bytes = (
            c.num_hidden_layers * layer_numel * 2
            + sum(math.prod(shape) * 2 for key, shape in shapes.items()
                  if not key.startswith(layer_prefix)))
        free_vram, _ = torch.cuda.mem_get_info(self._gpu_index)
        if not force_streaming and free_vram >= total_weight_bytes + int(1.5 * (1024 ** 3)):
            weights = {}
            for path, keys in self._files.items():
                with safe_open(path, framework="pt", device="cpu") as shard:
                    for key in keys:
                        weights[key] = shard.get_tensor(key).to(device=dev, dtype=torch.bfloat16)
            self._gpu_resident_weights = weights
            self._gpu_resident = True
            self.backend = "gpu-resident"
            self._gpu_ready = True
            return
        layout_by_sub = {sub: (off, numel, shape) for sub, off, numel, shape in layout}
        pinned_layers = [torch.empty(layer_numel, dtype=torch.bfloat16, pin_memory=True)
                         for _ in range(c.num_hidden_layers)]
        pinned_static = {}
        for path, keys in self._files.items():
            with safe_open(path, framework="pt", device="cpu") as shard:
                for key in keys:
                    tensor = shard.get_tensor(key).to(torch.bfloat16)
                    if key.startswith(layer_prefix):
                        rest = key[len(layer_prefix):]
                        layer_index = int(rest.split(".", 1)[0])
                        sub = rest.split(".", 1)[1]
                        off, numel, _shape = layout_by_sub[sub]
                        pinned_layers[layer_index][off:off + numel].copy_(tensor.reshape(-1))
                    else:
                        pinned = torch.empty(tuple(tensor.shape), dtype=torch.bfloat16,
                                             pin_memory=True)
                        pinned.copy_(tensor)
                        pinned_static[key] = pinned
        slots = [torch.empty(layer_numel, dtype=torch.bfloat16, device=dev) for _ in range(2)]
        slot_views = []
        for slot in slots:
            slot_views.append({sub: slot[off:off + numel].view(shape)
                               for sub, off, numel, shape in layout})
        self._gpu_pinned_layers = pinned_layers
        self._gpu_pinned_static = pinned_static
        self._gpu_layer_layout = layout
        self._gpu_layer_numel = layer_numel
        self._gpu_slots = slots
        self._gpu_slot_views = slot_views
        self._gpu_copy_stream = torch.cuda.Stream(device=dev)
        self._gpu_ready_events = [torch.cuda.Event() for _ in range(2)]
        self._gpu_done_events = [torch.cuda.Event() for _ in range(2)]
        self._gpu_resident = False
        self.backend = "gpu-stream"
        self._gpu_ready = True

    def _encode_pixels_gpu(self, pixels_cpu):
        import torch
        import torch.nn.functional as F

        c = self.config
        dev = torch.device(self.device)
        if self._gpu_resident:
            def static_weight(key):
                return self._gpu_resident_weights[key]

            def layer_weight(index, sub):
                return self._gpu_resident_weights[f"vision_encoder.transformer.layers.{index}.{sub}"]
        else:
            def static_weight(key):
                return self._gpu_pinned_static[key].to(dev, dtype=torch.bfloat16,
                                                       non_blocking=True)

            def layer_weight(index, sub):
                raise RuntimeError("streaming layer weights require a slot view")

        def norm(x, weight):
            return F.rms_norm(x, (c.hidden_size,), weight, eps=1e-5)

        pixels = pixels_cpu.to(device=dev, dtype=torch.bfloat16, non_blocking=True)
        patches = F.conv2d(pixels.unsqueeze(0), static_weight("vision_encoder.patch_conv.weight"),
                           stride=c.patch_size)
        height, width = patches.shape[-2:]
        x = norm(patches.flatten(2)[0].T.contiguous(), static_weight("vision_encoder.ln_pre.weight"))
        del patches, pixels
        heads = c.num_attention_heads
        dim = c.hidden_size // heads
        freq = c.rope_theta ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=dev) / dim)
        y = torch.arange(height, device=dev).repeat_interleave(width)
        z = torch.arange(width, device=dev).repeat(height)
        angles = torch.cat((torch.outer(y, freq[::2]), torch.outer(z, freq[1::2])), dim=1)
        cos = angles.cos().unsqueeze(1)
        sin = angles.sin().unsqueeze(1)
        del angles, freq, y, z
        n_tok = height * width

        def run_layer(index, get):
            h = norm(x, get("attention_norm.weight"))
            q = _rotate_2d_fp32(F.linear(h, get("attention.wq.weight")), cos, sin, heads, dim)
            k = _rotate_2d_fp32(F.linear(h, get("attention.wk.weight")), cos, sin, heads, dim)
            v = F.linear(h, get("attention.wv.weight")).view(-1, heads, dim).transpose(0, 1)
            if n_tok <= 4096:
                a = F.scaled_dot_product_attention(q[None], k[None], v[None])
                x.add_(F.linear(a[0].transpose(0, 1).flatten(1), get("attention.wo.weight")))
            else:
                for start in range(0, n_tok, 2048):
                    end = min(start + 2048, n_tok)
                    a = F.scaled_dot_product_attention(q[None, :, start:end], k[None], v[None])
                    x[start:end].add_(F.linear(a[0].transpose(0, 1).flatten(1),
                                               get("attention.wo.weight")))
            h = norm(x, get("ffn_norm.weight"))
            for start in range(0, n_tok, 2048):
                end = min(start + 2048, n_tok)
                hc = h[start:end]
                g = F.silu(F.linear(hc, get("feed_forward.w1.weight")), inplace=True)
                g.mul_(F.linear(hc, get("feed_forward.w3.weight")))
                x[start:end].add_(F.linear(g, get("feed_forward.w2.weight")))

        if self._gpu_resident:
            for i in range(c.num_hidden_layers):
                run_layer(i, lambda sub, i=i: layer_weight(i, sub))
        elif len(self._gpu_slots) == 1:
            for i in range(c.num_hidden_layers):
                self._gpu_slots[0].copy_(self._gpu_pinned_layers[i], non_blocking=True)
                run_layer(i, lambda sub: self._gpu_slot_views[0][sub])
        else:
            copy_stream = self._gpu_copy_stream
            compute_stream = torch.cuda.current_stream(dev)
            ready_events = self._gpu_ready_events
            done_events = self._gpu_done_events
            with torch.cuda.stream(copy_stream):
                self._gpu_slots[0].copy_(self._gpu_pinned_layers[0], non_blocking=True)
                ready_events[0].record(copy_stream)
            for i in range(c.num_hidden_layers):
                slot = i % 2
                if i + 1 < c.num_hidden_layers:
                    next_slot = (i + 1) % 2
                    if i + 1 >= 2:
                        copy_stream.wait_event(done_events[next_slot])
                    with torch.cuda.stream(copy_stream):
                        self._gpu_slots[next_slot].copy_(
                            self._gpu_pinned_layers[i + 1], non_blocking=True)
                        ready_events[next_slot].record(copy_stream)
                compute_stream.wait_event(ready_events[slot])
                run_layer(i, lambda sub, slot=slot: self._gpu_slot_views[slot][sub])
                done_events[slot].record(compute_stream)
        m = c.spatial_merge_size
        x = norm(x, static_weight("pre_mm_projector_norm.weight")).T.reshape(
            1, c.hidden_size, height, width)
        x = F.unfold(x, kernel_size=m, stride=m)[0].T
        x = F.linear(x, static_weight("patch_merger.merging_layer.weight"))
        x = F.gelu(F.linear(x, static_weight("vision_language_adapter.w_in.weight")),
                   approximate="tanh")
        out = F.linear(x, static_weight("vision_language_adapter.w_out.weight"))
        if n_tok > 4096:
            torch.cuda.empty_cache()
        return out.cpu()

    def _release_gpu_buffers(self):
        import torch

        self._gpu_resident_weights = None
        self._gpu_slots = None
        self._gpu_slot_views = None
        self._gpu_copy_stream = None
        self._gpu_ready_events = None
        self._gpu_done_events = None
        self._gpu_layer_layout = None
        self._gpu_layer_numel = None
        self._gpu_ready = False
        self._gpu_resident = False
        torch.cuda.empty_cache()

    def close(self):
        with self._lock:
            self._release_gpu_buffers()
            self._gpu_pinned_static = None
            self._gpu_pinned_layers = None

    def inspect_images(self, raw_images):
        c = self.config
        plan = vision.inspect_image_bytes(raw_images, patch_size=c.patch_size,
                                          merge_size=c.spatial_merge_size, resize=c.resize)
        counts = [(h // c.spatial_merge_size) * (w // c.spatial_merge_size + 1)
                  for _, h, w in plan.grids]
        return replace(plan, tokens_per_image=counts)

    def encode_image_bytes(self, raw_images):
        import torch

        plan = self.inspect_images(raw_images)
        start = time.monotonic()
        with self._lock, torch.inference_mode():
            decoded_pixels = []
            for item, size in zip(raw_images, plan.target_sizes, strict=True):
                mime, raw = vision._normalize_image_item(item)
                image = vision.decode_pil_image(raw, declared_media_type=mime, white_background=True)
                decoded_pixels.append(_pixels(image, size))
            if self.device != "cpu":
                outputs = None
                try:
                    self._ensure_gpu_weights()
                    outputs = [self._encode_pixels_gpu(pixels) for pixels in decoded_pixels]
                except torch.cuda.OutOfMemoryError:
                    if self._gpu_resident:
                        self._release_gpu_buffers()
                        try:
                            self._ensure_gpu_weights(force_streaming=True)
                            outputs = [self._encode_pixels_gpu(pixels) for pixels in decoded_pixels]
                        except torch.cuda.OutOfMemoryError:
                            if self._gpu_slots and len(self._gpu_slots) > 1:
                                try:
                                    self._gpu_slots = self._gpu_slots[:1]
                                    self._gpu_slot_views = self._gpu_slot_views[:1]
                                    torch.cuda.empty_cache()
                                    outputs = [self._encode_pixels_gpu(pixels)
                                               for pixels in decoded_pixels]
                                except torch.cuda.OutOfMemoryError:
                                    outputs = None
                            else:
                                outputs = None
                    elif self._gpu_slots and len(self._gpu_slots) > 1:
                        try:
                            self._gpu_slots = self._gpu_slots[:1]
                            self._gpu_slot_views = self._gpu_slot_views[:1]
                            torch.cuda.empty_cache()
                            outputs = [self._encode_pixels_gpu(pixels) for pixels in decoded_pixels]
                        except torch.cuda.OutOfMemoryError:
                            outputs = None
                    else:
                        outputs = None
                if outputs is not None:
                    return vision.EncodedVisionResult(
                        torch.cat(outputs), plan.grids, plan.tokens_per_image,
                        (time.monotonic() - start) * 1000)
                self._release_gpu_buffers()
                self.device = "cpu"
                self.backend = "cpu"
            self._ensure_cpu_weights()
            outputs = []
            for pixels in decoded_pixels:
                outputs.append(encode_pixels(
                    pixels.to(torch.bfloat16 if self.cpu_dtype == "bf16" else torch.float32),
                    self.config, self._weights, self._linears))
            return vision.EncodedVisionResult(torch.cat(outputs), plan.grids, plan.tokens_per_image,
                                              (time.monotonic() - start) * 1000)

    def expand_prompt_and_write_payload(self, ids, encoded, *, shm_dir=None):
        import numpy as np

        ids = expand_image_tokens(ids, encoded.grid_thw, self.config.spatial_merge_size)
        positions = np.flatnonzero(np.asarray(ids) == self.config.image_token_id)
        path = vision.write_mm_payload(embed_positions=positions, embeds_bf16=encoded.image_embeds,
                                       pos_3d=np.broadcast_to(np.arange(len(ids)), (3, len(ids))),
                                       mrope_section=(1, 0, 0), shm_dir=shm_dir)
        return ids, path, 0
