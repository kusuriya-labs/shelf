from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import types

import pytest
import torch
import torch._dynamo
import torch.nn.functional as F
from safetensors.torch import save_file
ROOT = Path(__file__).resolve().parents[2]
QUANT = ROOT / "tools/quantize"
PKG = QUANT / "exl3_int8"


class _Dummy:
    def __call__(self, *args, **kwargs):
        return None

    def __getitem__(self, key):
        return self

    def __getattr__(self, name):
        return _Dummy()


def _jit(fn=None, **kwargs):
    if fn is None:
        return lambda f: f
    return fn


def _install_stubs():
    restores = []
    old_path = list(sys.path)
    for entry in (str(PKG), str(QUANT)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    old_backend = os.environ.get("EXL3_BACKEND")
    os.environ["EXL3_BACKEND"] = "auto"
    if not hasattr(sys.modules.get("exllamav3_ext"), "silu_mul"):
        old_ext = sys.modules.get("exllamav3_ext")

        class _ExtStub(types.ModuleType):
            def __getattr__(self, name):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return lambda *args, **kwargs: None

        ext = _ExtStub("exllamav3_ext")
        ext.__file__ = __file__
        ext.exl3_mul1_multiplier = lambda: 0x00DCD12D
        ext.count_inf_nan = lambda x, out: None

        def silu_mul(gate, up, out, act_limit):
            value = F.silu(gate.float()) * up.float()
            if act_limit:
                value = value.clamp(-act_limit, act_limit)
            out.copy_(value.to(out.dtype))

        ext.silu_mul = silu_mul
        sys.modules["exllamav3_ext"] = ext
        restores.append(("exllamav3_ext", old_ext))
    for name in ("pydantic", "rich", "rich.progress", "marisa_trie", "llguidance", "triton", "triton.language"):
        try:
            importlib.import_module(name)
        except Exception:
            old = sys.modules.get(name)
            module = types.ModuleType(name)
            module.__file__ = __file__

            def getattr_(attr):
                if attr.startswith("__") and attr.endswith("__"):
                    raise AttributeError(attr)
                return _Dummy()

            module.__getattr__ = getattr_
            if name == "pydantic":
                module.BaseModel = type("BaseModel", (), {})
                module.ConfigDict = lambda **kwargs: kwargs
                module.Field = lambda *args, **kwargs: None
                module.PydanticUserError = type("PydanticUserError", (Exception,), {})
            elif name == "marisa_trie":
                class _Trie:
                    def __init__(self, keys=()):
                        self._keys = list(keys)

                    def keys(self, prefix=""):
                        return [key for key in self._keys if key.startswith(prefix)]

                module.Trie = _Trie
            elif name == "triton":
                module.jit = _jit
                module.autotune = lambda *args, **kwargs: (lambda fn: fn)
            sys.modules[name] = module
            restores.append((name, old))
            if "." in name:
                parent, child = name.split(".", 1)
                if parent in sys.modules:
                    setattr(sys.modules[parent], child, module)
    return restores, old_path, old_backend


@pytest.fixture(scope="module", autouse=True)
def _exl3_env():
    previous = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "exllamav3" or name.startswith("exllamav3.")
    }
    restores, old_path, old_backend = _install_stubs()
    global Config, Model
    try:
        from exllamav3 import Config as _Config, Model as _Model
        Config = _Config
        Model = _Model
        yield
    finally:
        for name in list(sys.modules):
            if name == "exllamav3" or name.startswith("exllamav3."):
                sys.modules.pop(name, None)
        sys.modules.update(previous)
        sys.path[:] = old_path
        if old_backend is None:
            os.environ.pop("EXL3_BACKEND", None)
        else:
            os.environ["EXL3_BACKEND"] = old_backend
        for name, old in reversed(restores):
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def _text_config(include_vision: bool = False) -> dict:
    text = {
        "vocab_size": 128,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "sliding_window": 4,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 2.5,
        "output_multiplier": 0.2,
        "final_logit_softcapping": 5.0,
        "hidden_activation": "silu",
        "tie_word_embeddings": False,
        "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
        "layer_rope_theta": [10000.0, 10000.0, 0, 10000.0],
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": text,
    }
    if include_vision:
        config["projector_hidden_size"] = 128
        config["vision_config"] = {
            "hidden_act": "gelu",
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "patch_size": 2,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "layer_norm_eps": 1e-5,
            "layer_types": ["window_attention", "full_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        }
    return config


def _processor_config() -> dict:
    return {
        "image_processor": {
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "resample": 1,
            "rescale_factor": 0.00392156862745098,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "max_image_tokens": 16,
        }
    }


def _make_text_tensors(config: dict, include_vision: bool = False) -> dict:
    text = config["text_config"]
    h = text["hidden_size"]
    intermediate = text["intermediate_size"]
    q_heads = text["num_attention_heads"]
    kv_heads = text["num_key_value_heads"]
    head_dim = text["head_dim"]
    vocab = text["vocab_size"]
    layers = text["num_hidden_layers"]
    tensors = {}
    generator = torch.Generator().manual_seed(17)

    def weight(name, *shape, scale=0.05):
        tensors[name] = (torch.randn(shape, generator=generator) * scale).bfloat16()

    def norm(name, dim, centered=False):
        tensors[name] = ((0.0 if centered else 1.0) + 0.05 * torch.randn(dim, generator=generator)).bfloat16()

    weight("model.language_model.embed_tokens.weight", vocab, h, scale=0.2)
    norm("model.language_model.norm.weight", h)
    weight("lm_head.weight", vocab, h, scale=0.2)
    for idx in range(layers):
        prefix = f"model.language_model.layers.{idx}"
        for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            norm(f"{prefix}.{name}.weight", h, centered=True)
        weight(f"{prefix}.self_attn.q_proj.weight", q_heads * head_dim, h)
        weight(f"{prefix}.self_attn.k_proj.weight", kv_heads * head_dim, h)
        weight(f"{prefix}.self_attn.v_proj.weight", kv_heads * head_dim, h)
        weight(f"{prefix}.self_attn.o_proj.weight", h, q_heads * head_dim)
        weight(f"{prefix}.self_attn.gate_proj.weight", q_heads * head_dim, h)
        weight(f"{prefix}.mlp.gate_proj.weight", intermediate, h)
        weight(f"{prefix}.mlp.up_proj.weight", intermediate, h)
        weight(f"{prefix}.mlp.down_proj.weight", h, intermediate)
    if include_vision:
        vision = config["vision_config"]
        vh = vision["hidden_size"]
        vi = vision["intermediate_size"]
        vq = vision["num_attention_heads"]
        vd = vh // vq
        patch_dim = vision["patch_temporal"] * 3 * vision["patch_size"] ** 2
        weight("model.vision_tower.patch_embedder.patch_embedding.weight", vh, patch_dim)
        weight("model.vision_tower.patch_embedder.position_embedding_table.weight", vision["pos_emb_height"] ** 2, vh)
        for name in ("ln_pre", "ln_post"):
            norm(f"model.vision_tower.{name}.weight", vh)
            tensors[f"model.vision_tower.{name}.bias"] = (0.01 * torch.randn(vh, generator=generator)).bfloat16()
        for idx in range(vision["num_hidden_layers"]):
            prefix = f"model.vision_tower.layers.{idx}"
            for name in ("norm1", "norm2"):
                norm(f"{prefix}.{name}.weight", vh)
                tensors[f"{prefix}.{name}.bias"] = (0.01 * torch.randn(vh, generator=generator)).bfloat16()
            for name in ("q_proj", "k_proj", "v_proj", "proj"):
                weight(f"{prefix}.attn.{name}.weight", vh, vh)
                tensors[f"{prefix}.attn.{name}.bias"] = (0.01 * torch.randn(vh, generator=generator)).bfloat16()
            weight(f"{prefix}.mlp.fc1.weight", vi, vh)
            tensors[f"{prefix}.mlp.fc1.bias"] = (0.01 * torch.randn(vi, generator=generator)).bfloat16()
            weight(f"{prefix}.mlp.fc2.weight", vh, vi)
            tensors[f"{prefix}.mlp.fc2.bias"] = (0.01 * torch.randn(vh, generator=generator)).bfloat16()
        out_hidden = vh * vision["merge_size"] ** 2
        projector = config["projector_hidden_size"]
        weight("model.vision_adapter.fc1.weight", projector, out_hidden)
        weight("model.vision_adapter.fc2.weight", projector, projector)
        weight("model.vision_projection.weight", h, projector)
    return tensors


def _write_text_checkpoint(directory: Path, include_vision: bool = False) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    config = _text_config(include_vision)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf8")
    if include_vision:
        (directory / "processor_config.json").write_text(json.dumps(_processor_config()), encoding="utf8")
    save_file(_make_text_tensors(config, include_vision), str(directory / "model.safetensors"))
    return config


def _write_assistant_checkpoint(directory: Path, layer_types=None) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": ["MuseGlimmerAssistantModel"],
        "model_type": "qwen3",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "vocab_size": 128,
        "is_causal": False,
        "mask_token_id": 3,
        "target_layer_ids": [0, 1],
        "block_size": 4,
        "sliding_window": 4,
        "layer_types": layer_types or ["full_attention", "full_attention"],
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf8")
    tensors = {}
    generator = torch.Generator().manual_seed(23)

    def weight(name, *shape, scale=0.05):
        tensors[name] = (torch.randn(shape, generator=generator) * scale).bfloat16()

    def norm(name, dim):
        tensors[name] = (1.0 + 0.05 * torch.randn(dim, generator=generator)).bfloat16()

    weight("encoder.fc.weight", 128, 256)
    norm("encoder.output_norm_enc.weight", 128)
    for idx in range(2):
        prefix = f"layers.{idx}"
        norm(f"{prefix}.input_layernorm.weight", 128)
        norm(f"{prefix}.post_attention_layernorm.weight", 128)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out = {"q_proj": 128, "k_proj": 32, "v_proj": 32, "o_proj": 128}[name]
            weight(f"{prefix}.self_attn.{name}.weight", out, 128)
        for name in ("q_norm", "k_norm"):
            norm(f"{prefix}.self_attn.{name}.weight", 32)
        weight(f"{prefix}.mlp.gate_proj.weight", 256, 128)
        weight(f"{prefix}.mlp.up_proj.weight", 256, 128)
        weight(f"{prefix}.mlp.down_proj.weight", 128, 256)
    norm("norm.weight", 128)
    save_file(tensors, str(directory / "model.safetensors"))
    return config


def _rms(x, weight, eps, constant_bias=0.0):
    xf = x.float()
    w = weight.float()
    if constant_bias:
        w = w + constant_bias
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def _linear(x, weight, bias=None):
    return F.linear(x.float(), weight.float(), None if bias is None else bias.float())


def _rotate_half(x):
    return torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), dim=-1)


def _reference_rope(q, k, theta):
    if not theta:
        return q, k
    bsz, length, heads, dim = q.shape
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    freqs = torch.einsum("t,f->tf", torch.arange(length, dtype=torch.float), inv)
    sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).view(1, 1, length, dim)
    cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).view(1, 1, length, dim)
    qt = q.float().transpose(1, 2)
    kt = k.float().transpose(1, 2)
    qt = qt * cos + _rotate_half(qt) * sin
    kt = kt * cos + _rotate_half(kt) * sin
    return qt.transpose(1, 2), kt.transpose(1, 2)


def _reference_text_logits(config: dict, tensors: dict, input_ids: torch.Tensor) -> torch.Tensor:
    text = config["text_config"]
    h = text["hidden_size"]
    q_heads = text["num_attention_heads"]
    kv_heads = text["num_key_value_heads"]
    head_dim = text["head_dim"]
    eps = text["rms_norm_eps"]
    post_eps = text["post_norm_eps"]
    x = F.embedding(input_ids, tensors["model.language_model.embed_tokens.weight"].float())
    x = _rms(x, torch.ones(h), eps)
    for idx, layer_type in enumerate(text["layer_types"]):
        prefix = f"model.language_model.layers.{idx}"
        attn_prefix = f"{prefix}.self_attn"
        y = _rms(x, tensors[f"{prefix}.input_layernorm.weight"], eps, 1.0)
        q = _linear(y, tensors[f"{attn_prefix}.q_proj.weight"]).view(1, -1, q_heads, head_dim)
        k = _linear(y, tensors[f"{attn_prefix}.k_proj.weight"]).view(1, -1, kv_heads, head_dim)
        v = _linear(y, tensors[f"{attn_prefix}.v_proj.weight"]).view(1, -1, kv_heads, head_dim)
        gate = _linear(y, tensors[f"{attn_prefix}.gate_proj.weight"]).view(1, -1, q_heads * head_dim)
        q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + eps)
        k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + eps)
        q, k = _reference_rope(q, k, text["layer_rope_theta"][idx])
        group = q_heads // kv_heads
        k = k.repeat_interleave(group, dim=2)
        v = v.repeat_interleave(group, dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * (text["qk_scale_factor"] * head_dim ** -0.5)
        length = q.shape[1]
        q_pos = torch.arange(length)
        k_pos = torch.arange(length)
        valid = k_pos[None, :] <= q_pos[:, None]
        if layer_type == "sliding_attention":
            valid &= k_pos[None, :] >= q_pos[:, None] - (text["sliding_window"] - 1)
        scores = scores.masked_fill(~valid.view(1, 1, length, length), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attended = torch.einsum("bhqk,bkhd->bqhd", probs, v).reshape(1, length, q_heads * head_dim)
        attended = attended * torch.sigmoid(gate)
        attended = _linear(attended, tensors[f"{attn_prefix}.o_proj.weight"])
        x = x + _rms(attended, tensors[f"{prefix}.post_attention_layernorm.weight"], post_eps, 1.0)
        y = _rms(x, tensors[f"{prefix}.pre_feedforward_layernorm.weight"], eps, 1.0)
        gate_mlp = _linear(y, tensors[f"{prefix}.mlp.gate_proj.weight"])
        up = _linear(y, tensors[f"{prefix}.mlp.up_proj.weight"])
        mlp = _linear(F.silu(gate_mlp) * up, tensors[f"{prefix}.mlp.down_proj.weight"])
        x = x + _rms(mlp, tensors[f"{prefix}.post_feedforward_layernorm.weight"], post_eps, 1.0)
    x = _rms(x, tensors["model.language_model.norm.weight"], eps)
    logits = _linear(x, tensors["lm_head.weight"]) * text["output_multiplier"]
    cap = text["final_logit_softcapping"]
    if cap:
        logits = cap * torch.tanh(logits / cap)
    return logits


def test_museglimmer_text_config_forward_and_qmaps(tmp_path):
    config_dict = _write_text_checkpoint(tmp_path)
    config = Config.from_directory(str(tmp_path), load_method="python")
    assert config.architecture == "MuseGlimmerForConditionalGeneration"
    assert set(config.model_classes) == {"text"}
    assert config.sliding_window == 3
    assert config.layer_rope_settings[2] is None
    model = Model.from_config(config)
    model.load(device="cpu")
    try:
        input_ids = torch.tensor([[1, 4, 5, 6, 7, 8]], dtype=torch.long)
        actual = model.forward(input_ids, {"attn_mode": "flash_attn_nc"}).float()
        expected = _reference_text_logits(config_dict, _make_text_tensors(config_dict), input_ids)
        assert actual.shape == (1, 6, 128)
        torch.testing.assert_close(actual, expected, rtol=4e-2, atol=4e-2)
        qmaps = {module.qmap for module in model if module.qmap is not None}
        assert "block.attn.input" in qmaps
        assert "block.attn.o" in qmaps
        assert "block.mlp.input" in qmaps
        assert "block.mlp.down" in qmaps
        assert "block" in qmaps
        head = model.modules[-1]
        assert head.pre_scale == config.output_multiplier
        assert head.softcap == config.final_logit_softcapping
    finally:
        model.unload()


def test_museglimmer_vision_forward_and_unquantized_tensor_collection(tmp_path):
    config_dict = _write_text_checkpoint(tmp_path, include_vision=True)
    config = Config.from_directory(str(tmp_path), load_method="python")
    assert set(config.model_classes) == {"text", "vision"}
    vision = Model.from_config(config, component="vision")
    vision.load(device="cpu")
    try:
        params = vision.make_vision_params((1, 4, 4))
        pixels = torch.randn((1, 16, 24), dtype=torch.half)
        actual = vision.forward(pixels, params).float()
        assert actual.shape == (1, 4, 128)
        assert torch.isfinite(actual).all()
        extras = vision.get_additional_compiled_tensors(config)
        assert "model.vision_tower.patch_embedder.position_embedding_table.weight" in extras
        assert "model.vision_adapter.fc1.weight" in extras
        assert "model.vision_projection.weight" in extras
        qmaps = {module.qmap for module in vision if module.qmap is not None}
        assert "block.attn.input" in qmaps
        assert "block.mlp.input" in qmaps
        assert "block.fc1" in qmaps
        assert "block.fc2" in qmaps
    finally:
        vision.unload()


def test_museglimmer_assistant_draft_structure_and_forward(tmp_path):
    assistant_dir = tmp_path / "assistant"
    target_dir = tmp_path / "target"
    assistant_dict = _write_assistant_checkpoint(assistant_dir)
    _write_text_checkpoint(target_dir)
    config = Config.from_directory(str(assistant_dir), load_method="python")
    assert config.architecture == "MuseGlimmerAssistantModel"
    assert config.target_layer_ids == assistant_dict["target_layer_ids"]
    assert config.tap_shift == 0
    assert config.is_causal is False
    draft = Model.from_config(config)
    target = Model.from_config(Config.from_directory(str(target_dir), load_method="python"))
    draft.attach_to(target)
    draft.load(device="cpu")
    target.load(device="cpu")
    try:
        assert draft.input_layer.key == "encoder.fc"
        assert draft.input_layer.norm.key == "encoder.output_norm_enc"
        output = draft.forward(torch.tensor([[1]], dtype=torch.long), {"attn_mode": "flash_attn_nc"}).float()
        assert output.shape == (1, 4, 128)
        assert torch.isfinite(output).all()
        qmaps = {module.qmap for module in draft if module.qmap is not None}
        assert "target_hidden.input" in qmaps
        assert "block.attn.input" in qmaps
        assert "block.mlp.down" in qmaps
    finally:
        draft.unload()
        target.unload()


def _write_dflash2_checkpoint(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "vocab_size": 128,
        "is_causal": False,
        "sliding_window": 4,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "dflash_config": {
            "block_size": 4,
            "mask_token_id": 3,
            "target_layer_ids": [0, 1],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 32,
            "selector_top_k": 4,
        },
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf8")
    tensors = {}
    generator = torch.Generator().manual_seed(31)

    def weight(name, *shape, scale=0.05):
        tensors[name] = (torch.randn(shape, generator=generator) * scale).bfloat16()

    def norm(name, dim):
        tensors[name] = (1.0 + 0.05 * torch.randn(dim, generator=generator)).bfloat16()

    weight("fc.weight", 128, 256)
    norm("hidden_norm.weight", 128)
    norm("norm.weight", 128)
    for idx in range(2):
        prefix = f"layers.{idx}"
        norm(f"{prefix}.input_layernorm.weight", 128)
        norm(f"{prefix}.post_attention_layernorm.weight", 128)
        weight(f"{prefix}.self_attn.q_proj.weight", 128, 128)
        weight(f"{prefix}.self_attn.k_proj.weight", 64, 128)
        weight(f"{prefix}.self_attn.v_proj.weight", 64, 128)
        weight(f"{prefix}.self_attn.o_proj.weight", 128, 128)
        norm(f"{prefix}.self_attn.q_norm.weight", 32)
        norm(f"{prefix}.self_attn.k_norm.weight", 32)
        for conv in ("attention_conv", "mlp_conv"):
            weight(f"{prefix}.{conv}.base_kernel", 2, 2, 128)
            weight(f"{prefix}.{conv}.kernel_projection.weight", 32, 128)
        weight(f"{prefix}.mlp.gate_proj.weight", 256, 128)
        weight(f"{prefix}.mlp.up_proj.weight", 256, 128)
        weight(f"{prefix}.mlp.down_proj.weight", 128, 256)
    weight("candidate_selector.hidden_projection.weight", 32, 128)
    weight("candidate_selector.predecessor_codebook", 128, 32)
    weight("candidate_selector.successor_codebook", 128, 32)
    save_file(tensors, str(directory / "model.safetensors"))
    return config


def test_dflash2_structure_forward_and_selector(tmp_path):
    draft_dir = tmp_path / "dflash2"
    target_dir = tmp_path / "target"
    config_dict = _write_dflash2_checkpoint(draft_dir)
    _write_text_checkpoint(target_dir)
    config = Config.from_directory(str(draft_dir), load_method="python")
    assert config.architecture == "DFlash2DraftModel"
    assert config.target_layer_ids == [0, 1]
    assert config.tap_shift == 0
    assert config.conv_kernel_size == 2
    assert config.conv_group_size == 16
    assert config.selector_rank == 32
    assert config.selector_top_k == 4
    draft = Model.from_config(config)
    target = Model.from_config(Config.from_directory(str(target_dir), load_method="python"))
    draft.attach_to(target)
    draft.load(device="cpu")
    target.load(device="cpu")
    try:
        assert len(draft.attn_modules) == 2
        assert draft.attn_modules[0].num_kv_heads == 2
        assert draft.attn_modules[0].window_right == 3
        blocks = [module for module in draft.modules if module.__class__.__name__ == "DFlash2Block"]
        assert len(blocks) == 2
        assert blocks[0].attn_conv.base_kernel.shape == (2, 2, 128)
        assert blocks[0].attn_conv.proj.out_features_unpadded == 32
        extras = draft.get_additional_compiled_tensors(config)
        assert "hidden_norm.weight" in extras
        assert "candidate_selector.predecessor_codebook" in extras
        assert "layers.0.attention_conv.base_kernel" in extras
        output = draft.forward(torch.tensor([[1]], dtype=torch.long), {"attn_mode": "flash_attn_nc"}).float()
        assert output.shape == (1, 4, 128)
        assert torch.isfinite(output).all()
        ids, confidence = draft.selector.walk_block(
            output[:, 1:],
            torch.randn((1, 3, 128), dtype=torch.float),
            torch.tensor([1], dtype=torch.long),
            return_confidence=True,
        )
        assert ids.shape == (1, 4)
        assert confidence.shape == (1, 4)
        assert torch.isfinite(confidence).all()
        sampled = draft.sample_from_state(
            output,
            {
                "attn_mode": "flash_attn_nc",
                "dflash2_anchor_ids": torch.tensor([[1]], dtype=torch.long),
            },
        )
        assert sampled.shape == (1, 4)
        assert torch.isfinite(sampled.float()).all()
        qmaps = {module.qmap for module in draft if module.qmap is not None}
        assert "target_hidden.input" in qmaps
        assert "block.attn.input" in qmaps
        assert "block.attn" in qmaps
        assert "block.mlp" in qmaps
    finally:
        draft.unload()
        target.unload()


def test_cpu_attention_noncausal_window():
    from exllamav3.modules.attention_fn.dispatch import attn_dispatch

    q = torch.zeros((1, 2, 1, 1), dtype=torch.half)
    k = torch.zeros_like(q)
    v = torch.tensor([[[[1.0]], [[3.0]]]], dtype=torch.half)
    actual = attn_dispatch(
        q, k, v, causal=False, sm_scale=1.0, window_size=1, window_right=1,
    )
    expected = torch.tensor([[[[2.0]], [[2.0]]]], dtype=torch.half)
    torch.testing.assert_close(actual, expected)
    causal = attn_dispatch(
        q, k, v, causal=True, sm_scale=1.0, window_size=1, window_right=0,
    )
    expected_causal = torch.tensor([[[[1.0]], [[2.0]]]], dtype=torch.half)
    torch.testing.assert_close(causal, expected_causal)


def test_museglimmer_vision_multiframe_segments(tmp_path):
    _write_text_checkpoint(tmp_path, include_vision=True)
    config = Config.from_directory(str(tmp_path), load_method="python")
    vision = Model.from_config(config, component="vision")
    vision.load(device="cpu")
    try:
        params = vision.make_vision_params((2, 4, 4))
        assert params["cu_full_seqlens"].tolist() == [0, 16, 32]
        attns = [module for module in vision if module.__class__.__name__ == "Attention"]
        assert len(attns) == 2
        assert {module.cu_seqlens_key for module in attns} == {
            "cu_seqlens", "cu_full_seqlens",
        }
        pixels = torch.randn((1, 32, 24), dtype=torch.half)
        actual = vision.forward(pixels, params).float()
        assert actual.shape == (1, 8, 128)
        assert torch.isfinite(actual).all()
    finally:
        vision.unload()


def test_museglimmer_assistant_noncausal_swa(tmp_path):
    assistant_dir = tmp_path / "assistant_swa"
    target_dir = tmp_path / "target_swa"
    _write_assistant_checkpoint(
        assistant_dir, layer_types=["sliding_attention", "sliding_attention"],
    )
    _write_text_checkpoint(target_dir)
    config = Config.from_directory(str(assistant_dir), load_method="python")
    draft = Model.from_config(config)
    target = Model.from_config(Config.from_directory(str(target_dir), load_method="python"))
    draft.attach_to(target)
    draft.load(device="cpu")
    target.load(device="cpu")
    try:
        assert draft.attn_modules[0].sliding_window == 3
        assert draft.attn_modules[0].window_right == 3
        output = draft.forward(torch.tensor([[1]], dtype=torch.long), {"attn_mode": "flash_attn_nc"})
        assert output.shape == (1, 4, 128)
        assert torch.isfinite(output.float()).all()
    finally:
        draft.unload()
        target.unload()


def test_linear_head_raw_logits_bypass(tmp_path):
    _write_text_checkpoint(tmp_path)
    config = Config.from_directory(str(tmp_path), load_method="python")
    model = Model.from_config(config)
    model.load(device="cpu")
    try:
        head = model.modules[model.logit_layer_idx]
        state = torch.randn((1, 2, head.in_features_unpadded), dtype=torch.half)
        raw = head.forward(state, {"head_raw_logits": True})
        scaled = head.forward(state, {})
        expected = head.softcap * torch.tanh(raw.float() * head.pre_scale / head.softcap)
        torch.testing.assert_close(scaled.float(), expected, rtol=2e-3, atol=2e-3)
    finally:
        model.unload()


def test_dflash2_sample_raw_head_and_softcap_modes():
    from types import SimpleNamespace
    from exllamav3.architecture.dflash2 import DFlash2Model

    class LMHead:
        def __init__(self):
            self.params = []

        def prepare_for_device(self, state, params):
            self.params.append(params)
            return state

        def forward(self, state, params):
            self.params.append(params)
            return torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]]])

    class Selector:
        device = torch.device("cpu")

        def walk_block(self, hidden, logits, anchor, return_confidence=False, **kwargs):
            self.kwargs = kwargs
            confidence = torch.tensor([[0.0, 7.5]]) if return_confidence else None
            return torch.zeros((1, 2), dtype=torch.long), confidence

    lm = LMHead()
    selector = Selector()
    target = SimpleNamespace(
        logit_layer_idx=0,
        modules=[lm],
        config=SimpleNamespace(vocab_size=4),
    )
    model = object.__new__(DFlash2Model)
    model.config = SimpleNamespace(
        output_multiplier=2.0,
        final_logit_softcapping=3.0,
        selector_softcap_mode="before_correction",
    )
    model.attached_model = lambda: target
    model.selector = selector
    params = {"dflash2_anchor_ids": torch.tensor([[1]], dtype=torch.long)}
    DFlash2Model.sample_from_state(model, torch.zeros((1, 2, 4)), params)
    assert lm.params[-1]["head_raw_logits"] is True
    assert selector.kwargs["scale"] == 2.0
    assert selector.kwargs["softcap"] == 3.0

    model.config.selector_softcap_mode = "after_correction"
    params["export_draft_conf"] = True
    DFlash2Model.sample_from_state(model, torch.zeros((1, 2, 4)), params)
    assert selector.kwargs["softcap"] == 0.0
    expected = torch.tanh(torch.tensor([[0.0, 7.5]]) / 3.0) * 3.0
    torch.testing.assert_close(params["draft_conf"], expected)


def test_museglimmer_and_dflash2_norm_bias_and_target_tap_bounds(tmp_path):
    from exllamav3.modules import RMSNorm

    text_dir = tmp_path / "text"
    draft_dir = tmp_path / "draft"
    _write_text_checkpoint(text_dir)
    _write_dflash2_checkpoint(draft_dir)
    text_cfg = Config.from_directory(str(text_dir), load_method="python")
    draft_cfg = Config.from_directory(str(draft_dir), load_method="python")
    text_model = Model.from_config(text_cfg)
    draft_model = Model.from_config(draft_cfg)

    embed_norm = text_model.modules[1]
    assert isinstance(embed_norm, RMSNorm)
    assert embed_norm.unweighted is True
    assert embed_norm.constant_bias == 0.0
    assert embed_norm.rms_norm_eps == text_cfg.rms_norm_eps

    block0 = text_model.modules[2]
    norms0 = {m.key.split(".")[-1]: m for m in block0 if isinstance(m, RMSNorm)}
    assert norms0["input_layernorm"].constant_bias == 1.0
    assert norms0["input_layernorm"].rms_norm_eps == text_cfg.rms_norm_eps
    assert norms0["post_attention_layernorm"].constant_bias == 1.0
    assert norms0["post_attention_layernorm"].rms_norm_eps == text_cfg.post_norm_eps
    assert norms0["pre_feedforward_layernorm"].constant_bias == 1.0
    assert norms0["pre_feedforward_layernorm"].rms_norm_eps == text_cfg.rms_norm_eps
    assert norms0["post_feedforward_layernorm"].constant_bias == 1.0
    assert norms0["post_feedforward_layernorm"].rms_norm_eps == text_cfg.post_norm_eps
    assert norms0["qk_norm"].unweighted is True
    assert norms0["qk_norm"].constant_bias == 0.0

    final_norm = text_model.modules[text_model.logit_layer_idx - 1]
    assert isinstance(final_norm, RMSNorm)
    assert final_norm.unweighted is False
    assert final_norm.constant_bias == 0.0

    for mod in draft_model.modules:
        for sub in mod:
            if isinstance(sub, RMSNorm):
                assert sub.constant_bias == 0.0, f"unexpected constant_bias on {sub.key}"
                assert sub.rms_norm_eps == draft_cfg.rms_norm_eps

    draft_cfg.target_layer_ids = [0, text_cfg.num_hidden_layers]
    with pytest.raises(ValueError, match="target_layer_ids"):
        draft_model.attach_to(text_model)
    draft_cfg.target_layer_ids = [-1, 0]
    with pytest.raises(ValueError, match="target_layer_ids"):
        draft_model.attach_to(text_model)


def test_museglimmer_and_dflash2_compile_model_roundtrip(tmp_path):
    from safetensors import safe_open
    from exllamav3.conversion.compile import compile_model
    from exllamav3.modules import Linear

    def fake_exl3(linear: Linear, k: int = 4) -> dict:
        n_in = linear.in_features_unpadded
        n_out = linear.out_features_unpadded
        return {
            f"{linear.key}.trellis": torch.zeros((n_in // 16, n_out // 16, 16 * k), dtype=torch.int16),
            f"{linear.key}.suh": torch.ones((n_in,), dtype=torch.half),
            f"{linear.key}.svh": torch.ones((n_out,), dtype=torch.half),
        }

    def run_compile(in_dir: Path, out_dir: Path, work_dir: Path, quantize_vision: bool):
        cfg = Config.from_directory(str(in_dir), load_method="python")
        model = Model.from_config(cfg)
        vision = Model.from_config(cfg, component="vision") if quantize_vision else None
        qt_dir = work_dir / "qtensors"
        qt_dir.mkdir(parents=True, exist_ok=True)
        for obj in (model, vision):
            if obj is None:
                continue
            obj.load(device="cpu")
            for mod in obj.modules:
                tensors = {}
                for sub in mod:
                    if isinstance(sub, Linear) and sub.qmap is not None:
                        tensors.update(fake_exl3(sub))
                    else:
                        tensors.update(sub.get_tensors())
                if tensors:
                    save_file({k: v.contiguous() for k, v in tensors.items()}, str(qt_dir / f"{mod.key}.safetensors"))
            obj.unload()
        compile_model(
            {
                "in_dir": str(in_dir),
                "out_dir": str(out_dir),
                "work_dir": str(work_dir),
                "shard_size": 1024,
                "final_bits": 4.0,
                "head_bits": 6,
                "vision_bits": 6 if vision else 16,
                "mtp_bits": 0,
                "cal_rows": 1,
                "cal_cols": 16,
                "codebook": "mul1",
                "no_checkpoint": True,
            },
            model,
            cfg,
            None,
            None,
            vision,
        )
        cfg.stc.close()
        out_keys = set()
        for sf in sorted(out_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                out_keys.update(f.keys())
        qcfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf8"))
        out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf8"))
        return out_keys, out_cfg, qcfg

    base_dir = tmp_path / "base"
    _write_text_checkpoint(base_dir, include_vision=True)
    (base_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf8")
    (base_dir / "tokenizer_config.json").write_text("{}", encoding="utf8")

    keys_unq_vis, cfg_unq_vis, _ = run_compile(base_dir, tmp_path / "out_unq_vis", tmp_path / "w1", False)
    assert "model.language_model.layers.0.self_attn.gate_proj.trellis" in keys_unq_vis
    assert "model.language_model.layers.0.post_attention_layernorm.weight" in keys_unq_vis
    assert "model.vision_tower.layers.0.attn.q_proj.weight" in keys_unq_vis
    assert "model.vision_projection.weight" in keys_unq_vis
    assert "vision_bits" not in cfg_unq_vis["quantization_config"]
    assert (tmp_path / "out_unq_vis" / "chat_template.jinja").is_file()
    assert (tmp_path / "out_unq_vis" / "processor_config.json").is_file()

    keys_q_vis, cfg_q_vis, _ = run_compile(base_dir, tmp_path / "out_q_vis", tmp_path / "w2", True)
    assert "model.vision_tower.layers.0.attn.q_proj.trellis" in keys_q_vis
    assert "model.vision_tower.patch_embedder.position_embedding_table.weight" in keys_q_vis
    assert "model.vision_tower.patch_embedder.patch_embedding.weight" in keys_q_vis
    assert "model.vision_adapter.fc1.trellis" in keys_q_vis
    assert "model.vision_projection.trellis" in keys_q_vis
    assert cfg_q_vis["quantization_config"]["vision_bits"] == 6

    draft_dir = tmp_path / "draft"
    _write_dflash2_checkpoint(draft_dir)
    keys_draft, _, qcfg_draft = run_compile(draft_dir, tmp_path / "out_draft", tmp_path / "w3", False)
    for expected_key in (
        "fc.trellis",
        "hidden_norm.weight",
        "norm.weight",
        "layers.0.attention_conv.base_kernel",
        "layers.0.attention_conv.kernel_projection.trellis",
        "layers.0.mlp_conv.base_kernel",
        "layers.0.mlp_conv.kernel_projection.trellis",
        "layers.0.self_attn.q_norm.weight",
        "layers.0.self_attn.k_norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ):
        assert expected_key in keys_draft, f"missing {expected_key}"
    assert "hidden_norm" in qcfg_draft["tensor_storage"]
