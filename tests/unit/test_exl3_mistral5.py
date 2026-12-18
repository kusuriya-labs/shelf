import base64
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parents[2]
QUANT = ROOT / "tools/quantize"
PKG = QUANT / "exl3_int8"

REAL_72_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
MINI_PATTERN = "M-M*EMEM-"

SAMPLE_LICENSE_MD = """# Mistral 5 Ecosystem Open-Weight License

This license is a modified version of the MIT license.

**Attribution notice:** 2026 - Mistral

1. The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Model.
2. If (i) the Licensee or any of its affiliates operates a Model as a Service business, or (ii) the aggregate revenue of the Licensee and its affiliates exceeds 1 billion US dollars in total over any consecutive 12 months, then the Licensee must enter into a separate commercial license with Mistral.
"""


def _install_stubs():
    restores = []
    old_path = list(sys.path)
    for p in (str(QUANT), str(PKG)):
        if p not in sys.path:
            sys.path.insert(0, p)
    old_backend = os.environ.get("EXL3_BACKEND")
    os.environ["EXL3_BACKEND"] = "auto"
    try:
        importlib.import_module("exllamav3_ext")
    except Exception:
        pass
    if not hasattr(sys.modules.get("exllamav3_ext"), "silu_mul"):
        old_ext = sys.modules.get("exllamav3_ext")

        class _ExtStub(types.ModuleType):
            def __getattr__(self, name):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return lambda *a, **k: None

        ext = _ExtStub("exllamav3_ext")
        ext.__file__ = __file__
        ext.exl3_mul1_multiplier = lambda: 0x00DCD12D
        sys.modules["exllamav3_ext"] = ext
        restores.append(("exllamav3_ext", old_ext))

    for name in (
        "pydantic",
        "rich",
        "rich.progress",
        "marisa_trie",
        "llguidance",
        "PIL",
        "PIL.Image",
        "triton",
        "triton.language",
    ):
        try:
            importlib.import_module(name)
        except Exception:
            old_m = sys.modules.get(name)
            if name == "pydantic":
                m = types.ModuleType("pydantic")
                m.BaseModel = type("BaseModel", (), {})
                m.ConfigDict = lambda **k: k
                m.Field = lambda *a, **k: None
                m.PydanticUserError = type("PydanticUserError", (Exception,), {})
                m.field_validator = lambda *a, **k: (lambda f: f)
            elif name == "rich":
                m = types.ModuleType("rich")
            elif name == "rich.progress":
                m = types.ModuleType("rich.progress")
                for attr in (
                    "Progress",
                    "BarColumn",
                    "TextColumn",
                    "TimeElapsedColumn",
                    "TimeRemainingColumn",
                ):
                    setattr(m, attr, type(attr, (), {}))
                if "rich" in sys.modules:
                    sys.modules["rich"].progress = m
            else:
                class _ModStub(types.ModuleType):
                    def __getattr__(self, attr):
                        if attr.startswith("__") and attr.endswith("__"):
                            raise AttributeError(attr)
                        return lambda *a, **k: (lambda fn: fn) if attr in ("jit", "autotune") else None

                m = _ModStub(name)
                m.__file__ = __file__
                if name == "triton":
                    import torch.utils._triton as _torch_triton
                    _torch_triton.has_triton_package = lambda: False
                if name == "marisa_trie":
                    class _Trie:
                        def __init__(self, keys=()):
                            self._keys = list(keys)

                        def keys(self, prefix=""):
                            return [k for k in self._keys if k.startswith(prefix)]

                    m.Trie = _Trie
            sys.modules[name] = m
            restores.append((name, old_m))
            if "." in name and name != "rich.progress":
                parent, child = name.rsplit(".", 1)
                if parent in sys.modules:
                    setattr(sys.modules[parent], child, m)
    return restores, old_path, old_backend


@pytest.fixture(scope="module", autouse=True)
def _exl3_env():
    restores, old_path, old_backend = _install_stubs()
    try:
        yield
    finally:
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


def _mini_params_dict(
    *,
    pattern: str = MINI_PATTERN,
    dim: int = 128,
    hidden_dim: int = 256,
    n_heads: int = 2,
    n_kv_heads: int = 1,
    head_dim: int = 64,
    vocab_size: int = 256,
    num_experts: int = 6,
    num_experts_per_tok: int = 2,
    expert_hidden_dim: int = 128,
    expert_latent_dim: int = 128,
    gdp_heads: int = 2,
    gdp_qk_dim: int = 64,
    gdp_v_dim: int = 64,
    num_householder: int = 3,
    dsa_topk: int = 4,
    dsa_n_heads: int = 2,
    dsa_head_dim: int = 64,
    include_mtp: bool = True,
) -> dict:
    sharing = ",".join("full" if ch == "*" else "off" for ch in pattern)
    return {
        "dim": dim,
        "n_layers": len(pattern),
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": 4096,
        "nope": "nope",
        "dsa": {
            "topk": dsa_topk,
            "n_heads": dsa_n_heads,
            "head_dim": dsa_head_dim,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "routed_scale": 3.16,
            "expert_hidden_dim": expert_hidden_dim,
            "num_shared_experts": 1,
            "expert_latent_dim": expert_latent_dim,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "mtp": (
            {
                "n_layers": 1,
                "depth": 3,
                "norm_strategy": "megatron",
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "topk": dsa_topk,
                    "n_heads": dsa_n_heads,
                    "head_dim": dsa_head_dim,
                    "rope_head_dim": 0,
                    "match_nope": True,
                    "norm_eps": 1e-6,
                    "fp8_indexer": True,
                    "fp8_kv_cache": False,
                },
            }
            if include_mtp
            else None
        ),
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": gdp_heads,
            "n_v_heads": gdp_heads,
            "qk_head_dim": gdp_qk_dim,
            "v_head_dim": gdp_v_dim,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": num_householder,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
        "quantization": {
            "qformat_weight": "fp8_e4m3",
            "block_size_out": 1,
            "block_size_in": 32,
            "use_ue8m0_for_qscales": True,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def _write_mini_tekken(directory: Path, vocab_size: int = 256) -> None:
    special = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
    ]
    num_special = len(special)
    vocab = []
    # Single-byte tokens first so any ASCII text tokenizes cleanly
    byte_count = min(vocab_size - num_special, 256)
    for r in range(byte_count):
        vocab.append(
            {
                "rank": r,
                "token_bytes": base64.b64encode(bytes([r])).decode("ascii"),
                "token_str": chr(r) if 32 <= r < 127 else f"<0x{r:02x}>",
            }
        )
    tekken = {
        "config": {
            "pattern": r"\S+|\s+",
            "num_vocab_tokens": vocab_size,
            "default_vocab_size": vocab_size,
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "special_tokens": special,
        "vocab": vocab,
    }
    (directory / "tekken.json").write_text(json.dumps(tekken, indent=2), encoding="utf-8")


def _make_qscale_weight(w_bf16: torch.Tensor) -> torch.Tensor:
    rows, cols = w_bf16.shape
    blocks = w_bf16.float().view(rows, cols // 32, 32).abs().amax(dim=-1) / 448.0
    # Round up to power of 2 in FP32
    exp = torch.ceil(torch.log2(torch.clamp(blocks, min=2.0 ** -20)))
    return torch.exp2(exp).to(torch.float32).contiguous()


def _build_synthetic_mistral5_checkpoint(
    directory: Path,
    params: dict,
    *,
    seed: int = 123,
    split_two_shards: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """合成ミニ Mistral 5 チェックポイント（`params.json` + `consolidated.safetensors.index.json` + MXFP4 + `qscale_weight` + `LICENSE.md`）を生成する。"""
    from exllamav3.loader.mxfp4 import dequantize_mxfp4_matrix, quantize_mxfp4_matrix
    from exllamav3.architecture.mistral5 import parse_mistral5_physical_blocks

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (directory / "LICENSE.md").write_text(SAMPLE_LICENSE_MD, encoding="utf-8")
    _write_mini_tekken(directory, vocab_size=params["vocab_size"])

    gen = torch.Generator(device="cpu").manual_seed(seed)
    dim = params["dim"]
    hidden_dim = params["hidden_dim"]
    n_heads = params["n_heads"]
    n_kv_heads = params["n_kv_heads"]
    head_dim = params["head_dim"]
    vocab = params["vocab_size"]
    num_streams = params["residual"]["wide_residual"]["num_residuals"]

    gdp = params["gdp"]
    gdp_qk = gdp["n_qk_heads"]
    gdp_v = gdp["n_v_heads"]
    gdp_qk_d = gdp["qk_head_dim"]
    gdp_v_d = gdp["v_head_dim"]
    n_h = gdp["num_householder"]
    conv_k = gdp["conv_kernel_size"]

    dsa = params["dsa"]
    idx_h = dsa["n_heads"]
    idx_d = dsa["head_dim"]

    moe = params["moe"]
    n_exp = moe["num_experts"]
    exp_h = moe["expert_hidden_dim"]
    ld = moe["expert_latent_dim"]
    n_shared = moe["num_shared_experts"]

    # Representable in both FP16 and BF16 cleanly
    def rand_bf16(shape, scale=0.05):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

    def rand_norm(size):
        return (1.0 + torch.randn((size,), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    def rand_f32(shape, scale=0.2):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).contiguous()

    disk_tensors: dict[str, torch.Tensor] = {}
    ref_weights: dict[str, torch.Tensor] = {}

    def put_bf16(name: str, tensor: torch.Tensor, *, with_qscale: bool = False):
        disk_tensors[name] = tensor.contiguous()
        ref_weights[name] = tensor.to(torch.float32)
        if with_qscale:
            qname = name[:-len(".weight")] + ".qscale_weight"
            disk_tensors[qname] = _make_qscale_weight(tensor)

    def put_mxfp4(prefix: str, weight_f32: torch.Tensor):
        codes, scales = quantize_mxfp4_matrix(weight_f32)
        disk_tensors[f"{prefix}.weight"] = codes
        disk_tensors[f"{prefix}.weight_scale"] = scales
        ref_weights[f"{prefix}.weight"] = dequantize_mxfp4_matrix(codes, scales, out_dtype=torch.float32)

    put_bf16("tok_embeddings.weight", rand_bf16((vocab, dim), 0.1))
    put_bf16("norm.weight", rand_norm(dim))
    put_bf16("output.weight", rand_bf16((vocab, dim), 0.05))
    w_ro = rand_f32((num_streams,), 0.3)
    disk_tensors["wide_residual_readout.read_logit"] = w_ro
    ref_weights["wide_residual_readout.read_logit"] = w_ro

    specs = parse_mistral5_physical_blocks(
        params["hybrid_layer_pattern"],
        shortcut_moe_pos1=moe["shortcut_moe_pos1"],
        dsa_sharing=dsa["sharing"],
        has_dsa=True,
    )

    def populate_dsa(prefix: str):
        put_bf16(f"{prefix}.wq.weight", rand_bf16((n_heads * head_dim, dim)), with_qscale=True)
        put_bf16(f"{prefix}.wk.weight", rand_bf16((n_kv_heads * head_dim, dim)), with_qscale=True)
        put_bf16(f"{prefix}.wv.weight", rand_bf16((n_kv_heads * head_dim, dim)), with_qscale=True)
        put_bf16(f"{prefix}.wo.weight", rand_bf16((dim, n_heads * head_dim)), with_qscale=True)
        put_bf16(f"{prefix}.indexer.q_input_norm.weight", rand_norm(dim))
        put_bf16(f"{prefix}.indexer.q_input_norm.bias", rand_bf16((dim,), 0.01))
        put_bf16(f"{prefix}.indexer.wq_b.weight", rand_bf16((idx_h * idx_d, dim)), with_qscale=True)
        put_bf16(f"{prefix}.indexer.wk.weight", rand_bf16((idx_d, dim)))
        put_bf16(f"{prefix}.indexer.k_norm.weight", rand_norm(idx_d))
        put_bf16(f"{prefix}.indexer.k_norm.bias", rand_bf16((idx_d,), 0.01))
        put_bf16(f"{prefix}.indexer.weights_proj.weight", rand_bf16((idx_h, dim)))

    def populate_moe(prefix: str, *, with_shortcut: bool, wide_res: bool):
        if with_shortcut:
            if wide_res:
                sl = rand_f32((num_streams,), 0.2)
                disk_tensors[f"{prefix}.shortcut_moe_reader.read_logit"] = sl
                ref_weights[f"{prefix}.shortcut_moe_reader.read_logit"] = sl
            put_bf16(f"{prefix}.shortcut_moe_pre_norm.weight", rand_norm(dim))
        put_bf16(f"{prefix}.gate.weight", rand_bf16((n_exp, dim), 0.1))
        rb = rand_f32((n_exp,), 0.1)
        disk_tensors[f"{prefix}.router_biases"] = rb
        ref_weights[f"{prefix}.router_biases"] = rb
        put_bf16(f"{prefix}.routed_expert_down_proj.weight", rand_bf16((ld, dim)))
        put_bf16(f"{prefix}.routed_expert_norm.weight", rand_norm(ld))
        put_bf16(f"{prefix}.routed_expert_up_proj.weight", rand_bf16((dim, ld)))
        for eid in range(n_exp):
            put_mxfp4(f"{prefix}.experts.{eid}.w1", torch.randn((exp_h, ld), generator=gen) * 0.08)
            put_mxfp4(f"{prefix}.experts.{eid}.w2", torch.randn((ld, exp_h), generator=gen) * 0.08)
        put_bf16(
            f"{prefix}.shared_experts.w1.weight",
            rand_bf16((exp_h * n_shared, dim)),
            with_qscale=True,
        )
        put_bf16(
            f"{prefix}.shared_experts.w2.weight",
            rand_bf16((dim, exp_h * n_shared)),
            with_qscale=True,
        )

    for spec in specs:
        p = f"layers.{spec.sublayer_idx}"
        if spec.mixer is not None:
            for sub in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
                v = rand_f32((num_streams,), 0.2)
                disk_tensors[f"{p}.attention_connection.{sub}"] = v
                ref_weights[f"{p}.attention_connection.{sub}"] = v
            put_bf16(f"{p}.attention_norm.weight", rand_norm(dim))
            if spec.mixer == "gdp":
                q_dim = gdp_qk * gdp_qk_d
                k_dim = gdp_qk * n_h * gdp_qk_d
                v_dim = gdp_v * n_h * gdp_v_d
                o_dim = gdp_v * gdp_v_d
                put_bf16(f"{p}.attention.wq.weight", rand_bf16((q_dim, dim)))
                put_bf16(f"{p}.attention.wk.weight", rand_bf16((k_dim, dim)))
                put_bf16(f"{p}.attention.wv.weight", rand_bf16((v_dim, dim)))
                put_bf16(f"{p}.attention.wo_gate.weight", rand_bf16((o_dim, dim)))
                put_bf16(f"{p}.attention.wo.weight", rand_bf16((dim, o_dim)))
                put_bf16(f"{p}.attention.w_decay.weight", rand_bf16((gdp_v, dim)))
                put_bf16(f"{p}.attention.w_beta.weight", rand_bf16((gdp_v * n_h, dim)))
                put_bf16(f"{p}.attention.q_conv1d.weight", rand_bf16((q_dim, 1, conv_k), 0.1))
                put_bf16(f"{p}.attention.k_conv1d.weight", rand_bf16((k_dim, 1, conv_k), 0.1))
                put_bf16(f"{p}.attention.v_conv1d.weight", rand_bf16((v_dim, 1, conv_k), 0.1))
                a_log = rand_f32((gdp_v,), 0.2)
                dt_bias = rand_f32((gdp_v,), 0.2)
                disk_tensors[f"{p}.attention.decay.A_log"] = a_log
                ref_weights[f"{p}.attention.decay.A_log"] = a_log
                disk_tensors[f"{p}.attention.decay.dt_bias"] = dt_bias
                ref_weights[f"{p}.attention.decay.dt_bias"] = dt_bias
                put_bf16(f"{p}.attention.o_norm.weight", rand_norm(o_dim))
            else:
                populate_dsa(f"{p}.attention")

        if spec.ffn is not None:
            for sub in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
                v = rand_f32((num_streams,), 0.2)
                disk_tensors[f"{p}.ffn_connection.{sub}"] = v
                ref_weights[f"{p}.ffn_connection.{sub}"] = v
            put_bf16(f"{p}.ffn_norm.weight", rand_norm(dim))
            if spec.ffn == "dense":
                put_bf16(f"{p}.ffn.ffn.w1.weight", rand_bf16((hidden_dim, dim)), with_qscale=True)
                put_bf16(f"{p}.ffn.ffn.w2.weight", rand_bf16((dim, hidden_dim)), with_qscale=True)
            else:
                populate_moe(p, with_shortcut=spec.shortcut_moe, wide_res=True)

    if params.get("mtp"):
        put_bf16("mtp_norm_e.weight", rand_norm(dim))
        put_bf16("mtp_norm_h.weight", rand_norm(dim))
        put_bf16("mtp_linear.weight", rand_bf16((dim, 2 * dim)), with_qscale=True)
        put_bf16("mtp_norm.weight", rand_norm(dim))
        mp = "mtp_layers.0"
        put_bf16(f"{mp}.attention_norm.weight", rand_norm(dim))
        populate_dsa(f"{mp}.attention")
        put_bf16(f"{mp}.ffn_norm.weight", rand_norm(dim))
        populate_moe(mp, with_shortcut=True, wide_res=False)

    # Save across 2 consolidated shards + consolidated.safetensors.index.json
    keys = sorted(disk_tensors.keys())
    if split_two_shards:
        mid = len(keys) // 2
        shard_maps = [
            ("consolidated-00001-of-00002.safetensors", {k: disk_tensors[k] for k in keys[:mid]}),
            ("consolidated-00002-of-00002.safetensors", {k: disk_tensors[k] for k in keys[mid:]}),
        ]
    else:
        shard_maps = [("consolidated-00001-of-00001.safetensors", disk_tensors)]

    weight_map = {}
    total_size = 0
    for sname, sdict in shard_maps:
        save_file(sdict, str(directory / sname))
        for k, t in sdict.items():
            weight_map[k] = sname
            total_size += t.numel() * t.element_size()

    (directory / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return disk_tensors, ref_weights


def _independent_mistral5_reference_forward(
    input_ids: torch.Tensor,
    params: dict,
    ref_weights: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """公式 Mistral 5 vLLM 数式に 100% 準拠した独立 PyTorch FP32 参照順伝播。"""
    from exllamav3.architecture.mistral5 import parse_mistral5_physical_blocks

    dim = params["dim"]
    eps = float(params["norm_eps"])
    clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    num_streams = params["residual"]["wide_residual"]["num_residuals"]
    max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
    n_heads = params["n_heads"]
    n_kv_heads = params["n_kv_heads"]
    head_dim = params["head_dim"]
    gdp = params["gdp"]
    dsa = params["dsa"]
    moe = params["moe"]

    def rmsnorm(x, w, e=eps):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + e) * w

    def c_relu2(x):
        return torch.relu(clamp_scale * torch.tanh(x / clamp_scale)).square()

    def lin(x, key):
        return F.linear(x, ref_weights[key])

    def wr_read(streams, key):
        s = streams.view(*streams.shape[:-1], num_streams, dim)
        return torch.einsum("s,...sd->...d", torch.sigmoid(ref_weights[key]), s)

    def wr_write(streams, update, prefix):
        s = streams.view(*streams.shape[:-1], num_streams, dim)
        w = (2.0 * torch.sigmoid(ref_weights[f"{prefix}.writer.write_logit"])).view(1, 1, num_streams, 1)
        ret = (1.0 - max_forget * torch.sigmoid(-ref_weights[f"{prefix}.writer.discount.retention_logit"])).view(
            1, 1, num_streams, 1
        )
        return (s * ret + update.unsqueeze(-2) * w).reshape(*streams.shape)

    def run_gdp(x, prefix):
        b, t, _ = x.shape
        q = lin(x, f"{prefix}.wq.weight")
        k = lin(x, f"{prefix}.wk.weight")
        v = lin(x, f"{prefix}.wv.weight")
        gate = lin(x, f"{prefix}.wo_gate.weight")
        dec = lin(x, f"{prefix}.w_decay.weight")
        bet = lin(x, f"{prefix}.w_beta.weight")

        def c1d(u, wkey):
            w = ref_weights[wkey]
            kw = w.shape[-1]
            ut = F.pad(u.transpose(1, 2), (kw - 1, 0))
            return F.silu(F.conv1d(ut, w, groups=u.shape[-1]).transpose(1, 2))

        q = c1d(q, f"{prefix}.q_conv1d.weight")
        k = c1d(k, f"{prefix}.k_conv1d.weight")
        v = c1d(v, f"{prefix}.v_conv1d.weight")

        nqk, nv = gdp["n_qk_heads"], gdp["n_v_heads"]
        dqk, dv = gdp["qk_head_dim"], gdp["v_head_dim"]
        nh = gdp["num_householder"]

        q = q.view(b, t, nqk, dqk)
        k = k.view(b, t, nqk, nh, dqk)
        v = v.view(b, t, nv, nh, dv)
        beta = torch.sigmoid(bet).view(b, t, nv, nh)
        g = -torch.exp(ref_weights[f"{prefix}.decay.A_log"]) * F.softplus(
            dec + ref_weights[f"{prefix}.decay.dt_bias"]
        )

        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (dqk ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

        S = torch.zeros((b, nv, dqk, dv), dtype=torch.float32)
        y = torch.zeros((b, t, nv, dv), dtype=torch.float32)
        for ti in range(t):
            S = S * torch.exp(g[:, ti]).unsqueeze(-1).unsqueeze(-1)
            for ui in range(nh):
                ku = k[:, ti, :, ui, :]
                vu = v[:, ti, :, ui, :]
                bu = beta[:, ti, :, ui].unsqueeze(-1)
                pred = (S * ku.unsqueeze(-1)).sum(dim=-2)
                S = S + ku.unsqueeze(-1) * (bu * (vu - pred)).unsqueeze(-2)
            y[:, ti] = (S * q[:, ti].unsqueeze(-1)).sum(dim=-2)

        gh = gate.view(b, t, nv, dv)
        h = y * F.silu(gh)
        h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
        h = (h * ref_weights[f"{prefix}.o_norm.weight"].view(1, 1, nv, dv)).reshape(b, t, nv * dv)
        return lin(h, f"{prefix}.wo.weight")

    def run_dsa(x, prefix, has_indexer: bool):
        b, t, _ = x.shape
        q = lin(x, f"{prefix}.wq.weight").view(b, t, n_heads, head_dim)
        k = lin(x, f"{prefix}.wk.weight").view(b, t, n_kv_heads, head_dim)
        v = lin(x, f"{prefix}.wv.weight").view(b, t, n_kv_heads, head_dim)
        causal = torch.tril(torch.ones((t, t), dtype=torch.bool))
        if has_indexer and t > dsa["topk"]:
            ih, idim = dsa["n_heads"], dsa["head_dim"]
            ieps = float(dsa["norm_eps"])
            qin = F.layer_norm(
                x, (dim,),
                ref_weights[f"{prefix}.indexer.q_input_norm.weight"],
                ref_weights[f"{prefix}.indexer.q_input_norm.bias"],
                ieps,
            )
            qi = lin(qin, f"{prefix}.indexer.wq_b.weight").view(b, t, ih, idim)
            ki = F.layer_norm(
                lin(x, f"{prefix}.indexer.wk.weight"),
                (idim,),
                ref_weights[f"{prefix}.indexer.k_norm.weight"],
                ref_weights[f"{prefix}.indexer.k_norm.bias"],
                ieps,
            )
            wi = lin(x, f"{prefix}.indexer.weights_proj.weight") * (idim ** -0.5) * (ih ** -0.5)
            sc = (F.relu(torch.einsum("bthd,bsd->bths", qi, ki)) * wi.unsqueeze(-1)).sum(dim=2)
            sc = sc.masked_fill(~causal.unsqueeze(0), float("-inf"))
            idx = torch.topk(sc, k=dsa["topk"], dim=-1, sorted=False).indices
            mask = torch.zeros((b, t, t), dtype=torch.bool).scatter_(-1, idx, True) & causal.unsqueeze(0)
        else:
            mask = causal.unsqueeze(0).expand(b, -1, -1)
        rep = n_heads // n_kv_heads
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)
        att = torch.einsum("bthd,bshd->bhts", q, k) * (head_dim ** -0.5)
        att = att.masked_fill(~mask.unsqueeze(1), float("-inf"))
        out = torch.einsum("bhts,bshd->bthd", F.softmax(att, dim=-1), v).reshape(b, t, n_heads * head_dim)
        return lin(out, f"{prefix}.wo.weight")

    def run_moe(ffn_in, shortcut_in, prefix):
        logits = lin(shortcut_in, f"{prefix}.gate.weight")
        scores = torch.sigmoid(logits)
        keys = scores + ref_weights[f"{prefix}.router_biases"]
        topk_ids = torch.topk(keys, k=moe["num_experts_per_tok"], dim=-1).indices
        topk_w = scores.gather(-1, topk_ids)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * float(moe["routed_scale"])

        lat = lin(shortcut_in, f"{prefix}.routed_expert_down_proj.weight")
        b, t, ld_ = lat.shape
        acc = torch.zeros_like(lat)
        for bi in range(b):
            for ti in range(t):
                for ki in range(moe["num_experts_per_tok"]):
                    eid = int(topk_ids[bi, ti, ki].item())
                    w = topk_w[bi, ti, ki]
                    h = c_relu2(lin(lat[bi, ti], f"{prefix}.experts.{eid}.w1.weight"))
                    acc[bi, ti] += w * lin(h, f"{prefix}.experts.{eid}.w2.weight")
        acc = rmsnorm(acc, ref_weights[f"{prefix}.routed_expert_norm.weight"])
        routed_out = lin(acc, f"{prefix}.routed_expert_up_proj.weight")
        shared_out = lin(
            c_relu2(lin(ffn_in, f"{prefix}.shared_experts.w1.weight")),
            f"{prefix}.shared_experts.w2.weight",
        )
        return routed_out + shared_out

    emb = F.embedding(input_ids, ref_weights["tok_embeddings.weight"])
    streams = emb.repeat(1, 1, num_streams)
    specs = parse_mistral5_physical_blocks(
        params["hybrid_layer_pattern"],
        shortcut_moe_pos1=moe["shortcut_moe_pos1"],
        dsa_sharing=dsa["sharing"],
        has_dsa=True,
    )
    for spec in specs:
        p = f"layers.{spec.sublayer_idx}"
        shortcut_in = None
        if spec.ffn == "moe" and spec.shortcut_moe:
            shortcut_in = rmsnorm(
                wr_read(streams, f"{p}.shortcut_moe_reader.read_logit"),
                ref_weights[f"{p}.shortcut_moe_pre_norm.weight"],
            )
        if spec.mixer is not None:
            m_in = rmsnorm(
                wr_read(streams, f"{p}.attention_connection.reader.read_logit"),
                ref_weights[f"{p}.attention_norm.weight"],
            )
            m_out = (
                run_gdp(m_in, f"{p}.attention")
                if spec.mixer == "gdp"
                else run_dsa(m_in, f"{p}.attention", spec.has_indexer)
            )
            streams = wr_write(streams, m_out, f"{p}.attention_connection")
        if spec.ffn == "dense":
            f_in = rmsnorm(
                wr_read(streams, f"{p}.ffn_connection.reader.read_logit"),
                ref_weights[f"{p}.ffn_norm.weight"],
            )
            f_out = lin(c_relu2(lin(f_in, f"{p}.ffn.ffn.w1.weight")), f"{p}.ffn.ffn.w2.weight")
            streams = wr_write(streams, f_out, f"{p}.ffn_connection")
        elif spec.ffn == "moe":
            f_in = rmsnorm(
                wr_read(streams, f"{p}.ffn_connection.reader.read_logit"),
                ref_weights[f"{p}.ffn_norm.weight"],
            )
            f_out = run_moe(f_in, shortcut_in if shortcut_in is not None else f_in, p)
            streams = wr_write(streams, f_out, f"{p}.ffn_connection")

    final_h = rmsnorm(wr_read(streams, "wide_residual_readout.read_logit"), ref_weights["norm.weight"])
    logits = lin(final_h, "output.weight")
    return logits, final_h


# ---------------------------------------------------------------------------
# 1. MXFP4 Bit-Exactness Tests (including C++ mxfp4.cpp cross-check)
# ---------------------------------------------------------------------------

def test_mxfp4_bit_exact_values_and_cpp_parity(tmp_path):
    from exllamav3.loader.mxfp4 import (
        MXFP4_E8M0_NAN_BYTE,
        MXFP4_FOLD_EXACT_MAX_DISTANCE,
        dequantize_mxfp4_matrix,
        e2m1_decode_f32,
        e2m1_encode_u8,
        e8m0_decode_f32,
        e8m0_scale_byte,
        mxfp4_row_scale_spread,
        quantize_mxfp4_matrix,
    )

    # All 16 E2M1 codes including -0.0 (code 8)
    all_codes = torch.arange(16, dtype=torch.uint8)
    dec = e2m1_decode_f32(all_codes)
    expected_vals = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]
    for i, ev in enumerate(expected_vals):
        got_bits = struct.unpack("<I", struct.pack("<f", float(dec[i].item())))[0]
        exp_bits = struct.unpack("<I", struct.pack("<f", ev))[0]
        assert got_bits == exp_bits, f"code {i}: got {got_bits:#x} != exp {exp_bits:#x}"

    # All 256 UE8M0 bytes (0 -> 2^-127, 1..254 -> 2^(b-127), 255 -> qNaN 0x7FC00000)
    all_bytes = torch.arange(256, dtype=torch.uint8)
    s_dec = e8m0_decode_f32(all_bytes)
    s_bits = s_dec.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    assert int(s_bits[0].item()) == 0x00400000
    assert int(s_bits[127].item()) == 0x3F800000  # 1.0f
    assert int(s_bits[254].item()) == (254 << 23)
    assert int(s_bits[MXFP4_E8M0_NAN_BYTE].item()) == 0x7FC00000
    assert torch.isnan(s_dec[255]).item()

    # Special values: 0, -0, negative, inf, -inf, NaN, large/small scale range
    special = torch.tensor(
        [0.0, -0.0, 0.25, -0.25, 0.5, -0.5, 1.25, -1.25, 5.9, -6.0, 100.0, -100.0, float("inf"), float("-inf")],
        dtype=torch.float32,
    )
    enc = e2m1_encode_u8(special)
    assert int(enc[-2].item()) == 0x07  # +inf -> +6.0 (code 7)
    assert int(enc[-1].item()) == 0x0F  # -inf -> -6.0 (code 15)
    assert int(e8m0_scale_byte(torch.tensor([0.0])).item()) == 1
    assert int(e8m0_scale_byte(torch.tensor([float("nan")])).item()) == 255

    # Matrix pack / unpack + row scale spread
    gen = torch.Generator().manual_seed(7)
    src = torch.randn((8, 96), generator=gen, dtype=torch.float32)
    src[0, :32] = 0.0  # all-zero block
    src[1, :32] *= 1e-4
    src[1, 32:64] *= 1e2  # wide row spread
    src[2, 0] = float("nan")
    codes, scales = quantize_mxfp4_matrix(src)
    assert codes.shape == (8, 48) and codes.dtype == torch.uint8
    assert scales.shape == (8, 3) and scales.dtype == torch.uint8
    deq = dequantize_mxfp4_matrix(codes, scales, out_dtype=torch.float32)
    assert deq.shape == (8, 96)
    assert torch.equal(deq[0, :32], torch.zeros(32))
    spread = mxfp4_row_scale_spread(scales)
    assert int(spread[1].item()) > MXFP4_FOLD_EXACT_MAX_DISTANCE
    # Re-quantizing an exact dequantized matrix must round-trip losslessly (except -0 vs +0)
    codes2, scales2 = quantize_mxfp4_matrix(deq)
    deq2 = dequantize_mxfp4_matrix(codes2, scales2, out_dtype=torch.float32)
    assert torch.equal(deq, deq2)

    # Bit-for-bit verification directly against C++ src/shelf/quantization/mxfp4/mxfp4.cpp
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is not None:
        probe_cpp = tmp_path / "probe_mxfp4.cpp"
        probe_bin = tmp_path / "probe_mxfp4"
        probe_cpp.write_text(
            """
#include <shelf/quantization/mxfp4/mxfp4.h>
#include <cstdint>
#include <cstdio>
#include <vector>
int main(int argc, char** argv) {
    using namespace shelf::quantization::mxfp4;
    FILE* fin = std::fopen(argv[1], "rb");
    uint64_t n = 0, k = 0;
    std::fread(&n, sizeof(n), 1, fin);
    std::fread(&k, sizeof(k), 1, fin);
    std::vector<float> src(n * k);
    std::fread(src.data(), sizeof(float), n * k, fin);
    std::fclose(fin);

    std::vector<uint8_t> codes(n * (k / 2));
    std::vector<uint8_t> scales(n * (k / 32));
    quantize_mxfp4_matrix(src.data(), k, n, k, k, codes.data(), scales.data());
    std::vector<float> dst(n * k);
    dequantize_mxfp4_matrix(codes.data(), scales.data(), n, k, dst.data());

    // Also dump all 256 e8m0_decode_f32 and 16 e2m1_decode_f32 bits
    std::vector<float> e8m0_lut(256), e2m1_lut(16);
    for (int i = 0; i < 256; ++i) e8m0_lut[i] = e8m0_decode_f32(static_cast<uint8_t>(i));
    for (int i = 0; i < 16; ++i) e2m1_lut[i] = e2m1_decode_f32(static_cast<uint8_t>(i));

    FILE* fout = std::fopen(argv[2], "wb");
    std::fwrite(codes.data(), 1, codes.size(), fout);
    std::fwrite(scales.data(), 1, scales.size(), fout);
    std::fwrite(dst.data(), sizeof(float), dst.size(), fout);
    std::fwrite(e8m0_lut.data(), sizeof(float), 256, fout);
    std::fwrite(e2m1_lut.data(), sizeof(float), 16, fout);
    std::fclose(fout);
    return 0;
}
""",
            encoding="utf-8",
        )
        subprocess.run(
            [
                cxx,
                "-O2",
                "-std=c++20",
                f"-I{ROOT / 'include'}",
                str(probe_cpp),
                str(ROOT / "src/shelf/quantization/mxfp4/mxfp4.cpp"),
                "-o",
                str(probe_bin),
            ],
            check=True,
        )
        in_bin = tmp_path / "in.bin"
        out_bin = tmp_path / "out.bin"
        n, k = src.shape
        with in_bin.open("wb") as f:
            f.write(struct.pack("<QQ", n, k))
            f.write(src.numpy().astype("<f4").tobytes())
        subprocess.run([str(probe_bin), str(in_bin), str(out_bin)], check=True)
        raw = out_bin.read_bytes()
        off = 0
        cpp_codes = np.frombuffer(raw[off : off + n * (k // 2)], dtype=np.uint8).reshape(n, k // 2)
        off += n * (k // 2)
        cpp_scales = np.frombuffer(raw[off : off + n * (k // 32)], dtype=np.uint8).reshape(n, k // 32)
        off += n * (k // 32)
        cpp_dst = np.frombuffer(raw[off : off + n * k * 4], dtype="<u4").reshape(n, k)
        off += n * k * 4
        cpp_e8m0 = np.frombuffer(raw[off : off + 256 * 4], dtype="<u4")
        off += 256 * 4
        cpp_e2m1 = np.frombuffer(raw[off : off + 16 * 4], dtype="<u4")

        assert np.array_equal(codes.numpy(), cpp_codes)
        assert np.array_equal(scales.numpy(), cpp_scales)
        assert np.array_equal(deq.numpy().view(np.uint32), cpp_dst)
        assert np.array_equal(s_dec.numpy().view(np.uint32), cpp_e8m0)
        assert np.array_equal(dec.numpy().view(np.uint32), cpp_e2m1)


# ---------------------------------------------------------------------------
# 2. Hybrid Layer Pattern + Synthetic Mini Checkpoint & Forward Parity
# ---------------------------------------------------------------------------

def test_real_72_layer_pattern_builds_44_physical_blocks():
    from exllamav3.architecture.mistral5 import parse_mistral5_physical_blocks

    sharing = ",".join("full" if ch == "*" else "off" for ch in REAL_72_PATTERN)
    blocks = parse_mistral5_physical_blocks(
        REAL_72_PATTERN,
        shortcut_moe_pos1=True,
        dsa_sharing=sharing,
        has_dsa=True,
    )
    assert len(blocks) == 44
    gdp_only = [b.sublayer_idx for b in blocks if b.block_kind == "gdp"]
    dense_only = [b.sublayer_idx for b in blocks if b.block_kind == "dense"]
    dsa_moe = [b.sublayer_idx for b in blocks if b.block_kind == "dsa_moe"]
    gdp_moe = [b.sublayer_idx for b in blocks if b.block_kind == "gdp_moe"]

    assert gdp_only == [0, 2, 4, 11, 20, 29, 38, 47, 56, 63, 68, 70]
    assert dense_only == [1, 3, 69, 71]
    assert dsa_moe == [5, 12, 21, 30, 39, 48, 57, 64]
    assert gdp_moe == [7, 9, 14, 16, 18, 23, 25, 27, 32, 34, 36, 41, 43, 45, 50, 52, 54, 59, 61, 66]
    assert all(b.has_indexer for b in blocks if b.block_kind == "dsa_moe")


def test_synthetic_mini_mxfp4_load_forward_parity_and_shared_hessian(tmp_path):
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.loader.mxfp4 import MXFP4TensorLoader
    from exllamav3.conversion.convert_model import group_quant_linears
    from exllamav3.architecture.mistral5 import Mistral5Config, Mistral5Model, Mistral5MTPModel, build_mistral5_q_strategy

    ckpt_dir = tmp_path / "mini_mistral5"
    params = _mini_params_dict(pattern=MINI_PATTERN, dsa_topk=4, include_mtp=True)
    _, ref_weights = _build_synthetic_mistral5_checkpoint(ckpt_dir, params, seed=42)

    # Auto-detect from params.json (no config.json) + consolidated.safetensors.index.json
    config = Config.from_directory(str(ckpt_dir), load_method="python")
    assert isinstance(config, Mistral5Config)
    assert config.num_hidden_layers == 7  # M, -, M, *E, ME, M, -
    assert config.has_mtp is True

    # Verify MXFP4TensorLoader streaming batch decode matches reference bit-for-bit
    loader = MXFP4TensorLoader(config.stc)
    assert loader.is_mxfp4_pair("layers.3.experts.0.w1")
    assert not loader.is_mxfp4_pair("layers.3.shared_experts.w1")
    assert loader.has_qscale_weight("layers.3.shared_experts.w1")
    batches = list(loader.iter_expert_batches("layers.3", params["moe"]["num_experts"], "w1", batch_size=2, out_dtype=torch.float32))
    assert len(batches) == 3
    for ids, stacked in batches:
        for bi, eid in enumerate(ids):
            assert torch.equal(stacked[bi], ref_weights[f"layers.3.experts.{eid}.w1.weight"])

    model = Model.from_config(config)
    mtp_model = Model.from_config(config, component="mtp")
    assert isinstance(model, Mistral5Model)
    assert isinstance(mtp_model, Mistral5MTPModel)

    # Load all modules on CPU and verify exact forward parity (seqlen=8 > dsa_topk=4 exercises DSA top-k!)
    input_ids = torch.tensor([[1, 10, 42, 77, 100, 128, 200, 5]], dtype=torch.long)
    capture_H: dict = {}
    x = input_ids
    for m in model.modules:
        m.load(torch.device("cpu"))
        params_fwd = {"capture": capture_H, "input_ids": input_ids}
        x = m.forward(x, params_fwd)
        m.unload()

    ref_logits, ref_final_h = _independent_mistral5_reference_forward(input_ids, params, ref_weights)
    max_abs = float((x.float() - ref_logits.float()).abs().max().item())
    assert max_abs < 1e-5, f"Mistral 5 forward mismatch vs reference: max_abs={max_abs}"

    # Verify shared Hessian capture for routed experts w1 (single latent_dim x latent_dim H shared by all experts)
    assert "layers.3.moe.latent" in capture_H
    assert "layers.5.moe.latent" in capture_H
    h_lat = capture_H["layers.3.moe.latent"]
    assert tuple(h_lat["H"].shape) == (params["moe"]["expert_latent_dim"], params["moe"]["expert_latent_dim"])
    assert h_lat["count"] == input_ids.numel()
    assert int(h_lat["inf_nan"][0].item()) == 0 and int(h_lat["inf_nan"][1].item()) == 0

    # Verify group_quant_linears batches all routed expert w1 matrices into a single shared-Hessian group
    strategy, _ = build_mistral5_q_strategy(model, mtp_model, config, bpw=3.25)
    moe_block = model.find_module("layers.3")
    from exllamav3.modules import Linear
    moe_linears = [m for m in moe_block if isinstance(m, Linear) and m.qmap is not None]
    groups = group_quant_linears(moe_linears, strategy, capture_H)
    w1_groups = [g for g in groups if any(l.key.endswith(".w1") and ".experts." in l.key for l in g)]
    assert len(w1_groups) == 1
    assert len(w1_groups[0]) == params["moe"]["num_experts"]

    moe_block.load(torch.device("cpu"))
    moe = moe_block
    direct, deferred = {}, {}
    samples = torch.randn(1, 8, params["dim"], generator=torch.Generator().manual_seed(80))
    mask = torch.tensor([[1.0, 0.0, 0.5, 1.0, 0.0, 0.1, 1.0, 0.0]])
    for target, staged in ((direct, False), (deferred, True)):
        for _ in range(2):
            moe.forward(samples, {"capture": target, "defer_routed_down": staged, "token_mask": mask})
    assert any("routed_rows" in d for d in deferred.values())
    moe.materialize_down_hessians(deferred)
    from exllamav3.modules.block_sparse_mlp_routing import pool_sparse_down_hessians
    for target in (direct, deferred):
        pool_sparse_down_hessians(moe.downs, target)
    for down in moe.downs:
        lhs, rhs = direct[down.qmap], deferred[down.qmap]
        torch.testing.assert_close(lhs["H"], rhs["H"])
        assert lhs["count"] == rhs["count"]
        assert lhs["num_total"] == rhs["num_total"]
    moe_block.unload()

    # Verify MTP forward pass runs cleanly on CPU
    for m in mtp_model.modules:
        m.load(torch.device("cpu"))
    embeds = F.embedding(input_ids, ref_weights["tok_embeddings.weight"])
    mtp_out = mtp_model.forward_mtp_step(embeds, ref_final_h)
    assert tuple(mtp_out.shape) == (1, 8, params["dim"])
    assert torch.isfinite(mtp_out).all().item()
    for m in mtp_model.modules:
        m.unload()


# ---------------------------------------------------------------------------
# 3. 3.00 / 3.25 / 3.50 bpw Profile & VRAM Estimator Tests
# ---------------------------------------------------------------------------

def test_mistral5_profiles_300_325_350_and_vram_estimate(tmp_path):
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.conversion.allocation import create_q_strategy
    from exllamav3.architecture.mistral5 import (
        Mistral5Config,
        classify_mistral5_linear_role,
        estimate_mistral5_vram,
    )

    # (A) Synthetic mini strategy verification across 3.00 / 3.25 / 3.50
    ckpt_dir = tmp_path / "mini_profile"
    params = _mini_params_dict(pattern=MINI_PATTERN, include_mtp=True)
    _build_synthetic_mistral5_checkpoint(ckpt_dir, params, seed=99)
    cfg = Config.from_directory(str(ckpt_dir), load_method="python")
    model = Model.from_config(cfg)
    mtp = Model.from_config(cfg, component="mtp")

    expected_routed = {
        3.0: (3, 3),
        3.25: (3, 3.5),
        3.5: (3.5, 3.5),
    }
    avg_bpws = {}
    for target_bpw, (exp_w1, exp_w2) in expected_routed.items():
        strat, avg_bpw = create_q_strategy(model, mtp, cfg, target_bpw, head_bpw=16, mtp_bpw=4, hq=False)
        avg_bpws[target_bpw] = avg_bpw
        for key, rate in strat.items():
            role = classify_mistral5_linear_role(key)
            if role == "routed_w1":
                assert rate == exp_w1, f"{target_bpw}: {key} expected {exp_w1}, got {rate}"
            elif role == "routed_w2":
                assert rate == exp_w2, f"{target_bpw}: {key} expected {exp_w2}, got {rate}"
            elif role in ("latent", "dsa_indexer"):
                assert rate == 16, f"{key} must stay BF16 (16), got {rate}"
            elif role == "lm_head":
                assert rate == 16
            else:
                assert rate == 6, f"trunk {key} ({role}) must be protected at 6 bpw, got {rate}"
    assert avg_bpws[3.0] < avg_bpws[3.25] < avg_bpws[3.5]

    # (B) Full 95B NemoChonk geometry VRAM estimate (roadmap alignment: ~37.1 / ~39.8 / ~42.5 GiB @+MTP)
    full_dir = tmp_path / "full_95b_meta"
    full_dir.mkdir()
    real_sharing = ",".join("full" if ch == "*" else "off" for ch in REAL_72_PATTERN)
    full_params = _mini_params_dict(
        pattern=REAL_72_PATTERN,
        dim=3072,
        hidden_dim=12288,
        n_heads=16,
        n_kv_heads=1,
        head_dim=256,
        vocab_size=262144,
        num_experts=512,
        num_experts_per_tok=10,
        expert_hidden_dim=4096,
        expert_latent_dim=768,
        gdp_heads=24,
        gdp_qk_dim=128,
        gdp_v_dim=64,
        num_householder=3,
        dsa_topk=2048,
        dsa_n_heads=4,
        dsa_head_dim=128,
        include_mtp=True,
    )
    full_params["dsa"]["sharing"] = real_sharing
    (full_dir / "params.json").write_text(json.dumps(full_params), encoding="utf-8")
    full_cfg = Mistral5Config(str(full_dir), load_method="python")
    assert full_cfg.num_hidden_layers == 44

    est_300 = estimate_mistral5_vram(full_cfg, bpw=3.0, embed_quant="int8_w32", lm_head_quant="int8_w32", include_mtp=True)
    est_325 = estimate_mistral5_vram(full_cfg, bpw=3.25, embed_quant="int8_w32", lm_head_quant="int8_w32", include_mtp=True)
    est_350 = estimate_mistral5_vram(full_cfg, bpw=3.5, embed_quant="int8_w32", lm_head_quant="int8_w32", include_mtp=True)
    est_325_bf16_head = estimate_mistral5_vram(full_cfg, bpw=3.25, embed_quant="int8_w32", lm_head_quant="bf16", include_mtp=True)

    assert 36.0 <= est_300["total_gib"] <= 38.5
    assert 38.5 <= est_325["total_gib"] <= 41.2
    assert 41.2 <= est_350["total_gib"] <= 44.0
    assert est_300["total_gib"] < est_325["total_gib"] < est_350["total_gib"]
    assert est_325["fits_2x_r9700"] is True and est_350["fits_2x_r9700"] is True
    # BF16 LM Head adds ~0.70 GiB over INT8-W32 LM Head
    assert 0.65 <= (est_325_bf16_head["total_gib"] - est_325["total_gib"]) <= 0.78


# ---------------------------------------------------------------------------
# 4. End-to-End CPU Quantization Smoke + Manifest / LICENSE.md / Validator
# ---------------------------------------------------------------------------

def _make_valid_exl3_mul24_tensors(key: str, k_in: int, n_out: int, bpw: float) -> dict[str, torch.Tensor]:
    kp = ((k_in + 127) // 128) * 128
    np_ = ((n_out + 127) // 128) * 128
    kt, nt = kp // 16, np_ // 16
    words = int(round(bpw * 16))
    return {
        f"{key}.trellis": torch.zeros((kt, nt, words), dtype=torch.int16),
        f"{key}.suh": torch.ones((kp,), dtype=torch.float16),
        f"{key}.svh": torch.ones((np_,), dtype=torch.float16),
        f"{key}.mul1": torch.tensor(0x00DCD12D, dtype=torch.int32),
    }


def _run_cpu_quantize_smoke(
    in_dir: Path,
    work_dir: Path,
    out_dir: Path,
    *,
    bpw: float = 3.25,
    lm_head_quant: str = "int8_w32",
) -> None:
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.tokenizer.tokenizer import Tokenizer, TekkenTokenizer
    from exllamav3.conversion.allocation import create_q_strategy
    from exllamav3.conversion.compile import compile_model
    from exllamav3.modules import Linear
    import shelf_quantize
    from embed_int8_w32 import quantize_embed_dir, quantize_lm_head_dir

    qt_dir = work_dir / "qtensors"
    qt_dir.mkdir(parents=True, exist_ok=True)

    config = Config.from_directory(str(in_dir), load_method="python")
    model = Model.from_config(config)
    mtp_model = Model.from_config(config, component="mtp")
    tokenizer = Tokenizer.from_config(config)
    assert isinstance(tokenizer, TekkenTokenizer)

    # Verify TekkenTokenizer calibration tokenization works directly from tekken.json
    toks = tokenizer.encode("Hello Mistral 5 EXL3-INT8!", add_bos=True, add_eos=True)
    assert toks.ndim == 2 and toks.shape[0] == 1 and toks[0, 0].item() == 1 and toks[0, -1].item() == 2

    head_bits = 16 if lm_head_quant in ("int8_w32", "bf16") else 6
    strategy, final_bpw = create_q_strategy(
        model, mtp_model, config, bpw, head_bpw=head_bits, mtp_bpw=4, hq=False
    )

    # Run CPU calibration forward & emit valid EXL3 mul24 qtensors for every module
    input_ids = toks[:, :6]
    state = input_ids
    for module in model.modules:
        module.load(torch.device("cpu"))
        capture_H: dict = {}
        state = module.forward(state, {"capture": capture_H, "input_ids": input_ids})
        q_tensors: dict[str, torch.Tensor] = {}
        for m in module:
            if isinstance(m, Linear) and m.qmap is not None:
                rate = strategy[m.key]
                if rate == 16:
                    q_tensors.update(m.get_tensors())
                else:
                    q_tensors.update(_make_valid_exl3_mul24_tensors(m.key, m.in_features, m.out_features, rate))
            else:
                q_tensors.update(m.get_tensors())
        if q_tensors:
            save_file(q_tensors, str(qt_dir / f"{module.key}.safetensors"))
        module.unload()

    for module in mtp_model.modules:
        module.load(torch.device("cpu"))
        q_tensors = {}
        for m in module:
            if isinstance(m, Linear) and m.qmap is not None:
                rate = strategy[m.key]
                if rate == 16:
                    q_tensors.update(m.get_tensors())
                else:
                    q_tensors.update(_make_valid_exl3_mul24_tensors(m.key, m.in_features, m.out_features, rate))
            else:
                q_tensors.update(m.get_tensors())
        if q_tensors:
            save_file(q_tensors, str(qt_dir / f"{module.key}.safetensors"))
        module.unload()

    compile_args = {
        "in_dir": str(in_dir),
        "work_dir": str(work_dir),
        "out_dir": str(out_dir),
        "shard_size": 1024,
        "final_bits": round(final_bpw, 2),
        "head_bits": head_bits,
        "mtp_bits": bpw,
        "cal_rows": 1,
        "cal_cols": int(input_ids.shape[-1]),
        "apply_out_scales": True,
        "codebook": "mul1",
    }
    compile_model(compile_args, model, config, tokenizer, mtp_model=mtp_model)

    shelf_quantize.restore_mistral5_bf16_protected(
        in_dir, out_dir, restore_head=(head_bits == 16)
    )
    quantize_embed_dir(out_dir, in_place=True)
    if lm_head_quant == "int8_w32":
        quantize_lm_head_dir(out_dir, in_place=True)
    lic_info = shelf_quantize.inherit_mistral5_artifacts(in_dir, out_dir)
    assert lic_info["has_source_attribution"] is True
    assert lic_info["has_maas_and_1b_usd_restriction"] is True
    assert set(lic_info["copied_files"]) == {"params.json", "tekken.json", "LICENSE.md"}


@pytest.mark.parametrize("lm_head_quant", ["int8_w32", "bf16"])
def test_end_to_end_cpu_quantize_smoke_manifest_and_license(tmp_path, lm_head_quant):
    import validate_exl3

    in_dir = tmp_path / f"in_{lm_head_quant}"
    work_dir = tmp_path / f"work_{lm_head_quant}"
    out_dir = tmp_path / f"out_{lm_head_quant}"

    params = _mini_params_dict(pattern=MINI_PATTERN, dsa_topk=4, include_mtp=True)
    _build_synthetic_mistral5_checkpoint(in_dir, params, seed=321)
    (in_dir / "SHA256SUMS").write_text("source-only\n")

    _run_cpu_quantize_smoke(in_dir, work_dir, out_dir, bpw=3.25, lm_head_quant=lm_head_quant)

    # Full validate_exl3 gate must pass 100%
    exl3_count = validate_exl3.validate(out_dir, require_exl3=True)
    assert exl3_count > 0

    # Required files & license inheritance checks
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "quantization_config.json").is_file()
    assert (out_dir / "params.json").is_file()
    assert (out_dir / "tekken.json").is_file()
    assert (out_dir / "LICENSE.md").read_bytes() == (in_dir / "LICENSE.md").read_bytes()
    assert not (out_dir / "SHA256SUMS").exists()
    assert (out_dir / "LICENSE_NOTICE.md").is_file()
    assert not (out_dir / "consolidated.safetensors.index.json").exists()

    lic_text = (out_dir / "LICENSE.md").read_text(encoding="utf-8")
    assert "2026 - Mistral" in lic_text
    assert "Model as a Service" in lic_text
    notice_text = (out_dir / "LICENSE_NOTICE.md").read_text(encoding="utf-8")
    assert "2026 - Mistral" in notice_text and "1 billion US dollars" in notice_text

    cfg_out = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_out["architectures"] == ["Mistral5ForCausalLM"]
    assert cfg_out["model_type"] == "mistral5"
    assert cfg_out["quantization_config"]["quant_method"] == "exl3"
    assert cfg_out["quantization_config"]["codebook"] == "mul1"

    # Inspect actual stored tensors & dtypes
    shard_paths = sorted(out_dir.glob("*.safetensors"))
    assert shard_paths
    all_dtypes = {}
    all_shapes = {}
    for sp in shard_paths:
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                all_dtypes[k] = sl.get_dtype()
                all_shapes[k] = sl.get_shape()

    # Embed is int8_w32
    assert all_dtypes["tok_embeddings.int8_w32"] == "I8"
    assert all_dtypes["tok_embeddings.int8_w32_scales"] == "F16"
    assert "tok_embeddings.weight" not in all_dtypes

    # LM Head matches requested mode (int8_w32 vs bf16 comparison)
    if lm_head_quant == "int8_w32":
        assert all_dtypes["output.int8_w32"] == "I8"
        assert all_dtypes["output.int8_w32_scales"] == "F16"
        assert "output.weight" not in all_dtypes
    else:
        assert all_dtypes["output.weight"] == "BF16"
        assert "output.int8_w32" not in all_dtypes

    # Protected Latent & DSA wq_b stay BF16; routed w1=3bpw (48 words), w2=3.5bpw (56 words); trunk=6bpw (96 words)
    assert all_dtypes["layers.3.routed_expert_down_proj.weight"] == "BF16"
    assert all_dtypes["layers.3.routed_expert_up_proj.weight"] == "BF16"
    assert all_dtypes["layers.3.attention.indexer.wq_b.weight"] == "BF16"
    assert all_shapes["layers.3.experts.0.w1.trellis"][-1] == 48   # 3.0 bpw
    assert all_shapes["layers.3.experts.0.w2.trellis"][-1] == 56   # 3.5 bpw
    assert all_shapes["layers.0.attention.wq.trellis"][-1] == 96   # 6.0 bpw
    assert all_shapes["layers.1.ffn.ffn.w1.trellis"][-1] == 96     # 6.0 bpw
    assert all_shapes["mtp_linear.trellis"][-1] == 96              # 6.0 bpw
    assert all_shapes["mtp_layers.0.experts.0.w1.trellis"][-1] == 48
    assert all_shapes["mtp_layers.0.experts.0.w2.trellis"][-1] == 56


def _fwht128_matrix_rows(x: torch.Tensor) -> torch.Tensor:
    """Apply orthonormal 128-point FWHT along the last dimension (blocks of 128)."""
    orig_shape = x.shape
    y = x.to(torch.float32).reshape(-1, orig_shape[-1] // 128, 128).clone()
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, orig_shape[-1] // 128, 128)
        h *= 2
    y *= (128.0 ** -0.5)
    return y.reshape(orig_shape)


def _dequantize_exl3_linear_py(tensors: dict[str, torch.Tensor], prefix: str, out_features: int, in_features: int) -> torch.Tensor:
    from exllamav3.util import exl3_int8_ref

    trellis = tensors[f"{prefix}.trellis"].cpu().numpy()
    assert int(tensors[f"{prefix}.mul1"].item()) == exl3_int8_ref.MUL24
    q = exl3_int8_ref.decode_q(trellis, mult=exl3_int8_ref.MUL24)  # [n_pad, k_pad] int8
    w = torch.from_numpy(q.astype(np.float32)) * float(exl3_int8_ref.S_FIX)
    suh = tensors[f"{prefix}.suh"].to(torch.float32)
    svh = tensors[f"{prefix}.svh"].to(torch.float32)
    # W = diag(svh) * H128_N * (q * S_FIX) * H128_K * diag(suh)
    w = _fwht128_matrix_rows(w) * suh.unsqueeze(0)
    w = _fwht128_matrix_rows(w.t()).t() * svh.unsqueeze(1)
    return w[:out_features, :in_features].contiguous()


def _dequantize_int8_w32_py(tensors: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    codes = tensors[f"{prefix}.int8_w32"].to(torch.float32)
    scales = tensors[f"{prefix}.int8_w32_scales"].to(torch.float32)
    n, k = codes.shape
    return (codes.view(n, k // 32, 32) * scales.unsqueeze(-1)).reshape(n, k)


def _make_seeded_exl3_mul24_tensors(
    key: str, k_in: int, n_out: int, bpw: float, rng: np.random.Generator
) -> dict[str, torch.Tensor]:
    kp = ((k_in + 127) // 128) * 128
    np_ = ((n_out + 127) // 128) * 128
    kt, nt = kp // 16, np_ // 16
    words = int(round(bpw * 16))
    trellis_np = rng.integers(-32768, 32768, size=(kt, nt, words), dtype=np.int16)
    suh_signs = np.where(rng.integers(0, 2, size=(kp,)) == 0, -1.0, 1.0).astype(np.float32)
    # Keep effective weight scale realistic (~0.04) so forward logits stay well-conditioned
    svh_scale = (0.04 * np.where(rng.integers(0, 2, size=(np_,)) == 0, -1.0, 1.0)).astype(np.float32)
    return {
        f"{key}.trellis": torch.from_numpy(trellis_np),
        f"{key}.suh": torch.from_numpy(suh_signs).to(torch.float16),
        f"{key}.svh": torch.from_numpy(svh_scale).to(torch.float16),
        f"{key}.mul1": torch.tensor(0x00DCD12D, dtype=torch.int32),
    }


def _reference_forward_exl3_py(model_dir: Path, token_ids: list[int]) -> torch.Tensor:
    """Independent PyTorch forward over a real EXL3-INT8 Mistral 5 checkpoint directory."""
    spec = importlib.util.spec_from_file_location(
        "mistral5_mini_fixture", ROOT / "tools" / "mistral5_mini_fixture.py"
    )
    assert spec is not None and spec.loader is not None
    fix = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fix)

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    params = cfg["mistral5_params"]
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        shard_files = [model_dir / s for s in sorted(set(idx["weight_map"].values()))]
    else:
        shard_files = sorted(model_dir.glob("*.safetensors"))
    assert shard_files, f"no safetensors shards in {model_dir}"
    tensors: dict[str, torch.Tensor] = {}
    for shard_path in shard_files:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

    def get_weight(prefix: str, out_f: int, in_f: int) -> torch.Tensor:
        if f"{prefix}.trellis" in tensors:
            return _dequantize_exl3_linear_py(tensors, prefix, out_f, in_f)
        if f"{prefix}.int8_w32" in tensors:
            return _dequantize_int8_w32_py(tensors, prefix)
        return tensors[f"{prefix}.weight"].to(torch.float32)

    blocks = fix.parse_blocks(params)
    D = params["dim"]
    S = params["residual"]["wide_residual"]["num_residuals"]
    max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
    eps = float(params["norm_eps"])
    clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    T = len(token_ids)

    emb = get_weight("tok_embeddings", params["vocab_size"], D)
    x0 = emb[torch.tensor(token_ids, dtype=torch.long)]
    streams = x0[:, None, :].repeat(1, S, 1).contiguous()

    gdp = params["gdp"]
    dsa = params["dsa"]
    moe = params["moe"]

    for b in blocks:
        li = b["layer_index"]
        p = f"layers.{li}"
        shortcut_in = None
        if b["ffn"] == "shortcut_moe":
            shortcut_in = fix._wide_read_rms(
                streams,
                tensors[f"{p}.shortcut_moe_reader.read_logit"],
                tensors[f"{p}.shortcut_moe_pre_norm.weight"],
                eps,
            )

        if b["mixer"] == "gdp":
            min_in = fix._wide_read_rms(
                streams,
                tensors[f"{p}.attention_connection.reader.read_logit"],
                tensors[f"{p}.attention_norm.weight"],
                eps,
            )
            qh, vh, qd, vd, nh = (
                gdp["n_qk_heads"],
                gdp["n_v_heads"],
                gdp["qk_head_dim"],
                gdp["v_head_dim"],
                gdp["num_householder"],
            )
            q = fix._bf16_rt(min_in @ get_weight(f"{p}.attention.wq", qh * qd, D).t())
            k = fix._bf16_rt(min_in @ get_weight(f"{p}.attention.wk", qh * nh * qd, D).t())
            v = fix._bf16_rt(min_in @ get_weight(f"{p}.attention.wv", vh * nh * vd, D).t())
            gate = fix._bf16_rt(min_in @ get_weight(f"{p}.attention.wo_gate", vh * vd, D).t())
            d_log = fix._bf16_rt(min_in @ get_weight(f"{p}.attention.w_decay", vh, D).t())
            b_log = fix._bf16_rt(min_in @ get_weight(f"{p}.attention.w_beta", vh * nh, D).t())

            def _conv_w(name: str) -> torch.Tensor:
                w = tensors[name]
                return w.squeeze(1) if w.ndim == 3 else w

            q = fix._causal_conv1d_silu(q, _conv_w(f"{p}.attention.q_conv1d.weight")).view(T, qh, qd)
            k = fix._causal_conv1d_silu(k, _conv_w(f"{p}.attention.k_conv1d.weight")).view(T, qh, nh, qd)
            v = fix._causal_conv1d_silu(v, _conv_w(f"{p}.attention.v_conv1d.weight")).view(T, vh, nh, vd)

            a_log = tensors[f"{p}.attention.decay.A_log"].to(torch.float32)
            dt_bias = tensors[f"{p}.attention.decay.dt_bias"].to(torch.float32)
            log_decay = -torch.exp(a_log)[None, :] * F.softplus(d_log + dt_bias[None, :])
            beta = torch.sigmoid(b_log.view(T, vh, nh))

            state = torch.zeros((vh, vd, qd), dtype=torch.float32)
            rec = torch.zeros((T, vh, vd), dtype=torch.float32)
            q_scale = qd ** -0.5
            for t in range(T):
                state = state * torch.exp(log_decay[t])[:, None, None]
                for u in range(nh):
                    ku = k[t, :, u, :]
                    ku = ku * torch.rsqrt((ku * ku).sum(dim=-1, keepdim=True) + 1e-6)
                    sk = torch.einsum("hvk,hk->hv", state, ku)
                    delta = beta[t, :, u][:, None] * (v[t, :, u, :] - sk)
                    state = state + torch.einsum("hv,hk->hvk", delta, ku)
                qt = q[t]
                qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6) * q_scale
                rec[t] = fix._bf16_rt(torch.einsum("hvk,hk->hv", state, qt))

            gated = rec.reshape(T, vh, vd) * F.silu(gate.view(T, vh, vd))
            inv_rms = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + eps)
            o_norm_w = tensors[f"{p}.attention.o_norm.weight"].to(torch.float32).view(1, vh, vd)
            normed_o = fix._bf16_rt(gated * inv_rms * o_norm_w).reshape(T, vh * vd)
            mixer_out = fix._bf16_rt(normed_o @ get_weight(f"{p}.attention.wo", D, vh * vd).t())
            streams = fix._wide_write(
                streams, mixer_out,
                tensors[f"{p}.attention_connection.writer.write_logit"],
                tensors[f"{p}.attention_connection.writer.discount.retention_logit"],
                max_forget,
            )

        elif b["mixer"] == "mqa":
            min_in = fix._wide_read_rms(
                streams,
                tensors[f"{p}.attention_connection.reader.read_logit"],
                tensors[f"{p}.attention_norm.weight"],
                eps,
            )
            nh_q, nh_kv, hd = params["n_heads"], params["n_kv_heads"], params["head_dim"]
            q = fix._bf16_rt(min_in @ get_weight(f"{p}.attention.wq", nh_q * hd, D).t()).view(T, nh_q, hd)
            k = fix._bf16_rt(min_in @ get_weight(f"{p}.attention.wk", nh_kv * hd, D).t()).view(T, nh_kv, hd)
            v = fix._bf16_rt(min_in @ get_weight(f"{p}.attention.wv", nh_kv * hd, D).t()).view(T, nh_kv, hd)

            selected: list[list[int]] = []
            if b["has_dsa"]:
                ip = f"{p}.attention.indexer"
                ieps = float(dsa["norm_eps"])
                qn = fix._bf16_rt(F.layer_norm(
                    min_in, (D,),
                    tensors[f"{ip}.q_input_norm.weight"].to(torch.float32),
                    tensors[f"{ip}.q_input_norm.bias"].to(torch.float32),
                    ieps,
                ))
                dq = fix._bf16_rt(qn @ get_weight(f"{ip}.wq_b", dsa["n_heads"] * dsa["head_dim"], D).t()).view(
                    T, dsa["n_heads"], dsa["head_dim"]
                )
                dk = fix._bf16_rt(min_in @ get_weight(f"{ip}.wk", dsa["head_dim"], D).t())
                dkn = fix._bf16_rt(F.layer_norm(
                    dk, (dsa["head_dim"],),
                    tensors[f"{ip}.k_norm.weight"].to(torch.float32),
                    tensors[f"{ip}.k_norm.bias"].to(torch.float32),
                    ieps,
                ))
                dw = fix._bf16_rt(min_in @ get_weight(f"{ip}.weights_proj", dsa["n_heads"], D).t())
                w_scale = (dsa["n_heads"] * dsa["head_dim"]) ** -0.5
                topk = int(dsa["topk"])
                for t in range(T):
                    valid = t + 1
                    if valid <= topk:
                        selected.append(list(range(valid)))
                    else:
                        dots = torch.einsum("hd,jd->hj", dq[t], dkn[:valid])
                        scores = ((dw[t] * w_scale)[:, None] * F.relu(dots)).sum(dim=0)
                        pairs = sorted([(-float(scores[j].item()), j) for j in range(valid)])
                        selected.append([j for _, j in pairs[:topk]])
            else:
                selected = [list(range(t + 1)) for t in range(T)]

            attn_out = torch.zeros((T, nh_q, hd), dtype=torch.float32)
            scale = hd ** -0.5
            for t in range(T):
                idxs = selected[t]
                kt = k[idxs, 0, :]
                vt = v[idxs, 0, :]
                probs_t = F.softmax((q[t] @ kt.t()) * scale, dim=-1)
                attn_out[t] = fix._bf16_rt(probs_t @ vt)

            mixer_out = fix._bf16_rt(attn_out.reshape(T, nh_q * hd) @ get_weight(f"{p}.attention.wo", D, nh_q * hd).t())
            streams = fix._wide_write(
                streams, mixer_out,
                tensors[f"{p}.attention_connection.writer.write_logit"],
                tensors[f"{p}.attention_connection.writer.discount.retention_logit"],
                max_forget,
            )

        if b["ffn"] == "dense":
            fin = fix._wide_read_rms(
                streams,
                tensors[f"{p}.ffn_connection.reader.read_logit"],
                tensors[f"{p}.ffn_norm.weight"],
                eps,
            )
            mid = fix._clamped_relu2(fix._bf16_rt(fin @ get_weight(f"{p}.ffn.ffn.w1", params["hidden_dim"], D).t()), clamp_scale)
            fout = fix._bf16_rt(mid @ get_weight(f"{p}.ffn.ffn.w2", D, params["hidden_dim"]).t())
            streams = fix._wide_write(
                streams, fout,
                tensors[f"{p}.ffn_connection.writer.write_logit"],
                tensors[f"{p}.ffn_connection.writer.discount.retention_logit"],
                max_forget,
            )
        elif b["ffn"] == "shortcut_moe":
            fin = fix._wide_read_rms(
                streams,
                tensors[f"{p}.ffn_connection.reader.read_logit"],
                tensors[f"{p}.ffn_norm.weight"],
                eps,
            )
            assert shortcut_in is not None
            r_logits = shortcut_in @ get_weight(f"{p}.gate", moe["num_experts"], D).t()
            r_bias = tensors[f"{p}.router_biases"].to(torch.float32)
            keys = torch.sigmoid(r_logits) + r_bias[None, :]
            topk = int(moe["num_experts_per_tok"])
            LD = int(moe["expert_latent_dim"])
            FE = int(moe["expert_hidden_dim"])
            latent_in = fix._bf16_rt(shortcut_in @ get_weight(f"{p}.routed_expert_down_proj", LD, D).t())
            latent_acc = torch.zeros((T, LD), dtype=torch.float32)
            for t in range(T):
                order = sorted([(-float(keys[t, e].item()), e) for e in range(moe["num_experts"])])
                chosen = [e for _, e in order[:topk]]
                ws = torch.sigmoid(r_logits[t, chosen])
                ws = ws / ws.sum() * float(moe["routed_scale"])
                acc = torch.zeros((LD,), dtype=torch.float32)
                for eid, wt in zip(chosen, ws.tolist()):
                    ew1 = get_weight(f"{p}.experts.{eid}.w1", FE, LD)
                    ew2 = get_weight(f"{p}.experts.{eid}.w2", LD, FE)
                    h = fix._clamped_relu2(fix._bf16_rt(latent_in[t] @ ew1.t()), clamp_scale)
                    o = fix._bf16_rt(h @ ew2.t())
                    acc += wt * o
                latent_acc[t] = fix._bf16_rt(acc)

            latent_normed = fix._rms_norm(latent_acc, tensors[f"{p}.routed_expert_norm.weight"], eps)
            routed_out = fix._bf16_rt(latent_normed @ get_weight(f"{p}.routed_expert_up_proj", D, LD).t())
            s_mid = fix._clamped_relu2(fix._bf16_rt(fin @ get_weight(f"{p}.shared_experts.w1", FE, D).t()), clamp_scale)
            shared_out = fix._bf16_rt(s_mid @ get_weight(f"{p}.shared_experts.w2", D, FE).t())
            total_out = fix._bf16_rt(shared_out + routed_out)
            streams = fix._wide_write(
                streams, total_out,
                tensors[f"{p}.ffn_connection.writer.write_logit"],
                tensors[f"{p}.ffn_connection.writer.discount.retention_logit"],
                max_forget,
            )

    final_h = fix._wide_read_rms(
        streams,
        tensors["wide_residual_readout.read_logit"],
        tensors["norm.weight"],
        eps,
    )
    logits = final_h[-1] @ get_weight("output", params["vocab_size"], D).t()
    return logits


def _find_mistral5_cpu_binary() -> Path | None:
    env_bin = os.environ.get("SHELF_MISTRAL5_CPU_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for rel in (
        "build-gfx1201/tests/test_mistral5_cpu",
        "build-gfx1200/tests/test_mistral5_cpu",
        "build/tests/test_mistral5_cpu",
    ):
        cand = ROOT / rel
        if cand.is_file():
            return cand
    return None


@pytest.mark.parametrize("lm_head_quant", ["int8_w32", "bf16"])
def test_exl3_quantizer_to_cpp_engine_e2e_parity(tmp_path, monkeypatch, lm_head_quant):
    """End-to-end parity: real mistral5.py EXL3-INT8 quantizer output <-> C++ shelf::mistral5 engine (TP=1/2/4)."""
    import validate_exl3

    cpu_bin = _find_mistral5_cpu_binary()
    if cpu_bin is None:
        pytest.skip("test_mistral5_cpu binary not built")

    in_dir = tmp_path / f"in_{lm_head_quant}"
    work_dir = tmp_path / f"work_{lm_head_quant}"
    out_dir = tmp_path / f"out_{lm_head_quant}"

    # 128-aligned mini geometry across TP=1/2/4 matching real 95B alignment invariants
    params = _mini_params_dict(
        pattern=MINI_PATTERN,
        dim=128,
        hidden_dim=512,
        n_heads=4,
        n_kv_heads=1,
        head_dim=128,
        vocab_size=512,
        num_experts=8,
        num_experts_per_tok=2,
        expert_hidden_dim=512,
        expert_latent_dim=128,
        gdp_heads=8,
        gdp_qk_dim=64,
        gdp_v_dim=64,
        num_householder=3,
        dsa_topk=4,
        dsa_n_heads=4,
        dsa_head_dim=64,
        include_mtp=True,
    )
    _build_synthetic_mistral5_checkpoint(in_dir, params, seed=777)

    rng = np.random.default_rng(12345 if lm_head_quant == "int8_w32" else 67890)
    monkeypatch.setattr(
        sys.modules[__name__],
        "_make_valid_exl3_mul24_tensors",
        lambda key, k_in, n_out, bpw: _make_seeded_exl3_mul24_tensors(key, k_in, n_out, bpw, rng),
    )
    _run_cpu_quantize_smoke(in_dir, work_dir, out_dir, bpw=3.25, lm_head_quant=lm_head_quant)
    assert validate_exl3.validate(out_dir, require_exl3=True) > 0

    tokens = [1, 17, 42, 9, 100, 3]
    ref_logits = _reference_forward_exl3_py(out_dir, tokens)
    assert torch.isfinite(ref_logits).all()
    assert float(ref_logits.abs().max().item()) > 0.05

    ref_bin = out_dir / "reference_logits.bin"
    ref_bin.write_bytes(ref_logits.to(torch.float32).numpy().tobytes())
    (out_dir / "reference_meta.json").write_text(
        json.dumps({"tokens": tokens}), encoding="utf-8"
    )

    proc = subprocess.run(
        [str(cpu_bin), "--verify-reference", str(out_dir), str(ref_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"C++ verify-reference failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "failed=0" in proc.stdout


# ---------------------------------------------------------------------------
# 5. Regression Test: linear.py:632 CPU capture_H guard (non-CUDA ext.count_inf_nan)
# ---------------------------------------------------------------------------

def test_linear_capture_H_cpu_guard_no_cuda_ext_call(monkeypatch):
    import exllamav3.modules.linear as linear_mod
    from exllamav3.modules.linear import Linear

    def _forbid_cuda_count_inf_nan(*args, **kwargs):
        raise AssertionError("ext.count_inf_nan must not be called for CPU tensors")

    monkeypatch.setattr(linear_mod.ext, "count_inf_nan", _forbid_cuda_count_inf_nan, raising=False)

    lin = Linear(config=None, key="layers.0.proj", in_features=4, out_features=4, qmap="q0", pad_to=1)
    lin.device = torch.device("cpu")

    x = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [float("inf"), 0.0, 0.0, 0.0],
            [0.0, float("-inf"), float("nan"), 1.0],
            [2.0, -1.0, 0.5, -0.5],
        ],
        dtype=torch.float32,
        device="cpu",
    )
    params = {"capture": {}}
    lin.capture_H(x, params)

    rec = params["capture"]["q0"]
    assert rec["num_total"] == 16
    assert int(rec["inf_nan"][0].item()) == 2  # +inf and -inf
    assert int(rec["inf_nan"][1].item()) == 1  # nan
    assert rec["count"] == 2  # only the 2 finite rows accumulated
    finite_rows = x[[0, 3]]
    expected_H = finite_rows.T @ finite_rows
    assert torch.allclose(rec["H"], expected_H, atol=1e-6)


def _patch_cpu_exl3_kernels(monkeypatch):
    """CUDA 専用カーネルのみを決定的な純 PyTorch CPU 実装に差し替え、
    finalize_capture_H / block_ldl / regularize / g_scale_search_batch / ldlq_batched /
    svh_refit / block_trace を実コードのまま CPU 上で完走させる。"""
    from contextlib import nullcontext
    import exllamav3.modules.quant.exl3_lib.quantize as qmod
    import exllamav3.conversion.convert_model as cmod

    def _cpu_quantize_tiles(tiles: torch.Tensor, quant_args: dict):
        levels = float(2 ** max(1, int(quant_args["K"])))
        clipped = torch.clamp(tiles, -3.5, 3.5)
        idx = torch.round((clipped + 3.5) * (levels / 7.0)).to(torch.int16)
        recon = idx.to(torch.float32) * (7.0 / levels) - 3.5
        return recon.to(tiles.device), idx.to(tiles.device)

    def _cpu_pack_trellis(encoded: torch.Tensor, quant_args: dict):
        K = quant_args["K"]
        half_bit = bool(quant_args.get("half_bit", False))
        words = 16 * K + 8 * half_bit
        flat = encoded.to(torch.int32)
        packed = torch.zeros((flat.shape[0], flat.shape[1], words), dtype=torch.int16, device=encoded.device)
        take = min(words, flat.shape[2])
        packed[:, :, :take] = flat[:, :, :take].to(torch.int16)
        return packed

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda *a, **k: nullcontext())
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: nullcontext())
    monkeypatch.setattr(qmod, "get_quant_stream", lambda dev: None)
    monkeypatch.setattr(qmod, "quantize_tiles_multigpu", _cpu_quantize_tiles)
    monkeypatch.setattr(qmod, "pack_trellis", _cpu_pack_trellis)
    monkeypatch.setattr(cmod, "ProgressBar", lambda *a, **k: nullcontext(types.SimpleNamespace(update=lambda *x, **y: None)))
    monkeypatch.setattr(qmod, "ProgressBar", lambda *a, **k: nullcontext(types.SimpleNamespace(update=lambda *x, **y: None, new_task=lambda *x, **y: None)))


def _clone_capture_dict(cap: dict) -> dict:
    cloned = {}
    for k, v in cap.items():
        if "routed_rows" in v:
            cloned[k] = {
                "routed_rows": [
                    (x.clone(), None if m is None else m.clone())
                    for x, m in v["routed_rows"]
                ]
            }
        else:
            cloned[k] = {
                kk: (vv.clone() if isinstance(vv, torch.Tensor) else vv)
                for kk, vv in v.items()
            }
    return cloned


def _clone_linear_fp16(linear):
    from exllamav3.modules import Linear
    from exllamav3.modules.quant import LinearFP16

    dup = Linear(
        config=linear.config,
        key=linear.key,
        in_features=linear.in_features,
        out_features=linear.out_features,
        qmap=linear.qmap,
        qbits_key=linear.qbits_key,
        out_dtype=linear.out_dtype,
        allow_input_padding=linear.allow_input_padding,
        trim_padded_out=linear.trim_padded_out,
        qgroup=linear.qgroup,
    )
    dup.device = linear.device
    w = linear.inner.get_weight_tensor().clone()
    b = linear.inner.get_bias_tensor()
    dup.inner = LinearFP16(
        linear.in_features,
        linear.out_features,
        w,
        None if b is None else b.clone(),
        linear.in_features,
        linear.out_features,
        out_dtype=linear.out_dtype,
    )
    return dup


@pytest.mark.parametrize("min_rows,empty", [(1024, False), (1, False), (1024, True)])
def test_streaming_w2_hessian_parity_and_bounded_live_memory(tmp_path, monkeypatch, min_rows, empty):
    import gc
    import weakref
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.modules.block_sparse_mlp_routing import pool_sparse_down_hessians
    from exllamav3.conversion import convert_model as cmod
    from exllamav3.modules.quant.exl3_lib import quantize as qmod

    _patch_cpu_exl3_kernels(monkeypatch)

    ckpt_dir = tmp_path / f"mini_stream_{min_rows}"
    params = _mini_params_dict(
        pattern="M*E",
        dim=128,
        hidden_dim=128,
        num_experts=6,
        num_experts_per_tok=2,
        expert_hidden_dim=128,
        expert_latent_dim=128,
        include_mtp=False,
    )
    _build_synthetic_mistral5_checkpoint(ckpt_dir, params, seed=77)
    cfg = Config.from_directory(str(ckpt_dir), load_method="python")
    model = Model.from_config(cfg)

    moe = model.find_module("layers.1")
    moe.load(torch.device("cpu"))

    gen = torch.Generator(device="cpu").manual_seed(1234)
    base_capture: dict = {}
    for _ in range(4):
        x_in = torch.randn((1, 8, params["dim"]), generator=gen)
        mask = torch.tensor([[1.0, 0.5, 0.0, 1.0, 0.25, 1.0, 0.75, 1.0]])
        if empty:
            mask.zero_()
        moe.forward_dual(x_in, x_in, {"capture": base_capture, "defer_routed_down": True, "token_mask": mask})
    assert any("routed_rows" in v for v in base_capture.values())

    w1_linears_ref = [_clone_linear_fp16(l) for l in moe.expert_w1]
    w2_linears_ref = [_clone_linear_fp16(l) for l in moe.expert_w2]
    w1_linears_str = [_clone_linear_fp16(l) for l in moe.expert_w1]
    w2_linears_str = [_clone_linear_fp16(l) for l in moe.expert_w2]

    all_ref = w1_linears_ref + w2_linears_ref
    all_str = w1_linears_str + w2_linears_str
    strategy = {l.key: (3 if l.key.endswith(".w1") else 3.5) for l in all_ref}
    args = {
        "work_dir": str(tmp_path),
        "apply_out_scales": True,
        "codebook": "mul1",
        "image_dump": False,
        "verbose": False,
        "svh_refit": True,
        "cholesky_precision": "fp64",
        "sigma_reg": 0.025,
    }
    dummy_state = [torch.zeros(1)]
    batch_size = 2
    metrics = {}

    def record_metrics(config, linear, qa, proxy_err, time_str):
        metrics[linear.key] = (qa["q_fallback"], proxy_err, qa.get("svh_refit_stats"))

    monkeypatch.setattr(cmod, "print_quantized_linear", record_metrics)

    eager_cap = _clone_capture_dict(base_capture)
    moe.materialize_down_hessians(eager_cap)
    pool_sparse_down_hessians(moe.downs, eager_cap, min_rows=min_rows)
    eager_H_snapshot = {
        d.qmap: (eager_cap[d.qmap]["H"].clone(), eager_cap[d.qmap]["count"], eager_cap[d.qmap]["num_total"])
        for d in moe.downs
    }
    for v in eager_cap.values():
        v["H_swap_device"] = v["H"].device
        v["H"] = v["H"].cpu()

    cmod.quantize_linears_single(
        args, all_ref, cfg, strategy, 1, ["cpu"], None, eager_cap, dummy_state, max_stack=batch_size
    )
    ref_tensors = {k: t.clone() for l in all_ref for k, t in l.get_tensors().items()}
    ref_metrics = metrics.copy()
    metrics.clear()
    assert all(ref_metrics[l.key][0] == empty for l in w2_linears_ref)

    stream_cap = _clone_capture_dict(base_capture)
    moe.prepare_streaming_down_hessians(stream_cap, min_rows=min_rows)
    w2_qmaps = {d.qmap for d in moe.downs}

    assert all("H" not in stream_cap[qm] and "L" not in stream_cap[qm] for qm in w2_qmaps)
    assert "H" in stream_cap[moe.expert_w1[0].qmap]
    pool_state = stream_cap[moe.downs[0].qmap]["pool_state"]
    if empty:
        assert pool_state["pooled"] is None
    elif min_rows == 1024:
        assert pool_state["pooled"] is not None

    stream_H_snapshot: dict = {}
    live_H_refs: list[weakref.ref] = []
    live_L_refs: list[weakref.ref] = []
    max_live_H = 0
    max_live_L = 0
    max_live_total = 0

    def _live_ids(refs: list[weakref.ref]) -> set[int]:
        return {id(obj) for r in refs if (obj := r()) is not None}

    def _sample_live_counts() -> tuple[int, int]:
        nonlocal max_live_H, max_live_L, max_live_total
        gc.collect()
        l_ids = _live_ids(live_L_refs)
        h_ids = _live_ids(live_H_refs) - l_ids
        cur_H = len(h_ids)
        cur_L = len(l_ids)
        max_live_H = max(max_live_H, cur_H)
        max_live_L = max(max_live_L, cur_L)
        max_live_total = max(max_live_total, len(h_ids | l_ids))
        return cur_H, cur_L

    orig_materialize_one = moe._materialize_one_down

    def _tracked_materialize_one(down, entry, device=None):
        data = orig_materialize_one(down, entry, device)
        stream_H_snapshot[down.qmap] = (data["H"].clone(), data["count"], data["num_total"])
        live_H_refs.append(weakref.ref(data["H"]))
        _sample_live_counts()
        return data

    orig_finalize = qmod.finalize_capture_H
    cached_by_key = {d.key: eager_cap[d.qmap] for d in moe.downs}

    def _tracked_finalize(H_data, quant_args, verbose):
        is_w2 = H_data.get("first_key", "").endswith(".w2")
        res = orig_finalize(H_data, quant_args, verbose)
        if is_w2:
            cached = cached_by_key[H_data["first_key"]]
            if not res[0]:
                torch.testing.assert_close(res[1], cached["H"], atol=0, rtol=0)
                torch.testing.assert_close(res[2], cached["L"], atol=0, rtol=0)
            if res[1] is not None:
                live_H_refs.append(weakref.ref(res[1]))
            if res[2] is not None:
                live_L_refs.append(weakref.ref(res[2]))
            assert H_data.get("H") is None
            assert H_data.get("L") is None
            _sample_live_counts()
        return res

    monkeypatch.setattr(moe, "_materialize_one_down", _tracked_materialize_one)
    monkeypatch.setattr(qmod, "finalize_capture_H", _tracked_finalize)
    original_ldlq = qmod.ldlq_batched

    def check_stacked_factors(*args, **kwargs):
        assert not _live_ids(live_L_refs)
        return original_ldlq(*args, **kwargs)

    monkeypatch.setattr(qmod, "ldlq_batched", check_stacked_factors)

    orig_quantize_group = cmod.quantize_group

    def _tracked_quantize_group(*q_args, **q_kwargs):
        out = orig_quantize_group(*q_args, **q_kwargs)
        cur_H, cur_L = _sample_live_counts()
        assert cur_H == 0 and cur_L == 0, f"Leaked w2 buffers after batch: H={cur_H}, L={cur_L}"
        return out

    monkeypatch.setattr(cmod, "quantize_group", _tracked_quantize_group)

    cmod.quantize_linears_single(
        args, all_str, cfg, strategy, 1, ["cpu"], None, stream_cap, dummy_state, max_stack=batch_size
    )
    str_tensors = {k: t.clone() for l in all_str for k, t in l.get_tensors().items()}
    assert metrics == ref_metrics

    assert set(stream_H_snapshot.keys()) == set(eager_H_snapshot.keys())
    for qm in w2_qmaps:
        exp_H, exp_cnt, exp_tot = eager_H_snapshot[qm]
        got_H, got_cnt, got_tot = stream_H_snapshot[qm]
        torch.testing.assert_close(got_H, exp_H, atol=0, rtol=0)
        assert got_cnt == exp_cnt
        assert got_tot == exp_tot

    assert set(str_tensors.keys()) == set(ref_tensors.keys())
    for key in ref_tensors:
        torch.testing.assert_close(str_tensors[key], ref_tensors[key], atol=0, rtol=0)

    assert max_live_H <= batch_size, f"Peak live w2 H={max_live_H} exceeded batch_size={batch_size}"
    assert max_live_L <= batch_size, f"Peak live w2 L={max_live_L} exceeded batch_size={batch_size}"
    assert max_live_total <= 2 * batch_size

    assert not any(qm in stream_cap for qm in w2_qmaps)
    assert not any("routed_rows" in v for v in stream_cap.values())
    assert pool_state["pooled"] is None
    assert pool_state["remaining"] == 0

    cmod._release_capture_H(stream_cap)
    assert len(stream_cap) == 0
    gc.collect()
    assert sum(1 for r in live_H_refs if r() is not None) == 0
    assert sum(1 for r in live_L_refs if r() is not None) == 0
    moe.unload()


def test_streaming_w2_hessian_parallel_workers_and_partial_cleanup(tmp_path, monkeypatch):
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.modules.block_sparse_mlp_routing import pool_sparse_down_hessians
    from exllamav3.conversion import convert_model as cmod

    _patch_cpu_exl3_kernels(monkeypatch)

    ckpt_dir = tmp_path / "mini_parallel"
    params = _mini_params_dict(
        pattern="M*E",
        dim=128,
        hidden_dim=128,
        num_experts=6,
        num_experts_per_tok=2,
        expert_hidden_dim=128,
        expert_latent_dim=128,
        include_mtp=False,
    )
    _build_synthetic_mistral5_checkpoint(ckpt_dir, params, seed=91)
    cfg = Config.from_directory(str(ckpt_dir), load_method="python")
    model = Model.from_config(cfg)

    moe = model.find_module("layers.1")
    moe.load(torch.device("cpu"))

    gen = torch.Generator(device="cpu").manual_seed(2026)
    base_capture: dict = {}
    for _ in range(3):
        x_in = torch.randn((1, 8, params["dim"]), generator=gen)
        moe.forward_dual(x_in, x_in, {"capture": base_capture, "defer_routed_down": True})

    w1_ref = [_clone_linear_fp16(l) for l in moe.expert_w1]
    w2_ref = [_clone_linear_fp16(l) for l in moe.expert_w2]
    w1_par = [_clone_linear_fp16(l) for l in moe.expert_w1]
    w2_par = [_clone_linear_fp16(l) for l in moe.expert_w2]

    all_ref = w1_ref + w2_ref
    all_par = w1_par + w2_par
    strategy = {l.key: (3 if l.key.endswith(".w1") else 3.5) for l in all_ref}
    args = {
        "work_dir": str(tmp_path),
        "apply_out_scales": True,
        "codebook": "mul1",
        "image_dump": False,
        "verbose": False,
        "svh_refit": True,
        "cholesky_precision": "fp64",
        "sigma_reg": 0.025,
    }
    dummy_state = [torch.zeros(1)]

    eager_cap = _clone_capture_dict(base_capture)
    moe.materialize_down_hessians(eager_cap)
    pool_sparse_down_hessians(moe.downs, eager_cap, min_rows=1024)
    for v in eager_cap.values():
        v["H_swap_device"] = v["H"].device
        v["H"] = v["H"].cpu()
    cmod.quantize_linears_single(args, all_ref, cfg, strategy, 1, ["cpu"], None, eager_cap, dummy_state, max_stack=2)
    ref_tensors = {k: t.clone() for l in all_ref for k, t in l.get_tensors().items()}

    par_cap = _clone_capture_dict(base_capture)
    moe.prepare_streaming_down_hessians(par_cap, min_rows=1024)
    pool_state = par_cap[moe.downs[0].qmap]["pool_state"]
    assert pool_state["pooled"] is not None

    cmod.quantize_linears_parallel(
        args, all_par, cfg, strategy, 1, ["cpu"] * 4, None, par_cap, dummy_state, max_stack=2
    )
    par_tensors = {k: t.clone() for l in all_par for k, t in l.get_tensors().items()}

    assert set(par_tensors.keys()) == set(ref_tensors.keys())
    for key in ref_tensors:
        torch.testing.assert_close(par_tensors[key], ref_tensors[key], atol=0, rtol=0)
    assert pool_state["pooled"] is None
    assert pool_state["remaining"] == 0
    assert not any("routed_rows" in v for v in par_cap.values())
    cmod._release_capture_H(par_cap)
    assert len(par_cap) == 0

    single_cap = _clone_capture_dict(base_capture)
    moe.prepare_streaming_down_hessians(single_cap, min_rows=1024)
    single_pool = single_cap[moe.downs[0].qmap]["pool_state"]
    single_w2 = [_clone_linear_fp16(l) for l in moe.expert_w2]
    single_strat = {l.key: 3.5 for l in single_w2}
    cmod.quantize_linears_single(
        args, single_w2, cfg, single_strat, 1, ["cpu"], None, single_cap, dummy_state, max_stack=1
    )
    assert single_pool["remaining"] == 0
    assert single_pool["pooled"] is None
    assert not any("routed_rows" in v for v in single_cap.values())
    assert all(l.qmap not in single_cap for l in single_w2)
    cmod._release_capture_H(single_cap)

    partial_cap = _clone_capture_dict(base_capture)
    moe.prepare_streaming_down_hessians(partial_cap, min_rows=1024)
    partial_pool = partial_cap[moe.downs[0].qmap]["pool_state"]
    partial_w2 = [_clone_linear_fp16(l) for l in moe.expert_w2[:4]]
    partial_strat = {l.key: 3.5 for l in partial_w2}
    cmod.quantize_linears_single(
        args, partial_w2, cfg, partial_strat, 1, ["cpu"], None, partial_cap, dummy_state, max_stack=2
    )
    assert partial_pool["remaining"] == 2
    cmod._release_capture_H(partial_cap)
    assert len(partial_cap) == 0
    assert partial_pool["remaining"] == 0
    assert partial_pool["pooled"] is None
    skipped = _clone_capture_dict(base_capture)
    moe.prepare_streaming_down_hessians(skipped)
    skipped_pool = skipped[moe.downs[0].qmap]["pool_state"]
    cmod.quantize_linears_single(
        args, moe.downs, cfg, {d.key: 16 for d in moe.downs}, 1, ["cpu"], None, skipped, dummy_state
    )
    cmod._release_capture_H(skipped)
    assert skipped_pool["remaining"] == 0 and skipped_pool["pooled"] is None
    moe.unload()


@pytest.mark.parametrize("workers", [1, 4])
def test_streaming_cleanup_on_materialization_error(monkeypatch, workers):
    import threading
    import weakref
    from exllamav3.architecture.mistral5 import Mistral5LatentMoE
    from exllamav3.conversion import convert_model as cmod
    from exllamav3.modules import Linear

    _patch_cpu_exl3_kernels(monkeypatch)
    moe = object.__new__(Mistral5LatentMoE)
    moe.downs = [Linear(None, f"expert.{i}", 128, 128, qmap=f"down.{i}") for i in range(10)]
    for down in moe.downs:
        down.device = torch.device("cpu")
    cap = {d.qmap: {"routed_rows": [(torch.ones(2, 128), None)]} for d in moe.downs}
    rows = [weakref.ref(entry["routed_rows"][0][0]) for entry in cap.values()]
    moe.prepare_streaming_down_hessians(cap)
    pool = cap[moe.downs[0].qmap]["pool_state"]
    pooled = weakref.ref(pool["pooled"])
    barrier = threading.Barrier(workers, timeout=10)
    original = moe._materialize_one_down

    def fail_second(down, entry, device):
        if int(down.key.split(".")[-1]) % 2 == 0:
            return original(down, entry, device)
        barrier.wait()
        assert pool["pooled"] is not None
        raise ValueError("実体化の失敗")

    monkeypatch.setattr(moe, "_materialize_one_down", fail_second)
    args = dict(work_dir=".", apply_out_scales=True, codebook="mul1", image_dump=False, verbose=False)
    quantize = cmod.quantize_linears_single if workers == 1 else cmod.quantize_linears_parallel
    with pytest.raises(ValueError, match="実体化の失敗"):
        quantize(args, moe.downs, None, {d.key: 3.5 for d in moe.downs}, 1,
                 ["cpu"] * workers, None, cap, [torch.zeros(1)], max_stack=2)
    assert not cap
    assert pool["remaining"] == 0 and pooled() is None
    assert all(ref() is None for ref in rows)


@pytest.mark.parametrize("case", ["dense", "nonfinite", "unrouted"])
def test_streaming_sparse_pool_without_masks(case):
    from exllamav3.architecture.mistral5 import Mistral5LatentMoE
    from exllamav3.conversion import convert_model as cmod
    from exllamav3.modules import Linear
    from exllamav3.modules.block_sparse_mlp_routing import pool_sparse_down_hessians

    moe = object.__new__(Mistral5LatentMoE)
    moe.downs = [Linear(None, key, 128, 128, qmap=key) for key in ("a", "b")]
    for down in moe.downs:
        down.device = torch.device("cpu")
    cap = {
        "a": {"routed_rows": [(torch.ones(8192, 128), None), (torch.ones(2, 128), None)]},
        "b": {"routed_rows": [(torch.full((3, 128), 2.0), None)]},
    }
    if case == "nonfinite":
        cap["b"]["routed_rows"][0][0][0, 0] = float("nan")
    elif case == "unrouted":
        del cap["b"]
    eager = _clone_capture_dict(cap)
    moe.materialize_down_hessians(eager)
    pool_sparse_down_hessians(moe.downs, eager, min_rows=3)
    moe.prepare_streaming_down_hessians(cap, min_rows=3)
    pool = cap["a"]["pool_state"]
    assert (pool["pooled"] is None) == (case == "dense")
    for down in reversed(moe.downs):
        data = cmod._acquire_hessian(down, cap, "cpu", {"a", "b"}, None)
        expected = eager[down.qmap]
        torch.testing.assert_close(data["H"], expected["H"], atol=0, rtol=0)
        assert data["count"] == expected["count"]
        assert data["num_total"] == expected["num_total"]
        assert torch.equal(data["inf_nan"], expected["inf_nan"])
    assert not cap and pool["remaining"] == 0 and pool["pooled"] is None


def test_shared_hessian_isolation():
    from exllamav3.conversion import convert_model as cmod

    shared = {"deferred_materialize": lambda entry, device: {"H": torch.eye(2)}}
    alias = dict(shared)
    cap = {"qkv": shared, "gate": alias, "up": alias, "ordinary": {"H": torch.eye(2)}}
    linears = [types.SimpleNamespace(key=key, qmap=qmap) for key, qmap in
               (("q", "qkv"), ("k", "qkv"), ("v", "qkv"), ("gate", "gate"),
                ("up", "up"), ("ordinary", "ordinary"))]
    strategy = {l.key: 16 if l.key in ("k", "v") else 4 for l in linears}
    release = cmod._non_shared_qmaps(linears, strategy, cap)
    assert not release
    first = cmod._acquire_hessian(linears[0], cap, "cpu", release, None)
    first["L"] = torch.eye(2)
    cmod._release_ephemeral([first])
    assert cmod._acquire_hessian(linears[1], cap, "cpu", release, None) is first
    assert "L" in first and "_ephemeral" not in first


def test_missing_malloc_trim(monkeypatch):
    import ctypes
    from exllamav3.util import memory

    def missing_libc(name):
        raise OSError(name)

    for load in (missing_libc, lambda name: object()):
        monkeypatch.setattr(memory, "_libc", None)
        monkeypatch.setattr(ctypes, "CDLL", load)
        memory.malloc_trim()
        memory.malloc_trim()
        assert memory._libc is False


@pytest.mark.parametrize("vision", [True, False])
def test_vision_round_trip(tmp_path, vision, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import mistral5_mini_fixture as mini
    from exllamav3.model.config import Config
    from exllamav3.architecture.mistral5 import Mistral5Model

    source, output = tmp_path / "native", tmp_path / "exl3"
    params = mini.generate_mini_checkpoint(
        source, include_vision=vision, include_mtp=True, dim=128, expert_latent_dim=128,
        num_experts=4, num_experts_per_tok=2, gdp_qk_dim=64, gdp_v_dim=64, dsa_head_dim=64)
    (source / "LICENSE.md").write_text(SAMPLE_LICENSE_MD)
    _run_cpu_quantize_smoke(source, tmp_path / "work", output)
    assert json.loads((output / "params.json").read_text()) == params
    assert json.loads((output / "config.json").read_text())["mistral5_params"] == params
    assert (source / "tekken.json").read_bytes() == (output / "tekken.json").read_bytes()
    config = Config.from_directory(str(output), load_method="python")
    names = Mistral5Model.get_additional_compiled_tensors(config)
    original = mini.load_all_tensors(source)
    assert set(names) == {k for k in original if k.startswith(("vision_", "pre_mm_", "patch_merger."))}
    assert len(names) == (24 if vision else 0)
    for name in names:
        tensor = config.stc.get_tensor(name, allow_bf16=True)
        assert tensor.dtype == original[name].dtype
        assert torch.equal(tensor, original[name])
