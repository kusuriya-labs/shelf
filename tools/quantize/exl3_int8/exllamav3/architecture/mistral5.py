from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any
from typing_extensions import override

import torch
import torch.nn.functional as F

from ..model.config import Config
from ..model.model import Model
from ..modules import Module, Embedding, Linear, LayerNorm
from ..modules.block_sparse_mlp_routing import pool_sparse_down_hessians
from ..modules.rmsnorm import RMSNorm
from ..modules.gated_rmsnorm import GatedRMSNorm


MISTRAL5_ARCH_STRING = "Mistral5ForCausalLM"
MISTRAL5_MODEL_TYPE = "mistral5"
MISTRAL5_LICENSE_ATTRIBUTION = "2026 - Mistral"
MISTRAL5_LICENSE_NAME = "mistral-5-ecosystem-open-weight-license"
MISTRAL5_RECOMMENDED_PROFILES = (3.0, 3.25, 3.5)

_SUPPORTED_SINGLE_EXL3_RATES = (1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8)
_ROUTED_EXPERT_RE = re.compile(r"^(?:layers|mtp_layers)\.(\d+)\.experts\.(\d+)\.(w1|w2)$")
_LATENT_PROJ_RE = re.compile(r"^(?:layers|mtp_layers)\.(\d+)\.routed_expert_(down|up)_proj$")
_DSA_INDEXER_RE = re.compile(r"^(?:layers|mtp_layers)\.(\d+)\.attention\.indexer\.(.+)$")
_SHARED_EXPERT_RE = re.compile(r"^(?:layers|mtp_layers)\.(\d+)\.shared_experts\.(w1|w2)$")
_DENSE_FFN_RE = re.compile(r"^layers\.(\d+)\.ffn\.ffn\.(w1|w2)$")
_ATTN_PROJ_RE = re.compile(r"^(?:layers|mtp_layers)\.(\d+)\.attention\.(wq|wk|wv|wo|wo_gate)$")


@dataclass(frozen=True)
class Mistral5PhysicalBlockSpec:
    """`hybrid_layer_pattern` から導出される 1 物理ブロック (`layers.<sublayer_idx>`) の仕様。"""

    block_idx: int
    sublayer_idx: int
    block_kind: str  # "gdp", "dense", "dsa_moe", "gdp_moe", "dsa", "moe"
    mixer: str | None  # "gdp", "dsa", None
    ffn: str | None  # "dense", "moe", None
    has_indexer: bool
    shortcut_moe: bool


def parse_mistral5_physical_blocks(
    pattern: str,
    *,
    shortcut_moe_pos1: bool = True,
    dsa_sharing: list[str] | str | None = None,
    has_dsa: bool = True,
) -> list[Mistral5PhysicalBlockSpec]:
    """Mistral 5 の `hybrid_layer_pattern` を実 safetensors の物理ブロック列へ変換する。

    `shortcut_moe_pos1=True` の場合、`M` または `*` の直後に続く `E` は直前ミキサーの
    `layers.<mixer_sublayer_idx>` へ融合され、空き番 (`mixer_idx + 1`) が生じる。
    """
    if not pattern or not isinstance(pattern, str):
        raise ValueError(f"hybrid_layer_pattern が不正です: {pattern!r}")
    if isinstance(dsa_sharing, str):
        sharing_list: list[str] | None = [s.strip() for s in dsa_sharing.split(",")]
    elif isinstance(dsa_sharing, list):
        sharing_list = [str(s).strip() for s in dsa_sharing]
    else:
        sharing_list = None
    if sharing_list is not None and len(sharing_list) != len(pattern):
        raise ValueError(
            f"dsa.sharing 長 ({len(sharing_list)}) が hybrid_layer_pattern 長 ({len(pattern)}) と不一致です"
        )

    specs: list[Mistral5PhysicalBlockSpec] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch in ("M", "*"):
            mixer = "gdp" if ch == "M" else "dsa"
            has_idx = False
            if mixer == "dsa" and has_dsa:
                if sharing_list is not None:
                    has_idx = sharing_list[i] == "full"
                else:
                    has_idx = True
            if shortcut_moe_pos1 and (i + 1) < n and pattern[i + 1] == "E":
                kind = "gdp_moe" if mixer == "gdp" else "dsa_moe"
                specs.append(
                    Mistral5PhysicalBlockSpec(
                        block_idx=len(specs),
                        sublayer_idx=i,
                        block_kind=kind,
                        mixer=mixer,
                        ffn="moe",
                        has_indexer=has_idx,
                        shortcut_moe=True,
                    )
                )
                i += 2
            else:
                specs.append(
                    Mistral5PhysicalBlockSpec(
                        block_idx=len(specs),
                        sublayer_idx=i,
                        block_kind=mixer,
                        mixer=mixer,
                        ffn=None,
                        has_indexer=has_idx,
                        shortcut_moe=False,
                    )
                )
                i += 1
        elif ch == "-":
            specs.append(
                Mistral5PhysicalBlockSpec(
                    block_idx=len(specs),
                    sublayer_idx=i,
                    block_kind="dense",
                    mixer=None,
                    ffn="dense",
                    has_indexer=False,
                    shortcut_moe=False,
                )
            )
            i += 1
        elif ch == "E":
            specs.append(
                Mistral5PhysicalBlockSpec(
                    block_idx=len(specs),
                    sublayer_idx=i,
                    block_kind="moe",
                    mixer=None,
                    ffn="moe",
                    has_indexer=False,
                    shortcut_moe=False,
                )
            )
            i += 1
        else:
            raise ValueError(f"hybrid_layer_pattern の位置 {i} に未知の記号 {ch!r} があります")
    return specs


def is_mistral5_params_dict(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if obj.get("model_type") == MISTRAL5_MODEL_TYPE:
        return True
    archs = obj.get("architectures")
    if isinstance(archs, list) and MISTRAL5_ARCH_STRING in archs:
        return True
    if "mistral5_params" in obj and isinstance(obj["mistral5_params"], dict):
        return True
    has_gdp = isinstance(obj.get("gdp"), dict)
    has_pattern = isinstance(obj.get("hybrid_layer_pattern"), str)
    residual = obj.get("residual")
    has_wide = isinstance(residual, dict) and isinstance(residual.get("wide_residual"), dict)
    return has_gdp and (has_pattern or has_wide)


def is_mistral5_directory(directory: str | os.PathLike) -> bool:
    root = Path(directory)
    for fname in ("config.json", "params.json"):
        path = root / fname
        if path.is_file():
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if is_mistral5_params_dict(obj):
                return True
    return False


def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Mistral 5 の tanh クランプ付き二乗 ReLU: `relu(scale * tanh(x / scale))^2`。"""
    xf = x.float()
    clamped = clamp_scale * torch.tanh(xf / clamp_scale)
    return torch.relu(clamped).square().to(x.dtype)


def _rmsnorm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(var + eps) * weight.float()


def _l2norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


class Mistral5RMSNorm(RMSNorm):
    """FP32 計算精度を厳密に保つ Mistral 5 用 RMSNorm（CPU/GPU 両対応）。"""

    def __init__(
        self,
        config: Config | None,
        key: str,
        rms_norm_eps: float,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__(
            config=config,
            key=key,
            rms_norm_eps=rms_norm_eps,
            out_dtype=out_dtype,
        )

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        weight = self.config.stc.get_tensor(
            self.tensor_key,
            self.device,
            allow_bf16=True,
            no_defer=True,
        )
        self._numel = weight.numel()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    @override
    def forward_torch(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        y = _rmsnorm_f32(x, self.weight, self.rms_norm_eps)
        target = out_dtype or self.out_dtype or x.dtype
        return y.to(target)

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
        residual: torch.Tensor | None = None,
        residual_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if residual_in is not None:
            residual_in.add_(x.to(residual_in.dtype))
            x = residual_in
        y = self.forward_torch(x, params, out_dtype=out_dtype)
        if residual is not None:
            residual.add_(y.to(residual.dtype))
            return residual
        return y


class Mistral5LayerNorm(LayerNorm):
    """FP32 精度を保つ Mistral 5 DSA インデクサ用 LayerNorm（weight + bias）。"""

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        weight = self.config.stc.get_tensor(
            f"{self.key}.weight", self.device, allow_bf16=True, no_defer=True
        )
        bias = self.config.stc.get_tensor(
            f"{self.key}.bias", self.device, optional=True, allow_bf16=True, no_defer=True
        )
        self._numel = weight.numel() + (bias.numel() if bias is not None else 0)
        self.weight = weight
        self.weight_f = None
        self.bias = bias
        self.bias_f = None

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xf = x.float()
        w = self.weight.float()
        b = self.bias.float() if self.bias is not None else None
        y = F.layer_norm(xf, xf.shape[-1:], w, b, eps=self.layernorm_eps)
        target = out_dtype or self.out_dtype or x.dtype
        y = y.to(target)
        if residual is not None:
            residual.add_(y.to(residual.dtype))
            return residual
        return y


class Mistral5WideResidualExpand(Module):
    """埋め込み `(B, T, D)` を `num_residual_streams` 本のストリーム `(B, T, S*D)` へ複製展開する。"""

    def __init__(self, config: Config | None, key: str, num_streams: int):
        super().__init__(config, key, None)
        self.module_name = "Mistral5WideResidualExpand"
        self.num_streams = int(num_streams)

    @override
    def optimizer_targets(self):
        return []

    @override
    def weights_numel(self):
        return 0

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        y = x.repeat(*([1] * (x.ndim - 1)), self.num_streams).contiguous()
        if out_dtype is not None:
            y = y.to(out_dtype)
        return y


class Mistral5WideResidualReadout(Module):
    """Wide Residual ストリーム `(B, T, S*D)` をスカラー重み `sigmoid(read_logit)` で合算する。"""

    def __init__(
        self,
        config: Config | None,
        key: str,
        num_streams: int,
        hidden_size: int,
        tensor_subkey: str = "read_logit",
        out_dtype: torch.dtype | None = torch.float32,
    ):
        super().__init__(config, key, None)
        self.module_name = "Mistral5WideResidualReadout"
        self.num_streams = int(num_streams)
        self.hidden_size = int(hidden_size)
        self.tensor_key = f"{key}.{tensor_subkey}"
        self.out_dtype = out_dtype
        self.read_logit: torch.Tensor | None = None

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        self.read_logit = self.config.stc.get_tensor(
            self.tensor_key, self.device, allow_bf16=True, no_defer=True
        )

    @override
    def unload(self):
        self.device = None
        self.read_logit = None

    @override
    def get_tensors(self):
        return {self.tensor_key: self.read_logit.contiguous()}

    @override
    def weights_numel(self):
        return self.num_streams

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        streams = x.view(*x.shape[:-1], self.num_streams, self.hidden_size)
        factors = torch.sigmoid(self.read_logit.float())
        out = torch.einsum("s,...sd->...d", factors, streams.float())
        target = out_dtype or self.out_dtype or x.dtype
        return out.to(target)


class Mistral5WideResidualConnection(Module):
    """Wide Residual 読出・書込接続 (`reader.read_logit`, `writer.write_logit`, `writer.discount.retention_logit`)。"""

    def __init__(
        self,
        config: Config | None,
        key: str,
        num_streams: int,
        hidden_size: int,
        max_forget: float = 0.1,
    ):
        super().__init__(config, key, None)
        self.module_name = "Mistral5WideResidualConnection"
        self.num_streams = int(num_streams)
        self.hidden_size = int(hidden_size)
        self.max_forget = float(max_forget)
        self.key_read = f"{key}.reader.read_logit"
        self.key_write = f"{key}.writer.write_logit"
        self.key_retention = f"{key}.writer.discount.retention_logit"
        self.read_logit: torch.Tensor | None = None
        self.write_logit: torch.Tensor | None = None
        self.retention_logit: torch.Tensor | None = None

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        self.read_logit = self.config.stc.get_tensor(
            self.key_read, self.device, allow_bf16=True, no_defer=True
        )
        self.write_logit = self.config.stc.get_tensor(
            self.key_write, self.device, allow_bf16=True, no_defer=True
        )
        self.retention_logit = self.config.stc.get_tensor(
            self.key_retention, self.device, allow_bf16=True, no_defer=True
        )

    @override
    def unload(self):
        self.device = None
        self.read_logit = None
        self.write_logit = None
        self.retention_logit = None

    @override
    def get_tensors(self):
        return {
            self.key_read: self.read_logit.contiguous(),
            self.key_write: self.write_logit.contiguous(),
            self.key_retention: self.retention_logit.contiguous(),
        }

    @override
    def weights_numel(self):
        return 3 * self.num_streams

    def read(self, streams_flat: torch.Tensor) -> torch.Tensor:
        streams = streams_flat.view(*streams_flat.shape[:-1], self.num_streams, self.hidden_size)
        factors = torch.sigmoid(self.read_logit.float())
        return torch.einsum("s,...sd->...d", factors, streams.float())

    def write(self, streams_flat: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        streams = streams_flat.view(*streams_flat.shape[:-1], self.num_streams, self.hidden_size).float()
        write_w = (2.0 * torch.sigmoid(self.write_logit.float())).view(
            *([1] * (streams.ndim - 2)), self.num_streams, 1
        )
        retention = (1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())).view(
            *([1] * (streams.ndim - 2)), self.num_streams, 1
        )
        updated = streams * retention + update.float().unsqueeze(-2) * write_w
        return updated.reshape(*streams_flat.shape).to(streams_flat.dtype)

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        y = self.read(x)
        return y.to(out_dtype) if out_dtype is not None else y


class Mistral5ClampedReLU2MLP(Module):
    """非ゲート Clamped Squared ReLU 2 行列 FFN（Dense 4 層・Shared Expert 28 層+MTP 共通）。"""

    def __init__(
        self,
        config: Config | None,
        key: str,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float = 16.0,
        qmap: str | None = None,
        qbits_key: str = "bits",
        out_dtype: torch.dtype | None = torch.float32,
        select_hq_bits: int = 0,
    ):
        super().__init__(config, key, None)
        self.module_name = "Mistral5ClampedReLU2MLP"
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.clamp_scale = float(clamp_scale)
        self.out_dtype = out_dtype

        self.w1 = Linear(
            config=config,
            key=f"{key}.w1",
            in_features=self.hidden_size,
            out_features=self.intermediate_size,
            qmap=f"{qmap}.input" if qmap else None,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.w1",
        )
        self.w2 = Linear(
            config=config,
            key=f"{key}.w2",
            in_features=self.intermediate_size,
            out_features=self.hidden_size,
            qmap=f"{qmap}.down" if qmap else None,
            qbits_key=qbits_key,
            out_dtype=out_dtype,
            allow_input_padding=True,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.w2",
        )
        self.register_submodule(self.w1)
        self.register_submodule(self.w2)

    @override
    def optimizer_targets(self):
        return [[self.w1.optimizer_targets(), self.w2.optimizer_targets()]]

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        act_dtype = torch.float32 if not x.is_cuda else torch.half
        h = self.w1.forward(x.to(act_dtype), params, out_dtype=torch.float32)
        h = clamped_relu2(h, self.clamp_scale)
        out = self.w2.forward(h.to(act_dtype), params, out_dtype=out_dtype or self.out_dtype)
        return out


class Mistral5GDPAttention(Module):
    """Mistral 5 Gated DeltaProduct (GDP, `n_h=3`, `conv_k=4`, Mamba2 グループ Gated RMSNorm)。"""

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        hidden_size: int,
        n_qk_heads: int,
        n_v_heads: int,
        qk_head_dim: int,
        v_head_dim: int,
        conv_kernel_size: int = 4,
        num_householder: int = 3,
        rms_norm_eps: float = 1e-5,
        decay_lower_bound: float | None = None,
        qmap: str | None = None,
        qbits_key: str = "bits",
        out_dtype: torch.dtype | None = torch.float32,
        select_hq_bits: int = 2,
    ):
        super().__init__(config, key, None)
        self.module_name = "Mistral5GDPAttention"
        self.layer_idx = layer_idx
        self.hidden_size = int(hidden_size)
        self.n_qk_heads = int(n_qk_heads)
        self.n_v_heads = int(n_v_heads)
        self.qk_head_dim = int(qk_head_dim)
        self.v_head_dim = int(v_head_dim)
        self.conv_kernel_size = int(conv_kernel_size)
        self.num_householder = int(num_householder)
        self.rms_norm_eps = float(rms_norm_eps)
        self.decay_lower_bound = decay_lower_bound
        self.out_dtype = out_dtype

        self.q_dim = self.n_qk_heads * self.qk_head_dim
        self.k_dim = self.n_qk_heads * self.num_householder * self.qk_head_dim
        self.v_dim = self.n_v_heads * self.num_householder * self.v_head_dim
        self.o_dim = self.n_v_heads * self.v_head_dim

        in_qmap = f"{qmap}.input" if qmap else None
        out_qmap = f"{qmap}.output" if qmap else None

        self.wq = Linear(
            config=config,
            key=f"{key}.wq",
            in_features=self.hidden_size,
            out_features=self.q_dim,
            qmap=in_qmap,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.qkv_gate",
        )
        self.wk = Linear(
            config=config,
            key=f"{key}.wk",
            in_features=self.hidden_size,
            out_features=self.k_dim,
            qmap=in_qmap,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.qkv_gate",
        )
        self.wv = Linear(
            config=config,
            key=f"{key}.wv",
            in_features=self.hidden_size,
            out_features=self.v_dim,
            qmap=in_qmap,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.qkv_gate",
        )
        self.wo_gate = Linear(
            config=config,
            key=f"{key}.wo_gate",
            in_features=self.hidden_size,
            out_features=self.o_dim,
            qmap=in_qmap,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.qkv_gate",
        )
        # Per-head decay/beta projections stay unquantized BF16
        self.w_decay = Linear(
            config=config,
            key=f"{key}.w_decay",
            in_features=self.hidden_size,
            out_features=self.n_v_heads,
            qmap=None,
            pad_to=1,
            out_dtype=torch.float32,
        )
        self.w_beta = Linear(
            config=config,
            key=f"{key}.w_beta",
            in_features=self.hidden_size,
            out_features=self.n_v_heads * self.num_householder,
            qmap=None,
            pad_to=1,
            out_dtype=torch.float32,
        )
        self.wo = Linear(
            config=config,
            key=f"{key}.wo",
            in_features=self.o_dim,
            out_features=self.hidden_size,
            qmap=out_qmap,
            qbits_key=qbits_key,
            out_dtype=out_dtype,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.wo",
        )
        self.o_norm = GatedRMSNorm(
            config=config,
            key=f"{key}.o_norm",
            rms_norm_eps=self.rms_norm_eps,
            out_dtype=torch.float32,
            groups=self.n_v_heads,
            gate_first=True,
            gate_activation="silu",
        )

        for sm in (self.wq, self.wk, self.wv, self.wo_gate, self.w_decay, self.w_beta, self.o_norm, self.wo):
            self.register_submodule(sm)

        self.key_a_log = f"{key}.decay.A_log"
        self.key_dt_bias = f"{key}.decay.dt_bias"
        self.key_q_conv = f"{key}.q_conv1d.weight"
        self.key_k_conv = f"{key}.k_conv1d.weight"
        self.key_v_conv = f"{key}.v_conv1d.weight"

        self.a_log: torch.Tensor | None = None
        self.dt_bias: torch.Tensor | None = None
        self.q_conv1d_weight: torch.Tensor | None = None
        self.k_conv1d_weight: torch.Tensor | None = None
        self.v_conv1d_weight: torch.Tensor | None = None

    @override
    def optimizer_targets(self):
        return [[
            self.wq.optimizer_targets()
            + self.wk.optimizer_targets()
            + self.wv.optimizer_targets()
            + self.wo_gate.optimizer_targets(),
            self.wo.optimizer_targets(),
        ]]

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.a_log = self.config.stc.get_tensor(
            self.key_a_log, self.device, allow_bf16=True, no_defer=True
        )
        self.dt_bias = self.config.stc.get_tensor(
            self.key_dt_bias, self.device, allow_bf16=True, no_defer=True
        )
        self.q_conv1d_weight = self.config.stc.get_tensor(
            self.key_q_conv, self.device, allow_bf16=True, no_defer=True
        )
        self.k_conv1d_weight = self.config.stc.get_tensor(
            self.key_k_conv, self.device, allow_bf16=True, no_defer=True
        )
        self.v_conv1d_weight = self.config.stc.get_tensor(
            self.key_v_conv, self.device, allow_bf16=True, no_defer=True
        )

    @override
    def unload(self):
        self.a_log = None
        self.dt_bias = None
        self.q_conv1d_weight = None
        self.k_conv1d_weight = None
        self.v_conv1d_weight = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        t[self.key_a_log] = self.a_log.contiguous()
        t[self.key_dt_bias] = self.dt_bias.contiguous()
        t[self.key_q_conv] = self.q_conv1d_weight.contiguous()
        t[self.key_k_conv] = self.k_conv1d_weight.contiguous()
        t[self.key_v_conv] = self.v_conv1d_weight.contiguous()
        return t

    @override
    def weights_numel(self):
        conv_numel = (self.q_dim + self.k_dim + self.v_dim) * self.conv_kernel_size
        return super().weights_numel() + conv_numel + 2 * self.n_v_heads

    @staticmethod
    def _causal_conv1d_silu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C), weight: (C, 1, K) or (C, K)
        w = weight.float()
        if w.ndim == 2:
            w = w.unsqueeze(1)
        k = w.shape[-1]
        xt = x.float().transpose(1, 2)  # (B, C, T)
        xt_pad = F.pad(xt, (k - 1, 0))
        y = F.conv1d(xt_pad, w, bias=None, stride=1, padding=0, groups=x.shape[-1])
        return F.silu(y.transpose(1, 2))

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        act_dtype = torch.float32 if not x.is_cuda else torch.half
        xin = x.to(act_dtype)

        q = self.wq.forward(xin, params, out_dtype=torch.float32)
        k = self.wk.forward(xin, params, out_dtype=torch.float32)
        v = self.wv.forward(xin, params, out_dtype=torch.float32)
        gate = self.wo_gate.forward(xin, params, out_dtype=torch.float32)
        decay_logits = self.w_decay.forward(xin, params, out_dtype=torch.float32)
        beta_logits = self.w_beta.forward(xin, params, out_dtype=torch.float32)

        q = self._causal_conv1d_silu(q, self.q_conv1d_weight)
        k = self._causal_conv1d_silu(k, self.k_conv1d_weight)
        v = self._causal_conv1d_silu(v, self.v_conv1d_weight)

        q = q.view(bsz, seqlen, self.n_qk_heads, self.qk_head_dim)
        k = k.view(bsz, seqlen, self.n_qk_heads, self.num_householder, self.qk_head_dim)
        v = v.view(bsz, seqlen, self.n_v_heads, self.num_householder, self.v_head_dim)
        beta = torch.sigmoid(beta_logits.float()).view(bsz, seqlen, self.n_v_heads, self.num_householder)

        log_decay = -torch.exp(self.a_log.float()) * F.softplus(decay_logits.float() + self.dt_bias.float())
        if self.decay_lower_bound is not None:
            log_decay = log_decay.clamp_min(float(self.decay_lower_bound))

        # L2 normalization + q scale (matching FLA use_qk_l2norm_in_kernel=True)
        q = _l2norm_f32(q, eps=1e-6) * (self.qk_head_dim ** -0.5)
        k = _l2norm_f32(k, eps=1e-6)

        if self.n_v_heads != self.n_qk_heads:
            rep = self.n_v_heads // self.n_qk_heads
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)

        # Householder recurrence in FP32: S has shape (B, H, QK_D, V_D)
        state = torch.zeros(
            (bsz, self.n_v_heads, self.qk_head_dim, self.v_head_dim),
            dtype=torch.float32,
            device=x.device,
        )
        y = torch.empty(
            (bsz, seqlen, self.n_v_heads, self.v_head_dim),
            dtype=torch.float32,
            device=x.device,
        )
        for t in range(seqlen):
            decay_factor = torch.exp(log_decay[:, t]).unsqueeze(-1).unsqueeze(-1)
            state = state * decay_factor
            for u in range(self.num_householder):
                k_u = k[:, t, :, u, :]  # (B, H, QK_D)
                v_u = v[:, t, :, u, :]  # (B, H, V_D)
                b_u = beta[:, t, :, u].unsqueeze(-1)  # (B, H, 1)
                kv_mem = (state * k_u.unsqueeze(-1)).sum(dim=-2)  # (B, H, V_D)
                delta = b_u * (v_u - kv_mem)
                state = state + k_u.unsqueeze(-1) * delta.unsqueeze(-2)
            q_t = q[:, t]  # (B, H, QK_D)
            y[:, t] = (state * q_t.unsqueeze(-1)).sum(dim=-2)

        # Mamba2 group gated RMSNorm (norm_before_gate=False, group_size=v_head_dim, silu)
        gate_h = gate.view(bsz, seqlen, self.n_v_heads, self.v_head_dim)
        normed = self.o_norm.forward_torch(y, params, out_dtype=torch.float32, gate=gate_h)
        normed_flat = normed.reshape(bsz, seqlen, self.o_dim)

        out = self.wo.forward(normed_flat.to(act_dtype), params, out_dtype=out_dtype or self.out_dtype)
        return out


class Mistral5DSAIndexer(Module):
    """Mistral 5 DSA Lightning Indexer (`q_input_norm` -> `wq_b`, `wk` -> `k_norm`, `weights_proj`, top-K)。"""

    def __init__(
        self,
        config: Config | None,
        key: str,
        hidden_size: int,
        n_heads: int = 4,
        head_dim: int = 128,
        topk: int = 2048,
        norm_eps: float = 1e-6,
        qmap: str | None = None,
        qbits_key: str = "bits",
    ):
        super().__init__(config, key, None)
        self.module_name = "Mistral5DSAIndexer"
        self.hidden_size = int(hidden_size)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.topk = int(topk)
        self.norm_eps = float(norm_eps)
        self.weights_scale = (self.head_dim ** -0.5) * (self.n_heads ** -0.5)

        self.q_input_norm = Mistral5LayerNorm(
            config=config,
            key=f"{key}.q_input_norm",
            layernorm_eps=self.norm_eps,
            out_dtype=torch.float32,
        )
        self.wq_b = Linear(
            config=config,
            key=f"{key}.wq_b",
            in_features=self.hidden_size,
            out_features=self.n_heads * self.head_dim,
            qmap=f"{qmap}.indexer_q" if qmap else None,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            qgroup=f"{key}.wq_b",
        )
        # wk / weights_proj remain unquantized BF16 (small, sensitive)
        self.wk = Linear(
            config=config,
            key=f"{key}.wk",
            in_features=self.hidden_size,
            out_features=self.head_dim,
            qmap=None,
            pad_to=1,
            out_dtype=torch.float32,
        )
        self.k_norm = Mistral5LayerNorm(
            config=config,
            key=f"{key}.k_norm",
            layernorm_eps=self.norm_eps,
            out_dtype=torch.float32,
        )
        self.weights_proj = Linear(
            config=config,
            key=f"{key}.weights_proj",
            in_features=self.hidden_size,
            out_features=self.n_heads,
            qmap=None,
            pad_to=1,
            out_dtype=torch.float32,
        )

        for sm in (self.q_input_norm, self.wq_b, self.wk, self.k_norm, self.weights_proj):
            self.register_submodule(sm)

    @override
    def optimizer_targets(self):
        return [self.wq_b.optimizer_targets()] if self.wq_b.qmap else []

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """各クエリ位置に対する因果マスク＋Top-K 選択マスク `(B, T, T)` (bool: True=選択) を返す。"""
        bsz, seqlen, _ = x.shape
        act_dtype = torch.float32 if not x.is_cuda else torch.half

        q_in = self.q_input_norm.forward(x, params, out_dtype=act_dtype)
        q_idx = self.wq_b.forward(q_in, params, out_dtype=torch.float32).view(
            bsz, seqlen, self.n_heads, self.head_dim
        )
        k_raw = self.wk.forward(x.to(act_dtype), params, out_dtype=torch.float32)
        k_idx = self.k_norm.forward(k_raw, params, out_dtype=torch.float32)  # (B, T, D)
        w_idx = self.weights_proj.forward(x.to(act_dtype), params, out_dtype=torch.float32)
        w_idx = w_idx * self.weights_scale  # (B, T, H)

        causal = torch.tril(torch.ones((seqlen, seqlen), dtype=torch.bool, device=x.device))
        if seqlen <= self.topk:
            return causal.unsqueeze(0).expand(bsz, -1, -1)

        # score[b, t, s] = sum_h w_idx[b, t, h] * relu(q_idx[b, t, h] . k_idx[b, s])
        dots = torch.einsum("bthd,bsd->bths", q_idx, k_idx)
        scores = (F.relu(dots) * w_idx.unsqueeze(-1)).sum(dim=2)  # (B, T, T)
        scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
        topk_idx = torch.topk(scores, k=self.topk, dim=-1, sorted=False).indices
        mask = torch.zeros((bsz, seqlen, seqlen), dtype=torch.bool, device=x.device)
        mask.scatter_(-1, topk_idx, True)
        return mask & causal.unsqueeze(0)


class Mistral5DSAAttention(Module):
    """Mistral 5 NoPE MQA (`n_kv_heads=1, HD=256`) + DSA Lightning Indexer (`topk=2048`)。"""

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        has_indexer: bool = True,
        dsa_n_heads: int = 4,
        dsa_head_dim: int = 128,
        dsa_topk: int = 2048,
        dsa_norm_eps: float = 1e-6,
        qmap: str | None = None,
        qbits_key: str = "bits",
        out_dtype: torch.dtype | None = torch.float32,
        select_hq_bits: int = 2,
    ):
        super().__init__(config, key, None)
        self.module_name = "Mistral5DSAAttention"
        self.layer_idx = layer_idx
        self.hidden_size = int(hidden_size)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.scaling = self.head_dim ** -0.5
        self.out_dtype = out_dtype

        in_qmap = f"{qmap}.input" if qmap else None
        out_qmap = f"{qmap}.output" if qmap else None

        self.wq = Linear(
            config=config,
            key=f"{key}.wq",
            in_features=self.hidden_size,
            out_features=self.num_q_heads * self.head_dim,
            qmap=in_qmap,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.qkv",
        )
        self.wk = Linear(
            config=config,
            key=f"{key}.wk",
            in_features=self.hidden_size,
            out_features=self.num_kv_heads * self.head_dim,
            qmap=in_qmap,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.qkv",
        )
        self.wv = Linear(
            config=config,
            key=f"{key}.wv",
            in_features=self.hidden_size,
            out_features=self.num_kv_heads * self.head_dim,
            qmap=in_qmap,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.qkv",
        )
        self.wo = Linear(
            config=config,
            key=f"{key}.wo",
            in_features=self.num_q_heads * self.head_dim,
            out_features=self.hidden_size,
            qmap=out_qmap,
            qbits_key=qbits_key,
            out_dtype=out_dtype,
            trim_padded_out=True,
            select_hq_bits=select_hq_bits,
            qgroup=f"{key}.wo",
        )
        self.register_submodule(self.wq)
        self.register_submodule(self.wk)
        self.register_submodule(self.wv)
        self.register_submodule(self.wo)

        if has_indexer:
            self.indexer: Mistral5DSAIndexer | None = Mistral5DSAIndexer(
                config=config,
                key=f"{key}.indexer",
                hidden_size=self.hidden_size,
                n_heads=dsa_n_heads,
                head_dim=dsa_head_dim,
                topk=dsa_topk,
                norm_eps=dsa_norm_eps,
                qmap=qmap,
                qbits_key=qbits_key,
            )
            self.register_submodule(self.indexer)
        else:
            self.indexer = None

    @override
    def optimizer_targets(self):
        return [[
            self.wq.optimizer_targets() + self.wk.optimizer_targets() + self.wv.optimizer_targets(),
            self.wo.optimizer_targets(),
        ]]

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        act_dtype = torch.float32 if not x.is_cuda else torch.half
        xin = x.to(act_dtype)

        q = self.wq.forward(xin, params, out_dtype=torch.float32).view(
            bsz, seqlen, self.num_q_heads, self.head_dim
        )
        k = self.wk.forward(xin, params, out_dtype=torch.float32).view(
            bsz, seqlen, self.num_kv_heads, self.head_dim
        )
        v = self.wv.forward(xin, params, out_dtype=torch.float32).view(
            bsz, seqlen, self.num_kv_heads, self.head_dim
        )

        if self.indexer is not None:
            attn_mask = self.indexer.forward(x, params)  # (B, T, T) bool
        else:
            attn_mask = torch.tril(
                torch.ones((seqlen, seqlen), dtype=torch.bool, device=x.device)
            ).unsqueeze(0).expand(bsz, -1, -1)

        if self.num_q_heads != self.num_kv_heads:
            rep = self.num_q_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=2)
            v = v.repeat_interleave(rep, dim=2)

        scores = torch.einsum("bthd,bshd->bhts", q, k) * self.scaling
        scores = scores.masked_fill(~attn_mask.unsqueeze(1), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        attn_out = torch.einsum("bhts,bshd->bthd", probs, v).reshape(
            bsz, seqlen, self.num_q_heads * self.head_dim
        )
        return self.wo.forward(attn_out.to(act_dtype), params, out_dtype=out_dtype or self.out_dtype)


class Mistral5LatentMoE(Module):
    """Mistral 5 Latent Shortcut MoE (`down_proj` -> 512E × 2 行列 Clamped SqReLU -> `routed_expert_norm` -> `up_proj` + Shared Expert)。

    全 512 エキスパートの `w1` は同一の `qmap` (`<qmap>.latent`, `latent_dim × latent_dim`) を共有し、
    `convert_model.py` の `group_quant_linears` / `convert_exl3_group` による共有 Hessian バッチ量子化経路へ直接接続される。
    """

    def __init__(
        self,
        config: Config | None,
        key: str,
        hidden_size: int,
        latent_dim: int,
        expert_hidden_dim: int,
        num_experts: int,
        num_experts_per_tok: int,
        num_shared_experts: int = 1,
        routed_scale: float = 3.16,
        clamp_scale: float = 16.0,
        rms_norm_eps: float = 1e-5,
        use_load_balancing_bias: bool = True,
        router_bias_space: str = "score",
        expert_latent_rms_norm: bool = True,
        qmap: str | None = None,
        qbits_key: str = "bits",
        out_dtype: torch.dtype | None = torch.float32,
    ):
        super().__init__(config, key, None)
        self.module_name = "Mistral5LatentMoE"
        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.expert_hidden_dim = int(expert_hidden_dim)
        self.num_experts = int(num_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.num_shared_experts = int(num_shared_experts)
        self.routed_scale = float(routed_scale)
        self.clamp_scale = float(clamp_scale)
        self.rms_norm_eps = float(rms_norm_eps)
        self.use_load_balancing_bias = bool(use_load_balancing_bias)
        self.router_bias_space = str(router_bias_space)
        self.out_dtype = out_dtype
        self.routed_down_calibration = True

        self.gate = Linear(
            config=config,
            key=f"{key}.gate",
            in_features=self.hidden_size,
            out_features=self.num_experts,
            qmap=None,
            pad_to=1,
            out_dtype=torch.float32,
        )
        self.register_submodule(self.gate)

        self.router_biases_key = f"{key}.router_biases"
        self.router_biases: torch.Tensor | None = None

        self.routed_expert_down_proj = Linear(
            config=config,
            key=f"{key}.routed_expert_down_proj",
            in_features=self.hidden_size,
            out_features=self.latent_dim,
            qmap=f"{qmap}.routed_in" if qmap else None,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            qgroup=f"{key}.latent",
        )
        self.register_submodule(self.routed_expert_down_proj)

        self.routed_expert_norm: Mistral5RMSNorm | None = (
            Mistral5RMSNorm(
                config=config,
                key=f"{key}.routed_expert_norm",
                rms_norm_eps=self.rms_norm_eps,
                out_dtype=torch.float32,
            )
            if expert_latent_rms_norm
            else None
        )
        self.register_submodule(self.routed_expert_norm)

        self.routed_expert_up_proj = Linear(
            config=config,
            key=f"{key}.routed_expert_up_proj",
            in_features=self.latent_dim,
            out_features=self.hidden_size,
            qmap=f"{qmap}.routed_out" if qmap else None,
            qbits_key=qbits_key,
            out_dtype=torch.float32,
            trim_padded_out=True,
            qgroup=f"{key}.latent",
        )
        self.register_submodule(self.routed_expert_up_proj)

        # All routed experts share ONE latent-space Hessian for w1 ([latent_dim, latent_dim])
        shared_w1_qmap = f"{qmap}.latent" if qmap else None
        self.expert_w1: list[Linear] = []
        self.expert_w2: list[Linear] = []
        for eid in range(self.num_experts):
            w1 = Linear(
                config=config,
                key=f"{key}.experts.{eid}.w1",
                in_features=self.latent_dim,
                out_features=self.expert_hidden_dim,
                qmap=shared_w1_qmap,
                qbits_key=qbits_key,
                out_dtype=torch.float32,
                trim_padded_out=True,
                qgroup=f"{key}.experts_w1",
            )
            w2 = Linear(
                config=config,
                key=f"{key}.experts.{eid}.w2",
                in_features=self.expert_hidden_dim,
                out_features=self.latent_dim,
                qmap=f"{qmap}.e{eid}.down" if qmap else None,
                qbits_key=qbits_key,
                out_dtype=torch.float32,
                allow_input_padding=True,
                trim_padded_out=True,
                qgroup=f"{key}.experts_w2",
            )
            self.expert_w1.append(w1)
            self.expert_w2.append(w2)
            self.register_submodule(w1)
            self.register_submodule(w2)

        # Alias for pool_sparse_down_hessians() in convert_model.py
        self.downs = self.expert_w2

        if self.num_shared_experts > 0:
            self.shared_experts: Mistral5ClampedReLU2MLP | None = Mistral5ClampedReLU2MLP(
                config=config,
                key=f"{key}.shared_experts",
                hidden_size=self.hidden_size,
                intermediate_size=self.expert_hidden_dim * self.num_shared_experts,
                clamp_scale=self.clamp_scale,
                qmap=f"{qmap}.shared" if qmap else None,
                qbits_key=qbits_key,
                out_dtype=torch.float32,
                select_hq_bits=2,
            )
            self.register_submodule(self.shared_experts)
        else:
            self.shared_experts = None

    @override
    def optimizer_targets(self):
        u = []
        d = []
        for m in self.expert_w1:
            u += m.optimizer_targets()
        for m in self.expert_w2:
            d += m.optimizer_targets()
        u = self.routed_expert_down_proj.optimizer_targets() + u
        d = d + self.routed_expert_up_proj.optimizer_targets()
        if self.shared_experts is not None:
            return [self.shared_experts.optimizer_targets(), [u, d]]
        return [[u, d]]

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        if self.use_load_balancing_bias:
            rb = self.config.stc.get_tensor(
                self.router_biases_key,
                self.device,
                optional=True,
                allow_bf16=True,
                no_defer=True,
            )
            self.router_biases = rb.float() if rb is not None else None
        else:
            self.router_biases = None

    @override
    def unload(self):
        self.router_biases = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.router_biases is not None:
            t[self.router_biases_key] = self.router_biases.contiguous()
        return t

    @override
    def weights_numel(self):
        extra = self.num_experts if self.use_load_balancing_bias else 0
        return super().weights_numel() + extra

    def route(
        self,
        router_input: torch.Tensor,
        params: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """NORMALIZED_SIGMOID ルーティング（`score`/`logit` バイアス空間・`routed_scale`）。"""
        act_dtype = torch.float32 if not router_input.is_cuda else torch.half
        logits = self.gate.forward(router_input.to(act_dtype), params, out_dtype=torch.float32)
        scores = torch.sigmoid(logits)
        if self.router_biases is not None:
            bias = self.router_biases.to(device=logits.device, dtype=torch.float32).unsqueeze(0)
            keys = (logits + bias) if self.router_bias_space == "logit" else (scores + bias)
        else:
            keys = scores

        k = min(self.num_experts_per_tok, self.num_experts)
        topk_ids = torch.topk(keys, k=k, dim=-1).indices
        topk_weights = scores.gather(1, topk_ids)
        topk_weights = (topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scale
        return topk_ids, topk_weights

    @staticmethod
    def _accumulate_routed_rows(
        down: Linear,
        rows: list,
        data: dict,
        device: torch.device,
        *,
        consume: bool,
    ) -> None:
        """退避済みの routed_rows を 8192 行チャンクで `data["H"]` へ集計する。"""
        tmp_capture = {down.qmap: data}
        idx = 0
        while rows if consume else idx < len(rows):
            end = 0 if consume else idx
            size = 0
            while end < len(rows) and size < 8192:
                size += rows[end][0].shape[0]
                end += 1
            if consume:
                chunk = rows[:end]
                del rows[:end]
            else:
                chunk = rows[idx:end]
                idx = end
            if len(chunk) == 1:
                inputs = chunk[0][0].to(device)
            else:
                inputs = torch.cat([x for x, _ in chunk]).to(device)
            params = {"capture": tmp_capture}
            if any(mask is not None for _, mask in chunk):
                params["token_mask"] = torch.cat([
                    mask if mask is not None else torch.ones(x.shape[0])
                    for x, mask in chunk
                ]).to(device)
            down.capture_H(inputs, params)

    @staticmethod
    def _needs_sparse_pool(downs: list[Linear], capture: dict, min_rows: int) -> bool:
        """いずれかの専門家で有効行数が `min_rows` 未満になり得るか判定する。"""
        for down in downs:
            rows = capture.get(down.qmap, {}).get("routed_rows", [])
            raw_count = 0
            for x, mask in rows:
                if mask is not None:
                    return True
                raw_count += x.shape[0]
            if raw_count < min_rows:
                return True
        for down in downs:
            rows = capture.get(down.qmap, {}).get("routed_rows", [])
            valid = 0
            for x, _ in rows:
                if torch.isfinite(x).all():
                    valid += x.shape[0]
                else:
                    valid += int(torch.isfinite(x).all(dim=1).sum().item())
                if valid >= min_rows:
                    break
            if valid < min_rows:
                return True
        return False

    def _materialize_one_down(
        self,
        down: Linear,
        entry: dict,
        device: torch.device | int | str | None = None,
    ) -> dict:
        """1 専門家分の `routed_rows` を即時消費して FP32 Hessian を生成し、必要に応じて疎プーリングを適用する。"""
        target_device = torch.device(device) if device is not None else (down.device or torch.device("cpu"))
        rows = entry.pop("routed_rows", [])
        data = {
            "H": torch.zeros(down.in_features, down.in_features, dtype=torch.float32, device=target_device),
            "first_key": down.key,
            "count": 0,
            "finalized": False,
            "num_total": 0,
            "inf_nan": torch.zeros(2, dtype=torch.long, device=target_device),
            "device": target_device,
        }
        self._accumulate_routed_rows(down, rows, data, target_device, consume=True)
        infs, nans = data["inf_nan"][0].item(), data["inf_nan"][1].item()
        if infs or nans:
            numel = data["num_total"]
            print(f" !! Warning: {down.qmap} state has {infs:,} inf values and {nans:,} NaN values (out of {numel:,})")

        pool_state = entry.pop("pool_state", None)
        counted = entry.pop("_pool_counted", False)
        if isinstance(pool_state, dict):
            with pool_state["lock"]:
                pooled = pool_state.get("pooled")
                total = pool_state.get("total", 0)
                min_rows = pool_state.get("min_rows", 1024)
            if pooled is not None and total and data["count"] < min_rows:
                data["H"].add_(pooled.to(target_device), alpha=min_rows - data["count"])
                data["count"] = min_rows
            del pooled
            if counted:
                with pool_state["lock"]:
                    pool_state["remaining"] -= 1
                    if pool_state["remaining"] <= 0:
                        pool_state["pooled"] = None
        entry.clear()
        return data

    def prepare_streaming_down_hessians(self, capture: dict, min_rows: int = 1024) -> None:
        """512 専門家の w2 Hessian を一括展開せず、バッチ量子化時のオンザフライ生成へ切り替える。

        疎な専門家 (`count < min_rows`) が存在する場合のみ、単一の共有 `[D, D]` バッファで
        `pool_sparse_down_hessians` と数式上完全に同一の `pooled` 行列（64 MiB）を事前集計する。
        """
        downs = [down for down in self.downs if down.qmap and down.device is not None]
        if not downs:
            return
        has_materialized = any("H" in capture.get(d.qmap, {}) for d in downs)
        has_deferred = any("routed_rows" in capture.get(d.qmap, {}) for d in downs)
        if has_materialized and not has_deferred:
            pool_sparse_down_hessians(self.downs, capture, min_rows=min_rows)
            return

        pooled = None
        total = 0
        if self._needs_sparse_pool(downs, capture, min_rows):
            width = downs[0].in_features
            pool_device = downs[0].device
            pooled_acc = torch.zeros((width, width), dtype=torch.float32, device=pool_device)
            tmp_H = torch.zeros((width, width), dtype=torch.float32, device=pool_device)
            has_sparse = False
            for down in downs:
                rows = capture.get(down.qmap, {}).get("routed_rows", [])
                if not rows:
                    has_sparse = True
                    continue
                tmp_H.zero_()
                tmp_data = {
                    "H": tmp_H,
                    "first_key": down.key,
                    "count": 0,
                    "finalized": False,
                    "num_total": 0,
                    "inf_nan": torch.zeros(2, dtype=torch.long, device=pool_device),
                    "device": pool_device,
                }
                self._accumulate_routed_rows(down, rows, tmp_data, pool_device, consume=False)
                if tmp_data["count"] < min_rows:
                    has_sparse = True
                if tmp_data["count"]:
                    pooled_acc.add_(tmp_H)
                    total += tmp_data["count"]
            del tmp_H
            if has_sparse and total:
                pooled_acc.div_(total)
                pooled = pooled_acc.cpu()
            else:
                total = 0
            del pooled_acc

        pool_state = {
            "pooled": pooled,
            "total": total,
            "min_rows": min_rows,
            "remaining": len(downs),
            "lock": threading.Lock(),
        }
        for down in downs:
            rows = capture.pop(down.qmap, {}).get("routed_rows", [])
            entry: dict = {
                "routed_rows": rows,
                "pool_state": pool_state,
                "_pool_counted": True,
                "release_after_use": True,
                "first_key": down.key,
            }

            def _materialize(device=None, _down=down, _entry=entry):
                return self._materialize_one_down(_down, _entry, device)

            entry["deferred_materialize"] = _materialize
            capture[down.qmap] = entry

    def materialize_down_hessians(self, capture: dict) -> None:
        """全 GPU の校正行をまとめ、専門家ごとに 1 枚ずつ FP32 Hessian を作る。"""
        for down in self.downs:
            if not down.qmap or down.device is None:
                continue
            rows = capture.pop(down.qmap, {}).get("routed_rows", [])
            data = down.init_H_data(True)
            capture[down.qmap] = data
            self._accumulate_routed_rows(down, rows, data, down.device, consume=True)
            data["H"] = data["H"].cpu()

    def forward_dual(
        self,
        ffn_input: torch.Tensor,
        shortcut_input: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        orig_shape = ffn_input.shape
        x_ffn = ffn_input.reshape(-1, self.hidden_size)
        x_short = shortcut_input.reshape(-1, self.hidden_size)
        num_tokens = x_short.shape[0]
        act_dtype = torch.float32 if not x_short.is_cuda else torch.half

        topk_ids, topk_weights = self.route(x_short, params)

        # Optional expert heat tracking for convert_model.py
        counts = params.get("expert_heat_counts")
        if counts is not None:
            mask = params.get("token_mask")
            if mask is None:
                hits = torch.bincount(topk_ids.reshape(-1), minlength=self.num_experts)
            else:
                mw = mask.to(device=topk_ids.device, dtype=torch.float32).reshape(-1, 1)
                hits = torch.bincount(
                    topk_ids.reshape(-1),
                    mw.expand_as(topk_ids).reshape(-1),
                    minlength=self.num_experts,
                )
            names = tuple(f"{self.key}.experts.{eid}" for eid in range(self.num_experts))
            if names in counts:
                counts[names].add_(hits)
            else:
                counts[names] = hits

        latent = self.routed_expert_down_proj.forward(
            x_short.to(act_dtype), params, out_dtype=torch.float32
        )

        # Capture shared latent-space Hessian H_up ONCE across all tokens (all 512 experts share qmap)
        w1_params = params
        flat_token_mask = None
        if "capture" in params:
            if self.expert_w1 and self.expert_w1[0].qmap:
                self.expert_w1[0].capture_H(latent.to(act_dtype), params)
            w1_params = {k: v for k, v in params.items() if k != "capture"}
            if params.get("token_mask") is not None:
                tm = params["token_mask"].reshape(-1)
                if tm.shape[0] != num_tokens:
                    raise ValueError("ルーティング前の行数とマスク長が一致しません")
                flat_token_mask = tm.to(device=latent.device)

        routed_latent = torch.zeros(
            (num_tokens, self.latent_dim), dtype=torch.float32, device=latent.device
        )

        flat_experts = topk_ids.reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        k = topk_ids.shape[1]
        flat_tokens = torch.arange(num_tokens, device=latent.device, dtype=torch.long).repeat_interleave(k)

        order = flat_experts.argsort()
        token_sorted = flat_tokens[order]
        weight_sorted = flat_weights[order]
        expert_counts = torch.bincount(flat_experts, minlength=self.num_experts).tolist()

        start = 0
        for eid, cnt in enumerate(expert_counts):
            if cnt == 0:
                continue
            end = start + cnt
            tok_idx = token_sorted[start:end]
            w_tok = weight_sorted[start:end].unsqueeze(1)
            cur = latent.index_select(0, tok_idx)
            if flat_token_mask is not None:
                down_params = {**params, "token_mask": flat_token_mask.index_select(0, tok_idx)}
            else:
                down_params = params
            h = self.expert_w1[eid].forward(cur.to(act_dtype), w1_params, out_dtype=torch.float32)
            h = clamped_relu2(h, self.clamp_scale)
            down = self.expert_w2[eid]
            h = h.to(act_dtype)
            if down.qmap and "capture" in params and params.get("defer_routed_down", False):
                rows = params["capture"].setdefault(down.qmap, {"routed_rows": []})["routed_rows"]
                mask = down_params.get("token_mask")
                rows.append((h.cpu(), None if mask is None else mask.cpu()))
                down_params = w1_params
            e_out = down.forward(h, down_params, out_dtype=torch.float32)
            routed_latent.index_add_(0, tok_idx, e_out * w_tok)
            start = end

        if self.routed_expert_norm is not None:
            routed_latent = self.routed_expert_norm.forward(
                routed_latent, params, out_dtype=torch.float32
            )
        routed_out = self.routed_expert_up_proj.forward(
            routed_latent.to(act_dtype), params, out_dtype=torch.float32
        )

        if self.shared_experts is not None:
            shared_out = self.shared_experts.forward(x_ffn, params, out_dtype=torch.float32)
            total = routed_out + shared_out
        else:
            total = routed_out

        total = total.reshape(orig_shape)
        target = out_dtype or self.out_dtype
        return total.to(target) if target is not None else total

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return self.forward_dual(x, x, params, out_dtype=out_dtype)


class Mistral5Block(Module):
    """Mistral 5 の 1 物理ブロック (`layers.<sublayer_idx>`): Pure GDP / Dense / DSA+MoE / GDP+MoE。"""

    def __init__(
        self,
        config: Mistral5Config,
        spec: Mistral5PhysicalBlockSpec,
        key: str,
        qbits_key: str = "bits",
    ):
        super().__init__(config, key, None)
        self.module_name = f"Mistral5Block[{spec.block_kind}]"
        self.spec = spec
        self.layer_idx = spec.block_idx
        self.sublayer_idx = spec.sublayer_idx

        num_streams = config.num_residual_streams
        hidden_size = config.hidden_size
        max_forget = config.wide_residual_max_forget
        eps = config.rms_norm_eps

        # Mixer branch (GDP or DSA NoPE MQA)
        if spec.mixer is not None:
            self.attention_connection: Mistral5WideResidualConnection | None = Mistral5WideResidualConnection(
                config=config,
                key=f"{key}.attention_connection",
                num_streams=num_streams,
                hidden_size=hidden_size,
                max_forget=max_forget,
            )
            self.attention_norm: Mistral5RMSNorm | None = Mistral5RMSNorm(
                config=config,
                key=f"{key}.attention_norm",
                rms_norm_eps=eps,
                out_dtype=torch.float32,
            )
            if spec.mixer == "gdp":
                self.attention: Mistral5GDPAttention | Mistral5DSAAttention | None = Mistral5GDPAttention(
                    config=config,
                    key=f"{key}.attention",
                    layer_idx=spec.block_idx,
                    hidden_size=hidden_size,
                    n_qk_heads=config.gdp_num_qk_heads,
                    n_v_heads=config.gdp_num_v_heads,
                    qk_head_dim=config.gdp_qk_head_dim,
                    v_head_dim=config.gdp_v_head_dim,
                    conv_kernel_size=config.gdp_conv_kernel_size,
                    num_householder=config.gdp_num_householder,
                    rms_norm_eps=eps,
                    decay_lower_bound=config.gdp_decay_lower_bound,
                    qmap=f"{key}.attn",
                    qbits_key=qbits_key,
                    out_dtype=torch.float32,
                )
            else:
                self.attention = Mistral5DSAAttention(
                    config=config,
                    key=f"{key}.attention",
                    layer_idx=spec.block_idx,
                    hidden_size=hidden_size,
                    num_q_heads=config.num_q_heads,
                    num_kv_heads=config.num_kv_heads,
                    head_dim=config.head_dim,
                    has_indexer=spec.has_indexer,
                    dsa_n_heads=config.dsa_n_heads,
                    dsa_head_dim=config.dsa_head_dim,
                    dsa_topk=config.dsa_topk,
                    dsa_norm_eps=config.dsa_norm_eps,
                    qmap=f"{key}.attn",
                    qbits_key=qbits_key,
                    out_dtype=torch.float32,
                )
            self.register_submodule(self.attention_connection)
            self.register_submodule(self.attention_norm)
            self.register_submodule(self.attention)
        else:
            self.attention_connection = None
            self.attention_norm = None
            self.attention = None

        # FFN branch (Dense or Shortcut Latent MoE)
        if spec.ffn is not None:
            self.ffn_connection: Mistral5WideResidualConnection | None = Mistral5WideResidualConnection(
                config=config,
                key=f"{key}.ffn_connection",
                num_streams=num_streams,
                hidden_size=hidden_size,
                max_forget=max_forget,
            )
            self.ffn_norm: Mistral5RMSNorm | None = Mistral5RMSNorm(
                config=config,
                key=f"{key}.ffn_norm",
                rms_norm_eps=eps,
                out_dtype=torch.float32,
            )
            self.register_submodule(self.ffn_connection)
            self.register_submodule(self.ffn_norm)

            if spec.ffn == "dense":
                self.shortcut_moe_reader: Mistral5WideResidualReadout | None = None
                self.shortcut_moe_pre_norm: Mistral5RMSNorm | None = None
                self.dense_ffn: Mistral5ClampedReLU2MLP | None = Mistral5ClampedReLU2MLP(
                    config=config,
                    key=f"{key}.ffn.ffn",
                    hidden_size=hidden_size,
                    intermediate_size=config.intermediate_size,
                    clamp_scale=config.squared_relu_tanh_clamp_scale,
                    qmap=f"{key}.ffn",
                    qbits_key=qbits_key,
                    out_dtype=torch.float32,
                    select_hq_bits=2,
                )
                self.moe: Mistral5LatentMoE | None = None
                self.register_submodule(self.dense_ffn)
            else:
                if spec.shortcut_moe:
                    self.shortcut_moe_reader = Mistral5WideResidualReadout(
                        config=config,
                        key=f"{key}.shortcut_moe_reader",
                        num_streams=num_streams,
                        hidden_size=hidden_size,
                        tensor_subkey="read_logit",
                        out_dtype=torch.float32,
                    )
                    self.shortcut_moe_pre_norm = Mistral5RMSNorm(
                        config=config,
                        key=f"{key}.shortcut_moe_pre_norm",
                        rms_norm_eps=eps,
                        out_dtype=torch.float32,
                    )
                    self.register_submodule(self.shortcut_moe_reader)
                    self.register_submodule(self.shortcut_moe_pre_norm)
                else:
                    self.shortcut_moe_reader = None
                    self.shortcut_moe_pre_norm = None

                self.dense_ffn = None
                self.moe = Mistral5LatentMoE(
                    config=config,
                    key=key,
                    hidden_size=hidden_size,
                    latent_dim=config.expert_latent_dim,
                    expert_hidden_dim=config.moe_intermediate_size,
                    num_experts=config.num_experts,
                    num_experts_per_tok=config.num_experts_per_tok,
                    num_shared_experts=config.num_shared_experts,
                    routed_scale=config.routed_scale,
                    clamp_scale=config.squared_relu_tanh_clamp_scale,
                    rms_norm_eps=eps,
                    use_load_balancing_bias=config.use_load_balancing_bias,
                    router_bias_space=config.router_bias_space,
                    expert_latent_rms_norm=config.expert_latent_rms_norm,
                    qmap=f"{key}.moe",
                    qbits_key=qbits_key,
                    out_dtype=torch.float32,
                )
                self.register_submodule(self.moe)
        else:
            self.ffn_connection = None
            self.ffn_norm = None
            self.shortcut_moe_reader = None
            self.shortcut_moe_pre_norm = None
            self.dense_ffn = None
            self.moe = None

    @override
    def optimizer_targets(self):
        targets = []
        if self.attention is not None:
            targets += self.attention.optimizer_targets()
        if self.dense_ffn is not None:
            targets += self.dense_ffn.optimizer_targets()
        if self.moe is not None:
            targets += self.moe.optimizer_targets()
        return targets

    @override
    def forward(
        self,
        streams: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        # Shortcut MoE reads the pre-mixer residual streams (before mixer write)
        shortcut_in = None
        if self.moe is not None and self.shortcut_moe_reader is not None:
            shortcut_raw = self.shortcut_moe_reader.forward(streams, params, out_dtype=torch.float32)
            shortcut_in = self.shortcut_moe_pre_norm.forward(shortcut_raw, params, out_dtype=torch.float32)

        if self.attention is not None:
            mixer_in = self.attention_connection.read(streams)
            mixer_in = self.attention_norm.forward(mixer_in, params, out_dtype=torch.float32)
            mixer_out = self.attention.forward(mixer_in, params, out_dtype=torch.float32)
            streams = self.attention_connection.write(streams, mixer_out)

        if self.dense_ffn is not None:
            ffn_in = self.ffn_connection.read(streams)
            ffn_in = self.ffn_norm.forward(ffn_in, params, out_dtype=torch.float32)
            ffn_out = self.dense_ffn.forward(ffn_in, params, out_dtype=torch.float32)
            streams = self.ffn_connection.write(streams, ffn_out)
        elif self.moe is not None:
            ffn_in = self.ffn_connection.read(streams)
            ffn_in = self.ffn_norm.forward(ffn_in, params, out_dtype=torch.float32)
            if shortcut_in is None:
                shortcut_in = ffn_in
            ffn_out = self.moe.forward_dual(ffn_in, shortcut_in, params, out_dtype=torch.float32)
            streams = self.ffn_connection.write(streams, ffn_out)

        return streams.to(out_dtype) if out_dtype is not None else streams


class Mistral5MTPLayer(Module):
    """単一残差ストリームの Mistral 5 MTP デコーダ層 (`mtp_layers.0`: DSA NoPE MQA + Shortcut Latent MoE)。"""

    def __init__(
        self,
        config: Mistral5Config,
        key: str = "mtp_layers.0",
        layer_idx: int = 0,
        qbits_key: str = "mtp_bits",
    ):
        super().__init__(config, key, None)
        self.module_name = "Mistral5MTPLayer"
        self.layer_idx = layer_idx
        eps = config.rms_norm_eps
        hidden_size = config.hidden_size
        mtp_dsa = config.mtp_dsa or {}

        self.attention_norm = Mistral5RMSNorm(
            config=config,
            key=f"{key}.attention_norm",
            rms_norm_eps=eps,
            out_dtype=torch.float32,
        )
        self.attention = Mistral5DSAAttention(
            config=config,
            key=f"{key}.attention",
            layer_idx=layer_idx,
            hidden_size=hidden_size,
            num_q_heads=config.num_q_heads,
            num_kv_heads=config.num_kv_heads,
            head_dim=config.head_dim,
            has_indexer=bool(mtp_dsa),
            dsa_n_heads=int(mtp_dsa.get("n_heads", config.dsa_n_heads)),
            dsa_head_dim=int(mtp_dsa.get("head_dim", config.dsa_head_dim)),
            dsa_topk=int(mtp_dsa.get("topk", config.dsa_topk)),
            dsa_norm_eps=float(mtp_dsa.get("norm_eps", config.dsa_norm_eps)),
            qmap=f"{key}.attn",
            qbits_key=qbits_key,
            out_dtype=torch.float32,
        )
        self.ffn_norm = Mistral5RMSNorm(
            config=config,
            key=f"{key}.ffn_norm",
            rms_norm_eps=eps,
            out_dtype=torch.float32,
        )
        self.register_submodule(self.attention_norm)
        self.register_submodule(self.attention)
        self.register_submodule(self.ffn_norm)

        self.has_shortcut = bool(config.mtp_shortcut_moe)
        if config.mtp_is_moe:
            if self.has_shortcut:
                self.shortcut_moe_pre_norm: Mistral5RMSNorm | None = Mistral5RMSNorm(
                    config=config,
                    key=f"{key}.shortcut_moe_pre_norm",
                    rms_norm_eps=eps,
                    out_dtype=torch.float32,
                )
                self.register_submodule(self.shortcut_moe_pre_norm)
            else:
                self.shortcut_moe_pre_norm = None
            self.moe: Mistral5LatentMoE | None = Mistral5LatentMoE(
                config=config,
                key=key,
                hidden_size=hidden_size,
                latent_dim=config.expert_latent_dim,
                expert_hidden_dim=config.moe_intermediate_size,
                num_experts=config.num_experts,
                num_experts_per_tok=config.num_experts_per_tok,
                num_shared_experts=config.num_shared_experts,
                routed_scale=config.routed_scale,
                clamp_scale=config.squared_relu_tanh_clamp_scale,
                rms_norm_eps=eps,
                use_load_balancing_bias=config.use_load_balancing_bias,
                router_bias_space=config.router_bias_space,
                expert_latent_rms_norm=config.expert_latent_rms_norm,
                qmap=f"{key}.moe",
                qbits_key=qbits_key,
                out_dtype=torch.float32,
            )
            self.dense_ffn: Mistral5ClampedReLU2MLP | None = None
            self.register_submodule(self.moe)
        else:
            self.shortcut_moe_pre_norm = None
            self.moe = None
            self.dense_ffn = Mistral5ClampedReLU2MLP(
                config=config,
                key=f"{key}.ffn.ffn",
                hidden_size=hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.squared_relu_tanh_clamp_scale,
                qmap=f"{key}.ffn",
                qbits_key=qbits_key,
                out_dtype=torch.float32,
            )
            self.register_submodule(self.dense_ffn)

    @override
    def optimizer_targets(self):
        targets = self.attention.optimizer_targets()
        if self.moe is not None:
            targets += self.moe.optimizer_targets()
        if self.dense_ffn is not None:
            targets += self.dense_ffn.optimizer_targets()
        return targets

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        shortcut_raw = x
        normed_attn = self.attention_norm.forward(x, params, out_dtype=torch.float32)
        attn_out = self.attention.forward(normed_attn, params, out_dtype=torch.float32)
        residual = x.float() + attn_out.float()
        normed_ffn = self.ffn_norm.forward(residual, params, out_dtype=torch.float32)
        if self.moe is not None:
            if self.has_shortcut and self.shortcut_moe_pre_norm is not None:
                routed_in = self.shortcut_moe_pre_norm.forward(shortcut_raw, params, out_dtype=torch.float32)
            else:
                routed_in = normed_ffn
            ffn_out = self.moe.forward_dual(normed_ffn, routed_in, params, out_dtype=torch.float32)
        else:
            ffn_out = self.dense_ffn.forward(normed_ffn, params, out_dtype=torch.float32)
        out = residual + ffn_out.float()
        return out.to(out_dtype) if out_dtype is not None else out


class Mistral5Config(Config):
    arch_string = MISTRAL5_ARCH_STRING

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        self.directory = directory
        self.params_filename = os.path.join(directory, "params.json")
        self.config_filename = os.path.join(directory, "config.json")

        raw_params: dict | None = None
        raw_hf: dict | None = None
        if os.path.isfile(self.params_filename):
            with open(self.params_filename, encoding="utf-8") as f:
                raw_params = json.load(f)
        if os.path.isfile(self.config_filename):
            with open(self.config_filename, encoding="utf-8") as f:
                raw_hf = json.load(f)
            if raw_params is None:
                if isinstance(raw_hf.get("mistral5_params"), dict):
                    raw_params = raw_hf["mistral5_params"]
                elif is_mistral5_params_dict(raw_hf):
                    raw_params = raw_hf

        if not isinstance(raw_params, dict):
            raise ValueError(f"Mistral 5 の params.json または互換 config.json が見つかりません: {directory}")

        self.params_dict: dict = raw_params
        self.config_dict: dict = raw_hf if isinstance(raw_hf, dict) else self._build_hf_config_dict(raw_params)
        self.architecture = MISTRAL5_ARCH_STRING
        self.uuid = __import__("uuid").uuid4()

        # Collect safetensors (supports both consolidated.safetensors.index.json and model.safetensors.index.json)
        from ..model.config import SafetensorsCollection
        self.stc = SafetensorsCollection(
            directory,
            kwargs.get("load_method"),
            self.get_tensor_name_fixes(),
        )

        # Core dimensions
        self.hidden_size = int(raw_params["dim"])
        self.num_sublayers = int(raw_params["n_layers"])
        self.head_dim = int(raw_params["head_dim"])
        self.intermediate_size = int(raw_params["hidden_dim"])
        self.num_q_heads = int(raw_params["n_heads"])
        self.num_kv_heads = int(raw_params["n_kv_heads"])
        self.rms_norm_eps = float(raw_params.get("norm_eps", 1e-5))
        self.vocab_size = int(raw_params["vocab_size"])
        self.tie_word_embeddings = bool(raw_params.get("tied_embeddings", False))
        self.max_position_embeddings = int(raw_params.get("max_position_embeddings", 1048576))
        self.nope = raw_params.get("nope", "nope")
        self.ffn_type = str(raw_params.get("ffn_type", "squared_relu"))
        self.squared_relu_tanh_clamp_scale = float(
            raw_params.get("squared_relu_tanh_clamp_scale", 16.0)
        )
        self.unemb_logits_in_fp32 = bool(raw_params.get("unemb_logits_in_fp32", True))
        self.hybrid_layer_pattern = str(raw_params["hybrid_layer_pattern"])

        # Wide residual
        residual_cfg = raw_params.get("residual") or {}
        wide_cfg = residual_cfg.get("wide_residual") or {}
        retention_cfg = wide_cfg.get("retention") or {}
        self.num_residual_streams = int(wide_cfg.get("num_residuals", 3))
        self.wide_embedding = bool(wide_cfg.get("wide_embedding", False))
        self.wide_residual_max_forget = float(retention_cfg.get("max_forget", 0.1))

        # GDP
        gdp_cfg = raw_params.get("gdp") or {}
        decay_cfg = gdp_cfg.get("decay") or {}
        self.gdp_num_qk_heads = int(gdp_cfg.get("n_qk_heads", 24))
        self.gdp_num_v_heads = int(gdp_cfg.get("n_v_heads", self.gdp_num_qk_heads))
        self.gdp_qk_head_dim = int(gdp_cfg.get("qk_head_dim", 128))
        self.gdp_v_head_dim = int(gdp_cfg.get("v_head_dim", 64))
        self.gdp_conv_kernel_size = int(gdp_cfg.get("conv_kernel_size", 4))
        self.gdp_output_gate = str(gdp_cfg.get("output_gate", "mamba2"))
        self.gdp_decay_activation = str(decay_cfg.get("activation", "softplus"))
        self.gdp_decay_lower_bound = decay_cfg.get("lower_bound", None)
        self.gdp_num_householder = int(gdp_cfg.get("num_householder", 3))

        # DSA
        dsa_cfg = raw_params.get("dsa") or {}
        self.has_dsa = bool(dsa_cfg)
        self.dsa_topk = int(dsa_cfg.get("topk", 2048))
        self.dsa_n_heads = int(dsa_cfg.get("n_heads", 4))
        self.dsa_head_dim = int(dsa_cfg.get("head_dim", 128))
        self.dsa_norm_eps = float(dsa_cfg.get("norm_eps", 1e-6))
        self.dsa_fp8_indexer = bool(dsa_cfg.get("fp8_indexer", True))
        self.dsa_fp8_kv_cache = bool(dsa_cfg.get("fp8_kv_cache", True))
        self.dsa_sharing = dsa_cfg.get("sharing", None)

        # MoE
        moe_cfg = raw_params.get("moe") or {}
        self.num_experts = int(moe_cfg.get("num_experts", 512))
        self.num_experts_per_tok = int(moe_cfg.get("num_experts_per_tok", 10))
        self.routed_scale = float(moe_cfg.get("routed_scale", 3.16))
        self.moe_intermediate_size = int(moe_cfg.get("expert_hidden_dim", 4096))
        self.num_shared_experts = int(moe_cfg.get("num_shared_experts", 1))
        self.expert_latent_dim = int(moe_cfg.get("expert_latent_dim", 768))
        self.expert_latent_rms_norm = bool(moe_cfg.get("expert_latent_rms_norm", True))
        self.shortcut_moe_pos1 = bool(moe_cfg.get("shortcut_moe_pos1", True))
        self.experts_fake_quant = moe_cfg.get("experts_fake_quant", None)
        self.renorm_strategy = str(moe_cfg.get("renorm_strategy", "NORMALIZED_SIGMOID"))
        self.use_load_balancing_bias = bool(moe_cfg.get("use_load_balancing_bias", True))
        self.router_bias_space = str(moe_cfg.get("router_bias_space", "score"))

        # Physical blocks from hybrid_layer_pattern
        self.block_specs = parse_mistral5_physical_blocks(
            self.hybrid_layer_pattern,
            shortcut_moe_pos1=self.shortcut_moe_pos1,
            dsa_sharing=self.dsa_sharing,
            has_dsa=self.has_dsa,
        )
        self.num_hidden_layers = len(self.block_specs)

        # MTP (optional)
        mtp_cfg = raw_params.get("mtp") or {}
        self.mtp_n_layers = int(mtp_cfg.get("n_layers", 0)) if mtp_cfg else 0
        self.mtp_depth = int(mtp_cfg.get("depth", 0)) if mtp_cfg else 0
        self.mtp_norm_strategy = str(mtp_cfg.get("norm_strategy", "megatron"))
        self.mtp_is_moe = bool(mtp_cfg.get("is_moe", True))
        self.mtp_shortcut_moe = bool(mtp_cfg.get("shortcut_moe", True))
        self.mtp_dsa = mtp_cfg.get("dsa") if isinstance(mtp_cfg.get("dsa"), dict) else {}
        self.has_mtp = bool(
            self.mtp_n_layers > 0
            and (
                self.stc.has_tensor("mtp_linear.weight")
                or self.stc.has_tensor("mtp_linear.trellis")
                or self.stc.has_tensor("mtp_layers.0.attention_norm.weight")
            )
        )

        # Standard Config attributes
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.eos_token_id_list = [2]
        self.pad_token_id = 0
        self.initializer_range = 0.02
        self.pos_encoding_mode = "NONE"
        self.g_rope = None
        self.rope_settings = None
        self.load_isq = False
        self.layer_map = None
        self.layer_map_str = None
        from ..model.config import InferParams
        self.infer_params = InferParams()

        self.model_classes: dict[str, type] = {"text": Mistral5Model}
        if self.has_mtp:
            self.model_classes["mtp"] = Mistral5MTPModel

    @staticmethod
    def _build_hf_config_dict(raw_params: dict) -> dict:
        specs = parse_mistral5_physical_blocks(
            raw_params["hybrid_layer_pattern"],
            shortcut_moe_pos1=bool((raw_params.get("moe") or {}).get("shortcut_moe_pos1", True)),
            dsa_sharing=(raw_params.get("dsa") or {}).get("sharing"),
            has_dsa=bool(raw_params.get("dsa")),
        )
        return {
            "architectures": [MISTRAL5_ARCH_STRING],
            "model_type": MISTRAL5_MODEL_TYPE,
            "vocab_size": int(raw_params["vocab_size"]),
            "hidden_size": int(raw_params["dim"]),
            "intermediate_size": int(raw_params["hidden_dim"]),
            "num_hidden_layers": len(specs),
            "num_sublayers": int(raw_params["n_layers"]),
            "num_attention_heads": int(raw_params["n_heads"]),
            "num_key_value_heads": int(raw_params["n_kv_heads"]),
            "head_dim": int(raw_params["head_dim"]),
            "rms_norm_eps": float(raw_params.get("norm_eps", 1e-5)),
            "max_position_embeddings": int(raw_params.get("max_position_embeddings", 1048576)),
            "tie_word_embeddings": bool(raw_params.get("tied_embeddings", False)),
            "hybrid_layer_pattern": raw_params["hybrid_layer_pattern"],
            "mistral5_params": raw_params,
        }

    def to_hf_config_dict(self) -> dict:
        return self._build_hf_config_dict(self.params_dict)


class Mistral5Output(Linear):
    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        return super().forward(x.half() if x.is_cuda else x, params, out_dtype)


class Mistral5Model(Model):
    config_class = Mistral5Config

    def __init__(self, config: Mistral5Config, **kwargs):
        super().__init__(config, **kwargs)

        self.modules += [
            Embedding(
                config=config,
                key="tok_embeddings",
                vocab_size=config.vocab_size,
                hidden_size=config.hidden_size,
                out_dtype=torch.float32,
            ),
            Mistral5WideResidualExpand(
                config=config,
                key="wide_residual_expand",
                num_streams=config.num_residual_streams,
            ),
        ]

        self.first_block_idx = len(self.modules)
        for spec in config.block_specs:
            self.modules.append(
                Mistral5Block(
                    config=config,
                    spec=spec,
                    key=f"layers.{spec.sublayer_idx}",
                    qbits_key="bits",
                )
            )
        self.last_kv_module_idx = len(self.modules) - 1

        self.modules += [
            Mistral5WideResidualReadout(
                config=config,
                key="wide_residual_readout",
                num_streams=config.num_residual_streams,
                hidden_size=config.hidden_size,
                tensor_subkey="read_logit",
                out_dtype=torch.float32,
            ),
            Mistral5RMSNorm(
                config=config,
                key="norm",
                rms_norm_eps=config.rms_norm_eps,
                out_dtype=torch.float32,
            ),
            Mistral5Output(
                config=config,
                key="output",
                qbits_key="head_bits",
                in_features=config.hidden_size,
                out_features=config.vocab_size,
                qmap="block",
                out_dtype=torch.float32,
                trim_padded_out=True,
                caps={"logits_output": True},
            ),
        ]
        self.logit_layer_idx = len(self.modules) - 1
        self.caps.update({"linear_attn": True, "supports_tp": False})

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return input_ids

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        p = "<s>"
        if system_prompt:
            p += f"[SYSTEM_PROMPT]{system_prompt}[/SYSTEM_PROMPT]"
        p += f"[INST]{prompt}[/INST]"
        return p


class Mistral5MTPModel(Model):
    config_class = Mistral5Config

    def __init__(self, config: Mistral5Config, **kwargs):
        super().__init__(config, **kwargs)
        eps = config.rms_norm_eps
        h = config.hidden_size

        if config.mtp_norm_strategy == "megatron":
            self.modules += [
                Mistral5RMSNorm(config=config, key="mtp_norm_e", rms_norm_eps=eps, out_dtype=torch.float32),
                Mistral5RMSNorm(config=config, key="mtp_norm_h", rms_norm_eps=eps, out_dtype=torch.float32),
            ]
        self.modules.append(
            Linear(
                config=config,
                key="mtp_linear",
                qbits_key="mtp_bits",
                in_features=2 * h,
                out_features=h,
                qmap="mtp.linear",
                out_dtype=torch.float32,
                trim_padded_out=True,
                select_hq_bits=2,
                qgroup="mtp_linear",
            )
        )
        for i in range(config.mtp_n_layers):
            self.modules.append(
                Mistral5MTPLayer(
                    config=config,
                    key=f"mtp_layers.{i}",
                    layer_idx=i,
                    qbits_key="mtp_bits",
                )
            )
        self.modules.append(
            Mistral5RMSNorm(config=config, key="mtp_norm", rms_norm_eps=eps, out_dtype=torch.float32)
        )

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return input_ids

    def forward_mtp_step(
        self,
        embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        params: dict | None = None,
    ) -> torch.Tensor:
        p = {} if params is None else params
        idx = 0
        if self.config.mtp_norm_strategy == "megatron":
            embeds = self.modules[0].forward(embeds, p, out_dtype=torch.float32)
            hidden_states = self.modules[1].forward(hidden_states, p, out_dtype=torch.float32)
            idx = 2
        act_dtype = torch.float32 if not embeds.is_cuda else torch.half
        x = self.modules[idx].forward(
            torch.cat((embeds, hidden_states), dim=-1).to(act_dtype),
            p,
            out_dtype=torch.float32,
        )
        idx += 1
        for _ in range(self.config.mtp_n_layers):
            x = self.modules[idx].forward(x, p, out_dtype=torch.float32)
            idx += 1
        return self.modules[idx].forward(x, p, out_dtype=torch.float32)


def classify_mistral5_linear_role(key: str) -> str:
    """Mistral 5 の量子化対象線形層キーを保護プロファイル上の役割へ分類する。"""
    m = _ROUTED_EXPERT_RE.match(key)
    if m:
        return "routed_w1" if m.group(3) == "w1" else "routed_w2"
    if _LATENT_PROJ_RE.match(key):
        return "latent"
    if _DSA_INDEXER_RE.match(key):
        return "dsa_indexer"
    if key == "output":
        return "lm_head"
    if key == "mtp_linear":
        return "trunk_mtp_linear"
    if _SHARED_EXPERT_RE.match(key):
        return "trunk_shared"
    if _DENSE_FFN_RE.match(key):
        return "trunk_dense"
    if _ATTN_PROJ_RE.match(key):
        return "trunk_attn"
    return "other"


def resolve_mistral5_routed_rates(bpw: float) -> tuple[float, float]:
    """目標ルーテッド bpw (`3.00 / 3.25 / 3.50` 等) を `(w1_bpw, w2_bpw)` の EXL3 正規レート組へ解決する。

    `w1` と `w2` は同一パラメータ数のため、`3.25 bpw` は感度が高く Hessian が疎になりやすい `w2` へ
    `3.5 bpw`、`w1` へ `3.0 bpw` を割り当てることで厳密平均 `3.25 bpw` かつ均一ストライドを達成する。
    """
    if not math.isfinite(bpw) or not (1.0 <= bpw <= 8.0):
        raise ValueError(f"Mistral 5 のルーテッド目標 bpw が範囲外です: {bpw}")
    for r in _SUPPORTED_SINGLE_EXL3_RATES:
        if abs(bpw - r) < 1e-9:
            val = int(r) if r == int(r) else float(r)
            return val, val
    # Quarter-bit targets (e.g., 2.75 -> (2.5, 3), 3.25 -> (3, 3.5), 3.75 -> (3.5, 4), 4.25 -> (4, 4.5))
    lo = round(bpw - 0.25, 2)
    hi = round(bpw + 0.25, 2)
    if lo in _SUPPORTED_SINGLE_EXL3_RATES and hi in _SUPPORTED_SINGLE_EXL3_RATES:
        lo_v = int(lo) if lo == int(lo) else float(lo)
        hi_v = int(hi) if hi == int(hi) else float(hi)
        return lo_v, hi_v
    raise ValueError(
        f"Mistral 5 の EXL3-INT8 プロファイルで表現できないルーテッド bpw です: {bpw} "
        f"(推奨: 3.00 / 3.25 / 3.50)"
    )


def build_mistral5_q_strategy(
    model: Mistral5Model,
    mtp_model: Mistral5MTPModel | None,
    config: Mistral5Config,
    *,
    bpw: float = 3.25,
    trunk_bpw: int = 6,
    protect_latent_dsa_bf16: bool = True,
    head_bpw: int = 16,
    mtp_bpw: float | None = None,
) -> tuple[dict[str, float], float]:
    """Mistral 5 推奨保護ビット配分を構築する。

    - ルーテッド専門家 `w1`/`w2`（主幹 28 層 + MTP）: `3.00 / 3.25 (w1=3, w2=3.5) / 3.50 bpw`
    - 非ルーテッドトランク（GDP / MQA / Shared / Dense / `mtp_linear`）: `6 bpw` 保護
    - Latent (`routed_expert_{down,up}_proj`) / DSA (`attention.indexer.wq_b`): `BF16` (`16`) 保護
    - LM Head (`output`): 既定 `16`（後段 `shelf_quantize.py` で `int8_w32` または `bf16` 比較切替）
    """
    if trunk_bpw not in _SUPPORTED_SINGLE_EXL3_RATES and trunk_bpw != 16:
        raise ValueError(f"trunk_bpw が不正です: {trunk_bpw}")
    if head_bpw not in _SUPPORTED_SINGLE_EXL3_RATES and head_bpw != 16:
        raise ValueError(f"head_bpw が不正です: {head_bpw}")

    w1_rate, w2_rate = resolve_mistral5_routed_rates(bpw)
    if mtp_bpw is None:
        mtp_w1_rate, mtp_w2_rate = w1_rate, w2_rate
    else:
        mtp_w1_rate, mtp_w2_rate = resolve_mistral5_routed_rates(mtp_bpw)

    strategy: dict[str, float] = {}
    main_numel = 0
    main_bits = 0.0

    def _visit(module: Module, *, is_mtp: bool) -> None:
        nonlocal main_numel, main_bits
        if isinstance(module, Linear) and module.qmap is not None:
            role = classify_mistral5_linear_role(module.key)
            if role == "routed_w1":
                rate = mtp_w1_rate if is_mtp else w1_rate
            elif role == "routed_w2":
                rate = mtp_w2_rate if is_mtp else w2_rate
            elif role in ("latent", "dsa_indexer"):
                rate = 16 if protect_latent_dsa_bf16 else trunk_bpw
            elif role == "lm_head":
                rate = head_bpw
            else:
                rate = trunk_bpw
            strategy[module.key] = rate
            if not is_mtp and role != "lm_head":
                numel = module.weights_numel()
                main_numel += numel
                main_bits += numel * float(rate)
        for sm in module.modules:
            _visit(sm, is_mtp=is_mtp)

    for m in model.modules:
        _visit(m, is_mtp=False)
    if mtp_model is not None:
        for m in mtp_model.modules:
            _visit(m, is_mtp=True)

    avg_bpw = main_bits / main_numel if main_numel else 0.0
    return strategy, avg_bpw


def estimate_mistral5_vram(
    config: Mistral5Config,
    *,
    bpw: float = 3.25,
    trunk_bpw: int = 6,
    protect_latent_dsa_bf16: bool = True,
    embed_quant: str = "int8_w32",
    lm_head_quant: str = "int8_w32",
    include_mtp: bool = True,
) -> dict[str, Any]:
    """Mistral 5 EXL3-INT8 プロファイルの重み VRAM・総 bpw を見積もる。"""
    w1_rate, w2_rate = resolve_mistral5_routed_rates(bpw)
    routed_avg = 0.5 * (w1_rate + w2_rate)

    dim = config.hidden_size
    inter = config.intermediate_size
    exp_h = config.moe_intermediate_size
    ld = config.expert_latent_dim
    n_exp = config.num_experts
    n_shared = config.num_shared_experts
    vocab = config.vocab_size
    q_dim = config.num_q_heads * config.head_dim
    kv_dim = config.num_kv_heads * config.head_dim
    gdp_q = config.gdp_num_qk_heads * config.gdp_qk_head_dim
    gdp_k = config.gdp_num_qk_heads * config.gdp_num_householder * config.gdp_qk_head_dim
    gdp_v = config.gdp_num_v_heads * config.gdp_num_householder * config.gdp_v_head_dim
    gdp_o = config.gdp_num_v_heads * config.gdp_v_head_dim
    idx_q = config.dsa_n_heads * config.dsa_head_dim
    idx_k = config.dsa_head_dim

    n_gdp = sum(1 for b in config.block_specs if b.mixer == "gdp")
    n_dsa = sum(1 for b in config.block_specs if b.mixer == "dsa")
    n_dense = sum(1 for b in config.block_specs if b.ffn == "dense")
    n_moe = sum(1 for b in config.block_specs if b.ffn == "moe")
    use_mtp = bool(include_mtp and config.mtp_n_layers > 0)
    n_mtp = config.mtp_n_layers if use_mtp else 0
    n_mtp_moe = n_mtp if config.mtp_is_moe else 0

    def _exl3_bytes(k_in: int, n_out: int, rate: float) -> int:
        if rate == 16:
            return k_in * n_out * 2
        kp = ((k_in + 127) // 128) * 128
        np_ = ((n_out + 127) // 128) * 128
        trellis_bytes = int(round((kp * np_ * rate) / 8.0))
        scale_bytes = (kp + np_) * 2 + 4  # suh + svh + mul1
        return trellis_bytes + scale_bytes

    def _int8_w32_bytes(rows: int, cols: int) -> int:
        return rows * cols + rows * (cols // 32) * 2

    # 1. Routed experts (main + optional MTP)
    total_moe_layers = n_moe + n_mtp_moe
    routed_params = total_moe_layers * n_exp * (ld * exp_h + exp_h * ld)
    routed_bytes = total_moe_layers * n_exp * (
        _exl3_bytes(ld, exp_h, w1_rate) + _exl3_bytes(exp_h, ld, w2_rate)
    )

    # 2. Non-routed trunk (6 bpw protected)
    gdp_layer_params = dim * (gdp_q + gdp_k + gdp_v + gdp_o) + gdp_o * dim
    gdp_layer_bytes = (
        _exl3_bytes(dim, gdp_q, trunk_bpw)
        + _exl3_bytes(dim, gdp_k, trunk_bpw)
        + _exl3_bytes(dim, gdp_v, trunk_bpw)
        + _exl3_bytes(dim, gdp_o, trunk_bpw)
        + _exl3_bytes(gdp_o, dim, trunk_bpw)
    )
    mqa_layer_params = dim * (q_dim + 2 * kv_dim) + q_dim * dim
    mqa_layer_bytes = (
        _exl3_bytes(dim, q_dim, trunk_bpw)
        + 2 * _exl3_bytes(dim, kv_dim, trunk_bpw)
        + _exl3_bytes(q_dim, dim, trunk_bpw)
    )
    dense_layer_params = 2 * dim * inter
    dense_layer_bytes = _exl3_bytes(dim, inter, trunk_bpw) + _exl3_bytes(inter, dim, trunk_bpw)
    shared_layer_params = 2 * dim * (exp_h * n_shared) if n_shared else 0
    shared_layer_bytes = (
        _exl3_bytes(dim, exp_h * n_shared, trunk_bpw) + _exl3_bytes(exp_h * n_shared, dim, trunk_bpw)
        if n_shared
        else 0
    )
    mtp_lin_params = (2 * dim * dim) if use_mtp else 0
    mtp_lin_bytes = _exl3_bytes(2 * dim, dim, trunk_bpw) if use_mtp else 0

    trunk_params = (
        n_gdp * gdp_layer_params
        + (n_dsa + n_mtp) * mqa_layer_params
        + n_dense * dense_layer_params
        + total_moe_layers * shared_layer_params
        + mtp_lin_params
    )
    trunk_bytes = (
        n_gdp * gdp_layer_bytes
        + (n_dsa + n_mtp) * mqa_layer_bytes
        + n_dense * dense_layer_bytes
        + total_moe_layers * shared_layer_bytes
        + mtp_lin_bytes
    )

    # 3. Latent & DSA Indexer (BF16 protected by default)
    lat_rate = 16 if protect_latent_dsa_bf16 else trunk_bpw
    latent_params = total_moe_layers * (2 * dim * ld)
    latent_bytes = total_moe_layers * (_exl3_bytes(dim, ld, lat_rate) + _exl3_bytes(ld, dim, lat_rate))
    dsa_wq_params = (n_dsa + n_mtp) * (dim * idx_q)
    dsa_wq_bytes = (n_dsa + n_mtp) * _exl3_bytes(dim, idx_q, lat_rate)
    dsa_misc_params = (n_dsa + n_mtp) * (dim * idx_k + dim * config.dsa_n_heads + 2 * dim + 2 * idx_k)
    dsa_misc_bytes = dsa_misc_params * 2
    latent_dsa_params = latent_params + dsa_wq_params + dsa_misc_params
    latent_dsa_bytes = latent_bytes + dsa_wq_bytes + dsa_misc_bytes

    # 4. Unquantized small weights (router gate/biases, GDP decay/beta/conv/o_norm, norms, wide_res)
    router_params = total_moe_layers * (n_exp * dim + n_exp)
    router_bytes = total_moe_layers * (n_exp * dim * 2 + n_exp * 4)
    gdp_small_params = n_gdp * (
        dim * config.gdp_num_v_heads * (1 + config.gdp_num_householder)
        + (gdp_q + gdp_k + gdp_v) * config.gdp_conv_kernel_size
        + gdp_o
        + 2 * config.gdp_num_v_heads
    )
    gdp_small_bytes = gdp_small_params * 2
    norm_params = (len(config.block_specs) * 2 + total_moe_layers + 1 + 3 * n_mtp) * dim + total_moe_layers * ld
    norm_bytes = norm_params * 2
    misc_params = router_params + gdp_small_params + norm_params
    misc_bytes = router_bytes + gdp_small_bytes + norm_bytes

    # 5. Embed & LM Head
    embed_params = vocab * dim
    embed_bytes = _int8_w32_bytes(vocab, dim) if embed_quant == "int8_w32" else embed_params * 2
    lm_head_params = vocab * dim
    if lm_head_quant == "int8_w32":
        lm_head_bytes = _int8_w32_bytes(vocab, dim)
    elif lm_head_quant == "bf16":
        lm_head_bytes = lm_head_params * 2
    else:
        lm_head_bytes = _exl3_bytes(dim, vocab, float(lm_head_quant))

    total_params = routed_params + trunk_params + latent_dsa_params + misc_params + embed_params + lm_head_params
    total_bytes = routed_bytes + trunk_bytes + latent_dsa_bytes + misc_bytes + embed_bytes + lm_head_bytes
    gib = 1024 ** 3
    total_gib = total_bytes / gib
    return {
        "profile_bpw": float(bpw),
        "routed_w1_bpw": w1_rate,
        "routed_w2_bpw": w2_rate,
        "routed_avg_bpw": routed_avg,
        "trunk_bpw": trunk_bpw,
        "protect_latent_dsa_bf16": bool(protect_latent_dsa_bf16),
        "embed_quant": embed_quant,
        "lm_head_quant": lm_head_quant,
        "include_mtp": use_mtp,
        "total_params": total_params,
        "total_bytes": total_bytes,
        "total_gib": total_gib,
        "effective_bpw": (total_bytes * 8.0 / total_params) if total_params else 0.0,
        "breakdown_gib": {
            "routed_experts": routed_bytes / gib,
            "trunk_6bpw": trunk_bytes / gib,
            "latent_and_dsa": latent_dsa_bytes / gib,
            "router_norms_misc": misc_bytes / gib,
            "embed": embed_bytes / gib,
            "lm_head": lm_head_bytes / gib,
        },
        "fits_2x_r9700": total_gib < 61.0,
        "fits_4x_r9700": total_gib < 122.0,
    }
