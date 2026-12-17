from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from torch import nn
from ..model.config import Config
from . import Module
from ..ext import exllamav3_ext as ext

class GatedRMSNorm(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        rms_norm_eps: float,
        out_dtype: torch.dtype | None = None,
        qmap: str | None = None,
        constant_bias: float = 0.0,
        groups: int = 1,
        gate_first: bool = False,
        gate_activation: str = "silu",
    ):
        super().__init__(config, key, None)
        assert qmap is None, "No quant scheme for RMSNorm"
        self.module_name = "RMSNorm"

        self.weight = None
        self.rms_norm_eps = rms_norm_eps
        self.out_dtype = out_dtype
        self._numel = None
        self.constant_bias = constant_bias
        # Mamba2 group norm: input viewed as rows of (weight.numel() / groups) channels, weight
        # row selected per group, and the gate applied before the norm: y = norm(x * silu(g)) * w
        self.groups = groups
        self.gate_first = gate_first
        # "silu" (GDN/Mamba2) or "sigmoid" (KDA); sigmoid takes the fp32 torch path (norm,
        # weight and gate all fp32, gate applied after the weighted norm, per the KDA reference)
        self.gate_activation = gate_activation
        assert gate_activation in ("silu", "sigmoid")

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        weight = self.config.stc.get_tensor(f"{self.key}.weight", self.device, allow_bf16 = True)
        self._numel = weight.numel()
        self.weight = nn.Parameter(weight, requires_grad = False)

    @override
    def unload(self):
        self.device = None
        self.weight = None

    @override
    def get_tensors(self):
        return {
            f"{self.key}.weight": self.weight.data
        }

    def forward_torch(
        self,
        x: torch.Tensor,
        params,
        out_dtype: torch.dtype | None = None,
        gate: torch.Tensor = None,
    ) -> torch.Tensor:
        input_dtype = x.dtype
        if self.gate_first:
            hidden_states = x.to(torch.float32) * F.silu(gate.to(torch.float32))
            variance = hidden_states.pow(2).mean(-1, keepdim = True)
            hidden_states = hidden_states * torch.rsqrt(variance + self.rms_norm_eps)
            w = self.weight.view(self.groups, -1) if self.groups > 1 else self.weight
            hidden_states = w.to(torch.float32) * hidden_states
        else:
            hidden_states = x.to(torch.float32)
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + self.rms_norm_eps)
            hidden_states = self.weight * hidden_states.to(input_dtype)
            hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        x = hidden_states.to(out_dtype or self.out_dtype)
        return x

    @override
    def weights_numel(self):
        return self._numel

    @override
    def forward(
        self,
        x: torch.Tensor,
        params,
        out_dtype: torch.dtype | None = None,
        gate: torch.Tensor = None,
    ) -> torch.Tensor:
        gate_act = 1 if self.gate_activation == "sigmoid" else 0
        if not x.is_cuda and not gate_act:
            return self.forward_torch(x, params, out_dtype=out_dtype, gate=gate)
        if gate_act and not (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and gate.is_contiguous()):
            # KDA torch fallback: strict-fp32 norm and weight, sigmoid gate after the norm
            h = x.to(torch.float32)
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim = True) + self.rms_norm_eps)
            h = self.weight.to(torch.float32) * h
            h = h * torch.sigmoid(gate.to(torch.float32))
            return h.to(out_dtype or self.out_dtype or x.dtype)
        y = torch.empty_like(x, dtype = out_dtype or self.out_dtype)
        ext.gated_rms_norm(x, self.weight, y, gate, self.rms_norm_eps, self.constant_bias, self.groups, self.gate_first, gate_act)
        return y
