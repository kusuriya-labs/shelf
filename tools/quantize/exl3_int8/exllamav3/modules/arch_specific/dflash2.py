from __future__ import annotations

import torch
import torch.nn.functional as F
from typing_extensions import override

from ...ext import exllamav3_ext as ext
from ...model.config import Config
from ...util.tensor import to2
from .. import Linear, Module


def _grouped_dynamic_convolve_torch(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.float().view(batch, length, groups, group_size)
    dynamic = dynamic.float().view(batch, length, base.shape[0], groups, 1)
    output = torch.zeros_like(blocks)
    for offset in range(min(base.shape[0], length)):
        values = blocks[:, :length - offset]
        kernel = base[offset].float().view(1, 1, groups, group_size)
        weights = kernel + dynamic[:, offset:, offset]
        output[:, offset:] += weights * values
    output = output.view(batch, length, hidden_size)
    if residual is not None:
        residual += output
        return residual
    return output.to(hidden.dtype)


def _grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    if hidden.is_cuda and getattr(ext, "HAS_DFLASH2", False):
        hidden = hidden.contiguous()
        if residual is not None:
            ext.dflash2_dynconv(hidden, dynamic, base, residual, group_size, True)
            return residual
        output = torch.empty_like(hidden)
        ext.dflash2_dynconv(hidden, dynamic, base, output, group_size, False)
        return output
    return _grouped_dynamic_convolve_torch(hidden, dynamic, base, group_size, residual)


class DFlash2DynConv(Module):
    def __init__(
        self,
        config: Config,
        key: str,
        hidden_size: int,
        kernel_size: int,
        group_size: int,
        qmap: str | None = None,
    ):
        super().__init__(config, key, None)
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.groups = hidden_size // group_size
        self.proj = Linear(
            config=config,
            key=f"{key}.kernel_projection",
            in_features=hidden_size,
            out_features=2 * kernel_size * self.groups,
            qmap=qmap,
            trim_padded_out=True,
        )
        self.register_submodule(self.proj)
        self.base_kernel = None
        self.key_base_kernel = f"{key}.base_kernel"
        self.base_kernel_numel = 2 * kernel_size * hidden_size
        self.caps.update({"x_cpu": True})

    @override
    def optimizer_targets(self):
        return []

    @override
    def weights_numel(self):
        return self.base_kernel_numel + super().weights_numel()

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.base_kernel = self.config.stc.get_tensor(
            self.key_base_kernel,
            self.device,
            optional=False,
            allow_bf16=True,
            no_defer=True,
        )
        expected = (2, self.kernel_size, self.hidden_size)
        if self.base_kernel.shape != expected:
            raise ValueError(f"Expected {self.key_base_kernel} shape {expected}, got {tuple(self.base_kernel.shape)}")

    @override
    def unload(self):
        self.base_kernel = None
        super().unload()

    @override
    def get_tensors(self):
        tensors = super().get_tensors()
        if self.base_kernel is not None:
            tensors[self.key_base_kernel] = self.base_kernel.contiguous()
        return tensors

    def prepare(self, x: torch.Tensor, params: dict):
        x = x.half()
        dynamic = self.proj.forward(x, params)
        dynamic = dynamic.view(*x.shape[:-1], 2, self.kernel_size, self.groups)
        y = _grouped_dynamic_convolve(x, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size)
        return y, dynamic[..., 1, :, :]

    def finish(self, x: torch.Tensor, dynamic: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        if residual is not None:
            return _grouped_dynamic_convolve(x, dynamic, self.base_kernel[1], self.group_size, residual)
        return _grouped_dynamic_convolve(x.float(), dynamic, self.base_kernel[1], self.group_size)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype=None):
        y, dynamic = self.prepare(x, params)
        return to2(self.finish(y, dynamic), out_dtype, torch.float)


class DFlash2Block(Module):
    def __init__(
        self,
        config: Config,
        key: str,
        layer_idx: int,
        attn,
        mlp,
        attn_norm,
        mlp_norm,
        attn_conv: DFlash2DynConv,
        mlp_conv: DFlash2DynConv,
    ):
        super().__init__(config, key, None)
        self.layer_idx = layer_idx
        self.attn = attn
        self.mlp = mlp
        self.attn_norm = attn_norm
        self.mlp_norm = mlp_norm
        self.attn_conv = attn_conv
        self.mlp_conv = mlp_conv
        for module in (attn, mlp, attn_norm, mlp_norm, attn_conv, mlp_conv):
            self.register_submodule(module)

    @override
    def optimizer_targets(self):
        return [self.attn.optimizer_targets(), self.mlp.optimizer_targets()]

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype=None):
        x = x.float() if x.dtype != torch.float else x
        y = self.attn_norm.forward(x, params, out_dtype=torch.half)
        y, kernel = self.attn_conv.prepare(y, params)
        y = self.attn.forward(y, params)
        x = self.attn_conv.finish(y, kernel, residual=x)
        y = self.mlp_norm.forward(x, params, out_dtype=torch.half)
        y, kernel = self.mlp_conv.prepare(y, params)
        y = self.mlp.forward(y, params)
        x = self.mlp_conv.finish(y, kernel, residual=x)
        return to2(x, out_dtype, torch.float)


class DFlash2Selector(Module):
    def __init__(
        self,
        config: Config,
        key: str,
        vocab_size: int,
        hidden_size: int,
        rank: int,
        top_k: int,
    ):
        super().__init__(config, key, None)
        self.vocab_size = vocab_size
        self.rank = rank
        self.top_k = top_k
        self.hidden_proj = Linear(
            config=config,
            key=f"{key}.hidden_projection",
            in_features=hidden_size,
            out_features=rank,
            trim_padded_out=True,
        )
        self.register_submodule(self.hidden_proj)
        self.key_pred = f"{key}.predecessor_codebook"
        self.key_succ = f"{key}.successor_codebook"
        self.pred_codebook = None
        self.succ_codebook = None
        self.caps.update({"x_cpu": True})

    @override
    def optimizer_targets(self):
        return []

    @override
    def weights_numel(self):
        return 2 * self.vocab_size * self.rank + super().weights_numel()

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype=None):
        return to2(x, out_dtype, None)

    def _load_codebook(self, key: str) -> torch.Tensor:
        tensor = self.config.stc.get_tensor(
            key,
            self.device,
            optional=True,
            allow_bf16=True,
            no_defer=True,
        )
        if tensor is None:
            tensor = self.config.stc.get_tensor(
                key + ".weight",
                self.device,
                optional=False,
                allow_bf16=True,
                no_defer=True,
            )
        return tensor

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.pred_codebook = self._load_codebook(self.key_pred)
        self.succ_codebook = self._load_codebook(self.key_succ)
        expected = (self.vocab_size, self.rank)
        for name, codebook in ((self.key_pred, self.pred_codebook), (self.key_succ, self.succ_codebook)):
            if codebook.shape != expected:
                raise ValueError(f"Expected {name} shape {expected}, got {tuple(codebook.shape)}")

    @override
    def unload(self):
        self.pred_codebook = None
        self.succ_codebook = None
        super().unload()

    @override
    def get_tensors(self):
        tensors = super().get_tensors()
        if self.pred_codebook is not None:
            tensors[self.key_pred] = self.pred_codebook.contiguous()
            tensors[self.key_succ] = self.succ_codebook.contiguous()
        return tensors

    def walk(self, hidden: torch.Tensor, logits: torch.Tensor, anchor_ids: torch.Tensor, return_confidence: bool = False):
        out, confidence = self.walk_block(hidden, logits, anchor_ids, return_confidence)
        if return_confidence:
            return out[:, 1:], confidence[:, 1:]
        return out[:, 1:]

    def walk_block(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        anchor_ids: torch.Tensor,
        return_confidence: bool = False,
        vocab_size: int | None = None,
        scale: float = 1.0,
        softcap: float = 0.0,
    ):
        vocab_size = vocab_size or logits.shape[-1]
        gate = self.hidden_proj.forward(hidden.half().contiguous(), params={})
        bsz, rows = logits.shape[:2]
        values = logits[..., :vocab_size].float() * scale
        if softcap > 0.0:
            values = torch.tanh(values / softcap) * softcap
        unary, candidates = torch.topk(values, self.top_k, dim=-1, sorted=False)
        return self._walk_torch(unary, candidates, gate.float(), anchor_ids.long().view(bsz), return_confidence)

    def walk_candidates(
        self,
        hidden: torch.Tensor,
        unary: torch.Tensor,
        candidates: torch.Tensor,
        anchor_ids: torch.Tensor,
        return_confidence: bool = False,
    ):
        gate = self.hidden_proj.forward(hidden.half().contiguous(), params={})
        bsz = unary.shape[0]
        return self._walk_torch(unary.float(), candidates.long(), gate.float(), anchor_ids.long().view(bsz), return_confidence)

    def _walk_torch(self, unary, candidates, gate, anchor_ids, return_confidence):
        predecessor = anchor_ids
        path = [predecessor]
        confidence = [torch.zeros_like(predecessor, dtype=torch.float)]
        for idx in range(unary.shape[1]):
            predecessor_emb = F.embedding(predecessor, self.pred_codebook).float()
            candidate_emb = F.embedding(candidates[:, idx], self.succ_codebook).float()
            scores = unary[:, idx] + torch.einsum("br,bkr->bk", predecessor_emb * gate[:, idx], candidate_emb)
            score, selected = torch.max(scores, dim=-1)
            predecessor = candidates[:, idx].gather(-1, selected[:, None])[:, 0]
            path.append(predecessor)
            confidence.append(score)
        out = torch.stack(path, dim=1)
        return out, torch.stack(confidence, dim=1) if return_confidence else None
