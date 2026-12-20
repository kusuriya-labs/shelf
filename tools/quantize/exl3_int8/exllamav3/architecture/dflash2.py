from __future__ import annotations

import weakref

import torch
from typing_extensions import override

from ..model.config import no_default
from ..model.model import Model
from ..modules import Attention, GatedMLP, RMSNorm
from ..modules.arch_specific.dflash import DFlashInputLayer
from ..modules.arch_specific.dflash2 import DFlash2Block, DFlash2DynConv, DFlash2Selector
from ..modules.attn import prepare_for_attn
from ..util.tensor import get_for_device
from .dflash import DFlashConfig, DFlashModel


class DFlash2Config(DFlashConfig):
    arch_string = "DFlash2DraftModel"
    tap_shift = 0

    def __init__(self, directory: str, model_classes: dict | None = None, **kwargs):
        super().__init__(
            directory,
            model_classes or {"text": DFlash2Model},
            **kwargs,
        )
        self.conv_kernel_size = self.read_cfg(
            int, ["dflash_config->conv_kernel_size", "conv_kernel_size"], 2
        )
        self.conv_group_size = self.read_cfg(
            int, ["dflash_config->conv_group_size", "conv_group_size"], 16
        )
        self.selector_rank = self.read_cfg(
            int, ["dflash_config->selector_rank", "selector_rank"], no_default
        )
        self.selector_top_k = self.read_cfg(
            int, ["dflash_config->selector_top_k", "selector_top_k"], no_default
        )
        self.input_embedding_scale = float(self.read_cfg(
            [float, int], ["dflash_config->input_embedding_scale", "input_embedding_scale"], 1.0
        ))
        output_multiplier = self.read_cfg(
            [float, int], ["dflash_config->output_multiplier", "output_multiplier"], 1.0
        )
        self.output_multiplier = float(output_multiplier) if output_multiplier is not None else 1.0
        final_logit_softcapping = self.read_cfg(
            [float, int], ["dflash_config->final_logit_softcapping", "final_logit_softcapping"], 0.0
        )
        self.final_logit_softcapping = (
            float(final_logit_softcapping) if final_logit_softcapping is not None else 0.0
        )
        self.selector_softcap_mode = self.read_cfg(
            str, ["dflash_config->selector_softcap_mode", "selector_softcap_mode"], "before_correction"
        )
        assert self.selector_softcap_mode in ("before_correction", "after_correction")
        assert 0 < self.conv_kernel_size <= self.block_size
        assert self.conv_group_size > 0 and self.hidden_size % self.conv_group_size == 0
        assert self.selector_rank > 0
        assert 0 < self.selector_top_k <= self.vocab_size


class DFlash2Model(DFlashModel):
    config_class = DFlash2Config

    def __init__(self, config: DFlash2Config, swa_full: bool = False, **kwargs):
        Model.__init__(self, config, **kwargs)
        self.swa_full = swa_full
        self.input_layer = DFlashInputLayer(
            config=config,
            key=self.key_fc,
            key_norm=self.key_fc_norm,
            hidden_size=config.hidden_size,
            target_state_size=config.hidden_size * len(config.target_layer_ids),
            mask_token_id=config.mask_token_id,
            rms_norm_eps=config.rms_norm_eps,
            native_draft_len=config.block_size,
            qmap="target_hidden",
            input_embedding_scale=config.input_embedding_scale,
        )
        self.modules += [self.input_layer]
        self.first_block_idx = len(self.modules)
        self.attn_modules = []
        for idx in range(config.num_hidden_layers):
            window_left, window_right = config.block_window(idx)
            attn = Attention(
                config=config,
                key=f"layers.{idx}.self_attn",
                layer_idx=idx,
                hidden_size=config.hidden_size,
                head_dim=config.head_dim,
                num_q_heads=config.num_q_heads,
                num_kv_heads=config.num_kv_heads,
                rope_settings=config.rope_settings,
                key_q="q_proj",
                key_k="k_proj",
                key_v="v_proj",
                key_o="o_proj",
                qmap="block.attn",
                sliding_window=window_left,
                window_right=window_right,
                q_norm=RMSNorm(
                    config=config,
                    key=f"layers.{idx}.self_attn.q_norm",
                    rms_norm_eps=config.rms_norm_eps,
                ),
                k_norm=RMSNorm(
                    config=config,
                    key=f"layers.{idx}.self_attn.k_norm",
                    rms_norm_eps=config.rms_norm_eps,
                ),
                out_dtype=torch.float,
            )
            self.attn_modules.append(attn)

            def dynconv(name: str, qmap: str):
                return DFlash2DynConv(
                    config=config,
                    key=f"layers.{idx}.{name}",
                    hidden_size=config.hidden_size,
                    kernel_size=config.conv_kernel_size,
                    group_size=config.conv_group_size,
                    qmap=qmap,
                )

            self.modules += [
                DFlash2Block(
                    config=config,
                    key=f"layers.{idx}",
                    layer_idx=idx,
                    attn_norm=RMSNorm(
                        config=config,
                        key=f"layers.{idx}.input_layernorm",
                        rms_norm_eps=config.rms_norm_eps,
                    ),
                    attn=attn,
                    mlp_norm=RMSNorm(
                        config=config,
                        key=f"layers.{idx}.post_attention_layernorm",
                        rms_norm_eps=config.rms_norm_eps,
                    ),
                    mlp=GatedMLP(
                        config=config,
                        key=f"layers.{idx}.mlp",
                        hidden_size=config.hidden_size,
                        intermediate_size=config.intermediate_size,
                        key_up="up_proj",
                        key_gate="gate_proj",
                        key_down="down_proj",
                        qmap="block.mlp",
                        interm_dtype=torch.half,
                        out_dtype=torch.float,
                    ),
                    attn_conv=dynconv("attention_conv", "block.attn"),
                    mlp_conv=dynconv("mlp_conv", "block.mlp"),
                )
            ]
        self.last_kv_module_idx = len(self.modules) - 1
        self.selector = DFlash2Selector(
            config=config,
            key="candidate_selector",
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            rank=config.selector_rank,
            top_k=config.selector_top_k,
        )
        self.modules += [
            RMSNorm(
                config=config,
                key="norm",
                rms_norm_eps=config.rms_norm_eps,
                out_dtype=torch.half,
            ),
            self.selector,
        ]
        self.logit_layer_idx = None
        self.caps.update({
            "uncalibrated_quantize": True,
            "supports_tp": False,
            "attach_target": True,
            "dflash_draft": True,
            "default_draft_size": config.block_size - 1,
            "autosplit_load_fwd": False,
        })
        self.attached_model = None
        self.draft_verifier_params.update({"export_state_layers": set(config.target_layer_ids)})

    def attach_to(self, target):
        if target.config.vocab_size != self.config.vocab_size:
            raise ValueError("DFlash2 vocabulary size does not match the target")
        if target.config.hidden_size != self.config.hidden_size:
            raise ValueError("DFlash2 hidden size does not match the target")
        if not 0 <= self.config.mask_token_id < target.config.vocab_size:
            raise ValueError("DFlash2 mask_token_id is outside the target vocabulary")
        if target.logit_layer_idx is None:
            raise ValueError("DFlash2 target has no compatible LM head")
        if any(not 0 <= layer_id < target.config.num_hidden_layers for layer_id in self.config.target_layer_ids):
            raise ValueError("DFlash2 target_layer_ids contains a layer outside the target model")
        self.attached_model = weakref.ref(target)
        self.input_layer.attached_model = weakref.ref(target)

    def sample_from_state(self, state: torch.Tensor, params: dict) -> torch.Tensor:
        target = self.attached_model()
        lm = target.modules[target.logit_layer_idx]
        cap = self.config.final_logit_softcapping or 0.0
        after = self.config.selector_softcap_mode == "after_correction"
        raw = after or cap > 0.0
        topk_cap = 0.0 if after else cap
        head_params = {"head_raw_logits": True} if raw else {}
        lm_params = dict(params, **head_params) if raw else params
        vocab_size = getattr(target.config, "unpadded_vocab_size", None) or target.config.vocab_size
        logits = lm.prepare_for_device(state.half(), lm_params)
        logits = lm.forward(logits, lm_params)
        anchor = get_for_device(params, "dflash2_anchor_ids", self.selector.device)[:, -1]
        export_conf = bool(params.get("export_draft_conf", False))
        out, confidence = self.selector.walk_block(
            state[:, 1:],
            logits[:, 1:],
            anchor,
            return_confidence=export_conf,
            vocab_size=vocab_size,
            scale=self.config.output_multiplier,
            softcap=topk_cap,
        )
        if export_conf:
            if after and cap > 0.0 and confidence is not None:
                confidence = torch.tanh(confidence / cap) * cap
            params["draft_conf"] = confidence
        return out

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        assert input_ids.shape[-1] == 1, "DFlash2 expects one verified anchor token per draft block"
        params["dflash2_anchor_ids"] = input_ids
        params["causal"] = self.config.is_causal is True
        return prepare_for_attn(input_ids, params)

    @classmethod
    @override
    def get_additional_compiled_tensors(cls, config: DFlash2Config) -> dict:
        tensors = dict(config.stc.list_tensors(prefix=cls.key_fc_norm))
        tensors.update(config.stc.list_tensors(prefix="candidate_selector"))
        for idx in range(config.num_hidden_layers):
            for conv in ("attention_conv", "mlp_conv"):
                tensors.update(config.stc.list_tensors(prefix=f"layers.{idx}.{conv}.base_kernel"))
        return tensors
