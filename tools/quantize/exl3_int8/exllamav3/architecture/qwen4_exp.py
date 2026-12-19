from __future__ import annotations
from typing_extensions import override
import os
import json
import torch

from ..model.config import Config, no_default
from ..model.model import Model
from ..util.rope import RopeStyle
from ..modules import (
    RMSNorm,
    Embedding,
    TransformerBlock,
    Attention,
    BlockSparseMLP,
    Linear,
    GatedDeltaNet,
    GatedMLP,
    ExpandStreams,
    GatedResidual,
    PLELayer,
)
from ..modules.gated_rmsnorm import GatedRMSNorm
from ..modules.qsa_indexer import QSAIndexer
from ..modules.attn import prepare_for_attn
from .qwen3_5 import read_qwen3_5_layer_types
from .qwen3_vl import read_qwen3_vl_vision_config, read_qwen3_vl_pp_config
from .qwen4_exp_mtp import Qwen4ExpMTPModel

# Qwen3.8-Flash-Next (qwen4_exp): QSA sparse full-attention layers
# (indexer-selected 4-token blocks over standard GQA), low-rank gated-residual hyper-connections
# in place of input/post layernorms (4 fp32 streams, elementwise mixing), a sigmoid-gated GDN
# output norm, and a PLE layer injecting hashed n-gram embeddings (51.2B-row table, streamed
# from disk by default) into the stream stack ahead of one early layer. No final model norm:
# the combine-less hyper_connection_mixer collapses the streams before the head.


class Qwen4ExpBaseConfig(Config):

    def __init__(
        self,
        directory: str,
        text_cfg: str | None = "text_config",
        text_model = None,
        vision_model = None,
        mtp_model = None,
        **kwargs,
    ):
        super().__init__(
            directory,
            ({"text": text_model} if text_model else {}) |
            ({"vision": vision_model} if vision_model else {}) |
            ({"mtp": mtp_model} if mtp_model else {}),
            **kwargs
        )

        def pfx(key):
            nonlocal text_cfg
            return key if not text_cfg else f"{text_cfg}->{key}"

        # Attention params
        self.head_dim = self.read_cfg(int, pfx("head_dim"), None)
        self.hidden_size = self.read_cfg(int, pfx("hidden_size"), no_default)
        self.num_q_heads = self.read_cfg(int, pfx("num_attention_heads"), no_default)
        self.num_kv_heads = self.read_cfg(int, pfx("num_key_value_heads"), self.num_q_heads)
        self.full_attention_interval = self.read_cfg(int, pfx("full_attention_interval"), 4)

        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_q_heads

        # Linear attn params
        self.linear_conv_kernel_dim = self.read_cfg(int, pfx("linear_conv_kernel_dim"), 4)
        self.linear_num_key_heads = self.read_cfg(int, pfx("linear_num_key_heads"), 16)
        self.linear_num_value_heads = self.read_cfg(int, pfx("linear_num_value_heads"), 32)
        self.linear_key_head_dim = self.read_cfg(int, pfx("linear_key_head_dim"), 128)
        self.linear_value_head_dim = self.read_cfg(int, pfx("linear_value_head_dim"), 128)

        # MLP params
        self.assert_cfg(str, pfx("hidden_act"), "silu", True)
        self.assert_cfg(bool, pfx("norm_topk_prob"), True, True)
        self.moe_intermediate_size = self.read_cfg(int, pfx("moe_intermediate_size"), no_default)
        self.num_experts = self.read_cfg(int, pfx("num_experts"), no_default)
        self.num_experts_per_tok = self.read_cfg(int, pfx("num_experts_per_tok"), no_default)
        self.shared_expert_intermediate_size = self.read_cfg(int, pfx("shared_expert_intermediate_size"), 512)

        # Norms
        self.rms_norm_eps = self.read_cfg(float, pfx("rms_norm_eps"), no_default)

        # Layers
        self.num_hidden_layers = self.read_cfg(int, pfx("num_hidden_layers"), no_default)
        self.tie_word_embeddings = self.read_cfg(bool, "tie_word_embeddings", False)
        self.layer_types = read_qwen3_5_layer_types(
            self,
            text_cfg,
            self.num_hidden_layers,
            self.full_attention_interval,
        )

        # RoPE
        self.rope_settings = self.read_rope_settings_default(
            RopeStyle.NEOX,
            default_rope_theta = 10000000,
            config_dict = self.read_cfg(dict, text_cfg, no_default) if text_cfg else None
        )

        # Vision model settings
        if vision_model:
            read_vision_config = self.read_cfg(dict, "vision_config", no_default)
            self.vision = read_qwen3_vl_vision_config(read_vision_config)

            prep_path = os.path.join(self.directory, "preprocessor_config.json")
            with open(prep_path, encoding = "utf8") as f:
                read_prep_config = json.load(f)
            self.vision_pp = read_qwen3_vl_pp_config(read_prep_config)

            self.vision_start_token_id = self.read_cfg(int, "vision_start_token_id", 151652)
            self.vision_end_token_id = self.read_cfg(int, "vision_end_token_id", 151653)
        else:
            self.vision = None
            self.vision_pp = None

        # MTP (multi-token prediction) head — informational; head loaded as separate draft model
        self.mtp_num_hidden_layers = self.read_cfg(int, pfx("mtp_num_hidden_layers"), 0)
        self.mtp_use_dedicated_embeddings = self.read_cfg(bool, pfx("mtp_use_dedicated_embeddings"), False)
        if self.mtp_num_hidden_layers == 0:
            self.model_classes.pop("mtp", None)   # only registered by the configs that pass an mtp_model

        assert not self.mtp_use_dedicated_embeddings, "MTP dedicated embeddings not currently supported"


class Qwen4ExpConfig(Qwen4ExpBaseConfig):
    arch_string = "Qwen4ExpForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        text_model = None,
        **kwargs,
    ):
        from .qwen3_vl import Qwen3VLVisionModel
        # The vision tower has no deepstack. Text-only checkpoints (converted dirs without a
        # transplanted tower) are detected by the missing preprocessor config
        has_vision = os.path.exists(os.path.join(directory, "preprocessor_config.json"))
        super().__init__(
            directory,
            "text_config",
            text_model or Qwen4ExpModel,
            Qwen3VLVisionModel if has_vision else None,
            Qwen4ExpMTPModel,
            **kwargs
        )
        pfx = lambda key: f"text_config->{key}"

        # PLE hashing must see the literal MM placeholder token where the generator substitutes
        # embedding alias ids (HF hashes the placeholder like any other token)
        self.image_token_id = self.read_cfg(int, "image_token_id", None)

        # Gated-residual hyper-connections
        self.hc_mult = self.read_cfg(int, pfx("hc_count"), 4)

        # QSA indexer
        self.indexer_n_heads = self.read_cfg(int, pfx("indexer_n_heads"), no_default)
        self.indexer_kv_heads = self.read_cfg(int, pfx("indexer_kv_heads"), 1)
        self.indexer_head_dim = self.read_cfg(int, pfx("indexer_head_dim"), no_default)
        self.indexer_budget = self.read_cfg(int, pfx("indexer_budget"), no_default)
        self.indexer_compress_ratio = self.read_cfg(int, pfx("indexer_compress_ratio"), 4)

        # GDN output gate
        self.output_gate_type = self.read_cfg(str, pfx("output_gate_type"), "silu")

        # PLE / n-gram embedding
        self.ple_layer_ids = self.read_cfg(list, pfx("ple_layer_ids"), [])   # 1-based
        self.ple_embed_dim = self.read_cfg(int, pfx("ple_embed_dim"), no_default)
        self.ple_conv_kernel_size = self.read_cfg(int, pfx("ple_conv_kernel_size"), 4)
        self.ngram_size = self.read_cfg(int, pfx("ngram_size"), no_default)
        self.heads_per_ngram = self.read_cfg(int, pfx("heads_per_ngram"), no_default)
        self.ple_eos_token_id = self.read_cfg(int, pfx("eos_token_id"), no_default)


def build_qwen4_block(
    config: Qwen4ExpConfig,
    key: str,
    layer_idx: int,
    layer_type: str,
    qbits_key: str = "bits",
) -> TransformerBlock:
    """One qwen4_exp decoder block (shared by the trunk and the MTP head): gated-residual
    hyper-connection sites, GDN (sigmoid-gated norm) or QSA full attention, MoE + shared expert."""
    def _hc(site: str):
        return GatedResidual(
            config = config,
            key = f"{key}.{site}",
            hc_mult = config.hc_mult,
            hidden_size = config.hidden_size,
            rms_norm_eps = config.rms_norm_eps,
        )

    return TransformerBlock(
        config = config,
        key = key,
        layer_idx = layer_idx,
        qbits_key = qbits_key,
        attn_hc = _hc("attn_hyper_connection"),
        mlp_hc = _hc("mlp_hyper_connection"),
        attn = (
            GatedDeltaNet(
                config = config,
                key = f"{key}.linear_attn",
                layer_idx = layer_idx,
                hidden_size = config.hidden_size,
                k_head_dim = config.linear_key_head_dim,
                v_head_dim = config.linear_value_head_dim,
                num_k_heads = config.linear_num_key_heads,
                num_v_heads = config.linear_num_value_heads,
                rms_norm_eps = config.rms_norm_eps,
                conv_kernel_size = config.linear_conv_kernel_dim,
                key_a_log = "A_log",
                key_dt_bias = "dt_bias",
                key_conv1d = "conv1d",
                key_qkv = "in_proj_qkv",
                key_z = "in_proj_z",
                key_b = "in_proj_b",
                key_a = "in_proj_a",
                key_norm = "norm",
                key_o = "out_proj",
                norm = GatedRMSNorm(
                    config, f"{key}.linear_attn.norm",
                    config.rms_norm_eps, out_dtype = torch.half,
                    gate_activation = config.output_gate_type,
                ),
                qmap = "block.attn",
                out_dtype = torch.float,
                select_hq_bits = 2,
            )
            if layer_type == "linear_attention" else
            Attention(
                config = config,
                key = f"{key}.self_attn",
                layer_idx = layer_idx,
                hidden_size = config.hidden_size,
                head_dim = config.head_dim,
                num_q_heads = config.num_q_heads,
                num_kv_heads = config.num_kv_heads,
                rope_settings = config.rope_settings,
                sm_scale = None,
                key_q = "q_proj",
                key_k = "k_proj",
                key_v = "v_proj",
                key_o = "o_proj",
                qmap = "block.attn",
                qbits_key = qbits_key,
                q_norm = RMSNorm(
                    config = config,
                    key = f"{key}.self_attn.q_norm",
                    rms_norm_eps = config.rms_norm_eps,
                    constant_bias = 1.0,
                ),
                k_norm = RMSNorm(
                    config = config,
                    key = f"{key}.self_attn.k_norm",
                    rms_norm_eps = config.rms_norm_eps,
                    constant_bias = 1.0,
                ),
                out_dtype = torch.float,
                interleaved_gate = True,
                select_hq_bits = 2,
                qsa_indexer = QSAIndexer(
                    config = config,
                    key = f"{key}.self_attn.indexer",
                    hidden_size = config.hidden_size,
                    n_heads = config.indexer_n_heads,
                    kv_heads = config.indexer_kv_heads,
                    head_dim = config.indexer_head_dim,
                    token_budget = config.indexer_budget,
                    compress_ratio = config.indexer_compress_ratio,
                    rms_norm_eps = config.rms_norm_eps,
                    qmap = "block.attn",
                    qbits_key = qbits_key,
                ),
            )
        ),
        mlp = BlockSparseMLP(
            config = config,
            key = f"{key}.mlp",
            hidden_size = config.hidden_size,
            intermediate_size = config.moe_intermediate_size,
            num_experts = config.num_experts,
            num_experts_per_tok = config.num_experts_per_tok,
            key_up = "experts.{expert_idx}.up_proj",
            key_gate = "experts.{expert_idx}.gate_proj",
            key_down = "experts.{expert_idx}.down_proj",
            key_gate_up_split = "experts.gate_up_proj",
            key_down_split = "experts.down_proj",
            key_routing_gate = "gate",
            key_shared_gate = "shared_expert_gate",
            transpose_fused_weights = False,
            routed_down_calibration = True,
            qmap = "block.mlp",
            qbits_key = qbits_key,
            interm_dtype = torch.half,
            out_dtype = torch.float,
            shared_experts = GatedMLP(
                config = config,
                key = f"{key}.mlp.shared_expert",
                hidden_size = config.hidden_size,
                intermediate_size = config.shared_expert_intermediate_size,
                key_up = "up_proj",
                key_gate = "gate_proj",
                key_down = "down_proj",
                qmap = "block.mlp",
                qbits_key = qbits_key,
                interm_dtype = torch.half,
                out_dtype = torch.float,
                select_hq_bits = 2,
            )
        ),
    )


class Qwen4ExpModel(Model):
    config_class = Qwen4ExpConfig

    def __init__(
        self,
        config: Qwen4ExpConfig,
        **kwargs
    ):
        super().__init__(config, **kwargs)
        key_prefix = "model.language_model"

        self.modules += [
            Embedding(
                config = config,
                key = f"{key_prefix}.embed_tokens",
                vocab_size = config.vocab_size,
                hidden_size = config.hidden_size,
            ),
            ExpandStreams(
                config = config,
                key = "hc_expand",
                hc_mult = config.hc_mult,
            ),
        ]

        self.first_block_idx = len(self.modules)

        for idx in range(config.num_hidden_layers):
            if (idx + 1) in config.ple_layer_ids:
                self.modules += [
                    PLELayer(
                        config = config,
                        key = f"{key_prefix}.layers.{idx}.ple",
                        layer_idx = -(idx + 1),
                        hidden_size = config.hidden_size,
                        hc_mult = config.hc_mult,
                        ple_embed_dim = config.ple_embed_dim,
                        ngram_size = config.ngram_size,
                        heads_per_ngram = config.heads_per_ngram,
                        eos_token_id = config.ple_eos_token_id,
                        conv_kernel_size = config.ple_conv_kernel_size,
                        rms_norm_eps = config.rms_norm_eps,
                        mm_token_id = config.image_token_id,
                    )
                ]

            self.modules += [
                build_qwen4_block(
                    config,
                    f"{key_prefix}.layers.{idx}",
                    idx,
                    config.layer_types[idx],
                )
            ]

        self.last_kv_module_idx = len(self.modules) - 1

        # No final model norm: the combine-less mixer collapses the stream stack
        self.modules += [
            GatedResidual(
                config = config,
                key = f"{key_prefix}.hyper_connection_mixer",
                hc_mult = config.hc_mult,
                hidden_size = config.hidden_size,
                rms_norm_eps = config.rms_norm_eps,
                use_combine = False,
                out_dtype = torch.half,
            ),
            Linear(
                config = config,
                key = "lm_head",
                qbits_key = "head_bits",
                in_features = config.hidden_size,
                out_features = config.vocab_size,
                qmap = "block",
                caps = {"logits_output": True}
            )
        ]

        self.logit_layer_idx = len(self.modules) - 1

        self.caps.update({
            "linear_attn": True,
        })

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return prepare_for_attn(input_ids, params)

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        p = ""
        if system_prompt:
            p += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        p += f"<|im_start|>user\n{prompt}<|im_end|>\n"
        p += f"<|im_start|>assistant\n"
        return p


class Qwen4MoeConfig(Qwen4ExpConfig):
    arch_string = "Qwen4MoeForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            text_model = Qwen4MoeModel,
            **kwargs
        )


class Qwen4MoeModel(Qwen4ExpModel):
    config_class = Qwen4MoeConfig
