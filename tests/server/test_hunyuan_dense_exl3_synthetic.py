#!/usr/bin/env python3
import os
from pathlib import Path

from exl3_synthetic_support import BF16_ONE, add_exl3_linear_tensors, run_exl3_synthetic_check

h, q, kv, f, padded_v = 256, 256, 128, 512, 128
prefix = 'model.layers.0.'


def build_tensors():
    tensors = {
        'model.embed_tokens.weight': ('BF16', (110, h), 0),
        'model.norm.weight': ('BF16', (h,), BF16_ONE),
    }
    for name in ('input_layernorm', 'post_attention_layernorm'):
        tensors[prefix + name + '.weight'] = ('BF16', (h,), BF16_ONE)
    for name in ('self_attn.query_layernorm', 'self_attn.key_layernorm'):
        tensors[prefix + name + '.weight'] = ('BF16', (128,), BF16_ONE)
    shapes = [
        ('self_attn.q_proj', q, h),
        ('self_attn.k_proj', kv, h),
        ('self_attn.v_proj', kv, h),
        ('self_attn.o_proj', h, q),
        ('mlp.gate_proj', f, h),
        ('mlp.up_proj', f, h),
        ('mlp.down_proj', h, f),
    ]
    for name, rows, cols in shapes:
        add_exl3_linear_tensors(tensors, prefix + name, rows, cols, tile_k=64)
    add_exl3_linear_tensors(tensors, 'lm_head', padded_v, h, tile_k=96)
    return tensors


if __name__ == "__main__":
    run_exl3_synthetic_check(
        build_dir=Path(os.environ['SHELF_BUILD_DIR']),
        tmp_prefix='hunyuan-exl3-',
        config=dict(
            model_type='hunyuan_v1_dense',
            rms_norm_eps=1e-6,
            max_position_embeddings=128,
            num_hidden_layers=1,
            hidden_size=h,
            num_attention_heads=q // 128,
            num_key_value_heads=kv // 128,
            head_dim=128,
            intermediate_size=f,
            vocab_size=110,
            quantization_config={'quant_method': 'exl3'},
        ),
        tensors_fn=build_tensors,
        bad_mul1_key=prefix + 'self_attn.q_proj.mul1',
    )
    print('HunYuan EXL3 synthetic padded lm_head and marker rejection passed')
