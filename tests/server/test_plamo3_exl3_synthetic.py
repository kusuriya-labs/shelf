#!/usr/bin/env python3
import os
from pathlib import Path

from exl3_synthetic_support import add_exl3_linear_tensors, run_exl3_synthetic_check

h, q, kv, f = 2560, 3072, 512, 10240
prefix = 'model.layers.layers.0.'


def build_tensors():
    tensors = {
        'model.embed_tokens.weight': ('BF16', (128, h), 0),
        'lm_head.weight': ('BF16', (128, h), 0),
        'model.norm.weight': ('BF16', (h,), 0),
    }
    for name in ('pre_mixer_norm', 'post_mixer_norm', 'pre_mlp_norm', 'post_mlp_norm'):
        tensors[prefix + name + '.weight'] = ('BF16', (h,), 0)
    for name in ('mixer.q_norm', 'mixer.k_norm'):
        tensors[prefix + name + '.weight'] = ('F16', (128,), 0)
    shapes = [
        ('mixer.q_proj', q, h),
        ('mixer.k_proj', kv, h),
        ('mixer.v_proj', kv, h),
        ('mixer.o_proj', h, q),
        ('mlp.gate_proj', f, h),
        ('mlp.up_proj', f, h),
        ('mlp.down_proj', h, f),
    ]
    for name, rows, cols in shapes:
        add_exl3_linear_tensors(tensors, prefix + name, rows, cols, tile_k=64)
    return tensors


if __name__ == "__main__":
    run_exl3_synthetic_check(
        build_dir=Path(os.environ['SHELF_BUILD_DIR']),
        tmp_prefix='plamo-exl3-',
        config=dict(
            model_type='plamo3',
            rms_norm_eps=1e-6,
            max_position_embeddings=128,
            num_hidden_layers=1,
            hidden_size=h,
            num_attention_heads=q // 128,
            num_key_value_heads=kv // 128,
            head_dim=128,
            intermediate_size=f,
            window_size=128,
            sliding_window_pattern=8,
            rope_local_theta=10000,
            rope_theta=10000,
            rope_scaling_factor=1,
            vocab_size=128,
            quantization_config={'quant_method': 'exl3'},
        ),
        tensors_fn=build_tensors,
        bad_mul1_key=prefix + 'mixer.q_proj.mul1',
    )
    print('PLaMo EXL3 synthetic prefill/decode and marker rejection passed')
