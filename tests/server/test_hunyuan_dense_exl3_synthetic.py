#!/usr/bin/env python3
import os
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exl3_synthetic_support import add_exl3_linear_tensors, run_exl3_synthetic_check

h, q, kv, f, padded_v = 256, 256, 128, 512, 128
prefix = 'model.layers.0.'


def build_tensors():
    tensors = {
        'model.embed_tokens.weight': torch.zeros((110, h), dtype=torch.bfloat16),
        'model.norm.weight': torch.ones(h, dtype=torch.bfloat16),
    }
    for name in ('input_layernorm', 'post_attention_layernorm'):
        tensors[prefix + name + '.weight'] = torch.ones(h, dtype=torch.bfloat16)
    for name in ('self_attn.query_layernorm', 'self_attn.key_layernorm'):
        tensors[prefix + name + '.weight'] = torch.ones(128, dtype=torch.bfloat16)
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
        add_exl3_linear_tensors(tensors, torch, prefix + name, rows, cols, tile_k=64)
    add_exl3_linear_tensors(tensors, torch, 'lm_head', padded_v, h, tile_k=96)
    return tensors


run_exl3_synthetic_check(
    build_dir=Path(os.environ['SHELF_BUILD_DIR']),
    model_dir=Path(os.environ['SHELF_HUNYUAN_MODEL_DIR']),
    tmp_prefix='hunyuan-exl3-',
    config_updates=dict(
        num_hidden_layers=1,
        hidden_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        intermediate_size=512,
        vocab_size=110,
        quantization_config={'quant_method': 'exl3'},
    ),
    tensors_fn=build_tensors,
    bad_mul1_key=prefix + 'self_attn.q_proj.mul1',
    torch_mod=torch,
    save_file_fn=save_file,
)
print('HunYuan EXL3 synthetic padded lm_head and marker rejection passed')
