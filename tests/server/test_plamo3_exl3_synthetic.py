#!/usr/bin/env python3
import os
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exl3_synthetic_support import add_exl3_linear_tensors, run_exl3_synthetic_check

h, q, kv, f = 2560, 3072, 512, 10240
prefix = 'model.layers.layers.0.'


def build_tensors():
    tensors = {
        'model.embed_tokens.weight': torch.zeros((128, h), dtype=torch.bfloat16),
        'lm_head.weight': torch.zeros((128, h), dtype=torch.bfloat16),
        'model.norm.weight': torch.zeros(h, dtype=torch.bfloat16),
    }
    for name in ('pre_mixer_norm', 'post_mixer_norm', 'pre_mlp_norm', 'post_mlp_norm'):
        tensors[prefix + name + '.weight'] = torch.zeros(h, dtype=torch.bfloat16)
    for name in ('mixer.q_norm', 'mixer.k_norm'):
        tensors[prefix + name + '.weight'] = torch.zeros(128, dtype=torch.float16)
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
        add_exl3_linear_tensors(tensors, torch, prefix + name, rows, cols, tile_k=64)
    return tensors


run_exl3_synthetic_check(
    build_dir=Path(os.environ['SHELF_BUILD_DIR']),
    model_dir=Path(os.environ['SHELF_PLAMO_MODEL_DIR']),
    tmp_prefix='plamo-exl3-',
    config_updates=dict(
        num_hidden_layers=1,
        vocab_size=128,
        quantization_config={'quant_method': 'exl3'},
    ),
    tensors_fn=build_tensors,
    bad_mul1_key=prefix + 'mixer.q_proj.mul1',
    torch_mod=torch,
    save_file_fn=save_file,
)
print('PLaMo EXL3 synthetic prefill/decode and marker rejection passed')
