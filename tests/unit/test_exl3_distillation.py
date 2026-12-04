import importlib.util
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from safetensors.torch import load_file, save_file


ROOT = Path(__file__).resolve().parents[2]


def test_distill_changes_only_scales_and_norms_in_sharded_bundle(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'tools/quantize'))
    from distillation import write_student
    from validate_exl3 import MUL24, shard_tensors

    bundle = tmp_path / 'input'
    bundle.mkdir()
    (bundle / 'config.json').write_text(json.dumps({'quantization_config': {'quant_method': 'exl3'}}))
    original = {'x.trellis': torch.zeros(8, 8, 48, dtype=torch.int16),
                'x.suh': torch.ones(128, dtype=torch.float16),
                'x.svh': torch.ones(128, dtype=torch.float16),
                'x.mul1': torch.tensor(MUL24, dtype=torch.int32),
                'input_norm.weight': torch.zeros(128, dtype=torch.bfloat16)}
    shard_names = {name: f'part-{i % 2}.safetensors' for i, name in enumerate(original)}
    tensors = {}
    for shard in sorted(set(shard_names.values())):
        path = bundle / shard
        save_file({key: value for key, value in original.items() if shard_names[key] == shard}, path)
        tensors.update(shard_tensors(path))
    (bundle / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': shard_names}))
    scales = {'x': SimpleNamespace(su=torch.full((128,), 2.0), sv=torch.full((128,), 3.0))}
    norms = {'input_norm.weight': torch.full((128,), 0.25)}
    out = tmp_path / 'output'
    write_student(bundle, out, tensors, scales, norms, {})
    expected = {**original, 'x.suh': original['x.suh'] * 2, 'x.svh': original['x.svh'] * 3,
                'input_norm.weight': norms['input_norm.weight'].bfloat16()}
    for key, shard in shard_names.items():
        assert torch.equal(load_file(bundle / shard)[key], original[key])
        assert torch.equal(load_file(out / shard)[key], expected[key])


def test_shelf_quantize_distill_cli_dispatch(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'tools/quantize'))
    spec = importlib.util.spec_from_file_location('shelf_quantize_distill_cli', ROOT / 'tools/quantize/shelf_quantize.py')
    q_mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, 'path', [str(ROOT / 'tools/quantize/exl3_int8')] + list(sys.path)):
        spec.loader.exec_module(q_mod)
    import distillation
    called = {}
    monkeypatch.setattr(distillation, 'distill', lambda args: called.update(
        model=args.model, bundle=args.bundle, output=args.output, seed=args.seed,
        device=args.device, gpu_linear_gib=args.gpu_linear_gib))
    monkeypatch.setattr(sys, 'argv', [
        'shelf_quantize.py', 'distill',
        '--model', str(tmp_path / 'm'), '--bundle', str(tmp_path / 'b'), '--output', str(tmp_path / 'o'),
        '--seed', '7', '--device', 'cpu', '--gpu-linear-gib', '4.5',
    ])
    q_mod.main()
    assert called == {
        'model': tmp_path / 'm',
        'bundle': tmp_path / 'b',
        'output': tmp_path / 'o',
        'seed': 7,
        'device': 'cpu',
        'gpu_linear_gib': 4.5,
    }


def test_distill_rejects_rowblk_mixed_1d_trellis(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'tools/quantize'))
    from distillation import distill, install_student
    from validate_exl3 import MUL24, shard_tensors

    source = tmp_path / 'source'
    bundle = tmp_path / 'bundle'
    source.mkdir()
    bundle.mkdir()
    (source / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5', 'text_config': {'num_experts': 0}}))
    (bundle / 'config.json').write_text(json.dumps({'quantization_config': {'quant_method': 'exl3'}}))
    save_file({
        'model.language_model.layers.0.mlp.down_proj.trellis': torch.zeros(3072, dtype=torch.int16),
        'model.language_model.layers.0.mlp.down_proj.suh': torch.ones(128, dtype=torch.float16),
        'model.language_model.layers.0.mlp.down_proj.svh': torch.ones(128, dtype=torch.float16),
        'model.language_model.layers.0.mlp.down_proj.mul1': torch.tensor(MUL24, dtype=torch.int32),
        'model.language_model.layers.0.mlp.down_proj.rowblk_rates': torch.tensor([6], dtype=torch.uint8),
        'model.language_model.layers.0.mlp.down_proj.rowblk_word_offs': torch.tensor([0, 1536], dtype=torch.int64),
    }, str(bundle / 'model.safetensors'))

    args = SimpleNamespace(
        model=source, bundle=bundle, output=tmp_path / 'out',
        seed=52, device='cpu', gpu_linear_gib=None,
    )
    with pytest.raises(ValueError, match='rowblk-mixed|3 次元'):
        distill(args)

    tensors = shard_tensors(bundle / 'model.safetensors')
    dummy_model = SimpleNamespace(
        get_submodule=lambda name: SimpleNamespace(weight=torch.empty(128, 128)),
        get_input_embeddings=lambda: SimpleNamespace(weight=torch.empty(1, 1)),
    )
    with pytest.raises(ValueError, match='rowblk-mixed|3 次元'):
        install_student(dummy_model, tensors)
