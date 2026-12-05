import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
QUANT = ROOT / 'tools/quantize'
if str(QUANT) not in sys.path:
    sys.path.insert(0, str(QUANT))

import embed_int8_w32 as eq
import validate_exl3 as validator


def _make_inkling2_dir(
    root: Path,
    *,
    exl3: bool = False,
    multishard: bool = False,
    hidden: int = 64,
    gate_rank: int = 64,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    local_ids = [i for i in range(24) if i % 6 != 5]
    text_cfg = {
        'model_type': 'inkling2_loop_text',
        'hidden_size': hidden,
        'num_hidden_layers': 24,
        'vocab_size': 32,
        'unpadded_vocab_size': 30,
        'num_attention_heads': 4,
        'num_key_value_heads': 2,
        'head_dim': 8,
        'swa_num_attention_heads': 2,
        'swa_num_key_value_heads': 1,
        'swa_head_dim': 4,
        'd_rel': 3,
        'rel_extent': 16,
        'sliding_window_size': 16,
        'sconv_kernel_size': 4,
        'n_routed_experts': 4,
        'num_experts_per_tok': 2,
        'intermediate_size': 32,
        'local_layer_ids': local_ids,
        'n_layers_per_attn_res_block': 6,
        'loop_config': {
            'core_start': 6,
            'core_end': 18,
            'num_passes': 3,
            'gate_rank': gate_rank,
            'is_varloop': False,
        },
    }
    cfg = {'model_type': 'inkling2_loop', 'text_config': text_cfg}
    if exl3:
        cfg['quantization_config'] = {
            'quant_method': 'exl3',
            'codebook': 'mul1',
            'bits': 4.0,
            'head_bits': 6,
            'out_scales': 'always',
        }
    (root / 'config.json').write_text(json.dumps(cfg, indent=2))

    torch.manual_seed(42)
    other_tensors = {
        'model.llm.embed.weight': (torch.randn(32, hidden) * 0.1).to(torch.bfloat16),
    }
    if not exl3:
        other_tensors['model.llm.unembed.weight'] = (torch.randn(32, hidden) * 0.1).to(torch.bfloat16)
    for i in range(24):
        q_rows = 8 if i in local_ids else 32
        other_tensors[f'model.llm.layers.{i}.attn.gate_attn.weight'] = (
            torch.randn(q_rows, hidden) * 0.1
        ).to(torch.bfloat16)
        other_tensors[f'model.llm.layers.{i}.attn.wr_du.weight'] = (
            torch.randn(12 if i not in local_ids else 6, hidden) * 0.1
        ).to(torch.bfloat16)
        other_tensors[f'model.llm.layers.{i}.mlp.gate.weight'] = (
            torch.randn(4, hidden) * 0.1
        ).to(torch.bfloat16)
        if 6 <= i < 18:
            for s in ('attn', 'k', 'v', 'mlp'):
                other_tensors[f'model.llm.layers.{i}.controllers.{s}.down_weight'] = (
                    torch.randn(gate_rank, 2 * hidden) * 0.1
                ).to(torch.bfloat16)
                other_tensors[f'model.llm.layers.{i}.controllers.{s}.gain_weight'] = (
                    torch.randn(hidden, gate_rank) * 0.1
                ).to(torch.bfloat16)
                other_tensors[f'model.llm.layers.{i}.controllers.{s}.forget_weight'] = (
                    torch.randn(hidden, gate_rank) * 0.1
                ).to(torch.bfloat16)

    if exl3:
        exl_tensors = {
            'model.llm.unembed.trellis': torch.zeros((8, 8, 96), dtype=torch.int16),
            'model.llm.unembed.suh': torch.ones(128, dtype=torch.float16),
            'model.llm.unembed.svh': torch.ones(128, dtype=torch.float16),
            'model.llm.unembed.mul1': torch.tensor(validator.MUL24, dtype=torch.int32),
        }
        if multishard:
            save_file(exl_tensors, str(root / 'head.safetensors'))
            save_file(other_tensors, str(root / 'other.safetensors'))
            weight_map = {
                **dict.fromkeys(exl_tensors, 'head.safetensors'),
                **dict.fromkeys(other_tensors, 'other.safetensors'),
            }
            (root / 'model.safetensors.index.json').write_text(
                json.dumps({'metadata': {'total_size': 0}, 'weight_map': weight_map}, indent=2)
            )
        else:
            save_file({**exl_tensors, **other_tensors}, str(root / 'model.safetensors'))
    else:
        save_file(other_tensors, str(root / 'model.safetensors'))
    return root


class TestInkling2Int8W32(unittest.TestCase):
    def test_quantize_inkling2_int8_exl3_out_dir_preserves_src_and_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_inkling2_dir(root / 'src_exl3', exl3=True, multishard=True)
            out = root / 'out_exl3'
            src_index_before = (src / 'model.safetensors.index.json').read_text()
            cli = ROOT / 'tools/quantize/shelf_quantize.py'
            subprocess.run(
                [sys.executable, str(cli), 'quantize-inkling2-int8', '--model-dir', str(src), '--out-dir', str(out)],
                check=True,
            )
            self.assertEqual((src / 'model.safetensors.index.json').read_text(), src_index_before)
            self.assertFalse((src / 'quantization_config.json').exists())

            qc = json.loads((out / 'quantization_config.json').read_text())
            self.assertEqual(qc['quant_method'], 'exl3')
            ts = qc['tensor_storage']
            self.assertEqual(len(ts), 24 + 144)

            idx = json.loads((out / 'model.safetensors.index.json').read_text())['weight_map']
            with safe_open(str(out / 'other.safetensors'), framework='pt', device='cpu') as f:
                keys = set(f.keys())
                self.assertIn('model.llm.embed.weight', keys)
                self.assertIn('model.llm.layers.0.attn.wr_du.weight', keys)
                self.assertIn('model.llm.layers.0.mlp.gate.weight', keys)
                for i in range(24):
                    g_prefix = f'model.llm.layers.{i}.attn.gate_attn'
                    self.assertNotIn(f'{g_prefix}.weight', keys)
                    self.assertIn(f'{g_prefix}.int8_w32', keys)
                    self.assertIn(f'{g_prefix}.int8_w32_scales', keys)
                    self.assertEqual(idx[f'{g_prefix}.int8_w32'], 'other.safetensors')
                    self.assertIn(g_prefix, ts)
                for i in range(6, 18):
                    for s in ('attn', 'k', 'v', 'mlp'):
                        for p in ('down_weight', 'gain_weight', 'forget_weight'):
                            c_prefix = f'model.llm.layers.{i}.controllers.{s}.{p}'
                            self.assertNotIn(c_prefix, keys)
                            self.assertIn(f'{c_prefix}.int8_w32', keys)
                            self.assertIn(f'{c_prefix}.int8_w32_scales', keys)
                            self.assertIn(c_prefix, ts)
                            stored = ts[c_prefix]['stored_tensors']
                            self.assertEqual(
                                set(stored.keys()),
                                {f'{c_prefix}.int8_w32', f'{c_prefix}.int8_w32_scales'},
                            )

            self.assertEqual(validator.validate(out, require_exl3=True), 1)
            self.assertEqual(validator.validate(out, require_exl3=False), 1 + 24 + 144)

            with self.assertRaises(ValueError):
                eq.quantize_inkling2_int8_dir(out, out_dir=root / 'reconvert_fail')

    def test_quantize_inkling2_int8_non_exl3_and_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_inkling2_dir(root / 'src_bf16', exl3=False, multishard=False)
            out = root / 'out_bf16'
            cli = ROOT / 'tools/quantize/shelf_quantize.py'
            subprocess.run(
                [sys.executable, str(cli), 'quantize-inkling2-int8', '--model', str(src), '--out-dir', str(out)],
                check=True,
            )
            self.assertFalse((out / 'quantization_config.json').exists())
            self.assertEqual(validator.validate(out, require_exl3=False), 24 + 144)

            subprocess.run(
                [sys.executable, str(cli), 'quantize-inkling2-int8', '--model', str(src), '--in-place'],
                check=True,
            )
            self.assertEqual(validator.validate(src, require_exl3=False), 24 + 144)

    def test_quantize_inkling2_int8_rejects_non_inkling2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'qwen'
            root.mkdir()
            (root / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5'}))
            save_file({'model.embed_tokens.weight': torch.zeros((4, 32), dtype=torch.bfloat16)}, str(root / 'model.safetensors'))
            with self.assertRaises(ValueError):
                eq.quantize_inkling2_int8_dir(root, out_dir=Path(tmp) / 'out')

    def test_inkling2_quantize_aux_quant_default_and_bf16_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_inkling2_dir(root / 'src', exl3=False, multishard=False, hidden=128, gate_rank=64)
            fake_ext = mock.MagicMock()
            fake_ext.exl3_mul1_multiplier.return_value = validator.MUL24
            saved_keys = ('exllamav3', 'exllamav3.ext', 'exllamav3.modules', 'exllamav3.modules.quant',
                          'exllamav3.modules.quant.exl3_lib', 'exllamav3.modules.quant.exl3_lib.quantize',
                          'exllamav3_ext', 'inkling2_quantize', 'inkling2_calibration')
            saved = {k: sys.modules.get(k) for k in saved_keys}
            try:
                sys.modules['exllamav3_ext'] = fake_ext
                sys.modules['exllamav3'] = mock.MagicMock()
                sys.modules['exllamav3.ext'] = mock.MagicMock(exllamav3_ext=fake_ext)
                sys.modules['exllamav3.modules'] = mock.MagicMock()
                sys.modules['exllamav3.modules.quant'] = mock.MagicMock()
                sys.modules['exllamav3.modules.quant.exl3_lib'] = mock.MagicMock()
                sys.modules['exllamav3.modules.quant.exl3_lib.quantize'] = mock.MagicMock()
                import importlib.util
                spec = importlib.util.spec_from_file_location('inkling2_quantize', QUANT / 'inkling2_quantize.py')
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

                def fake_packed(weight, samples, bits, name):
                    n = ((-weight.size(0)) % 128) + weight.size(0)
                    k = weight.size(1)
                    return {
                        f'{name}.trellis': torch.zeros((max(128, k) // 16, max(128, n) // 16, bits * 16), dtype=torch.int16),
                        f'{name}.suh': torch.ones(max(128, k), dtype=torch.float16),
                        f'{name}.svh': torch.ones(max(128, n), dtype=torch.float16),
                        f'{name}.mul1': torch.tensor(validator.MUL24, dtype=torch.int32),
                    }

                out_int8 = root / 'out_int8'
                out_int8.mkdir()
                with safe_open(str(src / 'model.safetensors'), framework='pt', device='cpu') as f, \
                     mock.patch.object(mod, 'packed', side_effect=fake_packed):
                    cfg = json.loads((src / 'config.json').read_text())['text_config']
                    mod.convert(f, cfg, {}, torch.zeros((1, 128)), [], out_int8, torch.device('cpu'))
                self.assertTrue((out_int8 / 'quantization_config.json').exists())
                with safe_open(str(out_int8 / 'other.safetensors'), framework='pt', device='cpu') as f:
                    keys = set(f.keys())
                    self.assertIn('model.llm.layers.0.attn.gate_attn.int8_w32', keys)
                    self.assertIn('model.llm.layers.6.controllers.attn.down_weight.int8_w32', keys)
                    self.assertNotIn('model.llm.layers.0.attn.gate_attn.weight', keys)

                out_bf16 = root / 'out_bf16'
                out_bf16.mkdir()
                with safe_open(str(src / 'model.safetensors'), framework='pt', device='cpu') as f, \
                     mock.patch.object(mod, 'packed', side_effect=fake_packed):
                    cfg = json.loads((src / 'config.json').read_text())['text_config']
                    mod.convert(f, cfg, {}, torch.zeros((1, 128)), [], out_bf16, torch.device('cpu'), aux_quant='bf16')
                self.assertFalse((out_bf16 / 'quantization_config.json').exists())
                with safe_open(str(out_bf16 / 'other.safetensors'), framework='pt', device='cpu') as f:
                    keys = set(f.keys())
                    self.assertIn('model.llm.layers.0.attn.gate_attn.weight', keys)
                    self.assertIn('model.llm.layers.6.controllers.attn.down_weight', keys)
            finally:
                for k, old in saved.items():
                    if old is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = old


if __name__ == '__main__':
    unittest.main()
