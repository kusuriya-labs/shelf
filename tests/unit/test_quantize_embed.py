import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))

from quantize_embed_fixture import QUANT_DIR, eq, validator
from quantize_embed_publication import PublicationCases
from quantize_embed_recovery import RecoveryCases


def _cpp_reference_quantize_bf16_to_int8_w32(weight_bf16: torch.Tensor):
    rows, cols = weight_bf16.shape
    blocks = cols // 32
    f32 = weight_bf16.to(torch.float32)
    codes = torch.empty((rows, cols), dtype=torch.int8)
    scales = torch.empty((rows, blocks), dtype=torch.float16)
    min_scale = 2.0 ** -24
    for r in range(rows):
        for b in range(blocks):
            blk = f32[r, b * 32:(b + 1) * 32]
            amax = float(blk.abs().max().item())
            raw = amax / 127.0 if amax > 0.0 else 1.0
            stored = torch.tensor(max(raw, min_scale) if amax > 0.0 else 1.0, dtype=torch.float16)
            scales[r, b] = stored
            inv = 1.0 / float(stored.to(torch.float32).item())
            for i in range(32):
                val = torch.tensor(float(blk[i].item()) * inv, dtype=torch.float32)
                q = int(torch.clamp(torch.round(val), -127.0, 127.0).item())
                codes[r, b * 32 + i] = q
    return codes, scales


class TestQuantizeEmbed(RecoveryCases, PublicationCases, unittest.TestCase):
    def test_formula_matches_cpp_reference(self):
        torch.manual_seed(42)
        w = (torch.randn(6, 96, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        # All-zero block, tiny subnormal block, and mixed values
        w[0, :32] = 0.0
        w[1, 32:64] = torch.tensor(1e-9, dtype=torch.bfloat16)
        w[2, 64:96] = torch.linspace(-12.0, 12.0, 32, dtype=torch.bfloat16)

        codes_fast, scales_fast = eq.quantize_bf16_to_int8_w32_host(w)
        codes_ref, scales_ref = _cpp_reference_quantize_bf16_to_int8_w32(w)
        self.assertEqual(codes_fast.dtype, torch.int8)
        self.assertEqual(scales_fast.dtype, torch.float16)
        self.assertTrue(torch.equal(codes_fast, codes_ref))
        self.assertTrue(torch.equal(scales_fast.view(torch.uint16), scales_ref.view(torch.uint16)))
        eq.validate_int8_w32_pair(codes_fast, scales_fast, 'test')

    def test_quantize_embed_multishard_out_dir_and_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src_model'
            src.mkdir()
            (src / 'config.json').write_text(json.dumps({
                'model_type': 'qwen3_5',
                'vocab_size': 16,
                'hidden_size': 64,
                'quantization_config': {'quant_method': 'exl3', 'codebook': 'mul1'},
            }))
            embed_w = (torch.randn(16, 64) * 0.2).to(torch.bfloat16)
            norm_w = torch.ones(64, dtype=torch.bfloat16)
            trellis = torch.zeros((8, 8, 64), dtype=torch.int16)
            suh = torch.ones(128, dtype=torch.float16)
            svh = torch.ones(128, dtype=torch.float16)
            mul1 = torch.tensor(0x00DCD12D, dtype=torch.int32)

            save_file({'model.language_model.embed_tokens.weight': embed_w,
                       'model.language_model.norm.weight': norm_w},
                      str(src / 'model-00001-of-00002.safetensors'))
            save_file({'model.language_model.layers.0.self_attn.q_proj.trellis': trellis,
                       'model.language_model.layers.0.self_attn.q_proj.suh': suh,
                       'model.language_model.layers.0.self_attn.q_proj.svh': svh,
                       'model.language_model.layers.0.self_attn.q_proj.mul1': mul1},
                      str(src / 'model-00002-of-00002.safetensors'))
            (src / 'model.safetensors.index.json').write_text(json.dumps({
                'metadata': {'total_size': 10000},
                'weight_map': {
                    'model.language_model.embed_tokens.weight': 'model-00001-of-00002.safetensors',
                    'model.language_model.norm.weight': 'model-00001-of-00002.safetensors',
                    'model.language_model.layers.0.self_attn.q_proj.trellis': 'model-00002-of-00002.safetensors',
                    'model.language_model.layers.0.self_attn.q_proj.suh': 'model-00002-of-00002.safetensors',
                    'model.language_model.layers.0.self_attn.q_proj.svh': 'model-00002-of-00002.safetensors',
                    'model.language_model.layers.0.self_attn.q_proj.mul1': 'model-00002-of-00002.safetensors',
                }
            }))

            out = root / 'out_model'
            subprocess.run([
                sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                'quantize-embed', '--model', str(src), '--out-dir', str(out)
            ], check=True)

            self.assertEqual((src / 'model-00002-of-00002.safetensors').stat().st_ino,
                             (out / 'model-00002-of-00002.safetensors').stat().st_ino)
            self.assertNotEqual((src / 'model-00001-of-00002.safetensors').stat().st_ino,
                                (out / 'model-00001-of-00002.safetensors').stat().st_ino)

            idx = json.loads((out / 'model.safetensors.index.json').read_text())['weight_map']
            self.assertNotIn('model.language_model.embed_tokens.weight', idx)
            self.assertEqual(idx['model.language_model.embed_tokens.int8_w32'], 'model-00001-of-00002.safetensors')
            self.assertEqual(idx['model.language_model.embed_tokens.int8_w32_scales'], 'model-00001-of-00002.safetensors')
            self.assertGreater(validator.validate(out), 0)

            with safe_open(str(out / 'model-00001-of-00002.safetensors'), framework='pt') as f:
                self.assertIn('model.language_model.norm.weight', f.keys())
                eq.validate_int8_w32_pair(
                    f.get_tensor('model.language_model.embed_tokens.int8_w32'),
                    f.get_tensor('model.language_model.embed_tokens.int8_w32_scales'),
                    'model.language_model.embed_tokens',
                )

            # In-place conversion on single-shard model without index
            single = root / 'single'
            single.mkdir()
            (single / 'config.json').write_text(json.dumps({'model_type': 'hunyuan_v1_dense'}))
            save_file({'model.embed_tokens.weight': (torch.randn(8, 32) * 0.1).to(torch.bfloat16)},
                      str(single / 'model.safetensors'))
            res = eq.quantize_embed_dir(single, in_place=True)
            self.assertEqual(res['before_bytes'], 8 * 32 * 2)
            self.assertEqual(res['after_bytes'], 8 * 32 + 8 * 1 * 2)
            self.assertGreater(validator.validate(single, require_exl3=False), 0)

            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(single, in_place=True)

    def test_fp16_scale_overflow_and_nonfinite_rejected(self):
        bad_overflow = torch.full((4, 32), 2.0 ** 24, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            eq.quantize_bf16_to_int8_w32_host(bad_overflow)

        for bad_val in (float('nan'), float('inf'), float('-inf')):
            bad = torch.zeros((4, 32), dtype=torch.bfloat16)
            bad[1, 3] = bad_val
            with self.assertRaises(ValueError):
                eq.quantize_bf16_to_int8_w32_host(bad)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'overflow_model'
            src.mkdir()
            save_file({'model.embed_tokens.weight': bad_overflow}, str(src / 'model.safetensors'))
            raw_before = (src / 'model.safetensors').read_bytes()
            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(src, in_place=True)
            self.assertEqual((src / 'model.safetensors').read_bytes(), raw_before)

    def test_quantization_config_tensor_storage_synced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'exl3_qc'
            src.mkdir()
            (src / 'config.json').write_text(json.dumps({
                'vocab_size': 8,
                'hidden_size': 64,
                'quantization_config': {'quant_method': 'exl3', 'codebook': 'mul1'},
            }))
            save_file({
                'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16),
                'x.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
                'x.suh': torch.ones(128, dtype=torch.float16),
                'x.svh': torch.ones(128, dtype=torch.float16),
                'x.mul1': torch.tensor(0x00DCD12D, dtype=torch.int32),
            }, str(src / 'model.safetensors'))
            (src / 'quantization_config.json').write_text(json.dumps({
                'quant_method': 'exl3',
                'tensor_storage': {
                    'model.embed_tokens': {
                        'stored_tensors': {
                            'model.embed_tokens.weight': {'shape': [8, 64], 'n_bytes': 1024, 'dtype': 'torch.bfloat16'},
                            'model.embed_tokens.stale_extra': {'shape': [8, 64], 'n_bytes': 1024, 'dtype': 'torch.bfloat16'},
                        }
                    }
                },
            }))

            out = root / 'exl3_qc_out'
            eq.quantize_embed_dir(src, out_dir=out)
            self.assertEqual(validator.validate(out), 1)
            qc = json.loads((out / 'quantization_config.json').read_text())
            stored = qc['tensor_storage']['model.embed_tokens']['stored_tensors']
            self.assertNotIn('model.embed_tokens.weight', stored)
            self.assertNotIn('model.embed_tokens.stale_extra', stored)
            self.assertEqual(stored['model.embed_tokens.int8_w32'], {'shape': [8, 64], 'n_bytes': 512, 'dtype': 'torch.int8'})
            self.assertEqual(stored['model.embed_tokens.int8_w32_scales'], {'shape': [8, 2], 'n_bytes': 32, 'dtype': 'torch.float16'})

    def _import_exllamav3_for_test(self):
        import importlib
        exl3_root = str(QUANT_DIR / 'exl3_int8')
        if exl3_root not in sys.path:
            sys.path.insert(0, exl3_root)
        try:
            importlib.import_module('exllamav3_ext')
        except ModuleNotFoundError as exc:
            if exc.name != 'exllamav3_ext':
                raise
            fake_ext = mock.MagicMock()
            fake_ext.exl3_mul1_multiplier.return_value = 0x00DCD12D
            sys.modules['exllamav3_ext'] = fake_ext
            self.addCleanup(sys.modules.pop, 'exllamav3_ext')
        from exllamav3.loader.safetensors import SafetensorsCollection
        from exllamav3.modules.embedding import Embedding
        return SafetensorsCollection, Embedding

    def test_exllamav3_loader_ignores_unreferenced_stale_bf16_shards(self):
        SafetensorsCollection, _ = self._import_exllamav3_for_test()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'model'
            d.mkdir()
            new_s1 = d / 'model-00001-of-00002.int8_w32.safetensors'
            stale_s1 = d / 'model-00001-of-00002.safetensors'
            s2 = d / 'model-00002-of-00002.safetensors'
            codes, scales = eq.quantize_bf16_to_int8_w32_host(torch.randn(8, 64).to(torch.bfloat16))
            save_file({
                'model.embed_tokens.int8_w32': codes,
                'model.embed_tokens.int8_w32_scales': scales,
            }, str(new_s1))
            save_file({'model.embed_tokens.weight': torch.randn(8, 64).to(torch.bfloat16)}, str(stale_s1))
            save_file({'x.weight': torch.ones((4, 4), dtype=torch.float16)}, str(s2))
            (d / 'model.safetensors.index.json').write_text(json.dumps({
                'weight_map': {
                    'model.embed_tokens.int8_w32': new_s1.name,
                    'model.embed_tokens.int8_w32_scales': new_s1.name,
                    'x.weight': s2.name,
                }
            }))

            stc = SafetensorsCollection(str(d), load_method='python')
            try:
                self.assertTrue(stc.has_tensor('model.embed_tokens.int8_w32'))
                self.assertFalse(stc.has_tensor('model.embed_tokens.weight'))
                loaded_names = {Path(p).name for p in stc.tensor_files}
                self.assertEqual(loaded_names, {new_s1.name, s2.name})
            finally:
                stc.close()

    def test_exl3_declared_without_qc_json_creates_tensor_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _make_exl3_no_qc(d: Path):
                d.mkdir(parents=True)
                (d / 'config.json').write_text(json.dumps({
                    'vocab_size': 8,
                    'hidden_size': 64,
                    'quantization_config': {'quant_method': 'exl3'},
                }))
                save_file({
                    'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16),
                    'x.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
                    'x.suh': torch.ones(128, dtype=torch.float16),
                    'x.svh': torch.ones(128, dtype=torch.float16),
                    'x.mul1': torch.tensor(0x00DCD12D, dtype=torch.int32),
                }, str(d / 'model.safetensors'))

            src_out = root / 'src_out'
            out_dir = root / 'out_dir'
            _make_exl3_no_qc(src_out)
            eq.quantize_embed_dir(src_out, out_dir=out_dir)
            self.assertTrue((out_dir / 'quantization_config.json').exists())
            qc_out = json.loads((out_dir / 'quantization_config.json').read_text())
            self.assertIn('model.embed_tokens', qc_out['tensor_storage'])
            self.assertEqual(validator.validate(out_dir, require_exl3=True), 1)

            src_inp = root / 'src_inp'
            _make_exl3_no_qc(src_inp)
            eq.quantize_embed_dir(src_inp, in_place=True)
            self.assertTrue((src_inp / 'quantization_config.json').exists())
            self.assertEqual(validator.validate(src_inp, require_exl3=True), 1)

            src_rb = root / 'src_rb'
            _make_exl3_no_qc(src_rb)
            real_replace = os.replace

            def fail_on_safetensors(a, b):
                if Path(b).name == 'model.safetensors':
                    raise OSError(errno.EIO, 'simulated replace failure')
                return real_replace(a, b)

            with mock.patch.object(eq.os, 'replace', side_effect=fail_on_safetensors):
                with self.assertRaises(OSError):
                    eq.quantize_embed_dir(src_rb, in_place=True)
            self.assertFalse((src_rb / 'quantization_config.json').exists())

    def test_exllamav3_embedding_rejects_vocab_shape_mismatch(self):
        from types import SimpleNamespace
        SafetensorsCollection, Embedding = self._import_exllamav3_for_test()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / 'model'
            d.mkdir()
            codes, scales = eq.quantize_bf16_to_int8_w32_host(torch.randn(4, 64).to(torch.bfloat16))
            save_file({
                'model.embed_tokens.int8_w32': codes,
                'model.embed_tokens.int8_w32_scales': scales,
            }, str(d / 'model.safetensors'))
            stc = SafetensorsCollection(str(d), load_method='python')
            try:
                cfg = SimpleNamespace(stc=stc)
                emb = Embedding(cfg, key='model.embed_tokens', vocab_size=5, hidden_size=64)
                with self.assertRaisesRegex(ValueError, r'shape|dimensions|expected'):
                    emb.load(torch.device('cpu'))
            finally:
                stc.close()


if __name__ == '__main__':
    unittest.main()
