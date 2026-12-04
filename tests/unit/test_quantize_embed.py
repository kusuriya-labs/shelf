import errno
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
QUANT_DIR = ROOT / 'tools/quantize'
if str(QUANT_DIR) not in sys.path:
    sys.path.insert(0, str(QUANT_DIR))

import embed_int8_w32 as eq
import validate_exl3 as validator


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


class TestQuantizeEmbed(unittest.TestCase):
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

    def test_rejects_symlinks_and_bad_dims(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'bad_dim'
            src.mkdir()
            save_file({'model.embed_tokens.weight': torch.zeros((8, 48), dtype=torch.bfloat16)},
                      str(src / 'model.safetensors'))
            out_bad = root / 'out_bad'
            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(src, out_dir=out_bad)
            self.assertFalse(out_bad.exists())
            self.assertEqual([p.name for p in root.iterdir() if '.tmp.' in p.name], [])

            sym_dir = root / 'sym_dir'
            sym_dir.symlink_to(src)
            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(sym_dir, in_place=True)

    def test_in_place_multishard_failure_is_non_destructive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'multishard_fail'
            src.mkdir()
            (src / 'config.json').write_text(json.dumps({
                'model_type': 'qwen3_5',
                'vocab_size': 8,
                'hidden_size': 64,
                'quantization_config': {'quant_method': 'exl3', 'codebook': 'mul1'},
            }))
            s1 = src / 'model-00001-of-00002.safetensors'
            s2 = src / 'model-00002-of-00002.safetensors'
            save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)}, str(s1))
            save_file({'extra.embed.weight': (torch.randn(8, 31) * 0.2).to(torch.bfloat16)}, str(s2))
            idx_path = src / 'model.safetensors.index.json'
            idx_path.write_text(json.dumps({
                'metadata': {'total_size': 4096},
                'weight_map': {
                    'model.embed_tokens.weight': s1.name,
                    'extra.embed.weight': s2.name,
                },
            }))
            qc_path = src / 'quantization_config.json'
            qc_path.write_text(json.dumps({
                'quant_method': 'exl3',
                'tensor_storage': {
                    'model.embed_tokens': {
                        'stored_tensors': {
                            'model.embed_tokens.weight': {'shape': [8, 64], 'n_bytes': 1024, 'dtype': 'torch.bfloat16'},
                        }
                    }
                },
            }))
            snap = {p.name: p.read_bytes() for p in (s1, s2, idx_path, qc_path)}

            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(src, in_place=True)

            for name, raw in snap.items():
                self.assertEqual((src / name).read_bytes(), raw)
            self.assertEqual([p.name for p in src.iterdir() if '.tmp.' in p.name], [])

    def test_out_dir_rejects_existing_overlap_and_nested_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src_model'
            (src / 'assets').mkdir(parents=True)
            (src / 'config.json').write_text(json.dumps({'model_type': 'hunyuan_v1_dense'}))
            save_file({'model.embed_tokens.weight': torch.ones((8, 64), dtype=torch.bfloat16)},
                      str(src / 'model.safetensors'))

            existing_out = root / 'existing_out'
            existing_out.mkdir()
            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(src, out_dir=existing_out)

            overlap_child = src / 'nested_out'
            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(src, out_dir=overlap_child)
            self.assertFalse(overlap_child.exists())

            overlap_parent = root
            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(src, out_dir=overlap_parent)

            secret = root / 'secret.txt'
            secret.write_text('secret')
            (src / 'assets' / 'leak.txt').symlink_to(secret)
            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(src, out_dir=root / 'fresh_out')
            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(src, in_place=True)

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

    def test_in_place_multishard_second_replace_io_error_preserves_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'ms_io_err'
            src.mkdir()
            (src / 'config.json').write_text(json.dumps({
                'model_type': 'qwen3_5',
                'vocab_size': 8,
                'hidden_size': 64,
                'quantization_config': {'quant_method': 'exl3', 'codebook': 'mul1'},
            }))
            s1 = src / 'model-00001-of-00002.safetensors'
            s2 = src / 'model-00002-of-00002.safetensors'
            save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)}, str(s1))
            save_file({'extra.embed.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)}, str(s2))
            idx_path = src / 'model.safetensors.index.json'
            idx_path.write_text(json.dumps({
                'metadata': {'total_size': 4096},
                'weight_map': {
                    'model.embed_tokens.weight': s1.name,
                    'extra.embed.weight': s2.name,
                },
            }))
            qc_path = src / 'quantization_config.json'
            qc_path.write_text(json.dumps({
                'quant_method': 'exl3',
                'tensor_storage': {
                    'model.embed_tokens': {'stored_tensors': {'model.embed_tokens.weight': {'shape': [8, 64], 'n_bytes': 1024, 'dtype': 'torch.bfloat16'}}},
                    'extra.embed': {'stored_tensors': {'extra.embed.weight': {'shape': [8, 64], 'n_bytes': 1024, 'dtype': 'torch.bfloat16'}}},
                },
            }))
            snap = {p.name: p.read_bytes() for p in (s1, s2, idx_path, qc_path)}

            real_replace = os.replace
            calls = 0

            def failing_on_second(a, b):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError('injected EIO on second shard replace')
                return real_replace(a, b)

            with mock.patch.object(eq.os, 'replace', side_effect=failing_on_second):
                with self.assertRaises(OSError):
                    eq.quantize_embed_dir(src, in_place=True)

            self.assertEqual({p.name for p in src.iterdir()}, {'config.json', *snap.keys()})
            for name, raw in snap.items():
                self.assertEqual((src / name).read_bytes(), raw)

            # Injecting failure at final index switch rolls back quantization_config.json too.
            calls = 0

            def failing_on_index(a, b):
                nonlocal calls
                if Path(b) == idx_path:
                    raise OSError('injected EIO on index replace')
                return real_replace(a, b)

            with mock.patch.object(eq.os, 'replace', side_effect=failing_on_index):
                with self.assertRaises(OSError):
                    eq.quantize_embed_dir(src, in_place=True)

            self.assertEqual({p.name for p in src.iterdir()}, {'config.json', *snap.keys()})
            for name, raw in snap.items():
                self.assertEqual((src / name).read_bytes(), raw)

    def test_quantize_embed_cli_validates_before_publish_for_out_dir_and_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'bad_vocab_rows'
            src.mkdir()
            # Invalid model: config vocab_size=4 vs embedding rows=3.
            (src / 'config.json').write_text(json.dumps({
                'model_type': 'hunyuan_v1_dense',
                'vocab_size': 4,
                'hidden_size': 64,
            }))
            save_file({'model.embed_tokens.weight': (torch.randn(3, 64) * 0.1).to(torch.bfloat16)},
                      str(src / 'model.safetensors'))
            snap = {p.name: p.read_bytes() for p in src.iterdir()}

            out = root / 'bad_out'
            res_out = subprocess.run([
                sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                'quantize-embed', '--model', str(src), '--out-dir', str(out),
            ], capture_output=True, text=True)
            self.assertEqual(res_out.returncode, 1)
            self.assertFalse(out.exists())
            self.assertEqual([p.name for p in root.iterdir() if '.tmp.' in p.name], [])

            res_inp = subprocess.run([
                sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                'quantize-embed', '--model', str(src), '--in-place',
            ], capture_output=True, text=True)
            self.assertEqual(res_inp.returncode, 1)
            self.assertEqual({p.name for p in src.iterdir()}, set(snap.keys()))
            for name, raw in snap.items():
                self.assertEqual((src / name).read_bytes(), raw)

    def test_out_dir_rejects_uncreated_parent_dotdot_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src_dir'
            src.mkdir()
            (src / 'config.json').write_text(json.dumps({'model_type': 'hunyuan_v1_dense'}))
            save_file({'model.embed_tokens.weight': torch.ones((8, 64), dtype=torch.bfloat16)},
                      str(src / 'model.safetensors'))

            bad_rel = root / 'missing' / '..' / 'src_dir' / 'child'
            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(src, out_dir=bad_rel)
            self.assertFalse((root / 'missing').exists())
            self.assertFalse((src / 'child').exists())

            cwd = os.getcwd()
            try:
                os.chdir(root)
                with self.assertRaises(ValueError):
                    eq.quantize_embed_dir(Path('src_dir'), out_dir=Path('missing/../src_dir/child'))
            finally:
                os.chdir(cwd)
            self.assertFalse((root / 'missing').exists())
            self.assertFalse((src / 'child').exists())

    def test_permissions_preserve_source_mode_and_respect_umask_077(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_inplace = root / 'src_0600'
            src_inplace.mkdir(mode=0o700)
            (src_inplace / 'config.json').write_text(json.dumps({
                'vocab_size': 8,
                'hidden_size': 64,
                'quantization_config': {'quant_method': 'exl3', 'codebook': 'mul1'},
            }))
            s1 = src_inplace / 'model-00001-of-00002.safetensors'
            s2 = src_inplace / 'model-00002-of-00002.safetensors'
            save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)}, str(s1))
            save_file({'x.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
                       'x.suh': torch.ones(128, dtype=torch.float16),
                       'x.svh': torch.ones(128, dtype=torch.float16),
                       'x.mul1': torch.tensor(0x00DCD12D, dtype=torch.int32)}, str(s2))
            idx_p = src_inplace / 'model.safetensors.index.json'
            idx_p.write_text(json.dumps({
                'weight_map': {
                    'model.embed_tokens.weight': s1.name,
                    'x.trellis': s2.name,
                    'x.suh': s2.name,
                    'x.svh': s2.name,
                    'x.mul1': s2.name,
                }
            }))
            qc_p = src_inplace / 'quantization_config.json'
            qc_p.write_text(json.dumps({
                'quant_method': 'exl3',
                'tensor_storage': {
                    'model.embed_tokens': {'stored_tensors': {'model.embed_tokens.weight': {'shape': [8, 64], 'n_bytes': 1024, 'dtype': 'torch.bfloat16'}}}
                },
            }))
            for p in (s1, s2, idx_p, qc_p):
                os.chmod(p, 0o600)

            out_dir = root / 'out_umask077'
            res_out = subprocess.run(
                [
                    sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                    'quantize-embed', '--model', str(src_inplace), '--out-dir', str(out_dir),
                ],
                preexec_fn=lambda: os.umask(0o077),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_out.returncode, 0, res_out.stderr)
            self.assertEqual(stat.S_IMODE(out_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((out_dir / s1.name).stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((out_dir / idx_p.name).stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((out_dir / qc_p.name).stat().st_mode), 0o600)

            res_inp = subprocess.run(
                [
                    sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                    'quantize-embed', '--model', str(src_inplace), '--in-place',
                ],
                preexec_fn=lambda: os.umask(0o077),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_inp.returncode, 0, res_inp.stderr)
            self.assertEqual(stat.S_IMODE(idx_p.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(qc_p.stat().st_mode), 0o600)
            new_s1 = src_inplace / 'model-00001-of-00002.int8_w32.safetensors'
            self.assertTrue(new_s1.exists())
            self.assertEqual(stat.S_IMODE(new_s1.stat().st_mode), 0o600)
            self.assertEqual(validator.validate(src_inplace), 1)

    def test_in_place_commit_point_unlink_eio_and_enospc_rollback_and_flock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'ms_commit_point'
            src.mkdir()
            (src / 'config.json').write_text(json.dumps({
                'model_type': 'qwen3_5',
                'vocab_size': 8,
                'hidden_size': 64,
                'quantization_config': {'quant_method': 'exl3', 'codebook': 'mul1'},
            }))
            s1 = src / 'model-00001-of-00002.safetensors'
            s2 = src / 'model-00002-of-00002.safetensors'
            save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)}, str(s1))
            save_file({
                'extra.embed.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16),
                'x.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
                'x.suh': torch.ones(128, dtype=torch.float16),
                'x.svh': torch.ones(128, dtype=torch.float16),
                'x.mul1': torch.tensor(0x00DCD12D, dtype=torch.int32),
            }, str(s2))
            idx_path = src / 'model.safetensors.index.json'
            idx_path.write_text(json.dumps({
                'metadata': {'total_size': 4096},
                'weight_map': {
                    'model.embed_tokens.weight': s1.name,
                    'extra.embed.weight': s2.name,
                    'x.trellis': s2.name,
                    'x.suh': s2.name,
                    'x.svh': s2.name,
                    'x.mul1': s2.name,
                },
            }))
            qc_path = src / 'quantization_config.json'
            # Intentionally omit top-level 'tensor_storage' key (Blocker 5).
            qc_path.write_text(json.dumps({'quant_method': 'exl3'}))
            for p in (s1, s2, idx_path, qc_path):
                os.chmod(p, 0o600)
            snap = {p.name: p.read_bytes() for p in (s1, s2, idx_path, qc_path)}

            # Part 1: flock mutual exclusion prevents concurrent --in-place conversion.
            lock_fd = os.open(str(src), os.O_RDONLY)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    eq.quantize_embed_dir(src, in_place=True)
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)

            # Part 2: ENOSPC on index os.replace restores quantization_config via backup rename without writing.
            real_replace = os.replace

            def enospc_on_index(a, b):
                if Path(b) == idx_path:
                    raise OSError(errno.ENOSPC, 'No space left on device')
                return real_replace(a, b)

            with mock.patch.object(eq.os, 'replace', side_effect=enospc_on_index):
                with self.assertRaises(OSError):
                    eq.quantize_embed_dir(src, in_place=True)

            self.assertEqual({p.name for p in src.iterdir()}, {'config.json', *snap.keys()})
            for name, raw in snap.items():
                self.assertEqual((src / name).read_bytes(), raw)
                self.assertEqual(stat.S_IMODE((src / name).stat().st_mode), 0o600)

            # Part 3: EIO while unlinking 2nd old shard AFTER index commit must NOT roll back index/qc.
            orig_unlink = Path.unlink

            def eio_on_second_old_shard(self_path, missing_ok=False):
                if self_path == s2:
                    raise OSError(errno.EIO, 'injected EIO on second old shard unlink')
                return orig_unlink(self_path, missing_ok=missing_ok)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                with mock.patch.object(Path, 'unlink', new=eio_on_second_old_shard):
                    res = eq.quantize_embed_dir(src, in_place=True)

            self.assertEqual(res['stale_old_shards'], [s2.name])
            self.assertTrue(any(isinstance(w.message, RuntimeWarning) for w in caught))
            self.assertFalse(s1.exists())
            self.assertTrue(s2.exists())
            self.assertEqual(validator.validate(src), 1)
            idx_after = json.loads(idx_path.read_text())['weight_map']
            self.assertEqual(
                idx_after['model.embed_tokens.int8_w32'],
                'model-00001-of-00002.int8_w32.safetensors',
            )
            self.assertEqual(
                idx_after['extra.embed.int8_w32'],
                'model-00002-of-00002.int8_w32.safetensors',
            )
            qc_after = json.loads(qc_path.read_text())
            self.assertIn('tensor_storage', qc_after)
            self.assertIn('model.embed_tokens', qc_after['tensor_storage'])
            self.assertIn('extra.embed', qc_after['tensor_storage'])

    def test_quantize_embed_cli_requires_trellis_when_exl3_declared(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, (cfg_obj, qc_file_obj) in enumerate([
                ({'vocab_size': 8, 'hidden_size': 64, 'quantization_config': {'quant_method': 'exl3'}}, None),
                ({'vocab_size': 8, 'hidden_size': 64}, {'quant_method': 'exl3_int8', 'tensor_storage': {}}),
            ]):
                src = root / f'exl3_empty_{idx}'
                src.mkdir()
                (src / 'config.json').write_text(json.dumps(cfg_obj))
                if qc_file_obj is not None:
                    (src / 'quantization_config.json').write_text(json.dumps(qc_file_obj))
                save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)},
                          str(src / 'model.safetensors'))
                snap = {p.name: p.read_bytes() for p in src.iterdir()}

                out = root / f'out_bad_{idx}'
                res_out = subprocess.run([
                    sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                    'quantize-embed', '--model', str(src), '--out-dir', str(out),
                ], capture_output=True, text=True)
                self.assertEqual(res_out.returncode, 1)
                self.assertFalse(out.exists())

                res_inp = subprocess.run([
                    sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                    'quantize-embed', '--model', str(src), '--in-place',
                ], capture_output=True, text=True)
                self.assertEqual(res_inp.returncode, 1)
                self.assertEqual({p.name for p in src.iterdir()}, set(snap.keys()))
                for name, raw in snap.items():
                    self.assertEqual((src / name).read_bytes(), raw)

    def test_out_dir_copied_config_and_subdirs_respect_umask_077(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src_perms'
            tok_dir = src / 'tokenizer' / 'sub'
            tok_dir.mkdir(parents=True)
            cfg_p = src / 'config.json'
            cfg_p.write_text(json.dumps({
                'vocab_size': 8,
                'hidden_size': 64,
                'quantization_config': {'quant_method': 'exl3'},
            }))
            tok_file = tok_dir / 'vocab.txt'
            tok_file.write_text('hello\n')
            s1 = src / 'model-00001-of-00002.safetensors'
            s2 = src / 'model-00002-of-00002.safetensors'
            save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)}, str(s1))
            save_file({'x.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
                       'x.suh': torch.ones(128, dtype=torch.float16),
                       'x.svh': torch.ones(128, dtype=torch.float16),
                       'x.mul1': torch.tensor(0x00DCD12D, dtype=torch.int32)}, str(s2))
            idx_p = src / 'model.safetensors.index.json'
            idx_p.write_text(json.dumps({
                'weight_map': {
                    'model.embed_tokens.weight': s1.name,
                    'x.trellis': s2.name,
                    'x.suh': s2.name,
                    'x.svh': s2.name,
                    'x.mul1': s2.name,
                }
            }))
            # Deliberately give world/group readable modes on source files and dirs.
            os.chmod(src / 'tokenizer', 0o755)
            os.chmod(tok_dir, 0o755)
            for p in (cfg_p, tok_file, s1, s2, idx_p):
                os.chmod(p, 0o644)

            out_dir = root / 'out_umask077_copy'
            res = subprocess.run(
                [
                    sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                    'quantize-embed', '--model', str(src), '--out-dir', str(out_dir),
                ],
                preexec_fn=lambda: os.umask(0o077),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(stat.S_IMODE(out_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((out_dir / 'tokenizer').stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((out_dir / 'tokenizer' / 'sub').stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((out_dir / 'tokenizer' / 'sub' / 'vocab.txt').stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((out_dir / 'config.json').stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((out_dir / s2.name).stat().st_mode), 0o600)

    def _import_exllamav3_for_test(self):
        import types
        exl3_root = str(QUANT_DIR / 'exl3_int8')
        if exl3_root not in sys.path:
            sys.path.insert(0, exl3_root)
        try:
            import importlib
            importlib.import_module('exllamav3_ext')
            from exllamav3.loader.safetensors import SafetensorsCollection
            from exllamav3.modules.embedding import Embedding
            return SafetensorsCollection, Embedding
        except (ImportError, OSError):
            fake_ext = mock.MagicMock()
            fake_ext.exl3_mul1_multiplier.return_value = 0x00DCD12D
            with mock.patch.dict(sys.modules, {'exllamav3_ext': fake_ext}):
                from exllamav3.loader.safetensors import SafetensorsCollection
                from exllamav3.modules.embedding import Embedding
                return SafetensorsCollection, Embedding

    def test_keyboard_interrupt_right_after_index_replace_preserves_new_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'model'
            src.mkdir()
            (src / 'config.json').write_text(json.dumps({
                'vocab_size': 8,
                'hidden_size': 64,
                'quantization_config': {'quant_method': 'exl3'},
            }))
            (src / 'quantization_config.json').write_text(json.dumps({
                'quant_method': 'exl3',
                'tensor_storage': {
                    'model.embed_tokens': {
                        'stored_tensors': {
                            'model.embed_tokens.weight': {
                                'shape': [8, 64], 'n_bytes': 1024, 'dtype': 'torch.bfloat16',
                            }
                        }
                    }
                },
            }))
            s1 = src / 'model-00001-of-00002.safetensors'
            s2 = src / 'model-00002-of-00002.safetensors'
            save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)}, str(s1))
            save_file({
                'x.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
                'x.suh': torch.ones(128, dtype=torch.float16),
                'x.svh': torch.ones(128, dtype=torch.float16),
                'x.mul1': torch.tensor(0x00DCD12D, dtype=torch.int32),
            }, str(s2))
            idx_p = src / 'model.safetensors.index.json'
            idx_p.write_text(json.dumps({
                'weight_map': {
                    'model.embed_tokens.weight': s1.name,
                    'x.trellis': s2.name,
                    'x.suh': s2.name,
                    'x.svh': s2.name,
                    'x.mul1': s2.name,
                }
            }))

            real_replace = os.replace

            def interrupt_after_index_replace(src_p, dst_p):
                real_replace(src_p, dst_p)
                if Path(dst_p).name == 'model.safetensors.index.json':
                    raise KeyboardInterrupt('simulated SIGINT after index replace')

            with mock.patch.object(eq.os, 'replace', side_effect=interrupt_after_index_replace):
                with self.assertRaises(KeyboardInterrupt):
                    eq.quantize_embed_dir(src, in_place=True)

            new_shard = src / 'model-00001-of-00002.int8_w32.safetensors'
            self.assertTrue(new_shard.exists())
            idx_after = json.loads(idx_p.read_text())['weight_map']
            self.assertEqual(idx_after.get('model.embed_tokens.int8_w32'), new_shard.name)
            qc_after = json.loads((src / 'quantization_config.json').read_text())
            self.assertIn('model.embed_tokens.int8_w32', qc_after['tensor_storage']['model.embed_tokens']['stored_tensors'])
            tmp_leftovers = [p.name for p in src.iterdir() if '.tmp.' in p.name]
            self.assertEqual(tmp_leftovers, [])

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

    def test_out_dir_copies_readonly_0555_subdirs_with_umask_077(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src_ro'
            tok_sub = src / 'tokenizer' / 'sub'
            tok_sub.mkdir(parents=True)
            (src / 'config.json').write_text(json.dumps({'vocab_size': 8, 'hidden_size': 64}))
            vocab = tok_sub / 'vocab.json'
            vocab.write_text('{"a": 0}\n')
            save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)},
                      str(src / 'model.safetensors'))
            os.chmod(vocab, 0o444)
            os.chmod(tok_sub, 0o555)
            os.chmod(src / 'tokenizer', 0o555)
            try:
                out_dir = root / 'out_ro'
                res = subprocess.run(
                    [
                        sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                        'quantize-embed', '--model', str(src), '--out-dir', str(out_dir),
                    ],
                    capture_output=True,
                    text=True,
                    preexec_fn=lambda: os.umask(0o077),
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(stat.S_IMODE(out_dir.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE((out_dir / 'tokenizer').stat().st_mode), 0o500)
                self.assertEqual(stat.S_IMODE((out_dir / 'tokenizer' / 'sub').stat().st_mode), 0o500)
                self.assertEqual(stat.S_IMODE((out_dir / 'tokenizer' / 'sub' / 'vocab.json').stat().st_mode), 0o400)
            finally:
                os.chmod(src / 'tokenizer', 0o755)
                os.chmod(tok_sub, 0o755)
                os.chmod(vocab, 0o644)
                out_dir = root / 'out_ro'
                if (out_dir / 'tokenizer').exists():
                    os.chmod(out_dir / 'tokenizer', 0o755)
                if (out_dir / 'tokenizer' / 'sub').exists():
                    os.chmod(out_dir / 'tokenizer' / 'sub', 0o755)

    def test_keyboard_interrupt_right_after_qc_replace_before_commit_restores_all_4_cases(self):
        real_replace = os.replace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for has_index in (True, False):
                for has_qc_json in (True, False):
                    with self.subTest(has_index=has_index, has_qc_json=has_qc_json):
                        src = root / f'idx_{int(has_index)}_qc_{int(has_qc_json)}'
                        src.mkdir()
                        (src / 'config.json').write_text(json.dumps({
                            'vocab_size': 8,
                            'hidden_size': 64,
                            'quantization_config': {'quant_method': 'exl3'},
                        }))
                        orig_qc_bytes = None
                        qc_p = src / 'quantization_config.json'
                        if has_qc_json:
                            orig_qc_bytes = json.dumps({
                                'quant_method': 'exl3',
                                'tensor_storage': {
                                    'model.embed_tokens': {
                                        'stored_tensors': {
                                            'model.embed_tokens.weight': {
                                                'shape': [8, 64],
                                                'n_bytes': 1024,
                                                'dtype': 'torch.bfloat16',
                                            }
                                        }
                                    }
                                },
                            }).encode('utf-8')
                            qc_p.write_bytes(orig_qc_bytes)

                        embed_w = (torch.randn(8, 64) * 0.2).to(torch.bfloat16)
                        exl3_tensors = {
                            'x.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
                            'x.suh': torch.ones(128, dtype=torch.float16),
                            'x.svh': torch.ones(128, dtype=torch.float16),
                            'x.mul1': torch.tensor(0x00DCD12D, dtype=torch.int32),
                        }
                        if has_index:
                            s1 = src / 'model-00001-of-00002.safetensors'
                            s2 = src / 'model-00002-of-00002.safetensors'
                            save_file({'model.embed_tokens.weight': embed_w}, str(s1))
                            save_file(exl3_tensors, str(s2))
                            (src / 'model.safetensors.index.json').write_text(json.dumps({
                                'weight_map': {
                                    'model.embed_tokens.weight': s1.name,
                                    'x.trellis': s2.name,
                                    'x.suh': s2.name,
                                    'x.svh': s2.name,
                                    'x.mul1': s2.name,
                                }
                            }))
                        else:
                            save_file({'model.embed_tokens.weight': embed_w, **exl3_tensors}, str(src / 'model.safetensors'))

                        fired = False

                        def interrupt_after_qc_replace(src_p, dst_p):
                            nonlocal fired
                            real_replace(src_p, dst_p)
                            if (
                                not fired
                                and Path(dst_p).name == 'quantization_config.json'
                                and '.bak.' not in Path(src_p).name
                            ):
                                fired = True
                                raise KeyboardInterrupt('simulated SIGINT right after qc replace')

                        with mock.patch.object(eq.os, 'replace', side_effect=interrupt_after_qc_replace):
                            with self.assertRaises(KeyboardInterrupt):
                                eq.quantize_embed_dir(src, in_place=True)

                        if has_qc_json:
                            self.assertTrue(qc_p.exists())
                            self.assertEqual(qc_p.read_bytes(), orig_qc_bytes)
                        else:
                            self.assertFalse(qc_p.exists())

                        if has_index:
                            idx_after = json.loads((src / 'model.safetensors.index.json').read_text())['weight_map']
                            self.assertEqual(idx_after.get('model.embed_tokens.weight'), 'model-00001-of-00002.safetensors')
                            self.assertFalse((src / 'model-00001-of-00002.int8_w32.safetensors').exists())
                        else:
                            with safe_open(str(src / 'model.safetensors'), framework='pt', device='cpu') as f_disk:
                                keys = set(f_disk.keys())
                            self.assertIn('model.embed_tokens.weight', keys)
                            self.assertNotIn('model.embed_tokens.int8_w32', keys)

                        leftovers = [p.name for p in src.iterdir() if '.tmp.' in p.name or '.bak.' in p.name]
                        self.assertEqual(leftovers, [])

    def test_keyboard_interrupt_right_after_new_shard_replace_cleans_unreferenced_shard(self):
        real_replace = os.replace
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'model'
            src.mkdir()
            (src / 'config.json').write_text(json.dumps({
                'vocab_size': 8,
                'hidden_size': 64,
                'quantization_config': {'quant_method': 'exl3'},
            }))
            s1 = src / 'model-00001-of-00002.safetensors'
            s2 = src / 'model-00002-of-00002.safetensors'
            save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)}, str(s1))
            save_file({
                'x.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
                'x.suh': torch.ones(128, dtype=torch.float16),
                'x.svh': torch.ones(128, dtype=torch.float16),
                'x.mul1': torch.tensor(0x00DCD12D, dtype=torch.int32),
            }, str(s2))
            idx_p = src / 'model.safetensors.index.json'
            idx_raw = json.dumps({
                'weight_map': {
                    'model.embed_tokens.weight': s1.name,
                    'x.trellis': s2.name,
                    'x.suh': s2.name,
                    'x.svh': s2.name,
                    'x.mul1': s2.name,
                }
            })
            idx_p.write_text(idx_raw)

            new_shard_name = 'model-00001-of-00002.int8_w32.safetensors'

            def interrupt_after_shard_replace(src_p, dst_p):
                real_replace(src_p, dst_p)
                if Path(dst_p).name == new_shard_name:
                    raise KeyboardInterrupt('simulated SIGINT right after new shard replace')

            with mock.patch.object(eq.os, 'replace', side_effect=interrupt_after_shard_replace):
                with self.assertRaises(KeyboardInterrupt):
                    eq.quantize_embed_dir(src, in_place=True)

            self.assertFalse((src / new_shard_name).exists())
            self.assertTrue(s1.exists())
            self.assertEqual(idx_p.read_text(), idx_raw)
            self.assertFalse((src / 'quantization_config.json').exists())
            leftovers = [p.name for p in src.iterdir() if '.tmp.' in p.name or '.bak.' in p.name]
            self.assertEqual(leftovers, [])

    def test_unreadable_0111_subdir_propagates_error_and_fails_before_publish(self):
        if os.geteuid() == 0:
            self.skipTest('root ignores 0111 directory read permission')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src_0111'
            tok_dir = src / 'tokenizer'
            tok_dir.mkdir(parents=True)
            (src / 'config.json').write_text(json.dumps({'vocab_size': 8, 'hidden_size': 64}))
            (tok_dir / 'vocab.txt').write_text('hello\n')
            save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)},
                      str(src / 'model.safetensors'))
            os.chmod(tok_dir, 0o111)
            try:
                out_dir = root / 'out_0111'
                with self.assertRaises(PermissionError):
                    eq.quantize_embed_dir(src, out_dir=out_dir)
                self.assertFalse(out_dir.exists())

                res = subprocess.run(
                    [
                        sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                        'quantize-embed', '--model', str(src), '--out-dir', str(out_dir),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertFalse(out_dir.exists())
            finally:
                os.chmod(tok_dir, 0o755)

    def test_in_place_cleans_validate_tmp_with_readonly_0555_subdirs_and_reports_rmtree_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src_ro_inplace'
            tok_sub = src / 'tokenizer' / 'sub'
            tok_sub.mkdir(parents=True)
            (src / 'config.json').write_text(json.dumps({'vocab_size': 8, 'hidden_size': 64}))
            vocab = tok_sub / 'vocab.json'
            vocab.write_text('{"a": 0}\n')
            save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)},
                      str(src / 'model.safetensors'))
            os.chmod(vocab, 0o444)
            os.chmod(tok_sub, 0o555)
            os.chmod(src / 'tokenizer', 0o555)
            try:
                res = subprocess.run(
                    [
                        sys.executable, str(QUANT_DIR / 'shelf_quantize.py'),
                        'quantize-embed', '--model', str(src), '--in-place',
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                val_leftovers = [p.name for p in src.iterdir() if p.name.startswith('.validate.tmp.')]
                self.assertEqual(val_leftovers, [])
                self.assertEqual(vocab.read_text(), '{"a": 0}\n')

                src2 = root / 'src_ro_fail_rmtree'
                tok_sub2 = src2 / 'tokenizer' / 'sub'
                tok_sub2.mkdir(parents=True)
                (src2 / 'config.json').write_text(json.dumps({'vocab_size': 8, 'hidden_size': 64}))
                (tok_sub2 / 'vocab.json').write_text('{"b": 1}\n')
                save_file({'model.embed_tokens.weight': (torch.randn(8, 64) * 0.2).to(torch.bfloat16)},
                          str(src2 / 'model.safetensors'))

                real_rmtree = eq.shutil.rmtree

                def noop_validate_rmtree(path, *args, **kwargs):
                    if Path(path).name.startswith('.validate.tmp.'):
                        return None
                    return real_rmtree(path, *args, **kwargs)

                try:
                    with mock.patch.object(eq.shutil, 'rmtree', side_effect=noop_validate_rmtree):
                        with self.assertRaises(OSError):
                            eq.quantize_embed_dir(
                                src2,
                                in_place=True,
                                validator=lambda d: validator.validate(d, require_exl3=False),
                            )
                finally:
                    for leftover in src2.iterdir():
                        if leftover.name.startswith('.validate.tmp.'):
                            real_rmtree(leftover, ignore_errors=True)
            finally:
                os.chmod(src / 'tokenizer', 0o755)
                os.chmod(tok_sub, 0o755)
                os.chmod(vocab, 0o644)

    def test_keyboard_interrupt_right_before_qc_replace_cleans_hardlink_backup(self):
        real_replace = os.replace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for has_index in (True, False):
                with self.subTest(has_index=has_index):
                    src = root / f'pre_qc_idx_{int(has_index)}'
                    src.mkdir()
                    (src / 'config.json').write_text(json.dumps({
                        'vocab_size': 8,
                        'hidden_size': 64,
                        'quantization_config': {'quant_method': 'exl3'},
                    }))
                    orig_qc_bytes = json.dumps({
                        'quant_method': 'exl3',
                        'tensor_storage': {
                            'model.embed_tokens': {
                                'stored_tensors': {
                                    'model.embed_tokens.weight': {
                                        'shape': [8, 64],
                                        'n_bytes': 1024,
                                        'dtype': 'torch.bfloat16',
                                    }
                                }
                            }
                        },
                    }).encode('utf-8')
                    qc_p = src / 'quantization_config.json'
                    qc_p.write_bytes(orig_qc_bytes)

                    embed_w = (torch.randn(8, 64) * 0.2).to(torch.bfloat16)
                    exl3_tensors = {
                        'x.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
                        'x.suh': torch.ones(128, dtype=torch.float16),
                        'x.svh': torch.ones(128, dtype=torch.float16),
                        'x.mul1': torch.tensor(0x00DCD12D, dtype=torch.int32),
                    }
                    if has_index:
                        s1 = src / 'model-00001-of-00002.safetensors'
                        s2 = src / 'model-00002-of-00002.safetensors'
                        save_file({'model.embed_tokens.weight': embed_w}, str(s1))
                        save_file(exl3_tensors, str(s2))
                        (src / 'model.safetensors.index.json').write_text(json.dumps({
                            'weight_map': {
                                'model.embed_tokens.weight': s1.name,
                                'x.trellis': s2.name,
                                'x.suh': s2.name,
                                'x.svh': s2.name,
                                'x.mul1': s2.name,
                            }
                        }))
                    else:
                        save_file({'model.embed_tokens.weight': embed_w, **exl3_tensors}, str(src / 'model.safetensors'))

                    def interrupt_before_qc_replace(src_p, dst_p):
                        if Path(dst_p).name == 'quantization_config.json' and '.bak.' not in Path(src_p).name:
                            raise KeyboardInterrupt('simulated SIGINT right before qc replace')
                        return real_replace(src_p, dst_p)

                    with mock.patch.object(eq.os, 'replace', side_effect=interrupt_before_qc_replace):
                        with self.assertRaises(KeyboardInterrupt):
                            eq.quantize_embed_dir(src, in_place=True)

                    self.assertTrue(qc_p.exists())
                    self.assertEqual(qc_p.read_bytes(), orig_qc_bytes)
                    if has_index:
                        self.assertFalse((src / 'model-00001-of-00002.int8_w32.safetensors').exists())
                    leftovers = [p.name for p in src.iterdir() if '.tmp.' in p.name or '.bak.' in p.name]
                    self.assertEqual(leftovers, [])

    def test_validate_dir_rmtree_failure_still_rolls_back_all_shards_and_temps(self):
        real_rmtree_force = eq._rmtree_force
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for has_index in (True, False):
                for validator_fails in (True, False):
                    with self.subTest(has_index=has_index, validator_fails=validator_fails):
                        src = root / f'val_rm_idx_{int(has_index)}_vf_{int(validator_fails)}'
                        src.mkdir()
                        (src / 'config.json').write_text(json.dumps({
                            'vocab_size': 8,
                            'hidden_size': 64,
                            'quantization_config': {'quant_method': 'exl3'},
                        }))
                        orig_qc_bytes = json.dumps({
                            'quant_method': 'exl3',
                            'tensor_storage': {
                                'model.embed_tokens': {
                                    'stored_tensors': {
                                        'model.embed_tokens.weight': {
                                            'shape': [8, 64],
                                            'n_bytes': 1024,
                                            'dtype': 'torch.bfloat16',
                                        }
                                    }
                                }
                            },
                        }).encode('utf-8')
                        qc_p = src / 'quantization_config.json'
                        qc_p.write_bytes(orig_qc_bytes)

                        embed_w = (torch.randn(8, 64) * 0.2).to(torch.bfloat16)
                        exl3_tensors = {
                            'x.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
                            'x.suh': torch.ones(128, dtype=torch.float16),
                            'x.svh': torch.ones(128, dtype=torch.float16),
                            'x.mul1': torch.tensor(0x00DCD12D, dtype=torch.int32),
                        }
                        if has_index:
                            s1 = src / 'model-00001-of-00002.safetensors'
                            s2 = src / 'model-00002-of-00002.safetensors'
                            save_file({'model.embed_tokens.weight': embed_w}, str(s1))
                            save_file(exl3_tensors, str(s2))
                            (src / 'model.safetensors.index.json').write_text(json.dumps({
                                'weight_map': {
                                    'model.embed_tokens.weight': s1.name,
                                    'x.trellis': s2.name,
                                    'x.suh': s2.name,
                                    'x.svh': s2.name,
                                    'x.mul1': s2.name,
                                }
                            }))
                        else:
                            save_file({'model.embed_tokens.weight': embed_w, **exl3_tensors}, str(src / 'model.safetensors'))

                        def fail_val_rmtree(path):
                            if Path(path).name.startswith('.validate.tmp.'):
                                raise OSError(errno.EIO, 'simulated validate rmtree failure')
                            return real_rmtree_force(path)

                        def run_val(_val_dir):
                            if validator_fails:
                                raise ValueError('simulated validator error')

                        try:
                            with mock.patch.object(eq, '_rmtree_force', side_effect=fail_val_rmtree):
                                expected_exc = ValueError if validator_fails else OSError
                                with self.assertRaises(expected_exc):
                                    eq.quantize_embed_dir(src, in_place=True, validator=run_val)

                            self.assertEqual(qc_p.read_bytes(), orig_qc_bytes)
                            if has_index:
                                self.assertFalse((src / 'model-00001-of-00002.int8_w32.safetensors').exists())
                                idx_after = json.loads((src / 'model.safetensors.index.json').read_text())['weight_map']
                                self.assertEqual(idx_after.get('model.embed_tokens.weight'), 'model-00001-of-00002.safetensors')
                            else:
                                with safe_open(str(src / 'model.safetensors'), framework='pt', device='cpu') as f_disk:
                                    keys = set(f_disk.keys())
                                self.assertIn('model.embed_tokens.weight', keys)
                                self.assertNotIn('model.embed_tokens.int8_w32', keys)
                            leftovers = [p.name for p in src.iterdir() if '.tmp.' in p.name or '.bak.' in p.name]
                            # Only the .validate.tmp.* directory whose deletion failed may remain; all staging/new shards must be cleaned.
                            non_val_leftovers = [n for n in leftovers if not n.startswith('.validate.tmp.')]
                            self.assertEqual(non_val_leftovers, [])
                        finally:
                            for leftover in list(src.iterdir()):
                                if leftover.name.startswith('.validate.tmp.'):
                                    real_rmtree_force(leftover)


if __name__ == '__main__':
    unittest.main()
