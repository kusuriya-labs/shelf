import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import save_file

from quantize_embed_fixture import QUANT_DIR, eq, validator


class PublicationCases:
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
