import errno
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from unittest import mock
import warnings

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from quantize_embed_fixture import QUANT_DIR, eq, validator


class RecoveryCases:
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
