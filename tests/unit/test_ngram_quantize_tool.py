import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/quantize'))
import ngram_quantize as tool


class QuantizeToolTest(unittest.TestCase):
    def test_model_family_specs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layers = [1, 11, 21, 31]
            config = {'engram_layer_ids': [x + 1 for x in layers],
                      'engram_layer_head_vocab_sizes': {str(x + 1): [[2] * 8, [3] * 8] for x in layers}}
            (root / 'config.json').write_text(json.dumps({'text_config': config}))
            src = {}
            for layer in layers:
                name = f'model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight'
                src[name] = (root / 'source', 0, {'dtype': 'BF16', 'shape': [40, 96]})
            specs = tool.automatic_specs(root, src, 'hy4')
            self.assertEqual(len(specs), 64)
            self.assertEqual((specs[8]['layer'], specs[8]['ngram_order'], specs[8]['head'], specs[8]['segments'][0][1:]), (1, 3, 8, (16, 3)))
            self.assertEqual(tool.automatic_specs(root, src, 'auto'), specs)
            config = {'ple_layer_ids': [2], 'split_ngram_parts': 128, 'heads_per_ngram': 8,
                      'ngram_size': 3, 'ngram_vocab_size_base': 2,
                      'make_ngram_vocab_size_divisible_by': 128}
            (root / 'config.json').write_text(json.dumps({'text_config': config}))
            src = {}
            for i in range(128):
                name = f'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight'
                src[name] = (root / 'source', 0, {'dtype': 'BF16', 'shape': [3, 160]})
            specs = tool.automatic_specs(root, src, 'qwen4exp')
            self.assertEqual(len(specs), 16)
            self.assertEqual((specs[8]['layer'], specs[8]['ngram_order'], specs[8]['head']), (1, 3, 8))
            self.assertEqual(sum(segment[2] for segment in specs[8]['segments']), 23)
            self.assertGreater(len(specs[8]['segments']), 1)
            self.assertEqual(tool.automatic_specs(root, src, 'auto'), specs)
            src.pop(next(iter(src)))
            with self.assertRaises(ValueError):
                tool.automatic_specs(root, src, 'qwen4exp')
            config['ple_embed_dim'] = 2048
            (root / 'config.json').write_text(json.dumps({'text_config': config}))
            src128 = {}
            for i in range(128):
                name = f'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight'
                src128[name] = (root / 'source', 0, {'dtype': 'BF16', 'shape': [3, 128]})
            specs128 = tool.automatic_specs(root, src128, 'qwen4exp')
            self.assertEqual(len(specs128), 16)
            self.assertEqual(tool.automatic_specs(root, src128, 'auto'), specs128)
            with self.assertRaises(ValueError):
                tool.automatic_specs(root, {**src128, next(iter(src128)): (root / 'source', 0, {'dtype': 'BF16', 'shape': [3, 160]})}, 'qwen4exp')

    def test_rows_cross_shard_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = {}
            for i in range(2):
                data = np.arange(i * 12, (i + 1) * 12, dtype='<u2').reshape(4, 3)
                path = root / str(i)
                path.write_bytes(data.tobytes())
                src[str(i)] = (path, 0, {'dtype': 'BF16', 'shape': [4, 3], 'data_offsets': [0, data.nbytes]})
            rows = tool.source_rows(src, [('0', 2, 2), ('1', 0, 3)], 1, 3)
            np.testing.assert_array_equal(rows, np.arange(9, 18, dtype='<u2').reshape(3, 3))

    def test_automatic_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(17)
            for family in ('hy4', 'qwen4exp'):
                source = root / family
                source.mkdir()
                arrays = {}
                if family == 'hy4':
                    layers = [1, 11, 21, 31]
                    config = {'engram_layer_ids': [x + 1 for x in layers],
                              'engram_layer_head_vocab_sizes': {str(x + 1): [[2] * 8, [2] * 8] for x in layers}}
                    for layer in layers:
                        arrays[f'model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight'] = (32, 96)
                else:
                    config = {'ple_layer_ids': [2], 'split_ngram_parts': 128, 'heads_per_ngram': 8,
                              'ngram_size': 3, 'ngram_vocab_size_base': 2,
                              'make_ngram_vocab_size_divisible_by': 128}
                    for i in range(128):
                        arrays[f'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight'] = (3, 160)
                (source / 'config.json').write_text(json.dumps({'text_config': config}))
                header, payload, offset = {}, [], 0
                for name, shape in arrays.items():
                    data = (rng.normal(size=shape).astype(np.float32).view(np.uint32) >> 16).astype('<u2').tobytes()
                    header[name] = {'dtype': 'BF16', 'shape': shape, 'data_offsets': [offset, offset + len(data)]}
                    payload.append(data)
                    offset += len(data)
                raw = json.dumps(header).encode()
                raw += b' ' * (-len(raw) % 8)
                with (source / 'model.safetensors').open('wb') as f:
                    f.write(struct.pack('<Q', len(raw)) + raw)
                    for data in payload:
                        f.write(data)
                output = root / (family + '-out')
                subprocess.run([sys.executable, str(ROOT / 'tools/quantize/ngram_quantize.py'), 'convert',
                                str(source), str(output), '--model-family', family, '--max-rows', '2',
                                '--threads', '1', '--sample-rows', '2'], check=True, capture_output=True)
                tables = json.loads((output / 'ngram_manifest.json').read_text())['tables']
                self.assertEqual(len(tables), 64 if family == 'hy4' else 16)
                for i, table in enumerate(tables):
                    self.assertEqual((table['head'], table['ngram_order']), (i % 16, 2 + (i % 16) // 8))
                    self.assertEqual(table['layer'], ([1, 11, 21, 31][i // 16] if family == 'hy4' else 1))

    def test_profiles_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'input'
            source.mkdir()
            rng = np.random.default_rng(7)
            arrays = [(rng.normal(size=(67, 19)).astype(np.float32).view(np.uint32) >> 16).astype('<u2') for _ in range(2)]
            header = {}
            offset = 0
            for i, a in enumerate(arrays):
                header[f'ngram.embedding.{i}'] = {'dtype': 'BF16', 'shape': list(a.shape), 'data_offsets': [offset, offset + a.nbytes]}
                offset += a.nbytes
            raw = json.dumps(header).encode()
            raw += b' ' * (-len(raw) % 8)
            with (source / 'model.safetensors').open('wb') as f:
                f.write(struct.pack('<Q', len(raw)) + raw)
                for a in arrays:
                    f.write(a.tobytes())
            spec = root / 'spec.json'
            spec.write_text(json.dumps([{'name': name, 'layer': i, 'ngram_order': 2, 'head': i} for i, name in enumerate(header)]))
            bits = root / 'bits.json'
            bits.write_text(json.dumps({list(header)[0]: 4, list(header)[1]: 5}))
            lib = tool.library()
            for profile in ('ngram4', 'ngram5', 'mixed', 'ngram6', 'ngram8'):
                out = root / profile
                command = [sys.executable, str(ROOT / 'tools/quantize/ngram_quantize.py'), 'convert', str(source), str(out), '--tensor-spec', str(spec), '--profile', profile, '--bits-map', str(bits) if profile == 'mixed' else str(root / 'empty.json'), '--threads', '2', '--chunk-rows', '13']
                if profile == 'ngram6':
                    command.extend(['--source-model', 'public/model'])
                (root / 'empty.json').write_text('{}')
                subprocess.run(command, check=True, capture_output=True)
                subprocess.run([sys.executable, command[1], 'verify', str(out)], check=True, capture_output=True)
                m = json.loads((out / 'ngram_manifest.json').read_text())
                self.assertEqual(m['source_model'], 'public/model' if profile == 'ngram6' else source.name)
                expected_codec = 'int6-w32-f16' if profile == 'ngram6' else ('int8-row-f16' if profile == 'ngram8' else 'lloyd-row-f16')
                self.assertEqual(m['codec'], expected_codec)
                for i, t in enumerate(m['tables']):
                    p = out / t['shard']
                    with p.open('rb') as f:
                        n = struct.unpack('<Q', f.read(8))[0]
                        h = json.loads(f.read(n))
                    base = n + 8
                    def read(name, dtype):
                        a, b = h[name]['data_offsets']
                        data = np.memmap(p, dtype=dtype, mode='r', offset=base + a, shape=((b - a) // np.dtype(dtype).itemsize,))
                        return np.require(data, requirements=['A', 'C'])
                    decoded = np.empty(arrays[i].shape, dtype=np.float32)
                    if expected_codec == 'lloyd-row-f16':
                        self.assertIn('codebook_tensor', t)
                        self.assertNotIn('group_size', t)
                        codes = read(t['codes_tensor'], 'u1')
                        scales = read(t['scale_tensor'], '<u2')
                        book = read(t['codebook_tensor'], '<u2')
                        tool.call(lib.shelf_ngram_decode_rows_f32, tool.ptr(codes), tool.ptr(scales), tool.ptr(book), 67, 19, t['bits'], tool.ptr(decoded))
                        max_rel = 0.16
                    elif expected_codec == 'int6-w32-f16':
                        self.assertNotIn('codebook_tensor', t)
                        self.assertEqual(t['group_size'], 32)
                        self.assertEqual(h[t['codes_tensor']]['dtype'], 'U8')
                        self.assertEqual(h[t['scale_tensor']]['shape'], [67, 1])
                        codes = read(t['codes_tensor'], 'u1')
                        scales = read(t['scale_tensor'], '<u2')
                        tool.call(lib.shelf_ngram_decode_rows_f32, tool.ptr(codes), tool.ptr(scales), None, 67, 19, 6, tool.ptr(decoded))
                        max_rel = 0.035
                    else:
                        self.assertNotIn('codebook_tensor', t)
                        self.assertNotIn('group_size', t)
                        self.assertEqual(h[t['codes_tensor']]['dtype'], 'I8')
                        self.assertEqual(h[t['scale_tensor']]['shape'], [67])
                        codes = read(t['codes_tensor'], 'i1')
                        scales = read(t['scale_tensor'], '<u2')
                        tool.call(lib.shelf_ngram_decode_rows_f32, tool.ptr(codes), tool.ptr(scales), None, 67, 19, 8, tool.ptr(decoded))
                        max_rel = 0.015
                    original = (arrays[i].astype(np.uint32) << 16).view(np.float32)
                    self.assertLess(np.linalg.norm(original - decoded) / np.linalg.norm(original), max_rel)
                t = m['tables'][0]
                p = out / t['shard']
                with p.open('r+b') as f:
                    n = struct.unpack('<Q', f.read(8))[0]
                    h = json.loads(f.read(n))
                    f.seek(8 + n + h[t['scale_tensor']]['data_offsets'][0])
                    f.write(b'\x00\xfc')
                result = subprocess.run([sys.executable, command[1], 'verify', str(out)], capture_output=True)
                self.assertNotEqual(result.returncode, 0)

    def test_ple_only_shards_ngram6_and_ngram8(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'ple-only-src'
            source.mkdir()
            config = {
                'ple_layer_ids': [2], 'split_ngram_parts': 128, 'heads_per_ngram': 8,
                'ngram_size': 3, 'ngram_vocab_size_base': 2,
                'make_ngram_vocab_size_divisible_by': 128,
                'ple_embed_dim': 2048,
            }
            (source / 'config.json').write_text(json.dumps({'text_config': config}))
            rng = np.random.default_rng(123)
            for file_idx in range(4):
                header, payload, offset = {}, [], 0
                for shard_idx in range(file_idx * 32, (file_idx + 1) * 32):
                    name = f'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard_idx}.weight'
                    arr = (rng.normal(size=(3, 128)).astype(np.float32).view(np.uint32) >> 16).astype('<u2')
                    if shard_idx == 0:
                        arr[0] = 0
                    data = arr.tobytes()
                    header[name] = {'dtype': 'BF16', 'shape': [3, 128], 'data_offsets': [offset, offset + len(data)]}
                    payload.append(data)
                    offset += len(data)
                raw = json.dumps(header).encode()
                raw += b' ' * (-len(raw) % 8)
                with (source / f'ple-only-{file_idx:02d}.safetensors').open('wb') as f:
                    f.write(struct.pack('<Q', len(raw)) + raw)
                    for data in payload:
                        f.write(data)
            for profile, expected_codec, expected_bits in (('ngram6', 'int6-w32-f16', 6), ('ngram8', 'int8-row-f16', 8)):
                out = root / f'out-{profile}'
                proc = subprocess.run(
                    [sys.executable, str(ROOT / 'tools/quantize/ngram_quantize.py'), 'convert',
                     str(source), str(out), '--profile', profile, '--threads', '2'],
                    check=True, capture_output=True, text=True,
                )
                self.assertIn('verify: PASS', proc.stdout)
                self.assertIn('relative_l2=', proc.stdout)
                self.assertIn('rows/s=', proc.stdout)
                self.assertIn('file_bytes=', proc.stdout)
                m = json.loads((out / 'ngram_manifest.json').read_text())
                self.assertEqual(m['codec'], expected_codec)
                self.assertEqual(m['profile'], profile)
                self.assertEqual(len(m['tables']), 16)
                for t in m['tables']:
                    self.assertEqual(t['bits'], expected_bits)
                    self.assertEqual(t['dim'], 128)
                    self.assertNotIn('codebook_tensor', t)
                    if profile == 'ngram6':
                        self.assertEqual(t['group_size'], 32)
                    else:
                        self.assertNotIn('group_size', t)
                t0 = m['tables'][0]
                p0 = out / t0['shard']
                with p0.open('r+b') as f:
                    n = struct.unpack('<Q', f.read(8))[0]
                    h = json.loads(f.read(n))
                    f.seek(8 + n + h[t0['codes_tensor']]['data_offsets'][0])
                    f.write(b'\x3f' if profile == 'ngram6' else b'\x80')
                bad_res = subprocess.run(
                    [sys.executable, str(ROOT / 'tools/quantize/ngram_quantize.py'), 'verify', str(out)],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(bad_res.returncode, 0)

    def test_qwen_ple_rejects_unsupported_dims(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = {}
            for i in range(128):
                name = f'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight'
                src[name] = (root / 'source', 0, {'dtype': 'BF16', 'shape': [3, 1]})
            bad_cfg = {
                'ple_layer_ids': [2], 'split_ngram_parts': 128, 'heads_per_ngram': 8,
                'ngram_size': 3, 'ngram_vocab_size_base': 2,
                'make_ngram_vocab_size_divisible_by': 128,
                'ple_head_dim': 1, 'ple_embed_dim': 16,
            }
            (root / 'config.json').write_text(json.dumps({'text_config': bad_cfg}))
            with self.assertRaises(ValueError):
                tool.automatic_specs(root, src, 'qwen4exp')

            for extra in (
                {'ple_head_dim': 64, 'ple_embed_dim': 1024},
                {'ple_embed_dim': 1024},
                {'ple_head_dim': 128, 'ple_embed_dim': 2560},
                {'ple_head_dim': True, 'ple_embed_dim': 16},
            ):
                cfg = {
                    'ple_layer_ids': [2], 'split_ngram_parts': 128, 'heads_per_ngram': 8,
                    'ngram_size': 3, 'ngram_vocab_size_base': 2,
                    'make_ngram_vocab_size_divisible_by': 128,
                    **extra,
                }
                dim = 160 if extra.get('ple_head_dim') == 160 else (128 if extra.get('ple_head_dim') == 128 else 64)
                (root / 'config.json').write_text(json.dumps({'text_config': cfg}))
                bad_src = {k: (p, o, {'dtype': 'BF16', 'shape': [3, dim]}) for k, (p, o, _) in src.items()}
                with self.assertRaises(ValueError):
                    tool.automatic_specs(root, bad_src, 'qwen4exp')

            source = root / 'bad-model'
            source.mkdir()
            (source / 'config.json').write_text(json.dumps({'text_config': bad_cfg}))
            header, payload, offset = {}, [], 0
            for i in range(128):
                name = f'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight'
                data = np.zeros((3, 1), dtype='<u2').tobytes()
                header[name] = {'dtype': 'BF16', 'shape': [3, 1], 'data_offsets': [offset, offset + len(data)]}
                payload.append(data)
                offset += len(data)
            raw = json.dumps(header).encode()
            raw += b' ' * (-len(raw) % 8)
            with (source / 'model.safetensors').open('wb') as f:
                f.write(struct.pack('<Q', len(raw)) + raw)
                for data in payload:
                    f.write(data)
            res = subprocess.run(
                [sys.executable, str(ROOT / 'tools/quantize/ngram_quantize.py'), 'convert',
                 str(source), str(root / 'bad-out'), '--model-family', 'qwen4exp', '--threads', '1'],
                capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)


if __name__ == '__main__':
    unittest.main()
