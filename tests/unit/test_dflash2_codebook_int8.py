import errno
import json
import os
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


def _make_dflash2_bf16_dir(
    root: Path,
    *,
    vocab: int = 16,
    rank: int = 64,
    hidden: int = 32,
    exl3: bool = False,
    multishard: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        'architectures': ['DFlash2DraftModel'],
        'vocab_size': vocab,
        'hidden_size': hidden,
        'intermediate_size': hidden * 2,
        'num_hidden_layers': 1,
        'num_attention_heads': 2,
        'num_key_value_heads': 1,
        'head_dim': 16,
        'sliding_window': 64,
        'is_causal': False,
        'tie_word_embeddings': False,
        'rms_norm_eps': 1e-6,
        'num_target_layers': 4,
        'dflash_config': {
            'block_size': 4,
            'conv_group_size': 16,
            'conv_kernel_size': 2,
            'mask_token_id': 3,
            'selector_rank': rank,
            'selector_top_k': 4,
            'target_layer_ids': [1, 2],
        },
    }
    if exl3:
        cfg['quantization_config'] = {'quant_method': 'exl3', 'bits': 4.0}
    (root / 'config.json').write_text(json.dumps(cfg, indent=2))

    torch.manual_seed(17)
    pred = (torch.randn(vocab, rank) * 0.25).to(torch.bfloat16)
    succ = (torch.randn(vocab, rank) * 0.25).to(torch.bfloat16)
    tensors = {
        'candidate_selector.predecessor_codebook': pred,
        'candidate_selector.successor_codebook': succ,
        'candidate_selector.hidden_projection.weight': (torch.randn(rank, hidden) * 0.1).to(torch.bfloat16),
        'hidden_norm.weight': torch.ones(hidden, dtype=torch.bfloat16),
        'norm.weight': torch.ones(hidden, dtype=torch.bfloat16),
    }
    if exl3:
        tensors.update({
            'fc.trellis': torch.zeros((8, 8, 64), dtype=torch.int16),
            'fc.suh': torch.ones(128, dtype=torch.float16),
            'fc.svh': torch.ones(128, dtype=torch.float16),
            'fc.mul1': torch.tensor(validator.MUL24, dtype=torch.int32),
        })
    else:
        tensors['fc.weight'] = (torch.randn(hidden, hidden * 2) * 0.1).to(torch.bfloat16)
        tensors['layers.0.self_attn.q_proj.weight'] = (torch.randn(hidden, hidden) * 0.1).to(torch.bfloat16)

    if multishard:
        s1_keys = {'candidate_selector.predecessor_codebook', 'hidden_norm.weight'}
        s1 = {k: tensors[k] for k in s1_keys}
        s2 = {k: v for k, v in tensors.items() if k not in s1_keys}
        save_file(s1, str(root / 'model-00001-of-00002.safetensors'))
        save_file(s2, str(root / 'model-00002-of-00002.safetensors'))
        weight_map = {k: ('model-00001-of-00002.safetensors' if k in s1_keys else 'model-00002-of-00002.safetensors') for k in tensors}
        (root / 'model.safetensors.index.json').write_text(json.dumps({
            'metadata': {'total_size': sum(t.numel() * t.element_size() for t in tensors.values())},
            'weight_map': weight_map,
        }, indent=2))
    else:
        save_file(tensors, str(root / 'model.safetensors'))
    return root


class TestDFlash2CodebookInt8(unittest.TestCase):
    def test_quantize_dflash2_codebooks_bf16_out_dir_and_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_dflash2_bf16_dir(root / 'src_bf16', vocab=16, rank=64, exl3=False)
            out = root / 'out_bf16'
            cli = ROOT / 'tools/quantize/shelf_quantize.py'
            subprocess.run(
                [sys.executable, str(cli), 'quantize-dflash2-codebooks', '--model', str(src), '--out-dir', str(out)],
                check=True,
            )
            self.assertFalse((out / 'quantization_config.json').exists())
            with safe_open(str(out / 'model.safetensors'), framework='pt', device='cpu') as f:
                keys = set(f.keys())
                for cb in eq.DFLASH2_CODEBOOK_KEYS:
                    self.assertNotIn(cb, keys)
                    self.assertIn(f'{cb}.int8_w32', keys)
                    self.assertIn(f'{cb}.int8_w32_scales', keys)
                    self.assertEqual(f.get_tensor(f'{cb}.int8_w32').dtype, torch.int8)
                    self.assertEqual(tuple(f.get_tensor(f'{cb}.int8_w32').shape), (16, 64))
                    self.assertEqual(f.get_tensor(f'{cb}.int8_w32_scales').dtype, torch.float16)
                    self.assertEqual(tuple(f.get_tensor(f'{cb}.int8_w32_scales').shape), (16, 2))
            subprocess.run(
                [sys.executable, str(QUANT / 'validate_exl3.py'), '--allow-non-exl3', str(out)],
                check=True,
            )
            bad_val = subprocess.run(
                [sys.executable, str(QUANT / 'validate_exl3.py'), str(out)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_val.returncode, 0)

            src_ip = _make_dflash2_bf16_dir(root / 'src_ip', vocab=16, rank=64, exl3=False)
            subprocess.run(
                [sys.executable, str(cli), 'quantize-codebooks', '--model', str(src_ip), '--in-place'],
                check=True,
            )
            self.assertEqual(validator.validate(src_ip, require_exl3=False), 2)

            # quantize-embed must still reject DFlash2 models without embed_tokens.
            with self.assertRaises(ValueError):
                eq.quantize_embed_dir(src, out_dir=root / 'should_fail_embed')

    def test_quantize_dflash2_codebooks_exl3_creates_quantization_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_dflash2_bf16_dir(root / 'src_exl3', vocab=16, rank=64, exl3=True)
            out = root / 'out_exl3'
            cli = ROOT / 'tools/quantize/shelf_quantize.py'
            subprocess.run(
                [sys.executable, str(cli), 'quantize-dflash2-codebooks', '--model', str(src), '--out-dir', str(out)],
                check=True,
            )
            qc = json.loads((out / 'quantization_config.json').read_text())
            for cb in eq.DFLASH2_CODEBOOK_KEYS:
                self.assertIn(cb, qc['tensor_storage'])
                stored = qc['tensor_storage'][cb]['stored_tensors']
                self.assertEqual(
                    set(stored.keys()),
                    {f'{cb}.int8_w32', f'{cb}.int8_w32_scales'},
                )
            subprocess.run(
                [sys.executable, str(cli), 'validate', str(out)],
                check=True,
            )

    def test_dflash2_quantize_fp8_with_int8_codebooks_and_in_place_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_dflash2_bf16_dir(root / 'src_bf16', vocab=16, rank=64, hidden=128, exl3=False)
            dst_int8 = root / 'dst_fp8_int8'
            dst_bf16 = root / 'dst_fp8_bf16'
            dq = ROOT / 'tools/quantize/dflash2_quantize.py'
            subprocess.run(
                [sys.executable, str(dq), '--src', str(src), '--dst', str(dst_int8), '--format', 'fp8'],
                check=True,
            )
            sq = json.loads((dst_int8 / 'shelf_quantization.json').read_text())
            for cb in eq.DFLASH2_CODEBOOK_KEYS:
                self.assertEqual(sq['tensors'][cb]['quant']['encoding'], 'int8_w32_fp16_g32')
                self.assertEqual(sq['tensors'][cb]['layout']['layout_id'], 'int8_w32_row_major_block32_v1')
                self.assertEqual(sq['tensors'][cb]['payloads'][0]['dtype'], 'I8')
                self.assertEqual(sq['tensors'][cb]['payloads'][1]['dtype'], 'FP16')

            subprocess.run(
                [sys.executable, str(dq), '--src', str(src), '--dst', str(dst_bf16), '--format', 'fp8', '--codebook-quant', 'bf16'],
                check=True,
            )
            sq_bf16 = json.loads((dst_bf16 / 'shelf_quantization.json').read_text())
            for cb in eq.DFLASH2_CODEBOOK_KEYS:
                self.assertEqual(sq_bf16['tensors'][cb]['quant']['encoding'], 'bf16')

            # Convert existing shelf_quantization.json bundle with BF16 codebooks in-place.
            eq.quantize_dflash2_codebooks_dir(
                dst_bf16,
                in_place=True,
                validator=lambda d: validator.validate(d, require_exl3=False),
            )
            sq_after = json.loads((dst_bf16 / 'shelf_quantization.json').read_text())
            for cb in eq.DFLASH2_CODEBOOK_KEYS:
                self.assertEqual(sq_after['tensors'][cb]['quant']['encoding'], 'int8_w32_fp16_g32')
            self.assertEqual(sq_after['payload_bytes'], sq['payload_bytes'])

    def test_multishard_sigint_rollback_preserves_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = _make_dflash2_bf16_dir(
                root / 'src_ms', vocab=16, rank=64, exl3=True, multishard=True
            )
            idx_before = (src / 'model.safetensors.index.json').read_text()
            real_replace = os.replace
            new_shard_name = 'model-00001-of-00002.int8_w32.safetensors'

            def interrupt_after_first(a, b):
                real_replace(a, b)
                if Path(b).name == new_shard_name:
                    raise KeyboardInterrupt('simulated SIGINT')

            with mock.patch.object(eq.os, 'replace', side_effect=interrupt_after_first):
                with self.assertRaises(KeyboardInterrupt):
                    eq.quantize_dflash2_codebooks_dir(src, in_place=True)

            self.assertFalse((src / new_shard_name).exists())
            self.assertFalse((src / 'quantization_config.json').exists())
            self.assertEqual((src / 'model.safetensors.index.json').read_text(), idx_before)
            self.assertEqual(
                [p.name for p in src.iterdir() if '.tmp.' in p.name or '.bak.' in p.name],
                [],
            )

            # Simulate ENOSPC on shelf_quantization.json rollback for non-multishard.
            src_sq = _make_dflash2_bf16_dir(root / 'src_sq_rb', vocab=16, rank=64, hidden=128)
            dst_sq = root / 'dst_sq_rb'
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / 'tools/quantize/dflash2_quantize.py'),
                    '--src',
                    str(src_sq),
                    '--dst',
                    str(dst_sq),
                    '--format',
                    'fp8',
                    '--codebook-quant',
                    'bf16',
                ],
                check=True,
            )
            sq_before = (dst_sq / 'shelf_quantization.json').read_text()

            def fail_on_shard(a, b):
                if Path(b).name == 'model.safetensors':
                    raise OSError(errno.ENOSPC, 'simulated ENOSPC')
                return real_replace(a, b)

            with mock.patch.object(eq.os, 'replace', side_effect=fail_on_shard):
                with self.assertRaises(OSError):
                    eq.quantize_dflash2_codebooks_dir(dst_sq, in_place=True)

            self.assertEqual((dst_sq / 'shelf_quantization.json').read_text(), sq_before)
            with safe_open(str(dst_sq / 'model.safetensors'), framework='pt', device='cpu') as f:
                self.assertIn(eq.DFLASH2_CODEBOOK_KEYS[0], set(f.keys()))


if __name__ == '__main__':
    unittest.main()
