import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('validate_exl3', ROOT / 'tools/quantize/validate_exl3.py')
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


class ValidateTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'config.json').write_text(json.dumps({'quantization_config': {'quant_method': 'exl3'}}))
        self.items = {'x.trellis': ('I16', [8, 8, 16], bytes(2048)),
                      'x.suh': ('F16', [128], bytes(256)),
                      'x.svh': ('F16', [128], bytes(256)),
                      'x.mul1': ('I32', [], struct.pack('<I', validator.MUL24))}

    def tearDown(self):
        self.temp.cleanup()

    def write(self):
        header, data = {}, bytearray()
        for name, (dtype, shape, value) in self.items.items():
            header[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [len(data), len(data) + len(value)]}
            data.extend(value)
        raw = json.dumps(header).encode()
        (self.root / 'model.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + data)
        (self.root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {name: 'model.safetensors' for name in self.items}}))

    def rejected(self):
        self.write()
        with self.assertRaises(ValueError):
            validator.validate(self.root)

    def test_valid(self):
        self.write()
        self.assertEqual(validator.validate(self.root), 1)

    def test_valid_single_shard_without_index(self):
        self.write()
        (self.root / 'model.safetensors.index.json').unlink()
        self.assertEqual(validator.validate(self.root), 1)

    def test_legacy_marker(self):
        self.items['x.mul1'] = ('I32', [], struct.pack('<I', 0x83DCD12D))
        self.rejected()

    def test_s0(self):
        self.items['x.s0'] = ('F16', [1], bytes(2))
        self.rejected()

    def test_mcg(self):
        self.items['x.mcg'] = self.items['x.mul1']
        self.rejected()

    def test_inkling_nonfinite(self):
        (self.root / 'config.json').write_text(json.dumps(
            {'model_type': 'inkling2_loop', 'quantization_config': {'quant_method': 'exl3'}}))
        for dtype, value in [('F16', 0xfc00), ('BF16', 0x7fc1), ('F32', 0x7f800000)]:
            with self.subTest(dtype=dtype):
                self.items['retained'] = (dtype, [1], struct.pack('<I' if dtype == 'F32' else '<H', value))
                self.rejected()

    def test_mixed_offsets(self):
        self.items['x.svh'] = ('F16', [384], bytes(768))
        offsets = (0, 1536, 3328, 5376)
        self.items['x.rowblk_rates'] = ('U8', [3], bytes((6, 7, 8)))
        self.items['x.rowblk_word_offs'] = ('I64', [4], struct.pack('<4q', *offsets))
        self.items['x.trellis'] = ('I16', [10752], bytes(21504))
        self.write()
        self.assertEqual(validator.validate(self.root), 1)
        self.items['x.rowblk_word_offs'] = ('I64', [4], struct.pack('<4q', 0, 1537, 3328, 5376))
        self.rejected()

    def test_unindexed_s0(self):
        self.write()
        header = json.dumps({'x.s0': {'dtype': 'F16', 'shape': [1], 'data_offsets': [0, 2]}}).encode()
        (self.root / 'unindexed.safetensors').write_bytes(struct.pack('<Q', len(header)) + header + bytes(2))
        with self.assertRaisesRegex(ValueError, r'\.s0'):
            validator.validate(self.root)

    def test_rejects_legacy_ngram_embedding(self):
        self.write()
        (self.root / 'ngram_embedding.safetensors').write_bytes(b'exl3')
        with self.assertRaisesRegex(ValueError, r'ngram_embedding\.safetensors'):
            validator.validate(self.root)

    def test_missing(self):
        for name in list(self.items):
            with self.subTest(name=name):
                item = self.items.pop(name)
                self.rejected()
                self.items[name] = item

    def test_int8_w32_embed_valid(self):
        self.items['model.embed_tokens.int8_w32'] = ('I8', [8, 64], bytes(8 * 64))
        self.items['model.embed_tokens.int8_w32_scales'] = ('F16', [8, 2], struct.pack('<16e', *([1.0] * 16)))
        # EXL3-declared model with int8_w32 embed must fail if quantization_config.json is missing.
        self.rejected()

        (self.root / 'quantization_config.json').write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                'model.embed_tokens': {
                    'stored_tensors': {
                        'model.embed_tokens.int8_w32': {'shape': [8, 64], 'n_bytes': 512, 'dtype': 'torch.int8'},
                        'model.embed_tokens.int8_w32_scales': {'shape': [8, 2], 'n_bytes': 32, 'dtype': 'torch.float16'},
                    }
                }
            },
        }))
        self.assertEqual(validator.validate(self.root), 1)

    def test_int8_w32_embed_rejections(self):
        self.items['model.embed_tokens.int8_w32'] = ('I8', [8, 64], bytes(8 * 64))
        self.rejected()
        self.items['model.embed_tokens.int8_w32_scales'] = ('F16', [8, 2], struct.pack('<15eH', *([1.0] * 15), 0x7e00))
        self.rejected()
        self.items['model.embed_tokens.int8_w32_scales'] = ('F16', [8, 2], struct.pack('<15eH', *([1.0] * 15), 0xbc00))
        self.rejected()
        self.items['model.embed_tokens.int8_w32'] = ('I8', [8, 48], bytes(8 * 48))
        self.items['model.embed_tokens.int8_w32_scales'] = ('F16', [8, 1], struct.pack('<8e', *([1.0] * 8)))
        self.rejected()
        self.items['model.embed_tokens.int8_w32'] = ('I8', [8, 64], bytes(8 * 64))
        self.items['model.embed_tokens.int8_w32_scales'] = ('F16', [8, 2], struct.pack('<16e', *([1.0] * 16)))
        self.items['model.embed_tokens.weight'] = ('BF16', [8, 64], bytes(8 * 64 * 2))
        self.rejected()

    def test_embed_dtype_shape_and_quantization_config_sync(self):
        (self.root / 'config.json').write_text(json.dumps({
            'vocab_size': 8,
            'hidden_size': 64,
            'quantization_config': {'quant_method': 'exl3'},
        }))
        # Blocker 7: 1D I16 embed_tokens.weight must be rejected even with valid EXL3 layers.
        self.items['model.embed_tokens.weight'] = ('I16', [64], bytes(128))
        self.rejected()

        # BF16 embed with wrong dimensions relative to config.json must be rejected.
        self.items['model.embed_tokens.weight'] = ('BF16', [16, 64], bytes(16 * 64 * 2))
        self.rejected()

        self.items['model.embed_tokens.weight'] = ('BF16', [8, 64], bytes(8 * 64 * 2))
        self.write()
        self.assertEqual(validator.validate(self.root), 1)
        self.items.pop('model.embed_tokens.weight')

        # int8_w32 embed with mismatched config dims must be rejected.
        self.items['model.embed_tokens.int8_w32'] = ('I8', [16, 64], bytes(16 * 64))
        self.items['model.embed_tokens.int8_w32_scales'] = ('F16', [16, 2], struct.pack('<32e', *([1.0] * 32)))
        self.rejected()

        # Valid int8_w32 embed + stale quantization_config.json must be rejected.
        self.items['model.embed_tokens.int8_w32'] = ('I8', [8, 64], bytes(8 * 64))
        self.items['model.embed_tokens.int8_w32_scales'] = ('F16', [8, 2], struct.pack('<16e', *([1.0] * 16)))
        qc_path = self.root / 'quantization_config.json'
        qc_path.write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                'model.embed_tokens': {
                    'stored_tensors': {
                        'model.embed_tokens.weight': {'shape': [8, 64], 'n_bytes': 1024, 'dtype': 'torch.bfloat16'}
                    }
                }
            },
        }))
        self.rejected()

        # Missing top-level tensor_storage key in EXL3 quantization_config.json must be rejected.
        qc_path.write_text(json.dumps({
            'quant_method': 'exl3',
        }))
        self.rejected()

        # Missing target module registration in tensor_storage must be rejected.
        qc_path.write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {},
        }))
        self.rejected()

        # Extra nonexistent tensor in target module stored_tensors must be rejected.
        qc_path.write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                'model.embed_tokens': {
                    'stored_tensors': {
                        'model.embed_tokens.int8_w32': {'shape': [8, 64], 'n_bytes': 512, 'dtype': 'torch.int8'},
                        'model.embed_tokens.int8_w32_scales': {'shape': [8, 2], 'n_bytes': 32, 'dtype': 'torch.float16'},
                        'model.embed_tokens.bogus': {'shape': [8, 64], 'n_bytes': 1024, 'dtype': 'torch.bfloat16'},
                    }
                }
            },
        }))
        self.rejected()

        # Updated quantization_config.json passes.
        qc_path.write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                'model.embed_tokens': {
                    'stored_tensors': {
                        'model.embed_tokens.int8_w32': {'shape': [8, 64], 'n_bytes': 512, 'dtype': 'torch.int8'},
                        'model.embed_tokens.int8_w32_scales': {'shape': [8, 2], 'n_bytes': 32, 'dtype': 'torch.float16'},
                    }
                }
            },
        }))
        self.assertEqual(validator.validate(self.root), 1)

    def test_text_config_dims_take_precedence_over_root_config(self):
        (self.root / 'config.json').write_text(json.dumps({
            'vocab_size': 4,
            'hidden_size': 32,
            'text_config': {'vocab_size': 7, 'hidden_size': 64},
            'quantization_config': {'quant_method': 'exl3'},
        }))
        # Root 4x32 dims must be rejected when text_config specifies 7x64.
        self.items['model.language_model.embed_tokens.weight'] = ('BF16', [4, 32], bytes(4 * 32 * 2))
        self.rejected()

        self.items.pop('model.language_model.embed_tokens.weight')
        self.items['model.language_model.embed_tokens.int8_w32'] = ('I8', [4, 32], bytes(4 * 32))
        self.items['model.language_model.embed_tokens.int8_w32_scales'] = ('F16', [4, 1], struct.pack('<4e', *([1.0] * 4)))
        self.rejected()

        # Matching text_config 7x64 passes once quantization_config.json registers it.
        self.items['model.language_model.embed_tokens.int8_w32'] = ('I8', [7, 64], bytes(7 * 64))
        self.items['model.language_model.embed_tokens.int8_w32_scales'] = ('F16', [7, 2], struct.pack('<14e', *([1.0] * 14)))
        self.write()
        (self.root / 'quantization_config.json').write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                'model.language_model.embed_tokens': {
                    'stored_tensors': {
                        'model.language_model.embed_tokens.int8_w32': {
                            'shape': [7, 64],
                            'n_bytes': 7 * 64,
                            'dtype': 'torch.int8',
                        },
                        'model.language_model.embed_tokens.int8_w32_scales': {
                            'shape': [7, 2],
                            'n_bytes': 7 * 4,
                            'dtype': 'torch.float16',
                        },
                    }
                }
            },
        }))
        self.assertEqual(validator.validate(self.root), 1)

    def test_shape_dtype_alignment_bitrate(self):
        original = self.items['x.trellis']
        for item in [('F16', [8, 8, 16], bytes(2048)), ('I16', [8, 8, 16, 1], bytes(2048)),
                     ('I16', [7, 8, 16], bytes(1792)), ('I16', [8, 7, 16], bytes(1792)),
                     ('I16', [8, 8, 9], bytes(1152))]:
            with self.subTest(item=item[:2]):
                self.items['x.trellis'] = item
                self.rejected()
        self.items['x.trellis'] = original
        for name in ('x.suh', 'x.svh'):
            old = self.items[name]
            self.items[name] = ('I16', [128], bytes(256))
            self.rejected()
            self.items[name] = ('F16', [127], bytes(254))
            self.rejected()
            self.items[name] = old
        self.items['x.mul1'] = ('I32', [1], struct.pack('<I', validator.MUL24))
        self.rejected()

    def test_path_escape(self):
        self.write()
        path = self.root / 'model.safetensors.index.json'
        path.write_text(json.dumps({'weight_map': {'x.trellis': '../outside.safetensors'}}))
        with self.assertRaises(ValueError):
            validator.validate(self.root)

    def test_int8_w32_dflash2_codebooks_valid_and_rejections(self):
        (self.root / 'config.json').write_text(json.dumps({
            'architectures': ['DFlash2DraftModel'],
            'vocab_size': 8,
            'dflash_config': {'selector_rank': 64, 'selector_top_k': 4},
            'quantization_config': {'quant_method': 'exl3'},
        }))
        pred_key = 'candidate_selector.predecessor_codebook'
        succ_key = 'candidate_selector.successor_codebook'
        self.items[f'{pred_key}.int8_w32'] = ('I8', [8, 64], bytes(8 * 64))
        self.items[f'{pred_key}.int8_w32_scales'] = ('F16', [8, 2], struct.pack('<16e', *([1.0] * 16)))
        self.items[f'{succ_key}.int8_w32'] = ('I8', [8, 64], bytes(8 * 64))
        self.items[f'{succ_key}.int8_w32_scales'] = ('F16', [8, 2], struct.pack('<16e', *([1.0] * 16)))
        qc_path = self.root / 'quantization_config.json'
        qc_path.write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                pred_key: {
                    'stored_tensors': {
                        f'{pred_key}.int8_w32': {'shape': [8, 64], 'n_bytes': 512, 'dtype': 'torch.int8'},
                        f'{pred_key}.int8_w32_scales': {'shape': [8, 2], 'n_bytes': 32, 'dtype': 'torch.float16'},
                    }
                },
                succ_key: {
                    'stored_tensors': {
                        f'{succ_key}.int8_w32': {'shape': [8, 64], 'n_bytes': 512, 'dtype': 'torch.int8'},
                        f'{succ_key}.int8_w32_scales': {'shape': [8, 2], 'n_bytes': 32, 'dtype': 'torch.float16'},
                    }
                },
            },
        }))
        self.write()
        self.assertEqual(validator.validate(self.root), 1)

        # Stale BF16 codebook entry in quantization_config.json must fail.
        qc_path.write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                pred_key: {
                    'stored_tensors': {
                        pred_key: {'shape': [8, 64], 'n_bytes': 1024, 'dtype': 'torch.bfloat16'},
                    }
                },
            },
        }))
        self.rejected()

        # Restore valid qc_path for remaining checks.
        qc_path.write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                pred_key: {
                    'stored_tensors': {
                        f'{pred_key}.int8_w32': {'shape': [8, 64], 'n_bytes': 512, 'dtype': 'torch.int8'},
                        f'{pred_key}.int8_w32_scales': {'shape': [8, 2], 'n_bytes': 32, 'dtype': 'torch.float16'},
                    }
                },
                succ_key: {
                    'stored_tensors': {
                        f'{succ_key}.int8_w32': {'shape': [8, 64], 'n_bytes': 512, 'dtype': 'torch.int8'},
                        f'{succ_key}.int8_w32_scales': {'shape': [8, 2], 'n_bytes': 32, 'dtype': 'torch.float16'},
                    }
                },
            },
        }))

        # Conflicting BF16 codebook + int8_w32 must fail.
        self.items[pred_key] = ('BF16', [8, 64], bytes(8 * 64 * 2))
        self.rejected()
        self.items.pop(pred_key)

        # Missing scales must fail.
        saved_scales = self.items.pop(f'{pred_key}.int8_w32_scales')
        self.rejected()
        self.items[f'{pred_key}.int8_w32_scales'] = saved_scales

        # cols % 32 != 0 must fail.
        self.items[f'{pred_key}.int8_w32'] = ('I8', [8, 48], bytes(8 * 48))
        self.items[f'{pred_key}.int8_w32_scales'] = ('F16', [8, 1], struct.pack('<8e', *([1.0] * 8)))
        self.rejected()

        # Vocab/rank mismatch relative to config.json must fail.
        self.items[f'{pred_key}.int8_w32'] = ('I8', [8, 32], bytes(8 * 32))
        self.items[f'{pred_key}.int8_w32_scales'] = ('F16', [8, 1], struct.pack('<8e', *([1.0] * 8)))
        self.rejected()

        # Negative FP16 scale must fail.
        self.items[f'{pred_key}.int8_w32'] = ('I8', [8, 64], bytes(8 * 64))
        self.items[f'{pred_key}.int8_w32_scales'] = ('F16', [8, 2], struct.pack('<15eH', *([1.0] * 15), 0xbc00))
        self.rejected()

        # Non-EXL3 DFlash2 with valid int8_w32 codebooks passes with require_exl3=False.
        self.items[f'{pred_key}.int8_w32_scales'] = ('F16', [8, 2], struct.pack('<16e', *([1.0] * 16)))
        for k in list(self.items):
            if k.startswith('x.'):
                self.items.pop(k)
        qc_path.unlink()
        (self.root / 'config.json').write_text(json.dumps({
            'architectures': ['DFlash2DraftModel'],
            'vocab_size': 8,
            'dflash_config': {'selector_rank': 64, 'selector_top_k': 4},
        }))
        self.write()
        self.assertEqual(validator.validate(self.root, require_exl3=False), 2)

    def test_int8_w32_inkling2_valid_and_rejections(self):
        (self.root / 'config.json').write_text(json.dumps({
            'model_type': 'inkling2_loop',
            'text_config': {
                'hidden_size': 64,
                'num_hidden_layers': 24,
                'num_attention_heads': 4,
                'head_dim': 8,
                'swa_num_attention_heads': 2,
                'swa_num_key_value_heads': 1,
                'swa_head_dim': 4,
                'local_layer_ids': [i for i in range(24) if i % 6 != 5],
                'loop_config': {'core_start': 6, 'core_end': 18, 'gate_rank': 64},
            },
            'quantization_config': {'quant_method': 'exl3'},
        }))
        g_prefix = 'model.llm.layers.0.attn.gate_attn'
        c_prefix = 'model.llm.layers.6.controllers.attn.down_weight'
        self.items[f'{g_prefix}.int8_w32'] = ('I8', [8, 64], bytes(8 * 64))
        self.items[f'{g_prefix}.int8_w32_scales'] = ('F16', [8, 2], struct.pack('<16e', *([1.0] * 16)))
        self.items[f'{c_prefix}.int8_w32'] = ('I8', [64, 128], bytes(64 * 128))
        self.items[f'{c_prefix}.int8_w32_scales'] = ('F16', [64, 4], struct.pack('<256e', *([1.0] * 256)))
        qc_path = self.root / 'quantization_config.json'
        qc_path.write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                g_prefix: {
                    'stored_tensors': {
                        f'{g_prefix}.int8_w32': {'shape': [8, 64], 'n_bytes': 512, 'dtype': 'torch.int8'},
                        f'{g_prefix}.int8_w32_scales': {'shape': [8, 2], 'n_bytes': 32, 'dtype': 'torch.float16'},
                    }
                },
                c_prefix: {
                    'stored_tensors': {
                        f'{c_prefix}.int8_w32': {'shape': [64, 128], 'n_bytes': 8192, 'dtype': 'torch.int8'},
                        f'{c_prefix}.int8_w32_scales': {'shape': [64, 4], 'n_bytes': 512, 'dtype': 'torch.float16'},
                    }
                },
            },
        }))
        self.write()
        self.assertEqual(validator.validate(self.root), 1)

        # Unapproved Inkling-2 tensor (wr_du) must be rejected.
        bad_prefix = 'model.llm.layers.0.attn.wr_du'
        self.items[f'{bad_prefix}.int8_w32'] = ('I8', [6, 64], bytes(6 * 64))
        self.items[f'{bad_prefix}.int8_w32_scales'] = ('F16', [6, 2], struct.pack('<12e', *([1.0] * 12)))
        self.rejected()
        self.items.pop(f'{bad_prefix}.int8_w32')
        self.items.pop(f'{bad_prefix}.int8_w32_scales')

        # Controller outside core_start..core_end must be rejected.
        bad_ctrl = 'model.llm.layers.0.controllers.attn.down_weight'
        self.items[f'{bad_ctrl}.int8_w32'] = ('I8', [64, 128], bytes(64 * 128))
        self.items[f'{bad_ctrl}.int8_w32_scales'] = ('F16', [64, 4], struct.pack('<256e', *([1.0] * 256)))
        self.rejected()
        self.items.pop(f'{bad_ctrl}.int8_w32')
        self.items.pop(f'{bad_ctrl}.int8_w32_scales')

        # Mismatched gate_attn shape must be rejected.
        self.items[f'{g_prefix}.int8_w32'] = ('I8', [32, 64], bytes(32 * 64))
        self.items[f'{g_prefix}.int8_w32_scales'] = ('F16', [32, 2], struct.pack('<64e', *([1.0] * 64)))
        self.rejected()

    def test_qwen4_hc_int8_w32_hybrid(self):
        (self.root / 'config.json').write_text(json.dumps({
            'model_type': 'qwen4_moe',
            'text_config': {
                'model_type': 'qwen4_moe_text',
                'hidden_size': 64,
                'hc_count': 4,
                'hc_lowrank': 32,
                'num_hidden_layers': 4,
            },
            'quantization_config': {'quant_method': 'exl3'},
        }))
        width = 4 * 64
        bf_dn = 'model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down'
        bf_up = 'model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up'
        i8_dn = 'model.language_model.layers.2.attn_hyper_connection.input_mix_weight_down'
        i8_up = 'model.language_model.layers.2.attn_hyper_connection.input_mix_weight_up'
        mix_dn = 'model.language_model.hyper_connection_mixer.input_mix_weight_down'
        self.items[f'{bf_dn}.weight'] = ('BF16', [32, width], bytes(32 * width * 2))
        self.items[f'{bf_up}.weight'] = ('BF16', [width, 32], bytes(width * 32 * 2))
        self.items[f'{i8_dn}.int8_w32'] = ('I8', [32, width], bytes(32 * width))
        self.items[f'{i8_dn}.int8_w32_scales'] = ('F16', [32, width // 32], struct.pack(f'<{32 * (width // 32)}e', *([1.0] * (32 * (width // 32)))))
        self.items[f'{i8_up}.int8_w32'] = ('I8', [width, 32], bytes(width * 32))
        self.items[f'{i8_up}.int8_w32_scales'] = ('F16', [width, 1], struct.pack(f'<{width}e', *([1.0] * width)))
        self.items[f'{mix_dn}.int8_w32'] = ('I8', [32, width], bytes(32 * width))
        self.items[f'{mix_dn}.int8_w32_scales'] = ('F16', [32, width // 32], struct.pack(f'<{32 * (width // 32)}e', *([1.0] * (32 * (width // 32)))))
        (self.root / 'quantization_config.json').write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                i8_dn: {
                    'stored_tensors': {
                        f'{i8_dn}.int8_w32': {'shape': [32, width], 'n_bytes': 32 * width, 'dtype': 'torch.int8'},
                        f'{i8_dn}.int8_w32_scales': {'shape': [32, width // 32], 'n_bytes': 32 * (width // 32) * 2, 'dtype': 'torch.float16'},
                    }
                },
                i8_up: {
                    'stored_tensors': {
                        f'{i8_up}.int8_w32': {'shape': [width, 32], 'n_bytes': width * 32, 'dtype': 'torch.int8'},
                        f'{i8_up}.int8_w32_scales': {'shape': [width, 1], 'n_bytes': width * 2, 'dtype': 'torch.float16'},
                    }
                },
                mix_dn: {
                    'stored_tensors': {
                        f'{mix_dn}.int8_w32': {'shape': [32, width], 'n_bytes': 32 * width, 'dtype': 'torch.int8'},
                        f'{mix_dn}.int8_w32_scales': {'shape': [32, width // 32], 'n_bytes': 32 * (width // 32) * 2, 'dtype': 'torch.float16'},
                    }
                },
            },
        }))
        self.write()
        self.assertEqual(validator.validate(self.root), 1)

        bad_layer = 'model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down'
        self.items[f'{bad_layer}.int8_w32'] = ('I8', [32, width], bytes(32 * width))
        self.items[f'{bad_layer}.int8_w32_scales'] = ('F16', [32, width // 32], struct.pack(f'<{32 * (width // 32)}e', *([1.0] * (32 * (width // 32)))))
        self.rejected()
        self.items.pop(f'{bad_layer}.int8_w32')
        self.items.pop(f'{bad_layer}.int8_w32_scales')

        self.items[f'{i8_dn}.int8_w32'] = ('I8', [64, width], bytes(64 * width))
        self.items[f'{i8_dn}.int8_w32_scales'] = ('F16', [64, width // 32], struct.pack(f'<{64 * (width // 32)}e', *([1.0] * (64 * (width // 32)))))
        self.rejected()

    def test_qwen4_hc_rejects_unknown_int8_w32_prefix(self):
        (self.root / 'config.json').write_text(json.dumps({
            'model_type': 'qwen4_moe',
            'text_config': {
                'model_type': 'qwen4_moe_text',
                'hidden_size': 64,
                'hc_count': 4,
                'hc_lowrank': 32,
                'num_hidden_layers': 4,
            },
            'quantization_config': {'quant_method': 'exl3'},
        }))
        bad = 'model.language_model.layers.0.attn_hyper_connection.block_inject'
        self.items[f'{bad}.int8_w32'] = ('I8', [4, 256], bytes(4 * 256))
        self.items[f'{bad}.int8_w32_scales'] = ('F16', [4, 8], struct.pack('<32e', *([1.0] * 32)))
        (self.root / 'quantization_config.json').write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                bad: {
                    'stored_tensors': {
                        f'{bad}.int8_w32': {'shape': [4, 256], 'n_bytes': 1024, 'dtype': 'torch.int8'},
                        f'{bad}.int8_w32_scales': {'shape': [4, 8], 'n_bytes': 64, 'dtype': 'torch.float16'},
                    }
                },
            },
        }))
        self.write()
        with self.assertRaisesRegex(ValueError, r'非対応の int8_w32'):
            validator.validate(self.root)

    def test_qwen4_exp_text_hc_int8_w32(self):
        (self.root / 'config.json').write_text(json.dumps({
            'model_type': 'qwen4_exp',
            'text_config': {
                'model_type': 'qwen4_exp_text',
                'hidden_size': 64,
                'hc_count': 4,
                'hc_lowrank': 32,
                'num_hidden_layers': 48,
            },
            'quantization_config': {'quant_method': 'exl3'},
        }))
        width = 4 * 64
        dn = 'model.language_model.layers.47.attn_hyper_connection.input_mix_weight_down'
        self.items[f'{dn}.int8_w32'] = ('I8', [32, width], bytes(32 * width))
        self.items[f'{dn}.int8_w32_scales'] = ('F16', [32, width // 32], struct.pack(f'<{32 * (width // 32)}e', *([1.0] * (32 * (width // 32)))))
        (self.root / 'quantization_config.json').write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': {
                dn: {
                    'stored_tensors': {
                        f'{dn}.int8_w32': {'shape': [32, width], 'n_bytes': 32 * width, 'dtype': 'torch.int8'},
                        f'{dn}.int8_w32_scales': {'shape': [32, width // 32], 'n_bytes': 32 * (width // 32) * 2, 'dtype': 'torch.float16'},
                    }
                },
            },
        }))
        self.write()
        self.assertEqual(validator.validate(self.root), 1)

        bad_shape = 'model.language_model.layers.46.mlp_hyper_connection.input_mix_weight_down'
        self.items[f'{bad_shape}.int8_w32'] = ('I8', [64, width], bytes(64 * width))
        self.items[f'{bad_shape}.int8_w32_scales'] = ('F16', [64, width // 32], struct.pack(f'<{64 * (width // 32)}e', *([1.0] * (64 * (width // 32)))))
        self.rejected()

    def _write_joint_head(self, jcfg, *, drop_key=None, bad_value_key=None):
        import math
        (self.root / 'joint_head_config.json').write_text(json.dumps(jcfg))
        _, expected = validator._expected_joint_head_specs(jcfg)
        header, data = {}, bytearray()
        for name, shape in sorted(expected.items()):
            if name == drop_key:
                continue
            count = math.prod(shape) if shape else 1
            if name == bad_value_key:
                raw_bytes = struct.pack('<H', 0x7fc1) + bytes((count - 1) * 2)
            else:
                raw_bytes = bytes(count * 2)
            header[name] = {
                'dtype': 'BF16',
                'shape': shape,
                'data_offsets': [len(data), len(data) + len(raw_bytes)],
            }
            data.extend(raw_bytes)
        raw = json.dumps(header).encode()
        (self.root / 'joint_head.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + data)

    def test_joint_head_validation_and_rejections(self):
        (self.root / 'config.json').write_text(json.dumps({
            'model_type': 'qwen4_moe',
            'text_config': {'hidden_size': 32, 'vocab_size': 16},
            'quantization_config': {'quant_method': 'exl3'},
        }))
        self.items['model.language_model.lm_head.weight'] = ('BF16', [16, 32], bytes(16 * 32 * 2))
        jcfg = {
            'dropout': 0.1,
            'feedforward': 64,
            'heads': 2,
            'hidden_size': 32,
            'layers': 4,
            'routing_layers': 2,
            'width': 16,
        }
        self._write_joint_head(jcfg)
        self.write()
        self.assertEqual(validator.validate(self.root), 1)

        (self.root / 'joint_head_config.json').unlink()
        with self.assertRaisesRegex(ValueError, '両方必要'):
            validator.validate(self.root)

        self._write_joint_head({**jcfg, 'hidden_size': 64})
        with self.assertRaisesRegex(ValueError, 'hidden_size'):
            validator.validate(self.root)

        self._write_joint_head(jcfg, drop_key='residual_gate')
        with self.assertRaisesRegex(ValueError, 'テンソル集合'):
            validator.validate(self.root)

        self._write_joint_head(jcfg, bad_value_key='prior_logit_scale')
        with self.assertRaisesRegex(ValueError, '非有限値'):
            validator.validate(self.root)

        self._write_joint_head(jcfg)
        self.items.pop('model.language_model.lm_head.weight')
        self.write()
        with self.assertRaisesRegex(ValueError, 'lm_head.weight'):
            validator.validate(self.root)
        self.items['lm_head.weight'] = ('BF16', [15, 32], bytes(15 * 32 * 2))
        self.write()
        with self.assertRaisesRegex(ValueError, '語彙行列'):
            validator.validate(self.root)
        self.items.pop('lm_head.weight')
        with self.assertRaisesRegex(ValueError, '次元'):
            validator._expected_joint_head_specs({**jcfg, 'layers': 2 ** 32})
        self.items['model.language_model.lm_head.trellis'] = ('I16', [8, 8, 16], bytes(2048))
        self.items['model.language_model.lm_head.suh'] = ('F16', [128], bytes(256))
        self.items['model.language_model.lm_head.svh'] = ('F16', [128], bytes(256))
        self.items['model.language_model.lm_head.mul1'] = ('I32', [], struct.pack('<I', validator.MUL24))
        self.write()
        with self.assertRaisesRegex(ValueError, 'BF16 保持'):
            validator.validate(self.root)


if __name__ == '__main__':
    unittest.main()
