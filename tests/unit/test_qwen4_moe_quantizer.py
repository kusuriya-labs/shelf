import ast
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from safetensors.torch import save_file
import torch
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split


ROOT = Path(__file__).resolve().parents[2]
QUANT_ROOT = ROOT / 'tools/quantize'
PKG_ROOT = QUANT_ROOT / 'exl3_int8'


def _install_optional_stubs():
    restores = []
    old_path = list(sys.path)
    if str(PKG_ROOT) not in sys.path:
        sys.path.insert(0, str(PKG_ROOT))
    if not hasattr(sys.modules.get('exllamav3_ext'), 'silu_mul'):
        old_ext = sys.modules.get('exllamav3_ext')

        class _ExtStub(types.ModuleType):
            def __getattr__(self, name):
                if name.startswith('__') and name.endswith('__'):
                    raise AttributeError(name)
                return lambda *a, **k: None

        ext = _ExtStub('exllamav3_ext')
        ext.__file__ = __file__
        ext.exl3_mul1_multiplier = lambda: 0x00DCD12D
        sys.modules['exllamav3_ext'] = ext
        restores.append(('exllamav3_ext', old_ext))
    try:
        import pydantic
        _ = pydantic.PydanticUserError
    except Exception:
        old_pyd = sys.modules.get('pydantic')
        pyd = types.ModuleType('pydantic')
        pyd.BaseModel = type('BaseModel', (), {})
        pyd.ConfigDict = lambda **k: k
        pyd.Field = lambda *a, **k: None
        pyd.PydanticUserError = type('PydanticUserError', (Exception,), {})
        pyd.field_validator = lambda *a, **k: (lambda f: f)
        sys.modules['pydantic'] = pyd
        restores.append(('pydantic', old_pyd))
    try:
        import rich.progress
        _ = rich.progress.Progress
    except Exception:
        old_rich = sys.modules.get('rich')
        old_rp = sys.modules.get('rich.progress')
        rich_mod = types.ModuleType('rich')
        rp_mod = types.ModuleType('rich.progress')
        for name in ('Progress', 'BarColumn', 'TextColumn', 'TimeElapsedColumn', 'TimeRemainingColumn'):
            setattr(rp_mod, name, type(name, (), {}))
        rich_mod.progress = rp_mod
        sys.modules['rich'] = rich_mod
        sys.modules['rich.progress'] = rp_mod
        restores.append(('rich', old_rich))
        restores.append(('rich.progress', old_rp))
    for name in ('marisa_trie', 'llguidance', 'PIL', 'PIL.Image', 'triton', 'triton.language'):
        try:
            importlib.import_module(name)
        except Exception:
            old_m = sys.modules.get(name)

            class _ModStub(types.ModuleType):
                def __getattr__(self, attr):
                    if attr.startswith('__') and attr.endswith('__'):
                        raise AttributeError(attr)
                    return lambda *a, **k: (lambda fn: fn) if attr in ('jit', 'autotune') else None

            m = _ModStub(name)
            m.__file__ = __file__
            if name == 'marisa_trie':
                class _Trie:
                    def __init__(self, keys=()):
                        self._keys = list(keys)

                    def keys(self, prefix=''):
                        return [k for k in self._keys if k.startswith(prefix)]

                m.Trie = _Trie
            sys.modules[name] = m
            restores.append((name, old_m))
            if '.' in name:
                parent, child = name.split('.', 1)
                if parent in sys.modules:
                    setattr(sys.modules[parent], child, m)
    return restores, old_path


def _restore_modules(restores, old_path):
    sys.path[:] = old_path
    for name, old in reversed(restores):
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old


def _minimal_qwen4_moe_config():
    return {
        'architectures': ['Qwen4MoeForConditionalGeneration'],
        'model_type': 'qwen4_moe',
        'num_nextn_predict_layers': 1,
        'tie_word_embeddings': False,
        'text_config': {
            'model_type': 'qwen4_moe_text',
            'vocab_size': 248320,
            'hidden_size': 2048,
            'num_hidden_layers': 4,
            'layer_types': [
                'linear_attention',
                'linear_attention',
                'linear_attention',
                'full_attention',
            ],
            'num_attention_heads': 16,
            'num_key_value_heads': 2,
            'head_dim': 256,
            'linear_num_key_heads': 16,
            'linear_num_value_heads': 32,
            'linear_key_head_dim': 128,
            'linear_value_head_dim': 128,
            'linear_conv_kernel_dim': 4,
            'num_experts': 256,
            'num_experts_per_tok': 8,
            'moe_intermediate_size': 512,
            'shared_expert_intermediate_size': 512,
            'output_gate_type': 'sigmoid',
            'attn_output_gate': True,
            'rms_norm_eps': 1e-6,
            'rope_parameters': {
                'rope_theta': 10000000,
                'partial_rotary_factor': 0.25,
                'rope_type': 'default',
                'mrope_interleaved': True,
                'mrope_section': [11, 11, 10],
            },
            'hc_count': 4,
            'hc_lowrank': 256,
            'ple_layer_ids': [2],
            'ple_embed_dim': 2048,
            'ngram_size': 3,
            'heads_per_ngram': 8,
            'ngram_vocab_size_base': 7,
            'make_ngram_vocab_size_divisible_by': 128,
            'split_ngram_parts': 128,
            'ple_conv_kernel_size': 4,
            'ple_eos_token_id': 248044,
            'bos_token_id': 248044,
            'eos_token_id': 248044,
            'full_attention_interval': 4,
            'indexer_budget': 2048,
            'indexer_compress_ratio': 4,
            'indexer_head_dim': 128,
            'indexer_kv_heads': 1,
            'indexer_n_heads': 4,
            'mtp': {
                'hybrid': True,
                'layer_types': ['full_attention'],
                'mtp_use_hidden_state_from_layer': None,
                'num_hidden_layers': 1,
                'rope_theta': 10000000,
            },
            'mtp_num_hidden_layers': 1,
            'mtp_use_dedicated_embeddings': False,
            'tie_word_embeddings': False,
        },
        'vision_config': {
            'model_type': 'qwen4_moe_vision',
            'depth': 2,
            'hidden_act': 'gelu_pytorch_tanh',
            'hidden_size': 1152,
            'in_channels': 3,
            'intermediate_size': 4304,
            'num_heads': 16,
            'num_position_embeddings': 2304,
            'out_hidden_size': 2048,
            'patch_size': 16,
            'spatial_merge_size': 2,
            'temporal_patch_size': 2,
            'deepstack_visual_indexes': [],
        },
        'image_token_id': 248056,
        'video_token_id': 248057,
        'vision_start_token_id': 248053,
        'vision_end_token_id': 248054,
        'eos_token_id': 248044,
    }


def _write_compat_tokenizer(root: Path):
    compat = root / 'tokenizer-compat'
    compat.mkdir(parents=True, exist_ok=True)
    vocab = {'<unk>': 0, '<|im_start|>': 1, '<|im_end|>': 2}
    next_id = 3
    for code in range(32, 127):
        ch = chr(code)
        if ch not in vocab:
            vocab[ch] = next_id
            next_id += 1
    tok = HFTokenizer(WordLevel(vocab=vocab, unk_token='<unk>'))
    tok.pre_tokenizer = Split('', behavior='isolated')
    tok.save(str(compat / 'tokenizer.json'))
    (compat / 'tokenizer_config.json').write_text(json.dumps({
        'eos_token': '<|im_end|>',
        'bos_token': None,
    }))


def _write_preprocessor_config(root: Path):
    (root / 'preprocessor_config.json').write_text(json.dumps({
        'size': {'shortest_edge': 56 * 56, 'longest_edge': 14 * 14 * 56 * 56},
        'patch_size': 16,
        'temporal_patch_size': 2,
        'merge_size': 2,
        'image_mean': [0.5, 0.5, 0.5],
        'image_std': [0.5, 0.5, 0.5],
        'image_processor_type': 'Qwen2VLImageProcessorFast',
    }))


class Qwen4MoeQuantizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._restores, cls._old_path = _install_optional_stubs()
        cls._old_backend = os.environ.get('EXL3_BACKEND')
        os.environ['EXL3_BACKEND'] = 'auto'
        from exllamav3 import Config, Model, Tokenizer
        from exllamav3.modules.quant.exl3_lib.ngram_codec import (
            SUPPORTED_ROW_DIMS,
            pack_rows,
            unpack_rows,
            words_per_row,
        )
        cls.Config = Config
        cls.Model = Model
        cls.Tokenizer = Tokenizer
        cls.SUPPORTED_ROW_DIMS = SUPPORTED_ROW_DIMS
        cls.pack_rows = staticmethod(pack_rows)
        cls.unpack_rows = staticmethod(unpack_rows)
        cls.words_per_row = staticmethod(words_per_row)

    @classmethod
    def tearDownClass(cls):
        if cls._old_backend is None:
            os.environ.pop('EXL3_BACKEND', None)
        else:
            os.environ['EXL3_BACKEND'] = cls._old_backend
        _restore_modules(cls._restores, cls._old_path)

    def test_config_model_and_tokenizer_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _minimal_qwen4_moe_config()
            (root / 'config.json').write_text(json.dumps(cfg))
            _write_preprocessor_config(root)
            _write_compat_tokenizer(root)
            weight_map = {
                'model.language_model.embed_tokens.weight': 'm.safetensors',
                'model.language_model.hyper_connection_mixer.norm.weight': 'm.safetensors',
                'model.language_model.hyper_connection_mixer.pre_res_mix.weight': 'm.safetensors',
                'lm_head.weight': 'm.safetensors',
                'mtp.hyper_connection_mixer.norm.weight': 'm.safetensors',
                'mtp.hyper_connection_mixer.pre_res_mix.weight': 'm.safetensors',
            }
            tensors = {
                'model.language_model.embed_tokens.weight': torch.zeros((4, 2048), dtype=torch.bfloat16),
                'model.language_model.hyper_connection_mixer.norm.weight': torch.zeros((2048,), dtype=torch.float32),
                'model.language_model.hyper_connection_mixer.pre_res_mix.weight': torch.zeros((2048, 256), dtype=torch.bfloat16),
                'lm_head.weight': torch.zeros((4, 2048), dtype=torch.bfloat16),
                'mtp.hyper_connection_mixer.norm.weight': torch.zeros((2048,), dtype=torch.float32),
                'mtp.hyper_connection_mixer.pre_res_mix.weight': torch.zeros((2048, 256), dtype=torch.bfloat16),
            }
            for i in range(128):
                k_name = f'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight'
                weight_map[k_name] = 'm.safetensors'
                tensors[k_name] = torch.zeros((1, 128), dtype=torch.bfloat16)
            (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))
            save_file(tensors, str(root / 'm.safetensors'))
            config = self.Config.from_directory(str(root))
            self.assertEqual(config.architecture, 'Qwen4MoeForConditionalGeneration')
            self.assertEqual(config.ple_embed_dim, 2048)
            self.assertEqual(config.indexer_compress_ratio, 4)
            model = self.Model.from_config(config, component='text')
            ple_modules = [m for m in model.modules if m.__class__.__name__ == 'PLELayer']
            self.assertEqual(len(ple_modules), 1)
            self.assertEqual(ple_modules[0].ple_embedding.head_dim, 128)
            self.assertEqual(ple_modules[0].ple_embedding.num_heads, 16)
            mtp_model = self.Model.from_config(config, component='mtp')
            self.assertGreater(len(mtp_model.modules), 0)
            vis_model = self.Model.from_config(config, component='vision')
            self.assertGreater(len(vis_model.modules), 0)
            tok = self.Tokenizer.from_config(config)
            self.assertEqual(tok.eos_token_id, 248044)

    def test_single_calibration_row_visits_every_expert(self):
        from exllamav3.modules.block_sparse_mlp_routing import routing_std, routing_dots

        cfg = types.SimpleNamespace(
            gate_tensor=torch.eye(3), num_experts=3, expert_map=None,
            per_expert_scale=None, e_score_correction_bias=None, routed_scaling_factor=1.0,
        )
        row = torch.tensor([[1., 2., 3.]])
        params = {"activate_all_experts": True}
        for route in (routing_std, routing_dots):
            with self.subTest(route=route.__name__):
                experts, weights = route(1, cfg, row, params)
                batch_experts, batch_weights = route(2, cfg, row.repeat(2, 1), params)
                torch.testing.assert_close(experts, torch.tensor([[0, 1, 2]]))
                torch.testing.assert_close(experts, batch_experts[:1])
                torch.testing.assert_close(weights, batch_weights[:1])

    def test_ngram_codec_row_dim_128_and_160(self):
        from exllamav3.modules.quant.exl3_lib.ngram_codec import MUL1
        self.assertEqual(MUL1, 0x00DCD12D)
        self.assertEqual(self.SUPPORTED_ROW_DIMS, (128, 160))
        for row_dim in (128, 160):
            for k in (1, 4, 8):
                expected_words = 1 + row_dim * k // 16
                self.assertEqual(self.words_per_row(k, row_dim), expected_words)
                scales = torch.linspace(0.5, 1.5, 5, dtype=torch.float16)
                states = torch.randint(-32768, 32767, (5, row_dim), dtype=torch.int16)
                packed = self.pack_rows(states, scales, k)
                self.assertEqual(tuple(packed.shape), (5, expected_words))
                unpacked_states, unpacked_scales = self.unpack_rows(packed, k)
                self.assertTrue(torch.equal(unpacked_scales, scales))
                mask = (1 << k) - 1
                self.assertTrue(torch.equal(unpacked_states & mask, states.to(torch.int64) & mask))

    def test_compile_copies_tokenizer_compat(self):
        from exllamav3.conversion.compile import compile_model
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'in'
            out_dir = Path(tmp) / 'out'
            root.mkdir()
            cfg = _minimal_qwen4_moe_config()
            (root / 'config.json').write_text(json.dumps(cfg))
            _write_compat_tokenizer(root)
            save_file({'model.language_model.embed_tokens.weight': torch.zeros((4, 2048), dtype=torch.bfloat16)}, str(root / 'model.safetensors'))
            config = self.Config.from_directory(str(root))
            tok = self.Tokenizer.from_config(config)
            dummy_model = types.SimpleNamespace(modules=[])
            config.model_classes = {}
            compile_model(
                {
                    'in_dir': str(root),
                    'out_dir': str(out_dir),
                    'shard_size': 1024,
                    'final_bits': 4.0,
                    'head_bits': 6,
                    'cal_rows': 16,
                    'cal_cols': 16,
                    'apply_out_scales': True,
                    'codebook': 'mul1',
                    'model_stc': True,
                },
                dummy_model,
                config,
                tok,
            )
            self.assertTrue((out_dir / 'tokenizer-compat' / 'tokenizer.json').is_file())
            self.assertTrue((out_dir / 'tokenizer.json').is_file())
            self.assertEqual(
                (out_dir / 'tokenizer.json').read_bytes(),
                (root / 'tokenizer-compat' / 'tokenizer.json').read_bytes(),
            )

    def test_convert_model_disables_legacy_exl3_ngram_by_default(self):
        from exllamav3.conversion import convert_model, ngram as ngram_mod
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parsed = convert_model.parser.parse_args([
                '-i', str(root / 'in'), '-o', str(root / 'out'), '-w', str(root / 'work'), '-b', '4.0'
            ])
            in_args, _, ok, err = convert_model.prepare(parsed)
            self.assertTrue(ok, err)
            self.assertFalse(in_args['legacy_exl3_ngram'])

            bad_parsed = convert_model.parser.parse_args([
                '-i', str(root / 'in'), '-o', str(root / 'out'), '-w', str(root / 'work2'),
                '-b', '4.0', '--ngram_bits', '4'
            ])
            _, _, bad_ok, bad_err = convert_model.prepare(bad_parsed)
            self.assertFalse(bad_ok)
            self.assertIn('exl3_ngram_trellis', bad_err)

        source = (PKG_ROOT / 'exllamav3/conversion/convert_model.py').read_text()
        tree = ast.parse(source)
        main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        prep_calls = [
            node for node in ast.walk(main_fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == 'prepare_ngram_table_for_conversion'
        ]
        self.assertEqual(len(prep_calls), 1)
        self.assertTrue(hasattr(ngram_mod, 'prepare_ngram_table_for_conversion'))

        cpu_dev = torch.device('cpu')
        dummy_base = (types.SimpleNamespace(), types.SimpleNamespace(caps={}), None, None, None, False)
        with mock.patch.object(convert_model.torch, 'device', return_value=cpu_dev), \
             mock.patch.object(ngram_mod, 'prepare_ngram_table_for_conversion') as prep_mock, \
             mock.patch.object(convert_model, 'get_base_model', return_value=dummy_base), \
             mock.patch.object(convert_model, 'create_q_strategy', side_effect=RuntimeError('stop_after_setup')):
            job_state = {'next_module_idx': 0, 'q_strategy': None}
            in_args['devices'] = '0'
            in_args['device_ratios'] = ''
            with self.assertRaisesRegex(RuntimeError, 'stop_after_setup'):
                convert_model.main(in_args, job_state)
            prep_mock.assert_not_called()

            in_args['legacy_exl3_ngram'] = True
            with self.assertRaisesRegex(RuntimeError, 'stop_after_setup'):
                convert_model.main(in_args, job_state)
            prep_mock.assert_called_once()

    def test_ngram_quantize_supports_qwen4_moe_dim128(self):
        with mock.patch.object(sys, 'path', [str(QUANT_ROOT)] + list(sys.path)):
            import ngram_quantize as nq
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _minimal_qwen4_moe_config()
            cfg['text_config']['ngram_vocab_size_base'] = 2
            (root / 'config.json').write_text(json.dumps(cfg))
            src = {}
            for i in range(128):
                name = f'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight'
                src[name] = (root / 'source', 0, {'dtype': 'BF16', 'shape': [3, 128]})
            specs = nq.automatic_specs(root, src, 'qwen4exp')
            self.assertEqual(len(specs), 16)
            self.assertEqual(nq.automatic_specs(root, src, 'auto'), specs)

            src_mismatch = dict(src)
            src_mismatch['model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight'] = (
                root / 'source', 0, {'dtype': 'BF16', 'shape': [3, 160]}
            )
            with self.assertRaises(ValueError):
                nq.automatic_specs(root, src_mismatch, 'qwen4exp')


if __name__ == '__main__':
    unittest.main()
