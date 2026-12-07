import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import importlib
import json
import os
import sys
import tempfile
import threading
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
            from exllamav3.conversion.allocation import create_q_strategy
            self.assertFalse(model.calibration_all_experts)
            base, _ = create_q_strategy(model, mtp_model, config, 4, 6, 4, False, vis_model, 6)
            mixed, _ = create_q_strategy(model, mtp_model, config, 4, 6, 4, False, vis_model, 6,
                                         projection_bpw={"attn_kvo": 6})
            changed = {key for key in base if mixed[key] != base[key]}
            self.assertEqual(changed, {f"model.language_model.layers.3.self_attn.{p}_proj" for p in "kvo"})
            self.assertTrue(all(mixed[key] == 6 for key in changed))
            tok = self.Tokenizer.from_config(config)
            self.assertEqual(tok.eos_token_id, 248044)

    @torch.inference_mode()
    def test_routed_capture_and_sparse_down_pool(self):
        from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
        from exllamav3.modules.block_sparse_mlp_routing import pool_sparse_down_hessians
        from exllamav3.modules.linear import Linear

        class Projection:
            capture_H = Linear.capture_H
            init_H_data = Linear.init_H_data
            device = torch.device("cpu")
            in_features = 2

            def __init__(self, key):
                self.qmap = self.key = key

            def forward(self, x, params):
                if "capture" in params:
                    self.capture_H(x, params)
                return x.float().clone()

        selected = torch.tensor([[0], [1], [0], [0], [0]])
        downs = [Projection(f"down{i}") for i in range(3)]
        up = Projection("input")
        mlp = types.SimpleNamespace(
            alt_residual_channel=False, hidden_size=2, expert_size=2,
            router_pre_norm=None, routing_gate=True, routed_pre_norm=None, latent_in=None,
            routing_fn=lambda *args: (selected, torch.ones_like(selected, dtype=torch.float32)),
            routing_cfg=None, routing_device=None, intermediate_size=2, num_local_experts=3,
            num_experts=3, routed_down_calibration=True, ups=[up]*3, downs=downs,
            gated=False, gateless_act=lambda x: x, latent_out=None, tp_reduce=False,
            routed_post_norm=None, shared_experts=None,
        )
        x = torch.tensor([[1., 0.], [0., 3.], [2., 0.], [1., 1.], [1., 2.]])
        expected = x.T @ x
        hot = x[selected.flatten() == 0]
        cold = x[1:2]
        for _ in range(2):
            cap = {}
            with mock.patch("exllamav3.modules.linear.ext.count_inf_nan"):
                BlockSparseMLP.forward(mlp, x.half(), {"capture": cap})
            torch.testing.assert_close(cap["input"]["H"], expected)
            self.assertEqual((cap["down0"]["count"], cap["down1"]["count"]), (4, 1))
            self.assertNotIn("down2", cap)
            pool_sparse_down_hessians(downs, cap, min_rows=4)
            for d, gram in zip(downs, (hot.T @ hot, cold.T @ cold + 3 * expected / 5, 4 * expected / 5)):
                torch.testing.assert_close(cap[d.key]["H"], gram)
                self.assertEqual(cap[d.key]["count"], 4)
                self.assertTrue(torch.isfinite(cap[d.key]["H"]).all())

        from exllamav3.conversion.convert_model import capture_module_parallel

        def route(bsz, config, y, params):
            assigned = params["input_ids"]
            return assigned, torch.ones_like(assigned, dtype=torch.float32)

        mlp.routing_fn = route
        mlp.prepare_for_device = lambda x, params: x
        mlp.forward = lambda x, params: BlockSparseMLP.forward(mlp, x, params)
        with mock.patch("exllamav3.modules.linear.ext.count_inf_nan"), \
             mock.patch.object(torch.cuda, "device", return_value=nullcontext()), \
             mock.patch.object(torch.cuda, "synchronize"):
            merged, refs = capture_module_parallel(
                types.SimpleNamespace(calibration_all_experts=False), [mlp, mlp], ["cpu", "cpu"], None,
                [x[:2].half(), x[2:].half()], [selected[:2], selected[2:]],
                lambda *a: None, lambda *a: None, False, None, None, set())
        self.assertEqual(set(refs), {0, 1})
        self.assertEqual(merged["down0"]["count"], 4)
        self.assertEqual(merged["down1"]["count"], 1)
        pool_sparse_down_hessians(downs, merged, min_rows=4)
        for d, gram in zip(downs, (hot.T @ hot, cold.T @ cold + 3 * expected / 5, 4 * expected / 5)):
            torch.testing.assert_close(merged[d.key]["H"], gram)
            self.assertEqual(merged[d.key]["count"], 4)

    def test_device_selection(self):
        from quant_devices import resolve_devices

        from exllamav3.conversion.convert_model import calibration_row_shards

        self.assertEqual([len(r) for r in calibration_row_shards(2, range(4), None)], [1, 1, 0, 0])
        self.assertEqual(resolve_devices("auto", None, 1), ([0], None))
        self.assertEqual(resolve_devices("2,0", "0.5,2", 3), ([2, 0], [0.5, 2]))
        for selection, ratios, count in [
            ("auto", None, 0), ("1,1", None, 2), ("2", None, 2), ("-1", None, 2),
            ("", None, 2), ("0,", None, 2), ("auto", "1", 2), ("0", "", 1),
            ("0", "nan", 1), ("0", "inf", 1), ("0", "-1", 1), ("0", "0", 1),
        ]:
            with self.subTest(selection=selection, ratios=ratios, count=count), self.assertRaises(ValueError):
                resolve_devices(selection, ratios, count)

    def test_worker_steals_and_seeds_follow_names(self):
        from exllamav3.conversion import convert_model as convert
        from exllamav3.modules.quant.exl3_lib.quantize import rotation_signs

        linears = [types.SimpleNamespace(key=f"experts.{i}.gate", qmap="input", weights_numel=lambda: 64)
                   for i in range(12)]
        args = dict(work_dir=".", apply_out_scales=True, codebook="mul1")
        strategy = {linear.key: 4 for linear in linears}
        first = threading.Barrier(2, timeout=5)
        stolen = threading.Event()
        tls = threading.local()
        processed = {}

        def quantize(args, group, config, strategy, idx, devices, ratios, capture, state, progress):
            dev, = devices
            linear, = group
            if not getattr(tls, "started", False):
                tls.started = True
                first.wait()
            if dev == 0:
                self.assertTrue(stolen.wait(5))
            qa = convert.make_quant_args(args, idx, 4, devices, key=linear.key, qmap=linear.qmap)
            processed[linear.key] = (dev, rotation_signs(128, "cpu", qa["seed"]), qa["input_seed"])
            if len(processed) == len(linears) - 1:
                stolen.set()

        before = torch.get_rng_state()
        with mock.patch.object(torch.cuda, "device", return_value=nullcontext()), \
             mock.patch.object(torch.cuda, "synchronize"), mock.patch.object(convert, "quantize_group", quantize), \
             mock.patch.object(convert, "ProgressBar", return_value=nullcontext(mock.Mock())):
            convert.quantize_linears_parallel(args, linears, None, strategy, 7, [0, 1], [3, 1], None, None)
        self.assertEqual(len(processed), len(linears))
        self.assertEqual(sum(dev == 1 for dev, _, _ in processed.values()), len(linears) - 1)
        self.assertEqual(len({seed for _, _, seed in processed.values()}), 1)
        outputs = []
        for linear in reversed(linears):
            qa = convert.make_quant_args(args, 99, 4, [3], key=linear.key, qmap=linear.qmap)
            signs = rotation_signs(128, "cpu", qa["seed"])
            self.assertTrue(torch.equal(processed[linear.key][1], signs))
            outputs.append(signs)
        self.assertEqual(torch.unique(torch.stack(outputs), dim=0).shape[0], len(linears))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_shared_hessian_is_finalized_once(self):
        from exllamav3.conversion.convert_model import make_quant_args
        from exllamav3.modules.quant.exl3_lib import quantize

        args = dict(work_dir=".", apply_out_scales=True, codebook="mul1")
        keys = ["experts.0.gate", "experts.1.up"]
        qas = [make_quant_args(args, 0, 4, ["cpu"], key=key, qmap="input") for key in keys]
        barrier = threading.Barrier(2, timeout=5)
        data = dict(H=torch.eye(128), count=1, finalized=False)

        def finalize(qa):
            barrier.wait()
            return quantize.finalize_capture_H(data, qa, False)

        with mock.patch.object(quantize, "block_ldl", wraps=quantize.block_ldl) as factor, \
             ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(finalize, qas)
        self.assertEqual(factor.call_count, 1)
        self.assertFalse(first[0])
        for a, b in zip(first[1:], second[1:]):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        expected = quantize.rotation_signs(128, "cpu", qas[0]["input_seed"])
        self.assertTrue(torch.equal(data["su"].flatten(), expected))

    def test_worker_failure_cancels_and_joins(self):
        from exllamav3.conversion.convert_model import run_device_workers

        first = threading.Barrier(2, timeout=5)
        stopped = threading.Event()

        def work(i, cancelled):
            first.wait()
            if i == 0:
                raise ValueError("worker failure")
            self.assertTrue(cancelled.wait(5))
            stopped.set()

        with mock.patch.object(torch.cuda, "device", return_value=nullcontext()), \
             self.assertRaisesRegex(ValueError, "worker failure"):
            run_device_workers(None, 2, [0, 1], work, [0])
        self.assertTrue(stopped.is_set())

    def test_heterogeneous_stealing_targets_slowest_remaining_queue(self):
        from exllamav3.conversion import convert_model as convert

        linears = [types.SimpleNamespace(key=f"experts.{i}.gate", qmap="input", weights_numel=lambda: 100)
                   for i in range(18)]
        args = dict(work_dir=".", apply_out_scales=True, codebook="mul1")
        strategy = {linear.key: 4 for linear in linears}
        ready_to_steal = threading.Barrier(3, timeout=5)
        stole = threading.Event()
        dev_counts = {0: 0, 1: 0, 2: 0}
        stolen_from_dev1 = []

        def quantize(args, group, config, strategy, idx, devices, ratios, capture, state, progress):
            dev, = devices
            linear, = group
            dev_counts[dev] += 1
            if dev == 0 and dev_counts[0] == 7:
                ready_to_steal.wait()
                self.assertTrue(stole.wait(5))
            elif dev == 1 and dev_counts[1] == 1:
                ready_to_steal.wait()
                self.assertTrue(stole.wait(5))
            elif dev == 2 and dev_counts[2] == 3:
                ready_to_steal.wait()
            elif dev == 2 and dev_counts[2] == 4:
                stolen_from_dev1.append(linear.key)
                stole.set()

        with mock.patch.object(torch.cuda, "device", return_value=nullcontext()), \
             mock.patch.object(torch.cuda, "synchronize"), mock.patch.object(convert, "quantize_group", quantize), \
             mock.patch.object(convert, "ProgressBar", return_value=nullcontext(mock.Mock())):
            convert.quantize_linears_parallel(args, linears, None, strategy, 0, [0, 1, 2], [4, 1, 1], None, None)

        self.assertEqual(stolen_from_dev1, ["experts.10.gate"])

    def test_resume_with_changed_devices_clears_stale_ratios(self):
        from exllamav3.conversion import convert_model as convert

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, work_dir, out_dir = root / "m", root / "w", root / "o"
            for d in (model_dir, work_dir, out_dir):
                d.mkdir()
            (work_dir / "ckpt").mkdir()
            (work_dir / "ckpt" / "job.json").write_text(json.dumps({"next_module_idx": 1, "q_strategy": None}))
            saved = {
                "in_dir": str(model_dir), "out_dir": str(out_dir), "work_dir": str(work_dir),
                "bits": 4.0, "devices": "0,1", "device_ratios": "2,1",
                "checkpoint_interval": 120, "codebook": "mul1",
            }
            (work_dir / "args.json").write_text(json.dumps(saved))

            parsed = convert.parser.parse_args(["-w", str(work_dir), "--resume", "--devices", "0"])
            in_args, _, ok, err = convert.prepare(parsed)
            self.assertTrue(ok, err)
            self.assertEqual(in_args["devices"], "0")
            self.assertEqual(in_args["device_ratios"], "")

            parsed_same = convert.parser.parse_args(["-w", str(work_dir), "--resume", "--devices", "0,1"])
            in_args_same, _, ok_same, err_same = convert.prepare(parsed_same)
            self.assertTrue(ok_same, err_same)
            self.assertEqual(in_args_same["device_ratios"], "2,1")

    def test_cholesky_damping_retry(self):
        from exllamav3.modules.quant.exl3_lib.quantize import damped_cholesky

        original = torch.tensor([[1., 1.02], [1.02, 1.]])
        for sigma in (0.01, 0.025):
            gram = original + torch.eye(2) * sigma
            factor = damped_cholesky(gram, {"sigma_reg": sigma}, None)
            torch.testing.assert_close(factor @ factor.T, original + torch.eye(2) * 0.025)

        harder = torch.tensor([[1., 1.04], [1.04, 1.]])
        gram = harder + torch.eye(2) * 0.025
        factor = damped_cholesky(gram, {"sigma_reg": 0.025}, None)
        torch.testing.assert_close(factor @ factor.T, harder + torch.eye(2) * 0.05)

        unrecoverable = torch.tensor([[1., 100.], [100., 1.]])
        with self.assertRaises(torch.linalg.LinAlgError):
            damped_cholesky(unrecoverable + torch.eye(2) * 0.025, {"sigma_reg": 0.025}, None)

    def test_bundled_calibration_uses_only_text(self):
        from exllamav3.conversion.calibration_data import get_default_calibration, split_art

        def encode(text, **kwargs):
            return torch.tensor([[ord(c) for c in text[:1000]]], dtype=torch.long)

        tokenizer = types.SimpleNamespace(encode=encode)
        with self.assertRaises(ValueError):
            split_art([], 1, 4, tokenizer)
        with mock.patch.object(torch, "randint", side_effect=AssertionError("random token")):
            for rows in (1, 7, 135):
                args = {"cal_rows": rows, "cal_cols": 17}
                a = torch.cat(get_default_calibration(args, tokenizer))
                b = torch.cat(get_default_calibration(args, tokenizer))
                self.assertEqual(a.shape, (rows, 17))
                torch.testing.assert_close(a, b)

    def test_cli_forwards_attn_kvo_and_sigma_reg(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('shelf_quantize_kvo_cli', QUANT_ROOT / 'shelf_quantize.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, work_dir, out_dir = root / 'm', root / 'w', root / 'o'
            for d in (model_dir, work_dir, out_dir):
                d.mkdir()
            recorded = []
            with mock.patch('torch.cuda.device_count', return_value=2), \
                 mock.patch.object(cli, 'resolve_backend', return_value='rocm'), \
                 mock.patch.object(cli, 'verify_extension', return_value={'ok': True}), \
                 mock.patch.object(cli, 'normalize_gdn_weights'), \
                 mock.patch.object(cli, 'quantize_embed_dir'), \
                 mock.patch.object(cli, 'has_qwen4_hc_tensors', return_value=False), \
                 mock.patch.object(cli, 'run', side_effect=lambda *a, **kw: recorded.append([str(x) for x in a])), \
                 mock.patch.object(sys, 'argv', [
                     'shelf_quantize.py', 'convert',
                     '--model', str(model_dir), '--work', str(work_dir), '--output', str(out_dir),
                     '--bpw', '4', '--projection-bpw', 'attn_kvo=6',
                     '--devices', 'auto', '--device-ratios', '2,1.5',
                 ]):
                cli.main()
            cmd = recorded[0]
            self.assertIn('--projection-bpw', cmd)
            self.assertEqual(json.loads(cmd[cmd.index('--projection-bpw') + 1]), {'attn_kvo': 6.0})
            self.assertIn('--sigma-reg', cmd)
            self.assertEqual(cmd[cmd.index('--sigma-reg') + 1], '0.025')
            report = json.loads((out_dir / 'quantize_report.json').read_text())
            self.assertEqual(cmd[cmd.index('--devices') + 1], '0,1')
            self.assertEqual(cmd[cmd.index('--device-ratios') + 1], '2.0,1.5')
            self.assertEqual(report['devices'], [0, 1])
            self.assertEqual(report['device_ratios'], [2.0, 1.5])
            self.assertEqual(report['sigma_reg'], 0.025)
            self.assertEqual(report['projection_bpw'], {'attn_kvo': 6.0})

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
        with mock.patch.object(torch.cuda, 'device_count', return_value=1), \
             mock.patch.object(torch.cuda, 'set_device'), \
             mock.patch.object(convert_model.torch, 'device', return_value=cpu_dev), \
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
