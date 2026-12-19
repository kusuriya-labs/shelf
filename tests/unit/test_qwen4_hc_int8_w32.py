import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


embed_mod = _load('embed_int8_w32', 'tools/quantize/embed_int8_w32.py')
validate_mod = _load('validate_exl3', 'tools/quantize/validate_exl3.py')
cli_mod = _load('shelf_quantize', 'tools/quantize/shelf_quantize.py')


class Qwen4HcInt8W32Test(unittest.TestCase):
    def _build_fixture(self, root: Path, *, num_layers: int = 24) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        torch.manual_seed(42)
        hidden = 64
        width = 4 * hidden
        low = 32
        shard1: dict[str, torch.Tensor] = {}
        shard2: dict[str, torch.Tensor] = {}
        weight_map: dict[str, str] = {}
        tensor_storage: dict[str, dict] = {}

        ex_p = 'model.language_model.layers.0.self_attn.q_proj'
        shard1[f'{ex_p}.trellis'] = torch.zeros((8, 8, 16), dtype=torch.int16)
        shard1[f'{ex_p}.suh'] = torch.ones((128,), dtype=torch.float16)
        shard1[f'{ex_p}.svh'] = torch.ones((128,), dtype=torch.float16)
        shard1[f'{ex_p}.mul1'] = torch.tensor(validate_mod.MUL24, dtype=torch.int32)
        for s in ('.trellis', '.suh', '.svh', '.mul1'):
            weight_map[f'{ex_p}{s}'] = 'model-00001-of-00002.safetensors'

        for layer in (0, 19, 20, 21):
            for site in ('attn_hyper_connection', 'mlp_hyper_connection'):
                mod_key = f'model.language_model.layers.{layer}.{site}'
                dn_key = f'{mod_key}.input_mix_weight_down.weight'
                up_key = f'{mod_key}.input_mix_weight_up.weight'
                dn_t = (torch.randn((low, width), dtype=torch.float32) * 0.2).to(torch.bfloat16)
                up_t = (torch.randn((width, low), dtype=torch.float32) * 0.2).to(torch.bfloat16)
                target = shard1 if layer < 20 else shard2
                sname = 'model-00001-of-00002.safetensors' if layer < 20 else 'model-00002-of-00002.safetensors'
                target[dn_key] = dn_t
                target[up_key] = up_t
                weight_map[dn_key] = sname
                weight_map[up_key] = sname
                tensor_storage[mod_key] = {
                    'stored_tensors': {
                        dn_key: {
                            'shape': [low, width],
                            'n_bytes': low * width * 2,
                            'dtype': 'torch.bfloat16',
                        },
                        up_key: {
                            'shape': [width, low],
                            'n_bytes': width * low * 2,
                            'dtype': 'torch.bfloat16',
                        },
                    }
                }

        for p_prefix, target, sname in (
            ('model.language_model.hyper_connection_mixer', shard2, 'model-00002-of-00002.safetensors'),
            ('mtp.hyper_connection', shard2, 'model-00002-of-00002.safetensors'),
        ):
            dn_key = f'{p_prefix}.input_mix_weight_down.weight'
            up_key = f'{p_prefix}.input_mix_weight_up.weight'
            target[dn_key] = (torch.randn((low, width), dtype=torch.float32) * 0.25).to(torch.bfloat16)
            target[up_key] = (torch.randn((width, low), dtype=torch.float32) * 0.25).to(torch.bfloat16)
            weight_map[dn_key] = sname
            weight_map[up_key] = sname
            tensor_storage[p_prefix] = {
                'stored_tensors': {
                    dn_key: {'shape': [low, width], 'n_bytes': low * width * 2, 'dtype': 'torch.bfloat16'},
                    up_key: {'shape': [width, low], 'n_bytes': width * low * 2, 'dtype': 'torch.bfloat16'},
                }
            }

        save_file(shard1, str(root / 'model-00001-of-00002.safetensors'))
        save_file(shard2, str(root / 'model-00002-of-00002.safetensors'))
        (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}, indent=2))
        (root / 'config.json').write_text(json.dumps({
            'model_type': 'qwen4_moe',
            'text_config': {
                'model_type': 'qwen4_moe_text',
                'hidden_size': hidden,
                'hc_count': 4,
                'hc_lowrank': low,
                'num_hidden_layers': num_layers,
            },
            'quantization_config': {'quant_method': 'exl3'},
        }))
        (root / 'quantization_config.json').write_text(json.dumps({
            'quant_method': 'exl3',
            'tensor_storage': tensor_storage,
        }, indent=2))
        ref_tensors = {**shard1, **shard2}
        return ref_tensors, weight_map

    def test_find_qwen4_hc_keys(self):
        names = [
            'model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight',
            'model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_up.weight',
            'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.weight',
            'model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_up.weight',
            'model.language_model.hyper_connection_mixer.input_mix_weight_down.weight',
            'model.language_model.hyper_connection_mixer.input_mix_weight_up.weight',
            'mtp.hyper_connection.input_mix_weight_down.weight',
        ]
        got = embed_mod.find_qwen4_hc_keys_in_names(names, hc_quant_min_layer=20, include_mixer=True)
        self.assertEqual(got, [
            'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.weight',
            'model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_up.weight',
            'model.language_model.hyper_connection_mixer.input_mix_weight_down.weight',
            'model.language_model.hyper_connection_mixer.input_mix_weight_up.weight',
        ])
        got_nomix = embed_mod.find_qwen4_hc_keys_in_names(names, hc_quant_min_layer=20, include_mixer=False)
        self.assertEqual(got_nomix, [
            'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.weight',
            'model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_up.weight',
        ])

    def test_quantize_qwen4_hc_hybrid_and_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            out = root / 'out'
            src.mkdir()
            ref_tensors, _ = self._build_fixture(src)

            summary = embed_mod.quantize_qwen4_hc_dir(
                src,
                out_dir=out,
                hc_quant_min_layer=20,
                include_mixer=True,
                validator=validate_mod.validate,
            )
            self.assertEqual(len(summary['tensors']), 10)
            self.assertEqual(validate_mod.validate(out), 1)

            qc = json.loads((out / 'quantization_config.json').read_text())
            ts = qc['tensor_storage']
            self.assertIn('model.language_model.layers.19.attn_hyper_connection', ts)
            self.assertNotIn('model.language_model.layers.20.attn_hyper_connection', ts)
            self.assertIn(
                'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down',
                ts,
            )
            self.assertIn(
                'model.language_model.hyper_connection_mixer.input_mix_weight_up',
                ts,
            )

            with safe_open(str(out / 'model-00001-of-00002.safetensors'), framework='pt', device='cpu') as f1:
                k1 = set(f1.keys())
                self.assertIn('model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight', k1)
                self.assertIn('model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_up.weight', k1)
                self.assertNotIn('model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_up.int8_w32', k1)

            with safe_open(str(out / 'model-00002-of-00002.safetensors'), framework='pt', device='cpu') as f2:
                k2 = set(f2.keys())
                self.assertIn('mtp.hyper_connection.input_mix_weight_down.weight', k2)
                self.assertNotIn('mtp.hyper_connection.input_mix_weight_down.int8_w32', k2)
                for p in (
                    'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down',
                    'model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_up',
                    'model.language_model.hyper_connection_mixer.input_mix_weight_down',
                ):
                    self.assertNotIn(f'{p}.weight', k2)
                    self.assertIn(f'{p}.int8_w32', k2)
                    self.assertIn(f'{p}.int8_w32_scales', k2)
                    codes = f2.get_tensor(f'{p}.int8_w32')
                    scales = f2.get_tensor(f'{p}.int8_w32_scales')
                    recon = codes.to(torch.float32).view(codes.shape[0], -1, 32) * scales.to(torch.float32).unsqueeze(-1)
                    recon = recon.view(codes.shape)
                    orig = ref_tensors[f'{p}.weight'].to(torch.float32)
                    cos = torch.nn.functional.cosine_similarity(recon.flatten(), orig.flatten(), dim=0).item()
                    self.assertGreater(cos, 0.9999)

            with self.assertRaises(ValueError):
                embed_mod.quantize_qwen4_hc_dir(
                    out,
                    out_dir=root / 'out_again',
                    hc_quant_min_layer=20,
                    include_mixer=True,
                )

    def test_quantize_qwen4_hc_no_mixer_and_cli_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            out = root / 'out_nomix'
            src.mkdir()
            self._build_fixture(src)

            summary = embed_mod.quantize_qwen4_hc_dir(
                src,
                out_dir=out,
                hc_quant_min_layer=20,
                include_mixer=False,
                validator=validate_mod.validate,
            )
            self.assertEqual(len(summary['tensors']), 8)
            with safe_open(str(out / 'model-00002-of-00002.safetensors'), framework='pt', device='cpu') as f2:
                k2 = set(f2.keys())
                self.assertIn('model.language_model.hyper_connection_mixer.input_mix_weight_down.weight', k2)
                self.assertNotIn('model.language_model.hyper_connection_mixer.input_mix_weight_down.int8_w32', k2)

        res = subprocess.run(
            [sys.executable, str(ROOT / 'tools/quantize/shelf_quantize.py'), 'quantize-qwen4-hc', '--help'],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('--hc-quant-min-layer', res.stdout)
        self.assertIn('--no-mixer', res.stdout)
        res_conv = subprocess.run(
            [sys.executable, str(ROOT / 'tools/quantize/shelf_quantize.py'), 'convert', '--help'],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('--hc-quant', res_conv.stdout)
        self.assertIn('--hc-quant-min-layer', res_conv.stdout)

    def test_auto_hc_quant_gating(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d_35b = root / 'qwen4_35b'
            d_35b.mkdir()
            (d_35b / 'config.json').write_text(json.dumps({
                'model_type': 'qwen4_moe',
                'text_config': {
                    'model_type': 'qwen4_moe_text',
                    'num_hidden_layers': 40,
                    'hc_lowrank': 256,
                },
            }))
            self.assertTrue(cli_mod._should_auto_quantize_qwen4_hc(d_35b))

            d_exp = root / 'qwen4_exp_48'
            d_exp.mkdir()
            (d_exp / 'config.json').write_text(json.dumps({
                'model_type': 'qwen4_exp',
                'text_config': {
                    'model_type': 'qwen4_exp',
                    'num_hidden_layers': 48,
                    'hc_lowrank': 320,
                },
            }))
            self.assertFalse(cli_mod._should_auto_quantize_qwen4_hc(d_exp))

            d_moe_48 = root / 'qwen4_moe_48'
            d_moe_48.mkdir()
            (d_moe_48 / 'config.json').write_text(json.dumps({
                'model_type': 'qwen4_moe',
                'text_config': {
                    'model_type': 'qwen4_moe_text',
                    'num_hidden_layers': 48,
                    'hc_lowrank': 320,
                },
            }))
            self.assertFalse(cli_mod._should_auto_quantize_qwen4_hc(d_moe_48))

            res_48 = subprocess.run(
                [sys.executable, str(ROOT / 'tools/quantize/shelf_quantize.py'), 'convert', '--help'],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn('{auto,int8_w32,bf16}', res_48.stdout)

            from unittest import mock

            def _run_convert(out_dir: Path, cfg_obj: dict, hc_quant_arg: str):
                src = root / f'src_{out_dir.name}'
                work = root / f'work_{out_dir.name}'
                src.mkdir(exist_ok=True)
                work.mkdir(exist_ok=True)
                self._build_fixture(src, num_layers=cfg_obj['text_config']['num_hidden_layers'])
                (src / 'config.json').write_text(json.dumps(cfg_obj))
                import types
                args = types.SimpleNamespace(
                    model=src,
                    output=out_dir,
                    work=work,
                    bpw=4.0,
                    threads=1,
                    seed=0,
                    backend='auto',
                    projection_bpw=[],
                    heat_alloc=False,
                    expert_heat=None,
                    rowblk_mixed=False,
                    calibration=None,
                    cal_rows=None,
                    cal_cols=None,
                    hf_repo=None,
                    hf_revision=None,
                    adapter=None,
                    adapter_revision=None,
                    checkpoint_dtype=None,
                    shard_size=None,
                    low_disk=False,
                    no_checkpoint=True,
                    embed_quant='bf16',
                    hc_quant=hc_quant_arg,
                    hc_quant_min_layer=20,
                    ngram='none',
                    ngram_model_family='auto',
                )

                def fake_run(*cmd, env=None):
                    if len(cmd) >= 2 and str(cmd[1]).endswith('convert.py'):
                        import shutil
                        stage = Path(env['SHELF_QUANTIZE_STAGE'])
                        self.assertEqual(stage.parent, out_dir.parent)
                        shutil.copytree(src, stage, dirs_exist_ok=True)

                with mock.patch('torch.cuda.device_count', return_value=1), \
                     mock.patch.object(cli_mod, 'resolve_backend', return_value='rocm'), \
                     mock.patch.object(cli_mod, 'verify_extension', return_value={}), \
                     mock.patch.object(cli_mod, 'run', side_effect=fake_run), \
                     mock.patch.object(cli_mod, 'normalize_gdn_weights'):
                    cli_mod.convert(args)

            out_exp_auto = root / 'out_exp_auto'
            _run_convert(out_exp_auto, {
                'model_type': 'qwen4_exp',
                'text_config': {
                    'model_type': 'qwen4_exp_text',
                    'hidden_size': 64,
                    'hc_count': 4,
                    'hc_lowrank': 320,
                    'num_hidden_layers': 48,
                },
                'quantization_config': {'quant_method': 'exl3'},
            }, 'auto')
            idx_exp = json.loads((out_exp_auto / 'model.safetensors.index.json').read_text())['weight_map']
            self.assertIn('model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.weight', idx_exp)
            self.assertNotIn('model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.int8_w32', idx_exp)
            rep_exp = json.loads((out_exp_auto / 'quantize_report.json').read_text())
            self.assertEqual(rep_exp['hc_quant'], 'bf16')

            out_exp_force = root / 'out_exp_force'
            _run_convert(out_exp_force, {
                'model_type': 'qwen4_exp',
                'text_config': {
                    'model_type': 'qwen4_exp_text',
                    'hidden_size': 64,
                    'hc_count': 4,
                    'hc_lowrank': 320,
                    'num_hidden_layers': 48,
                },
                'quantization_config': {'quant_method': 'exl3'},
            }, 'int8_w32')
            idx_force = json.loads((out_exp_force / 'model.safetensors.index.json').read_text())['weight_map']
            self.assertIn('model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.int8_w32', idx_force)
            self.assertNotIn('model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.weight', idx_force)
            rep_force = json.loads((out_exp_force / 'quantize_report.json').read_text())
            self.assertEqual(rep_force['hc_quant'], 'int8_w32')

            out_35b_auto = root / 'out_35b_auto'
            _run_convert(out_35b_auto, {
                'model_type': 'qwen4_moe',
                'text_config': {
                    'model_type': 'qwen4_moe_text',
                    'hidden_size': 64,
                    'hc_count': 4,
                    'hc_lowrank': 256,
                    'num_hidden_layers': 40,
                },
                'quantization_config': {'quant_method': 'exl3'},
            }, 'auto')
            idx_35b = json.loads((out_35b_auto / 'model.safetensors.index.json').read_text())['weight_map']
            t_i8 = 'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.int8_w32'
            self.assertIn(t_i8, idx_35b)
            self.assertNotIn('model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.weight', idx_35b)
            with safe_open(str(out_35b_auto / idx_35b[t_i8]), framework='pt', device='cpu') as f2:
                self.assertIn(t_i8, set(f2.keys()))
            rep_35b = json.loads((out_35b_auto / 'quantize_report.json').read_text())
            self.assertEqual(rep_35b['hc_quant'], 'int8_w32')


if __name__ == '__main__':
    unittest.main()
