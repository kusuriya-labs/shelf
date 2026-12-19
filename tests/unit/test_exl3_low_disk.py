import ast
import ctypes
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from safetensors.torch import load_file, save_file


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'tools/quantize/exl3_int8/exllamav3'

_SAVED_MODULES = {}


def setUpModule():
    global loader, low_disk
    for name in ('exl3_test', 'exl3_test.loader', 'exl3_test.conversion', 'exllamav3_ext', 'exl3_test.ext'):
        _SAVED_MODULES[name] = sys.modules.get(name)
    for name, path in [('exl3_test', PACKAGE), ('exl3_test.loader', PACKAGE / 'loader'), ('exl3_test.conversion', PACKAGE / 'conversion')]:
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module

    ext = types.ModuleType('exllamav3_ext')
    ext.exl3_mul1_multiplier = lambda: 0x00DCD12D
    ext.stloader_open_file = lambda name: open(name, 'rb')
    ext.stloader_close_file = lambda handle: handle.close()

    def read(handle, offset, size, tensor):
        handle.seek(offset)
        data = handle.read(size)
        ctypes.memmove(tensor.data_ptr(), data, size)

    ext.stloader_read = read

    class Job:
        def __init__(self, handle, offset, size, destination, capacity, bf16, fp32, cuda, device):
            self.handle, self.offset, self.size, self.destination = handle, offset, size, destination
            if bf16 or fp32:
                raise AssertionError('conversion unsupported by test mock')

    ext.TensorLoadJob = Job

    def deferred(jobs):
        for job in jobs:
            job.handle.seek(job.offset)
            ctypes.memmove(job.destination, job.handle.read(job.size), job.size)

    ext.stloader_deferred_cpu = deferred
    sys.modules['exllamav3_ext'] = ext
    ext_module = types.ModuleType('exl3_test.ext')
    ext_module.exllamav3_ext = ext
    sys.modules['exl3_test.ext'] = ext_module
    loader = importlib.import_module('exl3_test.loader.safetensors')
    low_disk = importlib.import_module('exl3_test.conversion.low_disk')


def tearDownModule():
    for name, old in _SAVED_MODULES.items():
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old


class LowDiskTest(unittest.TestCase):
    def test_cleanup_after_compile(self):
        source = (PACKAGE / 'conversion/convert_model.py').read_text()
        tree = ast.parse(source)
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
        index = next(i for i, node in enumerate(main.body)
                     if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                     and isinstance(node.value.func, ast.Name) and node.value.func.id == 'compile_model')
        code = compile(ast.fix_missing_locations(ast.Module(body=main.body[index:index + 2], type_ignores=[])),
                       'convert_model.py', 'exec')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / 'qtensors'
            directory.mkdir()
            save_file({}, str(directory / 'model.visual.pos_embed.safetensors'))
            context = {'__name__': 'exl3_test.conversion.convert_model', '__package__': 'exl3_test.conversion',
                       'args': {'work_dir': temp, 'low_disk': True}, 'os': os, 'shutil': shutil,
                       'model': None, 'config': None, 'tokenizer': None, 'mtp_model': None, 'vision_model': None}

            def compile_ok(*args):
                self.assertTrue(directory.is_dir())
                self.assertEqual(load_file(str(directory / 'model.visual.pos_embed.safetensors')), {})

            context['compile_model'] = compile_ok
            exec(code, context)
            self.assertFalse(directory.exists())
            directory.mkdir()
            (directory / 'keep').write_text('keep')
            context['args']['low_disk'] = False
            context['compile_model'] = lambda *args: None
            exec(code, context)
            self.assertTrue((directory / 'keep').exists())
            context['args']['low_disk'] = True

            def compile_fails(*args):
                raise RuntimeError('compile failed')

            context['compile_model'] = compile_fails
            with self.assertRaisesRegex(RuntimeError, 'compile failed'):
                exec(code, context)
            self.assertTrue((directory / 'keep').exists())

    def test_fetch_and_release_preserves_preexisting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            remote = root / 'remote'
            local = root / 'local'
            remote.mkdir()
            local.mkdir()
            save_file({'a.weight': torch.ones(2)}, str(remote / 'a.safetensors'))
            save_file({'b.weight': torch.ones(2)}, str(remote / 'b.safetensors'))
            shutil.copyfile(remote / 'b.safetensors', local / 'b.safetensors')
            (local / 'model.safetensors.index.json').write_text(
                json.dumps({'weight_map': {'a.weight': 'a.safetensors', 'b.weight': 'b.safetensors'}}))
            manager = low_disk.ShardManager(local, lambda name, path: shutil.copyfile(remote / name, path))
            collection = loader.SafetensorsCollection(str(local), load_method='python', shard_fetcher=manager.fetch)
            manager.last_use = {str(local / 'a.safetensors'): 0, str(local / 'b.safetensors'): 0}
            self.assertTrue(torch.equal(collection.get_tensor('a.weight'), torch.ones(2)))
            manager.release(0, collection)
            self.assertFalse((local / 'a.safetensors').exists())
            self.assertTrue((local / 'b.safetensors').exists())

    def test_checkpoint_storage_and_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'ckpt').mkdir()
            (root / 'ckpt_old').mkdir()
            (root / 'ckpt_old' / 'stale').write_text('old')
            args = {'work_dir': temp, 'low_disk': True, 'checkpoint_dtype': 'bf16'}

            def save_dict(name, data, options):
                self.assertFalse((root / 'ckpt_old').exists())
                (root / name).write_text(json.dumps(data))

            def save_tensor(value, name, options):
                save_file({'tensor': value}, str(root / name))

            state = torch.tensor([1.25, 2.5], dtype=torch.float32)
            self.assertTrue(low_disk.save_checkpoint(args, {'next_module_idx': 1}, state, torch.tensor([1]), save_dict, save_tensor))
            stored = load_file(str(root / 'ckpt/state.safetensors'))['tensor']
            self.assertEqual(stored.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(stored.float(), state))
            args['no_checkpoint'] = True
            self.assertFalse(low_disk.save_checkpoint(args, {}, state, state, save_dict, save_tensor))
            self.assertFalse((root / 'ckpt_new').exists())

    def test_compile_releases_and_normalizes(self):
        module_package = types.ModuleType('exl3_test.modules')

        class Module:
            def __init__(self, key):
                self.key = key

            def __iter__(self):
                return iter([self])

            def get_compile_sizes(self, stc):
                return [stc.get_tensor_size(self.key)]

            def get_compile_tensors(self, stc):
                return {self.key: stc.get_tensor(self.key)}

        class Linear(Module):
            pass

        module_package.Module = Module
        module_package.Linear = Linear
        memory = types.ModuleType('exl3_test.util.memory')
        memory.free_mem = lambda: None
        model_package = types.ModuleType('exl3_test.model')
        model_package.__path__ = []

        class OutputConfig:
            @staticmethod
            def from_directory(directory):
                return types.SimpleNamespace(stc=loader.SafetensorsCollection(directory, load_method='python'))

        class OutputModel:
            @staticmethod
            def from_config(config):
                class Leaf:
                    modules = []

                    def __init__(self, key):
                        self.key = key

                    def quant_format_id(self):
                        return None

                return [Leaf(key) for key in config.stc.tensor_file_map]

        model_package.Config = OutputConfig
        model_package.Model = OutputModel
        trie = types.ModuleType('marisa_trie')

        class Trie:
            def __init__(self, keys):
                self.items = list(keys)

            def keys(self, prefix):
                return [key for key in self.items if key.startswith(prefix)]

        trie.Trie = Trie
        decision = types.ModuleType('exl3_test.model.decision')
        decision.package_decision_weights = lambda *args: None
        with mock.patch.dict(sys.modules, {'exl3_test.modules': module_package, 'exl3_test.util.memory': memory,
                                          'marisa_trie': trie, 'exl3_test.model': model_package, 'exl3_test.model.decision': decision}):
            sys.modules.pop('exl3_test.conversion.compile', None)
            compile_module = importlib.import_module('exl3_test.conversion.compile')
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source, work, out = (root / x for x in ('source', 'work', 'out'))
                source.mkdir()
                (source / 'config.json').write_text('{}')
                (work / 'qtensors').mkdir(parents=True)
                first = 'model.layers.0.linear_attn.A_log'
                second = 'model.layers.1.linear_attn.norm.weight'
                for i, key in enumerate((first, second)):
                    save_file({key: torch.ones(300000)}, str(work / 'qtensors' / f'{i}.safetensors'))

                class Config:
                    model_classes = {}

                    def get_tensor_name_fixes(self):
                        return {}

                model = types.SimpleNamespace(modules=[Module(first), Module(second)])
                adapter_dir = root / 'adapter'
                adapter_dir.mkdir()
                (adapter_dir / 'chat_template.jinja').write_text('adapter template')
                (adapter_dir / 'adapter_config.json').write_text(json.dumps({'r': 1, 'lora_alpha': 1}))
                adapter = low_disk.LoraAdapter(adapter_dir, [])
                config = Config()
                config.stc = types.SimpleNamespace(weight_adapter=adapter)
                args = {'in_dir': str(source), 'out_dir': str(out), 'work_dir': str(work), 'shard_size': 1,
                        'low_disk': True, 'inline_normalize_gdn': True, 'final_bits': 4, 'head_bits': 6,
                        'adapter': 'example/adapter', 'adapter_dir': str(adapter_dir)}
                original_save = compile_module.save_file

                def checked_save(tensors, filename):
                    if '00002-of-00002' in filename:
                        self.assertFalse((work / 'qtensors/0.safetensors').exists())
                    original_save(tensors, filename)

                compile_module.save_file = checked_save
                compile_module.compile_model(args, model, config, None)
                self.assertEqual((out / 'chat_template.jinja').read_text(), 'adapter template')
                self.assertEqual(json.loads((out / 'config.json').read_text())['quantization_config']['adapter'], 'example/adapter')
                self.assertEqual(list((work / 'qtensors').glob('*.safetensors')), [])
                metadata = json.loads((out / 'quantization_config.json').read_text())['tensor_storage']
                self.assertEqual(metadata[first]['stored_tensors'][first], {'dtype': 'torch.bfloat16', 'n_bytes': 600000, 'shape': [300000]})
                self.assertEqual(metadata[second]['stored_tensors'][second], {'dtype': 'torch.bfloat16', 'n_bytes': 600000, 'shape': [300000]})
            sys.modules.pop('exl3_test.conversion.compile', None)
            sys.modules.pop('exl3_test.conversion.quant_config', None)

    def test_lora_scaling_and_replacement(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = 'model.language_model.layers.0.mlp.down_proj.weight'
            replacement = 'model.embed_tokens.weight'
            prefix = 'base_model.model.model.language_model.layers.0.mlp.down_proj'
            a = torch.tensor([[1., 2.], [3., 4.]])
            b = torch.tensor([[2., 1.], [4., 3.]])
            save_file({prefix + '.lora_A.weight': a, prefix + '.lora_B.weight': b,
                       'base_model.model.model.embed_tokens.modules_to_save.default.weight': torch.full((2, 2), 7.)},
                      str(root / 'adapter_model.safetensors'))
            cfg = {'r': 8, 'lora_alpha': 8, 'rank_pattern': {'down_proj': 2},
                   'alpha_pattern': {'down_proj': 6}, 'modules_to_save': ['embed_tokens']}
            for rslora in (False, True):
                cfg['use_rslora'] = rslora
                (root / 'adapter_config.json').write_text(json.dumps(cfg))
                adapter = low_disk.LoraAdapter(root, [target, replacement])
                scale = 6 / (2 ** .5 if rslora else 2)
                weight = torch.tensor([[1., 2.], [3., 4.]])
                self.assertTrue(torch.equal(adapter.apply(target, weight), weight + scale * (b @ a)))
                self.assertTrue(torch.equal(adapter.apply(replacement, weight), torch.full((2, 2), 7.)))

    def test_shard_plan_keeps_extra_and_unknown(self):
        class Module:
            def __init__(self, key):
                self.key = key
                self.alt_key = None

            def __iter__(self):
                return iter([self])

        with tempfile.TemporaryDirectory() as temp:
            manager = low_disk.ShardManager(temp, lambda name, path: None)
            collection = types.SimpleNamespace(tensor_file_map={
                'layer.0.weight': str(Path(temp) / 'a.safetensors'),
                'layer.1.weight': str(Path(temp) / 'b.safetensors'),
                'extra': str(Path(temp) / 'b.safetensors'),
                'unknown': str(Path(temp) / 'c.safetensors'),
            })
            low_disk.plan_shards(manager, collection, [Module('layer.0'), Module('layer.1')], {'extra'})
            self.assertEqual(manager.last_use[str(Path(temp) / 'a.safetensors')], 0)
            self.assertEqual(manager.last_use[str(Path(temp) / 'b.safetensors')], 2)
            self.assertEqual(manager.last_use[str(Path(temp) / 'c.safetensors')], 2)

    def test_lora_direct_and_deferred(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = 'model.language_model.layers.0.mlp.down_proj.weight'
            prefix = 'base_model.model.model.language_model.layers.0.mlp.down_proj'
            weight = torch.tensor([[1., 2.], [3., 4.]])
            a = torch.tensor([[1., 2.]])
            b = torch.tensor([[3.], [4.]])
            save_file({target: weight, 'other.weight': torch.tensor([[9., 8.]])}, str(root / 'model.safetensors'))
            adapter_dir = root / 'adapter'
            adapter_dir.mkdir()
            save_file({prefix + '.lora_A.weight': a, prefix + '.lora_B.weight': b}, str(adapter_dir / 'adapter_model.safetensors'))
            (adapter_dir / 'adapter_config.json').write_text(json.dumps({'r': 1, 'lora_alpha': 2, 'rank_pattern': {'down_proj': 1}, 'alpha_pattern': {'down_proj': 3}, 'use_rslora': True}))
            (adapter_dir / 'chat_template.jinja').write_text('test')
            adapter = low_disk.LoraAdapter(adapter_dir, [target])
            self.assertEqual(len(adapter.pairs), 1)
            collection = loader.SafetensorsCollection(str(root), weight_adapter=adapter)
            expected = weight + 3 * (b @ a)
            self.assertTrue(torch.equal(collection.get_tensor(target), expected))
            collection.begin_deferred_load()
            actual = collection.get_tensor(target)
            other = collection.get_tensor('other.weight')
            collection.end_deferred_load()
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(other, torch.tensor([[9., 8.]])))
            collection.close()
            out = root / 'out'
            out.mkdir()
            adapter.copy_tokenizer_files(out)
            self.assertEqual((out / 'chat_template.jinja').read_text(), 'test')

    def test_shelf_quantize_forwards_low_disk_flags(self):
        spec = importlib.util.spec_from_file_location('shelf_quantize_low_disk_cli', ROOT / 'tools/quantize/shelf_quantize.py')
        q_mod = importlib.util.module_from_spec(spec)
        with mock.patch.object(sys, 'path', [str(ROOT / 'tools/quantize/exl3_int8')] + list(sys.path)):
            spec.loader.exec_module(q_mod)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / 'out'
            out.mkdir()
            calls = []

            def fake_run(*cmd, env=None):
                calls.append([str(x) for x in cmd])

            with mock.patch('torch.cuda.device_count', return_value=1), \
                 mock.patch.object(q_mod, 'resolve_backend', return_value='cuda'), \
                 mock.patch.object(q_mod, 'verify_extension', return_value={'multiplier': 0x00DCD12D, 'path': 'ext', 'sha256': '0'}), \
                 mock.patch.object(q_mod, 'normalize_gdn_weights'), \
                 mock.patch.object(q_mod, 'quantize_embed_dir') as mock_qe, \
                 mock.patch.object(q_mod, 'run', side_effect=fake_run), \
                 mock.patch.object(sys, 'argv', [
                     'shelf_quantize.py', 'convert',
                     '--model', str(root / 'm'), '--output', str(out), '--work', str(root / 'w'),
                     '--bpw', '4.0', '--low-disk', '--hf-repo', 'org/repo', '--hf-revision', 'rev1',
                     '--adapter', 'org/lora', '--adapter-revision', 'rev2',
                     '--checkpoint-dtype', 'bf16', '--no-checkpoint', '--shard-size', '2048',
                 ]):
                q_mod.main()
            stage = Path(calls[-1][-1])
            self.assertEqual(stage.parent, out.parent)
            self.assertNotEqual(stage, out)
            mock_qe.assert_called_once_with(stage, in_place=True)
            convert_cmd = calls[0]
            for flag in ('--low-disk', '--no-checkpoint', '--hf-repo', 'org/repo', '--hf-revision', 'rev1',
                         '--adapter', 'org/lora', '--adapter-revision', 'rev2', '--checkpoint-dtype', 'bf16', '--shard_size', '2048'):
                self.assertIn(flag, convert_cmd)
            report = json.loads((out / 'quantize_report.json').read_text())
            self.assertTrue(report['low_disk'])
            self.assertTrue(report['no_checkpoint'])
            self.assertEqual(report['hf_repo'], 'org/repo')
            self.assertEqual(report['shard_size'], 2048)
            self.assertEqual(report['embed_quant'], 'int8_w32')

    def test_rejects_overlapping_model_and_work_or_output_dirs(self):
        spec = importlib.util.spec_from_file_location('shelf_quantize_overlap_cli', ROOT / 'tools/quantize/shelf_quantize.py')
        q_mod = importlib.util.module_from_spec(spec)
        with mock.patch.object(sys, 'path', [str(ROOT / 'tools/quantize/exl3_int8')] + list(sys.path)):
            spec.loader.exec_module(q_mod)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            work = root / 'work'
            work.mkdir()
            ckpt_old = work / 'ckpt_old'
            ckpt_old.mkdir()
            protected = ckpt_old / 'model.safetensors'
            save_file({'w': torch.ones(2)}, str(protected))
            out = root / 'out'

            for bad_model, bad_work, bad_out in (
                (work, work, out),
                (ckpt_old, work, out),
                (root, work, out),
                (ckpt_old, root / 'other_work', ckpt_old),
                (root / 'model', work, work / 'qtensors' / 'output'),
            ):
                with self.assertRaises(ValueError):
                    low_disk.validate_conversion_dirs(bad_model, bad_work, bad_out)
                with self.assertRaises(ValueError):
                    q_mod._validate_conversion_dirs(bad_model, bad_work, bad_out)
                with self.assertRaises(ValueError):
                    q_mod.convert(types.SimpleNamespace(model=bad_model, work=bad_work, output=bad_out, backend='auto'))

            args = {
                'in_dir': str(ckpt_old),
                'work_dir': str(work),
                'out_dir': str(out),
                'low_disk': True,
                'checkpoint_dtype': 'bf16',
            }
            with self.assertRaises(ValueError):
                low_disk.save_checkpoint(args, {'next_module_idx': 1}, torch.ones(2), torch.tensor([1]), lambda *a: None, lambda *a: None)
            with self.assertRaises(ValueError):
                low_disk.safe_rmtree(ckpt_old, model_dir=ckpt_old)
            self.assertTrue(protected.is_file())

    def test_single_safetensors_without_index_hf_repo(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            remote = root / 'remote'
            local_a = root / 'local_a'
            local_b = root / 'local_b'
            remote.mkdir()
            local_a.mkdir()
            local_b.mkdir()
            save_file({'a.weight': torch.ones(2, 2)}, str(remote / 'model.safetensors'))

            fetcher = low_disk.HFShardFetcher('org/single-shard')
            fake_hf = types.ModuleType('huggingface_hub')
            fake_hf.list_repo_files = lambda repo_id, revision=None: ['config.json', 'model.safetensors']
            with mock.patch.dict(sys.modules, {'huggingface_hub': fake_hf}), \
                 mock.patch.object(fetcher, 'download', side_effect=lambda name, dst: shutil.copyfile(remote / name, dst) if (remote / name).is_file() else Path(dst).write_text('{}')):
                fetcher.prepare(local_a)
            self.assertEqual(fetcher.remote_shards, ['model.safetensors'])
            self.assertFalse((local_a / 'model.safetensors').exists())

            with open(remote / 'model.safetensors', 'rb') as fp:
                hdr_size = int.from_bytes(fp.read(8), 'little')
                hdr = json.loads(fp.read(hdr_size))
                hdr['_header_offset'] = 8 + hdr_size

            with mock.patch.object(fetcher, 'read_header', return_value=hdr), \
                 mock.patch.object(fetcher, 'download', side_effect=lambda name, dst: shutil.copyfile(remote / name, dst)):
                manager = low_disk.ShardManager(local_a, fetcher)
                collection = loader.SafetensorsCollection(str(local_a), load_method='python', shard_fetcher=manager.fetch)
                self.assertTrue(collection.has_tensor('a.weight'))
                self.assertFalse((local_a / 'model.safetensors').exists())
                self.assertTrue(torch.equal(collection.get_tensor('a.weight'), torch.ones(2, 2)))
                self.assertTrue((local_a / 'model.safetensors').is_file())
                low_disk.plan_shards(manager, collection, [], set())
                manager.release(0, collection)
                self.assertFalse((local_a / 'model.safetensors').exists())

            manager_b = low_disk.ShardManager(local_b, lambda name, path: shutil.copyfile(remote / name, path))
            collection_b = loader.SafetensorsCollection(str(local_b), load_method='python', shard_fetcher=manager_b.fetch)
            self.assertTrue(collection_b.has_tensor('a.weight'))
            self.assertTrue(torch.equal(collection_b.get_tensor('a.weight'), torch.ones(2, 2)))
            low_disk.plan_shards(manager_b, collection_b, [], set())
            manager_b.release(0, collection_b)
            self.assertFalse((local_b / 'model.safetensors').exists())

    def test_relative_model_path_closes_handle_and_unlinks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            remote = root / 'remote'
            rel_dir = root / 'rel_model'
            remote.mkdir()
            rel_dir.mkdir()
            save_file({'layer.0.weight': torch.ones(2, 2)}, str(remote / 'shard-00001.safetensors'))
            (rel_dir / 'model.safetensors.index.json').write_text(
                json.dumps({'weight_map': {'layer.0.weight': 'shard-00001.safetensors'}}))

            class Mod:
                key = 'layer.0'
                alt_key = None

                def __iter__(self):
                    return iter([self])

            old_cwd = os.getcwd()
            os.chdir(root)
            try:
                manager = low_disk.ShardManager('rel_model', lambda name, path: shutil.copyfile(remote / name, path))
                collection = loader.SafetensorsCollection('rel_model', load_method='mt_fread', shard_fetcher=manager.fetch)
                t = collection.get_tensor('layer.0.weight')
                self.assertTrue(torch.equal(t, torch.ones(2, 2)))
                resolved_shard = os.path.realpath(rel_dir / 'shard-00001.safetensors')
                handle = collection.handles[resolved_shard]
                self.assertIsNotNone(handle)
                self.assertFalse(handle.closed)
                low_disk.plan_shards(manager, collection, [Mod()], set())
                manager.release(0, collection)
                self.assertTrue(handle.closed)
                self.assertIsNone(collection.handles[resolved_shard])
                self.assertFalse((rel_dir / 'shard-00001.safetensors').exists())
            finally:
                os.chdir(old_cwd)

    def test_rejects_symlink_work_subdirs_and_outside_rmtree(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / 'model'
            outside = root / 'outside'
            out = root / 'out'
            model.mkdir()
            outside.mkdir()
            out.mkdir()
            (model / 'keep.safetensors').write_bytes(b'model-data')
            (outside / 'keep.txt').write_text('outside-data')
            for sub in ('ckpt', 'ckpt_old', 'ckpt_new', 'qtensors'):
                for target in (model, outside):
                    work = root / f'work_{sub}_{target.name}'
                    work.mkdir()
                    (work / sub).symlink_to(target)
                    with self.assertRaises(ValueError):
                        low_disk.validate_conversion_dirs(model, work, out)
                    with self.assertRaises(ValueError):
                        low_disk.validate_conversion_dirs(None, work, out)
                    with self.assertRaises(ValueError):
                        low_disk.safe_rmtree(work / sub, model_dir=model, work_dir=work)
                    self.assertTrue((model / 'keep.safetensors').exists())
                    self.assertTrue((outside / 'keep.txt').exists())
            # safe_rmtree must also reject non-symlink directories outside work_dir
            work_ok = root / 'work_ok'
            work_ok.mkdir()
            with self.assertRaises(ValueError):
                low_disk.safe_rmtree(outside, model_dir=model, work_dir=work_ok)
            self.assertTrue((outside / 'keep.txt').exists())


if __name__ == '__main__':
    unittest.main()
