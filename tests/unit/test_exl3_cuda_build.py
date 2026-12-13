import ast
import importlib
import importlib.util
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'tools/quantize/exl3_int8'
EXT = PKG / 'exllamav3/exllamav3_ext'


def build_module():
    spec = importlib.util.spec_from_file_location('shelf_exl3_build_ext', PKG / 'build_ext.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sources_for(rocm):
    tree = ast.parse((PKG / 'setup.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_collect_sources']
    nodes += [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ROCM_EXCLUDE' for t in n.targets)]
    ns = {'os': os, '__file__': str(PKG / 'setup.py'), 'sources_dir': str(EXT), 'IS_ROCM': rocm}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'setup.py', 'exec'), ns)
    return {str((PKG / x).resolve().relative_to(EXT)) for x in ns['_collect_sources']()}


class ShelfCudaBuildTest(unittest.TestCase):
    def test_sources_and_bindings(self):
        cuda, rocm = sources_for(False), sources_for(True)
        all_cuda = {str(p.relative_to(EXT)) for p in EXT.rglob('*') if p.is_file() and p.suffix in ('.c', '.cpp', '.cu') and 'rocm' not in p.relative_to(EXT).parts}
        self.assertEqual(cuda, all_cuda)
        required = {'quant/quantize.cu', 'quant/reconstruct.cu', 'rope.cu', 'hgemm.cu', 'hgemm_f16acc.cu'}
        self.assertTrue(required <= cuda)
        self.assertTrue(required.isdisjoint(rocm))
        self.assertTrue(any(p.startswith('quant/comp_units/quantize_tiles_inst_k') for p in cuda))
        self.assertTrue(any(p.startswith('rocm/quant/comp_units_rdna/quantize_tiles_inst_k') for p in rocm))
        self.assertFalse(any('exl3_gemm' in p or 'exl3_moe' in p or p.startswith(('generator/', 'libtorch/', 'parallel/', 'cpu/')) for p in cuda | rocm))
        self.assertIn('half_bit', (EXT / 'bindings.cpp').read_text())

    def test_quantizer_extension_references_are_bound(self):
        bindings = (EXT / 'bindings.cpp').read_text()
        bound = set(re.findall(r'm\.def\("([A-Za-z_0-9]+)"', bindings))
        bound.update(re.findall(r'py::class_<[^>]+>\(m, "([A-Za-z_0-9]+)"', bindings))
        for path in (PKG / 'exllamav3').rglob('*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    if node.value.id in ('ext', 'exllamav3_ext'):
                        self.assertIn(node.attr, bound, f'{path.name} line {node.lineno}')

    def test_quantize_optimized_device_selection(self):
        compiler = shutil.which('c++')
        if not compiler:
            self.skipTest('C++ compiler is unavailable')
        source = (EXT / 'quant/quantize.cu').read_text()
        start = source.index('bool quantize_tiles_use_optimized(')
        end = source.index('\nstruct QtLaunch', start)
        program = '#include <cstdlib>\n' + source[start:end] + """
int main() {
    setenv("EXL3_QT_OPTIMIZED", "1", 1);
    for (int k = 1; k <= 2; ++k)
        for (int cb = 0; cb < 3; ++cb)
            if (quantize_tiles_use_optimized(7, 5, k, cb)) return 1;
    for (int k = 3; k <= 8; ++k)
        for (int cb = 0; cb < 3; ++cb)
            if (!quantize_tiles_use_optimized(7, 5, k, cb)) return 2;
    setenv("EXL3_QT_OPTIMIZED", "0", 1);
    if (quantize_tiles_use_optimized(7, 5, 4, 2)) return 3;
    unsetenv("EXL3_QT_OPTIMIZED");
    if (!quantize_tiles_use_optimized(7, 5, 4, 2)) return 4;
    if (!quantize_tiles_use_optimized(8, 9, 1, 0)) return 5;
    if (!quantize_tiles_use_optimized(12, 0, 3, 2)) return 6;
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'selector.cpp'
            exe = Path(tmp) / 'selector'
            src.write_text(program)
            subprocess.run([compiler, str(src), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_ext_no_triton_and_build_backend(self):
        ext_py = PKG / 'exllamav3/ext.py'
        for backend, hip, cuda in [('auto', None, None), ('cuda', None, '13.0'), ('rocm', '7.0', None)]:
            spec = importlib.util.spec_from_file_location('exllamav3.ext', ext_py)
            mod = importlib.util.module_from_spec(spec)
            torch = mock.Mock(version=mock.Mock(hip=hip, cuda=cuda))
            with mock.patch.dict(os.environ, {'EXL3_BACKEND': backend}, clear=True), \
                 mock.patch.dict(sys.modules, {'torch': torch}), \
                 mock.patch.object(importlib, 'import_module', side_effect=ImportError('missing native ext')):
                with self.assertRaises(ImportError):
                    spec.loader.exec_module(mod)
        spec = importlib.util.spec_from_file_location('exllamav3.ext', ext_py)
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(os.environ, {'EXL3_BACKEND': 'triton'}, clear=True):
            with self.assertRaises(ValueError):
                spec.loader.exec_module(mod)

        mod = build_module()
        for backend, hip, cuda in [('rocm', '7.0', None), ('cuda', None, '13.0')]:
            torch = mock.Mock(version=mock.Mock(hip=hip, cuda=cuda), cuda=mock.Mock(is_available=lambda: False))
            with self.subTest(backend=backend), mock.patch.dict(os.environ, {}, clear=True), \
                 mock.patch.dict(sys.modules, {'torch': torch}), \
                 mock.patch.object(sys, 'argv', ['build_ext.py', '--backend', backend]), \
                 mock.patch.object(mod.subprocess, 'run') as run, \
                 mock.patch.object(mod, 'verify_extension', return_value={'backend': backend, 'multiplier': mod.MULTIPLIER, 'path': 'x', 'sha256': 'x'}):
                mod.main()
                run.assert_called_once()
                env = run.call_args.kwargs['env']
                self.assertEqual(env['EXL3_BACKEND'], backend)
                self.assertEqual(env['EXL3_MUL1_MULT'], '0x00DCD12D')
                if backend == 'rocm':
                    self.assertEqual((env['PYTORCH_ROCM_ARCH'], env['MAX_JOBS']), ('gfx1201', '8'))

    def test_backend_torch_mismatch_rejected(self):
        mod = build_module()
        ext_py = PKG / 'exllamav3/ext.py'
        q_spec = importlib.util.spec_from_file_location('shelf_quantize_cli', ROOT / 'tools/quantize/shelf_quantize.py')
        q_mod = importlib.util.module_from_spec(q_spec)
        q_spec.loader.exec_module(q_mod)

        setup_tree = ast.parse((PKG / 'setup.py').read_text())
        fn_node = next(n for n in setup_tree.body if isinstance(n, ast.FunctionDef) and n.name == '_resolve_backend')

        for requested, hip, cuda in [('cuda', '7.0', None), ('cuda', None, None), ('rocm', None, '13.0'), ('rocm', None, None)]:
            torch = mock.Mock(version=mock.Mock(hip=hip, cuda=cuda))
            with self.subTest(requested=requested, hip=hip, cuda=cuda), \
                 mock.patch.dict(sys.modules, {'torch': torch}):
                with self.assertRaises(RuntimeError):
                    mod.resolve_backend(requested)
                with self.assertRaises(RuntimeError):
                    mod.verify_extension(requested)
                args = mock.Mock(backend=requested, model=Path('m'), output=Path('o'), work=Path('w'),
                                 bpw=4.0, head_bits=None, projection_bpw=[], heat_alloc=False, expert_heat=None,
                                 rowblk_mixed=False, threads=1, seed=0, ngram='none',
                                 ngram_model_family='auto', calibration=None, cal_rows=None, cal_cols=None)
                with self.assertRaises(RuntimeError):
                    q_mod.convert(args)
                spec = importlib.util.spec_from_file_location('exllamav3.ext', ext_py)
                ext_mod = importlib.util.module_from_spec(spec)
                with mock.patch.dict(os.environ, {'EXL3_BACKEND': requested}, clear=True):
                    with self.assertRaises(RuntimeError):
                        spec.loader.exec_module(ext_mod)
                ns = {'os': os, 'torch': True, 'torch_version': mock.Mock(hip=hip, cuda=cuda)}
                exec(compile(ast.Module(body=[fn_node], type_ignores=[]), 'setup.py', 'exec'), ns)
                with mock.patch.dict(os.environ, {'EXL3_BACKEND': requested}, clear=True):
                    with self.assertRaises(SystemExit):
                        ns['_resolve_backend']()

    def test_ampere_probe_guard_present(self):
        devctx_cu = (EXT / 'quant/exl3_devctx.cu').read_text()
        devctx_cuh = (EXT / 'quant/exl3_devctx.cuh').read_text()
        hgemm_cu = (EXT / 'hgemm_f16acc.cu').read_text()
        quantize_cu = (EXT / 'quant/quantize.cu').read_text()
        self.assertIn('exl3_ampere_probe_kernel', devctx_cu)
        self.assertIn('has_ampere_kernels_locked', devctx_cu)
        self.assertLess(
            devctx_cu.index('CUDAGuard guard(device)'),
            devctx_cu.index('cudaFuncGetAttributes(&attr, exl3_ampere_probe_kernel)'),
        )
        self.assertIn('TORCH_CHECK(\n        err == cudaSuccess', devctx_cu)
        self.assertIn('has_ampere_kernels', devctx_cuh)
        self.assertIn('!DevCtx::instance().has_ampere_kernels(device)', hgemm_cu)
        self.assertNotIn('getDeviceProperties(a.device().index())->major >= 8', hgemm_cu)
        self.assertIn('cc != CC_OLD', quantize_cu)

    def test_cli_omitted_backend_respects_env(self):
        q_spec = importlib.util.spec_from_file_location('shelf_quantize_cli_env', ROOT / 'tools/quantize/shelf_quantize.py')
        q_mod = importlib.util.module_from_spec(q_spec)
        with mock.patch.object(sys, 'path', [str(PKG)] + list(sys.path)):
            q_spec.loader.exec_module(q_mod)
        for env_val, expected in [('cuda', 'cuda'), ('rocm', 'rocm'), ('', 'auto'), (None, 'auto')]:
            env = {} if env_val is None else {'EXL3_BACKEND': env_val}
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(q_mod._effective_backend(None), expected)
                self.assertEqual(q_mod._effective_backend('auto'), 'auto')
        # Omitted --backend with EXL3_BACKEND=cuda on ROCm PyTorch must pass cuda to build_ext.py
        with mock.patch.dict(os.environ, {'EXL3_BACKEND': 'cuda'}, clear=True), \
             mock.patch.object(sys, 'argv', ['shelf_quantize.py', 'build-ext']), \
             mock.patch.object(q_mod, 'run') as run_mock:
            q_mod.main()
            self.assertEqual(run_mock.call_args.args[-2:], ('--backend', 'cuda'))


if __name__ == '__main__':
    unittest.main()
