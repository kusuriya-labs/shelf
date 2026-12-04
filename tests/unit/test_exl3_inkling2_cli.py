import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'tools/quantize/inkling2_quantize.py'
EXL3_ROOT = ROOT / 'tools/quantize/exl3_int8'


class Inkling2CliTest(unittest.TestCase):
    def test_inkling2_cli_imports_exllamav3_without_pythonpath(self):
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        help_res = subprocess.run(
            [sys.executable, str(SCRIPT), '--help'],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
        )
        self.assertEqual(help_res.returncode, 0, help_res.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / 'model'
            work_dir = tmp_path / 'work'
            out_dir = tmp_path / 'out'
            model_dir.mkdir()
            (model_dir / 'config.json').write_text(json.dumps({'model_type': 'other', 'text_config': {}}))

            for cwd in (ROOT, tmp_path):
                res = subprocess.run(
                    [sys.executable, str(SCRIPT), '--model', str(model_dir), '--work', str(work_dir), '--output', str(out_dir)],
                    cwd=str(cwd), env=env, capture_output=True, text=True,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertNotIn("No module named 'exllamav3'", res.stderr)

            clean_path = [p for p in sys.path if Path(p or '.').resolve() != EXL3_ROOT.resolve()]
            fake_ext = types.ModuleType('exllamav3_ext')
            fake_ext.exl3_mul1_multiplier = lambda: 0x00DCD12D
            saved_mods = {k: sys.modules.get(k) for k in ('exllamav3', 'exllamav3.ext', 'exllamav3_ext', 'inkling2_quantize')}
            try:
                for k in ('exllamav3', 'exllamav3.ext', 'inkling2_quantize'):
                    sys.modules.pop(k, None)
                sys.modules['exllamav3_ext'] = fake_ext
                with mock.patch.object(sys, 'path', clean_path), \
                     mock.patch.object(sys, 'argv', ['inkling2_quantize.py', '--model', str(model_dir), '--work', str(work_dir), '--output', str(out_dir)]):
                    import importlib.util
                    spec = importlib.util.spec_from_file_location('inkling2_quantize', SCRIPT)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    self.assertIn(str(EXL3_ROOT), sys.path)
                    with self.assertRaisesRegex(ValueError, '未対応のループ構造です'):
                        mod.main()
            finally:
                for k, old in saved_mods.items():
                    if old is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = old

    def test_quantize_doc_inkling2_command_needs_no_pythonpath(self):
        doc = (ROOT / 'docs/user/quantize.md').read_text(encoding='utf-8')
        self.assertIn('python tools/quantize/inkling2_quantize.py --model', doc)
        self.assertNotIn('PYTHONPATH=', doc)


if __name__ == '__main__':
    unittest.main()
