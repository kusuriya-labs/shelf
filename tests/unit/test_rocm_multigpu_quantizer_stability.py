"""ROCm マルチGPU EXL3 量子化器の安定化修正と --resume 転送の単体テスト。"""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[2]
EXL3_LIB = ROOT / "tools/quantize/exl3_int8/exllamav3/modules/quant/exl3_lib"
sys.path.insert(0, str(ROOT / "tools/quantize"))

import shelf_quantize


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_exl3_lib_modules():
    cholesky_mod = _load_module_direct("_test_cholesky_fp64", EXL3_LIB / "cholesky_fp64.py")
    # Import quantize.py with a lightweight stub for compiled exllamav3_ext if not built
    exl3_root = str(ROOT / "tools/quantize/exl3_int8")
    if exl3_root not in sys.path:
        sys.path.insert(0, exl3_root)
    inserted_stub = False
    if "exllamav3_ext" not in sys.modules:
        try:
            __import__("exllamav3_ext")
        except ImportError:
            stub = types.ModuleType("exllamav3_ext"); stub.exl3_mul1_multiplier = lambda: 0x00DCD12D; sys.modules["exllamav3_ext"] = stub
            inserted_stub = True
    try:
        from exllamav3.modules.quant.exl3_lib import quantize as qlib
    finally:
        if inserted_stub:
            sys.modules.pop("exllamav3_ext", None)
    return cholesky_mod, qlib


class TestRocmMultiGpuQuantizerStability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cholesky_fp64, cls.qlib = _load_exl3_lib_modules()

    def test_cholesky_fp64_rejects_non_finite_gpu_and_falls_back_to_cpu(self):
        H = torch.eye(16, dtype=torch.float32) * 2.0
        real_cholesky_ex = torch.linalg.cholesky_ex
        calls = []

        def fake_cholesky_ex(mat, check_errors=False):
            calls.append(len(calls))
            if len(calls) == 1:
                bad = torch.full_like(mat, float("nan"))
                return bad, torch.tensor(0, dtype=torch.int32)
            return real_cholesky_ex(mat, check_errors=check_errors)

        with mock.patch.object(torch.linalg, "cholesky_ex", side_effect=fake_cholesky_ex),              mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),              mock.patch.object(torch.version, "hip", None):
            L64, _, stats = self.cholesky_fp64.damped_cholesky_fp64(H, sigma_reg=0.025, max_retries=0)
        self.assertTrue(torch.isfinite(L64).all().item())
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(stats["retries"], 0)

    def test_regularize_raises_on_non_finite_weight(self):
        w = torch.randn(128, 128, dtype=torch.float32)
        w[0, 0] = float("nan")
        su = torch.ones((128, 1), dtype=torch.float32)
        sv = torch.ones((1, 128), dtype=torch.float32)
        qa = {"apply_out_scales": True, "key": "test.nan.weight"}
        with self.assertRaises(RuntimeError) as ctx:
            self.qlib.regularize(w, su, sv, qa, False, None, None, skip_g_scale=True)
        self.assertIn("Non-finite tensor detected in regularize()", str(ctx.exception))
        self.assertIn("test.nan.weight", str(ctx.exception))

    def test_quantize_tiles_multigpu_routes_to_sync_on_rocm(self):
        tiles = torch.zeros((32, 256), dtype=torch.float32)
        qa = {"devices": ["cuda:0", "cuda:1"]}
        sentinel = (torch.zeros_like(tiles), torch.zeros((32, 256), dtype=torch.int16))
        with mock.patch.object(torch.version, "hip", "7.2.0"),              mock.patch.object(self.qlib, "quantize_tiles_multigpu_sync", return_value=sentinel) as sync_fn:
            out = self.qlib.quantize_tiles_multigpu(tiles, qa)
        sync_fn.assert_called_once_with(tiles, qa)
        self.assertIs(out, sentinel)

    def test_weight_stager_disables_side_stream_on_rocm(self):
        with mock.patch.object(torch.version, "hip", "7.2.0"):
            stager = self.qlib._WeightStager(torch.device("cpu"))
        self.assertIsNone(stager.copy_stream)

    def test_shelf_quantize_cli_forwards_resume_flag(self):
        src = (ROOT / "tools/quantize/shelf_quantize.py").read_text(encoding="utf-8")
        self.assertIn("c.add_argument('--resume', action='store_true')", src)
        self.assertIn("if getattr(args, 'resume', False):", src)


if __name__ == "__main__":
    unittest.main()
