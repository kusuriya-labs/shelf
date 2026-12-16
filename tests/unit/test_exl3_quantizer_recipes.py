from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
QUANT_ROOT = ROOT / "tools/quantize"
PKG_ROOT = QUANT_ROOT / "exl3_int8"


def _ensure_import_paths():
    for entry in (str(PKG_ROOT), str(QUANT_ROOT)):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def _install_stubs():
    import importlib

    restores = []
    old_path = list(sys.path)
    for entry in (str(PKG_ROOT), str(QUANT_ROOT)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    if not hasattr(sys.modules.get("exllamav3_ext"), "silu_mul"):
        old_ext = sys.modules.get("exllamav3_ext")

        class _ExtStub(types.ModuleType):
            def __getattr__(self, name):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return lambda *a, **k: None

        stub = _ExtStub("exllamav3_ext")
        stub.__file__ = __file__
        stub.exl3_mul1_multiplier = lambda: 0x00DCD12D
        stub.count_inf_nan = lambda x, out: None
        sys.modules["exllamav3_ext"] = stub
        restores.append(("exllamav3_ext", old_ext))
    for name in ("pydantic", "rich", "rich.progress", "marisa_trie", "llguidance", "PIL", "PIL.Image", "triton", "triton.language"):
        try:
            importlib.import_module(name)
        except Exception:
            old_m = sys.modules.get(name)

            class _ModStub(types.ModuleType):
                def __getattr__(self, attr):
                    if attr.startswith("__") and attr.endswith("__"):
                        raise AttributeError(attr)
                    return lambda *a, **k: (lambda fn: fn) if attr in ("jit", "autotune", "field_validator") else None

            m = _ModStub(name)
            m.__file__ = __file__
            if name == "pydantic":
                m.BaseModel = type("BaseModel", (), {})
                m.ConfigDict = lambda **k: k
                m.Field = lambda *a, **k: None
                m.PydanticUserError = type("PydanticUserError", (Exception,), {})
            elif name == "rich.progress":
                for cls_name in ("Progress", "BarColumn", "TextColumn", "TimeElapsedColumn", "TimeRemainingColumn"):
                    setattr(m, cls_name, type(cls_name, (), {}))
            elif name == "marisa_trie":
                class _Trie:
                    def __init__(self, keys=()):
                        self._keys = list(keys)

                    def keys(self, prefix=""):
                        return [k for k in self._keys if k.startswith(prefix)]

                m.Trie = _Trie
            sys.modules[name] = m
            restores.append((name, old_m))
            if "." in name:
                parent, child = name.split(".", 1)
                if parent in sys.modules:
                    setattr(sys.modules[parent], child, m)
    return restores, old_path


def _restore_stubs(restores, old_path):
    sys.path[:] = old_path
    for name, old in reversed(restores):
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old


class _StubbedTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._previous_package = {
            name: sys.modules.pop(name)
            for name in list(sys.modules)
            if name == "exllamav3" or name.startswith("exllamav3.")
        }
        cls.addClassCleanup(cls._cleanup_stubs)
        cls.addClassCleanup(_restore_stubs, *_install_stubs())

    @classmethod
    def _cleanup_stubs(cls):
        for name in list(sys.modules):
            if name == "exllamav3" or name.startswith("exllamav3."):
                sys.modules.pop(name, None)
        sys.modules.update(cls._previous_package)


def _make_spd_matrix(dim: int, cond: float, seed: int, dtype=torch.float64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn((dim, dim), generator=g, dtype=torch.float64))
    eigs = torch.logspace(0.0, -math.log10(cond), dim, dtype=torch.float64)
    mat = (q * eigs.unsqueeze(0)) @ q.T
    mat = 0.5 * (mat + mat.T)
    return mat.to(dtype=dtype)


def _uniform_step_quantizer(step: float = 0.35):
    def _quant(tiles: torch.Tensor):
        idx = torch.round(tiles / step).clamp(-127, 127)
        return idx * step, idx.to(dtype=torch.short)

    return _quant


def _one_sided_block_ldlq_cpu(
    weight: torch.Tensor,
    L_in: torch.Tensor,
    tile_quantizer,
    block_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    k, n = weight.shape
    tiles_k, tiles_n = k // block_size, n // block_size
    w = weight.to(torch.float32)
    l_in = L_in.to(torch.float32)
    weight_q = torch.zeros_like(w)
    encoded = torch.zeros((tiles_k, tiles_n, block_size * block_size), dtype=torch.short)
    for r in range(tiles_k - 1, -1, -1):
        r0, r1 = r * block_size, (r + 1) * block_size
        comp = torch.zeros((block_size, n), dtype=torch.float32)
        if r1 < k:
            err_below = w[r1:] - weight_q[r1:]
            comp = l_in[r1:, r0:r1].T @ err_below
        rows = w[r0:r1] + comp
        tiles = rows.reshape(block_size, tiles_n, block_size).permute(1, 0, 2).reshape(tiles_n, -1)
        q_tiles, q_idx = tile_quantizer(tiles)
        weight_q[r0:r1] = q_tiles.reshape(tiles_n, block_size, block_size).permute(1, 0, 2).reshape(block_size, n)
        encoded[r] = q_idx
    return weight_q, encoded


class Recipe1Fp64CholeskyTest(_StubbedTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from exllamav3.modules.quant.exl3_lib import cholesky_fp64
        cls.mod = cholesky_fp64

    def test_hinv_onepass_fp64_precision_and_high_condition_number(self):
        H_well = _make_spd_matrix(64, cond=1e3, seed=11, dtype=torch.float64)
        H_inv, L, stats = self.mod.hinv_onepass_fp64(H_well, sigma_reg=0.0, already_damped=True)
        self.assertEqual(stats["retries"], 0)
        self.assertEqual(H_inv.dtype, torch.float64)
        eye = torch.eye(64, dtype=torch.float64)
        resid_well = torch.linalg.norm(H_well @ H_inv - eye, ord="fro").item()
        self.assertLess(resid_well, 1e-11)
        torch.testing.assert_close(H_inv, H_inv.T, atol=0.0, rtol=0.0)
        torch.testing.assert_close(L @ L.T, H_well, atol=1e-12, rtol=1e-12)

        H_mid = _make_spd_matrix(64, cond=1e6, seed=23, dtype=torch.float64)
        H_inv_mid, _, stats_mid = self.mod.hinv_onepass_fp64(
            H_mid, sigma_reg=0.0, already_damped=True, max_cond_sqrt=1e5
        )
        self.assertEqual(stats_mid["retries"], 0)
        resid_fp64 = torch.linalg.norm(H_mid @ H_inv_mid - eye, ord="fro").item()
        L_fp32 = torch.linalg.cholesky(H_mid.to(torch.float32))
        H_inv_fp32 = torch.cholesky_inverse(L_fp32, upper=False).to(torch.float64)
        resid_fp32 = torch.linalg.norm(H_mid @ H_inv_fp32 - eye, ord="fro").item()
        self.assertLess(resid_fp64, 1e-8)
        self.assertLess(resid_fp64 * 1e5, resid_fp32)

        H_ill = _make_spd_matrix(64, cond=1e10, seed=29, dtype=torch.float64)
        H_inv_ill, L_ill, stats_ill = self.mod.hinv_onepass_fp64(
            H_ill, sigma_reg=0.0, already_damped=True, max_cond_sqrt=1e6
        )
        self.assertEqual(stats_ill["retries"], 0)
        resid_ill = torch.linalg.norm(H_ill @ H_inv_ill - eye, ord="fro").item()
        self.assertLess(resid_ill, 1e-4)
        self.assertTrue(torch.isfinite(L_ill).all().item())

        with self.assertRaises(torch.linalg.LinAlgError):
            torch.linalg.cholesky(H_ill.to(torch.float32))

    def test_singular_and_near_singular_guards(self):
        g = torch.Generator().manual_seed(7)
        a = torch.randn((32, 8), generator=g, dtype=torch.float64)
        H_rank_def = a @ a.T
        H_inv, L, stats = self.mod.hinv_onepass_fp64(
            H_rank_def, sigma_reg=0.0, already_damped=True, max_cond_sqrt=1e4
        )
        self.assertGreater(stats["retries"], 0)
        self.assertLessEqual(stats["cond_diag_ratio"], 1e4)
        self.assertTrue(torch.isfinite(H_inv).all().item())
        eye = torch.eye(32, dtype=torch.float64)
        resid = torch.linalg.norm(stats["H_damped"] @ H_inv - eye, ord="fro").item()
        self.assertLess(resid, 1e-10)

        H_nan = torch.eye(16, dtype=torch.float32)
        H_nan[0, 0] = float("nan")
        with self.assertRaises(torch.linalg.LinAlgError):
            self.mod.hinv_onepass_fp64(H_nan)

        H_bad = torch.tensor([[1.0, 200.0], [200.0, 1.0]], dtype=torch.float32)
        with self.assertRaises(torch.linalg.LinAlgError):
            self.mod.damped_cholesky_fp64(H_bad, sigma_reg=0.025, max_retries=5, already_damped=True)

    def test_zero_hessian_precision_paths_and_retry(self):
        from exllamav3.modules.quant.exl3_lib import quantize

        for fp64 in (False, True):
            args = {"fp64_cholesky": fp64, "sigma_reg": 0.0}
            h = torch.zeros(32, 32)
            factor, damped = quantize.block_ldl(h, 16, args, False)
            torch.testing.assert_close(factor, torch.eye(32))
            torch.testing.assert_close(damped, 0.025 * torch.eye(32))
            with self.assertRaises(torch.linalg.LinAlgError):
                quantize.damped_cholesky(torch.full((2, 2), float("inf")), args, None)
        h = torch.diag(torch.tensor([1.0, 1e-18], dtype=torch.float64))
        _, damped, stats = self.mod.damped_cholesky_fp64(h, sigma_reg=0.0, max_cond_sqrt=1e5)
        self.assertEqual(stats["retries"], 1)
        torch.testing.assert_close(damped - h, torch.eye(2, dtype=h.dtype) * 0.0125)
        with self.assertRaises(ValueError):
            self.mod.block_ldl_fp64(torch.eye(17))

    def test_block_ldl_fp64_exact_block_factorization(self):
        H = _make_spd_matrix(64, cond=1e5, seed=101, dtype=torch.float32)
        L_unit, H_damped, stats = self.mod.block_ldl_fp64(
            H, b=16, sigma_reg=0.0, already_damped=True, max_cond_sqrt=1e6
        )
        self.assertEqual(stats["retries"], 0)
        L_chol = torch.linalg.cholesky(H_damped.to(torch.float64))
        D_blocks = torch.zeros_like(L_chol)
        for i in range(4):
            s = slice(i * 16, (i + 1) * 16)
            blk = L_chol[s, s]
            D_blocks[s, s] = blk @ blk.T
            torch.testing.assert_close(
                L_unit[s, s], torch.eye(16, dtype=torch.float32), atol=1e-6, rtol=1e-6
            )
            if i < 3:
                torch.testing.assert_close(
                    L_unit[s, (i + 1) * 16 :], torch.zeros((16, (3 - i) * 16)), atol=0.0, rtol=0.0
                )
        L64 = L_unit.to(torch.float64)
        recon = L64 @ D_blocks @ L64.T
        rel_err = (torch.linalg.norm(recon - H_damped.to(torch.float64)) / torch.linalg.norm(H_damped.to(torch.float64))).item()
        self.assertLess(rel_err, 1e-6)


class Recipe2SvhRefitTest(_StubbedTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from exllamav3.modules.quant.exl3_lib import scale_refit
        cls.mod = scale_refit

    def test_svh_refit_monotone_improvement_and_fp16_safety(self):
        for seed in range(10):
            g = torch.Generator().manual_seed(200 + seed)
            k, n = 128, 128
            H_in = _make_spd_matrix(k, cond=500.0, seed=300 + seed, dtype=torch.float32)
            sv_init = (torch.randn((1, n), generator=g) * 0.2 + 1.0).to(torch.float32)
            sv_init[0, 0] = 0.0
            W = torch.randn((k, n), generator=g, dtype=torch.float32)
            W[:, 0] = 0.0
            drift = (torch.rand((1, n), generator=g) * 0.35 + 0.82)
            Q_base = (W / sv_init.clamp_min(1e-6)) * drift + torch.randn((k, n), generator=g) * 0.15
            Q_base[:, 0] = 0.0

            loss_before = self.mod.hessian_weighted_mse(W, Q_base, sv_init.half().float(), H_in=H_in)
            sv_refit, stats = self.mod.refit_svh_hessian(W, Q_base, sv_init, H_in=H_in, fp16_round=True)
            loss_after = self.mod.hessian_weighted_mse(W, Q_base, sv_refit.half().float(), H_in=H_in)

            self.assertLessEqual(loss_after, loss_before + 1e-10)
            self.assertLess(loss_after, loss_before * 0.99)
            self.assertEqual(sv_refit[0, 0].item(), 0.0)
            self.assertGreater(stats["channels_updated"], 0)
            self.assertGreater(stats["rel_improvement"], 0.01)

    def test_svh_refit_from_regularized_matches_original_space_exactly(self):
        g = torch.Generator().manual_seed(777)
        k, n = 128, 128
        H_orig = _make_spd_matrix(k, cond=200.0, seed=778, dtype=torch.float32)
        W_orig = torch.randn((k, n), generator=g, dtype=torch.float32)
        sigma_u = (torch.randint(0, 2, (k, 1), generator=g).float() * 2.0 - 1.0)
        su = sigma_u * (torch.rand((k, 1), generator=g) * 0.5 + 0.75)
        sv = (torch.randint(0, 2, (1, n), generator=g).float() * 2.0 - 1.0) * (torch.rand((1, n), generator=g) * 0.5 + 0.75)

        H_rot = H_orig * sigma_u.T
        H_rot = self.mod._apply_block_had_r(H_rot, 128)
        H_rot = H_rot * sigma_u
        H_rot = self.mod._apply_block_had_l(H_rot, 128)

        W_r = W_orig / sv
        W_r = self.mod._apply_block_had_r(W_r, 128)
        W_r = W_r / su
        W_r = self.mod._apply_block_had_l(W_r, 128)

        W_q = W_r * 0.92 + torch.randn((k, n), generator=g) * 0.12
        Q_base = self.mod.reconstruct_unscaled_columns(W_q, su, had_k=128, had_n=128)

        sv_direct, _ = self.mod.refit_svh_hessian(W_orig, Q_base, sv, H_in=H_orig, fp16_round=False)
        sv_reg, _ = self.mod.refit_svh_from_regularized(
            W_r, W_q, su, sv, H_rot, sigma_u, fp16_round=False
        )
        torch.testing.assert_close(sv_reg, sv_direct, atol=1e-4, rtol=1e-4)

    def test_refit_uses_serialized_input_scales_and_handles_extremes(self):
        q = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 0.0, 1.0, 0.0]])
        s = torch.tensor([[-1.0, 2.0, 1e-12, 1e8]])
        w = q * torch.tensor([[-2.0, 3.0, 0.0, 60000.0]])
        for h_out in (None, torch.eye(4)):
            out, stats = self.mod.refit_svh_hessian(w, q, s, H_out=h_out)
            self.assertTrue(torch.isfinite(out.half()).all())
            self.assertEqual(out[0, 1], 2.0)
            self.assertEqual(out[0, 2], 0.0)
            self.assertLess(out[0, 0], 0.0)
            self.assertLessEqual(stats["delta_loss"], 0.0)

        g = torch.Generator().manual_seed(21)
        q = torch.randn(16, 1040, generator=g)
        su = torch.linspace(-1.2, 1.2, 16).view(-1, 1)
        sv = torch.linspace(-1.3, 1.3, 1040).view(1, -1)
        w = q * 1.023
        orig = self.mod.reconstruct_unscaled_columns(w, su, 16, 16) * sv
        base = self.mod.reconstruct_unscaled_columns(q, su.half(), 16, 16)
        direct, _ = self.mod.refit_svh_hessian(orig, base, sv)
        actual, stats = self.mod.refit_svh_from_regularized(w, q, su, sv, None, None, had_k=16, had_n=16)
        self.assertTrue(torch.equal(actual, direct))
        self.assertEqual(stats["total_channels"], 1040)

    def test_svh_refit_twosided_and_fallback_monotone(self):
        g = torch.Generator().manual_seed(901)
        k, n = 64, 64
        H_in = _make_spd_matrix(k, cond=100.0, seed=902, dtype=torch.float32)
        H_out = _make_spd_matrix(n, cond=100.0, seed=903, dtype=torch.float32)
        sv_init = (torch.rand((1, n), generator=g) * 0.4 + 0.8)
        W = torch.randn((k, n), generator=g, dtype=torch.float32)
        Q_base = (W / sv_init) * 1.15 + torch.randn((k, n), generator=g) * 0.1

        loss_before = self.mod.hessian_weighted_mse(W, Q_base, sv_init.half().float(), H_in=H_in, H_out=H_out)
        sv_refit, stats = self.mod.refit_svh_hessian(W, Q_base, sv_init, H_in=H_in, H_out=H_out, fp16_round=True)
        loss_after = self.mod.hessian_weighted_mse(W, Q_base, sv_refit.half().float(), H_in=H_in, H_out=H_out)
        self.assertLess(loss_after, loss_before)
        self.assertGreater(stats["rel_improvement"], 0.01)

        fb_before = self.mod.hessian_weighted_mse(W, Q_base, sv_init.half().float(), H_in=None)
        sv_fb, _ = self.mod.refit_svh_hessian(W, Q_base, sv_init, H_in=None, fp16_round=True)
        fb_after = self.mod.hessian_weighted_mse(W, Q_base, sv_fb.half().float(), H_in=None)
        self.assertLess(fb_after, fb_before)


class Recipe3TwoSidedLdlqTest(_StubbedTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from exllamav3.modules.quant.exl3_lib import cholesky_fp64, scale_refit, twosided
        cls.chol = cholesky_fp64
        cls.refit = scale_refit
        cls.mod = twosided

    def test_identity_h_out_matches_one_sided_ldlq_exactly(self):
        g = torch.Generator().manual_seed(404)
        k, n = 64, 64
        W = torch.randn((k, n), generator=g, dtype=torch.float32)
        H_in = _make_spd_matrix(k, cond=200.0, seed=405, dtype=torch.float32)
        L_in, _, _ = self.chol.block_ldl_fp64(H_in, b=16, sigma_reg=0.0, already_damped=True)
        L_out = torch.eye(n, dtype=torch.float32)
        quant = _uniform_step_quantizer(0.4)

        q1, idx1 = _one_sided_block_ldlq_cpu(W, L_in, quant, block_size=16)
        q2, idx2 = self.mod.ldlq_twosided(W, L_in, L_out, quant, block_size=16)
        torch.testing.assert_close(q2, q1, atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.equal(idx2, idx1))

    def test_twosided_ldlq_reduces_output_space_error_vs_one_sided_and_rtn(self):
        g = torch.Generator().manual_seed(512)
        k, n = 128, 128
        W = torch.randn((k, n), generator=g, dtype=torch.float32)

        def _correlated_psd(dim: int, seed: int) -> torch.Tensor:
            gg = torch.Generator().manual_seed(seed)
            low_rank = torch.randn((dim, 8), generator=gg, dtype=torch.float64)
            mat = (low_rank @ low_rank.T) / 8.0 + 0.01 * torch.eye(dim, dtype=torch.float64)
            return mat.to(torch.float32)

        H_in = _correlated_psd(k, 513)
        H_out = _correlated_psd(n, 514)

        L_in, _, _ = self.chol.block_ldl_fp64(H_in, b=16, sigma_reg=0.0, already_damped=True)
        L_out, _, _ = self.chol.block_ldl_fp64(H_out, b=16, sigma_reg=0.0, already_damped=True)
        quant = _uniform_step_quantizer(0.45)

        q_rtn, _ = quant(W.reshape(-1, 256))
        q_rtn = q_rtn.reshape(k, n)
        q_1s, _ = _one_sided_block_ldlq_cpu(W, L_in, quant, block_size=16)
        q_2s, _ = self.mod.ldlq_twosided(W, L_in, L_out, quant, block_size=16)

        err_rtn = self.mod.twosided_objective(W - q_rtn, H_in, H_out)
        err_1s = self.mod.twosided_objective(W - q_1s, H_in, H_out)
        err_2s = self.mod.twosided_objective(W - q_2s, H_in, H_out)

        self.assertLess(err_2s, err_1s * 0.70)
        self.assertLess(err_2s, err_rtn * 0.50)

    def test_rectangular_wavefront_matches_explicit_block_feedback(self):
        g = torch.Generator().manual_seed(231)
        for k, n in ((16, 48), (64, 16), (48, 32)):
            w = torch.randn(k, n, generator=g)
            l_in, _, _ = self.chol.block_ldl_fp64(_make_spd_matrix(k, 9, 22).float())
            l_out, _, _ = self.chol.block_ldl_fp64(_make_spd_matrix(n, 7, 23).float())
            perm = torch.randperm(256, generator=g)
            quant = _uniform_step_quantizer()
            actual, encoded = self.mod.ldlq_twosided(w, l_in, l_out, quant, perm=perm, perm_i=perm.argsort())
            expected = torch.zeros_like(w)
            e = torch.zeros_like(w)
            for i in range(k - 16, -1, -16):
                for j in range(n - 16, -1, -16):
                    r, c = slice(i, i + 16), slice(j, j + 16)
                    target = w[r, c] + l_in[:, r].T @ e @ l_out[:, c]
                    tile, idx = quant(target.flatten()[perm])
                    expected[r, c] = tile[perm.argsort()].reshape(16, 16)
                    e[r, c] = w[r, c] - expected[r, c]
                    self.assertTrue(torch.equal(idx, encoded[i // 16, j // 16]))
            torch.testing.assert_close(actual, expected)
        with self.assertRaises(ValueError):
            self.mod.ldlq_twosided(w[:, :-1], l_in, l_out, quant)
        with self.assertRaises(ValueError):
            self.mod.ldlq_twosided(w, l_in, l_out, quant, block_size=0)

    def test_conversion_keeps_tile_layout_and_zero_output_damping(self):
        from exllamav3.conversion.convert_model import make_quant_args
        from exllamav3.modules.quant.exl3_lib import quantize

        args = dict(apply_out_scales=True, work_dir=".", codebook="mul1", h_out_sigma_reg=0.0)
        qa = make_quant_args(args, 1, 3.5, ["cpu"], h_out=torch.eye(128))
        self.assertEqual(qa["h_out_sigma_reg"], 0.)
        self.assertTrue(qa["half_bit"])
        w = torch.randn(128, 128, generator=torch.Generator().manual_seed(27))
        data = dict(H=torch.eye(128), count=1, finalized=False)
        with mock.patch.object(quantize, "g_scale_gss", return_value=(1., None)), \
             mock.patch.object(quantize, "get_quant_stream"), \
             mock.patch.object(torch.cuda, "stream"), mock.patch.object(torch.cuda, "synchronize"), \
             mock.patch.object(quantize, "quantize_tiles_multigpu", side_effect=lambda x, _: _uniform_step_quantizer()(x)), \
             mock.patch.object(quantize.ext, "pack_trellis") as pack:
            _, _, tensors = quantize.quantize_exl3(w, data, qa, False, None, False)
        self.assertEqual(set(tensors), {"suh", "svh", "trellis", "mul1"})
        self.assertEqual(tensors["trellis"].shape, (8, 8, 56))
        self.assertEqual(pack.call_args.args[1].shape, (8, 8, 256))
        self.assertEqual(tensors["svh"].dtype, torch.float16)
        self.assertLessEqual(qa["svh_refit_stats"]["delta_loss"], 0.)

    def test_shared_padding_and_shape_validation(self):
        keys = ["model.layers.2.mlp.experts.0.down_proj", "model.layers.2.self_attn.o_proj"]
        linears = [types.SimpleNamespace(key=key, out_features=128, out_features_unpadded=96) for key in keys]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "h.safetensors"
            self.mod.save_h_out_map({"layer.2": torch.eye(96)}, path)
            mats = self.mod.load_h_out_for_linears(path, linears, "down_and_dense_out")
            self.assertIs(mats[keys[0]], mats[keys[1]])
            torch.testing.assert_close(mats[keys[0]], torch.eye(128))
            linears[0].out_features_unpadded = 111
            with self.assertRaises(ValueError):
                self.mod.load_h_out_for_linears(path, linears, "down")
        acc = self.mod.OutputHessianAccumulator(8)
        self.assertEqual(acc.update(torch.ones(3, 8), torch.zeros(3)), 0)
        torch.testing.assert_close(acc.finalize(), torch.eye(8))

    def test_h_out_accumulator_io_and_shared_resolution(self):
        acc = self.mod.OutputHessianAccumulator(dim=32)
        g = torch.Generator().manual_seed(601)
        grads = torch.randn((10, 32), generator=g, dtype=torch.float32)
        grads[0, 0] = float("nan")
        mask = torch.tensor([1, 0, 1, 1, 0, 1, 1, 0, 1, 1], dtype=torch.bool)
        used = acc.update(grads, mask=mask)
        self.assertEqual(used, 6)
        H_out = acc.finalize(dtype=torch.float32)
        self.assertEqual(H_out.shape, (32, 32))
        torch.testing.assert_close(H_out, H_out.T, atol=1e-7, rtol=1e-7)
        valid_g = grads[torch.tensor([False, False, True, True, False, True, True, False, True, True])].double()
        expected = ((valid_g.T @ valid_g) / 6.0).float()
        torch.testing.assert_close(H_out, expected, atol=1e-6, rtol=1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "h_out.safetensors"
            self.mod.save_h_out_map({"model.language_model.layers.2": H_out}, path)
            loaded = self.mod.load_h_out_map(path)
            self.assertIn("model.language_model.layers.2", loaded)
            r_down = self.mod.resolve_h_out_for_key(
                loaded, "model.language_model.layers.2.mlp.experts.7.down_proj", 32
            )
            r_o = self.mod.resolve_h_out_for_key(
                loaded, "model.language_model.layers.2.self_attn.o_proj", 32
            )
            r_gate = self.mod.resolve_h_out_for_key(
                loaded, "model.language_model.layers.2.mlp.experts.7.gate_proj", 32
            )
            r_padded = self.mod.resolve_h_out_for_key(
                loaded, "model.language_model.layers.2.mlp.experts.7.down_proj", 64
            )
            self.assertIsNotNone(r_down)
            self.assertIsNotNone(r_o)
            self.assertIsNone(r_gate)
            self.assertEqual(r_padded.shape, (64, 64))
            torch.testing.assert_close(r_down, H_out)


class Recipe4CalibrationPreprocessingTest(_StubbedTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from exllamav3.conversion import calibration_data
        from exllamav3.modules.linear import Linear
        cls.cal = calibration_data
        cls.Linear = Linear

    def _make_mock_tokenizer(self, pad_token_id=0):
        def encode(text, add_bos=False, add_eos=False):
            ids = [10 + (ord(c) % 200) for c in text]
            if add_bos:
                ids = [1] + ids
            if add_eos:
                ids = ids + [2]
            return torch.tensor([ids], dtype=torch.long)

        return types.SimpleNamespace(
            encode=encode,
            pad_token_id=pad_token_id,
            eos_token_id=2,
            actual_vocab_size=512,
        )

    def test_single_doc_packing_never_mixes_documents_and_tracks_masks(self):
        tok = self._make_mock_tokenizer(pad_token_id=0)
        docs = ["AAA", "BBBBBBBBBB", "CC"]
        rows, masks, doc_ids = self.cal.pack_single_doc(docs, rows=4, columns=8, tokenizer=tok)
        self.assertEqual(len(rows), 4)
        self.assertEqual(doc_ids, [0, 1, 1, 2])
        self.assertEqual(int(masks[0].sum().item()), 5)
        self.assertTrue((rows[0][0, 5:] == 0).all().item())
        self.assertFalse(masks[0][0, 5:].any().item())
        self.assertEqual(int(masks[1].sum().item()), 8)
        self.assertEqual(int(masks[2].sum().item()), 4)
        self.assertTrue((rows[2][0, 4:] == 0).all().item())
        self.assertEqual(int(masks[3].sum().item()), 4)
        self.assertEqual(set(rows[0][0, 1:4].tolist()), {10 + (ord("A") % 200)})
        self.assertEqual(set(rows[3][0, 1:3].tolist()), {10 + (ord("C") % 200)})

    def test_assistant_only_mask_chat_and_delimiters(self):
        tok = self._make_mock_tokenizer(pad_token_id=0)
        rec = {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "WORLD!"},
            ]
        }
        ids, kmask = self.cal.tokenize_conversation_record(rec, tok)
        self.assertEqual(ids.shape, kmask.shape)
        self.assertEqual(int(kmask.sum().item()), len("WORLD!"))
        self.assertFalse(kmask[0, :-len("WORLD!")].any().item())
        self.assertTrue(kmask[0, -len("WORLD!"):].all().item())

        seq = torch.tensor([[5, 6, 90, 91, 11, 12, 13, 92, 7, 8, 90, 91, 21, 92]], dtype=torch.long)
        dmask = self.cal.build_assistant_mask_from_delimiters(seq, start_tokens=[90, 91], end_tokens=[92])
        expected = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0]], dtype=torch.bool)
        self.assertTrue(torch.equal(dmask, expected))

    def test_self_calib_mixing_ratio_reproducibility_and_kl_mask_file(self):
        tok = self._make_mock_tokenizer(pad_token_id=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self_path = root / "self.jsonl"
            records = [
                {"prompt": "Question 1: ", "response": "Answer one."},
                {"prompt": "Question 2: ", "response": "Answer two."},
                {"prompt": "Question 3: ", "response": "Answer three."},
            ]
            self_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf8")

            args = {
                "cal_rows": 10,
                "cal_cols": 32,
                "pack_mode": "single-doc",
                "assistant_only": True,
                "self_calib": str(self_path),
                "self_calib_ratio": 0.3,
            }
            b1 = self.cal.get_calibration_bundle(args, tok)
            b2 = self.cal.get_calibration_bundle(args, tok)
            self.assertEqual(len(b1.rows), 10)
            self.assertEqual(b1.sources.count("self_calib"), 3)
            self.assertEqual(b1.sources.count("base"), 7)
            for r1, r2, k1, k2 in zip(b1.rows, b2.rows, b1.kl_masks, b2.kl_masks):
                self.assertTrue(torch.equal(r1, r2))
                self.assertTrue(torch.equal(k1, k2))
            for src, am, km in zip(b1.sources, b1.attention_masks, b1.kl_masks):
                self.assertTrue(((~am) & km).sum().item() == 0)
                if src == "self_calib":
                    self.assertGreater(int(km.sum().item()), 0)
                    self.assertLess(int(km.sum().item()), int(am.sum().item()))

            mask_file = root / "kl_mask.safetensors"
            ext_mask = torch.zeros((10, 32), dtype=torch.uint8)
            ext_mask[:, :4] = 1
            save_file({"kl_mask": ext_mask}, str(mask_file))
            args_m = dict(args, kl_mask=str(mask_file))
            bm = self.cal.get_calibration_bundle(args_m, tok)
            for src, km, am, prior in zip(bm.sources, bm.kl_masks, bm.attention_masks, b1.kl_masks):
                expected = prior if src == "self_calib" else am
                self.assertTrue(torch.equal(km, (ext_mask[0:1] != 0) & expected))

    def test_routed_masks_and_heat_use_original_token_positions(self):
        from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

        def projection(key):
            linear = self.Linear(None, key, 2, 2, qmap=key, pad_to=2)
            linear.device = torch.device("cpu")
            def forward(x, params):
                if "capture" in params:
                    linear.capture_H(x, params)
                return x.float().clone()
            linear.forward = forward
            return linear

        selected = torch.tensor([[1], [0], [0], [1]])
        mlp = types.SimpleNamespace(
            alt_residual_channel=False, hidden_size=2, expert_size=2,
            router_pre_norm=None, routing_gate=True, routed_pre_norm=None, latent_in=None,
            routing_fn=lambda *args: (selected, torch.ones_like(selected, dtype=torch.float32)),
            routing_cfg=None, routing_device=None, intermediate_size=2, num_local_experts=2,
            num_experts=2, routed_down_calibration=True, ups=[projection("input")] * 2,
            downs=[projection("a.down_proj"), projection("b.down_proj")],
            gated=False, gateless_act=lambda x: x, latent_out=None, tp_reduce=False,
            routed_post_norm=None, shared_experts=None,
        )
        x = torch.tensor([[1., 2.], [7., 3.], [4., 1.], [5., 1.]])
        cap, heat = {}, {}
        BlockSparseMLP.forward(mlp, x.half(), dict(capture=cap, expert_heat_counts=heat,
                                                    token_mask=torch.tensor([0.5, 0., 1., 0.])))
        torch.testing.assert_close(heat[("a", "b")], torch.tensor([1., 0.5]))
        torch.testing.assert_close(cap["a.down_proj"]["H"], x[2:3].T @ x[2:3])
        torch.testing.assert_close(cap["b.down_proj"]["H"], 0.5 * x[:1].T @ x[:1])

    def test_weighted_response_masks_checkpoint_roundtrip(self):
        from exllamav3.conversion import convert_model as convert, low_disk

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ckpt").mkdir()
            source = root / "source.jsonl"
            source.write_text('{"prompt":"p","response":"r"}\n', encoding="utf8")
            external = root / "mask.pt"
            torch.save(torch.full((2, 8), 0.25), external)
            args = dict(work_dir=tmp, cal_rows=2, cal_cols=8, self_calib=str(source),
                        self_calib_ratio=1.0, pack_mode="single-doc", assistant_only=True, kl_mask=str(external))
            tok = self._make_mock_tokenizer()
            ids, _, masks = convert.prepare_state_with_masks(args, {"next_module_idx": 0}, None, None, tok)
            torch.testing.assert_close(masks[0], torch.tensor([[0., 0., .25, .25, 0., 0., 0., 0.]]))
            model = types.SimpleNamespace(modules=[types.SimpleNamespace(key="layer")])
            job = {"next_module_idx": 1}
            for _ in range(2):
                low_disk.save_checkpoint(args, job, ids, ids, convert.save_dict, convert.save_tensor, token_masks=masks)
                _, _, restored = convert.prepare_state_with_masks(args, job, None, model, tok)
                torch.testing.assert_close(masks, restored)
            all_tokens = self.cal.get_calibration_bundle(dict(args, assistant_only=False), tok)
            self.assertEqual(float(all_tokens.kl_masks[0].sum()), 1.0)
            for invalid in (0., -1., float("nan")):
                torch.save(torch.full((2, 8), invalid), external)
                with self.assertRaises(ValueError):
                    self.cal.get_calibration_bundle(args, tok)

    def test_capture_H_respects_token_mask_exact_exclusion(self):
        lin = self.Linear(None, "model.layers.0.mlp.down_proj", 16, 16, qmap="layer0.down", pad_to=16)
        lin.device = torch.device("cpu")
        g = torch.Generator().manual_seed(808)
        x = torch.randn((1, 8, 16), generator=g, dtype=torch.float32)
        x[0, :3, :] = 100.0
        mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 0]], dtype=torch.bool)

        empty = {}
        lin.capture_H(x, {"capture": empty, "token_mask": torch.zeros(8)})
        self.assertEqual(empty["layer0.down"]["count"], 0)
        with self.assertRaises(ValueError):
            lin.capture_H(x, {"capture": {}, "token_mask": torch.ones(7)})
        cap_masked = {}
        lin.capture_H(x, {"capture": cap_masked, "token_mask": mask})
        cap_direct = {}
        lin.capture_H(x[:, 3:7, :], {"capture": cap_direct})

        self.assertEqual(cap_masked["layer0.down"]["count"], 4)
        torch.testing.assert_close(
            cap_masked["layer0.down"]["H"], cap_direct["layer0.down"]["H"], atol=1e-5, rtol=1e-5
        )


class Recipe5SensitivityAndAllocatorTest(_StubbedTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from exllamav3.conversion import allocation, sensitivity_alloc
        cls.sa = sensitivity_alloc
        cls.alloc = allocation

    def test_fp32_kl_divergence_and_assistant_masking(self):
        g = torch.Generator().manual_seed(910)
        ref = torch.randn((2, 6, 32), generator=g, dtype=torch.float32)
        self.assertAlmostEqual(self.sa.kl_divergence_fp32(ref, ref), 0.0, places=12)

        cand = ref.clone()
        cand[:, :3, :] = ref[:, :3, :] + 10.0 * torch.randn((2, 3, 32), generator=g)
        cand[:, 3:, :] = ref[:, 3:, :] + 0.05 * torch.randn((2, 3, 32), generator=g)
        mask_asst = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]], dtype=torch.bool)

        kl_all = self.sa.kl_divergence_fp32(ref, cand)
        kl_asst = self.sa.kl_divergence_fp32(ref, cand, mask=mask_asst)
        kl_direct = self.sa.kl_divergence_fp32(ref[:, 3:, :], cand[:, 3:, :])
        self.assertGreater(kl_all, kl_asst * 10.0)
        self.assertAlmostEqual(kl_asst, kl_direct, places=10)

    def test_invalid_kl_and_budget_boundaries(self):
        logits = torch.ones(3, 16)
        for mask in (torch.zeros(3), torch.full((3,), -1.), torch.full((3,), float("nan"))):
            with self.assertRaises(ValueError):
                self.sa.kl_divergence_fp32(logits, logits, mask)
        with self.assertRaises(ValueError):
            self.sa.kl_divergence_fp32(logits[:0], logits[:0])
        specs = [self.sa.AllocTarget("a", 7, 2.), self.sa.AllocTarget("b", 19, 3.)]
        for budget in (2., 8.):
            result = self.sa.solve_optimal_bit_allocation(specs, budget)
            self.assertEqual(result.achieved_bpw, budget)
        for budget in (0., 1.9999, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.sa.solve_optimal_bit_allocation(specs, budget)
        for rates in ((), (2., 3.)):
            with self.assertRaises(ValueError):
                self.alloc.allocate_sensitivity_rates({"a": self.alloc.QTarget(16, 4, 4, 0)}, {}, 4., allowed_rates=rates)

    def test_strategy_respects_protected_budget_and_auxiliary_head(self):
        from exllamav3.modules.linear import Linear
        dense = "model.layers.0.self_attn.o_proj"
        expert = "model.layers.0.mlp.experts.0.down_proj"
        layers = [Linear(None, key, 128, 128, qmap=key) for key in (dense, expert)]
        layers.append(Linear(None, "lm_head", 128, 128, qmap="head", qbits_key="head_bits"))
        model = types.SimpleNamespace(modules=layers)
        for mode in (dict(sensitivity_map={expert: 1.}), dict(alloc_mode="optimal", online_heat=True)):
            with self.assertRaises(ValueError):
                self.alloc.create_q_strategy(model, None, None, 4, 16, 4, False, dense_w8=True, **mode)
            strategy, avg = self.alloc.create_q_strategy(model, None, None, 5, 16, 4, False, dense_w8=True, **mode)
            self.assertEqual(strategy, {dense: 8, expert: 2, "lm_head": 16})
            self.assertEqual(avg, 5.)

    def test_two_point_sensitivity_cancels_arbitrary_constant_floor(self):
        true_s = {"e0": 0.4, "e1": 3.2, "e2": 15.0}
        mse_p = self.sa.DEFAULT_MUL24_MSE[3.0]
        mse_b = self.sa.DEFAULT_MUL24_MSE[4.0]

        for floor in (0.0, 0.04, 0.75, 5.0):
            measured = self.sa.measure_two_point_sensitivities(
                lambda k, r, fl=floor: fl + true_s[k] * self.sa.DEFAULT_MUL24_MSE[r],
                list(true_s.keys()),
                probe_bpw=3.0,
                base_bpw=4.0,
            )
            for k, expected in true_s.items():
                self.assertAlmostEqual(measured[k]["sensitivity"], expected, places=10)
                self.assertAlmostEqual(
                    measured[k]["kl_probe"] - measured[k]["kl_base"],
                    expected * (mse_p - mse_b),
                    places=10,
                )

        wins = self.sa.winsorize_sensitivities({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "spike": 1000.0}, upper_quantile=0.75)
        self.assertLess(wins["spike"], 10.0)
        self.assertEqual(wins["a"], 1.0)

    def test_optimal_allocator_matches_bruteforce_optimum_and_beats_uniform(self):
        rates = (2.0, 3.0, 4.0, 5.0, 6.0)
        specs = [
            self.sa.AllocTarget("t0", numel=100, sensitivity=0.2, allowed_rates=rates),
            self.sa.AllocTarget("t1", numel=100, sensitivity=1.0, allowed_rates=rates),
            self.sa.AllocTarget("t2", numel=100, sensitivity=4.0, allowed_rates=rates),
            self.sa.AllocTarget("t3", numel=100, sensitivity=12.0, allowed_rates=rates),
            self.sa.AllocTarget("t4", numel=100, sensitivity=40.0, allowed_rates=rates),
        ]
        target_bpw = 3.6
        res = self.sa.solve_optimal_bit_allocation(specs, target_bpw, strict_budget=True)
        self.assertLessEqual(res.achieved_bpw, target_bpw + 1e-9)
        self.assertLess(res.expected_kl, res.uniform_baseline_kl * 0.45)

        best_kl = math.inf
        max_bits = target_bpw * 500 + 1e-9
        for combo in itertools.product(rates, repeat=len(specs)):
            bits = sum(100 * r for r in combo)
            if bits <= max_bits:
                kl = sum(sp.sensitivity * self.sa.DEFAULT_MUL24_MSE[r] for sp, r in zip(specs, combo))
                if kl < best_kl:
                    best_kl = kl
        self.assertAlmostEqual(res.expected_kl, best_kl, places=12)

        res_rev = self.sa.solve_optimal_bit_allocation(list(reversed(specs)), target_bpw, strict_budget=True)
        self.assertEqual(res.rates, res_rev.rates)
        self.assertAlmostEqual(res.expected_kl, res_rev.expected_kl, places=12)

        with self.assertRaises(ValueError):
            self.sa.solve_optimal_bit_allocation(specs, 1.5, strict_budget=True)

    def test_sensitivity_file_loading_and_dense_w8_strategy(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sens.json"
            payload = {
                "probe_bpw": 3.0,
                "base_bpw": 4.0,
                "tensors": {
                    "model.layers.0.mlp.experts.0": {"kl_probe": 0.12 + 0.0215 * 0.5, "kl_base": 0.12 + 0.0054 * 0.5},
                    "model.layers.0.mlp.experts.1": {"kl_probe": 0.12 + 0.0215 * 20.0, "kl_base": 0.12 + 0.0054 * 20.0},
                },
            }
            p.write_text(json.dumps(payload), encoding="utf8")
            sens = self.sa.load_sensitivity_file(p)
            self.assertAlmostEqual(sens["model.layers.0.mlp.experts.0"], 0.5, places=9)
            self.assertAlmostEqual(sens["model.layers.0.mlp.experts.1"], 20.0, places=9)

        targets = {
            "model.layers.0.mlp.experts.0.down_proj": self.alloc.QTarget(1024, 3.5, 0, 0),
            "model.layers.0.mlp.experts.1.down_proj": self.alloc.QTarget(1024, 3.5, 0, 0),
            "model.layers.0.self_attn.o_proj": self.alloc.QTarget(1024, 8, 0, 0),
        }
        res = self.alloc.allocate_sensitivity_rates(
            targets,
            sens,
            target_avg_bpw=5.0,
            locked_keys={"model.layers.0.self_attn.o_proj"},
            strict_budget=True,
        )
        self.assertEqual(targets["model.layers.0.self_attn.o_proj"].target_bpw, 8)
        self.assertGreater(
            targets["model.layers.0.mlp.experts.1.down_proj"].target_bpw,
            targets["model.layers.0.mlp.experts.0.down_proj"].target_bpw,
        )
        self.assertLessEqual(res.achieved_bpw, 5.0 + 1e-9)

        self.assertTrue(self.alloc.is_dense_trunk_key("model.layers.0.self_attn.q_proj"))
        self.assertTrue(self.alloc.is_dense_trunk_key("model.layers.0.linear_attn.in_proj_qkv"))
        self.assertTrue(self.alloc.is_dense_trunk_key("model.layers.0.mlp.shared_expert.down_proj"))
        self.assertFalse(self.alloc.is_dense_trunk_key("model.layers.0.mlp.experts.0.down_proj"))
        self.assertFalse(self.alloc.is_dense_trunk_key("model.layers.0.self_attn.indexer.index_qk_proj"))


class RecipeCliForwardingAndValidationTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, sys, "path", list(sys.path))
        _ensure_import_paths()
        with mock.patch.dict(sys.modules, {"embed_int8_w32": mock.Mock()}):
            import shelf_quantize as cli
        self.cli = cli

    def test_all_five_recipes_cli_forwarding_and_report_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, work_dir, out_dir = root / "m", root / "w", root / "o"
            for d in (model_dir, work_dir, out_dir):
                d.mkdir()
            h_out_file = root / "h_out.safetensors"
            save_file({"layer.0": torch.eye(16, dtype=torch.float32)}, str(h_out_file))
            self_calib_file = root / "self.jsonl"
            self_calib_file.write_text('{"prompt":"p","response":"r"}\n', encoding="utf8")
            kl_mask_file = root / "mask.safetensors"
            save_file({"kl_mask": torch.ones((4, 8), dtype=torch.uint8)}, str(kl_mask_file))
            sens_file = root / "sens.json"
            sens_file.write_text('{"model.layers.0.mlp.experts.0": 1.0}\n', encoding="utf8")

            torch_mock = mock.Mock()
            torch_mock.__version__ = "2.12.0"
            torch_mock.version.cuda = None
            torch_mock.version.hip = "10.2"
            torch_mock.cuda.device_count.return_value = 1

            recorded = []

            def fake_run(*a, **kw):
                cmd = [str(x) for x in a]
                recorded.append(cmd)
                if len(cmd) >= 5 and cmd[1].endswith("ngram_quantize.py"):
                    Path(cmd[4]).mkdir(parents=True, exist_ok=True)

            with mock.patch.dict(sys.modules, {"torch": torch_mock}), \
                 mock.patch.object(self.cli, "resolve_backend", return_value="rocm"), \
                 mock.patch.object(self.cli, "verify_extension", return_value={"ok": True}), \
                 mock.patch.object(self.cli, "run", side_effect=fake_run), \
                 mock.patch.object(self.cli, "normalize_gdn_weights"), \
                 mock.patch.object(self.cli, "quantize_embed_dir"), \
                 mock.patch.object(sys, "argv", [
                     "shelf_quantize.py", "convert",
                     "--model", str(model_dir), "--work", str(work_dir), "--output", str(out_dir),
                     "--bpw", "3.5",
                     "--cholesky-precision", "fp32",
                     "--no-svh-refit",
                     "--h-out", str(h_out_file),
                     "--two-sided-targets", "down",
                     "--h-out-sigma-reg", "0.01",
                     "--pack-mode", "single-doc",
                     "--assistant-only",
                     "--kl-mask", str(kl_mask_file),
                     "--self-calib", str(self_calib_file),
                     "--self-calib-ratio", "0.4",
                     "--sensitivity-file", str(sens_file),
                     "--alloc-mode", "optimal",
                     "--dense-head-w8",
                     "--ple-q8",
                 ]):
                self.cli.main()

            convert_cmd = recorded[0]
            self.assertIn("--cholesky-precision", convert_cmd)
            self.assertEqual(convert_cmd[convert_cmd.index("--cholesky-precision") + 1], "fp32")
            self.assertIn("--no-svh-refit", convert_cmd)
            self.assertIn("--h-out", convert_cmd)
            self.assertIn("--two-sided-targets", convert_cmd)
            self.assertEqual(convert_cmd[convert_cmd.index("--two-sided-targets") + 1], "down")
            self.assertIn("--h-out-sigma-reg", convert_cmd)
            self.assertIn("--pack-mode", convert_cmd)
            self.assertEqual(convert_cmd[convert_cmd.index("--pack-mode") + 1], "single-doc")
            self.assertIn("--assistant-only", convert_cmd)
            self.assertIn("--kl-mask", convert_cmd)
            self.assertIn("--self-calib", convert_cmd)
            self.assertIn("--self-calib-ratio", convert_cmd)
            self.assertIn("--sensitivity-file", convert_cmd)
            self.assertIn("--alloc-mode", convert_cmd)
            self.assertIn("--dense-w8", convert_cmd)
            self.assertIn("-hb", convert_cmd)
            self.assertEqual(convert_cmd[convert_cmd.index("-hb") + 1], "8")
            ngram_cmd = recorded[1]
            self.assertIn("--profile", ngram_cmd)
            self.assertEqual(ngram_cmd[ngram_cmd.index("--profile") + 1], "ngram8")

            report = json.loads((out_dir / "quantize_report.json").read_text(encoding="utf8"))
            self.assertEqual(report["cholesky_precision"], "fp32")
            self.assertFalse(report["svh_refit"])
            self.assertEqual(report["pack_mode"], "single-doc")
            self.assertTrue(report["assistant_only"])
            self.assertTrue(report["dense_w8"])
            self.assertTrue(report["dense_head_w8"])
            self.assertTrue(report["ple_q8"])
            self.assertEqual(report["ngram"], "ngram8")
            self.assertEqual(report["head_bits"], 8)

    def test_invalid_new_cli_boundaries_fail_before_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, work_dir, out_dir = root / "m", root / "w", root / "o"
            for d in (model_dir, work_dir, out_dir):
                d.mkdir()
            base = [
                "shelf_quantize.py", "convert",
                "--model", str(model_dir), "--work", str(work_dir), "--output", str(out_dir),
                "--bpw", "4.0",
            ]
            verify_mock = mock.Mock()
            run_mock = mock.Mock()
            for extra, pat in (
                (["--ple-q8", "--ngram", "ngram4"], "--ple-q8"),
                (["--h-out", str(root / "missing.safetensors")], "--h-out"),
                (["--kl-mask", str(root / "missing_mask.pt")], "--kl-mask"),
                (["--self-calib", str(root / "missing.jsonl")], "--self-calib"),
                (["--self-calib-ratio", "0.0"], "--self-calib-ratio"),
                (["--self-calib-ratio", "1.5"], "--self-calib-ratio"),
                (["--sensitivity-file", str(root / "missing.json")], "--sensitivity-file"),
                (["--h-out-sigma-reg", "-0.1"], "--h-out-sigma-reg"),
            ):
                with self.subTest(extra=extra), \
                     mock.patch.object(self.cli, "verify_extension", verify_mock), \
                     mock.patch.object(self.cli, "run", run_mock), \
                     mock.patch.object(sys, "argv", base + extra), \
                     self.assertRaisesRegex(ValueError, pat):
                    self.cli.main()
            verify_mock.assert_not_called()
            run_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
