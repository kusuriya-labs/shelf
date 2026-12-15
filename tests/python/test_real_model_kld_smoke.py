#!/usr/bin/env python3
"""CPU unit tests for scripts/check_real_model_kld_smoke.py."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_real_model_kld_smoke.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_real_model_kld_smoke", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module()


def _synthetic_logits(seed: int = 42, positions: int = 32, vocab: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=0.0, scale=2.5, size=(positions, vocab)).astype(np.float32)
    # Make a clear winning token per row to keep top-1 well-conditioned under 1-ULP noise
    for i in range(positions):
        base[i, (i * 7 + 3) % vocab] += 6.0
    return base


class TestRealModelKldSmoke(unittest.TestCase):
    def test_exact_match_passes_bit_exact_and_mcu_parity(self) -> None:
        ref = _synthetic_logits(seed=1, positions=16, vocab=128)
        cand = ref.copy()
        metrics = MOD.compare_logit_matrices(ref, cand)
        self.assertTrue(metrics.shape_ok)
        self.assertEqual(metrics.ref_nonfinite, 0)
        self.assertEqual(metrics.cand_nonfinite, 0)
        self.assertEqual(metrics.mean_kld, 0.0)
        self.assertEqual(metrics.max_kld, 0.0)
        self.assertEqual(metrics.top1_flips, 0)
        self.assertEqual(metrics.top1_match_rate, 1.0)
        self.assertEqual(metrics.max_abs_logit_diff, 0.0)
        self.assertEqual(metrics.mean_rel_l2, 0.0)
        self.assertEqual(metrics.token_id_match_len, 16)
        self.assertTrue(metrics.token_id_exact)

        for profile in ("bit-exact", "mcu-parity"):
            verdict = MOD.evaluate_gate(metrics, MOD.PROFILES[profile])
            self.assertTrue(verdict.passed, f"{profile} should pass: {verdict.reasons}")

    def test_small_1ulp_and_bf16_noise_passes_mcu_parity_fails_bit_exact(self) -> None:
        ref = _synthetic_logits(seed=2, positions=32, vocab=256)
        # Convert to BF16 u16 and back to simulate realistic 1-ULP BF16 rounding
        cand_bf16_u16 = MOD.encode_f32_to_bf16_u16(ref)
        metrics = MOD.compare_logit_matrices(ref, cand_bf16_u16)
        self.assertTrue(metrics.shape_ok)
        self.assertIsNotNone(metrics.mean_kld)
        assert metrics.mean_kld is not None and metrics.max_abs_logit_diff is not None
        self.assertGreater(metrics.max_abs_logit_diff, 0.0)
        self.assertLess(metrics.mean_kld, 1e-3)
        self.assertEqual(metrics.top1_flips, 0)

        v_mcu = MOD.evaluate_gate(metrics, MOD.PROFILES["mcu-parity"])
        self.assertTrue(v_mcu.passed, f"1-ULP BF16 should pass mcu-parity: {v_mcu.reasons}")

        v_exact = MOD.evaluate_gate(metrics, MOD.PROFILES["bit-exact"])
        self.assertFalse(v_exact.passed, "1-ULP BF16 must fail bit-exact")

    def test_kld_003_bug_injection_rejected_by_mcu_parity(self) -> None:
        """[A-422/438/447] 相当の KLD ≈ 0.03 / max_abs ≈ 1.0 バグ注入を確実に RED で弾く。"""
        ref = _synthetic_logits(seed=3, positions=32, vocab=256)
        rng = np.random.default_rng(99)
        # Inject systematic scale + perturbation matching KLD ~ 0.03, max_abs ~ 0.9
        noise = rng.normal(loc=0.0, scale=0.30, size=ref.shape).astype(np.float32)
        cand = ref * np.float32(0.95) + noise
        metrics = MOD.compare_logit_matrices(ref, cand)
        assert metrics.mean_kld is not None and metrics.max_abs_logit_diff is not None
        self.assertGreater(metrics.mean_kld, 0.015)
        self.assertGreater(metrics.max_abs_logit_diff, 0.5)

        verdict = MOD.evaluate_gate(metrics, MOD.PROFILES["mcu-parity"])
        self.assertFalse(verdict.passed)
        joined = " | ".join(verdict.reasons)
        self.assertIn("mean_kld", joined)
        self.assertIn("max_abs_logit_diff", joined)

    def test_kld_exact_formula_against_analytic_2class_distribution(self) -> None:
        # 2-class logits: ref=[log(0.8), log(0.2)], cand=[log(0.5), log(0.5)]
        # KL(P || Q) = 0.8*log(0.8/0.5) + 0.2*log(0.2/0.5)
        ref = np.array([[math.log(0.8), math.log(0.2)]], dtype=np.float32)
        cand = np.array([[0.0, 0.0]], dtype=np.float32)
        expected_kld = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
        metrics = MOD.compare_logit_matrices(ref, cand)
        assert metrics.mean_kld is not None and metrics.max_kld is not None
        self.assertAlmostEqual(metrics.mean_kld, expected_kld, places=6)
        self.assertAlmostEqual(metrics.max_kld, expected_kld, places=6)

    def test_nan_and_inf_logits_immediately_rejected(self) -> None:
        ref = _synthetic_logits(seed=4, positions=8, vocab=64)
        for bad_val in (np.nan, np.inf, -np.inf):
            with self.subTest(bad_val=bad_val):
                cand = ref.copy()
                cand[3, 17] = np.float32(bad_val)
                metrics = MOD.compare_logit_matrices(ref, cand)
                self.assertEqual(metrics.cand_nonfinite, 1)
                self.assertIsNone(metrics.mean_kld)
                verdict = MOD.evaluate_gate(metrics, MOD.PROFILES["mcu-parity"])
                self.assertFalse(verdict.passed)
                self.assertTrue(any("nonfinite_logits" in r for r in verdict.reasons))

    def test_top1_mass_flip_rejected(self) -> None:
        ref = np.zeros((20, 16), dtype=np.float32)
        ref[:, 0] = 5.0
        ref[:, 1] = 4.95
        cand = ref.copy()
        # Flip top-1 on 5/20 rows (25% > 2%) with tiny max_abs=0.08
        cand[:5, 1] = 5.03
        metrics = MOD.compare_logit_matrices(ref, cand)
        self.assertEqual(metrics.top1_flips, 5)
        self.assertAlmostEqual(metrics.top1_match_rate or 0.0, 0.75)
        verdict = MOD.evaluate_gate(metrics, MOD.PROFILES["mcu-parity"])
        self.assertFalse(verdict.passed)
        self.assertTrue(any("top1_flip_rate" in r for r in verdict.reasons))

    def test_shape_mismatch_rejected(self) -> None:
        ref = _synthetic_logits(seed=5, positions=8, vocab=64)
        cand = _synthetic_logits(seed=5, positions=8, vocab=32)
        metrics = MOD.compare_logit_matrices(ref, cand)
        self.assertFalse(metrics.shape_ok)
        verdict = MOD.evaluate_gate(metrics, MOD.PROFILES["mcu-parity"])
        self.assertFalse(verdict.passed)
        self.assertTrue(any("shape_mismatch" in r for r in verdict.reasons))

    def test_pool_leak_parsing_and_rejection(self) -> None:
        clean = MOD.parse_leak_status("GENERATED_IDS=1,2,3\n", "", 0)
        self.assertTrue(clean.clean)
        self.assertEqual(clean.as_tuple(), (0, 0, 0))

        leaked = MOD.parse_leak_status(
            "", "pool leak after generation: kv_pages=2 seq_slots=1 gdn_slots=1\n", 1
        )
        self.assertFalse(leaked.clean)
        self.assertEqual(leaked.as_tuple(), (2, 1, 1))

        ref = _synthetic_logits(seed=6, positions=8, vocab=64)
        metrics = MOD.compare_logit_matrices(ref, ref.copy())
        verdict = MOD.evaluate_gate(metrics, MOD.PROFILES["mcu-parity"], leak_ref=clean, leak_cand=leaked)
        self.assertFalse(verdict.passed)
        self.assertTrue(any("cand_pool_leak" in r for r in verdict.reasons))

    def test_subproc_env_prepends_binary_parent_to_ld_library_path(self) -> None:
        lib_dir = Path("/nonexistent/bin-cache-dir")
        env = MOD._build_subproc_env(
            overrides={"SHELF_MCU_MTP": "2"},
            unset_keys=("SHELF_UNUSED_TEST_KEY",),
            extra_lib_dirs=(lib_dir,),
        )
        self.assertEqual(env["SHELF_MCU_MTP"], "2")
        self.assertTrue(env["LD_LIBRARY_PATH"].startswith(str(lib_dir)))

    def test_psqual01_pskldtok_roundtrip_and_cli_exit_codes(self) -> None:
        ref = _synthetic_logits(seed=7, positions=12, vocab=96)
        cand_ok = ref.copy()
        cand_bad = ref.copy()
        cand_bad[:, 0] += 4.0  # strong perturbation -> FAIL

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            tok_file = tmp / "toks.bin"
            MOD.write_pskldtok(tok_file, [10, 20, 30, 40])
            self.assertEqual(MOD.read_pskldtok(tok_file), [10, 20, 30, 40])

            ref_p = tmp / "ref.psqual"
            ok_p = tmp / "cand_ok.psqual"
            bad_p = tmp / "cand_bad.psqual"
            out_ok = tmp / "report_ok.json"
            out_bad = tmp / "report_bad.json"

            MOD.write_psqual01(ref_p, ref)
            MOD.write_psqual01(ok_p, cand_ok)
            MOD.write_psqual01(bad_p, cand_bad)

            # PASS -> rc=0, valid JSON report
            res_ok = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--mode",
                    "compare-files",
                    "--profile",
                    "bit-exact",
                    "--ref-logits",
                    str(ref_p),
                    "--cand-logits",
                    str(ok_p),
                    "--out",
                    str(out_ok),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)
            self.assertIn("VERDICT          : PASS", res_ok.stdout)
            rep_ok = json.loads(out_ok.read_text(encoding="utf-8"))
            self.assertTrue(rep_ok["verdict"]["passed"])
            self.assertEqual(rep_ok["metrics"]["mean_kld"], 0.0)

            # FAIL -> rc=1, valid JSON report with failure reasons
            res_bad = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--mode",
                    "compare-files",
                    "--profile",
                    "mcu-parity",
                    "--ref-logits",
                    str(ref_p),
                    "--cand-logits",
                    str(bad_p),
                    "--out",
                    str(out_bad),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_bad.returncode, 1, res_bad.stdout + res_bad.stderr)
            self.assertIn("VERDICT          : FAIL", res_bad.stdout)
            rep_bad = json.loads(out_bad.read_text(encoding="utf-8"))
            self.assertFalse(rep_bad["verdict"]["passed"])
            self.assertGreater(len(rep_bad["verdict"]["reasons"]), 0)

            # Threshold CLI override can tighten or relax gate
            res_override = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--mode",
                    "compare-files",
                    "--profile",
                    "mcu-parity",
                    "--ref-logits",
                    str(ref_p),
                    "--cand-logits",
                    str(bad_p),
                    "--max-mean-kld",
                    "100.0",
                    "--max-single-kld",
                    "100.0",
                    "--max-flip-rate",
                    "1.0",
                    "--max-abs-logit-diff",
                    "10.0",
                    "--max-mean-rel-l2",
                    "10.0",
                    "--quiet",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_override.returncode, 0, res_override.stderr)

            # CLI error -> rc=2 (invalid env override)
            res_err = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--mode",
                    "compare-files",
                    "--cand-env",
                    "NO_EQUALS_SIGN",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_err.returncode, 2)


if __name__ == "__main__":
    unittest.main()
