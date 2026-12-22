#!/usr/bin/env python3
"""CPU unit tests for analyze_kernel_isa.py predict & diff (GASP x Tiresias)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "tools" / "analyze_kernel_isa.py"
PRED_PATH = ROOT / "tools" / "perf_model" / "static_predictor.py"

SPEC = importlib.util.spec_from_file_location("analyze_kernel_isa", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
isa_tool = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = isa_tool
SPEC.loader.exec_module(isa_tool)

PSPEC = importlib.util.spec_from_file_location("static_predictor", PRED_PATH)
assert PSPEC is not None and PSPEC.loader is not None
sp = importlib.util.module_from_spec(PSPEC)
sys.modules[PSPEC.name] = sp
PSPEC.loader.exec_module(sp)


ASM_FAST_VECTOR_LOAD = """\
amdhsa.kernels:
  - .agpr_count:     0
    .group_segment_fixed_size: 0
    .kernarg_segment_size: 64
    .max_flat_workgroup_size: 256
    .name:           vec_load_b128
    .private_segment_fixed_size: 0
    .reqd_workgroup_size: [256, 1, 1]
    .sgpr_count:     32
    .sgpr_spill_count: 0
    .uses_dynamic_stack: false
    .vgpr_count:     24
    .vgpr_spill_count: 0
    .wavefront_size: 32
...
0000000000000000 <vec_load_b128>:
    s_mov_b32 s4, 16
.Lloop:
    global_load_b128 v[4:7], v[0:1], off
    s_wait_loadcnt 0x0
    v_add_f32 v4, v4, v5
    global_store_b128 v[2:3], v[4:7], off
    s_add_u32 s4, s4, -1
    s_cmp_lg_u32 s4, 0
    s_cbranch_scc1 .Lloop
    s_endpgm
"""

ASM_SLOW_SCALAR_NOSPILL = """\
amdhsa.kernels:
  - .agpr_count:     0
    .group_segment_fixed_size: 32768
    .kernarg_segment_size: 64
    .max_flat_workgroup_size: 256
    .name:           scalar_load_nospill
    .private_segment_fixed_size: 0
    .reqd_workgroup_size: [256, 1, 1]
    .sgpr_count:     64
    .sgpr_spill_count: 0
    .uses_dynamic_stack: false
    .vgpr_count:     240
    .vgpr_spill_count: 0
    .wavefront_size: 32
...
0000000000000000 <scalar_load_nospill>:
    s_mov_b32 s4, 16
.Lloop:
    global_load_b32 v4, v[0:1], off
    s_wait_loadcnt 0x0
    v_exp_f32 v4, v4
    s_barrier_signal -1
    s_barrier_wait 0xffff
    global_store_b32 v[2:3], v4, off
    s_add_u32 s4, s4, -1
    s_cmp_lg_u32 s4, 0
    s_cbranch_scc1 .Lloop
    s_endpgm
"""

ASM_SLOW_SCALAR_SPILL = """\
amdhsa.kernels:
  - .agpr_count:     0
    .group_segment_fixed_size: 32768
    .kernarg_segment_size: 64
    .max_flat_workgroup_size: 256
    .name:           scalar_load_spilled
    .private_segment_fixed_size: 64
    .reqd_workgroup_size: [256, 1, 1]
    .sgpr_count:     64
    .sgpr_spill_count: 0
    .uses_dynamic_stack: false
    .vgpr_count:     240
    .vgpr_spill_count: 8
    .wavefront_size: 32
...
0000000000000000 <scalar_load_spilled>:
    s_mov_b32 s4, 16
.Lloop:
    global_load_b32 v4, v[0:1], off
    s_wait_loadcnt 0x0
    scratch_store_b32 off, v4, s32
    scratch_load_b32 v5, off, s32
    s_wait_loadcnt 0x0
    v_exp_f32 v4, v5
    s_barrier_signal -1
    s_barrier_wait 0xffff
    global_store_b32 v[2:3], v4, off
    s_add_u32 s4, s4, -1
    s_cmp_lg_u32 s4, 0
    s_cbranch_scc1 .Lloop
    s_endpgm
"""

ASM_ATOMIC_SPIN = """\
amdhsa.kernels:
  - .agpr_count:     0
    .group_segment_fixed_size: 0
    .kernarg_segment_size: 64
    .max_flat_workgroup_size: 256
    .name:           persistent_spin_kernel
    .private_segment_fixed_size: 0
    .reqd_workgroup_size: [256, 1, 1]
    .sgpr_count:     32
    .sgpr_spill_count: 0
    .uses_dynamic_stack: false
    .vgpr_count:     32
    .vgpr_spill_count: 0
    .wavefront_size: 32
...
0000000000000000 <persistent_spin_kernel>:
.Lspin:
    global_atomic_add_u32 v0, v[2:3], v4, off scope:SCOPE_SYS
    s_wait_loadcnt 0x0
    v_cmp_eq_u32 vcc_lo, v0, 0
    s_cbranch_vccnz .Lspin
    s_endpgm
"""


class TestAnalyzeKernelIsaPredict(unittest.TestCase):
    def test_barrier_phase_decomposition_and_predict(self):
        with tempfile.TemporaryDirectory() as td:
            p_fast = Path(td) / "fast.s"
            p_slow = Path(td) / "slow.s"
            p_fast.write_text(ASM_FAST_VECTOR_LOAD, encoding="utf-8")
            p_slow.write_text(ASM_SLOW_SCALAR_SPILL, encoding="utf-8")

            r_fast = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "predict", str(p_fast), "--grid", "2048", "--block", "256", "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            d_fast = json.loads(r_fast.stdout)
            self.assertTrue(d_fast["ok"])
            pred_fast = d_fast["predictions"][0]
            self.assertFalse(pred_fast["refused"])
            self.assertEqual(pred_fast["confidence"], "HIGH")
            self.assertEqual(len(pred_fast["phases"]), 1)

            r_slow = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "predict", str(p_slow), "--grid", "2048", "--block", "256", "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            d_slow = json.loads(r_slow.stdout)
            pred_slow = d_slow["predictions"][0]
            self.assertGreaterEqual(len(pred_slow["phases"]), 2)
            self.assertTrue(pred_slow["refused"])
            self.assertEqual(pred_slow["confidence"], "REFUSED")
            self.assertTrue(any("REGISTER_SPILL" in r for r in pred_slow["refusal_reasons"]))

    def test_diff_detects_faster_and_refuses_register_spill(self):
        with tempfile.TemporaryDirectory() as td:
            p_fast = Path(td) / "fast.s"
            p_slow = Path(td) / "slow_nospill.s"
            p_spill = Path(td) / "slow_spill.s"
            p_fast.write_text(ASM_FAST_VECTOR_LOAD, encoding="utf-8")
            p_slow.write_text(ASM_SLOW_SCALAR_NOSPILL, encoding="utf-8")
            p_spill.write_text(ASM_SLOW_SCALAR_SPILL, encoding="utf-8")

            r_diff = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "diff",
                    "--ref",
                    f"{p_slow}::scalar_load_nospill",
                    "--cand",
                    f"{p_fast}::vec_load_b128",
                    "--grid",
                    "2048",
                    "--block",
                    "256",
                    "--bytes-read",
                    "8388608",
                    "--bytes-write",
                    "8388608",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            d = json.loads(r_diff.stdout)
            self.assertTrue(d["ok"])
            self.assertFalse(d["refused"])
            self.assertEqual(d["verdict"], "FASTER")
            self.assertGreater(d["speedup"], 1.1)

            r_spill_diff = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "diff",
                    "--ref",
                    f"{p_spill}::scalar_load_spilled",
                    "--cand",
                    f"{p_fast}::vec_load_b128",
                    "--grid",
                    "2048",
                    "--block",
                    "256",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            ds = json.loads(r_spill_diff.stdout)
            self.assertTrue(ds["ok"])
            self.assertTrue(ds["refused"])
            self.assertEqual(ds["verdict"], "REFUSED")
            self.assertTrue(any("REGISTER_SPILL" in r for r in ds["refusal_reasons"]))

    def test_l2_reuse_ratio_option_in_predict_and_diff(self):
        with tempfile.TemporaryDirectory() as td:
            p_fast = Path(td) / "fast.s"
            p_fast.write_text(ASM_FAST_VECTOR_LOAD, encoding="utf-8")

            r_cold = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "predict",
                    str(p_fast),
                    "--grid",
                    "4096",
                    "--block",
                    "256",
                    "--bytes-read",
                    "268435456",
                    "--bytes-write",
                    "16777216",
                    "--l2-reuse-ratio",
                    "0.0",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            r_warm = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "predict",
                    str(p_fast),
                    "--grid",
                    "4096",
                    "--block",
                    "256",
                    "--bytes-read",
                    "268435456",
                    "--bytes-write",
                    "16777216",
                    "--l2-reuse-ratio",
                    "0.8",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            p_cold = json.loads(r_cold.stdout)["predictions"][0]
            p_warm = json.loads(r_warm.stdout)["predictions"][0]
            self.assertEqual(p_cold["l2_reuse_ratio"], 0.0)
            self.assertEqual(p_warm["l2_reuse_ratio"], 0.8)
            self.assertGreater(p_cold["memory_us"], p_warm["memory_us"] * 2.0)

            r_diff = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "diff",
                    "--ref",
                    str(p_fast),
                    "--cand",
                    str(p_fast),
                    "--grid",
                    "4096",
                    "--block",
                    "256",
                    "--bytes-read",
                    "268435456",
                    "--bytes-write",
                    "16777216",
                    "--ref-l2-reuse-ratio",
                    "0.0",
                    "--cand-l2-reuse-ratio",
                    "0.8",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            dd = json.loads(r_diff.stdout)
            self.assertEqual(dd["verdict"], "FASTER")
            self.assertGreater(dd["speedup"], 1.5)

            r_bad = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "predict",
                    str(p_fast),
                    "--l2-reuse-ratio",
                    "1.5",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_bad.returncode, 0)

    def test_persistent_atomic_spin_triggers_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            p_spin = Path(td) / "spin.s"
            p_fast = Path(td) / "fast.s"
            p_spin.write_text(ASM_ATOMIC_SPIN, encoding="utf-8")
            p_fast.write_text(ASM_FAST_VECTOR_LOAD, encoding="utf-8")

            r_pred = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "predict", str(p_spin), "--grid", "128", "--block", "256", "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            p = json.loads(r_pred.stdout)["predictions"][0]
            self.assertTrue(p["refused"])
            self.assertEqual(p["confidence"], "REFUSED")
            self.assertTrue(any("PERSISTENT_ATOMIC_SPIN" in x for x in p["refusal_reasons"]))

            r_diff = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "diff",
                    "--ref",
                    str(p_spin),
                    "--cand",
                    str(p_fast),
                    "--grid",
                    "128",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            dd = json.loads(r_diff.stdout)
            self.assertTrue(dd["refused"])
            self.assertEqual(dd["verdict"], "REFUSED")

    def test_cold_tail_branch_over_endpgm_not_treated_as_loop(self):
        disasm = """\
0000000000000000 <cold_tail_kernel>:
.Lmain:
    v_wmma_f32_16x16x16_bf16 v[0:7], v[8:15], v[16:23], v[0:7]
    s_add_u32 s4, s4, -1
    s_cmp_lg_u32 s4, 0
    s_cbranch_scc1 .Lmain
    s_cmp_eq_u32 s5, 0
    s_cbranch_scc0 .Lcold
.Lexit:
    s_endpgm
.Lcold:
    global_store_b32 v[0:1], v0, off
    s_branch .Lexit
"""
        funcs = isa_tool.parse_disassembly(disasm)
        insns, lbls = funcs["cold_tail_kernel"]
        loops = sp._detect_natural_loops(insns, lbls, [], isa_tool.resolve_branch_target_idx)
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops[0].backedge_op, "s_cbranch_scc1")

    def test_spill_signals_and_cli_edge_cases(self):
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.s"
            p_scratch = Path(td) / "scratch_only.s"
            p_priv = Path(td) / "priv_only.s"
            p_ok.write_text(ASM_FAST_VECTOR_LOAD, encoding="utf-8")
            p_scratch.write_text(
                ASM_FAST_VECTOR_LOAD.replace(
                    "global_store_b128",
                    "scratch_store_b32 off, v4, s32\n    global_store_b128",
                ),
                encoding="utf-8",
            )
            p_priv.write_text(
                ASM_FAST_VECTOR_LOAD.replace(
                    ".private_segment_fixed_size: 0",
                    ".private_segment_fixed_size: 16",
                ),
                encoding="utf-8",
            )

            for path in (p_scratch, p_priv):
                r = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), "predict", str(path), "--grid", "128", "--json"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                pred = json.loads(r.stdout)["predictions"][0]
                self.assertTrue(pred["refused"])
                self.assertEqual(pred["confidence"], "REFUSED")
                self.assertTrue(any("REGISTER_SPILL" in x for x in pred["refusal_reasons"]))

            r_bad_rx = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "diff", "--ref", f"{p_ok}::[unclosed", "--cand", str(p_ok)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_bad_rx.returncode, 0)
            self.assertNotIn("Traceback", r_bad_rx.stderr)

            r_neg_bytes = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "predict", str(p_ok), "--bytes-read", "-1"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_neg_bytes.returncode, 0)
            self.assertNotIn("Traceback", r_neg_bytes.stderr)

            r_nan = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "predict", str(p_ok), "--l2-reuse-ratio", "nan"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_nan.returncode, 0)
            self.assertNotIn("Traceback", r_nan.stderr)


if __name__ == "__main__":
    unittest.main()
