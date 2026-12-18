#!/usr/bin/env python3
"""scripts/check_mcu_hsaco_static_safety.py の CPU 単体テスト。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "check_mcu_hsaco_static_safety.py"

SPEC = importlib.util.spec_from_file_location("check_mcu_hsaco_static_safety", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
checker = importlib.util.module_from_spec(SPEC)
import sys
sys.modules[SPEC.name] = checker
SPEC.loader.exec_module(checker)


def make_meta(
    name: str,
    vgpr: int = 120,
    vgpr_spill: int = 0,
    sgpr: int = 96,
    sgpr_spill: int = 0,
    lds: int = 12360,
    private: int = 0,
    kernarg: int = 256,
    wg: int = 256,
    wf: int = 32,
    dyn_stack: bool = False,
):
    return checker.KernelMetadata(
        name=name,
        vgpr_count=vgpr,
        vgpr_spill_count=vgpr_spill,
        sgpr_count=sgpr,
        sgpr_spill_count=sgpr_spill,
        lds_size=lds,
        private_segment_fixed_size=private,
        kernarg_segment_size=kernarg,
        workgroup_size=wg,
        wavefront_size=wf,
        uses_dynamic_stack=dyn_stack,
    )


class TestMcuHsacoStaticSafety(unittest.TestCase):
    def test_valid_shared_wgp_128_residency_passes(self):
        arch = checker.ARCH_PROFILES["gfx1201"]
        meta = make_meta("shelf_gpu_mcu_qwen4_35b_batch_decode_rotg4", vgpr=120, lds=12360)
        req = checker.infer_residency_requirement(meta.name, arch)
        self.assertIsNotNone(req)
        self.assertEqual(req.mode, "shared_and_isolated")
        self.assertEqual(req.required_ctas, 128)
        self.assertEqual(req.isolated_required_ctas, 124)
        viols, res = checker.check_kernel_residency_and_spills(meta, arch, req=req)
        self.assertEqual(viols, [])
        self.assertGreaterEqual(res.shared_wgp_worker_ctas, 128)
        self.assertGreaterEqual(res.shared_wgp_total_with_mcu, 129)
        self.assertGreaterEqual(res.isolated_worker_ctas, 124)

    def test_valid_isolated_124_and_gfx1200_residency_passes(self):
        arch_r9700 = checker.ARCH_PROFILES["gfx1201"]
        meta_124 = make_meta("shelf_gpu_mcu_shared_wgp_coop_v141", vgpr=141, lds=12360)
        req_124 = checker.infer_residency_requirement(meta_124.name, arch_r9700)
        self.assertIsNotNone(req_124)
        self.assertEqual(req_124.mode, "isolated_31wgp")
        viols, res = checker.check_kernel_residency_and_spills(meta_124, arch_r9700, req=req_124)
        self.assertEqual(viols, [])
        self.assertEqual(res.isolated_worker_ctas, 124)

        arch_1200 = checker.ARCH_PROFILES["gfx1200"]
        meta_unified = make_meta("shelf_gpu_mcu_qwen4_35b_batch_decode_rotg4", vgpr=120, lds=12360)
        req_1200 = checker.infer_residency_requirement(meta_unified.name, arch_1200)
        self.assertIsNotNone(req_1200)
        self.assertEqual(req_1200.mode, "shared_and_isolated")
        self.assertEqual(req_1200.required_ctas, 64)
        self.assertEqual(req_1200.isolated_required_ctas, 60)
        viols_1200, res_1200 = checker.check_kernel_residency_and_spills(
            meta_unified, arch_1200, req=req_1200
        )
        self.assertEqual(viols_1200, [])
        self.assertGreaterEqual(res_1200.shared_wgp_worker_ctas, 64)
        self.assertGreaterEqual(res_1200.isolated_worker_ctas, 60)

    def test_fixture_1_vgpr_128_fails_shared_wgp_128_residency(self):
        arch = checker.ARCH_PROFILES["gfx1201"]
        meta = make_meta("shelf_gpu_mcu_qwen4_35b_batch_decode_rotg4", vgpr=128, lds=12360)
        req = checker.infer_residency_requirement(meta.name, arch)
        viols, res = checker.check_kernel_residency_and_spills(meta, arch, req=req)
        self.assertEqual(res.ctas_per_wgp, 4)
        self.assertEqual(res.shared_wgp_worker_ctas, 127)
        self.assertTrue(len(viols) >= 1)
        self.assertTrue(any("Shared-WGP" in v or "VGPR" in v for v in viols))

    def test_fixture_2_sgpr_spill_and_private_and_dyn_stack_fail(self):
        arch = checker.ARCH_PROFILES["gfx1201"]
        meta_sgpr = make_meta("shelf_gpu_mcu_fsm_kernel", vgpr=120, sgpr_spill=1)
        viols, _ = checker.check_kernel_residency_and_spills(meta_sgpr, arch)
        self.assertTrue(any("sgpr_spill_count=1" in v for v in viols))

        meta_priv = make_meta("shelf_gpu_mcu_fsm_kernel", vgpr=120, private=16)
        viols_p, _ = checker.check_kernel_residency_and_spills(meta_priv, arch)
        self.assertTrue(any("private_segment_fixed_size=16" in v for v in viols_p))

        meta_dyn = make_meta("shelf_gpu_mcu_fsm_kernel", vgpr=120, dyn_stack=True)
        viols_d, _ = checker.check_kernel_residency_and_spills(meta_dyn, arch)
        self.assertTrue(any("uses_dynamic_stack=true" in v for v in viols_d))

    def test_valid_isa_uniform_barrier_and_exiting_spin_loop_pass(self):
        good_isa = """
0000000000000000 <shelf_gpu_mcu_fsm_kernel>:
    v_cmp_eq_u32_e64 s2, 0, v0
    s_and_saveexec_b32 s4, s2
    s_cbranch_execz .Lmerge
    ds_store_b32 v1, v2
.Lmerge:
    s_or_b32 exec_lo, exec_lo, s4
    s_barrier_signal -1
    s_barrier_wait 0xffff
.Lpoll:
    s_sleep 8
    s_load_b32 s5, s[0:1], 0x0
    s_wait_kmcnt 0x0
    s_cmp_eq_u32 s5, 0
    s_cbranch_scc1 .Lpoll
    s_endpgm
"""
        funcs = checker.parse_disassembly(good_isa)
        self.assertIn("shelf_gpu_mcu_fsm_kernel", funcs)
        insns, lbls = funcs["shelf_gpu_mcu_fsm_kernel"]
        viols, b_cnt, l_cnt = checker.analyze_function_isa("shelf_gpu_mcu_fsm_kernel", insns, lbls)
        self.assertEqual(viols, [])
        self.assertEqual(b_cnt, 2)
        self.assertEqual(l_cnt, 1)

    def test_fixture_3_non_uniform_barrier_inside_narrowed_exec_fails(self):
        bad_intra = """
0000000000000000 <bad_intra_barrier_kernel>:
    s_and_saveexec_b32 s4, vcc_lo
    s_barrier
    s_or_b32 exec_lo, exec_lo, s4
    s_endpgm
"""
        funcs = checker.parse_disassembly(bad_intra)
        insns, lbls = funcs["bad_intra_barrier_kernel"]
        viols, _, _ = checker.analyze_function_isa("bad_intra_barrier_kernel", insns, lbls)
        self.assertTrue(any("非一様バリア" in v for v in viols))

        bad_branch = """
0000000000000000 <bad_branch_barrier_kernel>:
    v_cmp_lt_u32_e32 vcc_lo, v0, 16
    s_and_saveexec_b32 s4, vcc_lo
    s_cbranch_execz .Lskip
    s_barrier_signal -1
    s_barrier_wait 0xffff
.Lskip:
    s_or_b32 exec_lo, exec_lo, s4
    s_endpgm
"""
        funcs2 = checker.parse_disassembly(bad_branch)
        insns2, lbls2 = funcs2["bad_branch_barrier_kernel"]
        viols2, _, _ = checker.analyze_function_isa("bad_branch_barrier_kernel", insns2, lbls2)
        self.assertTrue(any("非一様バリア" in v for v in viols2))

    def test_fixture_4_spin_loop_without_exit_edge_fails(self):
        bad_spin = """
0000000000000000 <shelf_gpu_mcu_fsm_kernel>:
    s_mov_b32 s5, 0
.Lspin:
    s_sleep 8
    s_cmp_eq_u32 s5, 0
    s_cbranch_scc0 .Lspin
    s_branch .Lspin
.Lunreachable_exit:
    s_endpgm
"""
        funcs = checker.parse_disassembly(bad_spin)
        insns, lbls = funcs["shelf_gpu_mcu_fsm_kernel"]
        viols, _, l_cnt = checker.analyze_function_isa("shelf_gpu_mcu_fsm_kernel", insns, lbls)
        self.assertEqual(l_cnt, 1)
        self.assertTrue(any("脱出エッジのないスピンループ" in v for v in viols))

    def test_parse_amdhsa_notes_yaml(self):
        sample = """
---
amdhsa.kernels:
  - .group_segment_fixed_size: 12360
    .kernarg_segment_size: 264
    .max_flat_workgroup_size: 256
    .name: shelf_gpu_mcu_qwen4_35b_batch_decode_rotg4
    .private_segment_fixed_size: 0
    .sgpr_count: 107
    .sgpr_spill_count: 0
    .uses_dynamic_stack: false
    .vgpr_count: 120
    .vgpr_spill_count: 0
    .wavefront_size: 32
...
"""
        kernels, err = checker.parse_amdhsa_kernels_notes(sample)
        self.assertIsNone(err)
        self.assertIsNotNone(kernels)
        self.assertEqual(len(kernels), 1)
        self.assertEqual(kernels[0].vgpr_count, 120)
        self.assertEqual(kernels[0].lds_size, 12360)

    def test_unified_dynamic_grid_qwen4_coop_residency(self):
        arch = checker.ARCH_PROFILES["gfx1201"]
        for sym in (
            "shelf_gpu_mcu_qwen4_35b_verify_rotg4",
            "shelf_gpu_mcu_qwen4_35b_verify_rotg4_m5",
            "shelf_gpu_mcu_qwen4_35b_mtp_draft_fp8",
            "shelf_gpu_mcu_qwen4_35b_batch_decode_single_rotg4",
            "shelf_gpu_mcu_qwen4_35b_batch_decode_rotg4",
            "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_rotg4",
            "shelf_gpu_mcu_qwen4_35b_batch_mtp_draft_fp8",
            "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_rotg4",
        ):
            meta_ok = make_meta(sym, vgpr=120, lds=12872)
            req = checker.infer_residency_requirement(meta_ok.name, arch)
            self.assertIsNotNone(req, sym)
            self.assertEqual(req.mode, "shared_and_isolated", sym)
            self.assertEqual(req.required_ctas, 128, sym)
            self.assertEqual(req.isolated_required_ctas, 124, sym)
            viols_ok, res_ok = checker.check_kernel_residency_and_spills(meta_ok, arch, req=req)
            self.assertEqual(viols_ok, [], sym)
            self.assertGreaterEqual(res_ok.shared_wgp_worker_ctas, 128, sym)
            self.assertGreaterEqual(res_ok.isolated_worker_ctas, 124, sym)

        meta_bad = make_meta("shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_rotg4", vgpr=128, lds=12400)
        req_v = checker.infer_residency_requirement(
            meta_bad.name, arch, label="shelf_gpu_mcu_qwen4_batch_mtp_draft_hsaco"
        )
        self.assertIsNotNone(req_v)
        viols_bad, _ = checker.check_kernel_residency_and_spills(meta_bad, arch, req=req_v)
        self.assertTrue(any("Shared-WGP" in v or "VGPR" in v for v in viols_bad))

        self.assertIsNone(
            checker.infer_residency_requirement(
                "shelf_gpu_mcu_qwen4_35b_batch_decode_finalize", arch
            )
        )

    def test_noinline_device_helper_spin_loop_and_divergent_barrier_caught(self):
        bad_helper_spin = """
0000000000001000 <in_wgp_sample_stochastic_wgp>:
    s_mov_b32 s5, 0
.Lhelper_spin:
    s_sleep 4
    s_cmp_eq_u32 s5, 0
    s_cbranch_scc0 .Lhelper_spin
    s_branch .Lhelper_spin
"""
        funcs = checker.parse_disassembly(bad_helper_spin)
        insns, lbls = funcs["in_wgp_sample_stochastic_wgp"]
        viols, _, l_cnt = checker.analyze_function_isa(
            "in_wgp_sample_stochastic_wgp", insns, lbls, is_kernel=False
        )
        self.assertEqual(l_cnt, 1)
        self.assertTrue(any("脱出エッジのないスピンループ" in v for v in viols))

        bad_helper_bar = """
0000000000002000 <in_wgp_sample_stochastic_wgp>:
    s_and_saveexec_b32 s4, vcc_lo
    s_barrier_signal -1
    s_or_b32 exec_lo, exec_lo, s4
    s_setpc_b64 s[30:31]
"""
        funcs2 = checker.parse_disassembly(bad_helper_bar)
        insns2, lbls2 = funcs2["in_wgp_sample_stochastic_wgp"]
        viols2, _, _ = checker.analyze_function_isa(
            "in_wgp_sample_stochastic_wgp", insns2, lbls2, is_kernel=False
        )
        self.assertTrue(any("非一様バリア" in v for v in viols2))

        good_helper_arg_branch = """
0000000000003000 <qsa_single_pass_select_and_emit>:
    v_cmp_ne_u32_e32 vcc_lo, 0, v2
    s_and_saveexec_b32 s4, vcc_lo
    s_cbranch_execz .Lskip
    s_barrier_signal -1
    s_barrier_wait 0xffff
.Lskip:
    s_or_b32 exec_lo, exec_lo, s4
    s_setpc_b64 s[30:31]
"""
        funcs3 = checker.parse_disassembly(good_helper_arg_branch)
        insns3, lbls3 = funcs3["qsa_single_pass_select_and_emit"]
        viols3, _, _ = checker.analyze_function_isa(
            "qsa_single_pass_select_and_emit", insns3, lbls3, is_kernel=False
        )
        self.assertEqual(viols3, [])

    def test_pr64_a63b631e_sgpr_spill_regression(self):
        arch = checker.ARCH_PROFILES["gfx1201"]
        meta = make_meta(
            "shelf_gpu_mcu_qwen4_35b_batch_decode_rotg4",
            vgpr=120,
            sgpr=107,
            sgpr_spill=1,
            lds=12360,
        )
        req = checker.infer_residency_requirement(
            meta.name, arch, label="gpu_mcu_qwen4_batch_decode.elf.hsaco"
        )
        viols, _ = checker.check_kernel_residency_and_spills(meta, arch, req=req)
        self.assertTrue(any("sgpr_spill_count=1" in v for v in viols))

    def test_mtp_draft_step5_lds_barriers(self):
        src = (ROOT / "src/shelf/kernels/fused/qwen4_35b/mtp_draft_megakernel.hip").read_text()
        step = src[src.index("for (uint32_t idx = cta; idx < total_qk;"):]
        step = step[:step.index("grid_barrier(")]
        rope = step[step.rindex("s.red[partner]"):step.index("s.red[warp] = km")]
        self.assertRegex(rope, r"\}\s*lds_barrier\(\);\s*const bf16_t y_bf")
        self.assertRegex(
            step[step.index("const float v_sc = s.red[17u]"):],
            r"if \(idx \+ active_grid\(\) < total_qk\)\s*\{\s*lds_barrier\(\);\s*\}\s*\}\s*$",
        )

    def test_mtp_forward_branch_preserves_region_seq(self):
        src = (ROOT / "src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_run_once.h").read_text()
        branch = src[src.index("node.flags & kMcuNodeMtpLoopBranch"):]
        branch = branch[:branch.index("continue;")]
        self.assertEqual(branch.count("ctx.region_seq ="), 1)
        self.assertRegex(
            branch,
            r"if \(mcu_control_predicate\(target_pc <= pc\)\)\s*\{\s*"
            r"ctx.region_seq = 0u;\s*\}\s*pc = target_pc;",
        )

    def test_verify_m5_split_residency(self):
        arch = checker.ARCH_PROFILES["gfx1201"]
        for sym in (
            "shelf_gpu_mcu_qwen4_35b_verify_rotg4_m5",
            "shelf_gpu_mcu_qwen4_35b_verify_bf16_m5",
            "shelf_gpu_mcu_qwen4_35b_verify_fp8_m5",
        ):
            req = checker.infer_residency_requirement(
                sym, arch, label="gpu_mcu_qwen4_verify.elf.hsaco"
            )
            self.assertIsNotNone(req, sym)
            self.assertEqual(req.mode, "shared_and_isolated", sym)
            self.assertEqual(req.required_ctas, 128, sym)
            self.assertEqual(req.isolated_required_ctas, 124, sym)
            viols_ok, _ = checker.check_kernel_residency_and_spills(
                make_meta(sym, vgpr=120, lds=12360), arch, req=req
            )
            self.assertEqual(viols_ok, [], sym)
            viols_bad, _ = checker.check_kernel_residency_and_spills(
                make_meta(sym, vgpr=128, lds=12360), arch, req=req
            )
            self.assertTrue(len(viols_bad) > 0, sym)

    def test_inkling2_exl3_decode_coop_residency(self):
        sym = "shelf_gpu_mcu_inkling2_exl3_decode_backbone"
        label = "gpu_mcu_inkling2_exl3_decode.elf.hsaco"
        for arch_name, req_sh, req_iso in (("gfx1201", 128, 124), ("gfx1200", 64, 60)):
            arch = checker.ARCH_PROFILES[arch_name]
            req = checker.infer_residency_requirement(sym, arch, label=label)
            self.assertIsNotNone(req, arch_name)
            self.assertEqual(req.mode, "shared_and_isolated", arch_name)
            self.assertEqual(req.required_ctas, req_sh, arch_name)
            self.assertEqual(req.isolated_required_ctas, req_iso, arch_name)
            self.assertEqual(req.max_vgpr, 120, arch_name)
            viols_ok, _ = checker.check_kernel_residency_and_spills(
                make_meta(sym, vgpr=64, sgpr=84, lds=5520), arch, req=req
            )
            self.assertEqual(viols_ok, [], arch_name)
            viols_bad, _ = checker.check_kernel_residency_and_spills(
                make_meta(sym, vgpr=128, sgpr=84, lds=5520), arch, req=req
            )
            self.assertTrue(len(viols_bad) > 0, arch_name)
        arch1201 = checker.ARCH_PROFILES["gfx1201"]
        for aux_sym in (
            "shelf_gpu_mcu_inkling2_exl3_lm_head_logits",
            "shelf_gpu_mcu_inkling2_exl3_lm_head_argmax",
            "shelf_gpu_mcu_inkling2_exl3_loop_step",
        ):
            self.assertIsNone(
                checker.infer_residency_requirement(aux_sym, arch1201, label=label),
                aux_sym,
            )


if __name__ == "__main__":
    unittest.main()
