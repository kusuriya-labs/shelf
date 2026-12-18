#!/usr/bin/env python3
"""scripts/check_mcu_hsaco_static_safety.py の CPU 単体テスト。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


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

    def test_hunyuan_standalone_residency(self):
        self.assertIn("src/shelf/models/hunyuan_dense/kernels/decode.hip", checker.COOP_ELF_SOURCES)
        for name in ("hunyuan_persistent_decode_kernel", "hunyuan_persistent_verify_kernel"):
            for target, count in (("gfx1201", 128), ("gfx1200", 64)):
                arch = checker.ARCH_PROFILES[target]
                req = checker.infer_residency_requirement(name, arch)
                self.assertEqual(req.mode, "standalone")
                self.assertEqual(req.required_ctas, count)
                good, _ = checker.check_kernel_residency_and_spills(make_meta(name, vgpr=169), arch, req)
                self.assertEqual(good, [])
                bad, _ = checker.check_kernel_residency_and_spills(make_meta(name, vgpr=217), arch, req)
                self.assertTrue(bad)

    def test_qwen35_gdn_dense_standalone_residency(self):
        self.assertIn("src/shelf/models/qwen35/kernels/megakernel.hip", checker.COOP_ELF_SOURCES)
        self.assertIn("src/shelf/models/qwen35/kernels/verify_megakernel.hip", checker.COOP_ELF_SOURCES)
        for name in ("gdn_dense_decode_megakernel_kernel", "gdn_dense_verify_megakernel_kernel"):
            for target, count in (("gfx1201", 128), ("gfx1200", 64)):
                arch = checker.ARCH_PROFILES[target]
                req = checker.infer_residency_requirement(name, arch)
                self.assertIsNotNone(req, name)
                self.assertEqual(req.mode, "standalone")
                self.assertEqual(req.required_ctas, count)
                good, _ = checker.check_kernel_residency_and_spills(
                    make_meta(name, vgpr=168, lds=10944), arch, req
                )
                self.assertEqual(good, [])
                bad, _ = checker.check_kernel_residency_and_spills(
                    make_meta(name, vgpr=217, lds=10944), arch, req
                )
                self.assertTrue(bad)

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
        src = (ROOT / "src/shelf/models/qwen4/kernels/qwen4_35b/mtp_draft_megakernel.hip").read_text()
        step = src[src.index("for (uint32_t idx = cta; idx < total_qk;"):]
        step = step[:step.index("grid_barrier(")]
        rope = step[step.rindex("s.red[partner]"):step.index("s.red[warp] = km")]
        self.assertRegex(rope, r"\}\s*lds_barrier\(\);\s*const bf16_t y_bf")
        self.assertRegex(
            step[step.index("const float v_sc = s.red[17u]"):],
            r"if \(idx \+ active_grid\(\) < total_qk\)\s*\{\s*lds_barrier\(\);\s*\}\s*\}\s*$",
        )

    def test_mtp_forward_branch_preserves_region_seq(self):
        src = (ROOT / "src/shelf/components/gpu_mcu/execution/detail/micro_fsm_run_once.h").read_text()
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

    def test_p2p_elf_sources_registered(self):
        for rel in (
            "src/shelf/models/mistral5/kernels/p2p_fused.hip",
            "src/shelf/runtime/tp/hip_peer_tp_transport.hip",
            "src/shelf/kernels/fused/tp_combine.hip",
            "src/shelf/runtime/tp/tp_argmax.hip",
            "src/shelf/models/hy4_flash/kernels/ops.hip",
            "src/shelf/kernels/fused/moe/combine.hip",
            "src/shelf/components/gpu_mcu/p2p/p2p_allreduce_mcu.hip",
            "src/shelf/runtime/dflash2/tp_proposal.hip",
            "src/shelf/kernels/arch/mtp/mtp_batch_ops.hip",
            "src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip",
        ):
            self.assertIn(rel, checker.P2P_ELF_SOURCES)

    def test_source_memory_scope_hygiene_passes_on_repo(self):
        self.assertEqual(checker.check_source_memory_scope_hygiene(ROOT), [])

    def test_source_memory_scope_hygiene_rejects_mismatches_and_ignores_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src"
            src_dir.mkdir(parents=True)
            (src_dir / "good.hip").write_text(
                """
                // __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                /* __hip_atomic_load(p, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM); */
                const char* doc = "__scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)";
                __device__ void ok(uint32_t* p) {
                    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
                    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
                    (void)__hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    __hip_atomic_store(p, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
                """,
                encoding="utf-8",
            )
            self.assertEqual(checker.check_source_memory_scope_hygiene(root), [])

            (src_dir / "bad.hip").write_text(
                """
                __device__ void bad(uint32_t* p) {
                    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    (void)__hip_atomic_load(p, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
                    __scoped_atomic_store_n(
                        p,
                        1u,
                        __ATOMIC_RELEASE,
                        __HIP_MEMORY_SCOPE_SYSTEM);
                }
                """,
                encoding="utf-8",
            )
            viols = checker.check_source_memory_scope_hygiene(root)
            self.assertEqual(len(viols), 4, viols)
            self.assertTrue(any("__HIP_MEMORY_SCOPE_SYSTEM" in v for v in viols))
            self.assertTrue(any("__HIP_MEMORY_SCOPE_AGENT" in v for v in viols))
            self.assertTrue(any("__MEMORY_SCOPE_SYSTEM" in v for v in viols))

    def test_isa_p2p_scope_dev_downgrade_after_sys_poll_caught_and_fixed_passes(self):
        bad_poll = """
0000000000008d00 <tp_graph_barrier_kernel>:
.Lpoll:
    global_load_b32 v1, v0, s[0:1] scope:SCOPE_SYS
    s_wait_loadcnt 0x0
    v_cmp_ne_u32_e32 vcc_lo, v1, v2
    s_cbranch_vccnz .Lpoll
    global_inv scope:SCOPE_DEV
    s_endpgm
"""
        funcs = checker.parse_disassembly(bad_poll)
        insns, lbls = funcs["tp_graph_barrier_kernel"]
        viols, _, _ = checker.analyze_function_isa(
            "tp_graph_barrier_kernel", insns, lbls, label="src/shelf/runtime/tp/hip_peer_tp_transport.hip"
        )
        self.assertTrue(any("SCOPE_DEV" in v for v in viols), viols)

        good_poll = bad_poll.replace("global_inv scope:SCOPE_DEV", "global_inv scope:SCOPE_SYS")
        funcs_ok = checker.parse_disassembly(good_poll)
        insns_ok, lbls_ok = funcs_ok["tp_graph_barrier_kernel"]
        viols_ok, _, _ = checker.analyze_function_isa(
            "tp_graph_barrier_kernel", insns_ok, lbls_ok, label="src/shelf/runtime/tp/hip_peer_tp_transport.hip"
        )
        self.assertEqual(viols_ok, [])

        intra_gpu_dev_poll = """
0000000000001000 <local_grid_barrier_kernel>:
.Lpoll:
    global_load_b32 v1, v0, s[0:1] scope:SCOPE_DEV
    s_wait_loadcnt 0x0
    v_cmp_ne_u32_e32 vcc_lo, v1, v2
    s_cbranch_vccnz .Lpoll
    global_inv scope:SCOPE_DEV
    s_endpgm
"""
        funcs_dev = checker.parse_disassembly(intra_gpu_dev_poll)
        insns_dev, lbls_dev = funcs_dev["local_grid_barrier_kernel"]
        viols_dev, _, _ = checker.analyze_function_isa(
            "local_grid_barrier_kernel", insns_dev, lbls_dev
        )
        self.assertEqual(viols_dev, [])

    def test_mistral5_embedded_p2p_rejects_device_invalidation(self):
        name = "_ZN5shelf8mistral59mcu_hsaco36mistral5_p2p_oneshot_ar2_bf16_kernelEP"
        for label in ("gpu_mcu_m5_tp.elf.hsaco", "_ZL25shelf_gpu_mcu_m5_tp_hsaco", "embedded_12.elf.hsaco"):
            for scope in ("SCOPE_DEV", "SCOPE_SYS"):
                with self.subTest(label=label, scope=scope):
                    asm = f"""
0000000000017700 <{name}>:
    global_inv scope:{scope}
    s_endpgm
"""
                    insns, labels = checker.parse_disassembly(asm)[name]
                    violations, _, _ = checker.analyze_function_isa(name, insns, labels, label=label)
                    if scope == "SCOPE_DEV":
                        self.assertTrue(any("SCOPE_DEV" in v for v in violations), violations)
                    else:
                        self.assertEqual(violations, [])

    def test_isa_p2p_missing_global_wb_sys_before_flag_barrier_caught_and_fixed_passes(self):
        bad_release = """
0000000000017700 <mistral5_p2p_oneshot_ar2_bf16_kernel>:
    global_store_b128 v0, v[4:7], s[0:1]
    s_wait_storecnt 0x0
    s_barrier_signal -1
    s_barrier_wait 0xffff
    global_inv scope:SCOPE_SE
    global_store_b32 v0, v2, s[2:3] scope:SCOPE_SYS
    s_endpgm
"""
        funcs = checker.parse_disassembly(bad_release)
        insns, lbls = funcs["mistral5_p2p_oneshot_ar2_bf16_kernel"]
        viols, _, _ = checker.analyze_function_isa(
            "mistral5_p2p_oneshot_ar2_bf16_kernel",
            insns,
            lbls,
            label="src/shelf/models/mistral5/kernels/p2p_fused.hip",
        )
        self.assertTrue(any("global_wb scope:SCOPE_SYS" in v for v in viols), viols)

        good_release = bad_release.replace(
            "s_wait_storecnt 0x0",
            "global_wb scope:SCOPE_SYS\n    s_wait_storecnt 0x0",
        )
        funcs_ok = checker.parse_disassembly(good_release)
        insns_ok, lbls_ok = funcs_ok["mistral5_p2p_oneshot_ar2_bf16_kernel"]
        viols_ok, _, _ = checker.analyze_function_isa(
            "mistral5_p2p_oneshot_ar2_bf16_kernel",
            insns_ok,
            lbls_ok,
            label="src/shelf/models/mistral5/kernels/p2p_fused.hip",
        )
        self.assertEqual(viols_ok, [])

        bad_push = """
000000000000a800 <tp_broadcast_copy_peers_kernel>:
    global_store_b128 v0, v[4:7], s[0:1]
    s_endpgm
"""
        funcs_bp = checker.parse_disassembly(bad_push)
        insns_bp, lbls_bp = funcs_bp["tp_broadcast_copy_peers_kernel"]
        viols_bp, _, _ = checker.analyze_function_isa(
            "tp_broadcast_copy_peers_kernel",
            insns_bp,
            lbls_bp,
            label="src/shelf/runtime/tp/hip_peer_tp_transport.hip",
        )
        self.assertTrue(any("global_wb scope:SCOPE_SYS" in v for v in viols_bp), viols_bp)

        good_push = bad_push.replace(
            "s_endpgm", "global_wb scope:SCOPE_SYS\n    s_wait_storecnt 0x0\n    s_endpgm"
        )
        funcs_gp = checker.parse_disassembly(good_push)
        insns_gp, lbls_gp = funcs_gp["tp_broadcast_copy_peers_kernel"]
        viols_gp, _, _ = checker.analyze_function_isa(
            "tp_broadcast_copy_peers_kernel",
            insns_gp,
            lbls_gp,
            label="src/shelf/runtime/tp/hip_peer_tp_transport.hip",
        )
        self.assertEqual(viols_gp, [])

        bad_entry_inv = """
000000000001b700 <tp_sum_residual_bf16_kernel>:
    global_inv scope:SCOPE_DEV
    global_load_b128 v[0:3], v4, s[0:1]
    s_endpgm
"""
        funcs_be = checker.parse_disassembly(bad_entry_inv)
        insns_be, lbls_be = funcs_be["tp_sum_residual_bf16_kernel"]
        viols_be, _, _ = checker.analyze_function_isa(
            "tp_sum_residual_bf16_kernel",
            insns_be,
            lbls_be,
            label="src/shelf/kernels/fused/tp_combine.hip",
        )
        self.assertTrue(any("SCOPE_DEV" in v for v in viols_be), viols_be)

    def test_scope_argument_must_be_direct_and_from_the_right_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "scripts" / "wrap.cuh"
            path.parent.mkdir()
            for src in (
                "__scoped_atomic_thread_fence(__ATOMIC_RELEASE, 5);",
                "__hip_atomic_load(p, __ATOMIC_RELAXED, 0x1u);",
                "#define BAD __HIP_MEMORY_SCOPE_SYSTEM\n__scoped_atomic_store_n(p, 4, order, BAD);",
                "#define F(x) __hip_atomic_load(p, order, x)",
                "#define F __scoped_atomic_thread_fence\nF(order, __HIP_MEMORY_SCOPE_AGENT);",
                "#define __MEMORY_SCOPE_SYSTEM 5",
                "template<int S> void f() { __hip_atomic_load(p, order, S); }",
                "using S = Bad; __scoped_atomic_thread_fence(order, S::value);",
                "__scoped_atomic_thread_fence(order, __MEMORY_SCOPE_SYSTEM + 5);",
                "__scoped_atomic_\\\nthread_fence /* x */ (order,\n__HIP_MEMORY_SCOPE_SYSTEM);",
                "#define F __scoped_ ## atomic_thread_fence(order, 5)",
                "__hip_atomic_store(p, f(a, b), order, __MEMORY_SCOPE_SYSTEM);",
            ):
                with self.subTest(src=src):
                    path.write_text(src, encoding="utf-8")
                    self.assertTrue(checker.check_source_memory_scope_hygiene(root))
            path.write_text(
                'auto doc = R"tag(" __hip_atomic_load(p, order, 5); ")tag";\n'
                '// ignored \\\n__hip_atomic_load(p, order, 5);\n'
                '#define F(p) __hip_atomic_store(p, \\\n'
                '__scoped_atomic_load_n(q, order, __MEMORY_SCOPE_DEVICE), order, '
                '(/* system */ __HIP_MEMORY_SCOPE_SYSTEM))\n',
                encoding="utf-8",
            )
            self.assertEqual(checker.check_source_memory_scope_hygiene(root), [])

    def test_required_objects_must_be_present_and_extractable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertTrue(checker.check_source_memory_scope_hygiene(root))
            src = checker.P2P_ELF_SOURCES[0]
            entries = [{"file": src, "output": f"{i}.o"} for i in (1, 1, 2)]
            _, targets, failures = checker.collect_hip_objects(entries, root)
            self.assertEqual(len(targets), 2)
            self.assertTrue(any(checker.COOP_ELF_SOURCES[0] in f for f in failures))
            obj = targets[0][1]
            obj.touch()
            with patch.object(checker.subprocess, "run") as run:
                run.return_value.returncode = 1
                run.return_value.stderr = "missing section"
                failures, _ = checker.inspect_hip_object(
                    obj, src, checker.ARCH_PROFILES["gfx1201"], {"objcopy": "unused"}, 0, 0
                )
            self.assertTrue(any(".hip_fatbin" in f for f in failures))

    def check_isa(self, name, body, label=""):
        insns, labels = checker.parse_disassembly(f"00000000 <{name}>:\n{body}")[name]
        return checker.analyze_function_isa(name, insns, labels, label=label)[0]

    def test_sys_payload_release_is_path_sensitive(self):
        body = """
    global_wb scope:SCOPE_SYS
    s_wait_storecnt 0x0
    buffer_store_b128 v0, v1, s[0:3], 0 scope:SCOPE_SYS
    s_wait_storecnt 0x0
    s_barrier_signal -1
    s_barrier_wait 0xffff
    s_cbranch_scc0 .Latomic
    flat_store_b32 v0, v1 scope:SCOPE_SYS
    global_inv scope:SCOPE_SYS
    s_endpgm
.Latomic:
    global_atomic_add_u32 v0, v1, v2 scope:SCOPE_DEV
    s_endpgm
"""
        name = "shelf_gpu_mcu_p2p_allreduce_burst"
        self.assertTrue(any("global_wb" in v for v in self.check_isa(name, body)))
        good = body.replace("s_barrier_signal", "global_wb scope:SCOPE_SYS\n    s_wait_storecnt_dscnt 0\n    s_barrier_signal")
        self.assertEqual(self.check_isa(name, good), [])
        self.assertTrue(any("storecnt" in v for v in self.check_isa(name, good.replace("dscnt 0", "dscnt 1"))))

    def test_buffer_poll_and_waits(self):
        body = """
.Lpoll:
    buffer_load_b32 v1, v0, s[0:3], 0 scope:SCOPE_SYS
    s_wait_loadcnt_dscnt 0x0
    buffer_inv scope:SCOPE_SYS
    s_cbranch_vccnz .Lpoll
    s_endpgm
"""
        self.assertEqual(self.check_isa("poll", body), [])
        bad = body.replace("buffer_inv scope:SCOPE_SYS", "global_inv scope:SCOPE_DEV")
        self.assertTrue(any("SCOPE_DEV" in v for v in self.check_isa("poll", bad)))
        self.assertTrue(any("loadcnt" in v for v in self.check_isa("poll", body.replace("dscnt 0x0", "dscnt 1"))))
        self.assertEqual(self.check_isa("poll", body.replace("s_wait_loadcnt_dscnt 0x0", "s_waitcnt vmcnt(0)")), [])

    def test_poll_wait_across_blocks(self):
        body = """
.Lloop:
    global_load_b32 v1, v0, s[0:1] scope:SCOPE_SYS
    s_wait_loadcnt 0
    s_cbranch_vccnz .Lloop
    global_inv scope:SCOPE_SYS
    s_endpgm
"""
        self.assertEqual(self.check_isa("poll", body), [])
        bad = body.replace("s_wait_loadcnt 0", "s_nop 0")
        self.assertTrue(any("loadcnt" in v for v in self.check_isa("poll", bad)))

    def test_peer_output_specializations_require_writeback(self):
        for name in (
            "moe_combine_vec8_kernelILb1E",
            "moe_combine_from_packed_vec8_kernelILb1E",
            "exl3_mul24_prefill_8a8_rb32_gemmd_kernelILi8ELi8ELj8ELj0ELb1ELj4ELb0E",
            "tp_hier_scatter3_u4_kernel",
        ):
            with self.subTest(name=name):
                self.assertTrue(any("global_wb" in v for v in self.check_isa(name, "    s_endpgm")))
        self.assertEqual(self.check_isa("moe_combine_vec8_kernelILb0E", "    s_endpgm"), [])

    def test_mixed_daemon_rejects_downgrade_before_sys_payload_only(self):
        name = "shelf_gpu_mcu_p2p_persistent_daemon"
        body = """
    global_load_b32 v1, v0, s[0:1] scope:SCOPE_DEV
    s_wait_loadcnt 0
    global_inv scope:SCOPE_DEV
    s_barrier_signal -1
    s_barrier_wait 0xffff
    global_inv scope:SCOPE_SYS
    global_load_b128 v[0:3], v4, off scope:SCOPE_SYS
    s_endpgm
"""
        self.assertEqual(self.check_isa(name, body), [])
        bad = body.replace("global_inv scope:SCOPE_SYS", "global_inv scope:SCOPE_DEV")
        self.assertTrue(any("SCOPE_DEV" in v for v in self.check_isa(name, bad)))

    def test_s4_isa_contracts_json_validates_repo_and_rejects_tamper(self):
        contracts, errs = checker.load_and_validate_isa_contracts(ROOT)
        self.assertEqual(errs, [], errs)
        self.assertIsNotNone(contracts)
        self.assertEqual(contracts["schema_version"], 1)
        self.assertEqual([r["id"] for r in contracts["rules"]], ["S1", "S2", "S3", "S4"])

        with tempfile.TemporaryDirectory() as tmp:
            import copy
            import json
            bad_path = Path(tmp) / "contracts.json"

            for idx, field, value in [
                (0, "symbol_patterns", []),
                (1, "require_wait_storecnt_before_64b_sys_store", False),
                (2, "require_kmcnt_zero_after_s_dcache_inv_before_s_load", False),
                (3, "require_contracts_freshness", False),
            ]:
                changed = copy.deepcopy(contracts)
                changed["rules"][idx][field] = value
                bad_path.write_text(json.dumps(changed))
                with self.subTest(field=field):
                    doc, errors = checker.load_and_validate_isa_contracts(ROOT, bad_path)
                    self.assertIsNone(doc)
                    self.assertTrue(any("全体 SHA-256" in e for e in errors))
            bad_path.write_bytes((ROOT / checker.DEFAULT_ISA_CONTRACTS_REL).read_bytes() + b" ")
            self.assertIsNone(checker.load_and_validate_isa_contracts(ROOT, bad_path)[0])

            tampered_sha = copy.deepcopy(contracts)
            first_key = next(iter(tampered_sha["source_sha256"]))
            tampered_sha["source_sha256"][first_key] = "0" * 64
            bad_path.write_text(json.dumps(tampered_sha), encoding="utf-8")
            _, e_sha = checker.load_and_validate_isa_contracts(ROOT, bad_path)
            self.assertTrue(any("S4 鮮度不一致" in m for m in e_sha), e_sha)

            tampered_schema = copy.deepcopy(contracts)
            tampered_schema["schema_version"] = 99
            bad_path.write_text(json.dumps(tampered_schema), encoding="utf-8")
            _, e_ver = checker.load_and_validate_isa_contracts(ROOT, bad_path)
            self.assertTrue(any("schema_version" in m for m in e_ver), e_ver)

            tampered_rules = copy.deepcopy(contracts)
            tampered_rules["rules"] = [r for r in tampered_rules["rules"] if r["id"] != "S2"]
            bad_path.write_text(json.dumps(tampered_rules), encoding="utf-8")
            _, e_rule = checker.load_and_validate_isa_contracts(ROOT, bad_path)
            self.assertTrue(any("S2" in m for m in e_rule), e_rule)

            bad_path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
            _, e_dup = checker.load_and_validate_isa_contracts(ROOT, bad_path)
            self.assertTrue(any("duplicate" in m for m in e_dup), e_dup)

    def test_s2_aql_producer_positive_and_negative_mutations(self):
        contracts, errs = checker.load_and_validate_isa_contracts(ROOT)
        self.assertEqual(errs, [])
        good_aql = """
0000000000001000 <shelf_gpu_mcu_fsm_kernel>:
    global_load_b32 v1, v0, s[0:1] scope:SCOPE_SYS
    s_wait_loadcnt 0x0
    global_inv scope:SCOPE_SYS
    global_wb scope:SCOPE_SYS
    s_wait_storecnt 0x0
    global_store_b32 v2, v3, s[2:3] scope:SCOPE_SYS
    global_wb scope:SCOPE_SYS
    s_wait_storecnt 0x0
    global_store_b64 v4, v[6:7], s[4:5] scope:SCOPE_SYS
    s_wait_storecnt 0x0
    global_store_b64 v8, v[10:11], s[6:7] scope:SCOPE_SYS
    s_dcache_inv
    s_wait_kmcnt 0x0
    s_load_b32 s10, s[0:1], 0x0
    s_endpgm
"""
        funcs = checker.parse_disassembly(good_aql)
        insns, lbls = funcs["shelf_gpu_mcu_fsm_kernel"]
        viols, _, _ = checker.analyze_function_isa(
            "shelf_gpu_mcu_fsm_kernel", insns, lbls, contracts=contracts
        )
        self.assertEqual(viols, [], viols)

        # 有効な公開が別経路にあっても、個々の降格を見逃さない。
        for reg in ("v2", "v4", "v8"):
            changed = "".join(
                line.replace("SCOPE_SYS", "SCOPE_DEV") if "store_b" in line and f" {reg}," in line
                else line for line in good_aql.splitlines(keepends=True)
            )
            with self.subTest(reg=reg):
                ins, labels = checker.parse_disassembly(changed)["shelf_gpu_mcu_fsm_kernel"]
                failures, _, _ = checker.analyze_function_isa(
                    "shelf_gpu_mcu_fsm_kernel", ins, labels, contracts=contracts
                )
                self.assertTrue(any("[S2]" in f and "降格" in f for f in failures), failures)

        for changed in (
            good_aql.replace("s[6:7] scope:SCOPE_SYS", "s[6:7]"),
            good_aql.replace("    s_dcache_inv", "    s_nop 0"),
            good_aql.replace("    global_wb scope:SCOPE_SYS", "    s_cbranch_scc0 .Lskip\n"
                             "    global_wb scope:SCOPE_SYS\n.Lskip:", 1),
        ):
            ins, labels = checker.parse_disassembly(changed)["shelf_gpu_mcu_fsm_kernel"]
            failures, _, _ = checker.analyze_function_isa(
                "shelf_gpu_mcu_fsm_kernel", ins, labels, contracts=contracts
            )
            self.assertTrue(any("[S2]" in f for f in failures), failures)

        for before in ("global_store_b32 v2", "global_store_b64 v4"):
            # 別のストアより前の古い書き戻しを再利用してはならない。
            changed = good_aql.replace(
                "    global_wb scope:SCOPE_SYS\n    s_wait_storecnt 0x0\n    " + before,
                "    global_wb scope:SCOPE_SYS\n    s_wait_storecnt 0x0\n"
                "    flat_store_b32 v[0:1], v6\n    s_branch .Lnext\n.Lnext:\n"
                "    s_wait_storecnt 0x0\n    " + before,
            )
            ins, labels = checker.parse_disassembly(changed)["shelf_gpu_mcu_fsm_kernel"]
            failures, _, _ = checker.analyze_function_isa(
                "shelf_gpu_mcu_fsm_kernel", ins, labels, contracts=contracts
            )
            self.assertTrue(any("[S2]" in f for f in failures), failures)

        # Negative mutation 1: drop s_wait_storecnt 0x0 before 64-bit HW Doorbell store
        bad_doorbell = good_aql.replace(
            "    s_wait_storecnt 0x0\n    global_store_b64 v8",
            "    s_nop 0\n    global_store_b64 v8",
        )
        insns_b1, lbls_b1 = checker.parse_disassembly(bad_doorbell)["shelf_gpu_mcu_fsm_kernel"]
        v_b1, _, _ = checker.analyze_function_isa(
            "shelf_gpu_mcu_fsm_kernel", insns_b1, lbls_b1, contracts=contracts
        )
        self.assertTrue(any("[S2]" in v and "64-bit SCOPE_SYS" in v for v in v_b1), v_b1)

        # Negative mutation 2: drop global_wb scope:SCOPE_SYS before 32-bit dw0 publish
        bad_dw0 = good_aql.replace(
            "    global_wb scope:SCOPE_SYS\n    s_wait_storecnt 0x0\n    global_store_b32 v2",
            "    s_nop 0\n    global_store_b32 v2",
        )
        insns_b2, lbls_b2 = checker.parse_disassembly(bad_dw0)["shelf_gpu_mcu_fsm_kernel"]
        v_b2, _, _ = checker.analyze_function_isa(
            "shelf_gpu_mcu_fsm_kernel", insns_b2, lbls_b2, contracts=contracts
        )
        self.assertTrue(any("[S2]" in v and "DW0" in v for v in v_b2), v_b2)

        # Negative mutation 3: remove global_inv scope:SCOPE_SYS completely
        bad_no_inv = good_aql.replace("    global_inv scope:SCOPE_SYS\n", "")
        insns_b3, lbls_b3 = checker.parse_disassembly(bad_no_inv)["shelf_gpu_mcu_fsm_kernel"]
        v_b3, _, _ = checker.analyze_function_isa(
            "shelf_gpu_mcu_fsm_kernel", insns_b3, lbls_b3, contracts=contracts
        )
        self.assertTrue(any("[S2]" in v and "global_inv" in v for v in v_b3), v_b3)

    def test_s3_s_dcache_inv_requires_wait_kmcnt_before_s_load_or_exit(self):
        good_s3 = """
    s_dcache_inv
    s_wait_kmcnt 0x0
    s_load_b32 s4, s[0:1], 0x0
    s_endpgm
"""
        self.assertEqual(self.check_isa("worker_scalar_ok", good_s3), [])

        bad_sload = """
    s_dcache_inv
    s_load_b32 s4, s[0:1], 0x0
    s_wait_kmcnt 0x0
    s_endpgm
"""
        v_load = self.check_isa("worker_scalar_bad_load", bad_sload)
        self.assertTrue(any("[S3]" in v and "s_load_b32" in v for v in v_load), v_load)

        bad_branch_sload = """
    s_dcache_inv
    s_cbranch_scc0 .Lskip_wait
    s_wait_kmcnt 0x0
.Lskip_wait:
    s_load_b64 s[4:5], s[0:1], 0x0
    s_endpgm
"""
        v_br = self.check_isa("worker_scalar_bad_branch", bad_branch_sload)
        self.assertTrue(any("[S3]" in v and "s_load_b64" in v for v in v_br), v_br)

        for op in ("s_buffer_load_b32", "s_swappc_b64", "s_dcache_inv"):
            with self.subTest(op=op):
                body = bad_branch_sload.replace("s_load_b64", op)
                self.assertTrue(any("[S3]" in v for v in self.check_isa("worker", body)))

        bad_missing_wait = """
    s_dcache_inv
    s_endpgm
"""
        v_end = self.check_isa("worker_scalar_missing_wait", bad_missing_wait)
        self.assertTrue(any("[S3]" in v and "s_wait_kmcnt 0x0" in v for v in v_end), v_end)

    def test_phase2_abort_guard_and_flag_scope(self):
        rel = "src/shelf/runtime/tp/hip_peer_tp_transport.hip"
        poll = "while (!p2p_poll_epoch32_reached_sys(p, seq)) { if (p2p_abort_observed_sys(aborted)) return; }"
        self.assertEqual(checker.check_p2p_poll_source(rel, poll), [])
        for bad in (poll.replace("aborted", "nullptr"), poll.replace("p2p_abort_observed_sys", "other"),
                    "__threadfence_system();", "__hip_atomic_load(p, order, scope);"):
            self.assertTrue(checker.check_p2p_poll_source(rel, bad))
        contracts, errs = checker.load_and_validate_isa_contracts(ROOT)
        self.assertEqual(errs, [])
        name = "tp_hier_wait_done_kernel"
        body = """
0000000000004000 <tp_hier_wait_done_kernel>:
.Lspin:
    global_load_b32 v1, v0, s[0:1] scope:SCOPE_SYS
    s_wait_loadcnt 0
    global_inv scope:SCOPE_SYS
    global_load_b32 v2, v0, s[2:3] scope:SCOPE_SYS
    s_wait_loadcnt 0
    global_inv scope:SCOPE_SYS
    s_sleep 2
    s_cbranch_scc0 .Lspin
    s_endpgm
"""
        def analyze(text):
            insns, labels = checker.parse_disassembly(text)[name]
            return checker.analyze_function_isa(name, insns, labels, contracts=contracts)[0]
        self.assertEqual(analyze(body), [])
        for bad in (body.replace("SCOPE_SYS", "SCOPE_DEV", 1),
                    body.replace("global_load_b32 v2", "s_nop"),
                    body.replace("global_inv scope:SCOPE_SYS", "s_nop 0", 1)):
            self.assertTrue(any("[S1]" in v for v in analyze(bad)))

    def test_phase2_p2p_and_shutdown_bridge_contracts_registered(self):
        contracts, errs = checker.load_and_validate_isa_contracts(ROOT)
        self.assertEqual(errs, [], errs)
        self.assertIsNotNone(contracts)
        self.assertIn("formal/gpu_mcu/ShelfMcu/P2pProtocolSafety.lean", contracts["source_sha256"])
        self.assertIn("formal/gpu_mcu/ShelfMcu/ShutdownBridge.lean", contracts["source_sha256"])
        s1 = checker.contract_rule_by_id(contracts, "S1")
        self.assertIsNotNone(s1)
        for pat in (
            "*tp4_oneshot_ar_bf16_kernel*",
            "*tp4_twoshot_ti8_ar_bf16_kernel*",
            "*tp2_intra_ar_bf16_kernel*",
            "*tp_hier_signal_done_kernel*",
        ):
            self.assertIn(pat, s1["symbol_patterns"])

        bad_tp4 = """
0000000000004000 <tp4_oneshot_ar_bf16_kernel>:
    global_store_b128 v0, v[4:7], s[0:1]
    s_wait_storecnt 0x0
    s_barrier_signal -1
    s_barrier_wait 0xffff
    global_store_b32 v0, v2, s[2:3] scope:SCOPE_SYS
    s_endpgm
"""
        insns, lbls = checker.parse_disassembly(bad_tp4)["tp4_oneshot_ar_bf16_kernel"]
        viols, _, _ = checker.analyze_function_isa(
            "tp4_oneshot_ar_bf16_kernel", insns, lbls, contracts=contracts
        )
        self.assertTrue(any("global_wb scope:SCOPE_SYS" in v for v in viols), viols)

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
