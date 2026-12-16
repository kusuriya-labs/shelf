#!/usr/bin/env python3
"""tools/analyze_kernel_isa.py の CPU 単体テスト。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "tools" / "analyze_kernel_isa.py"

SPEC = importlib.util.spec_from_file_location("analyze_kernel_isa", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
isa_tool = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = isa_tool
SPEC.loader.exec_module(isa_tool)


SYNTH_NOTES = """\
amdhsa.kernels:
  - .agpr_count:     0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 128
    .max_flat_workgroup_size: 256
    .name:           synth_gemm_wmma_kernel
    .private_segment_fixed_size: 0
    .reqd_workgroup_size:
      - 256
      - 1
      - 1
    .sgpr_count:     64
    .sgpr_spill_count: 0
    .uses_dynamic_stack: false
    .vgpr_count:     144
    .vgpr_spill_count: 0
    .wavefront_size: 32
  - .agpr_count:     0
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 64
    .max_flat_workgroup_size: 256
    .name:           synth_waterfall_kernel
    .private_segment_fixed_size: 0
    .sgpr_count:     48
    .sgpr_spill_count: 0
    .uses_dynamic_stack: false
    .vgpr_count:     72
    .vgpr_spill_count: 0
    .wavefront_size: 32
...
"""


class TestAnalyzeKernelIsa(unittest.TestCase):
    def test_parse_amdhsa_notes_and_occupancy_rdna4(self):
        metas, err = isa_tool.parse_amdhsa_notes(SYNTH_NOTES, cxxfilt_bin=None, source="synth.o")
        self.assertIsNone(err)
        self.assertIsNotNone(metas)
        assert metas is not None
        self.assertEqual(len(metas), 2)

        gemm = metas[0]
        self.assertEqual(gemm.name, "synth_gemm_wmma_kernel")
        self.assertEqual(gemm.vgpr_count, 144)
        self.assertEqual(gemm.lds_size, 32768)
        self.assertEqual(gemm.workgroup_size, 256)
        self.assertEqual(gemm.reqd_workgroup_size, (256, 1, 1))

        occ_1201 = isa_tool.compute_occupancy(gemm, isa_tool.ARCH_PROFILES["gfx1201"])
        self.assertEqual(occ_1201.vgpr_aligned, 144)
        self.assertEqual(occ_1201.vgpr_max_waves_per_simd, 10)
        self.assertEqual(occ_1201.ctas_per_wgp, 4)
        self.assertAlmostEqual(occ_1201.waves_per_simd, 8.0)
        self.assertEqual(occ_1201.limiter, "lds")

        wf_meta = metas[1]
        occ_wf = isa_tool.compute_occupancy(wf_meta, isa_tool.ARCH_PROFILES["gfx1200"])
        self.assertEqual(occ_wf.vgpr_max_waves_per_simd, 16)
        self.assertAlmostEqual(occ_wf.waves_per_simd, 16.0)
        self.assertEqual(occ_wf.limiter, "wave")

    def test_waterfall_true_positive_and_non_loop_false_positive_avoidance(self):
        disasm = """\
0000000000000000 <true_waterfall_kernel>:
    s_mov_b32 s10, exec_lo
.Lwf_head:
    v_readfirstlane_b32 s4, v2
    v_cmp_eq_u32_e32 vcc_lo, s4, v2
    s_and_saveexec_b32 s11, vcc_lo
    s_load_b128 s[12:15], s[4:5], 0x0
    s_wait_kmcnt 0x0
    s_xor_b32 exec_lo, exec_lo, s11
    s_cbranch_execnz .Lwf_head
    s_mov_b32 exec_lo, s10
    s_endpgm

0000000000000100 <non_loop_readfirstlane_kernel>:
    v_readfirstlane_b32 s4, v0
    v_cmp_lt_u32_e32 vcc_lo, v0, 16
    s_and_saveexec_b32 s5, vcc_lo
    s_cbranch_execz .Lskip
    ds_store_b32 v1, v2
.Lskip:
    s_or_b32 exec_lo, exec_lo, s5
.Lkloop:
    v_readfirstlane_b32 s6, v3
    v_wmma_f32_16x16x16_bf16 v[0:7], v[8:15], v[16:23], v[0:7]
    s_add_u32 s7, s7, -1
    s_cmp_lg_u32 s7, 0
    s_cbranch_scc1 .Lkloop
    s_endpgm
"""
        funcs = isa_tool.parse_disassembly(disasm)
        tp_insns, tp_lbls = funcs["true_waterfall_kernel"]
        wfs_tp = isa_tool.detect_waterfall_loops(tp_insns, tp_lbls)
        self.assertEqual(len(wfs_tp), 1)
        self.assertEqual(wfs_tp[0].backedge_op, "s_cbranch_execnz")
        self.assertEqual(wfs_tp[0].insn_count, 7)

        fp_insns, fp_lbls = funcs["non_loop_readfirstlane_kernel"]
        wfs_fp = isa_tool.detect_waterfall_loops(fp_insns, fp_lbls)
        self.assertEqual(wfs_fp, [])

    def test_waterfall_numeric_objdump_backedge_detection(self):
        objdump_like = """\
0000000000001000 <numeric_waterfall>:
    s_mov_b32 s10, exec_lo                                 // 000000001000: BE8A017E
    v_readfirstlane_b32 s4, v2                             // 000000001004: 7E080502
    v_cmp_eq_u32_e32 vcc_lo, s4, v2                        // 000000001008: 7D940404
    s_and_saveexec_b32 s11, vcc_lo                         // 00000000100C: BE8B246A
    s_load_b32 s12, s[4:5], 0x0                            // 000000001010: F4000302 F8000000
    s_wait_kmcnt 0x0                                       // 000000001018: BF8CC07F
    s_xor_b32 exec_lo, exec_lo, s11                        // 00000000101C: 897E0B7E
    s_cbranch_execnz 65528                                 // 000000001020: BF89FFF8 <numeric_waterfall+0x4>
    s_mov_b32 exec_lo, s10                                 // 000000001024: BE8E010A
    s_endpgm                                               // 000000001028: BFB00000

0000000000002000 <divergent_for_loop_not_waterfall>:
    v_readfirstlane_b32 s4, v1                             // 000000002000: 7E080501
    v_fmac_f32_e32 v10, v11, v12                           // 000000002004: 5614190B
    v_add_nc_u32_e32 v7, 32, v7                            // 000000002008: 4A0E0EA0
    v_cmp_ge_u32_e64 s2, v7, v13                           // 00000000200C: D44E0002 02021B07
    s_or_b32 s5, s2, s5                                    // 000000002014: 8C050502
    s_and_not1_b32 exec_lo, exec_lo, s5                    // 000000002018: 917E057E
    s_cbranch_execnz 65530                                 // 00000000201C: BFA6FFFA <divergent_for_loop_not_waterfall+0x4>
    s_endpgm                                               // 000000002020: BFB00000
"""
        funcs = isa_tool.parse_disassembly(objdump_like)
        insns, lbls = funcs["numeric_waterfall"]
        wfs = isa_tool.detect_waterfall_loops(insns, lbls)
        self.assertEqual(len(wfs), 1)
        self.assertEqual(wfs[0].start_pc, 0x1004)
        self.assertEqual(wfs[0].end_pc, 0x1020)

        d_insns, d_lbls = funcs["divergent_for_loop_not_waterfall"]
        self.assertEqual(isa_tool.detect_waterfall_loops(d_insns, d_lbls), [])

        outer_loop_no_wf = """\
0000000000003000 <outer_execnz_not_waterfall>:
.Louter:
    s_lshl_b32 s4, s5, 8
    v_readfirstlane_b32 s6, v2
    v_cmp_eq_u32_e32 vcc_lo, 0, v2
    s_and_saveexec_b32 s7, vcc_lo
    ds_store_b32 v1, v3
    s_or_b32 exec_lo, exec_lo, s7
    s_load_b32 s8, s[0:1], 0x0
    s_wait_kmcnt 0x0
    s_cbranch_execnz .Louter
    s_endpgm
"""
        o_funcs = isa_tool.parse_disassembly(outer_loop_no_wf)
        o_insns, o_lbls = o_funcs["outer_execnz_not_waterfall"]
        self.assertEqual(isa_tool.detect_waterfall_loops(o_insns, o_lbls), [])

    def test_k_loop_minimal_extraction_excludes_epilogue_and_counts_categories(self):
        disasm = """\
0000000000002000 <kloop_gemm_kernel>:
.Louter:
    s_mov_b32 s2, 16
.Lkloop:
    global_load_b128 v[24:27], v[0:1], off
    ds_load_b128 v[8:11], v2
    ds_load_b128 v[16:19], v3
    s_wait_dscnt 0x0
    v_mul_lo_u32 v4, v5, v6
    v_add_nc_u32 v4, v4, v7
    v_wmma_f32_16x16x16_bf16 v[0:7], v[8:15], v[16:23], v[0:7]
    v_wmma_f32_16x16x16_bf16 v[0:7], v[8:15], v[16:23], v[0:7]
    s_wait_loadcnt 0x0
    ds_store_b128 v30, v[24:27]
    s_barrier_signal -1
    s_barrier_wait 0xffff
    s_add_co_i32 s2, s2, -1
    s_cmp_lg_i32 s2, 0
    s_cbranch_scc1 .Lkloop
    s_add_co_i32 s3, s3, -1
    s_cmp_lg_i32 s3, 0
    s_cbranch_scc1 .Louter
.Lepilogue:
    v_cvt_pk_bf16_f32 v0, v0, v1
    global_store_b128 v[28:29], v[0:3], off
    s_endpgm
"""
        funcs = isa_tool.parse_disassembly(disasm)
        insns, lbls = funcs["kloop_gemm_kernel"]
        loops = isa_tool.extract_anchor_loops("kloop_gemm_kernel", insns, lbls, anchor="v_wmma")
        self.assertEqual(len(loops), 1)
        lp = loops[0]
        self.assertEqual(lp.total_insns, 15)
        self.assertEqual(lp.anchor_count, 2)
        self.assertEqual(lp.counts["WMMA"], 2)
        self.assertEqual(lp.counts["VALU"], 2)
        self.assertEqual(lp.counts["SALU"], 2)
        self.assertEqual(lp.counts["LDS"], 3)
        self.assertEqual(lp.counts["VMEM"], 1)
        self.assertEqual(lp.counts["WAIT"], 4)
        self.assertEqual(lp.counts["BRANCH"], 1)
        self.assertEqual(lp.counts["SCRATCH"], 0)
        self.assertEqual(lp.s_wait_only_count, 2)
        self.assertEqual(lp.s_wait_mem_count, 2)
        self.assertEqual(lp.s_wait_alu_count, 0)
        self.assertEqual(lp.barrier_count, 2)
        self.assertEqual(sum(lp.counts.values()), lp.total_insns)
        diag_codes = {d["code"] for d in lp.diagnoses}
        self.assertIn("WAIT_HEAVY", diag_codes)
        self.assertIn("VALU_HEAVY", diag_codes)

    def test_rocprof_csv_aggregation_and_idle_gap_culprits(self):
        csv_text = "\n".join([
            "Kind,Agent_Id,Queue_Id,Stream_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Grid_Size_X,Grid_Size_Y,Grid_Size_Z,Workgroup_Size_X,Workgroup_Size_Y,Workgroup_Size_Z",
            "KERNEL_DISPATCH,1,1,1,exl3_prefill_gemm,1000000,1100000,128,1,1,256,1,1",
            "KERNEL_DISPATCH,1,1,1,rmsnorm_kernel,1115000,1135000,64,1,1,256,1,1",
            "KERNEL_DISPATCH,1,1,1,exl3_prefill_gemm,1140000,1260000,128,1,1,256,1,1",
            "KERNEL_DISPATCH,1,1,1,rmsnorm_kernel,1285000,1305000,64,1,1,256,1,1",
            "KERNEL_DISPATCH,1,1,1,gdn_prefill_kernel,1310000,1360000,32,1,1,128,1,1",
        ])
        events, err = isa_tool.parse_rocprof_csv_text(csv_text)
        self.assertIsNone(err)
        assert events is not None
        self.assertEqual(len(events), 5)

        report, a_err = isa_tool.analyze_trace_events(events)
        self.assertIsNone(a_err)
        assert report is not None

        s = report["summary"]
        self.assertEqual(s["dispatches"], 5)
        self.assertAlmostEqual(s["wall_us"], 360.0)
        self.assertAlmostEqual(s["busy_union_us"], 310.0)
        self.assertAlmostEqual(s["total_idle_gap_us"], 50.0)
        self.assertEqual(s["idle_gap_count"], 4)

        k0 = report["kernels"][0]
        self.assertEqual(k0["kernel"], "exl3_prefill_gemm")
        self.assertEqual(k0["grid"], "(128,1,1)")
        self.assertEqual(k0["calls"], 2)
        self.assertAlmostEqual(k0["total_us"], 220.0)
        self.assertAlmostEqual(k0["median_us"], 110.0)

        g0 = report["idle_gaps"][0]
        self.assertEqual(g0["prev_kernel"], "exl3_prefill_gemm")
        self.assertEqual(g0["next_kernel"], "rmsnorm_kernel")
        self.assertEqual(g0["count"], 2)
        self.assertAlmostEqual(g0["total_us"], 40.0)
        self.assertAlmostEqual(g0["median_us"], 20.0)

    def test_rocprof_json_and_burst_segmentation(self):
        payload = {
            "rocprofiler-sdk-tool": [
                {
                    "kernel_symbols": [
                        {"kernel_id": 1, "formatted_kernel_name": "kernel_a(float*)"},
                        {"kernel_id": 2, "formatted_kernel_name": "kernel_b(float*)"},
                    ],
                    "buffer_records": {
                        "kernel_dispatch": [
                            {
                                "dispatch_info": {
                                    "kernel_id": 1,
                                    "grid_size": {"x": 32, "y": 1, "z": 1},
                                    "workgroup_size": {"x": 256, "y": 1, "z": 1},
                                },
                                "start_timestamp": 1_000_000,
                                "end_timestamp": 1_050_000,
                            },
                            {
                                "dispatch_info": {
                                    "kernel_id": 2,
                                    "grid_size": {"x": 16, "y": 1, "z": 1},
                                    "workgroup_size": {"x": 128, "y": 1, "z": 1},
                                },
                                "start_timestamp": 20_000_000,
                                "end_timestamp": 20_100_000,
                            },
                            {
                                "dispatch_info": {
                                    "kernel_id": 1,
                                    "grid_size": {"x": 32, "y": 1, "z": 1},
                                    "workgroup_size": {"x": 256, "y": 1, "z": 1},
                                },
                                "start_timestamp": 20_120_000,
                                "end_timestamp": 20_220_000,
                            },
                        ]
                    },
                }
            ]
        }
        events, err = isa_tool.parse_rocprof_json_text(json.dumps(payload))
        self.assertIsNone(err)
        assert events is not None
        report, a_err = isa_tool.analyze_trace_events(events, split_gap_ms=5.0, burst_index=-1)
        self.assertIsNone(a_err)
        assert report is not None
        self.assertEqual(len(report["bursts"]), 2)
        self.assertEqual(report["summary"]["dispatches"], 2)
        self.assertAlmostEqual(report["summary"]["total_idle_gap_us"], 20.0)

    def test_cli_fail_closed_on_empty_inputs_and_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            empty_csv = tdir / "empty.csv"
            empty_csv.write_text("Kernel_Name,Start_Timestamp,End_Timestamp\n", encoding="utf-8")

            r_empty_trace = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "trace", str(empty_csv)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_empty_trace.returncode, 0)

            r_no_input = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "resources"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_no_input.returncode, 0)

            r_missing_file = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "resources", str(tdir / "nonexistent.hip.o")],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_missing_file.returncode, 0)

            synth_s = tdir / "synth.s"
            synth_s.write_text(
                SYNTH_NOTES
                + "\n0000000000000000 <synth_gemm_wmma_kernel>:\n"
                + ".L0:\n"
                + "    v_wmma_f32_16x16x16_bf16 v[0:7], v[8:15], v[16:23], v[0:7]\n"
                + "    s_add_co_i32 s2, s2, -1\n"
                + "    s_cmp_lg_i32 s2, 0\n"
                + "    s_cbranch_scc1 .L0\n"
                + "    s_endpgm\n",
                encoding="utf-8",
            )

            r_zero_filter = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "resources", str(synth_s), "--filter", "does_not_match"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_zero_filter.returncode, 0)

            r_res_json = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "resources", str(synth_s), "--json"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_res_json.returncode, 0, msg=r_res_json.stderr)
            res_data = json.loads(r_res_json.stdout)
            self.assertTrue(res_data["ok"])
            self.assertEqual(res_data["kernels"][0]["vgpr"], 144)

            r_loop_json = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "loop", str(synth_s), "--anchor", "v_wmma", "--json"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_loop_json.returncode, 0, msg=r_loop_json.stderr)
            loop_data = json.loads(r_loop_json.stdout)
            self.assertTrue(loop_data["ok"])
            self.assertEqual(loop_data["loops"][0]["counts"]["WMMA"], 1)

            r_no_anchor = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "loop", str(synth_s), "--anchor", "ds_load"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_no_anchor.returncode, 0)

    def test_waterfall_inside_wmma_loop_and_alternate_anchor(self):
        disasm = """\
0000000000003000 <mixed_loop_kernel>:
.Lkloop:
    global_load_b128 v[20:23], v[0:1], off
    s_mov_b32 s10, exec_lo
.Lwf:
    v_readfirstlane_b32 s4, v2
    v_cmp_eq_u32_e32 vcc_lo, s4, v2
    s_and_saveexec_b32 s11, vcc_lo
    s_load_b64 s[12:13], s[4:5], 0x0
    s_wait_kmcnt 0x0
    s_xor_b32 exec_lo, exec_lo, s11
    s_cbranch_execnz .Lwf
    s_mov_b32 exec_lo, s10
    v_wmma_f32_16x16x16_bf16 v[0:7], v[8:15], v[16:23], v[0:7]
    s_add_co_i32 s2, s2, -1
    s_cmp_lg_i32 s2, 0
    s_cbranch_scc1 .Lkloop
    s_endpgm
"""
        funcs = isa_tool.parse_disassembly(disasm)
        insns, lbls = funcs["mixed_loop_kernel"]
        loops = isa_tool.extract_anchor_loops("mixed_loop_kernel", insns, lbls, anchor="v_wmma")
        self.assertEqual(len(loops), 1)
        self.assertEqual(len(loops[0].waterfalls_in_loop), 1)
        codes = {d["code"] for d in loops[0].diagnoses}
        self.assertIn("WATERFALL_IN_LOOP", codes)

        g_loops = isa_tool.extract_anchor_loops("mixed_loop_kernel", insns, lbls, anchor="global_load")
        self.assertEqual(len(g_loops), 1)
        self.assertEqual(g_loops[0].anchor_count, 1)

    def test_overlapping_streams_idle_gap_and_max_gap_filter(self):
        csv_text = "\n".join([
            "Kernel_Name,Start_Timestamp,End_Timestamp,Grid_Size_X,Grid_Size_Y,Grid_Size_Z",
            "k_a,1000000,1100000,32,1,1",
            "k_b,1050000,1150000,16,1,1",
            "k_c,1170000,1200000,8,1,1",
            "k_a,2200000,2300000,32,1,1",
        ])
        events, err = isa_tool.parse_rocprof_csv_text(csv_text)
        self.assertIsNone(err)
        assert events is not None
        report, a_err = isa_tool.analyze_trace_events(events, max_gap_us=500.0)
        self.assertIsNone(a_err)
        assert report is not None
        s = report["summary"]
        self.assertAlmostEqual(s["busy_union_us"], 280.0)
        self.assertAlmostEqual(s["total_idle_gap_us"], 20.0)
        self.assertEqual(s["excluded_large_gap_count"], 1)
        self.assertAlmostEqual(s["excluded_large_gap_us"], 1000.0)
        self.assertEqual(report["idle_gaps"][0]["prev_kernel"], "k_b")
        self.assertEqual(report["idle_gaps"][0]["next_kernel"], "k_c")

    def test_missing_disassembly_and_wrong_arch_fail(self):
        arch = isa_tool.ARCH_PROFILES["gfx1200"]
        result = subprocess.CompletedProcess([], 0, stdout=SYNTH_NOTES, stderr="")
        empty = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with patch.object(isa_tool.subprocess, "run", side_effect=[result, empty]):
            bundles, err = isa_tool.inspect_single_hsaco(
                Path("sample.hsaco"), "sample", arch, {"readelf": "readelf", "objdump": "objdump"}
            )
        self.assertIsNone(bundles)
        self.assertIn("synth_gemm_wmma_kernel", err)
        notes = SYNTH_NOTES + "amdhsa.target: amdgcn-amd-amdhsa--gfx1201\n"
        self.assertIsNone(isa_tool.parse_amdhsa_notes(notes, arch=arch.name)[0])

    def test_resources_gate_before_top_and_empty_assembly(self):
        with tempfile.TemporaryDirectory() as tmp:
            asm = Path(tmp) / "input.s"
            args = [sys.executable, str(SCRIPT_PATH), "resources", str(asm),
                    "--fail-on-waterfall", "--top", "1", "--json"]
            asm.write_text(SYNTH_NOTES + """
00000000 <synth_gemm_wmma_kernel>:
    s_endpgm
00000100 <synth_waterfall_kernel>:
.Lhead:
    v_readfirstlane_b32 s4, v2
    v_cmp_eq_u32_e32 vcc_lo, s4, v2
    s_and_saveexec_b32 s11, vcc_lo
    s_xor_b32 exec_lo, exec_lo, s11
    s_cbranch_execnz .Lhead
    s_endpgm
""", encoding="utf-8")
            result = subprocess.run(args, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            report = json.loads(result.stdout)
            self.assertFalse(report["ok"])
            self.assertEqual(report["summary"]["total_waterfalls"], 1)
            self.assertEqual(report["kernels"][0]["waterfall_count"], 0)
            for body in ("00000000 <empty>:\n",
                         "amdhsa.kernels:\n  - .name: broken\n...\n00000000 <broken>:\n    s_endpgm\n"):
                asm.write_text(body, encoding="utf-8")
                result = subprocess.run(args, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(json.loads(result.stdout)["ok"])

    def test_trace_integer_precision_and_invalid_window(self):
        raw = "Kernel_Name,Start_Timestamp,End_Timestamp\na,9007199254740992,9007199254740993\n"
        events, err = isa_tool.parse_rocprof_csv_text(raw)
        self.assertIsNone(err)
        self.assertEqual(events[0].end_ns - events[0].start_ns, 1)
        self.assertIsNone(isa_tool.analyze_trace_events(events, burst_index=-1)[0])
        self.assertIsNone(isa_tool.parse_rocprof_csv_text(raw + "b,2,1\n")[0])

    def test_parse_amdhsa_notes_fails_on_missing_field(self):
        bad_notes = "amdhsa.kernels:\n  - .name: broken_kernel\n    .vgpr_count: 32\n...\n"
        metas, err = isa_tool.parse_amdhsa_notes(bad_notes)
        self.assertIsNone(metas)
        self.assertIsNotNone(err)


if __name__ == "__main__":
    unittest.main()
