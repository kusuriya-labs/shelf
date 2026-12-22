#!/usr/bin/env python3
"""RDNA4 (gfx1201 / gfx1200) GASP x Tiresias static kernel runtime & speedup predictor.

Decomposes AMDGPU disassembly into s_barrier-delimited phases (Tiresias),
evaluates per-pipe costs using a one-time hardware calibration profile
(r9700_gfx1201.json) with measured pair-overlap constants (alpha), applies
busiest-WGP wave quantization and Little's Law occupancy latency hiding,
enforces Tiresias-style refusal/caveat rules, and computes GASP-style
relative speedup S = T_ref / T_cand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any


DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent / "profiles" / "r9700_gfx1201.json"

FALLBACK_R9700_PROFILE: dict[str, Any] = {
    "schema": "shelf.hw_profile.v1",
    "arch": "gfx1201",
    "provenance": "spec_fallback",
    "device": {
        "name": "AMD Radeon AI PRO R9700 (spec fallback)",
        "gcn_arch_name": "gfx1201",
        "wgps": 32,
        "cus": 64,
        "simds_per_wgp": 4,
        "wave_size": 32,
        "max_threads_per_wgp": 2048,
        "lds_per_wgp_bytes": 131072,
        "l2_cache_bytes": 8388608,
        "l3_mall_bytes": 67108864,
        "clock_ghz": 2.92,
    },
    "memory": {
        "hbm_read_gbps": 620.0,
        "hbm_write_gbps": 540.0,
        "hbm_copy_gbps": 580.0,
        "l3_mall_bw_gbps": 1300.0,
        "l2_bw_gbps": 2800.0,
        "l1_bw_gbps": 8000.0,
        "l1_lat_ns": 15.0,
        "l2_lat_ns": 65.0,
        "l3_lat_ns": 140.0,
        "hbm_lat_ns": 260.0,
    },
    "lds": {
        "bw_gbps_total": 12000.0,
        "bw_gbps_per_wgp": 375.0,
        "bank_conflict_curve": {
            "1": 1.0,
            "2": 1.85,
            "4": 3.5,
            "8": 6.8,
            "16": 13.0,
            "32": 25.0,
        },
    },
    "compute": {
        "valu_fp32_tflops": 47.0,
        "valu_fp16_tflops": 94.0,
        "valu_int32_mul24_tops": 47.0,
        "wmma_bf16_tflops": 180.0,
        "wmma_fp8_tflops": 360.0,
        "wmma_i8_tops": 360.0,
        "salu_ginst_per_s": 350.0,
        "wmma_bf16_cycles_per_wave_inst_per_wgp": 4.2,
        "wmma_fp8_cycles_per_wave_inst_per_wgp": 2.1,
        "wmma_i8_cycles_per_wave_inst_per_wgp": 2.1,
        "valu_cycles_per_wave_inst_per_wgp": 0.5,
        "salu_cycles_per_wave_inst_per_wgp": 0.27,
        "barrier_4wave_ns": 25.0,
        "barrier_8wave_ns": 35.0,
    },
    "pair_overlap": {
        "wmma_hbm": {"alpha": 0.75, "beta": 0.25},
        "valu_hbm": {"alpha": 0.70, "beta": 0.30},
        "wmma_lds": {"alpha": 0.65, "beta": 0.35},
        "valu_lds": {"alpha": 0.65, "beta": 0.35},
    },
    "launch_sync": {
        "empty_launch_us": 2.5,
        "stream_sync_roundtrip_us": 18.0,
        "hip_graph_1node_sync_us": 16.0,
        "hip_graph_256node_sync_us": 260.0,
        "hip_graph_per_node_us": 0.95,
        "coop_launch_sync_us": 22.0,
        "coop_launch_async_us": 3.5,
    },
}

RE_SMOV_IMM = re.compile(r"^(s\d+),\s*(0x[0-9a-fA-F]+|\d+)\b")
RE_SREG = re.compile(r"\b(s\d+)\b")


def load_hw_profile(profile_path: Path | str | None = None) -> dict[str, Any]:
    if profile_path is not None:
        p = Path(profile_path)
        if not p.is_file():
            raise FileNotFoundError(f"Hardware profile not found: {p}")
        return json.loads(p.read_text(encoding="utf-8"))
    if DEFAULT_PROFILE_PATH.is_file():
        return json.loads(DEFAULT_PROFILE_PATH.read_text(encoding="utf-8"))
    return json.loads(json.dumps(FALLBACK_R9700_PROFILE))


def parse_mem_bytes_per_lane(op: str) -> int:
    if op.startswith(("s_load_", "s_buffer_load_", "s_store_", "s_buffer_store_")):
        if "b512" in op:
            return 64
        if "b256" in op:
            return 32
        if "b128" in op:
            return 16
        if "b64" in op:
            return 8
        return 4
    if "b128" in op or "dwordx4" in op or "2addr_b64" in op:
        return 16
    if "b96" in op or "dwordx3" in op:
        return 12
    if "b64" in op or "dwordx2" in op or "2addr_b32" in op:
        return 8
    if "b32" in op or "dword" in op or "f32" in op or "u32" in op or "i32" in op:
        return 4
    if "b16" in op or "d16" in op or "u16" in op or "i16" in op or "short" in op:
        return 2
    if "b8" in op or "u8" in op or "i8" in op or "ubyte" in op or "sbyte" in op:
        return 1
    return 4


def classify_pipe(op: str, ops: str) -> tuple[str, int]:
    if op.startswith(("v_wmma_", "v_swmmac_")):
        if "fp8" in op or "bf8" in op:
            return "WMMA_FP8", 0
        if "iu8" in op or "i8" in op or "iu4" in op:
            return "WMMA_I8", 0
        return "WMMA_BF16", 0
    if op.startswith("scratch_"):
        return "SCRATCH", parse_mem_bytes_per_lane(op)
    if op == "s_barrier_wait" or op == "s_barrier":
        return "BARRIER", 0
    if op.startswith("s_barrier_signal"):
        return "BARRIER_SIGNAL", 0
    if op == "s_wait_dscnt":
        return "WAIT_LDS", 0
    if op in ("s_wait_alu", "s_delay_alu", "s_sleep"):
        return "WAIT_ALU", 0
    if op.startswith(("s_wait_", "s_waitcnt")):
        return "WAIT_MEM", 0
    if op == "s_branch" or op == "s_endpgm" or op.startswith(
        ("s_cbranch_", "s_setpc_", "s_swappc_", "s_call_", "s_rfe_", "s_trap")
    ):
        return "BRANCH", 0
    if op.startswith("ds_"):
        b = parse_mem_bytes_per_lane(op)
        if any(k in op for k in ("load", "read", "bpermute", "permute", "swizzle")):
            return "LDS_LOAD", b
        if any(k in op for k in ("store", "write")):
            return "LDS_STORE", b
        return "LDS_ATOMIC", b
    if op.startswith(("global_atomic_", "buffer_atomic_", "flat_atomic_")):
        return "VMEM_ATOMIC", parse_mem_bytes_per_lane(op)
    if op.startswith(("global_load_", "buffer_load_", "flat_load_", "tbuffer_load_", "image_load", "image_sample")):
        return "VMEM_LOAD", parse_mem_bytes_per_lane(op)
    if op.startswith(("global_store_", "buffer_store_", "flat_store_", "tbuffer_store_", "image_store")):
        return "VMEM_STORE", parse_mem_bytes_per_lane(op)
    if op.startswith(("s_load_", "s_buffer_load_", "s_store_", "s_buffer_store_")):
        return "SMEM", parse_mem_bytes_per_lane(op)
    if op.startswith(("global_", "flat_", "buffer_", "s_atomic_", "s_prefetch_", "s_dcache_", "s_gl1_inv")):
        return "VMEM_LOAD", parse_mem_bytes_per_lane(op)
    if op.startswith("v_"):
        if op.startswith("v_dual_") or "::" in ops:
            return "VALU_DUAL", 0
        if op.startswith(("v_exp_", "v_log_", "v_rcp_", "v_rsq_", "v_sqrt_", "v_sin_", "v_cos_", "v_div_")):
            return "VALU_SFU", 0
        return "VALU", 0
    if op in ("s_nop", "s_clause", "s_sendmsg", "s_sendmsghalt", "s_code_end", "s_inst_prefetch", "s_setprio"):
        return "OTHER", 0
    if op.startswith("s_"):
        return "SALU", 0
    return "OTHER", 0


@dataclass
class NaturalLoop:
    start_idx: int
    end_idx: int
    backedge_op: str
    is_waterfall: bool = False
    has_atomic: bool = False
    has_sys_scope_poll: bool = False
    inferred_iters: int | None = None
    nesting_depth: int = 1


@dataclass
class PhaseBreakdown:
    index: int
    start_pc: int
    end_pc: int
    insn_count: int
    in_loop: bool
    reps: float
    counts: dict[str, int]
    vmem_read_bytes_per_cta: float
    vmem_write_bytes_per_cta: float
    lds_bytes_per_cta: float
    t_wmma_ns: float
    t_valu_ns: float
    t_salu_ns: float
    t_lds_ns: float
    t_vmem_bw_ns: float
    t_vmem_lat_ns: float
    t_vmem_ns: float
    t_barrier_ns: float
    t_spill_ns: float
    t_phase_ns: float
    dominant_bottleneck: str


@dataclass
class KernelPrediction:
    kernel_name: str
    demangled: str
    short: str
    source: str
    arch: str
    grid_size: int
    block_size: int
    waves_per_cta: int
    ctas_per_wgp: int
    waves_per_simd: float
    occupancy_limiter: str
    busiest_wgp_factor: float
    vgpr: int
    sgpr: int
    lds_bytes: int
    spills: int
    waterfall_count: int
    memory_tier: str
    l2_reuse_ratio: float
    working_set_bytes: float
    estimated_read_bytes_total: float
    estimated_write_bytes_total: float
    launch_us: float
    compute_us: float
    memory_us: float
    lds_us: float
    barrier_us: float
    spill_us: float
    predicted_us: float
    predicted_cycles: float
    dominant_bottleneck: str
    confidence: str
    refused: bool
    refusal_reasons: list[str]
    caveats: list[str]
    phases: list[PhaseBreakdown] = field(default_factory=list)


def _interpolate_bank_penalty(curve: dict[str, Any], stride: int) -> float:
    pts = sorted((int(k), float(v)) for k, v in curve.items())
    if not pts:
        return float(max(1, stride))
    s = max(1, int(stride))
    if s <= pts[0][0]:
        return pts[0][1]
    if s >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= s <= x1:
            t = (s - x0) / max(1, x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def _detect_natural_loops(
    insns: list[Any],
    labels: dict[str, int],
    waterfalls: list[Any],
    resolve_branch_fn: Any,
) -> list[NaturalLoop]:
    if not insns:
        return []
    pc_to_idx = {ins.pc: i for i, ins in enumerate(insns)}
    func_base_pc = insns[0].pc
    wf_spans = {(w.start_idx, w.end_idx) for w in waterfalls}

    raw: list[NaturalLoop] = []
    for b_idx, ins in enumerate(insns):
        if not (ins.op == "s_branch" or ins.op.startswith("s_cbranch_")):
            continue
        t_idx = resolve_branch_fn(ins, pc_to_idx, labels, func_base_pc)
        if t_idx is None or t_idx > b_idx:
            continue
        body = insns[t_idx : b_idx + 1]
        if any(x.op == "s_endpgm" for x in body):
            continue
        if ins.op == "s_branch":
            tail_end = min(len(insns), t_idx + 4)
            if any(x.op == "s_endpgm" for x in insns[t_idx:tail_end]):
                continue
        has_atomic = any(
            x.op.startswith(("global_atomic_", "buffer_atomic_", "flat_atomic_"))
            for x in body
        )
        has_sys_load = any(
            ("scope:SCOPE_SYS" in x.ops or "scope:SCOPE_DEV" in x.ops)
            and x.op.startswith(("global_load_", "buffer_load_", "flat_load_", "global_atomic_"))
            for x in body
        )
        non_poll_compute = sum(
            1
            for x in body
            if x.op.startswith(("v_wmma_", "v_fma", "v_fmac", "v_mad", "v_mul", "ds_load", "ds_store"))
        )
        has_sys_scope_poll = has_sys_load and len(body) <= 24 and non_poll_compute <= 2

        inferred_iters: int | None = None
        if t_idx > 0:
            loop_sregs: set[str] = set()
            for x in body:
                if x.op.startswith(("s_add_", "s_sub_", "s_cmp_")):
                    loop_sregs.update(RE_SREG.findall(x.ops))
            pre_start = max(0, t_idx - 12)
            for pi in range(t_idx - 1, pre_start - 1, -1):
                px = insns[pi]
                if px.op in ("s_mov_b32", "s_movk_i32"):
                    m = RE_SMOV_IMM.match(px.ops)
                    if m and m.group(1) in loop_sregs:
                        val = int(m.group(2), 0)
                        if 2 <= val <= 4096:
                            inferred_iters = val
                            break

        raw.append(
            NaturalLoop(
                start_idx=t_idx,
                end_idx=b_idx,
                backedge_op=ins.op,
                is_waterfall=(t_idx, b_idx) in wf_spans,
                has_atomic=has_atomic,
                has_sys_scope_poll=has_sys_scope_poll,
                inferred_iters=inferred_iters,
            )
        )

    for lp in raw:
        depth = 1
        for other in raw:
            if (other.start_idx, other.end_idx) == (lp.start_idx, lp.end_idx):
                continue
            if other.start_idx <= lp.start_idx and lp.end_idx <= other.end_idx:
                if other.start_idx < lp.start_idx or lp.end_idx < other.end_idx:
                    depth += 1
        lp.nesting_depth = depth
    return raw


def _compute_insn_weights(
    insns: list[Any],
    loops: list[NaturalLoop],
    default_loop_iters: int,
    override_loop_iters: int | None,
) -> tuple[list[float], list[bool]]:
    n = len(insns)
    depth_mults: list[dict[int, float]] = [{} for _ in range(n)]
    in_loop = [False] * n
    for lp in loops:
        if lp.is_waterfall:
            mult = 8.0
        elif override_loop_iters is not None:
            mult = float(max(1, override_loop_iters)) if lp.nesting_depth == 1 else float(max(1, int(round(math.sqrt(override_loop_iters)))))
        elif lp.inferred_iters is not None:
            mult = float(lp.inferred_iters)
        else:
            base = float(max(1, default_loop_iters))
            mult = base if lp.nesting_depth == 1 else max(2.0, round(math.sqrt(base)))
        d_key = -1 if lp.is_waterfall else lp.nesting_depth
        for idx in range(lp.start_idx, lp.end_idx + 1):
            prev = depth_mults[idx].get(d_key, 1.0)
            if mult > prev:
                depth_mults[idx][d_key] = mult
            in_loop[idx] = True

    weights = [1.0] * n
    for idx in range(n):
        w = 1.0
        for m in depth_mults[idx].values():
            w *= m
        weights[idx] = min(w, 1_000_000.0)
    return weights, in_loop


def predict_kernel(
    bundle: Any,
    arch: Any,
    profile: dict[str, Any],
    resolve_branch_fn: Any,
    compute_occupancy_fn: Any,
    *,
    grid_size: int | None = None,
    block_size: int | None = None,
    bytes_read: int | None = None,
    bytes_write: int | None = None,
    lds_stride: int = 1,
    mem_stride: int = 1,
    l2_reuse_ratio: float = 0.0,
    loop_iters: int | None = None,
    default_loop_iters: int = 16,
    is_cooperative: bool = False,
) -> KernelPrediction:
    l2_reuse = float(l2_reuse_ratio)
    if not math.isfinite(l2_reuse) or not (0.0 <= l2_reuse <= 1.0):
        raise ValueError(f"l2_reuse_ratio must be finite and in [0.0, 1.0], got {l2_reuse_ratio}")
    if bytes_read is not None and bytes_read < 0:
        raise ValueError(f"bytes_read must be >= 0, got {bytes_read}")
    if bytes_write is not None and bytes_write < 0:
        raise ValueError(f"bytes_write must be >= 0, got {bytes_write}")
    meta = bundle.meta
    insns = bundle.insns
    labels = bundle.labels
    waterfalls = bundle.waterfalls

    dev = profile["device"]
    mem = profile["memory"]
    lds_prof = profile["lds"]
    comp = profile["compute"]
    po = profile["pair_overlap"]
    ls = profile["launch_sync"]

    wgps = max(1, int(dev.get("wgps", arch.total_wgps)))
    clock_ghz = float(dev.get("clock_ghz", 2.92))
    l2_bytes = float(dev.get("l2_cache_bytes", 8 * 1024 * 1024))
    l3_bytes = float(dev.get("l3_mall_bytes", 64 * 1024 * 1024))

    eff_block = block_size if block_size is not None else meta.workgroup_size
    if eff_block <= 0:
        eff_block = 256
    occ = compute_occupancy_fn(meta, arch, wg_override=eff_block)
    ctas_per_wgp = max(1, occ.ctas_per_wgp)
    eff_grid = grid_size if (grid_size is not None and grid_size > 0) else (wgps * ctas_per_wgp * 4)

    loops = _detect_natural_loops(insns, labels, waterfalls, resolve_branch_fn)
    weights, in_loop_flags = _compute_insn_weights(insns, loops, default_loop_iters, loop_iters)

    refusal_reasons: list[str] = []
    caveats: list[str] = []

    if occ.ctas_per_wgp <= 0:
        refusal_reasons.append(f"LDS_EXCEEDS_WGP: LDS={meta.lds_size}B > {arch.lds_per_wgp}B (0 resident CTAs)")

    atomic_spin_loops = [lp for lp in loops if (lp.has_atomic and not lp.is_waterfall and (lp.end_idx - lp.start_idx) <= 40) or lp.has_sys_scope_poll]
    if atomic_spin_loops:
        refusal_reasons.append(
            f"PERSISTENT_ATOMIC_SPIN: {len(atomic_spin_loops)} atomic/system-scope polling loop(s) detected; dynamic contention/spin time is statically unknowable"
        )

    if waterfalls:
        caveats.append(
            f"WATERFALL_LOOP: {len(waterfalls)} non-uniform VGPR waterfall loop(s) detected (1x..32x data-dependent serialization)"
        )
    spills = meta.vgpr_spill_count + meta.sgpr_spill_count
    scratch_insns = sum(1 for x in insns if x.op.startswith("scratch_"))
    if spills > 0 or scratch_insns > 0 or meta.private_segment_fixed_size > 0:
        refusal_reasons.append(
            f"REGISTER_SPILL: spills={spills}, scratch_insns={scratch_insns}, private={meta.private_segment_fixed_size}B (violates shelf 0-spill rule)"
        )
    div_in_loop = sum(
        1
        for i, x in enumerate(insns)
        if in_loop_flags[i] and (x.op.startswith("v_cmpx_") or x.op.startswith("s_and_saveexec_"))
    )
    if div_in_loop > 0 and not waterfalls:
        caveats.append(f"BRANCH_DIVERGENCE_IN_LOOP: {div_in_loop} exec-mask narrowing ops inside loop")
    if eff_grid < wgps:
        caveats.append(f"UNDERUTILIZED_GRID: grid={eff_grid} < {wgps} WGPs (launch/tail dominated)")
    if len(loops) >= 4 and loop_iters is None and bytes_read is None and bytes_write is None:
        caveats.append(f"MULTI_LOOP_UNKNOWN_TRIPS: {len(loops)} loops without explicit --bytes-read/--loop-iters")

    raw_phases: list[list[int]] = []
    cur: list[int] = []
    for idx, ins in enumerate(insns):
        pipe, _ = classify_pipe(ins.op, ins.ops)
        cur.append(idx)
        if pipe == "BARRIER":
            raw_phases.append(cur)
            cur = []
    if cur:
        raw_phases.append(cur)
    if not raw_phases:
        raw_phases = [[]]

    wave_size = arch.wave_size
    waves_per_cta = max(1, math.ceil(eff_block / wave_size))
    active_wgps = min(eff_grid, wgps)
    ctas_busiest_wgp = math.ceil(eff_grid / wgps)
    mean_ctas_per_wgp = eff_grid / float(wgps)
    busiest_factor = (ctas_busiest_wgp / mean_ctas_per_wgp) if eff_grid > wgps else 1.0
    res_ctas_wgp = min(ctas_per_wgp, ctas_busiest_wgp)
    res_waves_per_simd = max(0.25, (res_ctas_wgp * waves_per_cta) / float(arch.simds_per_wgp))
    cta_rounds_busiest = ctas_busiest_wgp / float(max(1, res_ctas_wgp))

    mem_coalesce_mult = max(1.0, min(32.0, float(mem_stride)))
    bank_penalty = _interpolate_bank_penalty(lds_prof.get("bank_conflict_curve", {}), lds_stride)

    phase_raw_stats: list[dict[str, Any]] = []
    total_static_read_grid = 0.0
    total_static_write_grid = 0.0

    for pi, idxs in enumerate(raw_phases):
        counts: dict[str, int] = {
            "WMMA_BF16": 0, "WMMA_FP8": 0, "WMMA_I8": 0,
            "VALU": 0, "VALU_DUAL": 0, "VALU_SFU": 0,
            "SALU": 0, "SMEM": 0,
            "VMEM_LOAD": 0, "VMEM_STORE": 0, "VMEM_ATOMIC": 0,
            "LDS_LOAD": 0, "LDS_STORE": 0, "LDS_ATOMIC": 0,
            "SCRATCH": 0, "BARRIER": 0, "WAIT_MEM": 0, "WAIT_LDS": 0, "WAIT_ALU": 0, "BRANCH": 0, "OTHER": 0,
        }
        w_counts: dict[str, float] = {k: 0.0 for k in counts}
        w_vmem_read_lane = 0.0
        w_vmem_write_lane = 0.0
        w_lds_lane = 0.0
        w_scratch_lane = 0.0
        w_smem_wave = 0.0
        phase_in_loop = any(in_loop_flags[i] for i in idxs)
        phase_reps = max((weights[i] for i in idxs), default=1.0)

        for i in idxs:
            ins = insns[i]
            w = weights[i]
            pipe, b = classify_pipe(ins.op, ins.ops)
            if pipe == "BARRIER_SIGNAL":
                counts["OTHER"] += 1
                w_counts["OTHER"] += w
                continue
            counts[pipe] += 1
            w_counts[pipe] += w
            if pipe == "VMEM_LOAD":
                w_vmem_read_lane += b * w
            elif pipe == "VMEM_STORE":
                w_vmem_write_lane += b * w
            elif pipe == "VMEM_ATOMIC":
                w_vmem_read_lane += b * w
                w_vmem_write_lane += b * w
            elif pipe in ("LDS_LOAD", "LDS_STORE", "LDS_ATOMIC"):
                w_lds_lane += b * w
            elif pipe == "SCRATCH":
                w_scratch_lane += b * w
            elif pipe == "SMEM":
                w_smem_wave += b * w

        read_cta = (w_vmem_read_lane * wave_size + w_smem_wave) * waves_per_cta * mem_coalesce_mult
        write_cta = (w_vmem_write_lane * wave_size) * waves_per_cta * mem_coalesce_mult
        lds_cta = (w_lds_lane * wave_size) * waves_per_cta
        scratch_cta = (w_scratch_lane * wave_size) * waves_per_cta
        total_static_read_grid += read_cta * eff_grid
        total_static_write_grid += write_cta * eff_grid

        phase_raw_stats.append({
            "index": pi,
            "start_pc": insns[idxs[0]].pc if idxs else 0,
            "end_pc": insns[idxs[-1]].pc if idxs else 0,
            "insn_count": len(idxs),
            "in_loop": phase_in_loop,
            "reps": phase_reps,
            "counts": counts,
            "w_counts": w_counts,
            "read_cta": read_cta,
            "write_cta": write_cta,
            "lds_cta": lds_cta,
            "scratch_cta": scratch_cta,
        })

    read_scale = 1.0
    write_scale = 1.0
    if bytes_read is not None:
        if total_static_read_grid > 0.0:
            read_scale = (float(bytes_read) * mem_coalesce_mult) / total_static_read_grid
        else:
            read_scale = 0.0
    if bytes_write is not None:
        if total_static_write_grid > 0.0:
            write_scale = (float(bytes_write) * mem_coalesce_mult) / total_static_write_grid
        else:
            write_scale = 0.0

    est_read_total = (float(bytes_read) * mem_coalesce_mult) if bytes_read is not None else total_static_read_grid
    est_write_total = (float(bytes_write) * mem_coalesce_mult) if bytes_write is not None else total_static_write_grid
    working_set = (
        float((bytes_read or 0) + (bytes_write or 0))
        if (bytes_read is not None or bytes_write is not None)
        else (total_static_read_grid + total_static_write_grid) / max(1.0, mem_coalesce_mult)
    )

    hbm_read_gbps = float(mem["hbm_read_gbps"])
    hbm_write_gbps = float(mem["hbm_write_gbps"])
    hbm_copy_gbps = float(mem["hbm_copy_gbps"])
    l3_bw_gbps = float(mem["l3_mall_bw_gbps"])
    l2_bw_gbps = float(mem["l2_bw_gbps"])
    hbm_lat_ns = float(mem["hbm_lat_ns"])
    l3_lat_ns = float(mem["l3_lat_ns"])
    l2_lat_ns = float(mem["l2_lat_ns"])
    l1_lat_ns = float(mem.get("l1_lat_ns", 15.0))

    if working_set <= 0.0:
        mem_tier = "NONE"
        tier_read_bw = hbm_read_gbps
        tier_write_bw = hbm_write_gbps
        tier_copy_bw = hbm_copy_gbps
        tier_lat_ns = l2_lat_ns
    elif working_set <= l2_bytes * 0.75:
        mem_tier = "L2"
        tier_read_bw = l2_bw_gbps
        tier_write_bw = l2_bw_gbps * 0.75
        tier_copy_bw = l2_bw_gbps * 0.85
        tier_lat_ns = l2_lat_ns
    elif working_set <= l3_bytes * 0.75:
        mem_tier = "L3_MALL"
        tier_read_bw = l3_bw_gbps
        tier_write_bw = min(l3_bw_gbps * 0.75, hbm_write_gbps * 1.4)
        tier_copy_bw = min(l3_bw_gbps * 0.85, hbm_copy_gbps * 1.5)
        tier_lat_ns = l3_lat_ns
    else:
        mem_tier = "HBM"
        tier_read_bw = hbm_read_gbps
        tier_write_bw = hbm_write_gbps
        tier_copy_bw = hbm_copy_gbps
        tier_lat_ns = hbm_lat_ns

    if l2_reuse > 0.0 and mem_tier in ("HBM", "L3_MALL"):
        tier_read_bw = 1.0 / ((1.0 - l2_reuse) / max(1.0, tier_read_bw) + l2_reuse / max(1.0, l2_bw_gbps))
        tier_copy_bw = 1.0 / ((1.0 - l2_reuse) / max(1.0, tier_copy_bw) + l2_reuse / max(1.0, l2_bw_gbps * 0.85))
        tier_lat_ns = (1.0 - l2_reuse) * tier_lat_ns + l2_reuse * l2_lat_ns

    mlp_sat = (active_wgps * min(res_waves_per_simd, 6.0) * 4.0) / float(wgps * 8.0)
    bw_occ_eff = max(0.18, min(1.0, mlp_sat ** 0.60))

    wmma_bf16_cyc = float(comp["wmma_bf16_cycles_per_wave_inst_per_wgp"])
    wmma_fp8_cyc = float(comp["wmma_fp8_cycles_per_wave_inst_per_wgp"])
    wmma_i8_cyc = float(comp["wmma_i8_cycles_per_wave_inst_per_wgp"])
    valu_cyc = float(comp["valu_cycles_per_wave_inst_per_wgp"])
    salu_cyc = float(comp["salu_cycles_per_wave_inst_per_wgp"])
    lds_bw_wgp = float(lds_prof["bw_gbps_per_wgp"])
    bar4_ns = float(comp.get("barrier_4wave_ns", 25.0))
    bar8_ns = float(comp.get("barrier_8wave_ns", 35.0))
    barrier_ns_unit = bar4_ns if waves_per_cta <= 4 else (bar8_ns if waves_per_cta <= 8 else bar8_ns * (waves_per_cta / 8.0))

    alpha_wmma_hbm = float(po["wmma_hbm"]["alpha"])
    alpha_valu_hbm = float(po["valu_hbm"]["alpha"])
    alpha_wmma_lds = float(po["wmma_lds"]["alpha"])
    alpha_valu_lds = float(po["valu_lds"]["alpha"])

    phases_out: list[PhaseBreakdown] = []
    tot_comp_ns = 0.0
    tot_mem_ns = 0.0
    tot_lds_ns = 0.0
    tot_bar_ns = 0.0
    tot_spill_ns = 0.0
    tot_body_ns = 0.0
    pipe_totals: dict[str, float] = {
        "WMMA": 0.0,
        "VALU": 0.0,
        "SALU": 0.0,
        "LDS": 0.0,
        mem_tier if mem_tier != "NONE" else "HBM": 0.0,
        "BARRIER/WAIT": 0.0,
        "OCCUPANCY/SPILL": 0.0,
    }

    for st in phase_raw_stats:
        wc = st["w_counts"]
        read_cta = st["read_cta"] * read_scale
        write_cta = st["write_cta"] * write_scale
        lds_cta = st["lds_cta"]
        scratch_cta = st["scratch_cta"]

        wmma_cyc_cta = (
            wc["WMMA_BF16"] * wmma_bf16_cyc
            + wc["WMMA_FP8"] * wmma_fp8_cyc
            + wc["WMMA_I8"] * wmma_i8_cyc
        ) * waves_per_cta
        t_wmma_ns = (wmma_cyc_cta * ctas_busiest_wgp) / max(0.1, clock_ghz)

        valu_ops_cta = (wc["VALU"] + 0.55 * wc["VALU_DUAL"] + 4.0 * wc["VALU_SFU"]) * waves_per_cta
        t_valu_ns = (valu_ops_cta * valu_cyc * ctas_busiest_wgp) / max(0.1, clock_ghz)

        salu_ops_cta = (wc["SALU"] + 2.0 * wc["SMEM"] + wc["BRANCH"]) * waves_per_cta
        t_salu_ns = (salu_ops_cta * salu_cyc * ctas_busiest_wgp) / max(0.1, clock_ghz)

        t_lds_bw_ns = (lds_cta * ctas_busiest_wgp * bank_penalty) / max(1.0, lds_bw_wgp)
        lds_lat_exposed = 0.0
        if wc["WAIT_LDS"] > 0.0:
            lds_mlp = max(1.0, (wc["LDS_LOAD"] + wc["LDS_STORE"]) / max(1.0, wc["WAIT_LDS"]))
            lds_lat_exposed = (wc["WAIT_LDS"] * (l1_lat_ns * bank_penalty) / max(1.0, res_waves_per_simd * lds_mlp)) * cta_rounds_busiest
        t_lds_ns = max(t_lds_bw_ns, lds_lat_exposed)

        grid_rd = read_cta * eff_grid
        grid_wr = write_cta * eff_grid
        grid_tot = grid_rd + grid_wr
        if grid_tot > 0.0:
            if grid_rd > 0.0 and grid_wr > 0.0:
                eff_bw = tier_copy_bw * bw_occ_eff
            elif grid_wr > 0.0:
                eff_bw = tier_write_bw * bw_occ_eff
            else:
                eff_bw = tier_read_bw * bw_occ_eff
            t_vmem_bw_ns = grid_tot / max(1.0, eff_bw)
        else:
            t_vmem_bw_ns = 0.0

        t_vmem_lat_ns = 0.0
        if wc["WAIT_MEM"] > 0.0 and (wc["VMEM_LOAD"] + wc["VMEM_STORE"] + wc["VMEM_ATOMIC"] + wc["SMEM"]) > 0.0:
            mem_mlp = max(1.0, (wc["VMEM_LOAD"] + wc["VMEM_STORE"] + wc["SMEM"]) / max(1.0, wc["WAIT_MEM"]))
            hide = max(1.0, res_waves_per_simd * min(mem_mlp, 8.0) * 0.75)
            t_vmem_lat_ns = (wc["WAIT_MEM"] * tier_lat_ns / hide) * cta_rounds_busiest

        t_vmem_ns = max(t_vmem_bw_ns, t_vmem_lat_ns) + 0.15 * min(t_vmem_bw_ns, t_vmem_lat_ns)
        t_barrier_ns = wc["BARRIER"] * barrier_ns_unit * cta_rounds_busiest

        t_spill_ns = 0.0
        if scratch_cta > 0.0:
            t_spill_ns = (scratch_cta * eff_grid) / max(1.0, l2_bw_gbps) + (wc["SCRATCH"] * l2_lat_ns / max(1.0, res_waves_per_simd)) * cta_rounds_busiest

        has_wmma = t_wmma_ns > 0.0
        if has_wmma:
            t_wmma_lds = max(t_wmma_ns, t_lds_ns) + (1.0 - alpha_wmma_lds) * min(t_wmma_ns, t_lds_ns)
            t_other_alu = t_valu_ns + 0.5 * t_salu_ns
            t_comp_ns = max(t_wmma_lds, t_other_alu) + 0.25 * min(t_wmma_lds, t_other_alu)
            alpha_mem = alpha_wmma_hbm
        else:
            t_valu_lds = max(t_valu_ns, t_lds_ns) + (1.0 - alpha_valu_lds) * min(t_valu_ns, t_lds_ns)
            t_comp_ns = max(t_valu_lds, t_salu_ns)
            alpha_mem = alpha_valu_hbm

        t_phase_ns = max(t_comp_ns, t_vmem_ns) + (1.0 - alpha_mem) * min(t_comp_ns, t_vmem_ns) + t_barrier_ns + t_spill_ns

        mem_label = mem_tier if mem_tier != "NONE" else "HBM"
        cand_bn = {
            mem_label: t_vmem_bw_ns,
            "BARRIER/WAIT": t_barrier_ns + max(0.0, t_vmem_lat_ns - t_vmem_bw_ns),
            "LDS": t_lds_ns,
            "WMMA": t_wmma_ns,
            "VALU": t_valu_ns,
            "SALU": t_salu_ns,
            "OCCUPANCY/SPILL": t_spill_ns,
        }
        dom = max(cand_bn.items(), key=lambda kv: kv[1])[0]
        for k, v in cand_bn.items():
            pipe_totals[k] = pipe_totals.get(k, 0.0) + v

        tot_comp_ns += t_comp_ns
        tot_mem_ns += t_vmem_ns
        tot_lds_ns += t_lds_ns
        tot_bar_ns += t_barrier_ns
        tot_spill_ns += t_spill_ns
        tot_body_ns += t_phase_ns

        phases_out.append(
            PhaseBreakdown(
                index=st["index"],
                start_pc=st["start_pc"],
                end_pc=st["end_pc"],
                insn_count=st["insn_count"],
                in_loop=st["in_loop"],
                reps=round(st["reps"], 2),
                counts=st["counts"],
                vmem_read_bytes_per_cta=round(read_cta, 1),
                vmem_write_bytes_per_cta=round(write_cta, 1),
                lds_bytes_per_cta=round(lds_cta, 1),
                t_wmma_ns=round(t_wmma_ns, 2),
                t_valu_ns=round(t_valu_ns, 2),
                t_salu_ns=round(t_salu_ns, 2),
                t_lds_ns=round(t_lds_ns, 2),
                t_vmem_bw_ns=round(t_vmem_bw_ns, 2),
                t_vmem_lat_ns=round(t_vmem_lat_ns, 2),
                t_vmem_ns=round(t_vmem_ns, 2),
                t_barrier_ns=round(t_barrier_ns, 2),
                t_spill_ns=round(t_spill_ns, 2),
                t_phase_ns=round(t_phase_ns, 2),
                dominant_bottleneck=dom,
            )
        )

    launch_us = float(ls.get("coop_launch_async_us", 3.5) if is_cooperative else ls.get("empty_launch_us", 2.5))
    predicted_us = launch_us + (tot_body_ns / 1000.0)
    predicted_cycles = predicted_us * 1000.0 * clock_ghz

    if occ.waves_per_simd <= 3.0 and (tot_mem_ns > tot_comp_ns or spills > 0):
        pipe_totals["OCCUPANCY/SPILL"] += tot_body_ns * 0.25
    dominant_overall = max(pipe_totals.items(), key=lambda kv: kv[1])[0]

    refused = len(refusal_reasons) > 0
    if refused:
        confidence = "REFUSED"
    elif waterfalls or spills > 0 or scratch_insns > 0:
        confidence = "LOW"
    elif caveats:
        confidence = "MEDIUM"
    else:
        confidence = "HIGH"

    return KernelPrediction(
        kernel_name=meta.name,
        demangled=meta.demangled,
        short=meta.short,
        source=meta.source,
        arch=arch.name,
        grid_size=eff_grid,
        block_size=eff_block,
        waves_per_cta=waves_per_cta,
        ctas_per_wgp=ctas_per_wgp,
        waves_per_simd=round(occ.waves_per_simd, 2),
        occupancy_limiter=occ.limiter,
        busiest_wgp_factor=round(busiest_factor, 4),
        vgpr=meta.vgpr_count,
        sgpr=meta.sgpr_count,
        lds_bytes=meta.lds_size,
        spills=spills,
        waterfall_count=len(waterfalls),
        memory_tier=mem_tier,
        l2_reuse_ratio=round(l2_reuse, 4),
        working_set_bytes=round(working_set, 1),
        estimated_read_bytes_total=round(est_read_total, 1),
        estimated_write_bytes_total=round(est_write_total, 1),
        launch_us=round(launch_us, 3),
        compute_us=round(tot_comp_ns / 1000.0, 3),
        memory_us=round(tot_mem_ns / 1000.0, 3),
        lds_us=round(tot_lds_ns / 1000.0, 3),
        barrier_us=round(tot_bar_ns / 1000.0, 3),
        spill_us=round(tot_spill_ns / 1000.0, 3),
        predicted_us=round(predicted_us, 3),
        predicted_cycles=round(predicted_cycles, 1),
        dominant_bottleneck=dominant_overall,
        confidence=confidence,
        refused=refused,
        refusal_reasons=refusal_reasons,
        caveats=caveats,
        phases=phases_out,
    )


def diff_predictions(ref: KernelPrediction, cand: KernelPrediction) -> dict[str, Any]:
    refused = ref.refused or cand.refused
    speedup = (ref.predicted_us / cand.predicted_us) if cand.predicted_us > 0.0 else 0.0
    delta_pct = (speedup - 1.0) * 100.0

    if refused:
        verdict = "REFUSED"
    elif speedup >= 1.05:
        verdict = "FASTER"
    elif speedup <= 0.95:
        verdict = "SLOWER"
    else:
        verdict = "NOISE"

    reasons: list[str] = []
    if abs(cand.memory_us - ref.memory_us) / max(ref.predicted_us, 1e-6) >= 0.05:
        reasons.append(f"memory_us {ref.memory_us:.2f} -> {cand.memory_us:.2f} us")
    if abs(cand.compute_us - ref.compute_us) / max(ref.predicted_us, 1e-6) >= 0.05:
        reasons.append(f"compute_us {ref.compute_us:.2f} -> {cand.compute_us:.2f} us")
    if abs(cand.lds_us - ref.lds_us) / max(ref.predicted_us, 1e-6) >= 0.05:
        reasons.append(f"lds_us {ref.lds_us:.2f} -> {cand.lds_us:.2f} us")
    if abs(cand.barrier_us - ref.barrier_us) / max(ref.predicted_us, 1e-6) >= 0.03:
        reasons.append(f"barrier_us {ref.barrier_us:.2f} -> {cand.barrier_us:.2f} us")
    if ref.waves_per_simd != cand.waves_per_simd:
        reasons.append(f"occupancy {ref.waves_per_simd:.1f} -> {cand.waves_per_simd:.1f} w/SIMD")
    if ref.waterfall_count != cand.waterfall_count:
        reasons.append(f"waterfalls {ref.waterfall_count} -> {cand.waterfall_count}")
    if ref.spills != cand.spills:
        reasons.append(f"spills {ref.spills} -> {cand.spills}")
    if not reasons:
        reasons.append(f"dominant bottleneck: {ref.dominant_bottleneck} -> {cand.dominant_bottleneck}")

    conf_order = {"REFUSED": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
    combined_conf = min(
        (ref.confidence, cand.confidence),
        key=lambda c: conf_order.get(c, 0),
    )

    return {
        "verdict": verdict,
        "speedup": round(speedup, 4),
        "delta_pct": round(delta_pct, 2),
        "confidence": combined_conf,
        "refused": refused,
        "refusal_reasons": list(dict.fromkeys(ref.refusal_reasons + cand.refusal_reasons)),
        "caveats": list(dict.fromkeys(ref.caveats + cand.caveats)),
        "summary_reasons": reasons,
        "deltas": {
            "predicted_us": round(cand.predicted_us - ref.predicted_us, 3),
            "compute_us": round(cand.compute_us - ref.compute_us, 3),
            "memory_us": round(cand.memory_us - ref.memory_us, 3),
            "lds_us": round(cand.lds_us - ref.lds_us, 3),
            "barrier_us": round(cand.barrier_us - ref.barrier_us, 3),
            "spill_us": round(cand.spill_us - ref.spill_us, 3),
            "waves_per_simd": round(cand.waves_per_simd - ref.waves_per_simd, 2),
            "vgpr": cand.vgpr - ref.vgpr,
            "lds_bytes": cand.lds_bytes - ref.lds_bytes,
            "spills": cand.spills - ref.spills,
        },
        "ref": {
            "kernel": ref.short,
            "predicted_us": ref.predicted_us,
            "predicted_cycles": ref.predicted_cycles,
            "dominant_bottleneck": ref.dominant_bottleneck,
            "waves_per_simd": ref.waves_per_simd,
            "vgpr": ref.vgpr,
            "lds_bytes": ref.lds_bytes,
            "memory_tier": ref.memory_tier,
            "compute_us": ref.compute_us,
            "memory_us": ref.memory_us,
            "lds_us": ref.lds_us,
            "barrier_us": ref.barrier_us,
            "phases": len(ref.phases),
            "confidence": ref.confidence,
        },
        "cand": {
            "kernel": cand.short,
            "predicted_us": cand.predicted_us,
            "predicted_cycles": cand.predicted_cycles,
            "dominant_bottleneck": cand.dominant_bottleneck,
            "waves_per_simd": cand.waves_per_simd,
            "vgpr": cand.vgpr,
            "lds_bytes": cand.lds_bytes,
            "memory_tier": cand.memory_tier,
            "compute_us": cand.compute_us,
            "memory_us": cand.memory_us,
            "lds_us": cand.lds_us,
            "barrier_us": cand.barrier_us,
            "phases": len(cand.phases),
            "confidence": cand.confidence,
        },
    }
