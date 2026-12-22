#!/usr/bin/env python3
"""RDNA4 (gfx1201 / gfx1200) 静的 ISA 診断・rocprofv3 トレース解析ツール。

標準ライブラリと ROCm 標準ツール (clang-offload-bundler / llvm-objcopy /
llvm-readelf / llvm-objdump / llvm-cxxfilt) のみを使用し、以下の 3 サブコマンドを提供する。

1. resources: リソース使用量 (VGPR/SGPR/LDS/scratch/spills/WG/理論 occupancy) と
   非均一 VGPR インデックス由来の Waterfall ループを自動検出する。
2. loop: アンカー命令 (既定 v_wmma) を含む最小後方分岐ループを抽出し、
   命令種別内訳とボトルネック傾向を診断する。
3. trace: rocprofv3 --kernel-trace (CSV/JSON) の定常窓集計と
   隣接カーネル間アイドルギャップの上位発生ペアを特定する。
4. predict: キャリブレーション済みハードウェアプロファイル (r9700_gfx1201.json) を用い、
   s_barrier 分割フェーズ別に静的実行時間・ボトルネック・拒否/注意フラグを予測する。
5. diff: 参照カーネルと候補カーネルの静的予測比 S = T_ref / T_cand を算出する。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from typing import Any


@dataclass(frozen=True)
class ArchProfile:
    name: str
    total_wgps: int
    total_cus: int
    cus_per_wgp: int = 2
    simds_per_wgp: int = 4
    wave_size: int = 32
    max_waves_per_simd: int = 16
    vgprs_per_simd: int = 1536
    vgpr_granule: int = 24
    lds_per_wgp: int = 131072
    lds_granule: int = 1024
    max_sgprs: int = 128


ARCH_PROFILES: dict[str, ArchProfile] = {
    "gfx1201": ArchProfile(name="gfx1201", total_wgps=32, total_cus=64),
    "gfx1200": ArchProfile(name="gfx1200", total_wgps=16, total_cus=32),
}


@dataclass(frozen=True)
class KernelMetadata:
    name: str
    demangled: str
    short: str
    vgpr_count: int
    vgpr_spill_count: int
    sgpr_count: int
    sgpr_spill_count: int
    lds_size: int
    private_segment_fixed_size: int
    kernarg_segment_size: int
    workgroup_size: int
    reqd_workgroup_size: tuple[int, int, int] | None
    wavefront_size: int
    uses_dynamic_stack: bool
    source: str = ""
    arch: str = "gfx1201"


@dataclass(frozen=True)
class OccupancyInfo:
    workgroup_size: int
    waves_per_cta: int
    vgpr_aligned: int
    lds_aligned: int
    vgpr_max_waves_per_simd: int
    ctas_per_wgp: int
    waves_per_simd: float
    limiter: str


@dataclass(frozen=True)
class Instruction:
    pc: int
    size: int
    op: str
    ops: str


@dataclass(frozen=True)
class WaterfallLoop:
    start_idx: int
    end_idx: int
    start_pc: int
    end_pc: int
    insn_count: int
    backedge_op: str
    readfirstlane_pcs: tuple[int, ...]


@dataclass(frozen=True)
class LoopAnalysis:
    kernel_name: str
    demangled: str
    short: str
    source: str
    anchor: str
    start_idx: int
    end_idx: int
    start_pc: int
    end_pc: int
    total_insns: int
    anchor_count: int
    backedge_op: str
    counts: dict[str, int]
    s_wait_only_count: int
    s_wait_mem_count: int
    s_wait_alu_count: int
    barrier_count: int
    delay_alu_count: int
    smem_count: int
    dual_issue_count: int
    wmma_density: float
    non_wmma_ratio: float
    non_wmma_per_wmma: float | None
    valu_per_wmma: float | None
    wait_ratio: float
    s_wait_ratio: float
    s_wait_mem_ratio: float
    lds_ratio: float
    vmem_ratio: float
    waterfalls_in_loop: list[WaterfallLoop]
    diagnoses: list[dict[str, str]]
    vgpr_count: int | None = None
    sgpr_count: int | None = None
    lds_size: int | None = None
    waves_per_simd: float | None = None


@dataclass(frozen=True)
class TraceEvent:
    kernel_name: str
    grid: str
    workgroup: str
    start_ns: int
    end_ns: int
    queue_id: str = ""
    stream_id: str = ""


INSN_CATEGORIES = (
    "WMMA",
    "VALU",
    "SALU",
    "LDS",
    "VMEM",
    "WAIT",
    "SCRATCH",
    "BRANCH",
    "OTHER",
)

RE_FN = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:$")
RE_SYM_LABEL = re.compile(r"^([A-Za-z_.$][A-Za-z0-9_.$]*):$")
RE_OBJDUMP_INS = re.compile(
    r"^\s+([a-z0-9_]+)(?:\s+(.*?))?\s*//\s*([0-9A-Fa-f]+):\s*([0-9A-Fa-f]+(?:\s+[0-9A-Fa-f]+)*)(?:\s+<[^>]+>)?\s*$"
)
RE_PLAIN_INS = re.compile(r"^\s+([a-z0-9_]+)(?:\s+(.*?))?(?:\s*(?://|;).*)?$")
RE_HEX_OFFSET = re.compile(r"<[^>+]+\+0x([0-9A-Fa-f]+)>")

BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
ELF_MAGIC = b"\x7fELF"
EM_AMDGPU = 224

EXEC_SAVE_OPS = frozenset({
    "s_and_saveexec_b32",
    "s_and_saveexec_b64",
    "s_and_not1_saveexec_b32",
    "s_and_not1_saveexec_b64",
    "s_andn2_saveexec_b32",
    "s_andn2_saveexec_b64",
    "s_or_saveexec_b32",
    "s_or_saveexec_b64",
})

EXEC_PEEL_OPS = frozenset({
    "s_xor_b32",
    "s_xor_b64",
    "s_and_not1_b32",
    "s_and_not1_b64",
    "s_andn2_b32",
    "s_andn2_b64",
    "s_and_b32",
    "s_and_b64",
})


def align_up(value: int, granule: int) -> int:
    if granule <= 1:
        return value
    return ((value + granule - 1) // granule) * granule


def shorten_kernel_name(demangled: str) -> str:
    clean = re.sub(r"\(anonymous namespace\)::", "", demangled).strip()
    m = re.search(r"([A-Za-z_~][A-Za-z0-9_:]*)\s*(?:<|\()", clean)
    if m:
        return m.group(1)
    return clean.split()[0] if clean else demangled


def find_llvm_tool(tool_name: str, compiler_hint: str | None = None) -> str | None:
    candidates: list[Path] = []
    if compiler_hint:
        p = Path(compiler_hint).resolve().parent
        candidates.extend([p, p.parent / "lib" / "llvm" / "bin", p.parent / "llvm" / "bin"])
    candidates.extend([
        Path("/opt/rocm/core/lib/llvm/bin"),
        Path("/opt/rocm/core/llvm/bin"),
        Path("/opt/rocm/llvm/bin"),
        Path("/opt/rocm/bin"),
    ])
    for base in candidates:
        cand = base / tool_name
        if cand.is_file():
            return str(cand)
    return shutil.which(tool_name)


def resolve_tools(compiler_hint: str | None = None) -> tuple[dict[str, str], list[str]]:
    required = {
        "objcopy": "llvm-objcopy",
        "bundler": "clang-offload-bundler",
        "readelf": "llvm-readelf",
        "objdump": "llvm-objdump",
    }
    tools: dict[str, str] = {}
    missing: list[str] = []
    for key, name in required.items():
        found = find_llvm_tool(name, compiler_hint)
        if not found:
            missing.append(name)
        else:
            tools[key] = found
    cxxfilt = find_llvm_tool("llvm-cxxfilt", compiler_hint) or shutil.which("c++filt")
    if cxxfilt:
        tools["cxxfilt"] = cxxfilt
    return tools, missing


def demangle_names(names: list[str], cxxfilt_bin: str | None) -> list[str]:
    if not names or not cxxfilt_bin:
        return list(names)
    proc = subprocess.run(
        [cxxfilt_bin],
        input="\n".join(names) + "\n",
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return list(names)
    lines = proc.stdout.splitlines()
    if len(lines) != len(names):
        return list(names)
    return lines


def parse_amdhsa_notes(
    text: str,
    cxxfilt_bin: str | None = None,
    source: str = "",
    arch: str = "gfx1201",
) -> tuple[list[KernelMetadata] | None, str | None]:
    target = re.search(r"(?m)^amdhsa\.target:.*?\b(gfx[0-9a-f]+)\b", text)
    if target and target.group(1) != arch:
        return None, f"対象アーキテクチャが一致しません ({target.group(1)} != {arch})"
    start = text.find("amdhsa.kernels:")
    if start < 0:
        return None, "amdhsa.kernels セクションが見つかりません"
    body = text[start:]
    end = body.find("\n...")
    if end > 0:
        body = body[:end]

    blocks = re.findall(r"(?ms)^  - \..*?(?=^  - \.|\Z)", body)
    if not blocks:
        return None, "amdhsa.kernels エントリが空です"

    required_ints = (
        ".vgpr_count",
        ".vgpr_spill_count",
        ".sgpr_count",
        ".sgpr_spill_count",
        ".group_segment_fixed_size",
        ".private_segment_fixed_size",
    )

    raw_rows: list[dict[str, Any]] = []
    for blk in blocks:
        item: dict[str, Any] = {}
        lines = blk.splitlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            m_kv = re.match(r"^(?:  - |    )(\.[A-Za-z0-9_]+):\s*(.*)$", line)
            if not m_kv:
                i += 1
                continue
            key = m_kv.group(1)
            val_str = m_kv.group(2).strip()
            if key == ".reqd_workgroup_size":
                if val_str.startswith("[") and val_str.endswith("]"):
                    nums = [int(x.strip()) for x in val_str[1:-1].split(",") if x.strip()]
                    if len(nums) == 3:
                        item[key] = (nums[0], nums[1], nums[2])
                    i += 1
                else:
                    nums = []
                    i += 1
                    while i < len(lines):
                        m_elem = re.match(r"^\s{6,}-\s*(\d+)\s*$", lines[i])
                        if not m_elem:
                            break
                        nums.append(int(m_elem.group(1)))
                        i += 1
                    if len(nums) == 3:
                        item[key] = (nums[0], nums[1], nums[2])
                continue
            if val_str:
                if val_str.startswith(("'", '"')) and val_str.endswith(("'", '"')) and len(val_str) >= 2:
                    val_str = val_str[1:-1]
                item[key] = val_str
            i += 1

        if ".name" not in item:
            return None, "amdhsa.kernels エントリに .name がありません"
        for rk in required_ints:
            if rk not in item:
                return None, f"{item['.name']}: 必須メタデータ {rk} が欠損しています"
            try:
                item[rk] = int(item[rk], 0)
            except ValueError:
                return None, f"{item['.name']}: {rk} が整数ではありません ({item[rk]!r})"

        item[".kernarg_segment_size"] = int(item.get(".kernarg_segment_size", "0"), 0)
        item[".wavefront_size"] = int(item.get(".wavefront_size", "32"), 0)
        dyn_raw = str(item.get(".uses_dynamic_stack", "false")).lower()
        item[".uses_dynamic_stack"] = dyn_raw in ("true", "1")

        reqd = item.get(".reqd_workgroup_size")
        if isinstance(reqd, tuple) and len(reqd) == 3:
            wg = reqd[0] * reqd[1] * reqd[2]
        else:
            reqd = None
            wg = int(item.get(".max_flat_workgroup_size", "256"), 0)
        item["workgroup_size"] = max(wg, 1)
        item["reqd_workgroup_size"] = reqd
        raw_rows.append(item)

    demangled = demangle_names([r[".name"] for r in raw_rows], cxxfilt_bin)
    metas: list[KernelMetadata] = []
    for row, dname in zip(raw_rows, demangled):
        metas.append(
            KernelMetadata(
                name=row[".name"],
                demangled=dname,
                short=shorten_kernel_name(dname),
                vgpr_count=row[".vgpr_count"],
                vgpr_spill_count=row[".vgpr_spill_count"],
                sgpr_count=row[".sgpr_count"],
                sgpr_spill_count=row[".sgpr_spill_count"],
                lds_size=row[".group_segment_fixed_size"],
                private_segment_fixed_size=row[".private_segment_fixed_size"],
                kernarg_segment_size=row[".kernarg_segment_size"],
                workgroup_size=row["workgroup_size"],
                reqd_workgroup_size=row["reqd_workgroup_size"],
                wavefront_size=row[".wavefront_size"],
                uses_dynamic_stack=row[".uses_dynamic_stack"],
                source=source,
                arch=arch,
            )
        )
    return metas, None


def compute_occupancy(
    meta: KernelMetadata,
    arch: ArchProfile,
    dynamic_lds: int = 0,
    wg_override: int | None = None,
) -> OccupancyInfo:
    wg_size = max(1, wg_override if wg_override is not None else meta.workgroup_size)
    wave_size = meta.wavefront_size if meta.wavefront_size > 0 else arch.wave_size
    waves_per_cta = max(1, math.ceil(wg_size / wave_size))
    vgpr_aligned = align_up(max(meta.vgpr_count, 1), arch.vgpr_granule)
    vgpr_max_waves = min(arch.max_waves_per_simd, arch.vgprs_per_simd // vgpr_aligned)
    max_waves_wgp = arch.max_waves_per_simd * arch.simds_per_wgp
    ctas_by_wave = max_waves_wgp // waves_per_cta
    ctas_by_vgpr = (vgpr_max_waves * arch.simds_per_wgp) // waves_per_cta

    lds_aligned = align_up(meta.lds_size + dynamic_lds, arch.lds_granule) if (meta.lds_size + dynamic_lds) > 0 else 0
    if lds_aligned > arch.lds_per_wgp:
        ctas_by_lds = 0
    elif lds_aligned == 0:
        ctas_by_lds = ctas_by_wave
    else:
        ctas_by_lds = arch.lds_per_wgp // lds_aligned

    ctas_per_wgp = min(ctas_by_vgpr, ctas_by_wave, ctas_by_lds)
    waves_per_simd = (ctas_per_wgp * waves_per_cta) / arch.simds_per_wgp

    limiters: list[str] = []
    if ctas_per_wgp == ctas_by_vgpr and ctas_by_vgpr < ctas_by_wave:
        limiters.append("vgpr")
    if lds_aligned > 0 and ctas_per_wgp == ctas_by_lds and ctas_by_lds < ctas_by_wave:
        limiters.append("lds")
    if not limiters:
        limiters.append("wave")

    return OccupancyInfo(
        workgroup_size=wg_size,
        waves_per_cta=waves_per_cta,
        vgpr_aligned=vgpr_aligned,
        lds_aligned=lds_aligned,
        vgpr_max_waves_per_simd=vgpr_max_waves,
        ctas_per_wgp=ctas_per_wgp,
        waves_per_simd=waves_per_simd,
        limiter="+".join(limiters),
    )


def parse_disassembly(text: str) -> dict[str, tuple[list[Instruction], dict[str, int]]]:
    funcs: dict[str, tuple[list[Instruction], dict[str, int]]] = {}
    cur_name: str | None = None
    cur_insns: list[Instruction] = []
    cur_labels: dict[str, int] = {}
    pending_labels: list[str] = []
    synth_pc = 0

    for line in text.splitlines():
        m_fn = RE_FN.match(line)
        if m_fn:
            if cur_name is not None:
                funcs[cur_name] = (cur_insns, cur_labels)
            cur_name = m_fn.group(2)
            cur_insns = []
            cur_labels = {}
            pending_labels = []
            synth_pc = int(m_fn.group(1), 16)
            continue

        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith(";"):
            continue

        m_lbl = RE_SYM_LABEL.match(stripped)
        if m_lbl:
            lbl = m_lbl.group(1)
            if cur_name is None:
                cur_name = lbl
                cur_insns = []
                cur_labels = {}
                pending_labels = []
                synth_pc = 0
            else:
                pending_labels.append(lbl)
            continue

        if cur_name is None:
            continue

        m_obj = RE_OBJDUMP_INS.match(line)
        if m_obj:
            op = m_obj.group(1)
            ops = (m_obj.group(2) or "").strip()
            pc = int(m_obj.group(3), 16)
            hex_words = m_obj.group(4).split()
            size = 4 * max(1, len(hex_words))
            for lbl in pending_labels:
                cur_labels[lbl] = len(cur_insns)
            pending_labels = []
            cur_insns.append(Instruction(pc=pc, size=size, op=op, ops=ops))
            continue

        m_plain = RE_PLAIN_INS.match(line)
        if m_plain:
            op = m_plain.group(1)
            ops = (m_plain.group(2) or "").strip()
            if op in ("disassembly", "file"):
                continue
            for lbl in pending_labels:
                cur_labels[lbl] = len(cur_insns)
            pending_labels = []
            cur_insns.append(Instruction(pc=synth_pc, size=4, op=op, ops=ops))
            synth_pc += 4

    if cur_name is not None:
        funcs[cur_name] = (cur_insns, cur_labels)
    return funcs


def resolve_branch_target_idx(
    ins: Instruction,
    pc_to_idx: dict[int, int],
    labels: dict[str, int],
    func_base_pc: int,
) -> int | None:
    if not (ins.op == "s_branch" or ins.op.startswith("s_cbranch_")):
        return None
    if not ins.ops:
        return None
    tok = ins.ops.split()[0].rstrip(",")
    if tok in labels:
        return labels[tok]
    try:
        imm = int(tok, 0)
        if imm >= 32768:
            imm -= 65536
        target_pc = (ins.pc + 4) + imm * 4
        if target_pc in pc_to_idx:
            return pc_to_idx[target_pc]
    except ValueError:
        pass
    m_off = RE_HEX_OFFSET.search(ins.ops)
    if m_off:
        target_pc = func_base_pc + int(m_off.group(1), 16)
        return pc_to_idx.get(target_pc)
    return None


def _is_exec_write(ins: Instruction) -> bool:
    if ins.op in EXEC_SAVE_OPS:
        return True
    if ins.op.startswith("v_cmpx_"):
        return True
    if ins.op in EXEC_PEEL_OPS or ins.op in ("s_mov_b32", "s_mov_b64", "s_or_b32", "s_or_b64"):
        first = ins.ops.split(",", 1)[0].strip() if ins.ops else ""
        if first in ("exec_lo", "exec_hi", "exec"):
            return True
    return False


def _is_exec_narrow_or_peel(ins: Instruction) -> bool:
    if ins.op in EXEC_SAVE_OPS:
        return True
    if ins.op.startswith("v_cmpx_"):
        return True
    if ins.op in EXEC_PEEL_OPS:
        first = ins.ops.split(",", 1)[0].strip() if ins.ops else ""
        if first in ("exec_lo", "exec_hi", "exec"):
            return True
    return False


def detect_waterfall_loops(
    insns: list[Instruction],
    labels: dict[str, int],
) -> list[WaterfallLoop]:
    if not insns:
        return []
    pc_to_idx = {ins.pc: i for i, ins in enumerate(insns)}
    func_base_pc = insns[0].pc

    candidates: list[WaterfallLoop] = []
    for b_idx, ins in enumerate(insns):
        if not (ins.op == "s_branch" or ins.op.startswith("s_cbranch_")):
            continue
        t_idx = resolve_branch_target_idx(ins, pc_to_idx, labels, func_base_pc)
        if t_idx is None or t_idx > b_idx:
            continue

        body = insns[t_idx : b_idx + 1]
        header_window = body[: min(len(body), 24)]
        rfl_positions = [
            (idx_in_body, x)
            for idx_in_body, x in enumerate(header_window)
            if x.op.startswith("v_readfirstlane")
        ]
        if not rfl_positions:
            continue

        matched_rfl_pcs: list[int] = []
        has_header_waterfall = False
        for rfl_i, rfl in rfl_positions:
            parts = [p.strip() for p in rfl.ops.split(",")]
            if len(parts) < 2:
                continue
            s_dst, v_src = parts[0], parts[1]
            cmp_end = min(len(body), rfl_i + 16)
            for ci in range(rfl_i + 1, cmp_end):
                cx = body[ci]
                if not cx.op.startswith(("v_cmp_eq_", "v_cmpx_eq_", "v_cmp_lg_", "v_cmpx_lg_")):
                    continue
                op_tokens = set(re.findall(r"\b[vs]\d+\b", cx.ops))
                if s_dst in op_tokens and v_src in op_tokens:
                    if cx.op.startswith("v_cmpx_"):
                        has_header_waterfall = True
                        matched_rfl_pcs.append(rfl.pc)
                        break
                    save_end = min(len(body), ci + 12)
                    if any(
                        body[si].op in EXEC_SAVE_OPS or body[si].op.startswith("v_cmpx_")
                        for si in range(ci + 1, save_end)
                    ):
                        has_header_waterfall = True
                        matched_rfl_pcs.append(rfl.pc)
                        break
        if not has_header_waterfall:
            continue

        latch_start = max(0, len(body) - 16)
        latch_window = body[latch_start:]
        has_latch_exec_peel = any(
            x.op in EXEC_PEEL_OPS
            and (x.ops.split(",", 1)[0].strip() if x.ops else "") in ("exec_lo", "exec_hi", "exec")
            for x in latch_window
        )
        if not has_latch_exec_peel:
            continue

        if ins.op == "s_cbranch_execnz":
            is_exec_loop = True
        elif ins.op == "s_branch":
            has_execz_exit = False
            for j in range(t_idx, b_idx):
                if insns[j].op == "s_cbranch_execz":
                    exit_tgt = resolve_branch_target_idx(insns[j], pc_to_idx, labels, func_base_pc)
                    if exit_tgt is None or exit_tgt > b_idx or exit_tgt < t_idx:
                        has_execz_exit = True
                        break
            is_exec_loop = has_execz_exit
        else:
            is_exec_loop = False

        if not is_exec_loop:
            continue

        candidates.append(
            WaterfallLoop(
                start_idx=t_idx,
                end_idx=b_idx,
                start_pc=insns[t_idx].pc,
                end_pc=insns[b_idx].pc,
                insn_count=b_idx - t_idx + 1,
                backedge_op=ins.op,
                readfirstlane_pcs=tuple(matched_rfl_pcs),
            )
        )

    candidates.sort(key=lambda w: (w.insn_count, w.start_idx, w.end_idx))
    innermost: list[WaterfallLoop] = []
    for cand in candidates:
        encloses_existing = any(
            cand.start_idx <= ex.start_idx and ex.end_idx <= cand.end_idx
            for ex in innermost
        )
        if not encloses_existing:
            innermost.append(cand)
    innermost.sort(key=lambda w: (w.start_idx, w.end_idx))
    return innermost


def classify_instruction(ins: Instruction) -> str:
    op = ins.op
    if op.startswith(("v_wmma_", "v_swmmac_")):
        return "WMMA"
    if op.startswith("scratch_"):
        return "SCRATCH"
    if op.startswith(("s_wait_", "s_waitcnt", "s_barrier", "s_delay_alu", "s_sleep")):
        return "WAIT"
    if op == "s_branch" or op == "s_endpgm" or op.startswith(
        ("s_cbranch_", "s_setpc_", "s_swappc_", "s_call_", "s_rfe_", "s_trap")
    ):
        return "BRANCH"
    if op.startswith("ds_"):
        return "LDS"
    if op.startswith((
        "global_",
        "flat_",
        "buffer_",
        "tbuffer_",
        "image_",
        "s_load_",
        "s_buffer_load_",
        "s_store_",
        "s_buffer_store_",
        "s_atomic_",
        "s_prefetch_",
        "s_dcache_",
        "s_gl1_inv",
        "tensor_",
    )):
        return "VMEM"
    if op.startswith("v_"):
        return "VALU"
    if op in ("s_nop", "s_clause", "s_sendmsg", "s_sendmsghalt", "s_code_end", "s_inst_prefetch", "s_setprio"):
        return "OTHER"
    if op.startswith("s_"):
        return "SALU"
    return "OTHER"


def diagnose_loop(
    counts: dict[str, int],
    total_insns: int,
    s_wait_only_count: int,
    s_wait_mem_count: int,
    waterfalls_in_loop: list[WaterfallLoop],
    meta: KernelMetadata | None,
    occ: OccupancyInfo | None,
) -> list[dict[str, str]]:
    diags: list[dict[str, str]] = []
    wmma = counts["WMMA"]
    valu = counts["VALU"]
    lds = counts["LDS"]
    vmem = counts["VMEM"]
    wait = counts["WAIT"]
    scratch = counts["SCRATCH"]

    wmma_density = wmma / total_insns if total_insns else 0.0
    wait_ratio = wait / total_insns if total_insns else 0.0
    s_wait_ratio = s_wait_only_count / total_insns if total_insns else 0.0
    s_wait_mem_ratio = s_wait_mem_count / total_insns if total_insns else 0.0
    lds_ratio = lds / total_insns if total_insns else 0.0
    vmem_ratio = vmem / total_insns if total_insns else 0.0
    valu_ratio = valu / total_insns if total_insns else 0.0

    if waterfalls_in_loop:
        diags.append({
            "code": "WATERFALL_IN_LOOP",
            "severity": "critical",
            "message": f"ホットループ内に Waterfall ループが {len(waterfalls_in_loop)} 箇所混入（非均一 VGPR インデックスによる最大 32x 直列化リスク）",
        })
    if scratch > 0:
        diags.append({
            "code": "SCRATCH_IN_LOOP",
            "severity": "critical",
            "message": f"ホットループ内に scratch 命令が {scratch} 件存在（レジスタスピル）",
        })
    if wmma > 0 and (wmma_density < 0.15 or (valu / wmma) >= 4.0):
        diags.append({
            "code": "VALU_HEAVY",
            "severity": "high",
            "message": f"WMMA 密度が低い ({wmma_density * 100:.1f}%, VALU/WMMA={valu / wmma:.2f}, VALU={valu_ratio * 100:.1f}%) — 逆量子化・アドレス計算等の VALU 過多",
        })
    elif wmma == 0 and valu_ratio >= 0.55:
        diags.append({
            "code": "VALU_DOMINATED",
            "severity": "medium",
            "message": f"VALU 比率が高い ({valu_ratio * 100:.1f}%) — 算術/アドレス計算の削減余地あり",
        })
    if lds_ratio >= 0.25:
        diags.append({
            "code": "LDS_HEAVY",
            "severity": "high",
            "message": f"LDS 命令比率が高い ({lds_ratio * 100:.1f}%) — LDS 帯域・バンク競合・ステージング過剰の可能性",
        })
    if s_wait_mem_ratio >= 0.10 or wait_ratio >= 0.18:
        diags.append({
            "code": "WAIT_HEAVY",
            "severity": "high",
            "message": f"待機命令比率が高い (WAIT={wait_ratio * 100:.1f}%, s_wait_mem={s_wait_mem_ratio * 100:.1f}%, s_wait_all={s_wait_ratio * 100:.1f}%) — プリフェッチ距離不足・レイテンシ隠蔽不足",
        })
    if vmem_ratio >= 0.25:
        diags.append({
            "code": "VMEM_HEAVY",
            "severity": "medium",
            "message": f"VMEM/SMEM 命令比率が高い ({vmem_ratio * 100:.1f}%) — ベクトル化 (b128) や再利用改善の余地あり",
        })
    if occ is not None and occ.waves_per_simd <= 4.0:
        vgpr_note = f"VGPR={meta.vgpr_count}" if meta is not None else ""
        lds_note = f"LDS={meta.lds_size}" if meta is not None else ""
        diags.append({
            "code": "LOW_OCCUPANCY",
            "severity": "high",
            "message": f"理論 occupancy が低い ({occ.waves_per_simd:.1f} waves/SIMD, 制約={occ.limiter}, {vgpr_note} {lds_note})",
        })
    if not diags:
        diags.append({
            "code": "BALANCED",
            "severity": "info",
            "message": f"顕著な ISA 異常なし (WMMA={wmma_density * 100:.1f}%, WAIT={wait_ratio * 100:.1f}%, LDS={lds_ratio * 100:.1f}%)",
        })
    return diags


def extract_anchor_loops(
    kernel_name: str,
    insns: list[Instruction],
    labels: dict[str, int],
    anchor: str = "v_wmma",
    meta: KernelMetadata | None = None,
    arch: ArchProfile | None = None,
    source: str = "",
) -> list[LoopAnalysis]:
    if not insns:
        return []
    pc_to_idx = {ins.pc: i for i, ins in enumerate(insns)}
    func_base_pc = insns[0].pc
    anchor_re = re.compile(anchor)
    all_waterfalls = detect_waterfall_loops(insns, labels)

    raw_loops: list[tuple[int, int, str, int]] = []
    for b_idx, ins in enumerate(insns):
        if not (ins.op == "s_branch" or ins.op.startswith("s_cbranch_")):
            continue
        t_idx = resolve_branch_target_idx(ins, pc_to_idx, labels, func_base_pc)
        if t_idx is None or t_idx > b_idx:
            continue
        anchor_cnt = sum(1 for x in insns[t_idx : b_idx + 1] if anchor_re.search(x.op))
        if anchor_cnt > 0:
            raw_loops.append((t_idx, b_idx, ins.op, anchor_cnt))

    if not raw_loops:
        return []

    raw_loops.sort(key=lambda item: (item[1] - item[0], item[0], item[1]))
    innermost_spans: list[tuple[int, int, str, int]] = []
    for cand in raw_loops:
        t_c, b_c, _, _ = cand
        encloses = any(t_c <= t_e and b_e <= b_c for t_e, b_e, _, _ in innermost_spans)
        if not encloses:
            innermost_spans.append(cand)

    innermost_spans.sort(key=lambda item: (-item[3], item[1] - item[0], item[0]))

    occ = compute_occupancy(meta, arch) if (meta is not None and arch is not None) else None
    demangled = meta.demangled if meta is not None else kernel_name
    short = meta.short if meta is not None else shorten_kernel_name(kernel_name)

    results: list[LoopAnalysis] = []
    for t_idx, b_idx, backedge_op, anchor_cnt in innermost_spans:
        body = insns[t_idx : b_idx + 1]
        counts = {cat: 0 for cat in INSN_CATEGORIES}
        s_wait_only = 0
        s_wait_mem = 0
        s_wait_alu = 0
        barrier_cnt = 0
        delay_alu_cnt = 0
        smem_cnt = 0
        dual_issue_cnt = 0

        for x in body:
            cat = classify_instruction(x)
            counts[cat] += 1
            if x.op.startswith(("s_wait_", "s_waitcnt")):
                s_wait_only += 1
                if x.op == "s_wait_alu":
                    s_wait_alu += 1
                else:
                    s_wait_mem += 1
            elif x.op.startswith("s_barrier"):
                barrier_cnt += 1
            elif x.op == "s_delay_alu":
                delay_alu_cnt += 1
            if x.op.startswith(("s_load_", "s_buffer_load_", "s_store_", "s_buffer_store_")):
                smem_cnt += 1
            if "::" in x.ops or x.op.startswith("v_dual_"):
                dual_issue_cnt += 1

        total = len(body)
        wmma = counts["WMMA"]
        wf_inside = [
            w for w in all_waterfalls if w.start_idx >= t_idx and w.end_idx <= b_idx
        ]
        diags = diagnose_loop(counts, total, s_wait_only, s_wait_mem, wf_inside, meta, occ)

        results.append(
            LoopAnalysis(
                kernel_name=kernel_name,
                demangled=demangled,
                short=short,
                source=source or (meta.source if meta is not None else ""),
                anchor=anchor,
                start_idx=t_idx,
                end_idx=b_idx,
                start_pc=insns[t_idx].pc,
                end_pc=insns[b_idx].pc,
                total_insns=total,
                anchor_count=anchor_cnt,
                backedge_op=backedge_op,
                counts=counts,
                s_wait_only_count=s_wait_only,
                s_wait_mem_count=s_wait_mem,
                s_wait_alu_count=s_wait_alu,
                barrier_count=barrier_cnt,
                delay_alu_count=delay_alu_cnt,
                smem_count=smem_cnt,
                dual_issue_count=dual_issue_cnt,
                wmma_density=wmma / total if total else 0.0,
                non_wmma_ratio=(total - wmma) / total if total else 0.0,
                non_wmma_per_wmma=(total - wmma) / wmma if wmma > 0 else None,
                valu_per_wmma=counts["VALU"] / wmma if wmma > 0 else None,
                wait_ratio=counts["WAIT"] / total if total else 0.0,
                s_wait_ratio=s_wait_only / total if total else 0.0,
                s_wait_mem_ratio=s_wait_mem / total if total else 0.0,
                lds_ratio=counts["LDS"] / total if total else 0.0,
                vmem_ratio=counts["VMEM"] / total if total else 0.0,
                waterfalls_in_loop=wf_inside,
                diagnoses=diags,
                vgpr_count=meta.vgpr_count if meta is not None else None,
                sgpr_count=meta.sgpr_count if meta is not None else None,
                lds_size=meta.lds_size if meta is not None else None,
                waves_per_simd=occ.waves_per_simd if occ is not None else None,
            )
        )
    return results


def is_amdgpu_elf(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            hdr = f.read(64)
    except OSError:
        return False
    if len(hdr) < 20 or hdr[:4] != ELF_MAGIC:
        return False
    e_machine = struct.unpack_from("<H", hdr, 18)[0]
    return e_machine == EM_AMDGPU


def split_offload_bundles(fatbin_bytes: bytes) -> list[bytes]:
    offsets: list[int] = []
    pos = 0
    while True:
        idx = fatbin_bytes.find(BUNDLE_MAGIC, pos)
        if idx < 0:
            break
        offsets.append(idx)
        pos = idx + len(BUNDLE_MAGIC)
    if len(offsets) <= 1:
        return [fatbin_bytes] if fatbin_bytes else []
    chunks: list[bytes] = []
    for i, start in enumerate(offsets):
        end = offsets[i + 1] if i + 1 < len(offsets) else len(fatbin_bytes)
        chunks.append(fatbin_bytes[start:end])
    return chunks


def extract_hsacos_from_input(
    input_path: Path,
    arch_name: str,
    tools: dict[str, str],
    out_dir: Path,
) -> tuple[list[tuple[str, Path]], str | None]:
    if not input_path.is_file():
        return [], f"入力ファイルが存在しません: {input_path}"

    if is_amdgpu_elf(input_path):
        return [(input_path.name, input_path)], None

    sec_proc = subprocess.run(
        [tools["readelf"], "-S", "-W", str(input_path)],
        capture_output=True,
        text=True,
    )
    if sec_proc.returncode != 0:
        return [], f"ELF セクション読み取り失敗 ({input_path}): {sec_proc.stderr.strip()}"

    if ".hip_fatbin" not in sec_proc.stdout:
        return [], None

    fatbin = out_dir / "device.bundle"
    dummy_out = out_dir / "stripped.o"
    r1 = subprocess.run(
        [tools["objcopy"], "--dump-section", f".hip_fatbin={fatbin}", str(input_path), str(dummy_out)],
        capture_output=True,
        text=True,
    )
    if r1.returncode != 0 or not fatbin.is_file() or fatbin.stat().st_size == 0:
        return [], f".hip_fatbin 抽出失敗 ({input_path}): {r1.stderr.strip()}"

    raw = fatbin.read_bytes()
    chunks = split_offload_bundles(raw)
    hsacos: list[tuple[str, Path]] = []
    errors: list[str] = []
    for ci, chunk in enumerate(chunks):
        chunk_file = out_dir / f"bundle_{ci}.bin"
        chunk_file.write_bytes(chunk)
        hsaco = out_dir / f"{arch_name}_{ci}.hsaco"
        r2 = subprocess.run(
            [
                tools["bundler"],
                "--unbundle",
                "--type=o",
                f"--targets=hip-amdgcn-amd-amdhsa--{arch_name}",
                f"--input={chunk_file}",
                f"--output={hsaco}",
            ],
            capture_output=True,
            text=True,
        )
        if r2.returncode == 0 and hsaco.is_file() and hsaco.stat().st_size > 0:
            lbl = input_path.name if len(chunks) == 1 else f"{input_path.name}#{ci}"
            hsacos.append((lbl, hsaco))
        else:
            errors.append(r2.stderr.strip() or f"bundle#{ci} empty")

    if errors or not hsacos:
        return [], f"{arch_name} code object 展開失敗 ({input_path}): {'; '.join(errors[:3])}"
    return hsacos, None


@dataclass
class KernelBundle:
    meta: KernelMetadata
    insns: list[Instruction]
    labels: dict[str, int]
    waterfalls: list[WaterfallLoop]


def inspect_single_hsaco(
    hsaco_path: Path,
    source_label: str,
    arch: ArchProfile,
    tools: dict[str, str],
    name_filter: re.Pattern[str] | None = None,
) -> tuple[list[KernelBundle] | None, str | None]:
    r_notes = subprocess.run(
        [tools["readelf"], "--notes", str(hsaco_path)],
        capture_output=True,
        text=True,
    )
    if r_notes.returncode != 0:
        return None, f"llvm-readelf --notes 失敗 ({source_label}): {r_notes.stderr.strip()}"
    metas, err = parse_amdhsa_notes(
        r_notes.stdout,
        cxxfilt_bin=tools.get("cxxfilt"),
        source=source_label,
        arch=arch.name,
    )
    if metas is None:
        return None, f"{source_label}: {err}"

    if name_filter is not None:
        metas = [
            m
            for m in metas
            if name_filter.search(m.name)
            or name_filter.search(m.demangled)
            or name_filter.search(m.short)
        ]
        if not metas:
            return [], None

    r_dis = subprocess.run(
        [tools["objdump"], "-d", f"--mcpu={arch.name}", str(hsaco_path)],
        capture_output=True,
        text=True,
    )
    if r_dis.returncode != 0:
        return None, f"llvm-objdump -d 失敗 ({source_label}): {r_dis.stderr.strip()}"
    funcs = parse_disassembly(r_dis.stdout)

    bundles: list[KernelBundle] = []
    for meta in metas:
        insns, lbls = funcs.get(meta.name, ([], {}))
        if not insns:
            return None, f"{source_label}: {meta.name} の逆アセンブル結果に命令がありません"
        wfs = detect_waterfall_loops(insns, lbls)
        bundles.append(KernelBundle(meta=meta, insns=insns, labels=lbls, waterfalls=wfs))
    return bundles, None


def inspect_input_artifact(
    input_path: Path,
    source_label: str,
    arch: ArchProfile,
    tools: dict[str, str],
    name_filter: re.Pattern[str] | None = None,
    allow_no_fatbin: bool = False,
) -> tuple[list[KernelBundle] | None, str | None]:
    if input_path.suffix in (".s", ".asm", ".isa"):
        if not input_path.is_file():
            return None, f"アセンブリファイルが存在しません: {input_path}"
        text = input_path.read_text(encoding="utf-8", errors="replace")
        asm = re.sub(r"(?ms)^amdhsa\.kernels:.*?^\.\.\.\s*$", "", text)
        funcs = parse_disassembly(asm)
        if not funcs:
            return None, f"{input_path}: 逆アセンブリから関数を解析できません"
        metas_from_notes, err = parse_amdhsa_notes(text, tools.get("cxxfilt"), source=source_label, arch=arch.name)
        if "amdhsa.kernels:" in text and metas_from_notes is None:
            return None, f"{source_label}: {err}"
        meta_by_name = {m.name: m for m in (metas_from_notes or [])}
        bundles: list[KernelBundle] = []
        for fn_name, (insns, lbls) in funcs.items():
            if not insns:
                return None, f"{source_label}: {fn_name} に命令がありません"
            meta = meta_by_name.get(fn_name)
            if meta is None:
                meta = KernelMetadata(
                    name=fn_name,
                    demangled=fn_name,
                    short=shorten_kernel_name(fn_name),
                    vgpr_count=0,
                    vgpr_spill_count=0,
                    sgpr_count=0,
                    sgpr_spill_count=0,
                    lds_size=0,
                    private_segment_fixed_size=0,
                    kernarg_segment_size=0,
                    workgroup_size=256,
                    reqd_workgroup_size=None,
                    wavefront_size=arch.wave_size,
                    uses_dynamic_stack=False,
                    source=source_label,
                    arch=arch.name,
                )
            if name_filter is not None and not (
                name_filter.search(meta.name)
                or name_filter.search(meta.demangled)
                or name_filter.search(meta.short)
            ):
                continue
            wfs = detect_waterfall_loops(insns, lbls)
            bundles.append(KernelBundle(meta=meta, insns=insns, labels=lbls, waterfalls=wfs))
        return bundles, None

    with tempfile.TemporaryDirectory() as tmp:
        hsacos, err = extract_hsacos_from_input(input_path, arch.name, tools, Path(tmp))
        if err is not None:
            return None, err
        if not hsacos:
            if allow_no_fatbin:
                return [], None
            return None, f"{input_path}: .hip_fatbin または AMDGPU ELF が見つかりません"
        all_bundles: list[KernelBundle] = []
        for _, hsaco in hsacos:
            bs, berr = inspect_single_hsaco(hsaco, source_label, arch, tools, name_filter=name_filter)
            if bs is None:
                return None, berr
            all_bundles.extend(bs)
        return all_bundles, None


def _resolve_entry_args(entry: dict[str, Any]) -> list[str]:
    if entry.get("arguments"):
        return list(entry["arguments"])
    return shlex.split(entry.get("command", ""))


def _resolve_object_path(entry: dict[str, Any], build_dir: Path) -> Path | None:
    base_dir = Path(entry.get("directory") or build_dir)
    raw_out: str | None = entry.get("output")
    if not raw_out:
        args = _resolve_entry_args(entry)
        for i, a in enumerate(args):
            if a == "-o" and i + 1 < len(args):
                raw_out = args[i + 1]
                break
    if not raw_out:
        return None
    out = Path(raw_out)
    if out.is_absolute():
        return out
    cand = base_dir / out
    if cand.is_file():
        return cand
    relocated = build_dir / out
    return relocated if relocated.is_file() else cand


def _is_product_hip_source(file_path: str) -> bool:
    p = file_path.replace("\\", "/")
    return p.endswith(".hip") and ("/src/" in f"/{p}" or p.startswith("src/")) and "/tests/" not in f"/{p}"


def _infer_repo_relative(file_path: str) -> str:
    p = file_path.replace("\\", "/")
    idx = p.rfind("/src/")
    if idx >= 0:
        return p[idx + 1 :]
    return p


def collect_build_dir_targets(
    build_dir: Path,
    include_mcu: bool = True,
) -> tuple[list[tuple[str, Path, bool]], str | None, str | None]:
    db_path = build_dir / "compile_commands.json"
    if not db_path.is_file():
        return [], None, f"{db_path} が見つかりません。先にビルドを実行してください"
    try:
        compile_db = json.loads(db_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [], None, f"{db_path} の JSON 解析失敗: {exc}"

    compiler_hint: str | None = None
    targets: list[tuple[str, Path, bool]] = []
    seen: set[Path] = set()
    for entry in compile_db:
        src = str(entry.get("file", ""))
        if not src.endswith(".hip"):
            continue
        if compiler_hint is None:
            for a in _resolve_entry_args(entry):
                if Path(a).name != "ccache":
                    compiler_hint = a
                    break
        if not _is_product_hip_source(src):
            continue
        obj = _resolve_object_path(entry, build_dir)
        if obj is None:
            return [], compiler_hint, f"{src}: compile_commands.json から .hip.o を解決できません"
        resolved = obj.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        targets.append((_infer_repo_relative(src), obj, True))

    if include_mcu:
        manifest = build_dir / "gpu_mcu_images.txt"
        if manifest.is_file():
            for raw in manifest.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line:
                    continue
                p = Path(line)
                if not p.is_file():
                    alt = build_dir / p.name
                    if alt.is_file():
                        p = alt
                targets.append((p.name, p, False))

    if not targets:
        return [], compiler_hint, f"{build_dir}: 解析対象の .hip.o / .hsaco が見つかりません"
    return targets, compiler_hint, None


def load_kernel_bundles(
    build_dir: Path | None,
    inputs: list[Path],
    arch: ArchProfile,
    name_filter: re.Pattern[str] | None,
    include_mcu: bool,
    jobs: int,
) -> tuple[list[KernelBundle] | None, list[str]]:
    targets: list[tuple[str, Path, bool]] = []
    compiler_hint: str | None = None
    if build_dir is not None:
        b_targets, compiler_hint, b_err = collect_build_dir_targets(build_dir, include_mcu=include_mcu)
        if b_err is not None:
            return None, [b_err]
        targets.extend(b_targets)
    for inp in inputs:
        targets.append((str(inp), inp, False))
    if not targets:
        return None, ["--build-dir または解析対象ファイル (--input / 位置引数) を指定してください"]

    needs_llvm = any(p.suffix not in (".s", ".asm", ".isa") for _, p, _ in targets)
    tools: dict[str, str] = {}
    if needs_llvm:
        tools, missing = resolve_tools(compiler_hint)
        if missing:
            return None, [f"必要な LLVM ツールが見つかりません: {', '.join(missing)}"]
    else:
        cxxfilt = find_llvm_tool("llvm-cxxfilt") or shutil.which("c++filt")
        if cxxfilt:
            tools["cxxfilt"] = cxxfilt

    errors: list[str] = []
    all_bundles: list[KernelBundle] = []
    workers = max(1, min(jobs, len(targets)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            (
                lbl,
                pool.submit(
                    inspect_input_artifact,
                    path,
                    lbl,
                    arch,
                    tools,
                    name_filter,
                    allow_no_fatbin,
                ),
            )
            for lbl, path, allow_no_fatbin in targets
        ]
        for lbl, fut in futs:
            bs, err = fut.result()
            if bs is None:
                errors.append(err or f"{lbl}: 解析失敗")
                continue
            all_bundles.extend(bs)

    if errors:
        return None, errors
    if not all_bundles:
        return None, ["解析対象カーネルが 0 件です（フィルタ条件または入力ファイルを確認してください）"]
    return all_bundles, []


def _parse_int_field(row: dict[str, str], keys: tuple[str, ...]) -> int | None:
    lower_map = {k.lower().strip(): v for k, v in row.items() if k is not None}
    for k in keys:
        if k in lower_map and lower_map[k] != "":
            try:
                return int(lower_map[k])
            except (ValueError, TypeError):
                return None
    return None


def _parse_str_field(row: dict[str, str], keys: tuple[str, ...]) -> str:
    lower_map = {k.lower().strip(): v for k, v in row.items() if k is not None}
    for k in keys:
        if lower_map.get(k):
            return lower_map[k].strip()
    return ""


def parse_rocprof_csv_text(text: str) -> tuple[list[TraceEvent] | None, str | None]:
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames:
        return None, "CSV ヘッダが見つかりません"

    events: list[TraceEvent] = []
    for row in reader:
        name = _parse_str_field(
            row,
            ("kernel_name", "kernelname", "name", "demangled_name", "kernel"),
        )
        if not name:
            continue
        start_ns = _parse_int_field(
            row,
            ("start_timestamp", "begin_timestamp", "startns", "beginns", "start_ns", "begin_ns", "start"),
        )
        end_ns = _parse_int_field(
            row,
            ("end_timestamp", "endns", "end_ns", "end"),
        )
        if start_ns is None or end_ns is None:
            dur_ns = _parse_int_field(row, ("duration_ns", "durationns", "duration"))
            if start_ns is not None and dur_ns is not None:
                end_ns = start_ns + dur_ns
            else:
                return None, f"CSV の時刻が不正です（{reader.line_num} 行目）"
        if end_ns < start_ns:
            return None, f"CSV の終了時刻が開始時刻より前です（{reader.line_num} 行目）"

        gx = _parse_int_field(row, ("grid_size_x", "grid_x", "grd_x"))
        gy = _parse_int_field(row, ("grid_size_y", "grid_y", "grd_y"))
        gz = _parse_int_field(row, ("grid_size_z", "grid_z", "grd_z"))
        if gx is not None:
            grid = f"({gx},{gy if gy is not None else 1},{gz if gz is not None else 1})"
        else:
            grid = _parse_str_field(row, ("grid_size", "grid", "grd")) or "-"

        wx = _parse_int_field(row, ("workgroup_size_x", "workgroup_x", "wgr_x"))
        wy = _parse_int_field(row, ("workgroup_size_y", "workgroup_y", "wgr_y"))
        wz = _parse_int_field(row, ("workgroup_size_z", "workgroup_z", "wgr_z"))
        if wx is not None:
            wg = f"({wx},{wy if wy is not None else 1},{wz if wz is not None else 1})"
        else:
            wg = _parse_str_field(row, ("workgroup_size", "workgroup", "wgr")) or "-"

        queue_id = _parse_str_field(row, ("queue_id", "queue"))
        stream_id = _parse_str_field(row, ("stream_id", "stream"))
        events.append(
            TraceEvent(
                kernel_name=name,
                grid=grid,
                workgroup=wg,
                start_ns=start_ns,
                end_ns=end_ns,
                queue_id=queue_id,
                stream_id=stream_id,
            )
        )

    if not events:
        return None, "CSV から有効なカーネルディスパッチ行を抽出できませんでした"
    return events, None


def _fmt_dim_dict(val: Any) -> str:
    if isinstance(val, dict):
        return f"({val.get('x', 1)},{val.get('y', 1)},{val.get('z', 1)})"
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return f"({val[0]},{val[1]},{val[2]})"
    if val is not None:
        return str(val)
    return "-"


def parse_rocprof_json_text(text: str) -> tuple[list[TraceEvent] | None, str | None]:
    try:
        data = json.loads(text)
    except Exception as exc:
        return None, f"JSON 解析失敗: {exc}"

    events: list[TraceEvent] = []
    if isinstance(data, dict) and "rocprofiler-sdk-tool" in data:
        tool_entries = data["rocprofiler-sdk-tool"]
        if isinstance(tool_entries, list):
            for entry in tool_entries:
                if not isinstance(entry, dict):
                    continue
                sym_map: dict[int, str] = {}
                for sym in entry.get("kernel_symbols", []) or []:
                    if isinstance(sym, dict) and "kernel_id" in sym:
                        sym_map[int(sym["kernel_id"])] = str(
                            sym.get("formatted_kernel_name")
                            or sym.get("demangled_kernel_name")
                            or sym.get("kernel_name")
                            or sym["kernel_id"]
                        )
                buf = entry.get("buffer_records", {})
                dispatches = buf.get("kernel_dispatch", []) if isinstance(buf, dict) else []
                for d in dispatches or []:
                    if not isinstance(d, dict):
                        continue
                    info = d.get("dispatch_info", {}) if isinstance(d.get("dispatch_info"), dict) else d
                    kid = info.get("kernel_id")
                    name = (
                        sym_map.get(int(kid))
                        if kid is not None and int(kid) in sym_map
                        else str(d.get("kernel_name") or info.get("kernel_name") or kid or "")
                    )
                    if not name:
                        continue
                    st = d.get("start_timestamp")
                    en = d.get("end_timestamp")
                    if st is None or en is None:
                        continue
                    q = info.get("queue_id", "")
                    if isinstance(q, dict):
                        q = str(q.get("handle", ""))
                    events.append(
                        TraceEvent(
                            kernel_name=name,
                            grid=_fmt_dim_dict(info.get("grid_size")),
                            workgroup=_fmt_dim_dict(info.get("workgroup_size")),
                            start_ns=int(st),
                            end_ns=int(en),
                            queue_id=str(q),
                        )
                    )
    elif isinstance(data, list) or (isinstance(data, dict) and isinstance(data.get("events"), list)):
        rows = data if isinstance(data, list) else data["events"]
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = str(
                row.get("kernel_name")
                or row.get("Kernel_Name")
                or row.get("name")
                or row.get("Name")
                or ""
            )
            if not name:
                continue
            st = (
                row.get("start_timestamp")
                if row.get("start_timestamp") is not None
                else row.get("start_ns", row.get("Start_Timestamp"))
            )
            en = (
                row.get("end_timestamp")
                if row.get("end_timestamp") is not None
                else row.get("end_ns", row.get("End_Timestamp"))
            )
            if st is None or en is None:
                continue
            grid = _fmt_dim_dict(row.get("grid") or row.get("grid_size"))
            wg = _fmt_dim_dict(row.get("workgroup") or row.get("workgroup_size"))
            events.append(
                TraceEvent(
                    kernel_name=name,
                    grid=grid,
                    workgroup=wg,
                    start_ns=int(st),
                    end_ns=int(en),
                    queue_id=str(row.get("queue_id", "")),
                    stream_id=str(row.get("stream_id", "")),
                )
            )
    else:
        return None, "未対応の JSON トレース構造です"

    if not events:
        return None, "JSON から有効なカーネルディスパッチを抽出できませんでした"
    if any(ev.end_ns < ev.start_ns for ev in events):
        return None, "JSON の終了時刻が開始時刻より前です"
    return events, None


def load_trace_events(path: Path) -> tuple[list[TraceEvent] | None, Path | None, str | None]:
    target = path
    if target.is_dir():
        csvs = sorted(target.rglob("*kernel_trace*.csv"))
        if csvs:
            target = csvs[0]
        else:
            jsons = sorted(target.rglob("*results*.json")) or sorted(target.rglob("*.json"))
            if jsons:
                target = jsons[0]
            else:
                return None, None, f"ディレクトリ内に rocprofv3 CSV/JSON が見つかりません: {path}"
    if not target.is_file():
        return None, None, f"トレースファイルが存在しません: {target}"
    text = target.read_text(encoding="utf-8", errors="replace")
    if target.suffix.lower() == ".json":
        events, err = parse_rocprof_json_text(text)
    else:
        events, err = parse_rocprof_csv_text(text)
    return events, target, err


def segment_trace_bursts(
    events: list[TraceEvent],
    split_gap_ms: float,
) -> list[list[TraceEvent]]:
    ordered = sorted(events, key=lambda e: (e.start_ns, e.end_ns))
    if not ordered:
        return []
    threshold_ns = int(split_gap_ms * 1_000_000.0)
    bursts: list[list[TraceEvent]] = [[ordered[0]]]
    cur_end = ordered[0].end_ns
    for ev in ordered[1:]:
        if ev.start_ns - cur_end >= threshold_ns:
            bursts.append([ev])
            cur_end = ev.end_ns
        else:
            bursts[-1].append(ev)
            if ev.end_ns > cur_end:
                cur_end = ev.end_ns
    return bursts


def analyze_trace_events(
    events: list[TraceEvent],
    group_by: str = "kernel_grid",
    window_start_ms: float | None = None,
    window_end_ms: float | None = None,
    split_gap_ms: float | None = None,
    burst_index: int | None = None,
    max_gap_us: float | None = None,
    name_filter: re.Pattern[str] | None = None,
    short_names: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    ordered = sorted(events, key=lambda e: (e.start_ns, e.end_ns))
    if not ordered:
        return None, "解析対象イベントが 0 件です"

    t0 = ordered[0].start_ns
    if window_start_ms is not None or window_end_ms is not None:
        lo = t0 + int(window_start_ms * 1_000_000.0) if window_start_ms is not None else -1
        hi = t0 + int(window_end_ms * 1_000_000.0) if window_end_ms is not None else (1 << 62)
        ordered = [e for e in ordered if e.start_ns >= lo and e.end_ns <= hi]
        if not ordered:
            return None, "指定時間窓内にカーネルイベントが 0 件です"

    burst_summaries: list[dict[str, Any]] = []
    if split_gap_ms is not None and (not math.isfinite(split_gap_ms) or split_gap_ms <= 0):
        return None, "--split-gap-ms には正の有限値を指定してください"
    if burst_index is not None and split_gap_ms is None:
        return None, "--burst には --split-gap-ms が必要です"
    if split_gap_ms is not None:
        bursts = segment_trace_bursts(ordered, split_gap_ms)
        for bi, b in enumerate(bursts):
            b_wall_us = (max(x.end_ns for x in b) - b[0].start_ns) / 1000.0
            burst_summaries.append({
                "index": bi,
                "dispatches": len(b),
                "start_offset_ms": (b[0].start_ns - t0) / 1_000_000.0,
                "wall_us": round(b_wall_us, 3),
            })
        if burst_index is not None:
            try:
                ordered = bursts[burst_index]
            except IndexError:
                return None, f"burst index {burst_index} が範囲外です (bursts={len(bursts)})"

    min_start = ordered[0].start_ns
    max_end = max(e.end_ns for e in ordered)
    wall_ns = max(0, max_end - min_start)

    kernel_groups: dict[tuple[str, str], list[int]] = {}
    total_kernel_sum_ns = 0
    for e in ordered:
        dur = max(0, e.end_ns - e.start_ns)
        total_kernel_sum_ns += dur
        key = (e.kernel_name, e.grid) if group_by == "kernel_grid" else (e.kernel_name, "*")
        kernel_groups.setdefault(key, []).append(dur)

    busy_union_ns = 0
    cur_s = ordered[0].start_ns
    cur_e = ordered[0].end_ns
    last_kernel = ordered[0].kernel_name
    last_grid = ordered[0].grid

    gap_pairs: dict[tuple[str, str], list[int]] = {}
    total_idle_gap_ns = 0
    total_gap_count = 0
    excluded_large_gap_ns = 0
    excluded_large_gap_count = 0
    max_gap_ns = int(max_gap_us * 1000.0) if max_gap_us is not None else None

    for e in ordered[1:]:
        if e.start_ns > cur_e:
            busy_union_ns += cur_e - cur_s
            gap_ns = e.start_ns - cur_e
            if max_gap_ns is not None and gap_ns > max_gap_ns:
                excluded_large_gap_ns += gap_ns
                excluded_large_gap_count += 1
            else:
                total_idle_gap_ns += gap_ns
                total_gap_count += 1
                pair = (last_kernel, e.kernel_name)
                gap_pairs.setdefault(pair, []).append(gap_ns)
            cur_s = e.start_ns
            cur_e = e.end_ns
            last_kernel = e.kernel_name
            last_grid = e.grid
        else:
            if e.end_ns >= cur_e:
                cur_e = e.end_ns
                last_kernel = e.kernel_name
                last_grid = e.grid
    busy_union_ns += cur_e - cur_s

    denom_kernel = total_kernel_sum_ns if total_kernel_sum_ns > 0 else 1
    denom_wall = wall_ns if wall_ns > 0 else 1
    kernel_rows: list[dict[str, Any]] = []
    for (kname, grid), durs in kernel_groups.items():
        if name_filter is not None and not name_filter.search(kname):
            continue
        tot_ns = sum(durs)
        display_name = shorten_kernel_name(kname) if short_names else kname
        kernel_rows.append({
            "kernel": kname,
            "display_name": display_name,
            "grid": grid,
            "calls": len(durs),
            "total_us": tot_ns / 1000.0,
            "mean_us": (tot_ns / len(durs)) / 1000.0,
            "median_us": statistics.median(durs) / 1000.0,
            "min_us": min(durs) / 1000.0,
            "max_us": max(durs) / 1000.0,
            "pct_gpu_time": 100.0 * tot_ns / denom_kernel,
            "pct_wall_time": 100.0 * tot_ns / denom_wall,
        })
    kernel_rows.sort(key=lambda r: (-r["total_us"], -r["calls"], r["kernel"]))

    denom_gap = total_idle_gap_ns if total_idle_gap_ns > 0 else 1
    gap_rows: list[dict[str, Any]] = []
    for (prev_k, next_k), gaps in gap_pairs.items():
        tot_g = sum(gaps)
        gap_rows.append({
            "prev_kernel": prev_k,
            "next_kernel": next_k,
            "prev_short": shorten_kernel_name(prev_k) if short_names else prev_k,
            "next_short": shorten_kernel_name(next_k) if short_names else next_k,
            "count": len(gaps),
            "total_us": tot_g / 1000.0,
            "mean_us": (tot_g / len(gaps)) / 1000.0,
            "median_us": statistics.median(gaps) / 1000.0,
            "max_us": max(gaps) / 1000.0,
            "pct_idle_gap": 100.0 * tot_g / denom_gap,
        })
    gap_rows.sort(key=lambda r: (-r["total_us"], -r["count"]))

    effective_wall_ns = max(1, wall_ns - excluded_large_gap_ns)
    return {
        "summary": {
            "dispatches": len(ordered),
            "unique_groups": len(kernel_groups),
            "wall_us": wall_ns / 1000.0,
            "effective_wall_us": effective_wall_ns / 1000.0,
            "busy_union_us": busy_union_ns / 1000.0,
            "kernel_sum_us": total_kernel_sum_ns / 1000.0,
            "total_idle_gap_us": total_idle_gap_ns / 1000.0,
            "idle_gap_count": total_gap_count,
            "idle_gap_pct_wall": 100.0 * total_idle_gap_ns / effective_wall_ns,
            "gpu_utilization_pct": 100.0 * busy_union_ns / effective_wall_ns,
            "excluded_large_gap_count": excluded_large_gap_count,
            "excluded_large_gap_us": excluded_large_gap_ns / 1000.0,
        },
        "bursts": burst_summaries,
        "kernels": kernel_rows,
        "idle_gaps": gap_rows,
    }, None


def cmd_resources(args: argparse.Namespace) -> int:
    arch = ARCH_PROFILES[args.arch]
    try:
        name_filter = re.compile(args.filter) if args.filter else None
    except re.error as exc:
        print(f"FAIL: --filter 正規表現が不正です: {exc}", file=sys.stderr)
        return 1

    inputs = [Path(p) for p in (args.inputs or [])] + [Path(p) for p in (args.input or [])]
    build_dir = Path(args.build_dir) if args.build_dir else None
    bundles, errors = load_kernel_bundles(
        build_dir=build_dir,
        inputs=inputs,
        arch=arch,
        name_filter=name_filter,
        include_mcu=not args.no_mcu,
        jobs=args.jobs,
    )
    if bundles is None:
        if args.json:
            print(json.dumps({"ok": False, "errors": errors}, ensure_ascii=False, indent=2))
        else:
            for e in errors:
                print(f"FAIL: {e}", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    for b in bundles:
        m = b.meta
        occ = compute_occupancy(m, arch, wg_override=args.wg_size)
        rows.append({
            "source": m.source,
            "arch": arch.name,
            "name": m.name,
            "demangled": m.demangled,
            "short": m.short,
            "vgpr": m.vgpr_count,
            "sgpr": m.sgpr_count,
            "lds": m.lds_size,
            "scratch": m.private_segment_fixed_size,
            "vgpr_spill": m.vgpr_spill_count,
            "sgpr_spill": m.sgpr_spill_count,
            "spills": m.vgpr_spill_count + m.sgpr_spill_count,
            "dyn_stack": m.uses_dynamic_stack,
            "workgroup_size": occ.workgroup_size,
            "reqd_workgroup_size": list(m.reqd_workgroup_size) if m.reqd_workgroup_size else None,
            "waves_per_simd": round(occ.waves_per_simd, 2),
            "vgpr_max_waves_per_simd": occ.vgpr_max_waves_per_simd,
            "ctas_per_wgp": occ.ctas_per_wgp,
            "occupancy_limiter": occ.limiter,
            "insn_count": len(b.insns),
            "waterfall_count": len(b.waterfalls),
            "waterfalls": [
                {
                    "start_pc": f"0x{w.start_pc:x}",
                    "end_pc": f"0x{w.end_pc:x}",
                    "insn_count": w.insn_count,
                    "backedge_op": w.backedge_op,
                    "readfirstlane_pcs": [f"0x{pc:x}" for pc in w.readfirstlane_pcs],
                }
                for w in b.waterfalls
            ],
        })

    sort_keys = {
        "vgpr": lambda r: (-r["vgpr"], -r["lds"], -r["waterfall_count"], r["short"]),
        "sgpr": lambda r: (-r["sgpr"], -r["vgpr"], r["short"]),
        "lds": lambda r: (-r["lds"], -r["vgpr"], -r["waterfall_count"], r["short"]),
        "scratch": lambda r: (-r["scratch"], -r["spills"], -r["vgpr"], r["short"]),
        "spills": lambda r: (-r["spills"], -r["scratch"], -r["vgpr"], r["short"]),
        "waterfall": lambda r: (-r["waterfall_count"], -r["vgpr"], -r["lds"], r["short"]),
        "occupancy": lambda r: (r["waves_per_simd"], -r["vgpr"], -r["lds"], r["short"]),
        "name": lambda r: (r["short"], r["name"]),
    }
    rows.sort(key=sort_keys[args.sort])
    total_kernels = len(rows)
    total_waterfalls = sum(r["waterfall_count"] for r in rows)
    wf_kernels = sum(1 for r in rows if r["waterfall_count"] > 0)
    failed = args.fail_on_waterfall and total_waterfalls > 0
    if args.top and args.top > 0:
        rows = rows[: args.top]

    if args.json:
        print(
            json.dumps(
                {
                    "ok": not failed,
                    "arch": arch.name,
                    "summary": {
                        "total_kernels": total_kernels,
                        "shown_kernels": len(rows),
                        "waterfall_kernels": wf_kernels,
                        "total_waterfalls": total_waterfalls,
                    },
                    "kernels": rows,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return int(failed)

    print(
        f"ISA Resources ({arch.name}): kernels={total_kernels} "
        f"(showing {len(rows)}, sort={args.sort}), "
        f"waterfall_kernels={wf_kernels}, total_waterfalls={total_waterfalls}"
    )
    print(
        f"{'kernel':<52} {'VGPR':>4} {'SGPR':>4} {'LDS':>6} {'scr':>4} {'spl':>3} "
        f"{'WG':>4} {'occ':>5} {'lim':<8} {'WF':>2}  source"
    )
    print("-" * 124)
    for r in rows:
        label = r["short"][:52]
        print(
            f"{label:<52} {r['vgpr']:>4} {r['sgpr']:>4} {r['lds']:>6} {r['scratch']:>4} "
            f"{r['spills']:>3} {r['workgroup_size']:>4} {r['waves_per_simd']:>5.1f} "
            f"{r['occupancy_limiter']:<8} {r['waterfall_count']:>2}  {r['source']}"
        )
        if r["waterfalls"]:
            locs = ", ".join(
                f"{w['start_pc']}..{w['end_pc']}({w['insn_count']}i,{w['backedge_op']})"
                for w in r["waterfalls"][:4]
            )
            print(f"    waterfall: {locs}")
    return int(failed)


def cmd_loop(args: argparse.Namespace) -> int:
    arch = ARCH_PROFILES[args.arch]
    raw_filter = args.kernel or args.filter
    try:
        name_filter = re.compile(raw_filter) if raw_filter else None
        re.compile(args.anchor)
    except re.error as exc:
        print(f"FAIL: 正規表現が不正です: {exc}", file=sys.stderr)
        return 1

    inputs = [Path(p) for p in (args.inputs or [])] + [Path(p) for p in (args.input or [])]
    build_dir = Path(args.build_dir) if args.build_dir else None
    bundles, errors = load_kernel_bundles(
        build_dir=build_dir,
        inputs=inputs,
        arch=arch,
        name_filter=name_filter,
        include_mcu=not args.no_mcu,
        jobs=args.jobs,
    )
    if bundles is None:
        if args.json:
            print(json.dumps({"ok": False, "errors": errors}, ensure_ascii=False, indent=2))
        else:
            for e in errors:
                print(f"FAIL: {e}", file=sys.stderr)
        return 1

    analyses: list[LoopAnalysis] = []
    for b in bundles:
        found = extract_anchor_loops(
            kernel_name=b.meta.name,
            insns=b.insns,
            labels=b.labels,
            anchor=args.anchor,
            meta=b.meta,
            arch=arch,
            source=b.meta.source,
        )
        if found:
            if args.all_loops:
                analyses.extend(found)
            else:
                analyses.append(found[0])

    if not analyses:
        msg = f"アンカー '{args.anchor}' を含む後方分岐ループが見つかりませんでした (検査カーネル数={len(bundles)})"
        if args.json:
            print(json.dumps({"ok": False, "errors": [msg]}, ensure_ascii=False, indent=2))
        else:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    analyses.sort(key=lambda a: (-a.anchor_count, -a.total_insns, a.short))
    total_found = len(analyses)
    if args.top and args.top > 0:
        analyses = analyses[: args.top]

    if args.json:
        out_loops = []
        for a in analyses:
            out_loops.append({
                "kernel": a.kernel_name,
                "demangled": a.demangled,
                "short": a.short,
                "source": a.source,
                "anchor": a.anchor,
                "start_pc": f"0x{a.start_pc:x}",
                "end_pc": f"0x{a.end_pc:x}",
                "total_insns": a.total_insns,
                "anchor_count": a.anchor_count,
                "backedge_op": a.backedge_op,
                "counts": a.counts,
                "s_wait_only_count": a.s_wait_only_count,
                "s_wait_mem_count": a.s_wait_mem_count,
                "s_wait_alu_count": a.s_wait_alu_count,
                "barrier_count": a.barrier_count,
                "delay_alu_count": a.delay_alu_count,
                "smem_count": a.smem_count,
                "dual_issue_count": a.dual_issue_count,
                "wmma_density": round(a.wmma_density, 4),
                "non_wmma_ratio": round(a.non_wmma_ratio, 4),
                "non_wmma_per_wmma": round(a.non_wmma_per_wmma, 3) if a.non_wmma_per_wmma is not None else None,
                "valu_per_wmma": round(a.valu_per_wmma, 3) if a.valu_per_wmma is not None else None,
                "wait_ratio": round(a.wait_ratio, 4),
                "s_wait_ratio": round(a.s_wait_ratio, 4),
                "s_wait_mem_ratio": round(a.s_wait_mem_ratio, 4),
                "lds_ratio": round(a.lds_ratio, 4),
                "vmem_ratio": round(a.vmem_ratio, 4),
                "vgpr": a.vgpr_count,
                "sgpr": a.sgpr_count,
                "lds": a.lds_size,
                "waves_per_simd": round(a.waves_per_simd, 2) if a.waves_per_simd is not None else None,
                "waterfall_in_loop": len(a.waterfalls_in_loop) > 0,
                "waterfalls": [dataclasses.asdict(w) for w in a.waterfalls_in_loop],
                "diagnoses": a.diagnoses,
            })
        print(
            json.dumps(
                {
                    "ok": True,
                    "arch": arch.name,
                    "anchor": args.anchor,
                    "total_loops": total_found,
                    "shown_loops": len(out_loops),
                    "loops": out_loops,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(
        f"Inner Loop Analysis ({arch.name}, anchor={args.anchor}): "
        f"matched_loops={total_found} (showing {len(analyses)})"
    )
    for a in analyses:
        c = a.counts
        occ_str = f"occ={a.waves_per_simd:.1f}w/SIMD" if a.waves_per_simd is not None else "occ=-"
        vgpr_str = f"VGPR={a.vgpr_count}" if a.vgpr_count is not None else ""
        lds_str = f"LDS={a.lds_size}" if a.lds_size is not None else ""
        print(
            f"\n[{a.short}] ({a.source}) pc=0x{a.start_pc:x}..0x{a.end_pc:x} "
            f"insns={a.total_insns} anchor={a.anchor_count} backedge={a.backedge_op} "
            f"{vgpr_str} {lds_str} {occ_str}"
        )
        print(
            f"  WMMA={c['WMMA']:>3} ({a.wmma_density * 100:5.1f}%) | "
            f"VALU={c['VALU']:>3} | SALU={c['SALU']:>3} | LDS={c['LDS']:>3} | "
            f"VMEM={c['VMEM']:>3} (SMEM={a.smem_count}) | "
            f"WAIT={c['WAIT']:>3} (mem={a.s_wait_mem_count}, alu={a.s_wait_alu_count}, bar={a.barrier_count}) | "
            f"SCRATCH={c['SCRATCH']:>2} | BR={c['BRANCH']:>2} | OTH={c['OTHER']:>2}"
        )
        non_wmma_str = f"{a.non_wmma_per_wmma:.2f}" if a.non_wmma_per_wmma is not None else "-"
        valu_w_str = f"{a.valu_per_wmma:.2f}" if a.valu_per_wmma is not None else "-"
        print(
            f"  ratios: non_WMMA/WMMA={non_wmma_str}, VALU/WMMA={valu_w_str}, "
            f"s_wait_mem={a.s_wait_mem_ratio * 100:.1f}%, LDS={a.lds_ratio * 100:.1f}%, "
            f"waterfall_in_loop={'YES' if a.waterfalls_in_loop else 'no'}"
        )
        for d in a.diagnoses:
            print(f"  -> [{d['severity'].upper()}] {d['code']}: {d['message']}")
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    try:
        name_filter = re.compile(args.filter) if args.filter else None
    except re.error as exc:
        print(f"FAIL: --filter 正規表現が不正です: {exc}", file=sys.stderr)
        return 1

    events, resolved_path, err = load_trace_events(Path(args.trace_path))
    if events is None:
        if args.json:
            print(json.dumps({"ok": False, "errors": [err]}, ensure_ascii=False, indent=2))
        else:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    report, a_err = analyze_trace_events(
        events,
        group_by=args.group_by,
        window_start_ms=args.window_start_ms,
        window_end_ms=args.window_end_ms,
        split_gap_ms=args.split_gap_ms,
        burst_index=args.burst,
        max_gap_us=args.max_gap_us,
        name_filter=name_filter,
        short_names=not args.full_names,
    )
    if report is None:
        if args.json:
            print(json.dumps({"ok": False, "errors": [a_err]}, ensure_ascii=False, indent=2))
        else:
            print(f"FAIL: {a_err}", file=sys.stderr)
        return 1

    top_k = report["kernels"][: args.top] if args.top > 0 else report["kernels"]
    top_g = report["idle_gaps"][: args.top_gaps] if args.top_gaps > 0 else report["idle_gaps"]

    if args.json:
        payload = {
            "ok": True,
            "trace_file": str(resolved_path),
            "summary": report["summary"],
            "bursts": report["bursts"],
            "kernels": top_k,
            "idle_gaps": top_g,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    s = report["summary"]
    print(f"rocprofv3 Trace Summary: {resolved_path}")
    print(
        f"  dispatches={s['dispatches']} unique={s['unique_groups']} "
        f"wall={s['wall_us'] / 1000.0:.3f} ms (effective={s['effective_wall_us'] / 1000.0:.3f} ms) "
        f"busy={s['busy_union_us'] / 1000.0:.3f} ms ({s['gpu_utilization_pct']:.2f}%) "
        f"idle_gap={s['total_idle_gap_us'] / 1000.0:.3f} ms ({s['idle_gap_pct_wall']:.2f}%, {s['idle_gap_count']} gaps)"
    )
    if s["excluded_large_gap_count"] > 0:
        print(
            f"  excluded_large_gaps={s['excluded_large_gap_count']} "
            f"({s['excluded_large_gap_us'] / 1000.0:.3f} ms)"
        )
    if report["bursts"]:
        b_desc = ", ".join(
            f"#{b['index']}:{b['dispatches']}d/{b['wall_us'] / 1000.0:.2f}ms"
            for b in report["bursts"][:10]
        )
        print(f"  bursts ({len(report['bursts'])}): {b_desc}")

    print(f"\nTop Kernels (showing {len(top_k)}/{len(report['kernels'])}, group_by={args.group_by}):")
    print(
        f"{'kernel':<48} {'grid':<16} {'calls':>5} {'total_us':>10} "
        f"{'mean_us':>8} {'med_us':>8} {'gpu%':>6} {'wall%':>6}"
    )
    print("-" * 116)
    for r in top_k:
        print(
            f"{r['display_name'][:48]:<48} {r['grid'][:16]:<16} {r['calls']:>5} "
            f"{r['total_us']:>10.1f} {r['mean_us']:>8.2f} {r['median_us']:>8.2f} "
            f"{r['pct_gpu_time']:>5.1f}% {r['pct_wall_time']:>5.1f}%"
        )

    print(f"\nTop Idle Gap Pairs (showing {len(top_g)}/{len(report['idle_gaps'])}):")
    print(
        f"{'prev_kernel -> next_kernel':<72} {'cnt':>5} {'total_us':>10} "
        f"{'med_us':>8} {'max_us':>8} {'gap%':>6}"
    )
    print("-" * 116)
    for g in top_g:
        pair_str = f"{g['prev_short'][:33]} -> {g['next_short'][:35]}"
        print(
            f"{pair_str:<72} {g['count']:>5} {g['total_us']:>10.1f} "
            f"{g['median_us']:>8.2f} {g['max_us']:>8.2f} {g['pct_idle_gap']:>5.1f}%"
        )
    return 0


def _load_static_predictor_module() -> Any:
    import importlib.util

    mod_path = Path(__file__).resolve().parent / "perf_model" / "static_predictor.py"
    if not mod_path.is_file():
        raise FileNotFoundError(f"static_predictor.py が見つかりません: {mod_path}")
    mod_name = "shelf_perf_model_static_predictor"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"static_predictor モジュールの読み込みに失敗: {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_kernel_spec(spec_str: str) -> tuple[Path, str | None]:
    if "::" in spec_str:
        path_part, kern_part = spec_str.split("::", 1)
        return Path(path_part), (kern_part or None)
    return Path(spec_str), None


def _select_single_bundle(
    bundles: list[KernelBundle],
    kern_pattern: str | None,
    label: str,
) -> tuple[KernelBundle | None, str | None]:
    if not bundles:
        return None, f"{label}: カーネルが見つかりません"
    if kern_pattern is None:
        if len(bundles) == 1:
            return bundles[0], None
        names = ", ".join(b.meta.short for b in bundles[:6])
        return None, f"{label}: 複数カーネル ({len(bundles)} 件: {names}) が存在します。file::kernel 形式で指定してください"
    exact = [b for b in bundles if b.meta.name == kern_pattern or b.meta.short == kern_pattern or b.meta.demangled == kern_pattern]
    if len(exact) == 1:
        return exact[0], None
    try:
        rx = re.compile(kern_pattern)
    except re.error as exc:
        return None, f"{label}: 正規表現が不正です: {exc}"
    matched = [
        b
        for b in bundles
        if rx.search(b.meta.name) or rx.search(b.meta.demangled) or rx.search(b.meta.short)
    ]
    if len(matched) == 1:
        return matched[0], None
    if not matched:
        return None, f"{label}: '{kern_pattern}' に一致するカーネルが見つかりません"
    names = ", ".join(b.meta.short for b in matched[:6])
    return None, f"{label}: '{kern_pattern}' に複数一致 ({len(matched)} 件: {names})。より具体的な名称を指定してください"


def cmd_predict(args: argparse.Namespace) -> int:
    sp = _load_static_predictor_module()
    arch = ARCH_PROFILES[args.arch]
    try:
        name_filter = re.compile(args.kernel or args.filter) if (args.kernel or args.filter) else None
    except re.error as exc:
        print(f"FAIL: 正規表現が不正です: {exc}", file=sys.stderr)
        return 1

    profile = sp.load_hw_profile(args.profile)
    inputs: list[Path] = []
    for raw in (args.inputs or []) + (args.input or []):
        p, k = _parse_kernel_spec(raw)
        inputs.append(p)
        if k and name_filter is None:
            name_filter = re.compile(re.escape(k))

    build_dir = Path(args.build_dir) if args.build_dir else None
    bundles, errors = load_kernel_bundles(
        build_dir=build_dir,
        inputs=inputs,
        arch=arch,
        name_filter=name_filter,
        include_mcu=not args.no_mcu,
        jobs=args.jobs,
    )
    if bundles is None:
        if args.json:
            print(json.dumps({"ok": False, "errors": errors}, ensure_ascii=False, indent=2))
        else:
            for e in errors:
                print(f"FAIL: {e}", file=sys.stderr)
        return 1

    preds = [
        sp.predict_kernel(
            b,
            arch,
            profile,
            resolve_branch_target_idx,
            compute_occupancy,
            grid_size=args.grid,
            block_size=args.block,
            bytes_read=args.bytes_read,
            bytes_write=args.bytes_write,
            lds_stride=args.lds_stride,
            mem_stride=args.mem_stride,
            l2_reuse_ratio=args.l2_reuse_ratio,
            loop_iters=args.loop_iters,
            is_cooperative=args.cooperative,
        )
        for b in bundles
    ]
    preds.sort(key=lambda p: (-p.predicted_us, p.short))
    if args.top and args.top > 0:
        preds = preds[: args.top]

    if args.json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "arch": arch.name,
                    "profile_provenance": profile.get("provenance", "unknown"),
                    "predictions": [dataclasses.asdict(p) for p in preds],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(
        f"Static Kernel Prediction ({arch.name}, profile={profile.get('provenance', 'unknown')}): "
        f"kernels={len(preds)}"
    )
    for p in preds:
        status = "REFUSED" if p.refused else p.confidence
        print(
            f"\n[{p.short}] ({p.source}) pred={p.predicted_us:.2f} us ({p.predicted_cycles:.0f} cyc) "
            f"bottleneck={p.dominant_bottleneck} conf={status}"
        )
        print(
            f"  grid={p.grid_size} block={p.block_size} occ={p.waves_per_simd:.1f}w/SIMD "
            f"(ctas/wgp={p.ctas_per_wgp}, lim={p.occupancy_limiter}, tail={p.busiest_wgp_factor:.3f}) "
            f"VGPR={p.vgpr} LDS={p.lds_bytes}B tier={p.memory_tier}"
        )
        print(
            f"  breakdown: launch={p.launch_us:.2f}us comp={p.compute_us:.2f}us "
            f"mem={p.memory_us:.2f}us lds={p.lds_us:.2f}us bar={p.barrier_us:.2f}us spill={p.spill_us:.2f}us"
        )
        for r in p.refusal_reasons:
            print(f"  !! REFUSAL: {r}")
        for c in p.caveats:
            print(f"  ! CAVEAT: {c}")
        if args.show_phases:
            for ph in p.phases:
                print(
                    f"    phase#{ph.index} pc=0x{ph.start_pc:x}..0x{ph.end_pc:x} "
                    f"insns={ph.insn_count} reps={ph.reps:g} t={ph.t_phase_ns:.1f}ns "
                    f"dom={ph.dominant_bottleneck} (wmma={ph.t_wmma_ns:.1f} valu={ph.t_valu_ns:.1f} "
                    f"lds={ph.t_lds_ns:.1f} mem={ph.t_vmem_ns:.1f} bar={ph.t_barrier_ns:.1f})"
                )
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    sp = _load_static_predictor_module()
    arch = ARCH_PROFILES[args.arch]
    profile = sp.load_hw_profile(args.profile)

    ref_path, ref_kern = _parse_kernel_spec(args.ref)
    cand_path, cand_kern = _parse_kernel_spec(args.cand)

    ref_bundles, ref_errs = load_kernel_bundles(
        build_dir=None,
        inputs=[ref_path],
        arch=arch,
        name_filter=None,
        include_mcu=True,
        jobs=1,
    )
    if ref_bundles is None:
        if args.json:
            print(json.dumps({"ok": False, "errors": ref_errs}, ensure_ascii=False, indent=2))
        else:
            for e in ref_errs:
                print(f"FAIL(ref): {e}", file=sys.stderr)
        return 1
    ref_b, r_sel_err = _select_single_bundle(ref_bundles, ref_kern, "ref")
    if ref_b is None:
        if args.json:
            print(json.dumps({"ok": False, "errors": [r_sel_err]}, ensure_ascii=False, indent=2))
        else:
            print(f"FAIL: {r_sel_err}", file=sys.stderr)
        return 1

    cand_bundles, cand_errs = load_kernel_bundles(
        build_dir=None,
        inputs=[cand_path],
        arch=arch,
        name_filter=None,
        include_mcu=True,
        jobs=1,
    )
    if cand_bundles is None:
        if args.json:
            print(json.dumps({"ok": False, "errors": cand_errs}, ensure_ascii=False, indent=2))
        else:
            for e in cand_errs:
                print(f"FAIL(cand): {e}", file=sys.stderr)
        return 1
    cand_b, c_sel_err = _select_single_bundle(cand_bundles, cand_kern, "cand")
    if cand_b is None:
        if args.json:
            print(json.dumps({"ok": False, "errors": [c_sel_err]}, ensure_ascii=False, indent=2))
        else:
            print(f"FAIL: {c_sel_err}", file=sys.stderr)
        return 1

    ref_pred = sp.predict_kernel(
        ref_b,
        arch,
        profile,
        resolve_branch_target_idx,
        compute_occupancy,
        grid_size=args.ref_grid if args.ref_grid is not None else args.grid,
        block_size=args.ref_block if args.ref_block is not None else args.block,
        bytes_read=args.ref_bytes_read if args.ref_bytes_read is not None else args.bytes_read,
        bytes_write=args.ref_bytes_write if args.ref_bytes_write is not None else args.bytes_write,
        lds_stride=args.ref_lds_stride if args.ref_lds_stride is not None else args.lds_stride,
        mem_stride=args.ref_mem_stride if args.ref_mem_stride is not None else args.mem_stride,
        l2_reuse_ratio=args.ref_l2_reuse_ratio if args.ref_l2_reuse_ratio is not None else args.l2_reuse_ratio,
        loop_iters=args.ref_loop_iters if args.ref_loop_iters is not None else args.loop_iters,
        is_cooperative=args.cooperative,
    )
    cand_pred = sp.predict_kernel(
        cand_b,
        arch,
        profile,
        resolve_branch_target_idx,
        compute_occupancy,
        grid_size=args.cand_grid if args.cand_grid is not None else args.grid,
        block_size=args.cand_block if args.cand_block is not None else args.block,
        bytes_read=args.cand_bytes_read if args.cand_bytes_read is not None else args.bytes_read,
        bytes_write=args.cand_bytes_write if args.cand_bytes_write is not None else args.bytes_write,
        lds_stride=args.cand_lds_stride if args.cand_lds_stride is not None else args.lds_stride,
        mem_stride=args.cand_mem_stride if args.cand_mem_stride is not None else args.mem_stride,
        l2_reuse_ratio=args.cand_l2_reuse_ratio if args.cand_l2_reuse_ratio is not None else args.l2_reuse_ratio,
        loop_iters=args.cand_loop_iters if args.cand_loop_iters is not None else args.loop_iters,
        is_cooperative=args.cooperative,
    )
    res = sp.diff_predictions(ref_pred, cand_pred)
    payload = {
        "ok": True,
        "arch": arch.name,
        "profile_provenance": profile.get("provenance", "unknown"),
        **res,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(
        f"Static Kernel Diff ({arch.name}, profile={payload['profile_provenance']}): "
        f"{res['verdict']}  S = {res['speedup']:.3f}x ({res['delta_pct']:+.1f}%)  conf={res['confidence']}"
    )
    print(
        f"  ref : [{res['ref']['kernel']}] {res['ref']['predicted_us']:.2f} us "
        f"(dom={res['ref']['dominant_bottleneck']}, occ={res['ref']['waves_per_simd']:.1f}, "
        f"VGPR={res['ref']['vgpr']}, LDS={res['ref']['lds_bytes']}B, phases={res['ref']['phases']})"
    )
    print(
        f"  cand: [{res['cand']['kernel']}] {res['cand']['predicted_us']:.2f} us "
        f"(dom={res['cand']['dominant_bottleneck']}, occ={res['cand']['waves_per_simd']:.1f}, "
        f"VGPR={res['cand']['vgpr']}, LDS={res['cand']['lds_bytes']}B, phases={res['cand']['phases']})"
    )
    print("  why : " + "; ".join(res["summary_reasons"]))
    for r in res["refusal_reasons"]:
        print(f"  !! REFUSAL: {r}")
    for c in res["caveats"]:
        print(f"  ! CAVEAT: {c}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="RDNA4 (gfx1201 / gfx1200) 静的 ISA 診断および rocprofv3 トレース解析ツール"
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_res = sub.add_parser("resources", help="カーネル資源 (VGPR/SGPR/LDS/occupancy) と Waterfall ループを検査")
    p_res.add_argument("inputs", nargs="*", help="個別の .hip.o / 実行ファイル / .hsaco / .s")
    p_res.add_argument("--build-dir", default=None, help="compile_commands.json を含むビルドディレクトリ")
    p_res.add_argument("--input", action="append", default=[], help="解析対象ファイル（複数指定可）")
    p_res.add_argument("--arch", choices=sorted(ARCH_PROFILES), default="gfx1201")
    p_res.add_argument("--filter", default=None, help="カーネル名の正規表現フィルタ")
    p_res.add_argument(
        "--sort",
        choices=("vgpr", "sgpr", "lds", "scratch", "spills", "waterfall", "occupancy", "name"),
        default="vgpr",
    )
    p_res.add_argument("--top", type=int, default=0, help="上位 N 件のみ表示 (0=全件)")
    p_res.add_argument("--wg-size", type=int, default=None, help="occupancy 計算用 workgroup size 上書き")
    p_res.add_argument("--no-mcu", action="store_true", help="--build-dir 時の GPU-MCU HSACO を除外")
    p_res.add_argument("--jobs", type=int, default=16)
    p_res.add_argument("--fail-on-waterfall", action="store_true", help="表示件数にかかわらず Waterfall 検出時は失敗")
    p_res.add_argument("--json", action="store_true")
    p_res.set_defaults(func=cmd_resources)

    p_loop = sub.add_parser("loop", help="内側ホットループの命令種別内訳とボトルネックを診断")
    p_loop.add_argument("inputs", nargs="*", help="個別の .hip.o / 実行ファイル / .hsaco / .s")
    p_loop.add_argument("--build-dir", default=None, help="compile_commands.json を含むビルドディレクトリ")
    p_loop.add_argument("--input", action="append", default=[], help="解析対象ファイル（複数指定可）")
    p_loop.add_argument("--arch", choices=sorted(ARCH_PROFILES), default="gfx1201")
    p_loop.add_argument("--kernel", default=None, help="対象カーネル名の正規表現")
    p_loop.add_argument("--filter", default=None, help="--kernel のエイリアス")
    p_loop.add_argument("--anchor", default="v_wmma", help="ホットループ抽出アンカー命令パターン (既定 v_wmma)")
    p_loop.add_argument("--top", type=int, default=0, help="上位 N 件のみ表示 (0=全件)")
    p_loop.add_argument("--all-loops", action="store_true", help="各カーネル内の全最内ループを表示")
    p_loop.add_argument("--no-mcu", action="store_true")
    p_loop.add_argument("--jobs", type=int, default=16)
    p_loop.add_argument("--json", action="store_true")
    p_loop.set_defaults(func=cmd_loop)

    p_tr = sub.add_parser("trace", help="rocprofv3 --kernel-trace (CSV/JSON) の定常窓集計とアイドルギャップ解析")
    p_tr.add_argument("trace_path", help="rocprofv3 CSV / JSON ファイルまたは出力ディレクトリ")
    p_tr.add_argument("--group-by", choices=("kernel_grid", "kernel"), default="kernel_grid")
    p_tr.add_argument("--top", type=int, default=20, help="上位カーネル表示数 (0=全件)")
    p_tr.add_argument("--top-gaps", type=int, default=15, help="上位アイドルギャップペア表示数 (0=全件)")
    p_tr.add_argument("--filter", default=None, help="カーネル表示の正規表現フィルタ")
    p_tr.add_argument("--window-start-ms", type=float, default=None, help="解析開始オフセット (ms)")
    p_tr.add_argument("--window-end-ms", type=float, default=None, help="解析終了オフセット (ms)")
    p_tr.add_argument("--split-gap-ms", type=float, default=None, help="連続バースト分割のギャップ閾値 (ms)")
    p_tr.add_argument("--burst", type=int, default=None, help="--split-gap-ms で分割したバースト番号 (負数可)")
    p_tr.add_argument("--max-gap-us", type=float, default=None, help="これを超える大隙間をアイドル集計から除外 (µs)")
    p_tr.add_argument("--full-names", action="store_true", help="カーネル名を短縮せず表示")
    p_tr.add_argument("--json", action="store_true")
    p_tr.set_defaults(func=cmd_trace)

    p_pred = sub.add_parser("predict", help="キャリブレーションプロファイルに基づく静的実行時間・ボトルネック予測")
    p_pred.add_argument("inputs", nargs="*", help="個別の .hip.o / 実行ファイル / .hsaco / .s (file::kernel 可)")
    p_pred.add_argument("--build-dir", default=None)
    p_pred.add_argument("--input", action="append", default=[])
    p_pred.add_argument("--arch", choices=sorted(ARCH_PROFILES), default="gfx1201")
    p_pred.add_argument("--profile", default=None, help="ハードウェア校正 JSON (既定 tools/perf_model/profiles/r9700_gfx1201.json)")
    p_pred.add_argument("--kernel", default=None)
    p_pred.add_argument("--filter", default=None)
    p_pred.add_argument("--grid", type=int, default=None, help="Grid ブロック総数")
    p_pred.add_argument("--block", type=int, default=None, help="Workgroup スレッド数")
    p_pred.add_argument("--bytes-read", type=int, default=None, help="カーネル全体の総読込バイト数")
    p_pred.add_argument("--bytes-write", type=int, default=None, help="カーネル全体の総書込バイト数")
    p_pred.add_argument("--lds-stride", type=int, default=1, help="LDS バンク競合ストライド (1=競合なし)")
    p_pred.add_argument("--mem-stride", type=int, default=1, help="グローバルメモリストライド係数 (1=コアレス)")
    p_pred.add_argument("--l2-reuse-ratio", type=float, default=0.0, help="L2 キャッシュ再利用比率 [0.0, 1.0] (既定 0.0)")
    p_pred.add_argument("--loop-iters", type=int, default=None, help="ループ反復回数の明示指定")
    p_pred.add_argument("--cooperative", action="store_true", help="協調起動コストを使用")
    p_pred.add_argument("--show-phases", action="store_true", help="s_barrier 分割フェーズ詳細を表示")
    p_pred.add_argument("--top", type=int, default=0)
    p_pred.add_argument("--no-mcu", action="store_true")
    p_pred.add_argument("--jobs", type=int, default=16)
    p_pred.add_argument("--json", action="store_true")
    p_pred.set_defaults(func=cmd_predict)

    p_diff = sub.add_parser("diff", help="参照 vs 候補カーネルの静的スピードアップ S = T_ref / T_cand を予測")
    p_diff.add_argument("--ref", required=True, help="参照カーネル (path::kernel または path)")
    p_diff.add_argument("--cand", required=True, help="候補カーネル (path::kernel または path)")
    p_diff.add_argument("--arch", choices=sorted(ARCH_PROFILES), default="gfx1201")
    p_diff.add_argument("--profile", default=None, help="ハードウェア校正 JSON")
    p_diff.add_argument("--grid", type=int, default=None)
    p_diff.add_argument("--block", type=int, default=None)
    p_diff.add_argument("--ref-grid", type=int, default=None)
    p_diff.add_argument("--cand-grid", type=int, default=None)
    p_diff.add_argument("--ref-block", type=int, default=None)
    p_diff.add_argument("--cand-block", type=int, default=None)
    p_diff.add_argument("--bytes-read", type=int, default=None)
    p_diff.add_argument("--bytes-write", type=int, default=None)
    p_diff.add_argument("--ref-bytes-read", type=int, default=None)
    p_diff.add_argument("--cand-bytes-read", type=int, default=None)
    p_diff.add_argument("--ref-bytes-write", type=int, default=None)
    p_diff.add_argument("--cand-bytes-write", type=int, default=None)
    p_diff.add_argument("--lds-stride", type=int, default=1)
    p_diff.add_argument("--ref-lds-stride", type=int, default=None)
    p_diff.add_argument("--cand-lds-stride", type=int, default=None)
    p_diff.add_argument("--mem-stride", type=int, default=1)
    p_diff.add_argument("--ref-mem-stride", type=int, default=None)
    p_diff.add_argument("--cand-mem-stride", type=int, default=None)
    p_diff.add_argument("--l2-reuse-ratio", type=float, default=0.0)
    p_diff.add_argument("--ref-l2-reuse-ratio", type=float, default=None)
    p_diff.add_argument("--cand-l2-reuse-ratio", type=float, default=None)
    p_diff.add_argument("--loop-iters", type=int, default=None)
    p_diff.add_argument("--ref-loop-iters", type=int, default=None)
    p_diff.add_argument("--cand-loop-iters", type=int, default=None)
    p_diff.add_argument("--cooperative", action="store_true")
    p_diff.add_argument("--json", action="store_true")
    p_diff.set_defaults(func=cmd_diff)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, OverflowError, TypeError, csv.Error) as exc:
        if args.json:
            print(json.dumps({"ok": False, "errors": [str(exc)]}, ensure_ascii=False))
        else:
            print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
