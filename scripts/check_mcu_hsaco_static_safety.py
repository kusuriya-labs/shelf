#!/usr/bin/env python3
"""GPU-MCU HSACO および協調メガカーネル ELF の静的デッドロック・常駐容量検査。

ビルド済み HSACO (gpu_mcu_*.elf.hsaco) および協調メガカーネルの .hip.o に対し、
GPU を一切使用せずに以下を静的に検証する:
1. RDNA4 (gfx1201 / gfx1200) ハードウェア常駐容量チェック (VGPR / SGPR / LDS / wave 上限)
   および spill=0 / private=0 / dynamic_stack=false 契約。
2. 逆アセンブリ (ISA) の制御フロー解析による非一様 s_barrier (EXEC 縮小ブロック内バリア) 検査。
3. 常駐制御カーネル・ワーカーカーネルのスピン待機ループ脱出エッジ検査 (Tarjan SCC)。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None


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
    vgpr_count: int
    vgpr_spill_count: int
    sgpr_count: int
    sgpr_spill_count: int
    lds_size: int
    private_segment_fixed_size: int
    kernarg_segment_size: int
    workgroup_size: int
    wavefront_size: int
    uses_dynamic_stack: bool


@dataclass(frozen=True)
class ResidencyRequirement:
    mode: str
    required_ctas: int
    max_vgpr: int | None = None
    dynamic_lds_bytes: int = 0
    isolated_required_ctas: int | None = None


@dataclass(frozen=True)
class ResidencyResult:
    ctas_per_wgp: int
    max_resident_ctas: int
    shared_wgp_worker_ctas: int
    shared_wgp_total_with_mcu: int
    isolated_worker_ctas: int


@dataclass(frozen=True)
class Instruction:
    pc: int
    size: int
    op: str
    ops: str
    label: str | None = None


RE_FN = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:$")
RE_SYM_LABEL = re.compile(r"^([A-Za-z_.$][A-Za-z0-9_.$]*):$")
RE_OBJDUMP_INS = re.compile(
    r"^\s+([a-z0-9_]+)(?:\s+(.*?))?\s*//\s*([0-9A-Fa-f]+):\s*([0-9A-Fa-f]+)(?:\s+([0-9A-Fa-f]+))?"
)
RE_PLAIN_INS = re.compile(r"^\s+([a-z0-9_]+)(?:\s+(.*?))?(?:\s*(?://|;).*)?$")
RE_REG = re.compile(r"\b([vs])(\d+)\b|\b([vs])\[(\d+):(\d+)\]")

BARRIER_OPS = frozenset({"s_barrier", "s_barrier_signal", "s_barrier_wait"})

COOP_ELF_SOURCES = (
    "src/shelf/runtime/gpu_mcu/execution/micro_fsm.hip",
    "src/shelf/kernels/fused/qwen4_35b/megakernel.hip",
    "src/shelf/kernels/fused/qwen4_35b/verify_megakernel.hip",
    "src/shelf/kernels/fused/qwen4_flashnext/megakernel.hip",
    "src/shelf/kernels/fused/qwen4_flashnext/verify_megakernel.hip",
    "src/shelf/kernels/fused/plamo3/megakernel.hip",
    "src/shelf/kernels/fused/hunyuan_dense/decode.hip",
    "src/shelf/kernels/fused/moe/persistent_m1.hip",
)

MCU_FSM_DYNAMIC_LDS_BYTES = 2048
DEFAULT_MCU_FSM_VGPR = 194
DEFAULT_MCU_FSM_LDS = 22828 + MCU_FSM_DYNAMIC_LDS_BYTES


def align_up(value: int, granule: int) -> int:
    if granule <= 1:
        return value
    return ((value + granule - 1) // granule) * granule


def find_llvm_tool(tool_name: str, rocm_root: str | None = None) -> str | None:
    candidates: list[Path] = []
    if rocm_root:
        r = Path(rocm_root)
        candidates.extend([r / "llvm" / "bin", r / "lib" / "llvm" / "bin", r / "bin"])
    candidates.extend([
        Path("/opt/rocm/core/llvm/bin"),
        Path("/opt/rocm/core/lib/llvm/bin"),
        Path("/opt/rocm/llvm/bin"),
        Path("/opt/rocm/bin"),
    ])
    for base in candidates:
        cand = base / tool_name
        if cand.is_file():
            return str(cand)
    return shutil.which(tool_name)


def parse_amdhsa_kernels_notes(text: str) -> tuple[list[KernelMetadata] | None, str | None]:
    start = text.find("amdhsa.kernels:")
    if start < 0:
        return None, "amdhsa.kernels セクションが見つかりません"
    body = text[start:]
    end = body.find("\n...")
    if end > 0:
        body = body[:end]

    raw_items: list[dict[str, Any]] = []
    if yaml is not None:
        try:
            doc = yaml.safe_load(body)
        except Exception as exc:
            return None, f"YAML 解析失敗: {exc}"
        if not isinstance(doc, dict) or not isinstance(doc.get("amdhsa.kernels"), list):
            return None, "amdhsa.kernels の YAML 構造が不正です"
        raw_items = doc["amdhsa.kernels"]
    else:
        raw_blocks = re.findall(r"(?ms)^  - \..*?(?=^  - \.|\Z)", body)
        for blk in raw_blocks:
            item: dict[str, Any] = {}
            for key, pat in (
                (".name", r"\.name:\s+(\S+)"),
                (".vgpr_count", r"\.vgpr_count:\s+(\d+)"),
                (".vgpr_spill_count", r"\.vgpr_spill_count:\s+(\d+)"),
                (".sgpr_count", r"\.sgpr_count:\s+(\d+)"),
                (".sgpr_spill_count", r"\.sgpr_spill_count:\s+(\d+)"),
                (".group_segment_fixed_size", r"\.group_segment_fixed_size:\s+(\d+)"),
                (".private_segment_fixed_size", r"\.private_segment_fixed_size:\s+(\d+)"),
                (".kernarg_segment_size", r"\.kernarg_segment_size:\s+(\d+)"),
                (".max_flat_workgroup_size", r"\.max_flat_workgroup_size:\s+(\d+)"),
                (".wavefront_size", r"\.wavefront_size:\s+(\d+)"),
                (".uses_dynamic_stack", r"\.uses_dynamic_stack:\s+(true|false|True|False|0|1)"),
            ):
                m = re.search(pat, blk)
                if m:
                    val = m.group(1)
                    if key == ".name":
                        item[key] = val
                    elif key == ".uses_dynamic_stack":
                        item[key] = val.lower() in ("true", "1")
                    else:
                        item[key] = int(val)
            raw_items.append(item)

    if not raw_items:
        return None, "amdhsa.kernels が空です"

    kernels: list[KernelMetadata] = []
    required_int_keys = (
        ".vgpr_count",
        ".vgpr_spill_count",
        ".sgpr_count",
        ".sgpr_spill_count",
        ".group_segment_fixed_size",
        ".private_segment_fixed_size",
        ".kernarg_segment_size",
    )
    for item in raw_items:
        if not isinstance(item, dict) or ".name" not in item:
            return None, "不正な kernel エントリです"
        for rk in required_int_keys:
            if rk not in item:
                return None, f"{item.get('.name')}: 必須メタデータ {rk} が欠損しています"
        reqd_wg = item.get(".reqd_workgroup_size")
        if isinstance(reqd_wg, list) and len(reqd_wg) == 3:
            wg_size = int(reqd_wg[0]) * int(reqd_wg[1]) * int(reqd_wg[2])
        else:
            wg_size = int(item.get(".max_flat_workgroup_size", 256))
        kernels.append(
            KernelMetadata(
                name=str(item[".name"]),
                vgpr_count=int(item[".vgpr_count"]),
                vgpr_spill_count=int(item[".vgpr_spill_count"]),
                sgpr_count=int(item[".sgpr_count"]),
                sgpr_spill_count=int(item[".sgpr_spill_count"]),
                lds_size=int(item[".group_segment_fixed_size"]),
                private_segment_fixed_size=int(item[".private_segment_fixed_size"]),
                kernarg_segment_size=int(item[".kernarg_segment_size"]),
                workgroup_size=max(wg_size, 1),
                wavefront_size=int(item.get(".wavefront_size", 32)),
                uses_dynamic_stack=bool(item.get(".uses_dynamic_stack", False)),
            )
        )
    return kernels, None


def compute_residency(
    meta: KernelMetadata,
    arch: ArchProfile,
    dynamic_lds_bytes: int = 0,
    mcu_vgpr: int = DEFAULT_MCU_FSM_VGPR,
    mcu_lds_bytes: int = DEFAULT_MCU_FSM_LDS,
    mcu_wg_size: int = 256,
) -> ResidencyResult:
    wave_size = meta.wavefront_size if meta.wavefront_size > 0 else arch.wave_size
    waves_per_cta = max(1, math.ceil(meta.workgroup_size / wave_size))
    vgpr_aligned = align_up(max(meta.vgpr_count, 1), arch.vgpr_granule)
    waves_per_simd_by_vgpr = min(arch.max_waves_per_simd, arch.vgprs_per_simd // vgpr_aligned)
    waves_per_cu_by_vgpr = waves_per_simd_by_vgpr * (arch.simds_per_wgp // arch.cus_per_wgp)
    ctas_per_cu_by_vgpr = waves_per_cu_by_vgpr // waves_per_cta
    ctas_per_wgp_by_vgpr = ctas_per_cu_by_vgpr * arch.cus_per_wgp

    ctas_per_wgp_by_wave = (arch.max_waves_per_simd * arch.simds_per_wgp) // waves_per_cta
    total_lds = align_up(meta.lds_size + dynamic_lds_bytes, arch.lds_granule)
    if total_lds > arch.lds_per_wgp:
        ctas_per_wgp_by_lds = 0
    elif total_lds == 0:
        ctas_per_wgp_by_lds = ctas_per_wgp_by_wave
    else:
        ctas_per_wgp_by_lds = arch.lds_per_wgp // total_lds

    ctas_per_wgp = min(ctas_per_wgp_by_vgpr, ctas_per_wgp_by_wave, ctas_per_wgp_by_lds)
    max_resident_ctas = ctas_per_wgp * arch.total_wgps
    exclusive_wgps = max(arch.total_wgps - 1, 0)
    isolated_worker_ctas = ctas_per_wgp * exclusive_wgps

    waves_per_simd_cta = max(1, math.ceil(waves_per_cta / arch.simds_per_wgp))
    mcu_waves_cta = max(1, math.ceil(mcu_wg_size / arch.wave_size))
    mcu_waves_per_simd = max(1, math.ceil(mcu_waves_cta / arch.simds_per_wgp))
    mcu_vgpr_used = mcu_waves_per_simd * align_up(max(mcu_vgpr, 1), arch.vgpr_granule)
    mcu_lds_used = align_up(mcu_lds_bytes, arch.lds_granule)
    worker_vgpr_per_cta_simd = waves_per_simd_cta * vgpr_aligned

    if (
        ctas_per_wgp == 0
        or mcu_waves_per_simd >= arch.max_waves_per_simd
        or mcu_vgpr_used >= arch.vgprs_per_simd
        or mcu_lds_used >= arch.lds_per_wgp
    ):
        shared_wgp_on_mcu_wgp = 0
    else:
        rem_by_wave = (arch.max_waves_per_simd - mcu_waves_per_simd) // waves_per_simd_cta
        rem_by_vgpr = (arch.vgprs_per_simd - mcu_vgpr_used) // worker_vgpr_per_cta_simd
        if total_lds == 0:
            rem_by_lds = rem_by_wave
        else:
            rem_by_lds = (arch.lds_per_wgp - mcu_lds_used) // total_lds
        shared_wgp_on_mcu_wgp = min(3, ctas_per_wgp, rem_by_wave, rem_by_vgpr, rem_by_lds)

    excl_cap_per_wgp = min(5, ctas_per_wgp)
    shared_wgp_worker_ctas = exclusive_wgps * excl_cap_per_wgp + shared_wgp_on_mcu_wgp
    shared_wgp_total_with_mcu = shared_wgp_worker_ctas + (1 if shared_wgp_on_mcu_wgp > 0 else 0)

    return ResidencyResult(
        ctas_per_wgp=ctas_per_wgp,
        max_resident_ctas=max_resident_ctas,
        shared_wgp_worker_ctas=shared_wgp_worker_ctas,
        shared_wgp_total_with_mcu=shared_wgp_total_with_mcu,
        isolated_worker_ctas=isolated_worker_ctas,
    )


def infer_residency_requirement(
    kernel_name: str,
    arch: ArchProfile,
    label: str = "",
) -> ResidencyRequirement | None:
    if arch.name == "gfx1200":
        scale = 2
    else:
        scale = 1

    if kernel_name == "shelf_gpu_mcu_fsm_kernel" or "gpu_mcu_fsm_kernel" in kernel_name:
        return ResidencyRequirement(
            mode="mcu_control",
            required_ctas=1,
            dynamic_lds_bytes=MCU_FSM_DYNAMIC_LDS_BYTES,
        )
    is_unified_qwen4_coop = (
        kernel_name.startswith("shelf_gpu_mcu_qwen4_35b_verify_")
        or kernel_name == "shelf_gpu_mcu_qwen4_35b_mtp_draft_fp8"
        or kernel_name in (
            "shelf_gpu_mcu_qwen4_35b_batch_decode_single_rotg4",
            "shelf_gpu_mcu_qwen4_35b_batch_decode_rotg4",
            "shelf_gpu_mcu_qwen4_35b_batch_decode_bf16",
            "shelf_gpu_mcu_qwen4_35b_batch_decode_fp8",
            "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_single_rotg4",
            "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_rotg4",
            "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_bf16",
            "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_fp8",
        )
        or kernel_name.startswith("shelf_gpu_mcu_qwen4_35b_batch_decode_m16_")
        or kernel_name.startswith("shelf_gpu_mcu_qwen4_35b_batch_mtp_draft_")
        or kernel_name.startswith("shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_")
    )
    if is_unified_qwen4_coop:
        return ResidencyRequirement(
            mode="shared_and_isolated",
            required_ctas=128 // scale,
            max_vgpr=120,
            isolated_required_ctas=124 if scale == 1 else 60,
        )
    if (
        kernel_name.startswith("shelf_gpu_mcu_qwen4_flashnext_decode_")
        or kernel_name.startswith("shelf_gpu_mcu_qwen4_flashnext_verify_")
    ):
        return ResidencyRequirement(
            mode="isolated_31wgp",
            required_ctas=124 if scale == 1 else 60,
            max_vgpr=192,
        )
    if kernel_name == "shelf_gpu_mcu_shared_wgp_coop_v120":
        return ResidencyRequirement(
            mode="shared_wgp",
            required_ctas=128 // scale,
            max_vgpr=120,
        )
    if kernel_name == "shelf_gpu_mcu_shared_wgp_coop_v141":
        return ResidencyRequirement(
            mode="isolated_31wgp",
            required_ctas=124 if scale == 1 else 60,
        )
    if (
        "qwen4_35b_decode_megakernel" in kernel_name
        or "qwen4_35b_verify_megakernel" in kernel_name
        or "qwen4_flashnext_decode_megakernel" in kernel_name
        or "qwen4_flashnext_verify_megakernel" in kernel_name
        or "hunyuan_persistent_decode_kernel" in kernel_name
        or "moe_b1_persistent_kernel" in kernel_name
    ):
        return ResidencyRequirement(mode="standalone", required_ctas=128 // scale)
    if "plamo3_persistent_decode" in kernel_name:
        return ResidencyRequirement(mode="standalone", required_ctas=64 // scale)
    return None


def check_kernel_residency_and_spills(
    meta: KernelMetadata,
    arch: ArchProfile,
    req: ResidencyRequirement | None = None,
    mcu_vgpr: int = DEFAULT_MCU_FSM_VGPR,
    mcu_lds_bytes: int = DEFAULT_MCU_FSM_LDS,
) -> tuple[list[str], ResidencyResult]:
    violations: list[str] = []
    if meta.vgpr_spill_count > 0:
        violations.append(f"vgpr_spill_count={meta.vgpr_spill_count} (> 0)")
    if meta.sgpr_spill_count > 0:
        violations.append(f"sgpr_spill_count={meta.sgpr_spill_count} (> 0)")
    if meta.private_segment_fixed_size > 0:
        violations.append(f"private_segment_fixed_size={meta.private_segment_fixed_size} (> 0)")
    if meta.uses_dynamic_stack:
        violations.append("uses_dynamic_stack=true")
    if meta.sgpr_count > arch.max_sgprs:
        violations.append(f"sgpr_count={meta.sgpr_count} (> {arch.max_sgprs})")

    dyn_lds = req.dynamic_lds_bytes if req is not None else 0
    res = compute_residency(
        meta,
        arch,
        dynamic_lds_bytes=dyn_lds,
        mcu_vgpr=mcu_vgpr,
        mcu_lds_bytes=mcu_lds_bytes,
    )
    if res.ctas_per_wgp == 0:
        violations.append(
            f"常駐不能: ctas_per_wgp=0 (vgpr={meta.vgpr_count}, lds={meta.lds_size + dyn_lds}, wg={meta.workgroup_size})"
        )
        return violations, res

    if req is not None:
        if req.max_vgpr is not None and meta.vgpr_count > req.max_vgpr:
            violations.append(
                f"VGPR 上限超過: vgpr={meta.vgpr_count} > {req.max_vgpr} ({req.mode})"
            )
        if req.mode in ("shared_wgp", "shared_and_isolated"):
            required_total = req.required_ctas + 1
            if res.shared_wgp_worker_ctas < req.required_ctas or res.shared_wgp_total_with_mcu < required_total:
                violations.append(
                    f"Shared-WGP 常駐不足: worker_ctas={res.shared_wgp_worker_ctas} "
                    f"(total_with_mcu={res.shared_wgp_total_with_mcu}) < required={req.required_ctas}+1 "
                    f"(vgpr={meta.vgpr_count}, ctas/wgp={res.ctas_per_wgp})"
                )
        if req.mode in ("isolated_31wgp", "shared_and_isolated"):
            iso_req = req.isolated_required_ctas if req.isolated_required_ctas is not None else req.required_ctas
            if res.isolated_worker_ctas < iso_req:
                violations.append(
                    f"Isolated-WGP 常駐不足: isolated_ctas={res.isolated_worker_ctas} "
                    f"< required={iso_req} (vgpr={meta.vgpr_count}, ctas/wgp={res.ctas_per_wgp})"
                )
        if req.mode == "mcu_control":
            if res.ctas_per_wgp < req.required_ctas:
                violations.append(
                    f"MCU 制御カーネル常駐不足: ctas/wgp={res.ctas_per_wgp} < {req.required_ctas}"
                )
        elif req.mode == "standalone":
            if res.max_resident_ctas < req.required_ctas:
                violations.append(
                    f"協調カーネル常駐不足: max_resident_ctas={res.max_resident_ctas} "
                    f"< required={req.required_ctas} (vgpr={meta.vgpr_count}, ctas/wgp={res.ctas_per_wgp})"
                )
    return violations, res


def expand_regs(text: str) -> set[str]:
    out: set[str] = set()
    for m in RE_REG.finditer(text):
        if m.group(1):
            out.add(f"{m.group(1)}{m.group(2)}")
        else:
            p, a, b = m.group(3), int(m.group(4)), int(m.group(5))
            for i in range(a, b + 1):
                out.add(f"{p}{i}")
    if "vcc" in text:
        out.add("vcc_lo")
    return out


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
            synth_pc = 0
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
            size = 8 if m_obj.group(5) else 4
            for lbl in pending_labels:
                cur_labels[lbl] = len(cur_insns)
            pending_labels = []
            cur_insns.append(Instruction(pc=pc, size=size, op=op, ops=ops))
            continue

        m_plain = RE_PLAIN_INS.match(line)
        if m_plain:
            op = m_plain.group(1)
            ops = (m_plain.group(2) or "").strip()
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
) -> int | None:
    if not (ins.op == "s_branch" or ins.op.startswith("s_cbranch_")):
        return None
    tok = ins.ops.split()[0] if ins.ops else ""
    if tok in labels:
        return labels[tok]
    try:
        imm = int(tok, 0)
        if imm >= 32768:
            imm -= 65536
        target_pc = (ins.pc + 4) + imm * 4
        return pc_to_idx.get(target_pc)
    except ValueError:
        return None


def resolve_setpc_target_idx(
    insns: list[Instruction],
    idx: int,
    pc_to_idx: dict[int, int],
) -> int | None:
    ops = insns[idx].ops
    m_pair = re.match(r"s\[(\d+):(\d+)\]", ops)
    if not m_pair:
        return None
    lo_reg = f"s{m_pair.group(1)}"
    hi_reg = f"s{m_pair.group(2)}"
    getpc_val: int | None = None
    lo_add = 0
    hi_add = 0
    for j in range(max(0, idx - 10), idx):
        ji = insns[j]
        if ji.op == "s_getpc_b64" and ji.ops.strip() == ops.strip():
            getpc_val = ji.pc + ji.size
            lo_add = 0
            hi_add = 0
        elif getpc_val is not None:
            parts = [p.strip() for p in ji.ops.split(",")]
            if (
                ji.op in ("s_add_co_u32", "s_add_u32", "s_add_i32")
                and len(parts) == 3
                and parts[0] == lo_reg
                and parts[1] == lo_reg
            ):
                lit = parts[2]
                m_lit = re.match(r"lit\(([^)]+)\)", lit)
                if m_lit:
                    lit = m_lit.group(1)
                try:
                    lo_add = int(lit, 0) & 0xFFFFFFFF
                except ValueError:
                    return None
            elif (
                ji.op in ("s_add_co_ci_u32", "s_addc_u32")
                and len(parts) == 3
                and parts[0] == hi_reg
                and parts[1] == hi_reg
            ):
                lit = parts[2]
                m_lit = re.match(r"lit\(([^)]+)\)", lit)
                if m_lit:
                    lit = m_lit.group(1)
                try:
                    hi_add = int(lit, 0) & 0xFFFFFFFF
                except ValueError:
                    return None
    if getpc_val is None:
        return None
    delta = (hi_add << 32) | lo_add
    if delta >= (1 << 63):
        delta -= 1 << 64
    return pc_to_idx.get(getpc_val + delta)


def analyze_function_isa(
    func_name: str,
    insns: list[Instruction],
    labels: dict[str, int],
    is_kernel: bool = True,
) -> tuple[list[str], int, int]:
    if not insns:
        return [], 0, 0

    pc_to_idx = {ins.pc: i for i, ins in enumerate(insns)}
    setpc_targets: dict[int, int] = {}
    leaders: set[int] = {0}
    leaders.update(idx for idx in labels.values() if 0 <= idx < len(insns))

    for i, ins in enumerate(insns):
        if ins.op == "s_branch" or ins.op.startswith("s_cbranch_"):
            tgt = resolve_branch_target_idx(ins, pc_to_idx, labels)
            if tgt is not None:
                leaders.add(tgt)
            if i + 1 < len(insns):
                leaders.add(i + 1)
        elif ins.op == "s_setpc_b64":
            tgt = resolve_setpc_target_idx(insns, i, pc_to_idx)
            if tgt is not None:
                setpc_targets[i] = tgt
                leaders.add(tgt)
            if i + 1 < len(insns):
                leaders.add(i + 1)
        elif ins.op in ("s_endpgm", "s_swappc_b64"):
            if i + 1 < len(insns):
                leaders.add(i + 1)

    sorted_leaders = sorted(leaders)
    bb_of_idx: dict[int, int] = {}
    blocks: list[list[Instruction]] = []
    block_end_idx: list[int] = []
    for bi, start in enumerate(sorted_leaders):
        end = sorted_leaders[bi + 1] if bi + 1 < len(sorted_leaders) else len(insns)
        blocks.append(insns[start:end])
        block_end_idx.append(end - 1)
        bb_of_idx[start] = bi

    succs: list[list[int]] = [[] for _ in blocks]
    for bi, blk in enumerate(blocks):
        last_i = block_end_idx[bi]
        last = blk[-1]
        if last.op == "s_endpgm":
            pass
        elif last.op == "s_branch":
            tgt = resolve_branch_target_idx(last, pc_to_idx, labels)
            if tgt is not None:
                succs[bi].append(bb_of_idx[tgt])
        elif last.op == "s_setpc_b64":
            if last_i in setpc_targets:
                succs[bi].append(bb_of_idx[setpc_targets[last_i]])
        elif last.op.startswith("s_cbranch_"):
            tgt = resolve_branch_target_idx(last, pc_to_idx, labels)
            if tgt is not None:
                succs[bi].append(bb_of_idx[tgt])
            if bi + 1 < len(blocks):
                succs[bi].append(bi + 1)
        else:
            if bi + 1 < len(blocks):
                succs[bi].append(bi + 1)

    violations: list[str] = []

    reachable: set[int] = set()
    rq = deque([0])
    while rq:
        u = rq.popleft()
        if u in reachable:
            continue
        reachable.add(u)
        for v in succs[u]:
            if v not in reachable:
                rq.append(v)

    index_counter = 0
    tarjan_stack: list[int] = []
    on_stack: set[int] = set()
    index: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    sccs: list[list[int]] = []
    for start in range(len(blocks)):
        if start in index or start not in reachable:
            continue
        call_stack = [(start, 0)]
        while call_stack:
            v, ni = call_stack[-1]
            if ni == 0:
                index[v] = lowlink[v] = index_counter
                index_counter += 1
                tarjan_stack.append(v)
                on_stack.add(v)
            if ni < len(succs[v]):
                w = succs[v][ni]
                call_stack[-1] = (v, ni + 1)
                if w not in index:
                    call_stack.append((w, 0))
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], index[w])
            else:
                call_stack.pop()
                if call_stack:
                    p = call_stack[-1][0]
                    lowlink[p] = min(lowlink[p], lowlink[v])
                if lowlink[v] == index[v]:
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)

    loop_count = 0
    for comp in sccs:
        cset = set(comp)
        has_cycle = len(comp) > 1 or any(v in succs[v] for v in comp)
        if not has_cycle:
            continue
        loop_count += 1
        has_exit = False
        for v in comp:
            if any(ins.op == "s_endpgm" for ins in blocks[v]):
                has_exit = True
                break
            if blocks[v][-1].op == "s_setpc_b64" and block_end_idx[v] not in setpc_targets:
                has_exit = True
                break
            if any(w not in cset for w in succs[v]):
                has_exit = True
                break
        if not has_exit:
            entry_pc = min(blocks[v][0].pc for v in comp)
            violations.append(
                f"{func_name}: 脱出エッジのないスピンループを検出 (pc=0x{entry_pc:x}, blocks={len(comp)})"
            )

    barrier_count = sum(1 for ins in insns if ins.op in BARRIER_OPS)
    if barrier_count == 0:
        return violations, barrier_count, loop_count

    write_counts: dict[str, int] = {}
    for ins in insns:
        if "::" in ins.ops:
            for sub in f"{ins.op} {ins.ops}".split("::"):
                sp = sub.strip().split(None, 1)
                if len(sp) == 2:
                    for r in expand_regs(sp[1].split(",")[0]):
                        write_counts[r] = write_counts.get(r, 0) + 1
        elif ins.ops and not ins.op.startswith(
            ("s_cmp", "s_bitcmp", "s_cbranch", "s_branch", "global_store", "flat_store", "ds_store", "buffer_store")
        ):
            for r in expand_regs(ins.ops.split(",")[0]):
                write_counts[r] = write_counts.get(r, 0) + 1

    entry_tid_regs: set[str] = set()
    if is_kernel:
        if write_counts.get("v0", 0) == 0:
            entry_tid_regs.add("v0")
        v0_clobbered_in_entry = False
        for ins in blocks[0]:
            parts = [p.strip() for p in ins.ops.split(",")] if ins.ops else []
            if not parts:
                continue
            if not v0_clobbered_in_entry and ins.op.startswith("v_mov") and len(parts) >= 2 and parts[1] == "v0":
                dst = parts[0]
                if write_counts.get(dst, 0) == 1:
                    entry_tid_regs.add(dst)
            if "v0" in expand_regs(parts[0]) and not ins.op.startswith(
                ("s_cmp", "v_cmp", "v_cmpx", "global_store", "flat_store", "ds_store")
            ):
                v0_clobbered_in_entry = True

    def is_restoring_exec(op: str, ops: str, save_reg: str | None) -> bool:
        parts = [p.strip() for p in ops.split(",")] if ops else []
        if op in ("s_or_b32", "s_or_b64") and parts and parts[0] in ("exec_lo", "exec"):
            return (
                save_reg is None
                or save_reg in parts[1:]
                or any(x in ("-1", "0xffffffff", "0xffffffffffffffff") for x in parts[1:])
            )
        if op in ("s_mov_b32", "s_mov_b64") and len(parts) >= 2 and parts[0] in ("exec_lo", "exec"):
            return (
                save_reg is None
                or parts[1] == save_reg
                or parts[1] in ("-1", "0xffffffff", "0xffffffffffffffff")
            )
        if op in ("s_or_saveexec_b32", "s_or_saveexec_b64") and len(parts) >= 2:
            return save_reg is None or parts[1] == save_reg
        return False

    def block_mask_is_divergent(blk: list[Instruction], mask_expr: str, stop_idx: int) -> bool:
        target_regs = expand_regs(mask_expr)
        if is_kernel and any(r not in write_counts for r in target_regs):
            return True
        for j in range(stop_idx - 1, -1, -1):
            ins = blk[j]
            parts = [p.strip() for p in ins.ops.split(",")] if ins.ops else []
            if not parts:
                continue
            if ins.op.startswith(
                ("s_cmp", "s_bitcmp", "s_cbranch", "s_branch", "global_store", "flat_store", "ds_store", "buffer_store")
            ):
                continue
            dsts = expand_regs(parts[0])
            if not (dsts & target_regs):
                continue
            target_regs -= dsts
            if ins.op in ("v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32"):
                return True
            if ins.op.startswith(
                ("ds_load", "global_load", "flat_load", "buffer_load", "s_load", "v_readfirstlane")
            ):
                continue
            srcs = expand_regs(",".join(parts[1:])) - {"exec_lo", "exec"}
            if srcs & entry_tid_regs:
                return True
            if ins.op.startswith(
                ("v_cmp_", "v_and", "v_or", "v_xor", "v_lshr", "v_lshl", "v_add", "v_sub", "v_mov", "s_mov", "s_and", "s_or", "s_xor")
            ):
                target_regs |= srcs
        if is_kernel:
            return bool(target_regs & entry_tid_regs) or any(r not in write_counts for r in target_regs)
        return False

    seen_bar_violations: set[int] = set()
    for bi, blk in enumerate(blocks):
        if bi not in reachable:
            continue
        local_narrow = False
        local_saveexec_narrow = False
        local_save: str | None = None
        last_narrow_pc = 0
        last_narrow_div = False
        for ii, ins in enumerate(blk):
            parts = [p.strip() for p in ins.ops.split(",")] if ins.ops else []
            if ins.op in BARRIER_OPS:
                if local_saveexec_narrow and ins.pc not in seen_bar_violations:
                    seen_bar_violations.add(ins.pc)
                    violations.append(
                        f"{func_name}: EXEC 縮小ブロック内の非一様バリア {ins.op} "
                        f"(pc=0x{ins.pc:x}, narrow_pc=0x{last_narrow_pc:x})"
                    )
            elif ins.op in ("s_and_saveexec_b32", "s_and_saveexec_b64"):
                local_narrow = True
                local_saveexec_narrow = True
                local_save = parts[0] if parts else None
                last_narrow_pc = ins.pc
                last_narrow_div = block_mask_is_divergent(blk, parts[1], ii) if len(parts) >= 2 else True
            elif ins.op in ("s_and_not1_saveexec_b32", "s_and_not1_saveexec_b64"):
                local_narrow = True
                local_saveexec_narrow = True
                local_save = parts[0] if parts else None
                last_narrow_pc = ins.pc
                last_narrow_div = block_mask_is_divergent(blk, parts[1], ii) if len(parts) >= 2 else True
            elif ins.op in ("s_and_b32", "s_and_b64", "s_and_not1_b32", "s_and_not1_b64") and parts and parts[0] in ("exec_lo", "exec"):
                local_narrow = True
                last_narrow_pc = ins.pc
                src = ",".join(a for a in parts[1:] if a not in ("exec_lo", "exec"))
                last_narrow_div = block_mask_is_divergent(blk, src, ii)
            elif ins.op.startswith("v_cmpx_"):
                local_narrow = True
                last_narrow_pc = ins.pc
                last_narrow_div = block_mask_is_divergent(blk, ins.ops, ii)
            elif is_restoring_exec(ins.op, ins.ops, None):
                local_narrow = False
                local_saveexec_narrow = False
                local_save = None
                last_narrow_div = False
            elif ins.op in ("s_mov_b32", "s_mov_b64") and len(parts) >= 2 and parts[1] in ("exec_lo", "exec"):
                local_save = parts[0]

        last = blk[-1]
        if local_narrow and last_narrow_div and last.op == "s_cbranch_execz" and bi + 1 < len(blocks):
            tgt_idx = resolve_branch_target_idx(last, pc_to_idx, labels)
            merge_bb = bb_of_idx[tgt_idx] if tgt_idx is not None else -1
            vis = {bi, merge_bb}
            q = deque([bi + 1])
            steps = 0
            while q and steps < 256:
                steps += 1
                u = q.popleft()
                if u in vis:
                    continue
                vis.add(u)
                restored_here = False
                for uins in blocks[u]:
                    if is_restoring_exec(uins.op, uins.ops, local_save):
                        restored_here = True
                        break
                    if uins.op in BARRIER_OPS:
                        if uins.pc not in seen_bar_violations:
                            seen_bar_violations.add(uins.pc)
                            violations.append(
                                f"{func_name}: 分岐 EXEC 縮小領域内の非一様バリア {uins.op} "
                                f"(pc=0x{uins.pc:x}, branch_pc=0x{last_narrow_pc:x})"
                            )
                        restored_here = True
                        break
                if not restored_here:
                    for v in succs[u]:
                        if v not in vis:
                            q.append(v)

    return violations, barrier_count, loop_count


def inspect_hsaco_file(
    hsaco_path: Path,
    label: str,
    arch: ArchProfile,
    tools: dict[str, str],
    mcu_vgpr: int,
    mcu_lds_bytes: int,
    verbose: bool = False,
) -> tuple[list[str], dict[str, int]]:
    failures: list[str] = []
    stats = {"kernels": 0, "barriers": 0, "loops": 0}

    r_notes = subprocess.run(
        [tools["readobj"], "--notes", str(hsaco_path)],
        capture_output=True,
        text=True,
    )
    if r_notes.returncode != 0:
        return [f"{label}: llvm-readobj --notes 失敗: {r_notes.stderr.strip()}"], stats
    kernels, err = parse_amdhsa_kernels_notes(r_notes.stdout)
    if kernels is None:
        return [f"{label}: {err}"], stats

    kernel_names = {k.name for k in kernels}
    stats["kernels"] = len(kernels)

    for meta in kernels:
        req = infer_residency_requirement(meta.name, arch, label=label)
        k_viols, res = check_kernel_residency_and_spills(
            meta,
            arch,
            req=req,
            mcu_vgpr=mcu_vgpr,
            mcu_lds_bytes=mcu_lds_bytes,
        )
        if verbose:
            req_str = f"{req.mode}:{req.required_ctas}" if req else "-"
            print(
                f"  [{label}] {meta.name[:54]:<54} vgpr={meta.vgpr_count:>3} "
                f"sgpr={meta.sgpr_count:>3} lds={meta.lds_size:>5} wg={meta.workgroup_size:>4} "
                f"ctas/wgp={res.ctas_per_wgp} max={res.max_resident_ctas:>3} "
                f"sh={res.shared_wgp_worker_ctas:>3} req={req_str}"
            )
        for v in k_viols:
            failures.append(f"{label}::{meta.name}: {v}")

    r_dis = subprocess.run(
        [tools["objdump"], "-d", f"--mcpu={arch.name}", str(hsaco_path)],
        capture_output=True,
        text=True,
    )
    if r_dis.returncode != 0:
        return failures + [f"{label}: llvm-objdump -d 失敗: {r_dis.stderr.strip()}"], stats

    funcs = parse_disassembly(r_dis.stdout)
    for fn_name, (insns, lbls) in funcs.items():
        isa_viols, b_cnt, l_cnt = analyze_function_isa(
            fn_name, insns, lbls, is_kernel=(fn_name in kernel_names)
        )
        stats["barriers"] += b_cnt
        stats["loops"] += l_cnt
        for v in isa_viols:
            failures.append(f"{label}: {v}")

    return failures, stats


def resolve_object_path(entry: dict[str, Any], build_dir: Path) -> Path | None:
    base_dir = Path(entry.get("directory") or build_dir)
    raw_out: str | None = entry.get("output")
    if not raw_out:
        args = entry.get("arguments") or shlex.split(entry.get("command", ""))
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
    if relocated.is_file():
        return relocated
    return cand


def inspect_hip_object(
    obj_path: Path,
    label: str,
    arch: ArchProfile,
    tools: dict[str, str],
    mcu_vgpr: int,
    mcu_lds_bytes: int,
    verbose: bool = False,
) -> tuple[list[str], dict[str, int]]:
    stats = {"kernels": 0, "barriers": 0, "loops": 0}
    if not obj_path.is_file():
        return [f"{label}: object が存在しません ({obj_path})"], stats
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        fatbin = tdir / "fatbin.bundle"
        stripped = tdir / "stripped.o"
        hsaco = tdir / f"{arch.name}.hsaco"
        r1 = subprocess.run(
            [tools["objcopy"], "--dump-section", f".hip_fatbin={fatbin}", str(obj_path), str(stripped)],
            capture_output=True,
            text=True,
        )
        if r1.returncode != 0 or not fatbin.is_file() or fatbin.stat().st_size == 0:
            return [], stats
        r2 = subprocess.run(
            [
                tools["bundler"],
                "--unbundle",
                "--type=o",
                f"--targets=hip-amdgcn-amd-amdhsa--{arch.name}",
                f"--input={fatbin}",
                f"--output={hsaco}",
            ],
            capture_output=True,
            text=True,
        )
        if r2.returncode != 0 or not hsaco.is_file() or hsaco.stat().st_size == 0:
            return [f"{label}: {arch.name} code object 展開失敗: {r2.stderr.strip()}"], stats
        return inspect_hsaco_file(
            hsaco,
            label,
            arch,
            tools,
            mcu_vgpr=mcu_vgpr,
            mcu_lds_bytes=mcu_lds_bytes,
            verbose=verbose,
        )


def collect_hsaco_paths(build_dir: Path) -> list[Path]:
    manifest = build_dir / "gpu_mcu_images.txt"
    paths: list[Path] = []
    if manifest.is_file():
        for raw in manifest.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            p = Path(line)
            if p.is_file():
                paths.append(p)
            else:
                alt = build_dir / p.name
                if alt.is_file():
                    paths.append(alt)
                else:
                    paths.append(p)
    else:
        paths = sorted(build_dir.glob("gpu_mcu_*.elf.hsaco"))
    return paths


def extract_embedded_hsacos_from_binary(
    binary_path: Path,
    out_dir: Path,
) -> list[tuple[str, Path]]:
    elf = binary_path.read_bytes()
    if len(elf) < 64 or elf[:4] != b"\x7fELF":
        return []
    shoff = struct.unpack_from("<Q", elf, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 58)
    if shentsize != 64 or shstrndx >= shnum:
        return []
    shdrs = [
        struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize)
        for i in range(shnum)
    ]

    def sec_bytes(h: tuple[int, ...]) -> bytes:
        return elf[h[4] : h[4] + h[5]]

    strtab = sec_bytes(shdrs[shstrndx])
    rodata_idx = -1
    rodata_addr = 0
    rodata = b""
    symtab_hdr = None
    symstr_bytes = b""
    for idx, h in enumerate(shdrs):
        end_nul = strtab.find(b"\0", h[0])
        name = strtab[h[0] : end_nul if end_nul >= 0 else len(strtab)]
        if name == b".rodata":
            rodata_idx = idx
            rodata_addr = h[3]
            rodata = sec_bytes(h)
        elif name == b".symtab":
            symtab_hdr = h
        elif name == b".strtab":
            symstr_bytes = sec_bytes(h)

    if rodata_idx < 0 or not rodata:
        return []

    offset_to_sym: dict[int, str] = {}
    if symtab_hdr is not None and symstr_bytes:
        sdata = sec_bytes(symtab_hdr)
        for off in range(0, len(sdata) - 23, 24):
            st_name, _st_info, _st_other, st_shndx, st_value, _st_size = struct.unpack_from(
                "<IBBHQQ", sdata, off
            )
            if st_shndx == rodata_idx and st_value >= rodata_addr:
                rel = st_value - rodata_addr
                end_nul = symstr_bytes.find(b"\0", st_name)
                sname = symstr_bytes[st_name : end_nul if end_nul >= 0 else len(symstr_bytes)].decode(
                    "utf-8", errors="replace"
                )
                if sname.endswith("_hsaco") or rel not in offset_to_sym:
                    offset_to_sym[rel] = sname

    results: list[tuple[str, Path]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, m in enumerate(re.finditer(b"\x7fELF\x02\x01\x01", rodata)):
        st = m.start()
        if st + 64 > len(rodata) or struct.unpack_from("<H", rodata, st + 18)[0] != 224:
            continue
        phoff = struct.unpack_from("<Q", rodata, st + 32)[0]
        e_shoff = struct.unpack_from("<Q", rodata, st + 40)[0]
        phentsize, phnum, e_shentsize, e_shnum, _ = struct.unpack_from("<HHHHH", rodata, st + 54)
        max_end = max(64, phoff + phnum * phentsize, e_shoff + e_shnum * e_shentsize)
        for i in range(e_shnum):
            if st + e_shoff + (i + 1) * e_shentsize > len(rodata):
                break
            sh = struct.unpack_from("<IIQQQQIIQQ", rodata, st + e_shoff + i * e_shentsize)
            if sh[1] != 8:
                max_end = max(max_end, sh[4] + sh[5])
        blob = rodata[st : st + max_end]
        label = offset_to_sym.get(st, f"embedded_{idx:02d}.elf.hsaco")
        p = out_dir / f"embedded_{idx:02d}.elf.hsaco"
        p.write_bytes(blob)
        results.append((label, p))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPU-MCU HSACO / 協調 ELF 静的安全性チェッカ")
    src_group = ap.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--build-dir", type=Path, help="CMake ビルドディレクトリ")
    src_group.add_argument("--binary", type=Path, help="埋込 HSACO を持つリンク済み実行ファイル")
    ap.add_argument("--arch", choices=sorted(ARCH_PROFILES), default="gfx1201")
    ap.add_argument("--rocm-root", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    arch = ARCH_PROFILES[args.arch]
    tools: dict[str, str] = {}
    for key, bin_name in (
        ("readobj", "llvm-readobj"),
        ("objdump", "llvm-objdump"),
        ("objcopy", "llvm-objcopy"),
        ("bundler", "clang-offload-bundler"),
    ):
        found = find_llvm_tool(bin_name, args.rocm_root)
        if not found:
            print(f"FAIL: 必要な LLVM ツールが見つかりません: {bin_name}", file=sys.stderr)
            return 1
        tools[key] = found

    with tempfile.TemporaryDirectory() as bin_tmp:
        labeled_hsacos: list[tuple[str, Path]] = []
        coop_targets: list[tuple[str, Path]] = []
        if args.binary is not None:
            if not args.binary.is_file():
                print(f"FAIL: 実行ファイルが存在しません: {args.binary}", file=sys.stderr)
                return 1
            labeled_hsacos = extract_embedded_hsacos_from_binary(args.binary, Path(bin_tmp))
            if not labeled_hsacos:
                print(f"FAIL: {args.binary} に埋込 GPU-MCU HSACO が見つかりません", file=sys.stderr)
                return 1
        else:
            hsacos = collect_hsaco_paths(args.build_dir)
            if not hsacos:
                print(f"FAIL: {args.build_dir} に GPU-MCU HSACO が見つかりません", file=sys.stderr)
                return 1
            labeled_hsacos = [(h.name, h) for h in hsacos]
            db_path = args.build_dir / "compile_commands.json"
            if db_path.is_file():
                compile_db = json.loads(db_path.read_text(encoding="utf-8"))
                for entry in compile_db:
                    src = str(entry.get("file", "")).replace("\\", "/")
                    for target_rel in COOP_ELF_SOURCES:
                        if src.endswith(target_rel):
                            obj = resolve_object_path(entry, args.build_dir)
                            if obj is not None:
                                coop_targets.append((target_rel, obj))

        mcu_vgpr = DEFAULT_MCU_FSM_VGPR
        mcu_lds_bytes = DEFAULT_MCU_FSM_LDS
        for lbl, h in labeled_hsacos:
            if ("micro_fsm" in lbl or h.name == "gpu_mcu_micro_fsm.elf.hsaco") and h.is_file():
                r = subprocess.run([tools["readobj"], "--notes", str(h)], capture_output=True, text=True)
                if r.returncode == 0:
                    ks, _ = parse_amdhsa_kernels_notes(r.stdout)
                    if ks:
                        for km in ks:
                            if km.name == "shelf_gpu_mcu_fsm_kernel":
                                mcu_vgpr = km.vgpr_count
                                mcu_lds_bytes = km.lds_size + MCU_FSM_DYNAMIC_LDS_BYTES
                                break

        failures: list[str] = []
        total_kernels = 0
        total_barriers = 0
        total_loops = 0
        total_hsacos = 0
        total_coop_objs = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = []
            for lbl, h in labeled_hsacos:
                if not h.is_file():
                    failures.append(f"HSACO が存在しません: {h}")
                    continue
                total_hsacos += 1
                futs.append(
                    pool.submit(
                        inspect_hsaco_file,
                        h,
                        lbl,
                        arch,
                        tools,
                        mcu_vgpr,
                        mcu_lds_bytes,
                        args.verbose,
                    )
                )
            for rel, obj in coop_targets:
                total_coop_objs += 1
                futs.append(
                    pool.submit(
                        inspect_hip_object,
                        obj,
                        rel,
                        arch,
                        tools,
                        mcu_vgpr,
                        mcu_lds_bytes,
                        args.verbose,
                    )
                )
            for fut in futs:
                f_list, st = fut.result()
                failures.extend(f_list)
                total_kernels += st["kernels"]
                total_barriers += st["barriers"]
                total_loops += st["loops"]

        if failures:
            for f in failures:
                print(f"FAIL: {f}", file=sys.stderr)
            return 1

        print(
            f"MCU HSACO / coop ELF static safety ({arch.name}): OK "
            f"(hsacos={total_hsacos}, coop_objs={total_coop_objs}, "
            f"kernels={total_kernels}, barriers={total_barriers}, loops={total_loops})"
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
