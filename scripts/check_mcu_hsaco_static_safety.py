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
import fnmatch
import hashlib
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
    "src/shelf/components/gpu_mcu/execution/micro_fsm.hip",
    "src/shelf/models/qwen4/kernels/qwen4_35b/megakernel.hip",
    "src/shelf/models/qwen4/kernels/qwen4_35b/verify_megakernel.hip",
    "src/shelf/models/qwen4/kernels/qwen4_flashnext/megakernel.hip",
    "src/shelf/models/qwen4/kernels/qwen4_flashnext/verify_megakernel.hip",
    "src/shelf/models/plamo3/kernels/megakernel.hip",
    "src/shelf/models/hunyuan_dense/kernels/decode.hip",
    "src/shelf/models/qwen35/kernels/megakernel.hip",
    "src/shelf/models/qwen35/kernels/verify_megakernel.hip",
    "src/shelf/models/muse_glimmer/kernels/verify_megakernel.hip",
    "src/shelf/kernels/fused/moe/persistent_m1.hip",
    "src/shelf/kernels/fused/moe/cpu_doorbell.hip",
    "src/shelf/models/mistral5/kernels/ops.hip",
    "src/shelf/models/mistral5/kernels/moe.hip",
)

P2P_ELF_SOURCES = (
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
)

SOURCE_LINT_DIRS = ("src", "include", "tests", "tools", "scripts")
SOURCE_LINT_EXTS = frozenset({
    ".h", ".hpp", ".hh", ".hxx", ".c", ".cc", ".cpp", ".cxx", ".hip", ".cu", ".cuh", ".inl", ".inc", ".ipp",
})
RE_ATOMIC_CALL = re.compile(r"\b__(scoped|hip|opencl)_atomic_\w+\b")
RE_COMMENT_OR_STRING = re.compile(
    r'//[^\n]*|/\*[\s\S]*?\*/|R"([^\s()\\]{0,16})\([\s\S]*?\)\1"'
    r'|"(?:\\.|[^"\\])*"|(?<!\w)\'(?:\\.|[^\'\\])*\''
)
SCOPE_PATTERNS = {
    "scoped": re.compile(r"__MEMORY_SCOPE_(SYSTEM|DEVICE|WRKGRP|WVFRNT|SINGLE|CLUSTR)"),
    "hip": re.compile(r"__HIP_MEMORY_SCOPE_(SYSTEM|AGENT|WORKGROUP|WAVEFRONT|SINGLETHREAD|CLUSTER)"),
    "opencl": re.compile(r"__OPENCL_MEMORY_SCOPE_(ALL_SVM_DEVICES|DEVICE|SUB_GROUP|WORK_GROUP|WORK_ITEM)"),
}
RE_SCOPE_OVERRIDE = re.compile(r"(?m)^\s*#\s*(?:define|undef)\s+__(?:HIP_|OPENCL_)?MEMORY_SCOPE_\w+")

PURE_P2P_SYS_LABELS = (
    "src/shelf/models/mistral5/kernels/p2p_fused.hip",
    "gpu_mcu_m5_tp.elf.hsaco",
    "src/shelf/runtime/tp/hip_peer_tp_transport.hip",
)
PURE_P2P_SYS_FUNC_TOKENS = (
    "tp_sum_residual_",
    "tp_sum_hyper_apply_",
    "tp_split_residual_",
    "tp_split_hyper_apply_",
    "tp_quad_residual_",
    "tp_quad_hyper_apply_",
    "tp_hyper_apply_general_",
    "tp2_sp_allgather_",
    "graph_barrier_kernel",
    "shelf_gpu_mcu_p2p_allreduce_burst",
    "shelf_gpu_mcu_p2p_tp2_fused_",
    "tp4_oneshot_ar_bf16_kernel",
)
PURE_P2P_PUSH_FUNC_TOKENS = (
    "tp_broadcast_copy_peers_kernel",
    "tp_hier_scatter3_u4_kernel",
    "moe_combine_vec8_kernelILb1E",
    "moe_combine_from_packed_vec8_kernelILb1E",
    "cpu_moe_doorbell_publish",
    "tp_hier_copy_u4_kernel",
    "tp_hier_sum_quarter_bcast3_kernel",
)

MCU_FSM_DYNAMIC_LDS_BYTES = 2048
DEFAULT_MCU_FSM_VGPR = 194
DEFAULT_MCU_FSM_LDS = 22828 + MCU_FSM_DYNAMIC_LDS_BYTES
DEFAULT_ISA_CONTRACTS_REL = Path("formal/gpu_mcu/generated/verified_isa_contracts.json")
REQUIRED_CONTRACT_RULE_IDS = ("S1", "S2", "S3", "S4")
REQUIRED_CONTRACT_LEAN_SOURCES = (
    "formal/gpu_mcu/ShelfMcu/SyncIr.lean",
    "formal/gpu_mcu/ShelfMcu/MemScopeContract.lean",
    "formal/gpu_mcu/ShelfMcu/AqlProtocolSafety.lean",
    "formal/gpu_mcu/ShelfMcu/SlotReuseSafety.lean",
    "formal/gpu_mcu/ShelfMcu/P2pProtocolSafety.lean",
    "formal/gpu_mcu/ShelfMcu/ShutdownBridge.lean",
    "formal/gpu_mcu/ShelfMcu/Codegen.lean",
)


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
        or kernel_name == "shelf_gpu_mcu_inkling2_exl3_decode_backbone"
    )
    if is_unified_qwen4_coop:
        return ResidencyRequirement(
            mode="shared_and_isolated",
            required_ctas=128 // scale,
            max_vgpr=120,
            isolated_required_ctas=124 if scale == 1 else 60,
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
        or "hunyuan_persistent_verify_kernel" in kernel_name
        or "gdn_dense_decode_megakernel" in kernel_name
        or "gdn_dense_verify_megakernel" in kernel_name
        or "muse_glimmer_verify_mk_kernel" in kernel_name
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
            size = 4 * len(line.split("//", 1)[1].split(":", 1)[1].split())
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


def strip_c_comments_and_strings(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        s = m.group(0)
        return "".join("\n" if ch == "\n" else " " for ch in s)

    return RE_COMMENT_OR_STRING.sub(_repl, text)


def extract_balanced_parens(text: str, open_idx: int) -> str:
    depth = 0
    n = len(text)
    i = open_idx
    while i < n:
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx : i + 1]
        i += 1
    return ""


MIGRATED_P2P_SOURCES = frozenset({
    "src/shelf/runtime/tp/hip_peer_tp_transport.hip",
    "src/shelf/kernels/fused/tp_combine.hip",
    "src/shelf/components/gpu_mcu/p2p/p2p_allreduce_mcu.hip",
})


def check_p2p_poll_source(rel: str, cleaned: str) -> list[str]:
    errors = []
    if RE_ATOMIC_CALL.search(cleaned) or re.search(r"\b__threadfence_system\b", cleaned):
        errors.append(f"{rel}: [S1] P2P 同期には生成ヘルパーが必要です")
    for match in re.finditer(r"\bwhile\s*\(", cleaned):
        start = match.end() - 1
        cond = extract_balanced_parens(cleaned, start)
        pos = start + len(cond)
        while pos < len(cleaned) and cleaned[pos].isspace():
            pos += 1
        end = pos
        if cleaned.startswith("{", pos):
            depth = 1
            end += 1
            while end < len(cleaned) and depth:
                depth += (cleaned[end] == "{") - (cleaned[end] == "}")
                end += 1
        else:
            end = cleaned.find(";", pos) + 1
        loop = cleaned[start:end]
        if not re.search(r"p2p_(?:poll|observe)_epoch|worker_grid_epoch|worker_ready_epoch|mcu_reduce_done_epoch", loop):
            continue
        if not re.search(
            r"\bp2p_(?:check_abort_observed|abort_observed_sys)\s*\((?!\s*nullptr)"
            r"|\bload_u32_acquire_system\s*\(\s*(?:args\.)?aborted\s*\)\s*!=\s*0u",
            loop,
        ):
            errors.append(f"{rel}:{cleaned.count(chr(10), 0, start) + 1}: [S1] P2P 待機にアボート監視がありません")
    return errors


def check_source_memory_scope_hygiene(repo_root: Path) -> list[str]:
    violations: list[str] = []
    scanned = False
    for sub in SOURCE_LINT_DIRS:
        base = repo_root / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.suffix not in SOURCE_LINT_EXTS or not path.is_file():
                continue
            scanned = True
            raw = path.read_text(encoding="utf-8", errors="replace")
            joined = re.sub(r"\\[ \t]*\n", "", raw)
            rel = path.relative_to(repo_root).as_posix()
            if rel in MIGRATED_P2P_SOURCES:
                violations.extend(check_p2p_poll_source(rel, strip_c_comments_and_strings(joined)))
            if "_atomic_" not in joined and "MEMORY_SCOPE_" not in joined and "##" not in joined:
                continue
            cleaned = re.sub(r"[ \t]*##[ \t]*", "", strip_c_comments_and_strings(joined))
            line_numbers = [1] + [
                n + 1 for n, line in enumerate(raw.split("\n"), 1)
                if not line.rstrip(" \t").endswith("\\")
            ]
            for match in RE_SCOPE_OVERRIDE.finditer(cleaned):
                violations.append(f"{rel}: スコープ定数の再定義は禁止です ({match[0].strip()})")
            for m in RE_ATOMIC_CALL.finditer(cleaned):
                line = line_numbers[cleaned.count("\n", 0, m.start())]
                start = m.end()
                while start < len(cleaned) and cleaned[start].isspace():
                    start += 1
                if not cleaned.startswith("(", start):
                    violations.append(f"{rel}:{line}: {m[0]} を直接呼び出してください")
                    continue
                call = extract_balanced_parens(cleaned, start)
                scope = call[1:-1].rsplit(",", 1)[-1].strip()
                while scope.startswith("(") and extract_balanced_parens(scope, 0) == scope:
                    scope = scope[1:-1].strip()
                if not SCOPE_PATTERNS[m[1]].fullmatch(scope):
                    violations.append(
                        f"{rel}:{line}: {m[0]} のスコープ引数 {scope!r} を確認してください。"
                        f"対応する定数を直接指定してください ({SCOPE_PATTERNS[m[1]].pattern})"
                    )
    if not scanned:
        violations.append(f"{repo_root}: スコープ検査対象のソースがありません")
    return violations


def is_sys_load_insn(ins: Instruction) -> bool:
    return ins.op.startswith(("global_load_", "flat_load_", "buffer_load_")) and "scope:SCOPE_SYS" in ins.ops


def is_dev_load_insn(ins: Instruction) -> bool:
    return ins.op.startswith(("global_load_", "flat_load_", "buffer_load_")) and "scope:SCOPE_DEV" in ins.ops


def is_sys_flag_store_insn(ins: Instruction) -> bool:
    return (
        ins.op.startswith(("global_store_", "flat_store_", "buffer_store_"))
        and ins.op.endswith(("_b32", "_b64", "_dword", "_dwordx2"))
        and "scope:SCOPE_SYS" in ins.ops
    )


def is_payload_store(ins: Instruction) -> bool:
    return (
        ins.op.startswith(("global_store_", "flat_store_", "buffer_store_"))
        and ("scope:" not in ins.ops or ins.op.endswith(("_b128", "_dwordx4")))
    )


def is_global_wb_sys_insn(ins: Instruction) -> bool:
    return ins.op in ("global_wb", "buffer_wb") and "scope:SCOPE_SYS" in ins.ops


def is_global_inv_sys_insn(ins: Instruction) -> bool:
    return ins.op in ("global_inv", "buffer_inv") and "scope:SCOPE_SYS" in ins.ops


def is_global_inv_dev_insn(ins: Instruction) -> bool:
    return ins.op in ("global_inv", "buffer_inv") and "scope:SCOPE_DEV" in ins.ops


def waits_for_zero(ins: Instruction, kind: str) -> bool:
    if ins.op in (f"s_wait_{kind}cnt", f"s_wait_{kind}cnt_dscnt"):
        return re.fullmatch(r"(?:0x)?0+", ins.ops) is not None
    if ins.op == "s_waitcnt" and kind == "load":
        return bool(re.search(r"\bvmcnt\((?:0x)?0+\)", ins.ops) or ins.ops in ("0", "0x0"))
    return kind == "store" and ins.op == "s_waitcnt_vscnt" and ins.ops.split(",")[-1].strip() in ("0", "0x0")


def waits_for_zero_kmcnt(ins: Instruction) -> bool:
    if ins.op == "s_wait_kmcnt":
        return re.fullmatch(r"(?:0x)?0+", ins.ops) is not None
    if ins.op == "s_waitcnt":
        return bool(re.search(r"\blgkmcnt\((?:0x)?0+\)", ins.ops) or ins.ops in ("0", "0x0"))
    return False


def is_sys_store_32_insn(ins: Instruction) -> bool:
    return (
        ins.op.startswith(("global_store_", "flat_store_", "buffer_store_"))
        and ins.op.endswith(("_b32", "_dword"))
        and "scope:SCOPE_SYS" in ins.ops
    )


def is_sys_store_64_insn(ins: Instruction) -> bool:
    return (
        ins.op.startswith(("global_store_", "flat_store_", "buffer_store_"))
        and ins.op.endswith(("_b64", "_dwordx2"))
        and "scope:SCOPE_SYS" in ins.ops
    )


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k}")
        out[k] = v
    return out


def load_and_validate_isa_contracts(
    repo_root: Path | None,
    contracts_path: Path | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    if contracts_path is None:
        if repo_root is None:
            return None, ["verified_isa_contracts.json のパスを解決できません"]
        contracts_path = repo_root / DEFAULT_ISA_CONTRACTS_REL
    if not contracts_path.is_file():
        return None, [f"ISA 契約ファイルが見つかりません: {contracts_path}"]
    try:
        raw = contracts_path.read_bytes()
        doc = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_json_pairs,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return None, [f"ISA 契約 JSON の解析に失敗しました ({contracts_path}): {exc}"]

    if not isinstance(doc, dict):
        return None, [f"ISA 契約 JSON のルートがオブジェクトではありません: {contracts_path}"]
    if doc.get("schema_version") != 1:
        errors.append(
            f"ISA 契約 JSON の schema_version が不正です (expected=1, actual={doc.get('schema_version')!r})"
        )
    if doc.get("generated_by") != "shelf-mcu-cert codegen":
        errors.append(
            f"ISA 契約 JSON の generated_by が不正です: {doc.get('generated_by')!r}"
        )

    # 入力ハッシュだけでは規則本体や対象シンボルの書き換えを検出できない。
    if repo_root is None:
        return None, ["S4: 契約の照合にはソースルートが必要です"]
    sync_header = repo_root / "include/shelf/components/gpu_mcu/generated/verified_sync_ops.h"
    try:
        pinned = re.findall(rb"^// ISA contracts SHA-256: ([0-9a-f]{64})$", sync_header.read_bytes(), re.M)
    except OSError as exc:
        return None, [f"S4: 生成ヘッダの読み取りに失敗しました: {exc}"]
    if pinned != [hashlib.sha256(raw).hexdigest().encode()]:
        errors.append("S4: ISA 契約 JSON の全体 SHA-256 が生成ヘッダと一致しません")
    sources = doc.get("source_sha256")
    if not isinstance(sources, dict) or not sources:
        errors.append("ISA 契約 JSON の source_sha256 が欠損しています")
    else:
        for req_src in REQUIRED_CONTRACT_LEAN_SOURCES:
            if req_src not in sources:
                errors.append(f"ISA 契約 JSON の source_sha256 に必須 Lean ファイルがありません: {req_src}")
        expected_sources = {
            path.relative_to(repo_root).as_posix()
            for path in (repo_root / "formal/gpu_mcu").rglob("*.lean")
            if ".lake" not in path.parts and path.is_file()
        }
        if set(sources) != expected_sources:
            errors.append("S4: ISA 契約 JSON の Lean ソース一覧が一致しません")
        else:
            for rel, expected_digest in sources.items():
                if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
                    errors.append(f"ISA 契約 JSON の SHA-256 形式が不正です: {rel}")
                    continue
                src_path = repo_root / rel
                if not src_path.is_file():
                    errors.append(f"ISA 契約 JSON が参照する Lean ソースが見つかりません: {rel}")
                    continue
                actual_digest = hashlib.sha256(src_path.read_bytes()).hexdigest()
                if actual_digest != expected_digest:
                    errors.append(
                        f"ISA 契約 JSON が古い状態です (S4 鮮度不一致): {rel} "
                        f"(expected={expected_digest[:12]}, actual={actual_digest[:12]})"
                    )

    rules = doc.get("rules")
    if not isinstance(rules, list) or not rules:
        errors.append("ISA 契約 JSON の rules が空です")
        return None, errors
    by_id: dict[str, dict[str, Any]] = {}
    for entry in rules:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            errors.append("ISA 契約 JSON に不正な rule エントリがあります")
            continue
        rid = entry["id"]
        if rid in by_id:
            errors.append(f"ISA 契約 JSON の rule id が重複しています: {rid}")
            continue
        by_id[rid] = entry
    for req_id in REQUIRED_CONTRACT_RULE_IDS:
        if req_id not in by_id:
            errors.append(f"ISA 契約 JSON に必須ルール {req_id} がありません")

    s1 = by_id.get("S1", {})
    if s1.get("min_scope") != "SCOPE_SYS" or s1.get("forbid_unbounded_sys_poll_scc") is not True:
        errors.append("S1: SYSTEM スコープとポーリング監視が必須です")
    return (doc if not errors else None), errors


def contract_rule_by_id(contracts: dict[str, Any] | None, rule_id: str) -> dict[str, Any] | None:
    if not contracts:
        return None
    for entry in contracts.get("rules", []):
        if isinstance(entry, dict) and entry.get("id") == rule_id:
            return entry
    return None


def matches_symbol_patterns(func_name: str, patterns: list[str] | tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(func_name, pat) for pat in patterns)


def _path_has_wait_storecnt_before(
    blocks: list[list[Instruction]],
    preds: list[list[int]],
    bi: int,
    idx: int,
    *,
    require_wb_sys: bool = False,
) -> bool:
    # 直前のストアを越えて古い待機や書き戻しを流用しない。
    pending = [(bi, idx, False)]
    seen = set()
    while pending:
        block, end, waited = pending.pop()
        key = (block, end, waited)
        if key in seen:
            continue
        seen.add(key)
        for ins in reversed(blocks[block][:end]):
            if waits_for_zero(ins, "store"):
                if not require_wb_sys:
                    break
                waited = True
            elif is_global_wb_sys_insn(ins) and waited:
                break
            elif (ins.op.startswith(("global_store_", "flat_store_", "buffer_store_"))
                  or ins.op in BARRIER_OPS or ins.op in ("s_swappc_b64", "global_wb", "buffer_wb")):
                return False
        else:
            if block == 0 or not preds[block]:
                return False
            pending.extend((p, len(blocks[p]), waited) for p in preds[block])
    return True


def _next_aql_stores(
    blocks: list[list[Instruction]], succs: list[list[int]], bi: int, idx: int,
):
    """各分岐で次のストアまで追い、DW0 に続く write_index 候補を返す。"""
    pending = [(bi, idx + 1)]
    seen = set()
    while pending:
        block, start = pending.pop()
        if (block, start) in seen:
            continue
        seen.add((block, start))
        for pos in range(start, len(blocks[block])):
            ins = blocks[block][pos]
            if ins.op in BARRIER_OPS or ins.op in ("s_swappc_b64", "s_endpgm"):
                break
            if ins.op.startswith(("global_store_", "flat_store_", "buffer_store_")):
                if ins.op.endswith(("_b64", "_dwordx2")) and "offset:" not in ins.ops:
                    yield block, pos
                break
        else:
            pending.extend((v, 0) for v in succs[block])


def check_aql_producer_isa(
    func_name: str,
    blocks: list[list[Instruction]],
    succs: list[list[int]],
    preds: list[list[int]],
    reachable: set[int],
    rule: dict[str, Any],
) -> list[str]:
    patterns = rule.get("symbol_patterns", [])
    if not patterns or not matches_symbol_patterns(func_name, patterns):
        return []
    failures: list[str] = []
    wb_sys_count = sum(
        1 for bi in reachable for ins in blocks[bi] if is_global_wb_sys_insn(ins)
    )
    inv_sys_count = sum(
        1 for bi in reachable for ins in blocks[bi] if is_global_inv_sys_insn(ins)
    )
    min_wb = int(rule.get("min_global_wb_sys", 1))
    min_inv = int(rule.get("min_global_inv_sys", 1))
    if wb_sys_count < min_wb:
        failures.append(
            f"{func_name}: [S2] aql_producer に global_wb scope:SCOPE_SYS が不足しています "
            f"(count={wb_sys_count} < {min_wb})"
        )
    if inv_sys_count < min_inv:
        failures.append(
            f"{func_name}: [S2] aql_producer に global_inv scope:SCOPE_SYS が不足しています "
            f"(count={inv_sys_count} < {min_inv})"
        )

    require_wait_64 = bool(rule.get("require_wait_storecnt_before_64b_sys_store", True))
    require_wb_dw0 = bool(rule.get("require_sys_wb_before_dw0_store", True))
    verified_dw0_stores = 0
    if rule.get("require_s_dcache_inv_with_kmcnt") and not any(
        ins.op == "s_dcache_inv" for bi in reachable for ins in blocks[bi]
    ):
        failures.append(f"{func_name}: [S2] s_dcache_inv がありません")

    for bi in sorted(reachable):
        blk = blocks[bi]
        for idx, ins in enumerate(blk):
            if not ins.op.startswith(("global_store_", "flat_store_", "buffer_store_")):
                continue
            if ins.op.endswith(("_b64", "_dwordx2")) and (
                "scope:" in ins.ops or (ins.op.startswith("global_store_") and "offset:" not in ins.ops)
            ):
                if not is_sys_store_64_insn(ins):
                    failures.append(f"{func_name}: [S2] 64-bit write_index/Doorbell の SCOPE_SYS 降格 "
                                    f"(pc=0x{ins.pc:x})")
                if require_wait_64 and not _path_has_wait_storecnt_before(blocks, preds, bi, idx):
                    failures.append(
                        f"{func_name}: [S2] 64-bit SCOPE_SYS ストア (write_index/Doorbell) 前に "
                        f"s_wait_storecnt 0x0 が支配していません (pc=0x{ins.pc:x})"
                    )
            # global のオフセットなし 32-bit 公開と次の 64-bit 公開を対で識別する。
            # INVALID の直後には本文のストアがあり、制御状態のオフセット付き
            # ストアや同一 GPU 内の flat_store による done 通知も区別する。
            if not (ins.op.startswith("global_store_") and ins.op.endswith(("_b32", "_dword"))
                    and "offset:" not in ins.ops):
                continue
            if not is_sys_store_32_insn(ins):
                failures.append(f"{func_name}: [S2] DW0 の SCOPE_SYS 降格 (pc=0x{ins.pc:x})")
            for nb, ni in _next_aql_stores(blocks, succs, bi, idx):
                widx = blocks[nb][ni]
                if not is_sys_store_32_insn(ins) or not _path_has_wait_storecnt_before(
                    blocks, preds, bi, idx, require_wb_sys=True
                ):
                    failures.append(f"{func_name}: [S2] DW0 公開前の global_wb scope:SCOPE_SYS + "
                                    f"s_wait_storecnt 0x0 または SYSTEM 公開が欠落 (pc=0x{ins.pc:x})")
                elif not is_sys_store_64_insn(widx) or not _path_has_wait_storecnt_before(
                    blocks, preds, nb, ni, require_wb_sys=True
                ):
                    failures.append(f"{func_name}: [S2] write_index の SYSTEM Release が欠落 "
                                    f"(pc=0x{widx.pc:x})")
                else:
                    verified_dw0_stores += 1

    if require_wb_dw0 and verified_dw0_stores == 0:
        failures.append(
            f"{func_name}: [S2] global_wb scope:SCOPE_SYS + s_wait_storecnt 0x0 に支配された "
            f"32-bit DW0 SCOPE_SYS ストアが存在しません"
        )
    return failures


def check_scalar_cache_inv_isa(
    func_name: str,
    blocks: list[list[Instruction]],
    succs: list[list[int]],
    reachable: set[int],
) -> list[str]:
    failures: list[str] = []
    reported_pcs: set[int] = set()
    for bi in sorted(reachable):
        blk = blocks[bi]
        for idx, ins in enumerate(blk):
            if ins.op != "s_dcache_inv":
                continue
            q: deque[tuple[int, int]] = deque([(bi, idx + 1)])
            seen: set[tuple[int, int]] = set()
            while q:
                cur_bi, offset = q.popleft()
                if (cur_bi, offset) in seen:
                    continue
                seen.add((cur_bi, offset))
                resolved = False
                for nxt in blocks[cur_bi][offset:]:
                    if waits_for_zero_kmcnt(nxt):
                        resolved = True
                        break
                    if nxt.op.startswith(("s_load_", "s_buffer_load_")):
                        if ins.pc not in reported_pcs:
                            reported_pcs.add(ins.pc)
                            failures.append(
                                f"{func_name}: [S3] s_dcache_inv (pc=0x{ins.pc:x}) 後に "
                                f"s_wait_kmcnt 0x0 なしで {nxt.op} (pc=0x{nxt.pc:x}) を実行しています"
                            )
                        resolved = True
                        break
                    if nxt.op in ("s_endpgm", "s_barrier_signal", "s_barrier_wait", "s_barrier",
                                  "s_swappc_b64", "s_setpc_b64", "s_dcache_inv"):
                        if ins.pc not in reported_pcs:
                            reported_pcs.add(ins.pc)
                            failures.append(
                                f"{func_name}: [S3] s_dcache_inv (pc=0x{ins.pc:x}) 後に "
                                f"s_wait_kmcnt 0x0 が欠落しています ({nxt.op} @ pc=0x{nxt.pc:x})"
                            )
                        resolved = True
                        break
                if not resolved:
                    last = blocks[cur_bi][-1]
                    expected = 2 if last.op.startswith("s_cbranch_") else 1
                    if len(succs[cur_bi]) < expected:
                        if ins.pc not in reported_pcs:
                            reported_pcs.add(ins.pc)
                            failures.append(
                                f"{func_name}: [S3] s_dcache_inv (pc=0x{ins.pc:x}) 後に "
                                f"s_wait_kmcnt 0x0 が到達せずに終了しています"
                            )
                    else:
                        for v in succs[cur_bi]:
                            if v in reachable:
                                q.append((v, 0))
    return failures


def check_scope_waits(
    func_name: str, blocks: list[list[Instruction]], succs: list[list[int]], reachable: set[int]
) -> list[str]:
    failures: list[str] = []
    pending_entries: set[int] = set()
    queue = deque((bi, False) for bi in reachable)
    while queue:
        bi, pending_load = queue.popleft()
        pending_wb = None
        for ins in blocks[bi]:
            if pending_wb is not None:
                if waits_for_zero(ins, "store"):
                    pending_wb = None
                elif ins.op.startswith(("global_", "flat_", "buffer_", "s_barrier")):
                    failures.append(f"{func_name}: SYS 書き戻し後の storecnt 待機がありません (pc=0x{pending_wb:x})")
                    pending_wb = None
            if is_global_wb_sys_insn(ins):
                pending_wb = ins.pc
            if is_sys_load_insn(ins):
                pending_load = True
            elif pending_load and waits_for_zero(ins, "load"):
                pending_load = False
            elif pending_load and is_global_inv_sys_insn(ins):
                failures.append(f"{func_name}: SYS 読み取り後の loadcnt 待機がありません (pc=0x{ins.pc:x})")
                pending_load = False
        if pending_wb is not None:
            failures.append(f"{func_name}: SYS 書き戻し後の storecnt 待機がありません (pc=0x{pending_wb:x})")
        if pending_load:
            for v in succs[bi]:
                if v not in pending_entries:
                    pending_entries.add(v)
                    queue.append((v, True))
    return list(dict.fromkeys(failures))


def reaches_sys_payload_load(
    blocks: list[list[Instruction]], succs: list[list[int]], start: int, index: int
) -> bool:
    queue = deque([(start, index + 1)])
    seen = set()
    while queue:
        bi, offset = queue.popleft()
        if (bi, offset) in seen:
            continue
        seen.add((bi, offset))
        for ins in blocks[bi][offset:]:
            if is_sys_load_insn(ins) and ins.op.endswith(("_b128", "_dwordx4")):
                return True
            if ins.op in ("s_barrier_signal", "s_endpgm") or is_global_inv_sys_insn(ins):
                break
        else:
            queue.extend((v, 0) for v in succs[bi])
    return False


def reaches_flag_store(
    blocks: list[list[Instruction]], succs: list[list[int]], start: int, index: int
) -> bool:
    queue = deque([(start, index + 1)])
    seen = set()
    while queue:
        bi, offset = queue.popleft()
        if (bi, offset) in seen:
            continue
        seen.add((bi, offset))
        for ins in blocks[bi][offset:]:
            if is_sys_flag_store_insn(ins):
                return True
            if (is_sys_load_insn(ins) or is_global_inv_dev_insn(ins)
                    or ("_store_" in ins.op and "scope:SCOPE_DEV" in ins.ops)
                    or "_atomic_" in ins.op or ins.op in ("s_barrier_signal", "s_endpgm")):
                break
        else:
            queue.extend((v, 0) for v in succs[bi])
    return False


def has_unflushed_payload(
    blocks: list[list[Instruction]], preds: list[list[int]], start: int, index: int, sys_only: bool
) -> bool:
    queue = deque([(start, index)])
    seen = set()
    while queue:
        bi, end = queue.popleft()
        if (bi, end) in seen:
            continue
        seen.add((bi, end))
        for ins in reversed(blocks[bi][:end]):
            if is_global_wb_sys_insn(ins) or ins.op == "s_barrier_wait":
                break
            if is_payload_store(ins) and (not sys_only or "scope:SCOPE_SYS" in ins.ops):
                return True
        else:
            queue.extend((v, len(blocks[v])) for v in preds[bi])
    return False


def check_p2p_memory_scope_isa(
    func_name: str,
    blocks: list[list[Instruction]],
    succs: list[list[int]],
    reachable: set[int],
    sccs: list[list[int]],
    label: str = "",
    s1_rule: dict[str, Any] | None = None,
) -> list[str]:
    violations: list[str] = []
    seen_pcs: set[int] = set()

    preds: list[list[int]] = [[] for _ in blocks]
    violations.extend(check_scope_waits(func_name, blocks, succs, reachable))
    guarded = bool(s1_rule and s1_rule.get("forbid_unbounded_sys_poll_scc")
                   and matches_symbol_patterns(func_name, s1_rule.get("symbol_patterns", []))
                   and "mistral5" not in func_name and "megakernel" not in func_name)
    signal_only = "tp_hier_signal_done_kernel" in func_name
    has_poll = False
    if guarded:
        live = [ins for bi in reachable for ins in blocks[bi]]
        if "tp_hier_wait_done_kernel" not in func_name and not any(is_sys_store_32_insn(i) for i in live):
            violations.append(f"{func_name}: [S1] SYSTEM フラグ公開がありません")
        if any(token in func_name for token in ("tp_graph_barrier_kernel", "tp_hier_wait_done_kernel",
                                                  "tp_hier_signal_done_kernel")):
            for ins in live:
                if ins.op.startswith(("global_load_", "global_store_", "flat_load_", "flat_store_")) and (
                    "scope:SCOPE_SYS" not in ins.ops
                ):
                    violations.append(f"{func_name}: [S1] 同期スロットの SYSTEM スコープ欠落 (pc=0x{ins.pc:x})")
        if signal_only and not any(is_global_wb_sys_insn(i) for i in live):
            violations.append(f"{func_name}: [S1] 完了通知の global_wb scope:SCOPE_SYS がありません")
        if not signal_only and not any(i.op == "s_barrier_wait" for i in live) and not any(
            tok in func_name for tok in ("tp_graph_barrier_kernel", "tp_hier_wait_done_kernel")
        ):
            violations.append(f"{func_name}: [S1] CTA バリアがありません")
    for u in reachable:
        for v in succs[u]:
            if v in reachable:
                preds[v].append(u)

    for comp in sccs:
        cset = set(comp)
        has_cycle = len(comp) > 1 or any(v in succs[v] for v in comp)
        if not has_cycle:
            continue
        has_sys_load = any(
            is_sys_load_insn(ins) for b in comp for ins in blocks[b]
        )
        has_dev_load = any(
            is_dev_load_insn(ins) for b in comp for ins in blocks[b]
        )
        if guarded and any(i.op == "s_sleep" for b in comp for i in blocks[b]):
            has_poll = True
            loop = [i for b in comp for i in blocks[b]]
            if (sum(is_sys_load_insn(i) and i.op.endswith(("_b32", "_dword")) for i in loop) < 2
                    or sum(is_global_inv_sys_insn(i) for i in loop) < 2):
                violations.append(f"{func_name}: [S1] 待機ループに世代とアボートの SYSTEM Acquire が不足しています")
            if has_dev_load and "persistent_daemon" not in func_name:
                violations.append(f"{func_name}: [S1] P2P 待機ループに SCOPE_DEV 読み取りがあります")
        if not has_sys_load or has_dev_load:
            continue

        exit_seeds: list[tuple[int, int]] = []
        for u in comp:
            exits = [w for w in succs[u] if w not in cset and w in reachable]
            if not exits:
                continue
            last_sys_idx = -1
            for idx, ins in enumerate(blocks[u]):
                if is_sys_load_insn(ins):
                    last_sys_idx = idx
            saw_sys_inv_in_u = False
            if last_sys_idx >= 0:
                for ins in blocks[u][last_sys_idx + 1 :]:
                    if is_global_inv_sys_insn(ins):
                        saw_sys_inv_in_u = True
                        break
                    if is_global_inv_dev_insn(ins) and ins.pc not in seen_pcs:
                        seen_pcs.add(ins.pc)
                        violations.append(
                            f"{func_name}: SCOPE_SYS ポーリング後に global_inv scope:SCOPE_DEV "
                            f"への降格を検出 (pc=0x{ins.pc:x})"
                        )
                        saw_sys_inv_in_u = True
                        break
            if not saw_sys_inv_in_u:
                for w in exits:
                    exit_seeds.append((w, 0))

        visited_states: set[tuple[int, int]] = set()
        q: deque[tuple[int, int, int]] = deque(
            (w, bar_crossed, 0) for w, bar_crossed in exit_seeds
        )
        while q:
            u, bar_crossed, depth = q.popleft()
            if depth > 8 or (u, bar_crossed) in visited_states:
                continue
            visited_states.add((u, bar_crossed))
            stop_path = False
            cur_bar = bar_crossed
            for ins in blocks[u]:
                if is_global_inv_sys_insn(ins):
                    stop_path = True
                    break
                if is_sys_load_insn(ins) and ins.op.endswith(("_b128", "_dwordx4")):
                    stop_path = True
                    break
                if is_global_inv_dev_insn(ins):
                    if ins.pc not in seen_pcs:
                        seen_pcs.add(ins.pc)
                        violations.append(
                            f"{func_name}: SCOPE_SYS ポーリング後に global_inv scope:SCOPE_DEV "
                            f"への降格を検出 (pc=0x{ins.pc:x})"
                        )
                    stop_path = True
                    break
                if ins.op == "s_barrier_wait":
                    cur_bar += 1
                    if cur_bar > 1:
                        stop_path = True
                        break
                if ins.op == "s_endpgm":
                    stop_path = True
                    break
            if not stop_path:
                for v in succs[u]:
                    if v in reachable and v not in cset:
                        q.append((v, cur_bar, depth + 1))

    if guarded and not signal_only and not has_poll:
        violations.append(f"{func_name}: [S1] 監視付き待機ループがありません")
    is_pure_p2p_sys = (
        "mistral5_p2p_" in func_name
        or any(label.endswith(p) for p in PURE_P2P_SYS_LABELS)
        or any(tok in func_name for tok in PURE_P2P_SYS_FUNC_TOKENS)
    )
    if any(token in func_name for token in (
        "tp_add_peers_", "tp_hier_gather4_u4_kernel", "tp_hier_copy_u4_kernel",
        "tp_hier_sum_quarter_bcast3_kernel", "tp_hier_wait_done_kernel",
        *PURE_P2P_SYS_FUNC_TOKENS,
    )) and not any(is_global_inv_sys_insn(ins) for bi in reachable for ins in blocks[bi]):
        violations.append(f"{func_name}: P2P 受信カーネルに global_inv scope:SCOPE_SYS が存在しません")

    if is_pure_p2p_sys or "tp_combine" in label:
        for bi in reachable:
            device_atomic = False
            for ins in blocks[bi]:
                if "_atomic_" in ins.op:
                    device_atomic = "scope:SCOPE_DEV" in ins.ops
                if is_global_inv_dev_insn(ins) and device_atomic and not is_pure_p2p_sys:
                    device_atomic = False
                    continue
                if is_global_inv_dev_insn(ins) and ins.pc not in seen_pcs:
                    seen_pcs.add(ins.pc)
                    violations.append(
                        f"{func_name}: P2P 専用カーネル内で global_inv scope:SCOPE_DEV "
                        f"への降格を検出 (pc=0x{ins.pc:x})"
                    )

    if "shelf_gpu_mcu_p2p_persistent_daemon" in func_name:
        for bi in reachable:
            for i, ins in enumerate(blocks[bi]):
                if not is_global_inv_dev_insn(ins):
                    continue
                if reaches_sys_payload_load(blocks, succs, bi, i):
                    violations.append(f"{func_name}: P2P 読み取り前の SCOPE_DEV 降格 (pc=0x{ins.pc:x})")

    if any(tok in func_name for tok in PURE_P2P_PUSH_FUNC_TOKENS) or re.search(
        r"exl3_mul24_prefill_8a8_rb32_gemmd_kernelI(?:L[ij]\d+E){4}Lb1E", func_name
    ):
        has_wb_sys = any(
            is_global_wb_sys_insn(ins) for bi in reachable for ins in blocks[bi]
        )
        if not has_wb_sys:
            violations.append(
                f"{func_name}: P2P 送信カーネルに global_wb scope:SCOPE_SYS が存在しません"
            )

    s1_dedicated_p2p = bool(
        s1_rule
        and "megakernel" not in func_name
        and matches_symbol_patterns(func_name, s1_rule.get("symbol_patterns", []))
    )
    if not (
        is_pure_p2p_sys or s1_dedicated_p2p or "p2p_allreduce_mcu" in label or "tp_combine" in label
        or "shelf_gpu_mcu_p2p_" in func_name
    ):
        return violations

    for bi in reachable:
        for ii, ins in enumerate(blocks[bi]):
            if ins.op != "s_barrier_signal":
                continue
            if not reaches_flag_store(blocks, succs, bi, ii):
                continue
            if has_unflushed_payload(blocks, preds, bi, ii, func_name.startswith("shelf_gpu_mcu_p2p_")):
                violations.append(
                    f"{func_name}: P2P フラグ公開バリア前に global_wb scope:SCOPE_SYS "
                    f"が欠落しています (barrier_pc=0x{ins.pc:x})"
                )

    return violations


def analyze_function_isa(
    func_name: str,
    insns: list[Instruction],
    labels: dict[str, int],
    is_kernel: bool = True,
    label: str = "",
    contracts: dict[str, Any] | None = None,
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

    s1_rule = contract_rule_by_id(contracts, "S1")
    s2_rule = contract_rule_by_id(contracts, "S2")
    s3_rule = contract_rule_by_id(contracts, "S3")

    violations.extend(
        check_p2p_memory_scope_isa(
            func_name, blocks, succs, reachable, sccs, label=label, s1_rule=s1_rule
        )
    )

    if s2_rule is not None:
        preds: list[list[int]] = [[] for _ in blocks]
        for u in reachable:
            for v in succs[u]:
                if v in reachable:
                    preds[v].append(u)
        violations.extend(
            check_aql_producer_isa(func_name, blocks, succs, preds, reachable, s2_rule)
        )

    if s3_rule is None or bool(s3_rule.get("require_kmcnt_zero_after_s_dcache_inv_before_s_load", True)):
        violations.extend(
            check_scalar_cache_inv_isa(func_name, blocks, succs, reachable)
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
    contracts: dict[str, Any] | None = None,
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
    target = re.search(r"(?m)^amdhsa\.target:\s+.*?-(gfx\w+)", r_notes.stdout)
    if not target or target[1] != arch.name:
        return [f"{label}: HSACO の対象が {arch.name} と一致しません"], stats
    kernels, err = parse_amdhsa_kernels_notes(r_notes.stdout)
    if kernels is None:
        return [f"{label}: {err}"], stats

    kernel_names = {k.name for k in kernels}
    stats["kernels"] = len(kernels)
    stats["fsm"] = int("shelf_gpu_mcu_fsm_kernel" in kernel_names)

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
    missing = kernel_names - {name for name, (insns, _) in funcs.items() if insns}
    if not kernels or not funcs or missing:
        failures.append(f"{label}: カーネルの逆アセンブルが不完全です ({sorted(missing)})")
    for fn_name, (insns, lbls) in funcs.items():
        isa_viols, b_cnt, l_cnt = analyze_function_isa(
            fn_name,
            insns,
            lbls,
            is_kernel=(fn_name in kernel_names),
            label=label,
            contracts=contracts,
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


def collect_hip_objects(
    compile_db: list[dict[str, Any]], build_dir: Path
) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]], list[str]]:
    targets = {rel: set() for rel in COOP_ELF_SOURCES + P2P_ELF_SOURCES}
    failures: list[str] = []
    for entry in compile_db:
        src = str(entry.get("file", "")).replace("\\", "/")
        for rel, paths in targets.items():
            if src != rel and not src.endswith("/" + rel):
                continue
            obj = resolve_object_path(entry, build_dir)
            if obj is None:
                failures.append(f"{rel}: オブジェクトの出力先が不明です")
            else:
                paths.add(obj)
    for rel, paths in targets.items():
        if not paths:
            failures.append(f"{rel}: compile_commands.json に検査対象がありません")
    coop = [(rel, obj) for rel in COOP_ELF_SOURCES for obj in sorted(targets[rel])]
    p2p = [(rel, obj) for rel in P2P_ELF_SOURCES for obj in sorted(targets[rel])]
    return coop, p2p, failures


def inspect_hip_object(
    obj_path: Path,
    label: str,
    arch: ArchProfile,
    tools: dict[str, str],
    mcu_vgpr: int,
    mcu_lds_bytes: int,
    verbose: bool = False,
    contracts: dict[str, Any] | None = None,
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
            return [f"{label}: .hip_fatbin の抽出失敗: {r1.stderr.strip()}"], stats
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
            contracts=contracts,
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
    src_group.add_argument(
        "--check-source-only",
        action="store_true",
        help="ソースコードのメモリスコープ定数混用検査のみ実行",
    )
    ap.add_argument("--source-root", type=Path, default=None, help="ソース検査対象のリポジトリルート")
    ap.add_argument("--contracts-file", type=Path, default=None, help="Lean 生成 verified_isa_contracts.json のパス")
    ap.add_argument("--arch", choices=sorted(ARCH_PROFILES), default="gfx1201")
    ap.add_argument("--rocm-root", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    source_root = args.source_root
    if source_root is None:
        default_root = Path(__file__).resolve().parents[1]
        if (default_root / "src").is_dir():
            source_root = default_root

    contracts, contract_errors = load_and_validate_isa_contracts(
        source_root, args.contracts_file
    )

    if args.check_source_only:
        if source_root is None or not source_root.is_dir():
            print("FAIL: --source-root が有効なディレクトリではありません", file=sys.stderr)
            return 1
        src_viols = check_source_memory_scope_hygiene(source_root)
        src_viols.extend(contract_errors)
        if src_viols:
            for v in src_viols:
                print(f"FAIL: {v}", file=sys.stderr)
            return 1
        print(f"Source memory-scope hygiene & ISA contracts ({source_root}): OK")
        return 0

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
        p2p_targets: list[tuple[str, Path]] = []
        failures: list[str] = list(contract_errors)
        if args.binary is not None:
            if not args.binary.is_file():
                print(f"FAIL: 実行ファイルが存在しません: {args.binary}", file=sys.stderr)
                return 1
            labeled_hsacos = extract_embedded_hsacos_from_binary(args.binary, Path(bin_tmp))
            if not labeled_hsacos:
                print(f"FAIL: {args.binary} に埋込 GPU-MCU HSACO が見つかりません", file=sys.stderr)
                return 1
        else:
            if source_root is None:
                print("FAIL: ソースルートを指定してください", file=sys.stderr)
                return 1
            failures.extend(check_source_memory_scope_hygiene(source_root))
            hsacos = collect_hsaco_paths(args.build_dir)
            if not hsacos:
                print(f"FAIL: {args.build_dir} に GPU-MCU HSACO が見つかりません", file=sys.stderr)
                return 1
            for required in ("gpu_mcu_micro_fsm.elf.hsaco", "gpu_mcu_p2p_allreduce_mcu.elf.hsaco"):
                if not any(h.name == required for h in hsacos):
                    failures.append(f"{required}: 検査対象の HSACO がありません")
            labeled_hsacos = [(h.name, h) for h in hsacos]
            db_path = args.build_dir / "compile_commands.json"
            if not db_path.is_file():
                print(f"FAIL: {db_path} がありません", file=sys.stderr)
                return 1
            compile_db = json.loads(db_path.read_text(encoding="utf-8"))
            coop_targets, p2p_targets, errors = collect_hip_objects(compile_db, args.build_dir)
            failures.extend(errors)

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

        total_fsm = 0
        total_kernels = 0
        total_barriers = 0
        total_loops = 0
        total_hsacos = 0
        total_coop_objs = 0
        total_p2p_objs = 0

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
                        contracts,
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
                        contracts,
                    )
                )
            for rel, obj in p2p_targets:
                total_p2p_objs += 1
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
                        contracts,
                    )
                )
            for fut in futs:
                f_list, st = fut.result()
                failures.extend(f_list)
                total_fsm += st.get("fsm", 0)
                total_kernels += st["kernels"]
                total_barriers += st["barriers"]
                total_loops += st["loops"]

        if not total_fsm:
            failures.append("[S2] 検査対象に shelf_gpu_mcu_fsm_kernel がありません")
        if failures:
            for f in failures:
                print(f"FAIL: {f}", file=sys.stderr)
            return 1

        print(
            f"MCU HSACO / coop+P2P ELF static safety ({arch.name}): OK "
            f"(hsacos={total_hsacos}, coop_objs={total_coop_objs}, p2p_objs={total_p2p_objs}, "
            f"kernels={total_kernels}, barriers={total_barriers}, loops={total_loops})"
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
