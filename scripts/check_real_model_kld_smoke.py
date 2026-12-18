#!/usr/bin/env python3
"""実モデル同一入力 KLD / ロジットパリティスモーク自動ゲート。

追加の C++/HIP 変更なしで既存の `shelf-bench quality`（`PSQUAL01` 全語彙 FP32 ロジットダンプ）
および `shelf-compute`（`--dump-logits` / `GENERATED_IDS` / 終了時プールリーク検査）を活用し、
同一モデル・同一入力プロンプトに対する基準モード（ref）と検査対象モード（cand）の
ロジット・確率分布・出力トークン ID・資源リークを自動計測して合否判定する。

対象バグ系統（`[A-422/438/447]`）:
- 合成小モデル単体テストを全通過したにもかかわらず、実モデル `Qwen4-35B-A3B`
  （256 エキスパート MoE + FWHT128 動的 INT8）で `KLD = 0.029..0.037` / `max_abs = 0.827..1.444` /
  Top-1 反転を起こした 1-ULP 増幅バグを Hop-1 段階から確実に RED で検知する。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PSQUAL_MAGIC = b"PSQUAL01"
PSQUAL_VERSION = 1
PSQUAL_HEADER_STRUCT = struct.Struct("<8sIIQII")
PSQUAL_ROW_HEADER_STRUCT = struct.Struct("<iI")

PSKLDTOK_MAGIC = b"PSKLDTOK"
PSKLDTOK_VERSION = 1
PSKLDTOK_HEADER_STRUCT = struct.Struct("<8sIQ")

DEFAULT_SMOKE_PROMPT = (
    "Explain the mathematical relationship between discrete Walsh-Hadamard "
    "transforms, dynamic INT8 activation quantization error amplification in "
    "mixture-of-experts layers, and KL divergence on full-vocabulary logits. "
    "Then provide a concise C++ function computing log-sum-exp in float64 "
    "without overflow, followed by a brief Japanese summary of why verifying "
    "both top-1 agreement and full-distribution KLD matters for speculative decoding."
)

_POOL_LEAK_RE = re.compile(
    r"pool leak after generation:\s*kv_pages=(\d+)\s+seq_slots=(\d+)\s+gdn_slots=(\d+)"
)
_MULTI_TURN_LEAK_RE = re.compile(
    r"resource leak detected:\s*kv_used_pages=(\d+)\s+seq_slots=(\d+)"
)
_GENERATED_IDS_RE = re.compile(r"^GENERATED_IDS=(.*)$", re.M)
_MODEL_VOCAB_RE = re.compile(r"^QUALITY_VOCAB=(\d+)$", re.M)


@dataclasses.dataclass(frozen=True)
class GateThresholds:
    """KLD / ロジットパリティ合否しきい値。"""

    profile: str
    max_mean_kld: float
    max_single_kld: float
    max_flip_rate: float
    max_abs_logit_diff: float
    max_mean_rel_l2: float
    min_token_match_len: int = 0
    min_token_match_ratio: float = 0.0
    require_zero_leak: bool = True


PROFILES: dict[str, GateThresholds] = {
    "bit-exact": GateThresholds(
        profile="bit-exact",
        max_mean_kld=0.0,
        max_single_kld=0.0,
        max_flip_rate=0.0,
        max_abs_logit_diff=0.0,
        max_mean_rel_l2=0.0,
        min_token_match_len=0,
        min_token_match_ratio=1.0,
        require_zero_leak=True,
    ),
    "mcu-parity": GateThresholds(
        profile="mcu-parity",
        max_mean_kld=0.005,
        max_single_kld=0.015,
        max_flip_rate=0.02,
        max_abs_logit_diff=0.50,
        max_mean_rel_l2=0.02,
        min_token_match_len=0,
        min_token_match_ratio=0.0,
        require_zero_leak=True,
    ),
}


@dataclasses.dataclass(frozen=True)
class LeakStatus:
    """終了時の KV / Sequence / GDN リソースリーク状態。"""

    kv_pages: int = 0
    seq_slots: int = 0
    gdn_slots: int = 0
    release_failed: bool = False
    detail: str = ""

    @property
    def clean(self) -> bool:
        return (
            self.kv_pages == 0
            and self.seq_slots == 0
            and self.gdn_slots == 0
            and not self.release_failed
        )

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.kv_pages, self.seq_slots, self.gdn_slots)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kv_pages": self.kv_pages,
            "seq_slots": self.seq_slots,
            "gdn_slots": self.gdn_slots,
            "release_failed": self.release_failed,
            "clean": self.clean,
            "detail": self.detail,
        }


@dataclasses.dataclass(frozen=True)
class LogitDump:
    """`PSQUAL01` または生 FP32 ロジットダンプの読み込み結果。"""

    logits: np.ndarray  # shape [positions, vocab], float32
    targets: tuple[int, ...] = ()
    positions: tuple[int, ...] = ()
    kv_dtype: int = 0
    score_start: int = 0


@dataclasses.dataclass(frozen=True)
class LogitComparisonMetrics:
    """全語彙 FP64 log-softmax による KLD / ロジットパリティ集計値。"""

    shape_ok: bool
    ref_shape: tuple[int, ...]
    cand_shape: tuple[int, ...]
    positions: int
    vocab: int
    ref_nonfinite: int
    cand_nonfinite: int
    mean_kld: float | None
    max_kld: float | None
    p95_kld: float | None
    top1_flips: int | None
    top1_match_rate: float | None
    top1_flip_rate: float | None
    max_abs_logit_diff: float | None
    mean_rel_l2: float | None
    argmax_prefix_match_len: int | None
    token_id_match_len: int | None
    token_id_total: int | None
    token_id_exact: bool | None
    numerical_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_ok": self.shape_ok,
            "ref_shape": list(self.ref_shape),
            "cand_shape": list(self.cand_shape),
            "positions": self.positions,
            "vocab": self.vocab,
            "ref_nonfinite": self.ref_nonfinite,
            "cand_nonfinite": self.cand_nonfinite,
            "mean_kld": self.mean_kld,
            "max_kld": self.max_kld,
            "p95_kld": self.p95_kld,
            "top1_flips": self.top1_flips,
            "top1_match_rate": self.top1_match_rate,
            "top1_flip_rate": self.top1_flip_rate,
            "max_abs_logit_diff": self.max_abs_logit_diff,
            "mean_rel_l2": self.mean_rel_l2,
            "argmax_prefix_match_len": self.argmax_prefix_match_len,
            "token_id_match_len": self.token_id_match_len,
            "token_id_total": self.token_id_total,
            "token_id_exact": self.token_id_exact,
            "numerical_error": self.numerical_error,
        }


@dataclasses.dataclass(frozen=True)
class GateVerdict:
    """自動ゲートの合否判定結果。"""

    passed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "reasons": list(self.reasons)}


def decode_bf16_u16(raw_u16: np.ndarray) -> np.ndarray:
    """IEEE bfloat16 (`uint16` 生ビット表現) を `float32` 配列へ無損失変換する。"""
    u16 = np.asarray(raw_u16, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def encode_f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """`float32` 配列を round-to-nearest-even で bfloat16 (`uint16`) へ変換する。"""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = np.isnan(f32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def write_pskldtok(path: Path, token_ids: Sequence[int]) -> None:
    """`shelf-bench quality` / `shelf-compute` 用の `PSKLDTOK` バイナリを書き出す。"""
    ids = [int(t) for t in token_ids]
    if not ids:
        raise ValueError("token_ids must not be empty")
    header = PSKLDTOK_HEADER_STRUCT.pack(PSKLDTOK_MAGIC, PSKLDTOK_VERSION, len(ids))
    body = struct.pack(f"<{len(ids)}i", *ids)
    path.write_bytes(header + body)


def read_pskldtok(path: Path) -> list[int]:
    """`PSKLDTOK` バイナリを読み込む。"""
    raw = path.read_bytes()
    if len(raw) < PSKLDTOK_HEADER_STRUCT.size:
        raise ValueError(f"PSKLDTOK header too short: {path}")
    magic, version, count = PSKLDTOK_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != PSKLDTOK_MAGIC or version != PSKLDTOK_VERSION:
        raise ValueError(f"Invalid PSKLDTOK header in {path}: magic={magic!r} version={version}")
    expected_bytes = PSKLDTOK_HEADER_STRUCT.size + count * 4
    if len(raw) != expected_bytes:
        raise ValueError(f"PSKLDTOK size mismatch in {path}: got {len(raw)}, expected {expected_bytes}")
    if count == 0:
        return []
    return list(struct.unpack_from(f"<{count}i", raw, PSKLDTOK_HEADER_STRUCT.size))


def write_psqual01(
    path: Path,
    logits: np.ndarray,
    targets: Sequence[int] | None = None,
    positions: Sequence[int] | None = None,
    kv_dtype: int = 0,
    score_start: int = 1,
) -> None:
    """`PSQUAL01` 形式のロジットダンプを書き出す（単体テスト・フィクスチャ生成兼用）。"""
    mat = np.asarray(logits, dtype="<f4")
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D logits matrix, got {mat.shape}")
    rows, vocab = mat.shape
    t_list = list(targets) if targets is not None else [0] * rows
    p_list = list(positions) if positions is not None else [score_start + i for i in range(rows)]
    if len(t_list) != rows or len(p_list) != rows:
        raise ValueError("targets/positions length must match logits rows")
    with path.open("wb") as f:
        f.write(PSQUAL_HEADER_STRUCT.pack(PSQUAL_MAGIC, PSQUAL_VERSION, vocab, rows, kv_dtype, score_start))
        for i in range(rows):
            f.write(PSQUAL_ROW_HEADER_STRUCT.pack(int(t_list[i]), int(p_list[i])))
            f.write(mat[i].tobytes())


def parse_psqual01(path: Path) -> LogitDump:
    """`shelf-bench quality --dump` が出力した `PSQUAL01` バイナリを読み込む。"""
    file_size = path.stat().st_size
    if file_size < PSQUAL_HEADER_STRUCT.size:
        raise ValueError(f"PSQUAL01 file too small: {path} ({file_size} B)")
    with path.open("rb") as f:
        magic, version, vocab, rows, kv_dtype, score_start = PSQUAL_HEADER_STRUCT.unpack(
            f.read(PSQUAL_HEADER_STRUCT.size)
        )
        if magic != PSQUAL_MAGIC:
            raise ValueError(f"Invalid PSQUAL01 magic in {path}: {magic!r}")
        if version != PSQUAL_VERSION:
            raise ValueError(f"Unsupported PSQUAL01 version in {path}: {version}")
        if vocab == 0 or rows == 0:
            raise ValueError(f"Empty PSQUAL01 dump in {path}: rows={rows}, vocab={vocab}")
        row_bytes = PSQUAL_ROW_HEADER_STRUCT.size + 4 * vocab
        expected_size = PSQUAL_HEADER_STRUCT.size + rows * row_bytes
        if file_size != expected_size:
            raise ValueError(
                f"PSQUAL01 file size mismatch in {path}: got {file_size}, expected {expected_size}"
            )
        logits = np.empty((rows, vocab), dtype=np.float32)
        targets: list[int] = []
        positions: list[int] = []
        for i in range(rows):
            target, pos = PSQUAL_ROW_HEADER_STRUCT.unpack(f.read(PSQUAL_ROW_HEADER_STRUCT.size))
            targets.append(target)
            positions.append(pos)
            logits[i] = np.frombuffer(f.read(4 * vocab), dtype="<f4")
    return LogitDump(
        logits=logits,
        targets=tuple(targets),
        positions=tuple(positions),
        kv_dtype=kv_dtype,
        score_start=score_start,
    )


def parse_raw_f32_logits(path: Path, vocab: int) -> LogitDump:
    """`shelf-compute --dump-logits` が出力した生 FP32 ロジットを読み込む。"""
    if vocab <= 0:
        raise ValueError(f"vocab must be positive, got {vocab}")
    raw = path.read_bytes()
    if len(raw) == 0 or len(raw) % (4 * vocab) != 0:
        raise ValueError(
            f"Raw f32 logits size ({len(raw)} B) is not a positive multiple of 4*vocab ({4 * vocab} B)"
        )
    rows = len(raw) // (4 * vocab)
    mat = np.frombuffer(raw, dtype="<f4").reshape(rows, vocab).copy()
    return LogitDump(logits=mat, positions=tuple(range(1, rows + 1)))


def load_logit_file(path: Path, vocab: int | None = None, bf16_raw: bool = False) -> LogitDump:
    """拡張子またはマジックヘッダから自動判別してロジットファイルを読み込む。"""
    if path.suffix == ".npy":
        arr = np.load(path)
        if bf16_raw or arr.dtype == np.uint16:
            arr = decode_bf16_u16(arr)
        return LogitDump(logits=np.asarray(arr, dtype=np.float32))
    head = path.read_bytes()[:8]
    if head == PSQUAL_MAGIC:
        return parse_psqual01(path)
    if vocab is None:
        raise ValueError(f"--vocab is required when loading raw f32 logits file: {path}")
    return parse_raw_f32_logits(path, vocab)


def prefix_match_length(ref_ids: Sequence[int], cand_ids: Sequence[int]) -> int:
    """2 つのトークン ID 列の先頭一致長を返す。"""
    n = min(len(ref_ids), len(cand_ids))
    matched = 0
    for i in range(n):
        if int(ref_ids[i]) != int(cand_ids[i]):
            break
        matched += 1
    return matched


def compare_logit_matrices(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    ref_token_ids: Sequence[int] | None = None,
    cand_token_ids: Sequence[int] | None = None,
) -> LogitComparisonMetrics:
    """2 つの 2D ロジット配列 `[positions, vocab]` を FP64 log-softmax で厳密比較する。

    `KL(ref || cand) = sum_v P_ref(v) * (log P_ref(v) - log P_cand(v))` を各位置で計算する。
    """
    ref_arr = np.asarray(ref_logits)
    cand_arr = np.asarray(cand_logits)

    if ref_arr.dtype == np.uint16:
        ref_arr = decode_bf16_u16(ref_arr)
    if cand_arr.dtype == np.uint16:
        cand_arr = decode_bf16_u16(cand_arr)

    if (
        ref_arr.ndim != 2
        or cand_arr.ndim != 2
        or ref_arr.shape != cand_arr.shape
        or ref_arr.shape[0] == 0
        or ref_arr.shape[1] == 0
    ):
        return LogitComparisonMetrics(
            shape_ok=False,
            ref_shape=tuple(ref_arr.shape),
            cand_shape=tuple(cand_arr.shape),
            positions=0,
            vocab=0,
            ref_nonfinite=0,
            cand_nonfinite=0,
            mean_kld=None,
            max_kld=None,
            p95_kld=None,
            top1_flips=None,
            top1_match_rate=None,
            top1_flip_rate=None,
            max_abs_logit_diff=None,
            mean_rel_l2=None,
            argmax_prefix_match_len=None,
            token_id_match_len=None,
            token_id_total=None,
            token_id_exact=None,
            numerical_error=f"shape mismatch or empty: ref={ref_arr.shape} vs cand={cand_arr.shape}",
        )

    rows, vocab = ref_arr.shape
    ref64 = ref_arr.astype(np.float64, copy=False)
    cand64 = cand_arr.astype(np.float64, copy=False)

    ref_nonfinite = int(np.size(ref64) - np.count_nonzero(np.isfinite(ref64)))
    cand_nonfinite = int(np.size(cand64) - np.count_nonzero(np.isfinite(cand64)))
    if ref_nonfinite > 0 or cand_nonfinite > 0:
        return LogitComparisonMetrics(
            shape_ok=True,
            ref_shape=(rows, vocab),
            cand_shape=(rows, vocab),
            positions=rows,
            vocab=vocab,
            ref_nonfinite=ref_nonfinite,
            cand_nonfinite=cand_nonfinite,
            mean_kld=None,
            max_kld=None,
            p95_kld=None,
            top1_flips=None,
            top1_match_rate=None,
            top1_flip_rate=None,
            max_abs_logit_diff=None,
            mean_rel_l2=None,
            argmax_prefix_match_len=None,
            token_id_match_len=None,
            token_id_total=None,
            token_id_exact=None,
            numerical_error=f"non-finite logits detected: ref={ref_nonfinite}, cand={cand_nonfinite}",
        )

    ref_max = np.max(ref64, axis=1, keepdims=True)
    cand_max = np.max(cand64, axis=1, keepdims=True)
    ref_lse = ref_max + np.log(np.sum(np.exp(ref64 - ref_max), axis=1, keepdims=True))
    cand_lse = cand_max + np.log(np.sum(np.exp(cand64 - cand_max), axis=1, keepdims=True))
    ref_logp = ref64 - ref_lse
    cand_logp = cand64 - cand_lse
    ref_prob = np.exp(ref_logp)

    per_pos_kld = np.sum(ref_prob * (ref_logp - cand_logp), axis=1)
    if not np.all(np.isfinite(per_pos_kld)) or float(np.min(per_pos_kld)) < -1e-9:
        return LogitComparisonMetrics(
            shape_ok=True,
            ref_shape=(rows, vocab),
            cand_shape=(rows, vocab),
            positions=rows,
            vocab=vocab,
            ref_nonfinite=0,
            cand_nonfinite=0,
            mean_kld=None,
            max_kld=None,
            p95_kld=None,
            top1_flips=None,
            top1_match_rate=None,
            top1_flip_rate=None,
            max_abs_logit_diff=None,
            mean_rel_l2=None,
            argmax_prefix_match_len=None,
            token_id_match_len=None,
            token_id_total=None,
            token_id_exact=None,
            numerical_error=f"invalid KLD values: min={float(np.min(per_pos_kld))!r}",
        )
    per_pos_kld = np.maximum(0.0, per_pos_kld)

    ref_argmax = np.argmax(ref64, axis=1)
    cand_argmax = np.argmax(cand64, axis=1)
    top1_flips = int(np.count_nonzero(ref_argmax != cand_argmax))
    top1_match_rate = float(rows - top1_flips) / float(rows)
    top1_flip_rate = float(top1_flips) / float(rows)

    abs_diff = np.abs(ref64 - cand64)
    max_abs_logit_diff = float(np.max(abs_diff))

    diff_l2 = np.linalg.norm(ref64 - cand64, axis=1)
    ref_l2 = np.maximum(np.linalg.norm(ref64, axis=1), 1e-12)
    mean_rel_l2 = float(np.mean(diff_l2 / ref_l2))

    argmax_prefix = prefix_match_length(ref_argmax.tolist(), cand_argmax.tolist())
    if ref_token_ids is not None and cand_token_ids is not None:
        tok_match = prefix_match_length(ref_token_ids, cand_token_ids)
        tok_total = max(len(ref_token_ids), len(cand_token_ids))
        tok_exact = [int(x) for x in ref_token_ids] == [int(x) for x in cand_token_ids]
    else:
        tok_match = argmax_prefix
        tok_total = rows
        tok_exact = top1_flips == 0

    return LogitComparisonMetrics(
        shape_ok=True,
        ref_shape=(rows, vocab),
        cand_shape=(rows, vocab),
        positions=rows,
        vocab=vocab,
        ref_nonfinite=0,
        cand_nonfinite=0,
        mean_kld=float(np.mean(per_pos_kld)),
        max_kld=float(np.max(per_pos_kld)),
        p95_kld=float(np.percentile(per_pos_kld, 95)),
        top1_flips=top1_flips,
        top1_match_rate=top1_match_rate,
        top1_flip_rate=top1_flip_rate,
        max_abs_logit_diff=max_abs_logit_diff,
        mean_rel_l2=mean_rel_l2,
        argmax_prefix_match_len=argmax_prefix,
        token_id_match_len=tok_match,
        token_id_total=tok_total,
        token_id_exact=tok_exact,
        numerical_error="",
    )


def parse_leak_status(stdout: str, stderr: str, returncode: int = 0) -> LeakStatus:
    """`shelf-compute` / `shelf-bench quality` の出力から終了時リーク状態を抽出する。"""
    combined = f"{stdout}\n{stderr}"
    m = _POOL_LEAK_RE.search(combined)
    if m:
        kv, seq, gdn = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return LeakStatus(
            kv_pages=kv,
            seq_slots=seq,
            gdn_slots=gdn,
            release_failed=False,
            detail=m.group(0),
        )
    m2 = _MULTI_TURN_LEAK_RE.search(combined)
    if m2:
        kv, seq = int(m2.group(1)), int(m2.group(2))
        return LeakStatus(
            kv_pages=kv,
            seq_slots=seq,
            gdn_slots=0,
            release_failed=False,
            detail=m2.group(0),
        )
    if "quality sequence release failed" in combined:
        return LeakStatus(
            kv_pages=0,
            seq_slots=0,
            gdn_slots=0,
            release_failed=True,
            detail="quality sequence release failed",
        )
    if returncode != 0:
        return LeakStatus(
            kv_pages=0,
            seq_slots=0,
            gdn_slots=0,
            release_failed=True,
            detail=f"process exited with code {returncode}",
        )
    return LeakStatus(kv_pages=0, seq_slots=0, gdn_slots=0, release_failed=False, detail="")


def parse_generated_ids(stdout: str) -> list[int] | None:
    """`shelf-compute` 標準出力から `GENERATED_IDS=...` を抽出する。"""
    m = _GENERATED_IDS_RE.search(stdout)
    if not m:
        return None
    body = m.group(1).strip()
    if not body:
        return []
    return [int(x) for x in body.split(",") if x.strip()]


def parse_kv_lines(stdout: str) -> dict[str, str]:
    """`KEY=VALUE` 形式のメトリクス行を辞書へ抽出する。"""
    out: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        if k and all(ch.isalnum() or ch == "_" for ch in k):
            out[k] = v.strip()
    return out


def evaluate_gate(
    metrics: LogitComparisonMetrics,
    thresholds: GateThresholds,
    leak_ref: LeakStatus | None = None,
    leak_cand: LeakStatus | None = None,
) -> GateVerdict:
    """メトリクス・リーク状態をしきい値と比較して PASS / FAIL を判定する。"""
    reasons: list[str] = []

    if not metrics.shape_ok:
        reasons.append(f"shape_mismatch: {metrics.numerical_error}")
    if metrics.ref_nonfinite > 0 or metrics.cand_nonfinite > 0:
        reasons.append(
            f"nonfinite_logits: ref={metrics.ref_nonfinite}, cand={metrics.cand_nonfinite}"
        )
    if metrics.numerical_error and metrics.shape_ok and metrics.ref_nonfinite == 0 and metrics.cand_nonfinite == 0:
        reasons.append(f"numerical_error: {metrics.numerical_error}")

    if metrics.mean_kld is not None and metrics.mean_kld > thresholds.max_mean_kld:
        reasons.append(
            f"mean_kld ({metrics.mean_kld:.6g}) > max_mean_kld ({thresholds.max_mean_kld:.6g})"
        )
    if metrics.max_kld is not None and metrics.max_kld > thresholds.max_single_kld:
        reasons.append(
            f"max_kld ({metrics.max_kld:.6g}) > max_single_kld ({thresholds.max_single_kld:.6g})"
        )
    if metrics.top1_flip_rate is not None and metrics.top1_flip_rate > thresholds.max_flip_rate:
        reasons.append(
            f"top1_flip_rate ({metrics.top1_flip_rate:.6g}, flips={metrics.top1_flips}/{metrics.positions}) "
            f"> max_flip_rate ({thresholds.max_flip_rate:.6g})"
        )
    if (
        metrics.max_abs_logit_diff is not None
        and metrics.max_abs_logit_diff > thresholds.max_abs_logit_diff
    ):
        reasons.append(
            f"max_abs_logit_diff ({metrics.max_abs_logit_diff:.6g}) "
            f"> max_abs_logit_diff_limit ({thresholds.max_abs_logit_diff:.6g})"
        )
    if metrics.mean_rel_l2 is not None and metrics.mean_rel_l2 > thresholds.max_mean_rel_l2:
        reasons.append(
            f"mean_rel_l2 ({metrics.mean_rel_l2:.6g}) > max_mean_rel_l2 ({thresholds.max_mean_rel_l2:.6g})"
        )

    if metrics.token_id_match_len is not None:
        if metrics.token_id_match_len < thresholds.min_token_match_len:
            reasons.append(
                f"token_id_match_len ({metrics.token_id_match_len}) "
                f"< min_token_match_len ({thresholds.min_token_match_len})"
            )
        if thresholds.min_token_match_ratio > 0.0 and metrics.token_id_total:
            ratio = float(metrics.token_id_match_len) / float(metrics.token_id_total)
            if ratio < thresholds.min_token_match_ratio:
                reasons.append(
                    f"token_id_match_ratio ({ratio:.6g}, {metrics.token_id_match_len}/{metrics.token_id_total}) "
                    f"< min_token_match_ratio ({thresholds.min_token_match_ratio:.6g})"
                )

    if thresholds.require_zero_leak:
        if leak_ref is not None and not leak_ref.clean:
            reasons.append(f"ref_pool_leak: {leak_ref.as_tuple()} ({leak_ref.detail})")
        if leak_cand is not None and not leak_cand.clean:
            reasons.append(f"cand_pool_leak: {leak_cand.as_tuple()} ({leak_cand.detail})")

    return GateVerdict(passed=(len(reasons) == 0), reasons=tuple(reasons))


def parse_env_overrides(items: Sequence[str]) -> dict[str, str]:
    """`KEY=VALUE` 形式の環境変数上書きリストを検証して辞書化する。"""
    out: dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Invalid env override (expected KEY=VALUE): {raw!r}")
        key, _, val = raw.partition("=")
        key = key.strip()
        if not key or not all(ch.isalnum() or ch == "_" for ch in key):
            raise ValueError(f"Invalid env variable name: {key!r}")
        out[key] = val
    return out


def read_model_vocab_size(model_dir: Path) -> int | None:
    """モデルディレクトリの `config.json` から `vocab_size` を取得する。"""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(cfg.get("vocab_size"), int) and cfg["vocab_size"] > 0:
        return int(cfg["vocab_size"])
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("vocab_size"), int) and text_cfg["vocab_size"] > 0:
        return int(text_cfg["vocab_size"])
    return None


def resolve_token_ids(
    model_dir: Path | None,
    tokens_file: Path | None,
    prompt_ids_str: str | None,
    prompt_text: str | None,
    min_tokens: int,
) -> list[int]:
    """スモーク実行に使う決定的なトークン ID 列を構築する。"""
    if tokens_file is not None:
        ids = read_pskldtok(tokens_file)
        if len(ids) < min_tokens:
            raise ValueError(f"tokens-file has {len(ids)} tokens, need at least {min_tokens}")
        return ids

    if prompt_ids_str is not None:
        ids = [int(tok.strip()) for tok in prompt_ids_str.replace(" ", ",").split(",") if tok.strip()]
        if len(ids) < min_tokens:
            raise ValueError(f"--prompt-ids has {len(ids)} tokens, need at least {min_tokens}")
        return ids

    text = prompt_text if prompt_text is not None else DEFAULT_SMOKE_PROMPT
    ids: list[int] = []
    if model_dir is not None:
        tok_json = model_dir / "tokenizer.json"
        if tok_json.is_file():
            try:
                from tokenizers import Tokenizer  # type: ignore

                tok = Tokenizer.from_file(str(tok_json))
                ids = [int(x) for x in tok.encode(text).ids]
            except Exception:
                ids = []
        if not ids:
            try:
                from transformers import AutoTokenizer  # type: ignore

                tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
                ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
            except Exception:
                ids = []

    if not ids:
        vocab = read_model_vocab_size(model_dir) if model_dir is not None else 32000
        vocab = max(vocab or 32000, 1024)
        # 決定的・再現可能な非特殊トークン列（テキスト由来の安定シード）
        base_seed = [((ord(ch) * 131 + idx * 17) % (vocab - 512)) + 256 for idx, ch in enumerate(text)]
        ids = base_seed if base_seed else [256 + i for i in range(max(min_tokens, 64))]

    # min_tokens に満たない場合は決定的に反復延長して必要長を確保する
    if len(ids) < min_tokens:
        base = list(ids)
        while len(ids) < min_tokens:
            ids.extend(base)
    return ids


def _build_subproc_env(
    overrides: dict[str, str],
    unset_keys: Sequence[str] = (),
    extra_lib_dirs: Sequence[Path] = (),
) -> dict[str, str]:
    env = os.environ.copy()
    for k in unset_keys:
        env.pop(k, None)
    env.update(overrides)
    if extra_lib_dirs:
        existing = env.get("LD_LIBRARY_PATH", "")
        parts = [p for p in existing.split(":") if p]
        additions = [str(d) for d in extra_lib_dirs if str(d) not in parts]
        if additions:
            env["LD_LIBRARY_PATH"] = ":".join(additions + parts)
    return env


def _run_subprocess(cmd: list[str], env: dict[str, str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )


def run_quality_dump(
    bench_bin: Path,
    model_dir: Path,
    tokens_file: Path,
    dump_path: Path,
    context: int,
    positions: int,
    kv_dtype: str,
    device: str,
    arena_gib: str,
    env_overrides: dict[str, str],
    unset_keys: Sequence[str],
    timeout_sec: int,
) -> tuple[LogitDump, LeakStatus, dict[str, str], float]:
    """`shelf-bench quality --dump` を 1 回実行し、ダンプとリーク状態を返す。"""
    cmd = [
        str(bench_bin),
        "quality",
        "--model-dir",
        str(model_dir),
        "--tokens-file",
        str(tokens_file),
        "--context",
        str(context),
        "--positions",
        str(positions),
        "--prefill-chunk",
        str(max(context, 64)),
        "--kv-cache-dtype",
        kv_dtype,
        "--device",
        device,
        "--arena-gib",
        arena_gib,
        "--dump",
        str(dump_path),
    ]
    t0 = time.monotonic()
    res = _run_subprocess(
        cmd,
        _build_subproc_env(env_overrides, unset_keys, extra_lib_dirs=(bench_bin.resolve().parent,)),
        timeout_sec,
    )
    elapsed = time.monotonic() - t0
    leak = parse_leak_status(res.stdout, res.stderr, res.returncode)
    kv_meta = parse_kv_lines(res.stdout)
    if res.returncode != 0:
        raise RuntimeError(
            f"shelf-bench quality failed (rc={res.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}"
        )
    dump = parse_psqual01(dump_path)
    return dump, leak, kv_meta, elapsed


def run_compute_once(
    compute_bin: Path,
    model_dir: Path,
    input_ids_file: Path,
    max_new_tokens: int,
    max_seq_len: int,
    kv_dtype: str,
    device: str,
    arena_gib: str,
    dump_logits_path: Path | None,
    enable_mtp: bool,
    extra_args: Sequence[str],
    env_overrides: dict[str, str],
    unset_keys: Sequence[str],
    timeout_sec: int,
) -> tuple[list[int], LogitDump | None, LeakStatus, dict[str, str], float]:
    """`shelf-compute` を 1 回実行し、生成 ID・任意ロジット・リーク状態を返す。"""
    cmd = [
        str(compute_bin),
        "--model-dir",
        str(model_dir),
        "--input-ids-file",
        str(input_ids_file),
        "--max-new-tokens",
        str(max_new_tokens),
        "--max-seq-len",
        str(max_seq_len),
        "--kv-cache-dtype",
        kv_dtype,
        "--device",
        device,
        "--arena-gib",
        arena_gib,
        "--temperature",
        "0",
    ]
    if enable_mtp:
        cmd.append("--mtp")
    else:
        cmd.append("--no-mtp")
    if dump_logits_path is not None:
        cmd.extend(["--dump-logits", str(dump_logits_path)])
    cmd.extend(extra_args)

    t0 = time.monotonic()
    res = _run_subprocess(
        cmd,
        _build_subproc_env(env_overrides, unset_keys, extra_lib_dirs=(compute_bin.resolve().parent,)),
        timeout_sec,
    )
    elapsed = time.monotonic() - t0
    leak = parse_leak_status(res.stdout, res.stderr, res.returncode)
    kv_meta = parse_kv_lines(res.stdout)
    gen_ids = parse_generated_ids(res.stdout)
    if res.returncode != 0:
        raise RuntimeError(
            f"shelf-compute failed (rc={res.returncode}, leak={leak.as_tuple()}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}"
        )
    if gen_ids is None:
        raise RuntimeError(f"shelf-compute did not emit GENERATED_IDS:\n{res.stdout[-1000:]}")
    dump: LogitDump | None = None
    if dump_logits_path is not None:
        vocab = read_model_vocab_size(model_dir)
        if vocab is None:
            raise RuntimeError(f"Could not determine vocab_size from {model_dir / 'config.json'}")
        dump = parse_raw_f32_logits(dump_logits_path, vocab)
    return gen_ids, dump, leak, kv_meta, elapsed


def format_summary_table(report: dict[str, Any]) -> str:
    """人間可読なサマリー表を整形する。"""
    m = report["metrics"]
    t = report["thresholds"]
    v = report["verdict"]
    lr = report["leak_ref"]
    lc = report["leak_cand"]

    def _fmt(val: Any, fmt: str = ".6g") -> str:
        if val is None:
            return "N/A"
        if isinstance(val, float):
            return format(val, fmt)
        return str(val)

    tok_match_str = f"{m['token_id_match_len']}/{m['token_id_total']}"
    nonfinite_str = f"{m['ref_nonfinite']}/{m['cand_nonfinite']}"
    lines = [
        "=== Real-Model Same-Input KLD / Logit Parity Smoke Gate ===",
        f"Mode / Profile   : {report['mode']} / {t['profile']}",
        f"Model            : {report.get('model_name', '-')}",
        f"Shape            : positions={m['positions']}, vocab={m['vocab']} (shape_ok={m['shape_ok']})",
        f"Elapsed (s)      : {report['elapsed_seconds']:.2f}",
        "------------------------------------------------------------",
        f"{'Metric':<24} | {'Measured':>16} | {'Limit':>16}",
        "------------------------------------------------------------",
        f"{'mean_kld (nats)':<24} | {_fmt(m['mean_kld'], '.8f'):>16} | <= {t['max_mean_kld']:.6g}",
        f"{'max_kld (nats)':<24} | {_fmt(m['max_kld'], '.8f'):>16} | <= {t['max_single_kld']:.6g}",
        f"{'p95_kld (nats)':<24} | {_fmt(m['p95_kld'], '.8f'):>16} | {'(info)':>16}",
        f"{'top1_match_rate':<24} | {_fmt(m['top1_match_rate'], '.6f'):>16} | >= {1.0 - t['max_flip_rate']:.6g}",
        f"{'top1_flips':<24} | {_fmt(m['top1_flips']):>16} | <= {t['max_flip_rate']:.4g} rate",
        f"{'max_abs_logit_diff':<24} | {_fmt(m['max_abs_logit_diff'], '.6f'):>16} | <= {t['max_abs_logit_diff']:.6g}",
        f"{'mean_rel_l2':<24} | {_fmt(m['mean_rel_l2'], '.6e'):>16} | <= {t['max_mean_rel_l2']:.6g}",
        f"{'token_id_match_len':<24} | {tok_match_str:>16} | >= {t['min_token_match_len']}",
        f"{'nonfinite (ref/cand)':<24} | {nonfinite_str:>16} | == 0/0",
        f"{'leak_ref (KV,seq,GDN)':<24} | {str((lr['kv_pages'], lr['seq_slots'], lr['gdn_slots'])):>16} | == (0, 0, 0)",
        f"{'leak_cand (KV,seq,GDN)':<24} | {str((lc['kv_pages'], lc['seq_slots'], lc['gdn_slots'])):>16} | == (0, 0, 0)",
        "------------------------------------------------------------",
        f"VERDICT          : {'PASS' if v['passed'] else 'FAIL'}",
    ]
    if not v["passed"]:
        for reason in v["reasons"]:
            lines.append(f"  FAIL REASON    : {reason}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Real-model same-input KLD & logit parity smoke gate for shelf",
    )
    p.add_argument(
        "--mode",
        choices=("quality", "compute", "quality+compute", "compare-files"),
        default="quality",
        help="Execution backend (default: quality = shelf-bench quality teacher-forced full-vocab FP32 logits)",
    )
    p.add_argument(
        "--profile",
        choices=tuple(PROFILES.keys()),
        default="mcu-parity",
        help="Threshold preset (default: mcu-parity)",
    )
    p.add_argument("--bin-dir", type=Path, default=None, help="Directory containing shelf-bench / shelf-compute")
    p.add_argument("--bench-bin", type=Path, default=None, help="Path to shelf-bench executable")
    p.add_argument("--compute-bin", type=Path, default=None, help="Path to shelf-compute executable")
    p.add_argument("--model-dir", type=Path, default=None, help="Model directory")
    p.add_argument("--tokens-file", type=Path, default=None, help="Existing PSKLDTOK token file")
    p.add_argument("--prompt-ids", type=str, default=None, help="Comma-separated explicit prompt token IDs")
    p.add_argument("--prompt-text", type=str, default=None, help="Prompt text to tokenize deterministically")
    p.add_argument("--context", type=int, default=64, help="Prefill context length for quality mode (default: 64)")
    p.add_argument("--positions", type=int, default=32, help="Scored decode positions for quality mode (default: 32)")
    p.add_argument("--max-new-tokens", type=int, default=32, help="Generated tokens for compute mode (default: 32)")
    p.add_argument("--max-seq-len", type=int, default=512, help="max-seq-len for shelf-compute (default: 512)")
    p.add_argument("--kv-cache-dtype", type=str, default="rotg4:k4v4", help="Default KV dtype for both ref and cand")
    p.add_argument("--ref-kv-dtype", type=str, default=None, help="Override KV dtype for reference run")
    p.add_argument("--cand-kv-dtype", type=str, default=None, help="Override KV dtype for candidate run")
    p.add_argument("--device", type=str, default="0", help="GPU device index (default: 0)")
    p.add_argument("--arena-gib", type=str, default="auto", help="Arena GiB (default: auto)")
    p.add_argument("--ref-env", action="append", default=[], help="Reference env override KEY=VALUE (repeatable)")
    p.add_argument("--cand-env", action="append", default=[], help="Candidate env override KEY=VALUE (repeatable)")
    p.add_argument("--cand-mtp", action="store_true", help="Pass --mtp to candidate shelf-compute run")
    p.add_argument("--ref-mtp", action="store_true", help="Pass --mtp to reference shelf-compute run")
    p.add_argument("--timeout-sec", type=int, default=600, help="Subprocess timeout in seconds (default: 600)")

    # Offline compare-files options
    p.add_argument("--ref-logits", type=Path, default=None, help="Reference logits file (.psqual/.f32/.npy)")
    p.add_argument("--cand-logits", type=Path, default=None, help="Candidate logits file (.psqual/.f32/.npy)")
    p.add_argument("--vocab", type=int, default=None, help="Vocab width for raw .f32 files")
    p.add_argument("--bf16-raw", action="store_true", help="Interpret uint16 .npy inputs as bfloat16")

    # Threshold overrides
    p.add_argument("--max-mean-kld", type=float, default=None)
    p.add_argument("--max-single-kld", type=float, default=None)
    p.add_argument("--max-flip-rate", type=float, default=None)
    p.add_argument("--max-abs-logit-diff", type=float, default=None)
    p.add_argument("--max-mean-rel-l2", type=float, default=None)
    p.add_argument("--min-token-match-len", type=int, default=None)
    p.add_argument("--min-token-match-ratio", type=float, default=None)

    p.add_argument("--out", type=Path, default=None, help="Write JSON report to PATH")
    p.add_argument("--quiet", action="store_true", help="Suppress human-readable table on stdout")
    return p


def resolve_thresholds(args: argparse.Namespace) -> GateThresholds:
    base = PROFILES[args.profile]
    return GateThresholds(
        profile=base.profile,
        max_mean_kld=args.max_mean_kld if args.max_mean_kld is not None else base.max_mean_kld,
        max_single_kld=args.max_single_kld if args.max_single_kld is not None else base.max_single_kld,
        max_flip_rate=args.max_flip_rate if args.max_flip_rate is not None else base.max_flip_rate,
        max_abs_logit_diff=(
            args.max_abs_logit_diff if args.max_abs_logit_diff is not None else base.max_abs_logit_diff
        ),
        max_mean_rel_l2=args.max_mean_rel_l2 if args.max_mean_rel_l2 is not None else base.max_mean_rel_l2,
        min_token_match_len=(
            args.min_token_match_len if args.min_token_match_len is not None else base.min_token_match_len
        ),
        min_token_match_ratio=(
            args.min_token_match_ratio
            if args.min_token_match_ratio is not None
            else base.min_token_match_ratio
        ),
        require_zero_leak=base.require_zero_leak,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    t_start = time.monotonic()

    try:
        thresholds = resolve_thresholds(args)
        ref_env = parse_env_overrides(args.ref_env)
        cand_env = parse_env_overrides(args.cand_env)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    leak_ref = LeakStatus()
    leak_cand = LeakStatus()
    extra_info: dict[str, Any] = {}
    model_name = args.model_dir.name if args.model_dir is not None else "offline-files"

    try:
        if args.mode == "compare-files":
            if args.ref_logits is None or args.cand_logits is None:
                print("ERROR: --ref-logits and --cand-logits are required for --mode compare-files", file=sys.stderr)
                return 2
            ref_dump = load_logit_file(args.ref_logits, vocab=args.vocab, bf16_raw=args.bf16_raw)
            cand_dump = load_logit_file(args.cand_logits, vocab=args.vocab, bf16_raw=args.bf16_raw)
            metrics = compare_logit_matrices(ref_dump.logits, cand_dump.logits)
            extra_info = {
                "ref_file": args.ref_logits.name,
                "cand_file": args.cand_logits.name,
            }
        else:
            if args.model_dir is None or not args.model_dir.is_dir():
                print(f"ERROR: --model-dir is required and must exist: {args.model_dir}", file=sys.stderr)
                return 2
            bench_bin = args.bench_bin or (args.bin_dir / "shelf-bench" if args.bin_dir else None)
            compute_bin = args.compute_bin or (args.bin_dir / "shelf-compute" if args.bin_dir else None)
            ref_kv = args.ref_kv_dtype or args.kv_cache_dtype
            cand_kv = args.cand_kv_dtype or args.kv_cache_dtype
            # Keys set only in cand_env are explicitly unset in ref_env to prevent ambient env leakage
            unset_in_ref = [k for k in cand_env if k not in ref_env]
            unset_in_cand = [k for k in ref_env if k not in cand_env]

            with tempfile.TemporaryDirectory(prefix="shelf-kld-smoke-") as tmp_str:
                tmp = Path(tmp_str)
                min_toks = (
                    args.context + args.positions + 2
                    if args.mode in ("quality", "quality+compute")
                    else max(16, args.context)
                )
                token_ids = resolve_token_ids(
                    args.model_dir, args.tokens_file, args.prompt_ids, args.prompt_text, min_toks
                )
                tokens_path = tmp / "smoke_tokens.psktok"
                write_pskldtok(tokens_path, token_ids)

                if args.mode == "quality":
                    if bench_bin is None or not bench_bin.is_file():
                        print(f"ERROR: shelf-bench binary not found: {bench_bin}", file=sys.stderr)
                        return 2
                    ref_dump, leak_ref, ref_meta, ref_sec = run_quality_dump(
                        bench_bin, args.model_dir, tokens_path, tmp / "ref.psqual",
                        args.context, args.positions, ref_kv, args.device, args.arena_gib,
                        ref_env, unset_in_ref, args.timeout_sec,
                    )
                    cand_dump, leak_cand, cand_meta, cand_sec = run_quality_dump(
                        bench_bin, args.model_dir, tokens_path, tmp / "cand.psqual",
                        args.context, args.positions, cand_kv, args.device, args.arena_gib,
                        cand_env, unset_in_cand, args.timeout_sec,
                    )
                    if ref_dump.targets != cand_dump.targets or ref_dump.positions != cand_dump.positions:
                        raise RuntimeError("Reference and candidate PSQUAL01 alignment mismatch")
                    metrics = compare_logit_matrices(ref_dump.logits, cand_dump.logits)
                    extra_info = {
                        "ref_kv_dtype": ref_kv,
                        "cand_kv_dtype": cand_kv,
                        "ref_env": ref_env,
                        "cand_env": cand_env,
                        "ref_elapsed_s": round(ref_sec, 3),
                        "cand_elapsed_s": round(cand_sec, 3),
                        "context": args.context,
                        "positions": args.positions,
                        "ref_meta": ref_meta,
                        "cand_meta": cand_meta,
                    }
                elif args.mode == "compute":
                    if compute_bin is None or not compute_bin.is_file():
                        print(f"ERROR: shelf-compute binary not found: {compute_bin}", file=sys.stderr)
                        return 2
                    prompt_path = tmp / "prompt.psktok"
                    write_pskldtok(prompt_path, token_ids[: args.context])
                    if args.ref_mtp or args.cand_mtp:
                        print(
                            "ERROR: shelf-compute --mtp does not support --dump-logits; "
                            "use --mode quality+compute for full-vocab KLD + MTP ID/leak parity",
                            file=sys.stderr,
                        )
                        return 2
                    ref_ids, ref_dump, leak_ref, ref_meta, ref_sec = run_compute_once(
                        compute_bin, args.model_dir, prompt_path, args.max_new_tokens, args.max_seq_len,
                        ref_kv, args.device, args.arena_gib, tmp / "ref.f32", False, (),
                        ref_env, unset_in_ref, args.timeout_sec,
                    )
                    cand_ids, cand_dump, leak_cand, cand_meta, cand_sec = run_compute_once(
                        compute_bin, args.model_dir, prompt_path, args.max_new_tokens, args.max_seq_len,
                        cand_kv, args.device, args.arena_gib, tmp / "cand.f32", False, (),
                        cand_env, unset_in_cand, args.timeout_sec,
                    )
                    assert ref_dump is not None and cand_dump is not None
                    metrics = compare_logit_matrices(
                        ref_dump.logits, cand_dump.logits, ref_token_ids=ref_ids, cand_token_ids=cand_ids
                    )
                    extra_info = {
                        "ref_kv_dtype": ref_kv,
                        "cand_kv_dtype": cand_kv,
                        "ref_env": ref_env,
                        "cand_env": cand_env,
                        "ref_elapsed_s": round(ref_sec, 3),
                        "cand_elapsed_s": round(cand_sec, 3),
                        "ref_generated_ids": ref_ids,
                        "cand_generated_ids": cand_ids,
                    }
                else:  # quality+compute
                    if bench_bin is None or not bench_bin.is_file():
                        print(f"ERROR: shelf-bench binary not found: {bench_bin}", file=sys.stderr)
                        return 2
                    if compute_bin is None or not compute_bin.is_file():
                        print(f"ERROR: shelf-compute binary not found: {compute_bin}", file=sys.stderr)
                        return 2
                    # 1) Full-vocab FP32 teacher-forced logits via shelf-bench quality
                    ref_dump, q_leak_ref, ref_q_meta, ref_q_sec = run_quality_dump(
                        bench_bin, args.model_dir, tokens_path, tmp / "ref.psqual",
                        args.context, args.positions, ref_kv, args.device, args.arena_gib,
                        ref_env, unset_in_ref, args.timeout_sec,
                    )
                    cand_dump, q_leak_cand, cand_q_meta, cand_q_sec = run_quality_dump(
                        bench_bin, args.model_dir, tokens_path, tmp / "cand.psqual",
                        args.context, args.positions, cand_kv, args.device, args.arena_gib,
                        cand_env, unset_in_cand, args.timeout_sec,
                    )
                    # 2) Autoregressive GENERATED_IDS + explicit check_pools (KV, seq, GDN) == (0,0,0) via shelf-compute
                    prompt_path = tmp / "prompt.psktok"
                    write_pskldtok(prompt_path, token_ids[: args.context])
                    cand_mtp = args.cand_mtp or ("SHELF_MCU_MTP" in cand_env and cand_env["SHELF_MCU_MTP"] not in ("0", ""))
                    ref_ids, _, c_leak_ref, ref_c_meta, ref_c_sec = run_compute_once(
                        compute_bin, args.model_dir, prompt_path, args.max_new_tokens, args.max_seq_len,
                        ref_kv, args.device, args.arena_gib, None, args.ref_mtp, (),
                        ref_env, unset_in_ref, args.timeout_sec,
                    )
                    cand_ids, _, c_leak_cand, cand_c_meta, cand_c_sec = run_compute_once(
                        compute_bin, args.model_dir, prompt_path, args.max_new_tokens, args.max_seq_len,
                        cand_kv, args.device, args.arena_gib, None, cand_mtp, (),
                        cand_env, unset_in_cand, args.timeout_sec,
                    )
                    leak_ref = c_leak_ref if not c_leak_ref.clean else q_leak_ref
                    leak_cand = c_leak_cand if not c_leak_cand.clean else q_leak_cand
                    metrics = compare_logit_matrices(
                        ref_dump.logits, cand_dump.logits, ref_token_ids=ref_ids, cand_token_ids=cand_ids
                    )
                    extra_info = {
                        "ref_kv_dtype": ref_kv,
                        "cand_kv_dtype": cand_kv,
                        "ref_env": ref_env,
                        "cand_env": cand_env,
                        "cand_mtp_enabled": cand_mtp,
                        "quality_ref_elapsed_s": round(ref_q_sec, 3),
                        "quality_cand_elapsed_s": round(cand_q_sec, 3),
                        "compute_ref_elapsed_s": round(ref_c_sec, 3),
                        "compute_cand_elapsed_s": round(cand_c_sec, 3),
                        "ref_generated_ids": ref_ids,
                        "cand_generated_ids": cand_ids,
                        "compute_cand_meta": {
                            k: v for k, v in cand_c_meta.items()
                            if k.startswith("MTP_") or k.startswith("DECODE_") or k.startswith("PREFILL_")
                        },
                    }
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    verdict = evaluate_gate(metrics, thresholds, leak_ref=leak_ref, leak_cand=leak_cand)
    elapsed_total = time.monotonic() - t_start
    report: dict[str, Any] = {
        "mode": args.mode,
        "model_name": model_name,
        "elapsed_seconds": round(elapsed_total, 3),
        "thresholds": dataclasses.asdict(thresholds),
        "metrics": metrics.to_dict(),
        "leak_ref": leak_ref.to_dict(),
        "leak_cand": leak_cand.to_dict(),
        "verdict": verdict.to_dict(),
        "details": extra_info,
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    if not args.quiet:
        print(format_summary_table(report))

    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
