from __future__ import annotations

from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
from typing import Callable, Mapping, Sequence

SUPPORTED_EXL3_RATES: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0)

DEFAULT_MUL24_MSE: dict[float, float] = {
    1.0: 0.34000,
    2.0: 0.08500,
    2.5: 0.04300,
    3.0: 0.02150,
    3.5: 0.01080,
    4.0: 0.00540,
    4.5: 0.00275,
    5.0: 0.00142,
    6.0: 0.00042,
    7.0: 0.00016,
    8.0: 0.00008,
}


@dataclass(frozen=True)
class AllocTarget:
    key: str
    numel: int
    sensitivity: float
    allowed_rates: tuple[float, ...] = SUPPORTED_EXL3_RATES
    fixed_rate: float | None = None


@dataclass(frozen=True)
class AllocationResult:
    rates: dict[str, float]
    achieved_bpw: float
    target_bpw: float
    expected_kl: float
    uniform_baseline_kl: float
    kl_reduction_ratio: float
    lambda_cutoff: float
    total_numel: int
    total_bits: float


def kl_divergence_fp32(
    ref_logits,
    cand_logits,
    mask=None,
) -> float:
    import torch
    import torch.nn.functional as F

    if ref_logits.shape != cand_logits.shape:
        raise ValueError(
            f"ロジット形状が一致しません: ref={tuple(ref_logits.shape)} cand={tuple(cand_logits.shape)}"
        )
    if ref_logits.ndim < 2 or not ref_logits.numel():
        raise ValueError(f"ロジットは 2 次元以上である必要があります: {tuple(ref_logits.shape)}")

    vocab = ref_logits.shape[-1]
    ref_2d = ref_logits.reshape(-1, vocab).to(dtype=torch.float32)
    cand_2d = cand_logits.reshape(-1, vocab).to(device=ref_2d.device, dtype=torch.float32)
    if not (torch.isfinite(ref_2d).all().item() and torch.isfinite(cand_2d).all().item()):
        raise ValueError("ロジットに非有限値が含まれています")

    log_p = F.log_softmax(ref_2d, dim=-1)
    log_q = F.log_softmax(cand_2d, dim=-1)
    p = log_p.exp()
    kl_tok = (p.to(torch.float64) * (log_p.to(torch.float64) - log_q.to(torch.float64))).sum(dim=-1)
    if not torch.isfinite(kl_tok).all().item():
        raise ValueError("KL の計算結果が有限値ではありません")
    kl_tok = kl_tok.clamp_min(0.0)

    if mask is not None:
        m = mask.reshape(-1).to(device=kl_tok.device, dtype=torch.float64)
        if m.shape[0] != kl_tok.shape[0]:
            raise ValueError(f"マスク長 {m.shape[0]} がトークン数 {kl_tok.shape[0]} と一致しません")
        if not torch.isfinite(m).all().item() or (m < 0.0).any().item():
            raise ValueError("マスクは非負の有限値である必要があります")
        weight_sum = float(m.sum().item())
        if not math.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError("有効なマスク付きトークンが 0 件です")
        return float((kl_tok * m).sum().item() / weight_sum)

    return float(kl_tok.mean().item())


def _resolve_mse(rate: float, mse_table: Mapping[float, float]) -> float:
    r = float(rate)
    if not math.isfinite(r) or r <= 0:
        raise ValueError("ビット幅は正の有限値で指定してください")
    if r in mse_table:
        val = float(mse_table[r])
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"MSE テーブルの値が不正です: rate={r}, mse={val}")
        return val
    raise ValueError(f"MSE テーブルにレート {r} が存在しません")


def estimate_two_point_sensitivity(
    kl_probe: float,
    kl_base: float,
    probe_bpw: float,
    base_bpw: float,
    *,
    mse_table: Mapping[float, float] | None = None,
    min_sensitivity: float = 1e-12,
) -> float:
    if not (math.isfinite(kl_probe) and math.isfinite(kl_base)):
        raise ValueError("KL 測定値は有限数である必要があります")
    if not math.isfinite(min_sensitivity) or min_sensitivity < 0.0:
        raise ValueError("感度の下限は非負の有限値で指定してください")
    if probe_bpw >= base_bpw:
        raise ValueError(f"probe_bpw ({probe_bpw}) は base_bpw ({base_bpw}) より小さい必要があります")
    table = DEFAULT_MUL24_MSE if mse_table is None else mse_table
    mse_probe = _resolve_mse(probe_bpw, table)
    mse_base = _resolve_mse(base_bpw, table)
    denom = mse_probe - mse_base
    if denom <= 0.0:
        raise ValueError(f"MSE 差分が正ではありません: mse({probe_bpw})={mse_probe}, mse({base_bpw})={mse_base}")
    raw = (float(kl_probe) - float(kl_base)) / denom
    if not math.isfinite(raw):
        raise ValueError("感度の計算結果が有限値ではありません")
    return max(float(min_sensitivity), raw)


def _linear_quantile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def winsorize_sensitivities(
    sensitivities: Mapping[str, float],
    *,
    upper_quantile: float = 0.99,
    lower_quantile: float = 0.0,
) -> dict[str, float]:
    if not sensitivities:
        return {}
    if not (0.0 <= lower_quantile <= upper_quantile <= 1.0):
        raise ValueError("分位点は 0 <= lower <= upper <= 1 である必要があります")
    vals = [float(v) for v in sensitivities.values()]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("感度に非有限値が含まれています")
    vals.sort()
    lo = _linear_quantile(vals, lower_quantile) if lower_quantile > 0.0 else vals[0]
    hi = _linear_quantile(vals, upper_quantile) if upper_quantile < 1.0 else vals[-1]
    return {k: min(max(float(v), lo), hi) for k, v in sensitivities.items()}


def measure_two_point_sensitivities(
    eval_kl_fn: Callable[[str, float], float],
    keys: Sequence[str],
    *,
    probe_bpw: float = 3.0,
    base_bpw: float = 4.0,
    mse_table: Mapping[float, float] | None = None,
    min_sensitivity: float = 1e-12,
    winsorize_upper: float | None = None,
) -> dict[str, dict[str, float]]:
    if not keys:
        raise ValueError("感度計測対象のキーが空です")
    table = DEFAULT_MUL24_MSE if mse_table is None else mse_table
    records: dict[str, dict[str, float]] = {}
    raw_sens: dict[str, float] = {}
    for key in keys:
        kl_base = float(eval_kl_fn(key, base_bpw))
        kl_probe = float(eval_kl_fn(key, probe_bpw))
        sens = estimate_two_point_sensitivity(
            kl_probe,
            kl_base,
            probe_bpw,
            base_bpw,
            mse_table=table,
            min_sensitivity=min_sensitivity,
        )
        raw_sens[key] = sens
        records[key] = {
            "kl_base": kl_base,
            "kl_probe": kl_probe,
            "probe_bpw": float(probe_bpw),
            "base_bpw": float(base_bpw),
            "sensitivity": sens,
        }
    if winsorize_upper is not None:
        clipped = winsorize_sensitivities(raw_sens, upper_quantile=winsorize_upper)
        for key, val in clipped.items():
            records[key]["sensitivity"] = val
    return records


def load_sensitivity_file(
    path: str | Path,
    *,
    mse_table: Mapping[float, float] | None = None,
    min_sensitivity: float = 1e-12,
    winsorize_upper: float | None = None,
) -> dict[str, float]:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"感度ファイルが存在しません: {path}")
    raw = json.loads(p.read_text(encoding="utf8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"感度ファイルは空でない JSON オブジェクトである必要があります: {path}")

    default_probe = raw.get("probe_bpw")
    default_base = raw.get("base_bpw")
    entries = raw.get("tensors") if isinstance(raw.get("tensors"), dict) else raw
    if not entries:
        raise ValueError(f"感度エントリが空です: {path}")

    table = DEFAULT_MUL24_MSE if mse_table is None else mse_table
    result: dict[str, float] = {}
    for key, val in entries.items():
        if entries is raw and key in ("probe_bpw", "base_bpw", "metadata", "version"):
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = float(val)
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"感度は非負の有限数である必要があります: {key}={val}")
            result[key] = max(float(min_sensitivity), fval)
        elif isinstance(val, dict):
            if "sensitivity" not in val and "kl_probe" in val and "kl_base" in val:
                pb = float(val.get("probe_bpw", default_probe if default_probe is not None else 3.0))
                bb = float(val.get("base_bpw", default_base if default_base is not None else 4.0))
                result[key] = estimate_two_point_sensitivity(
                    float(val["kl_probe"]),
                    float(val["kl_base"]),
                    pb,
                    bb,
                    mse_table=table,
                    min_sensitivity=min_sensitivity,
                )
            elif "sensitivity" in val:
                fval = float(val["sensitivity"])
                if not math.isfinite(fval) or fval < 0.0:
                    raise ValueError(f"感度は非負の有限数である必要があります: {key}={fval}")
                result[key] = max(float(min_sensitivity), fval)
            else:
                raise ValueError(f"感度エントリに sensitivity または kl_probe/kl_base がありません: {key}")
        else:
            raise ValueError(f"不正な感度エントリ形式です: {key}")

    if not result:
        raise ValueError(f"有効な感度エントリがありません: {path}")
    if winsorize_upper is not None:
        result = winsorize_sensitivities(result, upper_quantile=winsorize_upper)
    return result


def _lower_convex_hull(
    rates: Sequence[float],
    mse_table: Mapping[float, float],
) -> list[float]:
    pts = sorted({float(r) for r in rates})
    if not pts:
        raise ValueError("許可レートが空です")
    monotone: list[tuple[float, float]] = []
    for r in pts:
        m = _resolve_mse(r, mse_table)
        if not monotone or m < monotone[-1][1]:
            monotone.append((r, m))

    hull: list[tuple[float, float]] = []
    for pt in monotone:
        while len(hull) >= 2:
            r0, m0 = hull[-2]
            r1, m1 = hull[-1]
            r2, m2 = pt
            slope01 = (m0 - m1) / (r1 - r0)
            slope12 = (m1 - m2) / (r2 - r1)
            if slope12 >= slope01 - 1e-15:
                hull.pop()
            else:
                break
        hull.append(pt)
    return [r for r, _ in hull]


def _uniform_baseline_expected_kl(
    targets: Sequence[AllocTarget],
    target_avg_bpw: float,
    mse_table: Mapping[float, float],
) -> float:
    rates_sorted = sorted(mse_table.keys())
    if target_avg_bpw <= rates_sorted[0]:
        mse_u = mse_table[rates_sorted[0]]
    elif target_avg_bpw >= rates_sorted[-1]:
        mse_u = mse_table[rates_sorted[-1]]
    else:
        lo = max(r for r in rates_sorted if r <= target_avg_bpw)
        hi = min(r for r in rates_sorted if r >= target_avg_bpw)
        if hi == lo:
            mse_u = mse_table[lo]
        else:
            t = (target_avg_bpw - lo) / (hi - lo)
            mse_u = (1.0 - t) * mse_table[lo] + t * mse_table[hi]

    total = 0.0
    for tgt in targets:
        if tgt.fixed_rate is not None:
            total += tgt.sensitivity * _resolve_mse(tgt.fixed_rate, mse_table)
        else:
            total += tgt.sensitivity * mse_u
    return total


def solve_optimal_bit_allocation(
    targets: Sequence[AllocTarget] | Mapping[str, AllocTarget],
    target_avg_bpw: float,
    *,
    mse_table: Mapping[float, float] | None = None,
    strict_budget: bool = True,
) -> AllocationResult:
    target_list = list(targets.values()) if isinstance(targets, Mapping) else list(targets)
    if not target_list:
        raise ValueError("ビット配分対象が空です")
    if not math.isfinite(target_avg_bpw) or target_avg_bpw <= 0.0:
        raise ValueError(f"target_avg_bpw は正の有限数である必要があります: {target_avg_bpw}")

    table = DEFAULT_MUL24_MSE if mse_table is None else mse_table
    seen: set[str] = set()
    for tgt in target_list:
        if tgt.key in seen:
            raise ValueError(f"重複する配分キーです: {tgt.key}")
        seen.add(tgt.key)
        if type(tgt.numel) is not int or tgt.numel <= 0:
            raise ValueError(f"要素数は正の整数である必要があります: {tgt.key}={tgt.numel}")
        if not math.isfinite(tgt.sensitivity) or tgt.sensitivity < 0.0:
            raise ValueError(f"感度は非負の有限数である必要があります: {tgt.key}={tgt.sensitivity}")

    target_list.sort(key=lambda t: t.key)
    total_numel = sum(t.numel for t in target_list)
    max_bits = float(target_avg_bpw) * float(total_numel)

    hull_cache: dict[tuple[float, ...], list[float]] = {}
    current_idx: dict[str, int] = {}
    hulls: dict[str, list[float]] = {}
    assigned: dict[str, float] = {}
    used_bits = 0.0

    for tgt in target_list:
        if tgt.fixed_rate is not None:
            r = float(tgt.fixed_rate)
            _resolve_mse(r, table)
            assigned[tgt.key] = r
            used_bits += tgt.numel * r
            continue
        allowed_key = tuple(sorted({float(r) for r in tgt.allowed_rates}))
        if allowed_key not in hull_cache:
            hull_cache[allowed_key] = _lower_convex_hull(allowed_key, table)
        hull = hull_cache[allowed_key]
        hulls[tgt.key] = hull
        current_idx[tgt.key] = 0
        assigned[tgt.key] = hull[0]
        used_bits += tgt.numel * hull[0]

    eps_bits = math.ulp(max_bits)
    if used_bits > max_bits + eps_bits and strict_budget:
        min_bpw = used_bits / total_numel
        raise ValueError(
            f"目標平均ビット幅 {target_avg_bpw:g} は最小実現可能ビット幅 {min_bpw:.4f} 未満です"
        )

    tgt_by_key = {t.key: t for t in target_list}
    heap: list[tuple[float, float, str, int]] = []
    for tgt in target_list:
        if tgt.fixed_rate is not None:
            continue
        hull = hulls[tgt.key]
        if len(hull) < 2:
            continue
        r0, r1 = hull[0], hull[1]
        delta_bits = float(tgt.numel) * (r1 - r0)
        gain_per_bit = (tgt.sensitivity * (_resolve_mse(r0, table) - _resolve_mse(r1, table))) / delta_bits
        heapq.heappush(heap, (-gain_per_bit, delta_bits, tgt.key, 1))

    lambda_cutoff = 0.0
    while heap:
        neg_gain, delta_bits, key, next_idx = heapq.heappop(heap)
        if used_bits + delta_bits > max_bits + eps_bits:
            continue
        tgt = tgt_by_key[key]
        hull = hulls[key]
        if current_idx[key] != next_idx - 1:
            continue
        current_idx[key] = next_idx
        assigned[key] = hull[next_idx]
        used_bits += delta_bits
        lambda_cutoff = -neg_gain
        if next_idx + 1 < len(hull):
            ra, rb = hull[next_idx], hull[next_idx + 1]
            db = float(tgt.numel) * (rb - ra)
            g = (tgt.sensitivity * (_resolve_mse(ra, table) - _resolve_mse(rb, table))) / db
            heapq.heappush(heap, (-g, db, key, next_idx + 1))

    expected_kl = sum(tgt.sensitivity * _resolve_mse(assigned[tgt.key], table) for tgt in target_list)
    baseline_kl = _uniform_baseline_expected_kl(target_list, target_avg_bpw, table)
    reduction = (baseline_kl - expected_kl) / baseline_kl if baseline_kl > 1e-18 else 0.0
    achieved_bpw = used_bits / float(total_numel)

    return AllocationResult(
        rates=assigned,
        achieved_bpw=achieved_bpw,
        target_bpw=float(target_avg_bpw),
        expected_kl=expected_kl,
        uniform_baseline_kl=baseline_kl,
        kl_reduction_ratio=reduction,
        lambda_cutoff=lambda_cutoff,
        total_numel=total_numel,
        total_bits=used_bits,
    )
