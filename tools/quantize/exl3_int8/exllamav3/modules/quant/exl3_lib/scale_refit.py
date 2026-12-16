from __future__ import annotations

import math
import torch
from ....util.hadamard import get_hadamard_dt


def _apply_block_had_l(x: torch.Tensor, had_dim: int) -> torch.Tensor:
    k, n = x.shape
    had = get_hadamard_dt(had_dim, x.device, x.dtype, 1.0 / math.sqrt(had_dim))
    return (had @ x.view(-1, had_dim, n)).view(k, n)


def _apply_block_had_r(x: torch.Tensor, had_dim: int) -> torch.Tensor:
    k, n = x.shape
    had = get_hadamard_dt(had_dim, x.device, x.dtype, 1.0 / math.sqrt(had_dim))
    return (x.view(k, -1, had_dim) @ had).view(k, n)


def reconstruct_unscaled_columns(
    weight_q: torch.Tensor,
    su: torch.Tensor,
    had_k: int = 128,
    had_n: int = 128,
) -> torch.Tensor:
    q = weight_q.to(torch.float32)
    su_col = su.reshape(-1, 1).to(device=q.device, dtype=torch.float32)
    q = _apply_block_had_l(q, had_k)
    q = q * su_col
    q = _apply_block_had_r(q, had_n)
    return q


def hessian_weighted_mse(
    weight_orig: torch.Tensor,
    weight_q_base: torch.Tensor,
    sv: torch.Tensor,
    H_in: torch.Tensor | None = None,
    H_out: torch.Tensor | None = None,
) -> float:
    w = weight_orig.to(torch.float64)
    q = weight_q_base.to(torch.float64)
    s = sv.reshape(1, -1).to(device=w.device, dtype=torch.float64)
    diff = w - q * s
    if H_in is not None:
        h_in = H_in.to(device=w.device, dtype=torch.float64)
        hd = h_in @ diff
    else:
        hd = diff
    if H_out is not None:
        h_out = H_out.to(device=w.device, dtype=torch.float64)
        return float(torch.sum((diff.T @ hd) * h_out).item())
    return float(torch.sum(diff * hd).item())


def _refit_1sided_from_gram(
    c_num: torch.Tensor,
    d_den: torch.Tensor,
    sv_init: torch.Tensor,
    *,
    fp16_round: bool,
    clamp_ratio: tuple[float, float],
    eps: float,
) -> tuple[torch.Tensor, dict]:
    s0_f64 = sv_init.reshape(-1).to(dtype=torch.float64)
    s0_eval = s0_f64.to(torch.float16).to(torch.float64) if fp16_round else s0_f64

    nonzero = s0_eval.abs() > 0.0
    valid = nonzero & (d_den > eps) & torch.isfinite(c_num) & torch.isfinite(d_den)

    s_opt = s0_f64.clone()
    if valid.any():
        raw = c_num[valid] / d_den[valid]
        ratio = raw / s0_f64[valid]
        lo, hi = clamp_ratio
        clamped = ratio.clamp(min=lo, max=hi) * s0_f64[valid]
        s_opt[valid] = clamped

    s_cand = s_opt.to(torch.float16).to(torch.float64) if fp16_round else s_opt
    delta_e = (s_cand - s0_eval) * (d_den * (s_cand + s0_eval) - 2.0 * c_num)
    accept = valid & torch.isfinite(s_cand) & (delta_e <= 0.0)

    s_final = torch.where(accept, s_cand, s0_eval)
    delta_total = float(torch.where(accept, delta_e, torch.zeros_like(delta_e)).sum().item())
    updated = int((accept & (s_final != s0_eval)).sum().item())
    return s_final.reshape(sv_init.shape).to(dtype=sv_init.dtype), {
        "delta_loss": delta_total,
        "channels_updated": updated,
        "total_channels": int(s0_f64.numel()),
    }


def refit_svh_hessian(
    weight_orig: torch.Tensor,
    weight_q_base: torch.Tensor,
    sv_init: torch.Tensor,
    H_in: torch.Tensor | None = None,
    H_out: torch.Tensor | None = None,
    *,
    fp16_round: bool = True,
    clamp_ratio: tuple[float, float] = (0.25, 4.0),
    eps: float = 1e-12,
    col_chunk: int = 1024,
) -> tuple[torch.Tensor, dict]:
    if weight_orig.shape != weight_q_base.shape or weight_orig.ndim != 2:
        raise ValueError(
            f"weight_orig {tuple(weight_orig.shape)} と weight_q_base {tuple(weight_q_base.shape)} の形状が一致しません"
        )
    k, n = weight_orig.shape
    if sv_init.numel() != n:
        raise ValueError(f"sv_init 要素数 {sv_init.numel()} が出力次元 {n} と一致しません")

    if col_chunk <= 0 or min(k, n) <= 0:
        raise ValueError("行列の各次元と列分割幅には正の値が必要です")
    if H_in is not None and H_in.shape != (k, k):
        raise ValueError("入力側 Hessian の形状が一致しません")
    if H_out is not None and H_out.shape != (n, n):
        raise ValueError("出力側 Hessian の形状が一致しません")
    if not torch.isfinite(sv_init).all().item():
        raise ValueError("初期出力スケールには有限値が必要です")
    if fp16_round:
        sv_init = sv_init.clamp(-65504.0, 65504.0)
    device = weight_q_base.device

    if H_out is None:
        c_num = torch.zeros(n, dtype=torch.float64, device=device)
        d_den = torch.zeros(n, dtype=torch.float64, device=device)
        w_energy = 0.0
        h_in = H_in.to(device=device, dtype=torch.float64) if H_in is not None else None
        for j0 in range(0, n, col_chunk):
            j1 = min(j0 + col_chunk, n)
            qc = weight_q_base[:, j0:j1].double()
            wc = weight_orig[:, j0:j1].to(device=device, dtype=torch.float64)
            hqc = h_in @ qc if h_in is not None else qc
            c_num[j0:j1] = (hqc * wc).sum(dim=0)
            d_den[j0:j1] = (hqc * qc).sum(dim=0)
            del hqc
            hwc = h_in @ wc if h_in is not None else wc
            w_energy += float((hwc * wc).sum().item())

        sv_refit, stats = _refit_1sided_from_gram(
            c_num,
            d_den,
            sv_init.to(device=device),
            fp16_round=fp16_round,
            clamp_ratio=clamp_ratio,
            eps=eps,
        )
        s0_eval = sv_init.reshape(-1).to(device=device, dtype=torch.float64)
        if fp16_round:
            s0_eval = s0_eval.to(torch.float16).to(torch.float64)
        loss_before = max(0.0, w_energy + float((d_den * s0_eval * s0_eval - 2.0 * c_num * s0_eval).sum().item()))
        loss_after = max(0.0, loss_before + stats["delta_loss"])
        rel_imp = (loss_before - loss_after) / loss_before if loss_before > eps else 0.0
        stats.update({
            "loss_before": loss_before,
            "loss_after": loss_after,
            "rel_improvement": rel_imp,
        })
        return sv_refit.to(device=sv_init.device), stats

    w64 = weight_orig.to(device=device, dtype=torch.float64)
    q64 = weight_q_base.double()
    h_out64 = H_out.to(device=device, dtype=torch.float64)
    h_out64 = 0.5 * (h_out64 + h_out64.T)
    if H_in is not None:
        h_in64 = H_in.to(device=device, dtype=torch.float64)
        hq64 = h_in64 @ q64
    else:
        hq64 = q64

    A = (q64.T @ hq64).mul_(h_out64)
    A = 0.5 * (A + A.T)
    b = ((hq64.T @ w64).mul_(h_out64)).sum(dim=1)
    del hq64

    s0_f64 = sv_init.reshape(-1).to(device=device, dtype=torch.float64)
    s0_eval = s0_f64.to(torch.float16).to(torch.float64) if fp16_round else s0_f64
    active = (s0_eval != 0.0) & (A.diagonal() > eps)
    loss_before = hessian_weighted_mse(w64, q64, s0_eval, H_in, h_out64)

    s_final = s0_eval.clone()
    if active.any():
        idx = torch.where(active)[0]
        A_sub = A.index_select(0, idx).index_select(1, idx)
        b_sub = (b - A @ torch.where(active, 0.0, s0_eval)).index_select(0, idx)
        diag_scale = float(A_sub.diagonal().abs().mean().item())
        reg = max(eps, 1e-10 * diag_scale)
        solved = False
        s_sub = None
        for scale_mul in (1.0, 1e2, 1e4, 1e6):
            A_reg = A_sub.clone()
            A_reg.diagonal().add_(reg * scale_mul)
            L, info = torch.linalg.cholesky_ex(A_reg, check_errors=False)
            if int(info.item()) == 0:
                s_sub = torch.cholesky_solve(b_sub.unsqueeze(1), L).squeeze(1)
                if torch.isfinite(s_sub).all().item():
                    solved = True
                    break
        if solved and s_sub is not None:
            lo, hi = clamp_ratio
            s0_sub = s0_f64.index_select(0, idx)
            ratio = (s_sub / s0_sub).clamp(min=lo, max=hi)
            s_cand = s0_eval.clone()
            cand_sub = ratio * s0_sub
            if fp16_round:
                cand_sub = cand_sub.to(torch.float16).to(torch.float64)
            s_cand[idx] = cand_sub
            loss_cand = hessian_weighted_mse(w64, q64, s_cand, H_in, h_out64)
            if math.isfinite(loss_cand) and loss_cand <= loss_before:
                s_final = s_cand

    loss_after = hessian_weighted_mse(w64, q64, s_final, H_in, h_out64)
    rel_imp = (loss_before - loss_after) / loss_before if loss_before > eps else 0.0
    updated = int((s_final != s0_eval).sum().item())
    return s_final.reshape(sv_init.shape).to(device=sv_init.device, dtype=sv_init.dtype), {
        "loss_before": loss_before,
        "loss_after": loss_after,
        "delta_loss": loss_after - loss_before,
        "rel_improvement": rel_imp,
        "channels_updated": updated,
        "total_channels": int(s0_f64.numel()),
    }


def refit_svh_from_regularized(
    weight_r: torch.Tensor,
    weight_q: torch.Tensor,
    su: torch.Tensor,
    sv: torch.Tensor,
    H_rot: torch.Tensor | None,
    sigma_u: torch.Tensor | None,
    H_out: torch.Tensor | None = None,
    *,
    had_k: int = 128,
    had_n: int = 128,
    fp16_round: bool = True,
    clamp_ratio: tuple[float, float] = (0.25, 4.0),
) -> tuple[torch.Tensor, dict]:
    device = weight_q.device
    su_col = su.reshape(-1, 1).to(device=device, dtype=torch.float32)
    sv_row = sv.reshape(1, -1).to(device=device, dtype=torch.float32)

    if (H_rot is None) != (sigma_u is None):
        raise ValueError("回転済み Hessian と入力符号は同時に指定してください")
    if weight_r.shape != weight_q.shape or weight_q.ndim != 2:
        raise ValueError("量子化前後の重みの形状が一致しません")
    k, n = weight_q.shape
    if su.numel() != k or sv.numel() != n or k % had_k or n % had_n:
        raise ValueError("重み、スケール、Hadamard 幅が一致しません")
    chunk = max(1, 1024 // had_n) * had_n
    if H_out is None and n > chunk:
        h64 = H_rot.to(device=device, dtype=torch.float64) if H_rot is not None else None
        scales = []
        stats = dict(loss_before=0.0, loss_after=0.0, delta_loss=0.0, channels_updated=0, total_channels=0)
        for start in range(0, n, chunk):
            cols = slice(start, start + chunk)
            result, part = refit_svh_from_regularized(
                weight_r[:, cols], weight_q[:, cols], su_col, sv_row[:, cols], h64, sigma_u,
                had_k=had_k, had_n=had_n, fp16_round=fp16_round, clamp_ratio=clamp_ratio,
            )
            scales.append(result)
            for key in stats:
                stats[key] += part[key]
        stats["rel_improvement"] = -stats["delta_loss"] / stats["loss_before"] if stats["loss_before"] > 0 else 0.0
        return torch.cat(scales, dim=1).reshape_as(sv).to(sv), stats

    suh = su_col.half().float() if fp16_round else su_col
    if not torch.isfinite(suh).all().item():
        raise ValueError("入力スケールを有限値で保存できません")
    q_base = reconstruct_unscaled_columns(weight_q, suh, had_k=had_k, had_n=had_n)
    w_base = reconstruct_unscaled_columns(weight_r, su_col, had_k=had_k, had_n=had_n)
    w_orig = w_base * sv_row

    if H_rot is None or sigma_u is None:
        return refit_svh_hessian(
            w_orig,
            q_base,
            sv,
            H_in=None,
            H_out=H_out,
            fp16_round=fp16_round,
            clamp_ratio=clamp_ratio,
        )

    sig = sigma_u.reshape(-1, 1).to(device=device, dtype=torch.float32)
    q_proj = _apply_block_had_l(q_base * sig, had_k)
    w_proj = _apply_block_had_l(w_orig * sig, had_k)
    return refit_svh_hessian(
        w_proj,
        q_proj,
        sv,
        H_in=H_rot.to(device=device),
        H_out=H_out,
        fp16_round=fp16_round,
        clamp_ratio=clamp_ratio,
    )
