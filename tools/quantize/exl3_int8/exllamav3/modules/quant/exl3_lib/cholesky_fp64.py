from __future__ import annotations

from contextlib import contextmanager
import math
import threading
import torch

_ROCSOLVER_LOCK = threading.Lock()


def synchronize_after_error(device, error):
    try:
        torch.cuda.synchronize(device)
    except Exception as sync_error:
        message = f"{device} の同期にも失敗しました: {sync_error}"
        if hasattr(error, "add_note"):
            error.add_note(message)
        else:
            error.__notes__ = [*getattr(error, "__notes__", ()), message]


@contextmanager
def solver_guard(tensor):
    if not tensor.is_cuda or getattr(torch.version, "hip", None) is None:
        yield
        return
    with _ROCSOLVER_LOCK, torch.cuda.device(tensor.device):
        try:
            yield
        except BaseException as error:
            synchronize_after_error(tensor.device, error)
            raise
        else:
            torch.cuda.synchronize(tensor.device)


def _validate_square_hessian(H: torch.Tensor) -> None:
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] == 0:
        raise ValueError(f"Hessian 行列は空でない正方行列である必要があります: {tuple(H.shape)}")
    if not H.is_floating_point():
        raise ValueError("Hessian 行列には浮動小数点数が必要です")
    lo, hi = torch.aminmax(H)
    if not (torch.isfinite(lo) & torch.isfinite(hi)).item():
        raise torch.linalg.LinAlgError("Hessian 行列に非有限値が含まれています")


def _cholesky_diag_cond_sqrt(L: torch.Tensor) -> float:
    diag = L.diagonal()
    d_min = float(diag.min().item())
    d_max = float(diag.max().item())
    if not (math.isfinite(d_min) and math.isfinite(d_max)) or d_min <= 0.0:
        return math.inf
    return d_max / d_min


def damped_cholesky_fp64(
    H: torch.Tensor,
    *,
    sigma_reg: float = 0.025,
    max_retries: int = 10,
    max_cond_sqrt: float = 1e7,
    already_damped: bool = True,
    on_first_failure=None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    _validate_square_hessian(H)
    if sigma_reg < 0.0 or not math.isfinite(sigma_reg):
        raise ValueError(f"sigma_reg は 0 以上の有限数である必要があります: {sigma_reg}")
    if max_retries < 0:
        raise ValueError(f"max_retries は 0 以上である必要があります: {max_retries}")
    if max_cond_sqrt <= 0.0 or not math.isfinite(max_cond_sqrt):
        raise ValueError(f"max_cond_sqrt は正の有限数である必要があります: {max_cond_sqrt}")

    H64 = torch.empty_like(H, dtype=torch.float64, memory_format=torch.contiguous_format)
    for start in range(0, H.shape[0], 512):
        rows = slice(start, start + 512)
        H64[rows].copy_(H[rows]).mul_(0.5).add_(H.T[rows], alpha=0.5)

    sigma = float(sigma_reg)
    diag_mean_cur = float(H64.diagonal().mean().item())
    if not already_damped:
        base_mean = diag_mean_cur
        if base_mean <= 0.0:
            base_mean = float(H64.diagonal().abs().mean().item())
        if base_mean == 0.0:
            base_mean = 1.0
        H64.diagonal().add_(base_mean * sigma)
        damping_added = base_mean * sigma
    else:
        base_mean = diag_mean_cur / (1.0 + sigma)
        damping_added = 0.0

    if base_mean <= 0.0:
        base_mean = max(abs(float(H64.amin())), float(H64.amax()), 1.0)

    first_fail_reported = False
    for attempt in range(max_retries + 1):
        with solver_guard(H64):
            L64, info = torch.linalg.cholesky_ex(H64, check_errors=False)
        ok = int(info.item()) == 0 and bool(torch.isfinite(L64).all().item())
        if not ok and H64.is_cuda:
            L64_cpu, info_cpu = torch.linalg.cholesky_ex(H64.cpu(), check_errors=False)
            if int(info_cpu.item()) == 0 and bool(torch.isfinite(L64_cpu).all().item()):
                L64 = L64_cpu.to(device=H64.device)
                ok = True
        cond_sqrt = _cholesky_diag_cond_sqrt(L64) if ok else math.inf
        if ok and cond_sqrt <= max_cond_sqrt:
            return L64, H64, {
                "retries": attempt,
                "sigma_used": sigma,
                "cond_diag_ratio": cond_sqrt,
                "damping_added": damping_added,
            }

        del L64
        if not first_fail_reported:
            first_fail_reported = True
            if on_first_failure is not None:
                on_first_failure(H64)

        if attempt == max_retries:
            raise torch.linalg.LinAlgError(
                f"FP64 Cholesky 分解が収束しませんでした (retries={max_retries}, sigma_reg={sigma:g}, cond_sqrt={cond_sqrt:g})"
            )

        next_sigma = max(0.025, 2.0 * sigma)
        delta = base_mean * (next_sigma - sigma)
        H64.diagonal().add_(delta)
        damping_added += delta
        sigma = next_sigma

    raise torch.linalg.LinAlgError("FP64 Cholesky 分解に失敗しました")


def hinv_onepass_fp64(
    H: torch.Tensor,
    *,
    sigma_reg: float = 0.025,
    max_retries: int = 10,
    max_cond_sqrt: float = 1e7,
    already_damped: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    L64, H64, stats = damped_cholesky_fp64(
        H,
        sigma_reg=sigma_reg,
        max_retries=max_retries,
        max_cond_sqrt=max_cond_sqrt,
        already_damped=already_damped,
    )
    with solver_guard(L64):
        H_inv = torch.cholesky_inverse(L64, upper=False)
    if not torch.isfinite(torch.stack(torch.aminmax(H_inv))).all().item():
        raise torch.linalg.LinAlgError("逆行列に非有限値が含まれています")
    stats = dict(stats, H_damped=H64)
    return H_inv, L64, stats


def block_ldl_fp64(
    H: torch.Tensor,
    b: int = 16,
    *,
    sigma_reg: float = 0.025,
    max_retries: int = 10,
    max_cond_sqrt: float = 1e7,
    already_damped: bool = True,
    on_first_failure=None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if H.ndim != 2:
        raise ValueError("Hessian 行列は 2 次元である必要があります")
    n = H.shape[0]
    if b <= 0 or n % b != 0:
        raise ValueError(f"ブロック幅 b={b} が行列サイズ n={n} を割り切れません")

    L64, H64, stats = damped_cholesky_fp64(
        H,
        sigma_reg=sigma_reg,
        max_retries=max_retries,
        max_cond_sqrt=max_cond_sqrt,
        already_damped=already_damped,
        on_first_failure=on_first_failure,
    )

    m = n // b
    eye_b = torch.eye(b, dtype=torch.float64, device=L64.device)
    H_damped = H64.to(dtype=H.dtype)
    del H64
    for i in range(m):
        r0 = i * b
        r1 = r0 + b
        if r1 < n:
            diag_blk = L64[r0:r1, r0:r1]
            sub_col = L64[r1:, r0:r1]
            with solver_guard(L64):
                solved = torch.linalg.solve_triangular(diag_blk, sub_col, upper=False, left=False)
            if not torch.isfinite(solved).all().item():
                raise torch.linalg.LinAlgError(
                    f"ブロック LDLQ の三角行列解に非有限値が含まれています: block={i}"
                )
            L64[r1:, r0:r1] = solved

        L64[r0:r1, r0:r1] = eye_b

    factor = L64.to(dtype=H.dtype, memory_format=torch.contiguous_format)
    for matrix in (factor, H_damped):
        if not torch.isfinite(torch.stack(torch.aminmax(matrix))).all().item():
            raise torch.linalg.LinAlgError("ブロック LDLQ の型変換で非有限値が発生しました")
    return factor, H_damped, stats
