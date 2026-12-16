from __future__ import annotations

import math
from pathlib import Path
import re
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from ....util.hadamard import get_hadamard_dt
from .cholesky_fp64 import block_ldl_fp64

TWOSIDED_TARGET_MODES = ("down", "dense_out", "down_and_dense_out", "all")
_DOWN_TAILS = frozenset({"down_proj", "w2", "down"})
_DENSE_OUT_TAILS = frozenset({"o_proj", "wo", "out_proj", "down_proj", "w2", "down"})
_LAYER_PREFIX_RE = re.compile(r"^(.*?layers\.\d+)(?:\.|$)")


def is_twosided_target(key: str, mode: str = "down_and_dense_out") -> bool:
    if mode not in TWOSIDED_TARGET_MODES:
        raise ValueError(f"不正な two-sided 対象モードです: {mode}")
    if mode == "all":
        return True
    tail = key.rsplit(".", 1)[-1]
    is_expert = ".experts." in key
    if mode == "down":
        return tail in _DOWN_TAILS
    if mode == "dense_out":
        return (not is_expert) and (tail in _DENSE_OUT_TAILS)
    return (tail in _DOWN_TAILS) or ((not is_expert) and (tail in _DENSE_OUT_TAILS))


def layer_prefix_for_key(key: str) -> str | None:
    m = _LAYER_PREFIX_RE.match(key)
    return m.group(1) if m else None


class OutputHessianAccumulator:
    def __init__(self, dim: int, device: torch.device | str = "cpu"):
        if dim <= 0:
            raise ValueError(f"出力次元は正の整数である必要があります: {dim}")
        self.dim = int(dim)
        self.device = torch.device(device)
        self._sum = torch.zeros((self.dim, self.dim), dtype=torch.float64, device=self.device)
        self._weight_sum = 0.0
        self.num_rows = 0

    @torch.no_grad()
    def update(self, grad_out: torch.Tensor, mask: torch.Tensor | None = None) -> int:
        if grad_out.shape[-1] != self.dim:
            raise ValueError(f"出力勾配の末尾次元 {grad_out.shape[-1]} が {self.dim} と一致しません")
        g = grad_out.reshape(-1, self.dim).to(device=self.device, dtype=torch.float64)
        finite = torch.isfinite(g).all(dim=1)
        if mask is not None:
            m = mask.reshape(-1).to(device=self.device, dtype=torch.float64)
            if m.shape[0] != g.shape[0]:
                raise ValueError(f"マスク長 {m.shape[0]} がトークン数 {g.shape[0]} と一致しません")
            valid = finite & torch.isfinite(m) & (m > 0.0)
            if not valid.any():
                return 0
            g = g[valid]
            w = m[valid]
            wg = g * w.sqrt().unsqueeze(1)
            self._sum.addmm_(wg.T, wg)
            self._weight_sum += float(w.sum().item())
            count = int(g.shape[0])
            self.num_rows += count
            return count
        if not finite.all():
            g = g[finite]
        count = int(g.shape[0])
        if count == 0:
            return 0
        self._sum.addmm_(g.T, g)
        self._weight_sum += float(count)
        self.num_rows += count
        return count

    def finalize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self._weight_sum <= 0.0:
            return torch.eye(self.dim, dtype=dtype, device=self.device)
        h = self._sum / self._weight_sum
        h = 0.5 * (h + h.T)
        return h.to(dtype=dtype)


def save_h_out_map(h_out_map: dict[str, torch.Tensor], path: str | Path) -> None:
    payload = {}
    for key, mat in h_out_map.items():
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
            raise ValueError(f"H_out テンソル {key} は正方行列である必要があります: {tuple(mat.shape)}")
        if not torch.isfinite(mat).all().item():
            raise ValueError(f"H_out テンソル {key} に非有限値が含まれています")
        payload[key] = mat.detach().cpu().contiguous()
    save_file(payload, str(path))


def load_h_out_map(path: str | Path) -> dict[str, torch.Tensor]:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"H_out ファイルが存在しません: {path}")
    raw = load_file(str(p), device="cpu")
    if not raw:
        raise ValueError(f"H_out ファイルが空です: {path}")
    out = {}
    for key, mat in raw.items():
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
            raise ValueError(f"H_out テンソル {key} は正方行列である必要があります: {tuple(mat.shape)}")
        if not torch.isfinite(mat).all().item():
            raise ValueError(f"H_out テンソル {key} に非有限値が含まれています")
        out[key] = mat
    return out


def _h_out_keys(key: str):
    yield key
    prefix = layer_prefix_for_key(key)
    if prefix is not None:
        yield prefix
        idx = prefix.rsplit(".", 1)[-1]
        yield f"layers.{idx}"
        yield f"layer.{idx}"


def load_h_out_for_linears(path, linears, target_mode):
    result = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if not keys:
            raise ValueError("出力側 Hessian ファイルが空です")
        cache = {}
        for linear in linears:
            if not is_twosided_target(linear.key, target_mode):
                continue
            name = next((k for k in _h_out_keys(linear.key) if k in keys), None)
            if name is None:
                continue
            width = linear.out_features
            original = getattr(linear, "out_features_unpadded", width)
            cache_key = (name, width, original)
            if cache_key not in cache:
                mat = f.get_tensor(name)
                if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or not mat.is_floating_point():
                    raise ValueError(f"出力側 Hessian {name} には浮動小数点の正方行列が必要です")
                if mat.shape[0] not in (original, width):
                    if name == linear.key or target_mode != "all":
                        raise ValueError(f"出力側 Hessian {name} と {linear.key} の出力次元が一致しません")
                    continue
                if not torch.isfinite(mat).all().item():
                    raise ValueError(f"出力側 Hessian {name} に非有限値が含まれています")
                cache[cache_key] = resolve_h_out_for_key({name: mat}, linear.key, width, target_mode=target_mode)
            result[linear.key] = cache[cache_key]
    return result


def resolve_h_out_for_key(
    h_out_map: dict[str, torch.Tensor] | None,
    key: str,
    out_features: int,
    *,
    target_mode: str = "down_and_dense_out",
) -> torch.Tensor | None:
    if not h_out_map or not is_twosided_target(key, target_mode):
        return None
    mat = None
    for cand in _h_out_keys(key):
        if cand in h_out_map:
            mat = h_out_map[cand]
            break
    if mat is None:
        return None
    dim = mat.shape[0]
    if dim == out_features:
        return mat
    if dim < out_features:
        padded = torch.eye(out_features, dtype=mat.dtype, device=mat.device)
        diag_mean = float(mat.diagonal().mean().item())
        if math.isfinite(diag_mean) and diag_mean > 0.0:
            padded.mul_(diag_mean)
        padded[:dim, :dim] = mat
        return padded
    return None


def rotate_h_out(
    H_out: torch.Tensor,
    sv: torch.Tensor,
    had_n: int = 128,
) -> torch.Tensor:
    n = H_out.shape[0]
    if H_out.ndim != 2 or H_out.shape[1] != n:
        raise ValueError(f"H_out は正方行列である必要があります: {tuple(H_out.shape)}")
    if n % had_n != 0:
        raise ValueError(f"H_out 次元 {n} は Hadamard 幅 {had_n} の倍数である必要があります")
    device = sv.device
    h64 = H_out.to(device=device, dtype=torch.float64, copy=True)
    h64 = 0.5 * (h64 + h64.T)
    s = sv.reshape(-1).to(device=device, dtype=torch.float64)
    if s.shape[0] != n:
        raise ValueError(f"sv 長 {s.shape[0]} が H_out 次元 {n} と一致しません")
    h64.mul_(s.unsqueeze(1)).mul_(s.unsqueeze(0))
    had = get_hadamard_dt(had_n, device, torch.float64, 1.0 / math.sqrt(had_n))
    nb = n // had_n
    h64 = (had @ h64.view(nb, had_n, n)).view(n, n)
    h64 = (h64.view(n, nb, had_n) @ had).view(n, n)
    return 0.5 * (h64 + h64.T)


def prepare_twosided_output_factor(
    H_out: torch.Tensor,
    sv: torch.Tensor,
    *,
    had_n: int = 128,
    block_size: int = 16,
    sigma_reg: float = 0.025,
    max_cond_sqrt: float = 1e7,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    h_rot = rotate_h_out(H_out, sv, had_n=had_n)
    l_out, h_damped, stats = block_ldl_fp64(
        h_rot,
        b=block_size,
        sigma_reg=sigma_reg,
        max_cond_sqrt=max_cond_sqrt,
        already_damped=False,
    )
    return l_out.to(dtype=torch.float32), h_damped.to(dtype=torch.float32), stats


def twosided_objective(
    E: torch.Tensor,
    H_in: torch.Tensor,
    H_out: torch.Tensor,
) -> float:
    e64 = E.to(torch.float64)
    hi = H_in.to(device=e64.device, dtype=torch.float64)
    ho = H_out.to(device=e64.device, dtype=torch.float64)
    he = hi @ e64
    return float(torch.sum((e64.T @ he) * ho).item())


def ldlq_twosided(
    weight: torch.Tensor,
    L_in: torch.Tensor,
    L_out: torch.Tensor,
    tile_quantizer,
    *,
    block_size: int = 16,
    perm: torch.Tensor | None = None,
    perm_i: torch.Tensor | None = None,
    pb=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    size_k, size_n = weight.shape
    if min(size_k, size_n, block_size) <= 0:
        raise ValueError("重みの各次元とブロック幅には正の値が必要です")
    if size_k % block_size != 0 or size_n % block_size != 0:
        raise ValueError(f"weight 形状 {(size_k, size_n)} は block_size={block_size} の倍数である必要があります")
    if L_in.shape != (size_k, size_k):
        raise ValueError(f"L_in 形状 {tuple(L_in.shape)} が {(size_k, size_k)} と一致しません")
    if L_out.shape != (size_n, size_n):
        raise ValueError(f"L_out 形状 {tuple(L_out.shape)} が {(size_n, size_n)} と一致しません")

    device = L_in.device
    w_dev = weight.to(device=device, dtype=torch.float32)
    l_in = L_in.to(device=device, dtype=torch.float32)
    l_out = L_out.to(device=device, dtype=torch.float32)

    tiles_k = size_k // block_size
    tiles_n = size_n // block_size
    tile_elems = block_size * block_size

    acc_in = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    acc_out = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    weight_q = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    encoded = torch.zeros((tiles_k, tiles_n, tile_elems), dtype=torch.short, device=device)

    total_waves = tiles_k + tiles_n - 1
    done_waves = 0

    for diag in range(total_waves - 1, -1, -1):
        r_lo = max(0, diag - (tiles_n - 1))
        r_hi = min(tiles_k - 1, diag)
        coords = [(r, diag - r) for r in range(r_lo, r_hi + 1)]

        wave_tiles = torch.empty((len(coords), tile_elems), dtype=torch.float32, device=device)
        for idx, (r, c) in enumerate(coords):
            r0, r1 = r * block_size, (r + 1) * block_size
            c0, c1 = c * block_size, (c + 1) * block_size
            blk = w_dev[r0:r1, c0:c1] + acc_in[r0:r1, c0:c1] + acc_out[r0:r1, c0:c1]
            wave_tiles[idx] = blk.reshape(tile_elems)

        if perm is not None:
            wave_tiles = wave_tiles[:, perm]

        quant_w, quant_i = tile_quantizer(wave_tiles)

        if perm_i is not None:
            quant_w = quant_w[:, perm_i]

        for idx, (r, c) in enumerate(coords):
            r0, r1 = r * block_size, (r + 1) * block_size
            c0, c1 = c * block_size, (c + 1) * block_size
            q_blk = quant_w[idx].reshape(block_size, block_size)
            weight_q[r0:r1, c0:c1] = q_blk
            encoded[r, c] = quant_i[idx].to(dtype=torch.short)

            err_blk = w_dev[r0:r1, c0:c1] - q_blk
            v_blk = err_blk + acc_in[r0:r1, c0:c1]
            if r0 > 0:
                acc_in[:r0, c0:c1].addmm_(l_in[r0:r1, :r0].T, err_blk, alpha=1.0, beta=1.0)
            if c0 > 0:
                acc_out[r0:r1, :c0].addmm_(v_blk, l_out[c0:c1, :c0], alpha=1.0, beta=1.0)

        done_waves += 1
        if pb is not None:
            pb.update(min(tiles_k, int(round(done_waves * tiles_k / total_waves))))

    return weight_q.to(device=weight.device), encoded.to(device=weight.device)
