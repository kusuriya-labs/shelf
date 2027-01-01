import argparse
import json
import math
import pathlib
import numpy as np
import torch


def sum_asc_f64(arr: np.ndarray) -> float:
    flat = np.ascontiguousarray(arr, dtype=np.float64).ravel()
    total = 0.0
    for v in flat.tolist():
        total += v
    return total


def sum_rows_asc_f64(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float64)
    shape = a.shape
    a2 = a.reshape(-1, shape[-1])
    out = np.empty(a2.shape[0], dtype=np.float64)
    for i in range(a2.shape[0]):
        s = 0.0
        for v in a2[i].tolist():
            s += v
        out[i] = s
    return out.reshape(shape[:-1])


def expand_quad4x(tb: np.ndarray) -> np.ndarray:
    k_base = tb.shape[0]
    tp = np.empty((k_base * 4, 2), dtype=np.float64)
    for s1 in range(2):
        m1 = -1.0 if s1 else 1.0
        for s0 in range(2):
            m0 = -1.0 if s0 else 1.0
            off = (s1 * 2 + s0) * k_base
            tp[off : off + k_base, 0] = tb[:, 0] * m0
            tp[off : off + k_base, 1] = tb[:, 1] * m1
    return tp


def kmeans_q1(points_q1: np.ndarray, k_base: int, seed: int, iters: int = 80) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    n = points_q1.shape[0]
    centers = np.empty((k_base, 2), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = points_q1[first]
    d2 = np.sum((points_q1 - centers[0]) ** 2, axis=1)
    for k in range(1, k_base):
        probs = d2 / sum_asc_f64(d2)
        idx = int(rng.choice(n, p=probs))
        centers[k] = points_q1[idx]
        nd2 = np.sum((points_q1 - centers[k]) ** 2, axis=1)
        d2 = np.minimum(d2, nd2)

    pts_t = torch.from_numpy(points_q1.astype(np.float32)).cuda()
    for _ in range(iters):
        c_t = torch.from_numpy(centers.astype(np.float32)).cuda()
        dist = torch.cdist(pts_t, c_t)
        assign = torch.argmin(dist, dim=1).cpu().numpy()
        for k in range(k_base):
            mask = assign == k
            cnt = int(np.count_nonzero(mask))
            if cnt > 0:
                sub = points_q1[mask]
                centers[k, 0] = sum_asc_f64(sub[:, 0]) / cnt
                centers[k, 1] = sum_asc_f64(sub[:, 1]) / cnt
    order = np.argsort(centers[:, 0] ** 2 + centers[:, 1] ** 2)
    return centers[order]


def init_antipodal_td(s_count: int, sd: float, seed: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed + 7919))
    half = s_count // 2
    cand = rng.standard_normal((4096, 8)).astype(np.float64)
    norms = np.sqrt(sum_rows_asc_f64(cand * cand))
    cand = cand / norms[:, None]
    chosen = np.empty((half, 8), dtype=np.float64)
    chosen[0] = cand[0]
    best_sim = np.abs(cand @ chosen[0])
    for i in range(1, half):
        idx = int(np.argmin(best_sim))
        chosen[i] = cand[idx]
        sim = np.abs(cand @ chosen[i])
        best_sim = np.maximum(best_sim, sim)
    td = np.vstack([chosen, -chosen])
    cur_rms = math.sqrt(sum_asc_f64(td * td) / td.size)
    return td * (sd / cur_rms)


def varlock_em(
    samples_8d: np.ndarray,
    k_base: int,
    s_count: int,
    alpha: float,
    sd: float,
    seed: int,
    iters: int = 18,
):
    pts_q1 = np.abs(samples_8d.reshape(-1, 2))
    tb = kmeans_q1(pts_q1, k_base, seed=seed) * alpha
    td = init_antipodal_td(s_count, sd, seed=seed)
    half = s_count // 2

    x_t = torch.from_numpy(samples_8d.astype(np.float32)).cuda()
    n = samples_8d.shape[0]
    batch = 4096

    for _ in range(iters):
        tb_t = torch.from_numpy(tb.astype(np.float32)).cuda()
        td_t = torch.from_numpy(td.astype(np.float32)).cuda()
        best_s = np.empty(n, dtype=np.int32)
        best_j = np.empty((n, 4), dtype=np.int32)
        best_sgn = np.empty((n, 4, 2), dtype=np.int8)

        for b0 in range(0, n, batch):
            b1 = min(b0 + batch, n)
            xb = x_t[b0:b1]
            res = xb[:, None, :] - td_t[None, :, :]
            res_p = res.view(b1 - b0, s_count, 4, 2)
            abs_p = torch.abs(res_p)
            diff = abs_p[:, :, :, None, :] - tb_t[None, None, None, :, :]
            d2 = (diff * diff).sum(dim=-1)
            min_d2, arg_j = torch.min(d2, dim=-1)
            tot_d2 = min_d2.sum(dim=-1)
            win_s = torch.argmin(tot_d2, dim=-1)
            idx_b = torch.arange(b1 - b0, device=xb.device)
            win_j = arg_j[idx_b, win_s]
            win_res = res_p[idx_b, win_s]
            win_sgn = torch.where(win_res < 0.0, -1, 1).to(torch.int8)
            best_s[b0:b1] = win_s.cpu().numpy()
            best_j[b0:b1] = win_j.cpu().numpy()
            best_sgn[b0:b1] = win_sgn.cpu().numpy()

        rec_p = tb[best_j] * best_sgn
        res_for_td = samples_8d - rec_p.reshape(n, 8)
        new_td = np.zeros_like(td)
        for s in range(half):
            m_pos = best_s == s
            m_neg = best_s == (s + half)
            c_pos = int(np.count_nonzero(m_pos))
            c_neg = int(np.count_nonzero(m_neg))
            cnt = c_pos + c_neg
            if cnt > 0:
                acc = np.zeros(8, dtype=np.float64)
                if c_pos > 0:
                    sub_p = res_for_td[m_pos]
                    for d in range(8):
                        acc[d] += sum_asc_f64(sub_p[:, d])
                if c_neg > 0:
                    sub_n = res_for_td[m_neg]
                    for d in range(8):
                        acc[d] -= sum_asc_f64(sub_n[:, d])
                new_td[s] = acc / cnt
                new_td[s + half] = -new_td[s]
            else:
                new_td[s] = td[s]
                new_td[s + half] = td[s + half]
        cur_rms = math.sqrt(sum_asc_f64(new_td * new_td) / new_td.size)
        if cur_rms > 0.0:
            td = new_td * (sd / cur_rms)

        res_for_tp = np.abs((samples_8d - td[best_s]).reshape(-1, 2))
        flat_j = best_j.reshape(-1)
        new_tb = tb.copy()
        for j in range(k_base):
            mask = flat_j == j
            cnt = int(np.count_nonzero(mask))
            if cnt > 0:
                sub = res_for_tp[mask]
                new_tb[j, 0] = sum_asc_f64(sub[:, 0]) / cnt
                new_tb[j, 1] = sum_asc_f64(sub[:, 1]) / cnt
        order = np.argsort(new_tb[:, 0] ** 2 + new_tb[:, 1] ** 2)
        tb = new_tb[order]

    return tb, td


def quantize_k_table(tb: np.ndarray, td: np.ndarray, c_base: float):
    tb_i = np.rint(tb / c_base).astype(np.int32)
    td_i = np.rint(td / c_base).astype(np.int32)
    t_max = int(np.max(np.abs(tb_i)))
    td_max = int(np.max(np.abs(td_i)))
    while t_max + td_max > 126:
        if t_max >= td_max:
            t_max -= 1
            tb_i = np.clip(tb_i, -t_max, t_max)
        else:
            td_max -= 1
            td_i = np.clip(td_i, -td_max, td_max)
        t_max = int(np.max(np.abs(tb_i)))
        td_max = int(np.max(np.abs(td_i)))
    b_d = td_max
    b_p = 128 - td_max
    tp_i = expand_quad4x(tb_i.astype(np.float64)).astype(np.int32)

    s_tp_u16 = np.empty(tp_i.shape[0], dtype=np.uint16)
    for c in range(tp_i.shape[0]):
        b0 = int(tp_i[c, 0]) + b_p
        b1 = int(tp_i[c, 1]) + b_p
        assert 2 <= b0 <= 254 - 2 * td_max
        assert 2 <= b1 <= 254 - 2 * td_max
        s_tp_u16[c] = (b0 & 0xFF) | ((b1 & 0xFF) << 8)

    s_td_u2 = np.empty((td_i.shape[0], 2), dtype=np.uint32)
    for s in range(td_i.shape[0]):
        vals = [int(td_i[s, i]) + b_d for i in range(8)]
        for v in vals:
            assert 0 <= v <= 2 * td_max
        w0 = vals[0] | (vals[1] << 8) | (vals[2] << 16) | (vals[3] << 24)
        w1 = vals[4] | (vals[5] << 8) | (vals[6] << 16) | (vals[7] << 24)
        s_td_u2[s, 0] = w0
        s_td_u2[s, 1] = w1

    exhaustive_diff = 0
    u_min, u_max = 255, 0
    kp = tp_i.shape[0]
    for s in range(td_i.shape[0]):
        for half_i in range(2):
            td_word = int(s_td_u2[s, half_i])
            td4 = td_i[s, half_i * 4 : half_i * 4 + 4]
            for c0 in range(kp):
                for c1 in range(kp):
                    tp_word = int(s_tp_u16[c0]) | (int(s_tp_u16[c1]) << 16)
                    u32 = (tp_word + td_word) & 0xFFFFFFFF
                    e0 = int(tp_i[c0, 0]) + int(td4[0]) + 128
                    e1 = int(tp_i[c0, 1]) + int(td4[1]) + 128
                    e2 = int(tp_i[c1, 0]) + int(td4[2]) + 128
                    e3 = int(tp_i[c1, 1]) + int(td4[3]) + 128
                    exp = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24)
                    if u32 != exp:
                        exhaustive_diff += 1
                    u_min = min(u_min, e0, e1, e2, e3)
                    u_max = max(u_max, e0, e1, e2, e3)

    assert exhaustive_diff == 0
    assert u_min >= 2 and u_max <= 254

    return {
        "tb_i": tb_i,
        "tp_i": tp_i,
        "td_i": td_i,
        "t_max": t_max,
        "td_max": td_max,
        "b_p": b_p,
        "b_d": b_d,
        "max_rec_int": t_max + td_max,
        "s_tp_u16": s_tp_u16,
        "s_td_u2": s_td_u2,
        "u_range": [u_min, u_max],
        "exhaustive_diff": exhaustive_diff,
        "c_base": c_base,
    }


def quantize_v_table(tb: np.ndarray, td: np.ndarray):
    tb_f16 = tb.astype(np.float16)
    tp_f16 = expand_quad4x(tb_f16.astype(np.float64)).astype(np.float16)
    td_f16 = td.astype(np.float16)

    tp_u16 = tp_f16.view(np.uint16)
    s_tp_h2 = (tp_u16[:, 0].astype(np.uint32)) | (tp_u16[:, 1].astype(np.uint32) << 16)

    td_u16 = td_f16.view(np.uint16)
    s_td_h8 = np.empty((td_f16.shape[0], 4), dtype=np.uint32)
    for s in range(td_f16.shape[0]):
        for p in range(4):
            s_td_h8[s, p] = int(td_u16[s, 2 * p]) | (int(td_u16[s, 2 * p + 1]) << 16)

    max_rec = 0.0
    for s in range(td_f16.shape[0]):
        for p in range(4):
            sums = (tp_f16 + td_f16[s, 2 * p : 2 * p + 2]).astype(np.float16)
            m = float(np.max(np.abs(sums.astype(np.float64))))
            if m > max_rec:
                max_rec = m

    return {
        "tb_f16": tb_f16,
        "tp_f16": tp_f16,
        "td_f16": td_f16,
        "s_tp_h2": s_tp_h2,
        "s_td_h8": s_td_h8,
        "max_rec": max_rec,
    }


def build_quad4x_lut(tb_f32: np.ndarray, g: int, r_lut: float):
    step = r_lut / g
    j1 = np.empty((g, g), dtype=np.uint8)
    for gy in range(g):
        y = (gy + 0.5) * step
        for gx in range(g):
            x = (gx + 0.5) * step
            d2 = (tb_f32[:, 0] - x) ** 2 + (tb_f32[:, 1] - y) ** 2
            j1[gy, gx] = int(np.argmin(d2))
    k_base = tb_f32.shape[0]
    nbr = np.empty((k_base, 2), dtype=np.uint8)
    for j in range(k_base):
        d2 = (tb_f32[:, 0] - tb_f32[j, 0]) ** 2 + (tb_f32[:, 1] - tb_f32[j, 1]) ** 2
        d2[j] = 1e30
        order = np.argsort(d2)
        nbr[j, 0] = int(order[0])
        nbr[j, 1] = int(order[1])
    return j1, nbr


def eval_codec(
    vecs: np.ndarray,
    tb_unit: np.ndarray,
    td_unit: np.ndarray,
    c_scale_mult: float,
    max_rec_denom: float,
    seed_mode: str,
    g: int,
    r_lut: float,
    is_4b: bool,
    add_spike_7sigma: bool = False,
):
    x = vecs.copy()
    if add_spike_7sigma:
        x[:, 0] = 7.0
    n_vec, dim = x.shape
    tb_f = tb_unit.astype(np.float64)
    td_f = td_unit.astype(np.float64)
    j1_lut, nbr = build_quad4x_lut(tb_f.astype(np.float32), g, r_lut)

    rms = np.sqrt(sum_rows_asc_f64(x * x) / dim)
    amax = np.max(np.abs(x), axis=1)
    s_raw = np.maximum(rms * c_scale_mult, amax / max_rec_denom)
    s_vec = np.clip(s_raw, 1e-7, 65504.0).astype(np.float16).astype(np.float64)
    y = x / s_vec[:, None]

    y_blks = y.reshape(-1, 16)
    s_count = td_f.shape[0]
    k_base = tb_f.shape[0]
    y_t = torch.from_numpy(y_blks.astype(np.float32)).cuda()
    tb_t = torch.from_numpy(tb_f.astype(np.float32)).cuda()
    td_t = torch.from_numpy(td_f.astype(np.float32)).cuda()
    j1_t = torch.from_numpy(j1_lut.astype(np.int64)).cuda()
    nbr_t = torch.from_numpy(nbr.astype(np.int64)).cuda()

    def run_half(y8_t: torch.Tensor, use_lut: bool):
        res = y8_t[:, None, :] - td_t[None, :, :]
        res_p = res.view(-1, s_count, 4, 2)
        abs_p = torch.abs(res_p)
        if not use_lut:
            diff = abs_p[:, :, :, None, :] - tb_t[None, None, None, :, :]
            d2 = (diff * diff).sum(dim=-1)
            min_d2, arg_j = torch.min(d2, dim=-1)
            return min_d2.sum(dim=-1), arg_j, res_p
        scale_g = g / r_lut
        gx = torch.clamp((abs_p[..., 0] * scale_g).to(torch.int64), 0, g - 1)
        gy = torch.clamp((abs_p[..., 1] * scale_g).to(torch.int64), 0, g - 1)
        j1 = j1_t[gy, gx]
        c_pt = tb_t[j1]
        d2 = ((abs_p - c_pt) ** 2).sum(dim=-1)
        return d2.sum(dim=-1), j1, res_p

    def decode_half(win_s, y8_t, use_lut):
        res = y8_t - td_t[win_s]
        res_p = res.view(-1, 4, 2)
        abs_p = torch.abs(res_p)
        sgn = torch.where(res_p < 0.0, -1.0, 1.0)
        if (not use_lut) or (not is_4b):
            diff = abs_p[:, :, None, :] - tb_t[None, None, :, :]
            d2 = (diff * diff).sum(dim=-1)
            win_j = torch.argmin(d2, dim=-1)
        else:
            scale_g = g / r_lut
            gx = torch.clamp((abs_p[..., 0] * scale_g).to(torch.int64), 0, g - 1)
            gy = torch.clamp((abs_p[..., 1] * scale_g).to(torch.int64), 0, g - 1)
            j0 = j1_t[gy, gx]
            j1 = nbr_t[j0, 0]
            j2 = nbr_t[j0, 1]
            cands = torch.stack([j0, j1, j2], dim=-1)
            pts = tb_t[cands]
            d2 = ((abs_p[:, :, None, :] - pts) ** 2).sum(dim=-1)
            best_k = torch.argmin(d2, dim=-1)
            win_j = torch.gather(cands, -1, best_k.unsqueeze(-1)).squeeze(-1)
        rec = (tb_t[win_j] * sgn).view(-1, 8) + td_t[win_s]
        return rec

    results = {}
    for mode_name, use_lut in [("exact", False), ("lut_t2", True)]:
        errA, _, _ = run_half(y_t[:, 0:8], use_lut)
        errB, _, _ = run_half(y_t[:, 8:16], use_lut)
        if seed_mode == "indep5":
            win_sA = torch.argmin(errA, dim=-1)
            win_sB = torch.argmin(errB, dim=-1)
        else:
            minA_g = []
            argA_g = []
            minB_g = []
            argB_g = []
            for g2 in range(4):
                slA = errA[:, g2 * 16 : (g2 + 1) * 16]
                mA, aA = torch.min(slA, dim=-1)
                minA_g.append(mA)
                argA_g.append(aA + g2 * 16)
                idxB = torch.tensor([g2 + 4 * k for k in range(16)], device=y_t.device)
                slB = errB[:, idxB]
                mB, aB = torch.min(slB, dim=-1)
                minB_g.append(mB)
                argB_g.append(idxB[aB])
            tot_g = torch.stack([minA_g[k] + minB_g[k] for k in range(4)], dim=-1)
            win_g = torch.argmin(tot_g, dim=-1)
            allA = torch.stack(argA_g, dim=-1)
            allB = torch.stack(argB_g, dim=-1)
            idx_n = torch.arange(y_t.shape[0], device=y_t.device)
            win_sA = allA[idx_n, win_g]
            win_sB = allB[idx_n, win_g]

        recA = decode_half(win_sA, y_t[:, 0:8], use_lut)
        recB = decode_half(win_sB, y_t[:, 8:16], use_lut)
        rec_y = torch.cat([recA, recB], dim=-1).cpu().numpy().reshape(n_vec, dim).astype(np.float64)
        rec_x = rec_y * s_vec[:, None]
        diff = x - rec_x
        mse = sum_asc_f64(diff * diff) / diff.size
        results[mode_name] = mse
    return results


def format_c_array(name: str, ctype: str, values, per_line: int = 8, hex_fmt: bool = False) -> str:
    lines = [f"inline constexpr {ctype} {name}[{len(values)}] = {{"]
    for i in range(0, len(values), per_line):
        chunk = values[i : i + per_line]
        if hex_fmt:
            s = ", ".join(f"0x{int(v):X}u" for v in chunk)
        elif ctype == "float":
            s = ", ".join(f"{float(v):.8f}f" for v in chunk)
        elif ctype in ("uint32_t", "uint16_t", "uint8_t"):
            s = ", ".join(f"{int(v)}u" for v in chunk)
        else:
            s = ", ".join(str(int(v)) for v in chunk)
        lines.append(f"    {s},")
    lines.append("};")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-header",
        default="/home/zen/work/shelf/include/shelf/kernels/fused/detail/sr_kv_tables.h",
    )
    parser.add_argument(
        "--out-json",
        default="/home/zen/work/shelf/build/sr_kv_tables_report.json",
    )
    args = parser.parse_args()

    rng_train = np.random.Generator(np.random.PCG64(1103))
    train_8d = rng_train.standard_normal((65536, 8)).astype(np.float64)

    rng_val = np.random.Generator(np.random.PCG64(2207))
    val_vecs = rng_val.standard_normal((256, 256)).astype(np.float64)

    rng_eval = np.random.Generator(np.random.PCG64(202612045 + 202612046))
    eval_vecs = rng_eval.standard_normal((256, 256)).astype(np.float64)

    specs = [
        ("k3_indep5", 3, "k", "indep5", 8, 32, 0.88, 0.45, 0.036, 32),
        ("k3_ov424", 3, "k", "ov424", 8, 64, 0.84, 0.45, 0.036, 32),
        ("k4_indep5", 4, "k", "indep5", 32, 32, 0.86, 0.34, 0.032, 48),
        ("k4_ov424", 4, "k", "ov424", 32, 64, 0.86, 0.34, 0.032, 48),
        ("v3_indep5", 3, "v", "indep5", 8, 32, 0.88, 0.45, 1.0, 32),
        ("v3_ov424", 3, "v", "ov424", 8, 64, 0.84, 0.45, 1.0, 32),
        ("v4_indep5", 4, "v", "indep5", 32, 32, 0.86, 0.28, 1.0, 48),
        ("v4_ov424", 4, "v", "ov424", 32, 64, 0.86, 0.28, 1.0, 48),
    ]

    v4_ov_candidates = {}
    for sd_try in [0.28, 0.34]:
        tb_t, td_t = varlock_em(train_8d, 32, 64, 0.86, sd_try, seed=1103)
        vq_t = quantize_v_table(tb_t, td_t)
        r_lut_t = float(np.max(vq_t["tb_f16"].astype(np.float64)) * 1.12)
        ev = eval_codec(
            val_vecs,
            vq_t["tb_f16"].astype(np.float64),
            vq_t["td_f16"].astype(np.float64),
            1.0,
            vq_t["max_rec"],
            "ov424",
            48,
            r_lut_t,
            True,
        )
        v4_ov_candidates[sd_try] = ev
        print(f"[val check] v4_ov424 sd={sd_try}: exact={ev['exact']:.6f}, lut_t2={ev['lut_t2']:.6f}, max_rec={vq_t['max_rec']:.4f}")

    best_v4_ov_sd = 0.28 if v4_ov_candidates[0.28]["exact"] <= v4_ov_candidates[0.34]["exact"] else 0.34
    specs = [
        (name, bits, kind, mode, kb, sc, alpha, best_v4_ov_sd if name == "v4_ov424" else sd, cb, g)
        for (name, bits, kind, mode, kb, sc, alpha, sd, cb, g) in specs
    ]

    tables = {}
    report = {"v4_ov424_sd_val_check": {str(k): v for k, v in v4_ov_candidates.items()}, "chosen_v4_ov424_sd": best_v4_ov_sd, "configs": {}}

    for name, bits, kind, mode, k_base, s_count, alpha, sd, c_base, g in specs:
        tb, td = varlock_em(train_8d, k_base, s_count, alpha, sd, seed=1103)
        if kind == "k":
            q = quantize_k_table(tb, td, c_base)
            tb_unit = q["tb_i"].astype(np.float64)
            td_unit = q["td_i"].astype(np.float64)
            max_rec_denom = float(q["max_rec_int"])
            c_mult = c_base
        else:
            q = quantize_v_table(tb, td)
            tb_unit = q["tb_f16"].astype(np.float64)
            td_unit = q["td_f16"].astype(np.float64)
            max_rec_denom = float(q["max_rec"])
            c_mult = 1.0

        best_rlut = None
        best_val_mse = 1e30
        max_tb = float(np.max(tb_unit))
        for mult in [1.05, 1.10, 1.15, 1.20, 1.25]:
            cand_r = max_tb * mult
            ev = eval_codec(val_vecs, tb_unit, td_unit, c_mult, max_rec_denom, mode, g, cand_r, bits == 4)
            if ev["lut_t2"] < best_val_mse:
                best_val_mse = ev["lut_t2"]
                best_rlut = cand_r

        ev_iso = eval_codec(eval_vecs, tb_unit, td_unit, c_mult, max_rec_denom, mode, g, best_rlut, bits == 4, False)
        ev_spk = eval_codec(eval_vecs, tb_unit, td_unit, c_mult, max_rec_denom, mode, g, best_rlut, bits == 4, True)
        j1_lut, nbr = build_quad4x_lut(tb_unit.astype(np.float32), g, best_rlut)

        tables[name] = {
            "bits": bits,
            "kind": kind,
            "mode": mode,
            "k_base": k_base,
            "s_count": s_count,
            "g": g,
            "r_lut": best_rlut,
            "c_base": c_base,
            "max_rec_denom": max_rec_denom,
            "q": q,
            "tb_unit_f32": tb_unit.astype(np.float32),
            "td_unit_f32": td_unit.astype(np.float32),
            "j1_lut": j1_lut,
            "nbr": nbr,
        }
        cfg_rep = {
            "bits": bits,
            "kind": kind,
            "mode": mode,
            "alpha": alpha,
            "sd": sd,
            "c_base": c_base,
            "g": g,
            "r_lut": best_rlut,
            "max_rec_denom": max_rec_denom,
            "iso_exact_mse": ev_iso["exact"],
            "iso_lut_t2_mse": ev_iso["lut_t2"],
            "spike7_lut_t2_mse": ev_spk["lut_t2"],
            "lut_overhead_pct": (ev_iso["lut_t2"] / ev_iso["exact"] - 1.0) * 100.0,
        }
        if kind == "k":
            cfg_rep["t_max"] = q["t_max"]
            cfg_rep["td_max"] = q["td_max"]
            cfg_rep["b_p"] = q["b_p"]
            cfg_rep["b_d"] = q["b_d"]
            cfg_rep["u_range"] = q["u_range"]
            cfg_rep["exhaustive_diff"] = q["exhaustive_diff"]
        report["configs"][name] = cfg_rep
        print(
            f"{name:10s} | exact={ev_iso['exact']:.6f} lut_t2={ev_iso['lut_t2']:.6f} "
            f"(+{cfg_rep['lut_overhead_pct']:.2f}%) spike7={ev_spk['lut_t2']:.6f} "
            f"max_rec={max_rec_denom:.3f} r_lut={best_rlut:.3f}"
        )

    out_lines = [
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        "namespace shelf::kernel::detail::sr_kv {",
        "",
        "struct SrKvKTableMeta {",
        "    uint32_t k_base;",
        "    uint32_t k_p;",
        "    uint32_t s_count;",
        "    uint32_t t_max;",
        "    uint32_t td_max;",
        "    uint32_t b_p;",
        "    uint32_t b_d;",
        "    uint32_t max_rec_int;",
        "    uint32_t lut_g;",
        "    float c_base;",
        "    float r_lut;",
        "    float inv_step;",
        "};",
        "",
        "struct SrKvVTableMeta {",
        "    uint32_t k_base;",
        "    uint32_t k_p;",
        "    uint32_t s_count;",
        "    uint32_t lut_g;",
        "    float max_rec;",
        "    float r_lut;",
        "    float inv_step;",
        "};",
        "",
    ]

    for name, info in tables.items():
        q = info["q"]
        k_base = info["k_base"]
        k_p = k_base * 4
        s_count = info["s_count"]
        g = info["g"]
        r_lut = info["r_lut"]
        inv_step = g / r_lut
        if info["kind"] == "k":
            out_lines.append(
                f"inline constexpr SrKvKTableMeta kMeta_{name} = {{"
                f"{k_base}u, {k_p}u, {s_count}u, {q['t_max']}u, {q['td_max']}u, "
                f"{q['b_p']}u, {q['b_d']}u, {q['max_rec_int']}u, {g}u, "
                f"{info['c_base']:.8f}f, {r_lut:.8f}f, {inv_step:.8f}f}};"
            )
            out_lines.append(format_c_array(f"kTpU16_{name}", "uint16_t", q["s_tp_u16"].tolist(), 8, True))
            out_lines.append(format_c_array(f"kTdU32_{name}", "uint32_t", q["s_td_u2"].ravel().tolist(), 8, True))
            out_lines.append(format_c_array(f"kTbF32_{name}", "float", info["tb_unit_f32"].ravel().tolist(), 8, False))
            out_lines.append(format_c_array(f"kTdF32_{name}", "float", info["td_unit_f32"].ravel().tolist(), 8, False))
            out_lines.append(format_c_array(f"kLutJ1_{name}", "uint8_t", info["j1_lut"].ravel().tolist(), 16, False))
            out_lines.append(format_c_array(f"kNbr2_{name}", "uint8_t", info["nbr"].ravel().tolist(), 16, False))
            out_lines.append("")
        else:
            out_lines.append(
                f"inline constexpr SrKvVTableMeta kMeta_{name} = {{"
                f"{k_base}u, {k_p}u, {s_count}u, {g}u, "
                f"{q['max_rec']:.8f}f, {r_lut:.8f}f, {inv_step:.8f}f}};"
            )
            out_lines.append(format_c_array(f"kTpH2_{name}", "uint32_t", q["s_tp_h2"].tolist(), 8, True))
            out_lines.append(format_c_array(f"kTdH8_{name}", "uint32_t", q["s_td_h8"].ravel().tolist(), 8, True))
            out_lines.append(format_c_array(f"kTbF32_{name}", "float", info["tb_unit_f32"].ravel().tolist(), 8, False))
            out_lines.append(format_c_array(f"kTdF32_{name}", "float", info["td_unit_f32"].ravel().tolist(), 8, False))
            out_lines.append(format_c_array(f"kLutJ1_{name}", "uint8_t", info["j1_lut"].ravel().tolist(), 16, False))
            out_lines.append(format_c_array(f"kNbr2_{name}", "uint8_t", info["nbr"].ravel().tolist(), 16, False))
            out_lines.append("")

    out_lines.append("}")
    out_lines.append("")

    out_header = pathlib.Path(args.out_header)
    out_header.parent.mkdir(parents=True, exist_ok=True)
    out_header.write_text("\n".join(out_lines), encoding="utf-8")

    out_json = pathlib.Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_header} and {out_json}")


if __name__ == "__main__":
    main()
