"""6 実文書 x 256 位置の logits dump を FP64 で集計し、文書を標本とした PPL 差と片側 95% 上限を出力する。

usage: quality_metrics.py BASELINE_DIR BASELINE_SUFFIX CANDIDATE_DIR CANDIDATE_SUFFIX
dump 名は <文書>.<suffix>。非劣性の判定は PPL 比の差 ±0.5% 以内かつ片側 95% 上限 < +0.5%。
"""
from pathlib import Path
from statistics import mean, stdev
import math
import struct
import sys
import numpy as np

DOCS = ("design", "perf", "compute", "server", "spec", "cache")
T95_DF5 = 2.0150483733330233


def data(path, first):
    with path.open("rb") as f:
        assert struct.unpack("<8sIIQII", f.read(32)) == (b"PSQUAL01", 1, 200058, 256, 0, first)
    ds = np.dtype([("target", "<i4"), ("position", "<u4"), ("logits", "<f4", (200058,))])
    assert path.stat().st_size == 32 + 256 * ds.itemsize
    records = np.memmap(path, mode="r", dtype=ds, offset=32, shape=(256,))
    assert np.array_equal(records["position"], np.arange(first, first + 256))
    return records


def main(base_dir, base_suffix, cand_dir, cand_suffix):
    rows = []
    for name in DOCS:
        first = 1025 if name in ("perf", "server", "cache") else 513
        baseline = data(Path(base_dir) / f"{name}.{base_suffix}", first)
        candidate = data(Path(cand_dir) / f"{name}.{cand_suffix}", first)
        assert np.array_equal(baseline["target"], candidate["target"])
        totals = []
        for row_a, row_b in zip(baseline, candidate):
            p, q = (r["logits"].astype(np.float64) for r in (row_a, row_b))
            assert np.isfinite(p).all() and np.isfinite(q).all()
            t = row_a["target"]
            pa, qa = p.argmax(), q.argmax()
            p -= p[pa]
            q -= q[qa]
            p -= np.log(np.exp(p).sum())
            q -= np.log(np.exp(q).sum())
            totals.append((-p[t], -q[t], pa == qa, np.sum(np.exp(p) * (p - q))))
        da, db, top, kl = np.mean(totals, axis=0)
        rows.append((da, db, db - da))
        print(f"{name} base_ppl {math.exp(da):.6f} cand_ppl {math.exp(db):.6f} diff% {100 * math.expm1(db - da):+.3f} "
              f"top1 {int(round(256 * top))}/256 kl {kl:.6g}")
    ma, mb, md = map(mean, zip(*rows))
    sd = stdev(d for _, _, d in rows)
    upper = md + T95_DF5 * sd / math.sqrt(len(rows))
    ok = math.log1p(-.005) <= md <= math.log1p(.005) and upper < math.log1p(.005)
    print(f"pooled base {math.exp(ma):.6f} cand {math.exp(mb):.6f} diff% {100 * math.expm1(md):+.3f}")
    print(f"doc_sd {sd:.6g} upper_NLL {upper:.6g} upper_pct {100 * math.expm1(upper):+.3f} pass {ok}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
