#!/usr/bin/env python3
"""One-time RDNA4 (R9700 gfx1201) hardware microbenchmark calibration driver.

Compiles tools/perf_model/calibrate_r9700.hip with ROCm 10.2 hipcc and builds
tools/perf_model/profiles/r9700_gfx1201.json (with documented rocm_dev PCIe P2P
link parameters for TP=2/4 modeling).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_SRC = HERE / "calibrate_r9700.hip"
DEFAULT_OUT = HERE / "profiles" / "r9700_gfx1201.json"

DOCUMENTED_ROCM_DEV_PCIE_P2P: dict[str, Any] = {
    "topology": "4x R9700 on 2 PCIe Gen4/Gen5 switches (sw0=[0,1], sw1=[2,3])",
    "same_switch_p2p_bw_gbps": 24.5,
    "cross_switch_p2p_bw_gbps": 18.0,
    "same_switch_oneway_lat_us": 2.4,
    "cross_switch_oneway_lat_us": 5.5,
    "allreduce_oneshot_sync_overhead_us": 4.2,
    "source": "Documented shelf TP=2/TP=4 PCIe Gen4/Gen5 P2P measurements",
}


def find_hipcc(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for cand in ("/opt/rocm/core-10.2/bin/hipcc", "/opt/rocm/core/bin/hipcc", "/opt/rocm/bin/hipcc"):
        if Path(cand).is_file():
            return cand
    return "hipcc"


def compile_calibrator(src: Path, out_bin: Path, arch: str = "gfx1201", hipcc: str | None = None) -> Path:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        find_hipcc(hipcc),
        "-O3",
        f"--offload-arch={arch}",
        "-Wall",
        "-Wextra",
        "-std=c++20",
        str(src),
        "-o",
        str(out_bin),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"hipcc compile failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    if proc.stderr.strip():
        print(f"[calibrate] compiler stderr:\n{proc.stderr.strip()}", file=sys.stderr)
    return out_bin


def build_profile_document(
    raw_measurement: dict[str, Any],
    arch: str = "gfx1201",
    src_path: Path | None = None,
    provenance: str = "measured",
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": "shelf.hw_profile.v1",
        "arch": arch,
        "provenance": provenance,
        "calibrated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if src_path is not None and src_path.is_file():
        doc["calibrator_sha256"] = hashlib.sha256(src_path.read_bytes()).hexdigest()
    doc.update(raw_measurement)
    doc["rocm_dev_pcie_p2p"] = dict(DOCUMENTED_ROCM_DEV_PCIE_P2P)
    return doc


def validate_profile(profile: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for section in (
        "device",
        "memory",
        "lds",
        "compute",
        "pair_overlap",
        "launch_sync",
        "coop_grid_barrier",
        "quant_gemv_bw",
        "kv_decode_bw",
        "rocm_dev_pcie_p2p",
    ):
        if section not in profile or not isinstance(profile[section], dict):
            errors.append(f"missing section: {section}")
    if errors:
        return errors
    mem = profile["memory"]
    for k in ("hbm_read_gbps", "hbm_write_gbps", "hbm_copy_gbps", "l3_mall_bw_gbps", "l2_bw_gbps", "hbm_lat_ns"):
        if float(mem.get(k, 0.0)) <= 0.0:
            errors.append(f"memory.{k} must be > 0")
    comp = profile["compute"]
    for k in ("valu_fp32_tflops", "wmma_bf16_tflops", "wmma_i8_tops"):
        if float(comp.get(k, 0.0)) <= 0.0:
            errors.append(f"compute.{k} must be > 0")
    po = profile["pair_overlap"]
    for pair in ("wmma_hbm", "valu_hbm", "wmma_lds", "valu_lds"):
        item = po.get(pair)
        if not isinstance(item, dict) or not (0.0 <= float(item.get("alpha", -1.0)) <= 1.0):
            errors.append(f"pair_overlap.{pair}.alpha must be in [0, 1]")
    ls = profile["launch_sync"]
    for k in ("empty_launch_us", "stream_sync_roundtrip_us", "hip_graph_per_node_us", "coop_launch_sync_us"):
        if float(ls.get(k, 0.0)) <= 0.0:
            errors.append(f"launch_sync.{k} must be > 0")
    gb = profile["coop_grid_barrier"]
    for k in ("grid_barrier_64cta_us", "grid_barrier_128cta_us"):
        if float(gb.get(k, 0.0)) <= 0.0:
            errors.append(f"coop_grid_barrier.{k} must be > 0")
    qbw = profile["quant_gemv_bw"]
    if float(qbw.get("large_m1_bw_gbps", 0.0)) <= 0.0:
        errors.append("quant_gemv_bw.large_m1_bw_gbps must be > 0")
    kbw = profile["kv_decode_bw"]
    for k in ("bf16_gbps", "fp8_gbps", "rotg4_k4v4_gbps"):
        if float(kbw.get(k, 0.0)) <= 0.0:
            errors.append(f"kv_decode_bw.{k} must be > 0")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compile and/or process R9700 microbenchmark calibration")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--bin", type=Path, default=Path(tempfile.gettempdir()) / "calibrate_r9700_gfx1201")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--hipcc", default=None)
    ap.add_argument("--compile-only", action="store_true", help="Compile binary without executing GPU code")
    ap.add_argument("--from-raw-json", type=Path, default=None, help="Wrap an already-captured raw JSON output")
    ap.add_argument("--run-binary", action="store_true", help="Run compiled binary directly (use only inside shelf-lab)")
    args = ap.parse_args(argv)

    if args.from_raw_json is not None:
        raw = json.loads(args.from_raw_json.read_text(encoding="utf-8"))
        doc = build_profile_document(raw, arch=args.arch, src_path=args.src, provenance="measured_r9700_shelf_lab")
        errs = validate_profile(doc)
        if errs:
            print("FAIL: invalid calibration profile: " + "; ".join(errs), file=sys.stderr)
            return 1
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote calibrated profile: {args.out}")
        return 0

    compile_calibrator(args.src, args.bin, arch=args.arch, hipcc=args.hipcc)
    print(f"Compiled calibrator: {args.bin}")
    if args.compile_only:
        return 0

    if not args.run_binary:
        print("Use --compile-only (CPU) or --run-binary inside shelf-lab.", file=sys.stderr)
        return 1

    proc = subprocess.run([str(args.bin)], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"FAIL: calibrator exited {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return proc.returncode
    raw = json.loads(proc.stdout)
    doc = build_profile_document(raw, arch=args.arch, src_path=args.src, provenance="measured_r9700_shelf_lab")
    errs = validate_profile(doc)
    if errs:
        print("FAIL: invalid calibration profile: " + "; ".join(errs), file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote calibrated profile: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
