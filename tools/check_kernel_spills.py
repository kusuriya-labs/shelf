#!/usr/bin/env python3
"""gfx1201 kernel ISA リソース契約のチェック。

build ディレクトリの compile_commands.json から実際のビルドフラグを取り、
対象 translation unit を assembly へコンパイルして、kernel ごとに
レジスタspill と private segment (local memory) 使用量を読む。
対象 kernel は spill 0 / private segment 0 が契約である。
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

KERNELS = {
    "src/shelf/kernels/fused/hunyuan_dense/decode.hip": "hymt_",
    "src/shelf/kernels/dflash2/feature_concat.hip": "feature_concat_kernel",
    "src/shelf/kernels/dflash2/candidate_selector.hip": "dflash2_candidate_selector_",
    "src/shelf/inference/execution/moe_dispatch.hip": "bf16_expert_gemv",
    "src/shelf/models/hy4_flash/persistent.hip": "hy4_persistent_",
    "src/shelf/kernels/fused/moe/router.hip": "moe_decode_plan_kernel",
    "src/shelf/kernels/fused/moe/cpu_doorbell.hip": "cpu_moe_doorbell_",
    "src/shelf/kernels/fused/plamo3/megakernel.hip": "plamo3_persistent_decode",
    "src/shelf/kernels/fused/qwen4_35b/megakernel.hip": "qwen4_35b_decode_megakernel",
    "src/shelf/kernels/optimized/linear/fp8.hip": "gemm_fp8_",
    "src/shelf/kernels/optimized/activation_quantize.hip": "activation_quantize_fp8_",
    "src/shelf/kernels/optimized/attention/paged_decode.hip": "fp8_impl",
    "src/shelf/kernels/optimized/attention/paged_prefill.hip": "attention_paged_prefill_",
    "src/shelf/kernels/optimized/linear/mxfp4.hip": "gemm_mxfp4_",
    "src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip": "exl3_mul24_prefill_",
    "src/shelf/kernels/optimized/linear/exl3_family/mul24/decode.hip": "exl3_mul24_gemm_kernel",
    "src/shelf/kernels/fused/exl3/grouped.hip": "gemm_mul24_grouped_kernel",
    "src/shelf/kernels/fused/exl3/rotate_quantize.hip": "exl3_mul24_",
    "src/shelf/kernels/optimized/linear/bf16.hip": "gemm_bf16_wmma_smallm_",
    "src/shelf/models/inkling2/gpu_ops.hip": "inkling2_",
    "src/shelf/models/inkling2/decode_ops.hip": "inkling2_dec_",
    "src/shelf/models/inkling2/exl3_decode.hip": "inkling2_exl_",
    "src/shelf/models/inkling2/dspark.hip": "dspark_",
    "src/shelf/kernels/fused/moe/hybrid_decode.hip": "moe_hybrid_",
    "src/shelf/inference/execution/launch_final_rotate.hip": "final_gather_norm_rotate",
    "src/shelf/inference/state/cold_page_codec.hip": "cold_page_transfer_kernel",
    "src/shelf/kernels/optimized/gdn/recurrence_prefill.hip": "shelf_gdn_prefill_",
    "src/shelf/kernels/optimized/gdn/recurrence_decode.hip": "shelf_gdn_recurrence_decode_vec_",
    "src/shelf/kernels/fused/looped_qwen.hip": "looped_",
    "src/shelf/kernels/fused/hyper_connection.hip": "hyper_apply_rmsnorm_kernel",
    "src/shelf/kernels/fused/kv_append_rotg4.hip": "kv_append_rotg4_kernel",
    "src/shelf/kernels/fused/attention/rotg4.hip": "rotg4_",
    "src/shelf/kernels/optimized/attention/rotg4.hip": "rotg4_dequant_kernel",
    "src/shelf/kernels/optimized/attention/paged_verify.hip": "verify_pages",
    "src/shelf/kernels/optimized/attention/qsa_sparse.hip": "qsa_sparse_",
    "src/shelf/kernels/optimized/embedding.hip": "shelf_embedding_",
}

LIMITS = {
    "hymt_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "feature_concat_kernel": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "dflash2_candidate_selector_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "bf16_expert_gemv": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "hy4_persistent_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "moe_decode_plan_kernel": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "cpu_moe_doorbell_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "plamo3_persistent_decode": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "qwen4_35b_decode_megakernel": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "gemm_fp8_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "activation_quantize_fp8_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "fp8_impl": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "attention_paged_prefill_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "gemm_mxfp4_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "exl3_mul24_prefill_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "exl3_mul24_gemm_kernel": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "gemm_mul24_grouped_kernel": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "exl3_mul24_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "gemm_bf16_wmma_smallm_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "inkling2_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "inkling2_dec_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "inkling2_exl_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "dspark_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "moe_hybrid_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "final_gather_norm_rotate": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "cold_page_transfer_kernel": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "shelf_gdn_prefill_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "shelf_gdn_recurrence_decode_vec_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "looped_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "hyper_apply_rmsnorm_kernel": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "kv_append_rotg4_kernel": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "rotg4_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "rotg4_dequant_kernel": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "verify_pages": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "qsa_sparse_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
    "shelf_embedding_": {"vgpr_spill": 0, "sgpr_spill": 0, "private": 0},
}

META = {
    "vgpr": r"\.vgpr_count:\s+(\d+)",
    "vgpr_spill": r"\.vgpr_spill_count:\s+(\d+)",
    "sgpr": r"\.sgpr_count:\s+(\d+)",
    "sgpr_spill": r"\.sgpr_spill_count:\s+(\d+)",
    "private": r"\.private_segment_fixed_size:\s+(\d+)",
    "lds": r"\.group_segment_fixed_size:\s+(\d+)",
    "name": r"\.name:\s+(\S+)",
}


def build_command(compile_db, source, source_root):
    for entry in compile_db:
        if entry["file"].endswith(source):
            args = shlex.split(entry.get("command") or " ".join(entry["arguments"]))
            out = []
            i = 0
            while i < len(args):
                a = args[i]
                if i == 0 and Path(a).name == "ccache":
                    i += 1
                    continue
                if a == "-o":
                    i += 2
                    continue
                if a in ("-c", "-x"):
                    i += 2 if a == "-x" else 1
                    continue
                if a.endswith(".o") or a.endswith(".hip") or a.endswith(".cpp"):
                    i += 1
                    continue
                out.append(a)
                i += 1
            src = Path(entry["file"])
            if not src.is_absolute():
                src = Path(entry.get("directory", source_root)) / src
            out += ["--offload-device-only", "-S", "-x", "hip", str(src)]
            return out
    return None


def demangle(names):
    if not names:
        return []
    res = subprocess.run(["c++filt"], input="\n".join(names),
                         capture_output=True, text=True)
    return res.stdout.splitlines()


def analyze(source, command, workdir, keep):
    with tempfile.NamedTemporaryFile(suffix=".s", dir=workdir, delete=False) as tmp:
        asm_path = tmp.name
    cmd = command + ["-o", asm_path]
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    if proc.returncode != 0:
        Path(asm_path).unlink(missing_ok=True)
        return None, proc.stderr
    text = Path(asm_path).read_text()
    if not keep:
        Path(asm_path).unlink(missing_ok=True)
    else:
        print(f"  asm: {asm_path}")
    return metadata_rows(text), None


def metadata_rows(text):
    rows = []
    for block in re.findall(r"  - \.args:.*?\.wavefront_size: \d+", text, re.S):
        got = {}
        for key, pattern in META.items():
            m = re.search(pattern, block)
            if m:
                got[key] = int(m.group(1)) if key != "name" else m.group(1)
        if "name" in got:
            rows.append(got)
    names = demangle([r["name"] for r in rows])
    for row, name in zip(rows, names):
        m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:<|\()", name)
        row["short"] = m.group(1) if m else name
    return rows


def quantizer_metadata(extension, compiler, build_dir):
    bindir = Path(compiler).resolve().parent
    with tempfile.TemporaryDirectory(dir=build_dir) as tmp:
        fatbin, image = Path(tmp) / "device.bundle", Path(tmp) / "gfx1201.hsaco"
        subprocess.run([bindir / "llvm-objcopy", "--dump-section", f".hip_fatbin={fatbin}",
                        extension, Path(tmp) / "extension.so"], check=True)
        subprocess.run([bindir / "clang-offload-bundler", "--unbundle", "--type=o",
                        "--targets=hip-amdgcn-amd-amdhsa--gfx1201", f"--input={fatbin}", f"--output={image}"],
                       check=True)
        notes = subprocess.check_output([bindir / "llvm-readobj", "--notes", image], text=True)
    return metadata_rows(notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--quantizer-extension", type=Path, help="gfx1201 用量子化拡張の ISA も検査")
    ap.add_argument("--list", action="store_true", help="全 kernel の資源値を表示")
    ap.add_argument("--keep-asm", action="store_true", help="assembly を残してパスを表示")
    args = ap.parse_args()

    build_dir = Path(args.build_dir)
    db_path = build_dir / "compile_commands.json"
    if not db_path.is_file():
        print(f"FAIL: {db_path} が見つからない。先に build を行うこと", file=sys.stderr)
        return 1
    compile_db = json.loads(db_path.read_text())

    failures = []
    print(f"{'kernel':<62} {'VGPR':>5} {'spill':>6} {'SGPR':>5} {'spill':>6} {'priv':>5} {'LDS':>6}")
    for source, prefix in KERNELS.items():
        command = build_command(compile_db, source, build_dir)
        if command is None:
            failures.append(f"{source}: compile_commands.json にエントリが無い")
            continue
        rows, err = analyze(source, command, str(build_dir), args.keep_asm)
        if rows is None:
            failures.append(f"{source}: compile failed\n{err}")
            continue
        matched = [row for row in rows if prefix in row["name"]]
        if not matched:
            failures.append(f"{source}: {prefix} の ISA メタデータが見つからない")
            continue
        for row in matched:
            limits = LIMITS[prefix]
            missing = limits.keys() - row.keys()
            if missing:
                failures.append(f"{source}: {row['name']} の必須項目がない: {sorted(missing)}")
                continue
            bad = [key for key, cap in limits.items() if row[key] > cap]
            short = row["short"].split("(")[0].split("::")[-1]
            if not args.list and bad:
                short = row["short"]
            print(f"{short[:62]:<62} {row.get('vgpr', 0):>5} {row.get('vgpr_spill', 0):>6} "
                  f"{row.get('sgpr', 0):>5} {row.get('sgpr_spill', 0):>6} "
                  f"{row.get('private', 0):>5} {row.get('lds', 0):>6}"
                  f"{'' if not bad else '  <-- ' + ','.join(bad)}")
            if bad:
                failures.append(f"{source}: {row['short']} が契約超過 {bad}")

    if args.quantizer_extension:
        source = "src/shelf/kernels/optimized/linear/exl3_family/mul24/decode.hip"
        command = build_command(compile_db, source, build_dir)
        if not command:
            failures.append("量子化拡張の検査に必要な ROCm コンパイラが見つかりません")
        else:
            rows = quantizer_metadata(args.quantizer_extension, command[0], build_dir)
            for name in ("pack_trellis_kernel", "quantize_tiles_kernel"):
                kernels = [row for row in rows if row["short"] == name]
                if not kernels:
                    failures.append(f"{name}: ISA メタデータがありません")
                for row in kernels:
                    fields = ("vgpr_spill", "sgpr_spill", "private")
                    if any(row.get(k) != 0 for k in fields):
                        failures.append(f"{row['name']}: {[(k, row.get(k)) for k in fields]}")
                print(f"{name}: {len(kernels)} 個の特殊化を検査")

    if failures:
        print("", file=sys.stderr)
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print("kernel spill / private segment contract: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
