#!/usr/bin/env python3
"""RDNA4 (gfx1201 / gfx1200) kernel ISA リソース契約のチェック。

build ディレクトリの compile_commands.json から実際の Release object (.hip.o) と
ビルド情報を取得し、全製品 .hip.o と埋め込み用 GPU-MCU HSACO の対象 code object (および必要に応じた
-S assembly / 量子化拡張) から kernel ごとのレジスタ spill と private segment
使用量を検査する。対象 kernel は spill 0 / private segment 0 / dynamic stack 無しが契約。
"""

import argparse
import concurrent.futures
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

KERNELS = {
    "src/shelf/runtime/gdn_checkpoint.hip": "gdn_checkpoint_kernel",
    "src/shelf/models/hunyuan_dense/kernels/decode.hip": "hymt_",
    "src/shelf/kernels/dflash2/feature_concat.hip": "feature_concat_kernel",
    "src/shelf/kernels/dflash2/candidate_selector.hip": "dflash2_candidate_selector_",
    "src/shelf/inference/execution/moe_dispatch.hip": "bf16_expert_gemv",
    "src/shelf/models/hy4_flash/kernels/persistent.hip": "hy4_persistent_",
    "src/shelf/models/hy4_flash/kernels/prefill_wmma.hip": "exl3_mul24_prefill_wmma_kernel",
    "src/shelf/models/hy4_flash/kernels/wmma.hip": "batch",
    "src/shelf/kernels/fused/moe/router.hip": "moe_decode_plan_kernel",
    "src/shelf/kernels/fused/moe/cpu_doorbell.hip": "cpu_moe_doorbell_",
    "src/shelf/kernels/fused/moe/persistent_m1.hip": "moe_b1_persistent_kernel",
    "src/shelf/models/plamo3/kernels/megakernel.hip": "plamo3_persistent_decode",
    "src/shelf/models/muse_glimmer/kernels/verify_megakernel.hip": "muse_glimmer_verify_mk_kernel",
    "src/shelf/models/qwen4/kernels/qwen4_35b/megakernel.hip": "qwen4_35b_decode_megakernel",
    "src/shelf/models/qwen4/kernels/qwen4_35b/verify_megakernel.hip": "qwen4_35b_verify_megakernel",
    "src/shelf/kernels/arch/mtp/mtp_batch_ops.hip": "shelf_mtp_",
    "src/shelf/runtime/tp/tp_argmax.hip": "tp_argmax_",
    "src/shelf/kernels/optimized/linear/fp8.hip": "gemm_fp8_",
    "src/shelf/kernels/optimized/activation_quantize.hip": "activation_quantize_fp8_",
    "src/shelf/kernels/optimized/attention/paged_decode.hip": "fp8_impl",
    "src/shelf/kernels/optimized/attention/paged_prefill.hip": "attention_paged_prefill_",
    "src/shelf/kernels/optimized/linear/mxfp4.hip": "gemm_mxfp4_",
    "src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip": "exl3_mul24_prefill_",
    "src/shelf/kernels/optimized/linear/exl3_family/mul24/decode.hip": "exl3_mul24_gemm_kernel",
    "src/shelf/kernels/optimized/linear/exl3_family/mul24/projection.hip": "group_gemm",
    "src/shelf/kernels/optimized/linear/exl3_family/mul24/projection_prefill.hip": "gemm_group",
    "src/shelf/kernels/fused/exl3/grouped.hip": "gemm_mul24_grouped_kernel",
    "src/shelf/kernels/fused/exl3/rotate_quantize.hip": "exl3_mul24_",
    "src/shelf/kernels/optimized/linear/bf16.hip": "gemm_bf16_wmma_smallm_",
    "src/shelf/models/inkling2/gpu_ops.hip": "inkling2_",
    "src/shelf/models/inkling2/decode_ops.hip": "inkling2_dec_",
    "src/shelf/models/inkling2/exl3_decode.hip": "inkling2_exl_",
    "src/shelf/models/inkling2/dspark.hip": "dspark_",
    "src/shelf/models/mistral5/kernels/ops.hip": "mistral5_",
    "src/shelf/models/mistral5/kernels/gdp.hip": "mistral5_",
    "src/shelf/models/mistral5/kernels/dsa.hip": "mistral5_",
    "src/shelf/models/mistral5/kernels/moe.hip": "mistral5_",
    "src/shelf/models/mistral5/kernels/p2p_fused.hip": "mistral5_",
    "src/shelf/models/mistral5/kernels/mtp.hip": "mistral5_",
    "src/shelf/inference/execution/launch_final_rotate.hip": "final_gather_norm_rotate",
    "src/shelf/inference/state/cold_page_codec.hip": "cold_page_transfer_kernel",
    "src/shelf/kernels/arch/gdn/recurrence.hip": "shelf_gdn_recurrence_",
    "src/shelf/kernels/arch/gdn/recurrence_prefill.hip": "shelf_gdn_prefill_",
    "src/shelf/kernels/arch/gdn/recurrence_decode.hip": "shelf_gdn_recurrence_decode_vec_",
    "src/shelf/kernels/arch/hyper_connection/hyper_connection.hip": "hyper_apply_rmsnorm_kernel",
    "src/shelf/kernels/fused/kv_append_rotg4.hip": "kv_append_rotg4_kernel",
    "src/shelf/kernels/fused/attention/rotg4.hip": "rotg4_",
    "src/shelf/kernels/optimized/attention/rotg4.hip": "rotg4_dequant_kernel",
    "src/shelf/kernels/optimized/attention/paged_verify.hip": "verify_pages",
    "src/shelf/kernels/arch/qsa/qsa_sparse.hip": "qsa_sparse_",
    "src/shelf/kernels/optimized/embedding.hip": "shelf_embedding_",
    "src/shelf/kernels/correctness/model_dispatch_correctness.hip": "model_dispatch_kernel",
}

REQUIRED_FIELDS = (
    "name",
    "vgpr",
    "vgpr_spill",
    "sgpr",
    "sgpr_spill",
    "private",
    "lds",
    "dyn_stack",
)

YAML_FIELD_MAP = {
    ".name": "name",
    ".vgpr_count": "vgpr",
    ".vgpr_spill_count": "vgpr_spill",
    ".sgpr_count": "sgpr",
    ".sgpr_spill_count": "sgpr_spill",
    ".private_segment_fixed_size": "private",
    ".group_segment_fixed_size": "lds",
    ".uses_dynamic_stack": "dyn_stack",
}

META_REGEX = {
    "vgpr": r"\.vgpr_count:\s+(\d+)",
    "vgpr_spill": r"\.vgpr_spill_count:\s+(\d+)",
    "sgpr": r"\.sgpr_count:\s+(\d+)",
    "sgpr_spill": r"\.sgpr_spill_count:\s+(\d+)",
    "private": r"\.private_segment_fixed_size:\s+(\d+)",
    "lds": r"\.group_segment_fixed_size:\s+(\d+)",
    "dyn_stack": r"\.uses_dynamic_stack:\s+(true|false|True|False|0|1)",
    "name": r"\.name:\s+(\S+)",
}


def find_llvm_tool(tool_name, compiler_hint=None):
    candidates = []
    if compiler_hint:
        p = Path(compiler_hint).resolve().parent
        candidates.extend([p, p.parent / "lib" / "llvm" / "bin"])
    candidates.extend([
        Path("/opt/rocm/core/lib/llvm/bin"),
        Path("/opt/rocm/llvm/bin"),
        Path("/opt/rocm/bin"),
    ])
    for base in candidates:
        cand = base / tool_name
        if cand.is_file():
            return str(cand)
    found = shutil.which(tool_name)
    return found


def resolve_entry_args(entry):
    if entry.get("arguments"):
        return list(entry["arguments"])
    return shlex.split(entry.get("command", ""))


def resolve_compiler_hint(compile_db):
    for entry in compile_db:
        if entry.get("file", "").endswith(".hip"):
            args = resolve_entry_args(entry)
            for a in args:
                if Path(a).name == "ccache":
                    continue
                return a
    return None


def resolve_object_path(entry, build_dir):
    base_dir = Path(entry.get("directory") or build_dir)
    if entry.get("output"):
        out = Path(entry["output"])
        return out if out.is_absolute() else (base_dir / out)
    args = resolve_entry_args(entry)
    for i, a in enumerate(args):
        if a == "-o" and i + 1 < len(args):
            out = Path(args[i + 1])
            return out if out.is_absolute() else (base_dir / out)
    return None


def is_product_source(file_path):
    p = file_path.replace("\\", "/")
    return p.endswith(".hip") and ("/src/" in f"/{p}" or p.startswith("src/")) and "/tests/" not in f"/{p}"


def infer_repo_relative(file_path):
    p = file_path.replace("\\", "/")
    idx = p.rfind("/src/")
    if idx >= 0:
        return p[idx + 1:]
    if p.startswith("src/"):
        return p
    return p


def build_command(compile_db, source, source_root):
    for entry in compile_db:
        if entry["file"].endswith(source):
            args = resolve_entry_args(entry)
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


def demangle(names, cxxfilt_bin):
    if not names or not cxxfilt_bin:
        return list(names)
    res = subprocess.run([cxxfilt_bin], input="\n".join(names), capture_output=True, text=True)
    if res.returncode != 0:
        return list(names)
    lines = res.stdout.splitlines()
    if len(lines) != len(names):
        return list(names)
    return lines


def parse_amdhsa_notes(text, cxxfilt_bin, allow_empty=False):
    start = text.find("amdhsa.kernels:")
    if start < 0:
        if allow_empty:
            return [], None
        return None, "amdhsa.kernels セクションが見つからない"

    body = text[start:]
    end = body.find("\n...")
    if end > 0:
        body = body[:end]

    rows = []
    if yaml is not None:
        try:
            doc = yaml.safe_load(body)
        except Exception as exc:
            return None, f"YAML 解析失敗: {exc}"
        if not isinstance(doc, dict) or not isinstance(doc.get("amdhsa.kernels"), list):
            return None, "amdhsa.kernels の YAML 構造が不正"
        kernels = doc["amdhsa.kernels"]
        if not kernels:
            if allow_empty:
                return [], None
            return None, "amdhsa.kernels が空"
        for item in kernels:
            if not isinstance(item, dict):
                return None, "kernel エントリが dict ではない"
            got = {}
            for yaml_key, field in YAML_FIELD_MAP.items():
                if yaml_key not in item:
                    return None, f"{item.get('.name', '<unknown>')}: 必須項目 {yaml_key} がない"
                val = item[yaml_key]
                if field == "name":
                    got[field] = str(val)
                elif field == "dyn_stack":
                    if not isinstance(val, bool):
                        return None, f"{item.get('.name', '<unknown>')}: {yaml_key} が bool ではない ({val!r})"
                    got[field] = val
                else:
                    if not isinstance(val, int) or isinstance(val, bool):
                        return None, f"{item.get('.name', '<unknown>')}: {yaml_key} が int ではない ({val!r})"
                    got[field] = val
            rows.append(got)
    else:
        blocks = re.split(r"(?m)^  - \.agpr_count:|^  - \.args:", body)
        raw_blocks = re.findall(r"(?ms)^  - \..*?(?=^  - \.|\Z)", body)
        if not raw_blocks:
            return None, "amdhsa.kernels ブロックを分割できない"
        for block in raw_blocks:
            got = {}
            for key, pattern in META_REGEX.items():
                m = re.search(pattern, block)
                if not m:
                    return None, f"{got.get('name', '<unknown>')}: 必須項目 {key} がない"
                raw = m.group(1)
                if key == "name":
                    got[key] = raw
                elif key == "dyn_stack":
                    got[key] = raw.lower() in ("true", "1")
                else:
                    got[key] = int(raw)
            rows.append(got)

    names = demangle([r["name"] for r in rows], cxxfilt_bin)
    for row, dname in zip(rows, names):
        row["demangled"] = dname
        clean = re.sub(r"\(anonymous namespace\)::", "", dname)
        m = re.search(r"([A-Za-z_~][A-Za-z0-9_:]*)\s*(?:<|\()", clean)
        row["short"] = m.group(1) if m else clean
    return rows, None


def detect_target_archs(build_dir, compile_db, explicit_arch=None):
    if explicit_arch:
        archs = [a.strip() for a in re.split(r"[;,]", explicit_arch) if a.strip()]
        if archs:
            return archs
    cache = Path(build_dir) / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text(errors="ignore").splitlines():
            if line.startswith("CMAKE_HIP_ARCHITECTURES:"):
                val = line.split("=", 1)[1].strip()
                archs = [a.strip() for a in val.split(";") if a.strip()]
                if archs:
                    return archs
    found = []
    for entry in compile_db:
        if not entry.get("file", "").endswith(".hip"):
            continue
        for arg in resolve_entry_args(entry):
            if arg.startswith("--offload-arch="):
                arch = arg.split("=", 1)[1].strip()
                if arch and arch not in found:
                    found.append(arch)
        if found:
            break
    return found or ["gfx1201"]


def inspect_object(obj_path, entry, tools, target_archs):
    src_path = entry["file"]
    if not obj_path.is_file():
        return None, f"object が存在しない: {obj_path}"

    source = Path(src_path)
    if source.is_file() and source.stat().st_mtime_ns > obj_path.stat().st_mtime_ns:
        return None, f"ソースの更新後に object が再ビルドされていない: {obj_path}"

    sec_proc = subprocess.run([tools["readelf"], "-S", "-W", str(obj_path)],
                              capture_output=True, text=True)
    if sec_proc.returncode != 0:
        return None, f"llvm-readelf -S 失敗 ({obj_path}): {sec_proc.stderr.strip()}"

    if ".hip_fatbin" not in sec_proc.stdout:
        rel = infer_repo_relative(src_path)
        if rel in KERNELS:
            return None, f"{rel}: 対象カーネルファイルに .hip_fatbin が無い ({obj_path})"
        if Path(src_path).is_file():
            src_text = Path(src_path).read_text(errors="ignore")
            if re.search(r"\b__global__\b", src_text):
                directory = entry["directory"]
                command = build_command([entry], src_path, directory)
                rows, err = analyze_asm(src_path, command, directory, False, tools["cxxfilt"])
                if err:
                    return None, f"{rel}: デバイス側のコンパイル結果を確認できない: {err}"
                if rows:
                    return None, f"{rel}: デバイスカーネルに対応する .hip_fatbin が無い ({obj_path})"
        return [], None

    all_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fatbin = tmp_dir / "device.bundle"
        dummy_out = tmp_dir / "stripped.o"

        r1 = subprocess.run(
            [tools["objcopy"], "--dump-section", f".hip_fatbin={fatbin}", str(obj_path), str(dummy_out)],
            capture_output=True, text=True,
        )
        if r1.returncode != 0 or not fatbin.is_file() or fatbin.stat().st_size == 0:
            return None, f".hip_fatbin 抽出失敗 ({obj_path}): {r1.stderr.strip()}"

        for arch in target_archs:
            hsaco = tmp_dir / f"{arch}.hsaco"
            r2 = subprocess.run(
                [
                    tools["bundler"],
                    "--unbundle",
                    "--type=o",
                    f"--targets=hip-amdgcn-amd-amdhsa--{arch}",
                    f"--input={fatbin}",
                    f"--output={hsaco}",
                ],
                capture_output=True, text=True,
            )
            if r2.returncode != 0 or not hsaco.is_file() or hsaco.stat().st_size == 0:
                return None, f"{arch} code object 展開失敗 ({obj_path}): {r2.stderr.strip()}"

            r3 = subprocess.run([tools["readelf"], "--notes", str(hsaco)], capture_output=True, text=True)
            if r3.returncode != 0:
                return None, f"llvm-readelf --notes 失敗 ({obj_path}, {arch}): {r3.stderr.strip()}"

            rows, err = parse_amdhsa_notes(r3.stdout, tools.get("cxxfilt"))
            if rows is None:
                return None, f"{obj_path} ({arch}): {err}"
            all_rows.extend(rows)

    return all_rows, None


def analyze_asm(source, command, workdir, keep, cxxfilt_bin):
    archs = list(dict.fromkeys(arg for arg in command if arg.startswith("--offload-arch=")))
    if len(archs) > 1:
        common = [arg for arg in command if arg not in archs]
        rows = []
        for arch in archs:
            result, err = analyze_asm(source, common + [arch], workdir, keep, cxxfilt_bin)
            if err:
                return None, f"{arch}: {err}"
            rows.extend(result)
        return rows, None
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
    return parse_amdhsa_notes(text, cxxfilt_bin, allow_empty=True)


def analyze(source, command, workdir, keep):
    return analyze_asm(source, command, workdir, keep, find_llvm_tool("llvm-cxxfilt") or shutil.which("c++filt"))


def quantizer_metadata(extension, tools, build_dir, target_arch="gfx1201"):
    if not extension.is_file():
        raise RuntimeError(f"quantizer extension が見つかりません: {extension}")
    with tempfile.TemporaryDirectory(dir=build_dir) as tmp:
        fatbin, image = Path(tmp) / "device.bundle", Path(tmp) / f"{target_arch}.hsaco"
        subprocess.run([tools["objcopy"], "--dump-section", f".hip_fatbin={fatbin}",
                        str(extension), str(Path(tmp) / "extension.so")], check=True)
        subprocess.run([tools["bundler"], "--unbundle", "--type=o",
                        f"--targets=hip-amdgcn-amd-amdhsa--{target_arch}", f"--input={fatbin}", f"--output={image}"],
                       check=True)
        notes = subprocess.check_output([tools["readelf"], "--notes", str(image)], text=True)
    rows, err = parse_amdhsa_notes(notes, tools.get("cxxfilt"))
    if rows is None:
        raise RuntimeError(f"quantizer extension メタデータ解析失敗: {err}")
    return rows


def check_row_violations(row):
    bad = []
    if row["vgpr_spill"] > 0:
        bad.append(f"vgpr_spill={row['vgpr_spill']}")
    if row["sgpr_spill"] > 0:
        bad.append(f"sgpr_spill={row['sgpr_spill']}")
    if row["private"] > 0:
        bad.append(f"private={row['private']}")
    if row["dyn_stack"]:
        bad.append("dyn_stack=true")
    return bad


def format_kernel_line(row, bad, verbose):
    short = row["short"].split("(")[0].split("::")[-1]
    if not verbose and bad:
        short = row["short"]
    return (f"{short[:62]:<62} {row['vgpr']:>5} {row['vgpr_spill']:>6} "
            f"{row['sgpr']:>5} {row['sgpr_spill']:>6} "
            f"{row['private']:>5} {row['lds']:>6}"
            f"{'' if not bad else '  <-- ' + ','.join(bad)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--arch", default=None, help="検査対象 GPU アーキテクチャ（省略時は CMakeCache から自動検出）")
    ap.add_argument("--quantizer-extension", type=Path, help="量子化拡張の ISA も検査")
    ap.add_argument("--list", action="store_true", help="全 kernel の資源値を表示")
    ap.add_argument("--keep-asm", action="store_true", help="KERNELS の assembly を -S 生成して残す")
    args = ap.parse_args()

    build_dir = Path(args.build_dir)
    db_path = build_dir / "compile_commands.json"
    if not db_path.is_file():
        print(f"FAIL: {db_path} が見つからない。先に build を行うこと", file=sys.stderr)
        return 1
    compile_db = json.loads(db_path.read_text())
    target_archs = detect_target_archs(build_dir, compile_db, args.arch)
    if any(arch not in ("gfx1200", "gfx1201") for arch in target_archs):
        ap.error(f"未対応の HIP アーキテクチャ: {target_archs}")

    compiler_hint = resolve_compiler_hint(compile_db)
    tools = {
        "objcopy": find_llvm_tool("llvm-objcopy", compiler_hint),
        "bundler": find_llvm_tool("clang-offload-bundler", compiler_hint),
        "readelf": find_llvm_tool("llvm-readelf", compiler_hint),
    }
    missing_tools = [k for k, v in tools.items() if not v]
    tools["cxxfilt"] = find_llvm_tool("llvm-cxxfilt", compiler_hint) or shutil.which("c++filt")
    if missing_tools:
        print(f"FAIL: 必要な LLVM ツールが見つからない: {missing_tools}", file=sys.stderr)
        return 1

    failures = []
    product_entries = [e for e in compile_db if is_product_source(e.get("file", ""))]
    if not product_entries:
        print("FAIL: compile_commands.json に製品 .hip エントリがない", file=sys.stderr)
        return 1

    obj_jobs = []
    covered_objs = set()
    covered_sources = set()
    for entry in product_entries:
        src_path = entry["file"]
        obj_path = resolve_object_path(entry, build_dir)
        if obj_path is None:
            failures.append(f"{src_path}: compile_commands.json から出力 .hip.o パスを解決できない")
            continue
        covered_objs.add(obj_path.resolve())
        covered_sources.add(infer_repo_relative(src_path))
        obj_jobs.append((infer_repo_relative(src_path), obj_path, entry))

    for req_src in sorted(KERNELS):
        if req_src not in covered_sources:
            failures.append(f"{req_src}: compile_commands.json にエントリが無い")

    test_root = (build_dir / "tests").resolve()
    for found_obj in build_dir.rglob("*.hip.o"):
        resolved = found_obj.resolve()
        if resolved == test_root or test_root in resolved.parents:
            continue
        if resolved not in covered_objs:
            failures.append(f"compile_commands.json 管理外の製品 .hip.o が存在: {found_obj}")

    rows_by_source = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [
            (rel_src, pool.submit(inspect_object, obj_path, entry, tools, target_archs))
            for rel_src, obj_path, entry in obj_jobs
        ]
        for rel_src, fut in futs:
            rows, err = fut.result()
            if rows is None:
                failures.append(err)
                continue
            rows_by_source[rel_src] = rows

    manifest = build_dir / "gpu_mcu_images.txt"
    if manifest.is_file():
        images = manifest.read_text().splitlines()
        if not images:
            failures.append("GPU-MCU の HSACO 一覧が空です")
        for image in images:
            path = Path(image)
            if not path.is_file():
                failures.append(f"GPU-MCU の HSACO がありません: {path}")
                continue
            proc = subprocess.run([tools["readelf"], "--notes", image], capture_output=True, text=True)
            rows, err = parse_amdhsa_notes(proc.stdout, tools["cxxfilt"])
            if proc.returncode != 0 or not rows:
                failures.append(f"{path.name}: {err or proc.stderr}")
                continue
            rows_by_source[path.name] = rows

    for rel_src, prefix in KERNELS.items():
        if rel_src not in rows_by_source:
            continue
        matched = [r for r in rows_by_source[rel_src] if prefix in r["name"]]
        if not matched:
            failures.append(f"{rel_src}: {prefix} の ISA メタデータが見つからない")

    total_objects = len(obj_jobs) + sum(name.endswith(".hsaco") for name in rows_by_source)
    device_objects = 0
    total_kernels = 0
    printed_header = args.list
    if printed_header:
        print(f"{'kernel':<62} {'VGPR':>5} {'spill':>6} {'SGPR':>5} {'spill':>6} {'priv':>5} {'LDS':>6}")
    for rel_src in sorted(rows_by_source):
        rows = rows_by_source[rel_src]
        if rows:
            device_objects += 1
        total_kernels += len(rows)
        for row in rows:
            bad = check_row_violations(row)
            if args.list or bad:
                if not printed_header:
                    print(f"{'kernel':<62} {'VGPR':>5} {'spill':>6} {'SGPR':>5} {'spill':>6} {'priv':>5} {'LDS':>6}")
                    printed_header = True
                print(format_kernel_line(row, bad, args.list))
            if bad:
                failures.append(f"{rel_src}: {row['short']} が契約超過 {bad}")

    if args.keep_asm:
        print(f"--- -S assembly check ({len(KERNELS)} TUs) ---")
        for source, prefix in KERNELS.items():
            command = build_command(compile_db, source, build_dir)
            if command is None:
                failures.append(f"-S {source}: compile_commands.json にエントリが無い")
                continue
            rows, err = analyze_asm(source, command, str(build_dir), True, tools.get("cxxfilt"))
            if rows is None:
                failures.append(f"-S {source}: compile failed\n{err}")
                continue
            matched = [r for r in rows if prefix in r["name"]]
            if not matched:
                failures.append(f"-S {source}: {prefix} の ISA メタデータが見つからない")
                continue
            for row in matched:
                bad = check_row_violations(row)
                if bad:
                    failures.append(f"-S {source}: {row['short']} が契約超過 {bad}")

    if args.quantizer_extension:
        try:
            q_rows = quantizer_metadata(args.quantizer_extension, tools, build_dir, target_archs[0])
        except Exception as exc:
            failures.append(str(exc))
            q_rows = []
        for name in ("pack_trellis_kernel", "quantize_tiles_kernel"):
            kernels = [row for row in q_rows if row["short"] == name]
            if not kernels:
                failures.append(f"{name}: ISA メタデータがありません")
            for row in kernels:
                bad = check_row_violations(row)
                if bad:
                    failures.append(f"{row['name']}: {bad}")
            print(f"{name}: {len(kernels)} 個の特殊化を検査")

    if failures:
        print("", file=sys.stderr)
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print(
        f"kernel spill / private segment contract: OK "
        f"(archs={','.join(target_archs)}, objects={total_objects}, "
        f"device_objects={device_objects}, kernels={total_kernels})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
