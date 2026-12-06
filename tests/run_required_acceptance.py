#!/usr/bin/env python3
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]


def read_cmake_cache(cache_file: Path) -> dict[str, str]:
    cache = {}
    for line in cache_file.read_text().splitlines():
        if not line.startswith(("#", "//")) and ":" in line and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":", 1)[0]] = value
    return cache


def resolve_rocm_root(cache: dict[str, str] | None = None) -> Path:
    if cache:
        cached_root = cache.get("SHELF_ROCM_ROOT") or cache.get("CMAKE_HIP_COMPILER_ROCM_ROOT")
        if cached_root:
            return Path(cached_root)
    env_root = os.environ.get("ROCM_PATH")
    if env_root:
        return Path(env_root)
    core_root = Path("/opt/rocm/core")
    if core_root.exists():
        return core_root.resolve()
    return Path("/opt/rocm")


def read_rocm_version(rocm_root: Path) -> str:
    for rel in (".info/version", ".version"):
        version_file = rocm_root / rel
        if version_file.is_file():
            text = version_file.read_text().strip()
            if text:
                return text
    return "unknown"


def env_report(repo_root: Path, cache: dict[str, str] | None = None) -> str:
    cache = cache or {}
    lines = []
    lines.append("=== Required Acceptance Report ===")
    lines.append("")
    lines.append("Git revision: " + (
        subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True,
        ).stdout.strip() or "unknown"))
    lines.append("Date: " + datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    lines.append("uname -a: " + platform.uname().__str__())
    lines.append("")
    rocm_root = resolve_rocm_root(cache)
    lines.append(f"ROCM_ROOT: {rocm_root}")
    lines.append(f"ROCM_VERSION: {read_rocm_version(rocm_root)}")

    compiler = cache.get("CMAKE_HIP_COMPILER") or cache.get("CMAKE_CXX_COMPILER")
    if compiler and not Path(compiler).is_file():
        compiler = None
    if compiler is None:
        candidate = rocm_root / "bin" / "hipcc"
        if candidate.is_file():
            compiler = str(candidate)
        else:
            compiler = shutil.which("hipcc")
    if compiler:
        hip_version = subprocess.run(
            [compiler, "--version"], capture_output=True, text=True,
        ).stdout.splitlines()
        lines.append(f"HIP_VERSION: {hip_version[0] if hip_version else 'unknown'}")
    else:
        lines.append("HIP_VERSION: unknown")

    cmake = shutil.which("cmake")
    lines.append("CMake version: " + (
        subprocess.run([cmake, "--version"], capture_output=True, text=True)
        .stdout.splitlines()[0] if cmake else "unknown"))

    ninja = shutil.which("ninja")
    lines.append("Ninja version: " + (
        subprocess.run([ninja, "--version"], capture_output=True, text=True)
        .stdout.strip() if ninja else "unknown"))
    lines.append("")

    rocm_smi = shutil.which("rocm-smi")
    gpu_count = 0
    if rocm_smi:
        gpu_out = subprocess.run(
            [rocm_smi, "--showid"], capture_output=True, text=True,
        ).stdout
        gpu_count = gpu_out.count("GPU[")
    lines.append(f"GPU count: {gpu_count}")

    if rocm_smi:
        gpu_info = subprocess.run(
            [rocm_smi, "--showid", "--showproduct.name"],
            capture_output=True, text=True,
        ).stdout
        lines.append(gpu_info)
    lines.append("")

    arch = cache.get("CMAKE_HIP_ARCHITECTURES") or os.environ.get("CMAKE_HIP_ARCHITECTURES", "not set")
    lines.append(f"CMAKE_HIP_ARCHITECTURES: {arch}")
    return "\n".join(lines) + "\n"


def parse_junit(xml_path: Path, report_path: Path, expected: set[str], ctest_code: int) -> int:
    try:
        root = ET.parse(xml_path).getroot()
    except (OSError, ET.ParseError) as exc:
        with report_path.open("a") as report:
            report.write(f"Invalid CTest JUnit output: {exc}\n")
        return 1
    names = Counter()

    total = 0
    passed = 0
    failed = 0
    skipped = 0
    errors = 0
    failed_tests = []
    skipped_tests = []

    for testcase in root.findall(".//testcase"):
        name = testcase.get("name", "")
        names[name] += 1
        total += 1
        failure = testcase.find("failure")
        error = testcase.find("error")
        skipped_elem = testcase.find("skipped")
        if failure is not None:
            failed += 1
            failed_tests.append((name, failure.text or ""))
        elif error is not None:
            errors += 1
            failed_tests.append((name, error.text or ""))
        elif skipped_elem is not None or testcase.get("status") in ("notrun", "disabled"):
            skipped += 1
            skipped_tests.append((name, (skipped_elem.text or "") if skipped_elem is not None else "not run"))
        else:
            passed += 1

    with open(report_path, "a") as f:
        f.write("\n=== Test Summary ===\n")
        f.write(f"Total: {total}\n")
        f.write(f"Passed: {passed}\n")
        f.write(f"Failed: {failed}\n")
        f.write(f"Errors: {errors}\n")
        f.write(f"Skipped: {skipped}\n")
        f.write("\n")

        if skipped_tests:
            f.write("=== Required tests SKIPPED (treated as FAILURE) ===\n")
            for name, msg in skipped_tests:
                f.write(f"  SKIP: {name}\n")
                if msg.strip():
                    f.write(f"        {msg.strip()}\n")
            f.write("\n")

        if failed_tests:
            f.write("=== Required tests FAILED ===\n")
            for name, msg in failed_tests:
                f.write(f"  FAIL: {name}\n")
                if msg.strip():
                    f.write(f"        {msg.strip()}\n")
            f.write("\n")

        missing = expected - names.keys()
        unexpected = names.keys() - expected
        duplicates = [name for name, count in names.items() if count > 1]
        if not total or missing or unexpected or duplicates:
            f.write(f"Invalid test inventory: total={total}, missing={sorted(missing)}, "
                    f"unexpected={sorted(unexpected)}, duplicates={sorted(duplicates)}\n")
        if ctest_code:
            f.write(f"CTest exit code: {ctest_code}\n")
        if not total or missing or unexpected or duplicates or ctest_code or skipped_tests or failed_tests:
            f.write("=== Final Result: ACCEPTANCE FAILED ===\n")
            return 1
        f.write("=== Final Result: ACCEPTANCE PASSED ===\n")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Required acceptance runner.")
    parser.add_argument("--build-dir", default=str(REPO_ROOT / "build"))
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--arch", default=None,
                        help="HIP architecture to build (default: $CMAKE_HIP_ARCHITECTURES or gfx1201)")
    args = parser.parse_args()

    arch = args.arch or os.environ.get("CMAKE_HIP_ARCHITECTURES") or "gfx1201"

    build_dir = Path(args.build_dir).resolve()
    report_path = build_dir / "required-acceptance.txt"

    build_dir.mkdir(parents=True, exist_ok=True)

    report_path.unlink(missing_ok=True)
    cache_file = build_dir / "CMakeCache.txt"
    if not cache_file.is_file():
        cmake_cmd = [
            "cmake", "-S", str(REPO_ROOT), "-B", str(build_dir), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_HIP_ARCHITECTURES={arch}",
            "-DSHELF_BUILD_TESTS=ON",
            "-DSHELF_BUILD_OPTIONAL_TESTS=OFF",
        ]
        if not os.environ.get("ROCM_PATH") and not shutil.which("rocm-sdk"):
            fallback_root = Path("/opt/rocm/core")
            resolved = fallback_root.resolve() if fallback_root.exists() else Path("/opt/rocm")
            cmake_cmd.append(f"-DSHELF_ROCM_ROOT={resolved}")
        result = subprocess.run(cmake_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print("ERROR: cmake configure failed")
            print(result.stdout)
            print(result.stderr)
            return 1

    cache = read_cmake_cache(cache_file)
    true_values = {"ON", "TRUE", "YES", "Y", "1"}
    if (not cache.get("CMAKE_HOME_DIRECTORY")
            or Path(cache["CMAKE_HOME_DIRECTORY"]).resolve() != REPO_ROOT
            or cache.get("SHELF_BUILD_TESTS", "").upper() not in true_values
            or cache.get("SHELF_HY4_ONLY", "").upper() in true_values):
        print("ERROR: build directory must contain this source tree's full test configuration")
        return 1

    if not args.no_build:
        result = subprocess.run(
            [
                "cmake", "--build", str(build_dir),
                "--target", "shelf-required-tests",
                "--parallel",
            ],
            capture_output=True, text=True)
        if result.returncode != 0:
            print("ERROR: cmake build failed")
            print(result.stdout)
            print(result.stderr)
            return 1

    with open(report_path, "w") as f:
        f.write(env_report(REPO_ROOT, cache))
        f.write("\n=== Build result: SUCCESS ===\n")
        f.write("\n=== Running required tests ===\n")

    return run_required_tests(build_dir, report_path)


def run_required_tests(build_dir: Path, report_path: Path) -> int:
    cmd = ["ctest", "--test-dir", str(build_dir), "-L", "^required$"]
    try:
        listing = subprocess.run([*cmd, "--show-only=json-v1"], capture_output=True,
                                 text=True, check=True)
        expected = {test["name"] for test in json.loads(listing.stdout)["tests"]}
        if not expected:
            raise ValueError("no required tests registered")
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as exc:
        print(f"Cannot enumerate required tests: {exc}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(dir=build_dir) as temp:
        xml = Path(temp) / "required-ctest.xml"
        result = subprocess.run([*cmd, "--output-on-failure", "--output-junit", str(xml)],
                                capture_output=True, text=True)
        with report_path.open("a") as report:
            report.write(result.stdout)
            report.write(result.stderr)
        status = parse_junit(xml, report_path, expected, result.returncode)
        if xml.is_file():
            xml.replace(build_dir / "required-ctest.xml")
        return status


if __name__ == "__main__":
    sys.exit(main())
