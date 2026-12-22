#!/usr/bin/env python3
"""Generate and verify the CPU-only GPU-MCU verification certificate."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADER_REL = Path("include/shelf/components/gpu_mcu/generated/verified_control_plane.h")
SYNC_HEADER_REL = Path("include/shelf/components/gpu_mcu/generated/verified_sync_ops.h")
ISA_CONTRACTS_REL = Path("formal/gpu_mcu/generated/verified_isa_contracts.json")
ALLOWED_AXIOMS = ["propext", "Classical.choice", "Quot.sound"]
LAYER1_SYNC_MODULES = [
    "ShelfMcu.SyncIr",
    "ShelfMcu.MemScopeContract",
    "ShelfMcu.AqlProtocolSafety",
    "ShelfMcu.SlotReuseSafety",
    "ShelfMcu.P2pProtocolSafety",
    "ShelfMcu.ShutdownBridge",
]
LAYER2_CONTRACT_RULES = ["S1", "S2", "S3", "S4"]


class VerificationError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def relative_path(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def certificate_digest(payload: dict[str, Any]) -> str:
    body = copy.deepcopy(payload)
    body.pop("certificate_sha256", None)
    return sha256_bytes(canonical_json(body).encode("utf-8"))


def seal_payload(payload: dict[str, Any]) -> dict[str, Any]:
    sealed = copy.deepcopy(payload)
    sealed["certificate_sha256"] = certificate_digest(sealed)
    return sealed


def pretty_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def lean_environment() -> dict[str, str]:
    env = os.environ.copy()
    elan = str(Path.home() / ".elan" / "bin")
    env["PATH"] = elan + os.pathsep + env.get("PATH", "")
    return env


def run_command(
    root: Path,
    argv: list[str],
    *,
    cwd: Path | None = None,
    timeout: int = 900,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        cwd=cwd or root,
        env=lean_environment(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def require_success(result: subprocess.CompletedProcess[str], label: str) -> None:
    if result.returncode != 0:
        raise VerificationError(
            f"{label} failed ({result.returncode})\n{result.stdout}\n{result.stderr}"
        )


def command_record(argv: list[str], result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    return {"argv": argv, "returncode": result.returncode}


def lean_sources(root: Path) -> list[dict[str, str]]:
    formal = root / "formal/gpu_mcu"
    return [
        {"path": relative_path(root, path), "sha256": sha256_file(path)}
        for path in sorted(formal.rglob("*.lean"))
        if path.is_file() and ".lake" not in path.parts
    ]


def hsaco_binaries(root: Path, build_dir: Path) -> list[dict[str, str]]:
    images = build_dir / "gpu_mcu_images.txt"
    paths = [Path(line.strip()) for line in images.read_text().splitlines() if line.strip()]
    if not paths or len(paths) != len(set(paths)):
        raise VerificationError("empty or duplicate MCU image list")
    if any(p.parent != build_dir or not p.match("gpu_mcu_*.elf.hsaco") or
           not p.is_file() or p.is_symlink() for p in paths):
        raise VerificationError("missing or foreign MCU image")
    return [{"path": relative_path(root, path), "sha256": sha256_file(path)}
            for path in sorted(paths)]


def detect_arch(build_dir: Path) -> str:
    cache = (build_dir / "CMakeCache.txt").read_text()
    match = re.search(r"^CMAKE_HIP_ARCHITECTURES:[^=]+=(gfx120[01])$", cache, re.M)
    if not match or not re.search(r"^CMAKE_BUILD_TYPE:[^=]+=Release$", cache, re.M):
        raise VerificationError("expected a single-architecture Release build")
    return match.group(1)


def git_head(root: Path) -> str:
    status = run_command(root, ["git", "status", "--porcelain", "--untracked-files=no"])
    require_success(status, "git status")
    if status.stdout:
        raise VerificationError("tracked files differ from HEAD")
    result = run_command(root, ["git", "rev-parse", "HEAD"])
    require_success(result, "git rev-parse HEAD")
    return result.stdout.strip()


def count_sorry(root: Path) -> int:
    hygiene = runpy.run_path(str(REPO_ROOT / "tools/check_lean_hygiene.py"))
    strip = hygiene["strip_lean_comments"]
    paths = hygiene["discover_lean_files"](root / "formal/gpu_mcu")
    return sum(len(re.findall(r"\bsorry\b", strip(path.read_text()))) for path in paths)


def run_gates(root: Path, build_dir: Path, arch: str) -> dict[str, Any]:
    formal = root / "formal/gpu_mcu"
    lake_build = run_command(root, ["lake", "build"], cwd=formal, timeout=900)
    require_success(lake_build, "lake build")
    hygiene_argv = ["python3", "tools/check_lean_hygiene.py", "--axioms"]
    hygiene = run_command(root, hygiene_argv, timeout=900)
    require_success(hygiene, "Lean axiom audit")
    sorry_count = count_sorry(root)
    if sorry_count != 0:
        raise VerificationError(f"Lean sources contain {sorry_count} sorry declarations")

    codegen_argv = ["lake", "exe", "shelf-mcu-cert", "codegen", "--check"]
    codegen = run_command(root, codegen_argv, cwd=formal, timeout=300)
    require_success(codegen, "verified header --check")

    spill_argv = [
        "python3", "tools/check_kernel_spills.py", "--build-dir",
        relative_path(root, build_dir), "--arch", arch,
    ]
    spills = run_command(root, spill_argv, timeout=900)
    require_success(spills, "kernel spill contract")

    isa_argv = [
        "python3", "tools/analyze_kernel_isa.py", "resources", "--build-dir",
        relative_path(root, build_dir), "--arch", arch, "--fail-on-waterfall",
        "--json", "--top", "1",
    ]
    isa = run_command(root, isa_argv, timeout=900)
    require_success(isa, "kernel Waterfall contract")
    try:
        isa_payload = json.loads(isa.stdout)
        waterfall_count = int(isa_payload["summary"]["total_waterfalls"])
        kernel_count = int(isa_payload["summary"]["total_kernels"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise VerificationError(f"cannot parse ISA JSON: {exc}") from exc
    if kernel_count <= 0 or waterfall_count != 0 or not isa_payload.get("ok", False):
        raise VerificationError("Waterfall contract is not zero")

    hsaco_argv = [
        "python3", "scripts/check_mcu_hsaco_static_safety.py", "--build-dir",
        relative_path(root, build_dir), "--arch", arch,
    ]
    hsaco = run_command(root, hsaco_argv, timeout=900)
    require_success(hsaco, "MCU HSACO static safety")
    binaries = hsaco_binaries(root, build_dir)

    contracts_path = root / ISA_CONTRACTS_REL
    contracts_doc = json.loads(contracts_path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    contracts_schema_version = int(contracts_doc.get("schema_version", 0))
    if contracts_schema_version != 1:
        raise VerificationError(f"unsupported verified_isa_contracts schema: {contracts_schema_version}")
    rule_ids = [str(r["id"]) for r in contracts_doc.get("rules", []) if isinstance(r, dict) and "id" in r]
    if rule_ids != LAYER2_CONTRACT_RULES:
        raise VerificationError(f"unexpected Layer 2 contract rule set: {rule_ids}")

    sync_header_sha = sha256_file(root / SYNC_HEADER_REL)
    isa_contracts_sha = sha256_file(contracts_path)

    return {
        "lean": {
            "toolchain": (formal / "lean-toolchain").read_text().strip(),
            "toolchain_sha256": sha256_file(formal / "lean-toolchain"),
            "lake_build": command_record(["lake", "build"], lake_build),
            "axiom_audit": {
                **command_record(hygiene_argv, hygiene),
                "sorry_count": sorry_count,
                "unapproved_axioms": [],
                "allowed_axioms": ALLOWED_AXIOMS,
            },
            "sources": lean_sources(root),
        },
        "codegen": {
            **command_record(codegen_argv, codegen),
            "header": HEADER_REL.as_posix(),
            "header_sha256": sha256_file(root / HEADER_REL),
            "sync_header": SYNC_HEADER_REL.as_posix(),
            "sync_header_sha256": sync_header_sha,
            "isa_contracts": ISA_CONTRACTS_REL.as_posix(),
            "isa_contracts_sha256": isa_contracts_sha,
            "check_passed": True,
        },
        "layer1_contracts": {
            "sync_ir_modules": LAYER1_SYNC_MODULES,
            "aql_dw0_width_bits": 32,
            "aql_doorbell_width_bits": 64,
            "verified_sync_header": SYNC_HEADER_REL.as_posix(),
            "verified_sync_header_sha256": sync_header_sha,
            "verified": True,
        },
        "layer2_contracts": {
            "contracts_file": ISA_CONTRACTS_REL.as_posix(),
            "contracts_sha256": isa_contracts_sha,
            "contracts_schema_version": contracts_schema_version,
            "rules_enforced": rule_ids,
            "hsaco_static_safety_passed": True,
        },
        "static_checks": {
            "spills": {
                **command_record(spill_argv, spills),
                "spill_count": 0,
                "private_segment_count": 0,
                "dynamic_stack_count": 0,
            },
            "isa": {
                **command_record(isa_argv, isa),
                "waterfall_count": waterfall_count,
                "kernel_count": kernel_count,
            },
            "hsaco": {
                **command_record(hsaco_argv, hsaco),
                "binaries": binaries,
                "binary_count": len(binaries),
            },
        },
    }


def make_payload(root: Path, build_dir: Path, arch: str) -> dict[str, Any]:
    head = git_head(root)
    before = hsaco_binaries(root, build_dir)
    gates = run_gates(root, build_dir, arch)
    if head != git_head(root) or before != gates["static_checks"]["hsaco"]["binaries"]:
        raise VerificationError("HEAD or MCU images changed during verification")
    return seal_payload({
        "schema_version": 2,
        "git_commit": head,
        "arch": arch,
        "architectures": [arch],
        "build_dir": relative_path(root, build_dir),
        **gates,
    })


def verify_dynamic_fields(
    payload: dict[str, Any], root: Path, build_dir: Path, arch: str
) -> None:
    if payload.get("schema_version") != 2:
        raise VerificationError("unsupported certificate schema")
    if payload.get("arch") != arch or payload.get("architectures") != [arch]:
        raise VerificationError("certificate architecture mismatch")
    if payload.get("build_dir") != relative_path(root, build_dir):
        raise VerificationError("certificate build directory mismatch")
    lean = payload.get("lean", {})
    if lean.get("sources") != lean_sources(root):
        raise VerificationError("Lean source hash mismatch")
    toolchain = root / "formal/gpu_mcu/lean-toolchain"
    if lean.get("toolchain_sha256") != sha256_file(toolchain):
        raise VerificationError("Lean toolchain hash mismatch")
    if lean.get("axiom_audit", {}).get("sorry_count") != count_sorry(root):
        raise VerificationError("Lean sorry audit mismatch")
    codegen = payload.get("codegen", {})
    if codegen.get("header") != HEADER_REL.as_posix():
        raise VerificationError("generated header path mismatch")
    if codegen.get("header_sha256") != sha256_file(root / HEADER_REL):
        raise VerificationError("generated header hash mismatch")
    if codegen.get("sync_header") != SYNC_HEADER_REL.as_posix():
        raise VerificationError("generated sync header path mismatch")
    sync_sha = sha256_file(root / SYNC_HEADER_REL)
    if codegen.get("sync_header_sha256") != sync_sha:
        raise VerificationError("generated sync header hash mismatch")
    if codegen.get("isa_contracts") != ISA_CONTRACTS_REL.as_posix():
        raise VerificationError("generated ISA contracts path mismatch")
    contracts_sha = sha256_file(root / ISA_CONTRACTS_REL)
    if codegen.get("isa_contracts_sha256") != contracts_sha:
        raise VerificationError("generated ISA contracts hash mismatch")
    layer1 = payload.get("layer1_contracts", {})
    if layer1.get("sync_ir_modules") != LAYER1_SYNC_MODULES:
        raise VerificationError("Layer 1 sync IR module list mismatch")
    if (layer1.get("verified_sync_header") != SYNC_HEADER_REL.as_posix()
            or layer1.get("aql_dw0_width_bits") != 32
            or layer1.get("aql_doorbell_width_bits") != 64
            or layer1.get("verified_sync_header_sha256") != sync_sha
            or layer1.get("verified") is not True):
        raise VerificationError("Layer 1 verified sync contract mismatch")
    layer2 = payload.get("layer2_contracts", {})
    if layer2.get("contracts_file") != ISA_CONTRACTS_REL.as_posix():
        raise VerificationError("Layer 2 contracts path mismatch")
    if layer2.get("contracts_sha256") != contracts_sha:
        raise VerificationError("Layer 2 contracts hash mismatch")
    if (type(layer2.get("contracts_schema_version")) is not int
            or layer2["contracts_schema_version"] != 1
            or layer2.get("rules_enforced") != LAYER2_CONTRACT_RULES
            or layer2.get("hsaco_static_safety_passed") is not True):
        raise VerificationError("Layer 2 ISA contract check status mismatch")
    hsaco = payload.get("static_checks", {}).get("hsaco", {})
    expected_binaries = hsaco_binaries(root, build_dir)
    if hsaco.get("binaries") != expected_binaries:
        raise VerificationError("HSACO binary hash mismatch")
    if hsaco.get("binary_count") != len(expected_binaries):
        raise VerificationError("HSACO binary count mismatch")


def verify_certificate(
    payload: dict[str, Any],
    root: Path,
    build_dir: Path,
    arch: str,
    *,
    run_codegen: bool = True,
    check_git: bool = True,
    deep: bool = True,
) -> None:
    if payload.get("certificate_sha256") != certificate_digest(payload):
        raise VerificationError("certificate self-hash mismatch")
    if check_git and payload.get("git_commit") != git_head(root):
        raise VerificationError("certificate commit differs from HEAD")
    verify_dynamic_fields(payload, root, build_dir, arch)
    if deep:
        expected = make_payload(root, build_dir, arch)
        if canonical_json(expected) != canonical_json(payload):
            raise VerificationError("certificate payload does not match current gates")
    elif run_codegen:
        result = run_command(
            root,
            ["lake", "exe", "shelf-mcu-cert", "codegen", "--check"],
            cwd=root / "formal/gpu_mcu",
            timeout=300,
        )
        if result.returncode != 0:
            raise VerificationError("generated header drift detected")


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise VerificationError("duplicate JSON key")
    return obj


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--arch", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    root = args.repo_root.resolve()
    build_dir = args.build_dir
    if not build_dir.is_absolute():
        build_dir = root / build_dir
    build_dir = build_dir.resolve()
    manifest_path = args.manifest or args.output or build_dir / "verification_manifest.json"
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    try:
        arch = detect_arch(build_dir)
        if args.arch and args.arch != arch:
            raise VerificationError("requested architecture differs from CMake cache")
        if f"CMAKE_HOME_DIRECTORY:INTERNAL={root}" not in (build_dir / "CMakeCache.txt").read_text().splitlines():
            raise VerificationError("CMake source directory mismatch")
        if args.quick and not args.verify:
            raise VerificationError("--quick requires --verify")
        if args.verify:
            payload = json.loads(manifest_path.read_text(), object_pairs_hook=unique_object)
            verify_certificate(payload, root, build_dir, arch, deep=not args.quick)
            print(f"VERIFIED {manifest_path}")
            return 0
        payload = make_payload(root, build_dir, arch)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(pretty_json(payload))
        print(f"GENERATED {manifest_path}")
        return 0
    except (VerificationError, OSError, ValueError, TypeError, AttributeError, subprocess.TimeoutExpired) as exc:
        print(f"VERIFY_FAILED {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
