#!/usr/bin/env python3
"""CPU-only unit & integration tests for the Lean 4 GPU-MCU Stage A formal verification gate.

Covers:
1. Static Lean hygiene (`sorry`, `admit`, `native_decide`, custom `axiom` = 0) + negative self-tests.
2. C++ header (`include/shelf/runtime/gpu_mcu/`) <-> Lean (`formal/gpu_mcu/ShelfMcu/Constants.lean`)
   constant drift verification (works without `lean`/`lake`).
3. When `lake` is available (or `--require-lake` is set):
   - Full `lake build` (including `ShelfMcu.AxiomAudit` kernel axiom check)
   - `tools/check_lean_hygiene.py --axioms`
   - `shelf-mcu-cert constants` cross-check against C++ headers
   - Positive fixtures (Qwen4-35B MTP K=2/K=3 plans)
   - Negative mutation fixtures reproducing A-376's 4 bug classes + boundary tests (`16384` vs `16385` nodes)

Runnable with either `python3 tests/unit/test_gpu_mcu_lean_verify.py` or `pytest`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FORMAL_DIR = REPO_ROOT / "formal" / "gpu_mcu"
FIXTURES_DIR = FORMAL_DIR / "fixtures"
HYGIENE_SCRIPT = REPO_ROOT / "tools" / "check_lean_hygiene.py"
CONSTANTS_LEAN = FORMAL_DIR / "ShelfMcu" / "Constants.lean"
CERT_BIN = FORMAL_DIR / ".lake" / "build" / "bin" / "shelf-mcu-cert"

STATIC_ONLY = os.environ.get("SHELF_LEAN_STATIC_ONLY", "0") == "1"
REQUIRE_LAKE = os.environ.get("SHELF_LEAN_REQUIRE_LAKE", "0") == "1"


def find_lake() -> str | None:
    env_lake = os.environ.get("SHELF_LAKE_EXECUTABLE")
    if env_lake and Path(env_lake).is_file():
        return env_lake
    found = shutil.which("lake")
    if found:
        return found
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    if elan_lake.is_file() and os.access(elan_lake, os.X_OK):
        return str(elan_lake)
    return None


def _extract_int(path: Path, pattern: str) -> int:
    text = path.read_text(encoding="utf-8")
    m = re.search(pattern, text)
    if not m:
        raise AssertionError(f"Pattern {pattern!r} not found in {path}")
    return int(m.group(1), 0)


def parse_cpp_mcu_constants() -> dict[str, int]:
    """Extract canonical GPU-MCU ABI/runtime constants directly from shelf C++ headers."""
    mcu_chain_h = REPO_ROOT / "include/shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h"
    micro_fsm_h = REPO_ROOT / "include/shelf/runtime/gpu_mcu/execution/micro_fsm.h"
    fsm_contract_h = REPO_ROOT / "include/shelf/runtime/gpu_mcu/execution/fsm_contract.h"
    cu_partition_h = REPO_ROOT / "include/shelf/runtime/gpu_mcu/infrastructure/cu_partition.h"

    return {
        "kMcuChainRecOffset": _extract_int(
            mcu_chain_h, r"constexpr\s+uint32_t\s+kMcuChainRecOffset\s*=\s*(0x[0-9a-fA-F]+|\d+)u?;"
        ),
        "kMcuChainRecBytes": _extract_int(
            mcu_chain_h, r"static_assert\(sizeof\(McuChainRec\)\s*==\s*(\d+)\);"
        ),
        "kMcuChainRecAlign": _extract_int(
            mcu_chain_h, r"static_assert\(alignof\(McuChainRec\)\s*==\s*(\d+)\);"
        ),
        "kMcuMaxNodes": _extract_int(
            micro_fsm_h, r"constexpr\s+uint32_t\s+kMcuMaxNodes\s*=\s*(\d+)u?;"
        ),
        "kMcuMaxVariants": _extract_int(
            micro_fsm_h, r"constexpr\s+uint32_t\s+kMcuMaxVariants\s*=\s*(\d+)u?;"
        ),
        "kMcuMaxCompletionSlots": _extract_int(
            micro_fsm_h, r"constexpr\s+uint32_t\s+kMcuMaxCompletionSlots\s*=\s*(\d+)u?;"
        ),
        "kMcuNoNext": _extract_int(
            fsm_contract_h, r"kMcuNoNext\s*=\s*(0x[0-9a-fA-F]+|\d+)u?,"
        ),
        "kGpuMcuCusPerWgp": _extract_int(
            cu_partition_h, r"constexpr\s+uint32_t\s+kGpuMcuCusPerWgp\s*=\s*(\d+)u?;"
        ),
    }


def parse_lean_constants() -> dict[str, int]:
    """Extract constant definitions from `formal/gpu_mcu/ShelfMcu/Constants.lean`."""
    text = CONSTANTS_LEAN.read_text(encoding="utf-8")
    out: dict[str, int] = {}
    for m in re.finditer(r"^\s*def\s+([A-Za-z0-9_]+)\s*:\s*Nat\s*:=\s*(0x[0-9a-fA-F]+|\d+)\s*$", text, re.M):
        out[m.group(1)] = int(m.group(2), 0)
    return out


class TestGpuMcuLeanStatic(unittest.TestCase):
    """Static checks that run on any CPU host even without `lean`/`lake`."""

    def test_cpp_and_lean_constants_match(self) -> None:
        cpp_consts = parse_cpp_mcu_constants()
        lean_consts = parse_lean_constants()
        for name, cpp_val in cpp_consts.items():
            self.assertIn(name, lean_consts, f"Missing Lean constant {name} in {CONSTANTS_LEAN}")
            self.assertEqual(
                lean_consts[name],
                cpp_val,
                f"Constant drift detected for {name}: Lean={lean_consts[name]} vs C++={cpp_val}",
            )

    def test_lean_hygiene_static_passes(self) -> None:
        res = subprocess.run(
            [sys.executable, str(HYGIENE_SCRIPT)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Hygiene check failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("PASS: 0 forbidden constructs", res.stdout)

    def test_lean_hygiene_rejects_forbidden_constructs(self) -> None:
        bad_snippets = {
            "sorry": "theorem bad : True := by sorry\n",
            "admit": "theorem bad : True := by admit\n",
            "native_decide": "theorem bad : 1 = 1 := by native_decide\n",
            "custom_axiom": "axiom bogus_ax : False\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for label, src in bad_snippets.items():
                p = Path(tmp) / f"{label}.lean"
                p.write_text(src, encoding="utf-8")
                res = subprocess.run(
                    [sys.executable, str(HYGIENE_SCRIPT), str(p)],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(res.returncode, 0, f"Expected hygiene rejection for {label}")

            # Comments and string literals mentioning forbidden words must not false-positive.
            clean = Path(tmp) / "clean.lean"
            clean.write_text(
                "-- sorry admit native_decide axiom\n"
                "/- nested /- sorry -/ native_decide -/\n"
                'def msg : String := "no sorry or native_decide here"\n',
                encoding="utf-8",
            )
            res_clean = subprocess.run(
                [sys.executable, str(HYGIENE_SCRIPT), str(clean)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_clean.returncode, 0, f"False positive on comments/strings: {res_clean.stderr}")


@unittest.skipIf(STATIC_ONLY, "Skipped because --static-only was requested")
class TestGpuMcuLeanCert(unittest.TestCase):
    """Full Lean 4 proof build, axiom audit, and `shelf-mcu-cert` CLI tests."""

    lake_exe: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.lake_exe = find_lake()
        if cls.lake_exe is None:
            if REQUIRE_LAKE:
                raise RuntimeError("`lake` executable not found while --require-lake is enabled")
            raise unittest.SkipTest("`lake` toolchain not installed; skipping optional Lean build/cert tests")

        env = os.environ.copy()
        elan_bin = str(Path.home() / ".elan" / "bin")
        if elan_bin not in env.get("PATH", ""):
            env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"

        res = subprocess.run(
            [cls.lake_exe, "build"],
            cwd=str(FORMAL_DIR),
            capture_output=True,
            text=True,
            env=env,
        )
        if res.returncode != 0:
            raise AssertionError(f"`lake build` failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        if not CERT_BIN.is_file():
            raise AssertionError(f"Expected built verifier binary at {CERT_BIN}")

    def _run_cert(self, args: list[str], stdin_data: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(CERT_BIN), *args],
            input=stdin_data,
            capture_output=True,
            text=True,
        )

    def test_kernel_axiom_audit_passes(self) -> None:
        res = subprocess.run(
            [sys.executable, str(HYGIENE_SCRIPT), "--axioms"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Axiom audit failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("standard axioms only", res.stdout)

    def test_cert_binary_constants_match_cpp_headers(self) -> None:
        res = self._run_cert(["constants"])
        self.assertEqual(res.returncode, 0, res.stderr)
        cert_consts = json.loads(res.stdout)
        cpp_consts = parse_cpp_mcu_constants()
        for name, cpp_val in cpp_consts.items():
            self.assertEqual(cert_consts.get(name), cpp_val, f"Binary constant mismatch for {name}")
        self.assertEqual(cert_consts["kMcuChainSlotMinStride"], 416)

    def test_positive_qwen4_fixtures_pass(self) -> None:
        for fname in ("qwen4_35b_mtp_k2_valid.json", "qwen4_35b_mtp_k3_valid.json"):
            res = self._run_cert(["verify", str(FIXTURES_DIR / fname)])
            self.assertEqual(res.returncode, 0, f"{fname} should pass:\n{res.stdout}\n{res.stderr}")
            self.assertIn("VERIFIED", res.stdout)

    def test_negative_a376_fixtures_rejected(self) -> None:
        cases = [
            ("bad_queue_ahead_gt_ring.json", "queue_ahead_depth (128)"),
            ("bad_kernarg_overlap_392.json", "kernarg_bytes (392) exceeds kMcuChainRecOffset (384)"),
            ("bad_coop_blocks_128.json", "coop_launch grid_blocks (128) exceeds worker WGP capacity (124)"),
            ("bad_barrier0_without_chain.json", "barrier=false dispatch requires chain_capable=true"),
        ]
        for fname, expected_err in cases:
            res = self._run_cert(["verify", str(FIXTURES_DIR / fname)])
            self.assertEqual(res.returncode, 1, f"{fname} should be rejected with rc=1, got {res.returncode}")
            self.assertIn("REJECTED", res.stderr)
            self.assertIn(expected_err, res.stderr)

    def test_node_count_limit_boundary_16384_vs_16385(self) -> None:
        base_node = {
            "kind": "dispatch",
            "barrier": False,
            "chain_capable": True,
            "grid_blocks": 1,
            "kernarg_bytes": 64,
            "coop_launch": False,
        }
        end_node = {
            "kind": "end",
            "barrier": True,
            "chain_capable": False,
            "grid_blocks": 0,
            "kernarg_bytes": 0,
            "coop_launch": False,
        }
        base_plan = {
            "ring_cap": 64,
            "queue_ahead_depth": 32,
            "total_wgps": 32,
            "mcu_wgps": 1,
            "max_coop_per_wgp": 4,
            "kernarg_slot_stride": 416,
        }

        # Exact upper bound: 16384 nodes -> VERIFIED
        plan_ok = {**base_plan, "nodes": [base_node] * 16383 + [end_node]}
        res_ok = self._run_cert(["verify", "-"], stdin_data=json.dumps(plan_ok))
        self.assertEqual(res_ok.returncode, 0, f"16384 nodes should pass:\n{res_ok.stderr}")

        # Exceeds kMcuMaxNodes: 16385 nodes -> REJECTED
        plan_bad = {**base_plan, "nodes": [base_node] * 16384 + [end_node]}
        res_bad = self._run_cert(["verify", "-"], stdin_data=json.dumps(plan_bad))
        self.assertEqual(res_bad.returncode, 1, f"16385 nodes should fail, got {res_bad.returncode}")
        self.assertIn("exceeds kMcuMaxNodes (16384)", res_bad.stderr)

    def test_additional_abi_and_chain_edge_cases(self) -> None:
        end_node = {
            "kind": "end",
            "barrier": True,
            "chain_capable": False,
            "grid_blocks": 0,
            "kernarg_bytes": 0,
            "coop_launch": False,
        }
        base = {
            "ring_cap": 64,
            "queue_ahead_depth": 32,
            "total_wgps": 32,
            "mcu_wgps": 1,
            "max_coop_per_wgp": 4,
            "kernarg_slot_stride": 416,
        }

        # 1. kernarg_bytes=376 -> AQL metadata stride = 400 > 384 (overlaps McuChainRec)
        p_meta_overlap = {
            **base,
            "nodes": [
                {
                    "kind": "dispatch",
                    "barrier": False,
                    "chain_capable": True,
                    "grid_blocks": 32,
                    "kernarg_bytes": 376,
                    "coop_launch": False,
                },
                end_node,
            ],
        }
        r1 = self._run_cert(["verify", "-"], stdin_data=json.dumps(p_meta_overlap))
        self.assertEqual(r1.returncode, 1)
        self.assertIn("overlaps kMcuChainRecOffset (384)", r1.stderr)

        # 2. kernarg_slot_stride=384 < 416 when chain_capable is used
        p_small_stride = {
            **base,
            "kernarg_slot_stride": 384,
            "nodes": [
                {
                    "kind": "dispatch",
                    "barrier": False,
                    "chain_capable": True,
                    "grid_blocks": 32,
                    "kernarg_bytes": 128,
                    "coop_launch": False,
                },
                end_node,
            ],
        }
        r2 = self._run_cert(["verify", "-"], stdin_data=json.dumps(p_small_stride))
        self.assertEqual(r2.returncode, 1)
        self.assertIn("smaller than kMcuChainRecOffset + sizeof(McuChainRec) (416)", r2.stderr)

        # 3. Missing end node
        p_no_end = {
            **base,
            "nodes": [
                {
                    "kind": "dispatch",
                    "barrier": True,
                    "chain_capable": False,
                    "grid_blocks": 32,
                    "kernarg_bytes": 128,
                    "coop_launch": False,
                }
            ],
        }
        r3 = self._run_cert(["verify", "-"], stdin_data=json.dumps(p_no_end))
        self.assertEqual(r3.returncode, 1)
        self.assertIn("at least one end node", r3.stderr)

        # 4. Malformed JSON returns parse error code 2
        r4 = self._run_cert(["verify", "-"], stdin_data="{not valid json")
        self.assertEqual(r4.returncode, 2)
        self.assertIn("PARSE_ERROR", r4.stderr)


def _cli_main() -> int:
    global STATIC_ONLY, REQUIRE_LAKE
    remaining = [sys.argv[0]]
    for arg in sys.argv[1:]:
        if arg == "--static-only":
            STATIC_ONLY = True
        elif arg == "--require-lake":
            REQUIRE_LAKE = True
        else:
            remaining.append(arg)
    sys.argv = remaining
    # Re-apply skip condition when invoked via CLI flags.
    if STATIC_ONLY:
        TestGpuMcuLeanCert.__unittest_skip__ = True
        TestGpuMcuLeanCert.__unittest_skip_why__ = "Skipped because --static-only was requested"
    runner = unittest.main(exit=False, verbosity=2)
    return 0 if runner.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
