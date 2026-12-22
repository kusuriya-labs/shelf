#!/usr/bin/env python3
"""GPU-MCU の Lean 4 証明、C++ 定数、検証 CLI を CPU だけで検査する。

Lean がない環境でも静的検査を実施する。--require-lake では全証明のビルドと
公理監査に加え、Stage A と Stage B の正常入力、反例、境界値を検査する。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import runpy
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


def _cpp_source(path: Path) -> str:
    text = path.read_text(encoding="utf-8").replace("\\\n", "")
    return re.sub(r'R"([^\s()\\]{0,16})\(.*?\)\1"|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27|//[^\n]*|/\*.*?\*/',
                  " ", text, flags=re.S)


def _extract_int(path: Path, pattern: str) -> int:
    text = _cpp_source(path)
    matches = re.findall(r"^\s*(?:inline\s+)?" + pattern + r"\s*$", text, re.M)
    if len(matches) != 1:
        raise AssertionError(f"Expected one {pattern!r} in {path}, found {len(matches)}")
    return int(matches[0], 0)


def parse_generated_mcu_constants() -> dict[str, int]:
    generated = REPO_ROOT / "include/shelf/components/gpu_mcu/generated/verified_control_plane.h"
    text = _cpp_source(generated)
    values = re.findall(
        r"inline constexpr (?:std::)?u?int(?:32|64)_t\s+(kVerified\w+)\s*=\s*"
        r"(0x[0-9a-fA-F]+|\d+)(?:ull|u)?;", text)
    if not values:
        raise AssertionError("No constants found in verified_control_plane.h")
    if len(dict(values)) != len(values):
        raise AssertionError("Duplicate generated constant")
    return {name: int(value, 0) for name, value in values}


def parse_cpp_mcu_constants() -> dict[str, int]:
    """C++ のヘッダと実装から Lean に対応する定数を抽出する。"""
    generated = parse_generated_mcu_constants()

    def generated_value(name: str) -> int:
        return generated["kVerified" + name[1:]]

    mcu_chain_h = REPO_ROOT / "include/shelf/components/gpu_mcu/infrastructure/mcu_chain.h"
    micro_fsm_h = REPO_ROOT / "include/shelf/components/gpu_mcu/execution/micro_fsm.h"
    fsm_contract_h = REPO_ROOT / "include/shelf/components/gpu_mcu/execution/fsm_contract.h"
    cu_partition_h = REPO_ROOT / "include/shelf/components/gpu_mcu/infrastructure/cu_partition.h"
    p2p_contract_h = REPO_ROOT / "include/shelf/components/tp/p2p_protocol_contract.h"

    for header, names in (
        (mcu_chain_h, ["McuChainRecOffset", "McuChainRecBytes", "McuChainRecAlign"]),
        (micro_fsm_h, ["McuMaxNodes", "McuMaxVariants", "McuMaxCompletionSlots"]),
        (fsm_contract_h, ["McuNoNext"]),
        (cu_partition_h, ["GpuMcuCusPerWgp"]),
        (p2p_contract_h, ["P2pGenerationWrapHalf"]),
    ):
        for name in names:
            lhs = {"McuChainRecBytes": r"sizeof\(McuChainRec\)",
                   "McuChainRecAlign": r"alignof\(McuChainRec\)"}.get(name, "k" + name)
            pattern = rf"\b{lhs}\s*={{1,2}}\s*(?:gpu_mcu::)?verified::kVerified{name}\b"
            if len(re.findall(pattern, _cpp_source(header))) != 1:
                raise AssertionError(f"Missing or duplicate generated binding: {header}: {name}")

    transport = REPO_ROOT / "src/shelf/runtime/tp/hip_peer_tp_transport.hip"
    sampling = REPO_ROOT / "include/shelf/inference/scheduling/sampling_params.h"
    limits = re.findall(r"^\s*inline constexpr float k(Min|Max)PresencePenalty = (-?\d+\.\d+)f;\s*$",
                        _cpp_source(sampling), re.M)
    if sorted(limits) != [("Max", "2.0"), ("Min", "-2.0")]:
        raise AssertionError(f"Unexpected C++ presence penalty limits: {limits}")
    return {
        "kMaxPresencePenaltyMilli": int(float(dict(limits)["Max"]) * 1000),
        "kP2pMaxRanks": _extract_int(transport, r"constexpr\s+uint32_t\s+kMaxGraphRanks\s*=\s*(\d+)u?;"),
        "kMcuChainRecOffset": generated_value("kMcuChainRecOffset"),
        "kMcuChainRecBytes": generated_value("kMcuChainRecBytes"),
        "kMcuChainRecAlign": generated_value("kMcuChainRecAlign"),
        "kMcuMaxNodes": generated_value("kMcuMaxNodes"),
        "kMcuMaxVariants": generated_value("kMcuMaxVariants"),
        "kMcuMaxCompletionSlots": generated_value("kMcuMaxCompletionSlots"),
        "kMcuNoNext": generated_value("kMcuNoNext"),
        "kGpuMcuCusPerWgp": generated_value("kGpuMcuCusPerWgp"),
        "kP2pGenerationWrapHalf": generated_value("kP2pGenerationWrapHalf"),
    }


def parse_lean_constants() -> dict[str, int]:
    """Extract constant definitions from `formal/gpu_mcu/ShelfMcu/Constants.lean`."""
    strip = runpy.run_path(str(HYGIENE_SCRIPT))["strip_lean_comments"]
    text = strip(CONSTANTS_LEAN.read_text(encoding="utf-8"))
    out: dict[str, int] = {}
    for m in re.finditer(r"^\s*def\s+([A-Za-z0-9_]+)\s*:\s*Nat\s*:=\s*(0x[0-9a-fA-F]+|\d+)\s*$", text, re.M):
        if m.group(1) in out:
            raise AssertionError(f"Duplicate Lean constant: {m.group(1)}")
        out[m.group(1)] = int(m.group(2), 0)
    return out


class TestGpuMcuLeanStatic(unittest.TestCase):
    """Static checks that run on any CPU host even without `lean`/`lake`."""

    def test_codegen_source_digests(self) -> None:
        expected = {p.relative_to(REPO_ROOT).as_posix() for p in FORMAL_DIR.rglob("*.lean")
                    if p.is_file() and ".lake" not in p.parts}
        for rel in (
            "include/shelf/components/gpu_mcu/generated/verified_control_plane.h",
            "include/shelf/components/gpu_mcu/generated/verified_sync_ops.h",
        ):
            header = REPO_ROOT / rel
            entries = re.findall(r"^//   (formal/gpu_mcu/\S+\.lean)  ([0-9a-f]{64})$",
                                 header.read_text(), re.M)
            self.assertIn("formal/gpu_mcu/ShelfMcu/VerifiedControlPlane.lean", dict(entries))
            self.assertIn("formal/gpu_mcu/ShelfMcu/SyncIr.lean", dict(entries))
            self.assertIn("formal/gpu_mcu/ShelfMcu/MemScopeContract.lean", dict(entries))
            self.assertIn("formal/gpu_mcu/ShelfMcu/AqlProtocolSafety.lean", dict(entries))
            self.assertIn("formal/gpu_mcu/ShelfMcu/SlotReuseSafety.lean", dict(entries))
            self.assertIn("formal/gpu_mcu/ShelfMcu/P2pProtocolSafety.lean", dict(entries))
            self.assertIn("formal/gpu_mcu/ShelfMcu/ShutdownBridge.lean", dict(entries))
            self.assertIn("formal/gpu_mcu/ShelfMcu/Codegen.lean", dict(entries))
            self.assertCountEqual([name for name, _ in entries], expected)
            for name, digest in entries:
                self.assertEqual(hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest(), digest, name)
        contracts = json.loads((REPO_ROOT / "formal/gpu_mcu/generated/verified_isa_contracts.json").read_text())
        self.assertEqual(contracts["schema_version"], 1)
        self.assertEqual(set(contracts["source_sha256"]), expected)
        for name, digest in contracts["source_sha256"].items():
            self.assertEqual(hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest(), digest, name)

    def test_header_extraction_requires_unique_definition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "sample.h"
            literal = "constexpr uint32_t kValue = 9u;"
            noise = f'// {literal}\n/*\n{literal}\n*/\nR"tag(\n{literal}\n)tag"\n'
            pattern = r"constexpr\s+uint32_t\s+kValue\s*=\s*(\d+)u?;"
            header.write_text(noise + "constexpr uint32_t kValue = 4u;\n")
            self.assertEqual(_extract_int(header, pattern), 4)
            for text in (noise, literal + "\n" + literal):
                header.write_text(text)
                with self.assertRaises(AssertionError):
                    _extract_int(header, pattern)

    def test_cpp_and_lean_constants_match(self) -> None:
        header = REPO_ROOT / "include/shelf/components/gpu_mcu/execution/micro_fsm.h"
        self.assertEqual(re.findall(r"^\s*constexpr\s+uint32_t\s+kMcuMaxKernargSlots\s*=\s*(\w+);\s*$",
                                    _cpp_source(header), re.M), ["kMcuMaxNodes"])
        cpp_consts = parse_cpp_mcu_constants()
        lean_consts = parse_lean_constants()
        for name, cpp_val in cpp_consts.items():
            self.assertIn(name, lean_consts, f"Missing Lean constant {name} in {CONSTANTS_LEAN}")
            self.assertEqual(
                lean_consts[name],
                cpp_val,
                f"Constant drift detected for {name}: Lean={lean_consts[name]} vs C++={cpp_val}",
            )

    def test_stage_b_contract_constants_and_audit_scope(self) -> None:
        constants = parse_lean_constants()
        self.assertEqual(constants["kR9700TotalWgps"], 32)
        workers = constants["kR9700TotalWgps"] - constants["kR9700DefaultMcuWgps"]
        self.assertEqual(workers, 31)
        self.assertEqual(workers * constants["kGpuMcuCusPerWgp"], 62)
        self.assertEqual(workers * constants["kR9700DefaultMaxCoopPerWgp"], 124)
        self.assertEqual(constants["kR9700LdsBudgetBytes"], 128 * 1024)
        self.assertEqual(constants["kMultiReqMaxSlots"], 16)
        self.assertEqual(constants["kMaxBatchRows"], 64)
        hygiene = runpy.run_path(str(HYGIENE_SCRIPT))
        paths = hygiene["discover_lean_files"](FORMAL_DIR)
        doc = (REPO_ROOT / "docs/developer/gpu_mcu_formal_verification.md").read_text()
        audit = (FORMAL_DIR / "ShelfMcu/AxiomAudit.lean").read_text()
        total = 0
        for path in paths:
            src = hygiene["strip_lean_comments"](path.read_text())
            self.assertNotRegex(src, r"\b(?:unsafe|implemented_by|extern)\b", str(path))
            _, names = hygiene["check_files"](FORMAL_DIR, [path])
            if names:
                self.assertIn(f"import ShelfMcu.{path.stem}\n", audit)
                self.assertIn(f"| `{path.stem}` | {len(names)} |", doc)
                total += len(names)
        self.assertIn(f"公開定理 {total} 件", doc)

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
            "bv_decide": "theorem bad : True := by bv_decide\n",
            "sorryAx": "theorem bad : False := sorryAx False true\n",
            "native": "#check Foo._native.decide.ax_1\n",
            "reduce": "#check Lean.ofReduceBool\n",
            "trust": "#check Lean.trustCompiler\n",
            "joined": "private/- inner -/axiom bad : False\n",
            "quoted_char": """def c := '"'\ntheorem bad : True := by sorry\n""",
            "interpolation": 'def x := s!"{(by sorry : Nat)}"\n',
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

    def test_lean_absent_mock_skips_cert_and_passes_static(self) -> None:
        """Lean がない場合は静的検査を実行し、必須モードでは失敗させる。"""
        if os.environ.get("SHELF_LEAN_MOCK_SUBPROC") == "1":
            return
        with tempfile.TemporaryDirectory() as empty_home:
            env = {
                "PATH": empty_home,
                "HOME": empty_home,
                "SHELF_LAKE_EXECUTABLE": str(Path(empty_home) / "nonexistent_lake"),
                "SHELF_LEAN_MOCK_SUBPROC": "1",
            }
            res = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--static-only"],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(res.returncode, 0, f"Static-only failed without lake:\n{res.stdout}\n{res.stderr}")

            res_auto = subprocess.run(
                [sys.executable, str(Path(__file__).resolve())],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(res_auto.returncode, 0, f"Lean-absent auto mode failed:\n{res_auto.stdout}\n{res_auto.stderr}")
            self.assertIn("skipped", res_auto.stderr.lower())
            required = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--require-lake", "TestGpuMcuLeanCert"],
                capture_output=True, text=True, env=env,
            )
            self.assertNotEqual(required.returncode, 0)
            self.assertIn("`lake` executable not found", required.stderr)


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
        self.assertEqual(cert_consts["kP2pMaxRanks"], 4)
        self.assertEqual(cert_consts["kMultiReqMaxSlots"], 16)
        self.assertEqual(cert_consts["kMaxBatchRows"], 64)
        self.assertEqual(cert_consts["kR9700LdsBudgetBytes"], 131072)
        self.assertEqual(cert_consts["kMaxPresencePenaltyMilli"], 2000)

    def test_positive_qwen4_fixtures_pass(self) -> None:
        for fname in (
            "qwen4_35b_mtp_k2_valid.json",
            "qwen4_35b_mtp_k3_valid.json",
            "qwen4_35b_mtp_k4_valid.json",
        ):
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

    def test_invalid_json_and_schema(self) -> None:
        raw = (FIXTURES_DIR / "qwen4_35b_mtp_k3_valid.json").read_text()
        plan = json.loads(raw)
        inputs = [
            raw + "{}", raw[:-2], "null", "[]", "[" * 10000, raw + "\0",
            raw.replace('"ring_cap"', '"ring_cap": 1, "ring_cap"'),
            raw.replace('"kind"', '"k\\u0069nd": "wait", "kind"', 1),
            raw.replace('"name":', '"extra": 0, "name":', 1),
            json.dumps({**plan, "variant_count": 1}),
            json.dumps({**plan, "nodes": [None]}),
            raw.replace('"barrier": true', '"barrier": 1', 1),
            raw.replace('"dispatch"', '"unsupported"'),
            raw.replace('"grid_blocks": 0', '"grid_blocks": -0'),
        ]
        inputs += [raw.replace('"ring_cap": 64', f'"ring_cap": {v}') for v in
                   ["-1", "064", "64e0", "64.0", "1e999999999", "9" * 10000, '"64"', "true", "null"]]
        inputs += [json.dumps({k: v for k, v in plan.items() if k != key}) for key in plan]
        first = plan["nodes"][0]
        inputs += [json.dumps({**plan, "nodes": [
            {k: v for k, v in first.items() if k != key}, *plan["nodes"][1:]]})
            for key in first if key != "name"]
        for idx, data in enumerate(inputs):
            with self.subTest(case=idx):
                res = self._run_cert(["verify", "-"], data)
                self.assertEqual(res.returncode, 2, res)
                self.assertNotIn("VERIFIED", res.stdout)
        invalid = raw.encode().replace(b"max_legal", b"\xff")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_bytes(invalid)
            for arg in ("-", str(path)):
                res = subprocess.run([str(CERT_BIN), "verify", arg], input=invalid, capture_output=True)
                self.assertEqual(res.returncode, 2, res)
                self.assertIn(b"invalid UTF-8", res.stderr)
            bad = str(FIXTURES_DIR / "bad_coop_blocks_128.json")
            for args in ((bad, str(path)), (str(path), bad)):
                self.assertEqual(self._run_cert(["verify-batch", *args]).returncode, 2)

    def test_bounds_order_and_chain_conservation(self) -> None:
        plan = json.loads((FIXTURES_DIR / "qwen4_35b_mtp_k3_valid.json").read_text())
        first, second, wait, end = plan["nodes"]
        follow = {**second, "barrier": False}
        plain = {**first, "chain_capable": False}
        invalid = [
            {"nodes": []}, {"nodes": [end, end]}, {"nodes": [end, first]},
            {"nodes": [{**wait, "kind": "wait"}, end]},
            {"nodes": [first, {**wait, "kind": "wait"}, {**wait, "kind": "wait"}, end]},
            {"nodes": [wait, end]}, {"nodes": [follow, end]},
            {"nodes": [first, plain, follow, end]},
            {"nodes": [first, {**wait, "kind": "wait"}, follow, end]},
            {"nodes": [first, {**plain, "kernarg_bytes": 369}, end]},
            {"nodes": [first, {**wait, "kind": "sync_chain"}, end]},
            {"nodes": [{**first, "grid_blocks": 0}, end]},
            {"nodes": [{**first, "grid_blocks": 2**32}, end]},
            {"nodes": [{**first, "grid_blocks": 2**63}, end]},
            {"nodes": [{**first, "kernarg_bytes": 369}, end]},
            {"nodes": [{**second, "grid_blocks": 125}, end]},
            {"nodes": [{**end, "chain_capable": True}]},
            {"nodes": [{**end, "barrier": False}]},
            {"nodes": [{**end, "coop_launch": True, "grid_blocks": 1}]},
            {"nodes": [{**end, "kernarg_bytes": 1}]},
            {"ring_cap": 0}, {"ring_cap": 2**32}, {"queue_ahead_depth": 0},
            {"queue_ahead_depth": 65}, {"mcu_wgps": 0}, {"mcu_wgps": 32},
            {"total_wgps": 2**31}, {"max_coop_per_wgp": 0},
            {"max_coop_per_wgp": 2**32 - 1}, {"kernarg_slot_stride": 417},
            {"kernarg_slot_stride": 2**50}, {"kernarg_slot_stride": 0},
        ]
        for idx, fields in enumerate(invalid):
            with self.subTest(case=idx):
                res = self._run_cert(["verify", "-"], json.dumps({**plan, **fields}))
                self.assertEqual(res.returncode, 1, res)
                self.assertNotIn("VERIFIED", res.stdout)
        for nodes, blocks in [
            ([first, follow, wait, end], 186),
            ([first, {**wait, "kind": "wait"}, end], 62),
            ([{**first, "kind": "sync_chain"}, follow, end], 186),
            ([{**plain, "kernarg_bytes": 384}, end], 0),
            ([{**first, "grid_blocks": 2**32 - 1}, end], 2**32 - 1),
        ]:
            res = self._run_cert(["verify", "-"], json.dumps({**plan, "nodes": nodes}))
            self.assertEqual(res.returncode, 0, res)
            self.assertIn(f"chain_blocks={blocks}\n", res.stdout)

    def test_module_audit_rejects_unlisted_theorem(self) -> None:
        for decl, expected in [
            ("theorem probe₁ : False := by sorry", "forbidden axiom sorryAx in Outside.probe₁"),
            ("def incomplete : Nat := by sorry", "forbidden axiom sorryAx in Outside.incomplete"),
            ("axiom rogue : False", "custom axiom: Outside.rogue"),
            ("theorem probe₂ : 1 = 1 := by native_decide", "forbidden axiom"),
        ]:
            with self.subTest(declaration=decl):
                src = f"import ShelfMcu.AxiomAudit\nnamespace Outside\n{decl}\nend Outside\n"
                res = subprocess.run([self.lake_exe, "env", "lean", "--stdin"],
                                     input=src + "run_cmd ShelfMcu.AxiomAudit.auditAll\n",
                                     cwd=FORMAL_DIR, text=True, capture_output=True)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn(expected, res.stdout + res.stderr)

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
        plan_ok = {**base_plan, "nodes": [{**base_node, "barrier": True}] + [base_node] * 16382 + [end_node]}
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

    def test_stage_b_strict_json(self) -> None:
        for cmd, fixture in (("check-p2p", "p2p_tp2"), ("check-multireq", "multireq_c4"),
                             ("check-sampling", "inwgp_sampling")):
            plan = json.loads((FIXTURES_DIR / f"{fixture}_valid.json").read_text())
            cases = ["null", "[]", json.dumps({**plan, "extra": 1}), json.dumps(plan) + "{}"]
            for key, value in plan.items():
                cases.append(json.dumps({k: v for k, v in plan.items() if k != key}))
                cases.append(json.dumps({**plan, key: 0 if type(value) is bool else False}))
                if type(value) is int:
                    cases.append(json.dumps({**plan, key: 2**64}))
            raw = json.dumps(plan)
            key = next(iter(plan))
            escaped = rf"\u{ord(key[0]):04x}" + key[1:]
            cases += [f'{{"{name}":0,' + raw[1:] for name in (key, escaped)]
            cases += [raw.replace(f'"{key}": {plan[key]}', f'"{key}": {value}', 1)
                      for value in ("-1", "-0", "1.0", "1e0", "1e999999999", "01", "9" * 21, "null", '"2"')]
            if "slots" in plan:
                first, *rest = plan["slots"]
                for field in first:
                    for slot in ({k: v for k, v in first.items() if k != field},
                                 {**first, field: None}):
                        cases.append(json.dumps({**plan, "slots": [slot, *rest]}))
                cases.extend([raw.replace('"seq_id":', '"seq_id": 0, "seq_id":', 1),
                              raw.replace('"active":', '"extra": 1, "active":', 1),
                              raw.replace('"seq_id": 100', f'"seq_id": {2**64}', 1),
                              raw.replace('"kv_pages": [10, 11]', '"kv_pages": [10, null]', 1),
                              raw.replace('"kv_pages": [10, 11]', f'"kv_pages": [10, {2**32}]', 1)])
            for field in ("rank_ids", "dfa_transitions"):
                if field in plan:
                    for v in (True, -1, 2**32, "1", {}, []):
                        cases.append(json.dumps({**plan, field: [v, *plan[field][1:]]}))
            for idx, data in enumerate(cases):
                with self.subTest(command=cmd, case=idx):
                    result = self._run_cert([cmd, "-"], data)
                    self.assertEqual(result.returncode, 2, (data, result))
                    self.assertIn("PARSE_ERROR", result.stderr)
                    self.assertNotIn("VERIFIED", result.stdout)

    def test_stage_b_storage_and_routing(self) -> None:
        for cmd, fixture, fields in [
            ("check-p2p", "p2p_tp2", {"p2p_buffer_slots": 65537}),
            ("check-p2p", "p2p_tp2", {"epoch_bits": 64, "barrier_epochs": 2**63}),
            ("check-p2p", "p2p_tp2", {"p2p_comm_buf_base": 2**64 - 65536}),
            ("check-multireq", "multireq_c4", {"max_coop_per_wgp": 5, "worker_grid_blocks": 128}),
            ("check-multireq", "multireq_c4", {"worker_wgps_used": 0, "worker_cus_used": 0}),
            ("check-multireq", "multireq_c4", {"worker_wgps_used": 30, "worker_cus_used": 60}),
            ("check-multireq", "multireq_c4", {"worker_cus_used": 61}),
            ("check-sampling", "inwgp_sampling", {"dfa_enabled": False}),
            ("check-sampling", "inwgp_sampling", {"dfa_num_states": 0}),
            ("check-sampling", "inwgp_sampling", {"dfa_num_token_classes": 0}),
            ("check-sampling", "inwgp_sampling", {"dfa_transitions": [None]}),
            ("check-sampling", "inwgp_sampling", {"in_wgp_execution_allowed": False, "dfa_start_state": 4}),
            ("check-sampling", "inwgp_sampling", {"in_wgp_execution_allowed": False,
                                                   "dfa_transitions": [None] * 11 + [4]}),
            ("check-sampling", "inwgp_sampling", {"dry_penalty_cap_milli": 2**31}),
        ]:
            with self.subTest(command=cmd, fields=fields):
                plan = json.loads((FIXTURES_DIR / f"{fixture}_valid.json").read_text())
                result = self._run_cert([cmd, "-"], json.dumps({**plan, **fields}))
                self.assertEqual(result.returncode, 1, result)
                self.assertIn("REJECTED", result.stderr)
        plan = json.loads((FIXTURES_DIR / "inwgp_sampling_valid.json").read_text())
        for size, rc in ((47, 1), (48, 0)):
            masked = {**plan, "dfa_table_bytes": size, "dfa_transitions": [None] * 12}
            result = self._run_cert(["check-sampling", "-"], json.dumps(masked))
            self.assertEqual(result.returncode, rc, result)
        off = {**plan, "dfa_enabled": False, "dfa_num_states": 0, "dfa_num_token_classes": 0,
               "dfa_table_bytes": 0, "dfa_transitions": [], "host_fallback_enabled": False}
        for enabled, rc in ((False, 1), (True, 0)):
            result = self._run_cert(["check-sampling", "-"], json.dumps({**off, "in_wgp_execution_allowed": enabled}))
            self.assertEqual(result.returncode, rc, result)
        plan = json.loads((FIXTURES_DIR / "multireq_c4_valid.json").read_text())
        first, *rest = plan["slots"]
        for fields in ({"kv_pages": [10, 10]}, {"seq_id": 101}, {"kv_write_page": 12},
                       {"output_ring_slot": 1}, {"output_ring_pos": 256}, {"active": False}):
            with self.subTest(slot=fields):
                data = {**plan, "slots": [{**first, **fields}, *rest], "active_mask": 14 if "active" in fields else 15}
                result = self._run_cert(["check-multireq", "-"], json.dumps(data))
                self.assertEqual(result.returncode, 1, result)

    def test_stage_b_integer_boundaries(self) -> None:
        base = json.loads((FIXTURES_DIR / "p2p_tp4_valid.json").read_text())
        valid = {**base, "timeout_poll_limit": 2**32 - 1, "barrier_epochs": 2**63 - 1,
                 "p2p_comm_buf_base": 2**64 - base["p2p_comm_buf_bytes"] - 1}
        for fields, rc in (({}, 0), ({"timeout_poll_limit": 2**32}, 2),
                           ({"barrier_epochs": 2**63}, 1), ({"p2p_buffer_slots": 2**32}, 2)):
            result = self._run_cert(["check-p2p", "-"], json.dumps({**valid, **fields}))
            self.assertEqual(result.returncode, rc, result)
        plan = json.loads((FIXTURES_DIR / "multireq_c4_valid.json").read_text())
        for key in ("max_gdn_slots", "max_output_slots", "max_kv_pages", "output_ring_cap", "worker_grid_blocks"):
            result = self._run_cert(["check-multireq", "-"], json.dumps({**plan, key: 2**32}))
            self.assertEqual(result.returncode, 2, result)
        plan["max_kv_pages"] = 2**32 - 1
        pages = list(range(100, 100 + 65536))
        plan["slots"][0].update(seq_id=2**64 - 1, kv_pages=pages, kv_write_page=100)
        for last, rc in ((2**32 - 2, 0), (100, 1), (41, 1)):
            pages[-1] = last
            result = self._run_cert(["check-multireq", "-"], json.dumps(plan))
            self.assertEqual(result.returncode, rc, result)

    def test_stage_b_p2p_fixtures_and_boundaries(self) -> None:
        for fname in ("p2p_tp2_valid.json", "p2p_tp4_valid.json"):
            res = self._run_cert(["check-p2p", str(FIXTURES_DIR / fname)])
            self.assertEqual(res.returncode, 0, f"{fname} should pass:\n{res.stdout}\n{res.stderr}")
            self.assertIn("VERIFIED_P2P", res.stdout)

        neg_cases = [
            ("bad_p2p_slot_overflow.json", "p2p_buffer_slots must fit uint32"),
            ("bad_p2p_ranks_3.json", "tp_ranks (3) must be 2 or 4"),
            ("bad_p2p_buffer_overlap.json", "must be disjoint for overlap safety"),
        ]
        for fname, expected in neg_cases:
            res = self._run_cert(["check-p2p", str(FIXTURES_DIR / fname)])
            self.assertEqual(res.returncode, 1, f"{fname} should be rejected with rc=1, got {res.returncode}")
            self.assertIn("REJECTED", res.stderr)
            self.assertIn(expected, res.stderr)

        base = json.loads((FIXTURES_DIR / "p2p_tp2_valid.json").read_text())
        rejects = [
            ({**base, "epoch_bits": 16}, "epoch_bits (16) must be 32 or 64"),
            ({**base, "barrier_epochs": 0}, "barrier_epochs (0)"),
            ({**base, "barrier_epochs": 2**31}, "barrier_epochs"),
            ({**base, "p2p_buffer_slots": 1, "overlap_enabled": True}, "p2p_buffer_slots (1) must be >= 2"),
            ({**base, "timeout_poll_limit": 0}, "timeout_poll_limit (0)"),
            ({**base, "rank_ids": [0, 0]}, "duplicate rank_id (0)"),
            ({**base, "rank_ids": [0, 2]}, "rank_id (2) is out of range"),
            ({**base, "rank_ids": [0]}, "rank_ids length (1) must equal tp_ranks (2)"),
        ]
        for idx, (cfg, expected) in enumerate(rejects):
            with self.subTest(p2p_reject=idx):
                r = self._run_cert(["check-p2p", "-"], stdin_data=json.dumps(cfg))
                self.assertEqual(r.returncode, 1, r)
                self.assertIn(expected, r.stderr)

        ok_edge = {**base, "barrier_epochs": 2**31 - 1, "overlap_enabled": False, "p2p_buffer_slots": 1}
        r_ok = self._run_cert(["check-p2p", "-"], stdin_data=json.dumps(ok_edge))
        self.assertEqual(r_ok.returncode, 0, r_ok)
        self.assertIn("VERIFIED_P2P", r_ok.stdout)

        r_parse = self._run_cert(["check-p2p", "-"], stdin_data=json.dumps({**base, "extra": 1}))
        self.assertEqual(r_parse.returncode, 2, r_parse)
        self.assertIn("PARSE_ERROR", r_parse.stderr)

    def test_stage_b_multireq_fixtures_and_boundaries(self) -> None:
        res = self._run_cert(["check-multireq", str(FIXTURES_DIR / "multireq_c4_valid.json")])
        self.assertEqual(res.returncode, 0, f"multireq_c4_valid.json should pass:\n{res.stdout}\n{res.stderr}")
        self.assertIn("VERIFIED_MULTIREQ", res.stdout)
        self.assertIn("active_slots=4 total_rows=16", res.stdout)

        neg_cases = [
            ("bad_multireq_inflated_wgps.json", "R9700 limits"),
            ("bad_multireq_slot_alias.json", "cross-slot aliasing"),
            ("bad_multireq_coop_128.json", "exceeds worker WGP coop capacity (124)"),
        ]
        for fname, expected in neg_cases:
            r = self._run_cert(["check-multireq", str(FIXTURES_DIR / fname)])
            self.assertEqual(r.returncode, 1, f"{fname} should be rejected with rc=1, got {r.returncode}")
            self.assertIn("REJECTED", r.stderr)
            self.assertIn(expected, r.stderr)

        base = json.loads((FIXTURES_DIR / "multireq_c4_valid.json").read_text())
        s0, s1, s2, s3 = base["slots"]
        kv_overlap_s1 = {**s1, "kv_pages": [11, 20]}
        rows_65 = [{**s0, "active_rows": 62}, {**s1, "active_rows": 1}, {**s2, "active_rows": 1}, {**s3, "active_rows": 1}]
        rejects = [
            ({**base, "active_mask": 7}, "active_mask (7) does not match"),
            ({**base, "worker_cus_used": 63}, "worker_cus_used (63) exceeds partition worker CU budget (62)"),
            ({**base, "worker_wgps_used": 32}, "worker_wgps_used (32) exceeds partition worker WGP budget (31)"),
            ({**base, "slots": [s0, kv_overlap_s1, s2, s3]}, "cross-slot aliasing"),
            ({**base, "slots": rows_65}, "total_rows (65) exceeds max_batch_rows (64)"),
            ({**base, "max_batch_rows": 65}, "max_batch_rows (65) must satisfy"),
            ({**base, "capacity": 17}, "capacity (17) must satisfy"),
        ]
        for idx, (cfg, expected) in enumerate(rejects):
            with self.subTest(multireq_reject=idx):
                r = self._run_cert(["check-multireq", "-"], stdin_data=json.dumps(cfg))
                self.assertEqual(r.returncode, 1, r)
                self.assertIn(expected, r.stderr)

        rows_64 = [{**s0, "active_rows": 16}, {**s1, "active_rows": 16}, {**s2, "active_rows": 16}, {**s3, "active_rows": 16}]
        r_ok = self._run_cert(["check-multireq", "-"], stdin_data=json.dumps({**base, "slots": rows_64}))
        self.assertEqual(r_ok.returncode, 0, r_ok)
        self.assertIn("total_rows=64", r_ok.stdout)

        r_parse = self._run_cert(["check-multireq", "-"], stdin_data=json.dumps({**base, "unknown_k": 0}))
        self.assertEqual(r_parse.returncode, 2, r_parse)
        self.assertIn("PARSE_ERROR", r_parse.stderr)

    def test_stage_b_sampling_fixtures_and_boundaries(self) -> None:
        res = self._run_cert(["check-sampling", str(FIXTURES_DIR / "inwgp_sampling_valid.json")])
        self.assertEqual(res.returncode, 0, f"inwgp_sampling_valid.json should pass:\n{res.stdout}\n{res.stderr}")
        self.assertIn("VERIFIED_SAMPLING", res.stdout)

        neg_cases = [
            ("bad_sampling_table_storage.json", "4 bytes per transition"),
            ("bad_sampling_lds_overflow.json", "exceeds lds_budget_bytes (131072 B)"),
            ("bad_sampling_dfa_oob.json", "target state (2) is out of bounds [0, 2)"),
            ("bad_sampling_unsupported_no_fallback.json", "fail-closed"),
        ]
        for fname, expected in neg_cases:
            r = self._run_cert(["check-sampling", str(FIXTURES_DIR / fname)])
            self.assertEqual(r.returncode, 1, f"{fname} should be rejected with rc=1, got {r.returncode}")
            self.assertIn("REJECTED", r.stderr)
            self.assertIn(expected, r.stderr)

        base = json.loads((FIXTURES_DIR / "inwgp_sampling_valid.json").read_text())
        rejects = [
            ({**base, "lds_budget_bytes": 131073}, "lds_budget_bytes (131073)"),
            ({**base, "presence_penalty_finite": False}, "presence_penalty must be finite"),
            ({**base, "presence_penalty_abs_milli": 2001}, "presence_penalty_abs_milli (2001)"),
            ({**base, "dry_penalty_finite": False}, "finite DRY penalty"),
            ({**base, "dry_max_match_len": 4097}, "dry_max_match_len (4097) exceeds history_ring_len (4096)"),
            ({**base, "host_fallback_enabled": False}, "dfa_enabled=true requires host_fallback_enabled=true"),
            ({**base, "dfa_table_bytes": 40000}, "dfa_table_bytes (40000) exceeds dfa_max_table_bytes (32768)"),
            ({**base, "dfa_start_state": 4}, "dfa_start_state (4) must be < dfa_num_states (4)"),
        ]
        for idx, (cfg, expected) in enumerate(rejects):
            with self.subTest(sampling_reject=idx):
                r = self._run_cert(["check-sampling", "-"], stdin_data=json.dumps(cfg))
                self.assertEqual(r.returncode, 1, r)
                self.assertIn(expected, r.stderr)

        host_fallback_ok = {
            **base,
            "unsupported_constraints": True,
            "host_fallback_enabled": True,
            "in_wgp_execution_allowed": False,
            "dfa_table_bytes": 200000,
        }
        r_fb = self._run_cert(["check-sampling", "-"], stdin_data=json.dumps(host_fallback_ok))
        self.assertEqual(r_fb.returncode, 0, r_fb)
        self.assertIn("in_wgp=false host_fallback=true", r_fb.stdout)

        exact_128k = {
            **base,
            "history_ring_len": 8192,
            "penalty_table_entries": 8192,
            "dfa_table_bytes": 32768,
            "scratch_bytes": 32768,
        }
        r_128k = self._run_cert(["check-sampling", "-"], stdin_data=json.dumps(exact_128k))
        self.assertEqual(r_128k.returncode, 0, r_128k)
        self.assertIn("lds_bytes=131072/131072", r_128k.stdout)

        r_parse = self._run_cert(["check-sampling", "-"], stdin_data=json.dumps({**base, "dfa_transitions": ["bad"]}))
        self.assertEqual(r_parse.returncode, 2, r_parse)
        self.assertIn("PARSE_ERROR", r_parse.stderr)

    def test_stage_c_fsm_lifecycle_fixtures_and_boundaries(self) -> None:
        # Positive fixtures: multi-cycle reuse + clean shutdown & poisoned absorption
        r_reuse = self._run_cert(["check-fsm-lifecycle", str(FIXTURES_DIR / "fsm_lifecycle_reuse_valid.json")])
        self.assertEqual(r_reuse.returncode, 0, f"reuse fixture should pass:\n{r_reuse.stdout}\n{r_reuse.stderr}")
        self.assertIn("VERIFIED_FSM_LIFECYCLE", r_reuse.stdout)
        self.assertIn("final_phase=destroyed", r_reuse.stdout)
        self.assertIn("aql_create_count=1", r_reuse.stdout)
        self.assertIn("cycles=2", r_reuse.stdout)

        r_pois = self._run_cert(["check-fsm-lifecycle", str(FIXTURES_DIR / "fsm_lifecycle_poisoned_valid.json")])
        self.assertEqual(r_pois.returncode, 0, f"poisoned fixture should pass:\n{r_pois.stdout}\n{r_pois.stderr}")
        self.assertIn("VERIFIED_FSM_LIFECYCLE", r_pois.stdout)
        self.assertIn("final_phase=poisoned", r_pois.stdout)
        self.assertIn("gpu_resources_held=true", r_pois.stdout)

        # All 5 core negative fixtures must be rejected with rc=1
        neg_cases = [
            ("bad_fsm_free_before_barrier.json", "free_gpu_resources rejected in phase 'ctrl_barrier_done'"),
            ("bad_fsm_double_decrement.json", "double decrement / active_fsms underflow prevented"),
            ("bad_fsm_gen_zero.json", "observed_generation must be non-zero"),
            ("bad_fsm_restart_after_poisoned.json", "poisoned FSM is absorbing; action 'begin_start' is rejected"),
            ("bad_fsm_second_aql_create.json", "second init / aql_create rejected"),
        ]
        for fname, expected in neg_cases:
            with self.subTest(fixture=fname):
                r = self._run_cert(["check-fsm-lifecycle", str(FIXTURES_DIR / fname)])
                self.assertEqual(r.returncode, 1, f"{fname} should be rejected with rc=1, got {r.returncode}")
                self.assertIn("REJECTED", r.stderr)
                self.assertIn(expected, r.stderr)

        def ev(action: str, active: int, aql: int, gen: int, held: bool) -> dict[str, object]:
            return {
                "action": action,
                "observed_active_fsms": active,
                "observed_aql_create_count": aql,
                "observed_generation": gen,
                "observed_gpu_resources_held": held,
            }

        # Additional valid lifecycle traces: start_submit_fail common recovery + non-zero base_active_fsms
        submit_fail_ok = {
            "base_active_fsms": 3,
            "initial_generation": 0,
            "events": [
                ev("init", 3, 1, 1, True),
                ev("begin_start", 4, 1, 2, True),
                ev("start_submit_fail", 3, 1, 2, True),
                ev("free_gpu_resources", 3, 1, 2, False),
            ],
        }
        r_sf = self._run_cert(["check-fsm-lifecycle", "-"], stdin_data=json.dumps(submit_fail_ok))
        self.assertEqual(r_sf.returncode, 0, r_sf)
        self.assertIn("active_fsms=3", r_sf.stdout)
        self.assertIn("final_phase=destroyed", r_sf.stdout)

        # Additional contract rejections covering every barrier/free/poison/counter violation
        rejects = [
            ({"base_active_fsms": 0, "initial_generation": 0, "events": []}, "events must not be empty"),
            ({"base_active_fsms": 2**32 - 1, "initial_generation": 0, "events": [ev("init", 2**32 - 1, 1, 1, True)]},
             "base_active_fsms"),
            # Free while running
            ({"base_active_fsms": 0, "initial_generation": 0, "events": [
                ev("init", 0, 1, 1, True), ev("begin_start", 1, 1, 2, True),
                ev("start_ack", 1, 1, 2, True), ev("free_gpu_resources", 1, 1, 2, False),
            ]}, "free_gpu_resources rejected in phase 'running'"),
            # Free while poisoned
            ({"base_active_fsms": 0, "initial_generation": 0, "events": [
                ev("init", 0, 1, 1, True), ev("begin_start", 1, 1, 2, True),
                ev("start_timeout", 1, 1, 2, True), ev("free_gpu_resources", 1, 1, 2, False),
            ]}, "poisoned FSM is absorbing; action 'free_gpu_resources' is rejected"),
            # Worker barrier before control barrier
            ({"base_active_fsms": 0, "initial_generation": 0, "events": [
                ev("init", 0, 1, 1, True), ev("begin_start", 1, 1, 2, True),
                ev("start_ack", 1, 1, 2, True), ev("request_stop", 1, 1, 2, True),
                ev("cta_stopped_ack", 1, 1, 2, True), ev("worker_barrier_complete", 1, 1, 2, True),
            ]}, "barrier order violation"),
            # Control barrier before CTA stopped
            ({"base_active_fsms": 0, "initial_generation": 0, "events": [
                ev("init", 0, 1, 1, True), ev("begin_start", 1, 1, 2, True),
                ev("start_ack", 1, 1, 2, True), ev("request_stop", 1, 1, 2, True),
                ev("ctrl_barrier_complete", 1, 1, 2, True),
            ]}, "barrier order violation"),
            # Observed aql_create_count inflated on reuse
            ({"base_active_fsms": 0, "initial_generation": 0, "events": [
                ev("init", 0, 1, 1, True), ev("begin_start", 1, 2, 2, True),
            ]}, "observed_aql_create_count (2) does not match expected (1)"),
            # Observed active_fsms double-decremented
            ({"base_active_fsms": 1, "initial_generation": 0, "events": [
                ev("init", 1, 1, 1, True), ev("begin_start", 2, 1, 2, True),
                ev("start_submit_fail", 0, 1, 2, True),
            ]}, "observed_active_fsms (0) does not match expected (1)"),
            # Observed GPU resources released while poisoned
            ({"base_active_fsms": 0, "initial_generation": 0, "events": [
                ev("init", 0, 1, 1, True), ev("begin_start", 1, 1, 2, True),
                ev("start_timeout", 1, 1, 2, False),
            ]}, "observed_gpu_resources_held (false) does not match expected (true)"),
        ]
        for idx, (trace, expected) in enumerate(rejects):
            with self.subTest(stage_c_reject=idx):
                r = self._run_cert(["check-fsm-lifecycle", "-"], stdin_data=json.dumps(trace))
                self.assertEqual(r.returncode, 1, (trace, r))
                self.assertIn("REJECTED", r.stderr)
                self.assertIn(expected, r.stderr)

        # Strict JSON schema rejections (rc=2)
        base_trace = json.loads((FIXTURES_DIR / "fsm_lifecycle_poisoned_valid.json").read_text())
        parse_bad = [
            "null",
            "[]",
            json.dumps({**base_trace, "extra": 1}),
            json.dumps({k: v for k, v in base_trace.items() if k != "events"}),
            json.dumps({**base_trace, "base_active_fsms": -1}),
            json.dumps({**base_trace, "initial_generation": 2**32}),
            json.dumps({**base_trace, "events": [{**base_trace["events"][0], "action": "bogus"}]}),
            json.dumps({**base_trace, "events": [{**base_trace["events"][0], "observed_gpu_resources_held": 1}]}),
            json.dumps({**base_trace, "events": [{**base_trace["events"][0], "extra": 0}]}),
        ]
        for idx, raw in enumerate(parse_bad):
            with self.subTest(stage_c_parse=idx):
                r = self._run_cert(["check-fsm-lifecycle", "-"], stdin_data=raw)
                self.assertEqual(r.returncode, 2, (raw, r))
                self.assertIn("PARSE_ERROR", r.stderr)
                self.assertNotIn("VERIFIED", r.stdout)


def _cli_main() -> int:
    global STATIC_ONLY, REQUIRE_LAKE
    require_flag = "--require-lake" in sys.argv[1:]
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
    if require_flag or (REQUIRE_LAKE and not STATIC_ONLY):
        TestGpuMcuLeanCert.__unittest_skip__ = False
    elif STATIC_ONLY:
        TestGpuMcuLeanCert.__unittest_skip__ = True
        TestGpuMcuLeanCert.__unittest_skip_why__ = "Skipped because --static-only was requested"
    runner = unittest.main(exit=False, verbosity=2)
    return 0 if runner.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
