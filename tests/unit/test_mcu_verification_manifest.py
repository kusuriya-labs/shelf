#!/usr/bin/env python3
"""Tamper tests for the GPU-MCU verification certificate."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import json
import tempfile
from unittest.mock import patch
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/generate_mcu_verification_manifest.py"
SPEC = importlib.util.spec_from_file_location("mcu_verification_manifest", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
manifest = importlib.util.module_from_spec(SPEC)
import sys
sys.modules[SPEC.name] = manifest
SPEC.loader.exec_module(manifest)


class TestMcuVerificationManifest(unittest.TestCase):
    def make_fixture(self, root: Path) -> dict:
        formal = root / "formal/gpu_mcu"
        formal.mkdir(parents=True)
        (formal / "lean-toolchain").write_text("leanprover/lean4:v4.36.0\n")
        header = root / manifest.HEADER_REL
        header.parent.mkdir(parents=True)
        header.write_text("// verified header\n")
        build = root / "build"
        build.mkdir()
        binary = build / "gpu_mcu_test.elf.hsaco"
        binary.write_bytes(b"hsaco\x00\x01")
        (build / "gpu_mcu_images.txt").write_text(f"{binary}\n")
        (build / "CMakeCache.txt").write_text(
            f"CMAKE_HOME_DIRECTORY:INTERNAL={root}\n"
            "CMAKE_HIP_ARCHITECTURES:STRING=gfx1201\nCMAKE_BUILD_TYPE:STRING=Release\n")
        payload = {
            "schema_version": 1,
            "git_commit": "0" * 40,
            "arch": "gfx1201",
            "architectures": ["gfx1201"],
            "build_dir": "build",
            "lean": {
                "toolchain_sha256": manifest.sha256_file(formal / "lean-toolchain"),
                "sources": [],
                "axiom_audit": {"sorry_count": 0},
            },
            "codegen": {
                "header": manifest.HEADER_REL.as_posix(),
                "header_sha256": manifest.sha256_file(header),
            },
            "static_checks": {
                "hsaco": {
                    "binaries": manifest.hsaco_binaries(root, build),
                    "binary_count": 1,
                }
            },
        }
        return manifest.seal_payload(payload)

    def verify(self, root: Path, payload: dict) -> None:
        manifest.verify_certificate(
            payload, root, root / "build", "gfx1201",
            run_codegen=False, check_git=False, deep=False,
        )

    def test_build_manifest_round_trip_and_resealed_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = self.make_fixture(root)
            gates = {key: fixture[key] for key in ("lean", "codegen", "static_checks")}
            args = ["--repo-root", tmp]
            with patch.object(manifest, "git_head", return_value="0" * 40) as head, \
                 patch.object(manifest, "run_gates", return_value=gates):
                self.assertEqual(manifest.main(args), 0)
                path = root / "build/verification_manifest.json"
                self.assertFalse((root / "verification_manifest.json").exists())
                self.assertEqual(json.loads(path.read_text()), fixture)
                self.assertEqual(manifest.main(args + ["--verify"]), 0)
                head.return_value = "1" * 40
                self.assertEqual(manifest.main(args + ["--verify"]), 1)
                self.assertEqual(manifest.main(args), 0)
                payload = json.loads(path.read_text())
                payload["static_checks"]["spills"] = {"spill_count": 3}
                path.write_text(json.dumps(manifest.seal_payload(payload)))
                self.assertEqual(manifest.main(args + ["--verify"]), 1)
                self.assertEqual(manifest.main(args + ["--arch", "gfx1200"]), 1)

    def test_image_list_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = self.make_fixture(root)
            build = root / "build"
            (build / "gpu_mcu_stale.elf.hsaco").write_bytes(b"stale")
            self.verify(root, payload)
            images = build / "gpu_mcu_images.txt"
            for text in ("", images.read_text() * 2, str(root / "gpu_mcu_test.elf.hsaco")):
                images.write_text(text)
                with self.assertRaises(manifest.VerificationError):
                    self.verify(root, payload)

    def test_duplicate_json_keys_are_rejected(self) -> None:
        with self.assertRaises(manifest.VerificationError):
            json.loads('{"arch":"gfx1200","arch":"gfx1201"}', object_pairs_hook=manifest.unique_object)

    def test_valid_certificate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = self.make_fixture(root)
            self.verify(root, payload)

    def test_header_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = self.make_fixture(root)
            (root / manifest.HEADER_REL).write_text("// one character changed\n")
            with self.assertRaises(manifest.VerificationError):
                self.verify(root, payload)

    def test_hsaco_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = self.make_fixture(root)
            binary = root / "build/gpu_mcu_test.elf.hsaco"
            binary.write_bytes(b"hsaco\x00\x02")
            with self.assertRaises(manifest.VerificationError):
                self.verify(root, payload)

    def test_manifest_field_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = self.make_fixture(root)
            changed = copy.deepcopy(payload)
            changed["lean"]["axiom_audit"]["sorry_count"] = 1
            with self.assertRaises(manifest.VerificationError):
                self.verify(root, changed)

    def test_certificate_hash_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = self.make_fixture(root)
            changed = copy.deepcopy(payload)
            changed["certificate_sha256"] = "0" * 64
            with self.assertRaises(manifest.VerificationError):
                self.verify(root, changed)

    def test_lean_source_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = self.make_fixture(root)
            (root / "formal/gpu_mcu/ShelfMcu").mkdir()
            (root / "formal/gpu_mcu/ShelfMcu/New.lean").write_text("def x := 1\n")
            with self.assertRaises(manifest.VerificationError):
                self.verify(root, payload)


if __name__ == "__main__":
    unittest.main()
