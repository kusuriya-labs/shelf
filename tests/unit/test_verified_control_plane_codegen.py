#!/usr/bin/env python3
"""CPU drift test for the Lean verified-control-plane generator."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def lake_executable() -> str | None:
    configured = os.environ.get("SHELF_LAKE_EXECUTABLE")
    if configured and Path(configured).is_file():
        return configured
    found = shutil.which("lake")
    if found:
        return found
    elan = Path.home() / ".elan/bin/lake"
    return str(elan) if elan.is_file() else None


@unittest.skipUnless(lake_executable(), "lake is required for code generation")
class TestVerifiedControlPlaneCodegen(unittest.TestCase):
    def test_one_byte_drift_is_rejected(self) -> None:
        lake = lake_executable()
        assert lake is not None
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                ("--output", Path(tmp) / "verified_control_plane.h"),
                ("--sync-output", Path(tmp) / "verified_sync_ops.h"),
                ("--contracts-output", Path(tmp) / "verified_isa_contracts.json"),
            ]
            for flag, output in cases:
                with self.subTest(flag=flag):
                    base = [lake, "exe", "shelf-mcu-cert", "codegen",
                            "--repo-root", str(ROOT), flag, str(output)]
                    generated = subprocess.run(base, cwd=ROOT / "formal/gpu_mcu",
                                               capture_output=True, text=True)
                    self.assertEqual(generated.returncode, 0, generated.stderr)
                    output.write_bytes(output.read_bytes() + b" ")
                    checked = subprocess.run(base + ["--check"], cwd=ROOT / "formal/gpu_mcu",
                                             capture_output=True, text=True)
                    self.assertNotEqual(checked.returncode, 0)
                    self.assertIn("DRIFT", checked.stderr)


if __name__ == "__main__":
    unittest.main()
