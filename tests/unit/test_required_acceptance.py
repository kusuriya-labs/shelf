import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_required_acceptance as gate


class RequiredAcceptanceTests(unittest.TestCase):
    def test_inventory_and_exit_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = root / "report"
            xml = root / "result.xml"
            passed = '<testcase name="one"/>'
            for cases, code, expected in [
                    (passed, 0, {"one"}),
                    ("", 0, {"one"}),
                    (passed, 0, {"one", "two"}),
                    (passed + '<testcase name="extra"/>', 0, {"one"}),
                    (passed * 2, 0, {"one"}),
                    (passed, 1, {"one"}),
                    ('<testcase name="one"><skipped/></testcase>', 0, {"one"}),
                    ('<testcase name="one" status="disabled"/>', 0, {"one"}),
                    ('<testcase name="one"><error>boom</error></testcase>', 0, {"one"})]:
                with self.subTest(cases=cases, code=code, expected=expected):
                    xml.write_text("<testsuite>" + cases + "</testsuite>")
                    self.assertEqual(gate.parse_junit(xml, report, expected, code) == 0,
                                     cases == passed and code == 0 and expected == {"one"})
            xml.write_text("<testsuite")
            self.assertNotEqual(gate.parse_junit(xml, report, {"one"}, 0), 0)

    def test_ctest_exit_77_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "CTestTestfile.cmake"
            for code in (0, 77):
                config.write_text(f'add_test(sample "{sys.executable}" "-c" "raise SystemExit({code})")\n'
                                  'set_tests_properties(sample PROPERTIES LABELS required SKIP_RETURN_CODE 77)\n')
                self.assertEqual(gate.run_required_tests(root, root / "report"), int(code != 0))

    def test_stale_result_is_never_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "required-ctest.xml").write_text('<testsuite><testcase name="one"/></testsuite>')
            listing = json.dumps({"tests": [{"name": "one"}]})
            for code in (0, 1):
                with self.subTest(code=code), patch.object(subprocess, "run", side_effect=[
                        subprocess.CompletedProcess([], 0, listing, ""),
                        subprocess.CompletedProcess([], code, "", "")]):
                    self.assertNotEqual(gate.run_required_tests(root, root / "report"), 0)

    def test_env_report_reads_cmake_cache_rocm_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rocm = root / "rocm-10.2"
            (rocm / ".info").mkdir(parents=True)
            (rocm / ".info" / "version").write_text("10.2.0-test\n")
            compiler = rocm / "clang++"
            compiler.write_text(f"#!{sys.executable}\nprint('AMD clang 24.0.0-test')\n")
            compiler.chmod(0o755)
            cache_file = root / "CMakeCache.txt"
            cache_file.write_text(
                f"SHELF_ROCM_ROOT:PATH={rocm}\n"
                f"CMAKE_HIP_COMPILER:FILEPATH={compiler}\n"
                "CMAKE_HIP_ARCHITECTURES:STRING=gfx1201\n"
            )
            cache = gate.read_cmake_cache(cache_file)
            real_which = gate.shutil.which
            with patch.dict(os.environ, {"ROCM_PATH": str(root / "other"), "CMAKE_HIP_ARCHITECTURES": "other"}):
                with patch.object(gate.shutil, "which", side_effect=lambda name: None if name == "rocm-smi" else real_which(name)):
                    report = gate.env_report(gate.REPO_ROOT, cache)
            self.assertIn(f"ROCM_ROOT: {rocm}", report)
            self.assertIn("ROCM_VERSION: 10.2.0-test", report)
            self.assertIn("HIP_VERSION: AMD clang 24.0.0-test", report)
            self.assertIn("CMAKE_HIP_ARCHITECTURES: gfx1201", report)


if __name__ == "__main__":
    unittest.main()
