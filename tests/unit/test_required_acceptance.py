import json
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
                    (passed, 0, {"one"}), ("", 0, {"one"}),
                    (passed, 0, {"one", "two"}), (passed * 2, 0, {"one"}),
                    (passed, 1, {"one"}), ('<testcase name="one"><skipped/></testcase>', 0, {"one"})]:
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


if __name__ == "__main__":
    unittest.main()
