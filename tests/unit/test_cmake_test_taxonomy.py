from collections import Counter
import os
from pathlib import Path
import re
import select
import signal
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/server"))
import exl3_synthetic_support
import run_server_regression as server_runner


SHELF_ADD_TEST_KEYWORDS = {
    "NAME", "SOURCE", "TIMEOUT", "GPU_COUNT", "GPU_COST_GB",
    "LIBRARIES", "LABELS", "DEFS", "DEPENDS",
}


def parse_cmake_tests(cmake_text: str) -> tuple[dict[str, set[str]], list[tuple[str, list[str]]]]:
    uncommented = "\n".join(
        line.split("#", 1)[0] for line in cmake_text.splitlines()
    )
    labels_by_test: dict[str, set[str]] = {}
    dup_libs: list[tuple[str, list[str]]] = []

    for match in re.finditer(r"shelf_add_test\(([^)]+)\)", uncommented):
        tokens = match.group(1).split()
        sections: dict[str, list[str]] = {}
        current = None
        for tok in tokens:
            if tok in SHELF_ADD_TEST_KEYWORDS:
                current = tok
                sections.setdefault(current, [])
            elif current is not None:
                sections[current].append(tok)
        name = sections["NAME"][0]
        raw_labels = " ".join(sections.get("LABELS", [])).strip('"')
        labels_by_test[name] = {item for item in raw_labels.split(";") if item}
        libs = sections.get("LIBRARIES", [])
        dups = [lib for lib, count in Counter(libs).items() if count > 1]
        if dups:
            dup_libs.append((name, sorted(dups)))

    for match in re.finditer(r"add_test\(\s*NAME\s+(\S+)", uncommented):
        name = match.group(1)
        if name == "${SHELF_TEST_NAME}":
            continue
        labels_by_test.setdefault(name, set())

    for match in re.finditer(
        r"set_tests_properties\(\s*(\S+)\s+PROPERTIES(.*?)\)",
        uncommented,
        re.DOTALL,
    ):
        name, body = match.group(1), match.group(2)
        if name == "${SHELF_TEST_NAME}":
            continue
        label_match = re.search(r'LABELS\s+"([^"]+)"', body)
        if label_match:
            labels_by_test.setdefault(name, set()).update(
                item for item in label_match.group(1).split(";") if item
            )

    return labels_by_test, dup_libs


class TestCmakeTaxonomy(unittest.TestCase):
    def test_cmake_labels_and_unique_libraries(self):
        cmake_text = (ROOT / "cmake/tests.cmake").read_text(encoding="utf-8")
        labels_by_test, dup_libs = parse_cmake_tests(cmake_text)
        self.assertGreater(len(labels_by_test), 200)
        self.assertEqual(dup_libs, [])
        resource_labels = {"cpu", "gpu1", "gpu2", "gpu4", "gpu${ranks}"}
        for name, labels in sorted(labels_by_test.items()):
            with self.subTest(test=name):
                self.assertNotIn("benchmark", labels)
                tiers = labels & {"required", "optional"}
                self.assertEqual(len(tiers), 1, f"{name}: labels={sorted(labels)}")
                resources = labels & resource_labels
                self.assertEqual(len(resources), 1, f"{name}: labels={sorted(labels)}")

    def test_no_release_disabled_assert_in_tests(self):
        offenders = []
        pattern = re.compile(r"(?<![a-zA-Z0-9_])assert\s*\(")
        for path in sorted((ROOT / "tests").rglob("*")):
            if path.suffix not in (".cpp", ".hip", ".h"):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if pattern.search(text):
                offenders.append(str(path.relative_to(ROOT)))
        self.assertEqual(offenders, [])

    def test_no_fixed_temp_directory_collisions(self):
        offenders = []
        pattern = re.compile(r'temp_directory_path\(\)\s*/\s*"shelf_test_[^"]+"')
        for path in sorted((ROOT / "tests").rglob("*")):
            if path.suffix not in (".cpp", ".hip", ".h"):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if pattern.search(text):
                offenders.append(str(path.relative_to(ROOT)))
        self.assertEqual(offenders, [])

    def test_server_regression_manifest_and_timeout(self):
        self.assertEqual(server_runner.validate_manifest(), [])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "hang.py"
            pid_file = root / "child.pid"
            child = (
                "import os, signal, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "with open('child.pid', 'w') as f: f.write(str(os.getpid()))\n"
                "time.sleep(60)\n"
            )
            script.write_text(
                "import subprocess, sys, time\n"
                f"subprocess.Popen([sys.executable, '-c', {child!r}], "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            result = server_runner.run_test(script.name, os.environ.copy(), tail=10, timeout=2, server_dir=root)
            self.assertEqual(result, "fail")
            self.assertTrue(pid_file.is_file(), "child never reached its signal handler")
            try:
                fd = os.pidfd_open(int(pid_file.read_text()))
            except ProcessLookupError:
                return
            try:
                poll = select.poll()
                poll.register(fd, select.POLLIN)
                if not poll.poll(2000):
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                    self.fail("child survived timeout cleanup")
            finally:
                os.close(fd)

    def test_exl3_synthetic_support_constants(self):
        self.assertEqual(exl3_synthetic_support.MUL24_MARKER, 0xDCD12D)
        self.assertNotEqual(exl3_synthetic_support.BAD_CODEBOOK_MARKER, exl3_synthetic_support.MUL24_MARKER)


if __name__ == "__main__":
    unittest.main()
