#!/usr/bin/env python3
"""Startup option help tiers and documentation generation tests."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "apps" / "server"))

import shelf_server  # noqa: E402

SPEC = importlib.util.spec_from_file_location("gen_cli_docs", ROOT / "tools" / "gen_cli_docs.py")
assert SPEC is not None and SPEC.loader is not None
gen_cli_docs = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gen_cli_docs
SPEC.loader.exec_module(gen_cli_docs)


def server_help(*args: str) -> str:
    output = StringIO()
    with redirect_stdout(output):
        try:
            shelf_server.parse_args(list(args))
        except SystemExit as error:
            if error.code != 0:
                raise
    return output.getvalue()


class TestStartupOptionsHelp(unittest.TestCase):
    def test_server_basic_help(self):
        text = server_help("--help")
        self.assertIn("Basic options:", text)
        self.assertIn("  --help-all", text)
        self.assertIn("--model-dir", text)
        self.assertNotIn("Advanced options:", text)
        self.assertNotIn("--loop-adapter", text)

    def test_server_help_all_has_three_tiers(self):
        text = server_help("--help-all")
        self.assertIn("Basic options:", text)
        self.assertIn("Advanced options:", text)
        self.assertIn("Debug / experimental options:", text)
        self.assertIn("--loop-adapter", text)
        self.assertIn("--dflash2-radix-topn", text)
        self.assertIn("Radix top-n", text)

    def test_server_tier_counts_and_current_aliases(self):
        parser = shelf_server.build_server_parser()
        groups = {group.title: group for group in parser._action_groups}
        basic = [action for action in groups["Basic options"]._group_actions
                 if action.dest not in ("help", "help_all")]
        debug = groups["Debug / experimental options"]._group_actions
        self.assertEqual(len(basic), 26)
        self.assertIn("vision_device", {action.dest for action in basic})
        advanced = groups["Advanced options"]._group_actions
        self.assertIn("vision_cpu_dtype", {action.dest for action in advanced})
        self.assertEqual(len(debug), 9)
        opts = shelf_server.parse_args([
            "--model-dir", "models/unused", "--device", "0,1", "--dp", "1", "--tp", "2",
        ])
        self.assertEqual(opts.data_parallel, 1)
        self.assertEqual(opts.tensor_parallel, 2)

    def test_help_flag_does_not_replace_missing_option_value(self):
        for flag in ("--help", "--help-all"):
            with redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    shelf_server.parse_args(["--model-dir", flag])
            self.assertEqual(raised.exception.code, 2)

    def test_server_radix_topn_bounds_and_forwarding(self):
        for value in ("0", "1", "4294967295"):
            opts = shelf_server.parse_args([
                "--model-dir", "models/unused",
                "--dflash2-model-dir", "draft/unused",
                "--dflash2-radix-topn", value,
            ])
            self.assertEqual(opts.dflash2_radix_topn, int(value))
            argv = shelf_server.build_compute_argv(opts)
            index = argv.index("--dflash2-radix-topn")
            self.assertEqual(argv[index + 1], value)

        for value in ("-1", "4294967296", "abc", "1.0"):
            with redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    shelf_server.parse_args([
                        "--model-dir", "models/unused",
                        "--dflash2-radix-topn", value,
                    ])
            self.assertEqual(raised.exception.code, 2)

    def test_doc_parser_preserves_tiers(self):
        sample = """Basic options:
  --one  first
Advanced options:
  --two  second
Debug / experimental options:
  --three  third
"""
        rows = gen_cli_docs.parse_help(sample, with_tiers=True)
        self.assertEqual(rows, [
            ("Basic", "--one", "first"),
            ("Advanced", "--two", "second"),
            ("Debug / experimental", "--three", "third"),
        ])
        table = gen_cli_docs.render_table(rows)
        self.assertIn("| tier | option | 説明 |", table)
        self.assertIn("| Debug / experimental | `--three` | third |", table)


if __name__ == "__main__":
    unittest.main()
