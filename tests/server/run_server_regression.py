#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import OrderedDict
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = Path(__file__).resolve().parent
DEFAULT_TIMEOUT_SECONDS = 600

GROUPS = OrderedDict([
    ("core", [
        "test_server_cli.py",
        "test_prefix_save_hint.py",
        "test_replica_router.py",
        "test_compute_client_reader.py",
        "test_p2p_aborted_zombie.py",
        "test_dflash2_grammar_protocol.py",
        "test_compute_adaptive_c32.py",
        "test_compute_input_ids.py",
        "test_compute_pids_scope.py",
        "test_compute_service.py",
        "test_compute_token_mask.py",
        "test_compute_dflash2.py",
        "test_compute_dflash2_grammar_protocol.py",
        "test_compute_dflash2_tree.py",
        "test_compute_dflash2_rotg4.py",
        "test_compute_dflash2_unaligned.py",
        "test_compute_dflash2_prefix_long.py",
        "test_server_dflash2.py",
        "test_server_dflash2_tree.py",
        "test_server_dflash2_switch.py",
        "test_server_dflash2_grammar.py",
        "test_server_models.py",
        "test_server_meta.py",
        "test_server_chat.py",
        "test_server_structured_output.py",
        "test_server_responses.py",
        "test_server_stream.py",
        "test_server_eos_contract.py",
        "test_server_ignore_eos_readiness.py",
        "test_plamo3_template.py",
        "test_hunyuan_dense_startup.py",
        "test_hunyuan_dense_template.py",
        "test_inference_budget.py",
    ]),
    ("bench", [
        "test_shelf_bench_suite.py",
    ]),
    ("commonized-runtime", [
        "test_commonized_runtime_e2e.py",
    ]),
    ("tools", [
        "test_server_tools.py",
        "test_server_stream_tools.py",
        "test_server_tool_regression.py",
        "test_server_strict_tools.py",
    ]),
    ("reasoning", [
        "test_reasoning_parser.py",
        "test_reasoning_request.py",
        "test_compute_thinking_budget.py",
        "test_server_reasoning.py",
        "test_server_reasoning_stream.py",
        "test_server_reasoning_tools.py",
        "test_server_issue12_reasoning_tokens.py",
    ]),
    ("unsupported", [
        "test_server_unsupported.py",
        "test_server_stop.py",
        "test_server_stop_prefix.py",
        "test_compute_prefix_contract.py",
        "test_feature_contract.py",
        "test_server_issue13_content_validation.py",
        "test_server_input_types.py",
    ]),
    ("concurrency-cancel", [
        "test_compute_cancel.py",
        "test_compute_concurrency.py",
        "test_server_concurrency.py",
        "test_server_stream_cancel.py",
        "test_server_context_boundary.py",
    ]),
    ("agent", [
        "test_agent_opencode.py",
    ]),
])


def validate_manifest(server_dir: Path = SERVER_DIR) -> list[str]:
    errors = []
    seen = {}
    for group, tests in GROUPS.items():
        for name in tests:
            if name in seen:
                errors.append(f"duplicate test {name} in groups {seen[name]} and {group}")
            else:
                seen[name] = group
            if not (server_dir / name).is_file():
                errors.append(f"missing test file {name} in group {group}")
    return errors


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Canonical Shelf server regression runner.")
    parser.add_argument("--group", action="append", default=[],
                        help="group to run (repeatable)")
    parser.add_argument("--all", action="store_true", help="run every group")
    parser.add_argument("--list", action="store_true", help="list groups and exit")
    parser.add_argument("--tail", type=int, default=40,
                        help="output lines to show for a failing test")
    default_timeout = os.environ.get("SHELF_SERVER_TEST_TIMEOUT", str(DEFAULT_TIMEOUT_SECONDS))
    parser.add_argument("--timeout", type=int, default=default_timeout,
                        help="per-test timeout in seconds (0 disables timeout)")
    args = parser.parse_args(argv)
    if args.timeout < 0:
        parser.error("--timeout must be nonnegative")
    return args


def selected(args):
    if args.all:
        return list(GROUPS)
    if args.group:
        unknown = [g for g in args.group if g not in GROUPS]
        if unknown:
            raise SystemExit(f"unknown group(s): {', '.join(unknown)}")
        return args.group
    raise SystemExit("select at least one --group or --all")


def test_env(extra=None):
    env = dict(os.environ)
    env.setdefault("SHELF_BUILD_DIR", str(REPO_ROOT / "build"))
    env.setdefault("PYTHONUNBUFFERED", "1")
    if extra:
        env.update(extra)
    return env


def _signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def run_test(name, env, tail, timeout=DEFAULT_TIMEOUT_SECONDS, server_dir: Path = SERVER_DIR):
    path = server_dir / name
    started = time.monotonic()
    timed_out = False
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-u", str(path)],
            cwd=str(server_dir), env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
        try:
            with os.fdopen(os.pidfd_open(proc.pid), "rb", buffering=0) as leader:
                poller = select.poll()
                poller.register(leader, select.POLLIN)
                if not poller.poll(timeout * 1000 if timeout else None):
                    timed_out = True
                    _signal_group(proc.pid, signal.SIGTERM)
                    poller.poll(5000)
        finally:
            _signal_group(proc.pid, signal.SIGKILL)
            proc.wait()
        log.seek(0)
        output = log.read()
    duration = time.monotonic() - started
    if timed_out:
        lines = output.rstrip().splitlines()
        shown = "\n".join(lines[-tail:]) if tail > 0 and lines else ""
        if shown:
            print(shown)
        print(f"[FAIL] {name} (timeout>{timeout}s, {duration:.1f}s)")
        return "fail"
    if proc.returncode == 77:
        print(f"[SKIP] {name} ({duration:.1f}s)")
        return "skip"
    if proc.returncode != 0:
        lines = output.rstrip().splitlines()
        shown = "\n".join(lines[-tail:]) if tail > 0 else ""
        print(shown)
        print(f"[FAIL] {name} (rc={proc.returncode}, {duration:.1f}s)")
        return "fail"
    for line in output.splitlines():
        if "skip" in line.lower():
            print(f"  {name}: {line.strip()}")
    summary = ""
    for line in reversed(output.splitlines()):
        if "passed=" in line:
            summary = line.strip()
            break
    print(f"[PASS] {name} ({duration:.1f}s) {summary}")
    return "pass"


def main(argv=None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    manifest_errors = validate_manifest()
    if manifest_errors:
        for err in manifest_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if args.list:
        for group, tests in GROUPS.items():
            print(f"{group}: {len(tests)}")
            for test in tests:
                print(f"  {test}")
        return 0

    groups = selected(args)
    env = test_env()

    failures = []
    passed = []
    skipped = []
    print(f"server regression: groups={','.join(groups)}")
    for group in groups:
        print(f"===== group {group} =====")
        for test in GROUPS[group]:
            result = run_test(test, env, args.tail, timeout=args.timeout)
            if result == "pass":
                passed.append(test)
            elif result == "skip":
                skipped.append(test)
            else:
                failures.append(test)

    print(f"===== SUMMARY passed={len(passed)} skipped={len(skipped)} failed={len(failures)}")
    for test in skipped:
        print(f"  SKIP {test}")
    if failures:
        for test in failures:
            print(f"  FAIL {test}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
