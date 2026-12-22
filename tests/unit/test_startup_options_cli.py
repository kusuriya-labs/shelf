#!/usr/bin/env python3
"""CPU-only regression tests for tiered startup option help."""

from __future__ import annotations

import argparse
import subprocess
import sys


def run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_help(result: subprocess.CompletedProcess[str], all_tiers: bool) -> None:
    require(result.returncode == 0, result.stdout)
    require("Basic options:" in result.stdout, result.stdout)
    if all_tiers:
        require("Advanced options:" in result.stdout, result.stdout)
        require("Debug / experimental options:" in result.stdout, result.stdout)
    else:
        require("--help-all" in result.stdout, result.stdout)
        require("Advanced options:" not in result.stdout, result.stdout)
        require("Debug / experimental options:" not in result.stdout, result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compute", required=True)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--server", required=True)
    args = parser.parse_args()
    compute = args.compute
    bench = args.bench
    server = [sys.executable, args.server]

    basic = run([compute, "--help"])
    check_help(basic, False)
    require("--dump-logits" not in basic.stdout, basic.stdout)
    compute_all = run([compute, "--help-all"])
    check_help(compute_all, True)
    require("--dump-logits" in compute_all.stdout, compute_all.stdout)

    check_help(run([compute, "mistral5", "--help"]), False)
    mistral_all = run([compute, "mistral5", "--help-all"])
    check_help(mistral_all, True)
    require("--dump-logits" in mistral_all.stdout, mistral_all.stdout)
    check_help(run([compute, "hy4", "--help"]), False)
    hy4_all = run([compute, "hy4", "--help-all"])
    check_help(hy4_all, True)
    require("--dump-logits" in hy4_all.stdout, hy4_all.stdout)
    require("--mtp-drafts 0" in hy4_all.stdout, hy4_all.stdout)
    hy4_value_help = run([compute, "hy4", "--model-dir", "--help"])
    require(hy4_value_help.returncode != 0 and "Basic options:" not in hy4_value_help.stdout,
            hy4_value_help.stdout)
    inkling = run([compute, "inkling2", "--help-all"])
    require(inkling.returncode == 0 and "Positional arguments" in inkling.stdout,
            inkling.stdout)

    bench_basic = run([bench, "--help"])
    check_help(bench_basic, False)
    require("qsa-select" not in bench_basic.stdout, bench_basic.stdout)
    bench_all = run([bench, "--help-all"])
    check_help(bench_all, True)
    require("qsa-select" in bench_all.stdout, bench_all.stdout)

    check_help(run(server + ["--help"]), False)
    server_all = run(server + ["--help-all"])
    check_help(server_all, True)
    require("--logit-bias-file" in server_all.stdout, server_all.stdout)
    require("--loop-adapter" not in server_all.stdout, server_all.stdout)
    require("--loop-depth" not in server_all.stdout, server_all.stdout)

    for command in (
        [compute, "--decode-backend", "hip"],
        [bench, "pp", "--decode-backend", "hip"],
        [bench, "tg", "--decode-backend", "hip"],
        [bench, "suite", "--decode-backend", "hip"],
    ):
        result = run(command)
        require(result.returncode != 0, f"accepted removed option: {command}\n{result.stdout}")
        require("decode-backend" in result.stdout, result.stdout)

    for command in (
        [compute, "--dflash2-radix-topn", "1"],
        [compute, "--moe-cache-swap-budget", "64"],
        [compute, "--prefix-cache-strategy", "slot"],
        [compute, "--tp-transport", "host"],
        [compute, "--verify-weights", "1"],
        [bench, "pp", "--gap-keepalive", "100"],
        [bench, "tg", "--tokens-offset", "8"],
        [bench, "suite", "--tp", "2"],
    ):
        result = run(command)
        require(result.returncode != 0, f"accepted purged option: {command}\n{result.stdout}")

    print("startup options CLI tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
