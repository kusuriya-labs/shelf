#!/usr/bin/env python3
"""shelf-server の CLI が prefix cache の option を shelf-compute へ転送することを固定する。"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from unittest.mock import patch
import site
import sys
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

user_site = site.getusersitepackages()
if user_site and user_site not in sys.path:
    sys.path.append(user_site)

SERVER_DIR = Path(__file__).resolve().parents[2] / "src" / "apps" / "server"
sys.path.insert(0, str(SERVER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import shelf_server  # noqa: E402
from support import Checker  # noqa: E402


def value_of(argv: list[str], flag: str) -> str | None:
    if flag not in argv:
        return None
    index = argv.index(flag)
    if index + 1 >= len(argv):
        return None
    return argv[index + 1]


def check_cli_error(checker: Checker, args: list[str], expected: str) -> None:
    stderr = StringIO()
    try:
        with redirect_stderr(stderr):
            shelf_server.parse_args(["--model-dir", "models/unused", *args])
    except SystemExit as error:
        diagnostic = stderr.getvalue().rstrip()
        checker.check(" ".join(args), error.code == 2 and diagnostic.endswith(expected), diagnostic)
    else:
        checker.check(" ".join(args), False, "accepted")


def main() -> int:
    checker = Checker("server-cli")
    with tempfile.TemporaryDirectory() as model_dir:
        (Path(model_dir) / "config.json").write_text('{"model_type":"hy_v4_flash"}')
        auto_hy4 = shelf_server.parse_args(["--model-dir", model_dir, "--backbone-tp", "1"])
        try:
            asyncio.run(shelf_server._serve(auto_hy4))
        except SystemExit as error:
            checker.check("auto-hy4-backbone-rejected", "--backbone-tp" in str(error), str(error))
        else:
            checker.check("auto-hy4-backbone-rejected", False, "accepted --backbone-tp")
    opts = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--device", "0",
        "--prefix-cache", "0",
        "--prefix-cache-checkpoints", "6",
        "--prefix-cache-save-interval", "4096",
        "--prefix-cache-strategy", "slot",
        "--prefix-cache-policy", "keep-all",
    ])
    argv = shelf_server.build_compute_argv(opts)
    checker.check("enabled-forwarded", value_of(argv, "--prefix-cache") == "0",
                  repr(value_of(argv, "--prefix-cache")))
    checker.check("checkpoints-forwarded",
                  value_of(argv, "--prefix-cache-checkpoints") == "6",
                  repr(value_of(argv, "--prefix-cache-checkpoints")))
    checker.check("save-interval-forwarded",
                  value_of(argv, "--prefix-cache-save-interval") == "4096",
                  repr(value_of(argv, "--prefix-cache-save-interval")))
    checker.check("strategy-forwarded",
                  value_of(argv, "--prefix-cache-strategy") == "slot",
                  repr(value_of(argv, "--prefix-cache-strategy")))
    checker.check("policy-forwarded",
                  value_of(argv, "--prefix-cache-policy") == "keep-all",
                  repr(value_of(argv, "--prefix-cache-policy")))

    auto_opts = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--device", "0",
        "--prefix-cache-checkpoints", "auto",
        "--prefix-cache-policy", "tip-only",
    ])
    auto_argv = shelf_server.build_compute_argv(auto_opts)
    checker.check("checkpoints-auto-forwarded",
                  value_of(auto_argv, "--prefix-cache-checkpoints") == "auto",
                  repr(value_of(auto_argv, "--prefix-cache-checkpoints")))
    checker.check("policy-tip-only-forwarded",
                  value_of(auto_argv, "--prefix-cache-policy") == "tip-only",
                  repr(value_of(auto_argv, "--prefix-cache-policy")))
    for bad_cp in ("0", "-1", "65536", "abc"):
        try:
            shelf_server.parse_args([
                "--model-dir", "models/unused",
                "--prefix-cache-checkpoints", bad_cp,
            ])
            checker.check(f"checkpoints-reject-{bad_cp}", False, "accepted")
        except SystemExit:
            checker.check(f"checkpoints-reject-{bad_cp}", True)
    try:
        shelf_server.parse_args([
            "--model-dir", "models/unused",
            "--prefix-cache-policy", "lru",
        ])
        checker.check("policy-reject-lru", False, "accepted")
    except SystemExit:
        checker.check("policy-reject-lru", True)

    from serverlib.compute_client import ComputeCapabilities
    caps = ComputeCapabilities.from_pong({
        "event": "pong",
        "protocol_version": 1,
        "capabilities": {
            "prefix_cache": True,
            "prefix_cache_checkpoints": 36,
            "prefix_cache_checkpoints_auto": True,
            "prefix_cache_policy": "geometric",
            "prefix_cache_host_bytes": 2831155200,
            "kv_cache_dtype": "rotg4:k4v4",
            "kv_cache_dtype_auto": True,
            "kv_tier": False,
            "mtp_enabled": True,
            "mtp_auto": True,
            "mtp_drafts": 2,
            "mtp_c1_auto_drafts": 4,
            "mtp_c1_dyn_k": True,
            "spec_mode": "mtp",
            "spec_drafts": 2,
            "ngram_enabled": True,
        },
    })
    checker.check("caps-checkpoints", caps.prefix_cache_checkpoints == 36, repr(caps))
    checker.check("caps-checkpoints-auto", caps.prefix_cache_checkpoints_auto is True, repr(caps))
    checker.check("caps-policy", caps.prefix_cache_policy == "geometric", repr(caps))
    checker.check("caps-host-bytes", caps.prefix_cache_host_bytes == 2831155200, repr(caps))
    checker.check("caps-kv-dtype", caps.kv_cache_dtype == "rotg4:k4v4" and caps.kv_cache_dtype_auto is True, repr(caps))
    checker.check("caps-mtp", caps.mtp_enabled is True and caps.mtp_auto is True and caps.mtp_drafts == 2, repr(caps))
    checker.check("caps-c1-dyn-k", caps.mtp_c1_dyn_k is True and caps.mtp_c1_auto_drafts == 4, repr(caps))
    checker.check("caps-spec-mode", caps.spec_mode == "mtp" and caps.ngram_enabled is True, repr(caps))

    chunk = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--device", "0",
        "--prefill-chunk", "1024",
    ])
    chunk_argv = shelf_server.build_compute_argv(chunk)
    checker.check("prefill-chunk-forwarded",
                  value_of(chunk_argv, "--prefill-chunk") == "1024",
                  repr(value_of(chunk_argv, "--prefill-chunk")))

    interval = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--device", "0",
        "--prefill-decode-interval", "4",
    ])
    checker.check("prefill-decode-interval-forwarded",
                  value_of(shelf_server.build_compute_argv(interval),
                           "--prefill-decode-interval") == "4",
                  repr(value_of(shelf_server.build_compute_argv(interval),
                                "--prefill-decode-interval")))
    disabled = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--device", "0",
        "--prefill-decode-interval", "0",
    ])
    checker.check("prefill-decode-interval-zero-forwarded",
                  value_of(shelf_server.build_compute_argv(disabled),
                           "--prefill-decode-interval") == "0",
                  "zero must be forwarded explicitly")
    for bad in ("-1", "1025"):
        try:
            shelf_server.parse_args([
                "--model-dir", "models/unused",
                "--device", "0",
                "--prefill-decode-interval", bad,
            ])
            checker.check(f"prefill-decode-interval-reject-{bad}", False, "accepted")
        except SystemExit:
            checker.check(f"prefill-decode-interval-reject-{bad}", True)

    defaults = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--device", "0",
    ])
    default_argv = shelf_server.build_compute_argv(defaults)
    checker.check("default-enabled",
                  value_of(default_argv, "--prefix-cache") == "1",
                  repr(value_of(default_argv, "--prefix-cache")))
    checker.check("default-strategy-radix",
                  value_of(default_argv, "--prefix-cache-strategy") == "radix",
                  repr(value_of(default_argv, "--prefix-cache-strategy")))
    checker.check("default-checkpoints",
                  value_of(default_argv, "--prefix-cache-checkpoints") == "auto",
                  repr(value_of(default_argv, "--prefix-cache-checkpoints")))
    checker.check("default-policy",
                  value_of(default_argv, "--prefix-cache-policy") == "geometric",
                  repr(value_of(default_argv, "--prefix-cache-policy")))
    checker.check("default-save-interval",
                  value_of(default_argv, "--prefix-cache-save-interval") == "4096",
                  repr(value_of(default_argv, "--prefix-cache-save-interval")))
    checker.check("既定の prefill chunk を転送する",
                  value_of(default_argv, "--prefill-chunk") == "8192",
                  repr(value_of(default_argv, "--prefill-chunk")))
    ngram_opts = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--device", "0",
        "--ngram",
        "--ngram-drafts", "15",
        "--ngram-min-match", "6",
        "--ngram-max-match", "32",
        "--ngram-stats", "1",
    ])
    ngram_argv = shelf_server.build_compute_argv(ngram_opts)
    checker.check("ngram-flag-forwarded", "--ngram" in ngram_argv, repr(ngram_argv))
    checker.check("ngram-drafts-forwarded",
                  value_of(ngram_argv, "--ngram-drafts") == "15",
                  repr(value_of(ngram_argv, "--ngram-drafts")))
    checker.check("ngram-min-match-forwarded",
                  value_of(ngram_argv, "--ngram-min-match") == "6",
                  repr(value_of(ngram_argv, "--ngram-min-match")))
    checker.check("ngram-max-match-forwarded",
                  value_of(ngram_argv, "--ngram-max-match") == "32",
                  repr(value_of(ngram_argv, "--ngram-max-match")))
    checker.check("ngram-stats-forwarded",
                  value_of(ngram_argv, "--ngram-stats") == "1",
                  repr(value_of(ngram_argv, "--ngram-stats")))
    no_ngram_opts = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--device", "0",
        "--mtp",
        "--no-ngram",
    ])
    no_ngram_argv = shelf_server.build_compute_argv(no_ngram_opts)
    checker.check("no-ngram-flag-forwarded", "--no-ngram" in no_ngram_argv, repr(no_ngram_argv))
    checker.check("no-ngram-omits-ngram", "--ngram" not in no_ngram_argv, repr(no_ngram_argv))
    try:
        shelf_server.parse_args([
            "--model-dir", "models/unused", "--ngram", "--no-ngram",
        ])
        checker.check("ngram-no-ngram-exclusive", False, "accepted")
    except SystemExit:
        checker.check("ngram-no-ngram-exclusive", True)
    checker.check("既定では decode 割り込みを転送しない",
                  "--prefill-decode-interval" not in default_argv,
                  repr(default_argv))
    hy4 = shelf_server.parse_args([
        "--model-dir", "body", "--placement", "owners.json", "--engram-dir", "fp8",
        "--dfly-dir", "draft", "--max-seq-len", "2304", "--compute", "shelf-compute",
    ])
    checker.check("hy4-ep3", shelf_server.build_compute_argv(hy4) == [
        "shelf-compute", "hy4", "serve", "--model-dir", "body", "--engram-dir", "fp8",
        "--device", "0", "--placement", "owners.json", "--max-seq-len", "2304", "--chunk", "1024",
        "--max-concurrent-requests", "4", "--dfly-dir", "draft", "--dfly-drafts", "4",
    ])
    checker.check("hy4-meta-default",
                  shelf_server.speculative_meta(hy4) == {"method": "dfly2", "drafts": 4, "adaptive": False})
    checker.check("hy4-no-adaptive-argv", "--dfly-adaptive" not in shelf_server.build_compute_argv(hy4))
    try:
        shelf_server.parse_args(["--model-dir", "body", "--placement", "owners.json",
                                 "--kv-cache-dtype", "rotg4"])
        checker.check("hy4-reject-rotg4", False)
    except SystemExit:
        checker.check("hy4-reject-rotg4", True)
    hy4_adaptive = shelf_server.parse_args([
        "--model-dir", "body", "--placement", "owners.json", "--engram-dir", "fp8",
        "--dfly-dir", "draft", "--dfly-adaptive",
    ])
    checker.check("hy4-adaptive-argv", "--dfly-adaptive" in shelf_server.build_compute_argv(hy4_adaptive))
    checker.check("hy4-adaptive-meta",
                  shelf_server.speculative_meta(hy4_adaptive) == {"method": "dfly2", "drafts": 4, "adaptive": True})
    for k in (2, 3, 4, 5):
        opts = shelf_server.parse_args([
            "--model-dir", "body", "--placement", "owners.json", "--dfly-dir", "draft",
            "--dfly-drafts", str(k),
        ])
        checker.check(f"hy4-drafts-argv-{k}", value_of(shelf_server.build_compute_argv(opts), "--dfly-drafts") == str(k))
        checker.check(f"hy4-meta-{k}",
                      shelf_server.speculative_meta(opts) == {"method": "dfly2", "drafts": k, "adaptive": False})
    old_env = os.environ.get("SHELF_HY4_DFLY_DRAFTS")
    old_adaptive_env = os.environ.get("SHELF_HY4_DFLY_ADAPTIVE")
    try:
        os.environ["SHELF_HY4_DFLY_DRAFTS"] = "3"
        os.environ["SHELF_HY4_DFLY_ADAPTIVE"] = "1"
        env_opts = shelf_server.parse_args(["--model-dir", "body", "--placement", "owners.json", "--dfly-dir", "draft"])
        checker.check("hy4-env-drafts", value_of(shelf_server.build_compute_argv(env_opts), "--dfly-drafts") == "3")
        checker.check("hy4-env-adaptive-argv", "--dfly-adaptive" in shelf_server.build_compute_argv(env_opts))
        checker.check("hy4-env-meta",
                      shelf_server.speculative_meta(env_opts) == {"method": "dfly2", "drafts": 3, "adaptive": True})
        os.environ["SHELF_HY4_DFLY_ADAPTIVE"] = "0"
        cli_override_opts = shelf_server.parse_args([
            "--model-dir", "body", "--placement", "owners.json", "--dfly-dir", "draft", "--dfly-adaptive",
        ])
        checker.check("hy4-cli-override-adaptive",
                      shelf_server.speculative_meta(cli_override_opts) == {
                          "method": "dfly2", "drafts": 3, "adaptive": True})
        os.environ["SHELF_HY4_DFLY_ADAPTIVE"] = "2"
        try:
            shelf_server.parse_args(["--model-dir", "body", "--placement", "owners.json"])
            checker.check("hy4-env-adaptive-reject-2", False)
        except SystemExit:
            checker.check("hy4-env-adaptive-reject-2", True)
        os.environ["SHELF_HY4_DFLY_ADAPTIVE"] = "0"
        os.environ["SHELF_HY4_DFLY_DRAFTS"] = "6"
        try:
            shelf_server.parse_args(["--model-dir", "body", "--placement", "owners.json"])
            checker.check("hy4-env-reject-6", False)
        except SystemExit:
            checker.check("hy4-env-reject-6", True)
    finally:
        if old_env is None:
            os.environ.pop("SHELF_HY4_DFLY_DRAFTS", None)
        else:
            os.environ["SHELF_HY4_DFLY_DRAFTS"] = old_env
        if old_adaptive_env is None:
            os.environ.pop("SHELF_HY4_DFLY_ADAPTIVE", None)
        else:
            os.environ["SHELF_HY4_DFLY_ADAPTIVE"] = old_adaptive_env
    for bad in ("0", "1", "6", "-1", "abc"):
        try:
            shelf_server.parse_args(["--model-dir", "body", "--placement", "owners.json", "--dfly-drafts", bad])
            checker.check(f"hy4-reject-{bad}", False)
        except SystemExit:
            checker.check(f"hy4-reject-{bad}", True)
    hy4_pc_off = shelf_server.parse_args([
        "--model-dir", "body", "--placement", "owners.json", "--engram-dir", "fp8",
        "--dfly-dir", "draft", "--max-seq-len", "2304", "--compute", "shelf-compute",
        "--prefix-cache", "0",
    ])
    checker.check("hy4-prefix-cache-off",
                  value_of(shelf_server.build_compute_argv(hy4_pc_off), "--prefix-cache") == "0")
    hy4_strat_off = shelf_server.parse_args([
        "--model-dir", "body", "--placement", "owners.json", "--prefix-cache-strategy", "off",
    ])
    checker.check("hy4-strategy-off",
                  value_of(shelf_server.build_compute_argv(hy4_strat_off), "--prefix-cache") == "0")
    qwen_strat_off = shelf_server.parse_args([
        "--model-dir", "models/unused", "--device", "0", "--prefix-cache-strategy", "off",
    ])
    qwen_strat_off_argv = shelf_server.build_compute_argv(qwen_strat_off)
    checker.check("qwen-strategy-off-disables-cache",
                  value_of(qwen_strat_off_argv, "--prefix-cache") == "0")
    checker.check("qwen-strategy-off-compute-strategy",
                  value_of(qwen_strat_off_argv, "--prefix-cache-strategy") == "radix")
    hy4_opts = shelf_server.parse_args([
        "--model-dir", "body", "--placement", "owners.json", "--kv-pool-tokens", "65536",
        "--prefill-decode-interval", "2",
    ])
    hy4_opts_argv = shelf_server.build_compute_argv(hy4_opts)
    checker.check("hy4-kv-pool-tokens", value_of(hy4_opts_argv, "--kv-pool-tokens") == "65536")
    checker.check("hy4-prefill-decode-interval", value_of(hy4_opts_argv, "--prefill-decode-interval") == "2")
    for chunk in (2048, 4096):
        opts = shelf_server.parse_args(["--model-dir", "body", "--placement", "owners.json", "--prefill-chunk", str(chunk)])
        checker.check("hy4-chunk", value_of(shelf_server.build_compute_argv(opts), "--chunk") == str(chunk))
    for ep, tp, slots in ((3, 1, 16), (4, 1, 4), (2, 2, 1)):
        opts = shelf_server.parse_args([
            "--model-dir", "body", "--placement", "owners.json", "--expert-parallel", str(ep),
            "--tensor-parallel", str(tp), "--device", ",".join(map(str, range(ep * tp))),
            "--max-concurrent-requests", str(slots),
        ])
        argv = shelf_server.build_compute_argv(opts)
        checker.check("hy4-parallel", value_of(argv, "--expert-parallel") == str(ep))
        checker.check("hy4-tp", value_of(argv, "--tensor-parallel") == (str(tp) if tp > 1 else None))
        checker.check("hy4-slots", value_of(argv, "--max-concurrent-requests") == str(slots))
    hy4_cpu = shelf_server.parse_args([
        "--model-dir", "body", "--engram-dir", "fp8", "--moe-cpu", "--moe-host-experts", "352",
    ])
    hy4_cpu_argv = shelf_server.build_compute_argv(hy4_cpu)
    checker.check("hy4-cpu-no-placement", "--placement" not in hy4_cpu_argv and "hy4" in hy4_cpu_argv)
    checker.check("hy4-cpu-flag", "--moe-cpu" in hy4_cpu_argv)
    checker.check("hy4-cpu-host-experts", value_of(hy4_cpu_argv, "--moe-host-experts") == "352")
    for good_kv in ("bf16", "fp8", "rotg4", "rotg4:k4v4", "rotg4:k5v4", "rotg4:s16", "rotg4:k5v4:s16"):
        kv_opts = shelf_server.parse_args(["--model-dir", "models/unused", "--kv-cache-dtype", good_kv])
        checker.check(f"kv-accept-{good_kv}",
                      value_of(shelf_server.build_compute_argv(kv_opts), "--kv-cache-dtype") == good_kv)
    for bad_kv in ("octave:c4v4", "octave:c5v5", "rotg4:", "rotg4:k4v5", "rotg4:s0", "rotg4:k5v4:s0", "rotg4:s8", "int4"):
        try:
            shelf_server.parse_args(["--model-dir", "models/unused", "--kv-cache-dtype", bad_kv])
            checker.check(f"kv-reject-{bad_kv}", False, "accepted")
        except SystemExit:
            checker.check(f"kv-reject-{bad_kv}", True)
    thinking_defaults = shelf_server.parse_args(["--model-dir", "models/unused"])
    checker.check("default-presence-penalty-none",
                  thinking_defaults.default_presence_penalty is None)
    checker.check("default-reasoning-budget-zero",
                  thinking_defaults.reasoning_budget_tokens == 0)
    checker.check("default-answer-reserve-2048",
                  thinking_defaults.answer_reserve_tokens == 2048)
    checker.check("default-reasoning-close-mode-soft",
                  thinking_defaults.reasoning_close_mode == "soft")
    thinking_custom = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--default-presence-penalty", "0.5",
        "--reasoning-budget-tokens", "8192",
        "--answer-reserve-tokens", "4096",
        "--reasoning-close-mode", "hard",
    ])
    checker.check("custom-presence-penalty", thinking_custom.default_presence_penalty == 0.5)
    checker.check("custom-reasoning-budget", thinking_custom.reasoning_budget_tokens == 8192)
    checker.check("custom-answer-reserve", thinking_custom.answer_reserve_tokens == 4096)
    checker.check("custom-reasoning-close-mode", thinking_custom.reasoning_close_mode == "hard")
    for flag, bad in (
        ("--default-presence-penalty", "2.5"),
        ("--default-presence-penalty", "-2.5"),
        ("--default-presence-penalty", "nan"),
        ("--reasoning-budget-tokens", "-1"),
        ("--answer-reserve-tokens", "-1"),
        ("--reasoning-close-mode", "abrupt"),
    ):
        try:
            shelf_server.parse_args(["--model-dir", "models/unused", flag, bad])
            checker.check(f"reject-{flag}-{bad}", False, "accepted")
        except SystemExit:
            checker.check(f"reject-{flag}-{bad}", True)
    for arena in ("0", "0.3", "inf", "nan"):
        check_cli_error(checker, ["--arena-gib", arena], "--arena-gib: expected N > 0.3, -N or auto")
    arena_opts = shelf_server.parse_args(["--model-dir", "models/unused", "--arena-gib", "0.31"])
    checker.check("arena-gib-accept-0.31", arena_opts.arena_gib == 0.31, repr(arena_opts.arena_gib))

    for args, expected in (
        (["--dflash2-model-dir", "draft", "--dflash2-tree-budget", "33"],
         "serve tree budget must include all draft positions and be at most 32"),
        (["--dflash2-tree-budget", "8"], "--dflash2-tree-budget requires --dflash2-model-dir"),
        (["--dflash2-adaptive"], "--dflash2-adaptive requires --dflash2-model-dir"),
        (["--no-dflash2-adaptive"], "--no-dflash2-adaptive requires --dflash2-model-dir"),
        (["--dflash2-model-dir", "draft", "--dflash2-adaptive", "--no-dflash2-adaptive"],
         "--dflash2-adaptive and --no-dflash2-adaptive are mutually exclusive"),
        (["--ngram", "--ngram-min-match", "1"], "--ngram-min-match must be between 2 and 32768"),
        (["--ngram", "--ngram-min-match", "10", "--ngram-max-match", "5"],
         "--ngram-max-match must be >= --ngram-min-match"),
        (["--loop-cd-alpha", "2.1"], "--loop-cd-alpha must be finite and <= 2 (negative selects auto)"),
        (["--tensor-parallel", "2", "--device", "0,0"], "--device entries must be unique: 0,0"),
        (["--expert-parallel", "3", "--device", "0,1,2"], "EP=3 には Hy4 の配置表が必要です"),
        (["--data-parallel", "0"], "--data-parallel must be >= 1"),
        (["--dp", "2", "--device", "0,00"], "--device entries must be unique: 0,00"),
        (["--dp", "2", "--device", "0,,1"], "bad --device: 0,,1"),
        (["--dp", "-1"], "--data-parallel must be >= 1"),
        (["--data-parallel", "2", "--expert-parallel", "2", "--device", "0,1,2"],
         "--device expects 4 entries for --data-parallel 2 * --pipeline-parallel 1 * "
         "--expert-parallel 2 * --tensor-parallel 1, got 3"),
        (["--data-parallel", "2", "--expert-parallel", "2", "--device", "0,1,1,2"],
         "--device entries must be unique: 0,1,1,2"),
        (["--placement", "owners.json", "--data-parallel", "2"],
         "Hy4-flash は --data-parallel > 1 に対応していません"),
    ):
        check_cli_error(checker, args, expected)

    dp_ep2 = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--data-parallel", "2",
        "--expert-parallel", "2",
        "--device", "0,1,2,3",
        "--max-concurrent-requests", "32",
        "--mtp", "--spec-verify-budget", "64", "--spec-budget-policy", "concentrate",
    ])
    dp_ep2_argvs = shelf_server.build_replica_compute_argvs(dp_ep2)
    checker.check("dp2-ep2-replica-count", len(dp_ep2_argvs) == 2, repr(len(dp_ep2_argvs)))
    checker.check("dp2-ep2-replica0-device", value_of(dp_ep2_argvs[0], "--device") == "0,1",
                  repr(value_of(dp_ep2_argvs[0], "--device")))
    checker.check("dp2-ep2-replica1-device", value_of(dp_ep2_argvs[1], "--device") == "2,3",
                  repr(value_of(dp_ep2_argvs[1], "--device")))
    checker.check("dp2-ep2-replica0-ep", value_of(dp_ep2_argvs[0], "--expert-parallel") == "2",
                  repr(value_of(dp_ep2_argvs[0], "--expert-parallel")))
    checker.check("dp2-ep2-replica1-conc",
                  value_of(dp_ep2_argvs[1], "--max-concurrent-requests") == "32",
                  repr(value_of(dp_ep2_argvs[1], "--max-concurrent-requests")))

    checker.check("dp2-ep2-spec-budget", all(
        value_of(argv, "--spec-verify-budget") == "64" and
        value_of(argv, "--spec-budget-policy") == "concentrate" for argv in dp_ep2_argvs))
    check_cli_error(checker, ["--dp", "2", "--spec-verify-budget", "8193"],
                    "--spec-verify-budget must be between 0 and 8192")

    for flag in ("--tp", "--ep", "--pp"):
        args = ["--model-dir", "models/unused", "--dp", "2", flag, "2", "--prefix-cache", "0"]
        if flag == "--ep":
            args += ["--backbone-tp", "2", "--dflash2-model-dir", "models/draft"]
        replicas = shelf_server.build_replica_compute_argvs(shelf_server.parse_args(args))
        checker.check("dp-" + flag[2:] + "-devices",
                      [value_of(argv, "--device") for argv in replicas] == ["0,1", "2,3"])
        if flag == "--ep":
            checker.check("dp-draft-forwarded", all(
                value_of(argv, "--dflash2-model-dir") == "models/draft" and
                value_of(argv, "--backbone-tp") == "2" and
                "--dflash2-adaptive" in argv and
                "--no-dflash2-adaptive" not in argv for argv in replicas))
    df2_off = shelf_server.parse_args([
        "--model-dir", "models/unused", "--dflash2-model-dir", "models/draft",
        "--no-dflash2-adaptive",
    ])
    df2_off_argv = shelf_server.build_compute_argv(df2_off)
    checker.check("dflash2-adaptive-default-opt-out",
                  not df2_off.dflash2_adaptive and
                  "--no-dflash2-adaptive" in df2_off_argv and
                  "--dflash2-adaptive" not in df2_off_argv, repr(df2_off_argv))

    dp4_auto = shelf_server.parse_args([
        "--model-dir", "models/unused",
        "--dp", "4",
    ])
    dp4_argvs = shelf_server.build_replica_compute_argvs(dp4_auto)
    checker.check("dp4-auto-devices", dp4_auto.device == "0,1,2,3", repr(dp4_auto.device))
    checker.check("dp4-replica-devices",
                  [value_of(a, "--device") for a in dp4_argvs] == ["0", "1", "2", "3"],
                  repr([value_of(a, "--device") for a in dp4_argvs]))

    for model_type in ("qwen4_moe", "qwen3_5_moe"):
        with tempfile.TemporaryDirectory() as model_dir:
            config = {"model_type": model_type, "mtp": {"num_hidden_layers": 1}}
            (Path(model_dir) / "config.json").write_text(json.dumps(config), encoding="utf-8")
            opts = shelf_server.parse_args(["--model-dir", model_dir, "--mtp"])
            drafts = value_of(shelf_server.build_compute_argv(opts), "--mtp-drafts")
            checker.check(f"mtp-drafts-{model_type}-delegated", drafts is None, repr(drafts))
            explicit_opts = shelf_server.parse_args(["--model-dir", model_dir, "--mtp", "--mtp-drafts", "2"])
            explicit_drafts = value_of(shelf_server.build_compute_argv(explicit_opts), "--mtp-drafts")
            checker.check(f"mtp-drafts-{model_type}-explicit", explicit_drafts == "2", repr(explicit_drafts))

    spec_budget_opts = shelf_server.parse_args([
        "--model-dir", "models/unused", "--mtp",
        "--spec-verify-budget", "64", "--spec-budget-policy", "concentrate",
    ])
    spec_argv = shelf_server.build_compute_argv(spec_budget_opts)
    checker.check("spec-verify-budget-argv",
                  value_of(spec_argv, "--spec-verify-budget") == "64", repr(spec_argv))
    checker.check("spec-budget-policy-argv",
                  value_of(spec_argv, "--spec-budget-policy") == "concentrate", repr(spec_argv))
    spec_default_opts = shelf_server.parse_args(["--model-dir", "models/unused", "--mtp"])
    spec_default_argv = shelf_server.build_compute_argv(spec_default_opts)
    checker.check("spec-verify-budget-default-omitted",
                  "--spec-verify-budget" not in spec_default_argv, repr(spec_default_argv))
    checker.check("spec-budget-policy-default-omitted",
                  "--spec-budget-policy" not in spec_default_argv, repr(spec_default_argv))
    hy4_budget_opts = shelf_server.parse_args([
        "--model-dir", "body", "--placement", "owners.json", "--dfly-dir", "draft",
        "--spec-verify-budget", "48", "--spec-budget-policy", "balanced",
    ])
    hy4_budget_argv = shelf_server.build_compute_argv(hy4_budget_opts)
    checker.check("hy4-spec-verify-budget-argv",
                  value_of(hy4_budget_argv, "--spec-verify-budget") == "48", repr(hy4_budget_argv))
    checker.check("hy4-spec-budget-policy-argv",
                  value_of(hy4_budget_argv, "--spec-budget-policy") == "balanced", repr(hy4_budget_argv))
    for bad_args, expected_err in (
        (["--spec-verify-budget", "-1"], "--spec-verify-budget must be between 0 and 8192"),
        (["--spec-verify-budget", "9000"], "--spec-verify-budget must be between 0 and 8192"),
    ):
        check_cli_error(checker, bad_args, expected_err)
    try:
        shelf_server.parse_args(["--model-dir", "models/unused", "--spec-budget-policy", "greedy"])
        checker.check("reject---spec-budget-policy-greedy", False, "accepted")
    except SystemExit:
        checker.check("reject---spec-budget-policy-greedy", True)

    saved_qsa_dtype = os.environ.get("SHELF_QSA_INDEX_DTYPE")
    try:
        for good in (None, "int8", "bf16"):
            if good is None:
                os.environ.pop("SHELF_QSA_INDEX_DTYPE", None)
            else:
                os.environ["SHELF_QSA_INDEX_DTYPE"] = good
            shelf_server.parse_args(["--model-dir", "models/unused"])
            checker.check(f"qsa-index-dtype-accept-{good!r}", True)
        for bad in ("", "fp8", "fp8_blk", "invalid", "INT8"):
            os.environ["SHELF_QSA_INDEX_DTYPE"] = bad
            try:
                shelf_server.parse_args(["--model-dir", "models/unused"])
                checker.check(f"qsa-index-dtype-reject-{bad}", False, "accepted")
            except SystemExit:
                checker.check(f"qsa-index-dtype-reject-{bad}", True)
    finally:
        if saved_qsa_dtype is None:
            os.environ.pop("SHELF_QSA_INDEX_DTYPE", None)
        else:
            os.environ["SHELF_QSA_INDEX_DTYPE"] = saved_qsa_dtype

    kv_l2_opts = shelf_server.parse_args([
        "--model-dir", "models/unused", "--device", "0",
        "--kv-vram-tokens", "262144",
        "--kv-vram-sink-tokens", "1024",
        "--kv-l2-cache-mb", "64",
    ])
    kv_l2_argv = shelf_server.build_compute_argv(kv_l2_opts)
    checker.check("kv-vram-tokens-forwarded",
                  value_of(kv_l2_argv, "--kv-vram-tokens") == "262144", repr(kv_l2_argv))
    checker.check("kv-vram-sink-tokens-forwarded",
                  value_of(kv_l2_argv, "--kv-vram-sink-tokens") == "1024", repr(kv_l2_argv))
    checker.check("kv-l2-cache-mb-forwarded",
                  value_of(kv_l2_argv, "--kv-l2-cache-mb") == "64", repr(kv_l2_argv))
    kv_l2_default_argv = shelf_server.build_compute_argv(
        shelf_server.parse_args(["--model-dir", "models/unused", "--device", "0"]))
    with patch.dict(os.environ, {"SHELF_KV_L2_CACHE_MB": "0"}):
        env_opts = shelf_server.parse_args(["--model-dir", "models/unused"])
        checker.check("kv-l2-cache-mb-env", env_opts.kv_l2_cache_mb == "0", repr(env_opts.kv_l2_cache_mb))
    checker.check("kv-l2-cache-mb-default-auto",
                  value_of(kv_l2_default_argv, "--kv-l2-cache-mb") == "auto",
                  repr(kv_l2_default_argv))

    kv_tier_opts = shelf_server.parse_args([
        "--model-dir", "models/unused", "--device", "0",
        "--kv-tier-dir", "/tmp/shelf_kv_tier_test",
        "--kv-tier-l2-mib", "2048",
        "--kv-tier-l3-mib", "16384",
    ])
    kv_tier_argv = shelf_server.build_compute_argv(kv_tier_opts)
    checker.check("kv-tier-dir-forwarded",
                  value_of(kv_tier_argv, "--kv-tier-dir") == "/tmp/shelf_kv_tier_test", repr(kv_tier_argv))
    checker.check("kv-tier-l2-mib-forwarded",
                  value_of(kv_tier_argv, "--kv-tier-l2-mib") == "2048", repr(kv_tier_argv))
    checker.check("kv-tier-l3-mib-forwarded",
                  value_of(kv_tier_argv, "--kv-tier-l3-mib") == "16384", repr(kv_tier_argv))
    for bad_args, expected_err in (
        (["--kv-tier-dir", ""], "--kv-tier-dir must be a non-empty path"),
        (["--dp", "9999999999"], "parallel width exceeds the number of distinct --device entries"),
        (["--device", "65536"], "--device entries must be between 0 and 65535"),
        (["--kv-tier-l2-mib", "4"], "--kv-tier-l2-mib / --kv-tier-l3-mib require --kv-tier-dir"),
        (["--kv-tier-dir", "tier", "--kv-tier-l3-mib", str(1 << 43)],
         "kv-tier capacity exceeds the signed 64-bit byte range"),
        (["--mtp", "--mtp-dir", "/tmp/mtp", "--dp", "2", "--device", "0,1"],
         "--mtp-dir requires --mtp on one device"),
        (["--kv-tier-l2-mib", "0"], "--kv-tier-l2-mib must be >= 1"),
        (["--kv-tier-l3-mib", "0"], "--kv-tier-l3-mib must be >= 1"),
        (["--kv-tier-dir", "/tmp/tier", "--prefix-cache", "0"], "--kv-tier-dir requires --prefix-cache 1"),
        (["--kv-tier-dir", "/tmp/tier", "--tp", "2", "--device", "0,1"],
         "--kv-tier-dir requires single-rank single-replica execution (--data-parallel 1, --tensor-parallel 1, --expert-parallel 1, --pipeline-parallel 1)"),
        (["--kv-tier-dir", "/tmp/tier", "--ep", "2", "--device", "0,1"],
         "--kv-tier-dir requires single-rank single-replica execution (--data-parallel 1, --tensor-parallel 1, --expert-parallel 1, --pipeline-parallel 1)"),
        (["--kv-tier-dir", "/tmp/tier", "--dp", "2", "--device", "0,1"],
         "--kv-tier-dir requires single-rank single-replica execution (--data-parallel 1, --tensor-parallel 1, --expert-parallel 1, --pipeline-parallel 1)"),
        (["--placement", "owners.json", "--kv-tier-dir", "/tmp/tier"],
         "Hy4-flash は --kv-tier-* に対応していません"),
        (["--no-mtp", "--mtp-dir", "/tmp/mtp"], "--mtp-dir requires --mtp on one device"),
        (["--mtp", "--mtp-drafts", "0"], "--mtp and --mtp-drafts 0 are mutually exclusive"),
        (["--no-mtp", "--mtp-drafts", "2"], "--no-mtp and --mtp-drafts > 0 are mutually exclusive"),
        (["--mtp", "--mtp-dir", ""], "--mtp-dir must be a non-empty path"),
        (["--mtp", "--mtp-dir", "/tmp/mtp", "--tp", "2", "--device", "0,1"],
         "--mtp-dir requires --mtp on one device"),
        (["--mtp", "--mtp-dir", "/tmp/mtp", "--ep", "2", "--device", "0,1"],
         "--mtp-dir requires --mtp on one device"),
        (["--placement", "owners.json", "--mtp", "--mtp-dir", "/tmp/mtp"],
         "Hy4-flash は --mtp-dir に対応していません"),
    ):
        check_cli_error(checker, bad_args, expected_err)

    mtp_dir_opts = shelf_server.parse_args([
        "--model-dir", "models/unused", "--device", "0", "--mtp-dir", "/tmp/external_mtp",
    ])
    mtp_dir_argv = shelf_server.build_compute_argv(mtp_dir_opts)
    checker.check("mtp-dir-implies-mtp", "--mtp" in mtp_dir_argv, repr(mtp_dir_argv))
    checker.check("mtp-dir-forwarded",
                  value_of(mtp_dir_argv, "--mtp-dir") == "/tmp/external_mtp", repr(mtp_dir_argv))
    checker.check("mtp-meta-with-dir",
                  shelf_server.speculative_meta(
                      mtp_dir_opts,
                      ComputeCapabilities(spec_mode="mtp", mtp_enabled=True, mtp_drafts=7, ngram_enabled=True),
                  ) == {"method": "mtp", "drafts": 7, "ngram": True, "mtp_dir": "external_mtp"},
                  repr(shelf_server.speculative_meta(mtp_dir_opts)))

    with tempfile.TemporaryDirectory() as model_dir:
        config = {"model_type": "qwen4_moe", "mtp": {"num_hidden_layers": 1}}
        (Path(model_dir) / "config.json").write_text(json.dumps(config), encoding="utf-8")
        mtp_q4 = shelf_server.parse_args(["--model-dir", model_dir, "--mtp"])
        q4_caps_dyn = ComputeCapabilities(
            spec_mode="mtp", mtp_enabled=True, mtp_drafts=2,
            mtp_c1_auto_drafts=4, mtp_c1_dyn_k=True, ngram_enabled=True,
        )
        checker.check("mtp-meta-qwen4-auto",
                      shelf_server.speculative_meta(mtp_q4, q4_caps_dyn) == {
                          "method": "mtp", "drafts": 2, "ngram": True, "c1_auto_drafts": 4, "c1_dyn_k": True},
                      repr(shelf_server.speculative_meta(mtp_q4, q4_caps_dyn)))
        mtp_q4_explicit = shelf_server.parse_args(["--model-dir", model_dir, "--mtp", "--mtp-drafts", "2"])
        q4_caps_fixed = ComputeCapabilities(
            spec_mode="mtp", mtp_enabled=True, mtp_drafts=2,
            mtp_c1_auto_drafts=0, mtp_c1_dyn_k=False, ngram_enabled=True,
        )
        checker.check("mtp-meta-qwen4-explicit-k2",
                      shelf_server.speculative_meta(mtp_q4_explicit, q4_caps_fixed) == {"method": "mtp", "drafts": 2, "ngram": True},
                      repr(shelf_server.speculative_meta(mtp_q4_explicit, q4_caps_fixed)))
        mtp_q4_no_ngram = shelf_server.parse_args(["--model-dir", model_dir, "--mtp", "--no-ngram"])
        q4_caps_no_ngram = ComputeCapabilities(
            spec_mode="mtp", mtp_enabled=True, mtp_drafts=2,
            mtp_c1_auto_drafts=4, mtp_c1_dyn_k=True, ngram_enabled=False,
        )
        checker.check("mtp-meta-qwen4-no-ngram",
                      shelf_server.speculative_meta(mtp_q4_no_ngram, q4_caps_no_ngram) == {
                          "method": "mtp", "drafts": 2, "ngram": False, "c1_auto_drafts": 4, "c1_dyn_k": True},
                      repr(shelf_server.speculative_meta(mtp_q4_no_ngram, q4_caps_no_ngram)))
        mtp_ep2 = shelf_server.parse_args([
            "--model-dir", model_dir, "--mtp", "--ep", "2", "--device", "0,1",
        ])
        q4_caps_ep2 = ComputeCapabilities(
            spec_mode="mtp", mtp_enabled=True, mtp_drafts=2, ngram_enabled=False,
        )
        checker.check("mtp-meta-ep2-ngram-off",
                      shelf_server.speculative_meta(mtp_ep2, q4_caps_ep2) == {"method": "mtp", "drafts": 2, "ngram": False},
                      repr(shelf_server.speculative_meta(mtp_ep2, q4_caps_ep2)))
        mtp_ep2_ngram = shelf_server.parse_args([
            "--model-dir", model_dir, "--mtp", "--ep", "2", "--device", "0,1", "--ngram",
        ])
        q4_caps_ep2_ng = ComputeCapabilities(
            spec_mode="mtp", mtp_enabled=True, mtp_drafts=2, ngram_enabled=True,
        )
        checker.check("mtp-meta-ep2-ngram-on",
                      shelf_server.speculative_meta(mtp_ep2_ngram, q4_caps_ep2_ng) == {"method": "mtp", "drafts": 2, "ngram": True},
                      repr(shelf_server.speculative_meta(mtp_ep2_ngram, q4_caps_ep2_ng)))

    standalone_ngram = shelf_server.parse_args(["--model-dir", "models/unused", "--ngram"])
    checker.check("standalone-ngram-meta",
                  shelf_server.speculative_meta(standalone_ngram) == {"method": "ngram", "drafts": 15},
                  repr(shelf_server.speculative_meta(standalone_ngram)))

    hy4_dev_single = shelf_server.parse_args([
        "--model-dir", "body", "--engram-dir", "fp8", "--device", "2", "--moe-cpu",
    ])
    checker.check("hy4-device-single-forwarded",
                  value_of(shelf_server.build_compute_argv(hy4_dev_single), "--device") == "2",
                  repr(shelf_server.build_compute_argv(hy4_dev_single)))
    hy4_dev_tp2 = shelf_server.parse_args([
        "--model-dir", "body", "--placement", "owners.json", "--tp", "2", "--device", "2,3",
    ])
    checker.check("hy4-device-tp2-forwarded",
                  value_of(shelf_server.build_compute_argv(hy4_dev_tp2), "--device") == "2,3",
                  repr(shelf_server.build_compute_argv(hy4_dev_tp2)))

    with tempfile.TemporaryDirectory() as model_dir:
        missing_mtp = shelf_server.parse_args([
            "--model-dir", model_dir, "--mtp", "--mtp-dir", str(Path(model_dir) / "missing_mtp"),
        ])
        try:
            shelf_server._validate_model_dirs(missing_mtp)
            checker.check("validate-missing-mtp-dir-rejected", False, "accepted")
        except SystemExit as exc:
            checker.check("validate-missing-mtp-dir-rejected", "mtp directory not found" in str(exc), str(exc))

    with tempfile.TemporaryDirectory() as model_dir:
        (Path(model_dir) / "config.json").write_text('{"model_type":"hy_v4_flash"}')
        hy4_tier = shelf_server.parse_args(["--model-dir", model_dir, "--kv-tier-dir", "/tmp/tier"])
        try:
            asyncio.run(shelf_server._serve(hy4_tier))
            checker.check("auto-hy4-kv-tier-rejected", False, "accepted")
        except SystemExit as error:
            checker.check("auto-hy4-kv-tier-rejected", "--kv-tier" in str(error), str(error))
    return checker.done()


if __name__ == "__main__":
    sys.exit(main())
