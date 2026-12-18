from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = REPO_ROOT / "src" / "apps" / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import shelf_server  # noqa: E402
from serverlib.compute_client import ComputeCapabilities  # noqa: E402
from serverlib.replica_router import ReplicaRouter  # noqa: E402


def _find_compute_binary() -> Path | None:
    env_bin = os.environ.get("SHELF_COMPUTE")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for rel in ("build-gfx1201/shelf-compute", "build/shelf-compute", "build-gfx1200/shelf-compute"):
        cand = REPO_ROOT / rel
        if cand.is_file():
            return cand
    return None


def test_server_and_compute_zero_drift_cli_forwarding(tmp_path: Path):
    q4_dir = tmp_path / "qwen4"
    q4_dir.mkdir()
    (q4_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen4_moe",
        "text_config": {"head_dim": 256, "ple_layer_ids": [1], "hc_count": 2},
    }), encoding="utf-8")

    opts = shelf_server.parse_args(["--model-dir", str(q4_dir)])
    opts.compute = "shelf-compute"
    argv = shelf_server.build_compute_argv(opts)
    assert argv[argv.index("--kv-cache-dtype") + 1] == "auto"
    assert argv[argv.index("--max-seq-len") + 1] == "auto"
    assert "--mtp" not in argv and "--no-mtp" not in argv and "--mtp-drafts" not in argv

    opts_bf16_off = shelf_server.parse_args([
        "--model-dir", str(q4_dir), "--kv-cache-dtype", "bf16", "--no-mtp",
    ])
    opts_bf16_off.compute = "shelf-compute"
    argv_off = shelf_server.build_compute_argv(opts_bf16_off)
    assert argv_off[argv_off.index("--kv-cache-dtype") + 1] == "bf16"
    assert "--no-mtp" in argv_off and "--mtp" not in argv_off

    opts_zero = shelf_server.parse_args(["--model-dir", str(q4_dir), "--mtp-drafts", "0"])
    opts_zero.compute = "shelf-compute"
    argv_zero = shelf_server.build_compute_argv(opts_zero)
    assert argv_zero[argv_zero.index("--mtp-drafts") + 1] == "0"
    assert "--mtp" not in argv_zero

    opts_k3 = shelf_server.parse_args(["--model-dir", str(q4_dir), "--mtp-drafts", "3"])
    opts_k3.compute = "shelf-compute"
    argv_k3 = shelf_server.build_compute_argv(opts_k3)
    assert "--mtp" in argv_k3
    assert argv_k3[argv_k3.index("--mtp-drafts") + 1] == "3"

    standalone = shelf_server.parse_args(["--model-dir", str(q4_dir), "--ngram-cache"])
    standalone.compute = "shelf-compute"
    assert "--ngram-cache" in shelf_server.build_compute_argv(standalone)
    with pytest.raises(SystemExit):
        shelf_server.parse_args(["--model-dir", str(q4_dir), "--ngram-cache", "--mtp"])

    plamo_dir = tmp_path / "plamo3"
    plamo_dir.mkdir()
    (plamo_dir / "config.json").write_text(json.dumps({
        "model_type": "plamo3", "window_size": 2048, "max_position_embeddings": 2048,
    }), encoding="utf-8")
    plamo_opts = shelf_server.parse_args(["--model-dir", str(plamo_dir)])
    plamo_opts.compute = "shelf-compute"
    plamo_argv = shelf_server.build_compute_argv(plamo_opts)
    assert plamo_argv[plamo_argv.index("--max-seq-len") + 1] == "auto"
    assert plamo_argv[plamo_argv.index("--kv-cache-dtype") + 1] == "auto"


@pytest.mark.parametrize("kv_dtype", ["rotg4:k4v4", "rotg4:k4v4:s16"])
def test_capabilities_pong_and_replica_router_propagation(kv_dtype):
    pong = {
        "event": "pong",
        "protocol_version": 1,
        "capabilities": {
            "prefix_cache": True,
            "prefix_cache_checkpoints": 16,
            "prefix_cache_checkpoints_auto": True,
            "prefix_cache_policy": "geometric",
            "prefix_cache_host_bytes": 1024,
            "max_seq_len": 131072,
            "max_seq_len_auto": True,
            "kv_cache_dtype": kv_dtype,
            "mtp_kv_cache_dtype": "fp8",
            "kv_cache_dtype_auto": True,
            "kv_tier": True,
            "mtp_enabled": True,
            "mtp_auto": True,
            "mtp_drafts": 2,
            "mtp_c1_auto_drafts": 4,
            "mtp_c1_dyn_k": True,
            "spec_mode": "mtp",
            "spec_drafts": 2,
            "ngram_enabled": True,
        },
    }
    caps = ComputeCapabilities.from_pong(pong)
    assert caps.kv_cache_dtype == kv_dtype
    assert caps.kv_cache_dtype_auto is True
    assert caps.mtp_kv_cache_dtype == "fp8"
    assert caps.kv_tier is True
    assert caps.mtp_enabled is True
    assert caps.mtp_auto is True
    assert caps.mtp_drafts == 2
    assert caps.mtp_c1_auto_drafts == 4
    assert caps.mtp_c1_dyn_k is True
    assert caps.spec_mode == "mtp"
    assert caps.ngram_enabled is True

    class StubReplica:
        max_inflight = 4
        inflight = 0
        queued = 0

        def __init__(self, c: ComputeCapabilities):
            self.capabilities = c

        async def start(self):
            pass

        def is_alive(self):
            return True

        async def shutdown(self, timeout=5.0):
            pass

    router = ReplicaRouter([StubReplica(caps), StubReplica(caps)], devices=["0", "1"])
    asyncio.run(router.start())
    assert router.capabilities.kv_cache_dtype == kv_dtype
    assert router.capabilities.mtp_kv_cache_dtype == "fp8"
    assert router.capabilities.mtp_enabled is True
    assert router.capabilities.mtp_drafts == 2
    assert router.capabilities.spec_mode == "mtp"
    assert router.capabilities.kv_tier is True

    other = ComputeCapabilities(max_seq_len=4096, mtp_enabled=False, spec_mode="off")
    mixed = ReplicaRouter([StubReplica(caps), StubReplica(other)], devices=["0", "1"])
    asyncio.run(mixed.start())
    assert mixed.capabilities.max_seq_len == 4096
    assert mixed.capabilities.mtp_enabled is None and mixed.capabilities.spec_mode is None
    assert mixed.capabilities.kv_cache_dtype is None and mixed.capabilities.kv_tier is None


def test_legacy_capabilities():
    legacy = ComputeCapabilities.from_pong({"capabilities": {"mtp": True, "max_mtp_drafts": 3}})
    assert legacy.spec_mode == "mtp" and legacy.mtp_drafts == 3
    assert legacy.ngram_enabled is False
    assert ComputeCapabilities.from_pong({"capabilities": {"max_seq_len": False}}).max_seq_len is None
    assert ComputeCapabilities.from_pong({}) == ComputeCapabilities()


def test_compute_binary_subcommand_cli_contracts(tmp_path: Path):
    binary = _find_compute_binary()
    if binary is None:
        pytest.skip("shelf-compute binary not built")

    m5_dir = tmp_path / "m5_nomtp"
    m5_dir.mkdir()
    (m5_dir / "params.json").write_text(json.dumps({
        "dim": 512,
        "n_layers": 2,
        "head_dim": 64,
        "n_heads": 8,
        "n_kv_heads": 2,
        "vocab_size": 1024,
        "max_position_embeddings": 2048,
        "hybrid_layer_pattern": "GA",
        "gdp": {"head_dim": 64, "n_heads": 8},
        "residual": {"wide_residual": {"n_streams": 2}},
        "dsa": {"enabled": False, "fp8_kv_cache": False},
        "mtp": {"enabled": False, "n_layers": 0, "depth": 0},
    }), encoding="utf-8")

    r_conflict1 = subprocess.run(
        [str(binary), "mistral5", "--model-dir", str(m5_dir), "--mtp", "--mtp-drafts", "0"],
        capture_output=True, text=True, timeout=15,
    )
    assert r_conflict1.returncode == 2
    assert "mutually exclusive" in r_conflict1.stderr

    r_conflict2 = subprocess.run(
        [str(binary), "mistral5", "--model-dir", str(m5_dir), "--no-mtp", "--mtp-drafts", "2"],
        capture_output=True, text=True, timeout=15,
    )
    assert r_conflict2.returncode == 2
    assert "mutually exclusive" in r_conflict2.stderr

    r_hy4_mtp = subprocess.run(
        [str(binary), "hy4", "serve", "--model-dir", str(m5_dir), "--engram-dir", str(m5_dir), "--mtp"],
        capture_output=True, text=True, timeout=15,
    )
    assert r_hy4_mtp.returncode != 0
    assert "--mtp" in r_hy4_mtp.stderr

    r_hy4_bad_kv = subprocess.run(
        [str(binary), "hy4", "serve", "--model-dir", str(m5_dir), "--engram-dir", str(m5_dir),
         "--kv-cache-dtype", "rotg4:k4v4"],
        capture_output=True, text=True, timeout=15,
    )
    assert r_hy4_bad_kv.returncode != 0
    assert "octave" in r_hy4_bad_kv.stderr
