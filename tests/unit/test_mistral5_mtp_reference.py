#!/usr/bin/env python3
"""CPU-only Mistral 5 reference & Stage 4 MTP (depth=1..3) C++ vs PyTorch parity tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import mistral5_mini_fixture as m5fix  # noqa: E402


def _find_mistral5_cpu_binary() -> Path | None:
    env_bin = os.environ.get("SHELF_MISTRAL5_CPU_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for rel in (
        "build-gfx1201/tests/test_mistral5_cpu",
        "build-gfx1200/tests/test_mistral5_cpu",
        "build/tests/test_mistral5_cpu",
    ):
        cand = ROOT / rel
        if cand.is_file():
            return cand
    return None


def test_mistral5_mini_target_and_mtp_pytorch_reference(tmp_path: Path) -> None:
    model_dir = tmp_path / "mini_mtp"
    params = m5fix.generate_mini_checkpoint(
        model_dir,
        seed=123,
        include_mtp=True,
        dsa_topk=4,
    )
    assert params["mtp"]["n_layers"] == 1
    assert params["mtp"]["depth"] == 3
    assert params["mtp"]["is_moe"] is True
    assert params["mtp"]["shortcut_moe"] is True
    assert params["mtp"]["dsa"]["fp8_kv_cache"] is False

    # Sequence length 8 > dsa_topk=4 exercises sparse DSA selection in both Target and MTP.
    tokens = [1, 65, 66, 67, 68, 69, 70, 71]
    ref_target_only = m5fix.reference_forward(model_dir, tokens)
    ref_mtp = m5fix.reference_forward_with_mtp(model_dir, tokens, depth=3)

    torch.testing.assert_close(ref_mtp["target_logits"], ref_target_only, atol=1e-5, rtol=1e-5)
    assert len(ref_mtp["mtp_logits"]) == 3
    assert len(ref_mtp["mtp_tokens"]) == 3
    for d in range(3):
        logits_d = ref_mtp["mtp_logits"][d]
        assert logits_d.shape == (params["vocab_size"],)
        assert torch.isfinite(logits_d).all().item()


def test_mistral5_cpp_vs_pytorch_target_and_mtp_depth3_parity(tmp_path: Path) -> None:
    cpu_bin = _find_mistral5_cpu_binary()
    if cpu_bin is None:
        pytest.skip("test_mistral5_cpu binary not built")

    # 1. Full TP=1/2/4 & DCP=0/1 C++ vs PyTorch Target + MTP depth=1..3 parity
    model_dir = tmp_path / "mini_mtp_cpp_full"
    m5fix.generate_mini_checkpoint(
        model_dir,
        seed=42,
        include_mtp=True,
        dsa_topk=16,
    )
    tokens = [1, 65, 66, 67, 68, 69, 70, 71]
    ref = m5fix.reference_forward_with_mtp(model_dir, tokens, depth=3)

    target_bin = model_dir / "reference_logits.bin"
    target_bin.write_bytes(ref["target_logits"].to(torch.float32).numpy().tobytes())
    (model_dir / "reference_meta.json").write_text(
        json.dumps({"tokens": tokens, "argmax": ref["first_token"]}),
        encoding="utf-8",
    )
    proc_t = subprocess.run(
        [str(cpu_bin), "--verify-reference", str(model_dir), str(target_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_t.returncode == 0, f"target parity failed:\n{proc_t.stdout}\n{proc_t.stderr}"

    logit_files: list[str] = []
    for d, ld in enumerate(ref["mtp_logits"]):
        p = model_dir / f"mtp_ref_depth{d + 1}.bin"
        p.write_bytes(ld.to(torch.float32).numpy().tobytes())
        logit_files.append(str(p))

    mtp_meta = model_dir / "mtp_reference_meta.json"
    mtp_meta.write_text(
        json.dumps(
            {
                "tokens": tokens,
                "first_token": ref["first_token"],
                "mtp_tokens": ref["mtp_tokens"],
                "mtp_logit_files": logit_files,
            }
        ),
        encoding="utf-8",
    )
    proc_m = subprocess.run(
        [str(cpu_bin), "--verify-mtp-reference", str(model_dir), str(mtp_meta)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_m.returncode == 0, f"MTP depth=1..3 parity failed:\n{proc_m.stdout}\n{proc_m.stderr}"

    # 2. Sparse DSA (ctx=8 > dsa_topk=4): TP=1 vs PyTorch exact parity + TP=2/4 DCP=0 vs DCP=1 parity
    sparse_dir = tmp_path / "mini_mtp_cpp_sparse"
    m5fix.generate_mini_checkpoint(
        sparse_dir,
        seed=42,
        include_mtp=True,
        dsa_topk=4,
    )
    ref_sp = m5fix.reference_forward_with_mtp(sparse_dir, tokens, depth=3)
    sp_files: list[str] = []
    for d, ld in enumerate(ref_sp["mtp_logits"]):
        p = sparse_dir / f"mtp_ref_depth{d + 1}.bin"
        p.write_bytes(ld.to(torch.float32).numpy().tobytes())
        sp_files.append(str(p))

    sp_meta = sparse_dir / "mtp_reference_meta.json"
    sp_meta.write_text(
        json.dumps(
            {
                "tokens": tokens,
                "first_token": ref_sp["first_token"],
                "mtp_tokens": ref_sp["mtp_tokens"],
                "mtp_logit_files": sp_files,
                "sparse_dcp_only_for_tp_gt1": True,
            }
        ),
        encoding="utf-8",
    )
    proc_sp = subprocess.run(
        [str(cpu_bin), "--verify-mtp-reference", str(sparse_dir), str(sp_meta)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sp.returncode == 0, f"Sparse MTP depth=1..3 parity failed:\n{proc_sp.stdout}\n{proc_sp.stderr}"


def test_mistral5_mtp_history_pruning_reference_matrix(tmp_path: Path) -> None:
    model_dir = tmp_path / "mini_mtp_history_pruning"
    m5fix.generate_mini_checkpoint(model_dir, seed=123, include_mtp=True, dsa_topk=4)
    for total_rows in (1, 2, 4, 8, 32, 128):
        tokens = [1] + [65 + (i % 20) for i in range(total_rows - 1)]
        full = m5fix.reference_forward_with_mtp(model_dir, tokens, depth=3, return_history=True)
        for proposal_rows in range(0, min(3, total_rows) + 1):
            pruned = m5fix.reference_forward_with_mtp(
                model_dir,
                tokens,
                depth=3,
                history_proposal_rows=proposal_rows,
                return_history=True,
            )
            torch.testing.assert_close(pruned["target_logits"], full["target_logits"], atol=1e-5, rtol=1e-5)
            assert pruned["first_token"] == full["first_token"]
            for key in ("core_k", "core_v", "index_k"):
                torch.testing.assert_close(
                    pruned["history"][key], full["history"][key], atol=1e-5, rtol=1e-5
                )
            if proposal_rows == 0:
                assert pruned["mtp_logits"] == [] and pruned["mtp_tokens"] == []
                continue
            torch.testing.assert_close(
                pruned["history"]["hidden_out"][-proposal_rows:],
                full["history"]["hidden_out"][-proposal_rows:],
                atol=2e-5,
                rtol=2e-5,
            )
            assert len(pruned["mtp_logits"]) == len(full["mtp_logits"]) == 3
            assert pruned["mtp_tokens"] == full["mtp_tokens"]
            for pruned_logits, full_logits in zip(pruned["mtp_logits"], full["mtp_logits"]):
                torch.testing.assert_close(pruned_logits, full_logits, atol=2e-4, rtol=2e-4)


def test_mistral5_mtp_feeds_post_norm_final_hidden(tmp_path: Path) -> None:
    cpu_bin = _find_mistral5_cpu_binary()
    if cpu_bin is None:
        pytest.skip("test_mistral5_cpu binary not built")

    from safetensors.torch import load_file, save_file

    model_dir = tmp_path / "mini_mtp_nonuniform_norm"
    params = m5fix.generate_mini_checkpoint(
        model_dir,
        seed=42,
        include_mtp=True,
        dsa_topk=16,
    )
    index_path = next(model_dir.glob("*.index.json"))
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    norm_shard_name = weight_map["norm.weight"]
    shard_path = model_dir / norm_shard_name
    tensors = load_file(str(shard_path))
    dim = int(params["dim"])
    nw = torch.empty((dim,), dtype=torch.bfloat16)
    nw[: dim // 2] = 0.5
    nw[dim // 2 :] = 2.0
    tensors["norm.weight"] = nw
    save_file(tensors, str(shard_path))

    tokens = [1, 65, 66, 67, 68, 69]
    ref_scaled = m5fix.reference_forward_with_mtp(model_dir, tokens, depth=3)

    tensors_ones = dict(tensors)
    tensors_ones["norm.weight"] = torch.ones((dim,), dtype=torch.bfloat16)
    ones_dir = tmp_path / "mini_mtp_ones_norm"
    ones_dir.mkdir(parents=True, exist_ok=True)
    for fn in model_dir.iterdir():
        if fn.name != norm_shard_name:
            (ones_dir / fn.name).write_bytes(fn.read_bytes())
    save_file(tensors_ones, str(ones_dir / norm_shard_name))
    ref_ones = m5fix.reference_forward_with_mtp(ones_dir, tokens, depth=3)
    diff_norm = float(torch.max(torch.abs(ref_scaled["mtp_logits"][0] - ref_ones["mtp_logits"][0])).item())
    assert diff_norm > 0.05, f"MTP depth-1 logits did not reflect non-uniform norm.weight (diff={diff_norm})"

    ref = ref_scaled

    logit_files: list[str] = []
    for d, ld in enumerate(ref["mtp_logits"]):
        p = model_dir / f"mtp_ref_depth{d + 1}.bin"
        p.write_bytes(ld.to(torch.float32).numpy().tobytes())
        logit_files.append(str(p))

    mtp_meta = model_dir / "mtp_reference_meta.json"
    mtp_meta.write_text(
        json.dumps(
            {
                "tokens": tokens,
                "first_token": ref["first_token"],
                "mtp_tokens": ref["mtp_tokens"],
                "mtp_logit_files": logit_files,
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [str(cpu_bin), "--verify-mtp-reference", str(model_dir), str(mtp_meta)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Post-norm final_hidden MTP parity failed:\n{proc.stdout}\n{proc.stderr}"
