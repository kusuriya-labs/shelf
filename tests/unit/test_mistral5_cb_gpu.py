from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import mistral5_mini_fixture as m5fix


def _find_shelf_compute_binary() -> Path | None:
    for rel in (
        "build-gfx1201/shelf-compute",
        "build-gfx1200/shelf-compute",
        "build/shelf-compute",
    ):
        p = REPO_ROOT / rel
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


class _ServeSession:
    def __init__(self, binary: Path, model_dir: Path, extra_args: list[str], env: dict[str, str] | None = None) -> None:
        cmd = [
            str(binary),
            "mistral5",
            "serve",
            "--model-dir",
            str(model_dir),
            "--device",
            "0",
            "--max-seq-len",
            "512",
            "--max-concurrent-requests",
            "8",
            *([] if "--prefix-cache" in extra_args else ["--prefix-cache", "0"]),
            *extra_args,
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env={**os.environ, **(env or {})},
        )
        self._buf = b""
        ev = self.read_event()
        assert ev.get("event") == "ready", ev
        assert ev.get("capabilities", {}).get("reconfigure") is True, ev

    def send(self, obj: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def read_event(self, timeout: float = 60.0) -> dict:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buf:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.proc.terminate()
                err = self.proc.stderr.read().decode("utf-8", "replace") if self.proc.stderr else ""
                raise TimeoutError(f"timeout waiting for serve stdout; stderr={err}")
            r, _, _ = select.select([fd], [], [], rem)
            if not r:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                err = self.proc.stderr.read().decode("utf-8", "replace") if self.proc.stderr else ""
                raise RuntimeError(f"EOF from serve; stderr={err}")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))

    def stats(self) -> dict:
        self.send({"op": "stats"})
        ev = self.read_event()
        assert ev.get("event") == "stats", ev
        return ev

    def run_batch(self, reqs: list[dict]) -> tuple[dict[str, list[int]], dict[str, dict]]:
        for r in reqs:
            self.send(r)
        pending = {str(r["id"]): [] for r in reqs}
        done: dict[str, dict] = {}
        while len(done) < len(reqs):
            ev = self.read_event()
            if ev.get("event") == "token":
                pending[str(ev["id"])].append(int(ev["token"]))
            elif ev.get("event") == "done":
                done[str(ev["id"])] = ev
            elif ev.get("event") == "error":
                raise AssertionError(f"Unexpected error event: {ev}")
        return pending, done

    def close(self) -> str:
        try:
            self.send({"op": "shutdown"})
            while self.read_event().get("event") != "shutdown":
                pass
        finally:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            try:
                rc = self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise
        stderr = self.proc.stderr.read().decode("utf-8", "replace") if self.proc.stderr else ""
        assert rc == 0, f"serve exited with rc={rc}, stderr={stderr}"
        return stderr


@pytest.mark.skipif(
    os.environ.get("SHELF_RUN_MISTRAL5_GPU_TESTS") != "1",
    reason="set SHELF_RUN_MISTRAL5_GPU_TESTS=1 under a GPU scheduler job to run",
)
def test_mistral5_cb_mxfp4_tiny_scale_shrinking_and_reconfigure(tmp_path: Path) -> None:
    binary = _find_shelf_compute_binary()
    if binary is None:
        pytest.skip("shelf-compute binary not built")

    model_dir = tmp_path / "mini_mxfp4_tiny_scale"
    params = m5fix.generate_mini_checkpoint(
        model_dir,
        seed=42,
        include_mtp=True,
        dsa_topk=16,
        expert_latent_dim=128,
        expert_hidden_dim=128,
        num_experts=16,
        num_experts_per_tok=4,
    )
    index_path = next(model_dir.glob("*.index.json"))
    wmap = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shards_to_edit: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        if ".w1.weight_scale" in k and ".experts." in k:
            shards_to_edit.setdefault(sh, []).append(k)
    assert shards_to_edit
    for sh, keys in shards_to_edit.items():
        sp = model_dir / sh
        tensors = load_file(str(sp))
        for k in keys:
            t = tensors[k].clone()
            if t.dtype == torch.uint8:
                t[:] = 67
                if t.shape[0] >= 4:
                    t[0] = 64
                    t[1] = 65
                    t[2] = 66
                    t[3] = 67
                tensors[k] = t
        save_file(tensors, str(sp))

    vocab = int(params["vocab_size"])
    prompts = [
        [1] + [(17 * (i + 1) + 7 * j) % (vocab - 8) + 4 for j in range(127 - 7 * i)]
        for i in range(8)
    ]

    cli = _ServeSession(binary, model_dir, ["--mtp-drafts", "3", "--dyn-k", "on"])
    try:
        cli.send({"type": "reconfigure", "id": "rc-ar", "mtp_drafts": 0, "dyn_k": False})
        ev = cli.read_event()
        assert ev["event"] == "reconfigured" and ev["ok"] is True and ev["mtp_enabled"] is False

        ar_refs: dict[str, list[int]] = {}
        for i in range(4):
            toks, _ = cli.run_batch([{
                "op": "generate",
                "id": f"ar-{i}",
                "input_ids": prompts[i][:32],
                "max_new_tokens": 20,
                "temperature": 0.0,
                "ignore_eos": True,
            }])
            ar_refs[str(i)] = toks[f"ar-{i}"]

        for mode_name, cmd in [
            ("mtp_k2", {"type": "reconfigure", "id": "rc-k2", "mtp_drafts": 2, "dyn_k": False}),
            ("mtp_k3", {"op": "reconfigure", "id": "rc-k3", "mtp_drafts": 3, "dyn_k": False}),
            ("dyn_k", {"type": "reconfigure", "id": "rc-dk", "mtp_drafts": 3, "dyn_k": True}),
        ]:
            cli.send(cmd)
            ev = cli.read_event()
            assert ev["event"] == "reconfigured" and ev["ok"] is True
            toks, dones = cli.run_batch([{
                "op": "generate",
                "id": f"{mode_name}-{i}",
                "input_ids": prompts[i][:32],
                "max_new_tokens": 20,
                "temperature": 0.0,
                "ignore_eos": True,
            } for i in range(4)])
            for i in range(4):
                assert toks[f"{mode_name}-{i}"] == ar_refs[str(i)]
                ms = dones[f"{mode_name}-{i}"]["mtp_stats"]
                assert "pos_drafted" in ms and "pos_accepted" in ms and "pos_accept_rate" in ms
            st = cli.stats()
            assert st["kv"]["used_pages"] == 0 and st["graph_fallbacks"] == 0

        for i in range(4):
            cli.send({
                "op": "generate",
                "id": f"busy-{i}",
                "input_ids": prompts[i][:32],
                "max_new_tokens": 24,
                "temperature": 0.0,
                "ignore_eos": True,
            })
        seen_error = False
        sent_rc = False
        busy_done: dict[str, dict] = {}
        while len(busy_done) < 4 or not seen_error:
            ev = cli.read_event()
            if ev.get("event") == "token" and not sent_rc:
                cli.send({"type": "reconfigure", "id": "rc-busy", "mtp_drafts": 0, "dyn_k": False})
                sent_rc = True
            elif ev.get("event") == "done":
                busy_done[str(ev["id"])] = ev
            elif ev.get("event") == "error":
                assert ev.get("id") == "rc-busy" and "idle" in ev.get("message", "")
                seen_error = True
        st = cli.stats()
        assert st["mtp_enabled"] is True and st["max_mtp_drafts"] == 3 and st["dyn_k_enabled"] is True

        for patch in [{}, {"mtp_drafts": -1}, {"mtp_drafts": 2**64 - 1}, {"dyn_k": 1}]:
            cli.send({"op": "reconfigure", "id": "bad", **patch})
            err = cli.read_event()
            assert err["event"] == "error" and err["id"] == "bad"
            assert cli.stats() == st
        for md in [0, 3]:
            cli.send({"op": "reconfigure", "mtp_drafts": md})
            ev = cli.read_event()
            assert ev["event"] == "reconfigured" and ev["dyn_k_enabled"] == bool(md)

        max_lens = [2, 3, 5, 8, 13, 21, 27, 29]
        for mode_name, md, dk in [("mtp_k2", 2, False), ("dyn_k", 3, True)]:
            cli.send({"type": "reconfigure", "id": f"rc-{mode_name}", "mtp_drafts": md, "dyn_k": dk})
            ev = cli.read_event()
            assert ev["event"] == "reconfigured" and ev["ok"] is True
            for rep, seed in enumerate([42, 43, 44]):
                limits = [2, 21, 3, 27, 5, 13, 8, 29] if rep == 2 else max_lens
                toks, dones = cli.run_batch([{
                    "op": "generate",
                    "id": f"rag-{mode_name}-r{rep}-s{i}",
                    "input_ids": prompts[i],
                    "max_new_tokens": limits[i],
                    "temperature": 0.8,
                    "seed": seed,
                    "ignore_eos": True,
                } for i in range(8)])
                for i in range(8):
                    rid = f"rag-{mode_name}-r{rep}-s{i}"
                    assert len(toks[rid]) == limits[i]
                    assert dones[rid]["finish_reason"] == "length"
            st = cli.stats()
            assert st["kv"]["used_pages"] == 0 and st["graph_fallbacks"] == 0
    finally:
        stderr = cli.close()
    assert "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in stderr

    cli0 = _ServeSession(binary, model_dir, ["--mtp-drafts", "0", "--dyn-k", "off"])
    try:
        cli0.send({"type": "reconfigure", "id": "rc-nomtp", "mtp_drafts": 2})
        ev = cli0.read_event()
        assert ev["event"] == "error" and ev["id"] == "rc-nomtp" and "not loaded" in ev["message"]
        cli0.send({"op": "reconfigure", "id": "rc-nodyn", "dyn_k": True})
        ev = cli0.read_event()
        assert ev["event"] == "error" and ev["id"] == "rc-nodyn" and "not loaded" in ev["message"]
        st0 = cli0.stats()
        assert st0["mtp_enabled"] is False and st0["max_mtp_drafts"] == 0
    finally:
        stderr0 = cli0.close()
    assert "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in stderr0


@pytest.mark.skipif(
    os.environ.get("SHELF_RUN_MISTRAL5_GPU_TESTS") != "1",
    reason="GPU スケジューラー経由で SHELF_RUN_MISTRAL5_GPU_TESTS=1 を指定する",
)
def test_mistral5_cb_mxfp4_single_and_batch_greedy(tmp_path: Path) -> None:
    """極小スケールで消えない通常の MoE 出力で、単独と 8 件の検証結果を照合する。"""
    binary = _find_shelf_compute_binary()
    if binary is None:
        pytest.skip("shelf-compute が未ビルド")
    model_dir = tmp_path / "mini_mxfp4"
    params = m5fix.generate_mini_checkpoint(
        model_dir, seed=42, include_mtp=True, dsa_topk=128,
        expert_latent_dim=128, expert_hidden_dim=128, num_experts=16, num_experts_per_tok=4,
    )
    requests = [
        {
            "op": "generate", "id": str(i), "temperature": 0.0, "ignore_eos": True,
            "input_ids": [1] + [(17 * i + 7 * j) % (int(params["vocab_size"]) - 8) + 4 for j in range(31)],
            "max_new_tokens": 16,
        }
        for i in range(8)
    ]
    cli = _ServeSession(binary, model_dir, ["--mtp-drafts", "3", "--dyn-k", "on"])
    try:
        cli.send({"op": "reconfigure", "id": "ar", "mtp_drafts": 0, "dyn_k": False})
        assert cli.read_event()["event"] == "reconfigured"
        refs = {r["id"]: cli.run_batch([r])[0][r["id"]] for r in requests}
        assert all(len(tokens) == 16 for tokens in refs.values())
        for depth in (0, 2):
            cli.send({"op": "reconfigure", "id": "mode", "mtp_drafts": depth, "dyn_k": False})
            assert cli.read_event()["event"] == "reconfigured"
            assert cli.run_batch(requests)[0] == refs
            stats = cli.stats()
            assert stats["kv"]["used_pages"] == stats["graph_fallbacks"] == 0
    finally:
        stderr = cli.close()
    assert "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in stderr


@pytest.mark.skipif(
    os.environ.get("SHELF_RUN_MISTRAL5_GPU_TESTS") != "1",
    reason="GPU スケジューラー経由で SHELF_RUN_MISTRAL5_GPU_TESTS=1 を指定する",
)
def test_mistral5_mtp_pruning_full_parity(tmp_path: Path) -> None:
    binary = _find_shelf_compute_binary()
    if binary is None:
        pytest.skip("shelf-compute が未ビルド")
    model_dir = tmp_path / "mini_mtp_pruning_parity"
    params = m5fix.generate_mini_checkpoint(
        model_dir, seed=123, include_mtp=True, dsa_topk=16,
        expert_latent_dim=128, expert_hidden_dim=128,
    )
    vocab = int(params["vocab_size"])
    scenarios = [
        ("single", 1, [{
            "op": "generate", "id": "single", "temperature": 0.0, "ignore_eos": True,
            "input_ids": [1] + [(11 * j + 3) % (vocab - 8) + 4 for j in range(31)],
            "max_new_tokens": 20,
        }]),
        ("batch", 4, [{
            "op": "generate", "id": f"batch-{i}", "temperature": 0.0, "ignore_eos": True,
            "input_ids": [1] + [(19 * i + 5 * j) % (vocab - 8) + 4 for j in range(23 + (i % 3) * 5)],
            "max_new_tokens": 20,
        } for i in range(4)]),
    ]
    for name, concurrency, requests in scenarios:
        observed = {}
        for mode in ("on", "off"):
            cli = _ServeSession(
                binary, model_dir,
                ["--max-concurrent-requests", str(concurrency), "--mtp-drafts", "3", "--dyn-k", "off"],
                env={"SHELF_MISTRAL5_MTP_PRUNING": mode},
            )
            try:
                tokens, dones = cli.run_batch(requests)
                observed[mode] = (tokens, dones)
            finally:
                stderr = cli.close()
            assert "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in stderr
        assert observed["on"][0] == observed["off"][0], f"{name}: target tokens differ"
        for request in requests:
            rid = request["id"]
            on_stats = observed["on"][1][rid]["mtp_stats"]
            off_stats = observed["off"][1][rid]["mtp_stats"]
            for key in ("draft_tokens", "accepted_tokens"):
                assert on_stats[key] == off_stats[key], (
                    f"{name}/{rid}: {key} differs: on={on_stats[key]} off={off_stats[key]}"
                )


@pytest.mark.skipif(
    os.environ.get("SHELF_RUN_MISTRAL5_GPU_TESTS") != "1",
    reason="GPU スケジューラー経由で SHELF_RUN_MISTRAL5_GPU_TESTS=1 を指定する",
)
def test_mistral5_rotg4_and_mtp_fp8_e2e(tmp_path: Path) -> None:
    binary = _find_shelf_compute_binary()
    if binary is None:
        pytest.skip("shelf-compute が未ビルド")
    model_dir = tmp_path / "mini_rotg4"
    params = m5fix.generate_mini_checkpoint(
        model_dir, seed=77, include_mtp=True, head_dim=256, n_heads=16,
        fp8_kv_cache=True, dsa_topk=64,
        expert_latent_dim=128, expert_hidden_dim=128, num_experts=16, num_experts_per_tok=4,
    )
    small = subprocess.run(
        [str(binary), "mistral5", "serve", "--model-dir", str(model_dir), "--device", "0",
         "--kv-cache-dtype", "rotg4", "--arena-gib", "0.001"],
        input="", capture_output=True, text=True, timeout=30,
    )
    assert small.returncode == 1 and "--arena-gib is too small" in small.stderr
    vocab = int(params["vocab_size"])
    requests = [
        {
            "op": "generate",
            "id": f"r{i}",
            "temperature": 0.0,
            "ignore_eos": True,
            "input_ids": [1] + [(19 * i + 5 * j) % (vocab - 8) + 4 for j in range(23 + (i % 5) * 4)],
            "max_new_tokens": 10 + (i % 4) * 3,
        }
        for i in range(16)
    ]
    modes = [
        ([], "rotg4:k4v4:s16", "bf16"),
        (["--kv-cache-dtype", "auto", "--mtp-kv-cache-dtype", "bf16"], "rotg4:k4v4:s16", "bf16"),
        (["--kv-cache-dtype", "fp8"], "fp8", "bf16"),
        (["--kv-cache-dtype", "rotg4:k4v4"], "rotg4:k4v4:s16", "bf16"),
        (["--kv-cache-dtype", "rotg4:k5v4:s16"], "rotg4:k5v4:s16", "bf16"),
        (["--kv-cache-dtype", "rotg4:k4v4", "--mtp-kv-cache-dtype", "rotg4:k4v4"], "rotg4:k4v4:s16", "rotg4:k4v4:s16"),
        (["--kv-cache-dtype", "fp8", "--mtp-kv-cache-dtype", "fp8"], "fp8", "fp8"),
        (["--kv-cache-dtype", "rotg4", "--mtp-kv-cache-dtype", "bf16"], "rotg4:k4v4:s16", "bf16"),
        (["--kv-cache-dtype", "bf16", "--mtp-kv-cache-dtype", "rotg4:k5v4:s16"], "bf16", "rotg4:k5v4:s16"),
    ]
    for extra_args, exp_kv, exp_mtp_kv in modes:
        cli = _ServeSession(
            binary, model_dir,
            ["--max-concurrent-requests", "16", "--mtp-drafts", "3", "--dyn-k", "on", *extra_args],
        )
        try:
            st0 = cli.stats()
            assert st0["ranks"][0]["kv_cache_dtype"] == exp_kv
            assert st0["ranks"][0]["mtp_kv_cache_dtype"] == exp_mtp_kv
            cli.send({"op": "reconfigure", "id": "bad", "kv_cache_dtype": "fp8"})
            assert cli.read_event()["event"] == "error"
            for depth in (0, 3):
                cli.send({"op": "reconfigure", "id": "toggle", "mtp_drafts": depth})
                assert cli.read_event()["event"] == "reconfigured"
                cli.send({"op": "ping"})
                pong = cli.read_event()
                assert pong["event"] == "pong"
                assert pong["capabilities"]["kv_cache_dtype"] == exp_kv
                assert pong["capabilities"]["kv_cache_dtype_auto"] is (not extra_args or "auto" in extra_args)
                assert pong["capabilities"]["mtp_kv_cache_dtype"] == exp_mtp_kv
            toks_single, _ = cli.run_batch([requests[0]])
            assert len(toks_single["r0"]) == requests[0]["max_new_tokens"]
            toks_batch, dones = cli.run_batch(requests)
            for req in requests:
                assert len(toks_batch[req["id"]]) == req["max_new_tokens"]
                assert dones[req["id"]]["finish_reason"] == "length"
            st1 = cli.stats()
            assert st1["kv"]["used_pages"] == 0
            assert st1["graph_fallbacks"] == 0
            assert st1["graph_replays"] > 0
        finally:
            stderr = cli.close()
        assert "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in stderr


@pytest.mark.skipif(
    os.environ.get("SHELF_RUN_MISTRAL5_GPU_TESTS") != "1",
    reason="GPU スケジューラー経由で SHELF_RUN_MISTRAL5_GPU_TESTS=1 を指定する",
)
def test_mistral5_radix_prefix(tmp_path: Path) -> None:
    binary = _find_shelf_compute_binary()
    assert binary is not None
    model = tmp_path / "mini_radix"
    params = m5fix.generate_mini_checkpoint(
        model, seed=42, include_mtp=True, head_dim=256, n_heads=16,
        fp8_kv_cache=True, dsa_topk=64, expert_latent_dim=128, expert_hidden_dim=128,
        num_experts=16, num_experts_per_tok=4,
    )
    vocab = int(params["vocab_size"])
    prefix = [1] + [(7 * i + 11) % (vocab - 8) + 4 for i in range(63)]
    branches = [prefix + [(19 * i + 3 * j) % (vocab - 8) + 4 for j in range(64)] for i in range(4)]

    def request(i, ids):
        return {"op": "generate", "id": str(i), "input_ids": ids, "max_new_tokens": 8,
                "temperature": 0.0, "ignore_eos": True}

    def logits(cli, ids, expected):
        path = tmp_path / "logits.bin"
        cli.send({"op": "forward_logits", "id": "logits", "input_ids": ids, "dump_path": str(path)})
        event = cli.read_event()
        assert event["event"] == "logits_done" and event["restored_tokens"] == expected, event
        result = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.float32).double()
        assert len(result) == vocab and torch.isfinite(result).all()
        return result.log_softmax(dim=0)

    for kv, draft, slots in (("rotg4:k4v4:s16", "fp8", 4), ("rotg4:k5v4:s16", "rotg4:k4v4:s16", 4),
                             ("fp8", "fp8", 4), ("bf16", "bf16", 1)):
        args = ["--max-concurrent-requests", str(slots), "--kv-cache-dtype", kv,
                "--mtp-kv-cache-dtype", draft, "--max-batch-rows", "64", "--mtp-drafts", "2"]
        refs = {}
        for on in (0, 1):
            cli = _ServeSession(binary, model, [*args, "--prefix-cache", str(on),
                                               "--prefix-cache-save-interval", "64",
                                               "--prefix-cache-max-entries", "3"])
            try:
                cli.send({"op": "ping"})
                assert cli.read_event()["capabilities"]["prefix_cache"] == bool(on)
                for depth in (0, 1, 2, 3):
                    cli.send({"op": "reconfigure", "id": "mode", "mtp_drafts": depth, "dyn_k": False})
                    assert cli.read_event()["event"] == "reconfigured"
                    assert cli.stats()["kv"]["used_pages"] == 0
                    if on:
                        _, first = cli.run_batch([request("prefix", prefix)])
                        assert first["prefix"]["prefix_cache_hits"] == 0
                    last = logits(cli, branches[0], 64 * on)
                    batch = [request(i, ids) for i, ids in enumerate(branches)]
                    tokens, done = cli.run_batch(batch)
                    for event in done.values():
                        assert event["prefix_cache_hit_tokens"] == 64 * on
                        assert event["prefix_cache_miss_tokens"] == 128 - 64 * on
                        assert event["prefix_cache_hits"] == on
                    if not on:
                        refs[depth] = last, tokens
                    else:
                        ref, cold = refs[depth]
                        kld = (ref.exp() * (ref - last)).sum().item()
                        assert abs(kld) < 1e-5, (kv, depth, kld)
                        assert tokens == cold, (kv, depth, tokens, cold)
                        assert tokens == refs[0][1], (kv, depth, tokens, refs[0][1])
                        if depth:
                            assert all(event["mtp_stats"]["draft_tokens"] > 0 for event in done.values())
                        stats = cli.stats()
                        assert stats["prefix_cache_hits"] == 4 and stats["prefix_cache_evictions"] > 0
                        assert stats["prefix_cache_entries"] == 3 and stats["kv"]["banker_safe"]
                        assert stats["graph_fallbacks"] == 0
                        _, extended = cli.run_batch([request("long", branches[-1] + [5, 6, 7])])
                        assert extended["long"]["prefix_cache_hit_tokens"] == 128
            finally:
                stderr = cli.close()
            assert "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in stderr


@pytest.mark.skipif(
    os.environ.get("SHELF_RUN_MISTRAL5_GPU_TESTS") != "1",
    reason="GPU スケジューラー経由で SHELF_RUN_MISTRAL5_GPU_TESTS=1 を指定する",
)
def test_mistral5_sampling_budget_and_rollback(tmp_path: Path) -> None:
    import base64

    binary = _find_shelf_compute_binary()
    assert binary is not None
    model = tmp_path / "mini_sampling"
    m5fix.generate_mini_checkpoint(model, seed=42, include_mtp=True, dsa_topk=128, expert_latent_dim=128)
    args = ["--mtp-drafts", "3", "--dyn-k", "off", "--spec-verify-budget", "3",
            "--spec-budget-policy", "balanced"]
    req = {"op": "generate", "id": "a", "input_ids": [1, 67, 75, 82, 34],
           "temperature": 0.0, "max_new_tokens": 24, "ignore_eos": True, "presence_penalty": 1.8}
    for concurrency in (1, 4):
        cli = _ServeSession(binary, model, args + ["--max-concurrent-requests", str(concurrency)])
        try:
            cli.send({"op": "ping"})
            caps = cli.read_event()["capabilities"]
            assert caps["spec_verify_budget"] == 3 and caps["spec_budget_policy"] == "balanced"
            assert all(caps[k] for k in ("presence_penalty", "reasoning_budget_tokens", "post_thinking", "grammar"))
            for bad in ({"presence_penalty": 3}, {"post_thinking": {"top_p": 0}},
                        {"reasoning_budget_tokens": 3, "reasoning_close_token": 36},
                        {"reasoning_budget_tokens": 1, "reasoning_soft_close_tokens": [35, 64]},
                        {"grammar": True, "bitmask": "AA==", "ignore_eos": False}):
                cli.send({**req, **bad})
                assert cli.read_event()["event"] == "error"
            other = dict(req, id="b", input_ids=[1, 85, 71, 34], temperature=0.85, seed=879,
                         presence_penalty=-1.75, min_p=0.01)
            requests = [req, other]
            cli.send({"op": "reconfigure", "id": "ar", "mtp_drafts": 0, "dyn_k": False})
            assert cli.read_event()["event"] == "reconfigured"
            refs = {r["id"]: cli.run_batch([r])[0][r["id"]] for r in requests}
            assert refs["a"] != cli.run_batch([dict(req, presence_penalty=0)])[0]["a"]
            cli.send({"op": "reconfigure", "id": "mtp", "mtp_drafts": 3, "dyn_k": False})
            assert cli.read_event()["event"] == "reconfigured"
            for r in requests:
                tokens, dones = cli.run_batch([r])
                assert tokens[r["id"]] == refs[r["id"]]
                stats = dones[r["id"]]["mtp_stats"]
                assert stats["draft_tokens"] > stats["accepted_tokens"]
                assert stats["dyn_k_histogram"][2] and not stats["dyn_k_histogram"][3]
                print("sampling", concurrency, r["id"], tokens, stats)
            if concurrency > 1:
                tokens, dones = cli.run_batch([dict(req, max_new_tokens=4), other, dict(req, id="c", max_new_tokens=3)])
                assert tokens == {"a": refs["a"][:4], "b": refs["b"], "c": refs["a"][:3]}
                assert dones["b"]["mtp_stats"]["dyn_k_histogram"][0] > 0
                assert dones["b"]["mtp_stats"]["draft_tokens"] > 0
            for close in ([35], [65, 66, 35]):
                controlled = dict(req, reasoning_budget_tokens=2, reasoning_close_token=35, reasoning_open_token=34,
                                  post_thinking={"temperature": 0.0, "presence_penalty": 0.0})
                if len(close) > 1:
                    controlled["reasoning_soft_close_tokens"] = close
                tokens = cli.run_batch([controlled])[0]["a"]
                assert tokens[:2] == refs["a"][:2] and tokens[2:2 + len(close)] == close
                suffix = tokens[2 + len(close):]
                reference = dict(req, input_ids=req["input_ids"] + tokens[:2 + len(close)],
                                 max_new_tokens=len(suffix), presence_penalty=0.0)
                assert suffix == cli.run_batch([reference])[0]["a"]
                print("close", concurrency, close, tokens)
            mask = base64.b64encode((1 << 97).to_bytes(48, "little")).decode()
            cli.send(dict(req, id="wait", grammar=True, bitmask=mask, ignore_eos=False))
            event = cli.read_event()
            assert event["token_id"] == 97 and event["need_mask"] is True
            if concurrency > 1:
                assert cli.run_batch([req])[0]["a"] == refs["a"]
            cli.send({"op": "mask", "id": "wait", "bitmask": "bad"})
            assert cli.read_event()["event"] == "error"
            cli.send(dict(req, id="cancel", grammar=True, bitmask=mask, ignore_eos=False))
            assert cli.read_event()["need_mask"]
            cli.send({"op": "cancel", "id": "cancel"})
            assert cli.read_event()["finish_reason"] == "cancelled"
            stats = cli.stats()
            assert stats["kv"]["used_pages"] == stats["graph_fallbacks"] == 0
            print("drain", concurrency, stats["kv"], stats["graph_fallbacks"])
        finally:
            stderr = cli.close()
            print(stderr)
        assert "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in stderr


@pytest.mark.skipif(
    os.environ.get("SHELF_RUN_MISTRAL5_GPU_TESTS") != "1",
    reason="GPU スケジューラー経由で SHELF_RUN_MISTRAL5_GPU_TESTS=1 を指定する",
)
def test_mistral5_structured_http(tmp_path: Path) -> None:
    import asyncio
    import io
    from aiohttp.test_utils import TestClient, TestServer

    sys.path[:0] = [str(REPO_ROOT / p) for p in ("src/apps/server", "src/apps/common")]
    from serverlib.chat_service import ChatService
    from serverlib.compute_client import AsyncComputeClient
    from shelf_chat.tekken import TekkenV15Tokenizer
    from shelf_server import build_compute_argv, create_app, parse_args

    binary = _find_shelf_compute_binary()
    assert binary is not None
    model = tmp_path / "mini_http"
    m5fix.generate_mini_checkpoint(model, seed=42, include_mtp=True, dsa_topk=128, expert_latent_dim=128)
    opts = parse_args(["--model-dir", str(model), "--compute", str(binary), "--device", "0",
                       "--spec-verify-budget", "4", "--mtp-drafts", "3", "--max-seq-len", "512",
                       "--max-concurrent-requests", "4", "--prefix-cache", "0"])
    tok = TekkenV15Tokenizer.from_dir(model)
    log = io.StringIO()
    compute = AsyncComputeClient(build_compute_argv(opts), log=log)
    service = ChatService(tok, compute, "shelf", 512, reasoning_open_token=34, reasoning_close_token=35,
                          vocab_size=tok.vocab_size, supported_reasoning_efforts=tok.reasoning_efforts,
                          default_reasoning_effort="high")
    schema = {"type": "object", "properties": {"x": {"type": "string", "enum": ["ok"]}},
              "required": ["x"], "additionalProperties": False}

    async def check():
        await compute.start()
        try:
            assert compute.capabilities.spec_verify_budget == 4
            async with TestClient(TestServer(create_app(service, compute))) as client:
                async def post(**kwargs):
                    req = {"model": "shelf", "messages": [{"role": "user", "content": "test"}],
                           "temperature": 1.0, "seed": 42, "max_tokens": 128, **kwargs}
                    response = await client.post("/v1/chat/completions", json=req)
                    text = await response.text()
                    print("HTTP", response.status, text)
                    assert response.status == 200, text
                    return json.loads(text)["choices"][0]["message"]

                result = await post(reasoning_budget_tokens=2, reasoning_close_mode="hard",
                                    post_thinking={"temperature": 1.2}, presence_penalty=0.5,
                                    response_format={"type": "json_schema", "json_schema": {
                                        "name": "example", "schema": schema, "strict": True}})
                assert json.loads(result["content"]) == {"x": "ok"}
                result = await post(enable_thinking=False, tool_choice="required", tools=[
                    {"type": "function", "function": {"name": "read", "strict": True, "parameters": schema}}])
                call, = result["tool_calls"]
                assert call["function"]["name"] == "read"
                assert json.loads(call["function"]["arguments"]) == {"x": "ok"}
                stats = await compute.kv_stats()
                assert stats.used_pages == stats.active_requests == stats.queued_requests == 0
        finally:
            await compute.shutdown()
            print(log.getvalue())
        assert "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in log.getvalue()

    asyncio.run(asyncio.wait_for(check(), 180))


@pytest.mark.skipif(os.environ.get("SHELF_RUN_MISTRAL5_GPU_TESTS") != "1",
                    reason="GPU スケジューラー経由で実行する")
def test_mistral5_vision_http(tmp_path: Path) -> None:
    import base64
    import concurrent.futures
    import io
    import socket
    import urllib.request
    from PIL import Image

    binary = _find_shelf_compute_binary()
    assert binary is not None
    server = binary.with_name("shelf-server")
    supplied = os.environ.get("SHELF_TEST_MISTRAL5_VISION_DIR")
    if supplied:
        models = [Path(supplied) / kind for kind in ("native", "exl3")]
        assert (models[1] / "quantization_config.json").is_file()
    else:
        models = [tmp_path / "native"]
        m5fix.generate_mini_checkpoint(models[0], seed=42, include_vision=True, include_mtp=True,
                                      dsa_topk=128, expert_latent_dim=128)

    def image(color):
        data = io.BytesIO()
        Image.new("RGB", (112, 112), color).save(data, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
        return {"type": "image_url", "image_url": {"url": url}}

    red, blue = image("red"), image("blue")
    for model in models:
        for slots, drafts in ((1, 0), (1, 2), (4, 0), (4, 2)):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            label = f"{model.name}-c{slots}-k{drafts}"
            log = tmp_path / (label + ".log")
            trace = tmp_path / (label + ".ids")
            addr = f"http://127.0.0.1:{port}/v1/"
            cmd = [str(server), "--compute", str(binary), "--model-dir", str(model), "--vision",
                   "--device", "0", "--port", str(port), "--max-seq-len", "256",
                   "--max-concurrent-requests", str(slots), "--prefix-cache", str(int(slots > 1)),
                   "--prefix-cache-save-interval", "16", "--mtp-drafts", str(drafts)]
            env = dict(os.environ, SHELF_SERVER_TOKEN_LOG=str(trace), SHELF_MISTRAL5_MAX_BATCH_ROWS="8")
            with log.open("w") as output:
                proc = subprocess.Popen(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 90
                while "Ready." not in log.read_text():
                    assert proc.poll() is None and time.monotonic() < deadline, log.read_text()
                    time.sleep(0.1)
                with urllib.request.urlopen(addr + "meta", timeout=30) as response:
                    meta = json.load(response)
                assert meta["vision_supported"] and meta["vision_backend"] == "cpu"
                assert meta["prefix_cache"] == (slots > 1)
                assert bool(meta["speculative"]) == bool(drafts)

                def post(parts, stream=False):
                    payload = {"model": "shelf", "messages": [{"role": "user", "content": parts}],
                               "stream": stream, "temperature": 0, "max_tokens": 12,
                               "ignore_eos": True, "enable_thinking": False}
                    req = urllib.request.Request(addr + "chat/completions", json.dumps(payload).encode(),
                                                 {"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=90) as response:
                        body = response.read().decode()
                        assert response.status == 200
                    if stream:
                        lines = [line for line in body.splitlines() if line]
                        assert lines.pop() == "data: [DONE]", body
                        chunks = [json.loads(line.removeprefix("data: ")) for line in lines]
                        assert all("error" not in chunk for chunk in chunks), body
                        assert chunks[-1]["choices"][0]["finish_reason"] == "length"
                    else:
                        obj = json.loads(body)
                        assert obj["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                        assert obj["choices"][0]["finish_reason"] == "length"
                        return obj["choices"][0]["message"]

                answers = [post([red]), post([blue]), post([red], True), post([blue], True)]
                ids = trace.read_text().splitlines()
                print("Vision HTTP", label, ids)
                assert len(ids) == 4 and ids[:2] == ids[2:] and ids[0] != ids[1]
                assert answers[0] != answers[1]
                if slots > 1:
                    with concurrent.futures.ThreadPoolExecutor(3) as pool:
                        parallel = list(pool.map(post, ([red], [blue], [red, blue])))
                    assert parallel[:2] == answers[:2]
                with urllib.request.urlopen(addr + "meta", timeout=30) as response:
                    meta = json.load(response)
                assert meta["inflight"] == meta["queued"] == 0
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=45)
                print(log.read_text())
            assert proc.returncode == 0 and "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in log.read_text()
