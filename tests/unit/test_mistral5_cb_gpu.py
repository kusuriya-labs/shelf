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
    def __init__(self, binary: Path, model_dir: Path, extra_args: list[str]) -> None:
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
        ([], "rotg4:k4v4:s16", "fp8"),
        (["--kv-cache-dtype", "auto", "--mtp-kv-cache-dtype", "bf16"], "rotg4:k4v4:s16", "bf16"),
        (["--kv-cache-dtype", "fp8"], "fp8", "bf16"),
        (["--kv-cache-dtype", "rotg4:k4v4"], "rotg4:k4v4:s16", "fp8"),
        (["--kv-cache-dtype", "rotg4:k5v4:s16"], "rotg4:k5v4:s16", "fp8"),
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
                for depth in (0, 2):
                    cli.send({"op": "reconfigure", "id": "mode", "mtp_drafts": depth})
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
                        stats = cli.stats()
                        assert stats["prefix_cache_hits"] == 4 and stats["prefix_cache_evictions"] > 0
                        assert stats["prefix_cache_entries"] == 3 and stats["kv"]["banker_safe"]
                        assert stats["graph_fallbacks"] == 0
                        _, extended = cli.run_batch([request("long", branches[-1] + [5, 6, 7])])
                        assert extended["long"]["prefix_cache_hit_tokens"] == 128
            finally:
                stderr = cli.close()
            assert "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in stderr
