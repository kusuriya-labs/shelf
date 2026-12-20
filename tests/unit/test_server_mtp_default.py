import asyncio
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[2] / "src/apps/server/shelf_server.py"
spec = importlib.util.spec_from_file_location("shelf_server", path)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class ServerMtpDefaultTest(unittest.TestCase):
    def _write_cfg(self, root: Path, name: str, data: dict) -> Path:
        model_dir = root / name
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.json").write_text(json.dumps(data), encoding="utf-8")
        return model_dir

    @patch.dict(os.environ, {}, clear=True)
    def test_thin_passthrough_delegates_defaults_to_compute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q4 = self._write_cfg(
                root, "qwen4",
                {
                    "model_type": "qwen4_moe",
                    "text_config": {
                        "model_type": "qwen4_moe_text",
                        "head_dim": 256,
                        "ple_layer_ids": [1],
                        "hc_count": 2,
                        "max_position_embeddings": 1048576,
                        "mtp_num_hidden_layers": 1,
                    },
                },
            )
            opts = server.parse_args(["--model-dir", str(q4)])
            opts.compute = "shelf-compute"
            argv = server.build_compute_argv(opts)
            self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "auto")
            self.assertEqual(argv[argv.index("--max-seq-len") + 1], "auto")
            self.assertNotIn("--mtp", argv)
            self.assertNotIn("--no-mtp", argv)
            self.assertNotIn("--mtp-drafts", argv)

            opt_out = server.parse_args([
                "--model-dir", str(q4),
                "--no-mtp", "--kv-cache-dtype", "bf16", "--max-seq-len", "32768",
            ])
            opt_out.compute = "shelf-compute"
            out_argv = server.build_compute_argv(opt_out)
            self.assertEqual(out_argv[out_argv.index("--kv-cache-dtype") + 1], "bf16")
            self.assertEqual(out_argv[out_argv.index("--max-seq-len") + 1], "32768")
            self.assertIn("--no-mtp", out_argv)
            self.assertNotIn("--mtp", out_argv)

            drafts_zero = server.parse_args(["--model-dir", str(q4), "--mtp-drafts", "0"])
            drafts_zero.compute = "shelf-compute"
            zero_argv = server.build_compute_argv(drafts_zero)
            self.assertEqual(zero_argv[zero_argv.index("--mtp-drafts") + 1], "0")
            self.assertNotIn("--mtp", zero_argv)

            drafts_explicit = server.parse_args(["--model-dir", str(q4), "--mtp-drafts", "2"])
            drafts_explicit.compute = "shelf-compute"
            exp_argv = server.build_compute_argv(drafts_explicit)
            self.assertIn("--mtp", exp_argv)
            self.assertEqual(exp_argv[exp_argv.index("--mtp-drafts") + 1], "2")

            tier_opts = server.parse_args(["--model-dir", str(q4), "--kv-tier-dir", str(root / "tier")])
            tier_opts.compute = "shelf-compute"
            tier_argv = server.build_compute_argv(tier_opts)
            self.assertEqual(tier_argv[tier_argv.index("--kv-cache-dtype") + 1], "auto")
            self.assertEqual(tier_argv[tier_argv.index("--kv-tier-dir") + 1], str(root / "tier"))

            df_opts = server.parse_args(["--model-dir", str(q4), "--dflash2-model-dir", str(root / "df")])
            df_opts.compute = "shelf-compute"
            df_argv = server.build_compute_argv(df_opts)
            self.assertNotIn("--mtp", df_argv)
            self.assertEqual(server.speculative_meta(df_opts), {"method": "dflash2", "drafts": 7})

            ng_opts = server.parse_args(["--model-dir", str(q4), "--ngram"])
            ng_opts.compute = "shelf-compute"
            ng_argv = server.build_compute_argv(ng_opts)
            self.assertNotIn("--mtp", ng_argv)
            self.assertIn("--ngram", ng_argv)
            self.assertEqual(server.speculative_meta(ng_opts), {"method": "ngram", "drafts": 15})

    @patch.dict(os.environ, {}, clear=True)
    def test_mistral5_thin_passthrough(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._write_cfg(Path(tmp), "m5", {
                "model_type": "mistral5", "mtp": {"n_layers": 1, "depth": 3},
            })
            default_opts = server.parse_args(["--model-dir", str(model), "--max-concurrent-requests", "32"])
            default_opts.compute = "shelf-compute"
            default_argv = server.build_compute_argv(default_opts)
            self.assertEqual(default_argv[default_argv.index("--max-concurrent-requests") + 1], "32")
            too_many = server.parse_args(["--model-dir", str(model), "--max-concurrent-requests", "33"])
            too_many.compute = "shelf-compute"
            with self.assertRaisesRegex(SystemExit, "1〜32"):
                server.build_compute_argv(too_many)
            self.assertEqual(default_argv[default_argv.index("--kv-cache-dtype") + 1], "auto")
            self.assertEqual(default_argv[default_argv.index("--max-seq-len") + 1], "auto")
            self.assertNotIn("--mtp", default_argv)
            self.assertNotIn("--no-mtp", default_argv)
            self.assertNotIn("--mtp-drafts", default_argv)
            self.assertNotIn("--mtp-kv-cache-dtype", default_argv)
            for key, value in (("--prefix-cache", "1"), ("--prefix-cache-save-interval", "4096"),
                               ("--prefix-cache-max-entries", "128")):
                self.assertEqual(default_argv[default_argv.index(key) + 1], value)
            explicit = server.parse_args(["--model-dir", str(model), "--prefix-cache", "0",
                                          "--prefix-cache-save-interval", "32", "--prefix-cache-max-entries", "2"])
            explicit.compute = "shelf-compute"
            argv = server.build_compute_argv(explicit)
            for key, value in (("--prefix-cache", "0"), ("--prefix-cache-save-interval", "32"),
                               ("--prefix-cache-max-entries", "2")):
                self.assertEqual(argv[argv.index(key) + 1], value)
            for dtype in ("auto", "bf16", "fp8", "rotg4:k4v4", "rotg4:k5v4"):
                with self.subTest(kv=dtype):
                    opts = server.parse_args(["--model-dir", str(model), "--kv-cache-dtype", dtype])
                    opts.compute = "shelf-compute"
                    argv = server.build_compute_argv(opts)
                    self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], dtype)
                    self.assertNotIn("--mtp-kv-cache-dtype", argv)
            for dtype in ("bf16", "fp8", "rotg4", "rotg4:k5v4:s16", "rotg4:k4v4:s16"):
                with self.subTest(mtp_kv=dtype):
                    explicit = server.parse_args(["--model-dir", str(model), "--kv-cache-dtype", "rotg4:k5v4",
                                                  "--mtp-kv-cache-dtype", dtype])
                    explicit.compute = "shelf-compute"
                    argv = server.build_compute_argv(explicit)
                    self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "rotg4:k5v4")
                    self.assertEqual(argv[argv.index("--mtp-kv-cache-dtype") + 1], dtype)

            no_mtp = server.parse_args(["--model-dir", str(model), "--no-mtp"])
            no_mtp.compute = "shelf-compute"
            self.assertIn("--no-mtp", server.build_compute_argv(no_mtp))

            zero_mtp = server.parse_args(["--model-dir", str(model), "--mtp-drafts", "0"])
            zero_mtp.compute = "shelf-compute"
            z_argv = server.build_compute_argv(zero_mtp)
            self.assertEqual(z_argv[z_argv.index("--mtp-drafts") + 1], "0")

            k2 = server.parse_args(["--model-dir", str(model), "--mtp-drafts", "2"])
            k2.compute = "shelf-compute"
            k2_argv = server.build_compute_argv(k2)
            self.assertIn("--mtp", k2_argv)
            self.assertEqual(k2_argv[k2_argv.index("--mtp-drafts") + 1], "2")

            default_opts.max_concurrent_requests = 33
            with self.assertRaises(SystemExit):
                server.build_compute_argv(default_opts)
            default_opts.max_concurrent_requests = 1
            default_opts.mtp_drafts = 4
            with self.assertRaises(SystemExit):
                server.build_compute_argv(default_opts)

    def test_mtp_switch_order_and_guards(self):
        base = ["--model-dir", "unused"]
        for switches, expected_flag in (
            (["--mtp", "--no-mtp"], "--no-mtp"),
            (["--no-mtp", "--mtp"], "--mtp"),
        ):
            opts = server.parse_args(base + switches + ["--ngram-stats", "0"])
            argv = server.build_compute_argv(opts)
            self.assertIn(expected_flag, argv)
            self.assertIn("--ngram-stats", argv)

        for bad in (
            ["--model-dir", "unused", "--mtp", "--mtp-drafts", "0"],
            ["--model-dir", "unused", "--no-mtp", "--mtp-drafts", "2"],
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                server.parse_args(bad)

        self.assertEqual(server.resolve_default_max_seq_len_target(
            {"model_type": "plamo3", "window_size": 1024}, "auto", is_plamo=True), (1024, True))
        yarn = {"text_config": {"max_position_embeddings": 16384, "rope_parameters": {
            "rope_type": "yarn", "original_max_position_embeddings": 8192, "factor": 2}}}
        self.assertEqual(server.resolve_default_max_seq_len_target(yarn, "auto"), (16384, True))
        self.assertEqual(server.resolve_default_max_seq_len_target(yarn, 123), (123, False))

    def test_serve_reads_resolved_capabilities_from_pong(self):
        self._check_serve_capabilities(mistral5=False)

    def test_qwen4_exp_serve_presence_default(self):
        self._check_serve_capabilities(mistral5=False, model_type="qwen4_exp")

    def test_mistral5_serve_reads_kv_formats_from_pong(self):
        self._check_serve_capabilities(mistral5=True)

    def _check_serve_capabilities(self, *, mistral5, model_type="qwen4_moe"):
        from serverlib.compute_client import ComputeCapabilities

        captured = {}

        class FakeCompute:
            def __init__(self, *args, **kwargs):
                if mistral5:
                    self.capabilities = ComputeCapabilities.from_pong({"capabilities": {
                        "max_seq_len": 4096, "max_seq_len_auto": True,
                        "kv_cache_dtype": "rotg4:k4v4:s16", "kv_cache_dtype_auto": True,
                        "mtp_kv_cache_dtype": "fp8", "mtp_enabled": True, "mtp_auto": True,
                        "mtp_drafts": 3, "spec_mode": "mtp", "spec_drafts": 3,
                    }})
                    return
                self.capabilities = SimpleNamespace(
                    prefix_cache=True,
                    max_seq_len=65536,
                    max_seq_len_auto=True,
                    kv_cache_dtype="rotg4:k4v4",
                    kv_cache_dtype_auto=True,
                    kv_tier=False,
                    mtp_enabled=True,
                    mtp_auto=True,
                    mtp_drafts=2,
                    mtp_c1_auto_drafts=4,
                    mtp_c1_dyn_k=True,
                    spec_mode="mtp",
                    spec_drafts=2,
                    spec_adaptive=None,
                    ngram_enabled=True,
                )

            async def start(self):
                pass

            def is_alive(self):
                return True

            async def shutdown(self, *args, **kwargs):
                pass

        class FakeService:
            inference_budget_ceiling = 32768
            supported_reasoning_efforts = ("low", "medium", "high")

            def __init__(self, **kwargs):
                captured["service_max_seq_len"] = kwargs["max_seq_len"]

        class Ready(Exception):
            pass

        class FakeRunner:
            def __init__(self, *args, **kwargs):
                pass

            async def setup(self):
                pass

        class FakeSite:
            def __init__(self, *args, **kwargs):
                pass

            async def start(self):
                pass

        class FakeEvent:
            def set(self):
                pass

            async def wait(self):
                raise Ready()

        def fake_create_app(service, compute, server_meta=None, *, api_key=None):
            captured["server_meta"] = dict(server_meta or {})
            return None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q4 = self._write_cfg(
                root, "qwen4",
                {
                    "model_type": model_type,
                    "text_config": {
                        "model_type": "qwen4_exp_text" if model_type == "qwen4_exp" else "qwen4_moe_text",
                        "head_dim": 256,
                        "ple_layer_ids": [1],
                        "hc_count": 2,
                        "max_position_embeddings": 1048576,
                        "mtp_num_hidden_layers": 1,
                        "vocab_size": 248320,
                    },
                },
            )
            model = self._write_cfg(root, "m5", {
                "model_type": "mistral5", "mtp": {"n_layers": 1, "depth": 3},
            }) if mistral5 else q4
            opts = server.parse_args(["--model-dir", str(model)])
            opts.compute = "unused"
            fake_proc = SimpleNamespace(model_max_length=0)
            log = io.StringIO()
            with (
                patch.object(server.codec, "load_processor", return_value=fake_proc),
                patch.object(
                    server.codec,
                    "reasoning_capability",
                    return_value={"thinking": True, "effort": True, "close_token": 10, "default_effort": "xhigh"},
                ),
                patch.object(server.codec, "reasoning_soft_close_ids", return_value=(10,)),
                patch.object(server.codec, "accepted_reasoning_efforts", return_value=("low", "medium", "xhigh")),
                patch.multiple(
                    server,
                    AsyncComputeClient=FakeCompute,
                    ChatService=FakeService,
                    create_app=fake_create_app,
                ),
                patch.multiple(server.web, AppRunner=FakeRunner, TCPSite=FakeSite),
                patch.object(server.asyncio, "Event", FakeEvent),
            ):
                with contextlib.redirect_stderr(log):
                    try:
                        asyncio.run(server._serve(opts))
                    except Ready:
                        pass
            if mistral5:
                meta = captured["server_meta"]
                self.assertEqual(meta["kv_cache_dtype"], "rotg4:k4v4:s16")
                self.assertEqual(meta["kv_cache_dtype_mode"], "auto")
                self.assertEqual(meta["mtp_kv_cache_dtype"], "fp8")
                self.assertIn("KV dtype:           rotg4:k4v4:s16 (auto)", log.getvalue())
                return
            self.assertEqual(opts.max_seq_len, 65536)
            self.assertEqual(captured["service_max_seq_len"], 65536)
            self.assertEqual(fake_proc.model_max_length, 65536)
            meta = captured["server_meta"]
            self.assertEqual(meta["max_seq_len"], 65536)
            self.assertEqual(meta["max_seq_len_mode"], "auto")
            self.assertEqual(meta["kv_cache_dtype"], "rotg4:k4v4")
            self.assertEqual(meta["kv_cache_dtype_mode"], "auto")
            self.assertEqual(
                meta["speculative"],
                {"method": "mtp", "drafts": 2, "ngram": True, "c1_auto_drafts": 4, "c1_dyn_k": True},
            )
            self.assertEqual(meta["speculative_mode"], "auto")
            self.assertEqual(meta["sampling"], {
                "default_presence_penalty": 1.5,
                "default_post_thinking_presence_penalty": 0.0,
            })
            self.assertIn("KV dtype:           rotg4:k4v4 (auto)", log.getvalue())
            self.assertIn("Presence penalty:   1.5 (default; post_thinking 0.0)", log.getvalue())
            self.assertIn("Speculative:        MTP (2 drafts, c1=4(dyn-k), ngram=on, auto)", log.getvalue())


if __name__ == "__main__":
    unittest.main()
