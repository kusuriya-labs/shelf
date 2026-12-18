import asyncio
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[2] / "src/apps/server/shelf_server.py"
spec = importlib.util.spec_from_file_location("shelf_server", path)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


_MTP_COMMON = ["mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
               *(f"mtp.layers.0.self_attn.{p}_proj.weight" for p in ("q", "k", "v", "o"))]
_Q4_MTP = ["mtp.fc_hidden.trellis", "mtp.fc_embedding.trellis", *_MTP_COMMON]
_Q35_MTP = ["mtp.fc.weight", "mtp.norm.weight", *_MTP_COMMON,
             *(f"mtp.layers.0.{name}.weight" for name in (
                 "input_layernorm", "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj",
                 "mlp.down_proj", "self_attn.q_norm", "self_attn.k_norm"))]


def _write_safetensors_header(file_path: Path, keys: list[str]) -> None:
    header = {k: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]} for k in keys}
    raw = json.dumps(header).encode("utf-8")
    file_path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00\x00")


class ServerMtpDefaultTest(unittest.TestCase):
    def _write_cfg(self, root: Path, name: str, data: dict) -> Path:
        model_dir = root / name
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.json").write_text(json.dumps(data), encoding="utf-8")
        return model_dir

    def _write_index(self, model_dir: Path, keys: list[str]) -> None:
        wm = {k: "model-00001.safetensors" for k in keys}
        _write_safetensors_header(model_dir / "model-00001.safetensors", keys)
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": wm}), encoding="utf-8"
        )

    @patch.dict(os.environ, {}, clear=True)
    def test_qwen4_one_layer_types_default_to_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text", "mtp_num_hidden_layers": 1}},
                {"model_type": "qwen4_moe_text", "mtp": {"num_hidden_layers": 1}},
                {"model_type": "custom_wrapper", "text_config": {"model_type": "qwen4_moe_text", "mtp_num_hidden_layers": 1}},
                {"model_type": "qwen4_moe_vision", "text_config": {"mtp_num_hidden_layers": 1}},
                {"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text", "mtp_num_hidden_layers": 1}},
                {"text_config": {"model_type": "qwen4_exp_text", "mtp": {"num_hidden_layers": 1}}},
            ]
            for idx, data in enumerate(cases):
                mdir = self._write_cfg(root, f"case_{idx}", data)
                self.assertEqual(server._resolve_server_mtp_drafts(str(mdir), None), 2)
                opts = server.parse_args(["--model-dir", str(mdir), "--mtp"])
                opts.compute = "/tmp/shelf-compute"
                opts.max_seq_len = 8192
                opts.max_num_batched_tokens = 2048
                argv = server.build_compute_argv(opts)
                self.assertIn("--mtp", argv)
                self.assertNotIn("--mtp-drafts", argv)
                self.assertNotIn("--no-ngram", argv)
                explicit = server.parse_args(["--model-dir", str(mdir), "--mtp", "--mtp-drafts", "2"])
                explicit.compute = "/tmp/shelf-compute"
                explicit_argv = server.build_compute_argv(explicit)
                i = explicit_argv.index("--mtp-drafts")
                self.assertEqual(explicit_argv[i + 1], "2")

    @patch.dict(os.environ, {}, clear=True)
    def test_mistral5_batch_and_mtp(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._write_cfg(Path(tmp), "m5", {
                "model_type": "mistral5", "mtp": {"n_layers": 1, "depth": 3},
            })
            for args, expected in (([], 3), (["--no-mtp"], 0), (["--mtp-drafts", "2"], 2)):
                opts = server.parse_args(["--model-dir", str(model), "--max-concurrent-requests", "16", *args])
                opts.compute = "shelf-compute"
                argv = server.build_compute_argv(opts)
                self.assertEqual(argv[argv.index("--max-concurrent-requests") + 1], "16")
                self.assertEqual(argv[argv.index("--mtp-drafts") + 1], str(expected))
                self.assertEqual(server.speculative_meta(opts),
                                 {"method": "mtp", "drafts": expected, "ngram": False} if expected else None)
            opts.max_concurrent_requests = 17
            with self.assertRaises(SystemExit):
                server.build_compute_argv(opts)
            opts.max_concurrent_requests = 1
            opts.mtp_drafts = 4
            with self.assertRaises(SystemExit):
                server.build_compute_argv(opts)
            opts.mtp_drafts = None
            with patch.dict(os.environ, {"SHELF_MISTRAL5_MTP_DRAFTS": "1"}):
                self.assertEqual(server.speculative_meta(opts)["drafts"], 1)
            self.assertEqual(server.resolve_default_mtp(opts, {"model_type": "mistral5"}), (False, True))

    def test_c1_auto_policy_matches_forwarded_drafts(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._write_cfg(Path(tmp), "q4", {
                "model_type": "qwen4_moe", "text_config": {"mtp_num_hidden_layers": 1},
            })
            for env, args, expected in (
                ({"SHELF_MCU": "0"}, [], "2"),
                ({"SHELF_MCU": "invalid"}, [], "2"),
                ({"SHELF_MCU": "0", "SHELF_MCU_MTP": "2"}, [], None),
                ({"SHELF_MCU_MTP": "1"}, [], "2"),
                ({"SHELF_MTP_DYN_K": "0"}, [], "2"),
                ({"SHELF_MTP_DYN_K": "1"}, [], None),
                ({"SHELF_MCU_MTP_DYN_K": "0", "SHELF_MTP_DYN_K": "1"}, [], "2"),
                ({"SHELF_MCU_MTP_DYN_K": "1", "SHELF_MTP_DYN_K": "0"}, [], None),
                ({"SHELF_MTP_DYN_K": "1"}, ["--mtp-drafts", "3"], "3"),
                ({}, ["--spec-verify-budget", "4"], "2"),
                ({}, ["--spec-verify-budget", "5"], None),
                ({}, ["--tp", "2", "--device", "0,1"], "2"),
                ({}, ["--ep", "2", "--device", "0,1"], "2"),
            ):
                with self.subTest(env=env, args=args), patch.dict(os.environ, env, clear=True):
                    opts = server.parse_args(["--model-dir", str(model), "--mtp", *args])
                    argv = server.build_compute_argv(opts)
                    forwarded = argv[argv.index("--mtp-drafts") + 1] if "--mtp-drafts" in argv else None
                    self.assertEqual(forwarded, expected)
                    self.assertEqual("c1_auto_drafts" in server.speculative_meta(opts), expected is None)

    def test_mtp_switch_order_and_implicit_ngram_options(self):
        base = ["--model-dir", "unused"]
        for switches, active in ((["--mtp", "--no-mtp"], False),
                                 (["--no-mtp", "--mtp"], True)):
            opts = server.parse_args(base + switches + ["--ngram-stats", "0"])
            argv = server.build_compute_argv(opts)
            self.assertEqual("--mtp" in argv, active)
            self.assertEqual("--ngram-stats" in argv, active)
        for flag in ("--tensor-parallel", "--expert-parallel"):
            opts = server.parse_args(base + ["--mtp", flag, "2", "--device", "0,1",
                                             "--ngram-stats", "0"])
            self.assertNotIn("--ngram-stats", server.build_compute_argv(opts))

    def test_mtp_no_ngram_forwarding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = self._write_cfg(
                root, "qwen4_1l",
                {"model_type": "qwen4_moe", "text_config": {"mtp_num_hidden_layers": 1}},
            )
            opts = server.parse_args(["--model-dir", str(mdir), "--mtp", "--no-ngram"])
            opts.compute = "shelf-compute"
            opts.max_seq_len = 8192
            opts.max_num_batched_tokens = 2048
            argv = server.build_compute_argv(opts)
            self.assertIn("--no-ngram", argv)
            self.assertNotIn("--ngram", argv)

    def test_multilayer_non_qwen4_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m2 = self._write_cfg(
                root, "qwen4_2l",
                {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text", "mtp_num_hidden_layers": 2}},
            )
            m35 = self._write_cfg(
                root, "qwen35",
                {"model_type": "qwen3_5", "text_config": {"mtp_num_hidden_layers": 1}},
            )
            self.assertEqual(server._resolve_server_mtp_drafts(str(m2), None), 4)
            self.assertEqual(server._resolve_server_mtp_drafts(str(m35), None), 4)
            self.assertEqual(server._resolve_server_mtp_drafts(str(m35), 6), 6)
            m1 = self._write_cfg(
                root, "qwen4_1l",
                {"model_type": "qwen4_exp", "text_config": {"mtp_num_hidden_layers": 1}},
            )
            self.assertEqual(server._resolve_server_mtp_drafts(str(m1), 5), 5)

    @patch.dict(os.environ, {}, clear=True)
    def test_minimal_launch_recommended_defaults_and_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q4 = self._write_cfg(
                root, "qwen4",
                {
                    "model_type": "qwen4_moe",
                    "text_config": {
                        "model_type": "qwen4_moe_text",
                        "head_dim": 256,
                        "ple_layer_ids": [1], "hc_count": 2,
                        "max_position_embeddings": 1048576,
                        "mtp_num_hidden_layers": 1,
                    },
                },
            )
            self._write_index(q4, _Q4_MTP)

            opts = server.parse_args(["--model-dir", str(q4)])
            opts.compute = "shelf-compute"
            argv = server.build_compute_argv(opts)
            self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "rotg4:k4v4")
            self.assertEqual(argv[argv.index("--max-seq-len") + 1], "auto")
            self.assertIn("--mtp", argv)
            self.assertNotIn("--mtp-drafts", argv)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SHELF_MCU_MTP_DYN_K", None)
                os.environ.pop("SHELF_MTP_DYN_K", None)
                os.environ.pop("SHELF_MCU", None)
                os.environ.pop("SHELF_MCU_MTP", None)
                self.assertEqual(
                    server.speculative_meta(opts),
                    {"method": "mtp", "drafts": 2, "ngram": True, "c1_auto_drafts": 4, "c1_dyn_k": True},
                )
            with patch.dict(os.environ, {"SHELF_MTP_DYN_K": "0"}, clear=False):
                os.environ.pop("SHELF_MCU_MTP_DYN_K", None)
                self.assertEqual(
                    server.speculative_meta(opts),
                    {"method": "mtp", "drafts": 2, "ngram": True},
                )
            with patch.dict(os.environ, {"SHELF_MCU_MTP_DYN_K": "0"}, clear=False):
                self.assertEqual(
                    server.speculative_meta(opts),
                    {"method": "mtp", "drafts": 2, "ngram": True},
                )
            explicit_k2 = server.parse_args(["--model-dir", str(q4), "--mtp-drafts", "2"])
            explicit_k2.compute = "shelf-compute"
            explicit_k2_argv = server.build_compute_argv(explicit_k2)
            self.assertEqual(explicit_k2_argv[explicit_k2_argv.index("--mtp-drafts") + 1], "2")
            self.assertEqual(
                server.speculative_meta(explicit_k2),
                {"method": "mtp", "drafts": 2, "ngram": True},
            )
            tp2_opts = server.parse_args(["--model-dir", str(q4), "--tp", "2", "--device", "0,1"])
            self.assertEqual(
                server.speculative_meta(tp2_opts),
                {"method": "mtp", "drafts": 2, "ngram": False},
            )

            opt_out = server.parse_args([
                "--model-dir", str(q4),
                "--no-mtp", "--kv-cache-dtype", "bf16", "--max-seq-len", "32768",
            ])
            opt_out.compute = "shelf-compute"
            out_argv = server.build_compute_argv(opt_out)
            self.assertEqual(out_argv[out_argv.index("--kv-cache-dtype") + 1], "bf16")
            self.assertEqual(out_argv[out_argv.index("--max-seq-len") + 1], "32768")
            self.assertNotIn("--mtp", out_argv)
            self.assertIsNone(server.speculative_meta(opt_out))

            tier_opts = server.parse_args(["--model-dir", str(q4), "--kv-tier-dir", str(root / "tier")])
            tier_opts.compute = "shelf-compute"
            tier_argv = server.build_compute_argv(tier_opts)
            self.assertEqual(tier_argv[tier_argv.index("--kv-cache-dtype") + 1], "rotg4:k4v4:s0")

            df_opts = server.parse_args(["--model-dir", str(q4), "--dflash2-model-dir", str(root / "df")])
            df_opts.compute = "shelf-compute"
            df_argv = server.build_compute_argv(df_opts)
            self.assertNotIn("--mtp", df_argv)
            self.assertEqual(server.speculative_meta(df_opts), {"method": "dflash2", "drafts": 7})

            ng_opts = server.parse_args(["--model-dir", str(q4), "--ngram"])
            ng_opts.compute = "shelf-compute"
            ng_argv = server.build_compute_argv(ng_opts)
            self.assertNotIn("--mtp", ng_argv)
            self.assertEqual(server.speculative_meta(ng_opts), {"method": "ngram", "drafts": 15})

            pp_opts = server.parse_args([
                "--model-dir", str(q4), "--pp", "2", "--device", "0,1", "--prefix-cache", "0",
            ])
            pp_opts.compute = "shelf-compute"
            self.assertNotIn("--mtp", server.build_compute_argv(pp_opts))

    def test_auto_mtp_checks_actual_weights_and_topology(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q35_no_weights = self._write_cfg(
                root, "q35_moe_no_mtp_weights",
                {
                    "model_type": "qwen3_5_moe",
                    "text_config": {
                        "model_type": "qwen3_5_moe_text",
                        "head_dim": 256,
                        "mtp_num_hidden_layers": 1,
                    },
                },
            )
            self._write_index(q35_no_weights, ["model.language_model.embed_tokens.weight"])
            opts = server.parse_args(["--model-dir", str(q35_no_weights)])
            opts.compute = "shelf-compute"
            argv = server.build_compute_argv(opts)
            self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "rotg4:k4v4")
            self.assertNotIn("--mtp", argv)

            q35_single_shard = self._write_cfg(
                root, "q35_dense_single",
                {
                    "model_type": "qwen3_5",
                    "text_config": {
                        "model_type": "qwen3_5_text",
                        "head_dim": 256,
                        "mtp_num_hidden_layers": 1,
                    },
                },
            )
            _write_safetensors_header(q35_single_shard / "model.safetensors", _Q35_MTP)
            opts_single = server.parse_args(["--model-dir", str(q35_single_shard)])
            opts_single.compute = "shelf-compute"
            argv_single = server.build_compute_argv(opts_single)
            self.assertIn("--mtp", argv_single)
            self.assertEqual(argv_single[argv_single.index("--mtp-drafts") + 1], "4")

            q35_moe_tp2 = self._write_cfg(
                root, "q35_moe_with_mtp",
                {
                    "model_type": "qwen3_5_moe",
                    "text_config": {
                        "model_type": "qwen3_5_moe_text",
                        "head_dim": 256,
                        "mtp_num_hidden_layers": 1,
                    },
                },
            )
            self._write_index(q35_moe_tp2, _Q35_MTP)
            opts_tp2 = server.parse_args([
                "--model-dir", str(q35_moe_tp2), "--tp", "2", "--device", "0,1",
            ])
            opts_tp2.compute = "shelf-compute"
            self.assertNotIn("--mtp", server.build_compute_argv(opts_tp2))

            small_hd = self._write_cfg(
                root, "q35_hd128",
                {"model_type": "qwen3_5", "text_config": {"head_dim": 128}},
            )
            opts_hd = server.parse_args(["--model-dir", str(small_hd)])
            opts_hd.compute = "shelf-compute"
            self.assertEqual(
                server.build_compute_argv(opts_hd)[server.build_compute_argv(opts_hd).index("--kv-cache-dtype") + 1],
                "bf16",
            )

    def test_mtp_shards_manifest_and_stale_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"model_type": "qwen3_5_qsa", "text_config": {
                "ple_layer_ids": [1], "hc_count": 2, "head_dim": 256, "mtp_num_hidden_layers": 1}}
            root = self._write_cfg(Path(tmp), "model", cfg)
            index = root / "model.safetensors.index.json"
            weights = {k: f"model-{i % 2}.safetensors" for i, k in enumerate(_Q4_MTP)}
            index.write_text(json.dumps({"weight_map": weights}))
            for i in range(2):
                _write_safetensors_header(root / f"model-{i}.safetensors", _Q4_MTP[i::2])
            self.assertTrue(server.checkpoint_has_embedded_mtp(root, cfg))
            self.assertEqual(server._resolve_server_mtp_drafts(root, None), 2)
            _write_safetensors_header(root / "model-0.safetensors", ["mtp.fc_hidden.mul1"])
            self.assertFalse(server.checkpoint_has_embedded_mtp(root, cfg))
            index.unlink()
            _write_safetensors_header(root / "adapter.safetensors", _Q4_MTP)
            self.assertFalse(server.checkpoint_has_embedded_mtp(root, cfg))
            logical = {k: {"payloads": [{"tensor": f"data{i}"}]} for i, k in enumerate(_Q4_MTP)}
            (root / "shelf_quantization.json").write_text(json.dumps({"tensors": logical}))
            _write_safetensors_header(root / "model.safetensors", [f"data{i}" for i in range(len(logical))])
            self.assertTrue(server.checkpoint_has_embedded_mtp(root, cfg))
            _write_safetensors_header(root / "model.safetensors", ["data0"])
            self.assertFalse(server.checkpoint_has_embedded_mtp(root, cfg))

    def test_model_guards_and_limits(self):
        for cfg in ({"model_type": "qwen3_5"}, {"model_type": "other", "text_config": {
                "model_type": "qwen4_moe", "head_dim": 256}}):
            self.assertEqual(server.resolve_default_kv_cache_dtype(cfg, "auto"), ("bf16", True))
        self.assertEqual(server.resolve_default_kv_cache_dtype({}, "auto", is_hy4=True), ("octave", True))
        self.assertEqual(server.resolve_default_max_seq_len_target(
            {"model_type": "plamo3", "window_size": 1024}, "auto", is_plamo=True), (1024, True))
        yarn = {"text_config": {"max_position_embeddings": 16384, "rope_parameters": {
            "rope_type": "yarn", "original_max_position_embeddings": 8192, "factor": 2}}}
        self.assertEqual(server.resolve_default_max_seq_len_target(yarn, "auto"), (16384, True))
        self.assertEqual(server.resolve_default_max_seq_len_target(yarn, 123), (123, False))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"model_type": "qwen3_5", "text_config": {"head_dim": 256}}
            root = self._write_cfg(Path(tmp), "model", cfg)
            self._write_index(root, _Q35_MTP)
            for depth, on in ((None, False), (1, True), (2, False)):
                opts = SimpleNamespace(model_dir=root, loop_adapter="adapter", loop_depth=depth)
                self.assertEqual(server.resolve_default_mtp(opts, cfg), (on, True))
            for family in ("qwen3_5_moe", "qwen3_5"):
                for flag in ("--tp", "--ep"):
                    opts = server.parse_args(["--model-dir", str(root), flag, "2", "--device", "0,1"])
                    self.assertEqual(server.resolve_default_mtp(opts, {"model_type": family}), (False, True))
            _write_safetensors_header(root / "model-00001.safetensors", _Q35_MTP[:-1])
            self.assertFalse(server.checkpoint_has_embedded_mtp(root, cfg))
            self._write_index(root, _Q35_MTP)
            for attr in ("dump_logits", "dfly_dir", "mtp_dir"):
                opts = SimpleNamespace(model_dir=root, **{attr: "path"})
                self.assertEqual(server.resolve_default_mtp(opts, cfg), (False, True))
            (root / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe"}))
            opts = server.parse_args(["--model-dir", str(root), "--mtp", "--mtp-dir", tmp])
            self.assertIn("--mtp-dir", server.build_compute_argv(opts))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                server.parse_args(["--model-dir", str(root), "--no-mtp", "--mtp-dir", tmp])

    def test_serve_resolves_auto_meta_banner_and_vram_shrunk_context(self):
        captured = {}

        class FakeCompute:
            def __init__(self, *args, **kwargs):
                self.capabilities = SimpleNamespace(prefix_cache=True, max_seq_len=65536)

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
                raise Ready()

        def fake_create_app(service, compute, server_meta=None, *, api_key=None):
            captured["server_meta"] = dict(server_meta or {})
            return None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q4 = self._write_cfg(
                root, "qwen4",
                {
                    "model_type": "qwen4_moe",
                    "text_config": {
                        "model_type": "qwen4_moe_text",
                        "head_dim": 256,
                        "ple_layer_ids": [1], "hc_count": 2,
                        "max_position_embeddings": 1048576,
                        "mtp_num_hidden_layers": 1,
                        "vocab_size": 248320,
                    },
                },
            )
            self._write_index(q4, _Q4_MTP)
            opts = server.parse_args(["--model-dir", str(q4)])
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
            ):
                with contextlib.redirect_stderr(log):
                    try:
                        asyncio.run(server._serve(opts))
                    except Ready:
                        pass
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


if __name__ == "__main__":
    unittest.main()
