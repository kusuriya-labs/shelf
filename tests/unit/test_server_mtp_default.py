import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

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
                i = argv.index("--mtp-drafts")
                self.assertEqual(argv[i + 1], "2")
                self.assertNotIn("--no-ngram", argv)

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


if __name__ == "__main__":
    unittest.main()
