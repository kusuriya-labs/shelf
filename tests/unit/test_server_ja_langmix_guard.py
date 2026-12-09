import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

path = Path(__file__).resolve().parents[2] / "src/apps/server/shelf_server.py"
spec = importlib.util.spec_from_file_location("shelf_server", path)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class ServerJaLangMixGuardTest(unittest.TestCase):
    def _prepare_opts(self, extra_argv):
        opts = server.parse_args(["--model-dir", "/model", *extra_argv])
        opts.compute = "/tmp/shelf-compute"
        if opts.max_seq_len is None:
            opts.max_seq_len = 8192
        if opts.max_num_batched_tokens is None:
            opts.max_num_batched_tokens = 2048
        return opts

    def test_default_omits_flag(self):
        opts = self._prepare_opts([])
        self.assertFalse(opts.ja_langmix_guard)
        self.assertIsNone(opts.logit_bias_file)
        argv = server.build_compute_argv(opts)
        self.assertNotIn("--ja-langmix-guard", argv)
        self.assertNotIn("--logit-bias-file", argv)

    def test_bias_file_validation(self):
        with TemporaryDirectory() as model_dir:
            bias = Path(model_dir) / "bias file"
            opts = self._prepare_opts(["--logit-bias-file", str(bias)])
            opts.model_dir = model_dir
            with self.assertRaisesRegex(SystemExit, "logit bias file"):
                server._validate_model_dirs(opts)
            bias.touch()
            with patch.object(server.os, "access", return_value=False):
                with self.assertRaisesRegex(SystemExit, "not readable"):
                    server._validate_model_dirs(opts)
            server._validate_model_dirs(opts)
            self.assertIn(str(bias.resolve()), server.build_compute_argv(opts))
            opts.logit_bias_file = ""
            with self.assertRaisesRegex(SystemExit, "non-empty path"):
                server._validate_model_dirs(opts)

    def test_opt_in_propagates_flag(self):
        opts = self._prepare_opts(["--ja-langmix-guard", "--logit-bias-file", "/tmp/bias.txt"])
        self.assertTrue(opts.ja_langmix_guard)
        self.assertEqual(opts.logit_bias_file, "/tmp/bias.txt")
        argv = server.build_compute_argv(opts)
        self.assertIn("--ja-langmix-guard", argv)
        idx = argv.index("--logit-bias-file")
        self.assertEqual(argv[idx + 1], "/tmp/bias.txt")


if __name__ == "__main__":
    unittest.main()
