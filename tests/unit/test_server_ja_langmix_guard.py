import importlib.util
from pathlib import Path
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
        argv = server.build_compute_argv(opts)
        self.assertNotIn("--ja-langmix-guard", argv)

    def test_opt_in_propagates_flag(self):
        opts = self._prepare_opts(["--ja-langmix-guard"])
        self.assertTrue(opts.ja_langmix_guard)
        argv = server.build_compute_argv(opts)
        self.assertIn("--ja-langmix-guard", argv)


if __name__ == "__main__":
    unittest.main()
