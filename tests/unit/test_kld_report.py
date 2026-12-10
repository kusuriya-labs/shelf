import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/quality"))
from kld_vs_bf16 import result_metadata


class ReportTests(unittest.TestCase):
    def test_public_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "candidate"
            model.mkdir()
            inputs, vocab, bench = (root / name for name in ("inputs", "vocab", "bench"))
            config = model / "config.json"
            for path in (inputs, vocab, bench, config):
                path.write_bytes(path.name.encode())
            args = SimpleNamespace(name="test", data=root, model=model, bench=bench)
            with patch.dict(os.environ, {"PATH": os.environ.get("PATH", os.defpath),
                            "SHELF_API_KEY": "private-value",
                            "LD_LIBRARY_PATH": temp, "SHELF_EXL3_MUL24_FUSED_DECODE": "1",
                            "SHELF_EXL3_MUL24_PREFILL_AB": "private-value"}, clear=True):
                data = result_metadata(args, root / "results/reference", inputs, vocab)
            self.assertEqual(data["environment"], {"SHELF_EXL3_MUL24_FUSED_DECODE": "1"})
            self.assertNotIn(temp, json.dumps(data))
            self.assertNotIn("private-value", json.dumps(data))
            for key, path in [("corpus", inputs), ("vocab", vocab), ("executable", bench),
                              ("model_config", config)]:
                self.assertEqual(data[key + "_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
