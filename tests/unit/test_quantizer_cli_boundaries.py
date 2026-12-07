import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

QUANT = Path(__file__).resolve().parents[2] / "tools/quantize"
sys.path.insert(0, str(QUANT))
with mock.patch.dict(sys.modules, {"embed_int8_w32": mock.Mock()}):
    import shelf_quantize as cli


class QuantizerCliBoundaries(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "model").mkdir()
        self.argv = ["shelf_quantize.py", "convert", "--model", str(root / "model"),
                     "--work", str(root / "work"), "--output", str(root / "out"), "--bpw", "4"]
        torch = mock.Mock()
        torch.cuda.device_count.return_value = 3
        self.enterContext(mock.patch.dict(sys.modules, {"torch": torch}))
        self.enterContext(mock.patch.object(cli, "resolve_backend", return_value="rocm"))
        self.verify = self.enterContext(mock.patch.object(cli, "verify_extension"))
        self.run_convert = self.enterContext(mock.patch.object(cli, "run"))

    def test_device_and_ratio_input_fails_before_extension_load(self):
        for flag, value in (("--devices", "0,00"), ("--devices", "０"),
                            ("--device-ratios", "1e309,1"), ("--device-ratios", "1,2,3")):
            with self.subTest(flag=flag, value=value):
                options = ["--devices", "2,0"] if flag == "--device-ratios" else []
                with mock.patch.object(sys, "argv", self.argv + options + [flag, value]), \
                     contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as ex:
                    cli.main()
                self.assertEqual(ex.exception.code, 2)
                self.assertIn(flag, err.getvalue())
        self.verify.assert_not_called()
        self.run_convert.assert_not_called()

    def test_invalid_projection_never_launches_conversion(self):
        for rules in (["gate=3", "gate=4"], ["attn_kvo=nan"], ["down=4.25"], ["unknown=4"]):
            with self.subTest(rules=rules):
                options = [arg for rule in rules for arg in ("--projection-bpw", rule)]
                with mock.patch.object(sys, "argv", self.argv + options), self.assertRaisesRegex(
                        ValueError, "射影レート"):
                    cli.main()
        self.run_convert.assert_not_called()


if __name__ == "__main__":
    unittest.main()
