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
        torch.__version__ = "2.6.0"
        torch.version.cuda = None
        torch.version.hip = "7.0"
        torch.cuda.device_count.return_value = 3
        self.enterContext(mock.patch.dict(sys.modules, {"torch": torch}))
        self.enterContext(mock.patch.object(cli, "resolve_backend", return_value="rocm"))
        self.verify = self.enterContext(mock.patch.object(cli, "verify_extension", return_value={"ok": True}))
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
        for rules in (["gate=3", "gate=4"], ["attn_kvo=nan"], ["down=4.25"], ["unknown=4"],
                      ["shared_expert=5", "shared_expert=6"], ["attn_q=0"], ["attn=9"]):
            with self.subTest(rules=rules):
                options = [arg for rule in rules for arg in ("--projection-bpw", rule)]
                with mock.patch.object(sys, "argv", self.argv + options), self.assertRaisesRegex(
                        ValueError, "射影レート"):
                    cli.main()
        self.run_convert.assert_not_called()

    def test_new_projection_selectors_opt_out_and_reuse_forwarding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, work_dir, out_dir, reuse_dir = (
                root / "m", root / "w", root / "o", root / "reuse"
            )
            for d in (model_dir, work_dir, out_dir, reuse_dir):
                d.mkdir()
            recorded = []
            self.run_convert.side_effect = lambda *a, **kw: recorded.append([str(x) for x in a])
            with mock.patch.object(cli, "normalize_gdn_weights"), \
                 mock.patch.object(cli, "quantize_embed_dir"), \
                 mock.patch.object(cli, "has_qwen4_hc_tensors", return_value=False), \
                 mock.patch.object(sys, "argv", [
                     "shelf_quantize.py", "convert",
                     "--model", str(model_dir), "--work", str(work_dir), "--output", str(out_dir),
                     "--bpw", "4",
                     "--projection-bpw", "shared_expert=5",
                     "--projection-bpw", "attn_q=5",
                     "--projection-bpw", "attn=5",
                     "--projection-bpw", "attn_kvo=6",
                     "--no-min-attn-shared-5bit",
                     "--reuse-exl3", str(reuse_dir),
                 ]):
                cli.main()
            cmd = recorded[0]
            self.assertIn("--no-min-attn-shared-5bit", cmd)
            self.assertIn("--reuse-exl3", cmd)
            self.assertEqual(cmd[cmd.index("--reuse-exl3") + 1], str(reuse_dir))
            self.assertEqual(
                cli.json.loads(cmd[cmd.index("--projection-bpw") + 1]),
                {"shared_expert": 5.0, "attn_q": 5.0, "attn": 5.0, "attn_kvo": 6.0},
            )
            report = cli.json.loads((out_dir / "quantize_report.json").read_text())
            self.assertFalse(report["min_attn_shared_5bit"])
            self.assertEqual(report["reuse_exl3"], str(reuse_dir.resolve()))

    def test_reuse_exl3_invalid_boundaries_fail_before_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, work_dir, out_dir, reuse_dir = (
                root / "m", root / "w", root / "o", root / "reuse"
            )
            for d in (model_dir, work_dir, out_dir, reuse_dir):
                d.mkdir()
            base = ["shelf_quantize.py", "convert", "--model", str(model_dir),
                    "--work", str(work_dir), "--output", str(out_dir), "--bpw", "4"]
            (root / "alias").symlink_to(work_dir, target_is_directory=True)
            cases = [
                (["--reuse-exl3", str(root / "alias")], "重複・包含"),
                (["--reuse-exl3", str(root / "missing")], "存在しません"),
                (["--reuse-exl3", str(out_dir)], "重複・包含"),
                (["--reuse-exl3", str(work_dir)], "重複・包含"),
                (["--reuse-exl3", str(model_dir)], "重複・包含"),
                (["--reuse-exl3", str(reuse_dir), "--adapter", "dummy/adapter"], "同時指定できません"),
            ]
            for extra, msg in cases:
                with self.subTest(extra=extra), mock.patch.object(sys, "argv", base + extra), \
                     self.assertRaisesRegex(ValueError, msg):
                    cli.main()
            self.verify.assert_not_called()
            self.run_convert.assert_not_called()


if __name__ == "__main__":
    unittest.main()
