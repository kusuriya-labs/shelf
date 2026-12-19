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

    def test_head_bits_invalid_values_fail_before_extension_load(self):
        for bad in ("0", "9", "15", "32", "-1"):
            with self.subTest(head_bits=bad):
                with mock.patch.object(sys, "argv", self.argv + ["--head-bits", bad]), \
                     self.assertRaisesRegex(ValueError, "--head-bits"):
                    cli.main()
        self.verify.assert_not_called()
        self.run_convert.assert_not_called()

    def test_incomplete_or_quantized_joint_head_rejected_before_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            args = ["shelf_quantize.py", "convert", "--model", str(model), "--bpw", "4",
                    "--work", str(root / "work"), "--output", str(root / "out")]
            (model / "joint_head.safetensors").touch()
            with mock.patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "両方必要"):
                cli.main()
            (model / "joint_head_config.json").touch()
            with mock.patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "--head-bits 16"):
                cli.main()
        self.verify.assert_not_called()
        self.run_convert.assert_not_called()

    def test_head_bits_hc_no_mixer_and_decision_head_packaging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, work_dir, out_dir = root / "m", root / "w", root / "o"
            for d in (model_dir, work_dir, out_dir):
                d.mkdir()
            (model_dir / "joint_head.safetensors").write_bytes(b"fake-weights")
            (model_dir / "joint_head_config.json").write_text('{"hidden_size": 2048}')
            (model_dir / "joint_schema_model.py").write_text("x = 1\n")
            recorded = []
            self.run_convert.side_effect = lambda *a, **kw: recorded.append([str(x) for x in a])
            hc_mock = mock.Mock()
            restore_mock = mock.Mock(return_value=[])
            with mock.patch.object(cli, "normalize_gdn_weights"), \
                 mock.patch.object(cli, "restore_bf16_lm_head", restore_mock), \
                 mock.patch.object(cli, "quantize_embed_dir"), \
                 mock.patch.object(cli, "has_qwen4_hc_tensors", return_value=True), \
                 mock.patch.object(cli, "quantize_qwen4_hc_dir", hc_mock), \
                 mock.patch.object(sys, "argv", [
                     "shelf_quantize.py", "convert",
                     "--model", str(model_dir), "--work", str(work_dir), "--output", str(out_dir),
                     "--bpw", "4",
                     "--head-bits", "16",
                     "--hc-quant", "int8_w32",
                     "--hc-quant-min-layer", "20",
                     "--hc-no-mixer",
                 ]):
                cli.main()
            cmd = recorded[0]
            self.assertIn("-hb", cmd)
            self.assertEqual(cmd[cmd.index("-hb") + 1], "16")
            stage = Path(recorded[-1][-1])
            self.assertEqual(stage.parent, out_dir.parent)
            self.assertNotEqual(stage, out_dir)
            restore_mock.assert_called_once_with(model_dir, stage, merged_adapter=False,
                                                 restore_head=True, restore_mixer=True)
            hc_mock.assert_called_once_with(
                stage, in_place=True, hc_quant_min_layer=20, include_mixer=False
            )
            for fname in ("joint_head.safetensors", "joint_head_config.json", "joint_schema_model.py"):
                self.assertTrue((out_dir / fname).is_file())
            self.assertEqual(
                (out_dir / "joint_head.safetensors").stat().st_ino,
                (model_dir / "joint_head.safetensors").stat().st_ino,
            )
            report = cli.json.loads((out_dir / "quantize_report.json").read_text())
            self.assertEqual(report["head_bits"], 16)
            self.assertFalse(report["hc_include_mixer"])
            self.assertEqual(
                report["decision_head_files"],
                ["joint_head.safetensors", "joint_head_config.json", "joint_schema_model.py"],
            )

    def test_default_flags_backward_compatible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, work_dir, out_dir = root / "m", root / "w", root / "o"
            for d in (model_dir, work_dir, out_dir):
                d.mkdir()
            recorded = []
            self.run_convert.side_effect = lambda *a, **kw: recorded.append([str(x) for x in a])
            hc_mock = mock.Mock()
            with mock.patch.object(cli, "normalize_gdn_weights"), \
                 mock.patch.object(cli, "quantize_embed_dir"), \
                 mock.patch.object(cli, "has_qwen4_hc_tensors", return_value=True), \
                 mock.patch.object(cli, "quantize_qwen4_hc_dir", hc_mock), \
                 mock.patch.object(sys, "argv", [
                     "shelf_quantize.py", "convert",
                     "--model", str(model_dir), "--work", str(work_dir), "--output", str(out_dir),
                     "--bpw", "4",
                     "--hc-quant", "int8_w32",
                 ]):
                cli.main()
            cmd = recorded[0]
            self.assertNotIn("-hb", cmd)
            hc_mock.assert_called_once_with(Path(recorded[-1][-1]), in_place=True, hc_quant_min_layer=20)
            report = cli.json.loads((out_dir / "quantize_report.json").read_text())
            self.assertIsNone(report["head_bits"])
            self.assertTrue(report["hc_include_mixer"])
            self.assertEqual(report["decision_head_files"], [])


class RestoreBf16LmHeadTests(unittest.TestCase):
    def test_restore_bf16_mixer_without_changing_head_or_mtp(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            suffix = "hyper_connection_mixer.input_mix_weight_down.weight"
            key = "model.language_model." + suffix
            src = torch.ones(2, 2, dtype=torch.bfloat16)
            save_file({key: src}, root / "model.safetensors")
            names = [key, "mtp." + suffix, "lm_head.weight"]
            save_file({k: torch.zeros(2, 2, dtype=torch.float16) for k in names}, out / "model.safetensors")
            restored = cli.restore_bf16_lm_head(root, out, restore_head=False, restore_mixer=True)
            self.assertEqual(restored, [key])
            actual = load_file(out / "model.safetensors")
            self.assertEqual(actual[key].dtype, torch.bfloat16)
            self.assertTrue(torch.equal(actual[key], src))
            for k in names[1:]:
                self.assertEqual(actual[k].dtype, torch.float16)

    def test_merged_adapter_lm_head_is_not_overwritten(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            save_file({"lm_head.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, root / "model.safetensors")
            merged = torch.ones(2, 2, dtype=torch.float16)
            save_file({"lm_head.weight": merged}, out / "model.safetensors")
            cli.restore_bf16_lm_head(root, out, merged_adapter=True)
            actual = load_file(out / "model.safetensors")["lm_head.weight"]
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(actual, merged.bfloat16()))

    def test_lm_head_index_rejects_outside_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.safetensors.index.json").write_text(
                '{"weight_map":{"lm_head.weight":"../sibling.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "shard"):
                cli._find_source_bf16_tensor(root, "lm_head.weight")

    def test_restore_bf16_lm_head_replaces_f16_from_source(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, out_dir = root / "src", root / "out"
            model_dir.mkdir()
            out_dir.mkdir()
            orig_bf16 = torch.tensor([[1.25, -2.5], [3.75, 0.5]], dtype=torch.bfloat16)
            save_file({"lm_head.weight": orig_bf16}, str(model_dir / "model.safetensors"))
            save_file(
                {
                    "lm_head.weight": torch.zeros((2, 2), dtype=torch.float16),
                    "other.weight": torch.ones((2, 2), dtype=torch.float16),
                },
                str(out_dir / "model-00001-of-00001.safetensors"),
            )
            (out_dir / "quantization_config.json").write_text(
                cli.json.dumps({
                    "tensor_storage": {
                        "lm_head": {
                            "stored_tensors": {
                                "lm_head.weight": {
                                    "shape": [2, 2],
                                    "n_bytes": 8,
                                    "dtype": "torch.float16",
                                }
                            }
                        }
                    }
                }),
                encoding="utf-8",
            )
            restored = cli.restore_bf16_lm_head(model_dir, out_dir)
            self.assertEqual(restored, ["lm_head.weight"])
            with safe_open(out_dir / "model-00001-of-00001.safetensors", framework="pt", device="cpu") as f:
                self.assertEqual(f.get_slice("lm_head.weight").get_dtype(), "BF16")
                self.assertTrue(torch.equal(f.get_tensor("lm_head.weight"), orig_bf16))
                self.assertEqual(f.get_slice("other.weight").get_dtype(), "F16")
            qc = cli.json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                qc["tensor_storage"]["lm_head"]["stored_tensors"]["lm_head.weight"]["dtype"],
                "torch.bfloat16",
            )


if __name__ == "__main__":
    unittest.main()
