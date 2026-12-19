"""ROCm マルチGPU EXL3 量子化器の安定化修正と --resume 転送の単体テスト。"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[2]
EXL3_LIB = ROOT / "tools/quantize/exl3_int8/exllamav3/modules/quant/exl3_lib"
sys.path.insert(0, str(ROOT / "tools/quantize"))

import shelf_quantize


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_exl3_lib_modules():
    package = "_a706_exl3"
    root = ROOT / "tools/quantize/exl3_int8/exllamav3"
    for suffix, path in (
        ("", root),
        (".modules", root / "modules"),
        (".modules.quant", root / "modules/quant"),
        (".modules.quant.exl3_lib", EXL3_LIB),
        (".ext", root / "ext"),
        (".util", root / "util"),
    ):
        module = types.ModuleType(package + suffix)
        module.__path__ = [str(path)]
        sys.modules[package + suffix] = module

    ext = types.ModuleType(package + ".ext")
    ext.exllamav3_ext = types.SimpleNamespace(
        exl3_mul1_multiplier=lambda: 0x00DCD12D,
        quantize_tiles_scratch=lambda *args: (False, 1),
    )
    sys.modules[package + ".ext"] = ext
    sys.modules[package + ".util"].cuda_sync_active = lambda: None

    device_copy = types.ModuleType(package + ".util.device_copy")
    device_copy.to_device = lambda tensor, device: tensor.to(device)
    sys.modules[device_copy.__name__] = device_copy
    progress = types.ModuleType(package + ".util.progress")

    class ProgressBar:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def update(self, *args):
            pass

        def new_task(self, *args):
            pass

    progress.ProgressBar = ProgressBar
    sys.modules[progress.__name__] = progress
    memory = types.ModuleType(package + ".util.memory")
    memory.free_mem = lambda: None
    memory.list_gpu_tensors = lambda: []
    sys.modules[memory.__name__] = memory
    tensor = types.ModuleType(package + ".util.tensor")
    tensor.save_tensor_image = lambda *args, **kwargs: None
    sys.modules[tensor.__name__] = tensor
    _load_module_direct(package + ".util.hadamard", root / "util/hadamard.py")

    cholesky_mod = _load_module_direct(
        package + ".modules.quant.exl3_lib.cholesky_fp64", EXL3_LIB / "cholesky_fp64.py"
    )
    scale_refit = types.ModuleType(package + ".modules.quant.exl3_lib.scale_refit")
    scale_refit.refit_svh_from_regularized = lambda *args, **kwargs: None
    sys.modules[scale_refit.__name__] = scale_refit
    twosided = types.ModuleType(package + ".modules.quant.exl3_lib.twosided")
    twosided.TWOSIDED_TARGET_MODES = ("down", "dense_out", "down_and_dense_out", "all")
    twosided.ldlq_twosided = lambda *args, **kwargs: None
    twosided.prepare_twosided_output_factor = lambda *args, **kwargs: None
    sys.modules[twosided.__name__] = twosided
    qlib = _load_module_direct(
        package + ".modules.quant.exl3_lib.quantize", EXL3_LIB / "quantize.py"
    )
    return cholesky_mod, qlib


def _load_conversion_modules():
    package = "_a706_exl3"
    root = ROOT / "tools/quantize/exl3_int8/exllamav3"
    conversion = root / "conversion"
    for suffix, path in ((".conversion", conversion), (".loader", root / "loader")):
        module = types.ModuleType(package + suffix)
        module.__path__ = [str(path)]
        sys.modules[package + suffix] = module
    root_module = sys.modules[package]
    root_module.Config = type("Config", (), {})
    root_module.Model = type("Model", (), {})
    root_module.Tokenizer = type("Tokenizer", (), {})
    sys.modules[package + ".modules"].Module = type("Module", (), {})
    sys.modules[package + ".modules"].Linear = type("Linear", (), {})
    quant_package = sys.modules[package + ".modules.quant"]
    quant_package.LinearFP16 = type("LinearFP16", (), {})
    quant_package.LinearEXL3 = type("LinearEXL3", (), {})
    util = sys.modules[package + ".util"]
    util.Timer = type("Timer", (), {})
    util.human_time = lambda value: str(value)
    sys.modules[package + ".util.memory"].malloc_trim = lambda: None

    routing = types.ModuleType(package + ".modules.block_sparse_mlp_routing")
    routing.pool_sparse_down_hessians = lambda *args, **kwargs: None
    sys.modules[routing.__name__] = routing
    linear = types.ModuleType(package + ".modules.linear")
    linear.convert_exl3_group = lambda *args, **kwargs: None
    sys.modules[linear.__name__] = linear
    measures = types.ModuleType(package + ".util.measures")
    measures.cosine_error = lambda *args: 0.0
    measures.sqnr = lambda *args: 0.0
    sys.modules[measures.__name__] = measures
    calibration = types.ModuleType(package + ".conversion.calibration_data")
    calibration.PACK_MODES = ("concat", "single-doc")
    calibration.get_calibration_bundle = lambda *args, **kwargs: None
    calibration.get_default_calibration = lambda *args, **kwargs: None
    calibration.get_file_calibration = lambda *args, **kwargs: None
    sys.modules[calibration.__name__] = calibration
    compile_stub = types.ModuleType(package + ".conversion.compile")
    compile_stub.compile_model = lambda *args, **kwargs: None
    compile_stub.dsize = lambda value: 0
    sys.modules[compile_stub.__name__] = compile_stub
    allocation = types.ModuleType(package + ".conversion.allocation")
    allocation.QTarget = type("QTarget", (), {})
    allocation.allocate_expert_rates = lambda *args, **kwargs: None
    allocation.allocate_sensitivity_rates = lambda *args, **kwargs: None
    allocation.create_q_strategy = lambda *args, **kwargs: None
    allocation.create_q_strategy_from_recipe = lambda *args, **kwargs: None
    allocation.print_strategy = lambda *args, **kwargs: None
    sys.modules[allocation.__name__] = allocation
    sensitivity = types.ModuleType(package + ".conversion.sensitivity_alloc")
    sensitivity.load_sensitivity_file = lambda *args, **kwargs: {}
    sys.modules[sensitivity.__name__] = sensitivity
    twosided = sys.modules[package + ".modules.quant.exl3_lib.twosided"]
    twosided.load_h_out_for_linears = lambda *args, **kwargs: None

    from safetensors import safe_open
    from safetensors.torch import save_file
    tensors_alt = types.ModuleType(package + ".loader.safetensors_alt")
    tensors_alt.save_file = save_file
    tensors_alt.safe_open = safe_open
    sys.modules[tensors_alt.__name__] = tensors_alt
    low_disk = _load_module_direct(package + ".conversion.low_disk", conversion / "low_disk.py")
    convert_model = _load_module_direct(
        package + ".conversion.convert_model", conversion / "convert_model.py"
    )

    loader = types.ModuleType(package + ".loader.safetensors")
    loader.SafetensorsCollection = type("SafetensorsCollection", (), {})
    sys.modules[loader.__name__] = loader
    version = types.ModuleType(package + ".version")
    version.__version__ = "test"
    sys.modules[version.__name__] = version
    quant_config = types.ModuleType(package + ".conversion.quant_config")
    quant_config.update_config = lambda value: None
    quant_config.create_quantization_config_json = lambda *args, **kwargs: None
    sys.modules[quant_config.__name__] = quant_config
    compile_model = _load_module_direct(
        package + ".conversion.compile", conversion / "compile.py"
    )
    return convert_model, low_disk, compile_model


class TestRocmMultiGpuQuantizerStability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cholesky_fp64, cls.qlib = _load_exl3_lib_modules()
        cls.convert_model, cls.low_disk, cls.compile_model = _load_conversion_modules()
        cls.validator = _load_module_direct(
            "_a706_validate_exl3", ROOT / "tools/quantize/validate_exl3.py"
        )

    def test_cholesky_fp64_rejects_non_finite_gpu_and_falls_back_to_cpu(self):
        H = torch.eye(16, dtype=torch.float32) * 2.0
        real_cholesky_ex = torch.linalg.cholesky_ex
        calls = []

        def fake_cholesky_ex(mat, check_errors=False):
            calls.append(len(calls))
            if len(calls) == 1:
                bad = torch.full_like(mat, float("nan"))
                return bad, torch.tensor(0, dtype=torch.int32)
            return real_cholesky_ex(mat, check_errors=check_errors)

        with mock.patch.object(torch.linalg, "cholesky_ex", side_effect=fake_cholesky_ex), \
             mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True), \
             mock.patch.object(torch.version, "hip", None):
            L64, _, stats = self.cholesky_fp64.damped_cholesky_fp64(H, sigma_reg=0.025, max_retries=0)
        self.assertTrue(torch.isfinite(L64).all().item())
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(stats["retries"], 0)

    def test_regularize_raises_on_non_finite_weight(self):
        w = torch.randn(128, 128, dtype=torch.float32)
        w[0, 0] = float("nan")
        su = torch.ones((128, 1), dtype=torch.float32)
        sv = torch.ones((1, 128), dtype=torch.float32)
        qa = {"apply_out_scales": True, "key": "test.nan.weight"}
        with self.assertRaises(RuntimeError) as ctx:
            self.qlib.regularize(w, su, sv, qa, False, None, None, skip_g_scale=True)
        self.assertIn("Non-finite tensor detected in regularize()", str(ctx.exception))
        self.assertIn("test.nan.weight", str(ctx.exception))

    def test_quantize_tiles_multigpu_routes_to_sync_on_rocm(self):
        tiles = torch.zeros((32, 256), dtype=torch.float32)
        qa = {"devices": ["cuda:0", "cuda:1"]}
        sentinel = (torch.zeros_like(tiles), torch.zeros((32, 256), dtype=torch.int16))
        with mock.patch.object(torch.version, "hip", "7.2.0"), \
             mock.patch.object(self.qlib, "quantize_tiles_multigpu_sync", return_value=sentinel) as sync_fn:
            out = self.qlib.quantize_tiles_multigpu(tiles, qa)
        sync_fn.assert_called_once_with(tiles, qa)
        self.assertIs(out, sentinel)

    def test_weight_stager_disables_side_stream_on_rocm(self):
        with mock.patch.object(torch.version, "hip", "7.2.0"):
            stager = self.qlib._WeightStager(torch.device("cuda:1"))
        self.assertIsNone(stager.copy_stream)

    def test_solver_exception_still_synchronizes_with_lock_held(self):
        module = self.cholesky_fp64
        tensor = types.SimpleNamespace(is_cuda=True, device="cuda:1")
        events = []

        def sync(device):
            self.assertTrue(module._ROCSOLVER_LOCK.locked())
            events.append(device)
            raise RuntimeError("sync error")

        with mock.patch.object(torch.version, "hip", "test"), \
             mock.patch.object(torch.cuda, "device", return_value=nullcontext()) as select, \
             mock.patch.object(torch.cuda, "synchronize", side_effect=sync):
            with self.assertRaisesRegex(RuntimeError, "solver error") as exc:
                with module.solver_guard(tensor):
                    raise RuntimeError("solver error")
        select.assert_called_once_with("cuda:1")
        self.assertEqual(events, ["cuda:1"])
        self.assertIn("sync error", str(exc.exception.__notes__))
        self.assertFalse(module._ROCSOLVER_LOCK.locked())

    def test_sync_failure_does_not_skip_other_devices(self):
        failure = ValueError("quantization")
        with mock.patch.object(torch.cuda, "synchronize", side_effect=[RuntimeError("sync"), None]) as sync:
            self.qlib._drain_failed_devices([0, 1], failure)
        self.assertEqual(sync.call_args_list, [mock.call(0), mock.call(1)])
        self.assertIn("sync", str(failure.__notes__))

    def test_rocm_block_solve_syncs_inside_lock_and_rejects_non_finite(self):
        H = torch.eye(32, dtype=torch.float32) * 2.0
        events = []

        def fake_solve(diag, sub_col, **kwargs):
            events.append("solve")
            self.assertTrue(self.cholesky_fp64._ROCSOLVER_LOCK.locked())
            return torch.full_like(sub_col, 1.0)

        def fake_sync(device):
            events.append("sync")

        with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True), \
             mock.patch.object(torch.version, "hip", "test"), \
             mock.patch.object(torch.cuda, "device", return_value=nullcontext()), \
             mock.patch.object(torch.cuda, "synchronize", side_effect=fake_sync), \
             mock.patch.object(torch.linalg, "solve_triangular", side_effect=fake_solve):
            self.cholesky_fp64.block_ldl_fp64(H, b=16)
        solve_index = events.index("solve")
        self.assertIn("sync", events[solve_index + 1:])

        def non_finite_solve(diag, sub_col, **kwargs):
            return torch.full_like(sub_col, float("nan"))

        with mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True), \
             mock.patch.object(torch.version, "hip", "test"), \
             mock.patch.object(torch.cuda, "device", return_value=nullcontext()), \
             mock.patch.object(torch.cuda, "synchronize") as sync, \
             mock.patch.object(torch.linalg, "solve_triangular", side_effect=non_finite_solve):
            with self.assertRaisesRegex(torch.linalg.LinAlgError, "非有限値"):
                self.cholesky_fp64.block_ldl_fp64(H, b=16)
        sync.assert_called()

    def test_rocm_cholesky_inverse_syncs_inside_lock(self):
        L = torch.eye(4, dtype=torch.float64)
        H = L @ L.T
        events = []

        def fake_inverse(value, upper=False):
            events.append("inverse")
            self.assertTrue(self.cholesky_fp64._ROCSOLVER_LOCK.locked())
            return torch.eye(4, dtype=torch.float64)

        def fake_sync(device):
            events.append("sync")

        with mock.patch.object(self.cholesky_fp64, "damped_cholesky_fp64", return_value=(L, H, {})), \
             mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True), \
             mock.patch.object(torch.version, "hip", "test"), \
             mock.patch.object(torch.cuda, "device", return_value=nullcontext()), \
             mock.patch.object(torch.cuda, "synchronize", side_effect=fake_sync), \
             mock.patch.object(torch, "cholesky_inverse", side_effect=fake_inverse):
            inverse, _, _ = self.cholesky_fp64.hinv_onepass_fp64(H)
        self.assertTrue(torch.equal(inverse, torch.eye(4, dtype=torch.float64)))
        self.assertEqual(events, ["inverse", "sync"])

    def test_sync_multigpu_empty_input_and_empty_slices(self):
        empty = torch.empty((0, 256), dtype=torch.float32)
        with mock.patch.object(self.qlib, "quantize_tiles") as quantize:
            q_tiles, q_idx = self.qlib.quantize_tiles_multigpu_sync(
                empty, {"devices": ["cpu", "cpu"]}
            )
        self.assertEqual(q_tiles.shape, (0, 256))
        self.assertEqual(q_idx.shape, (0, 256))
        self.assertEqual(q_idx.dtype, torch.short)
        quantize.assert_not_called()

        tiles = torch.arange(32 * 256, dtype=torch.float32).reshape(32, 256)
        with mock.patch.object(self.qlib, "get_quant_stream", return_value="stream"), \
             mock.patch.object(torch.cuda, "device", side_effect=lambda device: nullcontext()), \
             mock.patch.object(torch.cuda, "stream", side_effect=lambda stream: nullcontext()), \
             mock.patch.object(torch.cuda, "synchronize"), \
             mock.patch.object(
                 self.qlib, "quantize_tiles",
                 side_effect=lambda value, args: (value.clone(), value.to(torch.short)),
             ) as quantize:
            q_tiles, q_idx = self.qlib.quantize_tiles_multigpu_sync(
                tiles, {"devices": ["cpu", "cpu", "cpu"], "device_ratios": [1, 0, 1]}
            )
        self.assertTrue(torch.equal(q_tiles, tiles))
        self.assertTrue(torch.equal(q_idx, tiles.short()))
        self.assertEqual(quantize.call_count, 2)

    def test_sync_multigpu_exception_drains_every_device(self):
        tiles = torch.ones((32, 256), dtype=torch.float32)
        calls = 0

        def fake_quantize(value, args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected quantization failure")
            return value.clone(), value.to(torch.short)

        with mock.patch.object(self.qlib, "get_quant_stream", return_value="stream"), \
             mock.patch.object(torch.cuda, "device", side_effect=lambda device: nullcontext()), \
             mock.patch.object(torch.cuda, "stream", side_effect=lambda stream: nullcontext()), \
             mock.patch.object(torch.cuda, "synchronize") as synchronize, \
             mock.patch.object(self.qlib, "quantize_tiles", side_effect=fake_quantize):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.qlib.quantize_tiles_multigpu_sync(
                    tiles, {"devices": ["cpu", "cpu"]}
                )
        synchronized = [call.args[0] for call in synchronize.call_args_list]
        self.assertIn("cpu", synchronized)
        self.assertGreaterEqual(synchronized.count("cpu"), 4)

    def test_atomic_checkpoint_writes_and_old_checkpoint_recovery(self):
        convert_model, low_disk, _ = self.convert_model, self.low_disk, self.compile_model
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            args = {"work_dir": temp}
            convert_model.save_dict("args.json", {"seed": 123}, args)
            self.assertEqual(json.loads((work / "args.json").read_text())["seed"], 123)
            convert_model.save_tensor({"x": torch.ones(2)}, "ckpt/state.safetensors", args)
            from safetensors.torch import load_file
            self.assertTrue(torch.equal(load_file(str(work / "ckpt/state.safetensors"))["x"], torch.ones(2)))
            self.assertEqual(list(work.rglob("*.tmp")), [])

            old = work / "ckpt_old"
            old.mkdir()
            convert_model.save_dict("ckpt_old/job.json", {"next_module_idx": 1}, args)
            for name in ("state", "original_input_ids"):
                convert_model.save_tensor(torch.ones(2), f"ckpt_old/{name}.safetensors", args)
            convert_model.save_dict("ckpt/job.json", {"next_module_idx": 2}, args)
            (work / "ckpt/original_input_ids.safetensors").write_bytes(b"truncated")
            (work / "ckpt_new").mkdir()
            (work / "ckpt_new" / "partial").write_text("partial")
            self.assertTrue(low_disk.recover_checkpoint(work))
            self.assertEqual(convert_model.load_dict("ckpt/job.json", args)["next_module_idx"], 1)
            self.assertFalse(old.exists())
            self.assertFalse((work / "ckpt_new").exists())

    def test_failed_checkpoint_promotion_restores_previous_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            args = {"work_dir": temp, "low_disk": True, "checkpoint_dtype": "bf16"}
            convert = self.convert_model
            mask = [torch.tensor([[1.0, 0.0]])]
            ids = [torch.tensor([[7, 9]])]
            state = [torch.ones(1, 2, 4)]
            def save(index):
                self.low_disk.save_checkpoint(
                    args, {"next_module_idx": index}, state, ids,
                    convert.save_dict, convert.save_tensor, token_masks=mask,
                )
            save(1)
            rename = Path.rename

            def fail_new(path, target):
                if path.name == "ckpt_new":
                    raise OSError("promotion failed")
                return rename(path, target)

            with mock.patch.object(Path, "rename", fail_new), self.assertRaisesRegex(OSError, "promotion"):
                save(2)
            self.assertEqual(convert.load_dict("ckpt/job.json", args)["next_module_idx"], 1)
            self.assertTrue(self.low_disk.checkpoint_complete(work / "ckpt"))
            (work / "ckpt/token_masks.safetensors").unlink()
            self.assertFalse(self.low_disk.checkpoint_complete(work / "ckpt"))
            self.assertTrue(self.low_disk.recover_checkpoint(work))
            self.assertEqual(convert.load_dict("ckpt/job.json", args)["next_module_idx"], 2)

    def test_checkpoint_settings_and_seed_survive_multiple_restarts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            work = root / "work"
            convert = self.convert_model

            def prepare(*flags):
                args = convert.parser.parse_args(["-w", str(work), *flags])
                effective, job, ok, error = convert.prepare(args)
                self.assertTrue(ok, error)
                return effective, job

            args, job = prepare("-i", str(root / "model"), "-o", str(root / "out"),
                                "-b", "4", "--seed", "9007199254740993", "--low-disk",
                                "--projection-bpw", '{"gate": 4}', "--devices", "0,1")
            self.assertTrue(args["svh_refit"])
            self.assertEqual(args["cholesky_precision"], "fp64")
            job.update(next_module_idx=2, bad_rows=[1], timed_blocks=3, eta_window=[2.5])
            self.low_disk.save_checkpoint(args, job, [torch.ones(1, 2, 4)], [torch.tensor([[1, 2]])],
                                          convert.save_dict, convert.save_tensor)
            with mock.patch.dict(os.environ, {"SHELF_QUANTIZE_SEED": "42"}):
                for devices in ("0", "0,1"):
                    effective, progress = prepare("--resume", "--devices", devices)
                    self.assertEqual(effective["seed"], 9007199254740993)
                    self.assertEqual(effective["devices"], devices)
                    self.assertEqual(json.loads(effective["projection_bpw"]), {"gate": 4})
                    for key, value in job.items():
                        self.assertEqual(progress[key], value)
            path = work / "args.json"
            saved = json.loads(path.read_text())
            saved["mtp_bits"] = 6
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "チェックポイントと量子化設定"):
                prepare("--resume")

    def test_wrapper_restart_after_validation_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            work, output, model = (root / name for name in ("work", "output", "model"))
            model.mkdir()
            output.mkdir()
            (output / "model.safetensors").write_bytes(b"previous")
            (model / "config.json").write_text(json.dumps({"model_type": "mistral5"}))
            calls = []
            convert = self.convert_model

            def run(*cmd, env=None):
                if env is None:
                    if len(calls) == 1:
                        raise RuntimeError("validation failed")
                    return
                with mock.patch.dict(os.environ, env):
                    opts = convert.parser.parse_args([str(x) for x in cmd[2:]])
                    effective, job, ok, error = convert.prepare(opts)
                self.assertTrue(ok, error)
                self.assertEqual(effective["head_bits"], 16)
                self.assertEqual(effective["seed"], 17)
                self.assertEqual(json.loads(effective["projection_bpw"]), {"gate": 4})
                calls.append(job["settings_sha256"])
                (Path(effective["out_dir"]) / "model.safetensors").write_bytes(b"new")

            base = ["shelf_quantize.py", "convert", "--work", str(work)]
            initial = base + ["--output", str(output), "--model", str(model), "--bpw", "3.25",
                              "--low-disk", "--projection-bpw", "gate=4", "--seed", "17"]
            with mock.patch.object(shelf_quantize, "run", side_effect=run), \
                 mock.patch.object(shelf_quantize, "resolve_backend", return_value="rocm"), \
                 mock.patch.object(shelf_quantize, "verify_extension", return_value={}), \
                 mock.patch.object(shelf_quantize, "normalize_gdn_weights"), \
                 mock.patch.object(shelf_quantize, "restore_mistral5_bf16_protected"), \
                 mock.patch.object(shelf_quantize, "inherit_mistral5_artifacts", return_value={}), \
                 mock.patch.object(shelf_quantize, "quantize_embed_dir"), \
                 mock.patch.object(shelf_quantize, "quantize_lm_head_dir"), \
                 mock.patch("torch.cuda.device_count", return_value=2):
                with mock.patch.object(sys, "argv", initial), self.assertRaisesRegex(RuntimeError, "validation failed"):
                    shelf_quantize.main()
                self.assertTrue((work / "ckpt/job.json").is_file())
                self.assertEqual((output / "model.safetensors").read_bytes(), b"previous")
                with mock.patch.object(sys, "argv", base + ["--resume", "--devices", "1"]):
                    shelf_quantize.main()
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            self.assertFalse((work / "ckpt").exists())
            self.assertEqual((output / "model.safetensors").read_bytes(), b"new")
            report = json.loads((output / "quantize_report.json").read_text())
            self.assertEqual(report["lm_head_quant"], "int8_w32")
            self.assertEqual(report["checkpoint_dtype"], "bf16")
            self.assertEqual(report["devices"], [1])

    def test_validator_rejects_incomplete_or_quantized_vision(self):
        validate = self.validator._validate_mistral5_vision
        config = {"model_type": "mistral5", "mistral5_params": {"vision_encoder": {"num_hidden_layers": 1}}}
        with self.assertRaisesRegex(ValueError, "Vision"):
            validate(config, {})
        with self.assertRaisesRegex(ValueError, "BF16"):
            validate({"model_type": "mistral5"}, {"vision_encoder.patch_conv.weight": ("F16",)})

    def test_compile_cleanup_removes_only_stale_model_shards(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "out"
            out.mkdir()
            for name in (
                "model.safetensors", "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors", "joint_head.safetensors",
                "decision_rows.safetensors", "model_notes.safetensors",
                "model-00001-of-00007.int8_w32.safetensors",
                "model-00001-of-00007.int8_w32_2.safetensors",
            ):
                (out / name).write_bytes(b"shard")
            (out / "model.safetensors.index.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "abort"):
                with self.low_disk.staged_output(out) as stage:
                    (stage / "model.safetensors").write_bytes(b"partial")
                    raise RuntimeError("abort")
            self.assertEqual((out / "model.safetensors").read_bytes(), b"shard")
            self.assertTrue((out / "model.safetensors.index.json").exists())
            with self.low_disk.staged_output(out) as stage:
                for name in ("model.safetensors", "joint_head.safetensors", "decision_rows.safetensors"):
                    (stage / name).write_bytes(b"new")
            self.assertEqual((out / "model.safetensors").read_bytes(), b"new")
            self.assertTrue((out / "model_notes.safetensors").exists())
            self.assertFalse(list(out.glob("*.int8_w32*.safetensors")))
            self.assertTrue((out / "model.safetensors").exists())
            self.assertFalse((out / "model-00001-of-00002.safetensors").exists())
            self.assertFalse((out / "model-00002-of-00002.safetensors").exists())
            self.assertFalse((out / "model.safetensors.index.json").exists())
            self.assertTrue((out / "joint_head.safetensors").exists())
            self.assertTrue((out / "decision_rows.safetensors").exists())

    def test_validator_warns_about_orphaned_shard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "exl3"}}))
            items = {
                "x.trellis": ("I16", [8, 8, 16], bytes(2048)),
                "x.suh": ("F16", [128], bytes(256)),
                "x.svh": ("F16", [128], bytes(256)),
                "x.mul1": ("I32", [], struct.pack("<I", self.validator.MUL24)),
            }
            header, data = {}, bytearray()
            for name, (dtype, shape, value) in items.items():
                header[name] = {
                    "dtype": dtype, "shape": shape,
                    "data_offsets": [len(data), len(data) + len(value)],
                }
                data.extend(value)
            raw = json.dumps(header).encode()
            (root / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + data)
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {name: "model.safetensors" for name in items}
            }))
            empty_header = json.dumps({}).encode()
            (root / "model-00002-of-00002.safetensors").write_bytes(
                struct.pack("<Q", len(empty_header)) + empty_header
            )
            with mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                self.assertEqual(self.validator.validate(root), 1)
            self.assertIn("孤立シャード", stderr.getvalue())
            (root / "model-00002-of-00002.safetensors").rename(root / "model-00001-of-00007.int8_w32_2.safetensors")
            with self.assertRaisesRegex(ValueError, "INT8"):
                self.validator.validate(root)

    def test_low_level_resume_inherits_seed_devices_and_rejects_mismatch(self):
        convert_model = self.convert_model
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model, out, work = (root / name for name in ("model", "out", "work"))
            for directory in (model, out, work):
                directory.mkdir()
            (work / "ckpt").mkdir()
            (work / "ckpt/job.json").write_text(json.dumps({"next_module_idx": 0, "q_strategy": None}))
            recipe = root / "recipe.yaml"
            recipe.write_text("tensors:\n  x: 4\ntarget_bpw: 4\n")
            saved = {
                "in_dir": str(model), "out_dir": str(out), "work_dir": str(work),
                "bits": 4.0, "head_bits": 6, "devices": "0,1", "device_ratios": "1,1",
                "seed": 123, "cholesky_precision": "fp32", "svh_refit": False,
                "sigma_reg": 0.01, "codebook": "mul1", "recipe": str(recipe),
                "recipe_strategy": {"x": 4}, "checkpoint_interval": 120,
            }
            (work / "args.json").write_text(json.dumps(saved))
            args = convert_model.parser.parse_args(["--resume", "-w", str(work)])
            effective, _, ok, error = convert_model.prepare(args)
            self.assertTrue(ok, error)
            self.assertEqual(effective["seed"], 123)
            self.assertEqual(effective["devices"], "0,1")
            self.assertEqual(effective["cholesky_precision"], "fp32")
            self.assertFalse(effective["svh_refit"])
            self.assertEqual(json.loads((work / "args.json").read_text())["seed"], 123)
            self.assertEqual(
                convert_model.rotation_seed("x", "output", 123),
                convert_model.rotation_seed("x", "output", 123),
            )
            quant_args = {
                "seed": 123, "sigma_reg": 0.01, "cholesky_precision": "fp32",
                "svh_refit": False, "rowblk_mixed": False, "apply_out_scales": True,
                "work_dir": str(work), "codebook": "mul1", "int8_grid": False,
                "share_input_su": False,
            }
            with mock.patch.dict(os.environ, {"SHELF_QUANTIZE_SEED": "999"}):
                made = convert_model.make_quant_args(quant_args, 0, 4, ["cpu"], key="x")
            self.assertEqual(made["seed"], convert_model.rotation_seed("x", "output", 123))
            self.assertNotEqual(made["seed"], convert_model.rotation_seed("x", "output", 999))

            args = convert_model.parser.parse_args([
                "--resume", "-w", str(work), "--devices", "0",
            ])
            effective, _, ok, error = convert_model.prepare(args)
            self.assertTrue(ok, error)
            self.assertEqual(effective["devices"], "0")
            self.assertEqual(effective["device_ratios"], "")

            recipe.write_text("tensors:\n  x: 5\ntarget_bpw: 5\n")
            before = (work / "args.json").read_bytes()
            for extra in (["--seed", "0"], ["--bits", "5"], ["--recipe", str(recipe) + ".other"],
                          ["--recipe", str(recipe)], ["--mtp_bits", "6"], ["--vision_bits", "8"],
                          ["--override_anyway", "-b", "5"], ["--cal_rows", "0"], ["-cd", "other"],
                          ["-hb", "16"], ["-i", str(root / "different")]):
                with self.subTest(extra=extra):
                    if extra[0] == "--recipe":
                        Path(extra[1]).write_text("tensors:\n  x: 5\ntarget_bpw: 5\n")
                    args = convert_model.parser.parse_args(["--resume", "-w", str(work)] + extra)
                    with self.assertRaises(ValueError):
                        convert_model.prepare(args)
                    self.assertEqual((work / "args.json").read_bytes(), before)

    def _run_wrapper_resume(self, extra=()):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model, out, work = (root / name for name in ("model", "out", "work"))
            for directory in (model, out, work):
                directory.mkdir()
            (model / "config.json").write_text("{}")
            saved = {
                "in_dir": str(model), "out_dir": str(out), "work_dir": str(work),
                "bits": 3.5, "head_bits": 6, "devices": "0,1", "device_ratios": "1,1",
                "seed": 123, "cholesky_precision": "fp32", "svh_refit": False,
                "sigma_reg": 0.01, "codebook": "mul1",
            }
            (work / "args.json").write_text(json.dumps(saved))
            metadata = {
                "head_bits": 6, "lm_head_quant": "exl3", "embed_quant": "bf16",
                "hc_quant": "bf16", "hc_quant_min_layer": 20, "hc_no_mixer": False,
                "threads": 3, "seed": 123, "sigma_reg": 0.01,
                "ple_q8": False, "ngram": "none", "ngram_model_family": "auto",
                "cholesky_precision": "fp32", "svh_refit": False,
            }
            (work / shelf_quantize._RESUME_METADATA_NAME).write_text(json.dumps(metadata))
            (work / "ckpt").mkdir()
            (work / "ckpt/job.json").write_text(json.dumps({"next_module_idx": 0}))
            commands = []

            def fake_run(*cmd, env=None):
                argv = [str(value) for value in cmd]
                commands.append((argv, dict(env or {})))
                if env is not None:
                    with mock.patch.dict(os.environ, env):
                        parsed = self.convert_model.parser.parse_args(argv[2:])
                        effective, _, ok, error = self.convert_model.prepare(parsed)
                        self.assertTrue(ok, error)
                        self.assertEqual(effective["out_dir"], env["SHELF_QUANTIZE_STAGE"])

            def fake_resolve_devices(devices, ratios, count):
                device_list = [int(value) for value in str(devices).split(",") if value]
                ratio_list = [float(value) for value in str(ratios).split(",")] if ratios else None
                return device_list, ratio_list

            with mock.patch.object(sys, "argv", [
                "shelf_quantize.py", "convert", "--resume", "--work", str(work), *extra,
            ]), \
                 mock.patch.object(shelf_quantize, "resolve_backend", return_value="cuda"), \
                 mock.patch.object(shelf_quantize, "verify_extension", return_value={}), \
                 mock.patch.object(shelf_quantize, "resolve_devices", side_effect=fake_resolve_devices), \
                 mock.patch.object(shelf_quantize, "run", side_effect=fake_run), \
                 mock.patch.object(shelf_quantize, "normalize_gdn_weights"), \
                 mock.patch.object(shelf_quantize, "quantize_embed_dir"), \
                 mock.patch.object(shelf_quantize, "quantize_lm_head_dir"), \
                 mock.patch.object(shelf_quantize.subprocess, "check_output", return_value="commit\n"), \
                 mock.patch("torch.cuda.device_count", return_value=2):
                shelf_quantize.main()
            report = json.loads((out / "quantize_report.json").read_text())
            saved_after = json.loads((work / "args.json").read_text())
            return report, commands, saved_after

    def test_wrapper_resume_inherits_nondefault_settings_and_report(self):
        report, commands, saved = self._run_wrapper_resume()
        self.assertEqual(report["bpw"], 3.5)
        self.assertEqual(report["devices"], [0, 1])
        self.assertEqual(report["seed"], 123)
        self.assertEqual(report["sigma_reg"], 0.01)
        self.assertEqual(report["cholesky_precision"], "fp32")
        self.assertFalse(report["svh_refit"])
        self.assertEqual(report["lm_head_quant"], "exl3")
        self.assertEqual(report["embed_quant"], "bf16")
        convert_cmd, env = commands[0]
        self.assertIn("--resume", convert_cmd)
        self.assertIsInstance(saved["projection_bpw"], str)
        self.assertEqual(json.loads(saved["projection_bpw"]), {})
        self.assertIn("--seed", convert_cmd)
        self.assertEqual(convert_cmd[convert_cmd.index("--seed") + 1], "123")
        self.assertEqual(env["SHELF_QUANTIZE_SEED"], "123")
        self.assertIn("--no-svh-refit", convert_cmd)
        self.assertIn("--cholesky-precision", convert_cmd)
        self.assertEqual(saved["seed"], 123)

    def test_wrapper_resume_rejects_seed_and_bpw_mismatch(self):
        for extra in (["--seed", "0"], ["--bpw", "4"], ["--seed=124"], ["--head-bits", "8"],
                      ["--no-checkpoint"], ["--svh-refit"], ["--embed-quant", "int8_w32"]):
            with self.subTest(extra=extra):
                with self.assertRaises(ValueError):
                    self._run_wrapper_resume(extra)

    def test_wrapper_resume_persists_safe_device_override(self):
        report, commands, saved = self._run_wrapper_resume(("--devices", "0"))
        self.assertEqual(report["devices"], [0])
        self.assertIsNone(report["device_ratios"])
        self.assertEqual(saved["devices"], "0")
        self.assertEqual(saved["device_ratios"], "")
        convert_cmd = commands[0][0]
        self.assertEqual(convert_cmd[convert_cmd.index("--devices") + 1], "0")
        self.assertNotIn("--device-ratios", convert_cmd)


if __name__ == "__main__":
    unittest.main()
