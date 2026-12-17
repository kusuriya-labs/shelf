import asyncio
import contextlib
import importlib.util
import io
import json
import os
import subprocess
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


_MTP_COMMON = [
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    *(f"mtp.layers.0.self_attn.{p}_proj.weight" for p in ("q", "k", "v", "o")),
]
_Q4_MTP = ["mtp.fc_hidden.trellis", "mtp.fc_embedding.trellis", *_MTP_COMMON]


def _write_safetensors_header(file_path: Path, keys: list[str]) -> None:
    header = {k: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]} for k in keys}
    raw = json.dumps(header).encode("utf-8")
    file_path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00\x00")


def _qwen4_35b_config(*, quant_method: str | None = "exl3") -> dict:
    cfg = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "head_dim": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "num_experts": 256,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "ple_layer_ids": [1],
            "hc_count": 2,
            "max_position_embeddings": 1048576,
            "mtp_num_hidden_layers": 1,
            "vocab_size": 248320,
        },
    }
    if quant_method is not None:
        cfg["quantization_config"] = {"quant_method": quant_method}
    return cfg


def _flash_next_config(*, quant_method: str | None = "exl3") -> dict:
    cfg = {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "head_dim": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "num_experts": 512,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "ple_layer_ids": [1],
            "hc_count": 2,
            "max_position_embeddings": 1048576,
            "mtp_num_hidden_layers": 1,
            "vocab_size": 248320,
        },
    }
    if quant_method is not None:
        cfg["quantization_config"] = {"quant_method": quant_method}
    return cfg


def _qwen38_27b_config(*, quant_method: str | None = "exl3", intermediate_size: int = 17408) -> dict:
    cfg = {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "head_dim": 256,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "intermediate_size": intermediate_size,
            "max_position_embeddings": 262144,
        },
    }
    if quant_method is not None:
        cfg["quantization_config"] = {"quant_method": quant_method}
    return cfg


def _qwen36_moe_config(*, quant_method: str | None = "exl3", moe_inter: int = 512) -> dict:
    cfg = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "head_dim": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "num_experts": 256,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": 512,
        },
    }
    if quant_method is not None:
        cfg["quantization_config"] = {"quant_method": quant_method}
    return cfg


def _value_of(argv: list[str], flag: str) -> str | None:
    if flag not in argv:
        return None
    idx = argv.index(flag)
    return argv[idx + 1] if idx + 1 < len(argv) else None


class ServerAutoTpDefaultTest(unittest.TestCase):
    def setUp(self):
        self.compute = os.environ.get("SHELF_COMPUTE", str(path.parents[3] / "build/shelf-compute"))
        env = patch.dict(os.environ, SHELF_COMPUTE=self.compute)
        env.start()
        self.addCleanup(env.stop)

    def _write_dir(self, root: Path, name: str, cfg: dict, manifest: dict | None = None) -> Path:
        mdir = root / name
        mdir.mkdir(parents=True, exist_ok=True)
        text = cfg.get("text_config")
        if text:
            defaults = dict(hidden_size=2048, num_hidden_layers=4, linear_key_head_dim=128,
                            linear_value_head_dim=128, linear_conv_kernel_dim=4, vocab_size=248320,
                            rms_norm_eps=1e-6, max_position_embeddings=262144,
                            layer_types=["linear_attention"] * 3 + ["full_attention"])
            if "num_experts" in text:
                defaults.update(num_experts_per_tok=8)
            if "ple_layer_ids" in text:
                defaults.update(hc_lowrank=64, ple_embed_dim=384, ngram_size=4, heads_per_ngram=2,
                                ngram_vocab_size_base=1024, split_ngram_parts=1, eos_token_id=248044,
                                indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=64,
                                indexer_budget=512, indexer_compress_ratio=16)
            cfg["text_config"] = {**defaults, **text}
        qc = cfg.get("quantization_config", {})
        if qc.get("quant_method") == "fp8":
            qc["weight_block_size"] = [128, 128]
        if qc.get("quant_method") == "quark":
            qc["global_quant_config"] = {"weight": {
                "dtype": "fp4", "qscheme": "per_group", "group_size": 32, "scale_format": "e8m0",
            }}
        (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        if manifest is not None:
            (mdir / "shelf_quantization.json").write_text(json.dumps(manifest), encoding="utf-8")
        return mdir

    def _expect_parse_error(self, args: list[str], expected_substr: str) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            server.parse_args(args)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn(expected_substr, err.getvalue())

    def test_qwen4_35b_exl3_and_fp8_auto_parallel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q4 = self._write_dir(root, "q4_exl3", _qwen4_35b_config(quant_method="exl3"))

            o1 = server.parse_args(["--model-dir", str(q4)])
            self.assertEqual((o1.tensor_parallel, o1.expert_parallel, o1.backbone_tp), (1, 1, 0))
            self.assertFalse(o1._parallel_auto)

            o2 = server.parse_args(["--model-dir", str(q4), "--device", "0,1"])
            self.assertEqual((o2.tensor_parallel, o2.expert_parallel, o2.backbone_tp), (2, 1, 0))
            self.assertTrue(o2._parallel_auto)
            o2.compute = "shelf-compute"
            argv2 = server.build_compute_argv(o2)
            self.assertEqual(_value_of(argv2, "--tensor-parallel"), "2")
            self.assertIsNone(_value_of(argv2, "--expert-parallel"))
            self.assertIsNone(_value_of(argv2, "--backbone-tp"))

            o4 = server.parse_args(["--model-dir", str(q4), "--device", "0,1,2,3"])
            self.assertEqual((o4.tensor_parallel, o4.expert_parallel, o4.backbone_tp), (4, 1, 0))
            self.assertTrue(o4._parallel_auto)
            o4.compute = "shelf-compute"
            self.assertEqual(_value_of(server.build_compute_argv(o4), "--tensor-parallel"), "4")

            self._expect_parse_error(["--model-dir", str(q4), "--device", "0,1,2"], "requires 2 or 4 GPUs")

            q4_fp8 = self._write_dir(root, "q4_fp8", _qwen4_35b_config(quant_method="fp8"))
            fp8_2 = server.parse_args(["--model-dir", str(q4_fp8), "--device", "0,1"])
            self.assertEqual((fp8_2.tensor_parallel, fp8_2.expert_parallel, fp8_2.backbone_tp), (2, 1, 0))
            self.assertTrue(fp8_2._parallel_auto)
            fp8_4 = server.parse_args(["--model-dir", str(q4_fp8), "--device", "0,1,2,3"])
            self.assertEqual((fp8_4.tensor_parallel, fp8_4.expert_parallel, fp8_4.backbone_tp), (1, 4, 0))
            self.assertTrue(fp8_4._parallel_auto)

    def test_flash_next_exl3_2g_ep2_bbtp2_and_4g_tp4_and_mxfp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fn_exl3 = self._write_dir(root, "fn_exl3", _flash_next_config(quant_method="exl3"))
            gate = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
            base = {"format": "shelf-fpx-safetensors", "aliases": {gate: "expert"}}
            v4 = {
                "domain": "weight", "logical_shape": [640, 2048],
                "quant": {"encoding": "exl3_trellis"},
                "layout": {"layout_id": "exl3_trellis_v1", "physical_shape": [128, 40, 64]},
                "payloads": [
                    {"role": role, "tensor": role, "dtype": dtype, "shape": shape, "crc32": "00000000"}
                    for role, dtype, shape in (("codes", "U8", [128, 40, 64]), ("suh", "FP16", [2048]),
                                               ("svh", "FP16", [640]), ("marker", "I32", []))
                ],
            }
            fn_manifest_v3 = self._write_dir(
                root,
                "fn_v3",
                _flash_next_config(quant_method=None),
                manifest={**base, "format_version": 3,
                          "tensors": {"expert": {"encoding": "exl3_trellis_mul24_int8"}}},
            )
            fn_manifest_v4 = self._write_dir(
                root,
                "fn_v4",
                _flash_next_config(quant_method=None),
                manifest={**base, "format_version": 4, "tensors": {"expert": v4}},
            )
            for mdir in (fn_exl3, fn_manifest_v3, fn_manifest_v4):
                o2 = server.parse_args(["--model-dir", str(mdir), "--device", "0,1"])
                self.assertEqual((o2.tensor_parallel, o2.expert_parallel, o2.backbone_tp), (1, 2, 2))
                self.assertTrue(o2._parallel_auto)
                o2.compute = "shelf-compute"
                argv2 = server.build_compute_argv(o2)
                self.assertIsNone(_value_of(argv2, "--tensor-parallel"))
                self.assertEqual(_value_of(argv2, "--expert-parallel"), "2")
                self.assertEqual(_value_of(argv2, "--backbone-tp"), "2")

                o4 = server.parse_args(["--model-dir", str(mdir), "--device", "0,1,2,3"])
                self.assertEqual((o4.tensor_parallel, o4.expert_parallel, o4.backbone_tp), (4, 1, 0))
                self.assertTrue(o4._parallel_auto)
                o4.compute = "shelf-compute"
                argv4 = server.build_compute_argv(o4)
                self.assertEqual(_value_of(argv4, "--tensor-parallel"), "4")
                self.assertIsNone(_value_of(argv4, "--expert-parallel"))
                self.assertIsNone(_value_of(argv4, "--backbone-tp"))

                self._expect_parse_error(["--model-dir", str(mdir), "--device", "0,1,2"], "requires 2 or 4 GPUs")

            fn_mxfp4 = self._write_dir(root, "fn_mxfp4", _flash_next_config(quant_method="quark"))
            m2 = server.parse_args(["--model-dir", str(fn_mxfp4), "--device", "0,1"])
            self.assertEqual((m2.tensor_parallel, m2.expert_parallel, m2.backbone_tp), (2, 1, 0))
            m4 = server.parse_args(["--model-dir", str(fn_mxfp4), "--device", "0,1,2,3"])
            self.assertEqual((m4.tensor_parallel, m4.expert_parallel, m4.backbone_tp), (1, 4, 2))
            bf16 = self._write_dir(root, "fn_bf16", _flash_next_config(quant_method=None))
            self._expect_parse_error(["--model-dir", str(bf16), "--device", "0,1"], "routed experts")
            bad = self._write_dir(root, "bad", _flash_next_config(), manifest={"tensors": {}})
            self._expect_parse_error(["--model-dir", str(bad), "--device", "0,1"], "format_version")

    def test_hy4_flash_auto_parallel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hy4 = self._write_dir(root, "hy4", {"model_type": "hy_v4_flash"})

            def args(devices, groups):
                owners = root / f"owners-{groups}.json"
                owners.write_text(json.dumps([[i % groups for i in range(512)]] * 41))
                return ["--model-dir", str(hy4), "--placement", str(owners), "--device", devices]

            for devices, groups, tp, ep in (("0,1,2,3", 4, 4, 1), (" 1 , 00 ", 1, 2, 1),
                                            ("0,1", 2, 1, 2), ("0,1,2", 3, 1, 3)):
                opts = server.parse_args(args(devices, groups))
                self.assertEqual((opts.tensor_parallel, opts.expert_parallel, opts.backbone_tp), (tp, ep, 0))
                self.assertTrue(opts._parallel_auto)
                opts.compute = self.compute
                argv = server.build_compute_argv(opts)
                self.assertEqual(_value_of(argv, "--tensor-parallel"), str(tp) if tp > 1 else None)
                self.assertEqual(_value_of(argv, "--expert-parallel"), str(ep))
                result = subprocess.run([*argv, "--resolve-parallel"], capture_output=True, text=True, check=True)
                self.assertEqual(json.loads(result.stdout), dict(tensor_parallel=tp, expert_parallel=ep, backbone_tp=0))
                self.assertNotIn("AUTO_PARALLEL", result.stderr)

            for devices in ("0,1", "0,1,2", "0,1,2,3"):
                self._expect_parse_error(["--model-dir", str(hy4), "--device", devices], "--placement")
            self._expect_parse_error(args("0,1,2,3,4", 4), "1〜4 台")
            self._expect_parse_error(args("0,1,2", 4), "owner")
            invalid = args("0,1", 1)
            Path(invalid[3]).write_text(json.dumps([[2**32] * 512] * 41))
            self._expect_parse_error(invalid, "rank")
            invalid = args("0,1", 1)
            Path(invalid[3]).write_text(json.dumps([[]] * 41))
            self._expect_parse_error(invalid, "expert")
            self._expect_parse_error(args("0,1", 1) + ["--max-concurrent-requests", "17"], "1〜16")
            explicit = server.parse_args(args("0,1,2,3", 2) + ["--tp", "2", "--ep", "2"])
            self.assertFalse(explicit._parallel_auto)
            self.assertEqual((explicit.tensor_parallel, explicit.expert_parallel), (2, 2))

    def test_qwen35_dense_moe_and_single_gpu_only_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dense = self._write_dir(root, "q38_27b", _qwen38_27b_config(quant_method="exl3"))
            d2 = server.parse_args(["--model-dir", str(dense), "--device", "0,1"])
            self.assertEqual((d2.tensor_parallel, d2.expert_parallel), (2, 1))
            self.assertTrue(d2._parallel_auto)
            d4 = server.parse_args(["--model-dir", str(dense), "--device", "0,1,2,3"])
            self.assertEqual((d4.tensor_parallel, d4.expert_parallel), (4, 1))

            bad_dense = self._write_dir(root, "q38_unaligned", _qwen38_27b_config(quant_method="exl3", intermediate_size=640))
            self._expect_parse_error(["--model-dir", str(bad_dense), "--device", "0,1"], "not compatible with automatic TP")

            moe = self._write_dir(root, "q36_moe", _qwen36_moe_config(quant_method="exl3", moe_inter=512))
            m2 = server.parse_args(["--model-dir", str(moe), "--device", "0,1"])
            self.assertEqual((m2.tensor_parallel, m2.expert_parallel), (1, 2))
            mx = self._write_dir(root, "q36_mx", _qwen36_moe_config(quant_method="quark"))
            for n in (2, 4):
                devices = ",".join(map(str, range(n)))
                o = server.parse_args(["--model-dir", str(mx), "--device", devices])
                self.assertEqual((o.tensor_parallel, o.expert_parallel), (2, 1) if n == 2 else (1, 4))
            bf16 = self._write_dir(root, "q36_bf16", _qwen36_moe_config(quant_method=None))
            self._expect_parse_error(["--model-dir", str(bf16), "--device", "0,1"], "routed experts")
            moe_unaligned = self._write_dir(root, "q36_moe_640", _qwen36_moe_config(quant_method="exl3", moe_inter=640))
            mu2 = server.parse_args(["--model-dir", str(moe_unaligned), "--device", "0,1"])
            self.assertEqual((mu2.tensor_parallel, mu2.expert_parallel, mu2.backbone_tp), (1, 2, 0))

            for mtype in ("plamo3", "hunyuan_v1_dense"):
                mdir = self._write_dir(root, mtype, {"model_type": mtype})
                self._expect_parse_error(["--model-dir", str(mdir), "--device", "0,1"], "--data-parallel 2")
                dp_opts = server.parse_args(["--model-dir", str(mdir), "--device", "0,1", "--data-parallel", "2"])
                self.assertEqual((dp_opts.data_parallel, dp_opts.tensor_parallel), (2, 1))
                self.assertFalse(dp_opts._parallel_auto)

            inkling = self._write_dir(root, "inkling2", {"model_type": "inkling2_loop"})
            self._expect_parse_error(["--model-dir", str(inkling), "--device", "0,1"], "single --device")

    def test_explicit_overrides_and_guards_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q4 = self._write_dir(root, "q4", _qwen4_35b_config(quant_method="exl3"))
            fn = self._write_dir(root, "fn", _flash_next_config(quant_method="exl3"))

            with patch.object(server.subprocess, "run", side_effect=AssertionError("unexpected auto resolution")):
                for flag, degree in (("--tp", "1"), ("--ep", "1"), ("--pp", "1"), ("--dp", "1"),
                                     ("--backbone-tp", "0"), ("--backbone-tp", "2")):
                    self._expect_parse_error(["--model-dir", str(q4), "--device", "0,1", flag, degree],
                                             "--backbone-tp > 1" if degree == "2" else "--device expects 1")
                for bad in ("0,00", "0,-1", "0,  ", ",1", "0,", "0,+1", "65536", "-0"):
                    self._expect_parse_error(["--model-dir", str(q4), "--device", bad], "--device")
                single = server.parse_args(["--model-dir", str(q4), "--device", " 00 "])
                self.assertFalse(single._parallel_auto)
                self.assertEqual(single.device, "0")
            ep2 = server.parse_args(["--model-dir", str(q4), "--device", "0,1", "--expert-parallel", "2"])
            self.assertEqual((ep2.tensor_parallel, ep2.expert_parallel, ep2.backbone_tp), (1, 2, 0))
            self.assertFalse(ep2._parallel_auto)

            ep4_bb2 = server.parse_args([
                "--model-dir", str(fn), "--device", "0,1,2,3",
                "--expert-parallel", "4", "--backbone-tp", "2",
            ])
            self.assertEqual((ep4_bb2.tensor_parallel, ep4_bb2.expert_parallel, ep4_bb2.backbone_tp), (1, 4, 2))
            self.assertFalse(ep4_bb2._parallel_auto)

            tp2_ep2 = server.parse_args([
                "--model-dir", str(q4), "--device", "0,1,2,3", "--tp", "2", "--ep", "2",
            ])
            self.assertEqual((tp2_ep2.tensor_parallel, tp2_ep2.expert_parallel), (2, 2))
            self.assertFalse(tp2_ep2._parallel_auto)

            pp2 = server.parse_args([
                "--model-dir", str(q4), "--device", "0,1", "--pp", "2", "--prefix-cache", "0",
            ])
            self.assertEqual((pp2.pipeline_parallel, pp2.tensor_parallel), (2, 1))
            self.assertFalse(pp2._parallel_auto)

            dp2 = server.parse_args(["--model-dir", str(q4), "--device", "0,1", "--dp", "2"])
            self.assertEqual((dp2.data_parallel, dp2.tensor_parallel), (2, 1))
            self.assertFalse(dp2._parallel_auto)

            self._expect_parse_error(
                ["--model-dir", str(q4), "--device", "0,1", "--tensor-parallel", "1"],
                "--device expects 1 entries",
            )
            self._expect_parse_error(
                ["--model-dir", str(q4), "--device", "0,0"],
                "--device entries must be unique",
            )
            self._expect_parse_error(
                ["--model-dir", str(q4), "--device", "0,1", "--kv-tier-dir", str(root / "tier")],
                "--kv-tier-dir requires single-rank single-replica execution",
            )

    def test_child_replays_resolved_degrees(self):
        with tempfile.TemporaryDirectory() as tmp:
            for cfg, devices in ((_qwen4_35b_config(), " 03 , 1 "), (_flash_next_config(), "0,1"),
                                 (_flash_next_config(quant_method="quark"), "0,1,2,3"),
                                 (_qwen36_moe_config(), "0,1,2,3")):
                model = self._write_dir(Path(tmp), "model", cfg)
                opts = server.parse_args(["--model-dir", str(model), "--device", devices])
                opts.compute = self.compute
                argv = server.build_compute_argv(opts)
                self.assertEqual(argv.count("--device"), 1)
                self.assertEqual(_value_of(argv, "--device"), opts.device)
                self.assertNotIn("--resolve-parallel", argv)
                result = subprocess.run([*argv, "--resolve-parallel"], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), dict(
                    tensor_parallel=opts.tensor_parallel, expert_parallel=opts.expert_parallel,
                    backbone_tp=opts.backbone_tp))
            for output in ("{}", "invalid", '{"tensor_parallel":true,"expert_parallel":2,"backbone_tp":0}'):
                with patch.object(server.subprocess, "run", return_value=SimpleNamespace(
                        returncode=0, stdout=output)):
                    self._expect_parse_error(["--model-dir", str(model), "--device", "0,1"], "invalid shelf-compute")

    def test_serve_meta_and_banner_report_auto_parallel(self):
        class FakeCompute:
            def __init__(self, *args, **kwargs):
                self.capabilities = SimpleNamespace(prefix_cache=True, max_seq_len=131072)

            async def start(self):
                pass

            def is_alive(self):
                return True

            async def shutdown(self, *args, **kwargs):
                pass

        class FakeService:
            inference_budget_ceiling = 32768
            supported_reasoning_efforts = ("low", "medium", "xhigh")

            def __init__(self, **kwargs):
                pass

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

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fn = self._write_dir(root, "fn", _flash_next_config(quant_method="exl3"))
            wm = {k: "model-00001.safetensors" for k in _Q4_MTP}
            _write_safetensors_header(fn / "model-00001.safetensors", _Q4_MTP)
            (fn / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

            cases = [
                (["--model-dir", str(fn), "--device", "0,1"], 1, 2, 2, "auto", "TP=1, EP=2, BB-TP=2 (devices: 0,1) (auto)"),
                (["--model-dir", str(fn), "--device", "0,1,2,3"], 4, 1, 0, "auto", "TP=4, EP=1 (devices: 0,1,2,3) (auto)"),
                (["--model-dir", str(fn), "--device", "0,1,2,3", "--ep", "4", "--backbone-tp", "2"], 1, 4, 2, "explicit", "TP=1, EP=4, BB-TP=2 (devices: 0,1,2,3)"),
            ]
            for args, exp_tp, exp_ep, exp_bb, exp_mode, exp_banner in cases:
                captured = {}

                def fake_create_app(service, compute, server_meta=None, *, api_key=None):
                    captured["server_meta"] = dict(server_meta or {})
                    return None

                opts = server.parse_args(args)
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
                meta = captured["server_meta"]
                self.assertEqual(meta["tensor_parallel"], exp_tp)
                self.assertEqual(meta["expert_parallel"], exp_ep)
                self.assertEqual(meta["backbone_tp"], exp_bb)
                self.assertEqual(meta["parallel_mode"], exp_mode)
                banner_text = log.getvalue()
                self.assertIn(exp_banner, banner_text)
                if exp_mode == "explicit":
                    self.assertNotIn(exp_banner + " (auto)", banner_text)


if __name__ == "__main__":
    unittest.main()
