from __future__ import annotations

from contextlib import closing, nullcontext
import errno
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
QUANT_ROOT = ROOT / "tools/quantize"
PKG_ROOT = QUANT_ROOT / "exl3_int8"


def _install_stubs():
    restores = []
    old_path = list(sys.path)
    for entry in (str(PKG_ROOT), str(QUANT_ROOT)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    if not hasattr(sys.modules.get("exllamav3_ext"), "silu_mul"):
        old_ext = sys.modules.get("exllamav3_ext")

        class _ExtStub(types.ModuleType):
            def __getattr__(self, name):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return lambda *a, **k: None

        ext = _ExtStub("exllamav3_ext")
        ext.__file__ = __file__
        ext.exl3_mul1_multiplier = lambda: 0x00DCD12D
        sys.modules["exllamav3_ext"] = ext
        restores.append(("exllamav3_ext", old_ext))
    for name in ("pydantic", "rich", "rich.progress", "marisa_trie", "llguidance", "PIL", "PIL.Image", "triton", "triton.language"):
        try:
            importlib.import_module(name)
        except Exception:
            old_m = sys.modules.get(name)

            class _ModStub(types.ModuleType):
                def __getattr__(self, attr):
                    if attr.startswith("__") and attr.endswith("__"):
                        raise AttributeError(attr)
                    return lambda *a, **k: (lambda fn: fn) if attr in ("jit", "autotune", "field_validator") else None

            m = _ModStub(name)
            m.__file__ = __file__
            if name == "pydantic":
                m.BaseModel = type("BaseModel", (), {})
                m.ConfigDict = lambda **k: k
                m.Field = lambda *a, **k: None
                m.PydanticUserError = type("PydanticUserError", (Exception,), {})
            elif name == "rich.progress":
                for cls_name in ("Progress", "BarColumn", "TextColumn", "TimeElapsedColumn", "TimeRemainingColumn"):
                    setattr(m, cls_name, type(cls_name, (), {}))
            elif name == "marisa_trie":
                class _Trie:
                    def __init__(self, keys=()):
                        self._keys = list(keys)

                    def keys(self, prefix=""):
                        return [k for k in self._keys if k.startswith(prefix)]

                m.Trie = _Trie
            sys.modules[name] = m
            restores.append((name, old_m))
            if "." in name:
                parent, child = name.split(".", 1)
                if parent in sys.modules:
                    setattr(sys.modules[parent], child, m)
    return restores, old_path


def _restore_stubs(restores, old_path):
    sys.path[:] = old_path
    for name, old in reversed(restores):
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old


def _snapshot_dir_sha256(directory: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(directory))
            result[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _make_exl3_tensors(prefix: str, in_f: int, out_f: int, bpw: float, seed: int, *, mul1: int = 0x00DCD12D, with_bias: bool = False) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    rate_x2 = int(round(bpw * 2))
    tensors = {
        f"{prefix}.trellis": torch.randint(-32768, 32767, (in_f // 16, out_f // 16, 8 * rate_x2), dtype=torch.int16, generator=g),
        f"{prefix}.suh": (torch.randint(0, 2, (in_f,), generator=g).float() * 2.0 - 1.0).to(torch.float16),
        f"{prefix}.svh": (torch.randn((out_f,), generator=g) * 0.1 + 0.5).to(torch.float16),
        f"{prefix}.mul1": torch.tensor(mul1, dtype=torch.int32),
    }
    if with_bias:
        tensors[f"{prefix}.bias"] = (torch.randn((out_f,), generator=g) * 0.05).to(torch.float16)
    return tensors


def _make_joint_head_files(directory: Path, hidden_size: int, validate_exl3) -> dict:
    jcfg = {
        "dropout": 0.1,
        "feedforward": 32,
        "heads": 2,
        "hidden_size": hidden_size,
        "layers": 1,
        "routing_layers": 1,
        "width": 16,
    }
    (directory / "joint_head_config.json").write_text(json.dumps(jcfg, indent=2) + "\n", encoding="utf-8")
    _, expected = validate_exl3._expected_joint_head_specs(jcfg)
    g = torch.Generator().manual_seed(1337)
    tensors = {}
    for name, shape in sorted(expected.items()):
        if shape:
            tensors[name] = (torch.randn(shape, generator=g) * 0.05).to(torch.bfloat16)
        else:
            tensors[name] = torch.tensor(0.25, dtype=torch.bfloat16)
    save_file(tensors, str(directory / "joint_head.safetensors"))
    return jcfg


class PillarCQuantizerContractsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._previous_modules = set(sys.modules)
        cls._restores, cls._old_path = _install_stubs()
        cls._old_backend = os.environ.get("EXL3_BACKEND")
        cls.addClassCleanup(cls._restore_environment)
        os.environ["EXL3_BACKEND"] = "auto"
        import embed_int8_w32
        import shelf_quantize
        import validate_exl3
        from exllamav3.conversion import convert_model, low_disk, reuse
        from exllamav3.loader.safetensors import SafetensorsCollection
        from exllamav3.modules import Linear, Module
        from exllamav3.modules.quant import LinearEXL3

        cls.eq = embed_int8_w32
        cls.cli = shelf_quantize
        cls.val = validate_exl3
        cls.convert_model = convert_model
        cls.low_disk = low_disk
        cls.reuse = reuse
        cls.SafetensorsCollection = SafetensorsCollection
        cls.Linear = Linear
        cls.Module = Module
        cls.LinearEXL3 = LinearEXL3

    @classmethod
    def _restore_environment(cls):
        if cls._old_backend is None:
            os.environ.pop("EXL3_BACKEND", None)
        else:
            os.environ["EXL3_BACKEND"] = cls._old_backend
        for name in sys.modules.keys() - cls._previous_modules:
            if name == "exllamav3" or name.startswith("exllamav3."):
                sys.modules.pop(name, None)
        _restore_stubs(cls._restores, cls._old_path)

    def _build_synthetic_source_model(self, src_dir: Path, *, with_joint_head: bool = True, dim: int = 128, vocab: int = 16):
        src_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "vocab_size": vocab,
                "hidden_size": dim,
                "hc_count": 2,
                "hc_lowrank": 32,
                "num_hidden_layers": 2,
            },
        }
        (src_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        g = torch.Generator().manual_seed(42)
        hc_width = 2 * dim
        shard1_tensors = {
            "model.language_model.embed_tokens.weight": (torch.randn((vocab, dim), generator=g) * 0.25).to(torch.bfloat16),
            "model.language_model.layers.0.norm.weight": torch.ones((dim,), dtype=torch.bfloat16),
            "model.language_model.layers.0.linear_attn.A_log": torch.linspace(-1.0, 1.0, dim, dtype=torch.float32),
            "model.language_model.layers.0.linear_attn.norm.weight": torch.ones((dim,), dtype=torch.float32),
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": (torch.randn((dim, dim), generator=g) * 0.1).to(torch.bfloat16),
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight": (torch.randn((dim, dim), generator=g) * 0.1).to(torch.bfloat16),
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": (torch.randn((dim, dim), generator=g) * 0.1).to(torch.bfloat16),
        }
        shard2_tensors = {
            "model.language_model.layers.1.norm.weight": torch.ones((dim,), dtype=torch.bfloat16),
            "model.language_model.layers.1.self_attn.q_proj.weight": (torch.randn((dim, dim), generator=g) * 0.1).to(torch.bfloat16),
            "model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down.weight": (torch.randn((32, hc_width), generator=g) * 0.1).to(torch.bfloat16),
            "model.language_model.layers.1.attn_hyper_connection.input_mix_weight_up.weight": (torch.randn((hc_width, 32), generator=g) * 0.1).to(torch.bfloat16),
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": (torch.randn((32, hc_width), generator=g) * 0.1).to(torch.bfloat16),
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": (torch.randn((hc_width, 32), generator=g) * 0.1).to(torch.bfloat16),
            "model.language_model.hyper_connection_mixer.hc_norm.weight": (torch.randn((dim,), generator=g) * 0.1 + 1.0).to(torch.bfloat16),
            "lm_head.weight": (torch.randn((vocab, dim), generator=g) * 0.2).to(torch.bfloat16),
        }
        s1_name = "model-00001-of-00002.safetensors"
        s2_name = "model-00002-of-00002.safetensors"
        save_file(shard1_tensors, str(src_dir / s1_name))
        save_file(shard2_tensors, str(src_dir / s2_name))
        weight_map = {k: s1_name for k in shard1_tensors}
        weight_map.update({k: s2_name for k in shard2_tensors})
        (src_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2) + "\n",
            encoding="utf-8",
        )
        if with_joint_head:
            _make_joint_head_files(src_dir, dim, self.val)
        return shard1_tensors, shard2_tensors

    def test_fault_injection_preserves_source_sha256_and_file_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source_model"
            self._build_synthetic_source_model(src, with_joint_head=True)
            before_sha = _snapshot_dir_sha256(src)
            before_count = len(before_sha)

            with mock.patch.object(self.eq, "save_file", side_effect=OSError(errno.ENOSPC, "disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    self.eq.quantize_embed_dir(src, in_place=True)
            self.assertEqual(_snapshot_dir_sha256(src), before_sha)
            self.assertEqual(len(_snapshot_dir_sha256(src)), before_count)

            real_replace = os.replace

            def fail_on_index_replace(a, b):
                if Path(b).name == "model.safetensors.index.json":
                    raise OSError(errno.EIO, "injected EIO on index replace")
                return real_replace(a, b)

            with mock.patch.object(self.eq.os, "replace", side_effect=fail_on_index_replace):
                with self.assertRaisesRegex(OSError, "injected EIO on index replace"):
                    self.eq.quantize_qwen4_hc_dir(src, in_place=True, hc_quant_min_layer=1, include_mixer=False)
            self.assertEqual(_snapshot_dir_sha256(src), before_sha)
            self.assertEqual(len(_snapshot_dir_sha256(src)), before_count)

            with self.assertRaisesRegex(RuntimeError, "validator boom"):
                self.eq.quantize_embed_dir(
                    src,
                    in_place=True,
                    validator=lambda _d: (_ for _ in ()).throw(RuntimeError("validator boom")),
                )
            self.assertEqual(_snapshot_dir_sha256(src), before_sha)
            self.assertEqual(len(_snapshot_dir_sha256(src)), before_count)

            out_fail = root / "out_dir_fail"
            with mock.patch.object(self.eq, "save_file", side_effect=OSError(errno.EIO, "write failed")):
                with self.assertRaisesRegex(OSError, "write failed"):
                    self.eq.quantize_embed_dir(src, out_dir=out_fail)
            self.assertEqual(_snapshot_dir_sha256(src), before_sha)
            self.assertEqual(len(_snapshot_dir_sha256(src)), before_count)

            work = root / "work_overlap"
            work.mkdir()
            (work / "qtensors").symlink_to(src, target_is_directory=True)
            for bad_in, bad_work, bad_out, bad_reuse in (
                (src, src, root / "o1", None),
                (src, root / "w2", src, None),
                (src, work, root / "o3", None),
                (src, root / "w4", root / "o4", src),
            ):
                with self.assertRaises(ValueError):
                    self.low_disk.validate_conversion_dirs(bad_in, bad_work, bad_out, reuse_dir=bad_reuse)
            self.assertEqual(_snapshot_dir_sha256(src), before_sha)
            self.assertEqual(len(_snapshot_dir_sha256(src)), before_count)

            work_low = root / "work_low_disk"
            out_low = root / "out_low_disk"
            work_low.mkdir()
            out_low.mkdir()
            with mock.patch("torch.cuda.device_count", return_value=1), \
                 mock.patch.object(self.cli, "resolve_backend", return_value="rocm"), \
                 mock.patch.object(self.cli, "verify_extension", return_value={"ok": True}), \
                 mock.patch.object(self.cli, "run", side_effect=RuntimeError("mid-quant crash")), \
                 mock.patch.object(
                     sys,
                     "argv",
                     [
                         "shelf_quantize.py",
                         "convert",
                         "--model", str(src),
                         "--work", str(work_low),
                         "--output", str(out_low),
                         "--bpw", "4.0",
                         "--head-bits", "16",
                         "--low-disk",
                     ],
                 ):
                with self.assertRaisesRegex(RuntimeError, "mid-quant crash"):
                    self.cli.main()
            self.assertEqual(_snapshot_dir_sha256(src), before_sha)
            self.assertEqual(len(_snapshot_dir_sha256(src)), before_count)

    def test_bias_finiteness_and_signed_zero(self):
        key = "model.layers.0.self_attn.q_proj"
        for dtype in (torch.float16, torch.bfloat16):
            for original, stored, valid in (
                (0.0, 0.0, True), (-0.5, -0.5, True), (0.0, -0.0, False),
                (math.inf, math.inf, False), (-math.inf, -math.inf, False), (math.nan, math.nan, False),
            ):
                with self.subTest(dtype=dtype, stored=stored), tempfile.TemporaryDirectory() as tmp:
                    src, reuse = Path(tmp) / "src", Path(tmp) / "reuse"
                    src.mkdir()
                    reuse.mkdir()
                    (reuse / "config.json").write_text('{"quantization_config":{"quant_method":"exl3"}}')
                    bias = torch.zeros(128, dtype=dtype)
                    bias[-1] = original
                    save_file({key + ".bias": bias}, str(src / "model.safetensors"))
                    tensors = _make_exl3_tensors(key, 128, 128, 4, 5)
                    tensors[key + ".bias"] = bias.clone()
                    tensors[key + ".bias"][-1] = stored
                    save_file(tensors, str(reuse / "model.safetensors"))
                    with closing(self.SafetensorsCollection(str(src), load_method="python")) as source, \
                         closing(self.SafetensorsCollection(str(reuse), load_method="python")) as candidate:
                        linear = self.Linear(types.SimpleNamespace(stc=source), key, 128, 128, qmap="block.attn")
                        result = self.reuse.check_reusable_linear(linear, 4, candidate, source)
                        self.assertEqual(result, (valid, "reuse" if valid else "bias_mismatch"))
                    if math.isfinite(stored):
                        self.assertEqual(self.val.validate(reuse), 1)
                    else:
                        with self.assertRaisesRegex(ValueError, r"非有限.*\.bias"):
                            self.val.validate(reuse)

    def test_reuse_exl3_and_validate_reject_1bit_and_dtype_tampering(self):
        dim = 128
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src"
            reuse_dir = root / "reuse"
            src_dir.mkdir()
            reuse_dir.mkdir()
            bias = torch.linspace(-0.2, 0.2, dim, dtype=torch.float16)
            save_file(
                {
                    "model.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros((dim, dim), dtype=torch.bfloat16),
                    "model.layers.0.mlp.experts.0.up_proj.weight": torch.zeros((dim, dim), dtype=torch.bfloat16),
                    "model.layers.0.self_attn.q_proj.weight": torch.zeros((dim, dim), dtype=torch.bfloat16),
                    "model.layers.0.self_attn.q_proj.bias": bias,
                },
                str(src_dir / "model.safetensors"),
            )
            policy = {"quantization_config": {"quant_method": "exl3", "out_scales": "always"}}
            (reuse_dir / "config.json").write_text(json.dumps(policy), encoding="utf-8")

            base_tensors = {}
            base_tensors.update(_make_exl3_tensors("model.layers.0.mlp.experts.0.gate_proj", dim, dim, 4, 101))
            base_tensors.update(_make_exl3_tensors("model.layers.0.mlp.experts.0.up_proj", dim, dim, 4, 102))
            base_tensors["model.layers.0.mlp.experts.0.up_proj.suh"] = base_tensors["model.layers.0.mlp.experts.0.gate_proj.suh"].clone()
            base_tensors.update(_make_exl3_tensors("model.layers.0.self_attn.q_proj", dim, dim, 5, 103))
            base_tensors["model.layers.0.self_attn.q_proj.bias"] = bias.clone()
            save_file(base_tensors, str(reuse_dir / "model.safetensors"))

            src_stc = self.SafetensorsCollection(str(src_dir), load_method="python")
            cfg = types.SimpleNamespace(stc=src_stc)
            l_gate = self.Linear(cfg, "model.layers.0.mlp.experts.0.gate_proj", dim, dim, qmap="block.mlp")
            l_up = self.Linear(cfg, "model.layers.0.mlp.experts.0.up_proj", dim, dim, qmap="block.mlp")
            l_q = self.Linear(cfg, "model.layers.0.self_attn.q_proj", dim, dim, qmap="block.attn")

            class _Block(self.Module):
                def __init__(self, c, key, children):
                    super().__init__(c, key, None)
                    for child in children:
                        self.register_submodule(child)

                def optimizer_targets(self):
                    return []

                def forward(self, x, params, out_dtype=None):
                    return x

            model = types.SimpleNamespace(modules=[_Block(cfg, "model.layers.0", [l_gate, l_up, l_q])])
            strategy = {l_gate.key: 4, l_up.key: 4, l_q.key: 5}

            reusable, _ = self.reuse.plan_exl3_reuse(
                model,
                None,
                None,
                cfg,
                strategy,
                self.SafetensorsCollection(str(reuse_dir), load_method="python"),
                {"share_input_su": True, "apply_out_scales": True},
                is_gate_up_expert=self.convert_model._is_gate_up_expert,
            )
            self.assertEqual(reusable, {l_gate.key, l_up.key, l_q.key})
            self.assertEqual(self.val.validate(reuse_dir), 3)

            tampered_suh = dict(base_tensors)
            suh_bits = tampered_suh[l_up.key + ".suh"].clone().view(torch.int16)
            suh_bits[0] = suh_bits[0] ^ 1
            tampered_suh[l_up.key + ".suh"] = suh_bits.view(torch.float16)
            save_file(tampered_suh, str(reuse_dir / "model.safetensors"))
            reusable_suh, _ = self.reuse.plan_exl3_reuse(
                model,
                None,
                None,
                cfg,
                strategy,
                self.SafetensorsCollection(str(reuse_dir), load_method="python"),
                {"share_input_su": True, "apply_out_scales": True},
                is_gate_up_expert=self.convert_model._is_gate_up_expert,
            )
            self.assertEqual(reusable_suh, {l_q.key})

            tampered_sign_zero = dict(base_tensors)
            g_zero = tampered_sign_zero[l_gate.key + ".suh"].clone().view(torch.int16)
            u_zero = g_zero.clone()
            g_zero[0] = 0
            u_zero[0] = -32768
            tampered_sign_zero[l_gate.key + ".suh"] = g_zero.view(torch.float16)
            tampered_sign_zero[l_up.key + ".suh"] = u_zero.view(torch.float16)
            save_file(tampered_sign_zero, str(reuse_dir / "model.safetensors"))
            reusable_sz, _ = self.reuse.plan_exl3_reuse(
                model,
                None,
                None,
                cfg,
                strategy,
                self.SafetensorsCollection(str(reuse_dir), load_method="python"),
                {"share_input_su": True, "apply_out_scales": True},
                is_gate_up_expert=self.convert_model._is_gate_up_expert,
            )
            self.assertEqual(reusable_sz, {l_q.key})

            ok_bf16_target, reason_bf16_target = self.reuse.check_reusable_linear(
                l_q,
                16,
                self.SafetensorsCollection(str(reuse_dir), load_method="python"),
                src_stc,
            )
            self.assertFalse(ok_bf16_target)
            self.assertEqual(reason_bf16_target, "unquantized_target")

            for scale_suffix, bad_val in (
                (suffix, value) for suffix in (".suh", ".svh") for value in (math.nan, math.inf, -math.inf)
            ):
                with self.subTest(scale_suffix=scale_suffix, bad_val=bad_val):
                    tampered = dict(base_tensors)
                    arr = tampered[l_q.key + scale_suffix].clone()
                    arr[0] = bad_val
                    tampered[l_q.key + scale_suffix] = arr
                    save_file(tampered, str(reuse_dir / "model.safetensors"))
                    ok, reason = self.reuse.check_reusable_linear(
                        l_q,
                        5,
                        self.SafetensorsCollection(str(reuse_dir), load_method="python"),
                        src_stc,
                    )
                    self.assertFalse(ok)
                    self.assertEqual(reason, "non_finite_scale")
                    with self.assertRaisesRegex(ValueError, "非有限"):
                        self.val.validate(reuse_dir)

            tampered_bias = dict(base_tensors)
            b_bits = tampered_bias[l_q.key + ".bias"].clone().view(torch.int16)
            b_bits[3] = b_bits[3] ^ 1
            tampered_bias[l_q.key + ".bias"] = b_bits.view(torch.float16)
            save_file(tampered_bias, str(reuse_dir / "model.safetensors"))
            ok_bias, reason_bias = self.reuse.check_reusable_linear(
                l_q,
                5,
                self.SafetensorsCollection(str(reuse_dir), load_method="python"),
                src_stc,
            )
            self.assertFalse(ok_bias)
            self.assertEqual(reason_bias, "bias_mismatch")

            for suffix in (".suh", ".svh"):
                with self.subTest(short_scale=suffix):
                    short = dict(base_tensors)
                    short[l_q.key + suffix] = short[l_q.key + suffix][:-1]
                    save_file(short, str(reuse_dir / "model.safetensors"))
                    with closing(self.SafetensorsCollection(str(reuse_dir), load_method="python")) as candidate:
                        self.assertEqual(self.reuse.check_reusable_linear(l_q, 5, candidate, src_stc),
                                         (False, "scale_shape_mismatch"))
                    with self.assertRaisesRegex(ValueError, "shape"):
                        self.val.validate(reuse_dir)

            tampered_dtype = dict(base_tensors)
            tampered_dtype[l_q.key + ".suh"] = tampered_dtype[l_q.key + ".suh"].to(torch.bfloat16)
            save_file(tampered_dtype, str(reuse_dir / "model.safetensors"))
            ok_dt, reason_dt = self.reuse.check_reusable_linear(
                l_q,
                5,
                self.SafetensorsCollection(str(reuse_dir), load_method="python"),
                src_stc,
            )
            self.assertFalse(ok_dt)
            self.assertEqual(reason_dt, "scale_shape_mismatch")
            with self.assertRaisesRegex(ValueError, r"\.suh"):
                self.val.validate(reuse_dir)

            tampered_mul = dict(base_tensors)
            tampered_mul[l_q.key + ".mul1"] = torch.tensor(0x00DCD12D ^ 1, dtype=torch.int32)
            save_file(tampered_mul, str(reuse_dir / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "mul1"):
                self.reuse.plan_exl3_reuse(
                    model,
                    None,
                    None,
                    cfg,
                    strategy,
                    self.SafetensorsCollection(str(reuse_dir), load_method="python"),
                    {"apply_out_scales": True},
                )
            with self.assertRaisesRegex(ValueError, "mul1"):
                self.val.validate(reuse_dir)

            save_file(base_tensors, str(reuse_dir / "model.safetensors"))
            (reuse_dir / "config.json").write_text(
                json.dumps({"quantization_config": {"quant_method": "exl3", "out_scales": "never"}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "out_scales"):
                self.reuse.plan_exl3_reuse(
                    model,
                    None,
                    None,
                    cfg,
                    strategy,
                    self.SafetensorsCollection(str(reuse_dir), load_method="python"),
                    {"apply_out_scales": True},
                )

            src_stc.close()

    def test_bf16_preserved_lm_head_and_mixer_tamper_guards(self):
        dim = 128
        vocab = 16
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            out = root / "out"
            out.mkdir()
            _, shard2 = self._build_synthetic_source_model(src, with_joint_head=True, dim=dim, vocab=vocab)

            exl3_layer = _make_exl3_tensors("model.language_model.layers.0.self_attn.q_proj", dim, dim, 5, 201)
            f16_degraded = {
                **exl3_layer,
                "lm_head.weight": shard2["lm_head.weight"].to(torch.float16),
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": shard2[
                    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
                ].to(torch.float16),
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": shard2[
                    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"
                ].to(torch.float16),
                "model.language_model.hyper_connection_mixer.hc_norm.weight": shard2[
                    "model.language_model.hyper_connection_mixer.hc_norm.weight"
                ].to(torch.float16),
            }
            save_file(f16_degraded, str(out / "model.safetensors"))
            (out / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen4_moe",
                        "text_config": {
                            "model_type": "qwen4_moe_text",
                            "hidden_size": dim,
                            "vocab_size": vocab,
                            "hc_count": 2,
                            "hc_lowrank": 32,
                            "num_hidden_layers": 2,
                        },
                        "quantization_config": {"quant_method": "exl3", "out_scales": "always"},
                    }
                ),
                encoding="utf-8",
            )
            self.cli.package_decision_head_files(src, out)
            with self.assertRaisesRegex(ValueError, "BF16"):
                self.val.validate(out)

            restored = self.cli.restore_bf16_lm_head(src, out, restore_head=True, restore_mixer=True)
            self.assertEqual(
                set(restored),
                {
                    "lm_head.weight",
                    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                    "model.language_model.hyper_connection_mixer.hc_norm.weight",
                },
            )
            self.assertEqual(self.val.validate(out), 1)
            loaded = load_file(str(out / "model.safetensors"))
            for key in restored:
                self.assertEqual(loaded[key].dtype, torch.bfloat16)
                self.assertTrue(torch.equal(loaded[key], shard2[key]))

            bad_nan = dict(loaded)
            bad_nan["lm_head.weight"] = bad_nan["lm_head.weight"].clone()
            bad_nan["lm_head.weight"][0, 0] = float("nan")
            save_file(bad_nan, str(out / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "非有限"):
                self.val.validate(out)

            save_file(loaded, str(out / "model.safetensors"))
            (out / "quantization_config.json").write_text(
                json.dumps(
                    {
                        "quant_method": "exl3",
                        "tensor_storage": {
                            "lm_head": {
                                "stored_tensors": {
                                    "lm_head.weight": {
                                        "shape": [vocab, dim],
                                        "n_bytes": vocab * dim * 2,
                                        "dtype": "torch.float16",
                                    }
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "dtype"):
                self.val.validate(out)

    def test_tiny_synthetic_model_cpu_roundtrip_and_reuse_e2e(self):
        dim = 128
        vocab = 16
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            work_a = root / "work_a"
            out_a = root / "out_a"
            work_b = root / "work_b"
            out_b = root / "out_b"
            for d in (work_a, out_a, work_b, out_b):
                d.mkdir()
            shard1, shard2 = self._build_synthetic_source_model(src, with_joint_head=True, dim=dim, vocab=vocab)
            src_sha_before = _snapshot_dir_sha256(src)

            class _PassThroughModule(self.Module):
                def __init__(self, c, key, tensor_names):
                    super().__init__(c, key, None)
                    self._names = list(tensor_names)
                    self._loaded = {}

                def load(self, device, **kwargs):
                    self.device = device
                    self._loaded = {
                        name: self.config.stc.get_tensor(name, device, allow_bf16=True, no_defer=True)
                        for name in self._names
                    }

                def unload(self):
                    self.device = None
                    self._loaded = {}

                def get_tensors(self):
                    return dict(self._loaded)

                def optimizer_targets(self):
                    return []

                def forward(self, x, params, out_dtype=None):
                    return x

            class _Block(self.Module):
                def __init__(self, c, key, extras, linears):
                    super().__init__(c, key, None)
                    self.extras = extras
                    self.linears = linears
                    for e in extras:
                        self.register_submodule(e)
                    for l in linears:
                        self.register_submodule(l)

                def optimizer_targets(self):
                    return []

                def forward(self, x, params, out_dtype=None):
                    acc = torch.zeros_like(x)
                    for l in self.linears:
                        acc = acc + l.forward(x, params, out_dtype=x.dtype)
                    return x + acc

            def build_runtime_graph():
                stc = self.SafetensorsCollection(str(src), load_method="python")
                cfg = types.SimpleNamespace(
                    stc=stc,
                    architecture="Qwen4MoeForConditionalGeneration",
                    model_classes={},
                    get_tensor_name_fixes=lambda: {},
                )
                emb = _PassThroughModule(cfg, "model.language_model.embed_tokens", ["model.language_model.embed_tokens.weight"])
                l0_aux = _PassThroughModule(
                    cfg,
                    "model.language_model.layers.0.aux",
                    [
                        "model.language_model.layers.0.norm.weight",
                        "model.language_model.layers.0.linear_attn.A_log",
                        "model.language_model.layers.0.linear_attn.norm.weight",
                    ],
                )
                l0_exp_g = self.Linear(cfg, "model.language_model.layers.0.mlp.experts.0.gate_proj", dim, dim, qmap="block.mlp")
                l0_exp_u = self.Linear(cfg, "model.language_model.layers.0.mlp.experts.0.up_proj", dim, dim, qmap="block.mlp")
                l0_sh = self.Linear(cfg, "model.language_model.layers.0.mlp.shared_expert.gate_proj", dim, dim, qmap="block.mlp")
                b0 = _Block(cfg, "model.language_model.layers.0", [l0_aux], [l0_exp_g, l0_exp_u, l0_sh])

                l1_aux = _PassThroughModule(
                    cfg,
                    "model.language_model.layers.1.aux",
                    [
                        "model.language_model.layers.1.norm.weight",
                        "model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down.weight",
                        "model.language_model.layers.1.attn_hyper_connection.input_mix_weight_up.weight",
                    ],
                )
                l1_q = self.Linear(cfg, "model.language_model.layers.1.self_attn.q_proj", dim, dim, qmap="block.attn")
                b1 = _Block(cfg, "model.language_model.layers.1", [l1_aux], [l1_q])

                mixer = _PassThroughModule(
                    cfg,
                    "model.language_model.hyper_connection_mixer",
                    [
                        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                        "model.language_model.hyper_connection_mixer.hc_norm.weight",
                    ],
                )
                head = _PassThroughModule(cfg, "lm_head", ["lm_head.weight"])
                model = types.SimpleNamespace(
                    modules=[emb, b0, b1, mixer, head],
                    first_block_idx=1,
                    calibration_all_experts=False,
                    caps={"can_quantize": True, "can_resume_quant": True},
                )
                return cfg, model

            quant_calls = []

            def fake_convert_exl3(self_lin, H_data, quant_args, **kwargs):
                del H_data, kwargs
                rate = quant_args["K"] + (0.5 if quant_args["half_bit"] else 0.0)
                quant_calls.append((self_lin.key, rate))
                t = _make_exl3_tensors(self_lin.key, self_lin.in_features, self_lin.out_features, rate, 500 + len(quant_calls))
                if self_lin.key.endswith(".up_proj"):
                    gate_key = self_lin.key[:-len(".up_proj")] + ".gate_proj"
                    for prev_lin in quant_cache.get(gate_key, []):
                        t[self_lin.key + ".suh"] = prev_lin.clone()
                quant_cache[self_lin.key] = [t[self_lin.key + ".suh"]]
                quant_args["q_fallback"] = False
                quant_args["zeros"] = False
                quant_args["g_scale"] = 1.0
                self_lin.inner = self.LinearEXL3(
                    self_lin.config,
                    self_lin.in_features,
                    self_lin.out_features,
                    None, None, None,
                    t[f"{self_lin.key}.suh"],
                    t[f"{self_lin.key}.svh"],
                    t[f"{self_lin.key}.trellis"],
                    None,
                    t[f"{self_lin.key}.mul1"],
                    None,
                    self_lin.out_dtype,
                    key=self_lin.key,
                )
                return 0.001

            def fake_convert_exl3_group(linears, H_datas, quant_args_list, **kwargs):
                return [
                    fake_convert_exl3(lin, H_data, qa, **kwargs)
                    for lin, H_data, qa in zip(linears, H_datas, quant_args_list)
                ]

            def fake_exl3_forward(self_inner, x, params, out_dtype=None):
                del self_inner, params
                return (x.float() * 0.25).to(out_dtype or x.dtype)

            orig_stc = self.SafetensorsCollection

            def py_stc(directory, **kwargs):
                kwargs.setdefault("load_method", "python")
                return orig_stc(directory, **kwargs)

            def run_cpu_convert(cli_args, cfg, model):
                parsed = self.convert_model.parser.parse_args(cli_args)
                in_args, job_state, ok, err = self.convert_model.prepare(parsed)
                self.assertTrue(ok, err)
                init_state = [torch.ones((1, 4, dim), dtype=torch.float16)]
                orig_ids = [torch.zeros((1, 4), dtype=torch.long)]
                with mock.patch.object(torch.cuda, "device_count", return_value=1), \
                     mock.patch.object(torch.cuda, "set_device"), \
                     mock.patch.object(self.convert_model.torch, "device", return_value=torch.device("cpu")), \
                     mock.patch("exllamav3.loader.safetensors.SafetensorsCollection", py_stc), \
                     mock.patch.object(self.convert_model, "get_base_model", return_value=(cfg, model, None, None, None, True)), \
                     mock.patch.object(self.convert_model, "prepare_state", return_value=(init_state, orig_ids)), \
                     mock.patch.object(self.convert_model, "ProgressBar", return_value=nullcontext(mock.Mock())), \
                     mock.patch("exllamav3.modules.linear.ext.count_inf_nan"), \
                     mock.patch.object(self.Linear, "convert_exl3", fake_convert_exl3), \
                     mock.patch.object(self.convert_model, "convert_exl3_group", fake_convert_exl3_group), \
                     mock.patch.object(self.LinearEXL3, "forward", fake_exl3_forward), \
                     mock.patch("exllamav3.conversion.compile.SafetensorsCollection", py_stc), \
                     mock.patch("exllamav3.conversion.quant_config.Config.from_directory", side_effect=lambda d, **kwargs: types.SimpleNamespace(stc=py_stc(d, **kwargs))), \
                     mock.patch("exllamav3.conversion.quant_config.Model.from_config", return_value=[m for block in model.modules for m in block]):
                    self.convert_model.main(in_args, job_state)

            quant_cache: dict[str, list[torch.Tensor]] = {}
            cfg_a, model_a = build_runtime_graph()
            run_cpu_convert(
                [
                    "-i", str(src), "-o", str(out_a), "-w", str(work_a),
                    "-b", "4.0", "-hb", "16", "--no-min-attn-shared-5bit",
                    "--checkpoint_interval", "0", "--low-disk",
                ],
                cfg_a,
                model_a,
            )
            self.cli.normalize_gdn_weights(out_a)
            self.cli.restore_bf16_lm_head(src, out_a, restore_head=True, restore_mixer=True)
            self.eq.quantize_embed_dir(out_a, in_place=True)
            self.eq.quantize_qwen4_hc_dir(out_a, in_place=True, hc_quant_min_layer=1, include_mixer=False)
            packaged = self.cli.package_decision_head_files(src, out_a)
            self.assertEqual(packaged, ["joint_head.safetensors", "joint_head_config.json"])
            self.assertEqual(self.val.validate(out_a, require_exl3=True), 4)
            self.assertEqual(_snapshot_dir_sha256(src), src_sha_before)

            out_a_stc = self.SafetensorsCollection(str(out_a), load_method="python")
            self.assertEqual(out_a_stc.get_tensor("lm_head.weight", "cpu", allow_bf16=True, no_defer=True).dtype, torch.bfloat16)
            self.assertTrue(
                torch.equal(
                    out_a_stc.get_tensor("lm_head.weight", "cpu", allow_bf16=True, no_defer=True),
                    shard2["lm_head.weight"],
                )
            )
            for mixer_key in (
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                "model.language_model.hyper_connection_mixer.hc_norm.weight",
            ):
                got = out_a_stc.get_tensor(mixer_key, "cpu", allow_bf16=True, no_defer=True)
                self.assertEqual(got.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(got, shard2[mixer_key]))
            for gdn_key in (
                "model.language_model.layers.0.linear_attn.A_log",
                "model.language_model.layers.0.linear_attn.norm.weight",
            ):
                self.assertEqual(out_a_stc.get_tensor(gdn_key, "cpu", allow_bf16=True, no_defer=True).dtype, torch.bfloat16)
            emb_codes = out_a_stc.get_tensor("model.language_model.embed_tokens.int8_w32", "cpu", no_defer=True)
            emb_scales = out_a_stc.get_tensor("model.language_model.embed_tokens.int8_w32_scales", "cpu", no_defer=True)
            self.assertEqual(emb_codes.dtype, torch.int8)
            self.assertEqual(emb_scales.dtype, torch.float16)
            deq = emb_codes.float().view(vocab, dim // 32, 32) * emb_scales.float().unsqueeze(-1)
            max_err = (deq.view(vocab, dim) - shard1["model.language_model.embed_tokens.weight"].float()).abs().max().item()
            self.assertLess(max_err, 0.02)
            qc_a = json.loads((out_a / "quantization_config.json").read_text(encoding="utf-8"))
            self.assertIn("tensor_storage", qc_a)
            self.assertIn("model.language_model.embed_tokens.int8_w32", qc_a["tensor_storage"]["model.language_model.embed_tokens"]["stored_tensors"])
            self.assertEqual(
                qc_a["tensor_storage"]["lm_head"]["stored_tensors"]["lm_head.weight"]["dtype"],
                "torch.bfloat16",
            )
            out_a_stc.close()

            work_abort = root / "work_abort"
            out_abort = root / "out_abort"
            work_abort.mkdir()
            out_abort.mkdir()
            cfg_abort, model_abort = build_runtime_graph()
            with mock.patch("exllamav3.conversion.compile.save_file", side_effect=OSError(errno.ENOSPC, "enospc mid-compile")):
                with self.assertRaisesRegex(OSError, "enospc mid-compile"):
                    run_cpu_convert(
                        [
                            "-i", str(src), "-o", str(out_abort), "-w", str(work_abort),
                            "-b", "4.0", "-hb", "16", "--checkpoint_interval", "0", "--low-disk",
                        ],
                        cfg_abort,
                        model_abort,
                    )
            self.assertEqual(_snapshot_dir_sha256(src), src_sha_before)
            self.assertEqual(len(_snapshot_dir_sha256(src)), len(src_sha_before))

            out_a_sha_before_reuse = _snapshot_dir_sha256(out_a)
            quant_calls.clear()
            quant_cache.clear()
            cfg_b, model_b = build_runtime_graph()
            run_cpu_convert(
                [
                    "-i", str(src), "-o", str(out_b), "-w", str(work_b),
                    "-b", "4.0", "-hb", "16",
                    "--reuse-exl3", str(out_a),
                    "--checkpoint_interval", "0", "--low-disk",
                ],
                cfg_b,
                model_b,
            )
            self.cli.normalize_gdn_weights(out_b)
            self.cli.restore_bf16_lm_head(src, out_b, restore_head=True, restore_mixer=True)
            self.eq.quantize_embed_dir(out_b, in_place=True)
            self.cli.package_decision_head_files(src, out_b)
            self.assertEqual(self.val.validate(out_b, require_exl3=True), 4)
            self.assertEqual(_snapshot_dir_sha256(src), src_sha_before)
            self.assertEqual(_snapshot_dir_sha256(out_a), out_a_sha_before_reuse)

            self.assertEqual(len(quant_calls), 2)
            self.assertEqual(
                set(quant_calls),
                {
                    ("model.language_model.layers.0.mlp.shared_expert.gate_proj", 5.0),
                    ("model.language_model.layers.1.self_attn.q_proj", 5.0),
                },
            )
            stc_a = self.SafetensorsCollection(str(out_a), load_method="python")
            stc_b = self.SafetensorsCollection(str(out_b), load_method="python")
            for reused_key in (
                "model.language_model.layers.0.mlp.experts.0.gate_proj",
                "model.language_model.layers.0.mlp.experts.0.up_proj",
            ):
                for suffix in (".trellis", ".suh", ".svh", ".mul1"):
                    self.assertTrue(
                        torch.equal(
                            stc_a.get_tensor(reused_key + suffix, "cpu", no_defer=True),
                            stc_b.get_tensor(reused_key + suffix, "cpu", no_defer=True),
                        )
                    )
            for upgraded_key in (
                "model.language_model.layers.0.mlp.shared_expert.gate_proj",
                "model.language_model.layers.1.self_attn.q_proj",
            ):
                self.assertEqual(
                    list(stc_b.get_tensor(upgraded_key + ".trellis", "cpu", no_defer=True).shape),
                    [dim // 16, dim // 16, 80],
                )
            stc_a.close()
            stc_b.close()


if __name__ == "__main__":
    unittest.main()
