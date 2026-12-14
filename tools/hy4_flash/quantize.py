import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import shutil
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

THIS_DIR = Path(__file__).resolve().parent
TOOLS_DIR = THIS_DIR.parent
QUANT_DIR = TOOLS_DIR / "quantize"
EXL3_ROOT = QUANT_DIR / "exl3_int8"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from checkpoint import embedding_rows
from decoder import collapse, rms
from linear import Projection, unpack
from octave import decode, encode, selected_tokens

MUL24_MULTIPLIER = 0x00DCD12D
VALID_INT_BITS = frozenset(range(1, 9))
VALID_TARGET_BPW = VALID_INT_BITS | {3.5}
REQUIRED_EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".mul1")
STATIC_COPY_FILES = (
    "LICENSE",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
ST_DTYPE_TO_TORCH = {
    "BOOL": "torch.bool",
    "U8": "torch.uint8",
    "I8": "torch.int8",
    "I16": "torch.int16",
    "U16": "torch.uint16",
    "F16": "torch.float16",
    "BF16": "torch.bfloat16",
    "I32": "torch.int32",
    "U32": "torch.uint32",
    "F32": "torch.float32",
    "I64": "torch.int64",
    "U64": "torch.uint64",
    "F64": "torch.float64",
    "F8_E4M3": "torch.float8_e4m3fn",
    "F8_E5M2": "torch.float8_e5m2",
}
ST_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}


def _load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_ALLOC = _load_module("_hy4_exl3_allocation", EXL3_ROOT / "exllamav3/conversion/allocation.py")
PROJECTION_BPW_NAMES = tuple(_ALLOC.PROJECTION_BPW_NAMES)
_GENERIC_PROJECTION_NAMES = frozenset({"gate", "up", "down"})
is_indexer_key = _ALLOC.is_indexer_key
is_shared_expert_key = _ALLOC.is_shared_expert_key
is_attention_key = _ALLOC.is_attention_key
is_attention_q_key = _ALLOC.is_attention_q_key
is_attention_kvo_key = _ALLOC.is_attention_kvo_key
classify_target_roles = _ALLOC.classify_target_roles


def is_protected_attn_key(key: str) -> bool:
    return is_attention_key(key)


def is_protected_hy4_key(key: str) -> bool:
    return is_protected_attn_key(key) or is_shared_expert_key(key)


def pad128(n: int) -> int:
    return ((n + 127) // 128) * 128


def read_json(path: Path):
    return json.loads(path.read_bytes())


def atomic_json(path: Path, data, *, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=indent, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def atomic_save_safetensors(tensors: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as stream:
        tmp = Path(stream.name)
    try:
        save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(tmp))
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_config_of(config: dict) -> dict:
    tc = config.get("text_config")
    return tc if isinstance(tc, dict) else config


def validate_hy4_config(config: dict) -> dict:
    tc = text_config_of(config)
    if tc.get("model_type") != "hy_v4_flash":
        raise ValueError("対象の Hy4-flash (hy_v4_flash) config.json が必要です")
    num_layers = tc.get("num_hidden_layers")
    layer_types = tc.get("layer_types")
    if not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError("num_hidden_layers が不正です")
    if not isinstance(layer_types, list) or len(layer_types) != num_layers:
        raise ValueError("layer_types の長さが num_hidden_layers と一致しません")
    return tc


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"不正な safetensors ヘッダー: {path}")
        size = struct.unpack("<Q", raw)[0]
        if size > min(path.stat().st_size - 8, 100_000_000):
            raise ValueError(f"不正な safetensors ヘッダー長: {path}")
        header = json.loads(f.read(size))
        if not isinstance(header, dict):
            raise ValueError(f"不正な safetensors ヘッダー: {path}")
        return header, 8 + size


def safe_rel_path(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError(f"不正な shard パス: {rel}")
    resolved = (root / rel).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"shard が存在しないかディレクトリ外です: {rel}")
    return resolved


def validate_dirs(model: Path, work: Path, output: Path, reuse_exl3: Path | None = None):
    if not model.is_dir():
        raise ValueError(f"--model ディレクトリが存在しません: {model}")
    if reuse_exl3 is not None and not reuse_exl3.is_dir():
        raise ValueError(f"--reuse-exl3 ディレクトリが存在しません: {reuse_exl3}")
    named = [("model", model.resolve()), ("work", work.resolve()), ("output", output.resolve())]
    if reuse_exl3 is not None:
        named.append(("reuse_exl3", reuse_exl3.resolve()))
    for i, (a_name, a_path) in enumerate(named):
        for b_name, b_path in named[i + 1:]:
            if a_path == b_path or a_path.is_relative_to(b_path) or b_path.is_relative_to(a_path):
                raise ValueError(f"{a_name} と {b_name} のディレクトリが重複または包含しています: {a_path} / {b_path}")


def parse_projection_bpw(rules: list[str] | None) -> dict[str, int]:
    projections = {}
    for rule in rules or []:
        if "=" not in rule:
            raise ValueError(f"射影レートの形式が不正です: {rule}")
        name, raw_val = rule.split("=", 1)
        try:
            rate_f = float(raw_val)
        except ValueError as e:
            raise ValueError(f"射影レートの値が不正です: {rule}") from e
        rate = int(rate_f)
        if (
            name not in PROJECTION_BPW_NAMES
            or name in projections
            or rate_f != rate
            or rate not in VALID_INT_BITS
        ):
            raise ValueError(f"射影レートの指定が不正です: {rule}")
        projections[name] = rate
    return projections


def hy4_mlp_layer_types(tc: dict) -> list[str]:
    num_layers = tc["num_hidden_layers"]
    types = tc.get("mlp_layer_types")
    if isinstance(types, list) and len(types) == num_layers:
        return list(types)
    first_dense = int(tc.get("first_k_dense_replace", 1))
    return ["dense" if i < first_dense else "sparse" for i in range(num_layers)]


def hy4_engram_dim(tc: dict) -> int:
    per_ngram = int(tc.get("engram_n_embed_per_ngram", 768))
    max_ngram = int(tc.get("engram_max_ngram_size", 3))
    return (max_ngram - 1) * per_ngram


def hy4_linear_specs(config: dict) -> dict[str, tuple[int, int]]:
    tc = validate_hy4_config(config)
    num_layers = tc["num_hidden_layers"]
    hidden = int(tc["hidden_size"])
    q_rank = int(tc.get("q_lora_rank", 1024))
    kv_rank = int(tc.get("kv_lora_rank", 512))
    qk_nope = int(tc.get("qk_nope_head_dim", 192))
    qk_rope = int(tc.get("qk_rope_head_dim", 64))
    qk_dim = int(tc.get("qk_head_dim", qk_nope + qk_rope))
    v_dim = int(tc.get("v_head_dim", 256))
    dsa_heads = int(tc["num_attention_heads"])
    swa_heads = int(tc.get("swa_num_attention_heads", dsa_heads))
    idx_dim = int(tc.get("compressed_indexer_head_dim", tc.get("index_head_dim", 128)))
    dense_inter = int(tc["intermediate_size"])
    moe_inter = int(tc.get("moe_intermediate_size", tc.get("routed_expert_hidden_size", 1536)))
    routed_hidden = int(tc.get("routed_expert_hidden_size", moe_inter))
    hc_mult = int(tc.get("hc_mult", 4))
    engram_ids = set(tc.get("engram_layer_ids", []))
    engram_dim = hy4_engram_dim(tc)
    vocab = int(tc["vocab_size"])
    layer_types = tc["layer_types"]
    mlp_types = hy4_mlp_layer_types(tc)

    specs = {}
    for i in range(num_layers):
        p = f"model.layers.{i}."
        sliding = layer_types[i] == "sliding_attention"
        heads = swa_heads if sliding else dsa_heads
        specs[p + "self_attn.q_a_proj"] = (hidden, q_rank)
        specs[p + "self_attn.q_b_proj"] = (q_rank, heads * qk_dim)
        specs[p + "self_attn.kv_a_proj_with_mqa"] = (hidden, kv_rank + qk_rope)
        specs[p + "self_attn.kv_b_proj"] = (kv_rank, heads * (qk_nope + v_dim))
        specs[p + "self_attn.linear_gate"] = (hidden, heads * v_dim)
        specs[p + "self_attn.o_proj"] = (heads * v_dim, hidden)
        if not sliding:
            specs[p + "self_attn.compressed_indexer.token_key_projection"] = (hidden, idx_dim)
        if (i + 1) in engram_ids:
            specs[p + "engram_layer.value_proj"] = (engram_dim, hidden)
            for h in range(hc_mult):
                specs[p + f"engram_layer.key_projs.{h}"] = (engram_dim, hidden)
        if mlp_types[i] == "dense":
            specs[p + "mlp.gate_proj"] = (hidden, dense_inter)
            specs[p + "mlp.up_proj"] = (hidden, dense_inter)
            specs[p + "mlp.down_proj"] = (dense_inter, hidden)
        else:
            specs[p + "mlp.routed_expert_down_proj"] = (hidden, routed_hidden)
            specs[p + "mlp.routed_expert_up_proj"] = (routed_hidden, hidden)
            specs[p + "mlp.shared_experts.gate_proj"] = (hidden, moe_inter)
            specs[p + "mlp.shared_experts.up_proj"] = (hidden, moe_inter)
            specs[p + "mlp.shared_experts.down_proj"] = (moe_inter, hidden)
    specs["lm_head"] = (hidden, vocab)
    return specs


def hy4_expert_specs(config: dict) -> dict[str, tuple[int, int]]:
    tc = validate_hy4_config(config)
    mlp_types = hy4_mlp_layer_types(tc)
    n_experts = int(tc.get("n_routed_experts", 0))
    routed_hidden = int(tc.get("routed_expert_hidden_size", 1536))
    moe_inter = int(tc.get("moe_intermediate_size", routed_hidden))
    specs = {}
    for i, mtype in enumerate(mlp_types):
        if mtype != "sparse":
            continue
        p = f"model.layers.{i}.mlp.experts."
        for e in range(n_experts):
            ep = f"{p}{e}."
            specs[ep + "gate_proj"] = (routed_hidden, moe_inter)
            specs[ep + "up_proj"] = (routed_hidden, moe_inter)
            specs[ep + "down_proj"] = (moe_inter, routed_hidden)
    return specs


def hy4_all_linear_specs(config: dict) -> dict[str, tuple[int, int]]:
    specs = hy4_linear_specs(config)
    specs.update(hy4_expert_specs(config))
    return specs


def build_hy4_bit_plan(
    linear_keys,
    bpw: float,
    *,
    head_bits: int = 6,
    min_attn_shared_5bit: bool = True,
    projection_bpw: dict[str, int] | None = None,
    expert_bits: dict[str, int] | None = None,
) -> dict[str, int]:
    if type(bpw) not in (int, float) or bpw not in VALID_TARGET_BPW:
        raise ValueError(f"非対応の bpw 指定です: {bpw}")
    if type(head_bits) is not int or head_bits != 6:
        raise ValueError(f"非対応の head_bits 指定です: {head_bits}")
    proj_map = {} if projection_bpw is None else dict(projection_bpw)
    for name, rate in proj_map.items():
        if name not in PROJECTION_BPW_NAMES or type(rate) is not int or rate not in VALID_INT_BITS:
            raise ValueError(f"射影レートの指定が不正です: {name}={rate}")

    base_non_expert = 4 if bpw == 3.5 else int(bpw)
    plan = {}
    for key in linear_keys:
        if key == "lm_head":
            plan[key] = head_bits
        elif ".mlp.experts." in key:
            if expert_bits is not None and key in expert_bits:
                eb = expert_bits[key]
                if type(eb) is not int or eb not in VALID_INT_BITS:
                    raise ValueError(f"expert ビット幅が不正です: {key}={eb}")
                plan[key] = eb
            else:
                plan[key] = base_non_expert
        else:
            plan[key] = base_non_expert

    matched = set()
    explicit_protected = set()
    for key in plan:
        if key == "lm_head":
            continue
        is_attn, is_attn_q, is_attn_kvo, is_shared = classify_target_roles(key)
        tail = key.rsplit(".", 1)[-1].removesuffix("_proj")
        if tail in _GENERIC_PROJECTION_NAMES and tail in proj_map:
            plan[key] = proj_map[tail]
            matched.add(tail)
        if is_shared and "shared_expert" in proj_map:
            plan[key] = proj_map["shared_expert"]
            matched.add("shared_expert")
            explicit_protected.add(key)
        if is_attn and "attn" in proj_map:
            plan[key] = proj_map["attn"]
            matched.add("attn")
            explicit_protected.add(key)
        if is_attn_q and "attn_q" in proj_map:
            plan[key] = proj_map["attn_q"]
            matched.add("attn_q")
            explicit_protected.add(key)
        if is_attn_kvo and "attn_kvo" in proj_map:
            plan[key] = proj_map["attn_kvo"]
            matched.add("attn_kvo")
            explicit_protected.add(key)
    if matched != set(proj_map):
        raise ValueError(f"対象のない射影: {sorted(set(proj_map) - matched)}")

    if min_attn_shared_5bit:
        for key, bits in list(plan.items()):
            if key == "lm_head" or key in explicit_protected:
                continue
            if is_protected_hy4_key(key) and bits < 5:
                plan[key] = 5

    return plan


def summarize_bit_plan(plan: dict[str, int], specs: dict[str, tuple[int, int]]) -> dict:
    by_bits = {}
    protected_attn = 0
    protected_shared = 0
    routed_experts = 0
    decoder_weights = 0
    decoder_code_bits = 0
    for key, bits in plan.items():
        by_bits[str(bits)] = by_bits.get(str(bits), 0) + 1
        if is_protected_attn_key(key):
            protected_attn += 1
        elif is_shared_expert_key(key):
            protected_shared += 1
        elif ".mlp.experts." in key:
            routed_experts += 1
        if key != "lm_head" and key in specs:
            k, n = specs[key]
            numel = k * n
            decoder_weights += numel
            decoder_code_bits += numel * bits
    return {
        "total_linears": len(plan),
        "protected_attn": protected_attn,
        "protected_shared_experts": protected_shared,
        "protected_total": protected_attn + protected_shared,
        "routed_experts": routed_experts,
        "by_bits": dict(sorted(by_bits.items(), key=lambda kv: int(kv[0]))),
        "decoder_quantized_weights": decoder_weights,
        "decoder_code_bpw": (decoder_code_bits / decoder_weights) if decoder_weights else 0.0,
    }


@dataclass
class ReuseArchive:
    directory: Path
    config: dict
    quant_config: dict
    weight_map: dict[str, str]
    shard_headers: dict[str, dict]
    mul1_values: dict[str, int | None]
    existing_expert_bits: dict[str, int]

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def tensor_meta(self, name: str) -> dict | None:
        shard = self.weight_map.get(name)
        if shard is None:
            return None
        return self.shard_headers[shard].get(name)

    def load_tensor(self, name: str, device="cpu") -> torch.Tensor:
        shard = self.weight_map[name]
        with safe_open(self.directory / shard, framework="pt", device="cpu") as f:
            return f.get_tensor(name).to(device)


@dataclass
class ReusePlan:
    reusable: set[str]
    requant: set[str]
    total: int
    reused_experts: int
    requant_experts: int


def inspect_reuse_dir(reuse_dir: Path) -> ReuseArchive:
    root = reuse_dir.resolve(strict=True)
    for required in ("config.json", "quantization_config.json", "model.safetensors.index.json", "conversion_report.json"):
        if not (root / required).is_file():
            raise ValueError(f"再利用元に必須ファイルがありません: {required}")
    config = read_json(root / "config.json")
    tc = validate_hy4_config(config)
    quant_config = read_json(root / "quantization_config.json")
    report = read_json(root / "conversion_report.json")
    quant_config.pop("tensor_storage", None)
    index = read_json(root / "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("再利用元の model.safetensors.index.json が不正です")

    for src in (quant_config, tc.get("quantization_config"), config.get("quantization_config"), report):
        if not isinstance(src, dict):
            continue
        if src.get("adapter"):
            raise ValueError("アダプター適用済みの EXL3 は再利用できません")
        if src.get("quant_method") not in (None, "exl3", "exl3_int8"):
            raise ValueError("再利用元の quant_method が exl3 ではありません")
        if "mul1_multiplier" in src and src["mul1_multiplier"] != MUL24_MULTIPLIER:
            raise ValueError("再利用元の mul1_multiplier が mul24 と一致しません")
        if "out_scales" in src and src["out_scales"] != "always":
            raise ValueError("再利用には out_scales == always が必要です")
    if quant_config.get("quant_method") not in ("exl3", "exl3_int8"):
        raise ValueError("再利用元の quantization_config.json の quant_method が exl3 ではありません")
    if quant_config.get("mul1_multiplier") != MUL24_MULTIPLIER:
        raise ValueError("再利用元の quantization_config.json の mul1_multiplier が不正です")
    if quant_config.get("out_scales") != "always":
        raise ValueError("再利用元の quantization_config.json の out_scales が always ではありません")

    shard_headers = {}
    shard_offsets = {}
    indexed_shards = set(weight_map.values())
    for shard in sorted(indexed_shards):
        if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"再利用元のシャード名が不正です: {shard}")
        path = safe_rel_path(root, shard)
        with safe_open(path, framework="pt", device="cpu"):
            pass
        header, offset = read_safetensors_header(path)
        shard_headers[shard] = header
        shard_offsets[shard] = offset
        for name in header:
            if name == "__metadata__":
                continue
            if name.endswith((".s0", ".mcg", ".rowblk_rates", ".rowblk_word_offs")):
                raise ValueError(f"再利用元に非対応のテンソルが含まれています: {name}")
            if weight_map.get(name) != shard:
                raise ValueError(f"再利用元の index と shard が一致しません: {name}")

    for path in root.glob("*.safetensors"):
        rel = path.name
        if rel not in shard_headers:
            raise ValueError(f"索引にない再利用元シャードです: {rel}")

    for name, shard in weight_map.items():
        if name not in shard_headers[shard]:
            raise ValueError(f"再利用元の shard にテンソルがありません: {name}")

    trellis_keys = [name[:-8] for name in weight_map if name.endswith(".trellis")]
    if not trellis_keys:
        raise ValueError("再利用元に有効な EXL3 テンソルが見つかりません")

    mul1_by_shard = {}
    for key in trellis_keys:
        mkey = key + ".mul1"
        shard = weight_map.get(mkey)
        if shard is None:
            raise ValueError(f"再利用元に .mul1 が不足しています: {key}")
        mul1_by_shard.setdefault(shard, []).append((key, mkey))

    mul1_values = {}
    for shard, entries in mul1_by_shard.items():
        header = shard_headers[shard]
        base_off = shard_offsets[shard]
        with (root / shard).open("rb") as f:
            for key, mkey in sorted(entries, key=lambda item: header[item[1]]["data_offsets"][0]):
                meta = header[mkey]
                beg, end = meta["data_offsets"]
                if meta["dtype"] != "I32" or meta["shape"] != [] or end - beg != 4:
                    raise ValueError(f"再利用元の .mul1 の型・形状が不正です: {key}")
                f.seek(base_off + beg)
                raw = f.read(4)
                val = struct.unpack("<I", raw)[0] if len(raw) == 4 else None
                if val != MUL24_MULTIPLIER:
                    raise ValueError(f"再利用元の mul1 multiplier が一致しません: {key}")
                mul1_values[key] = val

    existing_expert_bits = {}
    for key in trellis_keys:
        if ".mlp.experts." not in key:
            continue
        meta = shard_headers[weight_map[key + ".trellis"]][key + ".trellis"]
        shape = meta.get("shape", [])
        if meta.get("dtype") == "I16" and len(shape) == 3 and shape[2] % 16 == 0:
            existing_expert_bits[key] = shape[2] // 16

    return ReuseArchive(
        directory=root,
        config=config,
        quant_config=quant_config,
        weight_map=weight_map,
        shard_headers=shard_headers,
        mul1_values=mul1_values,
        existing_expert_bits=existing_expert_bits,
    )


def source_layout(model, bf16_index, specs, tc):
    layout = {}
    for shard in set(bf16_index.values()):
        with safe_open(safe_rel_path(model.resolve(), shard), framework="pt", device="cpu") as src:
            for key in src.keys():
                if bf16_index.get(key) != shard:
                    raise ValueError(f"BF16 の索引とシャードが一致しません: {key}")
                view = src.get_slice(key)
                layout[key] = view.get_dtype(), view.get_shape()
    if layout.keys() != bf16_index.keys():
        raise ValueError("BF16 の索引に存在しないテンソルが指定されています")
    for key, (k, n) in specs.items():
        shape = [n, k]
        tensor = key + ".weight"
        if ".mlp.experts." in key and tensor not in layout:
            prefix, _, projection = key.rsplit(".", 2)
            down = projection == "down_proj"
            tensor = prefix + (".down_proj" if down else ".gate_up_proj")
            shape = [tc["n_routed_experts"], n if down else 2 * n, k]
        if layout.get(tensor) != ("BF16", shape):
            raise ValueError(f"BF16 射影の型または形状が不正です: {tensor}")
        bias = key + ".bias"
        if bias in layout and layout[bias] != ("BF16", [n]):
            raise ValueError(f"BF16 バイアスの型または形状が不正です: {bias}")
    return layout


def check_reuse_inputs(tc, reuse, layout, specs):
    source_config = text_config_of(reuse.config)
    if any(source_config.get(k) != v for k, v in tc.items() if k not in ("quantization_config", "_name_or_path")):
        raise ValueError("BF16 元モデルと再利用元のテキスト設定が一致しません")
    for key in reuse.weight_map:
        if key.endswith((".weight", ".int8_w32", ".int8_w32_scales")) and _tensor_stem(key) in specs:
            if not key.endswith(".weight") or reuse.has_tensor(_tensor_stem(key) + ".trellis"):
                raise ValueError(f"線形射影の格納形式が競合しています: {key}")
    extra = set(reuse.mul1_values) - specs.keys()
    if extra:
        raise ValueError(f"再利用元に未知の量子化行列があります: {min(extra)}")

    def require(key, dtype, shape):
        meta = reuse.tensor_meta(key)
        if meta is None or meta["dtype"] != dtype or meta["shape"] != shape:
            raise ValueError(f"再利用テンソルの型または形状が不正です: {key}")

    vocab, hidden = tc["vocab_size"], tc["hidden_size"]
    embed = "model.embed_tokens"
    if any(reuse.has_tensor(embed + s) for s in (".int8_w32", ".int8_w32_scales")):
        if reuse.has_tensor(embed + ".weight") or hidden % 32:
            raise ValueError("int8_w32 埋め込みの形式が不正です")
        require(embed + ".int8_w32", "I8", [vocab, hidden])
        require(embed + ".int8_w32_scales", "F16", [vocab, hidden // 32])
        scales = reuse.load_tensor(embed + ".int8_w32_scales")
        if not torch.isfinite(scales).all() or (scales < 0).any():
            raise ValueError("int8_w32 埋め込みのスケールが不正です")
    else:
        require(embed + ".weight", "BF16", [vocab, hidden])

    for layer in tc.get("engram_layer_ids", []):
        key = f"model.layers.{layer - 1}.engram_layer.multi_head_embedding.embedding.weight"
        rows = sum(map(sum, tc["engram_layer_head_vocab_sizes"][str(layer)]))
        width = tc["engram_n_embed_per_ngram"] // tc["engram_n_head_per_ngram"]
        if reuse.has_tensor(key + ".scale") or (reuse.tensor_meta(key) or {}).get("dtype") == "F8_E4M3":
            require(key, "F8_E4M3", [rows, width])
            require(key + ".scale", "BF16", [rows, 1])
            if any(reuse.weight_map[t] != key + ".fp8.safetensors" for t in (key, key + ".scale")):
                raise ValueError(f"FP8 Engram 表のシャードが不正です: {key}")
        else:
            require(key, "BF16", [rows, width])

    for key, (dtype, shape) in layout.items():
        if key.startswith(("vit.", "model.dfly_layers.")) or ".mlp.experts." in key:
            continue
        if key == embed + ".weight" or _tensor_stem(key) in specs:
            continue
        if ".engram_layer.multi_head_embedding." not in key:
            require(key, dtype, shape)


def plan_hy4_reuse(
    specs: dict[str, tuple[int, int]],
    plan: dict[str, int],
    reuse: ReuseArchive,
    bf16_index: dict[str, str],
    bf16_dir: Path,
) -> ReusePlan:
    reusable = set()
    requant = set()
    for key, target_bits in plan.items():
        k, n = specs[key]
        pk, pn = pad128(k), pad128(n)
        if any(not reuse.has_tensor(key + s) for s in REQUIRED_EXL3_SUFFIXES):
            requant.add(key)
            continue
        if reuse.mul1_values.get(key) != MUL24_MULTIPLIER:
            raise ValueError(f"再利用元の mul1 multiplier が一致しません: {key}")
        suh_meta = reuse.tensor_meta(key + ".suh")
        svh_meta = reuse.tensor_meta(key + ".svh")
        tr_meta = reuse.tensor_meta(key + ".trellis")
        if (
            suh_meta is None
            or svh_meta is None
            or tr_meta is None
            or suh_meta["dtype"] != "F16"
            or svh_meta["dtype"] != "F16"
            or suh_meta["shape"] != [pk]
            or svh_meta["shape"] != [pn]
            or tr_meta["dtype"] != "I16"
            or tr_meta["shape"] != [pk // 16, pn // 16, 16 * target_bits]
        ):
            requant.add(key)
            continue
        if ".mlp.experts." not in key:
            storage = reuse.quant_config.get("linear_storage", {}).get(key + ".weight", {})
            if (storage.get("original_shape") != [k, n] or storage.get("padded_shape") != [pk, pn]
                    or storage.get("bits") != target_bits):
                requant.add(key)
                continue
        bias_key = key + ".bias"
        has_src_bias = bias_key in bf16_index
        has_reuse_bias = reuse.has_tensor(bias_key)
        if has_src_bias != has_reuse_bias:
            requant.add(key)
            continue
        if has_src_bias:
            b_meta = reuse.tensor_meta(bias_key)
            if b_meta is None or b_meta["shape"] != [n] or b_meta["dtype"] not in ("F16", "BF16"):
                requant.add(key)
                continue
            with safe_open(bf16_dir / bf16_index[bias_key], framework="pt", device="cpu") as f:
                src_b = f.get_tensor(bias_key)
            reuse_b = reuse.load_tensor(bias_key, "cpu")
            if (src_b.dtype != reuse_b.dtype or not torch.isfinite(reuse_b).all()
                    or not torch.equal(src_b.view(torch.int16), reuse_b.view(torch.int16))):
                requant.add(key)
                continue
        reusable.add(key)

    scales_by_shard = {}
    for key in sorted(reusable):
        for suffix in (".suh", ".svh"):
            name = key + suffix
            scales_by_shard.setdefault(reuse.weight_map[name], []).append((key, name))
    for shard, entries in scales_by_shard.items():
        with safe_open(reuse.directory / shard, framework="pt", device="cpu") as f:
            for key, name in entries:
                if not torch.isfinite(f.get_tensor(name)).all():
                    reusable.discard(key)
                    requant.add(key)

    reused_experts = sum(1 for k in reusable if ".mlp.experts." in k)
    requant_experts = sum(1 for k in requant if ".mlp.experts." in k)
    return ReusePlan(
        reusable=reusable,
        requant=requant,
        total=len(plan),
        reused_experts=reused_experts,
        requant_experts=requant_experts,
    )


class _TokenizerAdapter:
    def __init__(self, tokenizer_path: Path, bos_id: int | None, eos_id: int | None, vocab_size: int):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.actual_vocab_size = vocab_size

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> torch.Tensor:
        ids = list(self.tok.encode(text, add_special_tokens=False).ids)
        if add_bos and self.bos_id is not None:
            ids = [self.bos_id] + ids
        if add_eos and self.eos_id is not None:
            ids = ids + [self.eos_id]
        return torch.tensor([ids], dtype=torch.long)


def load_calibration_ids(
    model_dir: Path,
    tc: dict,
    cal_rows: int,
    cal_cols: int,
    *,
    seed: int = 0,
    calibration_path: Path | None = None,
) -> torch.Tensor:
    if cal_rows < 1 or cal_cols < 1:
        raise ValueError("cal_rows と cal_cols は正の整数を指定してください")
    vocab_size = int(tc["vocab_size"])
    if calibration_path is not None:
        packed = load_file(str(calibration_path))["input_ids"]
        if packed.dtype not in (torch.int32, torch.int64, torch.int16, torch.uint8):
            raise ValueError("校正トークン ID には整数テンソルが必要です")
        if packed.ndim != 2 or packed.shape[0] < cal_rows or packed.shape[1] < cal_cols:
            raise ValueError(f"校正ファイル形状が不足しています: {tuple(packed.shape)} < ({cal_rows}, {cal_cols})")
        ids = packed[:cal_rows, :cal_cols].to(torch.long).contiguous()
        if ids.min().item() < 0 or ids.max().item() >= vocab_size:
            raise ValueError("校正トークン ID が vocab_size の範囲外です")
        return ids

    cal_mod = _load_module("_hy4_exl3_cal", EXL3_ROOT / "exllamav3/conversion/calibration_data.py")
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise ValueError(f"tokenizer.json が見つかりません: {tok_path}")
    adapter = _TokenizerAdapter(tok_path, tc.get("bos_token_id"), tc.get("eos_token_id"), vocab_size)
    old_seed = os.environ.get("SHELF_QUANTIZE_SEED")
    os.environ["SHELF_QUANTIZE_SEED"] = str(seed)
    try:
        rows = cal_mod.get_default_calibration({"cal_rows": cal_rows, "cal_cols": cal_cols}, adapter)
    finally:
        if old_seed is None:
            os.environ.pop("SHELF_QUANTIZE_SEED", None)
        else:
            os.environ["SHELF_QUANTIZE_SEED"] = old_seed
    ids = torch.cat(rows, dim=0).to(torch.long).contiguous()
    if ids.shape != (cal_rows, cal_cols) or ids.min().item() < 0 or ids.max().item() >= vocab_size:
        raise ValueError("生成した校正トークンが不正です")
    return ids


def rotate_rope(x: torch.Tensor, pos: torch.Tensor, theta: float, rope_dim: int) -> torch.Tensor:
    f = torch.arange(0, rope_dim, 2, device=x.device, dtype=torch.float32) / rope_dim
    phase = pos[:, None].float() / (theta ** f)
    tail = x[..., -rope_dim:]
    pairs = tail.reshape(len(x), -1, rope_dim // 2, 2)
    c, s = phase.cos().to(x.dtype)[:, None], phase.sin().to(x.dtype)[:, None]
    a, b = pairs.float().unbind(-1)
    rotated = torch.stack((a * c - b * s, b * c + a * s), -1).to(x.dtype).reshape_as(tail)
    return torch.cat((x[..., :-rope_dim], rotated), -1)


def source_identity(root: Path, names: set[str]) -> str:
    digest = hashlib.sha256(str(root.resolve()).encode())
    for name in sorted(names):
        stat = safe_rel_path(root.resolve(), name).stat()
        digest.update(repr((name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)).encode())
    return digest.hexdigest()


def matrix_seed(base_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def default_quantize_matrix(
    name: str,
    weight_kn: torch.Tensor,
    hessian: torch.Tensor,
    sample_count: int,
    bits: int,
    *,
    seed: int,
    sigma_reg: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if str(EXL3_ROOT) not in sys.path:
        sys.path.insert(0, str(EXL3_ROOT))
    from exllamav3.modules.quant.exl3_lib.quantize import codebook_mul1_mult, quantize_exl3

    if codebook_mul1_mult != MUL24_MULTIPLIER:
        raise ValueError("mul24 拡張が必要です")

    k, n = weight_kn.shape
    w = weight_kn.to(device=device, dtype=torch.float32).contiguous()
    h = hessian.to(device=device, dtype=torch.float32).contiguous()
    if not torch.isfinite(h).all() or not h.diagonal().gt(0).any():
        raise ValueError(f"校正 Hessian が不正です: {name}")
    asym = (h - h.T).abs().max() / h.diagonal().max().clamp_min(1e-12)
    if asym.item() > 1e-4:
        raise ValueError(f"校正 Hessian が非対称です: {name} ({asym.item()})")
    h = 0.5 * (h + h.T)
    if k % 128 or n % 128:
        w = F.pad(w, (0, -n % 128, 0, -k % 128))
        h = F.pad(h, (0, -k % 128, 0, -k % 128))
    data = {
        "H": h,
        "first_key": name,
        "count": int(sample_count),
        "finalized": False,
        "num_total": int(sample_count) * k,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=device),
        "device": device,
    }
    opts = {
        "seed": seed,
        "K": bits,
        "devices": [device],
        "device_ratios": None,
        "apply_out_scales": True,
        "mul1": True,
        "sigma_reg": sigma_reg,
    }
    _, _, packed = quantize_exl3(w, data, opts, False)
    if opts.get("q_fallback") or int(packed["mul1"].item()) != MUL24_MULTIPLIER:
        raise ValueError(f"量子化に失敗しました: {name}")
    tensors = {f"{name}.{tk}": tv.cpu().contiguous() for tk, tv in packed.items()}
    return tensors


class _SourceStore:
    def __init__(self, model_dir: Path, index_map: dict[str, str]):
        self.model_dir = model_dir
        self.index_map = index_map

    def has(self, key: str) -> bool:
        return key in self.index_map

    def get(self, key: str, device: torch.device) -> torch.Tensor:
        with safe_open(self.model_dir / self.index_map[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).to(device)


class _Hy4Calibrator:
    def __init__(
        self,
        *,
        model_dir: Path,
        tc: dict,
        bf16_index: dict[str, str],
        specs: dict[str, tuple[int, int]],
        plan: dict[str, int],
        reuse: ReuseArchive | None,
        reusable: set[str],
        requant: set[str],
        engram_dir: Path | None,
        work_dir: Path,
        device: torch.device,
        seed: int,
        sigma_reg: float,
        quantize_fn,
    ):
        self.model_dir = model_dir
        self.tc = tc
        self.src = _SourceStore(model_dir, bf16_index)
        self.specs = specs
        self.plan = plan
        self.reuse = reuse
        self.reusable = reusable
        self.requant = requant
        self.engram_dir = engram_dir
        self.work_dir = work_dir
        self.device = device
        self.seed = seed
        self.sigma_reg = sigma_reg
        self.quantize_fn = quantize_fn

        self.num_layers = int(tc["num_hidden_layers"])
        self.hidden = int(tc["hidden_size"])
        self.hc_mult = int(tc.get("hc_mult", 4))
        self.kv_rank = int(tc.get("kv_lora_rank", 512))
        self.qk_nope = int(tc.get("qk_nope_head_dim", 192))
        self.qk_rope = int(tc.get("qk_rope_head_dim", 64))
        self.qk_dim = int(tc.get("qk_head_dim", self.qk_nope + self.qk_rope))
        self.v_dim = int(tc.get("v_head_dim", 256))
        self.dsa_heads = int(tc["num_attention_heads"])
        self.swa_heads = int(tc.get("swa_num_attention_heads", self.dsa_heads))
        self.idx_heads = int(tc.get("compressed_indexer_num_attention_heads", tc.get("index_n_heads", 16)))
        self.idx_dim = int(tc.get("compressed_indexer_head_dim", tc.get("index_head_dim", 128)))
        self.idx_topk = int(tc.get("compressed_indexer_candidate_topk", tc.get("index_topk", 2048)))
        self.sliding_window = int(tc.get("sliding_window", 512))
        self.rms_eps = float(tc.get("rms_norm_eps", 1e-5))
        self.n_experts = int(tc.get("n_routed_experts", 512))
        self.topk_experts = int(tc.get("num_experts_per_tok", 16))
        self.routed_scale = float(tc.get("routed_scaling_factor", 3.998))
        self.swiglu_limit = float(tc.get("swiglu_limit", 10.0))
        self.layer_types = tc["layer_types"]
        self.mlp_types = hy4_mlp_layer_types(tc)
        self.engram_ids = set(tc.get("engram_layer_ids", []))
        self.rope_params = tc.get("rope_parameters", {})
        self.capture = True
        self.quant_files: dict[str, Path] = {}
        self.expert_fallbacks = 0
        self.routed_tokens = 0

    def _theta(self, sliding: bool) -> float:
        key = "sliding_attention" if sliding else "deepseek_sparse_attention"
        entry = self.rope_params.get(key)
        if isinstance(entry, dict) and "rope_theta" in entry:
            return float(entry["rope_theta"])
        return 10000.0 if sliding else 10000000.0

    def _raw(self, key: str) -> torch.Tensor:
        if self.reuse and not self.capture:
            return self.reuse.load_tensor(key, self.device)
        return self.src.get(key, self.device)

    def _bf16_linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        w = self.src.get(name + ".weight", self.device)
        b = self.src.get(name + ".bias", self.device) if self.src.has(name + ".bias") else None
        y = F.linear(x.to(w.dtype), w)
        return y if b is None else y + b

    def _forward_linear(self, name: str, x: torch.Tensor, cache: dict) -> torch.Tensor:
        if self.capture:
            return self._bf16_linear(name, x)
        if name not in cache:
            if name in self.quant_files:
                tensors = load_file(str(self.quant_files[name]))
            else:
                tensors = {name + s: self.reuse.load_tensor(name + s) for s in REQUIRED_EXL3_SUFFIXES}
                if self.reuse.has_tensor(name + ".bias"):
                    tensors[name + ".bias"] = self.reuse.load_tensor(name + ".bias")
            proj = Projection(tensors[name + ".trellis"], tensors[name + ".suh"].to(self.device),
                              tensors[name + ".svh"].to(self.device), tensors[name + ".mul1"].item(),
                              self.specs[name][1])
            codes = unpack(proj.trellis.contiguous()).to(self.device)
            bias = tensors.get(name + ".bias")
            cache[name] = proj, codes, bias.to(self.device) if bias is not None else None
        proj, codes, bias = cache[name]
        result = proj.apply_codes(x, codes)
        return result if bias is None else result + bias

    def _quantize_from_h(
        self,
        layer_dir: Path,
        name: str,
        weight_nk: torch.Tensor,
        h: torch.Tensor,
        count: int,
    ):
        bits = self.plan[name]
        packed = self.quantize_fn(
            name=name,
            weight_kn=weight_nk.T.contiguous(),
            hessian=h,
            sample_count=count,
            bits=bits,
            seed=matrix_seed(self.seed, name),
            sigma_reg=self.sigma_reg,
            device=self.device,
        )
        bias = name + ".bias"
        if self.src.has(bias):
            packed[bias] = self.src.get(bias, torch.device("cpu"))
        path = layer_dir / f"{name}.safetensors"
        atomic_save_safetensors(packed, path)
        self.quant_files[name] = path

    def _engram_lookup(self, layer: int, ids: list[int]) -> torch.Tensor:
        prefix = f"model.layers.{layer}.engram_layer."
        key = prefix + "multi_head_embedding.embedding.weight"
        sizes = np.array(self.tc["engram_layer_head_vocab_sizes"][str(layer + 1)], dtype=np.int64).flatten()
        lut = self._raw(prefix + "lookup_table").cpu().numpy()
        bound = max(1, (2**63 - 1) // (int(lut.max()) + 1) // 2)
        rng = np.random.default_rng(int(self.tc.get("engram_seed", 0)) + 10007 * (layer + 1))
        mult = rng.integers(0, bound, 3, dtype=np.int64) * 2 + 1
        pad = int(self.tc.get("engram_pad_id", 120002))
        seq = np.array([pad, pad] + list(ids), dtype=np.int64)
        seq = np.where(seq < len(lut), seq, pad)
        compressed = lut[seq].astype(np.int64)
        pair = compressed[2:] * mult[0] ^ compressed[1:-1] * mult[1]
        triple = pair ^ compressed[:-2] * mult[2]
        n_heads_per = int(self.tc.get("engram_n_head_per_ngram", 8))
        mixed = np.stack((pair, triple), -1).repeat(n_heads_per, axis=-1)
        rows = torch.from_numpy(mixed % sizes + sizes.cumsum() - sizes)

        directory = self.reuse.directory if self.reuse else self.engram_dir
        fp8_path = directory / (key + ".fp8.safetensors") if directory else None
        if not self.capture and fp8_path is not None and fp8_path.is_file():
            with safe_open(fp8_path, framework="pt", device="cpu") as f:
                codes = f.get_tensor(key).view(torch.uint8)
                scales = f.get_tensor(key + ".scale")
            return (codes[rows].view(torch.float8_e4m3fn).bfloat16() * scales[rows]).to(self.device)
        table = self.reuse.load_tensor(key) if self.reuse and not self.capture else self.src.get(key, torch.device("cpu"))
        return table[rows].bfloat16().to(self.device)

    def _engram_features(self, layer: int, row_ids: list[int]) -> torch.Tensor:
        prefix = f"model.layers.{layer}.engram_layer."
        e = self._engram_lookup(layer, row_ids)
        n_heads = e.shape[1]
        norms = torch.stack([self._raw(prefix + f"lookup_per_head_norms.{h}.weight") for h in range(n_heads)])
        e = F.rms_norm(e, (e.size(-1),)).mul(norms).flatten(1)
        return e

    def _run_engram(self, layer: int, layer_dir: Path, states: list[torch.Tensor], input_ids: torch.Tensor, advance: bool):
        p = f"model.layers.{layer}.engram_layer."
        val_name = p + "value_proj"
        key_names = [p + f"key_projs.{h}" for h in range(self.hc_mult)]
        engram_linears = [val_name] + key_names
        need_quant = [k for k in engram_linears if k in self.requant]
        cache = {}

        if self.capture and need_quant:
            edim = hy4_engram_dim(self.tc)
            h_eng = torch.zeros((edim, edim), dtype=torch.float32, device=self.device)
            count = 0
            for r in range(len(states)):
                e = self._engram_features(layer, input_ids[r].tolist())
                ef = e.float()
                h_eng.addmm_(ef.T, ef)
                count += ef.shape[0]
            for name in need_quant:
                w_nk = self.src.get(name + ".weight", self.device)
                self._quantize_from_h(layer_dir, name, w_nk, h_eng, count)
            del h_eng

        if not advance:
            return

        pre_gamma = self._raw(p + "unified_pre_gamma")
        norm_keys = [self._raw(p + f"norm_key.{h}.weight") for h in range(self.hc_mult)]
        norm_queries = [self._raw(p + f"norm_query.{h}.weight") for h in range(self.hc_mult)]
        hc_scales = [self._raw(p + f"unified_per_hc_scales.{h}") for h in range(self.hc_mult)]
        inv_sqrt = self.hidden ** -0.5

        for r in range(len(states)):
            row_ids = input_ids[r].tolist()
            x = states[r].to(self.device)
            e = self._engram_features(layer, row_ids)
            v = self._forward_linear(val_name, e, cache)
            v = F.rms_norm(v, (v.size(-1),)) * pre_gamma
            streams = []
            for h in range(self.hc_mult):
                k_out = self._forward_linear(key_names[h], e, cache)
                k_out = F.rms_norm(k_out, (k_out.size(-1),), norm_keys[h])
                q_out = F.rms_norm(x[:, h], (x.size(-1),), norm_queries[h])
                dot = (k_out * q_out).sum(-1, keepdim=True) * inv_sqrt
                gate = (dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).sigmoid()
                streams.append(gate * v + hc_scales[h] * v)
            active = torch.tensor([t not in (120002, 120120, 120124) for t in row_ids], device=self.device)
            states[r] = (x + torch.stack(streams, 1).masked_fill(~active[:, None, None], 0)).cpu()
        cache.clear()

    def _mla_core(
        self,
        layer: int,
        z: torch.Tensor,
        qres: torch.Tensor,
        q: torch.Tensor,
        rotary: torch.Tensor,
        expanded: torch.Tensor,
        sliding: bool,
        use_quant: bool,
        cache: dict,
    ) -> torch.Tensor:
        p = f"model.layers.{layer}.self_attn."
        n_tok = len(z)
        heads = self.swa_heads if sliding else self.dsa_heads
        keys, values = expanded.reshape(n_tok, heads, self.qk_nope + self.v_dim).split((self.qk_nope, self.v_dim), -1)
        scale = self.qk_dim ** -0.5
        sinks = self._raw(p + "learnable_sink_param").reshape(heads, 1).float()
        pos = torch.arange(n_tok, device=self.device)

        if not sliding and n_tok > self.idx_topk:
            ip = p + "compressed_indexer."
            theta = self._theta(False)
            def index_linear(name, x):
                if not use_quant or self.reuse is None:
                    return self._bf16_linear(ip + name, x)
                w = self._raw(ip + name + ".weight")
                return F.linear(x.to(w.dtype), w)
            if use_quant:
                tk = self._forward_linear(ip + "token_key_projection", z, cache)
            else:
                tk = self._bf16_linear(ip + "token_key_projection", z)
            k_idx = rms(tk, self._raw(ip + "token_key_norm.weight"), self.rms_eps)
            q_idx = rotate_rope(
                index_linear("query_projection", qres).reshape(n_tok, self.idx_heads, self.idx_dim),
                pos,
                theta,
                self.qk_rope,
            )
            head_w = index_linear("head_weight_projection", z).float() * ((self.idx_heads * self.idx_dim) ** -0.5)
            n_groups = n_tok // 4
            groups = torch.empty((n_groups, self.idx_dim), dtype=k_idx.dtype, device=self.device)
            ape = self._raw(ip + "intra_group_ape")
            kn_w = self._raw(ip + "key_norm.weight")
            for g in range(n_groups):
                grp = k_idx[g * 4:(g + 1) * 4].float()
                gates = index_linear("key_gate_projection", grp).float() + ape
                pooled = (gates.softmax(0) * index_linear("key_value_projection", grp)).sum(0, keepdim=True)
                gkey = rms(pooled, kn_w, self.rms_eps).to(k_idx.dtype)
                groups[g] = rotate_rope(gkey, pos[g * 4:g * 4 + 1], theta, self.qk_rope)[0]
            out_list = []
            for t in range(n_tok):
                if t >= self.idx_topk:
                    dots_i = (q_idx[t].float() @ groups[:t // 4].float().T).relu()
                    sel = selected_tokens(head_w[t] @ dots_i, t, self.idx_topk)
                else:
                    sel = torch.arange(t + 1, device=self.device)
                dots = torch.einsum("hd,thd->ht", q[t, :, :self.qk_nope].float(), keys[sel].float())
                dots += q[t, :, self.qk_nope:].float() @ rotary[sel].float().T
                scores = (dots.to(q.dtype) * scale).float()
                prob = torch.cat((scores, sinks), -1).softmax(-1)[:, :-1].to(z.dtype)
                out_list.append(torch.einsum("ht,thd->hd", prob, values[sel]))
            return torch.stack(out_list).reshape(n_tok, heads * self.v_dim)

        dots = torch.einsum("shd,thd->hst", q[:, :, :self.qk_nope].float(), keys.float())
        dots += torch.einsum("shd,td->hst", q[:, :, self.qk_nope:].float(), rotary.float())
        scores = (dots.to(q.dtype) * scale).float()
        t_idx = pos[None, :]
        s_idx = pos[:, None]
        if sliding:
            mask = (t_idx > s_idx) | (s_idx - t_idx >= self.sliding_window)
        else:
            mask = t_idx > s_idx
        scores = scores.masked_fill(mask[None, :, :], -torch.inf)
        sink_col = sinks.unsqueeze(1).expand(heads, n_tok, 1)
        prob = torch.cat((scores, sink_col), -1).softmax(-1)[:, :, :-1].to(z.dtype)
        attn = torch.einsum("hst,thd->shd", prob, values)
        return attn.reshape(n_tok, heads * self.v_dim)

    def _run_attention(self, layer: int, layer_dir: Path, states: list[torch.Tensor], advance: bool = True):
        p = f"model.layers.{layer}."
        ap = p + "self_attn."
        sliding = self.layer_types[layer] == "sliding_attention"
        heads = self.swa_heads if sliding else self.dsa_heads
        theta = self._theta(sliding)
        attn_names = [
            ap + "q_a_proj",
            ap + "q_b_proj",
            ap + "kv_a_proj_with_mqa",
            ap + "kv_b_proj",
            ap + "linear_gate",
            ap + "o_proj",
        ]
        if not sliding:
            attn_names.append(ap + "compressed_indexer.token_key_projection")
        need_quant = [k for k in attn_names if k in self.requant]
        cache = {}

        hc_fn = self._raw(p + "hc_attn_layer.hc_pre.hc_fn")
        hc_scale = self._raw(p + "hc_attn_layer.hc_pre.hc_scale")
        hc_base = self._raw(p + "hc_attn_layer.hc_pre.hc_base")
        in_norm = self._raw(p + "input_layernorm.weight")
        qa_norm = self._raw(ap + "q_a_layernorm.weight")
        kva_norm = self._raw(ap + "kv_a_layernorm.weight")
        post_norm = self._raw(ap + "post_proj_norm.weight")

        if self.capture and need_quant:
            need_in = any(
                k in self.requant
                for k in (
                    ap + "q_a_proj",
                    ap + "kv_a_proj_with_mqa",
                    ap + "linear_gate",
                    ap + "compressed_indexer.token_key_projection",
                )
            )
            need_qb = (ap + "q_b_proj") in self.requant
            need_kvb = (ap + "kv_b_proj") in self.requant
            need_o = (ap + "o_proj") in self.requant
            need_mla = need_o

            q_rank = self.specs[ap + "q_b_proj"][0]
            h_in = torch.zeros((self.hidden, self.hidden), dtype=torch.float32, device=self.device) if need_in else None
            h_qb = torch.zeros((q_rank, q_rank), dtype=torch.float32, device=self.device) if need_qb else None
            h_kvb = torch.zeros((self.kv_rank, self.kv_rank), dtype=torch.float32, device=self.device) if need_kvb else None
            o_in = heads * self.v_dim
            h_o = torch.zeros((o_in, o_in), dtype=torch.float32, device=self.device) if need_o else None
            count = 0

            for r in range(len(states)):
                x = states[r].to(self.device)
                merged, _ = collapse(x, hc_fn, hc_scale, hc_base)
                z = rms(merged, in_norm, self.rms_eps)
                zf = z.float()
                count += zf.shape[0]
                if h_in is not None:
                    h_in.addmm_(zf.T, zf)
                qres = None
                if need_qb or need_mla:
                    qres = rms(self._bf16_linear(ap + "q_a_proj", z), qa_norm, self.rms_eps)
                    if h_qb is not None:
                        qf = qres.float()
                        h_qb.addmm_(qf.T, qf)
                latent = None
                rotary = None
                if need_kvb or need_mla:
                    kv = self._bf16_linear(ap + "kv_a_proj_with_mqa", z)
                    latent = rms(kv[:, :self.kv_rank], kva_norm, self.rms_eps)
                    if h_kvb is not None:
                        lf = latent.float()
                        h_kvb.addmm_(lf.T, lf)
                    if need_mla:
                        pos = torch.arange(len(z), device=self.device)
                        rotary = rotate_rope(kv[:, self.kv_rank:], pos, theta, self.qk_rope)
                if need_mla:
                    pos = torch.arange(len(z), device=self.device)
                    q = rotate_rope(
                        self._bf16_linear(ap + "q_b_proj", qres).reshape(len(z), heads, self.qk_dim),
                        pos,
                        theta,
                        self.qk_rope,
                    )
                    expanded = self._bf16_linear(ap + "kv_b_proj", latent)
                    attn_out = self._mla_core(layer, z, qres, q, rotary, expanded, sliding, False, cache)
                    gated = attn_out * self._bf16_linear(ap + "linear_gate", z).sigmoid()
                    gf = gated.float()
                    h_o.addmm_(gf.T, gf)

            h_map = {
                ap + "q_a_proj": h_in,
                ap + "kv_a_proj_with_mqa": h_in,
                ap + "linear_gate": h_in,
                ap + "compressed_indexer.token_key_projection": h_in,
                ap + "q_b_proj": h_qb,
                ap + "kv_b_proj": h_kvb,
                ap + "o_proj": h_o,
            }
            for name in need_quant:
                w_nk = self.src.get(name + ".weight", self.device)
                self._quantize_from_h(layer_dir, name, w_nk, h_map[name], count)
            del h_in, h_qb, h_kvb, h_o, h_map

        if advance:
            for r in range(len(states)):
                x = states[r].to(self.device)
                merged, post = collapse(x, hc_fn, hc_scale, hc_base)
                z = rms(merged, in_norm, self.rms_eps)
                pos = torch.arange(len(z), device=self.device)
                qres = rms(self._forward_linear(ap + "q_a_proj", z, cache), qa_norm, self.rms_eps)
                q = rotate_rope(
                    self._forward_linear(ap + "q_b_proj", qres, cache).reshape(len(z), heads, self.qk_dim),
                    pos,
                    theta,
                    self.qk_rope,
                )
                kv = self._forward_linear(ap + "kv_a_proj_with_mqa", z, cache)
                latent = rms(kv[:, :self.kv_rank], kva_norm, self.rms_eps)
                rotary = rotate_rope(kv[:, self.kv_rank:], pos, theta, self.qk_rope)
                if not self.capture:
                    width = min(256, self.kv_rank)
                    latent = decode(encode(latent, width, 29), width, 29).reshape_as(latent)
                    rotary = decode(encode(rotary, self.qk_rope, 11), self.qk_rope, 11)
                expanded = self._forward_linear(ap + "kv_b_proj", latent, cache)
                attn_out = self._mla_core(layer, z, qres, q, rotary, expanded, sliding, not self.capture, cache)
                gated = attn_out * self._forward_linear(ap + "linear_gate", z, cache).sigmoid()
                val = rms(self._forward_linear(ap + "o_proj", gated, cache), post_norm, self.rms_eps)
                states[r] = (post[..., None] * val[:, None].float() + x.float()).to(x.dtype).cpu()
        cache.clear()

    def _run_dense_mlp(self, layer: int, layer_dir: Path, states: list[torch.Tensor], advance: bool):
        p = f"model.layers.{layer}."
        mp = p + "mlp."
        names = [mp + "gate_proj", mp + "up_proj", mp + "down_proj"]
        need_quant = [k for k in names if k in self.requant]
        cache = {}

        hc_fn = self._raw(p + "hc_mlp_layer.hc_pre.hc_fn")
        hc_scale = self._raw(p + "hc_mlp_layer.hc_pre.hc_scale")
        hc_base = self._raw(p + "hc_mlp_layer.hc_pre.hc_base")
        in_norm = self._raw(p + "post_attention_layernorm.weight")
        post_norm = self._raw(mp + "post_fc2_norm.weight")

        if self.capture and need_quant:
            need_in = (mp + "gate_proj") in self.requant or (mp + "up_proj") in self.requant
            need_down = (mp + "down_proj") in self.requant
            inter = self.specs[mp + "down_proj"][0]
            h_in = torch.zeros((self.hidden, self.hidden), dtype=torch.float32, device=self.device) if need_in else None
            h_down = torch.zeros((inter, inter), dtype=torch.float32, device=self.device) if need_down else None
            count = 0
            for r in range(len(states)):
                x = states[r].to(self.device)
                merged, _ = collapse(x, hc_fn, hc_scale, hc_base)
                z = rms(merged, in_norm, self.rms_eps)
                zf = z.float()
                count += zf.shape[0]
                if h_in is not None:
                    h_in.addmm_(zf.T, zf)
                if h_down is not None:
                    mid = F.silu(self._bf16_linear(mp + "gate_proj", z)) * self._bf16_linear(mp + "up_proj", z)
                    mf = mid.float()
                    h_down.addmm_(mf.T, mf)
            for name in need_quant:
                h_cur = h_down if name.endswith(".down_proj") else h_in
                self._quantize_from_h(layer_dir, name, self.src.get(name + ".weight", self.device), h_cur, count)
            del h_in, h_down

        if advance:
            for r in range(len(states)):
                x = states[r].to(self.device)
                merged, post = collapse(x, hc_fn, hc_scale, hc_base)
                z = rms(merged, in_norm, self.rms_eps)
                gate = self._forward_linear(mp + "gate_proj", z, cache)
                up = self._forward_linear(mp + "up_proj", z, cache)
                down = self._forward_linear(mp + "down_proj", F.silu(gate) * up, cache)
                val = rms(down, post_norm, self.rms_eps)
                states[r] = (post[..., None] * val[:, None].float() + x.float()).to(x.dtype).cpu()
        cache.clear()

    def _load_bf16_expert(self, layer: int, expert: int, kind: str) -> torch.Tensor:
        mp = f"model.layers.{layer}.mlp.experts."
        split_key = f"{mp}{expert}.{kind}_proj.weight"
        if self.src.has(split_key):
            return self.src.get(split_key, self.device)
        if kind == "down":
            with safe_open(self.model_dir / self.src.index_map[mp + "down_proj"], framework="pt", device="cpu") as f:
                return f.get_slice(mp + "down_proj")[expert].to(self.device)
        with safe_open(self.model_dir / self.src.index_map[mp + "gate_up_proj"], framework="pt", device="cpu") as f:
            gu = f.get_slice(mp + "gate_up_proj")[expert].to(self.device)
        mid = gu.shape[0] // 2
        return (gu[:mid] if kind == "gate" else gu[mid:]).contiguous()

    def _run_sparse_mlp(self, layer: int, layer_dir: Path, states: list[torch.Tensor], advance: bool):
        p = f"model.layers.{layer}."
        mp = p + "mlp."
        sp = mp + "shared_experts."
        rd_name = mp + "routed_expert_down_proj"
        ru_name = mp + "routed_expert_up_proj"
        sh_gate, sh_up, sh_down = sp + "gate_proj", sp + "up_proj", sp + "down_proj"
        exp_names = [f"{mp}experts.{e}.{kind}_proj" for e in range(self.n_experts) for kind in ("gate", "up", "down")]
        need_experts = [k for k in exp_names if k in self.requant]
        need_shared_in = sh_gate in self.requant or sh_up in self.requant or rd_name in self.requant
        need_shared_down = sh_down in self.requant
        need_routed_up = ru_name in self.requant
        cache = {}

        hc_fn = self._raw(p + "hc_mlp_layer.hc_pre.hc_fn")
        hc_scale = self._raw(p + "hc_mlp_layer.hc_pre.hc_scale")
        hc_base = self._raw(p + "hc_mlp_layer.hc_pre.hc_base")
        in_norm = self._raw(p + "post_attention_layernorm.weight")
        combine_norm = self._raw(mp + "combine_output_norm.weight")
        router_w = self._raw(mp + "gate.weight").float()
        router_bias = self._raw(mp + "gate.e_score_correction_bias").float()

        if self.capture and (need_shared_in or need_shared_down):
            sh_inter = self.specs[sh_down][0]
            h_in = torch.zeros((self.hidden, self.hidden), dtype=torch.float32, device=self.device) if need_shared_in else None
            h_sh_down = torch.zeros((sh_inter, sh_inter), dtype=torch.float32, device=self.device) if need_shared_down else None
            count = 0
            for r in range(len(states)):
                x = states[r].to(self.device)
                merged, _ = collapse(x, hc_fn, hc_scale, hc_base)
                z = rms(merged, in_norm, self.rms_eps)
                zf = z.float()
                count += zf.shape[0]
                if h_in is not None:
                    h_in.addmm_(zf.T, zf)
                if h_sh_down is not None:
                    mid = F.silu(self._bf16_linear(sh_gate, z)) * self._bf16_linear(sh_up, z)
                    mf = mid.float()
                    h_sh_down.addmm_(mf.T, mf)
            for name in (sh_gate, sh_up, rd_name):
                if name in self.requant:
                    self._quantize_from_h(layer_dir, name, self.src.get(name + ".weight", self.device), h_in, count)
            if need_shared_down:
                self._quantize_from_h(layer_dir, sh_down, self.src.get(sh_down + ".weight", self.device), h_sh_down, count)
            del h_in, h_sh_down

        if self.capture and (need_experts or need_routed_up):
            routed_hidden = self.specs[rd_name][1]
            moe_inter = self.specs[f"{mp}experts.0.down_proj"][0]
            latents = []
            top_ids_list = []
            top_probs_list = []
            for r in range(len(states)):
                x = states[r].to(self.device)
                merged, _ = collapse(x, hc_fn, hc_scale, hc_base)
                z = rms(merged, in_norm, self.rms_eps)
                scores = F.linear(z.float(), router_w).sigmoid()
                ids = (scores + router_bias).topk(self.topk_experts).indices
                prob = scores.gather(1, ids)
                prob = prob / (prob.sum(-1, keepdim=True) + 1e-20) * self.routed_scale
                latents.append(self._bf16_linear(rd_name, z).cpu())
                top_ids_list.append(ids.cpu())
                top_probs_list.append(prob.cpu())
            all_lat = torch.cat(latents, dim=0)
            all_ids = torch.cat(top_ids_list, dim=0)
            all_probs = torch.cat(top_probs_list, dim=0)
            self.routed_tokens += int(all_ids.numel())
            h_ru = torch.zeros((routed_hidden, routed_hidden), dtype=torch.float32, device=self.device) if need_routed_up else None
            combined_all = torch.zeros_like(all_lat) if need_routed_up else None
            exp_h_in = {}
            exp_h_down = {}
            exp_counts = {}
            mean_h_in = torch.zeros((routed_hidden, routed_hidden), dtype=torch.float32, device=self.device)
            mean_h_down = torch.zeros((moe_inter, moe_inter), dtype=torch.float32, device=self.device)
            total_exp_count = 0
            for e in range(self.n_experts):
                tok_idx, slot_idx = torch.where(all_ids == e)
                cnt = int(tok_idx.numel())
                exp_counts[e] = cnt
                if cnt == 0:
                    continue
                inp = all_lat[tok_idx].to(self.device)
                wg = self._load_bf16_expert(layer, e, "gate")
                wu = self._load_bf16_expert(layer, e, "up")
                gate = F.linear(inp.to(wg.dtype), wg).clamp_max(self.swiglu_limit)
                up = F.linear(inp.to(wu.dtype), wu).clamp(-self.swiglu_limit, self.swiglu_limit)
                mid = F.silu(gate) * up
                if need_experts:
                    inpf = inp.float()
                    hi = inpf.T @ inpf
                    if f"{mp}experts.{e}.gate_proj" in self.requant or f"{mp}experts.{e}.up_proj" in self.requant:
                        exp_h_in[e] = hi.cpu()
                    mean_h_in.add_(hi)
                if need_experts:
                    midf = mid.float()
                    hd = midf.T @ midf
                    if f"{mp}experts.{e}.down_proj" in self.requant:
                        exp_h_down[e] = hd.cpu()
                    mean_h_down.add_(hd)
                total_exp_count += cnt
                if combined_all is not None:
                    wd = self._load_bf16_expert(layer, e, "down")
                    out_e = F.linear(mid.to(wd.dtype), wd)
                    w_tok = all_probs[tok_idx, slot_idx].to(self.device)[:, None]
                    combined_all.index_add_(0, tok_idx, (out_e * w_tok).to(combined_all.dtype).cpu())
            if combined_all is not None:
                cf = combined_all.to(self.device).float()
                h_ru.addmm_(cf.T, cf)
                self._quantize_from_h(layer_dir, ru_name, self.src.get(ru_name + ".weight", self.device), h_ru, cf.shape[0])
            if total_exp_count > 0:
                mean_h_in_unit = (mean_h_in / total_exp_count).cpu()
                mean_h_down_unit = (mean_h_down / total_exp_count).cpu()
            else:
                mean_h_in_unit = torch.eye(routed_hidden, dtype=torch.float32)
                mean_h_down_unit = torch.eye(moe_inter, dtype=torch.float32)
            for e in range(self.n_experts):
                cnt = exp_counts[e]
                need_e = [f"{mp}experts.{e}.{kind}_proj" for kind in ("gate", "up", "down") if f"{mp}experts.{e}.{kind}_proj" in self.requant]
                if not need_e:
                    continue
                if cnt < 1024:
                    self.expert_fallbacks += 1
                    deficit = 1024 - cnt
                    hi = exp_h_in.get(e, torch.zeros((routed_hidden, routed_hidden))) + mean_h_in_unit * deficit
                    hd = exp_h_down.get(e, torch.zeros((moe_inter, moe_inter))) + mean_h_down_unit * deficit
                    eff_cnt = 1024
                else:
                    hi = exp_h_in.get(e)
                    hd = exp_h_down.get(e)
                    eff_cnt = cnt
                for kind in ("gate", "up", "down"):
                    name = f"{mp}experts.{e}.{kind}_proj"
                    if name not in self.requant:
                        continue
                    w_nk = self._load_bf16_expert(layer, e, kind)
                    self._quantize_from_h(layer_dir, name, w_nk, hd if kind == "down" else hi, eff_cnt)
            del latents, top_ids_list, top_probs_list, all_lat, all_ids, all_probs, exp_h_in, exp_h_down, h_ru, combined_all

        if advance:
            n_rows = len(states)
            row_lens = [states[r].shape[0] for r in range(n_rows)]
            latents = []
            top_ids_list = []
            top_probs_list = []
            shared_outs = []
            posts = []
            for r in range(n_rows):
                x = states[r].to(self.device)
                merged, post = collapse(x, hc_fn, hc_scale, hc_base)
                z = rms(merged, in_norm, self.rms_eps)
                scores = F.linear(z.float(), router_w).sigmoid()
                ids = (scores + router_bias).topk(self.topk_experts).indices
                prob = scores.gather(1, ids)
                prob = prob / (prob.sum(-1, keepdim=True) + 1e-20) * self.routed_scale
                lat = self._forward_linear(rd_name, z, cache)
                sg = self._forward_linear(sh_gate, z, cache)
                su = self._forward_linear(sh_up, z, cache)
                so = self._forward_linear(sh_down, F.silu(sg) * su, cache)
                latents.append(lat.cpu())
                top_ids_list.append(ids.cpu())
                top_probs_list.append(prob.cpu())
                shared_outs.append(so.cpu())
                posts.append(post.cpu())
            all_lat = torch.cat(latents, dim=0)
            all_ids = torch.cat(top_ids_list, dim=0)
            all_probs = torch.cat(top_probs_list, dim=0)
            combined_all = torch.zeros_like(all_lat)
            active_experts = sorted(all_ids.unique().tolist())

            for expert in active_experts:
                ep = f"{mp}experts.{expert}."
                tok_idx, slot_idx = torch.where(all_ids == expert)
                inp = all_lat[tok_idx].to(self.device)
                expert_cache = {}
                gate = self._forward_linear(ep + "gate_proj", inp, expert_cache).clamp_max(self.swiglu_limit)
                up = self._forward_linear(ep + "up_proj", inp, expert_cache).clamp(-self.swiglu_limit, self.swiglu_limit)
                out = self._forward_linear(ep + "down_proj", F.silu(gate) * up, expert_cache)
                weights = all_probs[tok_idx, slot_idx].to(self.device)[:, None]
                combined_all.index_add_(0, tok_idx, (out * weights).to(combined_all.dtype).cpu())

            offset = 0
            for r in range(n_rows):
                n_tok = row_lens[r]
                comb = combined_all[offset:offset + n_tok].to(self.device)
                offset += n_tok
                y = self._forward_linear(ru_name, comb, cache) + shared_outs[r].to(self.device)
                val = rms(y, combine_norm, self.rms_eps)
                x = states[r].to(self.device)
                post = posts[r].to(self.device)
                states[r] = (post[..., None] * val[:, None].float() + x.float()).to(x.dtype).cpu()
        cache.clear()

    def _run_lm_head(self, head_dir: Path, states: list[torch.Tensor]):
        if "lm_head" not in self.requant:
            return
        hc_fn = self._raw("model.hc_head.hc_head_fn")
        hc_scale = self._raw("model.hc_head.hc_head_scale")
        hc_base = self._raw("model.hc_head.hc_head_base")
        norm_w = self._raw("model.norm.weight")
        h_head = torch.zeros((self.hidden, self.hidden), dtype=torch.float32, device=self.device)
        count = 0
        for r in range(len(states)):
            x = states[r].to(self.device)
            merged, _ = collapse(x, hc_fn, hc_scale, hc_base)
            h = rms(merged, norm_w, self.rms_eps).float()
            h_head.addmm_(h.T, h)
            count += h.shape[0]
        self._quantize_from_h(head_dir, "lm_head", self.src.get("lm_head.weight", self.device), h_head, count)

    def _layer_requant_keys(self, layer: int) -> list[str]:
        prefix = f"model.layers.{layer}."
        return sorted(k for k in self.requant if k.startswith(prefix))

    def _has_downstream_requant(self, layer: int) -> bool:
        if "lm_head" in self.requant:
            return True
        for nxt in range(layer + 1, self.num_layers):
            if self._layer_requant_keys(nxt):
                return True
        return False

    def run(self, input_ids: torch.Tensor, *, save_checkpoints: bool = True):
        if not self.requant:
            return
        if self.reuse is None:
            embed = self.src.get("model.embed_tokens.weight", torch.device("cpu"))[input_ids]
        else:
            embed = embedding_rows(self.reuse.weight_map, self.reuse.load_tensor, input_ids)
        states = [row[:, None].expand(-1, self.hc_mult, -1).contiguous() for row in embed]
        del embed

        for layer in range(self.num_layers):
            layer_dir = self.work_dir / f"layer-{layer:02d}"
            marker = layer_dir / "done.json"
            hidden_path = layer_dir / "hidden.safetensors"
            layer_keys = self._layer_requant_keys(layer)
            downstream = self._has_downstream_requant(layer)
            if not layer_keys and not downstream:
                break
            if marker.is_file():
                saved = read_json(marker)
                if saved["layer"] != layer or set(saved["quant_files"]) != set(layer_keys):
                    raise ValueError(f"保存済み層の行列一覧が異なります: {layer}")
                self.expert_fallbacks += saved["expert_fallbacks"]
                self.routed_tokens += saved["routed_tokens"]
                for key, expected_sha in saved["quant_files"].items():
                    qpath = layer_dir / f"{key}.safetensors"
                    if not qpath.is_file() or file_sha256(qpath) != expected_sha:
                        raise ValueError(f"保存済み層チェックポイントが破損しています: layer {layer} {key}")
                    self.quant_files[key] = qpath
                if downstream:
                    if not hidden_path.is_file() or file_sha256(hidden_path) != saved["hidden_sha256"]:
                        raise ValueError(f"保存済み hidden チェックポイントが破損しています: layer {layer}")
                    states = list(load_file(str(hidden_path))["hidden"].unbind(0))
                continue

            layer_dir.mkdir(parents=True, exist_ok=True)
            prev_counts = self.expert_fallbacks, self.routed_tokens
            has_engram = (layer + 1) in self.engram_ids
            mlp = self._run_dense_mlp if self.mlp_types[layer] == "dense" else self._run_sparse_mlp
            if layer_keys:
                self.capture = True
                teacher = list(states)
                need_mlp = any(".mlp." in k for k in layer_keys)
                need_attn = need_mlp or any(".self_attn." in k for k in layer_keys)
                if has_engram:
                    self._run_engram(layer, layer_dir, teacher, input_ids, advance=need_attn)
                if need_attn:
                    self._run_attention(layer, layer_dir, teacher, advance=need_mlp)
                if need_mlp:
                    mlp(layer, layer_dir, teacher, advance=False)
                del teacher
            if downstream:
                self.capture = False
                if has_engram:
                    self._run_engram(layer, layer_dir, states, input_ids, advance=True)
                self._run_attention(layer, layer_dir, states, advance=True)
                mlp(layer, layer_dir, states, advance=True)

            saved_hashes = {k: file_sha256(self.quant_files[k]) for k in layer_keys}
            hidden_sha = None
            if save_checkpoints and downstream:
                atomic_save_safetensors({"hidden": torch.stack(states, dim=0)}, hidden_path)
                hidden_sha = file_sha256(hidden_path)
            if save_checkpoints or not downstream:
                atomic_json(marker, {"layer": layer, "quant_files": saved_hashes, "hidden_sha256": hidden_sha,
                                     "expert_fallbacks": self.expert_fallbacks - prev_counts[0],
                                     "routed_tokens": self.routed_tokens - prev_counts[1]})

        if "lm_head" in self.requant:
            self.capture = True
            head_dir = self.work_dir / "head"
            head_marker = head_dir / "done.json"
            if head_marker.is_file():
                saved = read_json(head_marker)
                qpath = head_dir / "lm_head.safetensors"
                if not qpath.is_file() or file_sha256(qpath) != saved["sha256"]:
                    raise ValueError("保存済み lm_head チェックポイントが破損しています")
                self.quant_files["lm_head"] = qpath
            else:
                head_dir.mkdir(parents=True, exist_ok=True)
                self._run_lm_head(head_dir, states)
                atomic_json(head_marker, {"sha256": file_sha256(self.quant_files["lm_head"])})


def _link_or_copy(src: Path, dst: Path, *, copy_only: bool):
    if not copy_only:
        try:
            os.link(src, dst)
            return
        except FileExistsError:
            raise
        except OSError:
            pass
    with src.open("rb") as inp, dst.open("xb") as out:
        shutil.copyfileobj(inp, out, length=1024 * 1024)


def _tensor_stem(name: str) -> str:
    for suffix in (
        ".weight.scale",
        ".int8_w32_scales",
        ".int8_w32",
        ".trellis",
        ".suh",
        ".svh",
        ".mul1",
        ".bias",
        ".weight",
        ".scale",
    ):
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return name


def assemble_hy4_output(
    *,
    model_dir: Path,
    output_dir: Path,
    tc: dict,
    bf16_index: dict[str, str],
    specs: dict[str, tuple[int, int]],
    plan: dict[str, int],
    quant_files: dict[str, Path],
    reuse: ReuseArchive | None,
    reuse_plan: ReusePlan | None,
    bpw: float,
    head_bits: int,
    min_attn_shared_5bit: bool,
    projection_bpw: dict[str, int],
    cal_rows: int,
    cal_cols: int,
    seed: int,
    sigma_reg: float,
    settings_sha256: str,
    copy_reused: bool = False,
    engram_dir: Path | None = None,
    validate: bool = True,
    expert_fallbacks: int = 0,
    routed_tokens: int = 0,
):
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".hy4-staging-", dir=output_dir.parent))
    try:
        weight_map: dict[str, str] = {}
        shard_headers: dict[str, dict] = {}
        requant_set = set(quant_files.keys())

        if requant_set != (set(plan) - (reuse_plan.reusable if reuse is not None else set())):
            raise ValueError("量子化済みの行列一覧と配分計画が一致しません")

        if reuse is not None:
            by_shard: dict[str, list[str]] = {}
            for tname, shard in reuse.weight_map.items():
                by_shard.setdefault(shard, []).append(tname)

            written_requant = set()
            for shard, tnames in sorted(by_shard.items()):
                affected_stems = {_tensor_stem(t) for t in tnames} & requant_set
                dst = staging / shard
                if not affected_stems:
                    _link_or_copy(reuse.directory / shard, dst, copy_only=copy_reused)
                    continue
                replacements = affected_stems - written_requant
                with safe_open(reuse.directory / shard, framework="pt", device="cpu") as src:
                    merged = {t: src.get_tensor(t) for t in tnames if _tensor_stem(t) not in affected_stems}
                for stem in sorted(replacements):
                    merged.update(load_file(str(quant_files[stem])))
                written_requant.update(replacements)
                if merged:
                    atomic_save_safetensors(merged, dst)

            remaining = sorted(requant_set - written_requant)
            next_idx = max(
                (int(s[5:-12]) for s in by_shard if s.startswith("part-") and s.endswith(".safetensors") and s[5:-12].isdigit()),
                default=0,
            ) + 1
            for stem in remaining:
                shard = f"part-{next_idx:05d}.safetensors"
                next_idx += 1
                _link_or_copy(quant_files[stem], staging / shard, copy_only=True)
        else:
            part_idx = 1
            raw_tensors = {}
            quant_weight_keys = {k + ".weight" for k in plan}
            quant_bias_keys = {k + ".bias" for k in plan}
            engram_table_keys = {
                f"model.layers.{layer - 1}.engram_layer.multi_head_embedding.embedding.weight"
                for layer in tc.get("engram_layer_ids", [])
            }
            for key, src_shard in sorted(bf16_index.items()):
                if key.startswith(("vit.", "model.dfly_layers.")):
                    continue
                if ".mlp.experts." in key:
                    continue
                if key in quant_weight_keys or key in quant_bias_keys:
                    continue
                if key in engram_table_keys:
                    fp8_src = (engram_dir / (key + ".fp8.safetensors")) if engram_dir is not None else None
                    if fp8_src is not None and fp8_src.is_file():
                        _link_or_copy(fp8_src, staging / fp8_src.name, copy_only=copy_reused)
                        continue
                with safe_open(model_dir / src_shard, framework="pt", device="cpu") as f:
                    raw_tensors[key] = f.get_tensor(key)
            if raw_tensors:
                atomic_save_safetensors(raw_tensors, staging / f"part-{part_idx:05d}.safetensors")
                part_idx += 1
            for stem in sorted(k for k in quant_files if ".mlp.experts." not in k):
                shutil.copy2(quant_files[stem], staging / f"part-{part_idx:05d}.safetensors")
                part_idx += 1
            exp_by_layer: dict[int, list[str]] = {}
            for stem in sorted(k for k in quant_files if ".mlp.experts." in k):
                layer_num = int(stem.split(".")[2])
                exp_by_layer.setdefault(layer_num, []).append(stem)
            for layer_num in sorted(exp_by_layer):
                bundle = {}
                for stem in exp_by_layer[layer_num]:
                    bundle.update(load_file(str(quant_files[stem])))
                atomic_save_safetensors(bundle, staging / f"part-{part_idx:05d}.safetensors")
                part_idx += 1

        total_tensor_bytes = 0
        shard_sha256: dict[str, str] = {}
        all_shards = sorted(p.name for p in staging.glob("*.safetensors"))
        for shard in all_shards:
            path = staging / shard
            header, _ = read_safetensors_header(path)
            shard_headers[shard] = header
            for tname, spec in header.items():
                if tname == "__metadata__":
                    continue
                if tname in weight_map:
                    raise ValueError(f"出力 shard 間でテンソル名が重複しています: {tname}")
                weight_map[tname] = shard
                beg, end = spec["data_offsets"]
                total_tensor_bytes += end - beg
            shard_sha256[shard] = file_sha256(path)

        static_src = reuse.directory if reuse is not None else model_dir
        for fname in STATIC_COPY_FILES:
            src_f = static_src / fname
            if not src_f.is_file() and static_src != model_dir:
                src_f = model_dir / fname
            if src_f.is_file():
                shutil.copy2(src_f, staging / fname)

        atomic_json(
            staging / "model.safetensors.index.json",
            {"metadata": {"total_size": total_tensor_bytes}, "weight_map": dict(sorted(weight_map.items()))},
            indent=2,
        )

        tensor_storage = {}
        linear_storage = {}
        by_stem: dict[str, list[tuple[str, dict]]] = {}
        for tname, shard in sorted(weight_map.items()):
            stem = _tensor_stem(tname)
            by_stem.setdefault(stem, []).append((tname, shard_headers[shard][tname]))

        decoder_quantized_weights = 0
        decoder_code_bits = 0
        decoder_quantized_stored_bytes = 0
        decoder_unquantized_linear_weights = 0
        decoder_unquantized_linear_bytes = 0

        for stem, entries in sorted(by_stem.items()):
            stored = {}
            t_map = {tname: spec for tname, spec in entries}
            for tname, spec in entries:
                dtype = ST_DTYPE_TO_TORCH[spec["dtype"]]
                n_bytes = math.prod(spec["shape"]) * ST_DTYPE_BYTES[spec["dtype"]]
                stored[tname] = {"shape": spec["shape"], "n_bytes": n_bytes, "dtype": dtype}
            entry = {"stored_tensors": stored}
            if (stem + ".trellis") in t_map:
                tr_shape = t_map[stem + ".trellis"]["shape"]
                actual_bits = tr_shape[2] // 16
                entry["quant_format"] = "exl3"
                entry["bits_per_weight"] = actual_bits
                entry["mul1_multiplier"] = MUL24_MULTIPLIER
                if ".mlp.experts." not in stem and stem in specs:
                    k, n = specs[stem]
                    linear_storage[stem + ".weight"] = {
                        "original_shape": [k, n],
                        "padded_shape": [pad128(k), pad128(n)],
                        "bits": actual_bits,
                    }
                if stem != "lm_head" and stem in specs:
                    k, n = specs[stem]
                    numel = k * n
                    decoder_quantized_weights += numel
                    decoder_code_bits += numel * actual_bits
                    decoder_quantized_stored_bytes += sum(
                        stored[stem + s]["n_bytes"] for s in REQUIRED_EXL3_SUFFIXES if (stem + s) in stored
                    )
            elif (stem + ".weight") in t_map and stem.startswith("model.layers."):
                wspec = t_map[stem + ".weight"]
                if len(wspec["shape"]) == 2 and ".engram_layer.multi_head_embedding." not in stem and not stem.endswith(".mlp.gate"):
                    decoder_unquantized_linear_weights += math.prod(wspec["shape"])
                    decoder_unquantized_linear_bytes += stored[stem + ".weight"]["n_bytes"]
            tensor_storage[stem] = entry

        actual_plan = {key: entry["bits_per_weight"] for key, entry in tensor_storage.items()
                       if "bits_per_weight" in entry}
        if actual_plan != plan:
            raise ValueError("出力シャードのビット配分が計画と一致しません")
        has_fp8_engram = any(s.endswith(".fp8.safetensors") for s in all_shards)
        qc_common = {
            "quant_method": "exl3",
            "version": "1.5.0",
            "bits": float(bpw),
            "out_scales": "always",
            "calibration": {"rows": cal_rows, "cols": cal_cols},
            "codebook": "mul1",
            "mul1_multiplier": MUL24_MULTIPLIER,
            "head_bits": head_bits,
            "min_attn_shared_5bit": bool(min_attn_shared_5bit),
            "linear_storage": dict(sorted(linear_storage.items())),
            "engram_dtype": "FP8" if has_fp8_engram else "BF16",
            "expert_layout": "split",
        }
        if projection_bpw:
            qc_common["projection_bpw"] = dict(sorted(projection_bpw.items()))

        qc_file = dict(qc_common)
        qc_file["tensor_storage"] = tensor_storage
        atomic_json(staging / "quantization_config.json", qc_file, indent=2)

        out_cfg = dict(tc)
        out_cfg.pop("vision_config", None)
        out_cfg["exl3_text_only"] = True
        out_cfg["quantization_config"] = dict(qc_common)
        atomic_json(staging / "config.json", out_cfg, indent=2)

        decoder_code_bpw = (decoder_code_bits / decoder_quantized_weights) if decoder_quantized_weights else 0.0
        decoder_quant_stored_bpw = (
            (decoder_quantized_stored_bytes * 8.0 / decoder_quantized_weights) if decoder_quantized_weights else 0.0
        )
        total_linear_weights = decoder_quantized_weights + decoder_unquantized_linear_weights
        decoder_linear_stored_bpw = (
            ((decoder_quantized_stored_bytes + decoder_unquantized_linear_bytes) * 8.0 / total_linear_weights)
            if total_linear_weights
            else 0.0
        )

        assembly_sig = {"settings_sha256": settings_sha256}

        report = {
            "tensor_bytes": total_tensor_bytes,
            "shards": len(all_shards),
            "decoder_quantized_weights": decoder_quantized_weights,
            "decoder_code_bpw": decoder_code_bpw,
            "decoder_quantized_stored_bpw": decoder_quant_stored_bpw,
            "decoder_linear_stored_bpw": decoder_linear_stored_bpw,
            "decoder_unquantized_linear_weights": decoder_unquantized_linear_weights,
            "head_bits": head_bits,
            "min_attn_shared_5bit": bool(min_attn_shared_5bit),
            "projection_bpw": dict(sorted(projection_bpw.items())),
            "calibration_rows": cal_rows,
            "calibration_cols": cal_cols,
            "seed": seed,
            "sigma_reg": sigma_reg,
            "expert_fallbacks": expert_fallbacks,
            "routed_tokens": routed_tokens,
            "reuse_summary": {
                "enabled": reuse is not None,
                "total_linears": reuse_plan.total if reuse_plan is not None else len(plan),
                "reused_linears": len(reuse_plan.reusable) if reuse_plan is not None else 0,
                "requantized_linears": len(reuse_plan.requant) if reuse_plan is not None else len(plan),
                "reused_experts": reuse_plan.reused_experts if reuse_plan is not None else 0,
                "requantized_experts": reuse_plan.requant_experts if reuse_plan is not None else sum(
                    1 for k in plan if ".mlp.experts." in k
                ),
                "protected_5bit_linears": sum(
                    1 for k, b in plan.items() if k != "lm_head" and is_protected_hy4_key(k) and b >= 5
                ),
            },
            "assembly_signature": assembly_sig,
            "shard_sha256": shard_sha256,
            "bpw_scope": "linear_stored は未量子化線形を含む。Engram embedding・router・norm・head は含まない",
        }
        if has_fp8_engram:
            fp8_files = [s for s in all_shards if s.endswith(".fp8.safetensors")]
            report["engram_fp8_embedding"] = {"format": "E4M3FN", "files": len(fp8_files)}

        atomic_json(staging / "conversion_report.json", report, indent=2)

        checksum_lines = []
        for path in sorted(p for p in staging.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt"):
            digest = shard_sha256.get(path.name) or file_sha256(path)
            checksum_lines.append(f"{digest}  {path.name}\n")
        (staging / "SHA256SUMS.txt").write_text("".join(checksum_lines), encoding="utf-8")

        if validate:
            validator = _load_module("_hy4_validate_exl3", QUANT_DIR / "validate_exl3.py")
            validator.validate(staging, require_exl3=True)
        staging.rename(output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def default_mixed_expert_bits(config: dict) -> dict[str, int]:
    tc = validate_hy4_config(config)
    mlp_types = hy4_mlp_layer_types(tc)
    n_experts = int(tc.get("n_routed_experts", 0))
    bits = {}
    for layer, mtype in enumerate(mlp_types):
        if mtype != "sparse":
            continue
        for expert in range(n_experts):
            b = 3 if (layer + expert) % 2 == 0 else 4
            for kind in ("gate", "up", "down"):
                bits[f"model.layers.{layer}.mlp.experts.{expert}.{kind}_proj"] = b
    return bits


@torch.inference_mode()
def run_quantize(args, *, quantize_fn=None) -> dict:
    validate_dirs(args.model, args.work, args.output, reuse_exl3=args.reuse_exl3)
    if args.threads < 1 or args.seed < 0:
        raise ValueError("threads は 1 以上、seed は 0 以上を指定してください")
    torch.set_num_threads(args.threads)

    bf16_cfg = read_json(args.model / "config.json")
    tc = validate_hy4_config(bf16_cfg)
    bf16_index_path = args.model / "model.safetensors.index.json"
    if not bf16_index_path.is_file():
        raise ValueError("BF16 元モデルに model.safetensors.index.json がありません")
    bf16_index = read_json(bf16_index_path)["weight_map"]
    if args.engram:
        if not args.engram.is_dir():
            raise ValueError("Engram 表のディレクトリが存在しません")
        for target in (args.work.resolve(), args.output.resolve()):
            src = args.engram.resolve()
            if src.is_relative_to(target) or target.is_relative_to(src):
                raise ValueError("Engram 表と書き込み先が重複しています")

    specs = hy4_all_linear_specs(bf16_cfg)
    layout = source_layout(args.model, bf16_index, specs, tc)
    projection_bpw = parse_projection_bpw(args.projection_bpw)
    min_protect = not args.no_min_attn_shared_5bit

    reuse = inspect_reuse_dir(args.reuse_exl3) if args.reuse_exl3 is not None else None
    if reuse is not None:
        check_reuse_inputs(tc, reuse, layout, specs)
        if args.engram is not None and args.engram.resolve() != reuse.directory:
            raise ValueError("--reuse-exl3 では再利用元の Engram 表を指定してください")
    expert_bits = None
    if args.bpw == 3.5:
        if reuse is not None:
            if reuse.quant_config.get("bits") != 3.5:
                raise ValueError("3.5 bpw の部分再利用には 3.5 bpw の再利用元が必要です")
            expert_bits = reuse.existing_expert_bits
            expected = {key for key in specs if ".mlp.experts." in key}
            if expert_bits.keys() != expected or any(b not in (3, 4) for b in expert_bits.values()):
                raise ValueError("再利用元の 3/4-bit expert 配分が不完全です")
        else:
            expert_bits = default_mixed_expert_bits(bf16_cfg)
    plan = build_hy4_bit_plan(
        specs.keys(),
        args.bpw,
        head_bits=args.head_bits,
        min_attn_shared_5bit=min_protect,
        projection_bpw=projection_bpw,
        expert_bits=expert_bits,
    )
    reuse_plan = (
        plan_hy4_reuse(specs, plan, reuse, bf16_index, args.model)
        if reuse is not None
        else ReusePlan(
            reusable=set(),
            requant=set(plan.keys()),
            total=len(plan),
            reused_experts=0,
            requant_experts=sum(1 for k in plan if ".mlp.experts." in k),
        )
    )
    summary = summarize_bit_plan(plan, specs)
    summary["reuse"] = {
        "enabled": reuse is not None,
        "reused_linears": len(reuse_plan.reusable),
        "requantized_linears": len(reuse_plan.requant),
        "reused_experts": reuse_plan.reused_experts,
        "requantized_experts": reuse_plan.requant_experts,
    }
    if getattr(args, "dry_run_plan", False):
        return summary

    args.work.mkdir(parents=True, exist_ok=True)
    if any(path.is_symlink() for path in args.work.iterdir()):
        raise ValueError("作業ディレクトリ直下にシンボリックリンクがあります")
    with (args.work / "convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.output.exists():
            raise FileExistsError(args.output)
        input_ids = load_calibration_ids(
            args.model,
            tc,
            args.cal_rows,
            args.cal_cols,
            seed=args.seed,
            calibration_path=args.calibration,
        )
        ids_sha = bytes_sha256(input_ids.numpy().tobytes())
        settings = {
            "version": 2,
            "model_shards": source_identity(args.model, set(bf16_index.values()) | {"config.json"}),
            "reuse_shards": source_identity(reuse.directory, set(reuse.weight_map.values()) |
                                           {"config.json", "quantization_config.json"}) if reuse else None,
            "engram_tables": source_identity(args.engram, {p.name for p in args.engram.glob("*.fp8.safetensors")})
                             if args.engram else None,
            "model_index_sha256": file_sha256(bf16_index_path),
            "reuse_index_sha256": file_sha256(reuse.directory / "model.safetensors.index.json") if reuse is not None else None,
            "bpw": float(args.bpw),
            "head_bits": int(args.head_bits),
            "min_attn_shared_5bit": bool(min_protect),
            "projection_bpw": dict(sorted(projection_bpw.items())),
            "cal_rows": int(args.cal_rows),
            "cal_cols": int(args.cal_cols),
            "seed": int(args.seed),
            "sigma_reg": float(args.sigma_reg),
            "input_ids_sha256": ids_sha,
        }
        settings_path = args.work / "settings.json"
        if not settings_path.exists() and any(p.name != "convert.lock" for p in args.work.iterdir()):
            raise ValueError("既存の作業ディレクトリに settings.json がありません")
        if settings_path.is_file():
            if read_json(settings_path) != settings:
                raise ValueError("既存の作業ディレクトリと設定が一致しません")
        else:
            atomic_json(settings_path, settings, indent=2)
        settings_sha = file_sha256(settings_path)

        engram_dir = args.engram
        if reuse is None and tc.get("engram_fp8_embedding") and tc.get("engram_layer_ids"):
            from convert_engram import convert
            engram_dir = engram_dir or args.work / "engram"
            engram_dir.mkdir(exist_ok=True)
            for layer in tc["engram_layer_ids"]:
                key = f"model.layers.{layer - 1}.engram_layer.multi_head_embedding.embedding.weight"
                rows = sum(map(sum, tc["engram_layer_head_vocab_sizes"][str(layer)]))
                shape = [rows, tc["engram_n_embed_per_ngram"] // tc["engram_n_head_per_ngram"]]
                name = key + ".fp8.safetensors"
                if args.engram is None and not (engram_dir / name).exists():
                    convert(args.model / bf16_index[key], key, shape, engram_dir)
                with safe_open(safe_rel_path(engram_dir.resolve(), name), framework="pt", device="cpu") as f:
                    if (set(f.keys()) != {key, key + ".scale"}
                            or f.get_slice(key).get_shape() != shape or f.get_slice(key).get_dtype() != "F8_E4M3"
                            or f.get_slice(key + ".scale").get_shape() != [rows, 1]
                            or f.get_slice(key + ".scale").get_dtype() != "BF16"):
                        raise ValueError(f"FP8 Engram 表の型または形状が不正です: {key}")
        device = _resolve_device(args.device)
        calibrator = _Hy4Calibrator(
            model_dir=args.model,
            tc=tc,
            bf16_index=bf16_index,
            specs=specs,
            plan=plan,
            reuse=reuse,
            reusable=reuse_plan.reusable,
            requant=reuse_plan.requant,
            engram_dir=engram_dir,
            work_dir=args.work,
            device=device,
            seed=args.seed,
            sigma_reg=args.sigma_reg,
            quantize_fn=quantize_fn or default_quantize_matrix,
        )
        calibrator.run(input_ids, save_checkpoints=not args.no_checkpoint)

        assemble_hy4_output(
            model_dir=args.model,
            output_dir=args.output,
            tc=tc,
            bf16_index=bf16_index,
            specs=specs,
            plan=plan,
            quant_files=calibrator.quant_files,
            reuse=reuse,
            reuse_plan=reuse_plan,
            bpw=args.bpw,
            head_bits=args.head_bits,
            min_attn_shared_5bit=min_protect,
            projection_bpw=projection_bpw,
            cal_rows=args.cal_rows,
            cal_cols=args.cal_cols,
            seed=args.seed,
            sigma_reg=args.sigma_reg,
            settings_sha256=settings_sha,
            copy_reused=args.copy_reused,
            engram_dir=engram_dir,
            validate=not args.no_validate,
            expert_fallbacks=calibrator.expert_fallbacks,
            routed_tokens=calibrator.routed_tokens,
        )

    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hy4-flash の EXL3-INT8 量子化および既存モデル再利用による部分再量子化")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--bpw", type=float, required=True)
    p.add_argument("--head-bits", type=int, default=6)
    p.add_argument("--reuse-exl3", type=Path, default=None)
    p.add_argument("--engram", type=Path, default=None)
    p.add_argument("--projection-bpw", metavar="射影=bpw", action="append", default=[])
    p.add_argument("--no-min-attn-shared-5bit", action="store_true")
    p.add_argument("--calibration", type=Path, default=None)
    p.add_argument("--cal-rows", type=int, default=128)
    p.add_argument("--cal-cols", type=int, default=1024)
    p.add_argument("--sigma-reg", type=float, choices=(0.01, 0.025), default=0.025)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--no-checkpoint", action="store_true")
    p.add_argument("--copy-reused", action="store_true")
    p.add_argument("--no-validate", action="store_true")
    p.add_argument("--dry-run-plan", action="store_true")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    result = run_quantize(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
