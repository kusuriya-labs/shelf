from __future__ import annotations

import json
from pathlib import Path
import struct
import torch

MUL24_MULTIPLIER = 0x00DCD12D
_VALID_ROWBLK_RATES = frozenset({2, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16})
_REUSE_REQUIRED_SUFFIXES = (".trellis", ".suh", ".svh", ".mul1")
_REUSE_OPTIONAL_SUFFIXES = (".bias", ".rowblk_rates", ".rowblk_word_offs")


def _get_tensor_meta(stc, key: str) -> dict | None:
    if not stc.has_tensor(key):
        return None
    filename = stc.tensor_file_map[key]
    return stc.file_headers[filename][key]

def _read_mul1_values(reuse_stc, keys: list[str]) -> dict[str, int | None]:
    result = {}
    tensor_map = getattr(reuse_stc, "tensor_file_map", None)
    if isinstance(tensor_map, dict) and hasattr(reuse_stc, "_header"):
        by_file = {}
        for key in keys:
            mkey = f"{key}.mul1"
            filename = tensor_map.get(mkey)
            if filename is None:
                continue
            by_file.setdefault(filename, []).append((key, mkey))
        for filename, entries in by_file.items():
            header = reuse_stc._header(filename)
            data_offset = header["_header_offset"]
            with open(filename, "rb") as f:
                for key, mkey in sorted(entries, key=lambda entry: header[entry[1]]["data_offsets"][0]):
                    h = header[mkey]
                    beg, end = h["data_offsets"]
                    if h["dtype"] != "I32" or h["shape"] != [] or end - beg != 4:
                        result[key] = None
                        continue
                    f.seek(data_offset + beg)
                    raw = f.read(4)
                    result[key] = struct.unpack("<I", raw)[0] if len(raw) == 4 else None
        return result

    for key in keys:
        mkey = f"{key}.mul1"
        if not reuse_stc.has_tensor(mkey):
            continue
        t = reuse_stc.get_tensor(mkey, "cpu", no_defer=True)
        if t is None or t.dtype != torch.int32 or t.ndim != 0:
            result[key] = None
        else:
            result[key] = int(t.item()) & 0xFFFFFFFF
    return result


def _has_source_bias(linear, src_stc) -> bool:
    if src_stc is None:
        return False
    if src_stc.has_tensor(f"{linear.key}.bias"):
        return True
    alt_key = getattr(linear, "alt_key", None)
    if isinstance(alt_key, str) and src_stc.has_tensor(f"{alt_key}.bias"):
        return True
    if isinstance(alt_key, list) and alt_key and all(src_stc.has_tensor(f"{k}.bias") for k in alt_key):
        return True
    fkey = getattr(linear, "fkey", None)
    if fkey:
        if getattr(linear, "fidx", None) is not None and src_stc.has_tensor(f"{fkey}_bias"):
            return True
        if getattr(linear, "frange", None) is not None and src_stc.has_tensor(f"{fkey}.bias"):
            return True
    return False


def _check_rowblk_reuse(key: str, linear, target_bpw: float, reuse_stc) -> bool:
    if linear.in_features % 128 or linear.out_features % 128:
        return False
    count = linear.out_features // 128
    rates_meta = _get_tensor_meta(reuse_stc, f"{key}.rowblk_rates")
    offs_meta = _get_tensor_meta(reuse_stc, f"{key}.rowblk_word_offs")
    trellis_meta = _get_tensor_meta(reuse_stc, f"{key}.trellis")
    if (
        rates_meta is None
        or offs_meta is None
        or trellis_meta is None
        or rates_meta["dtype"] != "U8"
        or rates_meta["shape"] != [count]
        or offs_meta["dtype"] != "I64"
        or offs_meta["shape"] != [count + 1]
        or trellis_meta["dtype"] != "I16"
        or len(trellis_meta["shape"]) != 1
    ):
        return False
    rates = reuse_stc.get_tensor(f"{key}.rowblk_rates", "cpu", no_defer=True).tolist()
    offs = reuse_stc.get_tensor(f"{key}.rowblk_word_offs", "cpu", no_defer=True).tolist()
    expected = 0
    for i, rate in enumerate(rates):
        if rate not in _VALID_ROWBLK_RATES or offs[i] != expected:
            return False
        expected += 2 * linear.in_features * rate
    if offs[-1] != expected or trellis_meta["shape"][0] != 2 * expected:
        return False
    return sum(rates) == int(round(target_bpw * 2)) * count


def validate_reuse_collection(reuse_stc) -> None:
    tensor_map = getattr(reuse_stc, "tensor_file_map", None)
    if not isinstance(tensor_map, dict):
        return
    from ..loader.safetensors import read_header
    for path in Path(reuse_stc.directory).glob("*.safetensors"):
        if str(path.resolve()) not in reuse_stc.file_headers:
            header = read_header(str(path), reuse_stc.tensor_name_fixes)
            if any(name.endswith((".s0", ".mcg")) for name in header):
                raise ValueError(f"再利用元に非対応のテンソル（.s0 / .mcg）が含まれています: {path}")
    for filename, header in reuse_stc.file_headers.items():
        for name in header.keys() - {"_header_offset", "__metadata__"}:
            if tensor_map.get(name) != filename:
                raise ValueError(f"再利用元の index と shard が一致しません: {name}")
    for name, filename in tensor_map.items():
        if name not in reuse_stc.file_headers[filename]:
            raise ValueError(f"再利用元の shard にテンソルがありません: {name}")
    has_trellis = False
    for name in tensor_map:
        if name.endswith((".s0", ".mcg")):
            raise ValueError(f"再利用元に非対応のテンソル（.s0 / .mcg）が含まれています: {name}")
        if name.endswith(".trellis"):
            has_trellis = True
    if not has_trellis:
        raise ValueError("再利用元に有効な EXL3 テンソルが見つかりません")


def check_reusable_linear(
    linear,
    target_bpw: float,
    reuse_stc,
    src_stc,
    *,
    rowblk_mixed: bool = False,
    mul1_cache: dict | None = None,
    expected_mul1: int = MUL24_MULTIPLIER,
) -> tuple[bool, str]:
    key = linear.key
    if target_bpw > 8:
        return False, "unquantized_target"
    if linear.in_features % 128 or linear.out_features % 128:
        return False, "bpw_or_shape_mismatch"
    if reuse_stc.has_tensor(f"{key}.s0") or reuse_stc.has_tensor(f"{key}.mcg"):
        raise ValueError(f"再利用元に非対応の EXL3 テンソル（.s0 / .mcg）が含まれています: {key}")
    if any(not reuse_stc.has_tensor(key + suffix) for suffix in _REUSE_REQUIRED_SUFFIXES):
        return False, "missing_exl3_tensors"
    if mul1_cache is not None and key in mul1_cache:
        mul1_val = mul1_cache[key]
    else:
        mul1_val = _read_mul1_values(reuse_stc, [key]).get(key)
    if mul1_val != expected_mul1:
        raise ValueError(f"再利用元の mul1 multiplier が一致しません: {key}")
    suh_meta = _get_tensor_meta(reuse_stc, f"{key}.suh")
    svh_meta = _get_tensor_meta(reuse_stc, f"{key}.svh")
    if (
        suh_meta is None
        or svh_meta is None
        or suh_meta["dtype"] != "F16"
        or svh_meta["dtype"] != "F16"
        or suh_meta["shape"] != [linear.in_features]
        or svh_meta["shape"] != [linear.out_features]
    ):
        return False, "scale_shape_mismatch"
    suh_tensor = reuse_stc.get_tensor(f"{key}.suh", "cpu", no_defer=True)
    svh_tensor = reuse_stc.get_tensor(f"{key}.svh", "cpu", no_defer=True)
    if not torch.isfinite(suh_tensor).all() or not torch.isfinite(svh_tensor).all():
        return False, "non_finite_scale"
    src_bias = _has_source_bias(linear, src_stc)
    has_reuse_bias = reuse_stc.has_tensor(f"{key}.bias")
    if src_bias != has_reuse_bias:
        return False, "bias_mismatch"
    if has_reuse_bias:
        bias_meta = _get_tensor_meta(reuse_stc, f"{key}.bias")
        if (
            bias_meta is None
            or bias_meta["shape"] != [linear.out_features]
            or bias_meta["dtype"] not in ("F16", "BF16")
        ):
            return False, "bias_mismatch"
        if not src_stc.has_tensor(f"{key}.bias") or linear.is_sliced:
            return False, "bias_mismatch"
        original = src_stc.get_tensor(f"{key}.bias", "cpu", float2half=True, no_defer=True)
        if list(original.shape) != [linear.out_features_unpadded]:
            return False, "bias_mismatch"
        original = linear.pad_out(original)
        if linear.weight_scale != 1.0:
            original = (original.float() * linear.weight_scale).to(original.dtype)
        reused = reuse_stc.get_tensor(f"{key}.bias", "cpu", allow_bf16=True, no_defer=True)
        if (not torch.isfinite(reused).all() or not torch.equal(original, reused)
                or not torch.equal(original.signbit(), reused.signbit())):
            return False, "bias_mismatch"
    has_rates = reuse_stc.has_tensor(f"{key}.rowblk_rates")
    has_offs = reuse_stc.has_tensor(f"{key}.rowblk_word_offs")
    want_rowblk = (rowblk_mixed and linear.out_features >= 512
                   and target_bpw != int(target_bpw) and ".experts." not in key)
    if has_rates or has_offs:
        if not (has_rates and has_offs and want_rowblk):
            return False, "rowblk_mode_mismatch"
        if not _check_rowblk_reuse(key, linear, target_bpw, reuse_stc):
            return False, "rowblk_mismatch"
        return True, "reuse"
    if want_rowblk:
        return False, "rowblk_mode_mismatch"
    trellis_meta = _get_tensor_meta(reuse_stc, f"{key}.trellis")
    rate_x2 = int(round(target_bpw * 2))
    expected_shape = [linear.in_features // 16, linear.out_features // 16, 8 * rate_x2]
    if (
        trellis_meta is None
        or trellis_meta["dtype"] != "I16"
        or trellis_meta["shape"] != expected_shape
    ):
        return False, "bpw_or_shape_mismatch"
    return True, "reuse"


def plan_exl3_reuse(
    model,
    mtp_model,
    vision_model,
    config,
    strategy: dict,
    reuse_stc,
    args: dict,
    *,
    is_gate_up_expert=None,
    mul1_cache=None,
) -> tuple[set[str], dict[str, int]]:
    from ..modules.linear import Linear

    validate_reuse_collection(reuse_stc)
    modules = list(model.modules)
    if mtp_model:
        modules += list(mtp_model.modules)
    if vision_model:
        modules += list(vision_model.modules)

    per_module_linears = []
    all_linears = []
    for module in modules:
        linears = [m for m in module if isinstance(m, Linear) and m.qmap is not None]
        per_module_linears.append(linears)
        all_linears.extend(linears)

    keys = [name.removesuffix(".trellis") for name in reuse_stc.tensor_file_map if name.endswith(".trellis")]
    if mul1_cache is None:
        mul1_cache = {}
    mul1_cache.update(_read_mul1_values(reuse_stc, keys))
    for key in keys:
        if mul1_cache.get(key) != MUL24_MULTIPLIER:
            raise ValueError(f"再利用元の mul1 multiplier が一致しません: {key}")

    expected_scales = {True: "always", False: "never", None: "auto"}[args.get("apply_out_scales", True)]
    policies = []
    for filename in ("config.json", "quantization_config.json"):
        path = Path(reuse_stc.directory) / filename
        if path.is_file():
            with path.open(encoding="utf8") as f:
                metadata = json.load(f)
            if filename == "config.json":
                metadata = metadata.get("quantization_config") or (metadata.get("text_config") or {}).get("quantization_config") or {}
            if "out_scales" in metadata:
                policies.append(metadata["out_scales"])
            if metadata.get("adapter"):
                raise ValueError("アダプター適用済みの EXL3 は再利用できません")
            del metadata
    if not policies or any(value != expected_scales for value in policies):
        raise ValueError(f"再利用には同じ out_scales 設定が必要です: {expected_scales}")
    rowblk_mixed = bool(args.get("rowblk_mixed"))
    heat_alloc = bool(args.get("heat_alloc"))
    reusable = set()
    for linear in all_linears:
        if heat_alloc and ".experts." in linear.key:
            continue
        ok, _ = check_reusable_linear(
            linear,
            strategy[linear.key],
            reuse_stc,
            config.stc,
            rowblk_mixed=rowblk_mixed,
            mul1_cache=mul1_cache,
        )
        if ok:
            reusable.add(linear.key)

    if args.get("share_input_su") and is_gate_up_expert is not None:
        for linears in per_module_linears:
            gate_up = [l.key for l in linears if is_gate_up_expert(l.key)]
            if not gate_up:
                continue
            if all(k in reusable for k in gate_up):
                def rotation_bits(key):
                    return reuse_stc.get_tensor(key + ".suh", "cpu", no_defer=True).view(torch.int16)

                first = rotation_bits(gate_up[0])
                if all(torch.equal(first, rotation_bits(k)) for k in gate_up[1:]):
                    continue
            reusable.difference_update(gate_up)

    reuse_stc.close()
    stats = {
        "total": len(all_linears),
        "reused": len(reusable),
        "requant": len(all_linears) - len(reusable),
    }
    return reusable, stats


def load_reused_exl3_tensors(linears: list, reuse_stc) -> dict[str, torch.Tensor]:
    tensors = {}
    try:
        for linear in linears:
            key = linear.key
            for suffix in _REUSE_REQUIRED_SUFFIXES:
                tkey = key + suffix
                tensors[tkey] = reuse_stc.get_tensor(tkey, "cpu", allow_bf16=True, no_defer=True).contiguous()
            for suffix in _REUSE_OPTIONAL_SUFFIXES:
                tkey = key + suffix
                if reuse_stc.has_tensor(tkey):
                    tensors[tkey] = reuse_stc.get_tensor(tkey, "cpu", allow_bf16=True, no_defer=True).contiguous()
    finally:
        reuse_stc.close()
    return tensors
