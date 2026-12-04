#!/usr/bin/env python3
import argparse
import json
import re
import shutil
import sys
import time
import zlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

QUANT = Path(__file__).resolve().parent
if str(QUANT) not in sys.path:
    sys.path.insert(0, str(QUANT))
from embed_int8_w32 import (
    DFLASH2_CODEBOOK_KEYS,
    INT8_W32_BLOCK,
    quantize_bf16_to_int8_w32_host,
    validate_int8_w32_pair,
)

QUANT_PATTERN = re.compile(
    r"^(?:fc\.weight|layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight)$"
)


def crc32_hex(tensor: torch.Tensor) -> str:
    raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
    return f"0x{zlib.crc32(raw) & 0xFFFFFFFF:08x}"


def quantize_fp8_e4m3(w: torch.Tensor):
    n, k = w.shape
    kp = ((k + 127) // 128) * 128
    wf = w.float()
    if kp != k:
        wf = torch.nn.functional.pad(wf, (0, kp - k))
    sn = (n + 127) // 128
    sk = kp // 128
    scales = torch.zeros((sn, sk), dtype=torch.float32)
    codes = torch.zeros((n, kp), dtype=torch.uint8)
    for tb in range(sn):
        r0 = tb * 128
        r1 = min(n, r0 + 128)
        sub = wf[r0:r1].view(r1 - r0, sk, 128)
        amax = sub.abs().amax(dim=(0, 2))
        s = torch.where(torch.isfinite(amax) & (amax > 0.0), amax / 448.0, torch.zeros_like(amax))
        scales[tb] = s
        inv = torch.where(s > 0.0, 1.0 / s, torch.zeros_like(s))[None, :, None]
        q = (sub * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        codes[r0:r1] = q.view(torch.uint8).reshape(r1 - r0, kp)
    dq = torch.zeros_like(wf)
    for tb in range(sn):
        r0 = tb * 128
        r1 = min(n, r0 + 128)
        q_f32 = codes[r0:r1].view(torch.float8_e4m3fn).float().view(r1 - r0, sk, 128)
        dq[r0:r1] = (q_f32 * scales[tb][None, :, None]).reshape(r1 - r0, kp)
    rel_l2 = (torch.linalg.norm(dq[:, :k] - wf[:, :k]) / torch.linalg.norm(wf[:, :k])).item()
    return kp, codes, scales, rel_l2


def convert(src_dir: Path, dst_dir: Path, fmt: str, codebook_quant: str = "int8_w32") -> None:
    t0 = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name in ("config.json", "LICENSE", "README.md") and item.is_file():
            shutil.copy2(item, dst_dir / item.name)

    src_st = src_dir / "model.safetensors"
    out_tensors = {}
    manifest_tensors = {}
    total_params = 0
    total_payload_bytes = 0
    rel_errors = []

    with safe_open(str(src_st), framework="pt", device="cpu") as f:
        for name in f.keys():
            t = f.get_tensor(name)
            total_params += int(t.numel())
            if name in DFLASH2_CODEBOOK_KEYS and codebook_quant == "int8_w32":
                rows, cols = map(int, t.shape)
                codes, scales = quantize_bf16_to_int8_w32_host(t)
                validate_int8_w32_pair(codes, scales, name)
                codes_name = f"{name}.int8_w32"
                scale_name = f"{name}.int8_w32_scales"
                out_tensors[codes_name] = codes
                out_tensors[scale_name] = scales
                total_payload_bytes += int(codes.numel() * codes.element_size())
                total_payload_bytes += int(scales.numel() * scales.element_size())
                dq = (
                    codes.float().view(rows, cols // INT8_W32_BLOCK, INT8_W32_BLOCK)
                    * scales.float().unsqueeze(-1)
                ).reshape(rows, cols)
                tf = t.float()
                denom = torch.linalg.norm(tf).item()
                rel = (torch.linalg.norm(dq - tf).item() / denom) if denom > 0.0 else 0.0
                rel_errors.append((name, rel))
                manifest_tensors[name] = {
                    "domain": "weight",
                    "logical_shape": [rows, cols],
                    "quant": {
                        "encoding": "int8_w32_fp16_g32",
                        "scale": {
                            "granularity": "matrix_block",
                            "block_shape": {"n": 1, "k": INT8_W32_BLOCK},
                            "dtype": "FP16",
                            "application": "multiply",
                        },
                    },
                    "layout": {
                        "layout_id": "int8_w32_row_major_block32_v1",
                        "storage_order": "row_major",
                        "physical_shape": [int(codes.shape[0]), int(codes.shape[1])],
                        "k_padded": cols,
                    },
                    "payloads": [
                        {
                            "role": "codes",
                            "tensor": codes_name,
                            "dtype": "I8",
                            "shape": [int(codes.shape[0]), int(codes.shape[1])],
                            "crc32": crc32_hex(codes),
                        },
                        {
                            "role": "scale",
                            "tensor": scale_name,
                            "dtype": "FP16",
                            "shape": [int(scales.shape[0]), int(scales.shape[1])],
                            "crc32": crc32_hex(scales),
                        },
                    ],
                }
                continue
            if not QUANT_PATTERN.match(name):
                if t.dtype != torch.bfloat16:
                    t = t.to(torch.bfloat16)
                t = t.contiguous()
                out_tensors[name] = t
                raw_bytes = t.numel() * 2
                total_payload_bytes += raw_bytes
                manifest_tensors[name] = {
                    "domain": "weight",
                    "logical_shape": list(t.shape),
                    "quant": {"encoding": "bf16"},
                    "layout": {
                        "layout_id": "",
                        "storage_order": "row_major",
                        "physical_shape": list(t.shape),
                        "k_padded": t.shape[-1] if t.ndim >= 1 else 0,
                    },
                    "payloads": [
                        {
                            "role": "data",
                            "tensor": name,
                            "dtype": "BF16",
                            "shape": list(t.shape),
                            "crc32": crc32_hex(t),
                        }
                    ],
                }
                continue

            n, k = map(int, t.shape)
            codes_name = f"{name}.__shelf_codes"
            scale_name = f"{name}.__shelf_metadata1"
            if fmt == "fp8":
                kp, codes, scales, rel = quantize_fp8_e4m3(t)
                encoding = "fp8_e4m3"
                layout_id = "fp8_e4m3_row_major_block128_v1"
                block_n, block_k = 128, 128
                scale_dtype = "F32"
                scales_st = scales
            else:
                raise ValueError(f"unsupported format: {fmt}")

            rel_errors.append((name, rel))
            out_tensors[codes_name] = codes
            out_tensors[scale_name] = scales_st
            total_payload_bytes += int(codes.numel() * codes.element_size())
            total_payload_bytes += int(scales_st.numel() * scales_st.element_size())
            manifest_tensors[name] = {
                "domain": "weight",
                "logical_shape": [n, k],
                "quant": {
                    "encoding": encoding,
                    "scale": {
                        "granularity": "matrix_block",
                        "block_shape": {"n": block_n, "k": block_k},
                        "dtype": scale_dtype,
                        "application": "multiply",
                    },
                },
                "layout": {
                    "layout_id": layout_id,
                    "storage_order": "row_major",
                    "physical_shape": list(codes.shape),
                    "k_padded": kp,
                },
                "payloads": [
                    {
                        "role": "codes",
                        "tensor": codes_name,
                        "dtype": "U8",
                        "shape": list(codes.shape),
                        "crc32": crc32_hex(codes),
                    },
                    {
                        "role": "scale",
                        "tensor": scale_name,
                        "dtype": scale_dtype,
                        "shape": list(scales_st.shape),
                        "crc32": crc32_hex(scales_st),
                    },
                ],
            }

    st_meta = {
        "shelf.format": "shelf-fpx-safetensors",
        "shelf.format_version": "4",
        "shelf.quantization_metadata": "shelf_quantization.json",
    }
    save_file(out_tensors, str(dst_dir / "model.safetensors"), metadata=st_meta)
    manifest = {
        "format": "shelf-fpx-safetensors",
        "format_version": 4,
        "architecture": "dflash2_draft",
        "preset": fmt,
        "scope": "dflash2_linears",
        "source_dtype": "bf16",
        "source_model_fingerprint": src_dir.name,
        "logical_parameter_count": total_params,
        "payload_bytes": total_payload_bytes,
        "padding_bytes": 0,
        "effective_payload_bpw": (8.0 * total_payload_bytes / total_params) if total_params else 0.0,
        "tensors": manifest_tensors,
    }
    (dst_dir / "shelf_quantization.json").write_text(json.dumps(manifest, indent=2) + "\n")
    mean_rel = sum(r for _, r in rel_errors) / len(rel_errors)
    max_name, max_rel = max(rel_errors, key=lambda x: x[1])
    dt = time.time() - t0
    print(
        f"[{fmt}] wrote {dst_dir} in {dt:.2f}s | payload={total_payload_bytes / (1024**2):.1f} MiB "
        f"| mean_rel_l2={mean_rel:.5f} | max_rel_l2={max_rel:.5f} ({max_name})"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--format", choices=["fp8"], required=True)
    p.add_argument("--codebook-quant", choices=["int8_w32", "bf16"], default="int8_w32")
    args = p.parse_args()
    convert(args.src, args.dst, args.format, args.codebook_quant)


if __name__ == "__main__":
    main()
