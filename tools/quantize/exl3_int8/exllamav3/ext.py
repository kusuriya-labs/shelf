import importlib
import os
from pathlib import Path
import sys

backend = os.environ.get("EXL3_BACKEND", "auto").strip().lower()
if backend not in ("auto", "rocm", "cuda"):
    raise ValueError(f"EXL3_BACKEND が不正です: {backend}")

if backend in ("cuda", "rocm"):
    import torch
    is_hip = bool(getattr(torch.version, "hip", None))
    is_cuda = bool(getattr(torch.version, "cuda", None)) and not is_hip
    if backend == "cuda" and not is_cuda:
        raise RuntimeError("EXL3_BACKEND=cuda は現在の PyTorch ビルドと一致しません")
    if backend == "rocm" and not is_hip:
        raise RuntimeError("EXL3_BACKEND=rocm は現在の PyTorch ビルドと一致しません")

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)
exllamav3_ext = importlib.import_module("exllamav3_ext")

if exllamav3_ext.exl3_mul1_multiplier() != 0x00DCD12D:
    raise RuntimeError("EXL3 拡張の multiplier が mul24 ではありません")
