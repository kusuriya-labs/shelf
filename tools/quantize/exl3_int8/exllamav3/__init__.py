try:
    import torch
except ImportError as e:
    raise RuntimeError(
        "PyTorch is required but not installed. exllamav3 deliberately does not install "
        "a default torch because it must match your CUDA/ROCm setup; install a matching build first."
    ) from e


def _default_allocator_settings():
    import os, sys
    if "PYTORCH_CUDA_ALLOC_CONF" in os.environ or sys.platform == "win32":
        return
    if os.environ.get("EXL3_EXPANDABLE_SEGMENTS", "1") == "0":
        return
    try:
        setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None) \
            or torch.cuda.memory._set_allocator_settings
        setter("expandable_segments:True")
    except Exception:
        pass

_default_allocator_settings()

from .model.config import Config
from .model.model import Model
from .tokenizer import Tokenizer, MMEmbedding
