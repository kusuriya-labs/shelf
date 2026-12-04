# Vendored from flash-linear-attention (https://github.com/fla-org/flash-linear-attention),
# v0.5.2, MIT license (see LICENSE in this directory). Replaces fla/utils with just the device
# probes and decorators the forward kernels in this package need: no autograd helpers, no backend
# dispatch, no autotune result cache beyond Triton's own.

import contextlib
import functools
import inspect
import os
import re
from collections import deque

import torch
import triton


def _triton_version() -> tuple[int, int, int]:
    parts = []
    for p in triton.__version__.split("+")[0].split(".")[:3]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


TRITON_VERSION = _triton_version()
TRITON_ABOVE_3_4_0 = TRITON_VERSION >= (3, 4, 0)

# Triton >= 3.4 can persist autotune results in its own cache dir; fla enables this by default
SUPPORTS_AUTOTUNE_CACHE = "cache_results" in inspect.signature(triton.autotune).parameters
autotune_cache_kwargs = {"cache_results": True} if SUPPORTS_AUTOTUNE_CACHE else {}


@functools.cache
def get_available_device() -> str:
    try:
        return triton.runtime.driver.active.get_current_target().backend
    except Exception:
        return "cuda"


device_platform = get_available_device()
IS_AMD = (device_platform == "hip")
IS_NVIDIA = (device_platform == "cuda")

# fla probes device 0 / the current device only. Kernel code paths and config lists are chosen
# once at import for the whole process, so here the flags describe every visible device: a
# workaround flag is set if any device needs it, a capability flag only if all devices have it
_caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())] if IS_NVIDIA else []
IS_NVIDIA_HOPPER = IS_NVIDIA and any(c[0] == 9 for c in _caps)
IS_NVIDIA_BLACKWELL = IS_NVIDIA and any(c[0] in (10, 12) for c in _caps)
IS_TF32_SUPPORTED = IS_NVIDIA and all(c[0] >= 8 for c in _caps)
IS_GATHER_SUPPORTED = hasattr(triton.language, "gather")
IS_TMA_SUPPORTED = False   # fla only enables TMA with FLA_USE_TMA=1; the kernels keep their non-TMA path

if IS_NVIDIA and not IS_TF32_SUPPORTED:
    # Triton defaults to tf32 for fp32 dots, which pre-Ampere cards don't have
    os.environ["TRITON_F32_DEFAULT"] = "ieee"


def _default_alloc_fn(size: int, alignment: int, stream: int | None):
    return torch.empty(size, device = "cuda", dtype = torch.int8)


if IS_NVIDIA_BLACKWELL:
    # Blackwell (SM100 / SM120): the Triton compiler may emit global_scratch for autotuned
    # kernels even without TMA, which needs an allocator. See triton-lang/triton#10002
    triton.set_allocator(_default_alloc_fn)


@functools.cache
def get_multiprocessor_count(tensor_idx: int = 0) -> int:
    try:
        return triton.runtime.driver.active.utils.get_device_properties(tensor_idx)["multiprocessor_count"]
    except Exception:
        return 1


@functools.cache
def get_all_max_shared_mem() -> list[int]:
    try:
        return [
            triton.runtime.driver.active.utils.get_device_properties(i)["max_shared_mem"]
            for i in range(torch.cuda.device_count())
        ]
    except Exception:
        return [-1]


# Shared memory per SM that fla associates with each architecture name
_SHARED_MEM = {
    "ada": 101376,      # RTX 4090
    "ampere": 166912,   # A100
    "hopper": 232448,   # H100
}


@functools.cache
def check_shared_mem(arch: str = "none", tensor_idx: int = 0) -> bool:
    """True if every visible device has at least the shared memory of `arch` (fla checks device
    `tensor_idx` only; the tile lists derived from this are process-wide, so the smallest device
    has to fit)"""
    try:
        return min(get_all_max_shared_mem()) >= _SHARED_MEM.get(arch, 102400)
    except Exception:
        return False


# gfx103x (RDNA2) has no BF16 dot instruction: a Triton tl.dot on BF16 operands lowers to
# llvm.amdgcn.fdot2.bf16.bf16, whose selection fails in LLVM and aborts the process (exit 134)
# during kernel compilation. Callers use this to run such dots in FP32 on those parts only.
_RDNA2_ARCH = re.compile(r"gfx103[0-9a-f]", re.IGNORECASE)


def is_amd_rdna2_arch(gcn_arch_name: str) -> bool:
    """True if a gcnArchName string identifies an RDNA2 (gfx103x) part. Matches on substring so
    the feature / vendor suffixes ROCm builds append are tolerated
    ("gfx1030", "gfx1030:sramecc+:xnack-", "gfx1030 (RADV NAVI21)")"""
    return _RDNA2_ARCH.search(gcn_arch_name or "") is not None


def device_lacks_bf16_dot(device: torch.device) -> bool:
    """Whether `device` (the device of the tensors about to be processed, queried per its own
    index -- not the current device and not device 0) cannot compile BF16 tl.dot: AMD RDNA2
    (gfx103x) only. False everywhere else, so NVIDIA and RDNA3+ take no extra step. The
    properties read is host-only (no launch, no sync, no CUDA-context work beyond lazy device
    enumeration) and memoized per device index, so this costs a dict lookup per forward after
    the first call"""
    if device.type != "cuda":
        return False
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    if IS_AMD:
        return _arch_lacks_bf16_dot(index)
    return _cuda_lacks_bf16_dot(index)


@functools.lru_cache(maxsize = 32)
def _arch_lacks_bf16_dot(device_index: int) -> bool:
    try:
        return is_amd_rdna2_arch(torch.cuda.get_device_properties(device_index).gcnArchName)
    except Exception:
        return False


@functools.lru_cache(maxsize = 32)
def _cuda_lacks_bf16_dot(device_index: int) -> bool:
    try:
        props = torch.cuda.get_device_properties(device_index)
        return (props.major, props.minor) < (8, 0)
    except Exception:
        return False


def input_guard(fn):
    """Make all tensor arguments contiguous and run on the device of the first tensor argument"""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        args = [a.contiguous() if isinstance(a, torch.Tensor) else a for a in args]
        kwargs = {k: (v.contiguous() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
        t = next((a for a in [*args, *kwargs.values()] if isinstance(a, torch.Tensor)), None)
        if t is not None and t.device.index is not None:
            ctx = torch.cuda.device(t.device.index)
        else:
            ctx = contextlib.nullcontext()
        with ctx:
            return fn(*args, **kwargs)
    return wrapper


def tensor_cache(fn):
    """Memoize the most recent results by argument identity (used by the varlen index helpers)"""
    cached: deque = deque(maxlen = 4)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        for cached_args, cached_kwargs, cached_result in cached:
            if len(args) != len(cached_args) or len(kwargs) != len(cached_kwargs):
                continue
            if all(a is b for a, b in zip(args, cached_args)) and \
                    all(k in cached_kwargs and v is cached_kwargs[k] for k, v in kwargs.items()):
                return cached_result
        result = fn(*args, **kwargs)
        cached.append((args, kwargs, result))
        return result
    return wrapper
