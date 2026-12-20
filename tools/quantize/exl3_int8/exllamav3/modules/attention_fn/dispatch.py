import functools
import torch
from .common import AttnArgs, AttnFn
from .torch import fn_torch_sdpa_fallback_nocache
from .triton_paged import (
    fn_triton_varlen_attn,
    fn_triton_attn_nocache,
)

attn_fns: list[AttnFn] = [
    fn_triton_varlen_attn,
    fn_triton_attn_nocache,
    fn_torch_sdpa_fallback_nocache,
]


@functools.lru_cache(maxsize = 32)
def _is_pre_ampere_cuda_index(device_index: int) -> bool:
    if getattr(torch.version, "hip", None) is not None:
        return False
    try:
        return torch.cuda.get_device_properties(device_index).major < 8
    except Exception:
        return False


def _is_pre_ampere_cuda(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    return _is_pre_ampere_cuda_index(index)


def _tensor_desc(t: torch.Tensor | None) -> str:
    if t is None:
        return "None"
    return f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device} contiguous={t.is_contiguous()}"


def _print_no_attn_match_report(args: AttnArgs):
    tried = ", ".join(fn.__name__ for fn in attn_fns)
    print(
        "No matching attention function found.\n"
        f"  shape: bsz={args.bsz} q_len={args.q_len} kv_len={args.kv_len} "
        f"q_heads={args.num_q_heads} kv_heads={args.num_kv_heads} dim={args.dim}\n"
        f"  flags: cache={args.has_kv_cache()} varlen={args.is_varlen()} gqa={args.is_gqa()} "
        f"causal={args.causal} window_size={args.window_size} softcap={args.softcap} "
        f"non_causal_spans={args.non_causal_spans is not None} sinks={args.sinks is not None}\n"
        f"  scale: sm_scale={args.sm_scale} max_seqlen={args.max_seqlen}\n"
        f"  q: {_tensor_desc(args.q)}\n"
        f"  k: {_tensor_desc(args.k)}\n"
        f"  v: {_tensor_desc(args.v)}\n"
        f"  tried: {tried}"
    )


def attn_dispatch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache = None,
    cache_idx: int | None = None,
    cache_instance: int | None = None,
    causal: bool = True,
    sm_scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    window_size: int | None = None,
    softcap: float = 0.0,
    block_table: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    non_causal_spans: list | None = None,
    sinks: torch.Tensor | None = None,
    dispatch_cache: dict | None = None,
    max_kv_len: int | None = None,
    window_right: int = 0,
):
    if cache is not None:
        raise NotImplementedError("KV-cache inference attention is not included in the quantizer build.")

    bsz, q_len, num_q_heads, dim = q.shape
    _, kv_len, num_kv_heads, _ = k.shape

    if sm_scale is None:
        sm_scale = dim ** (-0.5)

    args = AttnArgs(
        bsz, q_len, num_q_heads, dim,
        kv_len, num_kv_heads,
        q, k, v,
        None, None,
        causal,
        sm_scale,
        cu_seqlens, max_seqlen,
        window_size,
        softcap,
        None, None,
        non_causal_spans,
        None,
        sinks,
        max_kv_len = max_kv_len,
        window_right = window_right,
    )
    if q.device.type == "cpu":
        return fn_torch_sdpa_fallback_nocache(args)

    candidates = attn_fns
    if _is_pre_ampere_cuda(q.device):
        candidates = [fn_torch_sdpa_fallback_nocache] + [f for f in candidates if f is not fn_torch_sdpa_fallback_nocache]

    fn = dispatch_cache.get("fn") if dispatch_cache is not None else None
    o = fn(args) if fn is not None else None

    if o is None:
        args.sanity_check()
        for fn in candidates:
            o = fn(args)
            if o is not None:
                break
        else:
            _print_no_attn_match_report(args)
            raise ValueError("No matching attention function")
        if dispatch_cache is not None:
            dispatch_cache["fn"] = fn

    return o
