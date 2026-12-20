from __future__ import annotations
from typing_extensions import override
import torch
from ..model.config import Config
from ..util.rope import RopeSettings, RoPE
from ..util.tensor import get_for_device, to2
from . import Module, Linear, RMSNorm, LayerNorm
from ..ext import exllamav3_ext as ext


from .attention_fn import attn_dispatch

def prepare_flash_attn_nc(input_ids: torch.Tensor, params: dict) -> torch.Tensor:
    assert "cache" not in params, \
        f"Cache provided for attn_mode: flash_attn_nc"
    return input_ids


def prepare_for_attn(input_ids: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Add attn parameters to state
    """
    attn_mode = params.get("attn_mode", "flash_attn_nc")
    match attn_mode:
        case "flash_attn_nc":
            return prepare_flash_attn_nc(input_ids, params)
        case _:
            raise ValueError(f"Unknown attn_mode: {attn_mode}")


class Attention(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        hidden_size: int,
        head_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        rope_settings: RopeSettings | None,
        sm_scale: float | None = None,
        key_q: str | None = None,
        key_k: str | None = None,
        key_v: str | None = None,
        key_o: str | None = None,
        key_g: str | None = None,
        key_fused_qkv: str | None = None,
        key_sinks: str | None = None,
        qmap: str | None = None,
        out_dtype: torch.dtype | None = None,
        sliding_window: int = -1,
        window_right: int = 0,
        logit_softcapping: float = 0.0,
        q_norm: RMSNorm | LayerNorm | None = None,
        k_norm: RMSNorm | LayerNorm | None = None,
        v_norm: RMSNorm | LayerNorm | None = None,
        q_proj: Linear | Module | None = None,
        k_proj: Linear | Module | None = None,
        v_proj: Linear | Module | None = None,
        kv_proj: Linear | Module | None = None,
        o_proj: Linear | Module | None = None,
        g_proj: Linear | Module | None = None,
        interleaved_gate: bool = False,
        use_k_as_v: bool = False,
        transpose_qkv: bool = True,
        use_cu_seqlens: bool = False,
        full_gate: bool = False,
        gate_softplus: bool = False,
        tp_split_norm: bool = True,
        select_hq_bits: int = 0,
        qbits_key: str = "bits",
        qsa_indexer: Module | None = None,
        post_rope_norm: bool = False,
        cu_seqlens_key: str = "cu_seqlens",
    ):
        super().__init__(config, key, None)

        self.q_priority = 2 + select_hq_bits
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.gqa = (num_q_heads != num_kv_heads)
        self.sm_scale = sm_scale or self.head_dim ** (-0.5)
        self.rope_settings = rope_settings
        self.rope = None
        self.qsa_indexer = qsa_indexer
        self.register_submodule(qsa_indexer)
        self.out_dtype = out_dtype
        self.sliding_window = sliding_window
        self.window_right = window_right
        self.logit_softcapping = logit_softcapping
        self.interleaved_gate = interleaved_gate
        self.use_cu_seqlens = use_cu_seqlens
        self.cu_seqlens_key = cu_seqlens_key
        self.tp_split_norm = tp_split_norm
        self.use_k_as_v = use_k_as_v
        self.full_gate = full_gate
        self.gate_softplus = gate_softplus
        self.post_rope_norm = post_rope_norm
        assert not gate_softplus or not (full_gate or interleaved_gate), \
            "Attn: gate_softplus is only implemented for the headwise gate"
        self.key_sinks = key_sinks
        self.sinks = None

        if self.num_kv_heads == 0:
            return

        # Create q, k, v projections
        if key_fused_qkv:
            assert not interleaved_gate, "Attn: interleaved_gate not implemented for fused QKV tensor"
            fkey = f"{key}.{key_fused_qkv}"
            frange_q = (0, num_q_heads * head_dim)
            frange_k = (frange_q[1], frange_q[1] + num_kv_heads * head_dim)
            frange_v = (frange_k[1], frange_k[1] + num_kv_heads * head_dim)
        else:
            fkey, frange_q, frange_k, frange_v = None, None, None, None

        if key_q or frange_q:
            f = 2 if interleaved_gate else 1
            self.q_proj = Linear(
                config,
                f"{key}.{key_q}" if key_q else f"{key}.q_proj",
                hidden_size,
                num_q_heads * head_dim * f,
                qmap = qmap + ".input" if qmap is not None else None,
                fkey = fkey,
                frange = frange_q,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".qkv",
                ftranspose_after_load = transpose_qkv,
                trim_padded_out = True,
                qbits_key = qbits_key,
            )
            self.register_submodule(self.q_proj)
        else:
            assert q_proj
            self.q_proj = q_proj
            self.register_submodule(self.q_proj)

        if key_k or frange_k:
            assert key_v or frange_v or use_k_as_v
            self.k_proj = Linear(
                config,
                f"{key}.{key_k}" if key_k else f"{key}.k_proj",
                hidden_size,
                num_kv_heads * head_dim,
                qmap =  qmap + ".input" if qmap is not None else None,
                fkey = fkey,
                frange = frange_k,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".qkv",
                ftranspose_after_load = transpose_qkv,
                trim_padded_out = True,
                qbits_key = qbits_key,
            )
            self.v_proj = Linear(
                config,
                f"{key}.{key_v}" if key_v else f"{key}.v_proj",
                hidden_size,
                num_kv_heads * head_dim,
                qmap =  qmap + ".input" if qmap is not None else None,
                fkey = fkey,
                frange = frange_v,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".qkv",
                ftranspose_after_load = transpose_qkv,
                trim_padded_out = True,
                qbits_key = qbits_key,
            ) if not use_k_as_v else None
            self.register_submodule(self.k_proj)
            self.register_submodule(self.v_proj)
        else:
            if kv_proj:
                self.kv_proj = kv_proj
                self.register_submodule(self.kv_proj)
            else:
                self.k_proj = k_proj
                self.v_proj = v_proj
                self.register_submodule(self.k_proj)
                if self.v_proj:
                    self.register_submodule(self.v_proj)

        # Create o proj
        if key_o:
            self.o_proj = Linear(
                config,
                f"{key}.{key_o}",
                num_q_heads * head_dim,
                hidden_size,
                qmap =  qmap + ".o" if qmap is not None else None,
                out_dtype = out_dtype,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".o" if qmap is not None else None,
                trim_padded_out = True,
                qbits_key = qbits_key,
            )
            self.register_submodule(self.o_proj)
        else:
            assert o_proj
            self.o_proj = o_proj
            self.register_submodule(self.o_proj)

        # Register q/k norms
        if q_norm:
            assert k_norm, "Must have both Q and K norms, or neither"
            self.q_norm = q_norm
            self.k_norm = k_norm
            self.register_submodule(self.q_norm)
            self.register_submodule(self.k_norm)
            if isinstance(q_norm, RMSNorm):
                self.norm_eps = q_norm.rms_norm_eps
                self.norm_constant_bias = q_norm.constant_bias
                assert self.norm_eps == k_norm.rms_norm_eps
            else:
                self.norm_eps = q_norm.layernorm_eps
                self.norm_constant_bias = 0.0
        else:
            self.q_norm = None
            self.k_norm = None
            self.norm_eps = 1e-6
            self.norm_constant_bias = 0.0

        # Register v norm
        if v_norm:
            self.v_norm = v_norm
            self.register_submodule(self.v_norm)
        else:
            self.v_norm = None

        # Register headwise gate
        if key_g:
            assert not interleaved_gate, \
                "Cannot apply both interleaved and headwise gate"
            gate_features = num_q_heads * head_dim if full_gate else num_q_heads
            _qmap = ".input" if full_gate else None
            self.g_proj = Linear(
                config,
                f"{key}.{key_g}",
                hidden_size,
                gate_features,
                qmap = _qmap,
                out_dtype = torch.half,
                pad_to = 1,
                select_hq_bits = select_hq_bits,
                qbits_key = qbits_key,
            )
            self.headwise_gate = not full_gate
            self.register_submodule(self.g_proj)
        else:
            if g_proj:
                self.g_proj = g_proj
                self.headwise_gate = not full_gate
                self.register_submodule(self.g_proj)
            else:
                self.g_proj = None
                self.headwise_gate = False

        self.caps.update({
            "kv_cache": True
        })

        self.cache_layers = []
        self.tp_cache_lookup = {}
        self.tp_reduce = False
        self.dispatch_cache = {}

        self.q_norm_tensor = None
        self.k_norm_tensor = None

        self.has_split_cache = False

        # TP-aware span_heads norm support
        self.tp_span_heads_norm = False
        self.q_global_dim = 0
        self.k_global_dim = 0


    @override
    def optimizer_targets(self):
        q = self.q_proj.optimizer_targets()
        k = self.k_proj.optimizer_targets()
        v = self.v_proj.optimizer_targets() if self.v_proj is not None else []   # use_k_as_v: no V projection
        o = self.o_proj.optimizer_targets()
        return [[q, k + v, o]]


    def load_local(self, device, **kwargs):

        if self.num_kv_heads == 0:
            return

        # Cache
        for cl in self.cache_layers:
            cl.alloc(device)

        if self.rope_settings:
            self.rope = RoPE(
                device,
                self.rope_settings,
            )

        if self.key_sinks:
            self.sinks = self.config.stc.get_tensor(
                f"{self.key}.{self.key_sinks}", device, no_defer = True
            ).float().contiguous()


        # Head norm
        if self.q_norm and not self.post_rope_norm and isinstance(self.q_norm, RMSNorm) and not self.q_norm.span_heads:
            if self.q_norm.unweighted:
                ones = torch.ones(self.head_dim, dtype = torch.half, device = device)
                self.q_norm_tensor = ones
                self.k_norm_tensor = ones
            else:
                self.q_norm_tensor = self.q_norm.weight.data
                self.k_norm_tensor = self.k_norm.weight.data


    @override
    def load(self, device: torch.Device, **kwargs):
        super().load(device, **kwargs)
        self.load_local(device, **kwargs)


    @override
    def get_tensors(self):
        t = {}
        if self.sinks is not None:
            # bf16 -> fp16 is exact at sink-logit magnitudes; stored as loaded
            t[f"{self.key}.{self.key_sinks}"] = self.sinks.half().contiguous()
        return t


    @override
    def unload(self):
        super().unload()


        for cl in self.cache_layers:
            cl.free()

        self.rope = None
        self.sinks = None


        self.q_norm_tensor = None
        self.k_norm_tensor = None


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        if self.num_kv_heads == 0:
            x = torch.zeros_like(x, dtype = self.out_dtype)
            if self.tp_reduce:
                self.tp_collect(params["backend"], x, False)
        else:
            bsz, seqlen, _ = x.shape
            attn_mode = params.get("attn_mode", "flash_attn_nc")
            match attn_mode:
                case "flash_attn":
                    x = self.decode_flash_attn(x, bsz, seqlen, params)
                case "flash_attn_nc":
                    x = self.decode_flash_attn_nc(x, bsz, seqlen, params)
                case _:
                    raise ValueError(f"Unknown attn_mode: {attn_mode}")
            if self.tp_reduce:
                self.tp_collect(params["backend"], x)

        return to2(x, out_dtype, self.out_dtype)


    def project_qkv(self, x: torch.Tensor, params: dict) -> tuple:
        bsz, q_len, dim = x.shape

        q = self.q_proj.forward(x, params)
        if self.interleaved_gate:
            if self.head_dim % 8 == 0 and q.dtype == torch.half:
                qg = q
                q = torch.empty((bsz, q_len, self.num_q_heads, self.head_dim), dtype = torch.half, device = qg.device)
                g = torch.empty((bsz, q_len, self.num_q_heads * self.head_dim), dtype = torch.half, device = qg.device)
                ext.deinterleave_qg(qg, q, g, self.head_dim)
            else:
                q, g = torch.chunk(q.view(bsz, q_len, -1, self.head_dim * 2), 2, dim = -1)
                g = g.reshape(bsz, q_len, -1)
        elif self.g_proj:
            g = self.g_proj.forward(x, params)
        else:
            g = None

        k = self.k_proj.forward(x, params)
        v = self.v_proj.forward(x, params) if not self.use_k_as_v else k

        return self.finish_qkv(q, k, v, g, bsz, q_len, params)


    def finish_qkv(self, q, k, v, g, bsz: int, q_len: int, params: dict) -> tuple:
        q = q.view(bsz, q_len, self.num_q_heads, self.head_dim)
        k = k.view(bsz, q_len, self.num_kv_heads, self.head_dim)
        v = v.view(bsz, q_len, self.num_kv_heads, self.head_dim)

        if self.v_norm is not None:
            v = self.v_norm.forward(v, params, out_dtype = torch.half)

        return q, k, v, g


    def project_o(self, o: torch.Tensor, bsz: int, seqlen: int, params: dict) -> torch.Tensor:
        # o = o.reshape(bsz, seqlen, self.num_q_heads * self.head_dim)
        x = self.o_proj.forward(o, params)
        return x


    def apply_qk_norms_tp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        params: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply Q/K RMSNorm with TP-aware variance reduction.
        Used when span_heads=True and tp_reduce=True.

        The variance is computed locally, then all-reduced across TP ranks
        to get the true global variance.
        """
        backend = params["backend"]
        orig_q_shape = q.shape
        orig_k_shape = k.shape
        bsz, seq_len = q.shape[0], q.shape[1]

        # Flatten head dimension for norm computation: (bsz, seq, num_heads*head_dim)
        q_flat = q.view(bsz, seq_len, -1).float()
        k_flat = k.view(bsz, seq_len, -1).float()

        # Compute local sum of squares
        q_sq_sum = q_flat.pow(2).sum(dim=-1, keepdim=True)
        k_sq_sum = k_flat.pow(2).sum(dim=-1, keepdim=True)

        # Native TP backend requires data_size (numel * 2 bytes) to be multiple of 16.
        # So numel must be multiple of 8. We have 2 values (q, k) per position.
        # Flatten to 1D and pad to multiple of 8 elements.
        qk_sq_sum = torch.cat([q_sq_sum.view(-1), k_sq_sum.view(-1)])  # (bsz*seq_len*2,)
        numel = qk_sq_sum.numel()
        pad_to = (numel + 7) // 8 * 8
        if pad_to > numel:
            qk_sq_sum = torch.nn.functional.pad(qk_sq_sum, (0, pad_to - numel))
        backend.all_reduce(qk_sq_sum)
        # Extract back (first half is q, second half is k)
        half = bsz * seq_len
        q_sq_sum = qk_sq_sum[:half].view(bsz, seq_len, 1)
        k_sq_sum = qk_sq_sum[half:half*2].view(bsz, seq_len, 1)

        # Compute global variance (sum / global_dim)
        q_var = q_sq_sum / self.q_global_dim
        k_var = k_sq_sum / self.k_global_dim

        # Compute normalization factors
        q_rmf = torch.rsqrt(q_var + self.norm_eps)
        k_rmf = torch.rsqrt(k_var + self.norm_eps)

        # Get weights (handle constant_bias if needed)
        q_w = self.q_norm.weight
        k_w = self.k_norm.weight
        if self.norm_constant_bias != 0.0:
            q_w = q_w + self.norm_constant_bias
            k_w = k_w + self.norm_constant_bias

        # Apply normalization and reshape back
        q = (q_flat * q_rmf * q_w).half().view(orig_q_shape)
        k = (k_flat * k_rmf * k_w).half().view(orig_k_shape)

        return q, k


    def _apply_rope_and_qk_norm(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position: int,
        positions: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        inv_freq: torch.Tensor | None,
        params: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.q_norm and not self.post_rope_norm:
            if self.tp_span_heads_norm:
                q, k = self.apply_qk_norms_tp(q, k, params)
            elif not self.rope or self.q_norm_tensor is None:
                q = self.q_norm.forward(q, params, out_dtype = torch.half)
                k = self.k_norm.forward(k, params, out_dtype = torch.half)

        if self.rope:
            q, k = self.rope.apply(
                q, k,
                position,
                positions,
                position_ids,
                True,
                self.q_norm_tensor if not self.tp_span_heads_norm and not self.post_rope_norm else None,
                self.k_norm_tensor if not self.tp_span_heads_norm and not self.post_rope_norm else None,
                self.norm_eps,
                self.norm_constant_bias,
                inv_freq,
            )

        if self.q_norm and self.post_rope_norm:
            if self.tp_span_heads_norm:
                q, k = self.apply_qk_norms_tp(q, k, params)
            else:
                q = self.q_norm.forward(q, params, out_dtype = torch.half)
                k = self.k_norm.forward(k, params, out_dtype = torch.half)

        return q, k


    def decode_flash_attn_nc(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        params: dict,
    ):
        causal = params.get("causal", True)
        position = params.get("position", 0)
        positions = get_for_device(params, "positions", self.device, None)
        position_ids = get_for_device(params, "position_ids", self.device, None)
        inv_freq = get_for_device(params, "inv_freq", self.device, None)
        cu_seqlens = get_for_device(params, self.cu_seqlens_key, self.device, None) if self.use_cu_seqlens else None
        max_seqlen = params["max_seqlen"] if cu_seqlens is not None else None
        if params.get("sim_kvq"):
            raise ValueError("量子化器では KV キャッシュをシミュレートできません")

        # QSA: Above sparse threshold, project/pool/select and attend through the gathered-GQA kernel
        # (flat-K/V variant of the BC sparse kernels)
        qsa_q_idx = qsa_pooled = None
        if self.qsa_indexer is not None:
            assert cu_seqlens is None, "QSA indexer: cu_seqlens batching not supported in nc mode"
            assert causal and position == 0 and positions is None
            if seqlen > self.qsa_indexer.sparse_threshold():
                qsa_q_idx, raw_k = self.qsa_indexer.project(x, self.rope, params)
                qsa_pooled = self.qsa_indexer.pool_keys(raw_k, self.rope, params)

        q, k, v, g = self.project_qkv(x, params)

        q, k = self._apply_rope_and_qk_norm(
            q, k, position, positions, position_ids, inv_freq, params
        )

        if qsa_q_idx is not None:
            o = self.qsa_indexer.sparse_attend_nc(self, q, k, v, qsa_q_idx, qsa_pooled)
        else:
            o = attn_dispatch(
                q = q,
                k = k,
                v = v,
                cu_seqlens = cu_seqlens,
                max_seqlen = max_seqlen,
                causal = causal,
                sm_scale = self.sm_scale,
                window_size = self.sliding_window,
                window_right = self.window_right,
                softcap = self.logit_softcapping,
                sinks = self.sinks,
                dispatch_cache = self.dispatch_cache,
            )

        if self.headwise_gate:
            if o.is_cuda:
                if self.gate_softplus: ext.mul_softplus_broadcast_(o, g)
                else: ext.mul_sigmoid_broadcast_(o, g)
            elif self.gate_softplus:
                o = o * torch.nn.functional.softplus(g.float()).to(o.dtype).unsqueeze(-1)
            else:
                o = o * g.sigmoid().unsqueeze(-1)
        o = o.reshape((bsz, seqlen, self.num_q_heads * self.head_dim))
        if self.full_gate or self.interleaved_gate:
            if o.is_cuda:
                ext.mul_sigmoid_(o, g)
            else:
                o = o * g.sigmoid()

        o = self.project_o(o, bsz, seqlen, params)
        return o


    def decode_flash_attn(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        params: dict,
    ):
        raise NotImplementedError("KV-cache inference attention is not included in the quantizer build.")
