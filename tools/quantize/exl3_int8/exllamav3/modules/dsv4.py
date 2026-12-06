from __future__ import annotations
from typing_extensions import override
import torch
import os
from ..model.config import Config
from .module import Module
from .linear import Linear
from .rmsnorm import RMSNorm
from ..ext import exllamav3_ext as ext
from ..util.rope import RopeStyle, yarn_inv_freq
from ..util.tensor import g_tensor_cache
from .attention_fn.dsa_triton import dsa_attn, dsa_indexer_scores
bc_dsa_enable = False

# Multi-job decode via the batched path: one projection pass, one MULTIROW attention
# call and one grouped o_proj over all rows (per-slot state addressed through slot-id /
# per-job position arrays in-kernel). EXL3_DSV4_BATCH_EAGER=0 restores the loop
dsv4_batch_eager = os.environ.get("EXL3_DSV4_BATCH_EAGER", "1") != "0"
# Capture the batched step as one CUDA graph per (cache layer, B, S) after two warmup
# runs; EXL3_DSV4_BATCH_GRAPH=0 keeps the eager batched chain
dsv4_batch_graph = os.environ.get("EXL3_DSV4_BATCH_GRAPH", "1") != "0"
from ..constants import PAGE_SIZE

# Reference: transformers models/deepseek_v4 (paper §2)

def _ext_rope(x, inv_freq, position = 0, position_ids = None):
    # In-place GPT-J rotation of a (bsz, seq, heads, rope_dim) tensor via ext.rope. x may be
    # a trailing-slice VIEW of wider heads. De-rotation (paper eq. 26) uses a negated inv_freq
    # table. attn_factor is 1.0 by V4 semantics (yarn mscale never applied to cos/sin).
    ext.rope(
        x, x, None, None, inv_freq, position, None, position_ids,
        int(RopeStyle.GPTJ), 1.0, None, None, 1e-6, 0.0, 0.0, 0, 1, 0,
    )


class DSV4CompressorState:
    """
    Cross-chunk state interface for one compressor (one entry name in HF terms). The
    compressor calls, in order:

    - entry_count (positioning)
    - get_buffer (rows carried from previous chunks)
    - store_rows (persist this chunk's projected rows)
    - advance_entries (windows emitted; consume rows)
    - get_overlap / set_overlap (Ca slice, overlapping scheme only).

    This base class is the simple in-memory implementation (whole-tensor buffers, no rewind); the
    cache layer provides a ring-backed subclass whose bookkeeping is derived from the absolute
    position so that rewind is pure cursor arithmetic.
    """

    def __init__(self):
        self._rows_kv = None       # (bsz, n, proj_width) fp32: rows not yet consumed
        self._rows_gate = None
        self._overlap = None       # (kv (bsz, m, hd), gate (bsz, m, hd)) fp32 or None
        self._count = 0

    @property
    def entry_count(self):
        return self._count

    def get_buffer(self):
        if self._rows_kv is None or self._rows_kv.shape[1] == 0:
            return None
        return self._rows_kv, self._rows_gate

    def store_rows(self, kv_new, gate_new):
        if self._rows_kv is None or self._rows_kv.shape[1] == 0:
            self._rows_kv, self._rows_gate = kv_new, gate_new
        else:
            self._rows_kv = torch.cat([self._rows_kv, kv_new], dim = 1)
            self._rows_gate = torch.cat([self._rows_gate, gate_new], dim = 1)

    def advance_entries(self, nw, m):
        self._count += nw
        if nw and self._rows_kv is not None:
            self._rows_kv = self._rows_kv[:, nw * m:].contiguous()
            self._rows_gate = self._rows_gate[:, nw * m:].contiguous()

    def get_overlap(self):
        return self._overlap

    def set_overlap(self, kv, gate):
        self._overlap = (kv.clone(), gate.clone())


class DSV4Compressor:
    """
    Torch-composed compressor shared by HCA (width = head_dim, non-overlapping) and CSA /
    indexer (width = 2 * head_dim: the Ca / Cb overlapping-window scheme). Stateless when
    state is None (complete windows within the chunk only, remainder discarded), stateful
    otherwise (buffer + overlap carried across chunks).

    Not a Module: owned by DSV4Attention, which registers the child Linears/norm.
    """


    def __init__(
        self,
        attn,
        key,
        head_dim,
        compress_rate,
        overlapping,
        qmap,
        select_hq_bits,
        wkv: Linear | None = None,
        wgate: Linear | None = None,
        norm: RMSNorm | None = None,
    ):
        cfg = attn.config
        proj_width = 2 * head_dim if overlapping else head_dim
        self.head_dim = head_dim
        self.rope_dim = attn.rope_head_dim if head_dim > attn.rope_head_dim else head_dim
        self.compress_rate = compress_rate
        self.overlapping = overlapping
        self.key = key
        self.wkv = wkv if wkv is not None else Linear(
            cfg, f"{key}.wkv", attn.hidden_size, proj_width, qmap = qmap, out_dtype = torch.half, trim_padded_out = True,
            select_hq_bits = select_hq_bits,
        )
        self.wgate = wgate if wgate is not None else Linear(
            cfg, f"{key}.wgate", attn.hidden_size, proj_width, qmap = qmap, out_dtype = torch.half, trim_padded_out = True,
            select_hq_bits = select_hq_bits,
        )
        self.norm = norm if norm is not None else RMSNorm(cfg, f"{key}.norm", attn.rms_norm_eps)
        self.ape = None  # (compress_rate, proj_width) fp32, loaded by DSV4Attention.load
        self.fused_inv_freq = None
        self.fused_norm_w = None


    def _build_fused(self):
        self.fused_norm_w = self.norm.weight.data
        if self.fused_norm_w.dtype != torch.half:
            self.fused_norm_w = self.fused_norm_w.half().contiguous()


    def forward_fused(self, x, params, buf_kv, buf_gate, ovl, dest_a, dest_b, position,
                      pool_bt = None, pool_epp = 0, stage_rel = False):
        if self.fused_norm_w is None:
            self._build_fused()
        kv = self.wkv.forward(x, params)[0]
        gate = self.wgate.forward(x, params)[0]
        ext.dsv4_compress(
            kv, gate, buf_kv, buf_gate, ovl, self.ape, self.fused_norm_w,
            self.norm.rms_norm_eps, self.fused_inv_freq, dest_a, dest_b, position,
            None, self.compress_rate, None, pool_bt, pool_epp, stage_rel,
        )


    def forward(self, x, params, inv_freq, state: DSV4CompressorState | None = None):
        """x (bsz, seq, hidden) half. Returns newly emitted compressed entries
        (bsz, n_windows, head_dim) half, roped at their window positions
        (w + entry_count) * compress_rate. With a state, sub-window remainders are buffered
        for the next chunk and the Ca overlap slice is carried; entry_count is advanced."""
        bsz, seq, _ = x.shape
        m = self.compress_rate
        kv_new = self.wkv.forward(x, params).float()
        gate_new = self.wgate.forward(x, params).float()
        kv, gate = kv_new, gate_new
        fwp = 0
        if state is not None:
            fwp = state.entry_count * m
            buf = state.get_buffer()
            if buf is not None:
                kv = torch.cat([buf[0], kv], dim = 1)
                gate = torch.cat([buf[1], gate], dim = 1)
            state.store_rows(kv_new, gate_new)
        usable = (kv.shape[1] // m) * m
        if usable == 0:
            return x.new_zeros((bsz, 0, self.head_dim))
        kv = kv[:, :usable].view(bsz, -1, m, kv.shape[-1])
        gate = gate[:, :usable].view(bsz, -1, m, gate.shape[-1]) + self.ape
        nw = kv.shape[1]
        if state is not None:
            state.advance_entries(nw, m)
        if self.overlapping:
            hd = self.head_dim
            new_kv = kv.new_zeros((bsz, nw, 2 * m, hd))
            new_gate = gate.new_full((bsz, nw, 2 * m, hd), -float("inf"))
            new_kv[:, :, m:] = kv[..., hd:]
            new_gate[:, :, m:] = gate[..., hd:]
            if nw > 1:
                new_kv[:, 1:, :m] = kv[:, :-1, :, :hd]
                new_gate[:, 1:, :m] = gate[:, :-1, :, :hd]
            if state is not None:
                ovl = state.get_overlap()
                if ovl is not None:
                    new_kv[:, 0, :m] = ovl[0]
                    new_gate[:, 0, :m] = ovl[1]
                # NOTE: the saved gate slice already carries the position bias (ape); it is
                # not re-added when restored into the next window's first half (HF semantics)
                state.set_overlap(kv[:, -1, :, :hd], gate[:, -1, :, :hd])
            kv, gate = new_kv, new_gate
        comp = (kv * gate.softmax(dim = 2)).sum(dim = 2)
        comp = self.norm.forward(comp.half(), params)
        wpos = (torch.arange(nw, device = x.device, dtype = torch.int) * m + fwp)
        _ext_rope(comp.view(bsz, nw, 1, self.head_dim)[..., -self.rope_dim:], inv_freq,
                  position_ids = wpos.unsqueeze(0).expand(bsz, -1).contiguous())
        return comp


    def modules(self):
        return [self.wkv, self.wgate, self.norm]


class DSV4Attention(Module):

    def __init__(
        self,
        config: Config,
        key: str,
        layer_idx: int,
        layer_type: str,  # "sliding" | "csa" | "hca"
        hidden_size: int,
        num_q_heads: int,
        head_dim: int,
        rope_head_dim: int,
        q_lora_rank: int,
        o_groups: int,
        o_lora_rank: int,
        sliding_window: int,
        compress_rate: int | None = None,
        index_n_heads: int | None = None,
        index_head_dim: int | None = None,
        index_topk: int | None = None,
        rope_theta: float = 10000.0,
        compress_rope_theta: float = 160000.0,
        rope_scaling: dict | None = None,
        rms_norm_eps: float = 1e-6,
        qmap: str | None = None,
        out_dtype: torch.dtype | None = None,
        qbits_key: str = "bits",
        select_hq_bits: int = 0,
        q_a: Linear | None = None,
        q_norm: RMSNorm | None = None,
        q_b: Linear | None = None,
        wkv: Linear | None = None,
        kv_norm: RMSNorm | None = None,
        wo_a: list | None = None,
        wo_b: Linear | None = None,
        idx_wq_b: Linear | None = None,
        idx_weights: Linear | None = None,
        tp_defer_compressors: bool = False,
    ):
        super().__init__(config = config, key = key, qmap = None)
        self.q_priority = 2 + select_hq_bits
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.hidden_size = hidden_size
        self.num_q_heads = num_q_heads
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.o_groups = o_groups
        self.o_lora_rank = o_lora_rank
        self.sliding_window = sliding_window
        self.compress_rate = compress_rate
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.rope_theta = rope_theta
        self.compress_rope_theta = compress_rope_theta
        self.rope_scaling = rope_scaling
        self.rms_norm_eps = rms_norm_eps
        self.out_dtype = out_dtype
        self.sm_scale = head_dim ** -0.5

        # For the model-level allocator conventions (not a KV cache module yet -- M2)
        self.num_kv_heads = 1

        # TP bookkeeping; set before the zero-width early return below (forward() and the
        # TP import glue touch these on ranks that hold none of this layer's o_groups)
        self.tp_reduce = False
        self.tp_mode = False
        self.has_split_cache = False
        self.tp_recurrent_lookup = {}
        self.tp_cache_lookup = {}
        self.recurrent_layers = []
        self.cache_layers = []
        self.sinks = None  # (num_q_heads,) fp32
        self.compressor = None
        self.indexer = None
        self.idx_wq_b = None
        self.idx_weights = None
        self.inv_freq_main = None
        self.inv_freq_compress = None

        if num_q_heads == 0:
            # Zero-width TP shard: no weights, no state, no caps (keeps the rank out of
            # the child's kv/recurrent module lists); forward() contributes zeros
            self.q_a = self.q_norm = self.q_b = self.wkv = self.kv_norm = None
            self.wo_a = []
            self.wo_b = None
            return

        self.q_a = q_a if q_a is not None else Linear(
            config,
            f"{key}.wq_a",
            hidden_size,
            q_lora_rank,
            qmap = qmap,
            out_dtype = torch.half,
            qbits_key = qbits_key,
            trim_padded_out = True,
            select_hq_bits = select_hq_bits,
        )
        self.q_norm = q_norm if q_norm is not None else RMSNorm(config, f"{key}.q_norm", rms_norm_eps)
        self.q_b = q_b if q_b is not None else Linear(
            config,
            f"{key}.wq_b",
            q_lora_rank,
            num_q_heads * head_dim,
            qmap = f"{key}.q_b",
            out_dtype = torch.half,
            qbits_key = qbits_key,
            trim_padded_out = True,
            select_hq_bits = select_hq_bits,
        )
        self.wkv = wkv if wkv is not None else Linear(
            config,
            f"{key}.wkv",
            hidden_size,
            head_dim,
            qmap = qmap,
            out_dtype = torch.half,
            qbits_key = qbits_key,
            trim_padded_out = True,
            select_hq_bits = select_hq_bits,
        )
        self.kv_norm = kv_norm if kv_norm is not None else RMSNorm(config, f"{key}.kv_norm", rms_norm_eps)

        group_width = num_q_heads * head_dim // o_groups
        self.wo_a = wo_a if wo_a is not None else [
            Linear(
                config,
                f"{key}.wo_a.slice.{g}",
                group_width,
                o_lora_rank,
                fkey = f"{key}.wo_a",
                frange = [g * o_lora_rank,
                (g + 1) * o_lora_rank],
                frange_dim = 0,
                qmap = f"{key}.o.{g}",
                out_dtype = torch.half,
                qbits_key = qbits_key,
                trim_padded_out = True,
                select_hq_bits = select_hq_bits,
            )
            for g in range(o_groups)
        ]
        self.wo_b = wo_b if wo_b is not None else Linear(
            config,
            f"{key}.wo_b",
            o_groups * o_lora_rank,
            hidden_size,
            qmap = f"{key}.o_b",
            out_dtype = torch.float,
            qbits_key = qbits_key,
            trim_padded_out = True,
            select_hq_bits = select_hq_bits,
        )
        self.idx_wq_b = idx_wq_b
        self.idx_weights = idx_weights
        if layer_type in ("csa", "hca") and not tp_defer_compressors:
            self.compressor = DSV4Compressor(
                self,
                f"{key}.compressor",
                head_dim,
                compress_rate,
                overlapping = (layer_type == "csa"),
                qmap = qmap,
                select_hq_bits = select_hq_bits
            )
        if layer_type == "csa" and not tp_defer_compressors:
            self.indexer = DSV4Compressor(
                self,
                f"{key}.indexer.compressor",
                index_head_dim,
                compress_rate,
                overlapping = True,
                qmap = qmap,
                select_hq_bits = select_hq_bits
            )
        if layer_type == "csa" and self.idx_wq_b is None:
            self.idx_wq_b = Linear(
                config,
                f"{key}.indexer.wq_b",
                q_lora_rank,
                index_n_heads * index_head_dim,
                qmap = f"{key}.q_b",
                out_dtype = torch.half,
                qbits_key = qbits_key,
                trim_padded_out = True,
                select_hq_bits = select_hq_bits,
            )

            # Router-like scoring head: 4096 -> 64 (one logit per indexer head), unquantized
            self.idx_weights = Linear(
                config,
                f"{key}.indexer.weights_proj",
                hidden_size,
                index_n_heads,
                qmap = None,
                out_dtype = torch.half,
                pad_to = 1,
            )

        for m in [
            self.q_a,
            self.q_norm,
            self.q_b,
            self.wkv,
            self.kv_norm,
            *self.wo_a,
            self.wo_b,
            self.idx_wq_b,
            self.idx_weights
        ]:
            self.register_submodule(m)

        for comp in [
            self.compressor,
            self.indexer
        ]:
            if comp is not None:
                for m in comp.modules():
                    self.register_submodule(m)

        self.inv_freq_main = None
        self.inv_freq_compress = None

        # Hybrid cache pattern: fixed-size per-slot recurrent state (SWA ring, compressor
        # sub-window buffers, overlap snapshots) plus, for CSA/HCA layers, paged pools that
        # alias the token page table (CacheLayer_dsa)
        self.caps.update({"recurrent_cache": True})
        self.layer_state_cls = None
        self.recurrent_layers = []
        self.tp_recurrent_lookup = {}
        self.cache_layers = []
        if self.layer_type in ("csa", "hca"):
            self.caps.update({"kv_cache": True})


    def cache_layer_type(self, default, kwargs: dict):
        raise NotImplementedError("KV-cache inference attention is not included in the quantizer build.")


    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        self.sinks = stc.get_tensor(f"{self.key}.attn_sink", device, no_defer = True).float().contiguous()

        self.inv_freq_main = yarn_inv_freq(self.rope_head_dim, self.rope_theta, device)
        self.inv_freq_compress = yarn_inv_freq(
            self.rope_head_dim, self.compress_rope_theta, device, rope_scaling = self.rope_scaling)
        self.inv_freq_main_neg = -self.inv_freq_main
        self.inv_freq_compress_neg = -self.inv_freq_compress

        # Head norms fused into the qkv rope call: unweighted q head norm = ones weight # (same dtype
        # as the kv norm weight; the kernel requires matching dtypes). .data references only
        self.kv_norm_w = self.kv_norm.weight.data
        self.q_ones = torch.ones(self.head_dim, dtype = self.kv_norm_w.dtype, device = device)

        if self.compressor is not None:
            self.compressor.ape = stc.get_tensor(f"{self.compressor.key}.ape", device, no_defer = True).float().contiguous()
            self.compressor.fused_inv_freq = self.inv_freq_compress
        if self.indexer is not None:
            self.indexer.fused_inv_freq = self.inv_freq_compress
            self.indexer.ape = stc.get_tensor(f"{self.indexer.key}.ape", device, no_defer = True).float().contiguous()
        for rl in self.recurrent_layers:
            rl.alloc(device)
        for cl in self.cache_layers:
            cl.alloc(device)


    @override
    def unload(self):
        super().unload()
        for cl in self.cache_layers:
            cl.free()
        for rl in self.recurrent_layers:
            rl.free()
        self.sinks = None
        if self.compressor is not None:
            self.compressor.ape = None
            self.compressor.fused_norm_w = None
            self.compressor.fused_inv_freq = None
        if self.indexer is not None:
            self.indexer.ape = None
            self.indexer.fused_norm_w = None
            self.indexer.fused_inv_freq = None
        self.inv_freq_main = self.inv_freq_compress = None
        self.inv_freq_main_neg = self.inv_freq_compress_neg = None
        self.q_ones = self.kv_norm_w = None


    @override
    def get_tensors(self):
        t = {f"{self.key}.attn_sink": self.sinks.contiguous()}
        if self.compressor is not None:
            t[f"{self.compressor.key}.ape"] = self.compressor.ape.contiguous()
        if self.indexer is not None:
            t[f"{self.indexer.key}.ape"] = self.indexer.ape.contiguous()
        return t


    @override
    def weights_numel(self):
        n = sum(m.weights_numel() for m in self.modules)
        n += self.num_q_heads
        for comp in [self.compressor, self.indexer]:
            if comp is not None:
                n += comp.compress_rate * (2 if comp.overlapping else 1) * comp.head_dim
        return n


    @override
    def optimizer_targets(self):
        return [t for m in self.modules for t in m.optimizer_targets()]


    def _rope_type(self):
        return self.inv_freq_main if self.layer_type == "sliding" else self.inv_freq_compress


    def _rope_type_neg(self):
        return self.inv_freq_main_neg if self.layer_type == "sliding" else self.inv_freq_compress_neg


    def _project_qkv(self, x, params, position):
        """Shared front: q_a/q_norm/q_b and wkv, then ONE in-place ext.rope call that also
        applies both head norms (unweighted per-head q norm via a ones weight, weighted
        kv_norm) before rotating the trailing rope slice (rotate_offset)."""
        bsz, seq, _ = x.shape
        rd = self.rope_head_dim
        q_res = self.q_norm.forward(self.q_a.forward(x, params), params, out_dtype = torch.half)
        q = self.q_b.forward(q_res, params).view(bsz, seq, self.num_q_heads, self.head_dim)
        kv = self.wkv.forward(x, params).view(bsz, seq, 1, self.head_dim)
        ext.rope(
            q, q, kv, kv,
            self._rope_type(), position, None, None,
            int(RopeStyle.GPTJ), 1.0, self.q_ones, self.kv_norm_w,
            self.rms_norm_eps, 0.0, 0.0, 0, 1, self.head_dim - rd,
        )
        return q_res, q, kv.view(bsz, seq, self.head_dim)


    def _project_o_grouped(self, o, params, out_dtype):
        o = torch.cat([self.wo_a[g].forward(o[g], params) for g in range(self.o_groups)], dim = -1)
        return self.wo_b.forward(o, params, out_dtype = out_dtype or self.out_dtype)


    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        if self.num_q_heads == 0:
            # Zero-width TP shard: contribute nothing, keep the collective aligned
            y = torch.zeros_like(x, dtype = out_dtype or self.out_dtype)
            if self.tp_reduce:
                self.tp_collect(params["backend"], y, False)
            return y
        mode = params.get("attn_mode", "flash_attn_nc")
        if mode != "flash_attn_nc":
            raise ValueError(f"Unsupported attention mode: {mode}")
        y = self._forward_nc(x, params, out_dtype)
        if self.tp_reduce:
            self.tp_collect(params["backend"], y)
        return y


    def _forward_nc(self, x, params, out_dtype):
        """
        Stateless single-shot pass (HF cache = None semantics: every complete compressor
        window in the chunk is compressed, the remainder discarded). Same kernels as the
        cached path:

        - fused compressor into throwaway scratch pools
        - indexer top-k index lists,
        - dsa_attn with in-chunk window indices and the fused derot/grouped epilogue

        No masks or eager attention are ever materialized.
        """
        bsz, seq, _ = x.shape
        device = x.device
        position = params.get("position", 0)

        q_res, q, kv = self._project_qkv(x, params, position)

        # Window rows come from the chunk itself (win_floor == q_pos0: no prior rows in nc)
        w = self.sliding_window

        m = self.compress_rate if self.compressor is not None else 1
        T = seq // m if self.compressor is not None else 0
        hpg = self.num_q_heads // self.o_groups
        hd = self.head_dim
        D_c, D_r = hd - self.rope_head_dim, self.rope_head_dim

        if self.compressor is not None:
            cap = max(T, 1)
            rows = min(seq, PAGE_SIZE + m)
            pool_c = g_tensor_cache.get(device, (cap, D_c), torch.half, "dsv4_nc_pool_c")
            pool_r = g_tensor_cache.get(device, (cap, D_r), torch.half, "dsv4_nc_pool_r")
            ring_kv = g_tensor_cache.get(device, (rows, self.compressor.wkv.out_features_unpadded),
                                         torch.half, "dsv4_nc_ring_kv")
            ring_gate = g_tensor_cache.get(device, ring_kv.shape, torch.half, "dsv4_nc_ring_gate")
            ovl = g_tensor_cache.get(device, (1, 2, m, hd), torch.float, "dsv4_nc_ovl") \
                if self.layer_type == "csa" else None
            bt = torch.arange(-(-cap // PAGE_SIZE), dtype = torch.int32, device = device).unsqueeze(0)
        else:
            pool_c = x.new_empty((1, D_c), dtype = torch.half)
            pool_r = x.new_empty((1, D_r), dtype = torch.half)
            bt = torch.zeros((1, 1), dtype = torch.int32, device = device)

        outs = []
        for b in range(bsz):
            indices = None
            k_len = 0
            if self.compressor is not None:
                # Window positions count from 0 in the stateless path (fwp = 0), matching
                # the HF cache = None reference; causal bounds use the absolute positions
                self.compressor.forward_fused(
                    x[b:b + 1], params, ring_kv, ring_gate, ovl, pool_c, pool_r, 0)
                if self.layer_type == "csa":
                    idx_hd = self.index_head_dim
                    pool_idx = g_tensor_cache.get(device, (max(T, 1), idx_hd), torch.half, "dsv4_nc_pool_idx")
                    iring_kv = g_tensor_cache.get(device, (rows, self.indexer.wkv.out_features_unpadded), torch.half, "dsv4_nc_iring_kv")
                    iring_gate = g_tensor_cache.get(device, iring_kv.shape, torch.half, "dsv4_nc_iring_gate")
                    iovl = g_tensor_cache.get(device, (1, 2, m, idx_hd), torch.float, "dsv4_nc_iovl")
                    self.indexer.forward_fused(x[b:b + 1], params, iring_kv, iring_gate, iovl, pool_idx, None, 0)
                    if T > self.index_topk:
                        indices, k_len = self._indexer_topk(
                            x[b:b + 1], params, q_res[b:b + 1], pool_idx[:T], T, position)

            out = dsa_attn(
                q[b].half().contiguous(), pool_c, pool_r, bt, sinks = self.sinks,
                kv_chunk = kv[b].contiguous(), win_len = w, win_floor = position,
                indices = indices, k_len = k_len, pool_len = T, q_pos0 = position,
                compress_rate = m, scale = self.sm_scale,
                derot_inv_freq = self._rope_type_neg(), groups = self.o_groups, group_major = True,
                out = torch.empty((self.o_groups, seq, hpg * hd), dtype = torch.half, device = device),
                nc_chunk = bool(params.get("nc_chunk", False)),
            )
            outs.append(self._project_o_grouped(out.unsqueeze(1), params, out_dtype))
        return torch.cat(outs, dim = 0) if bsz > 1 else outs[0]


    def _indexer_topk(
        self,
        x,
        params,
        q_res,
        idx_pool,
        ec,
        pos0,
        q_idx_pre = None,
        block_table = None,
        epp = 0,
    ):
        """Lightning-indexer scoring + top-k selection over the indexer key pool (ec valid
        rows). The indexer query rope uses the compress table at the query positions == this
        layer's own cos/sin (CSA layers rope with the compress table). Causal bounds and the
        head-weight scale live in the scoring kernel; the -1-padded int32 index list comes
        from the pack kernel. Returns (indices (seq, K_pad) int32, k_len)."""
        _, seq, _ = x.shape
        if q_idx_pre is not None:
            q_idx = q_idx_pre.view(1, seq, self.index_n_heads, self.index_head_dim)
        else:
            q_idx = self.idx_wq_b.forward(q_res, params).view(1, seq, self.index_n_heads, self.index_head_dim).contiguous()
        _ext_rope(q_idx[..., -self.rope_head_dim:], self.inv_freq_compress, position = pos0)
        wts = self.idx_weights.forward(x, params)
        scores = dsa_indexer_scores(q_idx[0], wts[0], idx_pool, pos0, self.compress_rate, ec,
                                    block_table = block_table, epp = epp)
        k = min(self.index_topk, ec)
        K_pad = -(-k // 32) * 32
        indices = torch.empty((seq, K_pad), dtype = torch.int32, device = x.device)
        ext.dsa_topk(scores, indices, k, None, 0)
        return indices, k
