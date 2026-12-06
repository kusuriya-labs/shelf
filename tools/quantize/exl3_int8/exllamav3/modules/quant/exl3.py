from __future__ import annotations
import torch
from ...model.config import Config
from .exl3_lib.quantize import preapply_had_l, preapply_had_r, had_k, had_n, codebook_mul1_mult
from ...ext import exllamav3_ext as ext
import os

MAX_RECONSTRUCT_SLICE_N = 32768
RECONSTRUCT_SLICE_GRANULARITY_N = 128

no_fused_reconstruct = os.environ.get("EXL3_NO_FUSED_RECONSTRUCT", "0") != "0"

_int8_fixed_grid = os.environ.get("EXL3_INT8_FIXED_GRID", "0") != "0"
INT8_FIXED_S0 = 4.0 * 887.0 / 131072.0

def _hgemm_fp16_out() -> bool:
    return os.environ.get("EXL3_HGEMM_FP16_OUT", "0") != "0"

class LinearEXL3:

    quant_type: str = "exl3"

    def __init__(
        self,
        config: Config | None,
        in_features: int,
        out_features: int,
        scale: torch.Tensor | None = None,
        su: torch.Tensor | None = None,
        sv: torch.Tensor | None = None,
        suh: torch.Tensor | None = None,
        svh: torch.Tensor | None = None,
        trellis: torch.Tensor | None = None,
        mcg: torch.Tensor | None = None,
        mul1: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        transformers_fix: bool = False,
        key: str | None = None,
        s0: torch.Tensor | None = None,
        rowblk_rates=None, rowblk_word_offs=None
    ):
        assert scale is None, "scale is no longer used"
        assert su is not None or suh is not None, "either su (packed) or suh (unpacked) is required"
        assert sv is not None or svh is not None, "either sv (packed) or svh (unpacked) is required"
        assert trellis is not None, "trellis is required"
        if su is not None: assert su.dtype == torch.int16, "su is wrong datatype"
        if sv is not None: assert sv.dtype == torch.int16, "sv is wrong datatype"
        if suh is not None: assert suh.dtype == torch.half, "suh is wrong datatype"
        if svh is not None: assert svh.dtype == torch.half, "svh is wrong datatype"
        assert trellis.dtype == torch.int16, "trellis is wrong datatype"
        self.rowblk_rates = rowblk_rates
        self.rowblk_word_offs = rowblk_word_offs
        self.row_layout = None
        if rowblk_rates is not None:
            if (rowblk_word_offs is None or rowblk_rates.ndim != 1 or rowblk_word_offs.ndim != 1
                    or in_features % 128 or out_features % 128):
                raise ValueError(f"不正な行ブロック表: {key}")
            rates = rowblk_rates.tolist()
            offsets = rowblk_word_offs.tolist()
            if (trellis.ndim != 1 or len(rates) != out_features // 128 or
                len(offsets) != len(rates) + 1 or offsets[0] != 0 or offsets[-1]*2 != trellis.numel() or
                any(rate not in (2,4,5,6,7,8,9,10,12,14,16) or
                    offsets[i+1]-offsets[i] != 2*in_features*rate for i,rate in enumerate(rates))):
                raise ValueError(f"不正な行ブロック表: {key}")
            self.row_layout = list(zip(rates, offsets))
        elif trellis.ndim != 3 or rowblk_word_offs is not None:
            raise ValueError(f"不正なトレリスの形状: {key}")

        if bias is not None and bias.dtype == torch.float: bias = bias.to(torch.half)

        if config is None:
            from ...model.config import NullConfig
            config = NullConfig()
        self.config = config
        self.transformers_fix = transformers_fix
        self.key = key

        # self.scale = scale.item()
        self.su = None
        self.sv = None
        self.suh = suh if suh is not None else self.unpack_bf(su)
        self.svh = svh if svh is not None else self.unpack_bf(sv)
        self.trellis = trellis
        self.K, remainder = divmod(trellis.shape[-1], 16) if self.row_layout is None else (0, 0)
        self.half_bit = remainder == 8
        if remainder and (not self.half_bit or self.K not in (2, 3, 4) or mul1 is None):
            raise ValueError(f"不正な交互幅のタイル: {key}")
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.swap_device = None
        self.out_dtype = out_dtype
        self.default_out_dtype = out_dtype or torch.half

        self.mcg_tensor = mcg
        self.mul1_tensor = mul1
        self.mcg = self.mcg_tensor is not None
        self.mul1 = self.mul1_tensor is not None
        # The multiplier (and with it the tile order) is a build-time property of the ext: a model made for the other
        # format would decode to noise.
        if self.mul1:
            assert (int(self.mul1_tensor.item()) & 0xFFFFFFFF) == codebook_mul1_mult, \
                f"{key}: model multiplier {int(self.mul1_tensor.item()) & 0xFFFFFFFF:#x} != ext build {codebook_mul1_mult:#x}"

        # INT8-exact codebook grid step (round 2 of the W8A8 prefill work).
        # Present only in models encoded with the int8 grid; the decoded tile
        # values are then exactly q * s0, so the runtime reconstructs int8
        # directly and the stock decode path rounds to the grid. Old models
        # (s0 None) behave exactly as before.
        if s0 is not None:
            assert s0.numel() == 1, "s0 must be a scalar grid step"
            s0 = s0.to(dtype = torch.float32).flatten()
            assert s0.item() > 0.0, "s0 must be positive"
            self.s0_value = float(s0.item())
        else:
            self.s0_value = 0.0
        if s0 is None and _int8_fixed_grid and self.mul1:
            s0 = torch.tensor([INT8_FIXED_S0], dtype = torch.float32)
            self.s0_value = INT8_FIXED_S0
        self.s0 = s0

        self._fused_reconstruct = None
        self._calibration_weight = None


    def unload(self):
        self._calibration_weight = None


    def get_tensors(self, key: str):
        return {
            f"{key}.{subkey}": tensor.contiguous()
            for subkey, tensor in [
                ("su", self.su),
                ("sv", self.sv),
                ("suh", self.suh),
                ("svh", self.svh),
                ("trellis", self.trellis),
                ("rowblk_rates", self.rowblk_rates),
                ("rowblk_word_offs", self.rowblk_word_offs),
                ("bias", self.bias),
                ("mcg", self.mcg_tensor),
                ("mul1", self.mul1_tensor),
                ("s0", self.s0),
            ] if tensor is not None
        }


    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:

        if "ovr" in params:
            ovr = params["ovr"]
            if self.key in ovr and ovr[self.key].inner is not self:
                return ovr[self.key].forward(x, params, out_dtype)

        x = x.contiguous()
        return self.reconstruct_hgemm(x, out_dtype, params)

    def unpack_bf(self, bitfield: torch.Tensor):
        # For some reason this operation causes a GPU assert on Transformers. Running on CPU seems to fix it
        device = bitfield.device
        if self.transformers_fix:
            bitfield = bitfield.cpu()

        # (Only used for full reconstruct and loading old models, not during inference)
        bitfield = bitfield.view(torch.uint16).to(torch.int)
        masks = (1 << torch.arange(16)).to(bitfield.device)
        expanded = (bitfield.unsqueeze(-1) & masks) > 0
        expanded = expanded.flatten()
        # NOT torch.where with CPU scalar tensors: that path misses the device guard when the
        # condition lives on a non-current device (observed on torch 2.11.0+cu130) — the kernel
        # launches on the current device's context, faults there, silently zero-fills the output
        # and leaves every other device in the process unusable. Map bool -> {-1, +1} arithmetically
        expanded = 1.0 - expanded.to(torch.float16) * 2.0
        return expanded.contiguous().to(device)


    def reconstruct_hgemm(self, x: torch.Tensor, out_dtype, params: dict | None = None):

        shape = x.shape
        rows = x.numel() // shape[-1]
        out_shape = shape[:-1] + (self.out_features,)
        x = x.view(rows, self.in_features)
        y = torch.empty(out_shape, dtype = out_dtype or self.default_out_dtype, device = x.device)

        y_ = y.view(rows, self.out_features)

        if ((self.half_bit or self.row_layout) and params is not None and "quant_preserve" in params
                and ".experts." not in (self.key or "") and self.out_features <= MAX_RECONSTRUCT_SLICE_N):
            if self._calibration_weight is None:
                self._calibration_weight = self.get_inner_weight_tensor()
            xh = torch.empty_like(x)
            ext.had_r_128(x, xh, self.suh, None, 1.0)
            ext.hgemm_recon(xh, self._calibration_weight, y_)
            ext.had_r_128(y_, y_, None, self.svh, 1.0)
            if self.bias is not None:
                y += self.bias
            return y

        req = out_dtype or self.default_out_dtype
        if req == torch.float and _hgemm_fp16_out():
            yh = torch.empty(out_shape, dtype = torch.half, device = x.device)
            self._reconstruct_hgemm_fp16(x, yh, yh.view(rows, self.out_features), rows)
            with torch.inference_mode():
                y_.copy_(yh.view(rows, self.out_features))
            del yh
        else:
            self._reconstruct_hgemm_fp16(x, y, y_, rows)

        if self.bias is not None:
            y += self.bias
        return y


    def _reconstruct_hgemm_fp16(self, x, y, y_, rows):
        # fp16 GEMM body shared by the legacy fp32-out path and the
        # EXL3_HGEMM_FP16_OUT baseline. Writes the GEMM result (plus the
        # output Hadamard for the non-fused path) into y_/y; the caller owns
        # the buffer dtype and any upcast. No bias handling here.
        del y
        # Fused path: reconstruct emits ORIGINAL-basis weights (both Hadamards + sign
        # vectors folded into the memory-bound reconstruct kernel), so the gemm runs on the
        # raw input and the standalone input/output had_r_128 launches disappear (~14% of
        # long-chunk prefill GPU time). Requires 128-divisible dims (always true for EXL3
        # tensors: both sides are had-transformed at quant time)
        if self._fused_reconstruct is None:
            self._fused_reconstruct = (
                self.in_features % 128 == 0 and self.out_features % 128 == 0
                and not self.half_bit and not self.row_layout and not no_fused_reconstruct
            )

        # The fused kernel costs ~4x plain reconstruct (k*n-proportional) while the saved
        # had launches scale with rows*(k+n); breakeven is rows ~400-900 across shapes
        use_fused = self._fused_reconstruct and rows >= 1024

        if use_fused:
            xh = x
        else:
            xh = torch.empty_like(x)
            ext.had_r_128(x, xh, self.suh, None, 1.0)

        if self.out_features <= MAX_RECONSTRUCT_SLICE_N:
            w = torch.empty((self.in_features, self.out_features), dtype = torch.half, device = self.trellis.device)
            if use_fused:
                ext.reconstruct_had_slice(w, self.trellis, self.suh, self.svh, self.K, self.mcg, self.mul1, 0)
            else:
                self._recon(w)
            ext.hgemm_recon(xh, w, y_)
        else:
            numel_ = self.in_features * MAX_RECONSTRUCT_SLICE_N
            w_ = torch.empty((numel_,), dtype = torch.half, device = self.trellis.device)
            for n_start in range(0, self.out_features, MAX_RECONSTRUCT_SLICE_N):
                n_end = min(n_start + MAX_RECONSTRUCT_SLICE_N, self.out_features)
                numel = self.in_features * (n_end - n_start)
                w = w_[:numel].view(self.in_features, n_end - n_start)
                if use_fused:
                    ext.reconstruct_had_slice(
                        w, self.trellis, self.suh, self.svh[n_start:], self.K, self.mcg, self.mul1, n_start)
                else:
                    self._recon_slice(w, n_start)
                ext.hgemm_recon(xh, w, y_[:, n_start:n_end])

        if not use_fused:
            ext.had_r_128(y_, y_, None, self.svh, 1.0)


    def _recon(self, w):
        if self.half_bit or self.row_layout:
            self._recon_slice(w, 0)
        else:
            ext.reconstruct(w, self.trellis, self.K, self.mcg, self.mul1)

    def _recon_slice(self, w, n_start):
        if self.row_layout:
            for col in range(0, w.shape[1], 128):
                rate, offset = self.row_layout[(n_start + col) // 128]
                size = self.in_features * 4 * rate
                tiles = self.trellis.narrow(0, offset * 2, size).view(8, -1, 8 * rate).transpose(0, 1)
                self._decode_tiles(tiles, w[:, col:col+128], rate)
            return
        if not self.half_bit:
            ext.reconstruct_slice(w, self.trellis, self.K, self.mcg, self.mul1, n_start)
            return
        self._decode_tiles(self.trellis[:, n_start // 16:(n_start + w.shape[1]) // 16], w, 2*self.K+1)

    @staticmethod
    def _decode_tiles(trellis, w, rate):
        t = torch.arange(256, device=w.device)
        start = ((t + 1) * rate // 2 - 16) % (128 * rate)
        for kt in range(0, trellis.shape[0], 8):
            tiles = trellis[kt:kt + 8]
            words = tiles.contiguous().view(torch.int32).long() & 0xffffffff
            pair = (words[..., start // 32] << 32) | words[..., (start // 32 + 1) % (4 * rate)]
            state = (pair >> (48 - start % 32)) & 0xffff
            product = state * 0xdcd12d
            total = sum((product >> shift) & 255 for shift in (0, 8, 16, 24))
            value = ((total - 509) >> 2).float() * INT8_FIXED_S0
            value = value.reshape(*tiles.shape[:2], 2, 16, 8).permute(0, 2, 4, 1, 3)
            w[16 * kt:16 * (kt + tiles.shape[0])] = value.reshape(-1, w.shape[1])

    def get_inner_weight_tensor(self, n_offset: int = 0, n_features: int | None = None):
        w = torch.empty((self.in_features, self.out_features), dtype = torch.half, device = self.trellis.device)
        self._recon(w)
        if self.s0 is not None:
            # INT8-exact models: the states were chosen for the rounded grid
            # values, so decode must round (a stock decode reads measurably
            # worse weights). Values are exactly on-grid; this is idempotent.
            with torch.inference_mode():
                s0 = self.s0_value
                w = torch.round(w.float() / s0).clamp(-128, 127).mul_(s0).to(torch.half)
        return w


    def get_weight_tensor(self):
        # suh = self.unpack_bf(self.su).unsqueeze(1)
        suh = self.unpack_bf(self.su).unsqueeze(1) if self.su else self.suh.unsqueeze(1)
        svh = self.unpack_bf(self.sv).unsqueeze(0) if self.sv else self.svh.unsqueeze(0)
        w = self.get_inner_weight_tensor()
        w = preapply_had_l(w, had_k)
        w *= suh
        w = preapply_had_r(w, had_n)
        w *= svh
        # w *= self.scale
        return w


    def get_bias_tensor(self) -> torch.Tensor | None:
        return self.bias


    # Swap tensors to CPU (to free some space while quantizing)
    def swap_cpu(self):
        self._calibration_weight = None
        if self.swap_device is not None:
            return
        self.swap_device = self.trellis.device
        if self.su is not None: self.su = self.su.cpu()
        if self.sv is not None: self.sv = self.sv.cpu()
        if self.suh is not None: self.suh = self.suh.cpu()
        if self.svh is not None: self.svh = self.svh.cpu()
        if self.trellis is not None: self.trellis = self.trellis.cpu()
        if self.bias is not None: self.bias = self.bias.cpu()


    def unswap_cpu(self):
        if self.swap_device is None:
            return
        if self.su is not None: self.su = self.su.to(self.swap_device)
        if self.sv is not None: self.sv = self.sv.to(self.swap_device)
        if self.suh is not None: self.suh = self.suh.to(self.swap_device)
        if self.svh is not None: self.svh = self.svh.to(self.swap_device)
        if self.trellis is not None: self.trellis = self.trellis.to(self.swap_device)
        if self.bias is not None: self.bias = self.bias.to(self.swap_device)
        self.swap_device = None
