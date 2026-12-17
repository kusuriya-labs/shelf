"""OCP MXFP4 (E2M1 + UE8M0) オンザフライ復元・量子化ユーティリティ。

`src/shelf/quantization/mxfp4/mxfp4.cpp` とビット単位で完全一致する
E2M1（偶数列=下位ニブル・奇数列=上位ニブル）および UE8M0（バイアス 127、32 要素ブロック）
デコード／エンコードを提供する。
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import torch

MXFP4_GROUP_ELEMENTS = 32
MXFP4_WEIGHTS_PER_CODE = 2
MXFP4_E8M0_NAN_BYTE = 0xFF
MXFP4_FOLD_EXACT_MAX_DISTANCE = 8

_E2M1_LUT_VALUES = (
    +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _make_e8m0_lut_cpu() -> torch.Tensor:
    bits = torch.arange(256, dtype=torch.int32) << 23
    # byte == 0 -> 2^-127 (IEEE-754 float32 subnormal 0x00400000 = 5.877471754111438e-39f)
    bits[0] = 0x00400000
    # byte == 255 -> quiet NaN (0x7FC00000)
    bits[MXFP4_E8M0_NAN_BYTE] = 0x7FC00000
    return bits.view(torch.float32)


_E2M1_LUT_CPU = torch.tensor(_E2M1_LUT_VALUES, dtype=torch.float32)
_E8M0_LUT_CPU = _make_e8m0_lut_cpu()
_DEVICE_LUTS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(device)
    if dev.type == "cpu":
        return _E2M1_LUT_CPU, _E8M0_LUT_CPU
    cached = _DEVICE_LUTS.get(dev)
    if cached is None:
        cached = (_E2M1_LUT_CPU.to(dev), _E8M0_LUT_CPU.to(dev))
        _DEVICE_LUTS[dev] = cached
    return cached


def e2m1_decode_f32(codes: torch.Tensor) -> torch.Tensor:
    """4-bit E2M1 コード (0..15) を FP32 値へデコードする（`-0.0` を含むビット完全一致）。"""
    e2m1_lut, _ = _get_luts(codes.device)
    return e2m1_lut[(codes.to(torch.int64)) & 0x0F]


def e8m0_decode_f32(scale_bytes: torch.Tensor) -> torch.Tensor:
    """UE8M0 スケールバイト (0..255) を FP32 値へデコードする（`mxfp4.cpp` ビット完全一致）。"""
    _, e8m0_lut = _get_luts(scale_bytes.device)
    return e8m0_lut[scale_bytes.to(torch.int64) & 0xFF]


def e2m1_encode_u8(values: torch.Tensor) -> torch.Tensor:
    """FP32 テンソルを 4-bit E2M1 コード (`uint8`, 値域 0..15) へエンコードする（`mxfp4.cpp` 完全一致）。"""
    x = values.to(torch.float32).contiguous()
    u = x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (u >> 31) & 1
    exponent = (u >> 23) & 0xFF
    mantissa = u & 0x7FFFFF

    non_finite = exponent == 0xFF

    sub_mask = exponent < 127
    shift = torch.clamp(126 - exponent, min=0)
    shifted_mant = torch.where(
        shift >= 32,
        torch.zeros_like(mantissa),
        (0x400000 | (mantissa >> 1)) >> torch.clamp(shift, max=31),
    )
    mantissa = torch.where(sub_mask, shifted_mant, mantissa)

    adj_exp = torch.clamp(exponent, min=126) - 126
    code = (((adj_exp << 2) | (mantissa >> 21)) + 1) >> 1
    code = torch.clamp(code, max=7)
    code = torch.where(non_finite, torch.full_like(code, 7), code)
    return ((sign << 3) | code).to(torch.uint8)


def e8m0_scale_byte(amax: torch.Tensor) -> torch.Tensor:
    """ブロック最大絶対値 `amax` (FP32) から UE8M0 バイト (`uint8`) を算出する（`mxfp4.cpp` 完全一致）。"""
    x = amax.to(torch.float32).contiguous()
    is_nan = torch.isnan(x)
    is_zero = x == 0.0
    abs_x = torch.abs(x)
    u = abs_x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    biased = ((u + (1 << 21)) >> 23) & 0xFF
    exponent = torch.clamp(biased - 127 - 2, min=-127, max=127)
    out = exponent + 127
    out = torch.where(biased >= 255, torch.full_like(out, 254), out)
    out = torch.where(is_zero, torch.ones_like(out), out)
    out = torch.where(is_nan, torch.full_like(out, MXFP4_E8M0_NAN_BYTE), out)
    return out.to(torch.uint8)


def quantize_mxfp4_matrix(
    weight: torch.Tensor,
    *,
    k_padded: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2D (またはバッチ) 重み `[..., N, K]` を OCP MXFP4 (`codes`, `scales`) へパックする。"""
    if weight.ndim < 2:
        raise ValueError(f"MXFP4 量子化には 2 次元以上のテンソルが必要です: shape={tuple(weight.shape)}")
    w = weight.to(torch.float32)
    *batch_dims, n, k = w.shape
    if k_padded is None:
        k_padded = ((k + MXFP4_GROUP_ELEMENTS - 1) // MXFP4_GROUP_ELEMENTS) * MXFP4_GROUP_ELEMENTS
    if k_padded < k or (k_padded % MXFP4_GROUP_ELEMENTS) != 0:
        raise ValueError(f"k_padded={k_padded} は k={k} 以上かつ {MXFP4_GROUP_ELEMENTS} の倍数である必要があります")
    if k_padded > k:
        w = torch.nn.functional.pad(w, (0, k_padded - k), value=0.0)

    num_groups = k_padded // MXFP4_GROUP_ELEMENTS
    grouped = w.reshape(*batch_dims, n, num_groups, MXFP4_GROUP_ELEMENTS)
    amax = torch.where(grouped.isnan(), 0.0, grouped.abs()).amax(dim=-1)
    scales = e8m0_scale_byte(amax)
    scale_f32 = e8m0_decode_f32(scales)
    inv_scale = torch.where(scale_f32 > 0.0, 1.0 / scale_f32, torch.zeros_like(scale_f32))
    q_nibbles = e2m1_encode_u8(grouped * inv_scale.unsqueeze(-1)).reshape(*batch_dims, n, k_padded // 2, 2)
    packed = (q_nibbles[..., 0] | (q_nibbles[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, scales.contiguous()


def dequantize_mxfp4_matrix(
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """OCP MXFP4 (`codes: uint8 [..., N, K/2]`, `scales: uint8 [..., N, K/32]`) を復元する。

    偶数列を低ニブル (`byte & 0x0F`)、奇数列を高ニブル (`byte >> 4`) として展開し、
    32 要素ブロック単位で UE8M0 スケール（バイアス 127）を乗算する。
    """
    if codes.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise ValueError(
            f"MXFP4 codes/scales は uint8 が必要です: codes={codes.dtype}, scales={scales.dtype}"
        )
    if codes.ndim < 2 or scales.ndim != codes.ndim:
        raise ValueError(
            f"MXFP4 codes/scales の次元数が不正です: codes={tuple(codes.shape)}, scales={tuple(scales.shape)}"
        )
    *batch_dims, n, code_cols = codes.shape
    k = code_cols * MXFP4_WEIGHTS_PER_CODE
    if k % MXFP4_GROUP_ELEMENTS != 0:
        raise ValueError(
            f"MXFP4 の論理列数 {k} は {MXFP4_GROUP_ELEMENTS} の倍数である必要があります"
        )
    expected_scale_shape = (*batch_dims, n, k // MXFP4_GROUP_ELEMENTS)
    if tuple(scales.shape) != expected_scale_shape:
        raise ValueError(
            f"MXFP4 scales 形状不一致: actual={tuple(scales.shape)}, expected={expected_scale_shape}"
        )

    e2m1_lut, e8m0_lut = _get_luts(codes.device)
    c_i64 = codes.to(torch.int64)
    lo = e2m1_lut[c_i64 & 0x0F]
    hi = e2m1_lut[(c_i64 >> 4) & 0x0F]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(*batch_dims, n, k // MXFP4_GROUP_ELEMENTS, MXFP4_GROUP_ELEMENTS)
    scale_f32 = e8m0_lut[scales.to(device=codes.device, dtype=torch.int64) & 0xFF]
    deq = (unpacked * scale_f32.unsqueeze(-1)).reshape(*batch_dims, n, k)
    if out_dtype != torch.float32:
        deq = deq.to(out_dtype)
    return deq.contiguous()


def mxfp4_row_scale_spread(scales: torch.Tensor) -> torch.Tensor:
    """各行の UE8M0 スケール幅 (`max - min`) を返す（`row_ref_exact` 診断用）。"""
    if scales.dtype != torch.uint8 or scales.ndim < 2:
        raise ValueError(f"scales は 2 次元以上の uint8 が必要です: {scales.dtype}, {tuple(scales.shape)}")
    s = scales.to(torch.int32)
    return s.amax(dim=-1) - s.amin(dim=-1)


class MXFP4TensorLoader:
    """Mistral 5 形式チェックポイント向けオンザフライ MXFP4 / BF16+qscale_weight リーダー。

    ディスク上のパック済み `U8` 重み＋`U8` `weight_scale` を 1 行列または 1 専門家バッチ単位で
    オンザフライ復元し、中間 BF16 展開（~180 GiB）なしで量子化パイプラインへ供給する。
    `qscale_weight` を伴う実値 `BF16` テンソルはスケールを再適用せず BF16 のまま読み込む。
    """

    def __init__(self, stc):
        self.stc = stc

    def is_mxfp4_pair(self, prefix: str) -> bool:
        w_key = f"{prefix}.weight"
        s_key = f"{prefix}.weight_scale"
        if not (self.stc.has_tensor(w_key) and self.stc.has_tensor(s_key)):
            return False
        w_meta = self.stc.get_tensor_meta(w_key, optional=True)
        s_meta = self.stc.get_tensor_meta(s_key, optional=True)
        if not w_meta or not s_meta:
            return False
        wm = w_meta[w_key]
        sm = s_meta[s_key]
        if wm["dtype"] != "torch.uint8" or sm["dtype"] != "torch.uint8":
            return False
        ws = wm["shape"]
        ss = sm["shape"]
        return (
            len(ws) == 2
            and len(ss) == 2
            and ws[0] == ss[0]
            and (ws[1] * MXFP4_WEIGHTS_PER_CODE) == (ss[1] * MXFP4_GROUP_ELEMENTS)
        )

    def has_qscale_weight(self, prefix: str) -> bool:
        return self.stc.has_tensor(f"{prefix}.qscale_weight")

    def load_matrix(
        self,
        prefix: str,
        device: torch.device | str | None = None,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        transpose: bool = False,
    ) -> torch.Tensor:
        """1 行列をオンザフライ復元（MXFP4）またはそのまま読込（実値 BF16 + optional qscale_weight）。"""
        dev = torch.device("cpu") if device is None else torch.device(device)
        if self.is_mxfp4_pair(prefix):
            codes = self.stc.get_tensor(f"{prefix}.weight", dev, no_defer=True)
            scales = self.stc.get_tensor(f"{prefix}.weight_scale", dev, no_defer=True)
            tensor = dequantize_mxfp4_matrix(codes, scales, out_dtype=out_dtype)
            if transpose:
                tensor = tensor.T.contiguous()
            return tensor
        allow_bf16 = True
        float2half = out_dtype == torch.float16
        tensor = self.stc.get_tensor(
            f"{prefix}.weight",
            dev,
            allow_bf16=allow_bf16,
            float2half=float2half,
            transpose=transpose,
            no_defer=True,
        )
        if tensor.dtype != out_dtype:
            tensor = tensor.to(out_dtype)
        return tensor.contiguous()

    def iter_expert_batches(
        self,
        layer_prefix: str,
        num_experts: int,
        proj_name: str,
        *,
        batch_size: int = 16,
        device: torch.device | str | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
        transpose: bool = False,
        expert_indices: Sequence[int] | None = None,
    ) -> Iterator[tuple[list[int], torch.Tensor]]:
        """指定層のルーテッド専門家重みをバッチ単位でオンザフライ復元して逐次生成する。"""
        if batch_size <= 0:
            raise ValueError(f"batch_size は正数が必要です: {batch_size}")
        indices = list(range(num_experts)) if expert_indices is None else list(expert_indices)
        for start in range(0, len(indices), batch_size):
            batch_ids = indices[start : start + batch_size]
            mats = [
                self.load_matrix(
                    f"{layer_prefix}.experts.{eid}.{proj_name}",
                    device=device,
                    out_dtype=out_dtype,
                    transpose=transpose,
                )
                for eid in batch_ids
            ]
            yield batch_ids, torch.stack(mats, dim=0)
