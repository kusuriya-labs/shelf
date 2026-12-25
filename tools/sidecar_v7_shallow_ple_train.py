import json
import math
import struct
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN = 6656
SFMP_MAGIC = b"SFMP0001"


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def hash_muse_ngram(toks: list[int]) -> int:
    n = len(toks)
    h = (0xCBF29CE484222325 ^ ((n * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    for t in toks:
        h ^= (int(t) & 0xFFFFFFFF)
        h = splitmix64(h)
    return 1 if h == 0 else h
LLOYD_MAX_4BIT = np.array([
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
    0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326,
], dtype=np.float32)


def compute_native_ple_slots(
    tok_ids: list[int],
    num_slots: int,
    num_heads: int = 8,
    shuffled: bool = False,
    shuffle_seed: int = 0x5EED20261224,
) -> np.ndarray:
    tlen = len(tok_ids)
    out = np.zeros((tlen, num_heads), dtype=np.int64)
    for pos in range(tlen):
        for hd in range(num_heads):
            gram = 1 if hd < 2 else (2 if hd <= 4 else 3)
            eff_g = min(gram, pos + 1)
            nh = hash_muse_ngram(tok_ids[pos + 1 - eff_g:pos + 1])
            salt = ((hd + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            slot = splitmix64(nh ^ salt) % num_slots
            if shuffled:
                slot = splitmix64(slot ^ shuffle_seed ^ ((salt * 3) & 0xFFFFFFFFFFFFFFFF)) % num_slots
            out[pos, hd] = int(slot)
    return out


def quantize_table_4bit_lloyd(table_f32: np.ndarray, lut: np.ndarray = LLOYD_MAX_4BIT) -> tuple[np.ndarray, np.ndarray]:
    num_slots, head_dim = table_f32.shape
    assert head_dim % 2 == 0
    max_abs = np.max(np.abs(table_f32), axis=-1)
    scales = np.where(max_abs > 1e-8, max_abs / float(lut[-1]), 0.0).astype(np.float32)
    safe_sc = np.where(scales > 1e-8, scales, 1.0)[:, None]
    normed = table_f32 / safe_sc
    mids = 0.5 * (lut[:-1] + lut[1:])
    codes = np.digitize(normed, mids).astype(np.uint8)
    packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    return scales, packed


def save_sfmp(
    out_path: Path,
    w_val: torch.Tensor,
    w_key: torch.Tensor,
    w_q: torch.Tensor,
    conv_w: torch.Tensor,
    table_f32: np.ndarray,
    num_heads: int = 8,
    inject_layer: int = 1,
    default_alpha: float = 0.25,
    gate_scale: float = 4.0,
    gate_bias: float = 0.0,
    lut: np.ndarray = LLOYD_MAX_4BIT,
) -> None:
    ple_dim = int(w_val.shape[1])
    gate_dim = int(w_key.shape[0])
    conv_width = int(conv_w.shape[0])
    num_slots, head_dim = table_f32.shape
    assert head_dim * num_heads == ple_dim
    slot_stride = ((4 + head_dim // 2) + 7) & ~7
    pad_slot = slot_stride - (4 + head_dim // 2)

    wv_b = w_val.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    wk_b = w_key.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    wq_b = w_q.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    cw_b = conv_w.detach().cpu().float().contiguous().numpy().tobytes()
    lut_b = lut.astype(np.float32).tobytes()

    meta_bytes = 64 + len(wv_b) + len(wk_b) + len(wq_b) + len(cw_b) + len(lut_b)
    table_offset = (meta_bytes + 63) & ~63
    hdr = struct.pack(
        "<8s6I2QI3f",
        SFMP_MAGIC,
        1,
        HIDDEN,
        ple_dim,
        num_heads,
        gate_dim,
        conv_width,
        num_slots,
        table_offset,
        inject_layer,
        float(default_alpha),
        float(gate_scale),
        float(gate_bias),
    )
    assert len(hdr) == 64

    scales, packed = quantize_table_4bit_lloyd(table_f32, lut)
    rec_dt = np.dtype([("scale", "<f4"), ("q4", "u1", head_dim // 2)] + ([("pad", "u1", pad_slot)] if pad_slot > 0 else []))
    rec = np.zeros(num_slots, dtype=rec_dt)
    rec["scale"] = scales
    rec["q4"] = packed

    tmp = out_path.with_suffix(".sfmp.tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("wb") as f:
        f.write(hdr)
        f.write(wv_b)
        f.write(wk_b)
        f.write(wq_b)
        f.write(cw_b)
        f.write(lut_b)
        if table_offset > meta_bytes:
            f.write(b"\x00" * (table_offset - meta_bytes))
        f.write(rec.tobytes())
    tmp.replace(out_path)


class ShallowGatedConvPle(nn.Module):
    def __init__(
        self,
        num_slots: int,
        ple_dim: int = 1024,
        num_heads: int = 8,
        gate_dim: int = 64,
        conv_width: int = 4,
        alpha: float = 0.25,
        gate_scale: float = 4.0,
        gate_bias: float = 0.0,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.ple_dim = ple_dim
        self.num_heads = num_heads
        self.head_dim = ple_dim // num_heads
        self.gate_dim = gate_dim
        self.conv_width = conv_width
        self.alpha = alpha
        self.gate_scale = gate_scale
        self.gate_bias = gate_bias

        self.table = nn.Parameter(torch.randn(num_slots, self.head_dim) * 0.15)
        self.w_val = nn.Parameter(torch.randn(HIDDEN, ple_dim) * (0.15 / math.sqrt(ple_dim)))
        self.w_key = nn.Parameter(torch.randn(gate_dim, ple_dim) * (1.0 / math.sqrt(ple_dim)))
        self.w_q = nn.Parameter(torch.randn(gate_dim, HIDDEN) * (1.0 / math.sqrt(HIDDEN)))
        init_cw = torch.zeros(conv_width, ple_dim)
        init_cw[0] = 1.0
        self.conv_w = nn.Parameter(init_cw)

    def forward_inject(self, h: torch.Tensor, slot_ids: torch.Tensor, quant_ste: bool = False) -> torch.Tensor:
        bsz, seq, _ = h.shape
        raw = self.table[slot_ids].reshape(bsz, seq, self.ple_dim)
        if quant_ste:
            raw_q = self._fake_q4(raw.view(bsz, seq, self.num_heads, self.head_dim)).reshape(bsz, seq, self.ple_dim)
            raw = raw + (raw_q - raw).detach()

        e_conv = raw * self.conv_w[0].view(1, 1, -1)
        for k in range(1, self.conv_width):
            if seq > k:
                shifted = F.pad(raw[:, :-k, :], (0, 0, k, 0))
                e_conv = e_conv + shifted * self.conv_w[k].view(1, 1, -1)

        hf = h.float()
        rms_h = torch.sqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        q = F.normalize(F.linear(hf / rms_h, self.w_q.float()), dim=-1)
        k_v = F.normalize(F.linear(e_conv.float(), self.w_key.float()), dim=-1)
        cos_s = (q * k_v).sum(dim=-1, keepdim=True)
        g = torch.sigmoid(torch.clamp(cos_s * self.gate_scale + self.gate_bias, -20.0, 20.0))

        dh = F.linear(e_conv.float(), self.w_val.float())
        rms_d = torch.sqrt(dh.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        out = hf + self.alpha * g * (rms_h / rms_d) * dh
        return out.to(h.dtype)

    def _fake_q4(self, x: torch.Tensor) -> torch.Tensor:
        lut = torch.tensor(LLOYD_MAX_4BIT, device=x.device, dtype=x.dtype)
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / lut[-1]
        xn = x / sc
        dist = (xn.unsqueeze(-1) - lut.view(1, 1, 1, 1, 16)).abs()
        idx = dist.argmin(dim=-1)
        return lut[idx] * sc


SFKB_MAGIC = b"SFKB0001"
_SFKB_FILE_HDR = struct.Struct("<8s2I2QI7I")
_SFKB_CHUNK_HDR = struct.Struct("<4Q8I6B2x2I4Q4I")
assert _SFKB_FILE_HDR.size == 64
assert _SFKB_CHUNK_HDR.size == 128


def load_hot_chunks_from_sfkvbank(
    path: Path,
    min_hits: int = 2,
    max_chunks: int = 64,
) -> list[dict]:
    if not path.is_file():
        return []
    out: list[dict] = []
    with path.open("rb") as f:
        raw_hdr = f.read(_SFKB_FILE_HDR.size)
        if len(raw_hdr) != _SFKB_FILE_HDR.size:
            return []
        magic, version, num_chunks, *_ = _SFKB_FILE_HDR.unpack(raw_hdr)
        if magic != SFKB_MAGIC or version != 1:
            return []
        for _ in range(num_chunks):
            ch_raw = f.read(_SFKB_CHUNK_HDR.size)
            if len(ch_raw) != _SFKB_CHUNK_HDR.size:
                break
            fields = _SFKB_CHUNK_HDR.unpack(ch_raw)
            chunk_id = int(fields[0])
            ts_unix = int(fields[1])
            hit_count = int(fields[2])
            last_hit_ts = int(fields[3])
            num_pages = int(fields[4])
            tombstone = int(fields[15]) != 0
            role = "tool" if int(fields[17]) == 1 else "user"
            tag_len = int(fields[18])
            tok_cnt = int(fields[19])
            k_len = int(fields[20])
            v_len = int(fields[21])
            qsa_i8_len = int(fields[22])
            qsa_sc_len = int(fields[23])
            cent_len = int(fields[24])
            entity_keys_bytes = int(fields[25])
            tag = f.read(tag_len).decode("utf-8", errors="replace") if tag_len > 0 else ""
            if tok_cnt > 0:
                tok_raw = f.read(tok_cnt * 4)
                toks = np.frombuffer(tok_raw, dtype="<i4").tolist()
            else:
                toks = []
            skip_bytes = k_len + v_len + qsa_i8_len + (qsa_sc_len * 4) + (cent_len * 4) + entity_keys_bytes
            if skip_bytes > 0:
                f.seek(skip_bytes, 1)
            if not tombstone and hit_count >= min_hits and toks:
                out.append({
                    "chunk_id": chunk_id,
                    "timestamp_unix": ts_unix,
                    "hit_count": hit_count,
                    "last_hit_ts": last_hit_ts,
                    "num_pages": num_pages,
                    "role": role,
                    "tag": tag,
                    "token_ids": [int(t) for t in toks],
                })
    out.sort(key=lambda r: (r["hit_count"], r["last_hit_ts"], r["chunk_id"]), reverse=True)
    return out[:max_chunks] if max_chunks > 0 else out


def load_hot_chunks_from_jsonl(
    path: Path,
    min_hits: int = 2,
    max_chunks: int = 64,
) -> list[dict]:
    if not path.is_file():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        toks = rec.get("token_ids") or []
        hits = int(rec.get("hit_count", 0))
        if hits >= min_hits and isinstance(toks, list) and toks:
            out.append({
                "chunk_id": int(rec.get("chunk_id", 0)),
                "timestamp_unix": int(rec.get("timestamp_unix", 0)),
                "hit_count": hits,
                "last_hit_ts": int(rec.get("last_hit_ts", 0)),
                "num_pages": int(rec.get("num_pages", 0)),
                "tag": str(rec.get("tag", "")),
                "token_ids": [int(t) for t in toks],
            })
    out.sort(key=lambda r: (r["hit_count"], r["last_hit_ts"], r["chunk_id"]), reverse=True)
    return out[:max_chunks] if max_chunks > 0 else out


def build_shallow_ple_training_sequences(
    hot_chunks: list[dict],
    num_slots: int,
    num_heads: int = 8,
    shuffled: bool = False,
) -> list[dict]:
    seqs: list[dict] = []
    for ch in hot_chunks:
        toks = [int(t) for t in (ch.get("token_ids") or [])]
        if len(toks) < 2:
            continue
        slots = compute_native_ple_slots(toks, num_slots=num_slots, num_heads=num_heads, shuffled=shuffled)
        hits = max(1, int(ch.get("hit_count", 1)))
        seqs.append({
            "chunk_id": int(ch.get("chunk_id", 0)),
            "tag": str(ch.get("tag", "")),
            "hit_count": hits,
            "hit_weight": float(math.log1p(hits)),
            "token_ids": toks,
            "slot_ids": slots,
        })
    return seqs

