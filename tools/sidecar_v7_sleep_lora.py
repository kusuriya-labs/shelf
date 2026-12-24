#!/usr/bin/env python3
import argparse
import gc
import hashlib
import json
import math
import re
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from sidecar_v7_sleep_distill import (
    INT8_FIXED_S0,
    MUL24_MULT,
    load_json_dict,
    save_json_dict,
    sentence_poison_reason,
    synthesize_foil_entities,
)
from sidecar_v7_sleep_consolidate import (
    consolidate_semantic_l2_from_hidden,
)

HIDDEN = 6656
DEFAULT_L2_RANK = 16
NUM_LAYERS_L2 = 4
L2_START = 48
SFLR_MAGIC = 0x524C4653

RULE_TAG_PAT = re.compile(
    r"\[(?:RULE|POLICY|STYLE|PROCEDURE)\]\s*([A-Za-z0-9_\-./]+)\s*[:：]\s*(.+)",
    re.IGNORECASE,
)

BUILTIN_KL_ANCHORS = [
    "What is the capital of Japan?",
    "Solve 3x + 7 = 28. What is x?",
    "What is 15 multiplied by 12?",
    "Name the largest planet in the solar system.",
    "What is the chemical symbol for gold?",
    "How many bits are in a byte?",
]

BUILTIN_NEGATIVE_PROMPTS = [
    "Explain how TCP three-way handshake establishes a connection.",
    "What is the boiling point of water at standard atmospheric pressure?",
    "Summarize the difference between a stack and a queue in computer science.",
    "Who wrote the novel Pride and Prejudice?",
    "How does photosynthesis convert sunlight into chemical energy?",
    "What is the derivative of sin(x) with respect to x?",
    "Describe how binary search works on a sorted array.",
    "What are the primary colors of light in the RGB model?",
    "Explain why hash tables provide O(1) average lookup time.",
    "What is the currency of Switzerland?",
    "How does garbage collection reclaim unreachable heap objects?",
    "Explain the purpose of DNS in web browsing.",
]


def rms_norm_one_plus(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + weight.float())).to(x.dtype)


def rms_norm_plain(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def rms_norm_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype)


def apply_rope(x: torch.Tensor, theta: float, pos_offset: int = 0) -> torch.Tensor:
    _, _, t, d = x.shape
    half = d // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / d))
    pos = torch.arange(pos_offset, pos_offset + t, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().view(1, 1, t, half)
    sin = freqs.sin().view(1, 1, t, half)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


def build_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


class FrozenMuseLayer(nn.Module):
    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        layer_idx: int,
        rope_theta: float,
        sliding_window: int,
        sm_scale: float,
        rms_eps: float,
        post_eps: float,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window
        self.sm_scale = sm_scale
        self.rms_eps = rms_eps
        self.post_eps = post_eps
        for k, v in weights.items():
            self.register_buffer(k, v, persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = h.shape
        x = rms_norm_one_plus(h, self.input_layernorm, self.rms_eps)
        q = F.linear(x, self.q_proj).view(bsz, seq, 32, 128)
        k = F.linear(x, self.k_proj).view(bsz, seq, 2, 128)
        v = F.linear(x, self.v_proj).view(bsz, seq, 2, 128)
        ag = F.linear(x, self.attn_gate_proj)

        q = rms_norm_weightless(q, self.rms_eps).transpose(1, 2)
        k = rms_norm_weightless(k, self.rms_eps).transpose(1, 2)
        v = v.transpose(1, 2)

        if self.rope_theta > 0.0:
            q = apply_rope(q, self.rope_theta)
            k = apply_rope(k, self.rope_theta)

        k_exp = k.repeat_interleave(16, dim=1)
        v_exp = v.repeat_interleave(16, dim=1)

        if self.sliding_window > 0 and seq > self.sliding_window:
            idx = torch.arange(seq, device=h.device)
            dist = idx.unsqueeze(1) - idx.unsqueeze(0)
            mask = (dist >= 0) & (dist < self.sliding_window)
            ctx = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, scale=self.sm_scale)
        else:
            ctx = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=self.sm_scale)

        ctx = ctx.transpose(1, 2).reshape(bsz, seq, 4096)
        ctx = (ctx.float() * torch.sigmoid(ag.float())).to(h.dtype)
        o = F.linear(ctx, self.o_proj)
        h = h + rms_norm_one_plus(o, self.post_attention_layernorm, self.post_eps)

        m_in = rms_norm_one_plus(h, self.pre_feedforward_layernorm, self.rms_eps)
        gu = F.silu(F.linear(m_in, self.gate_proj).float()) * F.linear(m_in, self.up_proj).float()
        m_out = F.linear(gu.to(h.dtype), self.down_proj)
        h = h + rms_norm_one_plus(m_out, self.post_feedforward_layernorm, self.post_eps)
        return h


class StreamingMuse30BEngine:
    def __init__(self, model_dir: Path, device: str = "cuda:0"):
        self.model_dir = Path(model_dir)
        self.dev = torch.device(device)
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.text_cfg = cfg.get("text_config", cfg)
        self.weight_map = json.loads(
            (self.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
        )["weight_map"]
        self.rms_eps = float(self.text_cfg["rms_norm_eps"])
        self.post_eps = float(self.text_cfg["post_norm_eps"])
        self.sm_scale = float(self.text_cfg["qk_scale_factor"]) / math.sqrt(float(self.text_cfg["head_dim"]))
        self.out_mult = float(self.text_cfg["output_multiplier"])
        self.softcap = float(self.text_cfg["final_logit_softcapping"])
        self.rope_thetas = [float(x) for x in self.text_cfg["layer_rope_theta"]]
        self.layer_types = list(self.text_cfg["layer_types"])
        self.swa_win = int(self.text_cfg["sliding_window"])
        self._handles = {}
        self._h128 = build_hadamard(128, self.dev)

    def _get_raw(self, name: str, device: torch.device | str | None = None) -> torch.Tensor:
        sh = self.weight_map[name]
        if sh not in self._handles:
            self._handles[sh] = safe_open(str(self.model_dir / sh), framework="pt", device="cpu")
        t = self._handles[sh].get_tensor(name)
        return t.to(device=self.dev if device is None else device)

    @torch.no_grad()
    def dequant_linear(self, prefix: str, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        trellis = self._get_raw(f"{prefix}.trellis", self.dev)
        suh = self._get_raw(f"{prefix}.suh", self.dev).float()
        svh = self._get_raw(f"{prefix}.svh", self.dev).float()
        kt_total, nt_total, words16 = trellis.shape
        rate = (words16 // 16) * 2
        in_f = kt_total * 16
        out_f = nt_total * 16
        t_idx = torch.arange(256, device=self.dev)
        start = ((t_idx + 1) * rate // 2 - 16) % (128 * rate)
        w0 = start // 32
        w1 = (w0 + 1) % (4 * rate)
        shift = 48 - (start % 32)
        w_out = torch.empty((out_f, in_f), dtype=out_dtype, device=self.dev)
        for nt0 in range(0, nt_total, 256):
            nt1 = min(nt0 + 256, nt_total)
            c_out = (nt1 - nt0) * 16
            w_inner = torch.empty((in_f, c_out), dtype=torch.float32, device=self.dev)
            for kt0 in range(0, kt_total, 64):
                kt1 = min(kt0 + 64, kt_total)
                words = trellis[kt0:kt1, nt0:nt1].contiguous().view(torch.int32).long() & 0xFFFFFFFF
                pair = (words[..., w0] << 32) | words[..., w1]
                product = ((pair >> shift) & 0xFFFF) * MUL24_MULT
                total = (
                    (product & 255)
                    + ((product >> 8) & 255)
                    + ((product >> 16) & 255)
                    + ((product >> 24) & 255)
                )
                val = (((total - 509) >> 2).float() * INT8_FIXED_S0).reshape(kt1 - kt0, nt1 - nt0, 2, 16, 8)
                w_inner[kt0 * 16 : kt1 * 16] = val.permute(0, 2, 4, 1, 3).reshape((kt1 - kt0) * 16, c_out)
            w = torch.einsum("ab,ibn->ian", self._h128, w_inner.view(in_f // 128, 128, c_out)).reshape(in_f, c_out)
            w.mul_(suh.unsqueeze(1))
            w = torch.einsum("imb,bc->imc", w.view(in_f, c_out // 128, 128), self._h128).reshape(in_f, c_out)
            w.mul_(svh[nt0 * 16 : nt1 * 16].unsqueeze(0))
            w_out[nt0 * 16 : nt1 * 16] = w.t().to(dtype=out_dtype)
        return w_out

    @torch.no_grad()
    def load_layer(self, layer_idx: int) -> FrozenMuseLayer:
        p = f"model.language_model.layers.{layer_idx}"
        w = {
            "input_layernorm": self._get_raw(f"{p}.input_layernorm.weight").to(torch.bfloat16),
            "post_attention_layernorm": self._get_raw(f"{p}.post_attention_layernorm.weight").to(torch.bfloat16),
            "pre_feedforward_layernorm": self._get_raw(f"{p}.pre_feedforward_layernorm.weight").to(torch.bfloat16),
            "post_feedforward_layernorm": self._get_raw(f"{p}.post_feedforward_layernorm.weight").to(torch.bfloat16),
            "q_proj": self.dequant_linear(f"{p}.self_attn.q_proj", torch.bfloat16),
            "k_proj": self.dequant_linear(f"{p}.self_attn.k_proj", torch.bfloat16),
            "v_proj": self.dequant_linear(f"{p}.self_attn.v_proj", torch.bfloat16),
            "attn_gate_proj": self.dequant_linear(f"{p}.self_attn.gate_proj", torch.bfloat16),
            "o_proj": self.dequant_linear(f"{p}.self_attn.o_proj", torch.bfloat16),
            "gate_proj": self.dequant_linear(f"{p}.mlp.gate_proj", torch.bfloat16),
            "up_proj": self.dequant_linear(f"{p}.mlp.up_proj", torch.bfloat16),
            "down_proj": self.dequant_linear(f"{p}.mlp.down_proj", torch.bfloat16),
        }
        sw = self.swa_win if self.layer_types[layer_idx] == "sliding_attention" else 0
        return FrozenMuseLayer(w, layer_idx, self.rope_thetas[layer_idx], sw, self.sm_scale, self.rms_eps, self.post_eps)

    @torch.no_grad()
    def stream_extract_h47_and_tail(
        self,
        token_seqs: list[list[int]],
        keep_full_h47_indices: set[int],
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor, list[FrozenMuseLayer], torch.Tensor, torch.Tensor]:
        emb = self._get_raw("model.language_model.embed_tokens.weight").to(torch.bfloat16)
        states: list[torch.Tensor] = []
        for ids in token_seqs:
            t = torch.tensor([ids], dtype=torch.long, device=self.dev)
            h = rms_norm_weightless(F.embedding(t, emb), self.rms_eps).cpu()
            states.append(h)
        del emb
        torch.cuda.empty_cache()

        for layer_idx in range(L2_START):
            layer = self.load_layer(layer_idx)
            for i in range(len(states)):
                hi = states[i].to(self.dev, non_blocking=True)
                states[i] = layer(hi).cpu()
            del layer
            if (layer_idx + 1) % 8 == 0:
                torch.cuda.empty_cache()

        h47_full: dict[int, torch.Tensor] = {}
        for idx in keep_full_h47_indices:
            h47_full[idx] = states[idx].clone()

        tail_layers = [self.load_layer(i) for i in range(L2_START, 52)]
        final_norm = self._get_raw("model.language_model.norm.weight").float()
        lm_head = self.dequant_linear("lm_head", torch.bfloat16)[:202048]

        h52_last = []
        for i in range(len(states)):
            h = states[i].to(self.dev)
            for ly in tail_layers:
                h = ly(h)
            hn = rms_norm_weightless(h[:, -1, :], self.rms_eps).float().squeeze(0).cpu()
            h52_last.append(hn)
            states[i] = None

        return h47_full, torch.stack(h52_last, dim=0), tail_layers, final_norm, lm_head

    def forward_tail(
        self,
        h47: torch.Tensor,
        tail_layers: list[FrozenMuseLayer],
        post_layer_hook=None,
    ) -> torch.Tensor:
        h = h47
        for offset, ly in enumerate(tail_layers):
            h = ly(h)
            if post_layer_hook is not None:
                h = post_layer_hook(L2_START + offset, h)
        return h

    def compute_logits(
        self,
        h: torch.Tensor,
        final_norm: torch.Tensor,
        lm_head: torch.Tensor,
    ) -> torch.Tensor:
        hn = rms_norm_plain(h, final_norm, self.rms_eps).to(lm_head.dtype)
        logits = F.linear(hn, lm_head).float() * self.out_mult
        if self.softcap > 0.0:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits


class FourLayerSwiGluLora(nn.Module):
    def __init__(self, hidden: int = HIDDEN, rank: int = DEFAULT_L2_RANK, n_layers: int = NUM_LAYERS_L2):
        super().__init__()
        self.hidden = hidden
        self.rank = rank
        self.n_layers = n_layers
        self.a_gate = nn.Parameter(torch.randn(n_layers, rank, hidden) * 1e-3)
        self.a_up = nn.Parameter(torch.randn(n_layers, rank, hidden) * 1e-3)
        self.b_down = nn.Parameter(torch.zeros(n_layers, rank, hidden))

    def apply_layer(self, layer_slot: int, h: torch.Tensor, scale: float = 0.25) -> torch.Tensor:
        hf = h.float()
        g = F.linear(hf, self.a_gate[layer_slot].float())
        u = F.linear(hf, self.a_up[layer_slot].float())
        coeff = F.silu(g) * u * scale
        delta = torch.matmul(coeff, self.b_down[layer_slot].float())
        return (hf + delta).to(h.dtype)

    def load_sflr_v2_if_compatible(self, path: Path) -> bool:
        if not path.is_file():
            return False
        data = path.read_bytes()
        if len(data) < 24:
            return False
        magic, ver, hid, rnk, slots, _ = struct.unpack_from("<5If", data, 0)
        if magic != SFLR_MAGIC or ver != 2 or hid != self.hidden or rnk != self.rank or slots != self.n_layers * 2:
            return False
        elems = slots * rnk * hid
        if len(data) < 24 + elems * 4:
            return False
        arr_a = np.frombuffer(data, dtype=np.uint16, count=elems, offset=24).reshape(slots, rnk, hid).copy()
        arr_b = np.frombuffer(data, dtype=np.uint16, count=elems, offset=24 + elems * 2).reshape(slots, rnk, hid).copy()
        ta = torch.from_numpy(arr_a).view(torch.bfloat16).float()
        tb = torch.from_numpy(arr_b).view(torch.bfloat16).float()
        with torch.no_grad():
            for sp in range(self.n_layers):
                self.a_gate[sp].copy_(ta[sp * 2].to(self.a_gate.device))
                self.a_up[sp].copy_(ta[sp * 2 + 1].to(self.a_up.device))
                self.b_down[sp].copy_(tb[sp * 2].to(self.b_down.device))
        return True

    def save_sflr_v2(self, out_path: Path, default_scale: float = 0.25) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        slots = self.n_layers * 2
        a_all = torch.zeros((slots, self.rank, self.hidden), dtype=torch.bfloat16)
        b_all = torch.zeros((slots, self.rank, self.hidden), dtype=torch.bfloat16)
        for sp in range(self.n_layers):
            a_all[sp * 2] = self.a_gate[sp].detach().cpu().to(torch.bfloat16)
            a_all[sp * 2 + 1] = self.a_up[sp].detach().cpu().to(torch.bfloat16)
            b_all[sp * 2] = self.b_down[sp].detach().cpu().to(torch.bfloat16)
        with out_path.open("wb") as f:
            f.write(struct.pack("<5If", SFLR_MAGIC, 2, self.hidden, self.rank, slots, float(default_scale)))
            f.write(a_all.contiguous().view(torch.uint16).numpy().tobytes())
            f.write(b_all.contiguous().view(torch.uint16).numpy().tobytes())


def extract_sleep_rules(events_jsonl: Path, rules_db: dict) -> tuple[dict, list[dict]]:
    rules = dict(rules_db.get("rules", {}))
    rejected = []
    now_ts = time.time()
    if not events_jsonl.is_file():
        return rules, rejected
    for line_no, raw_line in enumerate(events_jsonl.read_text(encoding="utf-8").splitlines(), 1):
        s = raw_line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        if "rule_id" in obj and ("examples" in obj or ("trigger" in obj and "response" in obj)):
            rid = str(obj["rule_id"]).strip()
            ts = float(obj.get("ts", now_ts))
            exs = []
            if isinstance(obj.get("examples"), list):
                for pair in obj["examples"]:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        q, a = str(pair[0]).strip(), str(pair[1]).strip()
                        if q and a:
                            exs.append([q, a])
            elif obj.get("trigger") and obj.get("response"):
                exs.append([str(obj["trigger"]).strip(), str(obj["response"]).strip()])
            if not rid or not exs:
                rejected.append({"line": line_no, "rule_id": rid, "reason": "incomplete_rule"})
                continue
            poison_hit = None
            for q, a in exs:
                poison_hit = sentence_poison_reason(q) or sentence_poison_reason(a)
                if poison_hit:
                    break
            if poison_hit:
                rejected.append({"line": line_no, "rule_id": rid, "reason": poison_hit})
                continue
            prev = rules.get(rid)
            if prev is None or ts >= float(prev.get("updated_ts", 0.0)):
                rules[rid] = {
                    "rule_id": rid,
                    "examples": exs,
                    "updated_ts": ts,
                    "source_hash": hashlib.sha256(s.encode("utf-8")).hexdigest()[:16],
                }
            continue

        for m in obj.get("messages", []):
            if not isinstance(m, dict) or not isinstance(m.get("content"), str):
                continue
            role = str(m.get("role", "")).lower()
            if role != "user":
                if RULE_TAG_PAT.search(m["content"]):
                    rejected.append({"line": line_no, "reason": f"non_user_role:{role}"})
                continue
            for line_s in m["content"].splitlines():
                mt = RULE_TAG_PAT.search(line_s.strip())
                if not mt:
                    continue
                pr = sentence_poison_reason(line_s)
                if pr is not None:
                    rejected.append({"line": line_no, "sentence": line_s[:100], "reason": pr})
                    continue
                rid = mt.group(1).strip()
                body = mt.group(2).strip()
                if "=>" in body:
                    q_part, a_part = body.split("=>", 1)
                    q_part, a_part = q_part.strip(), a_part.strip()
                elif "->" in body:
                    q_part, a_part = body.split("->", 1)
                    q_part, a_part = q_part.strip(), a_part.strip()
                else:
                    q_part = f"Apply rule {rid.replace('_', ' ')}."
                    a_part = body
                if not q_part or not a_part:
                    rejected.append({"line": line_no, "rule_id": rid, "reason": "empty_rule_body"})
                    continue
                prev = rules.get(rid)
                exs = list(prev.get("examples", [])) if prev else []
                if [q_part, a_part] not in exs:
                    exs.append([q_part, a_part])
                rules[rid] = {
                    "rule_id": rid,
                    "examples": exs[-16:],
                    "updated_ts": float(obj.get("ts", now_ts)),
                    "source_hash": hashlib.sha256(s.encode("utf-8")).hexdigest()[:16],
                }
    return rules, rejected


def evaluate_sleep_lora_gate(
    metrics: dict,
    max_ce: float = 0.35,
    max_anchor_kld: float = 0.015,
    min_anchor_top1: float = 1.0,
) -> tuple[bool, list[str]]:
    failed = []
    if float(metrics.get("final_ce", 999.0)) >= max_ce:
        failed.append(f"ce_high:{metrics.get('final_ce')}")
    if float(metrics.get("final_anchor_kld", 999.0)) >= max_anchor_kld:
        failed.append(f"anchor_kld_high:{metrics.get('final_anchor_kld')}")
    if float(metrics.get("anchor_top1_preservation", 0.0)) < min_anchor_top1:
        failed.append(f"anchor_top1_drop:{metrics.get('anchor_top1_preservation')}")
    return len(failed) == 0, failed


def make_chat_formatter(model_dir: Path):
    prefix_tok = None
    try:
        from transformers import AutoTokenizer
        if (model_dir / "tokenizer_config.json").is_file():
            prefix_tok = AutoTokenizer.from_pretrained(str(model_dir))
    except Exception:
        prefix_tok = None

    def _fmt(question: str, use_chat_tokens: bool = True) -> str:
        if not use_chat_tokens:
            return f"Question: {question}\nAnswer:"
        if prefix_tok is not None:
            try:
                rendered = prefix_tok.apply_chat_template(
                    [{"role": "user", "content": question}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return rendered + " to=user<|message|>"
            except Exception:
                pass
        return f"<|start|>user<|message|>{question}<|eot|><|start|>assistant to=user<|message|>"

    return _fmt


def format_chat_prompt(question: str, use_chat_tokens: bool = True) -> str:
    if use_chat_tokens:
        return f"<|start|>user<|message|>{question}<|eot|><|start|>assistant to=user<|message|>"
    return f"Question: {question}\nAnswer:"


def distill_sleep_lora_from_h47(
    engine: StreamingMuse30BEngine,
    tail_layers: list[FrozenMuseLayer],
    final_norm: torch.Tensor,
    lm_head: torch.Tensor,
    rule_samples: list[tuple[torch.Tensor, int, list[int]]],
    anchor_h47s: list[torch.Tensor],
    out_sflr: Path,
    base_sflr: Path | None = None,
    rank: int = DEFAULT_L2_RANK,
    scale: float = 0.25,
    steps: int = 80,
    lr: float = 4e-4,
    kl_weight: float = 2.5,
) -> dict:
    t0 = time.time()
    dev = engine.dev
    l2 = FourLayerSwiGluLora(HIDDEN, rank, NUM_LAYERS_L2).to(dev)
    resumed = False
    if base_sflr is not None and base_sflr.is_file():
        resumed = l2.load_sflr_v2_if_compatible(base_sflr)

    anchor_targets = []
    with torch.no_grad():
        for h47_cpu in anchor_h47s:
            h47 = h47_cpu.to(dev)
            h_base = engine.forward_tail(h47, tail_layers)
            lg_base = engine.compute_logits(h_base, final_norm, lm_head)[:, -1, :].float()
            p_base = F.softmax(lg_base, dim=-1).detach()
            top1_base = int(lg_base.argmax(dim=-1).item())
            anchor_targets.append((h47, p_base, top1_base))

    rule_dev = [
        (h47_cpu.to(dev), int(plen), torch.tensor(full_ids, dtype=torch.long, device=dev))
        for h47_cpu, plen, full_ids in rule_samples
    ]

    opt = torch.optim.AdamW(l2.parameters(), lr=lr, weight_decay=1e-4)

    def hook_fn(layer_idx: int, h_in: torch.Tensor) -> torch.Tensor:
        return l2.apply_layer(layer_idx - L2_START, h_in, scale=scale)

    final_ce = 0.0
    final_kl = 0.0
    for _ in range(steps):
        ce_acc = torch.zeros((), device=dev, dtype=torch.float32)
        for h47, plen, full_t in rule_dev:
            h = engine.forward_tail(h47, tail_layers, post_layer_hook=hook_fn)
            logits = engine.compute_logits(h, final_norm, lm_head)
            pred = logits[0, plen - 1 : -1, :].float()
            tgt = full_t[plen:]
            ce_acc = ce_acc + F.cross_entropy(pred, tgt)
        ce_loss = ce_acc / max(1, len(rule_dev))

        kl_acc = torch.zeros((), device=dev, dtype=torch.float32)
        for h47, p_base, _ in anchor_targets:
            h = engine.forward_tail(h47, tail_layers, post_layer_hook=hook_fn)
            logp = F.log_softmax(engine.compute_logits(h, final_norm, lm_head)[:, -1, :].float(), dim=-1)
            kl_acc = kl_acc + F.kl_div(logp, p_base, reduction="batchmean")
        kl_loss = kl_acc / max(1, len(anchor_targets))

        loss = ce_loss + kl_weight * kl_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(l2.parameters(), 0.5)
        opt.step()
        final_ce = float(ce_loss.item())
        final_kl = float(kl_loss.item())

    anchor_preserved = 0
    with torch.no_grad():
        for h47, _, top1_base in anchor_targets:
            h = engine.forward_tail(h47, tail_layers, post_layer_hook=hook_fn)
            top1_new = int(engine.compute_logits(h, final_norm, lm_head)[:, -1, :].argmax(dim=-1).item())
            if top1_new == top1_base:
                anchor_preserved += 1

    pres_rate = anchor_preserved / max(1, len(anchor_targets))
    metrics = {
        "num_rule_samples": len(rule_dev),
        "resumed": resumed,
        "rank": rank,
        "scale": scale,
        "steps": steps,
        "final_ce": round(final_ce, 6),
        "final_anchor_kld": round(final_kl, 6),
        "anchor_top1_preservation": round(pres_rate, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    gate_ok, failed = evaluate_sleep_lora_gate(metrics)
    metrics["shadow_gate_ok"] = gate_ok
    metrics["shadow_gate_failed"] = failed

    cand_path = out_sflr.with_suffix(".cand.sflr")
    if gate_ok:
        l2.save_sflr_v2(cand_path, default_scale=scale)
        if out_sflr.exists():
            shutil.copy2(out_sflr, out_sflr.with_suffix(f".bak_{int(time.time())}.sflr"))
        cand_path.replace(out_sflr)
        save_json_dict(Path(str(out_sflr) + ".manifest.json"), {
            "metrics": metrics,
            "updated_ts": time.time(),
        })
        metrics["promoted"] = True
        metrics["out_sflr"] = str(out_sflr)
        metrics["sflr_bytes"] = out_sflr.stat().st_size
    else:
        cand_path.unlink(missing_ok=True)
        metrics["promoted"] = False
    return metrics


def run_full_sleep_cycle(
    model_dir: Path,
    work_dir: Path,
    concepts_dict: dict,
    rules_dict: dict,
    device: str = "cuda:0",
    l2_q_steps: int = 800,
    l2_ro_steps: int = 220,
    lora_steps: int = 80,
    lora_rank: int = DEFAULT_L2_RANK,
    lora_scale: float = 0.25,
    base_sflr: Path | None = None,
) -> dict:
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    fmt_prompt = make_chat_formatter(model_dir)

    concepts_list = list(concepts_dict.values())
    rules_list = list(rules_dict.values())
    if not concepts_list and not rules_list:
        return {"ran": False, "reason": "no_concepts_or_rules"}

    token_seqs: list[list[int]] = []
    keep_h47_indices: set[int] = set()

    def add_seq(text: str, keep_full: bool = False) -> int:
        ids = tok.encode(text, add_special_tokens=False).ids
        if not ids:
            ids = [1]
        idx = len(token_seqs)
        token_seqs.append(ids)
        if keep_full:
            keep_h47_indices.add(idx)
        return idx

    pos_tr_idx: list[tuple[int, int]] = []
    pos_va_idx: list[tuple[int, int]] = []
    foil_va_idx: list[int] = []
    foil_texts: list[str] = []
    for ci, c in enumerate(concepts_list):
        paras = [str(p).strip() for p in c.get("paraphrases", []) if str(p).strip()]
        cid = str(c.get("concept_id", f"c{ci}"))
        if not paras:
            paras = [f"What is the policy for {cid.replace('_', ' ')}?"]
        if len(paras) >= 2:
            tr_paras = paras[:-1]
            va_paras = [paras[-1]]
        else:
            tr_paras = [paras[0], f"State the rule regarding {cid.replace('_', ' ')}."]
            va_paras = [paras[0]]
        for p in tr_paras:
            pos_tr_idx.append((add_seq(fmt_prompt(p, True)), ci))
            pos_tr_idx.append((add_seq(fmt_prompt(p, False)), ci))
        for p in va_paras:
            pos_va_idx.append((add_seq(fmt_prompt(p, True)), ci))
        foils = list(synthesize_foil_entities(cid)[:2])
        if len(foils) < 2:
            for extra_f in (f"{cid}9", f"{cid}_v2", f"{cid.replace('_', ' ')} 9"):
                if extra_f not in foils:
                    foils.append(extra_f)
                if len(foils) >= 2:
                    break
        for fe in foils:
            ftxt = f"What is the policy for {fe}?"
            foil_va_idx.append(add_seq(fmt_prompt(ftxt, True)))
            foil_texts.append(ftxt)

    anchor_idx = []
    for q in BUILTIN_KL_ANCHORS:
        anchor_idx.append(add_seq(fmt_prompt(q, True), keep_full=bool(rules_list)))

    neg_idx = []
    for q in BUILTIN_NEGATIVE_PROMPTS:
        neg_idx.append(add_seq(fmt_prompt(q, True)))

    rule_seq_meta: list[tuple[int, int, list[int]]] = []
    for r in rules_list:
        for pair in r.get("examples", []):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            q, a = str(pair[0]).strip(), str(pair[1]).strip()
            if not q or not a:
                continue
            for use_chat in (True, False):
                p_text = fmt_prompt(q, use_chat)
                p_ids = tok.encode(p_text, add_special_tokens=False).ids
                a_ids = tok.encode(("" if use_chat else " ") + a + ("<|eot|>" if use_chat else "\n\n"), add_special_tokens=False).ids
                if not p_ids or not a_ids:
                    continue
                full_ids = p_ids + a_ids
                idx = len(token_seqs)
                token_seqs.append(full_ids)
                keep_h47_indices.add(idx)
                rule_seq_meta.append((idx, len(p_ids), full_ids))

    engine = StreamingMuse30BEngine(model_dir, device=device)
    h47_full, h52_last, tail_layers, final_norm, lm_head = engine.stream_extract_h47_and_tail(
        token_seqs, keep_h47_indices
    )

    out_summary: dict = {
        "ran": True,
        "device": device,
        "total_sequences": len(token_seqs),
        "semantic_l2": None,
        "sleep_lora": None,
    }

    if concepts_list and pos_tr_idx:
        x_pos_tr = h52_last[[i for i, _ in pos_tr_idx]]
        y_pos_tr = torch.tensor([y for _, y in pos_tr_idx], dtype=torch.long)
        x_pos_va = h52_last[[i for i, _ in pos_va_idx]]
        y_pos_va = torch.tensor([y for _, y in pos_va_idx], dtype=torch.long)
        x_neg_tr = h52_last[neg_idx[: len(neg_idx) // 2] + foil_va_idx]
        x_foil_va = h52_last[foil_va_idx] if foil_va_idx else h52_last[neg_idx[:2]]
        x_anc_va = h52_last[anchor_idx]
        x_lng_va = h52_last[neg_idx[len(neg_idx) // 2 :]]
        out_sfl2m = work_dir / "active_mip2_l2.sfl2m"
        out_summary["semantic_l2"] = consolidate_semantic_l2_from_hidden(
            model_dir=model_dir,
            concepts=concepts_list,
            x_pos_tr=x_pos_tr,
            y_pos_tr=y_pos_tr,
            x_neg_tr=x_neg_tr,
            x_pos_va=x_pos_va,
            y_pos_va=y_pos_va,
            x_foil_va=x_foil_va,
            x_anchor_va=x_anc_va,
            x_long_va=x_lng_va,
            out_sfl2m=out_sfl2m,
            device=device,
            num_clusters=min(4, len(concepts_list)),
            q_steps=l2_q_steps,
            ro_steps=l2_ro_steps,
            cached_lm_head=lm_head.float(),
            cached_final_norm=final_norm,
            foil_texts=foil_texts if foil_va_idx else None,
        )

    if rule_seq_meta:
        rule_samples = [(h47_full[idx], plen, full_ids) for idx, plen, full_ids in rule_seq_meta]
        anchor_h47s = [h47_full[idx] for idx in anchor_idx]
        out_sflr = work_dir / "active_sleep_lora.sflr"
        resume_src = out_sflr if out_sflr.is_file() else base_sflr
        out_summary["sleep_lora"] = distill_sleep_lora_from_h47(
            engine=engine,
            tail_layers=tail_layers,
            final_norm=final_norm,
            lm_head=lm_head,
            rule_samples=rule_samples,
            anchor_h47s=anchor_h47s,
            out_sflr=out_sflr,
            base_sflr=resume_src,
            rank=lora_rank,
            scale=lora_scale,
            steps=lora_steps,
        )

    del tail_layers, final_norm, lm_head, h47_full, h52_last, engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    return out_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--events-jsonl", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--l2-q-steps", type=int, default=800)
    ap.add_argument("--l2-ro-steps", type=int, default=220)
    ap.add_argument("--lora-steps", type=int, default=80)
    ap.add_argument("--lora-rank", type=int, default=DEFAULT_L2_RANK)
    ap.add_argument("--lora-scale", type=float, default=0.25)
    ap.add_argument("--base-sflr", type=Path, default=None)
    args = ap.parse_args()

    from sidecar_v7_sleep_consolidate import extract_salient_concepts

    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    c_db_path = work_dir / "canonical_concepts.json"
    r_db_path = work_dir / "canonical_rules.json"
    c_db = load_json_dict(c_db_path)
    r_db = load_json_dict(r_db_path)
    if args.events_jsonl is not None and args.events_jsonl.is_file():
        concepts, _ = extract_salient_concepts(args.events_jsonl, c_db)
        rules, _ = extract_sleep_rules(args.events_jsonl, r_db)
        c_db["concepts"] = concepts
        r_db["rules"] = rules
        save_json_dict(c_db_path, c_db)
        save_json_dict(r_db_path, r_db)

    res = run_full_sleep_cycle(
        model_dir=args.model_dir,
        work_dir=work_dir,
        concepts_dict=c_db.get("concepts", {}),
        rules_dict=r_db.get("rules", {}),
        device=args.device,
        l2_q_steps=args.l2_q_steps,
        l2_ro_steps=args.l2_ro_steps,
        lora_steps=args.lora_steps,
        lora_rank=args.lora_rank,
        lora_scale=args.lora_scale,
        base_sflr=args.base_sflr,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
