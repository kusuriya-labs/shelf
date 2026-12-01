"""DSpark ドラフター（mtp.safetensors）の受理長 tau を、ターゲットの greedy 軌跡の再生で測る。

参照実装は megakernel-zoo の inkling-2-mini_b200/offline-c/engine/c/draft.py（TorchDraft）。
本スクリプトはその計算（BF16 の GEMM、FP32 の norm / RoPE / softmax / Markov ゲート、hidden_out と unembed の
float64 畳み込み）を CPU の PyTorch で再現する。ターゲット側は `shelf-bench tg --mode greedy` が
SHELF_INKLING2_FEATURES=1 と SHELF_INKLING2_TRACE_FILE=<path> で書く軌跡（トークン列と 4 タップ特徴）を使う。

greedy では、検証が受理する数 a はドラフトとターゲット軌跡の先頭一致数に等しい。したがって軌跡の再生で
tau = 平均(a + 1) が決まる。ターゲット軌跡の特徴は検証行の特徴と同じ値（因果的）である。

usage: dspark_replay.py MODEL_DIR TRACE_FILE [--cycles N] [--theta 0.3]
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

BF16 = torch.bfloat16
NB = 8


def read_trace(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"PSFEAT01"
        hidden, n, prompt, _ = struct.unpack("<4I", f.read(16))
        tokens = np.frombuffer(f.read(4 * n), dtype=np.uint32).astype(np.int64)
        feats = np.frombuffer(f.read(2 * (n - 1) * 4 * hidden), dtype=np.int16).reshape(n - 1, 4, hidden)
    return tokens, torch.from_numpy(feats.copy()).view(BF16), prompt


class Draft:
    def __init__(self, model_dir, maxctx):
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        mc, tc = cfg["mtp_config"], cfg["text_config"]
        assert mc["markov_head_type"] == "rnn_hidden" and mc["block_size"] == NB
        self.H, self.L = mc["hidden_size"], mc["num_hidden_layers"]
        self.nh, self.nkv, self.hd = mc["num_attention_heads"], mc["num_key_value_heads"], mc["head_dim"]
        self.eps, self.rank, self.window = mc["rms_norm_eps"], mc["markov_rank"], mc["sliding_window_size"]
        self.local = set(mc["local_layer_ids"])
        assert mc["target_layer_ids"] == [5, 23, 41, 48]
        self.vocab, self.cap = tc["unpadded_vocab_size"], tc["final_logit_softcapping"]
        self.maxctx = maxctx
        w = load_file(str(Path(model_dir) / "mtp.safetensors"))
        index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(str(Path(model_dir) / index["model.llm.unembed.weight"]), framework="pt") as f:
            self.unembed = f.get_tensor("model.llm.unembed.weight")[: self.vocab].contiguous()
            self.embed = f.get_tensor("model.llm.embed.weight")
            self.embed_norm = f.get_tensor("model.llm.embed_norm.weight").float()
        self.w = []
        for l in range(self.L):
            p = f"layers.{l}."
            g = lambda k: w[p + k]  # noqa: E731
            self.w.append({
                "qkv": torch.cat([g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight")]),
                "kv_ctx": torch.cat([g("self_attn.k_proj_ctx.weight"), g("self_attn.v_proj_ctx.weight")]),
                "o": g("self_attn.o_proj.weight"),
                "gate_up": torch.cat([g("mlp.gate_proj.weight"), g("mlp.up_proj.weight")]),
                "down": g("mlp.down_proj.weight"),
                **{k: g(n).float() for k, n in (("in_ln", "input_layernorm.weight"), ("post_ln", "post_attention_layernorm.weight"),
                                                ("dflare", "dflare_norm.weight"), ("q_norm", "self_attn.q_norm.weight"),
                                                ("k_norm", "self_attn.k_norm.weight"), ("k_norm_ctx", "self_attn.k_norm_ctx.weight"))},
            })
        self.norm = w["norm.weight"].float()
        self.mask_embed = w["mask_embed"]
        self.alpha = torch.softmax(w["fuse_weight"].float(), dim=-1).to(BF16).float()
        mh = "markov_head."
        self.m_norm = w[mh + "dflare_norm.weight"].float()
        self.w1 = w[mh + "markov_w1.weight"]
        rnn_w = w[mh + "rnn_proj.weight"]
        r = self.rank
        self.w_rec = rnn_w[:, : 2 * r].float().t().contiguous()
        self.w_ctx = rnn_w[:, 2 * r:].float().t().contiguous()
        self.rnn_b = w[mh + "rnn_proj.bias"].float()
        ho_w, ho_b = w[mh + "hidden_out.weight"].double(), w[mh + "hidden_out.bias"].double()
        fw = torch.empty(self.vocab, r, dtype=BF16)
        fb = torch.empty(self.vocab, dtype=BF16)
        for s in range(0, self.vocab, 8192):
            head = self.unembed[s:s + 8192].double()
            fw[s:s + 8192] = (head @ ho_w).to(BF16)
            fb[s:s + 8192] = (head @ ho_b).to(BF16)
        self.fold_w, self.fold_b = fw, fb
        self.inv_freq = 1.0 / (mc["rope_theta"] ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        T = maxctx + NB
        self.kc = [torch.zeros(T, self.nkv, self.hd, dtype=BF16) for _ in range(self.L)]
        self.vc = [torch.zeros(T, self.nkv, self.hd, dtype=BF16) for _ in range(self.L)]
        self.tpos = torch.arange(maxctx)
        self.ar8 = torch.arange(NB)

    def _rms(self, x, weight):
        u = x.float()
        return (u * torch.rsqrt(u.square().mean(-1, keepdim=True) + self.eps) * weight).to(BF16)

    def _add_rms(self, x, residual, weight):
        s = x.float() + residual.float()
        u = s * torch.rsqrt(s.square().mean(-1, keepdim=True) + self.eps) * weight
        return u.to(BF16), s.to(BF16)

    def _rope(self, x, pos):
        f = pos.to(torch.float32)[:, None] * self.inv_freq[None]
        cos, sin = f.cos()[:, None], f.sin()[:, None]
        h = self.hd // 2
        x1, x2 = x[..., :h].float(), x[..., h:].float()
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(BF16)

    def _mix(self, feats, row, weight):
        m = torch.einsum("tjh,j->th", feats.float(), self.alpha[row])
        return (m * torch.rsqrt(m.square().mean(-1, keepdim=True) + self.eps) * weight).to(BF16)

    def ctx_append(self, feats, pos):
        for l in range(self.L):
            w = self.w[l]
            u = self._mix(feats, l, w["dflare"])
            kv = F.linear(u, w["kv_ctx"])
            k, v = kv.split([self.nkv * self.hd, self.nkv * self.hd], -1)
            k = self._rms(k.reshape(-1, self.nkv, self.hd), w["k_norm_ctx"])
            self.kc[l].index_copy_(0, pos, self._rope(k, pos))
            self.vc[l].index_copy_(0, pos, v.reshape(-1, self.nkv, self.hd))

    def propose(self, c, anchor, frow_feats):
        """c: position of the anchor; frow_feats [1, 4, H]: features of position c - 1. -> drafts [7], probs [7]."""
        n, H, T, r = NB, self.H, self.maxctx, self.rank
        e = self.embed[anchor:anchor + 1].float()
        e = (e * torch.rsqrt(e.square().mean(-1, keepdim=True) + self.eps) * self.embed_norm).to(BF16)
        x = torch.cat([e, self.mask_embed[None].expand(n - 1, H)], 0)
        pos = c + self.ar8
        valid_g = self.tpos < c
        valid_l = valid_g & (self.tpos >= c - self.window)
        ones = torch.ones(n, dtype=torch.bool)
        mask_g, mask_l = torch.cat([valid_g, ones]), torch.cat([valid_l, ones])
        residual = None
        g = self.nh // self.nkv
        for l in range(self.L):
            w = self.w[l]
            if residual is None:
                residual, h = x, self._rms(x, w["in_ln"])
            else:
                h, residual = self._add_rms(x, residual, w["in_ln"])
            qkv = F.linear(h, w["qkv"])
            q, k, v = qkv.split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], -1)
            q = self._rope(self._rms(q.reshape(n, self.nh, self.hd), w["q_norm"]), pos)
            k = self._rope(self._rms(k.reshape(n, self.nkv, self.hd), w["k_norm"]), pos)
            self.kc[l][T:] = k
            self.vc[l][T:] = v.reshape(n, self.nkv, self.hd)
            keys, vals = self.kc[l].float(), self.vc[l].float()
            mask = mask_l if l in self.local else mask_g
            qf = q.float().view(n, self.nkv, g, self.hd)
            s = torch.einsum("qkgd,tkd->kgqt", qf, keys) * self.hd ** -0.5
            s = s.masked_fill(~mask, float("-inf"))
            a = torch.einsum("kgqt,tkd->qkgd", torch.softmax(s, -1), vals)
            o = F.linear(a.reshape(n, self.nh * self.hd).to(BF16), w["o"])
            h, residual = self._add_rms(o, residual, w["post_ln"])
            gu = F.linear(h, w["gate_up"]).float()
            gate, up = gu.chunk(2, -1)
            x = F.linear((F.silu(gate) * up).to(BF16), w["down"])
        hid, _ = self._add_rms(x, residual, self.norm)
        hid = hid[1:]
        f = self._mix(frow_feats, self.L, self.m_norm)
        inp = torch.cat([hid, f.expand(n - 1, H)], -1)
        context = inp.float() @ self.w_ctx + self.rnn_b
        base = F.linear(hid, self.unembed)
        state = torch.zeros(1, r, dtype=BF16)
        prev = torch.tensor([anchor])
        rd = lambda t: t.to(BF16).float()  # noqa: E731
        drafts, probs = [], []
        for i in range(n - 1):
            raw = context[i:i + 1] + torch.cat([state, self.w1.index_select(0, prev)], -1).float() @ self.w_rec
            gt, cand, out = rd(raw[:, :r]), rd(raw[:, r:2 * r]), rd(raw[:, 2 * r:])
            gt = rd(1.0 / (1.0 + torch.exp(-gt)))
            cand = rd(torch.tanh(cand))
            state = (rd(gt * state.float()) + rd(rd(1.0 - gt) * cand)).to(BF16)
            latent = torch.tanh(out).to(BF16)
            bias = torch.addmm(self.fold_b[None], latent, self.fold_w.t())
            z = (base[i:i + 1].float() + bias.float()).to(BF16).float()
            lg = (self.cap * torch.tanh(z / self.cap)).to(BF16)
            prev = lg.float().argmax(-1)
            lf = lg.float()
            probs.append(torch.exp(lf.max(-1).values - torch.logsumexp(lf, -1)))
            drafts.append(prev)
        return torch.cat(drafts), torch.cat(probs)


def replay(draft, tokens, feats, prompt, cycles, theta):
    n = len(tokens) - 1
    assert feats.shape[0] == n
    pos = torch.arange(prompt)
    draft.ctx_append(feats[:prompt], pos)
    c, ctx_end = prompt, prompt
    accepted_full, accepted_cut, rows_cut, history = [], [], [], []
    done = 0
    while c + NB < n and done < cycles:
        drafts, probs = draft.propose(c, int(tokens[c]), feats[c - 1:c])
        truth = torch.from_numpy(tokens[c + 1:c + NB])
        match = (drafts == truth).long().cumprod(0)
        a_full = int(match.sum())
        kd = max(1, int((torch.cumprod(probs, 0) >= theta).long().cumprod(0).sum()))
        a_cut = min(a_full, kd)
        accepted_full.append(a_full + 1)
        accepted_cut.append(a_cut + 1)
        rows_cut.append(kd + 1)
        history.append(a_full)
        a = a_full
        draft.ctx_append(feats[c:c + NB], torch.arange(c, c + NB))
        c += a + 1
        done += 1
    return accepted_full, accepted_cut, rows_cut, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("trace")
    ap.add_argument("--cycles", type=int, default=10**9)
    ap.add_argument("--theta", type=float, default=0.3)
    args = ap.parse_args()
    tokens, feats, prompt = read_trace(args.trace)
    eos = np.nonzero(tokens[prompt:] == 200006)[0]
    if eos.size:
        cut = prompt + int(eos[0]) + 1
        tokens, feats = tokens[:cut], feats[:cut - 1]
    torch.set_grad_enabled(False)
    draft = Draft(args.model_dir, maxctx=(len(tokens) + 63) // 64 * 64)
    full, cut, rows, hist = replay(draft, tokens, feats, prompt, args.cycles, args.theta)
    print(json.dumps({
        "trace": args.trace, "prompt_tokens": int(prompt), "generated_tokens": int(len(tokens) - 1 - prompt),
        "cycles": len(full), "tau_full8": float(np.mean(full)), "tau_cut": float(np.mean(cut)),
        "mean_verify_rows_cut": float(np.mean(rows)), "accept_histogram": np.bincount(hist, minlength=8).tolist(),
    }))


if __name__ == "__main__":
    main()
