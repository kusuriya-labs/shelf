#!/usr/bin/env python3
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SFDL_MAGIC = b"SFDL0001"


class SwiGLULoRA(nn.Module):
    def __init__(self, hidden: int, rank: int, alpha: float = 1.0):
        super().__init__()
        self.hidden = hidden
        self.rank = rank
        self.alpha = alpha
        self.w_gate = nn.Parameter(torch.randn(rank, hidden) * (1.0 / math.sqrt(hidden)))
        self.w_up = nn.Parameter(torch.randn(rank, hidden) * (1.0 / math.sqrt(hidden)))
        self.w_down = nn.Parameter(torch.zeros(rank, hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = F.silu(F.linear(x, self.w_gate))
        u = F.linear(x, self.w_up)
        return x + self.alpha * F.linear(g * u, self.w_down.t())


def save_sfdl(path: Path, model: SwiGLULoRA, alpha: float = 1.0) -> None:
    hdr = struct.pack(
        "<8s4I4f3Q",
        SFDL_MAGIC,
        1,
        model.hidden,
        model.rank,
        0,
        float(alpha),
        0.0,
        0.0,
        0.0,
        0,
        0,
        0,
    )
    assert len(hdr) == 64
    def to_bf16_bytes(t: torch.Tensor) -> bytes:
        return t.detach().to(torch.bfloat16).contiguous().cpu().view(torch.uint16).numpy().tobytes()
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(to_bf16_bytes(model.w_gate))
        f.write(to_bf16_bytes(model.w_up))
        f.write(to_bf16_bytes(model.w_down))


def simulate_adaptive_tree_depth(
    probs: torch.Tensor,
    target_ids: torch.Tensor,
    p_lock: float = 0.85,
    ext_gamma: float = 0.75,
) -> torch.Tensor:
    top2_p, top2_i = torch.topk(probs, k=2, dim=-1)
    p1 = top2_p[..., 0]
    i1 = top2_i[..., 0]
    i2 = top2_i[..., 1]
    hit1 = (i1 == target_ids).float()
    hit2 = (i2 == target_ids).float()
    branch_active = (p1 < p_lock).float() * ext_gamma
    step_hit = torch.clamp(hit1 + branch_active * hit2, 0.0, 1.0)
    surv = torch.cumprod(step_hit, dim=-1)
    return surv.sum(dim=-1)


def compute_four_principle_advantages(
    acc_model: torch.Tensor,
    acc_ngram: torch.Tensor,
    tree_depth: torch.Tensor,
    group_ids: torch.Tensor,
    ngram_exclude_th: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor]:
    net_gain = torch.clamp(acc_model - acc_ngram, min=0.0)
    ngram_solved = (acc_ngram >= acc_model * ngram_exclude_th) & (acc_ngram > 0.0)
    valid_mask = (~ngram_solved).float()

    eff_len = 0.65 * net_gain + 0.35 * torch.clamp(tree_depth - acc_ngram, min=0.0)
    raw_reward = torch.log1p(eff_len)

    adv = torch.zeros_like(raw_reward)
    for gid in torch.unique(group_ids):
        m = (group_ids == gid) & (valid_mask > 0.5)
        if m.sum() >= 2:
            vals = raw_reward[m]
            adv[m] = (vals - vals.mean()) / (vals.std(unbiased=False) + 1e-4)
        elif m.sum() == 1:
            adv[m] = raw_reward[m]
    adv = torch.clamp(adv, -2.5, 2.5)
    weights = valid_mask * torch.clamp(1.0 + 0.5 * adv, 0.25, 2.5)
    return weights, valid_mask


def train_dflash_online_lora(
    h_draft: torch.Tensor,
    target_ids: torch.Tensor,
    lm_head_sub: torch.Tensor,
    sub_vocab_ids: torch.Tensor,
    ngram_solved_mask: torch.Tensor,
    group_ids: torch.Tensor,
    rank: int = 32,
    steps: int = 240,
    lr: float = 3e-3,
    kl_weight: float = 0.35,
    cons_weight: float = 0.25,
    device: str = "cuda:0",
) -> tuple[SwiGLULoRA, dict]:
    dev = torch.device(device)
    hidden = h_draft.shape[-1]
    model = SwiGLULoRA(hidden, rank, alpha=1.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    h0 = h_draft.to(dev, dtype=torch.float32)
    w_lm = lm_head_sub.to(dev, dtype=torch.float32)
    id_to_sub = {int(tid): i for i, tid in enumerate(sub_vocab_ids.tolist())}
    y_sub = torch.tensor([id_to_sub[int(t)] for t in target_ids.tolist()], device=dev, dtype=torch.long)
    ng_mask = ngram_solved_mask.to(dev, dtype=torch.bool)
    gids = group_ids.to(dev, dtype=torch.long)

    with torch.no_grad():
        base_logits = F.linear(h0, w_lm)
        base_probs = F.softmax(base_logits, dim=-1)
        base_acc = (base_logits.argmax(dim=-1) == y_sub).float()

    metrics = {}
    for step in range(steps):
        h_new = model(h0)
        logits = F.linear(h_new, w_lm)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        nll = F.nll_loss(log_probs, y_sub, reduction="none")
        with torch.no_grad():
            acc_cur = (logits.argmax(dim=-1) == y_sub).float()
            acc_ng = ng_mask.float()
            t_depth = simulate_adaptive_tree_depth(
                probs.unsqueeze(1), y_sub.unsqueeze(1)
            )
            rl_w, valid_m = compute_four_principle_advantages(
                acc_cur, acc_ng, t_depth, gids
            )
            pos_w = torch.where(ng_mask, torch.zeros_like(rl_w), rl_w)
            pos_w = pos_w / (pos_w.mean().clamp(min=1e-4))

        ce_loss = (nll * pos_w).mean()
        kl_loss = F.kl_div(log_probs, base_probs, reduction="batchmean")
        cons_loss = F.mse_loss(h_new, h0)
        loss = ce_loss + kl_weight * kl_loss + cons_weight * cons_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == steps - 1:
            with torch.no_grad():
                final_acc = (logits.argmax(dim=-1) == y_sub).float()
                non_ng = ~ng_mask
                metrics = {
                    "base_top1_all": float(base_acc.mean().item()),
                    "final_top1_all": float(final_acc.mean().item()),
                    "base_top1_non_ngram": float(base_acc[non_ng].mean().item()) if non_ng.any() else 0.0,
                    "final_top1_non_ngram": float(final_acc[non_ng].mean().item()) if non_ng.any() else 0.0,
                    "ngram_excluded_frac": float(ng_mask.float().mean().item()),
                    "kl_to_base": float(kl_loss.item()),
                    "cons_mse": float(cons_loss.item()),
                }
    return model, metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="PyTorch .pt bundle with h_draft, target_ids, lm_head_sub, sub_vocab_ids, ngram_solved_mask, group_ids")
    ap.add_argument("--out", required=True, help="Output .sfdl path")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--kl-weight", type=float, default=0.35)
    ap.add_argument("--cons-weight", type=float, default=0.25)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    bundle = torch.load(args.dataset, map_location="cpu", weights_only=True)
    model, metrics = train_dflash_online_lora(
        h_draft=bundle["h_draft"],
        target_ids=bundle["target_ids"],
        lm_head_sub=bundle["lm_head_sub"],
        sub_vocab_ids=bundle["sub_vocab_ids"],
        ngram_solved_mask=bundle["ngram_solved_mask"],
        group_ids=bundle["group_ids"],
        rank=args.rank,
        steps=args.steps,
        lr=args.lr,
        kl_weight=args.kl_weight,
        cons_weight=args.cons_weight,
        device=args.device,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_sfdl(out_path, model, alpha=1.0)
    metrics["out_path"] = str(out_path)
    metrics["out_bytes"] = out_path.stat().st_size
    if args.report:
        Path(args.report).write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
