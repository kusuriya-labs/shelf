#!/usr/bin/env python3
import argparse
import json
import math
import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from sidecar_v7_dstreamer_rl import (
    compute_four_principle_advantages,
    simulate_adaptive_tree_depth,
)

SFDS_MAGIC = b"SFDS0001"


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class InModelDStreamerAdapter(nn.Module):
    def __init__(
        self,
        hidden: int = 4096,
        num_layers: int = 4,
        max_draft_tokens: int = 7,
        lora_rank: int = 32,
        cond_rank: int = 32,
        alpha: float = 1.0,
    ):
        super().__init__()
        self.hidden = hidden
        self.num_layers = num_layers
        self.max_draft_tokens = max_draft_tokens
        self.lora_rank = lora_rank
        self.cond_rank = cond_rank
        self.alpha = alpha

        scale = 1.0 / math.sqrt(hidden)
        self.pos_emb = nn.Parameter(torch.randn(max_draft_tokens, hidden) * (0.02))
        self.cond_a = nn.Parameter(torch.randn(cond_rank, hidden) * scale)
        self.cond_b = nn.Parameter(torch.zeros(cond_rank, hidden))
        self.lora_gate = nn.Parameter(torch.randn(num_layers, lora_rank, hidden) * scale)
        self.lora_up = nn.Parameter(torch.randn(num_layers, lora_rank, hidden) * scale)
        self.lora_down = nn.Parameter(torch.zeros(num_layers, lora_rank, hidden))

    def forward(
        self,
        mask_embed: torch.Tensor,
        anchor_hidden: torch.Tensor,
        num_drafts: int,
        layer_residuals: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = anchor_hidden.shape[0]
        me = rms_norm(mask_embed).unsqueeze(0).unsqueeze(0).expand(bsz, num_drafts, -1)
        cond_coeff = F.silu(F.linear(anchor_hidden, self.cond_a)) * self.alpha
        cond_vec = F.linear(cond_coeff, self.cond_b.t()).unsqueeze(1)
        h = me + self.pos_emb[:num_drafts].unsqueeze(0) + cond_vec

        for l in range(self.num_layers):
            if layer_residuals is not None:
                h = h + layer_residuals[:, :, l, :]
            hn = rms_norm(h)
            g = F.silu(F.linear(hn, self.lora_gate[l]))
            u = F.linear(hn, self.lora_up[l])
            h = h + self.alpha * F.linear(g * u, self.lora_down[l].t())
        return h


def save_sfds(
    path: Path,
    model: InModelDStreamerAdapter,
    mask_token_id: int = 201818,
    alpha: float = 1.0,
) -> None:
    hdr = struct.pack(
        "<8s6Iif3Q",
        SFDS_MAGIC,
        1,
        model.hidden,
        model.num_layers,
        model.max_draft_tokens,
        model.lora_rank,
        model.cond_rank,
        int(mask_token_id),
        float(alpha),
        0,
        0,
        0,
    )
    assert len(hdr) == 64

    def to_bf16_bytes(t: torch.Tensor) -> bytes:
        return t.detach().to(torch.bfloat16).contiguous().cpu().view(torch.uint16).numpy().tobytes()

    lora_a = torch.stack([model.lora_gate, model.lora_up], dim=1)
    lora_b = torch.stack([model.lora_down, torch.zeros_like(model.lora_down)], dim=1)

    with open(path, "wb") as f:
        f.write(hdr)
        f.write(to_bf16_bytes(model.pos_emb))
        f.write(to_bf16_bytes(model.cond_a))
        f.write(to_bf16_bytes(model.cond_b))
        f.write(to_bf16_bytes(lora_a))
        f.write(to_bf16_bytes(lora_b))


def train_in_model_dstreamer(
    anchor_hidden: torch.Tensor,
    mask_embed: torch.Tensor,
    target_future_ids: torch.Tensor,
    lm_head_sub: torch.Tensor,
    sub_vocab_ids: torch.Tensor,
    ngram_solved_mask: torch.Tensor,
    group_ids: torch.Tensor,
    teacher_hidden: torch.Tensor | None = None,
    layer_residuals: torch.Tensor | None = None,
    num_layers: int = 4,
    lora_rank: int = 32,
    cond_rank: int = 32,
    stage1_steps: int = 160,
    stage2_steps: int = 120,
    stage3_steps: int = 120,
    lr: float = 5e-4,
    device: str = "cuda:0",
) -> tuple[InModelDStreamerAdapter, dict]:
    dev = torch.device(device)
    bsz, k = target_future_ids.shape
    hidden = anchor_hidden.shape[-1]

    model = InModelDStreamerAdapter(
        hidden=hidden,
        num_layers=num_layers,
        max_draft_tokens=k,
        lora_rank=lora_rank,
        cond_rank=cond_rank,
        alpha=1.0,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    anch = anchor_hidden.to(dev, dtype=torch.float32)
    m_emb = mask_embed.to(dev, dtype=torch.float32)
    w_lm = lm_head_sub.to(dev, dtype=torch.float32)
    id_to_sub = {int(tid): i for i, tid in enumerate(sub_vocab_ids.tolist())}
    y_sub = torch.tensor(
        [[id_to_sub[int(t)] for t in row] for row in target_future_ids.tolist()],
        device=dev,
        dtype=torch.long,
    )
    ng_mask = ngram_solved_mask.to(dev, dtype=torch.bool)
    gids = group_ids.to(dev, dtype=torch.long)
    t_hid = teacher_hidden.to(dev, dtype=torch.float32) if teacher_hidden is not None else None
    l_res = layer_residuals.to(dev, dtype=torch.float32) if layer_residuals is not None else None

    if t_hid is not None:
        with torch.no_grad():
            teacher_probs = F.softmax(F.linear(rms_norm(t_hid), w_lm), dim=-1)
    else:
        teacher_probs = None

    pos_decay = torch.tensor([0.92 ** i for i in range(k)], device=dev, dtype=torch.float32)
    pos_decay = pos_decay / pos_decay.mean()

    total_steps = stage1_steps + stage2_steps + stage3_steps
    ref_probs = None
    metrics = {}

    for step in range(total_steps):
        h_out = model(m_emb, anch, k, l_res)
        logits = F.linear(rms_norm(h_out), w_lm)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        ce_tok = F.nll_loss(
            log_probs.reshape(-1, log_probs.shape[-1]),
            y_sub.reshape(-1),
            reduction="none",
        ).view(bsz, k)

        if step < stage1_steps:
            loss = (ce_tok * pos_decay.unsqueeze(0)).mean()
        elif step < stage1_steps + stage2_steps:
            ce = (ce_tok * pos_decay.unsqueeze(0)).mean()
            if teacher_probs is not None:
                kl_t = F.kl_div(log_probs, teacher_probs, reduction="batchmean")
                mse_h = F.mse_loss(h_out, t_hid)
                loss = 0.5 * ce + 0.35 * kl_t + 0.15 * mse_h
            else:
                loss = ce
            if step == stage1_steps + stage2_steps - 1:
                ref_probs = probs.detach()
        else:
            if ref_probs is None:
                ref_probs = probs.detach()
            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                hits = (pred == y_sub).float()
                acc_len = torch.cumprod(hits, dim=-1).sum(dim=-1)
                acc_ng = ng_mask.float() * float(k)
                t_depth = simulate_adaptive_tree_depth(probs, y_sub)
                rl_w, valid_m = compute_four_principle_advantages(
                    acc_len, acc_ng, t_depth, gids
                )
                row_w = torch.where(ng_mask, torch.zeros_like(rl_w), rl_w)
                row_w = row_w / row_w.mean().clamp(min=1e-4)
            ce = ((ce_tok * pos_decay.unsqueeze(0)).mean(dim=-1) * row_w).mean()
            kl_ref = F.kl_div(log_probs, ref_probs, reduction="batchmean")
            loss = ce + 0.30 * kl_ref

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (stage1_steps - 1, stage1_steps + stage2_steps - 1, total_steps - 1):
            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                hits = (pred == y_sub).float()
                mean_acc = float(torch.cumprod(hits, dim=-1).sum(dim=-1).mean().item())
                pos1_acc = float(hits[:, 0].mean().item())
                stage_name = (
                    "stage1_diffusion"
                    if step == stage1_steps - 1
                    else ("stage2_consistency" if step == stage1_steps + stage2_steps - 1 else "stage3_rl")
                )
                metrics[stage_name] = {
                    "loss": float(loss.item()),
                    "pos1_top1": pos1_acc,
                    "mean_acc_len": mean_acc,
                }

    return model, metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--cond-rank", type=int, default=32)
    ap.add_argument("--mask-token-id", type=int, default=201818)
    ap.add_argument("--stage1-steps", type=int, default=160)
    ap.add_argument("--stage2-steps", type=int, default=120)
    ap.add_argument("--stage3-steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    bundle = torch.load(args.dataset, map_location="cpu", weights_only=True)
    model, metrics = train_in_model_dstreamer(
        anchor_hidden=bundle["anchor_hidden"],
        mask_embed=bundle["mask_embed"],
        target_future_ids=bundle["target_future_ids"],
        lm_head_sub=bundle["lm_head_sub"],
        sub_vocab_ids=bundle["sub_vocab_ids"],
        ngram_solved_mask=bundle["ngram_solved_mask"],
        group_ids=bundle["group_ids"],
        teacher_hidden=bundle.get("teacher_hidden"),
        layer_residuals=bundle.get("layer_residuals"),
        num_layers=args.num_layers,
        lora_rank=args.lora_rank,
        cond_rank=args.cond_rank,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        stage3_steps=args.stage3_steps,
        lr=args.lr,
        device=args.device,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_sfds(out_path, model, mask_token_id=args.mask_token_id, alpha=1.0)
    metrics["out_path"] = str(out_path)
    metrics["out_bytes"] = out_path.stat().st_size
    if args.report:
        Path(args.report).write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
