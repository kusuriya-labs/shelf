import argparse
import json
import re
import struct
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


HIDDEN = 6656
RANK = 64
NUM_SLOTS = 16384
SLOT_DTYPE = np.dtype([("key_sig", "<u8"), ("scale", "<f4"), ("val_i8", "i1", RANK), ("pad", "u1", 4)])
MUL24_MULT = 0xDCD12D
INT8_FIXED_S0 = 4.0 * 887.0 / 131072.0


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


def load_exl3_lm_head(model_dir: Path, dev: torch.device):
    from safetensors import safe_open
    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    handles = {}

    def get_raw(name: str, device: torch.device | str):
        sh = wmap[name]
        if sh not in handles:
            handles[sh] = safe_open(str(model_dir / sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(name).to(device)

    h = torch.tensor([[1.0]], device=dev, dtype=torch.float32)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h128 = h / (128.0 ** 0.5)

    trellis = get_raw("lm_head.trellis", dev)
    suh = get_raw("lm_head.suh", dev).float()
    svh = get_raw("lm_head.svh", dev).float()
    kt_total, nt_total, words16 = trellis.shape
    rate = (words16 // 16) * 2
    in_f = kt_total * 16
    out_f = nt_total * 16
    t_idx = torch.arange(256, device=dev)
    start = ((t_idx + 1) * rate // 2 - 16) % (128 * rate)
    w0 = start // 32
    w1 = (w0 + 1) % (4 * rate)
    shift = 48 - (start % 32)
    w_out = torch.empty((out_f, in_f), dtype=torch.float32, device=dev)
    for nt0 in range(0, nt_total, 256):
        nt1 = min(nt0 + 256, nt_total)
        c_out = (nt1 - nt0) * 16
        w_inner = torch.empty((in_f, c_out), dtype=torch.float32, device=dev)
        for kt0 in range(0, kt_total, 64):
            kt1 = min(kt0 + 64, kt_total)
            words = trellis[kt0:kt1, nt0:nt1].contiguous().view(torch.int32).long() & 0xFFFFFFFF
            pair = (words[..., w0] << 32) | words[..., w1]
            product = ((pair >> shift) & 0xFFFF) * MUL24_MULT
            total = (product & 255) + ((product >> 8) & 255) + ((product >> 16) & 255) + ((product >> 24) & 255)
            val = (((total - 509) >> 2).float() * INT8_FIXED_S0).reshape(kt1 - kt0, nt1 - nt0, 2, 16, 8)
            w_inner[kt0 * 16:kt1 * 16] = val.permute(0, 2, 4, 1, 3).reshape((kt1 - kt0) * 16, c_out)
        w = torch.einsum("ab,ibn->ian", h128, w_inner.view(in_f // 128, 128, c_out)).reshape(in_f, c_out)
        w.mul_(suh.unsqueeze(1))
        w = torch.einsum("imb,bc->imc", w.view(in_f, c_out // 128, 128), h128).reshape(in_f, c_out)
        w.mul_(svh[nt0 * 16:nt1 * 16].unsqueeze(0))
        w_out[nt0 * 16:nt1 * 16] = w.t()
    final_norm = get_raw("model.language_model.norm.weight", dev).float()
    return w_out[:202048], final_norm


FACT_PATTERNS = [
    re.compile(r"(?:SPEC|FACT|UPDATE)\s*:\s*([A-Za-z0-9_\-]{3,40})\s*=>\s*([^\n.;]+)"),
    re.compile(r"([A-Z][A-Za-z0-9]+-[A-Za-z0-9]+)\s+(?:uses|is set to|changed to|now uses|requires|listens on)\s+([^\n.;]+)"),
]


def extract_facts_from_jsonl(log_path: Path) -> list[tuple[str, str]]:
    facts = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if "entity" in obj and "value" in obj:
            facts[str(obj["entity"]).strip()] = str(obj["value"]).strip()
            continue
        texts = []
        if "text" in obj:
            texts.append(str(obj["text"]))
        for m in obj.get("messages", []):
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                texts.append(m["content"])
        for t in texts:
            for pat in FACT_PATTERNS:
                for ent, val in pat.findall(t):
                    facts[ent.strip()] = val.strip()
    return list(facts.items())


def load_sfdple(path: Path):
    data = path.read_bytes()
    magic, ver, n_slots, rank, hidden, alpha = struct.unpack_from("<8s4If", data, 0)
    assert magic == b"SFDPLE01" and ver == 1 and rank == RANK and hidden == HIDDEN
    w_off = 60
    w_bytes = HIDDEN * RANK * 2
    w_bf16 = torch.from_numpy(np.frombuffer(data, dtype=np.uint16, count=HIDDEN * RANK, offset=w_off).copy())
    w_out = w_bf16.view(torch.bfloat16).float().reshape(HIDDEN, RANK)
    tbl = np.frombuffer(data, dtype=SLOT_DTYPE, count=n_slots, offset=w_off + w_bytes).copy()
    return w_out, tbl, float(alpha)


def save_sfdple(out_path: Path, w_out: torch.Tensor, tbl: np.ndarray, default_alpha: float = 2.5):
    tmp = out_path.with_suffix(".sfdple.tmp")
    with tmp.open("wb") as f:
        hdr = struct.pack(
            "<8s4If8I", b"SFDPLE01", 1, len(tbl), RANK, HIDDEN, float(default_alpha),
            0, 0, 0, 0, 0, 0, 0, 0,
        )
        f.write(hdr)
        f.write(w_out.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
        f.write(tbl.tobytes())
    tmp.replace(out_path)


def load_manifest(sfdple_path: Path | None) -> dict:
    if sfdple_path is None:
        return {}
    mp = Path(str(sfdple_path) + ".manifest.json")
    if not mp.exists():
        return {}
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_manifest(sfdple_path: Path, manifest: dict) -> None:
    mp = Path(str(sfdple_path) + ".manifest.json")
    tmp = Path(str(sfdple_path) + ".manifest.json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(mp)


def incremental_sleep_distill(
    model_dir: Path,
    log_jsonl: Path,
    out_sfdple: Path,
    base_sfdple: Path | None,
    device: str = "cuda:0",
    steps: int = 160,
    default_alpha: float = 2.5,
    max_active_slots: int = 12288,
    cached_lm_head=None,
    cached_final_norm=None,
):
    t0 = time.time()
    dev = torch.device(device)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    new_facts = extract_facts_from_jsonl(log_jsonl)
    if not new_facts:
        raise ValueError(f"no facts extracted from {log_jsonl}")

    if cached_lm_head is not None and cached_final_norm is not None:
        lm_head, final_norm = cached_lm_head, cached_final_norm
    else:
        lm_head, final_norm = load_exl3_lm_head(model_dir, dev)

    if base_sfdple is not None and base_sfdple.exists():
        w_init, base_tbl, _ = load_sfdple(base_sfdple)
        w_out = nn.Parameter(w_init.to(dev).clone())
        tbl = base_tbl.copy()
        has_base = True
        manifest = load_manifest(base_sfdple)
    else:
        w_out = nn.Parameter(torch.randn(HIDDEN, RANK, device=dev) * 0.02)
        tbl = np.zeros(NUM_SLOTS, dtype=SLOT_DTYPE)
        has_base = False
        manifest = {}

    existing_active = int((tbl["key_sig"] != 0).sum())
    overwritten_entities = []
    evicted_entities = []
    purged_slots = set()

    for entity, _ in new_facts:
        if entity in manifest:
            old_info = manifest[entity]
            for old_sl in old_info.get("slots", []):
                sl_i = int(old_sl)
                if 0 <= sl_i < len(tbl):
                    tbl[sl_i]["key_sig"] = np.uint64(0)
                    tbl[sl_i]["scale"] = np.float32(0.0)
                    tbl[sl_i]["val_i8"] = 0
                    purged_slots.add(sl_i)
            overwritten_entities.append(entity)

    slot_params = {}
    terminal_slots = {}
    train_pairs = []
    entity_new_slots = {}

    for entity, short_ans in new_facts:
        ent_ids = tok.encode(entity, add_special_tokens=False).ids
        ent_ids_sp = tok.encode(" " + entity, add_special_tokens=False).ids
        ent_sigs = list(dict.fromkeys(
            hash_muse_ngram(ids_v) for ids_v in (ent_ids, ent_ids_sp) if 2 <= len(ids_v) <= 8
        ))
        ans_ids = tok.encode(" " + short_ans, add_special_tokens=False).ids
        if not ent_sigs or not ans_ids:
            continue
        ent_slot_set = set()
        for s in ent_sigs:
            sl = s % NUM_SLOTS
            ent_slot_set.add(sl)
            if sl not in slot_params:
                slot_params[sl] = (s, nn.Parameter(torch.zeros(RANK, device=dev)))
        train_pairs.append((ent_sigs, int(ans_ids[0])))
        for step_i in range(1, len(ans_ids)):
            tail_h = hash_muse_ngram(ans_ids[:step_i])
            step_sigs = [splitmix64(es ^ tail_h) for es in ent_sigs]
            for s in step_sigs:
                sl = s % NUM_SLOTS
                ent_slot_set.add(sl)
                if sl not in slot_params:
                    slot_params[sl] = (s, nn.Parameter(torch.zeros(RANK, device=dev)))
            train_pairs.append((step_sigs, int(ans_ids[step_i])))
        term_h = hash_muse_ngram(ans_ids)
        for es in ent_sigs:
            tsig = splitmix64(es ^ term_h)
            tsl = tsig % NUM_SLOTS
            ent_slot_set.add(tsl)
            if tsl not in slot_params:
                terminal_slots[tsl] = tsig
        entity_new_slots[entity] = {
            "value": short_ans,
            "updated_ts": time.time(),
            "slots": sorted(ent_slot_set),
        }

    new_slot_count = len(slot_params) + len(terminal_slots)
    cur_active_after_purge = int((tbl["key_sig"] != 0).sum())
    if max_active_slots > 0 and (cur_active_after_purge + new_slot_count) > max_active_slots:
        lru_order = sorted(
            ((k, v) for k, v in manifest.items() if k not in entity_new_slots),
            key=lambda kv: float(kv[1].get("updated_ts", 0.0)),
        )
        for ev_ent, ev_info in lru_order:
            if (cur_active_after_purge + new_slot_count) <= max_active_slots:
                break
            for old_sl in ev_info.get("slots", []):
                sl_i = int(old_sl)
                if 0 <= sl_i < len(tbl) and tbl[sl_i]["key_sig"] != 0:
                    tbl[sl_i]["key_sig"] = np.uint64(0)
                    tbl[sl_i]["scale"] = np.float32(0.0)
                    tbl[sl_i]["val_i8"] = 0
                    purged_slots.add(sl_i)
                    cur_active_after_purge -= 1
            manifest.pop(ev_ent, None)
            evicted_entities.append(ev_ent)

    old_slot_indices = []
    old_v_params = None
    old_h_targets = None
    if has_base:
        old_vecs = []
        for idx in np.flatnonzero((tbl["key_sig"] != 0) & (tbl["scale"] > 0.0)):
            sl = int(idx)
            if sl in slot_params or sl in terminal_slots or sl in purged_slots:
                continue
            old_slot_indices.append(sl)
            old_vecs.append(tbl[sl]["val_i8"].astype(np.float32) * float(tbl[sl]["scale"]))
        if old_vecs:
            v_init_t = torch.from_numpy(np.stack(old_vecs, axis=0)).to(dev)
            with torch.no_grad():
                old_h_targets = F.linear(v_init_t, w_out).detach()
            old_v_params = nn.Parameter(v_init_t.clone())

    opt_params = [w_out] + [p for _, p in slot_params.values()]
    if old_v_params is not None:
        opt_params.append(old_v_params)
    opt = torch.optim.AdamW(opt_params, lr=2e-2, weight_decay=1e-4)

    pair_slots = [
        [s % NUM_SLOTS for s in sigs if slot_params[s % NUM_SLOTS][0] == s]
        for sigs, _ in train_pairs
    ]
    t_next_t = torch.tensor([t_next for _, t_next in train_pairs], device=dev, dtype=torch.long)

    final_loss = 0.0
    final_replay_mse = 0.0
    for step in range(steps):
        v_means = torch.stack([
            torch.stack([slot_params[sl][1] for sl in sls], dim=0).mean(dim=0)
            for sls in pair_slots
        ], dim=0)
        delta_h = F.linear(v_means, w_out)
        d_rms = torch.sqrt(delta_h.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        h_eff = delta_h + 0.45 * d_rms * torch.randn_like(delta_h)
        rms = torch.rsqrt(h_eff.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        h_norm = h_eff * rms * final_norm
        logits = F.linear(h_norm, lm_head) * 0.19611613513818404
        logits = 20.0 * torch.tanh(logits / 20.0)
        total_loss = F.cross_entropy(logits, t_next_t)
        if old_v_params is not None and old_h_targets is not None:
            pred_old = F.linear(old_v_params, w_out)
            denom = old_h_targets.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6)
            replay_loss = ((pred_old - old_h_targets).pow(2) / denom).mean()
            final_replay_mse = float(replay_loss.item())
            total_loss = total_loss + 8.0 * replay_loss
        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        opt.step()
        final_loss = float(total_loss.item())

    if old_v_params is not None:
        old_np = old_v_params.detach().cpu().numpy()
        for row_i, sl in enumerate(old_slot_indices):
            vec = old_np[row_i]
            sc = float(max(np.abs(vec).max() / 127.0, 1e-6))
            tbl[sl]["scale"] = np.float32(sc)
            tbl[sl]["val_i8"] = np.clip(np.rint(vec / sc), -127, 127).astype(np.int8)
    for sl, (sig, p) in slot_params.items():
        vec = p.detach().cpu().numpy()
        sc = float(max(np.abs(vec).max() / 127.0, 1e-6))
        tbl[sl]["key_sig"] = np.uint64(sig)
        tbl[sl]["scale"] = np.float32(sc)
        tbl[sl]["val_i8"] = np.clip(np.rint(vec / sc), -127, 127).astype(np.int8)
    for tsl, tsig in terminal_slots.items():
        tbl[tsl]["key_sig"] = np.uint64(tsig)
        tbl[tsl]["scale"] = np.float32(0.0)
        tbl[tsl]["val_i8"] = 0

    manifest.update(entity_new_slots)
    out_sfdple.parent.mkdir(parents=True, exist_ok=True)
    save_sfdple(out_sfdple, w_out, tbl, default_alpha=default_alpha)
    save_manifest(out_sfdple, manifest)
    return {
        "extracted_facts": len(new_facts),
        "overwritten_entities": overwritten_entities,
        "evicted_entities": evicted_entities,
        "self_contained_replay_slots": len(old_slot_indices),
        "prev_active_slots": existing_active,
        "new_active_slots": int((tbl["key_sig"] != 0).sum()),
        "final_loss": round(final_loss, 6),
        "final_replay_rel_mse": round(final_replay_mse, 6),
        "elapsed_sec": round(time.time() - t0, 1),
        "out_sfdple": str(out_sfdple),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--log-jsonl", type=Path, required=True)
    ap.add_argument("--out-sfdple", type=Path, required=True)
    ap.add_argument("--base-sfdple", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--alpha", type=float, default=2.5)
    ap.add_argument("--max-active-slots", type=int, default=12288)
    args = ap.parse_args()
    summary = incremental_sleep_distill(
        args.model_dir, args.log_jsonl, args.out_sfdple, args.base_sfdple,
        device=args.device, steps=args.steps, default_alpha=args.alpha,
        max_active_slots=args.max_active_slots,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
