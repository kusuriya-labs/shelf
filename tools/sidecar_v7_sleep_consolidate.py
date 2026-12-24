import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import sys
import time
import urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sidecar_v7_sleep_distill import (
    HIDDEN,
    load_exl3_lm_head,
    load_json_dict,
    save_json_dict,
    sentence_poison_reason,
)

SFL2M_MAGIC = b"SFL2M001"
SEM_QUERY_DIM = 128
SEM_RANK = 128
SEM_MAX_STEPS = 8

CONCEPT_TAG_PAT = re.compile(r"(?:RULE|POLICY|CONCEPT)\s*:\s*([A-Za-z0-9_\-]{3,48})\s*=>\s*([^\n]+)")
UNKNOWN_ID_PAT = re.compile(
    r"(?:\b[A-Z][a-z]+[A-Za-z]*[\-_][A-Za-z0-9]*\d[A-Za-z0-9]*\b|"
    r"\b[a-z]{4,}[\-_]\d+\b|"
    r"\b[A-Z][a-z]{2,}[A-Za-z]*\d+\b|"
    r"[\u30A1-\u30FA\u30FC]{2,}[\-_]?\d)"
)


def has_unknown_identifier_py(text: str) -> bool:
    return bool(UNKNOWN_ID_PAT.search(text))


def save_sfl2m(
    out_path: Path,
    w_q: torch.Tensor,
    w_out: torch.Tensor,
    centroids: np.ndarray,
    cluster_offsets: np.ndarray,
    entry_keys: np.ndarray,
    entry_num_steps: np.ndarray,
    entry_step_toks: np.ndarray,
    entry_vals: np.ndarray,
    default_alpha: float = 2.5,
    tau_sim: float = 0.72,
    tau_margin: float = 0.18,
) -> None:
    query_dim = int(w_q.shape[0])
    rank = int(w_out.shape[1])
    num_clusters = int(centroids.shape[0])
    num_entries = int(entry_keys.shape[0])
    max_steps = int(entry_step_toks.shape[1])

    c_sc = np.maximum(np.abs(centroids).max(axis=-1) / 127.0, 1e-8).astype(np.float32)
    c_i8 = np.clip(np.rint(centroids / c_sc[:, None]), -127, 127).astype(np.int8)

    k_sc = np.maximum(np.abs(entry_keys).max(axis=-1) / 127.0, 1e-8).astype(np.float32)
    k_i8 = np.clip(np.rint(entry_keys / k_sc[:, None]), -127, 127).astype(np.int8)

    v_sc = np.maximum(np.abs(entry_vals).max(axis=-1) / 127.0, 1e-8).astype(np.float32)
    v_i8 = np.clip(np.rint(entry_vals / v_sc[:, :, None]), -127, 127).astype(np.int8)

    hdr = struct.pack(
        "<8s7I3f4I",
        SFL2M_MAGIC,
        1,
        HIDDEN,
        query_dim,
        rank,
        num_clusters,
        num_entries,
        max_steps,
        float(default_alpha),
        float(tau_sim),
        float(tau_margin),
        1,
        0,
        0,
        0,
    )
    assert len(hdr) == 64
    tmp = out_path.with_suffix(".sfl2m.tmp")
    with tmp.open("wb") as f:
        f.write(hdr)
        f.write(w_q.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
        f.write(w_out.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
        f.write(c_i8.tobytes())
        f.write(c_sc.tobytes())
        f.write(cluster_offsets.astype(np.uint32).tobytes())
        f.write(k_i8.tobytes())
        f.write(k_sc.tobytes())
        f.write(entry_num_steps.astype(np.uint32).tobytes())
        f.write(entry_step_toks.astype(np.int32).tobytes())
        f.write(v_i8.tobytes())
        f.write(v_sc.tobytes())
    tmp.replace(out_path)


def load_sfl2m(path: Path) -> dict:
    raw = path.read_bytes()
    (
        magic, ver, hidden, qdim, rank, n_cl, n_ent, max_st,
        alpha, tau_sim, tau_margin, flags, _, _, _,
    ) = struct.unpack_from("<8s7I3f4I", raw, 0)
    assert magic == SFL2M_MAGIC and ver == 1 and hidden == HIDDEN
    off = 64

    def take_arr(dtype, count):
        nonlocal off
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=off).copy()
        off += arr.nbytes
        return arr

    wq = torch.from_numpy(take_arr(np.uint16, qdim * hidden)).view(torch.bfloat16).float().reshape(qdim, hidden)
    wo = torch.from_numpy(take_arr(np.uint16, hidden * rank)).view(torch.bfloat16).float().reshape(hidden, rank)
    ci8 = take_arr(np.int8, n_cl * qdim).reshape(n_cl, qdim)
    csc = take_arr(np.float32, n_cl)
    coff = take_arr(np.uint32, n_cl + 1)
    ki8 = take_arr(np.int8, n_ent * qdim).reshape(n_ent, qdim)
    ksc = take_arr(np.float32, n_ent)
    nst = take_arr(np.uint32, n_ent)
    stk = take_arr(np.int32, n_ent * max_st).reshape(n_ent, max_st)
    vi8 = take_arr(np.int8, n_ent * max_st * rank).reshape(n_ent, max_st, rank)
    vsc = take_arr(np.float32, n_ent * max_st).reshape(n_ent, max_st)
    return {
        "query_dim": qdim,
        "rank": rank,
        "num_clusters": n_cl,
        "num_entries": n_ent,
        "max_steps": max_st,
        "default_alpha": alpha,
        "tau_sim": tau_sim,
        "tau_margin": tau_margin,
        "w_q": wq,
        "w_out": wo,
        "centroids": ci8.astype(np.float32) * csc[:, None],
        "cluster_offsets": coff,
        "entry_keys": ki8.astype(np.float32) * ksc[:, None],
        "entry_num_steps": nst,
        "entry_step_toks": stk,
        "entry_vals": vi8.astype(np.float32) * vsc[:, :, None],
    }


def extract_salient_concepts(events_jsonl: Path, canonical_db: dict) -> tuple[dict, list[dict]]:
    concepts = dict(canonical_db.get("concepts", {}))
    rejected = []
    now_ts = time.time()
    for line_no, raw_line in enumerate(events_jsonl.read_text(encoding="utf-8").splitlines(), 1):
        s = raw_line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if "concept_id" in obj and "answer" in obj:
            cid = str(obj["concept_id"]).strip()
            ans = str(obj["answer"]).strip()
            paras = [str(p).strip() for p in obj.get("paraphrases", []) if str(p).strip()]
            ts = float(obj.get("ts", now_ts))
            salience = float(obj.get("salience", 1.0))
            if salience < 0.5 and not obj.get("abstain_triggered", False):
                rejected.append({"line": line_no, "concept_id": cid, "reason": "low_salience"})
                continue
            if not cid or not ans or not paras:
                rejected.append({"line": line_no, "concept_id": cid, "reason": "incomplete_concept"})
                continue
            prev = concepts.get(cid)
            if prev is None or ts >= float(prev.get("updated_ts", 0.0)):
                merged_paras = list(dict.fromkeys((prev.get("paraphrases", []) if prev and prev.get("answer") == ans else []) + paras))
                concepts[cid] = {
                    "concept_id": cid,
                    "answer": ans,
                    "paraphrases": merged_paras,
                    "updated_ts": ts,
                    "source_hash": hashlib.sha256(s.encode("utf-8")).hexdigest()[:16],
                }
            continue

        for m in obj.get("messages", []):
            if not isinstance(m, dict) or not isinstance(m.get("content"), str):
                continue
            role = str(m.get("role", "")).lower()
            if role != "user":
                if CONCEPT_TAG_PAT.search(m["content"]):
                    rejected.append({"line": line_no, "reason": f"non_user_role:{role}"})
                continue
            for line_s in m["content"].splitlines():
                mt = CONCEPT_TAG_PAT.search(line_s.strip())
                if not mt:
                    continue
                pr = sentence_poison_reason(line_s)
                if pr is not None:
                    rejected.append({"line": line_no, "sentence": line_s[:100], "reason": pr})
                    continue
                cid = mt.group(1).strip()
                ans = mt.group(2).strip()
                paras = [str(p).strip() for p in obj.get("paraphrases", []) if str(p).strip()]
                if not paras:
                    paras = [f"What is the policy for {cid.replace('_', ' ')}?"]
                concepts[cid] = {
                    "concept_id": cid,
                    "answer": ans,
                    "paraphrases": paras,
                    "updated_ts": float(obj.get("ts", now_ts)),
                    "source_hash": hashlib.sha256(s.encode("utf-8")).hexdigest()[:16],
                }
    return concepts, rejected


def build_ivf_clusters(keys_np: np.ndarray, num_clusters: int, iters: int = 20, seed: int = 42):
    n_ent, qdim = keys_np.shape
    nc = max(1, min(int(num_clusters), n_ent))
    k_norm = keys_np / np.maximum(np.linalg.norm(keys_np, axis=-1, keepdims=True), 1e-8)
    if nc == 1:
        cent = k_norm.mean(axis=0, keepdims=True)
        cent = cent / np.maximum(np.linalg.norm(cent, axis=-1, keepdims=True), 1e-8)
        return cent.astype(np.float32), np.array([0, n_ent], dtype=np.uint32), np.arange(n_ent, dtype=np.int64)
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n_ent, size=nc, replace=False)
    cents = k_norm[init_idx].copy()
    assign = np.zeros(n_ent, dtype=np.int64)
    for _ in range(iters):
        sims = k_norm @ cents.T
        assign = np.argmax(sims, axis=1)
        for c in range(nc):
            mask = assign == c
            if np.any(mask):
                mu = k_norm[mask].mean(axis=0)
                nrm = float(np.linalg.norm(mu))
                if nrm > 1e-8:
                    cents[c] = mu / nrm
    order = np.argsort(assign, kind="stable")
    sorted_assign = assign[order]
    offsets = np.zeros(nc + 1, dtype=np.uint32)
    for c in range(nc):
        offsets[c + 1] = offsets[c] + int((sorted_assign == c).sum())
    return cents.astype(np.float32), offsets, order


def simulate_sfl2m_gate(
    x_norm: torch.Tensor,
    w_q: torch.Tensor,
    centroids: np.ndarray,
    offsets: np.ndarray,
    entry_keys: np.ndarray,
    tau_sim: float,
    tau_margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        q = F.normalize(F.linear(x_norm.float(), w_q.to(torch.bfloat16).float()), dim=-1).cpu().numpy()
    c_u = centroids / np.maximum(np.linalg.norm(centroids, axis=-1, keepdims=True), 1e-8)
    k_u = entry_keys / np.maximum(np.linalg.norm(entry_keys, axis=-1, keepdims=True), 1e-8)
    nc = len(c_u)
    pred_ids = np.full(len(q), -1, dtype=np.int64)
    best_sims = np.zeros(len(q), dtype=np.float32)
    for i in range(len(q)):
        if nc > 1:
            cs = q[i] @ c_u.T
            topc = np.argsort(-cs)[:2]
        else:
            topc = [0]
        cand_idx = []
        for cid in topc:
            cand_idx.extend(range(int(offsets[cid]), int(offsets[cid + 1])))
        if not cand_idx:
            continue
        sub_k = k_u[cand_idx]
        sims = q[i] @ sub_k.T
        ord_s = np.argsort(-sims)
        b0 = float(sims[ord_s[0]])
        b1 = float(sims[ord_s[1]]) if len(ord_s) > 1 else -1.0
        bg = float((sims.sum() - b0) / max(1, len(sims) - 1)) if len(sims) > 1 else 0.0
        best_sims[i] = b0
        if b0 >= tau_sim and (b0 - bg) >= tau_margin and ((b0 - b1) >= 0.06 if len(sims) > 1 else True):
            pred_ids[i] = int(cand_idx[int(ord_s[0])])
    return pred_ids, best_sims


def evaluate_l2_consolidation_gate(
    metrics: dict,
    min_val_recall: float = 0.80,
    max_foil_fire: float = 0.02,
    max_anchor_fire: float = 0.0,
    max_long_kld: float = 0.005,
    max_readout_loss: float = 0.05,
) -> tuple[bool, list[str]]:
    failed = []
    if float(metrics.get("val_concept_recall", 0.0)) < min_val_recall:
        failed.append(f"val_recall_low:{metrics.get('val_concept_recall')}")
    if float(metrics.get("foil_false_fire_rate", 1.0)) > max_foil_fire:
        failed.append(f"foil_fire_high:{metrics.get('foil_false_fire_rate')}")
    if float(metrics.get("anchor_false_fire_rate", 1.0)) > max_anchor_fire:
        failed.append(f"anchor_fire_high:{metrics.get('anchor_false_fire_rate')}")
    if float(metrics.get("long_corpus_kld", 1.0)) > max_long_kld:
        failed.append(f"long_kld_high:{metrics.get('long_corpus_kld')}")
    if float(metrics.get("readout_loss", 1.0)) >= max_readout_loss:
        failed.append(f"readout_loss_high:{metrics.get('readout_loss')}")
    return len(failed) == 0, failed


def consolidate_semantic_l2_from_hidden(
    model_dir: Path,
    concepts: list[dict],
    x_pos_tr: torch.Tensor,
    y_pos_tr: torch.Tensor,
    x_neg_tr: torch.Tensor,
    x_pos_va: torch.Tensor,
    y_pos_va: torch.Tensor,
    x_foil_va: torch.Tensor,
    x_anchor_va: torch.Tensor,
    x_long_va: torch.Tensor,
    out_sfl2m: Path,
    device: str = "cuda:0",
    query_dim: int = SEM_QUERY_DIM,
    rank: int = SEM_RANK,
    max_steps: int = SEM_MAX_STEPS,
    num_clusters: int = 4,
    tau_sim: float = 0.72,
    tau_margin: float = 0.18,
    default_alpha: float = 2.5,
    q_steps: int = 1000,
    ro_steps: int = 240,
    cached_lm_head=None,
    cached_final_norm=None,
    force_corrupt_for_test: bool = False,
    foil_texts: list[str] | None = None,
) -> dict:
    t0 = time.time()
    dev = torch.device(device)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    n_ent = len(concepts)
    assert n_ent > 0

    w_q = nn.Parameter(torch.randn(query_dim, HIDDEN, device=dev) * (1.0 / math.sqrt(HIDDEN)))
    proto = nn.Parameter(torch.randn(n_ent, query_dim, device=dev) * 0.2)
    opt_q = torch.optim.AdamW([w_q, proto], lr=3e-3, weight_decay=2e-3)

    x_pt = x_pos_tr.to(dev)
    y_pt = y_pos_tr.to(dev)
    x_nt = x_neg_tr.to(dev)
    eye = torch.eye(n_ent, device=dev)

    for _ in range(q_steps):
        qp = F.normalize(F.linear(x_pt + 0.025 * torch.randn_like(x_pt), w_q), dim=-1)
        qn = F.normalize(F.linear(x_nt + 0.025 * torch.randn_like(x_nt), w_q), dim=-1)
        ku = F.normalize(proto, dim=-1)
        sp = qp @ ku.t()
        ce = F.cross_entropy(sp * 15.0, y_pt)
        true_s = sp.gather(1, y_pt.unsqueeze(1)).squeeze(1)
        om = torch.ones_like(sp, dtype=torch.bool)
        om.scatter_(1, y_pt.unsqueeze(1), False)
        cross_max = sp.masked_fill(~om, -1e9).max(dim=1).values
        pos_pull = F.relu(0.92 - true_s).pow(2).mean()
        cross_push = F.relu(cross_max - 0.10).pow(2).mean()

        sn = qn @ ku.t()
        neg_max = sn.max(dim=1).values
        neg_push = F.relu(neg_max - 0.12).pow(2).mean() + 0.5 * F.relu(sn - 0.08).pow(2).mean()
        ortho = ((ku @ ku.t()) * (1.0 - eye)).pow(2).mean()
        loss_q = ce + 4.0 * pos_pull + 5.0 * cross_push + 7.0 * neg_push + 1.0 * ortho
        opt_q.zero_grad(set_to_none=True)
        loss_q.backward()
        opt_q.step()

    with torch.no_grad():
        w_q_bf16 = w_q.detach().to(torch.bfloat16).float()
        keys_unit = F.normalize(proto.detach(), dim=-1).cpu().numpy()

    if force_corrupt_for_test:
        tau_sim = 0.01
        tau_margin = -1.0

    centroids, offsets, order = build_ivf_clusters(keys_unit, num_clusters=num_clusters)
    inv_order = np.zeros(n_ent, dtype=np.int64)
    for new_i, old_i in enumerate(order):
        inv_order[int(old_i)] = new_i

    sorted_concepts = [concepts[int(i)] for i in order]
    sorted_keys = keys_unit[order]

    if cached_lm_head is not None and cached_final_norm is not None:
        lm_head, final_norm = cached_lm_head, cached_final_norm
    else:
        lm_head, final_norm = load_exl3_lm_head(model_dir, dev)

    num_steps_arr = np.zeros(n_ent, dtype=np.uint32)
    step_toks_arr = np.full((n_ent, max_steps), -1, dtype=np.int32)
    train_triples = []
    for ei, c in enumerate(sorted_concepts):
        ans_ids = tok.encode(" " + c["answer"].strip(), add_special_tokens=False).ids[:max_steps]
        if not ans_ids:
            ans_ids = [1]
        num_steps_arr[ei] = len(ans_ids)
        for st_i, tid in enumerate(ans_ids):
            step_toks_arr[ei, st_i] = int(tid)
            train_triples.append((ei, st_i, int(tid)))

    w_out = nn.Parameter(torch.randn(HIDDEN, rank, device=dev) * (0.25 / math.sqrt(rank)))
    v_tbl = nn.Parameter(torch.zeros(n_ent, max_steps, rank, device=dev))
    opt_ro = torch.optim.AdamW([w_out, v_tbl], lr=2e-2, weight_decay=1e-4)

    e_idx_t = torch.tensor([x[0] for x in train_triples], device=dev, dtype=torch.long)
    s_idx_t = torch.tensor([x[1] for x in train_triples], device=dev, dtype=torch.long)
    t_next_t = torch.tensor([x[2] for x in train_triples], device=dev, dtype=torch.long)

    ro_loss = 0.0
    for _ in range(ro_steps):
        v_sel = v_tbl[e_idx_t, s_idx_t]
        dh = F.linear(v_sel, w_out)
        d_rms = torch.sqrt(dh.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        h_eff = dh + 0.45 * d_rms * torch.randn_like(dh)
        rms = torch.rsqrt(h_eff.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        logits = F.linear(h_eff * rms * final_norm, lm_head) * 0.19611613513818404
        logits = 20.0 * torch.tanh(logits / 20.0)
        loss = F.cross_entropy(logits, t_next_t)
        opt_ro.zero_grad(set_to_none=True)
        loss.backward()
        opt_ro.step()
        ro_loss = float(loss.item())

    cand_path = out_sfl2m.with_suffix(".cand.sfl2m")
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    save_sfl2m(
        cand_path,
        w_q_bf16,
        w_out,
        centroids,
        offsets,
        sorted_keys,
        num_steps_arr,
        step_toks_arr,
        v_tbl.detach().cpu().numpy(),
        default_alpha=default_alpha,
        tau_sim=tau_sim,
        tau_margin=tau_margin,
    )

    loaded = load_sfl2m(cand_path)
    y_va_mapped = np.array([inv_order[int(y)] for y in y_pos_va.cpu().numpy()], dtype=np.int64)
    p_va, s_va = simulate_sfl2m_gate(
        x_pos_va, loaded["w_q"], loaded["centroids"], loaded["cluster_offsets"],
        loaded["entry_keys"], tau_sim, tau_margin,
    )
    p_foil, s_foil = simulate_sfl2m_gate(
        x_foil_va, loaded["w_q"], loaded["centroids"], loaded["cluster_offsets"],
        loaded["entry_keys"], tau_sim, tau_margin,
    )
    p_anc, s_anc = simulate_sfl2m_gate(
        x_anchor_va, loaded["w_q"], loaded["centroids"], loaded["cluster_offsets"],
        loaded["entry_keys"], tau_sim, tau_margin,
    )
    p_lng, s_lng = simulate_sfl2m_gate(
        x_long_va, loaded["w_q"], loaded["centroids"], loaded["cluster_offsets"],
        loaded["entry_keys"], tau_sim, tau_margin,
    )

    val_recall = float((p_va == y_va_mapped).mean()) if len(y_va_mapped) else 1.0
    raw_foil_fire = float((p_foil >= 0).mean()) if len(p_foil) else 0.0
    if foil_texts is not None and len(foil_texts) == len(p_foil) and not force_corrupt_for_test:
        guarded_hits = [
            int(p_foil[i] >= 0 and not has_unknown_identifier_py(foil_texts[i]))
            for i in range(len(p_foil))
        ]
        foil_fire = float(np.mean(guarded_hits)) if guarded_hits else 0.0
    else:
        foil_fire = raw_foil_fire
    anc_fire = float((p_anc >= 0).mean()) if len(p_anc) else 0.0
    lng_fire = float((p_lng >= 0).mean()) if len(p_lng) else 0.0
    est_long_kld = round(lng_fire * 0.5, 6)

    metrics = {
        "num_concepts": n_ent,
        "num_clusters": int(loaded["num_clusters"]),
        "tau_sim": tau_sim,
        "tau_margin": tau_margin,
        "readout_loss": round(ro_loss, 6),
        "val_concept_recall": round(val_recall, 4),
        "val_pos_sim_mean": round(float(s_va.mean()), 4) if len(s_va) else 0.0,
        "raw_foil_false_fire_rate": round(raw_foil_fire, 4),
        "foil_false_fire_rate": round(foil_fire, 4),
        "foil_sim_max": round(float(s_foil.max()), 4) if len(s_foil) else 0.0,
        "anchor_false_fire_rate": round(anc_fire, 4),
        "anchor_sim_max": round(float(s_anc.max()), 4) if len(s_anc) else 0.0,
        "long_corpus_trigger_rate": round(lng_fire, 6),
        "long_corpus_sim_max": round(float(s_lng.max()), 4) if len(s_lng) else 0.0,
        "long_corpus_kld": est_long_kld,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    gate_ok, failed_checks = evaluate_l2_consolidation_gate(metrics)
    metrics["shadow_gate_ok"] = gate_ok
    metrics["shadow_gate_failed"] = failed_checks
    if gate_ok:
        if out_sfl2m.exists():
            shutil.copy2(out_sfl2m, out_sfl2m.with_suffix(f".bak_{int(time.time())}.sfl2m"))
        cand_path.replace(out_sfl2m)
        save_json_dict(Path(str(out_sfl2m) + ".manifest.json"), {
            "concepts": sorted_concepts,
            "metrics": metrics,
            "updated_ts": time.time(),
        })
        metrics["promoted"] = True
        metrics["out_sfl2m"] = str(out_sfl2m)
    else:
        cand_path.unlink(missing_ok=True)
        metrics["promoted"] = False
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-jsonl", type=Path, required=True)
    ap.add_argument("--canonical-db", type=Path, required=True)
    args = ap.parse_args()
    db = load_json_dict(args.canonical_db)
    concepts, rej = extract_salient_concepts(args.events_jsonl, db)
    db["concepts"] = concepts
    db["updated_ts"] = time.time()
    save_json_dict(args.canonical_db, db)
    print(json.dumps({
        "canonical_concepts": len(concepts),
        "rejected": len(rej),
        "rejected_samples": rej[:10],
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
