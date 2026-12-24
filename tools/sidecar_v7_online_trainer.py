import argparse
import concurrent.futures
import hashlib
import json
import os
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sidecar_v7_sleep_lora import (
    extract_sleep_rules,
    load_json_dict,
    run_full_sleep_cycle,
    save_json_dict,
)
from sidecar_v7_shallow_ple_train import (
    load_hot_chunks_from_sfkvbank,
)

QSA_MAGIC_V2 = b"SFQSA002"
QSA_LAYERS = 13
QSA_HIDDEN = 6656
QSA_Q_HEADS = 4
QSA_HEAD_DIM = 128
TEACHER_DTYPE = np.dtype([
    ("pos", "<u4"),
    ("far_mass", "<f4"),
    ("top_ids", "<u2", 128),
    ("top_scores", "<f4", 128),
])


def get_json(url: str, timeout: float = 10.0) -> dict | None:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def post_json(url: str, payload: dict, timeout: float = 30.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_sfqsa_v2(path: Path) -> dict:
    raw = path.read_bytes()
    hdr_bytes = raw[:64]
    magic = hdr_bytes[:8]
    if magic != QSA_MAGIC_V2 or len(hdr_bytes) != 64:
        raise ValueError(f"unsupported sfqsa magic: {magic!r}")
    off = 64
    wq_rows = QSA_Q_HEADS * QSA_HEAD_DIM
    wk_rows = QSA_HEAD_DIM
    w_q = np.empty((QSA_LAYERS, wq_rows, QSA_HIDDEN), dtype=np.float32)
    w_k = np.empty((QSA_LAYERS, wk_rows, QSA_HIDDEN), dtype=np.float32)
    q_ln = np.empty((QSA_LAYERS, QSA_HEAD_DIM), dtype=np.float32)
    k_ln = np.empty((QSA_LAYERS, QSA_HEAD_DIM), dtype=np.float32)
    h_sc = np.empty((QSA_LAYERS, QSA_Q_HEADS), dtype=np.float32)
    h_bi = np.empty((QSA_LAYERS, QSA_Q_HEADS), dtype=np.float32)
    for g in range(QSA_LAYERS):
        wqi = np.frombuffer(raw, dtype=np.int8, count=wq_rows * QSA_HIDDEN, offset=off).reshape(wq_rows, QSA_HIDDEN)
        off += wqi.nbytes
        wqs = np.frombuffer(raw, dtype=np.float32, count=wq_rows, offset=off)
        off += wqs.nbytes
        w_q[g] = wqi.astype(np.float32) * wqs[:, None]
        wki = np.frombuffer(raw, dtype=np.int8, count=wk_rows * QSA_HIDDEN, offset=off).reshape(wk_rows, QSA_HIDDEN)
        off += wki.nbytes
        wks = np.frombuffer(raw, dtype=np.float32, count=wk_rows, offset=off)
        off += wks.nbytes
        w_k[g] = wki.astype(np.float32) * wks[:, None]
        ql = np.frombuffer(raw, dtype=np.float32, count=QSA_HEAD_DIM, offset=off)
        off += ql.nbytes
        q_ln[g] = ql
        kl = np.frombuffer(raw, dtype=np.float32, count=QSA_HEAD_DIM, offset=off)
        off += kl.nbytes
        k_ln[g] = kl
        hs = np.frombuffer(raw, dtype=np.float32, count=QSA_Q_HEADS, offset=off)
        off += hs.nbytes
        h_sc[g] = hs
        hb = np.frombuffer(raw, dtype=np.float32, count=QSA_Q_HEADS, offset=off)
        off += hb.nbytes
        h_bi[g] = hb
    return {
        "hdr_bytes": hdr_bytes,
        "w_q": w_q,
        "w_k": w_k,
        "q_ln": q_ln,
        "k_ln": k_ln,
        "head_scale": h_sc,
        "head_bias": h_bi,
    }


def save_sfqsa_v2(path: Path, state: dict) -> None:
    wq = state["w_q"].astype(np.float32)
    wk = state["w_k"].astype(np.float32)
    tmp = path.with_suffix(".sfqsa.tmp")
    with tmp.open("wb") as f:
        f.write(state["hdr_bytes"])
        for g in range(QSA_LAYERS):
            wq_sc = np.maximum(np.abs(wq[g]).max(axis=-1) / 127.0, 1e-8).astype(np.float32)
            wq_i8 = np.clip(np.rint(wq[g] / wq_sc[:, None]), -127, 127).astype(np.int8)
            wk_sc = np.maximum(np.abs(wk[g]).max(axis=-1) / 127.0, 1e-8).astype(np.float32)
            wk_i8 = np.clip(np.rint(wk[g] / wk_sc[:, None]), -127, 127).astype(np.int8)
            f.write(wq_i8.tobytes())
            f.write(wq_sc.tobytes())
            f.write(wk_i8.tobytes())
            f.write(wk_sc.tobytes())
            f.write(state["q_ln"][g].astype(np.float32).tobytes())
            f.write(state["k_ln"][g].astype(np.float32).tobytes())
            f.write(state["head_scale"][g].astype(np.float32).tobytes())
            f.write(state["head_bias"][g].astype(np.float32).tobytes())
    tmp.replace(path)


def rmsnorm_t(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w


def score_qsa_layer(
    wq: torch.Tensor,
    wk: torch.Tensor,
    q_ln: torch.Tensor,
    k_ln: torch.Tensor,
    h_sc: torch.Tensor,
    h_bi: torch.Tensor,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    use_leaky: bool = False,
) -> torch.Tensor:
    q = F.linear(q_in, wq).view(-1, QSA_Q_HEADS, QSA_HEAD_DIM)
    k = F.linear(k_in, wk)
    q = rmsnorm_t(q, q_ln)
    k = rmsnorm_t(k, k_ln)
    dots = torch.einsum("qhd,bd->qhb", q, k) * (1.0 / (QSA_HEAD_DIM ** 0.5))
    shifted = dots - h_bi.view(1, QSA_Q_HEADS, 1)
    act = F.leaky_relu(shifted, 0.05) if use_leaky else F.relu(shifted)
    return (act * h_sc.clamp_min(1e-4).view(1, QSA_Q_HEADS, 1)).sum(dim=1)


def discover_qsa_seq_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    out = []
    for pat in ("seq_*", "gpu*/seq_*"):
        for p in sorted(root.glob(pat)):
            if (p / "teacher_g00.bin").exists():
                out.append(p)
    return out


def load_teacher_seq_layer(seq_dir: Path, g: int, dev: torch.device) -> dict | None:
    p_hi = seq_dir / f"hbar_g{g:02d}.i8"
    p_hs = seq_dir / f"hbar_g{g:02d}.sc"
    p_qi = seq_dir / f"hq_g{g:02d}.i8"
    p_qs = seq_dir / f"hq_g{g:02d}.sc"
    p_tc = seq_dir / f"teacher_g{g:02d}.bin"
    if not (p_hi.exists() and p_hs.exists() and p_qi.exists() and p_qs.exists() and p_tc.exists()):
        return None
    hbar_sc = np.fromfile(p_hs, dtype=np.float32)
    hq_sc = np.fromfile(p_qs, dtype=np.float32)
    recs = np.fromfile(p_tc, dtype=TEACHER_DTYPE)
    nb = len(hbar_sc)
    nq = len(hq_sc)
    if nb == 0 or nq == 0 or len(recs) != nq:
        return None
    hbar_i8 = np.fromfile(p_hi, dtype=np.int8).reshape(nb, QSA_HIDDEN)
    hq_i8 = np.fromfile(p_qi, dtype=np.int8).reshape(nq, QSA_HIDDEN)
    k = torch.from_numpy(hbar_i8).to(dev, dtype=torch.float32) * torch.from_numpy(hbar_sc).to(dev).unsqueeze(1)
    q = torch.from_numpy(hq_i8).to(dev, dtype=torch.float32) * torch.from_numpy(hq_sc).to(dev).unsqueeze(1)
    return {"q": q, "k": k, "recs": recs}


def eval_qsa_recall(
    wq: torch.Tensor,
    wk: torch.Tensor,
    q_ln: torch.Tensor,
    k_ln: torch.Tensor,
    h_sc: torch.Tensor,
    h_bi: torch.Tensor,
    samples: list[dict],
    sink_blocks: int = 16,
    local_blocks: int = 128,
    budget_blocks: int = 512,
) -> float:
    recs_out = []
    with torch.no_grad():
        for sp in samples:
            scores = score_qsa_layer(wq, wk, q_ln, k_ln, h_sc, h_bi, sp["q"], sp["k"], use_leaky=False)
            recs = sp["recs"]
            nb = sp["k"].shape[0]
            for qi in range(len(recs)):
                cur_b = (int(recs["pos"][qi]) + 1) // 4
                far_end = min(nb, max(0, cur_b - local_blocks))
                if far_end <= sink_blocks + 4 or float(recs["far_mass"][qi]) <= 1e-6:
                    continue
                t_ids = recs["top_ids"][qi]
                t_scs = recs["top_scores"][qi]
                valid = (t_ids >= sink_blocks) & (t_ids < far_end) & (t_scs > 0.0)
                if not np.any(valid):
                    continue
                t_ids_v = t_ids[valid]
                t_scs_v = t_scs[valid]
                denom = float(t_scs_v.sum())
                if denom <= 1e-8:
                    continue
                sc_far = scores[qi, sink_blocks:far_end]
                if sc_far.shape[0] <= budget_blocks:
                    recs_out.append(1.0)
                else:
                    topi = torch.topk(sc_far, budget_blocks).indices.cpu().numpy() + sink_blocks
                    sel_set = set(topi.tolist())
                    hit = sum(float(s) for bid, s in zip(t_ids_v, t_scs_v) if int(bid) in sel_set)
                    recs_out.append(hit / denom)
    return float(np.mean(recs_out)) if recs_out else 0.0


def qsa_kl_loss_seq(
    scores: torch.Tensor,
    recs: np.ndarray,
    dev: torch.device,
    sink_blocks: int = 16,
    local_blocks: int = 128,
) -> torch.Tensor | None:
    nb = scores.shape[1]
    losses = []
    for qi in range(0, len(recs), 4):
        cur_b = (int(recs["pos"][qi]) + 1) // 4
        far_end = min(nb, max(0, cur_b - local_blocks))
        if far_end <= sink_blocks + 4 or float(recs["far_mass"][qi]) <= 1e-6:
            continue
        t_ids = recs["top_ids"][qi]
        t_scs = recs["top_scores"][qi]
        valid = (t_ids >= sink_blocks) & (t_ids < far_end) & (t_scs > 0.0)
        if not np.any(valid):
            continue
        t_ids_v = torch.from_numpy(t_ids[valid].astype(np.int64) - sink_blocks).to(dev)
        t_p = torch.from_numpy(t_scs[valid].astype(np.float32)).to(dev)
        t_p = t_p / t_p.sum().clamp_min(1e-8)
        logp = F.log_softmax(scores[qi, sink_blocks:far_end], dim=-1)
        losses.append(-(t_p * logp[t_ids_v]).sum())
    if not losses:
        return None
    return torch.stack(losses).mean()


def online_qsa_self_heal(
    qsa_path: Path,
    online_teacher_dir: Path,
    anchor_val_dir: Path | None,
    work_dir: Path,
    device: str,
    steps: int = 30,
    lr: float = 2e-4,
    layers: list[int] | None = None,
) -> dict:
    t0 = time.time()
    dev = torch.device(device)
    state = load_sfqsa_v2(qsa_path)
    online_seq_dirs = discover_qsa_seq_dirs(online_teacher_dir)
    if not online_seq_dirs:
        return {"updated": False, "reason": "no_online_teachers"}
    val_seq_dirs = discover_qsa_seq_dirs(anchor_val_dir) if anchor_val_dir is not None else []
    target_layers = layers if layers is not None else list(range(QSA_LAYERS))

    improved_layers = []
    report_layers = {}
    for gl in target_layers:
        on_samples = [s for p in online_seq_dirs[-4:] if (s := load_teacher_seq_layer(p, gl, dev)) is not None]
        if not on_samples:
            continue
        val_samples = [s for p in val_seq_dirs[:3] if (s := load_teacher_seq_layer(p, gl, dev)) is not None]

        wq = nn.Parameter(torch.from_numpy(state["w_q"][gl]).to(dev))
        wk = nn.Parameter(torch.from_numpy(state["w_k"][gl]).to(dev))
        q_ln = nn.Parameter(torch.from_numpy(state["q_ln"][gl]).to(dev))
        k_ln = nn.Parameter(torch.from_numpy(state["k_ln"][gl]).to(dev))
        h_sc = nn.Parameter(torch.from_numpy(state["head_scale"][gl]).to(dev))
        h_bi = nn.Parameter(torch.from_numpy(state["head_bias"][gl]).to(dev))

        pre_on = eval_qsa_recall(wq, wk, q_ln, k_ln, h_sc, h_bi, on_samples)
        pre_val = eval_qsa_recall(wq, wk, q_ln, k_ln, h_sc, h_bi, val_samples) if val_samples else pre_on

        opt = torch.optim.AdamW([wq, wk, q_ln, k_ln, h_sc, h_bi], lr=lr, weight_decay=1e-4)
        mix = on_samples + val_samples[:2]
        for st_i in range(steps):
            use_l = st_i < (steps // 2)
            l_terms = []
            for sp in mix:
                sc = score_qsa_layer(wq, wk, q_ln, k_ln, h_sc, h_bi, sp["q"], sp["k"], use_leaky=use_l)
                lv = qsa_kl_loss_seq(sc, sp["recs"], dev)
                if lv is not None:
                    l_terms.append(lv)
            if not l_terms:
                break
            loss = torch.stack(l_terms).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([wq, wk, q_ln, k_ln, h_sc, h_bi], 1.0)
            opt.step()

        post_on = eval_qsa_recall(wq, wk, q_ln, k_ln, h_sc, h_bi, on_samples)
        post_val = eval_qsa_recall(wq, wk, q_ln, k_ln, h_sc, h_bi, val_samples) if val_samples else post_on
        gate_ok = (post_on >= pre_on) and (post_val >= pre_val - 0.003)
        report_layers[f"g{gl:02d}"] = {
            "pre_online": round(pre_on * 100.0, 2),
            "post_online": round(post_on * 100.0, 2),
            "pre_val": round(pre_val * 100.0, 2),
            "post_val": round(post_val * 100.0, 2),
            "gate_ok": gate_ok,
        }
        if gate_ok:
            state["w_q"][gl] = wq.detach().cpu().numpy()
            state["w_k"][gl] = wk.detach().cpu().numpy()
            state["q_ln"][gl] = q_ln.detach().cpu().numpy()
            state["k_ln"][gl] = k_ln.detach().cpu().numpy()
            state["head_scale"][gl] = h_sc.detach().clamp_min(1e-4).cpu().numpy()
            state["head_bias"][gl] = h_bi.detach().cpu().numpy()
            improved_layers.append(gl)

    if not improved_layers:
        return {
            "updated": False,
            "reason": "shadow_gate_rejected",
            "layers": report_layers,
            "elapsed_sec": round(time.time() - t0, 1),
        }

    work_dir.mkdir(parents=True, exist_ok=True)
    backup = work_dir / f"{qsa_path.stem}.bak_{int(time.time())}.sfqsa"
    shutil.copy2(qsa_path, backup)
    out_qsa = work_dir / "active_online.sfqsa"
    save_sfqsa_v2(out_qsa, state)
    return {
        "updated": True,
        "improved_layers": improved_layers,
        "layers": report_layers,
        "out_qsa": str(out_qsa),
        "backup": str(backup),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def run_cycle(args, fast_dev: str, heavy_dev: str | None, lm_cache: dict) -> dict:
    tel_dir = args.telemetry_dir
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "topology": "2:2_parallel" if heavy_dev is not None else "1:1_timesliced",
        "fast_dev": fast_dev,
        "heavy_dev": heavy_dev or fast_dev,
        "qsa": None,
        "sleep_rules": None,
        "kv_bank_hot": None,
        "deep_sleep": None,
        "reload": None,
    }

    def do_qsa():
        qsa_dir = tel_dir / "qsa_teachers"
        if args.base_sfqsa is None or not qsa_dir.exists():
            return {"updated": False, "reason": "no_qsa_input"}
        active_qsa = work_dir / "active_online.sfqsa"
        src_qsa = active_qsa if active_qsa.exists() else args.base_sfqsa
        target_dev = heavy_dev if heavy_dev is not None else fast_dev
        return online_qsa_self_heal(
            src_qsa,
            qsa_dir,
            args.qsa_anchor_val_dir,
            work_dir,
            device=target_dev,
            steps=args.qsa_steps,
            layers=[int(x) for x in args.qsa_layers.split(",") if x.strip()] if args.qsa_layers else None,
        )

    def do_sleep_rules():
        log_file = tel_dir / "dialog_events.jsonl"
        if not log_file.exists():
            return {"updated": False, "reason": "no_dialog_events"}
        rdb_path = work_dir / "canonical_rules.json"
        rdb = load_json_dict(rdb_path)
        prev_r = dict(rdb.get("rules", {}))
        rules, r_rej = extract_sleep_rules(log_file, rdb)
        r_changed = (rules != prev_r)
        if r_changed:
            rdb["rules"] = rules
            rdb["updated_ts"] = time.time()
            save_json_dict(rdb_path, rdb)
        return {
            "updated": r_changed,
            "canonical_rules": len(rules),
            "rejected": len(r_rej),
            "canonical_rules_db": str(rdb_path),
        }

    def query_server_idle() -> tuple[float, int]:
        if not args.server_url:
            return 0.0, 0
        base_url = args.server_url.rstrip("/")
        st = get_json(base_url + "/v1/sidecar_v7/status", timeout=10.0)
        if isinstance(st, dict) and st.get("ok"):
            status_body = st.get("status", {})
            return float(status_body.get("idle_sec", 0.0)), int(status_body.get("inflight_requests", 0))
        return 0.0, 0

    def do_deep_sleep(idle_sec: float, inflight: int) -> dict | None:
        if not getattr(args, "sleep_deep", True):
            return {"ran": False, "reason": "disabled"}
        trigger_file = work_dir / "sleep_now.trigger"
        manual_trigger = trigger_file.is_file() or bool(getattr(args, "sleep_now", False))
        state_path = work_dir / "sleep_state.json"
        sleep_state = load_json_dict(state_path)

        r_db = load_json_dict(work_dir / "canonical_rules.json").get("rules", {})
        if not r_db:
            if manual_trigger and trigger_file.is_file():
                trigger_file.unlink(missing_ok=True)
            return {"ran": False, "reason": "no_rules"}

        sleep_fp = hashlib.sha256(
            json.dumps({"r": r_db}, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        last_fp = str(sleep_state.get("last_sleep_fp", ""))
        last_ts = float(sleep_state.get("last_sleep_ts", 0.0))
        idle_th = float(getattr(args, "sleep_idle_sec", 300.0))
        interval_th = float(getattr(args, "sleep_interval_sec", 3600.0))
        now_ts = time.time()

        trigger_reason = None
        if manual_trigger:
            trigger_reason = "manual"
        elif sleep_fp != last_fp and str(heavy_dev or fast_dev).startswith("cuda"):
            if inflight == 0 and idle_sec >= idle_th:
                trigger_reason = "idle"
            elif last_ts > 0.0 and (now_ts - last_ts) >= interval_th:
                trigger_reason = "interval"
            elif last_ts == 0.0 and not args.server_url and bool(getattr(args, "once", False)):
                trigger_reason = "once"

        if trigger_reason is None:
            return {"ran": False, "reason": "waiting_for_sleep_window", "idle_sec": round(idle_sec, 1)}

        target_dev = heavy_dev if heavy_dev is not None else fast_dev
        if not (args.model_dir / "model.safetensors.index.json").is_file():
            if trigger_file.is_file():
                trigger_file.unlink(missing_ok=True)
            return {"ran": False, "reason": "model_weights_missing"}

        if trigger_file.is_file():
            trigger_file.unlink(missing_ok=True)

        res = run_full_sleep_cycle(
            model_dir=args.model_dir,
            work_dir=work_dir,
            rules_dict=r_db,
            device=target_dev,
            lora_steps=int(getattr(args, "sleep_lora_steps", 80)),
            lora_rank=int(getattr(args, "sleep_lora_rank", 16)),
            lora_scale=float(getattr(args, "sleep_lora_scale", 0.25)),
            base_sflr=getattr(args, "base_sleep_lora", None),
        )
        res["trigger_reason"] = trigger_reason
        sleep_state["last_sleep_ts"] = time.time()
        sleep_state["last_sleep_iso"] = time.strftime("%Y-%m-%d %H:%M:%S")
        sleep_state["last_sleep_fp"] = sleep_fp
        sleep_state["last_trigger_reason"] = trigger_reason
        sleep_state["canonical_rules"] = len(r_db)
        sleep_state["sleep_cycles"] = int(sleep_state.get("sleep_cycles", 0)) + 1
        sleep_state["last_sleep_lora"] = res.get("sleep_lora")
        save_json_dict(state_path, sleep_state)
        return res

    def do_kv_bank_hot_extract():
        kv_bank_path = getattr(args, "kv_bank", None)
        min_hits = int(getattr(args, "kv_bank_hot_min_hits", 2))
        max_chunks = int(getattr(args, "kv_bank_hot_max_chunks", 64))
        hot = []
        if args.server_url:
            res = get_json(
                f"{args.server_url.rstrip('/')}/v1/kv_bank/hot?min_hits={min_hits}&max_chunks={max_chunks}",
                timeout=10.0,
            )
            if isinstance(res, dict) and res.get("ok") and isinstance(res.get("hot_chunks"), list):
                hot = res["hot_chunks"]
        if not hot and kv_bank_path is not None:
            hot = load_hot_chunks_from_sfkvbank(Path(kv_bank_path), min_hits=min_hits, max_chunks=max_chunks)
        if not hot:
            return {"extracted": 0, "out_jsonl": None}
        out_jsonl = work_dir / "kv_bank_hot_for_shallow_ple.jsonl"
        tmp = work_dir / "kv_bank_hot_for_shallow_ple.jsonl.tmp"
        with tmp.open("w", encoding="utf-8") as fh:
            for item in hot:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        tmp.replace(out_jsonl)
        return {"extracted": len(hot), "out_jsonl": str(out_jsonl)}

    summary["qsa"] = do_qsa()
    summary["sleep_rules"] = do_sleep_rules()
    summary["kv_bank_hot"] = do_kv_bank_hot_extract()
    idle_sec, inflight = query_server_idle()
    summary["deep_sleep"] = do_deep_sleep(idle_sec, inflight)

    reload_payload = {}
    if summary["qsa"] and summary["qsa"].get("updated"):
        reload_payload["qsa_path"] = summary["qsa"]["out_qsa"]
        reload_payload["qsa_enabled"] = True
    ds = summary["deep_sleep"] or {}
    slora = ds.get("sleep_lora") or {}
    if slora.get("promoted") and slora.get("out_sflr"):
        reload_payload["sleep_lora_path"] = slora["out_sflr"]
        reload_payload["sleep_lora_scale"] = float(slora.get("scale", getattr(args, "sleep_lora_scale", 0.25)))
    if reload_payload and args.server_url:
        reload_url = args.server_url.rstrip("/") + "/v1/sidecar_v7/reload"
        summary["reload"] = post_json(reload_url, reload_payload)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--telemetry-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--train-gpus", type=str, default="1")
    ap.add_argument("--server-url", type=str, default="")
    ap.add_argument("--base-sfqsa", type=Path, default=None)
    ap.add_argument("--qsa-anchor-val-dir", type=Path, default=None)
    ap.add_argument("--sleep-deep", action="store_true", default=True)
    ap.add_argument("--no-sleep-deep", dest="sleep_deep", action="store_false")
    ap.add_argument("--sleep-idle-sec", type=float, default=300.0)
    ap.add_argument("--sleep-interval-sec", type=float, default=3600.0)
    ap.add_argument("--sleep-now", action="store_true", default=False)
    ap.add_argument("--sleep-lora-steps", type=int, default=80)
    ap.add_argument("--sleep-lora-rank", type=int, default=16)
    ap.add_argument("--sleep-lora-scale", type=float, default=0.25)
    ap.add_argument("--base-sleep-lora", type=Path, default=None)
    ap.add_argument("--kv-bank", type=Path, default=None)
    ap.add_argument("--kv-bank-hot-min-hits", type=int, default=2)
    ap.add_argument("--kv-bank-hot-max-chunks", type=int, default=64)
    ap.add_argument("--qsa-steps", type=int, default=40)
    ap.add_argument("--qsa-layers", type=str, default="")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--poll-sec", type=float, default=30.0)
    args = ap.parse_args()

    gpu_list = [int(g.strip()) for g in args.train_gpus.split(",") if g.strip()]
    if not gpu_list:
        raise ValueError("--train-gpus must specify at least one GPU index")
    fast_dev = f"cuda:{gpu_list[0]}"
    heavy_dev = f"cuda:{gpu_list[1]}" if len(gpu_list) >= 2 else None

    lm_cache = {}
    while True:
        res = run_cycle(args, fast_dev, heavy_dev, lm_cache)
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        if args.once:
            break
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
