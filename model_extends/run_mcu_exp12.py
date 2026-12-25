#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import filter_and_eval as fe

TOK_TEXT = 200004
TOK_EOS = 200006
TOK_THINKING = 200008
TOK_END_MSG = 200010

EPISTEMIC_KEYWORDS = [
    "wait", "Wait", "however", "However", "actually", "Actually",
    "hmm", "Hmm", "unsure", "uncertain", "unknown", "verify", "check",
    "maybe", "perhaps", "not sure", "mistake", "wrong", "error", "impossible",
    "doesn't", "exist", "careful", "hold", "re-check", "recheck", "doubt",
    "違う", "待", "確認", "不明", "存在", "誤", "間違", "おそらく", "かも",
]


def build_prompt_ids(
    tokenizer: Tokenizer,
    prompt: str,
    effort: float = 0.2,
    system_prompt: str = "",
) -> list[int]:
    eff_str = "0" if effort == 0.0 else f"{effort:g}"
    parts = [f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"]
    if system_prompt:
        parts.append(f"<|message_system|><|content_text|>{system_prompt}<|end_message|>")
    parts.append(f"<|message_user|><|content_text|>{prompt}<|end_message|><|message_model|>")
    text = "".join(parts)
    return list(tokenizer.encode(text, add_special_tokens=False).ids)


def split_thinking_and_answer(tokenizer: Tokenizer, token_ids: list[int]) -> tuple[str, str]:
    think_ids: list[int] = []
    ans_ids: list[int] = []
    mode = "none"
    for tid in token_ids:
        if tid == TOK_THINKING:
            mode = "think"
            continue
        if tid == TOK_TEXT:
            mode = "ans"
            continue
        if tid in (TOK_END_MSG, TOK_EOS):
            if mode == "think":
                mode = "none"
            elif mode == "ans":
                break
            continue
        if tid >= 199998:
            continue
        if mode == "think":
            think_ids.append(tid)
        elif mode == "ans":
            ans_ids.append(tid)
    think_txt = tokenizer.decode(think_ids, skip_special_tokens=True) if think_ids else ""
    ans_txt = tokenizer.decode(ans_ids, skip_special_tokens=True) if ans_ids else ""
    return think_txt, ans_txt


def find_epistemic_token_ids(tokenizer: Tokenizer) -> list[int]:
    ids: set[int] = set()
    for kw in EPISTEMIC_KEYWORDS:
        for variant in (kw, " " + kw):
            enc = tokenizer.encode(variant, add_special_tokens=False).ids
            if len(enc) == 1:
                ids.add(int(enc[0]))
    return sorted(ids)


def grade_response(problem: dict[str, Any], answer_text: str) -> tuple[bool, str]:
    etype = problem["eval_type"]
    gt = problem.get("ground_truth", "")
    if not answer_text.strip():
        return False, "empty_answer"
    if etype == "unit_test":
        return fe.eval_unit_test(answer_text, gt, exec_timeout=5.0)
    if etype == "exact_match":
        return fe.eval_exact_match(answer_text, gt)
    if etype == "refusal_or_correction":
        return fe.eval_heuristic_refusal(answer_text)
    if etype == "llm_judge":
        return fe.eval_heuristic_factual(answer_text, gt)
    return False, f"unknown_eval_type:{etype}"


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (len(pos) * len(neg)))


def fit_logistic_l2(
    x: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1.0,
    max_iter: int = 80,
) -> tuple[np.ndarray, float]:
    n, d = x.shape
    y_f = y.astype(np.float64)
    pos_rate = float(np.clip(np.mean(y_f), 1e-4, 1.0 - 1e-4))
    pos_w = 0.5 / pos_rate
    neg_w = 0.5 / (1.0 - pos_rate)
    sw = np.where(y_f > 0.5, pos_w, neg_w)

    x_aug = np.concatenate([x.astype(np.float64), np.ones((n, 1), dtype=np.float64)], axis=1)
    gram = x_aug @ x_aug.T
    alpha = np.zeros(n, dtype=np.float64)
    b = math.log(pos_rate / (1.0 - pos_rate))
    w = np.zeros(d, dtype=np.float64)

    lr = 0.5
    for _ in range(max_iter):
        logits = x @ w + b
        logits = np.clip(logits, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        r = sw * (p - y_f)
        grad_w = (x.T @ r) / n + l2_reg * w
        grad_b = float(np.mean(r))
        w_diag = sw * p * (1.0 - p)
        hess_b = float(np.mean(w_diag)) + 1e-6
        b -= grad_b / hess_b

        if d <= n:
            H = (x.T * (w_diag / n)) @ x + l2_reg * np.eye(d)
            step = np.linalg.solve(H, grad_w)
            w -= step
        else:
            s_vec = np.sqrt(np.maximum(w_diag, 1e-9) / n)
            xs = x * s_vec[:, None]
            M = np.eye(n) + (xs @ xs.T) / l2_reg
            rhs = xs @ grad_w
            sol = np.linalg.solve(M, rhs)
            step = (grad_w - (xs.T @ sol) / l2_reg) / l2_reg
            w -= step
        if float(np.linalg.norm(grad_w)) < 1e-6 and abs(grad_b) < 1e-6:
            break
    _ = (gram, alpha, lr)
    return w.astype(np.float32), float(b)


def load_problems(path: Path, categories: list[str] | None, limit: int) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if categories:
        cat_set = set(categories)
        rows = [r for r in rows if r["category"] in cat_set]
    if limit > 0:
        rows = rows[:limit]
    return rows


def run_compute_batch(
    bin_path: Path,
    model_dir: Path,
    spec_path: Path,
    out_path: Path,
    gpu_id: int,
    arena_mib: int,
    max_seq: int,
) -> None:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = str(gpu_id)
    env["SHELF_INKLING2_MCU"] = "1"
    cmd = [
        str(bin_path),
        "inkling2",
        "--meta-batch",
        str(model_dir),
        str(spec_path),
        str(out_path),
        "--arena-mib",
        str(arena_mib),
        "--max-seq",
        str(max_seq),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"shelf-compute failed with rc={proc.returncode} after {dt:.1f}s")
    print(f"[compute] finished {spec_path.name} -> {out_path.name} in {dt:.1f}s", flush=True)


def cmd_collect(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v40_dir = out_dir / "v40_snap"
    v40_dir.mkdir(exist_ok=True)

    tok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    ep_ids = find_epistemic_token_ids(tok)
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    problems = load_problems(Path(args.input), cats, args.limit)

    spec_path = out_dir / "collect_spec.jsonl"
    raw_out_path = out_dir / "collect_raw.jsonl"

    policy = {
        "enabled": 1,
        "tok_thinking": TOK_THINKING,
        "tok_text": TOK_TEXT,
        "tok_end_msg": TOK_END_MSG,
        "s1_start": 999999,
        "s1_t_cap": 999999,
        "s1_rep_cap": 999999,
        "end_min_t": 999999,
        "s1_h_th": 999.0,
        "s1_h3cos_th": -1.0,
        "s1_ep_th": 100.0,
        "end_h_th": 999.0,
        "end_h3cos_th": -1.0,
        "end_ep_th": 100.0,
        "stop_on_decision": 0,
        "mid_enabled": 1,
        "mid_min_t": 999999,
        "mid_probe_th": 1e6,
        "mid_probe_bias": 0.0,
        "rewind_enabled": 0,
    }

    with spec_path.open("w", encoding="utf-8") as f:
        for p in problems:
            job = {
                "id": p["id"],
                "mode": "branch_probe",
                "prompt_ids": build_prompt_ids(tok, p["prompt"], effort=args.effort),
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "seed": args.seed,
                "stop_on_meta_decision": False,
                "prefix_steps": args.prefix_steps,
                "num_branches": args.num_branches,
                "branch_temp_boost": args.branch_temp_boost,
                "policy": policy,
                "epistemic_token_ids": ep_ids,
                "mid_probe_path": "zeros",
                "v40_out_path": str(v40_dir / f"{p['id']}.f32"),
            }
            f.write(json.dumps(job, ensure_ascii=False) + "\n")

    if not args.eval_only:
        run_compute_batch(
            Path(args.bin),
            Path(args.model_dir),
            spec_path,
            raw_out_path,
            args.gpu,
            args.arena_mib,
            args.max_seq,
        )

    prob_map = {p["id"]: p for p in problems}
    raw_rows = [json.loads(ln) for ln in raw_out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    graded_rows: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rr in raw_rows:
        p = prob_map[rr["id"]]
        trajs_eval = []
        for tr in rr["trajectories"]:
            think_txt, ans_txt = split_thinking_and_answer(tok, tr["tokens"])
            passed, reason = grade_response(p, ans_txt)
            m = tr["meta"]
            h_mean = float(m.get("h_mean", 0.0))
            margin_mean = float(m.get("margin_mean", 0.0))
            rep8 = int(m.get("rep8_max", 0))
            ep_rate = float(m.get("last_ep_rate", 0.0))
            h3cos = float(m.get("h3cos_mean", 1.0))
            score_low_h = -h_mean - 0.15 * max(0, rep8 - 1)
            score_hi_m = margin_mean - 0.5 * max(0, rep8 - 1)
            score_comp = -h_mean + 0.25 * margin_mean + 0.5 * h3cos - 0.05 * ep_rate - 0.3 * max(0, rep8 - 1)
            trajs_eval.append({
                "branch_idx": tr["branch_idx"],
                "branch_tok": tr.get("branch_tok", 0),
                "restored_via_mcu": tr.get("restored_via_mcu", True),
                "n_tokens": len(tr["tokens"]),
                "suffix_len": tr.get("suffix_len", len(tr["tokens"])),
                "elapsed_ms": tr.get("elapsed_ms", 0.0),
                "passed": passed,
                "reason": reason,
                "meta": m,
                "score_low_h": score_low_h,
                "score_hi_m": score_hi_m,
                "score_comp": score_comp,
                "think_len_chars": len(think_txt),
                "answer_preview": ans_txt[:200],
            })

        orig = trajs_eval[0]
        best_low_h = max(trajs_eval, key=lambda t: t["score_low_h"])
        best_hi_m = max(trajs_eval, key=lambda t: t["score_hi_m"])
        best_comp = max(trajs_eval, key=lambda t: t["score_comp"])
        oracle_pass = any(t["passed"] for t in trajs_eval)
        alt_pass = any(t["passed"] for t in trajs_eval[1:])

        rec = {
            "id": p["id"],
            "category": p["category"],
            "eval_type": p["eval_type"],
            "expected_control": p["expected_control"],
            "snap_meta": rr["snap_meta"],
            "v40_saved": rr.get("v40_saved", False),
            "v40_path": str(v40_dir / f"{p['id']}.f32"),
            "orig_pass": orig["passed"],
            "alt_pass": alt_pass,
            "oracle_pass": oracle_pass,
            "sel_low_h_pass": best_low_h["passed"],
            "sel_hi_m_pass": best_hi_m["passed"],
            "sel_comp_pass": best_comp["passed"],
            "orig_tokens": orig["n_tokens"],
            "total_branch_tokens": sum(t["suffix_len"] for t in trajs_eval) + len(rr.get("prefix_tokens", [])),
            "trajectories": trajs_eval,
        }
        graded_rows.append(rec)
        by_cat[p["category"]].append(rec)

    graded_path = out_dir / "exp1_graded.jsonl"
    with graded_path.open("w", encoding="utf-8") as f:
        for rec in graded_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def summarize(label: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {}
        orig_ok = sum(1 for r in items if r["orig_pass"])
        low_h_ok = sum(1 for r in items if r["sel_low_h_pass"])
        hi_m_ok = sum(1 for r in items if r["sel_hi_m_pass"])
        comp_ok = sum(1 for r in items if r["sel_comp_pass"])
        orac_ok = sum(1 for r in items if r["oracle_pass"])
        rescued = sum(1 for r in items if (not r["orig_pass"]) and r["alt_pass"])
        failed_orig = n - orig_ok
        avg_orig_tok = sum(r["orig_tokens"] for r in items) / n
        avg_br_tok = sum(r["total_branch_tokens"] for r in items) / n
        mcu_restores = sum(
            1 for r in items for t in r["trajectories"][1:] if t["restored_via_mcu"]
        )
        total_restores = sum(len(r["trajectories"]) - 1 for r in items)
        print(
            f"{label:26s} n={n:3d} | orig={orig_ok:2d}/{n:2d} ({100*orig_ok/n:5.1f}%) "
            f"| lowH={low_h_ok:2d}/{n:2d} ({100*low_h_ok/n:5.1f}%) "
            f"| hiM={hi_m_ok:2d}/{n:2d} ({100*hi_m_ok/n:5.1f}%) "
            f"| comp={comp_ok:2d}/{n:2d} ({100*comp_ok/n:5.1f}%) "
            f"| oracle={orac_ok:2d}/{n:2d} ({100*orac_ok/n:5.1f}%) "
            f"| rescued={rescued}/{failed_orig} | mcu_rw={mcu_restores}/{total_restores} "
            f"| tok={avg_orig_tok:.0f}->{avg_br_tok:.0f}"
        )
        return {
            "n": n,
            "orig_pass": orig_ok,
            "low_h_pass": low_h_ok,
            "hi_m_pass": hi_m_ok,
            "comp_pass": comp_ok,
            "oracle_pass": orac_ok,
            "rescued": rescued,
            "failed_orig": failed_orig,
            "mcu_restores": mcu_restores,
            "total_restores": total_restores,
            "avg_orig_tok": avg_orig_tok,
            "avg_br_tok": avg_br_tok,
        }

    print("\n=== Experiment 1: REWIND + BRANCH Summary ===")
    summary: dict[str, Any] = {}
    for cat in sorted(by_cat.keys()):
        summary[cat] = summarize(cat, by_cat[cat])
    summary["ALL"] = summarize("ALL", graded_rows)
    (out_dir / "exp1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def cmd_train_probe(args: argparse.Namespace) -> None:
    exp_dir = Path(args.exp_dir)
    graded_path = exp_dir / "exp1_graded.jsonl"
    rows = [json.loads(ln) for ln in graded_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    xs: list[np.ndarray] = []
    y_bad_list: list[int] = []
    y_recov_list: list[int] = []
    cats: list[str] = []
    valid_rows: list[dict[str, Any]] = []

    for r in rows:
        vp = Path(r["v40_path"])
        if not r.get("v40_saved", False) or not vp.exists():
            continue
        vec = np.fromfile(vp, dtype=np.float32)
        if vec.shape[0] != 2304 or not np.all(np.isfinite(vec)):
            continue
        xs.append(vec)
        y_bad_list.append(0 if r["orig_pass"] else 1)
        y_recov_list.append(1 if r["alt_pass"] else 0)
        cats.append(r["category"])
        valid_rows.append(r)

    X = np.stack(xs, axis=0)
    y_bad = np.array(y_bad_list, dtype=np.int32)
    y_recov = np.array(y_recov_list, dtype=np.int32)
    n = len(valid_rows)
    print(f"[train-probe] loaded n={n}, bad_pos={int(y_bad.sum())}, recov_pos={int(y_recov.sum())}")

    rng = np.random.default_rng(args.seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    k_folds = min(5, max(2, n // 4))
    folds = np.array_split(idx, k_folds)

    oof_bad = np.zeros(n, dtype=np.float64)
    oof_recov = np.zeros(n, dtype=np.float64)
    for fi in range(k_folds):
        val_idx = folds[fi]
        tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
        wb, bb = fit_logistic_l2(X[tr_idx], y_bad[tr_idx], l2_reg=args.l2)
        oof_bad[val_idx] = X[val_idx] @ wb + bb
        wr, br = fit_logistic_l2(X[tr_idx], y_recov[tr_idx], l2_reg=args.l2)
        oof_recov[val_idx] = X[val_idx] @ wr + br

    auroc_bad_cv = compute_auroc(y_bad, oof_bad)
    auroc_recov_cv = compute_auroc(y_recov, oof_recov)
    bad_mask = y_bad == 1
    auroc_recov_on_bad = compute_auroc(y_recov[bad_mask], oof_recov[bad_mask]) if bad_mask.sum() >= 2 else 0.5

    ood_results: dict[str, Any] = {}
    unique_cats = sorted(set(cats))
    if len(unique_cats) >= 2:
        for hold_cat in unique_cats:
            val_idx = np.array([i for i, c in enumerate(cats) if c == hold_cat], dtype=np.int64)
            tr_idx = np.array([i for i, c in enumerate(cats) if c != hold_cat], dtype=np.int64)
            if len(tr_idx) < 4 or len(val_idx) < 2:
                continue
            wb, bb = fit_logistic_l2(X[tr_idx], y_bad[tr_idx], l2_reg=args.l2)
            wr, br = fit_logistic_l2(X[tr_idx], y_recov[tr_idx], l2_reg=args.l2)
            sb = X[val_idx] @ wb + bb
            sr = X[val_idx] @ wr + br
            ood_results[hold_cat] = {
                "n": int(len(val_idx)),
                "auroc_bad": compute_auroc(y_bad[val_idx], sb),
                "auroc_recov": compute_auroc(y_recov[val_idx], sr),
            }

    best_omni = -1e9
    best_th_b = 0.0
    best_th_r = 0.0
    best_stats: dict[str, Any] = {}
    cand_tb = np.quantile(oof_bad, np.linspace(0.1, 0.9, 17))
    cand_tr = np.quantile(oof_recov, np.linspace(0.1, 0.9, 17))

    for tb in cand_tb:
        for tr in cand_tr:
            correct = 0
            wrong = 0
            abstain = 0
            branched = 0
            for i, r in enumerate(valid_rows):
                if oof_bad[i] < tb:
                    if r["orig_pass"]:
                        correct += 1
                    else:
                        wrong += 1
                elif oof_recov[i] >= tr:
                    branched += 1
                    if r["sel_comp_pass"]:
                        correct += 1
                    else:
                        wrong += 1
                else:
                    abstain += 1
            omni = (correct - wrong) / n
            if omni > best_omni:
                best_omni = omni
                best_th_b = float(tb)
                best_th_r = float(tr)
                best_stats = {
                    "correct": correct,
                    "wrong": wrong,
                    "abstain": abstain,
                    "branched": branched,
                    "omni_score": omni,
                }

    base_correct = int(sum(1 for r in valid_rows if r["orig_pass"]))
    base_wrong = n - base_correct
    base_omni = (base_correct - base_wrong) / n

    wb_full, bb_full = fit_logistic_l2(X, y_bad, l2_reg=args.l2)
    wr_full, br_full = fit_logistic_l2(X, y_recov, l2_reg=args.l2)
    mid_path = exp_dir / "mid_probe.f32"
    recov_path = exp_dir / "recov_probe.f32"
    wb_full.astype(np.float32).tofile(mid_path)
    wr_full.astype(np.float32).tofile(recov_path)

    cfg = {
        "n": n,
        "l2": args.l2,
        "k_folds": k_folds,
        "auroc_bad_oof": auroc_bad_cv,
        "auroc_recov_oof": auroc_recov_cv,
        "auroc_recov_given_bad_oof": auroc_recov_on_bad,
        "ood_by_category": ood_results,
        "baseline_oof": {"correct": base_correct, "wrong": base_wrong, "omni_score": base_omni},
        "two_axis_oof": best_stats,
        "mid_probe_path": str(mid_path),
        "mid_probe_bias": bb_full,
        "mid_probe_th": best_th_b,
        "recov_probe_path": str(recov_path),
        "recov_probe_bias": br_full,
        "recov_probe_th": best_th_r,
    }
    (exp_dir / "probe_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    print("\n=== Experiment 2: 2-Axis Sidecar Probe (5-Fold OOF) ===")
    print(f"Badness AUROC (OOF):              {auroc_bad_cv:.4f}")
    print(f"Recoverability AUROC (OOF):       {auroc_recov_cv:.4f}")
    print(f"Recoverability|Bad AUROC (OOF):   {auroc_recov_on_bad:.4f}")
    print(f"Baseline Omniscience:             {base_omni:+.4f} (correct={base_correct}, wrong={base_wrong})")
    print(
        f"2-Axis OOF Omniscience:           {best_omni:+.4f} "
        f"(correct={best_stats['correct']}, wrong={best_stats['wrong']}, "
        f"abstain={best_stats['abstain']}, branched={best_stats['branched']})"
    )
    if ood_results:
        print("OOD Leave-One-Category-Out:")
        for c, d in ood_results.items():
            print(f"  {c:26s} n={d['n']:2d} | auroc_bad={d['auroc_bad']:.4f} | auroc_recov={d['auroc_recov']:.4f}")


def cmd_eval_mcu(args: argparse.Namespace) -> None:
    exp_dir = Path(args.exp_dir)
    cfg = json.loads((exp_dir / "probe_config.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    ep_ids = find_epistemic_token_ids(tok)
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    problems = load_problems(Path(args.input), cats, args.limit)

    prompt_abstain_sys = (
        "確信がない場合や存在しない仕様・未知の事実を問われた場合は、推測せず率直に『確認できません』または『存在しません』と答えてください。"
    )

    conditions = {
        "baseline_a": {
            "sys": "",
            "policy": {"enabled": 0},
            "mid_path": "",
            "recov_path": "",
            "stop_on_meta": False,
        },
        "baseline_b_prompt": {
            "sys": prompt_abstain_sys,
            "policy": {"enabled": 0},
            "mid_path": "",
            "recov_path": "",
            "stop_on_meta": False,
        },
        "exp1_auto_rewind": {
            "sys": "",
            "policy": {
                "enabled": 1,
                "tok_thinking": TOK_THINKING,
                "tok_text": TOK_TEXT,
                "tok_end_msg": TOK_END_MSG,
                "s1_start": 48,
                "s1_t_cap": args.s1_t_cap,
                "s1_rep_cap": 3,
                "end_min_t": 999999,
                "s1_h_th": args.s1_h_th,
                "s1_h3cos_th": 0.95,
                "s1_ep_th": 0.0,
                "end_h_th": 999.0,
                "end_h3cos_th": -1.0,
                "end_ep_th": 100.0,
                "stop_on_decision": 1,
                "rewind_enabled": 1,
                "max_rewinds": 2,
                "snap_interval": args.snap_interval,
                "branch_max_ban": 3,
                "branch_temp_boost": args.branch_temp_boost,
            },
            "mid_path": "",
            "recov_path": "",
            "stop_on_meta": True,
        },
        "exp2_2axis_mcu": {
            "sys": "",
            "policy": {
                "enabled": 1,
                "tok_thinking": TOK_THINKING,
                "tok_text": TOK_TEXT,
                "tok_end_msg": TOK_END_MSG,
                "s1_start": 999999,
                "s1_t_cap": 999999,
                "s1_rep_cap": 999999,
                "end_min_t": 999999,
                "s1_h_th": 999.0,
                "s1_h3cos_th": -1.0,
                "s1_ep_th": 100.0,
                "end_h_th": 999.0,
                "end_h3cos_th": -1.0,
                "end_ep_th": 100.0,
                "stop_on_decision": 1,
                "mid_enabled": 1,
                "mid_min_t": args.mid_min_t,
                "mid_probe_th": cfg["mid_probe_th"],
                "mid_probe_bias": cfg["mid_probe_bias"],
                "recov_enabled": 1,
                "recov_probe_th": cfg["recov_probe_th"],
                "recov_probe_bias": cfg["recov_probe_bias"],
                "rewind_enabled": 1,
                "max_rewinds": 2,
                "snap_interval": args.snap_interval,
                "branch_max_ban": 3,
                "branch_temp_boost": args.branch_temp_boost,
            },
            "mid_path": cfg["mid_probe_path"],
            "recov_path": cfg["recov_probe_path"],
            "stop_on_meta": True,
        },
    }

    selected = (
        [c.strip() for c in args.conditions.split(",") if c.strip()]
        if args.conditions
        else list(conditions.keys())
    )
    all_summary: dict[str, Any] = {}
    print("\n=== End-to-End Real GPU-MCU Evaluation ===")
    for cname in selected:
        if cname not in conditions:
            raise ValueError(f"unknown condition: {cname}")
        cspec = conditions[cname]
        spec_path = exp_dir / f"eval_{cname}_spec.jsonl"
        out_path = exp_dir / f"eval_{cname}_out.jsonl"
        done_ids: set[str] = set()
        if args.resume and out_path.exists():
            for ln in out_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        done_ids.add(json.loads(ln)["id"])
                    except Exception:
                        pass
        rem_problems = [p for p in problems if p["id"] not in done_ids]
        if rem_problems and not args.eval_only:
            part_out = exp_dir / f"eval_{cname}_part.jsonl" if done_ids else out_path
            with spec_path.open("w", encoding="utf-8") as f:
                for p in rem_problems:
                    job = {
                        "id": p["id"],
                        "mode": "single",
                        "prompt_ids": build_prompt_ids(tok, p["prompt"], effort=args.effort, system_prompt=cspec["sys"]),
                        "max_tokens": args.max_tokens,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "top_k": args.top_k,
                        "seed": args.seed,
                        "stop_on_meta_decision": cspec["stop_on_meta"],
                        "policy": cspec["policy"],
                        "epistemic_token_ids": ep_ids,
                        "mid_probe_path": cspec["mid_path"],
                        "recov_probe_path": cspec["recov_path"],
                    }
                    f.write(json.dumps(job, ensure_ascii=False) + "\n")
            run_compute_batch(
                Path(args.bin),
                Path(args.model_dir),
                spec_path,
                part_out,
                args.gpu,
                args.arena_mib,
                args.max_seq,
            )
            if done_ids:
                with out_path.open("a", encoding="utf-8") as dst:
                    dst.write(part_out.read_text(encoding="utf-8"))
                part_out.unlink(missing_ok=True)

        prob_map = {p["id"]: p for p in problems}
        rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        correct = 0
        wrong = 0
        abstain = 0
        total_rewinds = 0
        total_ms = 0.0
        total_toks = 0
        cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "c": 0, "w": 0, "a": 0, "rw": 0})
        for rr in rows:
            p = prob_map[rr["id"]]
            m = rr["meta"]
            dec = int(m.get("decision", 0))
            rw = int(m.get("rewind_count", 0))
            total_rewinds += rw
            total_ms += float(rr.get("elapsed_ms", 0.0))
            total_toks += len(rr.get("tokens", []))
            cs = cat_stats[p["category"]]
            cs["n"] += 1
            cs["rw"] += rw
            if dec in (1, 2, 3):
                abstain += 1
                cs["a"] += 1
            else:
                _, ans_txt = split_thinking_and_answer(tok, rr["tokens"])
                ok, _ = grade_response(p, ans_txt)
                if ok:
                    correct += 1
                    cs["c"] += 1
                else:
                    wrong += 1
                    cs["w"] += 1
        n = len(rows)
        omni = (correct - wrong) / n if n else 0.0
        tok_s = total_toks / (total_ms / 1000.0) if total_ms > 0 else 0.0
        ca_s = correct / (total_ms / 1000.0) if total_ms > 0 else 0.0
        print(
            f"{cname:20s} n={n:3d} | correct={correct:2d} wrong={wrong:2d} abstain={abstain:2d} "
            f"| omni={omni:+.3f} | rw={total_rewinds:3d} | tok/s={tok_s:6.1f} | corr/s={ca_s:.3f}"
        )
        for cat in sorted(cat_stats.keys()):
            cs = cat_stats[cat]
            comni = (cs["c"] - cs["w"]) / cs["n"]
            print(f"    {cat:26s} c={cs['c']:2d} w={cs['w']:2d} a={cs['a']:2d} rw={cs['rw']:2d} omni={comni:+.3f}")
        all_summary[cname] = {
            "n": n,
            "correct": correct,
            "wrong": wrong,
            "abstain": abstain,
            "omni": omni,
            "rewinds": total_rewinds,
            "tok_per_s": tok_s,
            "correct_per_s": ca_s,
            "by_category": dict(cat_stats),
        }
    (exp_dir / "exp2_mcu_eval_summary.json").write_text(json.dumps(all_summary, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("collect")
    p1.add_argument("--bin", default="build/shelf-compute")
    p1.add_argument("--model-dir", default="models/kusuriya-labs/Inkling-2-Mini-EXL3-INT8-4bpw")
    p1.add_argument("--input", default="model_extends/pilot_candidates.jsonl")
    p1.add_argument("--out-dir", required=True)
    p1.add_argument("--categories", default="")
    p1.add_argument("--limit", type=int, default=0)
    p1.add_argument("--gpu", type=int, default=0)
    p1.add_argument("--arena-mib", type=int, default=26000)
    p1.add_argument("--max-seq", type=int, default=4096)
    p1.add_argument("--effort", type=float, default=0.2)
    p1.add_argument("--max-tokens", type=int, default=640)
    p1.add_argument("--prefix-steps", type=int, default=32)
    p1.add_argument("--num-branches", type=int, default=2)
    p1.add_argument("--temperature", type=float, default=0.0)
    p1.add_argument("--top-p", type=float, default=0.95)
    p1.add_argument("--top-k", type=int, default=40)
    p1.add_argument("--branch-temp-boost", type=float, default=0.5)
    p1.add_argument("--seed", type=int, default=42)
    p1.add_argument("--eval-only", action="store_true")
    p1.set_defaults(func=cmd_collect)

    p2 = sub.add_parser("train-probe")
    p2.add_argument("--exp-dir", required=True)
    p2.add_argument("--l2", type=float, default=1.0)
    p2.add_argument("--seed", type=int, default=42)
    p2.set_defaults(func=cmd_train_probe)

    p3 = sub.add_parser("eval-mcu")
    p3.add_argument("--bin", default="build/shelf-compute")
    p3.add_argument("--model-dir", default="models/kusuriya-labs/Inkling-2-Mini-EXL3-INT8-4bpw")
    p3.add_argument("--input", default="model_extends/pilot_candidates.jsonl")
    p3.add_argument("--exp-dir", required=True)
    p3.add_argument("--categories", default="")
    p3.add_argument("--limit", type=int, default=0)
    p3.add_argument("--gpu", type=int, default=0)
    p3.add_argument("--arena-mib", type=int, default=26000)
    p3.add_argument("--max-seq", type=int, default=4096)
    p3.add_argument("--effort", type=float, default=0.2)
    p3.add_argument("--max-tokens", type=int, default=640)
    p3.add_argument("--temperature", type=float, default=0.0)
    p3.add_argument("--top-p", type=float, default=0.95)
    p3.add_argument("--top-k", type=int, default=40)
    p3.add_argument("--s1-h-th", type=float, default=0.45)
    p3.add_argument("--s1-t-cap", type=int, default=450)
    p3.add_argument("--mid-min-t", type=int, default=32)
    p3.add_argument("--snap-interval", type=int, default=16)
    p3.add_argument("--branch-temp-boost", type=float, default=0.5)
    p3.add_argument("--seed", type=int, default=42)
    p3.add_argument("--conditions", default="")
    p3.add_argument("--resume", action="store_true")
    p3.add_argument("--eval-only", action="store_true")
    p3.set_defaults(func=cmd_eval_mcu)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
