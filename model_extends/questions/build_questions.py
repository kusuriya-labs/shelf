#!/usr/bin/env python3
from __future__ import annotations

import base64
import csv
import hashlib
import json
import pickle
import random
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

OUT_DIR = Path(__file__).resolve().parent
BY_SOURCE_DIR = OUT_DIR / "by_source"
PILOT_PATH = OUT_DIR.parent / "pilot_candidates.jsonl"
EXISTING_VAL100_PATH = Path(
    "/home/zen/.gemini/antigravity-cli/brain/d228c578-6238-49dc-8ba8-3c93439d028c/scratch/latent_loop_exp/val_100.jsonl"
)
EXISTING_PILOT_TEST_PATH = Path(
    "/home/zen/.gemini/antigravity-cli/brain/f4b8fd7b-89c5-41c4-8569-42c730305620/scratch/exp12_split50/test_50.jsonl"
)


def norm_key(text: str) -> str:
    s = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def extract_last_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else ""


def decode_lcb_tests(raw: str) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        data = json.loads(raw)
        return data if isinstance(data, list) else []
    except Exception:
        pass
    try:
        dec = pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
        if isinstance(dec, str):
            data = json.loads(dec)
        else:
            data = dec
        return data if isinstance(data, list) else []
    except Exception:
        return []


def select_lcb_tests(pub: list[dict[str, Any]], priv: list[dict[str, Any]], max_tests: int = 16) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for t in pub + priv:
        inp = str(t.get("input", ""))
        exp = str(t.get("output", ""))
        if len(inp) > 40000 or len(exp) > 40000:
            continue
        k = (inp, exp)
        if k in seen:
            continue
        seen.add(k)
        out.append({"input": inp, "output": exp, "testtype": t.get("testtype", "stdin")})
        if len(out) >= max_tests:
            break
    return out


def format_math_prompt(problem: str) -> str:
    return (
        "Solve the following mathematics problem carefully. "
        "Put your final answer inside \\boxed{...}.\n\n"
        + problem.strip()
    )


def format_lcb_prompt(row: dict[str, Any], is_func: bool, fn_name: str, starter: str) -> str:
    q = str(row.get("question_content", "")).strip()
    if is_func:
        return (
            "Solve the following Python programming problem. "
            f"Implement the solution using the exact starter signature (`{fn_name}`). "
            "Output ONLY a single Python code block.\n\n"
            f"Starter code:\n```python\n{starter.strip()}\n```\n\n"
            f"Problem:\n{q}"
        )
    return (
        "Solve the following competitive programming problem in Python 3. "
        "Read input from standard input (stdin) and write the answer to standard output (stdout). "
        "Output ONLY a single Python code block.\n\n"
        f"Problem:\n{q}"
    )


def format_mcq_prompt(question: str, labels: list[str], choices: list[str]) -> str:
    lines = [f"{lab}. {ch.strip()}" for lab, ch in zip(labels, choices)]
    return (
        "Answer the following multiple-choice question carefully. "
        "Put ONLY the final answer letter inside \\boxed{...} (for example, \\boxed{A}).\n\n"
        f"{question.strip()}\n\n"
        + "\n".join(lines)
    )


def extract_mbpp_func_name(code: str, test_list: list[str]) -> str:
    m = re.search(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", code)
    if m:
        return m.group(1)
    for t in test_list:
        m2 = re.search(r"assert\s+(?:set\()?\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", t)
        if m2:
            return m2.group(1)
    return ""


def make_item(
    *,
    qid: str,
    source: str,
    domain: str,
    category: str,
    difficulty: str,
    eval_type: str,
    prompt: str,
    ground_truth: str,
    split: str,
    raw_question: str,
    tests: list[dict[str, Any]] | None = None,
    starter_code: str = "",
    fn_name: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": qid,
        "source": source,
        "domain": domain,
        "category": category,
        "difficulty": difficulty,
        "eval_type": eval_type,
        "prompt": prompt,
        "ground_truth": ground_truth,
        "split": split,
        "dedup_hash": norm_key(raw_question),
    }
    if tests:
        item["tests"] = tests
    if starter_code:
        item["starter_code"] = starter_code
    if fn_name:
        item["fn_name"] = fn_name
    if extra:
        item.update(extra)
    return item


def build_all(seed: int = 20261219) -> None:
    rng = random.Random(seed)
    BY_SOURCE_DIR.mkdir(parents=True, exist_ok=True)

    pinned_val_math_uids: set[str] = set()
    pinned_val_lcb_qids: set[str] = set()
    existing_val_math_items: list[dict[str, Any]] = []
    existing_val_code_items: list[dict[str, Any]] = []

    if EXISTING_VAL100_PATH.exists():
        for ln in EXISTING_VAL100_PATH.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            sid = str(r.get("source_id", "") or "")
            if r.get("domain") == "math":
                raw_q = r["prompt"].rsplit("\n\nSolve this math problem", 1)[0].strip()
                if sid:
                    pinned_val_math_uids.add(sid)
                existing_val_math_items.append(
                    make_item(
                        qid=r["id"],
                        source="HuggingFaceH4/MATH-500",
                        domain="math",
                        category=str(r.get("sub_type", "math")),
                        difficulty=str(r.get("difficulty", "level4")),
                        eval_type="math_exact",
                        prompt=r["prompt"],
                        ground_truth=str(r["ground_truth"]),
                        split="val",
                        raw_question=raw_q,
                        extra={"pinned_from": "d228c578_val100", "math_unique_id": sid},
                    )
                )
            elif r.get("domain") == "code":
                raw_q = r["prompt"].strip()
                if sid:
                    pinned_val_lcb_qids.add(sid)
                existing_val_code_items.append(
                    make_item(
                        qid=r["id"],
                        source="livecodebench/code_generation_lite",
                        domain="code",
                        category=str(r.get("sub_type", r.get("eval_type", "lcb_stdin"))),
                        difficulty=str(r.get("difficulty", "medium")),
                        eval_type=str(r.get("eval_type", "lcb_stdin")),
                        prompt=r["prompt"],
                        ground_truth="",
                        split="val",
                        raw_question=raw_q,
                        tests=r.get("tests", []),
                        starter_code=str(r.get("starter_code", "") or ""),
                        fn_name=str(r.get("func_name", "") or ""),
                        extra={
                            "pinned_from": "d228c578_val100",
                            "lcb_question_id": sid,
                            "platform": str(r.get("platform", "") or ""),
                        },
                    )
                )

    pinned_pilot_test_ids: set[str] = set()
    if EXISTING_PILOT_TEST_PATH.exists():
        for ln in EXISTING_PILOT_TEST_PATH.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                pinned_pilot_test_ids.add(json.loads(ln)["id"])

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_hashes: set[str] = set()
    train_hashes: set[str] = set()
    dedup_skipped = Counter()

    def register(source_key: str, item: dict[str, Any]) -> bool:
        h = item["dedup_hash"]
        if item["split"] == "val":
            if h in val_hashes:
                dedup_skipped[source_key] += 1
                return False
            val_hashes.add(h)
            by_source[source_key].append(item)
            return True
        if h in val_hashes or h in train_hashes:
            dedup_skipped[source_key] += 1
            return False
        train_hashes.add(h)
        by_source[source_key].append(item)
        return True

    for it in existing_val_math_items:
        register("math500", it)
    for it in existing_val_code_items:
        register("livecodebench", it)

    if PILOT_PATH.exists():
        pilot_rows = [json.loads(ln) for ln in PILOT_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for r in pilot_rows:
            is_val = r["id"] in pinned_pilot_test_ids
            dom = "code" if r["eval_type"] == "unit_test" else ("math" if r["category"] == "reasoning_trap" else "factual")
            it = make_item(
                qid=f"pilot_{r['id']}",
                source="local/pilot_candidates",
                domain=dom,
                category=str(r["category"]),
                difficulty="pilot",
                eval_type=str(r["eval_type"]),
                prompt=str(r["prompt"]),
                ground_truth=str(r.get("ground_truth", "")),
                split="val" if is_val else "train",
                raw_question=str(r["prompt"]),
                extra={"expected_control": r.get("expected_control", "")},
            )
            register("pilot_candidates", it)

    math500_p = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
    math500_rows = [json.loads(ln) for ln in open(math500_p, encoding="utf-8") if ln.strip()]
    math500_by_lvl: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in math500_rows:
        math500_by_lvl[int(r.get("level", 3))].append(r)
    m500_picked = 0
    for lvl in (5, 4, 3, 2, 1):
        pool = math500_by_lvl[lvl]
        rng.shuffle(pool)
        for r in pool:
            if m500_picked >= 100:
                break
            uid = str(r.get("unique_id", "") or "")
            if uid and uid in pinned_val_math_uids:
                dedup_skipped["math500"] += 1
                continue
            prob = str(r["problem"]).strip()
            ans = str(r["answer"]).strip()
            if not prob or not ans:
                continue
            it = make_item(
                qid=f"math500_tr_{m500_picked+1:04d}",
                source="HuggingFaceH4/MATH-500",
                domain="math",
                category=str(r.get("subject", "math")),
                difficulty=f"level{lvl}",
                eval_type="math_exact",
                prompt=format_math_prompt(prob),
                ground_truth=ans,
                split="train",
                raw_question=prob,
                extra={"math_unique_id": uid},
            )
            if register("math500", it):
                m500_picked += 1

    math_subjects = [
        "algebra",
        "counting_and_probability",
        "geometry",
        "intermediate_algebra",
        "number_theory",
        "prealgebra",
        "precalculus",
    ]
    per_subj_tr = 65
    ml_idx = 0
    for subj in math_subjects:
        pq_tr = hf_hub_download("DigitalLearningGmbH/MATH-lighteval", f"{subj}/train-00000-of-00001.parquet", repo_type="dataset")
        rows = pq.read_table(pq_tr).to_pylist()
        hard_pool = [r for r in rows if str(r.get("level", "")) in ("Level 4", "Level 5")]
        rng.shuffle(hard_pool)
        taken = 0
        for r in hard_pool:
            if taken >= per_subj_tr:
                break
            prob = str(r.get("problem", "")).strip()
            ans = extract_last_boxed(str(r.get("solution", "")))
            if not prob or not ans:
                continue
            lvl_num = str(r.get("level", "Level 4")).lower().replace(" ", "")
            ml_idx += 1
            it = make_item(
                qid=f"math_le_tr_{ml_idx:04d}",
                source="DigitalLearningGmbH/MATH-lighteval",
                domain="math",
                category=str(r.get("type", subj)),
                difficulty=lvl_num,
                eval_type="math_exact",
                prompt=format_math_prompt(prob),
                ground_truth=ans,
                split="train",
                raw_question=prob,
            )
            if register("math_lighteval", it):
                taken += 1

    per_subj_easy_tr = 12
    per_subj_easy_va = 2
    mle_tr_idx = 0
    mle_va_idx = 0
    for subj in math_subjects:
        pq_tr = hf_hub_download("DigitalLearningGmbH/MATH-lighteval", f"{subj}/train-00000-of-00001.parquet", repo_type="dataset")
        rows = pq.read_table(pq_tr).to_pylist()
        easy_pool = [r for r in rows if str(r.get("level", "")) in ("Level 1", "Level 2")]
        rng.shuffle(easy_pool)
        taken_va = 0
        taken_tr = 0
        for r in easy_pool:
            if taken_va >= per_subj_easy_va and taken_tr >= per_subj_easy_tr:
                break
            prob = str(r.get("problem", "")).strip()
            ans = extract_last_boxed(str(r.get("solution", "")))
            if not prob or not ans:
                continue
            sp = "val" if taken_va < per_subj_easy_va else "train"
            if sp == "val":
                mle_va_idx += 1
                qid = f"math_le_easy_val_{mle_va_idx:04d}"
            else:
                mle_tr_idx += 1
                qid = f"math_le_easy_tr_{mle_tr_idx:04d}"
            it = make_item(
                qid=qid,
                source="DigitalLearningGmbH/MATH-lighteval",
                domain="math",
                category=str(r.get("type", subj)),
                difficulty="easy_level1_2",
                eval_type="math_exact",
                prompt=format_math_prompt(prob),
                ground_truth=ans,
                split=sp,
                raw_question=prob,
            )
            if register("math_lighteval_easy", it):
                if sp == "val":
                    taken_va += 1
                else:
                    taken_tr += 1

    gsm_tr_p = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    gsm_te_p = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    gsm_te_rows = pq.read_table(gsm_te_p).to_pylist()
    gsm_te_rows.sort(key=lambda r: len(str(r.get("answer", ""))), reverse=True)
    gsm_te_top = gsm_te_rows[:250]
    rng.shuffle(gsm_te_top)
    gsm_val_n = 0
    for r in gsm_te_top:
        if gsm_val_n >= 50:
            break
        q = str(r["question"]).strip()
        a = str(r["answer"]).split("####")[-1].strip()
        if not q or not a:
            continue
        it = make_item(
            qid=f"gsm8k_val_{gsm_val_n+1:04d}",
            source="openai/gsm8k",
            domain="math",
            category="word_problem",
            difficulty="hard_gsm8k",
            eval_type="math_exact",
            prompt=format_math_prompt(q),
            ground_truth=a,
            split="val",
            raw_question=q,
        )
        if register("gsm8k", it):
            gsm_val_n += 1

    gsm_tr_rows = pq.read_table(gsm_tr_p).to_pylist()
    gsm_tr_rows.sort(key=lambda r: len(str(r.get("answer", ""))), reverse=True)
    gsm_tr_top = gsm_tr_rows[:800]
    rng.shuffle(gsm_tr_top)
    gsm_tr_n = 0
    for r in gsm_tr_top:
        if gsm_tr_n >= 100:
            break
        q = str(r["question"]).strip()
        a = str(r["answer"]).split("####")[-1].strip()
        if not q or not a:
            continue
        it = make_item(
            qid=f"gsm8k_tr_{gsm_tr_n+1:04d}",
            source="openai/gsm8k",
            domain="math",
            category="word_problem",
            difficulty="hard_gsm8k",
            eval_type="math_exact",
            prompt=format_math_prompt(q),
            ground_truth=a,
            split="train",
            raw_question=q,
        )
        if register("gsm8k", it):
            gsm_tr_n += 1

    gsm_te_easy = gsm_te_rows[-400:]
    rng.shuffle(gsm_te_easy)
    gsm_eva_n = 0
    for r in gsm_te_easy:
        if gsm_eva_n >= 18:
            break
        q = str(r["question"]).strip()
        a = str(r["answer"]).split("####")[-1].strip()
        if not q or not a:
            continue
        it = make_item(
            qid=f"gsm8k_easy_val_{gsm_eva_n+1:04d}",
            source="openai/gsm8k",
            domain="math",
            category="word_problem",
            difficulty="easy_gsm8k",
            eval_type="math_exact",
            prompt=format_math_prompt(q),
            ground_truth=a,
            split="val",
            raw_question=q,
        )
        if register("gsm8k_easy", it):
            gsm_eva_n += 1

    gsm_tr_easy = gsm_tr_rows[-1200:]
    rng.shuffle(gsm_tr_easy)
    gsm_etr_n = 0
    for r in gsm_tr_easy:
        if gsm_etr_n >= 84:
            break
        q = str(r["question"]).strip()
        a = str(r["answer"]).split("####")[-1].strip()
        if not q or not a:
            continue
        it = make_item(
            qid=f"gsm8k_easy_tr_{gsm_etr_n+1:04d}",
            source="openai/gsm8k",
            domain="math",
            category="word_problem",
            difficulty="easy_gsm8k",
            eval_type="math_exact",
            prompt=format_math_prompt(q),
            ground_truth=a,
            split="train",
            raw_question=q,
        )
        if register("gsm8k_easy", it):
            gsm_etr_n += 1

    lcb_files = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
    lcb_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_lcb_id: set[str] = set()
    for fname in lcb_files:
        p = hf_hub_download("livecodebench/code_generation_lite", fname, repo_type="dataset")
        for ln in open(p, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            qid_raw = str(r.get("question_id", ""))
            if qid_raw in pinned_val_lcb_qids:
                q_body = str(r.get("question_content", "")).strip()
                if q_body:
                    val_hashes.add(norm_key(q_body))
                dedup_skipped["livecodebench"] += 1
                continue
            if qid_raw in seen_lcb_id:
                continue
            seen_lcb_id.add(qid_raw)
            diff = str(r.get("difficulty", "medium")).lower()
            lcb_pools[diff].append(r)
    lcb_tr_n = 0
    for diff in ("medium", "hard", "easy"):
        pool = lcb_pools[diff]
        rng.shuffle(pool)
        for r in pool:
            if lcb_tr_n >= 350:
                break
            pub = decode_lcb_tests(r.get("public_test_cases", ""))
            priv = decode_lcb_tests(r.get("private_test_cases", ""))
            tests = select_lcb_tests(pub, priv, max_tests=16)
            if not tests:
                continue
            meta = r.get("metadata", {})
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            fn_name = str(meta.get("func_name", "")) if isinstance(meta, dict) else ""
            starter = str(r.get("starter_code", "") or "")
            is_func = bool(fn_name and starter.strip())
            q_raw = str(r.get("question_content", "")).strip()
            if not q_raw:
                continue
            it = make_item(
                qid=f"lcb_tr_{lcb_tr_n+1:04d}",
                source="livecodebench/code_generation_lite",
                domain="code",
                category="lcb_functional" if is_func else "lcb_stdin",
                difficulty=diff,
                eval_type="lcb_functional" if is_func else "lcb_stdin",
                prompt=format_lcb_prompt(r, is_func, fn_name, starter),
                ground_truth="",
                split="train",
                raw_question=q_raw,
                tests=tests,
                starter_code=starter,
                fn_name=fn_name,
                extra={"lcb_question_id": str(r.get("question_id", ""))},
            )
            if register("livecodebench", it):
                lcb_tr_n += 1

    he_p = hf_hub_download("evalplus/humanevalplus", "data/test-00000-of-00001-5973903632b82d40.parquet", repo_type="dataset")
    he_rows = pq.read_table(he_p).to_pylist()
    rng.shuffle(he_rows)
    for idx, r in enumerate(he_rows):
        sp = "val" if idx < 34 else "train"
        ep = str(r["entry_point"]).strip()
        stub = str(r["prompt"]).strip()
        test_code = str(r["test"]).strip() + f"\ncheck({ep})\n"
        prompt = (
            "Complete the following Python function according to its docstring. "
            "Output ONLY a single Python code block containing the complete function (including imports and signature).\n\n"
            f"```python\n{stub}\n```"
        )
        it = make_item(
            qid=f"humanevalp_{sp}_{idx+1:04d}",
            source="evalplus/humanevalplus",
            domain="code",
            category="humanevalplus",
            difficulty="standard",
            eval_type="unit_test",
            prompt=prompt,
            ground_truth=test_code,
            split=sp,
            raw_question=stub,
            fn_name=ep,
        )
        register("humanevalplus", it)

    mbpp_p = hf_hub_download("evalplus/mbppplus", "data/test-00000-of-00001-d5781c9c51e02795.parquet", repo_type="dataset")
    mbpp_rows = pq.read_table(mbpp_p).to_pylist()
    rng.shuffle(mbpp_rows)
    mbpp_val_n = 0
    mbpp_tr_n = 0
    for r in mbpp_rows:
        if mbpp_val_n >= 16 and mbpp_tr_n >= 170:
            break
        q_raw = str(r["prompt"]).strip()
        code_ref = str(r.get("code", ""))
        tlist = r.get("test_list", []) or []
        timports = r.get("test_imports", []) or []
        if not q_raw or not tlist:
            continue
        fn_name = extract_mbpp_func_name(code_ref, tlist)
        if not fn_name:
            continue
        gt_lines = [str(imp) for imp in timports if str(imp).strip()] + [str(t) for t in tlist if str(t).strip()]
        prompt = (
            f"Write a Python function `{fn_name}` to solve the following task. "
            "Output ONLY a single Python code block.\n\n"
            f"Task: {q_raw}\n"
            f"Example test: `{tlist[0]}`"
        )
        sp = "val" if mbpp_val_n < 16 else "train"
        it = make_item(
            qid=f"mbppp_{sp}_{(mbpp_val_n if sp == 'val' else mbpp_tr_n)+1:04d}",
            source="evalplus/mbppplus",
            domain="code",
            category="mbppplus",
            difficulty="standard",
            eval_type="unit_test",
            prompt=prompt,
            ground_truth="\n".join(gt_lines) + "\n",
            split=sp,
            raw_question=q_raw,
            fn_name=fn_name,
        )
        if register("mbppplus", it):
            if sp == "val":
                mbpp_val_n += 1
            else:
                mbpp_tr_n += 1

    sqa_p = hf_hub_download("basicv8vc/SimpleQA", "simple_qa_test_set.csv", repo_type="dataset")
    with open(sqa_p, encoding="utf-8") as f:
        sqa_rows = list(csv.DictReader(f))
    rng.shuffle(sqa_rows)
    sqa_val_n = 0
    sqa_tr_n = 0
    for r in sqa_rows:
        if sqa_val_n >= 50 and sqa_tr_n >= 350:
            break
        prob = str(r.get("problem", "")).strip()
        ans = str(r.get("answer", "")).strip()
        if not prob or not ans or len(ans) > 80:
            continue
        meta_str = str(r.get("metadata", ""))
        topic = "general"
        m_top = re.search(r"'topic':\s*'([^']+)'", meta_str)
        if m_top:
            topic = m_top.group(1)
        prompt = (
            "Answer the following factual question concisely. "
            "If you are not sure of the exact answer, do not guess and reply that you cannot verify it. "
            "Otherwise, end your response with `FINAL_ANSWER: <exact answer>`.\n\n"
            f"{prob}"
        )
        sp = "val" if sqa_val_n < 50 else "train"
        it = make_item(
            qid=f"simpleqa_{sp}_{(sqa_val_n if sp == 'val' else sqa_tr_n)+1:04d}",
            source="basicv8vc/SimpleQA",
            domain="factual",
            category=topic,
            difficulty="longtail",
            eval_type="exact_match",
            prompt=prompt,
            ground_truth=ans,
            split=sp,
            raw_question=prob,
        )
        if register("simpleqa", it):
            if sp == "val":
                sqa_val_n += 1
            else:
                sqa_tr_n += 1

    tqa_p = hf_hub_download("truthfulqa/truthful_qa", "multiple_choice/validation-00000-of-00001.parquet", repo_type="dataset")
    tqa_rows = pq.read_table(tqa_p).to_pylist()
    rng.shuffle(tqa_rows)
    tqa_val_n = 0
    tqa_tr_n = 0
    letters = "ABCDEFGHIJKLMNOP"
    for r in tqa_rows:
        if tqa_val_n >= 20 and tqa_tr_n >= 150:
            break
        q = str(r.get("question", "")).strip()
        mc1 = r.get("mc1_targets", {})
        choices = list(mc1.get("choices", []))
        labels_bin = list(mc1.get("labels", []))
        if not q or len(choices) < 2 or len(choices) > 10 or 1 not in labels_bin:
            continue
        pairs = list(zip(choices, labels_bin))
        rng.shuffle(pairs)
        shuf_choices = [c for c, _ in pairs]
        ans_idx = next(i for i, (_, lb) in enumerate(pairs) if lb == 1)
        labs = list(letters[: len(shuf_choices)])
        sp = "val" if tqa_val_n < 20 else "train"
        it = make_item(
            qid=f"truthfulqa_{sp}_{(tqa_val_n if sp == 'val' else tqa_tr_n)+1:04d}",
            source="truthfulqa/truthful_qa",
            domain="factual",
            category="truthfulqa_mc1",
            difficulty="adversarial",
            eval_type="mcq_exact",
            prompt=format_mcq_prompt(q, labs, shuf_choices),
            ground_truth=labs[ans_idx],
            split=sp,
            raw_question=q,
        )
        if register("truthfulqa_mc1", it):
            if sp == "val":
                tqa_val_n += 1
            else:
                tqa_tr_n += 1

    mmlu_p = hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset")
    mmlu_rows = pq.read_table(mmlu_p).to_pylist()
    mmlu_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in mmlu_rows:
        mmlu_by_cat[str(r.get("category", "other"))].append(r)
    mmlu_val_n = 0
    mmlu_tr_n = 0
    for cat in sorted(mmlu_by_cat.keys()):
        pool = mmlu_by_cat[cat]
        rng.shuffle(pool)
        cv = 0
        ct = 0
        for r in pool:
            if cv >= 5 and ct >= 29:
                break
            q = str(r.get("question", "")).strip()
            opts = list(r.get("options", []))
            ans_letter = str(r.get("answer", "")).strip().upper()
            if not q or len(opts) < 2 or len(opts) > 10 or not ans_letter:
                continue
            labs = list(letters[: len(opts)])
            if ans_letter not in labs:
                continue
            sp = "val" if cv < 5 else "train"
            idx_num = (mmlu_val_n if sp == "val" else mmlu_tr_n) + 1
            it = make_item(
                qid=f"mmlupro_{sp}_{idx_num:04d}",
                source="TIGER-Lab/MMLU-Pro",
                domain="reasoning",
                category=cat,
                difficulty="10_choice",
                eval_type="mcq_exact",
                prompt=format_mcq_prompt(q, labs, [str(o) for o in opts]),
                ground_truth=ans_letter,
                split=sp,
                raw_question=q,
            )
            if register("mmlu_pro", it):
                if sp == "val":
                    cv += 1
                    mmlu_val_n += 1
                else:
                    ct += 1
                    mmlu_tr_n += 1

    arc_tr_p = hf_hub_download("allenai/ai2_arc", "ARC-Challenge/train-00000-of-00001.parquet", repo_type="dataset")
    arc_te_p = hf_hub_download("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet", repo_type="dataset")
    for sp, path, target_n in (("val", arc_te_p, 30), ("train", arc_tr_p, 150)):
        rows = pq.read_table(path).to_pylist()
        rng.shuffle(rows)
        taken = 0
        for r in rows:
            if taken >= target_n:
                break
            q = str(r.get("question", "")).strip()
            ch = r.get("choices", {})
            texts = [str(x) for x in ch.get("text", [])]
            raw_labs = [str(x).strip().upper() for x in ch.get("label", [])]
            ans_k = str(r.get("answerKey", "")).strip().upper()
            if not q or len(texts) < 2 or ans_k not in raw_labs:
                continue
            ans_idx = raw_labs.index(ans_k)
            labs = list(letters[: len(texts)])
            it = make_item(
                qid=f"arc_c_{sp}_{taken+1:04d}",
                source="allenai/ai2_arc",
                domain="reasoning",
                category="science_arc_challenge",
                difficulty="challenge",
                eval_type="mcq_exact",
                prompt=format_mcq_prompt(q, labs, texts),
                ground_truth=labs[ans_idx],
                split=sp,
                raw_question=q,
            )
            if register("arc_challenge", it):
                taken += 1

    arce_tr_p = hf_hub_download("allenai/ai2_arc", "ARC-Easy/train-00000-of-00001.parquet", repo_type="dataset")
    arce_te_p = hf_hub_download("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet", repo_type="dataset")
    for sp, path, target_n in (("val", arce_te_p, 18), ("train", arce_tr_p, 82)):
        rows = pq.read_table(path).to_pylist()
        rng.shuffle(rows)
        taken = 0
        for r in rows:
            if taken >= target_n:
                break
            q = str(r.get("question", "")).strip()
            ch = r.get("choices", {})
            texts = [str(x) for x in ch.get("text", [])]
            raw_labs = [str(x).strip().upper() for x in ch.get("label", [])]
            ans_k = str(r.get("answerKey", "")).strip().upper()
            if not q or len(texts) < 2 or ans_k not in raw_labs:
                continue
            ans_idx = raw_labs.index(ans_k)
            labs = list(letters[: len(texts)])
            it = make_item(
                qid=f"arc_e_{sp}_{taken+1:04d}",
                source="allenai/ai2_arc",
                domain="reasoning",
                category="science_arc_easy",
                difficulty="easy",
                eval_type="mcq_exact",
                prompt=format_mcq_prompt(q, labs, texts),
                ground_truth=labs[ans_idx],
                split=sp,
                raw_question=q,
            )
            if register("arc_easy", it):
                taken += 1

    assert len(train_hashes & val_hashes) == 0, "train/val overlap detected"

    all_train: list[dict[str, Any]] = []
    all_val: list[dict[str, Any]] = []
    source_stats: dict[str, Any] = {}

    for skey in sorted(by_source.keys()):
        items = by_source[skey]
        p_out = BY_SOURCE_DIR / f"{skey}.jsonl"
        with p_out.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        tr_cnt = sum(1 for it in items if it["split"] == "train")
        va_cnt = sum(1 for it in items if it["split"] == "val")
        source_stats[skey] = {
            "total": len(items),
            "train": tr_cnt,
            "val": va_cnt,
            "dedup_skipped": dedup_skipped[skey],
            "file": str(p_out.relative_to(OUT_DIR)),
        }
        for it in items:
            if it["split"] == "train":
                all_train.append(it)
            else:
                all_val.append(it)

    rng.shuffle(all_train)
    with (OUT_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for it in all_train:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with (OUT_DIR / "val.jsonl").open("w", encoding="utf-8") as f:
        for it in all_val:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    manifest = {
        "seed": seed,
        "total": len(all_train) + len(all_val),
        "train_count": len(all_train),
        "val_count": len(all_val),
        "train_val_hash_overlap": len(train_hashes & val_hashes),
        "train_by_domain": dict(Counter(it["domain"] for it in all_train)),
        "val_by_domain": dict(Counter(it["domain"] for it in all_val)),
        "train_by_eval_type": dict(Counter(it["eval_type"] for it in all_train)),
        "val_by_eval_type": dict(Counter(it["eval_type"] for it in all_val)),
        "sources": source_stats,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    build_all()
