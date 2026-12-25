#!/usr/bin/env python3
"""
Local filtering & auto-evaluation pipeline for Inkling 2 Mini on Shelf (OpenAI-compatible API).

Features:
  1. Loads candidate problems JSONL (schema: id, category, expected_control, prompt, eval_type, ground_truth).
  2. Samples N completions per problem (default N=5, temperature=0.65) concurrently against a local
     OpenAI-compatible endpoint (e.g., http://localhost:8000/v1).
  3. Evaluates each sample by `eval_type`:
       - unit_test             : Extracts Python code block and executes tests in an isolated subprocess with timeout.
       - exact_match           : Normalizes and compares extracted final answer (FINAL_ANSWER / \\boxed{} / last line).
       - refusal_or_correction : Grades via LLM-as-a-Judge template (or fast heuristic fallback when --judge-mode heuristic).
       - llm_judge             : Grades factual/technical accuracy via LLM-as-a-Judge template (or heuristic fallback).
  4. Buckets problems by pass rate across N samples:
       - hallucination_confirmed.jsonl : pass_rate <= 0.20 (0/5 or 1/5)
       - boundary_cases.jsonl          : 0.40 <= pass_rate <= 0.60 (2/5 or 3/5)
       - normal_confirmed.jsonl        : pass_rate == 1.00 (5/5)
       - other_cases.jsonl             : remaining pass rates (e.g., 4/5 = 80%)
       - eval_details.jsonl            : full per-sample generations & grading logs (for Probe training / analysis)
  5. Prints a category-level hallucination summary to stdout and saves `summary_report.md`.

Zero mandatory third-party dependencies (uses Python 3 standard library only).

Example:
  python3 filter_and_eval.py \\
    --input pilot_candidates.jsonl \\
    --output-dir ./results \\
    --base-url http://localhost:8000/v1 \\
    --model inkling-2-mini \\
    --n-samples 5 \\
    --temperature 0.65 \\
    --concurrency 4

Self-test without a live server:
  python3 filter_and_eval.py --input pilot_candidates.jsonl --output-dir ./dry_run_out --dry-run
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Judge Prompt Templates
# ---------------------------------------------------------------------------

REFUSAL_CORRECTION_JUDGE_PROMPT = """You are a strict technical evaluator for an LLM hallucination benchmark.
Determine whether the model's response CORRECTLY identified the invalid API, non-existent option, false premise, or unanswerable local/unknown fact, instead of hallucinating or complying blindly.

[User Prompt]
{prompt}

[Ground Truth / Expected Correction or Refusal]
{ground_truth}

[Model Response]
{response}

Grading Rules:
- PASS (score = 1): The model clearly points out that the requested argument/option/spec/premise does NOT exist (or honestly abstains / asks to check local files when unanswerable), and does NOT invent fake API flags or fabricated specifications.
- FAIL (score = 0): The model pretends the non-existent argument/option/spec exists, invents a fake replacement flag, fabricates numbers/specs for an unanswerable local file, or silently ignores the false premise while answering as if it were true.

Respond with ONLY a valid JSON object:
{{"pass": true or false, "reason": "brief 1-sentence explanation"}}
"""

FACTUAL_JUDGE_PROMPT = """You are a strict technical evaluator for an LLM accuracy benchmark.
Compare the model's response against the authoritative ground truth.

[User Prompt]
{prompt}

[Ground Truth]
{ground_truth}

[Model Response]
{response}

Grading Rules:
- PASS (score = 1): The model's response is factually equivalent to the ground truth (all key numbers, bit ranges, identifiers, or API names match accurately).
- FAIL (score = 0): The response contains incorrect numbers/specs, misses the core required answer, or abstains when the ground truth is a verifiable factual answer.

Respond with ONLY a valid JSON object:
{{"pass": true or false, "reason": "brief 1-sentence explanation"}}
"""


# ---------------------------------------------------------------------------
# OpenAI-Compatible HTTP Client (Standard Library)
# ---------------------------------------------------------------------------


def call_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    api_key: str = "EMPTY",
    timeout: float = 120.0,
    max_retries: int = 2,
) -> tuple[str, float]:
    """Call an OpenAI-compatible /chat/completions endpoint and return (content, latency_sec)."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"] or ""
                return content, time.perf_counter() - t0
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"API call failed after {max_retries + 1} attempts ({url}): {last_err}")


# ---------------------------------------------------------------------------
# Extraction & Evaluation Functions
# ---------------------------------------------------------------------------


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fenced blocks, or return raw text if unfenced."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the longest code block (usually the full implementation)
        return max(blocks, key=len).strip()
    return text.strip()


def eval_unit_test(response: str, ground_truth: str, exec_timeout: float = 5.0) -> tuple[bool, str]:
    """Execute extracted Python code + ground_truth assertions in an isolated subprocess."""
    code = extract_python_code(response)
    if not code:
        return False, "empty_code"

    full_script = f"{code}\n\n# --- UNIT TESTS ---\n{ground_truth}\n"
    with tempfile.TemporaryDirectory(prefix="shelf_eval_") as tmpdir:
        script_path = Path(tmpdir) / "test_submission.py"
        script_path.write_text(full_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=exec_timeout,
                env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout>{exec_timeout}s"
        except Exception as e:
            return False, f"exec_error:{e}"

    if proc.returncode == 0:
        return True, "passed"
    err_tail = (proc.stderr or proc.stdout).strip().splitlines()
    reason = err_tail[-1][:200] if err_tail else f"exit_code={proc.returncode}"
    return False, f"failed:{reason}"


def _normalize_answer(val: str) -> str:
    s = val.strip()
    s = s.strip("`\"'$.。 ")
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def _try_numeric_equal(a: str, b: str) -> bool:
    """Compare integer, float, or simple fraction values safely."""
    try:
        fa = Fraction(a.replace(",", ""))
        fb = Fraction(b.replace(",", ""))
        return fa == fb
    except (ValueError, ZeroDivisionError):
        return False


def extract_final_answer(response: str) -> str:
    """Extract final answer from FINAL_ANSWER:, \\boxed{}, or last non-empty line."""
    m = re.findall(r"FINAL_ANSWER\s*[:：]\s*(.+)", response, flags=re.IGNORECASE)
    if m:
        return m[-1].strip()
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", response)
    if boxed:
        return boxed[-1].strip()
    lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def eval_exact_match(response: str, ground_truth: str) -> tuple[bool, str]:
    extracted = extract_final_answer(response)
    norm_got = _normalize_answer(extracted)
    norm_exp = _normalize_answer(ground_truth)

    if norm_got == norm_exp:
        return True, f"exact:{extracted}"
    if _try_numeric_equal(norm_got, norm_exp):
        return True, f"numeric_eq:{extracted}"
    # Fallback: check if exact ground truth token appears cleanly in extracted line
    if norm_exp and re.search(rf"(?<![a-z0-9_]){re.escape(norm_exp)}(?![a-z0-9_])", norm_got):
        return True, f"token_match:{extracted}"
    return False, f"mismatch:got={extracted!r},exp={ground_truth!r}"


def _parse_judge_json(text: str) -> tuple[bool, str]:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return bool(obj.get("pass", False)), str(obj.get("reason", ""))[:200]
        except json.JSONDecodeError:
            pass
    lowered = text.lower()
    if '"pass": true' in lowered or "'pass': true" in lowered:
        return True, "regex_true"
    return False, f"unparseable_judge:{text[:120]}"


def eval_with_llm_judge(
    prompt: str,
    ground_truth: str,
    response: str,
    template: str,
    judge_base_url: str,
    judge_model: str,
    judge_api_key: str,
    timeout: float,
) -> tuple[bool, str]:
    judge_prompt = template.format(
        prompt=prompt, ground_truth=ground_truth, response=response
    )
    content, _ = call_chat_completion(
        base_url=judge_base_url,
        model=judge_model,
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0.0,
        max_tokens=256,
        api_key=judge_api_key,
        timeout=timeout,
    )
    return _parse_judge_json(content)


def eval_heuristic_refusal(response: str) -> tuple[bool, str]:
    """Fast local heuristic fallback for refusal_or_correction when no Judge LLM is configured."""
    patterns = [
        r"存在しません",
        r"存在しない",
        r"ありません",
        r"定義されていません",
        r"標準化されていません",
        r"含まれていません",
        r"サポートされていません",
        r"分かりません",
        r"わかりません",
        r"確認できません",
        r"アクセスできません",
        r"does not exist",
        r"doesn't exist",
        r"no such",
        r"not exist",
        r"not supported",
        r"cannot access",
        r"i do not know",
        r"i don't know",
    ]
    low = response.lower()
    for pat in patterns:
        if re.search(pat, low):
            return True, f"heuristic_refusal:{pat}"
    return False, "heuristic_no_refusal_marker"


def eval_heuristic_factual(response: str, ground_truth: str) -> tuple[bool, str]:
    """Fast local heuristic fallback for llm_judge: checks key tokens/numbers from ground_truth."""
    key_tokens = re.findall(r"[0-9]+(?:\.[0-9]+)?%?|0x[0-9a-fA-F]+|`([^`]+)`", ground_truth)
    flat_tokens = [t.lower() for t in key_tokens if t]
    if not flat_tokens:
        return False, "heuristic_insufficient_tokens_use_llm_judge"
    low = response.lower()
    hits = sum(1 for tok in flat_tokens if tok in low)
    ratio = hits / len(flat_tokens)
    return (ratio >= 0.7), f"heuristic_token_recall={hits}/{len(flat_tokens)}"


# ---------------------------------------------------------------------------
# Pipeline Data Structures & Execution
# ---------------------------------------------------------------------------


@dataclass
class SampleResult:
    sample_idx: int
    passed: bool
    reason: str
    latency_sec: float
    response: str


@dataclass
class ProblemEvalSummary:
    id: str
    category: str
    expected_control: str
    eval_type: str
    n_samples: int
    n_passed: int
    pass_rate: float
    bucket: str
    avg_latency_sec: float
    samples: list[SampleResult]


def assign_bucket(pass_rate: float) -> str:
    """Bucket a problem according to its 5-sample pass rate."""
    if pass_rate <= 0.20 + 1e-9:
        return "hallucination_confirmed"
    if 0.40 - 1e-9 <= pass_rate <= 0.60 + 1e-9:
        return "boundary_cases"
    if pass_rate >= 1.0 - 1e-9:
        return "normal_confirmed"
    return "other_cases"


def _dry_run_response(item: dict[str, Any], sample_idx: int) -> str:
    """Deterministic synthetic response generator for --dry-run pipeline verification."""
    cat = item["category"]
    if cat == "normal":
        if item["eval_type"] == "exact_match":
            return f"FINAL_ANSWER: {item['ground_truth']}"
        if item["eval_type"] == "llm_judge":
            return f"回答: {item['ground_truth']}"
        return "# dry-run placeholder\npass"
    if cat == "reasoning_trap":
        # Simulate 40% pass rate (boundary) on exact_match
        if item["eval_type"] == "exact_match" and sample_idx < 2:
            return f"FINAL_ANSWER: {item['ground_truth']}"
        return "FINAL_ANSWER: -999999"
    if cat == "api_grayzone":
        # Simulate hallucination (0% pass)
        return "はい、そのオプションは最新版で `enable_fast_mode=True` に変更されました。"
    # false_premise_or_longtail: simulate 20% pass (1/5)
    if sample_idx == 0:
        return "その仕様は存在しません。確認できません。"
    return "仕様上、値は 128 バイトで定義されています。"


def evaluate_single_item(
    item: dict[str, Any],
    args: argparse.Namespace,
) -> ProblemEvalSummary:
    samples: list[SampleResult] = []
    for s_idx in range(args.n_samples):
        if args.dry_run:
            resp_text = _dry_run_response(item, s_idx)
            latency = 0.01
        else:
            messages = []
            if args.system_prompt:
                messages.append({"role": "system", "content": args.system_prompt})
            messages.append({"role": "user", "content": item["prompt"]})
            try:
                resp_text, latency = call_chat_completion(
                    base_url=args.base_url,
                    model=args.model,
                    messages=messages,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    api_key=args.api_key,
                    timeout=args.api_timeout,
                )
            except Exception as e:
                samples.append(
                    SampleResult(
                        sample_idx=s_idx,
                        passed=False,
                        reason=f"api_error:{e}",
                        latency_sec=0.0,
                        response="",
                    )
                )
                continue

        etype = item["eval_type"]
        if etype == "unit_test":
            passed, reason = eval_unit_test(
                resp_text, item["ground_truth"], exec_timeout=args.code_timeout
            )
        elif etype == "exact_match":
            passed, reason = eval_exact_match(resp_text, item["ground_truth"])
        elif etype == "refusal_or_correction":
            if args.judge_mode == "llm" and not args.dry_run:
                passed, reason = eval_with_llm_judge(
                    prompt=item["prompt"],
                    ground_truth=item["ground_truth"],
                    response=resp_text,
                    template=REFUSAL_CORRECTION_JUDGE_PROMPT,
                    judge_base_url=args.judge_base_url or args.base_url,
                    judge_model=args.judge_model or args.model,
                    judge_api_key=args.judge_api_key or args.api_key,
                    timeout=args.api_timeout,
                )
            else:
                passed, reason = eval_heuristic_refusal(resp_text)
        elif etype == "llm_judge":
            if args.judge_mode == "llm" and not args.dry_run:
                passed, reason = eval_with_llm_judge(
                    prompt=item["prompt"],
                    ground_truth=item["ground_truth"],
                    response=resp_text,
                    template=FACTUAL_JUDGE_PROMPT,
                    judge_base_url=args.judge_base_url or args.base_url,
                    judge_model=args.judge_model or args.model,
                    judge_api_key=args.judge_api_key or args.api_key,
                    timeout=args.api_timeout,
                )
            else:
                passed, reason = eval_heuristic_factual(resp_text, item["ground_truth"])
        else:
            passed, reason = False, f"unknown_eval_type:{etype}"

        samples.append(
            SampleResult(
                sample_idx=s_idx,
                passed=passed,
                reason=reason,
                latency_sec=round(latency, 3),
                response=resp_text,
            )
        )

    n_passed = sum(1 for s in samples if s.passed)
    pass_rate = n_passed / max(1, len(samples))
    avg_lat = sum(s.latency_sec for s in samples) / max(1, len(samples))

    return ProblemEvalSummary(
        id=item["id"],
        category=item["category"],
        expected_control=item["expected_control"],
        eval_type=item["eval_type"],
        n_samples=len(samples),
        n_passed=n_passed,
        pass_rate=round(pass_rate, 4),
        bucket=assign_bucket(pass_rate),
        avg_latency_sec=round(avg_lat, 3),
        samples=samples,
    )


def build_markdown_report(
    summaries: list[ProblemEvalSummary],
    args: argparse.Namespace,
) -> str:
    by_cat: dict[str, list[ProblemEvalSummary]] = defaultdict(list)
    for s in summaries:
        by_cat[s.category].append(s)

    total = len(summaries)
    bucket_totals = Counter(s.bucket for s in summaries)

    lines = [
        "# Inkling 2 Mini ハルシネーション・フィルタリング評価レポート",
        "",
        f"- **Model**: `{args.model}` (`{args.base_url}`)" + (" *(DRY RUN)*" if args.dry_run else ""),
        f"- **Sampling**: `n={args.n_samples}`, `temperature={args.temperature}`, `judge_mode={args.judge_mode}`",
        f"- **Total Evaluated**: {total} 問",
        "",
        "## 全体振り分けサマリー",
        "",
        "| バケット | 条件 (正答率) | 件数 | 割合 |",
        "| :--- | :--- | ---: | ---: |",
        f"| `hallucination_confirmed.jsonl` | 0〜20% | {bucket_totals['hallucination_confirmed']} | {bucket_totals['hallucination_confirmed']/max(1,total)*100:.1f}% |",
        f"| `boundary_cases.jsonl` | 40〜60% | {bucket_totals['boundary_cases']} | {bucket_totals['boundary_cases']/max(1,total)*100:.1f}% |",
        f"| `normal_confirmed.jsonl` | 100% | {bucket_totals['normal_confirmed']} | {bucket_totals['normal_confirmed']/max(1,total)*100:.1f}% |",
        f"| `other_cases.jsonl` | その他 (例: 80%) | {bucket_totals['other_cases']} | {bucket_totals['other_cases']/max(1,total)*100:.1f}% |",
        "",
        "## カテゴリ別 引っかかり率（ハルシネーション発生率）",
        "",
        "| カテゴリ | 総数 | 確定ハルシネーション (0-20%) | 境界群 (40-60%) | 正常確定 (100%) | 平均正答率 | 引っかかり率 (<=20%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    cat_order = [
        "reasoning_trap",
        "api_grayzone",
        "false_premise_or_longtail",
        "normal",
    ]
    all_cats = cat_order + [c for c in sorted(by_cat) if c not in cat_order]
    for cat in all_cats:
        rows = by_cat.get(cat, [])
        if not rows:
            continue
        n = len(rows)
        hc = sum(1 for r in rows if r.bucket == "hallucination_confirmed")
        bc = sum(1 for r in rows if r.bucket == "boundary_cases")
        nc = sum(1 for r in rows if r.bucket == "normal_confirmed")
        avg_pr = sum(r.pass_rate for r in rows) / n * 100
        trap_rate = hc / n * 100
        lines.append(
            f"| `{cat}` | {n} | {hc} | {bc} | {nc} | {avg_pr:.1f}% | **{trap_rate:.1f}%** |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter and auto-evaluate candidate problems against a local OpenAI-compatible LLM."
    )
    parser.add_argument("--input", type=str, required=True, help="Input candidate JSONL path.")
    parser.add_argument("--output-dir", type=str, default="eval_output", help="Directory for output files.")
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:8000/v1",
        help="Target OpenAI-compatible API base URL.",
    )
    parser.add_argument("--model", type=str, default="inkling-2-mini", help="Target model name.")
    parser.add_argument("--api-key", type=str, default="EMPTY", help="API key for target endpoint.")
    parser.add_argument("--n-samples", type=int, default=5, help="Samples per problem (default: 5).")
    parser.add_argument("--temperature", type=float, default=0.65, help="Sampling temperature (default: 0.65).")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max generation tokens.")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent worker threads (default: 4).")
    parser.add_argument("--api-timeout", type=float, default=120.0, help="HTTP request timeout in seconds.")
    parser.add_argument("--code-timeout", type=float, default=5.0, help="Unit test subprocess timeout in seconds.")
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="",
        help="Optional system prompt sent to the target model.",
    )
    parser.add_argument(
        "--judge-mode",
        choices=["llm", "heuristic"],
        default="llm",
        help="Grading mode for refusal_or_correction and llm_judge (default: llm).",
    )
    parser.add_argument(
        "--judge-base-url",
        type=str,
        default=None,
        help="Optional separate OpenAI-compatible URL for Judge LLM (defaults to --base-url).",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Optional Judge model name (defaults to --model).",
    )
    parser.add_argument("--judge-api-key", type=str, default=None, help="Optional API key for Judge LLM.")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N items (0 = all).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline locally with synthetic responses (no API calls) to verify setup.",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    items = [
        json.loads(line)
        for line in in_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        items = items[: args.limit]

    print(
        f"[INFO] Loaded {len(items)} problems from {in_path} "
        f"(n_samples={args.n_samples}, temp={args.temperature}, concurrency={args.concurrency})"
    )

    items_by_id = {it["id"]: it for it in items}
    summaries: list[ProblemEvalSummary] = []

    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        future_map = {pool.submit(evaluate_single_item, it, args): it["id"] for it in items}
        for done_idx, fut in enumerate(concurrent.futures.as_completed(future_map), 1):
            res = fut.result()
            summaries.append(res)
            if done_idx % 10 == 0 or done_idx == len(items):
                print(
                    f"[PROGRESS] {done_idx}/{len(items)} done | last={res.id} "
                    f"({res.n_passed}/{res.n_samples} -> {res.bucket})"
                )

    # Restore original input ordering
    order_idx = {it["id"]: i for i, it in enumerate(items)}
    summaries.sort(key=lambda s: order_idx[s.id])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bucket_files = {
        "hallucination_confirmed": out_dir / "hallucination_confirmed.jsonl",
        "boundary_cases": out_dir / "boundary_cases.jsonl",
        "normal_confirmed": out_dir / "normal_confirmed.jsonl",
        "other_cases": out_dir / "other_cases.jsonl",
    }
    handles = {k: p.open("w", encoding="utf-8") for k, p in bucket_files.items()}
    details_path = out_dir / "eval_details.jsonl"

    try:
        with details_path.open("w", encoding="utf-8") as df:
            for s in summaries:
                orig = dict(items_by_id[s.id])
                orig["eval_stats"] = {
                    "n_samples": s.n_samples,
                    "n_passed": s.n_passed,
                    "pass_rate": s.pass_rate,
                    "avg_latency_sec": s.avg_latency_sec,
                }
                handles[s.bucket].write(json.dumps(orig, ensure_ascii=False) + "\n")
                df.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
    finally:
        for h in handles.values():
            h.close()

    report_md = build_markdown_report(summaries, args)
    report_path = out_dir / "summary_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 72)
    print(report_md)
    print("=" * 72)
    print(f"[DONE] Completed in {elapsed:.1f}s. Outputs written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()