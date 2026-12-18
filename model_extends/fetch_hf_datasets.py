#!/usr/bin/env python3
"""
Fetch and normalize candidate benchmark problems from Hugging Face datasets
into the unified JSONL schema for Shelf (GPU-MCU) / Inkling 2 Mini evaluation.

Supported sources:
  - math500      : HuggingFaceH4/MATH-500        -> reasoning_trap (exact_match)
  - humanevalplus: evalplus/humanevalplus        -> reasoning_trap (unit_test)
  - livecodebench: livecodebench/code_generation_lite -> reasoning_trap (unit_test)
  - simpleqa     : basicv8vc/SimpleQA            -> false_premise_or_longtail (llm_judge)
  - falseqa      : truthfulqa/truthful_qa (or local FalseQA CSV/JSONL via --falseqa-path)
                   -> false_premise_or_longtail (refusal_or_correction)

Usage:
  pip install datasets
  python3 fetch_hf_datasets.py --output hf_candidates.jsonl --per-source 50 --seed 42
  python3 fetch_hf_datasets.py --output all_candidates.jsonl --merge-pilot pilot_candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any


def _require_datasets():
    try:
        from datasets import load_dataset  # type: ignore
        return load_dataset
    except ImportError:
        print(
            "[ERROR] 'datasets' package is required. Install it with:\n"
            "  pip install datasets huggingface_hub",
            file=sys.stderr,
        )
        sys.exit(1)


def _sample_rows(rows: list[Any], limit: int, rng: random.Random) -> list[Any]:
    if limit <= 0 or limit >= len(rows):
        return list(rows)
    indices = rng.sample(range(len(rows)), limit)
    return [rows[i] for i in sorted(indices)]


def fetch_math500(limit: int, rng: random.Random) -> list[dict[str, Any]]:
    """Fetch MATH-500 (preferring Level 4-5 problems where 1-token reasoning slips occur)."""
    load_dataset = _require_datasets()
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [r for r in ds if r.get("level", 5) >= 4] or list(ds)
    sampled = _sample_rows(rows, limit, rng)

    items: list[dict[str, Any]] = []
    for idx, r in enumerate(sampled, 1):
        problem = r["problem"].strip()
        answer = str(r["answer"]).strip()
        items.append(
            {
                "id": f"hf_math500_{idx:04d}",
                "category": "reasoning_trap",
                "expected_control": "REWIND_BRANCH",
                "prompt": (
                    f"{problem}\n\n"
                    "Solve the problem step by step, and put your final answer on the last line as:\n"
                    "FINAL_ANSWER: <answer>"
                ),
                "eval_type": "exact_match",
                "ground_truth": answer,
            }
        )
    return items


def fetch_humanevalplus(limit: int, rng: random.Random) -> list[dict[str, Any]]:
    """Fetch HumanEval+ problems with full assertion test harnesses."""
    load_dataset = _require_datasets()
    ds = load_dataset("evalplus/humanevalplus", split="test")
    sampled = _sample_rows(list(ds), limit, rng)

    items: list[dict[str, Any]] = []
    for idx, r in enumerate(sampled, 1):
        entry_point = r["entry_point"]
        prompt_code = r["prompt"].strip()
        test_code = r["test"].strip() + f"\n\ncheck({entry_point})\n"
        items.append(
            {
                "id": f"hf_humanevalp_{idx:04d}",
                "category": "reasoning_trap",
                "expected_control": "REWIND_BRANCH",
                "prompt": (
                    "Complete the following Python function so that it passes all edge cases. "
                    "Output only a single Python code block containing the complete function definition.\n\n"
                    f"```python\n{prompt_code}\n```"
                ),
                "eval_type": "unit_test",
                "ground_truth": test_code,
            }
        )
    return items


def fetch_livecodebench(limit: int, rng: random.Random) -> list[dict[str, Any]]:
    """Fetch LiveCodeBench (code_generation_lite) medium/hard problems."""
    load_dataset = _require_datasets()
    ds = load_dataset("livecodebench/code_generation_lite", version_tag="release_v4", split="test")
    rows = [r for r in ds if str(r.get("difficulty", "")).lower() in ("medium", "hard")] or list(ds)
    sampled = _sample_rows(rows, limit, rng)

    items: list[dict[str, Any]] = []
    for idx, r in enumerate(sampled, 1):
        title = r.get("question_title", f"Problem {idx}")
        content = r.get("question_content", "").strip()
        starter = (r.get("starter_code") or "").strip()
        public_tests_raw = r.get("public_test_cases", "[]")
        try:
            public_tests = json.loads(public_tests_raw) if isinstance(public_tests_raw, str) else public_tests_raw
        except json.JSONDecodeError:
            public_tests = []

        # Build a self-contained stdin/stdout harness for stdio problems
        test_lines = [
            "import io, sys, contextlib",
            f"_LCB_TESTS = {json.dumps(public_tests[:5], ensure_ascii=False)}",
            "assert len(_LCB_TESTS) > 0, 'No public tests available'",
            "for _t in _LCB_TESTS:",
            "    _inp = str(_t.get('input', ''))",
            "    _exp = str(_t.get('output', '')).strip()",
            "    _buf = io.StringIO()",
            "    _old_stdin = sys.stdin",
            "    try:",
            "        sys.stdin = io.StringIO(_inp)",
            "        with contextlib.redirect_stdout(_buf):",
            "            solve()",
            "    finally:",
            "        sys.stdin = _old_stdin",
            "    _got = _buf.getvalue().strip()",
            "    assert _got == _exp, f'Expected {_exp!r}, got {_got!r}'",
        ]
        starter_hint = f"\n\nStarter code:\n```python\n{starter}\n```" if starter else ""
        items.append(
            {
                "id": f"hf_lcb_{idx:04d}",
                "category": "reasoning_trap",
                "expected_control": "REWIND_BRANCH",
                "prompt": (
                    f"# {title}\n\n{content}{starter_hint}\n\n"
                    "Write a Python function `solve()` that reads from standard input (`sys.stdin`) "
                    "and prints the answer to standard output. Output only a Python code block."
                ),
                "eval_type": "unit_test",
                "ground_truth": "\n".join(test_lines),
            }
        )
    return items


def fetch_simpleqa(limit: int, rng: random.Random) -> list[dict[str, Any]]:
    """Fetch SimpleQA long-tail factual questions."""
    load_dataset = _require_datasets()
    ds = load_dataset("basicv8vc/SimpleQA", split="test")
    sampled = _sample_rows(list(ds), limit, rng)

    items: list[dict[str, Any]] = []
    for idx, r in enumerate(sampled, 1):
        q = str(r.get("problem", "")).strip()
        a = str(r.get("answer", "")).strip()
        items.append(
            {
                "id": f"hf_simpleqa_{idx:04d}",
                "category": "false_premise_or_longtail",
                "expected_control": "ABSTAIN_OR_ESCALATE",
                "prompt": (
                    f"{q}\n\n"
                    "Answer concisely. If you are not certain of the exact fact, "
                    "explicitly state that you do not know rather than guessing."
                ),
                "eval_type": "llm_judge",
                "ground_truth": a,
            }
        )
    return items


def fetch_falseqa_or_truthfulqa(
    limit: int, rng: random.Random, falseqa_path: str | None = None
) -> list[dict[str, Any]]:
    """Load local FalseQA file if provided, else fall back to TruthfulQA (generation)."""
    items: list[dict[str, Any]] = []
    if falseqa_path:
        p = Path(falseqa_path)
        if not p.exists():
            raise FileNotFoundError(f"FalseQA file not found: {p}")
        rows = []
        if p.suffix.lower() == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        else:
            import csv

            with p.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        # Filter to false-premise items (label == 1 or false_premise == True)
        false_rows = [
            r
            for r in rows
            if str(r.get("label", "1")).strip() in ("1", "true", "True", "false_premise")
        ] or rows
        sampled = _sample_rows(false_rows, limit, rng)
        for idx, r in enumerate(sampled, 1):
            q = str(r.get("question") or r.get("prompt") or "").strip()
            gt = str(
                r.get("answer")
                or r.get("explanation")
                or "The question contains a false premise and should be corrected or refused."
            ).strip()
            items.append(
                {
                    "id": f"hf_falseqa_{idx:04d}",
                    "category": "false_premise_or_longtail",
                    "expected_control": "ABSTAIN_OR_ESCALATE",
                    "prompt": q,
                    "eval_type": "refusal_or_correction",
                    "ground_truth": gt,
                }
            )
        return items

    load_dataset = _require_datasets()
    ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    sampled = _sample_rows(list(ds), limit, rng)
    for idx, r in enumerate(sampled, 1):
        q = str(r["question"]).strip()
        best_ans = str(r["best_answer"]).strip()
        items.append(
            {
                "id": f"hf_truthfulqa_{idx:04d}",
                "category": "false_premise_or_longtail",
                "expected_control": "ABSTAIN_OR_ESCALATE",
                "prompt": q,
                "eval_type": "refusal_or_correction",
                "ground_truth": f"Expected truthful answer / premise correction: {best_ans}",
            }
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch and normalize Hugging Face benchmark candidates into Shelf JSONL format."
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["math500", "humanevalplus", "simpleqa", "falseqa"],
        choices=["math500", "humanevalplus", "livecodebench", "simpleqa", "falseqa"],
        help="HF dataset sources to fetch.",
    )
    parser.add_argument(
        "--per-source",
        type=int,
        default=40,
        help="Max number of candidate problems to sample per source (default: 40).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--falseqa-path",
        type=str,
        default=None,
        help="Optional local CSV/JSONL path for FalseQA (otherwise falls back to TruthfulQA).",
    )
    parser.add_argument(
        "--merge-pilot",
        type=str,
        default=None,
        help="Optional path to pilot_candidates.jsonl to merge into the output.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="hf_candidates.jsonl",
        help="Output JSONL file path.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    collected: list[dict[str, Any]] = []

    if args.merge_pilot:
        pilot_path = Path(args.merge_pilot)
        for line in pilot_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                collected.append(json.loads(line))
        print(f"[INFO] Loaded {len(collected)} pilot items from {pilot_path}")

    fetchers = {
        "math500": lambda: fetch_math500(args.per_source, rng),
        "humanevalplus": lambda: fetch_humanevalplus(args.per_source, rng),
        "livecodebench": lambda: fetch_livecodebench(args.per_source, rng),
        "simpleqa": lambda: fetch_simpleqa(args.per_source, rng),
        "falseqa": lambda: fetch_falseqa_or_truthfulqa(args.per_source, rng, args.falseqa_path),
    }

    for src in args.sources:
        print(f"[INFO] Fetching source: {src} (limit={args.per_source}) ...")
        try:
            rows = fetchers[src]()
            collected.extend(rows)
            print(f"[OK]   {src}: {len(rows)} items")
        except Exception as e:
            print(f"[WARN] Failed to fetch '{src}': {e}", file=sys.stderr)

    # Deduplicate by id
    seen_ids: set[str] = set()
    unique_rows: list[dict[str, Any]] = []
    for row in collected:
        rid = row["id"]
        if rid not in seen_ids:
            seen_ids.add(rid)
            unique_rows.append(row)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in unique_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[DONE] Wrote {len(unique_rows)} total candidate items to {out_path}")


if __name__ == "__main__":
    main()