#!/usr/bin/env python3
"""MTP serve の prefix cache 復元を確認する。

環境変数:
    SHELF_MODEL_DIR_MTP      対象 checkpoint
    SHELF_MTP_PREFIX_DEVICES device list（default 0,1）
    SHELF_MTP_PREFIX_TP      tensor parallel（default 1）
    SHELF_MTP_PREFIX_EP      expert parallel（default 2）

通常のチャンク幅で短い共有 prefix の検出を確認する。復元の厳密比較では prefill を
同じページ幅に固定し、両側ともページ境界を守る直列 verify を使う。参照側は最後の
チェックポイント 1 個だけを保持するので、別の suffix が来るたびに先頭から再計算する。
同じチャンク幅のキャッシュ無効時とも生成 ID を照合する。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from support import Checker, ComputeHarness, prompt_ids  # noqa: E402


def model_dir() -> Path:
    env = os.environ.get("SHELF_MODEL_DIR_MTP") or os.environ.get("SHELF_MODEL_DIR")
    if env:
        return Path(env)
    return (Path(__file__).resolve().parents[2]
            / "models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw")


def generate(harness: ComputeHarness, request_id: int, prompt: list[int],
             *, cross_output_page: bool = False) -> dict:
    harness.send({
        "op": "generate",
        "request_id": request_id,
        "input_ids": prompt,
        "max_new_tokens": 32 if cross_output_page else 16,
        "ignore_eos": cross_output_page,
        "temperature": 0.0,
    })
    while True:
        event = harness.recv(timeout=900.0)
        if event.get("event") == "error":
            raise RuntimeError(event)
        if event.get("event") == "done":
            return event


def replay_branches(options: dict, branches: list[list[int]], checkpoints: int) -> list[dict]:
    with ComputeHarness(**options, prefix_cache_checkpoints=checkpoints) as harness:
        harness.wait_ready(timeout=1200.0)
        return [generate(harness, i + 1, prompt) for i, prompt in enumerate(branches)]


def main() -> int:
    checker = Checker("compute-mtp-prefix")
    model = model_dir()
    os.environ["SHELF_MODEL_DIR"] = str(model)
    prefix_text = "This is a stable shared system document used for prefix caching. " * 260
    prefix = prompt_ids(prefix_text)
    first_prompt = prefix + prompt_ids("Count from 1 to 20: 1, 2, 3,")
    second_prompt = prefix + prompt_ids("Count from 20 to 1: 20, 19, 18,")
    short_prompt = prompt_ids("Shelf keeps the tail checkpoint for an identical short request. " * 40)

    background = "Each entry in this register contains a district and its access instructions. " * 12
    district = "East district. " + "Visitors should check the opening hours before arrival. " * 4
    instruction = " Reply with exactly the three words: red green blue."
    entries = ["North district. " + "Take the first exit at the roundabout. " * 3,
               district + "Entrance A. ", "South district. " + "Follow the road down to the river. " * 3,
               district + "Entrance B. ", district + "Entrance C. "]
    branches = [prompt_ids(background + entry + instruction) for entry in entries]

    def shared_boundary(left: list[int], right: list[int]) -> int:
        matched = next(i for i, (a, b) in enumerate(zip(left, right)) if a != b)
        return matched // 16 * 16

    parent = shared_boundary(branches[0], branches[1])
    child = shared_boundary(branches[1], branches[3])
    assert 64 <= parent < child < max(map(len, branches)) < 2048
    expected_restores = [0, 0, parent, parent, child]
    options = dict(
        model_path=model,
        auto_arena=True,
        max_seq_len=8192,
        max_concurrent_requests=1,
        max_num_batched_tokens=2048,
        prefix_cache_strategy="radix",
        prefix_cache_save_interval=16384,
        devices=os.environ.get("SHELF_MTP_PREFIX_DEVICES", "0,1"),
        tp=int(os.environ.get("SHELF_MTP_PREFIX_TP", "1")),
        ep=int(os.environ.get("SHELF_MTP_PREFIX_EP", "2")),
        mtp=True,
        mtp_drafts=3,
        mtp_window=4096,
        mtp_sink=64,
        kv_cache_dtype="rotg4:k5v4",
    )
    harness = ComputeHarness(**options)
    try:
        harness.start()
        harness.wait_ready(timeout=1200.0)
        done = {}
        for request_id, prompt in ((1, first_prompt), (2, second_prompt),
                                   (3, first_prompt), (4, short_prompt),
                                   (5, short_prompt)):
            done[request_id] = generate(harness, request_id, prompt,
                                        cross_output_page=request_id == 1)
        checker.check("first-completed", 1 in done, repr(done))
        checker.check("second-completed", 2 in done, repr(done))
        checker.check("third-completed", 3 in done, repr(done))
        checker.check("first-no-restore", done.get(1, {}).get("restored_tokens") == 0,
                      repr(done.get(1)))
        restored = int(done.get(2, {}).get("restored_tokens", 0))
        checker.check("second-restored", restored > 0, repr(done.get(2)))
        checker.check("second-prefill-shorter",
                      done.get(2, {}).get("prefill_tokens", 1 << 30) < len(second_prompt),
                      repr(done.get(2)))
        repeat_restored = int(done.get(3, {}).get("restored_tokens", 0))
        checker.check("repeat-restored", repeat_restored > 0, repr(done.get(3)))
        checker.check("repeat-prefill-shorter",
                      done.get(3, {}).get("prefill_tokens", 1 << 30) < len(first_prompt),
                      repr(done.get(3)))
        checker.check("short-first-no-restore",
                      done.get(4, {}).get("restored_tokens") == 0,
                      repr(done.get(4)))
        short_restored = int(done.get(5, {}).get("restored_tokens", 0))
        checker.check("short-repeat-restored", short_restored > 0, repr(done.get(5)))
        checker.check("short-repeat-prefill-shorter",
                      done.get(5, {}).get("prefill_tokens", 1 << 30) < len(short_prompt),
                      repr(done.get(5)))
        continuation = first_prompt + done[1]["generated_ids"]
        done[6] = generate(harness, 6, continuation)
        checker.check("continuation-completed", 6 in done, repr(done))
        checker.check("continuation-restored",
                      int(done.get(6, {}).get("restored_tokens", 0)) > len(first_prompt),
                      repr(done.get(6)))
        for i, (prompt, expected) in enumerate(zip(branches, expected_restores)):
            event = generate(harness, 7 + i, prompt)
            restored = event.get("restored_tokens")
            checker.check(f"branch-{i + 1}-restored-{expected}", restored == expected, repr(event))
    finally:
        harness.close()

    replay_options = {**options, "prefill_chunk": 16, "prefix_cache_save_interval": 16}
    with patch.dict(os.environ, {"SHELF_MTP_FUSED_VERIFY": "0", "SHELF_QWEN4_35B_MEGAKERNEL": "0",
                                 "SHELF_GDN_RECURRENCE_EXACT": "1"}):
        warm = replay_branches(replay_options, branches, 16)
        cold = replay_branches(replay_options, branches, 1)
        disabled = replay_branches({**replay_options, "prefix_cache_enabled": False}, branches, 1)
    for i, (hit, reference, off) in enumerate(zip(warm, cold, disabled)):
        checker.check(f"branch-{i + 1}-reference-cold", reference["restored_tokens"] == 0, repr(reference))
        if i in (2, 4):
            checker.check(f"branch-{i + 1}-replay-position", hit["restored_tokens"] == expected_restores[i],
                          repr(hit))
        checker.check(f"branch-{i + 1}-replay-ids",
                      bool(hit["generated_ids"]) and hit["generated_ids"] == reference["generated_ids"],
                      f"warm={hit['generated_ids']} cold={reference['generated_ids']}")
        checker.check(f"branch-{i + 1}-cache-off-ids",
                      off["restored_tokens"] == 0 and off["generated_ids"] == hit["generated_ids"], repr(off))
    return checker.done()


if __name__ == "__main__":
    raise SystemExit(main())
