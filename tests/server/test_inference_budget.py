#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from support import Checker, ensure_chat_import, model_dir

codec = ensure_chat_import()

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "apps" / "server"))

from serverlib.chat_service import ChatService
from serverlib.openai_protocol import (
    DEFAULT_ANSWER_RESERVE_TOKENS,
    OpenAIProtocolError,
    parse_chat_request,
    resolve_thinking_budget,
)
from serverlib.responses_protocol import parse_responses_request

BASE_BUDGET = 32768
LARGE_CONTEXT_TOKENS = 262144
LARGE_BUDGET = 65536
CEILING = max(BASE_BUDGET, LARGE_BUDGET)

MESSAGES = [{"role": "user", "content": "2+2は？"}]


class FakeTokenizer:
    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
        **kwargs,
    ):
        return [1, 248068, 2] if enable_thinking else [1, 248068, 248069, 2]

    def encode(self, text, add_special_tokens=False):
        if text == "<think>":
            return [248068]
        if text == "</think>":
            return [248069]
        return [101, 102, 103]

    def decode(self, ids, skip_special_tokens=False):
        mapping = {248068: "<think>", 248069: "</think>", 101: "wrap", 102: " ", 103: "up"}
        return "".join(mapping.get(int(i), "x") for i in ids)


def body(**extra) -> dict:
    return {"model": "shelf", "messages": MESSAGES, **extra}


def parse(checked, name, payload, expected, *, error_param=None):
    try:
        request = parse_chat_request(
            payload, inference_budget_tokens=CEILING)
    except OpenAIProtocolError as exc:
        checked.check(name, expected is None and (error_param is None or exc.param == error_param),
                      f"rejected {exc.code}, param={exc.param}")
        return
    if expected is None:
        checked.check(name, False, "accepted")
        return
    checked.check(name, request.max_new_tokens == expected,
                  f"{request.max_new_tokens} != {expected}")


def main() -> int:
    checked = Checker("inference-budget")
    checked.check("tokenizer-batch-encoding", codec._flatten_ids({"input_ids": [[1, 2]]}) == [1, 2], "")

    checked.check("default-no-implicit-thinking-cap",
                  resolve_thinking_budget(BASE_BUDGET) == (0, 0),
                  str(resolve_thinking_budget(BASE_BUDGET)))
    checked.check("default-large-no-implicit-thinking-cap",
                  resolve_thinking_budget(LARGE_BUDGET) == (0, 0),
                  str(resolve_thinking_budget(LARGE_BUDGET)))
    checked.check("explicit-thinking-budget-separated-from-answer-reserve",
                  resolve_thinking_budget(BASE_BUDGET, requested_reasoning_budget=4096)
                  == (4096, DEFAULT_ANSWER_RESERVE_TOKENS),
                  str(resolve_thinking_budget(BASE_BUDGET, requested_reasoning_budget=4096)))
    checked.check("explicit-thinking-budget-preserves-answer-reserve",
                  resolve_thinking_budget(5000, requested_reasoning_budget=4096)
                  == (2951, DEFAULT_ANSWER_RESERVE_TOKENS),
                  str(resolve_thinking_budget(5000, requested_reasoning_budget=4096)))
    checked.check("explicit-zero-answer-reserve-allows-full-thinking",
                  resolve_thinking_budget(5000, requested_reasoning_budget=4096, requested_answer_reserve=0)
                  == (4096, 0),
                  str(resolve_thinking_budget(5000, requested_reasoning_budget=4096, requested_answer_reserve=0)))
    checked.check("small-max-tokens-clamps-default-reserve-safely",
                  resolve_thinking_budget(512, requested_reasoning_budget=256) == (255, 256),
                  str(resolve_thinking_budget(512, requested_reasoning_budget=256)))
    for limit in (0, -5):
        for cap in (None, 4096):
            actual = resolve_thinking_budget(limit, requested_reasoning_budget=cap)
            checked.check(f"nonpositive-limit-{limit}-cap-{cap}", actual == (0, 0), repr(actual))
    for limit, expected in ((3, (1, 1)), (2, (1, 0)), (1, (1, 0))):
        actual = resolve_thinking_budget(limit, requested_reasoning_budget=100)
        checked.check(f"small-limit-{limit}", actual == expected, f"{actual} != {expected}")
    actual = resolve_thinking_budget(512, requested_reasoning_budget=256, close_length=4)
    checked.check("four-token-close", actual == (252, 256), repr(actual))
    for close_length in (4, 10):
        actual = resolve_thinking_budget(8, requested_reasoning_budget=100, close_length=close_length)
        checked.check(f"single-token-close-fallback-{close_length}", actual == (3, 4), repr(actual))
    checked.check("explicit-zero-thinking-budget-disables-server-default",
                  resolve_thinking_budget(BASE_BUDGET, requested_reasoning_budget=0, default_reasoning_budget=4096)
                  == (0, 0),
                  str(resolve_thinking_budget(BASE_BUDGET, requested_reasoning_budget=0, default_reasoning_budget=4096)))
    checked.check("legacy-reserve-false-disables-server-default",
                  resolve_thinking_budget(BASE_BUDGET, default_reasoning_budget=4096, reserve_answer_tokens=False)
                  == (0, 0),
                  str(resolve_thinking_budget(BASE_BUDGET, default_reasoning_budget=4096, reserve_answer_tokens=False)))
    checked.check("legacy-reserve-true-uses-safe-2048-reserve",
                  resolve_thinking_budget(BASE_BUDGET, reserve_answer_tokens=True)
                  == (BASE_BUDGET - 2049, 2048),
                  str(resolve_thinking_budget(BASE_BUDGET, reserve_answer_tokens=True)))
    checked.check("legacy-reserve-true-skips-when-budget-too-small",
                  resolve_thinking_budget(2048, reserve_answer_tokens=True) == (0, 0),
                  str(resolve_thinking_budget(2048, reserve_answer_tokens=True)))

    parse(checked, "omitted-uses-ceiling", body(), CEILING)
    parse(checked, "requested-above-ceiling-clamped",
          body(max_completion_tokens=100000), CEILING)
    parse(checked, "requested-below-ceiling-kept",
          body(max_completion_tokens=1024), 1024)
    parse(checked, "legacy-max_tokens-clamped",
          body(max_tokens=100000), CEILING)
    parse(checked, "non-positive-rejected",
          body(max_completion_tokens=0), None)
    for field in ("reasoning_budget_tokens", "answer_reserve_tokens"):
        for value in (0, (1 << 32) - 1):
            request = parse_chat_request(body(**{field: value}), inference_budget_tokens=CEILING)
            actual = getattr(request, field)
            checked.check(f"{field}-accepts-{value}", actual == value, repr(actual))
        for value in (-1, 1 << 32, 1.5, True):
            parse(checked, f"{field}-rejects-{value!r}", body(**{field: value}), None, error_param=field)
    for flag in (True, False):
        request = parse_chat_request(body(reserve_answer_tokens=flag), inference_budget_tokens=CEILING)
        checked.check(f"reserve_answer_tokens-accepts-{flag}",
                      request.reserve_answer_tokens is flag, repr(request.reserve_answer_tokens))
    for value in (0, 1, "true"):
        parse(checked, f"reserve_answer_tokens-rejects-{value!r}", body(reserve_answer_tokens=value),
              None, error_param="reserve_answer_tokens")
    parse(checked, "reasoning-close-mode-invalid-rejected", body(reasoning_close_mode="abrupt"), None)
    parse(checked, "reasoning-budget-with-nothink-rejected",
          body(reasoning_budget_tokens=4096, chat_template_kwargs={"enable_thinking": False}),
          None, error_param="reasoning_budget_tokens")
    parse(checked, "reasoning-effort-with-nothink-rejected",
          body(reasoning_effort="low", chat_template_kwargs={"enable_thinking": False}),
          None, error_param="reasoning_effort")
    parse(checked, "post-thinking-with-nothink-rejected",
          body(post_thinking={"temperature": 0.5}, chat_template_kwargs={"enable_thinking": False}),
          None, error_param="post_thinking")
    parse(checked, "zero-reasoning-budget-with-nothink-accepted",
          body(reasoning_budget_tokens=0, chat_template_kwargs={"enable_thinking": False}), CEILING)

    resp_req = parse_responses_request(
        {
            "model": "shelf",
            "input": "2+2は？",
            "reasoning_budget_tokens": 4096,
            "answer_reserve_tokens": 2048,
            "reasoning_close_mode": "hard",
        },
        inference_budget_tokens=CEILING,
    )
    checked.check("responses-accepts-thinking-budget-fields",
                  resp_req.reasoning_budget_tokens == 4096
                  and resp_req.answer_reserve_tokens == 2048
                  and resp_req.reasoning_close_mode == "hard",
                  repr(resp_req))

    fake_tok = FakeTokenizer()
    fake_service = ChatService(
        processor=fake_tok,
        compute=None,
        model_name="shelf",
        max_seq_len=262144,
        inference_budget_tokens=BASE_BUDGET,
        large_context_tokens=LARGE_CONTEXT_TOKENS,
        large_context_inference_budget_tokens=LARGE_BUDGET,
        reasoning_open_token=248068,
        reasoning_close_token=248069,
        reasoning_soft_close_tokens=(101, 102, 103, 248069),
    )
    fake_default = fake_service.prepare(
        parse_chat_request(body(), inference_budget_tokens=fake_service.inference_budget_ceiling)
    )
    checked.check("fake-default-no-forced-cutoff",
                  fake_default.max_new_tokens == BASE_BUDGET
                  and fake_default.reasoning_budget_tokens == 0
                  and fake_default.reasoning_soft_close_tokens == (),
                  repr(fake_default))

    fake_soft = fake_service.prepare(
        parse_chat_request(
            body(reasoning_budget_tokens=4096),
            inference_budget_tokens=fake_service.inference_budget_ceiling,
        )
    )
    checked.check("fake-explicit-budget-uses-soft-close-by-default",
                  fake_soft.reasoning_budget_tokens == 4096
                  and fake_soft.reasoning_soft_close_tokens == (101, 102, 103, 248069),
                  repr(fake_soft))

    fake_hard = fake_service.prepare(
        parse_chat_request(
            body(reasoning_budget_tokens=4096, reasoning_close_mode="hard"),
            inference_budget_tokens=fake_service.inference_budget_ceiling,
        )
    )
    checked.check("fake-explicit-hard-close-clears-soft-tokens",
                  fake_hard.reasoning_budget_tokens == 4096
                  and fake_hard.reasoning_soft_close_tokens == (),
                  repr(fake_hard))

    if not model_dir().is_dir():
        return checked.done()

    processor = codec.load_processor(str(model_dir()))
    capability = codec.reasoning_capability(processor)
    soft_ids = codec.reasoning_soft_close_ids(processor)
    checked.check("probe-reports-close-token",
                  isinstance(capability["close_token"], int)
                  and capability["close_token"] >= 0,
                  repr(capability["detail"]))
    checked.check("soft-close-ids-end-with-close-token",
                  len(soft_ids) >= 2 and soft_ids[-1] == capability["close_token"],
                  repr(soft_ids))

    service = ChatService(
        processor=processor,
        compute=None,
        model_name="shelf",
        max_seq_len=262144,
        inference_budget_tokens=BASE_BUDGET,
        large_context_tokens=LARGE_CONTEXT_TOKENS,
        large_context_inference_budget_tokens=LARGE_BUDGET,
        reasoning_close_token=capability["close_token"],
        reasoning_soft_close_tokens=soft_ids,
    )

    checked.check("budget-under-threshold",
                  service.inference_budget_for(LARGE_CONTEXT_TOKENS) == BASE_BUDGET,
                  "")
    checked.check("budget-over-threshold",
                  service.inference_budget_for(LARGE_CONTEXT_TOKENS + 1) == LARGE_BUDGET,
                  "")
    checked.check("ceiling-is-the-larger-budget",
                  service.inference_budget_ceiling == LARGE_BUDGET, "")

    request = parse_chat_request(body(), inference_budget_tokens=service.inference_budget_ceiling)
    prepared = service.prepare(request)
    checked.check("prepare-small-context-budget",
                  prepared.max_new_tokens == BASE_BUDGET,
                  str(prepared.max_new_tokens))
    checked.check("prepare-default-thinking-unlimited",
                  prepared.reasoning_budget_tokens == 0,
                  str(prepared.reasoning_budget_tokens))
    checked.check("prepare-close-token-forwarded",
                  prepared.reasoning_close_token == capability["close_token"], "")

    budgeted = service.prepare(parse_chat_request(
        body(reasoning_budget_tokens=4096),
        inference_budget_tokens=service.inference_budget_ceiling,
    ))
    checked.check("prepare-explicit-thinking-budget",
                  budgeted.reasoning_budget_tokens == 4096
                  and budgeted.reasoning_soft_close_tokens == soft_ids,
                  repr(budgeted))

    unreserved = service.prepare(parse_chat_request(
        body(reserve_answer_tokens=False), inference_budget_tokens=service.inference_budget_ceiling))
    checked.check("回答予約を外しても入力と生成上限を維持する",
                  unreserved.prompt_ids == prepared.prompt_ids and
                  unreserved.max_new_tokens == prepared.max_new_tokens and
                  unreserved.reasoning_budget_tokens == 0, "")

    long_messages = [{"role": "user", "content": "語 " * 4000}]
    small_threshold = ChatService(
        processor=processor,
        compute=None,
        model_name="shelf",
        max_seq_len=262144,
        inference_budget_tokens=BASE_BUDGET,
        large_context_tokens=4000,
        large_context_inference_budget_tokens=LARGE_BUDGET,
        reasoning_close_token=capability["close_token"],
        reasoning_soft_close_tokens=soft_ids,
    )
    request = parse_chat_request(
        {"model": "shelf", "messages": long_messages},
        inference_budget_tokens=small_threshold.inference_budget_ceiling)
    prepared = small_threshold.prepare(request)
    prompt_tokens = len(prepared.prompt_ids)
    checked.check("long-prompt-over-threshold", prompt_tokens > 4000,
                  str(prompt_tokens))
    checked.check("prepare-large-context-budget",
                  prepared.max_new_tokens == LARGE_BUDGET,
                  str(prepared.max_new_tokens))
    checked.check("prepare-large-context-thinking-unlimited",
                  prepared.reasoning_budget_tokens == 0,
                  str(prepared.reasoning_budget_tokens))

    request = parse_chat_request(
        body(chat_template_kwargs={"enable_thinking": False}),
        inference_budget_tokens=service.inference_budget_ceiling)
    prepared = service.prepare(request)
    checked.check("thinking-off-has-no-budget",
                  prepared.reasoning_budget_tokens == 0,
                  str(prepared.reasoning_budget_tokens))

    unknown_close = ChatService(
        processor=processor,
        compute=None,
        model_name="shelf",
        max_seq_len=262144,
        inference_budget_tokens=BASE_BUDGET,
        large_context_tokens=LARGE_CONTEXT_TOKENS,
        large_context_inference_budget_tokens=LARGE_BUDGET,
        reasoning_close_token=-1,
    )
    request = parse_chat_request(body(reasoning_budget_tokens=4096),
                                 inference_budget_tokens=BASE_BUDGET)
    prepared = unknown_close.prepare(request)
    checked.check("no-close-token-means-no-thinking-budget",
                  prepared.reasoning_budget_tokens == 0,
                  str(prepared.reasoning_budget_tokens))

    capped = ChatService(
        processor=processor,
        compute=None,
        model_name="shelf",
        max_seq_len=prompt_tokens + 512,
        inference_budget_tokens=BASE_BUDGET,
        large_context_tokens=4000,
        large_context_inference_budget_tokens=LARGE_BUDGET,
        reasoning_close_token=capability["close_token"],
    )
    request = parse_chat_request(
        {"model": "shelf", "messages": long_messages},
        inference_budget_tokens=capped.inference_budget_ceiling)
    prepared = capped.prepare(request)
    checked.check("remaining-window-caps-the-budget",
                  prepared.max_new_tokens == 512, str(prepared.max_new_tokens))
    checked.check("small-remaining-has-no-thinking-cap",
                  prepared.reasoning_budget_tokens == 0,
                  str(prepared.reasoning_budget_tokens))

    return checked.done()


if __name__ == "__main__":
    sys.exit(main())
