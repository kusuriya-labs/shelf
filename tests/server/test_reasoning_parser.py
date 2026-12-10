#!/usr/bin/env python3
"""Reasoning region split: token-level state machine (no GPU, no model).

The parser is exercised with a byte-level fake tokenizer so the tests cover
multi-byte runes split across tokens without loading a real model.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "apps" / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shelf_chat import reasoning  # noqa: E402
from support import Checker  # noqa: E402

CLOSE = 1001
CLOSE_MULTI = (1002, 1003)


class ByteDecoder:
    """Decode token IDs as UTF-8 bytes; IDs >= 1000 are control tokens."""

    def __call__(self, ids) -> str:
        data = bytes(int(i) for i in ids if int(i) < 1000)
        return data.decode("utf-8", errors="replace")


def token_bytes(token):
    return bytes([token]) if token < 1000 else b""


def tokenize(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def run(ids, *, thinking=True, close=(CLOSE,), chunk_sizes=None):
    parser = reasoning.GenerationRegionParser(
        ByteDecoder(), close, thinking=thinking, token_bytes=token_bytes)
    deltas = []
    if chunk_sizes is None:
        deltas.extend(parser.feed(ids))
    else:
        position = 0
        for size in chunk_sizes:
            deltas.extend(parser.feed(ids[position:position + size]))
            position += size
        deltas.extend(parser.feed(ids[position:]))
    deltas.extend(parser.finalize())
    return parser, deltas


def collect(deltas, region):
    return "".join(delta.text for delta in deltas if delta.region == region)


def main() -> int:
    checker = Checker("reasoning-parser")

    parser, deltas = run([], thinking=True)
    checker.check("empty-generation", parser.reasoning == "" and parser.answer == ""
                  and parser.closed is False, repr(parser.result()))

    ids = tokenize("まず条件を整理する。\n") + [CLOSE] + tokenize("\n\n答えは42です。")
    parser, deltas = run(ids)
    checker.check("closed", parser.closed, repr(parser.result()))
    checker.check("reasoning-text",
                  parser.reasoning == "まず条件を整理する。\n", repr(parser.reasoning))
    checker.check("answer-leading-space-stripped",
                  parser.answer == "答えは42です。", repr(parser.answer))
    checker.check("boundary-not-in-text",
                  "</think>" not in parser.reasoning + parser.answer,
                  repr(parser.reasoning + parser.answer))
    checker.check("deltas-concat",
                  collect(deltas, reasoning.REASONING) == parser.reasoning
                  and collect(deltas, reasoning.ANSWER) == parser.answer,
                  repr(deltas))

    ids = tokenize("thinking") + [CLOSE] + tokenize("answer")
    one_shot, _ = run(ids)
    token_at_a_time, deltas = run(ids, chunk_sizes=[1] * len(ids))
    checker.check("incremental-equals-batch",
                  (one_shot.reasoning, one_shot.answer)
                  == (token_at_a_time.reasoning, token_at_a_time.answer),
                  f"batch={(one_shot.reasoning, one_shot.answer)} "
                  f"incremental={(token_at_a_time.reasoning, token_at_a_time.answer)}")
    checker.check("incremental-deltas-concat",
                  collect(deltas, reasoning.REASONING) == one_shot.reasoning
                  and collect(deltas, reasoning.ANSWER) == one_shot.answer,
                  repr(deltas))

    ids = tokenize("only reasoning, no close")
    parser, deltas = run(ids, chunk_sizes=[3] * 8)
    checker.check("unclosed-is-reasoning-only",
                  parser.reasoning == "only reasoning, no close"
                  and parser.answer == "" and not parser.closed,
                  repr(parser.result()))
    checker.check("unclosed-answer-not-fabricated",
                  collect(deltas, reasoning.ANSWER) == "", repr(deltas))

    ids = [CLOSE] + tokenize("answer only")
    parser, _ = run(ids)
    checker.check("empty-reasoning", parser.reasoning == ""
                  and parser.answer == "answer only", repr(parser.result()))

    ids = tokenize("think") + [CLOSE] + tokenize("   \n\nanswer")
    parser, _ = run(ids)
    checker.check("answer-lstrip", parser.answer == "answer", repr(parser.answer))

    emoji = "😀"
    raw = emoji.encode("utf-8")
    ids = tokenize("絵文字:") + [CLOSE] + [raw[0]] + [raw[1], raw[2], raw[3]] \
        + tokenize("です")
    parser, deltas = run(ids, chunk_sizes=[1] * len(ids))
    checker.check("utf8-split-answer", parser.answer == "😀です", repr(parser.answer))
    checker.check("utf8-split-no-replacement",
                  "\ufffd" not in parser.answer, repr(parser.answer))
    answer_deltas = [d.text for d in deltas if d.region == reasoning.ANSWER]
    checker.check("utf8-held-until-complete",
                  all("\ufffd" not in text for text in answer_deltas),
                  repr(answer_deltas))

    ids = tokenize("think") + list(CLOSE_MULTI) + tokenize("answer")
    parser, _ = run(ids, close=CLOSE_MULTI, chunk_sizes=[1] * len(ids))
    checker.check("multi-token-close", parser.reasoning == "think"
                  and parser.answer == "answer" and parser.closed,
                  repr(parser.result()))

    ids = tokenize("th") + [CLOSE_MULTI[0]] + [CLOSE_MULTI[1]] + tokenize("ans")
    parser, _ = run(ids, close=CLOSE_MULTI, chunk_sizes=[1] * len(ids))
    checker.check("split-close-detected-once",
                  parser.reasoning == "th" and parser.answer == "ans",
                  repr(parser.result()))

    textual = tuple(tokenize("</think>"))
    ids = tokenize("think text") + list(textual) + tokenize("answer")
    parser, deltas = run(ids, close=textual, chunk_sizes=[1] * len(ids))
    checker.check("textual-close-not-leaked",
                  parser.reasoning == "think text" and parser.answer == "answer",
                  repr(parser.result()))
    checker.check("textual-close-deltas-no-leak",
                  collect(deltas, reasoning.REASONING) == "think text"
                  and collect(deltas, reasoning.ANSWER) == "answer",
                  repr(deltas))

    ids = tokenize("think </thi more") + list(textual) + tokenize("ans")
    parser, deltas = run(ids, close=textual, chunk_sizes=[1] * len(ids))
    checker.check("partial-close-false-alarm",
                  parser.reasoning == "think </thi more" and parser.answer == "ans"
                  and collect(deltas, reasoning.REASONING) == "think </thi more"
                  and collect(deltas, reasoning.ANSWER) == "ans",
                  repr(deltas))

    ids = tokenize("think </thi")
    parser, deltas = run(ids, close=textual, chunk_sizes=[1] * len(ids))
    checker.check("partial-close-unclosed-flushed",
                  parser.reasoning == "think </thi" and not parser.closed
                  and collect(deltas, reasoning.REASONING) == "think </thi",
                  repr(deltas))

    ids = tokenize("reason") + [CLOSE] + tokenize("answer")
    parser, deltas = run(ids, chunk_sizes=[6, 1, 6])
    checker.check("boundary-exactly-on-chunk-edge",
                  parser.reasoning == "reason" and parser.answer == "answer",
                  repr(parser.result()))

    ids = tokenize("abcdef") + [CLOSE] + tokenize("ghij")
    first = reasoning.GenerationRegionParser(ByteDecoder(), (CLOSE,))
    second = reasoning.GenerationRegionParser(ByteDecoder(), (CLOSE,))
    first.feed(ids[:2])
    second.feed(ids)
    first.feed(ids[2:])
    first.finalize()
    second.finalize()
    checker.check("independent-parsers",
                  (first.reasoning, first.answer) == ("abcdef", "ghij")
                  and (second.reasoning, second.answer) == ("abcdef", "ghij"),
                  f"first={(first.reasoning, first.answer)} "
                  f"second={(second.reasoning, second.answer)}")

    ids = tokenize("plain answer")
    parser, deltas = run(ids, thinking=False)
    checker.check("non-thinking-is-answer",
                  parser.reasoning == "" and parser.answer == "plain answer"
                  and parser.closed, repr(parser.result()))

    ids = [CLOSE] + tokenize("plain")
    parser, _ = run(ids, thinking=False)
    checker.check("non-thinking-ignores-close-token",
                  parser.answer == "plain" and parser.reasoning == "",
                  repr(parser.result()))

    parser = reasoning.GenerationRegionParser(ByteDecoder(), (CLOSE,))
    parser.feed(tokenize("reason") + [CLOSE] + tokenize("ans"))
    parser.finalize()
    parser.resync(reasoning.ANSWER, "answer")
    checker.check("resync-keeps-regions",
                  parser.answer == "answer" and parser.reasoning == "reason",
                  repr(parser.result()))

    result = reasoning.split_regions(
        ByteDecoder(), tokenize("a") + [CLOSE] + tokenize(" b"), (CLOSE,))
    checker.check("split-regions-helper",
                  result.reasoning == "a" and result.answer == "b"
                  and result.reasoning_tokens == 1,
                  repr(result))

    decoded_tokens = 0

    def counting_bytes(token):
        nonlocal decoded_tokens
        decoded_tokens += 1
        return token_bytes(token)

    long_r = tokenize("R" + "あいうえおabc" * 50)
    long_a = tokenize("\n\nA" + "漢字テストxyz😀🫧" * 80)
    long_ids = long_r + [CLOSE] + long_a
    parser = reasoning.GenerationRegionParser(ByteDecoder(), (CLOSE,), token_bytes=counting_bytes)
    deltas = []
    for tok in long_ids:
        deltas.extend(parser.feed((tok,)))
    deltas.extend(parser.finalize())
    ref = reasoning.split_regions(ByteDecoder(), long_ids, (CLOSE,))
    checker.check("linear-decode-parity",
                  parser.reasoning == ref.reasoning and parser.answer == ref.answer
                  and collect(deltas, reasoning.REASONING) == ref.reasoning
                  and collect(deltas, reasoning.ANSWER) == ref.answer,
                  f"r_match={parser.reasoning == ref.reasoning} a_match={parser.answer == ref.answer}")
    checker.check("linear-decode-budget",
                  decoded_tokens == len(long_ids) - 1,
                  f"decoded_tokens={decoded_tokens} n={len(long_ids)}")

    def sp_decode(chunk) -> str:
        pieces = []
        for token in chunk:
            if token == 999:
                continue
            pieces.append(" hello" if token == 1 else " world" if token == 2 else "\n")
        out = "".join(pieces)
        return out[1:] if out.startswith(" ") else out

    sp_r = [1, 2, 999, 1, 2] * 12
    sp_a = [3, 3, 1, 2, 999, 1, 2] * 12
    sp_ids = sp_r + [CLOSE] + sp_a
    sp_parser = reasoning.GenerationRegionParser(sp_decode, (CLOSE,))
    sp_deltas = []
    for tok in sp_ids:
        sp_deltas.extend(sp_parser.feed((tok,)))
    sp_deltas.extend(sp_parser.finalize())
    sp_ref = reasoning.split_regions(sp_decode, sp_ids, (CLOSE,))
    checker.check("sentencepiece-window-parity",
                  sp_parser.reasoning == sp_ref.reasoning
                  and sp_parser.answer == sp_ref.answer
                  and collect(sp_deltas, reasoning.REASONING) == sp_ref.reasoning
                  and collect(sp_deltas, reasoning.ANSWER) == sp_ref.answer,
                  f"got={(sp_parser.reasoning[:30], sp_parser.answer[:30])} ref={(sp_ref.reasoning[:30], sp_ref.answer[:30])}")

    mixed_ids = (
        tokenize("開始🫧") + [0xFF] + tokenize("継続😀" * 15)
        + [CLOSE]
        + tokenize("　 \n") + tokenize("🫧回答") + [0xFF] + tokenize("終😀" * 15)
    )
    m_parser, m_deltas = run(mixed_ids, chunk_sizes=[1] * len(mixed_ids))
    m_ref = reasoning.split_regions(ByteDecoder(), mixed_ids, (CLOSE,))
    checker.check("utf8-invalid-byte-window-parity",
                  m_parser.reasoning == m_ref.reasoning
                  and m_parser.answer == m_ref.answer
                  and collect(m_deltas, reasoning.REASONING) == m_ref.reasoning
                  and collect(m_deltas, reasoning.ANSWER) == m_ref.answer,
                  repr((m_parser.reasoning[:20], m_parser.answer[:20])))

    def non_monotonic_decode(chunk) -> str:
        text = ByteDecoder()(chunk)
        return text.replace(" .", ".")

    nm_ids = tokenize("hello . world .")
    nm_parser = reasoning.GenerationRegionParser(non_monotonic_decode, (CLOSE,), thinking=False)
    nm_deltas = []
    for tok in nm_ids:
        nm_deltas.extend(nm_parser.feed((tok,)))
    nm_deltas.extend(nm_parser.finalize())
    checker.check("non-monotonic-fallback",
                  collect(nm_deltas, reasoning.ANSWER) == nm_parser.answer == "hello. world.",
                  repr(nm_parser.answer))

    mixed = "é漢🫧e\u0301\ufffd"
    parser = reasoning.GenerationRegionParser(ByteDecoder(), (CLOSE,), token_bytes=token_bytes)
    deltas = []
    for token in tokenize(mixed):
        deltas.extend(parser.feed([token]))
    checker.check("literal-replacement", collect(deltas, reasoning.REASONING) == mixed, repr(deltas))
    parser.feed([CLOSE] + tokenize(" \t　"))
    parser.resync(reasoning.ANSWER, "")
    first = parser.feed(tokenize("答"))
    parser.resync(reasoning.ANSWER, "答")
    tail = parser.feed(tokenize(" 案")) + parser.finalize()
    checker.check("resync-mid-answer", collect(first + tail, reasoning.ANSWER) == "答 案"
                  and parser.answer == "答 案", repr(tail))

    parser = reasoning.GenerationRegionParser(ByteDecoder(), (CLOSE,), token_bytes=token_bytes)
    parser.feed(tokenize("reason"))
    parser.resync(reasoning.ANSWER, "ans")
    tail = parser.feed([CLOSE] + tokenize(" answer")) + parser.finalize()
    checker.check("resync-before-close", parser.answer == "answer"
                  and collect(tail, reasoning.ANSWER) == "wer", repr(tail))

    for suffix in ("x", "aba", "abab   "):
        raw = tokenize("ab" + suffix)
        parser, deltas = run(raw, close=tuple(tokenize("abab")), chunk_sizes=[1] * len(raw))
        before, separator, after = ("ab" + suffix).partition("abab")
        checker.check("overlapping-close-" + suffix, parser.closed == bool(separator)
                      and collect(deltas, reasoning.REASONING) == before
                      and collect(deltas, reasoning.ANSWER) == after.lstrip(), repr(deltas))

    parser = reasoning.GenerationRegionParser(ByteDecoder(), (), token_bytes=token_bytes)
    empty = reasoning.split_regions(ByteDecoder(), [], (CLOSE,))
    checker.check("initial-result", parser.result() == empty
                  and empty == reasoning.RegionText("", "", False, 0, 0), repr(empty))
    events = parser.feed(tokenize("abc"))
    checker.check("empty-feed", parser.feed([]) == [], repr(parser.result()))
    events += parser.finalize()
    checker.check("empty-close", not parser.closed and parser.reasoning_tokens == 0
                  and parser.answer_tokens == 0 and parser.token_count == 3
                  and collect(events, reasoning.REASONING) == parser.reasoning == "abc",
                  repr(parser.result()))
    for label, operation in (("feed", lambda: parser.feed([1])), ("finalize", parser.finalize)):
        try:
            operation()
        except RuntimeError:
            checker.check(label + "-after-finalize", True)
        else:
            checker.check(label + "-after-finalize", False, "expected RuntimeError")

    for close in ((CLOSE,), CLOSE_MULTI):
        for before, after in (("think", ""), ("", "answer"), ("think", "answer")):
            ids = tokenize(before) + list(close) + tokenize(after)
            parser, deltas = run(ids, close=close, chunk_sizes=[1] * len(ids))
            checker.check(f"boundary-counts-{len(close)}-{before}-{after}",
                          parser.closed and parser.token_count == len(ids)
                          and parser.reasoning_tokens == len(before) and parser.answer_tokens == len(after)
                          and collect(deltas, reasoning.REASONING) == parser.text(reasoning.REASONING) == before
                          and collect(deltas, reasoning.ANSWER) == parser.emitted(reasoning.ANSWER) == after,
                          repr(parser.result()))
    parser, _ = run([CLOSE] + tokenize("plain"), thinking=False)
    checker.check("non-thinking-counts-all-ids",
                  parser.reasoning_tokens == 0 and parser.answer_tokens == parser.token_count == 6,
                  repr(parser.result()))

    return checker.done()


if __name__ == "__main__":
    sys.exit(main())
