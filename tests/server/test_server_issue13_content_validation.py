#!/usr/bin/env python3
"""Issue #13 回帰: 非文字列の content part.text を 400 で拒否すること。

GPU やモデルを必要としないプロトコル層の単体テスト。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/apps/server"), str(ROOT / "src/apps/common"),
                str(Path(__file__).resolve().parent)]

from serverlib.openai_protocol import (  # noqa: E402
    OpenAIProtocolError, content_to_text, parse_chat_request)
from support import Checker  # noqa: E402


def request(content):
    return parse_chat_request(
        {"model": "shelf",
         "messages": [{"role": "user", "content": content}]})


def expect_rejected(checker, label, call):
    try:
        call()
    except OpenAIProtocolError as exc:
        checker.check(label,
                      exc.param == "messages" and exc.status == 400
                      and exc.code == "invalid_request",
                      repr(exc))
    else:
        checker.check(label, False, "400 ではなく受け入れられた")


def run(checker):
    for bad in (None, 123, {"a": 1}, True, [1]):
        label = f"{type(bad).__name__}-{bad!r}"
        expect_rejected(checker, f"direct-{label}",
                        lambda bad=bad: content_to_text(
                            [{"type": "text", "text": bad}]))
        expect_rejected(checker, f"parse-{label}",
                        lambda bad=bad: request(
                            [{"type": "text", "text": bad}]))

    expect_rejected(checker, "direct-no-type",
                    lambda: content_to_text([{"text": None}]))
    expect_rejected(checker, "parse-no-type",
                    lambda: request([{"text": None}]))

    for bad_list in (["hello"], [1], [["nested"]], [{"text": "a"}, "b"],
                     [{"type": "text"}], [{"text": "a"}, [1]]):
        label = f"list-{bad_list!r}"
        expect_rejected(checker, f"direct-{label}",
                        lambda bad_list=bad_list: content_to_text(bad_list))
        expect_rejected(checker, f"parse-{label}",
                        lambda bad_list=bad_list: request(bad_list))

    checker.check("accept-str-parts",
                  content_to_text([{"type": "text", "text": "hello"},
                                   {"text": " world"}]) == "hello world", "")
    checker.check("accept-plain-string", content_to_text("hi") == "hi", "")
    checker.check("accept-none", content_to_text(None) == "", "")
    checker.check("accept-empty-list", content_to_text([]) == "", "")
    checker.check("accept-valid-payload",
                  request([{"type": "text", "text": "hello"}]).model == "shelf", "")


def main():
    checker = Checker("server-issue13-content-validation")
    run(checker)
    return checker.done()


if __name__ == "__main__":
    sys.exit(main())
