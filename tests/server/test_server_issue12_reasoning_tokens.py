#!/usr/bin/env python3
"""Issue #12 回帰: stop / tool_prefix / grammar 経路でも reasoning_tokens が返ること。

GPU やモデルを必要としない fake compute / fake processor の単体テスト。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/apps/server"), str(ROOT / "src/apps/common"),
                str(Path(__file__).resolve().parent)]

from serverlib.chat_service import ChatService  # noqa: E402
from serverlib.openai_protocol import parse_chat_request  # noqa: E402
from serverlib.responses_protocol import encode_response, parse_responses_request  # noqa: E402
from serverlib.structured_output import GrammarFactory  # noqa: E402
from shelf_chat import codec  # noqa: E402
from support import Checker  # noqa: E402

CLOSE = 1000


class Processor:
    _shelf_reasoning_close_ids = (CLOSE,)

    def apply_chat_template(self, *args, **kwargs):
        return [5000, 5001]

    def decode(self, ids, skip_special_tokens=True):
        return bytes(int(x) for x in ids if int(x) < 256).decode("utf-8", errors="replace")

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


class Compute:
    def __init__(self, ids):
        self.ids = list(ids)

    async def shutdown(self):
        pass

    async def generate(self, *args, **kwargs):
        return {"generated_ids": list(self.ids), "finish_reason": "stop",
                "restored_tokens": 0}

    async def generate_stream(self, *args, **kwargs):
        for token_id in self.ids:
            await asyncio.sleep(0)
            yield {"token_id": token_id}
        yield {"done": {"generated_ids": list(self.ids),
                        "finish_reason": "stop", "restored_tokens": 0}}


class FakeGrammar:
    after_reasoning = False


def ids(text):
    return [ord(char) for char in text]


def generation(reasoning, answer):
    return ids(reasoning) + [CLOSE] + ids(answer)


def chat_request(**kwargs):
    return parse_chat_request(
        {"model": "shelf",
         "messages": [{"role": "user", "content": "hi"}],
         **kwargs})


def service_for(token_ids):
    return ChatService(Processor(), Compute(token_ids), "shelf", 2048,
                       reasoning_close_token=CLOSE)


async def run(checker):
    reasoning = "Let me think."
    answer = '{"ok":true}'
    tokens = generation(reasoning, answer)
    expected = codec.split_generation(Processor(), tokens,
                                      thinking=True).reasoning_tokens
    checker.check("split-baseline", expected == len(ids(reasoning)),
                  f"expected={expected}")

    result = await service_for(tokens).complete(chat_request())
    checker.check("normal-reasoning-tokens",
                  result.reasoning_tokens == expected
                  and result.reasoning_content == reasoning,
                  repr(result))

    stop_tokens = generation(reasoning, "ok END tail")
    result = await service_for(stop_tokens).complete(chat_request(stop=["END"]))
    checker.check("stop-reasoning-tokens",
                  result.reasoning_tokens == expected
                  and result.reasoning_content == reasoning
                  and result.content == "ok ",
                  repr(result))

    schema = {"type": "object",
              "properties": {"ok": {"type": "boolean"}},
              "required": ["ok"], "additionalProperties": False}
    grammar_request = chat_request(response_format={
        "type": "json_schema",
        "json_schema": {"name": "b", "strict": True, "schema": schema}})
    with patch.object(GrammarFactory, "create", return_value=FakeGrammar()):
        result = await service_for(tokens).complete(grammar_request)
    checker.check("grammar-reasoning-tokens",
                  result.reasoning_tokens == expected
                  and result.reasoning_content == reasoning,
                  repr(result))

    responses_request = parse_responses_request(
        {"model": "shelf", "input": "hi",
         "text": {"format": {"type": "json_schema", "name": "b",
                             "strict": True, "schema": schema}}},
        inference_budget_tokens=65536)
    with patch.object(GrammarFactory, "create", return_value=FakeGrammar()):
        payload = encode_response(
            responses_request, await service_for(tokens).complete(responses_request))
    usage = payload["usage"]
    checker.check("responses-reasoning-output",
                  any(item["type"] == "reasoning" for item in payload["output"]),
                  repr(payload["output"]))
    checker.check("responses-reasoning-tokens",
                  usage["output_tokens_details"]["reasoning_tokens"] == expected,
                  repr(usage))

    strict_tool = {"type": "function", "function": {
        "name": "f",
        "parameters": {"type": "object",
                       "properties": {"ok": {"type": "boolean"}},
                       "additionalProperties": False},
        "strict": True}}
    with patch.object(GrammarFactory, "create", return_value=FakeGrammar()):
        result = await service_for(tokens).complete(chat_request(tools=[strict_tool]))
    checker.check("strict-tools-reasoning-tokens",
                  result.reasoning_tokens == expected
                  and result.reasoning_content == reasoning,
                  repr(result))

    forced_answer = ("<parameter=ok>\ntrue\n"
                     "</parameter>\n</function>\n</tool_call>")
    forced_tool = {"type": "function", "function": {"name": "f"}}
    call = {"function": {"name": "f", "arguments": {}}}
    with patch("serverlib.chat_service.codec.parse_answer",
               return_value={"content": "", "tool_calls": [call]}) as parse:
        service = service_for(ids(forced_answer))
        result = await service.complete(chat_request(tools=[forced_tool], tool_choice="required"))
        checker.check("required-prefills-only-name",
                      parse.call_args.args[1] == "<tool_call>\n<function=f>\n" + forced_answer)
    alternatives = [forced_tool, {"type": "function", "function": {"name": "fallback"}}]
    with patch.object(GrammarFactory, "create", return_value=FakeGrammar()) as create:
        prepared = service.prepare(chat_request(tools=alternatives, tool_choice="required"))
        tags = create.call_args.args[0]["format"]["elements"]
        checker.check("required-chooses-declared-name",
                      prepared.grammar is create.return_value and not prepared.enable_thinking
                      and prepared.tool_prefix == "<tool_call>\n<function="
                      and [tag["begin"] for tag in tags] == ["f>\n", "fallback>\n"], repr(tags))
    checker.check("tool-prefix-reasoning-tokens",
                  result.reasoning_tokens == 0
                  and result.reasoning_content == ""
                  and bool(result.tool_calls),
                  repr(result))


def main():
    checker = Checker("server-issue12-reasoning-tokens")
    asyncio.run(run(checker))
    return checker.done()


if __name__ == "__main__":
    sys.exit(main())
