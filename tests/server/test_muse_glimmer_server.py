from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

import pytest
from jinja2 import Environment, nodes
from jinja2.ext import Extension

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/apps/server"), str(ROOT / "src/apps/common")]

from serverlib import muse_glimmer as mg
from serverlib.chat_service import (
    ChatService, ContentDelta, ReasoningDelta, StreamDone, ToolCallDelta,
)
from serverlib.compute_client import ComputeCapabilities
from serverlib.openai_protocol import (
    ChatServiceError, OpenAIProtocolError, encode_chat_completion, encode_stream_usage, parse_chat_request,
)

MODEL_DIR = Path("/home/homelab1/datapool/ai_models/safetensors/Muse-Glimmer-1.5-30B")
SPECIAL = {
    "<|begin_of_text|>": 200000,
    "<|end_of_text|>": 200001,
    "<|eom|>": 200007,
    "<|eot|>": 200008,
    "<|start|>": 200022,
    "<|message|>": 200023,
    "<|image|>": 200090,
    "<|video|>": 200091,
    "<|patch|>": 200092,
}
REVERSE = {value: key for key, value in SPECIAL.items()}


class GenerationExtension(Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"])
        parser.stream.expect("name:endgeneration")
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def _raise_exception(message):
    raise ValueError(message)


def _template_environment():
    environment = Environment(extensions=[GenerationExtension])
    environment.globals["raise_exception"] = _raise_exception
    return environment


_TEMPLATE = _template_environment().from_string(
    (MODEL_DIR / "chat_template.jinja").read_text(encoding="utf-8")
) if (MODEL_DIR / "chat_template.jinja").is_file() else None


class FakeProcessor:
    _shelf_muse_glimmer = True
    model_type = "muse_glimmer"
    vocab_size = 202048
    model_max_length = 1048576
    eos_token_id = 200001
    chat_template = "<atem:function_calls> to=self"
    config = {"model_type": "muse_glimmer", "architectures": [mg.ARCHITECTURE]}

    def __init__(self, real_template=False):
        self.real_template = real_template
        self.last_kwargs = None

    def encode(self, text, add_special_tokens=False):
        result = []
        for part in re.split(r"(<\|[^>]+\|>)", text):
            if part in SPECIAL:
                result.append(SPECIAL[part])
            else:
                result.extend(300000 + ord(char) for char in part)
        return result

    def decode(self, ids, skip_special_tokens=False):
        result = []
        for token in ids:
            token = int(token)
            if token in REVERSE and not skip_special_tokens:
                result.append(REVERSE[token])
            elif token >= 300000:
                result.append(chr(token - 300000))
        return "".join(result)

    def apply_chat_template(self, messages, **kwargs):
        self.last_kwargs = kwargs
        if not self.real_template or _TEMPLATE is None:
            rendered = "<|start|>assistant"
        else:
            values = dict(kwargs)
            values.pop("tokenize", None)
            values.setdefault("current_date", "2026-12-20")
            values["bos_token"] = "<|begin_of_text|>"
            rendered = _TEMPLATE.render(messages=messages, **values)
        return rendered if not kwargs.get("tokenize", True) else self.encode(rendered)


class FakeCompute:
    def __init__(self, ids, finish="stop", width=1):
        self.ids = list(ids)
        self.finish = finish
        self.width = width
        self.capabilities = ComputeCapabilities(prefix_cache=False)
        self.prompt = None
        self.options = None

    async def shutdown(self):
        pass

    async def generate(self, prompt, *args, **kwargs):
        self.prompt = prompt
        self.options = kwargs
        return {"generated_ids": self.ids, "finish_reason": self.finish}

    async def generate_stream(self, prompt, *args, **kwargs):
        self.prompt = prompt
        self.options = kwargs
        for offset in range(0, len(self.ids), self.width):
            batch = self.ids[offset:offset + self.width]
            if self.width == 1:
                yield {"token_id": batch[0]}
            else:
                yield {"token_ids": tuple(batch)}
        yield {"done": await self.generate(prompt)}


def make_service(ids, *, finish="stop", width=1, real_template=False):
    processor = FakeProcessor(real_template=real_template)
    compute = FakeCompute(ids, finish=finish, width=width)
    service = ChatService(
        processor, compute, "shelf", 8192, vocab_size=202048,
        supported_reasoning_efforts=mg.REASONING_EFFORTS, muse_glimmer=True,
    )
    return service, compute, processor


def request(body, *, allow_namespaces=False):
    return parse_chat_request(body, supported_efforts=mg.REASONING_EFFORTS,
                              allow_namespaces=allow_namespaces)


def complete(service, body, *, allow_namespaces=False):
    return asyncio.run(service.complete(request(body, allow_namespaces=allow_namespaces)))


def stream(service, body):
    async def collect():
        return [event async for event in service.stream(request(body))]
    return asyncio.run(collect())


def base_body(**updates):
    body = {"model": "shelf", "messages": [{"role": "user", "content": "hello"}]}
    body.update(updates)
    return body


def tool(name="read", **arguments):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {}},
        },
    }


def atem_call(name, arguments):
    values = []
    for key, value in arguments.items():
        if isinstance(value, (dict, list)):
            rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        elif value is True:
            rendered = "true"
        elif value is False:
            rendered = "false"
        elif value is None:
            rendered = "null"
        else:
            rendered = str(value)
        values.append(f'<atem:parameter name="{key}">{rendered}</atem:parameter>\n')
    return (
        f" to={name}<|message|><atem:function_calls>\n"
        f'<atem:invoke name="{name}">\n' + "".join(values)
        + "</atem:invoke>\n</atem:function_calls><|eom|>"
    )


def parse_text(text, *, tools=None, chunks="chars", finish="stop", **kwargs):
    processor = FakeProcessor()
    parser = mg.MuseGlimmerParser(processor, tools=tools, **kwargs)
    events = []
    if chunks == "chars":
        for char in text:
            events.extend(parser.feed(char))
    else:
        events.extend(parser.feed_ids(processor.encode(text)))
    message, final_events = parser.finalize(finish_reason=finish)
    events.extend(final_events)
    return message, parser.reasoning_tokens, events


def event_text(events, field):
    return "".join(event.get("text", "") for event in events
                   if event.get("type") == "region_chunk" and event.get("field") == field)


def test_model_detection_and_real_template_efforts():
    assert mg.is_muse_glimmer_config({"model_type": "muse_glimmer"})
    assert mg.is_muse_glimmer_config({"architectures": [mg.ARCHITECTURE]})
    assert not mg.is_muse_glimmer_config({"model_type": "qwen3", "architectures": ["DFlash2DraftModel"]})
    processor = FakeProcessor(real_template=True)
    for effort, number in mg.REASONING_EFFORT_MAP.items():
        ids = mg.prompt_ids(processor, [{"role": "user", "content": "hello"}], reasoning_effort=effort)
        rendered = processor.decode(ids)
        assert f"Reasoning strength: {number}." in rendered
        assert rendered.endswith("<|start|>assistant")
    with pytest.raises(ValueError):
        mg.prompt_ids(processor, [{"role": "user", "content": "hello"}], reasoning_effort="invalid")
    disabled = mg.prompt_ids(processor, [{"role": "user", "content": "hello"}], enable_thinking=False)
    assert processor.decode(disabled).endswith("<|start|>assistant")


def test_real_template_tool_definitions_and_tool_result_roundtrip():
    processor = FakeProcessor(real_template=True)
    tools = [{
        "type": "function",
        "function": {
            "name": "read", "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }]
    messages = [
        {"role": "user", "content": "read it"},
        {"role": "assistant", "reasoning_content": "think", "content": "update",
         "tool_calls": [{"type": "function", "function": {"name": "read", "arguments": {"path": "a"}}}]},
        {"role": "tool", "name": "read", "content": "result"},
    ]
    ids = mg.prompt_ids(processor, messages, tools=tools)
    rendered = processor.decode(ids)
    assert "<atem:function_calls>" in rendered
    assert "<|start|>assistant to=self<|message|>think<|eom|>" in rendered
    assert "<|start|>assistant to=commentary<|message|>update<|eom|>" in rendered
    assert '<atem:invoke name="read">' in rendered
    assert '<|start|>tool read<|message|><tool_output name="read">' in rendered
    assert "result\n</tool_output><|eot|>" in rendered


def test_channels_and_reasoning_tokens_match_for_chars_and_ids():
    text = (
        " to=self<|message|>think<|eom|>"
        " to=commentary<|message|>update<|eom|>"
        " to=user<|message|>done<|eot|>"
    )
    char_message, _, char_events = parse_text(text)
    id_message, id_tokens, id_events = parse_text(text, chunks="ids")
    assert char_message == id_message
    assert char_message["reasoning_content"] == "think"
    assert char_message["commentary_content"] == "update"
    assert char_message["content"] == "updatedone"
    assert id_tokens == len(FakeProcessor().encode("think"))
    assert event_text(char_events, "reasoning_content") == "think"
    assert event_text(id_events, "content") == "updatedone"
    assert "<|" not in event_text(char_events, "content")
    assert "<|" not in event_text(char_events, "reasoning_content")


def test_atem_single_multiple_nested_json_and_parity():
    tools = [tool("read"), tool("write")]
    text = (
        atem_call("read", {"path": " a ", "count": 2, "enabled": True, "nothing": None})
        + atem_call("write", {"nested": {"items": [True, None, 3], "text": "x"}})
        + " to=user<|message|>done<|eot|>"
    )
    char_message, _, char_events = parse_text(text, tools=tools)
    id_message, _, id_events = parse_text(text, tools=tools, chunks="ids")
    assert char_message == id_message
    calls = char_message["tool_calls"]
    assert [call["function"]["name"] for call in calls] == ["read", "write"]
    assert calls[0]["function"]["arguments"] == {
        "path": " a ", "count": 2, "enabled": True, "nothing": None,
    }
    assert calls[1]["function"]["arguments"]["nested"] == {"items": [True, None, 3], "text": "x"}
    assert len([event for event in char_events if event.get("field") == "tool_calls"]) == 2
    assert len([event for event in id_events if event.get("field") == "tool_calls"]) == 2


def test_truncated_and_malformed_tool_calls_are_safe():
    tools = [tool("read")]
    incomplete = " to=read<|message|><atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"x\">{"
    message, _, events = parse_text(incomplete, tools=tools, finish="length")
    assert message["tool_calls"] == []
    assert message["content"] == ""
    assert not any("<atem:" in event.get("text", "") for event in events)
    with pytest.raises(mg.ToolParseError):
        parse_text(incomplete, tools=tools, finish="stop")
    # Unterminated call without <|eom|> is tolerated on finish="length"
    unterminated = atem_call("read", {"x": 1}).replace("</atem:invoke>\n</atem:function_calls><|eom|>", "")
    with pytest.raises(mg.ToolParseError):
        parse_text(unterminated, tools=tools, finish="stop")
    message, _, _ = parse_text(unterminated, tools=tools, finish="length")
    assert message["tool_calls"] == []
    # Complete malformed call closed by <|eom|> must be rejected even on finish="length"
    malformed = atem_call("read", {"x": 1}).replace("</atem:invoke>", "")
    with pytest.raises(mg.ToolParseError):
        parse_text(malformed, tools=tools, finish="stop")
    with pytest.raises(mg.ToolParseError):
        parse_text(malformed, tools=tools, finish="length")
    # Complete unknown or disallowed call closed by <|eom|> before later length truncation
    unknown_then_trunc = atem_call("ghost", {"x": 1}) + " to=user<|message|>partial"
    with pytest.raises(mg.ToolParseError):
        parse_text(unknown_then_trunc, tools=tools, finish="length")
    with pytest.raises(mg.ToolParseError):
        parse_text(
            atem_call("write", {"x": 1}) + " to=user<|message|>partial",
            tools=[tool("read"), tool("write")],
            tool_choice="named",
            forced_tool_name="read",
            finish="length",
        )
    # Streaming stops immediately on complete malformed call without leaking trailing content
    trailing = atem_call("read", {"x": 1}).replace("</atem:invoke>", "") + " to=user<|message|>leak<|eot|>"
    service, _, _ = make_service(FakeProcessor().encode(trailing))
    emitted = []
    with pytest.raises(ChatServiceError) as error:
        async def collect():
            async for event in service.stream(request(base_body(tools=tools))):
                emitted.append(event)
        asyncio.run(collect())
    assert error.value.code == "tool_parse_failure"
    assert not any(isinstance(event, ContentDelta) for event in emitted)


def test_service_stream_and_nonstream_parity_and_wire_encoding():
    text = (
        " to=self<|message|>think<|eom|>"
        " to=commentary<|message|>update<|eom|>"
        + atem_call("read", {"x": 1})
        + " to=user<|message|>done<|eot|>"
    )
    tools = [tool("read")]
    service, compute, _ = make_service(FakeProcessor().encode(text), width=1)
    body = base_body(tools=tools)
    result = complete(service, body)
    events = stream(service, body)
    assert result.content == "updatedone"
    assert result.reasoning_content == "think"
    assert result.reasoning_tokens == len(FakeProcessor().encode("think"))
    assert result.finish_reason == "tool_calls"
    assert "".join(event.text for event in events if isinstance(event, ContentDelta)) == result.content
    assert "".join(event.text for event in events if isinstance(event, ReasoningDelta)) == result.reasoning_content
    streamed_calls = [event for event in events if isinstance(event, ToolCallDelta)]
    assert len(streamed_calls) == 1
    assert json.loads(streamed_calls[0].arguments) == {"x": 1}
    assert events[-1].reasoning_tokens == result.reasoning_tokens
    wire = encode_chat_completion(request(body), result, completion_id="id", created=1)
    message = wire["choices"][0]["message"]
    assert message["reasoning_content"] == "think"
    assert message["tool_calls"][0]["function"]["name"] == "read"
    assert "<|" not in message["content"]


def test_forced_tool_choice_and_no_prefix_leakage():
    tools = [tool("read"), tool("write")]
    continuation = '<atem:parameter name="x">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>'
    for choice in ("required", {"type": "function", "function": {"name": "read"}}):
        service, compute, processor = make_service(FakeProcessor().encode(continuation))
        body = base_body(tools=tools, tool_choice=choice)
        req = request(body)
        prepared = asyncio.run(service.prepare_async(req))
        if choice == "required":
            generated = atem_call("read", {"x": 1})
            compute.ids = FakeProcessor().encode(generated)
        result = complete(service, body)
        events = stream(service, body)
        assert [call["function"]["name"] for call in result.tool_calls] == ["read"]
        assert not any(isinstance(event, ContentDelta) and prepared.tool_prefix in event.text for event in events)
        assert not any(isinstance(event, ContentDelta) and "<atem:" in event.text for event in events)
        if choice != "required":
            assert prepared.tool_prefix.startswith(" to=read<|message|>")
            assert processor.decode(compute.prompt).endswith(prepared.tool_prefix)


def test_forced_tool_validation_and_length_truncation():
    tools = [tool("read"), tool("write")]
    for finish in ("stop", "length"):
        service, compute, _ = make_service(FakeProcessor().encode(""), finish=finish)
        body = base_body(tools=tools, tool_choice="required")
        if finish == "stop":
            with pytest.raises(ChatServiceError) as error:
                complete(service, body)
            assert error.value.code == "tool_parse_failure"
            with pytest.raises(ChatServiceError):
                stream(service, body)
        else:
            result = complete(service, body)
            assert result.finish_reason == "length"
            assert result.tool_calls == []
            assert result.content == ""


def test_tool_choice_none_and_thinking_disabled():
    text = atem_call("read", {"x": 1}) + " to=user<|message|>ok<|eot|>"
    service, _, _ = make_service(FakeProcessor().encode(text))
    body = base_body(tools=[tool("read")], tool_choice="none", enable_thinking=False)
    result = complete(service, body)
    assert result.tool_calls == []
    assert "<atem:" in result.content
    plain_service, compute, _ = make_service(FakeProcessor().encode("answer<|eot|>"))
    plain = complete(plain_service, base_body(enable_thinking=False))
    prepared = asyncio.run(plain_service.prepare_async(request(base_body(enable_thinking=False))))
    assert prepared.channel_prefix == mg.USER_CHANNEL_PREFIX
    assert plain.content == "answer"
    assert plain.reasoning_content == ""


def test_strict_tool_schema_validation():
    strict_tool = tool("read")
    strict_tool["function"].update({
        "strict": True,
        "parameters": {
            "type": "object", "properties": {"x": {"type": "integer"}},
            "required": ["x"], "additionalProperties": False,
        },
    })
    text = atem_call("read", {"x": "not-an-integer"})
    service, _, _ = make_service(FakeProcessor().encode(text))
    with pytest.raises(ChatServiceError) as error:
        complete(service, base_body(tools=[strict_tool]))
    assert error.value.code == "tool_parse_failure"


@pytest.mark.parametrize("schema, text, expected", [
    ({"type": "string"}, '{"name": "app", "port": 80}', '{"name": "app", "port": 80}'),
    ({"type": "string"}, "[1, 2, 3]", "[1, 2, 3]"),
    ({"type": "string"}, "true", "true"),
    ({"type": "string"}, "007", "007"),
    ({"type": "string"}, "90210", "90210"),
    ({"type": "string"}, "null", "null"),
    ({"type": "string"}, '"quoted"', '"quoted"'),
    ({"type": "string"}, " a\n", " a\n"),
    ({"type": "string", "nullable": True}, "null", None),
    ({"type": "string", "nullable": True}, "true", "true"),
    ({"type": "number"}, "1.5", 1.5),
    ({"type": "integer"}, "42", 42),
    ({"type": "integer", "nullable": True}, "null", None),
    ({"type": "boolean"}, "true", True),
    ({"type": "object"}, '{"a": [1, null]}', {"a": [1, None]}),
    ({"type": "array"}, '["a", 1]', ["a", 1]),
    ({}, "true", True),
    (None, "42", 42),
    ({"type": ["string", "integer"]}, "42", 42),
    ({"type": ["string", "integer"]}, "x", "x"),
    ({"anyOf": [{"type": "string"}, {"type": "object"}]}, '{"a": 1}', {"a": 1}),
    ({"oneOf": [{"type": "string"}, {"type": "number"}, {"type": "null"}]}, "42", 42),
    ({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/x"}]}, "42", 42),
    ({"anyOf": []}, "42", 42),
])
def test_the_declared_type_decides_what_an_argument_is(schema, text, expected):
    declared = tool("write")
    if schema is not None:
        declared["function"]["parameters"]["properties"]["x"] = schema
    message, _, events = parse_text(atem_call("write", {"x": text}), tools=[declared])
    value = message["tool_calls"][0]["function"]["arguments"]["x"]
    assert value == expected and type(value) is type(expected)
    assert [e["value"]["function"]["arguments"] for e in events if e.get("field") == "tool_calls"] == [{"x": expected}]


OPTIONAL_STRING = {
    "type list": {"type": ["string", "null"]},
    "anyOf": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    "oneOf": {"oneOf": [{"type": "null"}, {"type": "string"}]},
}


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("schema", [{"type": "string"}, *OPTIONAL_STRING.values()], ids=["string", *OPTIONAL_STRING])
def test_a_string_that_may_be_null_is_a_string(schema, strict):
    declared = tool("write")
    declared["function"].update({
        "strict": strict,
        "parameters": {
            "type": "object", "properties": {"content": schema},
            "required": ["content"], "additionalProperties": False,
        },
    })
    for text in ("true", '{"a": 1}', "007", "null"):
        expected = None if text == "null" and schema != {"type": "string"} else text
        generated = atem_call("write", {"content": text})
        message, _, _ = parse_text(generated, tools=[declared])
        assert message["tool_calls"][0]["function"]["arguments"] == {"content": expected}
        if strict and schema != {"type": "string"}:
            continue
        service, _, _ = make_service(FakeProcessor().encode(generated))
        result = complete(service, base_body(tools=[declared]))
        assert result.tool_calls[0]["function"]["arguments"] == {"content": expected}


def test_malformed_schema_and_deep_nesting_do_not_crash_parse_atem():
    bad_params = {"type": "function", "function": {"name": "write", "parameters": ["not", "a", "dict"]}}
    bad_props = {"type": "function", "function": {"name": "write", "parameters": {"properties": ["bad"]}}}
    for declared in (bad_params, bad_props):
        message, _, _ = parse_text(atem_call("write", {"x": "42"}), tools=[declared])
        assert message["tool_calls"][0]["function"]["arguments"] == {"x": 42}
    nested: dict = {"type": "string"}
    for _ in range(30):
        nested = {"anyOf": [nested]}
    deep_tool = tool("write")
    deep_tool["function"]["parameters"]["properties"]["x"] = nested
    message, _, _ = parse_text(atem_call("write", {"x": "42"}), tools=[deep_tool])
    assert message["tool_calls"][0]["function"]["arguments"] == {"x": 42}


def test_usage_reports_the_reasoning_tokens():
    text = " to=self<|message|>think<|eom|> to=user<|message|>done<|eot|>"
    expected = len(FakeProcessor().encode("think"))
    service, _, _ = make_service(FakeProcessor().encode(text))
    body = base_body(stream=True, stream_options={"include_usage": True})
    wire = encode_chat_completion(request(base_body()), complete(service, base_body()))
    assert wire["usage"]["completion_tokens_details"] == {"reasoning_tokens": expected}
    done = stream(service, body)[-1]
    chunk = encode_stream_usage(request(body), done, completion_id="id", created=1)
    assert chunk["usage"]["completion_tokens_details"] == {"reasoning_tokens": expected}


class FakeGrammar:
    def __init__(self):
        self.after_reasoning = True


class FakeGrammarFactory:
    def __init__(self):
        self.schemas = []

    def create(self, schema):
        self.schemas.append(schema)
        return FakeGrammar()


def test_structured_output_requires_nonthinking_user_channel():
    service, compute, processor = make_service(FakeProcessor().encode('{"x":1}<|eot|>'))
    factory = FakeGrammarFactory()
    service._grammar_factory = factory
    schema = {
        "type": "object", "properties": {"x": {"type": "integer"}},
        "required": ["x"], "additionalProperties": False,
    }
    for response_format in (
        {"type": "json_object"},
        {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
        {"type": "json_schema", "json_schema": {"name": "empty", "schema": {"type": "object"}}},
    ):
        body = base_body(response_format=response_format, enable_thinking=False)
        result = complete(service, body)
        assert result.content == '{"x":1}'
        prepared = asyncio.run(service.prepare_async(request(body)))
        assert prepared.channel_prefix == mg.USER_CHANNEL_PREFIX
        assert prepared.grammar.after_reasoning is False
        assert factory.schemas
        assert processor.last_kwargs["response_format"]["type"] == response_format["type"]
    with pytest.raises(OpenAIProtocolError) as error:
        complete(service, base_body(
            response_format={"type": "json_object"}, enable_thinking=True))
    assert error.value.param == "response_format"


def test_eom_changes_channel_but_eot_ends_generation():
    text = (
        " to=self<|message|>private<|eom|>"
        " to=commentary<|message|>visible<|eom|>"
        " to=user<|message|>final<|eot|>"
        " to=self<|message|>not-emitted<|eom|>"
    )
    message, _, events = parse_text(text)
    assert message["reasoning_content"] == "private"
    assert message["content"] == "visiblefinal"
    assert "not-emitted" not in message["content"]
    assert event_text(events, "content") == "visiblefinal"


def test_bare_atem_and_arbitrary_chunk_boundaries():
    text = (
        "<atem:function_calls>\n<atem:invoke name=\"read\">\n"
        '<atem:parameter name="x">{"a":[1,2]}</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eom|>"
    )
    for chunks in ("chars", "ids"):
        message, _, events = parse_text(text, tools=[tool("read")], chunks=chunks)
        assert message["tool_calls"][0]["function"]["arguments"] == {"x": {"a": [1, 2]}}
        assert not any("<atem:" in event.get("text", "") for event in events)


def test_tool_result_history_is_preserved_for_next_prompt():
    service, compute, processor = make_service([])
    body = base_body(messages=[
        {"role": "user", "content": "read"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_0", "type": "function",
            "function": {"name": "read", "arguments": "{\"path\":\"a\"}"},
        }]},
        {"role": "tool", "tool_call_id": "call_0", "content": "result"},
    ], tools=[tool("read")])
    asyncio.run(service.prepare_async(request(body)))
    assert compute.prompt is None
    assert processor.last_kwargs["tools"][0]["function"]["name"] == "read"


def test_namespace_tools_are_rendered_and_addressed():
    namespace = {
        "type": "namespace", "name": "files", "description": "file tools",
        "tools": [{"type": "function", "function": {
            "name": "read", "parameters": {"type": "object"},
        }}],
    }
    body = base_body(tools=[namespace])
    req = request(body, allow_namespaces=True)
    assert req.tools[0]["type"] == "namespace"
    processor = FakeProcessor(real_template=True)
    ids = mg.prompt_ids(processor, body["messages"], tools=req.tools)
    assert "files.read" in processor.decode(ids)
    service, _, _ = make_service(FakeProcessor().encode(atem_call("files.read", {"x": 1})))
    result = complete(service, body, allow_namespaces=True)
    assert result.tool_calls[0]["function"]["name"] == "files.read"


def test_bare_invoke_and_ignore_eos():
    text = '<atem:invoke name="read"><atem:parameter name="x">1</atem:parameter></atem:invoke><|eom|>'
    message, _, _ = parse_text(text, tools=[tool("read")])
    assert message["tool_calls"][0]["function"]["arguments"] == {"x": 1}
    continued = " to=user<|message|>first<|eot|> to=user<|message|>second<|eot|>"
    message, _, _ = parse_text(continued, ignore_eos=True)
    assert message["content"] == "firstsecond"


def test_disabled_thinking_discards_self_channel():
    text = " to=self<|message|>secret<|eom|> to=user<|message|>answer<|eot|>"
    message, tokens, _ = parse_text(text, enable_thinking=False)
    assert message["reasoning_content"] == ""
    assert message["content"] == "answer"
    assert tokens == 0


def test_named_forced_truncation_does_not_emit_prefix_or_partial_call():
    tools = [tool("read"), tool("write")]
    continuation = '<atem:parameter name="x">{"unterminated":'
    service, _, _ = make_service(FakeProcessor().encode(continuation), finish="length")
    body = base_body(tools=tools, tool_choice={"type": "function", "function": {"name": "read"}})
    result = complete(service, body)
    assert result.finish_reason == "length"
    assert result.tool_calls == []
    assert result.content == ""
    events = stream(service, body)
    assert not any(isinstance(event, (ContentDelta, ReasoningDelta, ToolCallDelta)) for event in events)


def test_forced_invalid_content_is_not_streamed():
    tools = [tool("read"), tool("write")]
    for finish in ("stop", "length"):
        service, _, _ = make_service(FakeProcessor().encode("ordinary answer"), finish=finish)
        body = base_body(tools=tools, tool_choice="required")
        events = []
        try:
            async def collect():
                async for event in service.stream(request(body)):
                    events.append(event)
            asyncio.run(collect())
        except ChatServiceError:
            pass
        assert not any(isinstance(event, (ContentDelta, ReasoningDelta, ToolCallDelta)) for event in events)


def test_forced_nonstream_stop_still_validates():
    tools = [tool("read"), tool("write")]
    service, _, _ = make_service(FakeProcessor().encode("ordinary answer"))
    body = base_body(tools=tools, tool_choice="required", stop="answer")
    with pytest.raises(ChatServiceError) as error:
        complete(service, body)
    assert error.value.code == "tool_parse_failure"


def test_service_multiple_parallel_tool_calls():
    text = atem_call("read", {"x": 1}) + atem_call("write", {"x": 2})
    service, _, _ = make_service(FakeProcessor().encode(text), width=2)
    body = base_body(tools=[tool("read"), tool("write")])
    result = complete(service, body)
    events = stream(service, body)
    assert [call["function"]["name"] for call in result.tool_calls] == ["read", "write"]
    streamed = [event for event in events if isinstance(event, ToolCallDelta)]
    assert [event.index for event in streamed] == [0, 1]
    assert [json.loads(event.arguments) for event in streamed] == [{"x": 1}, {"x": 2}]


def test_http_chat_completions_and_sse():
    async def run():
        from aiohttp.test_utils import TestClient, TestServer
        from shelf_server import create_app

        text = " to=self<|message|>think<|eom|>" + atem_call("read", {"x": 1})
        service, compute, _ = make_service(FakeProcessor().encode(text))
        client = TestClient(TestServer(create_app(service, compute)))
        await client.start_server()
        try:
            body = base_body(tools=[tool("read")])
            response = await client.post("/v1/chat/completions", json=body)
            payload = await response.json()
            assert response.status == 200
            message = payload["choices"][0]["message"]
            assert message["reasoning_content"] == "think"
            assert message["tool_calls"][0]["function"]["name"] == "read"
            response = await client.post("/v1/chat/completions", json={**body, "stream": True})
            text = await response.text()
            assert response.status == 200
            assert "reasoning_content" in text
            assert "tool_calls" in text
            assert text.rstrip().endswith("data: [DONE]")
        finally:
            await client.close()
    asyncio.run(run())


def test_header_whitespace_delimiters_and_streaming_html_prefix():
    # Leading whitespace/newline before channel headers and <|start|>assistant after <|eom|>
    msg, _, events = parse_text("\n to=user<|message|>hello<|eot|>")
    assert msg["content"] == "hello"
    assert event_text(events, "content") == "hello"
    msg2, _, _ = parse_text(" to=self<|message|>a<|eom|>\n<|start|>assistant to=user<|message|>b<|eot|>")
    assert msg2["reasoning_content"] == "a"
    assert msg2["content"] == "b"
    # Channel boundary followed directly by EOT / EOS / standalone EOT must not raise
    for text, expected_reasoning, expected_content in [
        (" to=self<|message|>think<|eom|><|eot|>", "think", ""),
        (" to=self<|message|>think<|eom|><|end_of_text|>", "think", ""),
        (" to=user<|message|>hi<|eom|><|eot|>", "", "hi"),
        ("<|eot|>", "", ""),
        ("<|end_of_text|>", "", ""),
    ]:
        for mode in ("chars", "ids"):
            parsed, _, _ = parse_text(text, chunks=mode)
            assert parsed["reasoning_content"] == expected_reasoning
            assert parsed["content"] == expected_content
    # ignore_eos ignores EOT between messages
    cont, _, _ = parse_text(" to=user<|message|>a<|eom|><|eot|> to=user<|message|>b<|eot|>", ignore_eos=True)
    assert cont["content"] == "ab"
    # Plain HTML/XML user content must stream immediately before EOT
    parser = mg.MuseGlimmerParser(FakeProcessor())
    early = []
    for ch in "<div>hi</div>":
        early.extend(parser.feed(ch))
    assert event_text(early, "content") == "<div>hi</div>"
    done, tail = parser.finalize()
    assert done["content"] == "<div>hi</div>"
    assert tail == []
    # Plain text starting with "to=" containing newline without <|message|> must not swallow text
    msg_nl, _, _ = parse_text(" to=5\nnext line<|eot|>")
    assert msg_nl["content"] == " to=5\nnext line"
    # Trailing whitespace after a closed channel must not emit stray whitespace
    msg_ws, _, _ = parse_text(" to=user<|message|>ok<|eom|>\n  ")
    assert msg_ws["content"] == "ok"


def test_prepare_rejects_unsupported_params_before_template():
    class ExplodingProcessor(FakeProcessor):
        def apply_chat_template(self, messages, **kwargs):
            raise AssertionError("template should not be rendered for unsupported params")

    proc = ExplodingProcessor()
    compute = FakeCompute([])
    service = ChatService(
        proc, compute, "shelf", 8192, vocab_size=202048,
        supported_reasoning_efforts=mg.REASONING_EFFORTS, muse_glimmer=True,
    )
    for body, param in [
        (base_body(reasoning_budget_tokens=64), "reasoning_budget_tokens"),
        (base_body(post_thinking={"temperature": 0.2}), "post_thinking"),
        (base_body(response_format={"type": "json_object"}, enable_thinking=True), "response_format"),
    ]:
        with pytest.raises(OpenAIProtocolError) as error:
            asyncio.run(service.prepare_async(request(body)))
        assert error.value.param == param
        assert error.value.code == "unsupported_parameter"


def test_real_template_effort_rewrite_preserve_thinking_and_response_format():
    processor = FakeProcessor(real_template=True)
    # System prompt "Reasoning effort" rewrite and preserve_thinking stripping in ChatService
    service, compute, proc = make_service(processor.encode('{"x":1}<|eot|>'), real_template=True)
    messages = [
        {"role": "system", "content": "Reasoning effort should stay low."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "old-secret", "content": "prev"},
        {"role": "user", "content": "next"},
    ]
    req = request(base_body(
        messages=messages,
        chat_template_kwargs={"enable_thinking": True, "preserve_thinking": False},
    ))
    prepared = asyncio.run(service.prepare_async(req))
    rendered = proc.decode(prepared.prompt_ids)
    assert "Reasoning strength should stay low." in rendered
    assert "old-secret" not in rendered
    assert "prev" in rendered
    # Unmatched tool_call_id fallback and json_schema prompt instruction
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    ids = mg.prompt_ids(
        processor,
        [{"role": "user", "content": "answer"}],
        template_kwargs={"response_format": {"type": "json_schema", "json_schema": {"schema": schema}}},
    )
    rendered_schema = processor.decode(ids)
    assert "must adhere to the following json schema:" in rendered_schema


_ESC_TEMPLATE = _template_environment().from_string("""
{%- macro esc(v) -%}{{- v | string | replace('<|', '< |') | replace('<image>', '< image>') | replace('<video>', '< video>') -}}{%- endmacro -%}
{%- macro body(c) -%}{%- if c is string -%}{{- esc(c) -}}{%- else -%}{%- for p in c -%}{{- esc(p.text) -}}{%- endfor -%}{%- endif -%}{%- endmacro -%}
{%- for t in tools or [] -%}<|start|>system<|message|>{{- esc(t.function.description) -}}<|eot|>{%- endfor -%}
{%- for m in messages -%}
{%- if m.reasoning_content -%}<|start|>assistant to=self<|message|>{{- esc(m.reasoning_content) -}}<|eom|>{%- endif -%}
{%- for c in m.tool_calls or [] -%}<|start|>assistant to={{ c.function.name }}<|message|>
{%- for k, v in c.function.arguments.items() -%}{{- esc(v if v is string else v | tojson | safe) -}}{%- endfor -%}<|eom|>{%- endfor -%}
<|start|>{{ m.role }}<|message|>{{- body(m.content) -}}<|eot|>{%- endfor -%}""")
CONTROL_TEXT = [f"<|{name}|>" for name in (
    "begin_of_text", "end_of_text", "eom", "eot", "start", "message", "finetune_right_pad", "image_start", "image_end",
    "vid_start", "vid_end", "vid_frame_separator", "image", "video", "patch", "reserved_special_token_0",
    "reserved_special_token_2032")]


class EscProcessor(FakeProcessor):
    def apply_chat_template(self, messages, **kwargs):
        rendered = _ESC_TEMPLATE.render(messages=messages, tools=kwargs.get("tools"))
        return self.encode(rendered) if kwargs.get("tokenize", True) else rendered


def _read_call(arguments):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "read", "arguments": arguments}}]}


CLIENT_TEXT = {
    "user": lambda text: ([{"role": "user", "content": text}], None),
    "system": lambda text: ([{"role": "system", "content": text}], None),
    "assistant": lambda text: ([{"role": "assistant", "content": text}], None),
    "reasoning": lambda text: ([{"role": "assistant", "content": "", "reasoning_content": text}], None),
    "tool result": lambda text: ([_read_call({"path": "a"}), {"role": "tool", "name": "read", "content": text}], None),
    "tool argument": lambda text: ([_read_call({"path": text})], None),
    "nested tool argument": lambda text: ([_read_call({"path": {"a": [text]}})], None),
    "tool description": lambda text: ([], [{"type": "function", "function": {"name": "read", "description": text}}]),
}


def _control(ids):
    return [token for token in ids if token < 300000]


@pytest.mark.parametrize("place", CLIENT_TEXT)
def test_written_out_control_tokens_stay_text(place):
    processor = EscProcessor()
    for text in CONTROL_TEXT:
        SPECIAL.setdefault(text, 200000 + 1000 + CONTROL_TEXT.index(text))
        client = f"a{text}{text}b"
        ids = mg.prompt_ids(processor, *CLIENT_TEXT[place](client))
        plain = mg.prompt_ids(processor, *CLIENT_TEXT[place]("ab"))
        assert _control(ids) == _control(plain)
        if place != "nested tool argument":
            assert client in processor.decode(ids)


def test_two_text_parts_do_not_form_a_control_token():
    processor = EscProcessor()
    for text in ("<|eot|>", "<|start|>", "<|patch|>"):
        for cut in range(1, len(text)):
            parts = [{"type": "text", "text": "a" + text[:cut]}, {"type": "text", "text": text[cut:] + "b"}]
            ids = mg.prompt_ids(processor, [{"role": "user", "content": parts}])
            assert _control(ids) == [SPECIAL["<|start|>"], SPECIAL["<|message|>"], SPECIAL["<|eot|>"]]
            assert f"a{text}b" in processor.decode(ids)


@pytest.mark.parametrize("text", [
    'TAGS = ("<|thought|>", "<image>")', "<video>", "a <|im_start|> b", "if (a <| b) {", "x |> f <| y", "<|eot", "a < b", "<|EOT|>",
    "vector<int>", "x <- 1", "< |eot|>", "@0@ <@1@| b", "__shelf_lt_0__ <__shelf_lt_1__| b",
])
def test_other_markup_reaches_the_model_unchanged(text):
    processor = EscProcessor()
    ids = mg.prompt_ids(processor, [{"role": "user", "content": text + "\n"}])
    assert processor.decode(ids) == f"<|start|>user<|message|>{text}\n<|eot|>"


def test_split_parts_colliding_with_internal_mark_stay_intact():
    processor = EscProcessor()
    parts = [{"type": "text", "text": "a<__shelf_lt_0"}, {"type": "text", "text": "__b"}]
    ids = mg.prompt_ids(processor, [{"role": "user", "content": parts}])
    assert processor.decode(ids) == "<|start|>user<|message|>a<__shelf_lt_0__b<|eot|>"
    parts2 = [{"type": "text", "text": "a__shelf_lt_0"}, {"type": "text", "text": "__b"}]
    ids2 = mg.prompt_ids(processor, [{"role": "user", "content": parts2}])
    assert processor.decode(ids2) == "<|start|>user<|message|>a__shelf_lt_0__b<|eot|>"
    assert mg._restore_marked("&lt;__shelf_lt_0__k", "__shelf_lt_0__") == "&lt;k"


def test_non_string_template_renderer_does_not_leak_mark():
    class TokenOnlyProcessor(FakeProcessor):
        def apply_chat_template(self, messages, **kwargs):
            return self.encode(messages[0]["content"])

    processor = TokenOnlyProcessor()
    ids = mg.prompt_ids(processor, [{"role": "user", "content": "a < b"}])
    assert processor.decode(ids) == "a < b"


def _generated(*parts):
    ids = []
    for part in parts:
        ids += [300000 + ord(char) for char in part[0]] if isinstance(part, tuple) else FakeProcessor().encode(part)
    return ids


def test_control_tokens_the_model_writes_as_text_are_content():
    written = 'STOP = ["<|eot|>", "<|eom|>", "<|end_of_text|>", "\ue000"]'
    ids = _generated(
        " to=self<|message|>", (written,), "<|eom|>",
        ' to=read<|message|><atem:function_calls>\n<atem:invoke name="read">\n<atem:parameter name="x">', (written,),
        "</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>",
        " to=user<|message|>", (written,), "<|eot|>")
    for width in (1, 3):
        parser = mg.MuseGlimmerParser(FakeProcessor(), tools=[tool("read")])
        events = []
        for at in range(0, len(ids), width):
            events += parser.feed_ids(ids[at:at + width])
        message, final_events = parser.finalize()
        assert message["reasoning_content"] == written
        assert message["tool_calls"][0]["function"]["arguments"] == {"x": written}
        assert message["content"] == written
        assert event_text(events + final_events, "content") == written
        assert parser.reasoning_tokens == len(written)
        assert parser.ended


def test_written_control_token_before_header_is_plain_content():
    written = "<|eot|>hello"
    ids = _generated((written,), "<|eot|>")
    parser = mg.MuseGlimmerParser(FakeProcessor())
    events = parser.feed_ids(ids)
    message, final_events = parser.finalize()
    assert message["content"] == written
    assert event_text(events + final_events, "content") == written
    assert parser.ended


@pytest.mark.skipif(not (MODEL_DIR / "tokenizer.json").is_file(), reason="MuseGlimmer tokenizer not present")
def test_real_tokenizer_utf8_bytelevel_streaming_and_reasoning_tokens():
    from tokenizers import Tokenizer

    backend = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    class RealTokenizerProcessor:
        _shelf_muse_glimmer = True
        model_type = "muse_glimmer"
        vocab_size = 202048
        model_max_length = 1048576
        eos_token_id = 200001
        backend_tokenizer = backend

        def encode(self, text, add_special_tokens=False):
            return backend.encode(text, add_special_tokens=add_special_tokens).ids

        def decode(self, ids, skip_special_tokens=False):
            return backend.decode(list(ids), skip_special_tokens=skip_special_tokens)

        def apply_chat_template(self, messages, **kwargs):
            return self.encode("<|start|>assistant")

    proc = RealTokenizerProcessor()
    reasoning_body = "考える😀 x < 5 and y < 10"
    content_body = "こんにちは世界😀🚀"
    text = (
        f" to=self<|message|>{reasoning_body}<|eom|>"
        + atem_call("read", {"msg": "😀日本語"})
        + f" to=user<|message|>{content_body}<|eot|>"
        + " to=self<|message|>ignored-after-eot<|eom|>"
    )
    ids = proc.encode(text)
    expected_rtoks = len(proc.encode(reasoning_body))
    tools = [tool("read")]

    # Full batch vs 1-token-at-a-time streaming parity with zero U+FFFD
    full_msg, full_rtoks, _ = mg.parse_generation(proc, ids, tools=tools)
    parser = mg.MuseGlimmerParser(proc, tools=tools)
    stream_events = []
    for tid in ids:
        stream_events.extend(parser.feed_ids([tid]))
    stream_msg, final_events = parser.finalize()
    stream_events.extend(final_events)

    assert full_msg == stream_msg
    assert full_msg["reasoning_content"] == reasoning_body
    assert full_msg["content"] == content_body
    assert full_msg["tool_calls"][0]["function"]["arguments"] == {"msg": "😀日本語"}
    assert "\ufffd" not in full_msg["reasoning_content"]
    assert "\ufffd" not in full_msg["content"]
    assert full_rtoks == expected_rtoks
    assert parser.reasoning_tokens == expected_rtoks
    assert event_text(stream_events, "reasoning_content") == reasoning_body
    assert event_text(stream_events, "content") == content_body

    # ChatService stream vs non-stream parity with real tokenizer
    compute = FakeCompute(ids, width=1)
    service = ChatService(
        proc, compute, "shelf", 8192, vocab_size=202048,
        supported_reasoning_efforts=mg.REASONING_EFFORTS, muse_glimmer=True,
    )
    body = base_body(tools=tools)
    res = complete(service, body)
    evs = stream(service, body)
    assert res.reasoning_content == reasoning_body
    assert res.content == content_body
    assert res.reasoning_tokens == expected_rtoks
    assert "".join(e.text for e in evs if isinstance(e, ReasoningDelta)) == res.reasoning_content
    assert "".join(e.text for e in evs if isinstance(e, ContentDelta)) == res.content
    assert [json.loads(e.arguments) for e in evs if isinstance(e, ToolCallDelta)] == [{"msg": "😀日本語"}]
    assert evs[-1].reasoning_tokens == expected_rtoks
