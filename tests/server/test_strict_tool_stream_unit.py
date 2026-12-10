#!/usr/bin/env python3
"""Exercise strict tool stream conversion without a model or GPU."""
import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src/apps/server'), str(ROOT / 'src/apps/common')]
from serverlib.chat_service import (
    ChatService, ChatServiceError, PreparedChat, ToolCallDelta, StreamDone)


class StrictToolStreamTest(unittest.IsolatedAsyncioTestCase):
    SCHEMA = {'type': 'object', 'properties': {'s': {'type': 'string'},
                  'n': {'type': 'integer'}, 'b': {'type': 'boolean'}},
                  'required': ['s', 'n', 'b'], 'additionalProperties': False}

    async def _run(self, answer, finish, tool_choice='required'):
        tools = [{'function': {'name': 'f', 'strict': True, 'parameters': self.SCHEMA}}]
        prepared = PreparedChat(prompt_ids=[1], tools=tools, max_new_tokens=32,
                                enable_thinking=False)
        request = SimpleNamespace(tool_choice=tool_choice, tools=tools, forced_tool_name=None)
        service = ChatService.__new__(ChatService)
        service._processor = object()

        async def stream(*args):
            yield {'token_id': 7}
            yield {'done': {'generated_ids': [7], 'finish_reason': finish}}
        service._stream_open = stream
        with patch('serverlib.chat_service.codec.split_generation',
                   return_value=SimpleNamespace(answer=answer, reasoning='',
                                                reasoning_tokens=0)):
            return [event async for event in service._stream_strict_tools(prepared, request, {})]

    async def test_typed_arguments_and_whitespace(self):
        answer = ('<tool_call>\n<function=f>\n<parameter=s>  x  </parameter>\n'
                  '<parameter=n>12</parameter>\n<parameter=b>true</parameter>\n'
                  '</function>\n</tool_call>')
        events = await self._run(answer, 'stop')
        call = next(event for event in events if isinstance(event, ToolCallDelta))
        self.assertEqual(json.loads(call.arguments), {'s': '  x  ', 'n': 12, 'b': True})
        self.assertEqual(next(event for event in events if isinstance(event, StreamDone)).finish_reason, 'tool_calls')

    async def test_incomplete_tool_call_raises(self):
        answer = '<tool_call>\n<function=f>\n<parameter=s>x'
        with self.assertRaises(ChatServiceError) as ctx:
            await self._run(answer, 'stop')
        self.assertEqual(ctx.exception.code, 'tool_parse_failure')

    async def test_length_finish_tolerates_incomplete(self):
        answer = '<tool_call>\n<function=f>\n<parameter=s>x'
        events = await self._run(answer, 'length')
        self.assertFalse(any(isinstance(event, ToolCallDelta) for event in events))
        done = next(event for event in events if isinstance(event, StreamDone))
        self.assertEqual(done.finish_reason, 'length')

    async def test_empty_answer_auto_finishes(self):
        events = await self._run('', 'stop', tool_choice='auto')
        self.assertFalse(any(isinstance(event, ToolCallDelta) for event in events))
        done = next(event for event in events if isinstance(event, StreamDone))
        self.assertEqual(done.finish_reason, 'stop')

    async def test_required_without_calls_raises(self):
        with self.assertRaises(ChatServiceError) as ctx:
            await self._run('', 'stop', tool_choice='required')
        self.assertEqual(ctx.exception.code, 'tool_parse_failure')


if __name__ == '__main__':
    unittest.main()
