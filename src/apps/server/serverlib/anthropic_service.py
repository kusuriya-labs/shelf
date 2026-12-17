"""ChatService の出力を Messages API の SSE に変換する。"""

from __future__ import annotations

import json
from typing import Any

from aiohttp import web

from .anthropic_protocol import (
    anthropic_error_body,
    map_stop_reason,
    new_message_id,
    new_tool_use_id,
)
from .chat_service import ContentDelta, ReasoningDelta, StreamDone, ToolCallDelta


class AnthropicStream:
    def __init__(self, chat, *, input_tokens: int = 0, message_id: str | None = None):
        self.model = chat.model
        self.message_id = message_id or new_message_id()
        self.input_tokens = int(input_tokens or 0)
        self.block_index = 0
        self.current_key: Any = None
        self.current_index: int | None = None
        self.has_tool_calls = False
        self.next_tool_index = 0

    @staticmethod
    def event(kind: str, payload: dict[str, Any]) -> bytes:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return f"event: {kind}\ndata: {data}\n\n".encode("utf-8")

    def start(self) -> list[bytes]:
        return [
            self.event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": self.message_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": self.model,
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": self.input_tokens,
                            "output_tokens": 0,
                        },
                    },
                },
            )
        ]

    def close_block(self) -> list[bytes]:
        if self.current_key is None or self.current_index is None:
            return []
        idx = self.current_index
        self.current_key = None
        self.current_index = None
        return [
            self.event(
                "content_block_stop",
                {"type": "content_block_stop", "index": idx},
            )
        ]

    def _open_block(self, key: Any, content_block: dict[str, Any]) -> list[bytes]:
        events = self.close_block()
        idx = self.block_index
        self.block_index += 1
        self.current_key = key
        self.current_index = idx
        events.append(
            self.event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": content_block,
                },
            )
        )
        return events

    def feed(self, delta: Any) -> list[bytes]:
        if isinstance(delta, ReasoningDelta):
            if not delta.text:
                return []
            events: list[bytes] = []
            if self.current_key != "thinking":
                events.extend(
                    self._open_block("thinking", {"type": "thinking", "thinking": ""})
                )
            events.append(
                self.event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self.current_index,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": delta.text,
                        },
                    },
                )
            )
            return events

        if isinstance(delta, ContentDelta):
            if not delta.text:
                return []
            events = []
            if self.current_key != "text":
                events.extend(
                    self._open_block("text", {"type": "text", "text": ""})
                )
            events.append(
                self.event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self.current_index,
                        "delta": {
                            "type": "text_delta",
                            "text": delta.text,
                        },
                    },
                )
            )
            return events

        if isinstance(delta, ToolCallDelta):
            self.has_tool_calls = True
            key = ("tool_use", delta.index)
            events = []
            if self.current_key != key:
                if delta.index != self.next_tool_index or not delta.name:
                    raise ValueError("invalid tool call sequence")
                self.next_tool_index += 1
                events.extend(
                    self._open_block(
                        key,
                        {
                            "type": "tool_use",
                            "id": new_tool_use_id(),
                            "name": delta.name or "",
                            "input": {},
                        },
                    )
                )
            if delta.arguments:
                events.append(
                    self.event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": self.current_index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": delta.arguments,
                            },
                        },
                    )
                )
            return events

        return []

    def finish(self, done: StreamDone) -> list[bytes]:
        events = self.close_block()
        stop_reason, stop_sequence = map_stop_reason(
            done.finish_reason,
            has_tool_calls=self.has_tool_calls,
            stop_sequence=getattr(done, "stop_sequence", None),
        )
        usage: dict[str, Any] = {
            "output_tokens": int(done.completion_tokens or 0),
        }
        if done.prompt_tokens is not None:
            usage["input_tokens"] = int(done.prompt_tokens)
        events.append(
            self.event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": stop_sequence,
                    },
                    "usage": usage,
                },
            )
        )
        events.append(self.event("message_stop", {"type": "message_stop"}))
        return events

    def fail(self) -> bytes:
        return self.event(
            "error",
            anthropic_error_body("generation failed", error_type="api_error"),
        )


async def stream_anthropic_message(request, service, chat, prepared):
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    await response.prepare(request)
    prompt_ids = getattr(prepared, "prompt_ids", None) if prepared is not None else None
    initial_input_tokens = len(prompt_ids) if prompt_ids is not None else 0
    state = AnthropicStream(chat, input_tokens=initial_input_tokens)
    events = service.stream(chat, prepared)
    finished = False
    try:
        for chunk in state.start():
            await response.write(chunk)
        async for event in events:
            if isinstance(event, StreamDone):
                finished = True
                chunks = state.finish(event)
            else:
                chunks = state.feed(event)
            for chunk in chunks:
                await response.write(chunk)
        if not finished:
            await response.write(state.fail())
        await response.write_eof()
    except (ConnectionResetError, BrokenPipeError):
        pass
    except Exception:
        try:
            await response.write(state.fail())
            await response.write_eof()
        except (ConnectionResetError, BrokenPipeError):
            pass
    finally:
        await events.aclose()
    return response
