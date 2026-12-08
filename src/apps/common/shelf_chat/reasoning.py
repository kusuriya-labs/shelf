"""Qwen3.8 generation region split.

A thinking-enabled generation starts inside the assistant turn's ``<think>``
block (the chat template writes the opening tag into the prompt) and leaves it
with a single ``</think>`` control token. This module turns that token sequence
into the two user-visible regions:

    generated token IDs
          -> REASONING region (tokens before ``</think>``)
          -> ANSWER region    (tokens after  ``</think>``)

The split is performed on raw token IDs, so no boundary text is ever decoded
into either region. Both the streaming and the non-streaming path drive the
same parser, which is what keeps ``join(stream deltas) == non_stream text``.

This module has no tokenizer dependency: ``decode`` is injected as a callable
so the state machine is testable without a model.
"""

from __future__ import annotations

from codecs import getincrementaldecoder
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

REASONING = "reasoning"
ANSWER = "answer"

__all__ = [
    "ANSWER",
    "REASONING",
    "GenerationRegionParser",
    "RegionDelta",
    "RegionText",
    "split_regions",
]


@dataclass(frozen=True)
class RegionDelta:
    region: str
    text: str


@dataclass(frozen=True)
class RegionText:
    reasoning: str
    answer: str
    closed: bool
    reasoning_tokens: int
    answer_tokens: int


class _RegionDecoder:
    def __init__(self, region, start, decode, token_bytes):
        self.region = region
        self.start = self.offset = start
        self.decode = decode
        self.token_bytes = token_bytes
        self.utf8 = getincrementaldecoder("utf-8")("replace") if token_bytes else None
        self.strip_leading = region == ANSWER
        self.parts: list[str] = []
        self.closed = False
        self.resynced = None

    def text(self) -> str:
        if len(self.parts) > 1:
            self.parts = ["".join(self.parts)]
        return self.parts[0] if self.parts else ""

    def resync(self, text: str) -> None:
        self.parts = [text]
        self.resynced = text
        self.offset = self.start
        self.strip_leading = self.region == ANSWER
        if self.utf8 is not None:
            self.utf8.reset()

    def advance(self, ids, end, *, final):
        if self.closed or (not final and self.utf8 is None):
            return ""
        self.closed = final
        if self.utf8 is None:
            delta = self.decode(ids[self.start:end])
        else:
            raw = b"".join(self.token_bytes(token) for token in ids[self.offset:end])
            delta = self.utf8.decode(raw, final)
        self.offset = end
        if self.strip_leading:
            delta = delta.lstrip()
            self.strip_leading = not delta
        if self.resynced is not None:
            prefix = self.resynced
            if not delta.startswith(prefix):
                if final:
                    self.parts = [delta]
                else:
                    self.resync(prefix)
                return ""
            delta = delta[len(prefix):]
            self.resynced = None
        if delta:
            self.parts.append(delta)
        return delta


class GenerationRegionParser:
    """Incremental ``REASONING`` / ``ANSWER`` splitter for one generation.

    ``close_ids`` is the token representation of the reasoning close tag as the
    active tokenizer encodes it. It may be a single control token or a short
    token sequence; the boundary is recognised only when the complete sequence
    has been generated, so a partial match is never emitted.

    ``thinking=False`` starts directly in ``ANSWER``: the non-thinking prompt
    already closes the thinking block, so nothing in the generation belongs to
    reasoning.
    """

    def __init__(self, decode: Callable[[Sequence[int]], str],
                 close_ids: Sequence[int], *, thinking: bool = True,
                 token_bytes: Optional[Callable[[int], bytes]] = None):
        self._decode = decode
        self._token_bytes = token_bytes
        self._close_ids = tuple(int(token) for token in close_ids)
        self._thinking = bool(thinking)
        self._ids: list[int] = []
        self._scan = 0
        self._cut: Optional[int] = None
        self._reasoning_stream = _RegionDecoder(REASONING, 0, decode, token_bytes)
        self._answer_stream: Optional[_RegionDecoder] = None
        self._finalized = False
        if not self._thinking:
            self._cut = 0
            self._reasoning_stream.closed = True
            self._answer_stream = _RegionDecoder(ANSWER, 0, decode, token_bytes)

    @property
    def thinking(self) -> bool:
        return self._thinking

    @property
    def reasoning(self) -> str:
        return self._reasoning_stream.text()

    @property
    def answer(self) -> str:
        if self._answer_stream is None:
            return ""
        return self._answer_stream.text()

    @property
    def closed(self) -> bool:
        return self._cut is not None

    @property
    def token_count(self) -> int:
        return len(self._ids)

    @property
    def reasoning_tokens(self) -> int:
        return 0 if self._cut is None else self._reasoning_end()

    @property
    def answer_tokens(self) -> int:
        return 0 if self._cut is None else len(self._ids) - self._cut

    def text(self, region: str) -> str:
        return self.reasoning if region == REASONING else self.answer

    def emitted(self, region: str) -> str:
        return self.text(region)

    def resync(self, region: str, text: str) -> None:
        if region == REASONING:
            self._reasoning_stream.resync(text)
        else:
            if self._answer_stream is None:
                start = 0 if self._cut is None else self._cut
                self._answer_stream = _RegionDecoder(ANSWER, start, self._decode, self._token_bytes)
            self._answer_stream.resync(text)

    def feed(self, token_ids: Sequence[int]) -> list[RegionDelta]:
        if self._finalized:
            raise RuntimeError("generation region parser already finalized")
        for token_id in token_ids:
            self._ids.append(int(token_id))
        return self._advance(final=False)

    def finalize(self) -> list[RegionDelta]:
        if self._finalized:
            raise RuntimeError("generation region parser already finalized")
        self._finalized = True
        return self._advance(final=True)

    def result(self) -> RegionText:
        return RegionText(
            reasoning=self.reasoning,
            answer=self.answer,
            closed=self.closed,
            reasoning_tokens=self.reasoning_tokens,
            answer_tokens=self.answer_tokens,
        )

    def _advance(self, *, final: bool) -> list[RegionDelta]:
        self._locate_boundary()
        deltas: list[RegionDelta] = []
        if self._cut is None:
            safe_end = len(self._ids) - self._partial_close_hold(final=final)
            delta = self._reasoning_stream.advance(
                self._ids, safe_end, final=final)
            if delta:
                deltas.append(RegionDelta(region=REASONING, text=delta))
            return deltas

        if not self._reasoning_stream.closed:
            delta = self._reasoning_stream.advance(
                self._ids, self._reasoning_end(), final=True)
            if delta:
                deltas.append(RegionDelta(region=REASONING, text=delta))

        if self._answer_stream is None:
            self._answer_stream = _RegionDecoder(
                ANSWER, self._cut, self._decode, self._token_bytes)
        elif self._answer_stream.start != self._cut:
            self._answer_stream.start = self._cut
            self._answer_stream.resync(self._answer_stream.text())

        delta = self._answer_stream.advance(
            self._ids, len(self._ids), final=final)
        if delta:
            deltas.append(RegionDelta(region=ANSWER, text=delta))
        return deltas

    def _partial_close_hold(self, *, final: bool) -> int:
        if final:
            return 0
        width = len(self._close_ids)
        if width <= 1:
            return 0
        max_hold = min(width - 1, len(self._ids))
        for size in range(max_hold, 0, -1):
            if tuple(self._ids[-size:]) == self._close_ids[:size]:
                return size
        return 0

    def _reasoning_end(self) -> int:
        if self._cut is None:
            return 0
        return max(0, self._cut - len(self._close_ids))

    def _locate_boundary(self) -> None:
        if self._cut is not None:
            return
        width = len(self._close_ids)
        if width == 0 or len(self._ids) < width:
            return
        limit = len(self._ids) - width
        position = self._scan
        if width == 1:
            target = self._close_ids[0]
            while position <= limit:
                if self._ids[position] == target:
                    self._cut = position + 1
                    return
                position += 1
        else:
            while position <= limit:
                if tuple(self._ids[position:position + width]) == self._close_ids:
                    self._cut = position + width
                    return
                position += 1
        self._scan = max(self._scan, limit + 1)


def split_regions(decode: Callable[[Sequence[int]], str],
                  generated_ids: Sequence[int], close_ids: Sequence[int],
                  *, thinking: bool = True) -> RegionText:
    parser = GenerationRegionParser(decode, close_ids, thinking=thinking)
    parser.feed(generated_ids)
    parser.finalize()
    return parser.result()
