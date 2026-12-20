from __future__ import annotations

import array
import asyncio
from collections import OrderedDict
from contextlib import aclosing
from dataclasses import dataclass
import hashlib
import os
from typing import Any, AsyncIterator, Optional

from .compute_client import (
    ComputeCapabilities,
    ComputeCancelled,
    ComputeKVStats,
    ComputeProtocolError,
    ComputeUnsupportedError,
    ComputeUnavailableError,
)


@dataclass
class _ReplicaState:
    replica_id: int
    client: Any
    device: str
    max_inflight: int
    ready: bool = False
    inflight_requests: int = 0
    inflight_prompt_tokens: int = 0
    total_routed: int = 0
    prefix_hits: int = 0


class ReplicaRouter:
    def __init__(
        self,
        replicas: list[Any],
        devices: Optional[list[str]] = None,
        prefix_block_tokens: int = 64,
        prefix_lru_capacity: int = 16384,
        max_prefix_blocks: int = 2048,
        imbalance_threshold: Optional[int] = None,
        shared_ple_fd: Optional[int] = None,
    ):
        if not replicas:
            raise ValueError("ReplicaRouter requires at least one replica")
        if prefix_block_tokens < 1:
            raise ValueError("prefix_block_tokens must be >= 1")
        if prefix_lru_capacity < 1:
            raise ValueError("prefix_lru_capacity must be >= 1")
        self._states: list[_ReplicaState] = []
        for idx, client in enumerate(replicas):
            dev = devices[idx] if devices is not None and idx < len(devices) else str(idx)
            cap = int(getattr(client, "max_inflight", getattr(client, "_max_inflight", 4)))
            self._states.append(
                _ReplicaState(
                    replica_id=idx,
                    client=client,
                    device=dev,
                    max_inflight=max(1, cap),
                )
            )
        self._prefix_block_tokens = int(prefix_block_tokens)
        self._prefix_lru_capacity = int(prefix_lru_capacity)
        self._max_prefix_blocks = max(1, int(max_prefix_blocks))
        self._imbalance_threshold = imbalance_threshold
        self._shared_ple_fd = shared_ple_fd
        self._prefix_lru: OrderedDict[bytes, OrderedDict[int, None]] = OrderedDict()
        self._rr_cursor = 0
        self._last_kv_stats: Optional[ComputeKVStats] = None
        self.capabilities = ComputeCapabilities()

    def _close_shared_ple_fd(self) -> None:
        fd = self._shared_ple_fd
        if fd is not None:
            self._shared_ple_fd = None
            try:
                os.close(fd)
            except OSError:
                pass

    async def start(self) -> None:
        try:
            results = await asyncio.gather(
                *(state.client.start() for state in self._states),
                return_exceptions=True,
            )
            first_error: Optional[BaseException] = None
            for state, result in zip(self._states, results):
                if isinstance(result, BaseException):
                    if first_error is None:
                        first_error = result
                else:
                    state.ready = True
            if first_error is not None:
                raise first_error
            first_caps = self._states[0].client.capabilities if self._states else ComputeCapabilities()
            checkpoints = [getattr(s.client.capabilities, "prefix_cache_checkpoints", None)
                           for s in self._states]
            host_bytes = [getattr(s.client.capabilities, "prefix_cache_host_bytes", None)
                          for s in self._states]
            max_seq_lens = [getattr(s.client.capabilities, "max_seq_len", None)
                            for s in self._states]
            clef_prompts = [getattr(s.client.capabilities, "clef_max_prompt_tokens", None)
                            for s in self._states]
            clef_qs = [getattr(s.client.capabilities, "clef_max_questions", None)
                       for s in self._states]
            clef_os = [getattr(s.client.capabilities, "clef_max_options", None)
                       for s in self._states]
            clef_lexs = [getattr(s.client.capabilities, "clef_max_lex_tokens", None)
                         for s in self._states]

            def common_capability(name: str):
                values = [getattr(state.client.capabilities, name, None) for state in self._states]
                return values[0] if values and all(v == values[0] for v in values) else None

            self.capabilities = ComputeCapabilities(
                prefix_cache=all(
                    bool(getattr(state.client.capabilities, "prefix_cache", False))
                    for state in self._states
                ),
                prefix_cache_checkpoints=sum(checkpoints) if None not in checkpoints else None,
                prefix_cache_checkpoints_auto=getattr(first_caps, "prefix_cache_checkpoints_auto", None),
                prefix_cache_policy=getattr(first_caps, "prefix_cache_policy", None),
                prefix_cache_host_bytes=sum(host_bytes) if None not in host_bytes else None,
                max_seq_len=min((n for n in max_seq_lens if n is not None), default=None),
                max_seq_len_auto=common_capability("max_seq_len_auto"),
                kv_cache_dtype=common_capability("kv_cache_dtype"),
                mtp_kv_cache_dtype=common_capability("mtp_kv_cache_dtype"),
                kv_cache_dtype_auto=common_capability("kv_cache_dtype_auto"),
                kv_tier=common_capability("kv_tier"),
                mtp_enabled=common_capability("mtp_enabled"),
                mtp_auto=common_capability("mtp_auto"),
                mtp_drafts=common_capability("mtp_drafts"),
                mtp_c1_auto_drafts=common_capability("mtp_c1_auto_drafts"),
                mtp_c1_dyn_k=common_capability("mtp_c1_dyn_k"),
                spec_mode=common_capability("spec_mode"),
                spec_drafts=common_capability("spec_drafts"),
                spec_adaptive=common_capability("spec_adaptive"),
                spec_verify_budget=common_capability("spec_verify_budget"),
                spec_budget_policy=common_capability("spec_budget_policy"),
                ngram_enabled=common_capability("ngram_enabled"),
                systemone=all(
                    bool(getattr(state.client.capabilities, "systemone", False))
                    for state in self._states
                ),
                vision_supported=all(
                    bool(getattr(state.client.capabilities, "vision_supported", False))
                    for state in self._states
                ),
                vision_gpu=all(
                    bool(getattr(state.client.capabilities, "vision_gpu", False))
                    for state in self._states
                ),
                vision_payload_format=(
                    getattr(first_caps, "vision_payload_format", "none")
                    if all(
                        bool(getattr(state.client.capabilities, "vision_supported", False))
                        for state in self._states
                    )
                    else "none"
                ),
                clef_max_prompt_tokens=min((n for n in clef_prompts if n is not None), default=None),
                clef_max_questions=min((n for n in clef_qs if n is not None), default=None),
                clef_max_options=min((n for n in clef_os if n is not None), default=None),
                clef_max_lex_tokens=min((n for n in clef_lexs if n is not None), default=None),
            )
        except BaseException:
            await self.shutdown(timeout=5.0)
            raise
        finally:
            self._close_shared_ple_fd()

    @staticmethod
    def _replica_alive(client: Any) -> bool:
        return getattr(client, "fatal_error", None) is None and client.is_alive()

    def is_alive(self) -> bool:
        if self.fatal_error is not None:
            return False
        return any(state.ready and self._replica_alive(state.client) for state in self._states)

    @property
    def fatal_error(self) -> Optional[BaseException]:
        for state in self._states:
            error = getattr(state.client, "fatal_error", None)
            if error is not None:
                return error
        return None

    @property
    def replica_count(self) -> int:
        return len(self._states)

    @property
    def inflight(self) -> int:
        return sum(int(state.client.inflight) for state in self._states)

    @property
    def queued(self) -> int:
        return sum(int(state.client.queued) for state in self._states)

    @property
    def last_kv_stats(self) -> Optional[ComputeKVStats]:
        return self._last_kv_stats

    def health_summary(self) -> list[dict[str, Any]]:
        summary: list[dict[str, Any]] = []
        for state in self._states:
            alive = bool(self._replica_alive(state.client))
            summary.append(
                {
                    "replica_id": state.replica_id,
                    "device": state.device,
                    "healthy": alive,
                    "ready": bool(state.ready and alive),
                    "inflight_requests": state.inflight_requests,
                    "queued_requests": int(state.client.queued),
                    "inflight_prompt_tokens": state.inflight_prompt_tokens,
                    "max_concurrent_requests": state.max_inflight,
                    "total_routed": state.total_routed,
                    "prefix_hits": state.prefix_hits,
                }
            )
        return summary

    def healthy_replica_count(self) -> int:
        return sum(1 for state in self._states if state.ready and self._replica_alive(state.client))

    async def kv_stats(self, timeout: float = 5.0) -> Optional[ComputeKVStats]:
        healthy = [state for state in self._states if state.ready and self._replica_alive(state.client)]
        if not healthy:
            return None
        results = await asyncio.gather(
            *(state.client.kv_stats(timeout=timeout) for state in healthy),
            return_exceptions=True,
        )
        valid: list[ComputeKVStats] = []
        first_err: Optional[Exception] = None
        for item in results:
            if isinstance(item, ComputeKVStats):
                valid.append(item)
            elif isinstance(item, Exception) and first_err is None:
                first_err = item
        if first_err is not None:
            raise first_err
        if not valid:
            return None
        page_tokens = valid[0].page_tokens
        if len(valid) != len(healthy) or any(s.page_tokens != page_tokens for s in valid):
            raise ComputeProtocolError("incomplete or inconsistent replica KV statistics")
        total_pages = sum(s.total_pages for s in valid)
        used_pages = sum(s.used_pages for s in valid)
        free_pages = sum(s.free_pages for s in valid)
        capacity_tokens = sum(s.capacity_tokens for s in valid)
        free_tokens = sum(s.free_tokens for s in valid)
        active_requests = sum(s.active_requests for s in valid)
        queued_requests = sum(s.queued_requests for s in valid)
        banker_safe = all(s.banker_safe for s in valid)
        overcommit_pages = sum(s.overcommit_pages for s in valid)
        merged_draft_slots: Optional[list[dict]] = None
        if any(s.draft_slots is not None for s in valid):
            merged_draft_slots = []
            for s in valid:
                if s.draft_slots:
                    merged_draft_slots.extend(s.draft_slots)
        merged = ComputeKVStats(
            page_tokens=page_tokens,
            total_pages=total_pages,
            used_pages=used_pages,
            free_pages=free_pages,
            capacity_tokens=capacity_tokens,
            free_tokens=free_tokens,
            active_requests=active_requests,
            queued_requests=queued_requests,
            banker_safe=banker_safe,
            overcommit_pages=overcommit_pages,
            draft_slots=merged_draft_slots,
        )
        self._last_kv_stats = merged
        return merged

    def _prefix_hashes(self, prompt_ids: list[int]) -> list[bytes]:
        block = self._prefix_block_tokens
        count = min(len(prompt_ids) // block, self._max_prefix_blocks)
        if count <= 0:
            return []
        hashes: list[bytes] = []
        prev = b""
        for idx in range(count):
            start = idx * block
            chunk = array.array("q", prompt_ids[start : start + block]).tobytes()
            h = hashlib.blake2b(prev + chunk, digest_size=8).digest()
            hashes.append(h)
            prev = h
        return hashes

    def _record_prefix(self, hashes: list[bytes], replica_id: int) -> None:
        for h in hashes:
            holders = self._prefix_lru.get(h)
            if holders is None:
                holders = OrderedDict()
                self._prefix_lru[h] = holders
            else:
                self._prefix_lru.move_to_end(h)
            holders[replica_id] = None
            holders.move_to_end(replica_id)
            while len(self._prefix_lru) > self._prefix_lru_capacity:
                self._prefix_lru.popitem(last=False)

    def _select_replica(self, prompt_ids: list[int]) -> tuple[_ReplicaState, list[bytes], bool]:
        healthy = [state for state in self._states if state.ready and self._replica_alive(state.client)]
        if not healthy:
            raise ComputeUnavailableError("no healthy compute replicas available")
        healthy_by_id = {state.replica_id: state for state in healthy}
        min_inflight = min(state.inflight_requests for state in healthy)
        hashes = self._prefix_hashes(prompt_ids) if self.capabilities.prefix_cache else []

        matched_state: Optional[_ReplicaState] = None
        if hashes:
            for h in reversed(hashes):
                holders = self._prefix_lru.get(h)
                if not holders:
                    continue
                self._prefix_lru.move_to_end(h)
                recency_ids = list(holders.keys())
                candidates: list[tuple[int, int, int, _ReplicaState]] = []
                for rank, rid in enumerate(reversed(recency_ids)):
                    state = healthy_by_id.get(rid)
                    if state is None:
                        continue
                    threshold = (
                        self._imbalance_threshold
                        if self._imbalance_threshold is not None
                        else max(2, state.max_inflight // 4)
                    )
                    if (
                        state.inflight_requests < state.max_inflight
                        and state.inflight_requests <= min_inflight + threshold
                    ):
                        candidates.append(
                            (state.inflight_requests, state.inflight_prompt_tokens, rank, state)
                        )
                if candidates:
                    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
                    matched_state = candidates[0][3]
                    break
                if any(rid in healthy_by_id for rid in recency_ids):
                    break

        if matched_state is not None:
            return matched_state, hashes, True

        n = len(self._states)
        cursor = self._rr_cursor % n
        chosen = min(
            healthy,
            key=lambda s: (
                s.inflight_requests,
                s.inflight_prompt_tokens,
                (s.replica_id - cursor) % n,
            ),
        )
        self._rr_cursor = (chosen.replica_id + 1) % n
        return chosen, hashes, False

    async def generate(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        top_k: int = 0,
        seed: Optional[int] = None,
        prefix_cache_checkpoint_position: int = 0,
        reasoning_budget_tokens: int = 0,
        reasoning_close_token: int = -1,
        grammar=None,
        ignore_eos: bool = False,
        post_thinking: Optional[dict] = None,
        reasoning_open_token: int = -1,
        presence_penalty: float = 0.0,
        reasoning_soft_close_tokens: Optional[tuple[int, ...] | list[int]] = None,
        prefix_cache_save_hint: int = 0,
        mm_payload_path: Optional[str] = None,
        mrope_delta: int = 0,
    ) -> dict:
        async with aclosing(
            self.generate_stream(
                input_ids,
                max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                top_k=top_k,
                seed=seed,
                prefix_cache_checkpoint_position=prefix_cache_checkpoint_position,
                reasoning_budget_tokens=reasoning_budget_tokens,
                reasoning_close_token=reasoning_close_token,
                grammar=grammar,
                ignore_eos=ignore_eos,
                post_thinking=post_thinking,
                reasoning_open_token=reasoning_open_token,
                presence_penalty=presence_penalty,
                reasoning_soft_close_tokens=reasoning_soft_close_tokens,
                prefix_cache_save_hint=prefix_cache_save_hint,
                mm_payload_path=mm_payload_path,
                mrope_delta=mrope_delta,
            )
        ) as stream:
            async for event in stream:
                if "done" in event:
                    done = event["done"]
                    if done.get("finish_reason") == "cancelled":
                        raise ComputeCancelled("request was cancelled")
                    return done
        raise ComputeProtocolError("compute stream ended without a terminal event")

    async def generate_stream(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        top_k: int = 0,
        seed: Optional[int] = None,
        prefix_cache_checkpoint_position: int = 0,
        reasoning_budget_tokens: int = 0,
        reasoning_close_token: int = -1,
        grammar=None,
        ignore_eos: bool = False,
        post_thinking: Optional[dict] = None,
        reasoning_open_token: int = -1,
        presence_penalty: float = 0.0,
        reasoning_soft_close_tokens: Optional[tuple[int, ...] | list[int]] = None,
        prefix_cache_save_hint: int = 0,
        mm_payload_path: Optional[str] = None,
        mrope_delta: int = 0,
    ) -> AsyncIterator[dict]:
        state, hashes, prefix_hit = self._select_replica(input_ids)
        prompt_tokens = len(input_ids)
        state.inflight_requests += 1
        state.inflight_prompt_tokens += prompt_tokens
        state.total_routed += 1
        if prefix_hit:
            state.prefix_hits += 1
        try:
            extra_kwargs: dict[str, Any] = {}
            if prefix_cache_save_hint != 0:
                extra_kwargs["prefix_cache_save_hint"] = prefix_cache_save_hint
            if mm_payload_path:
                extra_kwargs["mm_payload_path"] = mm_payload_path
                extra_kwargs["mrope_delta"] = mrope_delta
            stream = state.client.generate_stream(
                input_ids,
                max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                min_p=min_p,
                top_k=top_k,
                seed=seed,
                prefix_cache_checkpoint_position=prefix_cache_checkpoint_position,
                reasoning_budget_tokens=reasoning_budget_tokens,
                reasoning_close_token=reasoning_close_token,
                grammar=grammar,
                ignore_eos=ignore_eos,
                post_thinking=post_thinking,
                reasoning_open_token=reasoning_open_token,
                presence_penalty=presence_penalty,
                reasoning_soft_close_tokens=reasoning_soft_close_tokens,
                **extra_kwargs,
            )
            terminal = None
            async with aclosing(stream):
                async for event in stream:
                    if terminal is not None:
                        raise ComputeProtocolError("event after terminal compute response")
                    if "done" in event:
                        terminal = event
                    else:
                        yield event
            if terminal is not None:
                done = terminal["done"]
                if (not mm_payload_path and hashes and isinstance(done, dict)
                        and done.get("finish_reason") in ("stop", "length")):
                    self._record_prefix(hashes, state.replica_id)
                yield terminal
        finally:
            state.inflight_requests -= 1
            state.inflight_prompt_tokens -= prompt_tokens

    async def clef_decide(
        self,
        input_ids: list[int],
        questions: list[dict],
        *,
        prefix_cache_save_hint: int = 0,
    ) -> dict:
        if not self.capabilities.systemone:
            raise ComputeUnsupportedError("not all replicas support systemone")
        state, hashes, prefix_hit = self._select_replica(input_ids)
        prompt_tokens = len(input_ids)
        state.inflight_requests += 1
        state.inflight_prompt_tokens += prompt_tokens
        state.total_routed += 1
        if prefix_hit:
            state.prefix_hits += 1
        try:
            result = await state.client.clef_decide(
                input_ids,
                questions,
                prefix_cache_save_hint=prefix_cache_save_hint,
            )
            if hashes:
                self._record_prefix(hashes, state.replica_id)
            return result
        finally:
            state.inflight_requests -= 1
            state.inflight_prompt_tokens -= prompt_tokens

    async def shutdown(self, timeout: float = 10.0) -> None:
        for state in self._states:
            state.ready = False
        try:
            await asyncio.gather(
                *(state.client.shutdown(timeout=timeout) for state in self._states),
                return_exceptions=True,
            )
        finally:
            self._close_shared_ple_fd()
