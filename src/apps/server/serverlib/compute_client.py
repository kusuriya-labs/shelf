"""Async JSONL client for ``shelf-compute --serve-stdio``.

One compute process is started per server instance and held for its lifetime.
Each line holds an event or a negotiated array of events. One reader routes
events to per-request mailboxes by ``request_id``; events without a request ID
(pong / shutdown) go to a control queue. Exactly one stdout consumer and one
stdin writer exist per process.
"""

from __future__ import annotations

import asyncio
import ctypes
from contextlib import aclosing
import json
import os
import re
import secrets
import signal
import sys
import time
from dataclasses import dataclass
from typing import AsyncIterator, Optional


_PR_SET_PDEATHSIG = 1
_STDOUT_LIMIT_BYTES = 16 * 1024 * 1024
_COOP_JSON_CHUNK = 8192
_READER_BURST_YIELD = 64
_SEED_MAX = (1 << 63) - 1
_libc = ctypes.CDLL(None, use_errno=True) if sys.platform.startswith("linux") else None


def _encode_json_line(payload: dict) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"


async def _encode_large_json_line(payload: dict) -> bytes:
    ids = payload["input_ids"]
    meta = {key: value for key, value in payload.items() if key != "input_ids"}
    head = json.dumps(meta, separators=(",", ":"))
    parts = [head[:-1], ',"input_ids":[' if len(head) > 2 else '"input_ids":[']
    for offset in range(0, len(ids), _COOP_JSON_CHUNK):
        if offset:
            parts.append(",")
        parts.append(json.dumps(ids[offset:offset + _COOP_JSON_CHUNK], separators=(",", ":"))[1:-1])
        await asyncio.sleep(0)
    parts.append("]}\n")
    return "".join(parts).encode("utf-8")


def new_random_seed() -> int:
    return secrets.randbelow(_SEED_MAX) + 1


def _set_parent_death_signal() -> None:
    os.setpgrp()
    if _libc is None:
        return
    _libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM))


class ComputeError(RuntimeError):
    """Raised when the compute process fails or reports an error event."""


class ComputeUnavailableError(ComputeError):
    pass


class ComputeFatalError(ComputeUnavailableError):
    pass


def is_fatal_compute_error(message: str) -> bool:
    lowered = message.lower()
    return "p2p team aborted" in lowered or "p2p barrier timed out" in lowered


class ComputeInvalidArgument(ComputeError):
    """Raised when compute rejects the request before generation."""


class ComputeUnsupportedError(ComputeError):
    """Raised when compute reports an unsupported operation for the loaded model."""


class ComputeProtocolError(ComputeError):
    """Raised when the compute process violates the JSONL protocol."""


class ComputeCancelled(ComputeError):
    """Raised when a generation ended because this client cancelled it."""


@dataclass(frozen=True)
class ComputeCapabilities:
    prefix_cache: bool = False
    prefix_cache_checkpoints: Optional[int] = None
    prefix_cache_checkpoints_auto: Optional[bool] = None
    prefix_cache_policy: Optional[str] = None
    prefix_cache_host_bytes: Optional[int] = None
    max_seq_len: Optional[int] = None
    systemone: bool = False
    vision_supported: bool = False
    vision_gpu: bool = False
    vision_payload_format: str = "none"
    clef_max_prompt_tokens: Optional[int] = None
    clef_max_questions: Optional[int] = None
    clef_max_options: Optional[int] = None
    clef_max_lex_tokens: Optional[int] = None
    batch_frames: bool = False
    max_seq_len_auto: Optional[bool] = None
    kv_cache_dtype: Optional[str] = None
    mtp_kv_cache_dtype: Optional[str] = None
    kv_cache_dtype_auto: Optional[bool] = None
    kv_tier: Optional[bool] = None
    mtp_enabled: Optional[bool] = None
    mtp_auto: Optional[bool] = None
    mtp_drafts: Optional[int] = None
    mtp_c1_auto_drafts: Optional[int] = None
    mtp_c1_dyn_k: Optional[bool] = None
    spec_mode: Optional[str] = None
    spec_drafts: Optional[int] = None
    spec_adaptive: Optional[bool] = None
    spec_verify_budget: Optional[int] = None
    spec_budget_policy: Optional[str] = None
    ngram_enabled: Optional[bool] = None

    @classmethod
    def from_pong(cls, pong: dict) -> "ComputeCapabilities":
        caps = pong.get("capabilities") or {}
        if not isinstance(caps, dict):
            caps = {}
        checkpoints = _non_negative_int(caps.get("prefix_cache_checkpoints"))
        host_bytes = _non_negative_int(caps.get("prefix_cache_host_bytes"))
        max_seq_len = _non_negative_int(caps.get("max_seq_len"))
        if max_seq_len == 0:
            max_seq_len = None
        raw_max_seq_auto = caps.get("max_seq_len_auto")
        max_seq_len_auto = raw_max_seq_auto if isinstance(raw_max_seq_auto, bool) else None
        raw_kv_dtype = caps.get("kv_cache_dtype")
        kv_cache_dtype = raw_kv_dtype if isinstance(raw_kv_dtype, str) and raw_kv_dtype else None
        raw_mtp_kv = caps.get("mtp_kv_cache_dtype")
        raw_kv_auto = caps.get("kv_cache_dtype_auto")
        kv_cache_dtype_auto = raw_kv_auto if isinstance(raw_kv_auto, bool) else None
        raw_kv_tier = caps.get("kv_tier")
        kv_tier = raw_kv_tier if isinstance(raw_kv_tier, bool) else None
        raw_mtp_enabled = caps.get("mtp_enabled")
        if not isinstance(raw_mtp_enabled, bool) and isinstance(caps.get("mtp"), bool):
            raw_mtp_enabled = caps.get("mtp")
        mtp_enabled = raw_mtp_enabled if isinstance(raw_mtp_enabled, bool) else None
        raw_mtp_auto = caps.get("mtp_auto")
        mtp_auto = raw_mtp_auto if isinstance(raw_mtp_auto, bool) else None
        mtp_drafts = _non_negative_int(caps.get("mtp_drafts"))
        if mtp_drafts is None and mtp_enabled is True:
            mtp_drafts = _non_negative_int(caps.get("max_mtp_drafts"))
        mtp_c1_auto_drafts = _non_negative_int(caps.get("mtp_c1_auto_drafts"))
        raw_c1_dyn_k = caps.get("mtp_c1_dyn_k")
        mtp_c1_dyn_k = raw_c1_dyn_k if isinstance(raw_c1_dyn_k, bool) else None
        raw_spec_mode = caps.get("spec_mode")
        spec_mode = raw_spec_mode if isinstance(raw_spec_mode, str) and raw_spec_mode else None
        if spec_mode is None and mtp_enabled is True:
            spec_mode = "mtp"
        spec_drafts = _non_negative_int(caps.get("spec_drafts"))
        raw_spec_adaptive = caps.get("spec_adaptive")
        spec_adaptive = raw_spec_adaptive if isinstance(raw_spec_adaptive, bool) else None
        raw_ngram = caps.get("ngram_enabled")
        ngram_enabled = raw_ngram if isinstance(raw_ngram, bool) else None
        if ngram_enabled is None and "max_mtp_drafts" in caps and "mtp" in caps:
            ngram_enabled = False
        raw_auto = caps.get("prefix_cache_checkpoints_auto")
        checkpoints_auto = raw_auto if isinstance(raw_auto, bool) else None
        raw_policy = caps.get("prefix_cache_policy")
        policy = raw_policy if isinstance(raw_policy, str) and raw_policy else None
        clef_prompt = _non_negative_int(caps.get("clef_max_prompt_tokens"))
        clef_questions = _non_negative_int(caps.get("clef_max_questions"))
        clef_options = _non_negative_int(caps.get("clef_max_options"))
        clef_lex = _non_negative_int(caps.get("clef_max_lex_tokens"))
        return cls(
            prefix_cache=bool(caps.get("prefix_cache", False)),
            prefix_cache_checkpoints=checkpoints,
            prefix_cache_checkpoints_auto=checkpoints_auto,
            prefix_cache_policy=policy,
            prefix_cache_host_bytes=host_bytes,
            max_seq_len=max_seq_len,
            max_seq_len_auto=max_seq_len_auto,
            kv_cache_dtype=kv_cache_dtype,
            mtp_kv_cache_dtype=raw_mtp_kv if isinstance(raw_mtp_kv, str) and raw_mtp_kv else None,
            kv_cache_dtype_auto=kv_cache_dtype_auto,
            kv_tier=kv_tier,
            mtp_enabled=mtp_enabled,
            mtp_auto=mtp_auto,
            mtp_drafts=mtp_drafts,
            mtp_c1_auto_drafts=mtp_c1_auto_drafts,
            mtp_c1_dyn_k=mtp_c1_dyn_k,
            spec_mode=spec_mode,
            spec_drafts=spec_drafts,
            spec_adaptive=spec_adaptive,
            spec_verify_budget=_non_negative_int(caps.get("spec_verify_budget")),
            spec_budget_policy=(caps.get("spec_budget_policy") if caps.get("spec_budget_policy")
                                in ("auto", "concentrate", "balanced") else None),
            ngram_enabled=ngram_enabled,
            systemone=caps.get("systemone") is True,
            vision_supported=(
                caps.get("vision_supported") is True
                if "vision_supported" in caps
                else caps.get("vision_gpu") is True
            ),
            vision_gpu=caps.get("vision_gpu") is True,
            vision_payload_format=(
                str(caps.get("vision_payload_format"))
                if isinstance(caps.get("vision_payload_format"), str)
                else ("SHLFMM02" if caps.get("vision_gpu") is True else "none")
            ),
            clef_max_prompt_tokens=clef_prompt or None,
            clef_max_questions=clef_questions or None,
            clef_max_options=clef_options or None,
            clef_max_lex_tokens=clef_lex or None,
            batch_frames=caps.get("batch_frames") is True,
        )


def _non_negative_int(value) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


@dataclass(frozen=True)
class ComputeKVStats:
    page_tokens: int
    total_pages: int
    used_pages: int
    free_pages: int
    capacity_tokens: int
    free_tokens: int
    active_requests: int
    queued_requests: int
    banker_safe: bool
    overcommit_pages: int
    draft_slots: Optional[list[dict]] = None

    @classmethod
    def from_event(cls, event: dict) -> Optional["ComputeKVStats"]:
        kv = event.get("kv")
        if not isinstance(kv, dict):
            return None
        fields = {}
        for name in (
            "page_tokens",
            "total_pages",
            "used_pages",
            "free_pages",
            "capacity_tokens",
            "free_tokens",
            "active_requests",
            "queued_requests",
            "overcommit_pages",
        ):
            value = _non_negative_int(kv.get(name))
            if value is None:
                return None
            fields[name] = value
        banker_safe = kv.get("banker_safe")
        if not isinstance(banker_safe, bool):
            return None
        return cls(banker_safe=banker_safe, draft_slots=event.get("slots"), **fields)

    def to_wire(self) -> dict:
        return {
            "page_tokens": self.page_tokens,
            "total_pages": self.total_pages,
            "used_pages": self.used_pages,
            "free_pages": self.free_pages,
            "capacity_tokens": self.capacity_tokens,
            "free_tokens": self.free_tokens,
            "active_requests": self.active_requests,
            "queued_requests": self.queued_requests,
            "banker_safe": self.banker_safe,
            "overcommit_pages": self.overcommit_pages,
        }


class AsyncComputeClient:
    def __init__(
        self,
        argv: list[str],
        max_inflight: int = 4,
        log=None,
        startup_timeout: float = 300.0,
        env: Optional[dict[str, str]] = None,
        pass_fds: tuple[int, ...] = (),
        log_prefix: str = "[compute] ",
    ):
        self._startup_timeout = startup_timeout
        self._argv = list(argv)
        self._env = dict(env) if env is not None else None
        self._pass_fds = tuple(pass_fds)
        self._log_prefix = log_prefix
        self._log = log if log is not None else sys.stderr
        self._process_group: Optional[int] = None
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._mailboxes: dict[int, asyncio.Queue] = {}
        self._control: asyncio.Queue = asyncio.Queue()
        self._write_lock = asyncio.Lock()
        self._large_encode_lock = asyncio.Lock()
        self._state_changed = asyncio.Condition()
        self._control_lock = asyncio.Lock()
        self._next_request_id = 1
        self._max_inflight = max(1, int(max_inflight))
        self._inflight = 0
        self._queued = 0
        self._reader_error: Optional[ComputeError] = None
        self._closing = False
        self._shutdown_started = False
        self._stdout_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._last_kv_stats: Optional[ComputeKVStats] = None
        self.capabilities = ComputeCapabilities()

    # ---------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        if self._proc is not None:
            raise ComputeError("compute process already started")
        subprocess_kwargs = {}
        if _libc is not None:
            subprocess_kwargs["preexec_fn"] = _set_parent_death_signal
        if self._env is not None:
            subprocess_kwargs["env"] = self._env
        if self._pass_fds:
            subprocess_kwargs["pass_fds"] = self._pass_fds
        self._proc = await asyncio.create_subprocess_exec(
            *self._argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_STDOUT_LIMIT_BYTES,
            **subprocess_kwargs,
        )
        self._process_group = self._proc.pid if _libc is not None else None
        self._stdout_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())
        try:
            pong = await self.ping(timeout=self._startup_timeout)
        except BaseException:
            await self.shutdown(timeout=2.0)
            raise
        self.capabilities = ComputeCapabilities.from_pong(pong)

    def is_alive(self) -> bool:
        return self._reader_error is None and self._proc is not None and self._proc.returncode is None

    @property
    def fatal_error(self) -> Optional[ComputeError]:
        if self._reader_error is not None and is_fatal_compute_error(str(self._reader_error)):
            return self._reader_error
        return None

    @staticmethod
    def _unpack_frame(decoded) -> list[dict]:
        if isinstance(decoded, dict):
            if decoded.get("event") == "batch":
                items = decoded.get("events")
                if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
                    raise ComputeProtocolError("invalid compute batch envelope")
                return items
            return [decoded]
        if isinstance(decoded, list):
            if any(not isinstance(item, dict) for item in decoded):
                raise ComputeProtocolError("invalid compute batch array frame")
            return decoded
        raise ComputeProtocolError("compute stdout frame must be a JSON object or array")

    def _dispatch_event(self, event: dict) -> None:
        request_id = event.get("request_id")
        if request_id is None:
            self._control.put_nowait(event)
        else:
            mailbox = self._mailboxes.get(int(request_id))
            if mailbox is not None:
                mailbox.put_nowait(event)

    async def _read_stdout(self) -> None:
        assert self._proc is not None
        assert self._proc.stdout is not None
        stdout = self._proc.stdout
        burst = 0
        fatal_seen = False
        try:
            while True:
                line = await stdout.readline()

                if not line:
                    if not fatal_seen:
                        await self._broadcast_error(ComputeUnavailableError(
                            f"compute process exited with code {self._proc.returncode}"))
                    return

                try:
                    decoded = json.loads(line)
                except json.JSONDecodeError as exc:
                    await self._broadcast_error(
                        ComputeProtocolError(f"invalid compute JSON: {exc}"))
                    return

                events = self._unpack_frame(decoded)
                for event in events:
                    if fatal_seen:
                        continue
                    if event.get("event") == "error":
                        error = self._error_from_event(event)
                        if isinstance(error, ComputeFatalError):
                            await self._broadcast_error(error, terminate=False)
                            fatal_seen = True
                            self._dispatch_event(event)
                            continue
                    self._dispatch_event(event)

                burst += len(events)
                if burst >= _READER_BURST_YIELD:
                    burst = 0
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except ComputeError as exc:
            await self._broadcast_error(exc)
            self._log.write(f"{self._log_prefix}stdout reader failed: {exc}\n")
            self._log.flush()
        except Exception as exc:  # noqa: BLE001 - reader death must reach pending requests
            error = ComputeProtocolError(f"compute stdout reader failed: {exc}")
            await self._broadcast_error(error)
            self._log.write(f"{self._log_prefix}stdout reader failed: {exc}\n")
            self._log.flush()

    async def _read_stderr(self) -> None:
        assert self._proc is not None
        assert self._proc.stderr is not None
        trace_path = os.environ.get("SHELF_COMPUTE_LOG")
        try:
            while True:
                line = await self._proc.stderr.readline()
                if not line:
                    return
                text = line.decode("utf-8", errors="replace")
                self._log.write(self._log_prefix + text)
                self._log.flush()
                if trace_path:
                    try:
                        with open(trace_path, "a", encoding="utf-8") as handle:
                            handle.write(text)
                    except OSError:
                        pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - losing stderr must be visible
            self._log.write(f"{self._log_prefix}stderr reader failed: {exc}\n")
            self._log.flush()

    async def _broadcast_error(self, exc: ComputeError, *, terminate: bool = True) -> None:
        async with self._state_changed:
            if self._reader_error is not None:
                self._state_changed.notify_all()
                return
            self._reader_error = exc
            self._state_changed.notify_all()
            for mailbox in self._mailboxes.values():
                mailbox.put_nowait(exc)
            self._control.put_nowait(exc)
        proc = self._proc
        if terminate and not self._closing and proc is not None:
            self._signal_children(signal.SIGKILL)
            await proc.wait()
            self._process_group = None

    def _signal_children(self, sig: signal.Signals) -> None:
        proc = self._proc
        if proc is None:
            return
        group = self._process_group
        if group is not None and group == proc.pid and group > 1 and group != os.getpgrp():
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                self._process_group = None
            return
        if proc.returncode is None:
            try:
                proc.send_signal(sig)
            except ProcessLookupError:
                pass

    # ----------------------------------------------------------------- protocol

    async def _send(self, payload: dict) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise ComputeError("compute process is not running")

        input_ids = payload.get("input_ids")
        if isinstance(input_ids, list) and len(input_ids) >= _COOP_JSON_CHUNK:
            async with self._large_encode_lock:
                line = await _encode_large_json_line(payload)
        else:
            line = _encode_json_line(payload)

        async with self._write_lock:
            if self._reader_error is not None:
                raise type(self._reader_error)(str(self._reader_error))
            if self._proc is None or self._proc.stdin is None:
                raise ComputeError("compute process is not running")
            try:
                await self._proc.stdin.drain()
                self._proc.stdin.write(line)
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise ComputeError("compute process closed its stdin") from exc

    @staticmethod
    def _error_from_event(event: dict) -> ComputeError:
        raw = str(event.get("message", "compute error"))
        message = re.sub(r"^.+?:[0-9]+: (?:invalid argument: )?", "", raw, count=1)
        if is_fatal_compute_error(raw):
            return ComputeFatalError(message)
        code = event.get("code")
        if code in ("invalid_argument", "context_length_exceeded"):
            return ComputeInvalidArgument(message)
        return ComputeError(message)

    async def ping(self, timeout: float = 300.0) -> dict:
        async with self._control_lock:
            await self._send({"op": "ping", "batch_frames": True})
            while True:
                try:
                    event = await asyncio.wait_for(self._control.get(), timeout=timeout)
                except asyncio.TimeoutError as exc:
                    raise ComputeProtocolError("compute ping timed out") from exc
                if isinstance(event, Exception):
                    raise event
                if event.get("event") == "pong":
                    return event

    async def kv_stats(self, timeout: float = 5.0) -> Optional[ComputeKVStats]:
        if not self.is_alive():
            return None
        async with self._control_lock:
            await self._send({"op": "stats"})
            while True:
                try:
                    event = await asyncio.wait_for(self._control.get(), timeout=timeout)
                except asyncio.TimeoutError as exc:
                    raise ComputeProtocolError("compute stats timed out") from exc
                if isinstance(event, Exception):
                    raise event
                stats = ComputeKVStats.from_event(event)
                if stats is not None:
                    self._last_kv_stats = stats
                    return stats

    async def sidecar_v6(self, action: str, timeout: float = 30.0, **kwargs) -> dict:
        async with self._control_lock:
            payload = {"op": "sidecar_v6", "action": action}
            payload.update(kwargs)
            await self._send(payload)
            while True:
                try:
                    event = await asyncio.wait_for(self._control.get(), timeout=timeout)
                except asyncio.TimeoutError as exc:
                    raise ComputeProtocolError(f"sidecar_v6 {action} timed out") from exc
                if isinstance(event, Exception):
                    raise event
                if event.get("event") == "error":
                    raise self._error_from_event(event)
                if event.get("event") == "sidecar_v6":
                    return event

    async def sidecar_v7(self, action: str, timeout: float = 30.0, **kwargs) -> dict:
        async with self._control_lock:
            payload = {"op": "sidecar_v7", "action": action}
            payload.update(kwargs)
            await self._send(payload)
            while True:
                try:
                    event = await asyncio.wait_for(self._control.get(), timeout=timeout)
                except asyncio.TimeoutError as exc:
                    raise ComputeProtocolError(f"sidecar_v7 {action} timed out") from exc
                if isinstance(event, Exception):
                    raise event
                if event.get("event") == "error":
                    raise self._error_from_event(event)
                if event.get("event") == "sidecar_v7":
                    return event

    async def kv_bank(self, action: str, timeout: float = 30.0, **kwargs) -> dict:
        async with self._control_lock:
            payload = {"op": "kv_bank", "action": action}
            payload.update(kwargs)
            await self._send(payload)
            while True:
                try:
                    event = await asyncio.wait_for(self._control.get(), timeout=timeout)
                except asyncio.TimeoutError as exc:
                    raise ComputeProtocolError(f"kv_bank {action} timed out") from exc
                if isinstance(event, Exception):
                    raise event
                if event.get("event") == "error":
                    raise self._error_from_event(event)
                if event.get("event") == "kv_bank":
                    return event

    @property
    def last_kv_stats(self) -> Optional[ComputeKVStats]:
        return self._last_kv_stats

    # ----------------------------------------------------------------- requests

    async def _begin_request(self) -> tuple[int, asyncio.Queue]:
        async with self._state_changed:
            self._queued += 1
            try:
                await self._state_changed.wait_for(
                    lambda: self._inflight < self._max_inflight or self._closing
                    or self._reader_error is not None)
            finally:
                self._queued -= 1
            if self._reader_error is not None:
                raise type(self._reader_error)(str(self._reader_error))
            if self._closing:
                raise ComputeError("compute client is shutting down")
            request_id = self._next_request_id
            self._next_request_id += 1
            mailbox: asyncio.Queue = asyncio.Queue()
            self._mailboxes[request_id] = mailbox
            self._inflight += 1
        return request_id, mailbox

    async def _end_request(self, request_id: int) -> None:
        async with self._state_changed:
            self._mailboxes.pop(request_id, None)
            self._inflight -= 1
            self._state_changed.notify_all()

    @property
    def max_inflight(self) -> int:
        return self._max_inflight

    @property
    def inflight(self) -> int:
        return self._inflight

    @property
    def queued(self) -> int:
        return self._queued

    async def _send_generate(
        self,
        request_id: int,
        input_ids: list[int],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        min_p: float,
        top_k: int,
        seed: Optional[int],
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
    ) -> None:
        resolved_seed = new_random_seed() if seed is None else int(seed)
        payload = {
            "op": "generate",
            "request_id": request_id,
            "input_ids": list(input_ids),
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "min_p": float(min_p),
            "top_k": int(top_k),
            "seed": resolved_seed,
            "prefix_cache_checkpoint_position": int(prefix_cache_checkpoint_position),
        }
        if (type(prefix_cache_save_hint) is not int or prefix_cache_save_hint < 0
                or (prefix_cache_save_hint and prefix_cache_save_hint >= len(input_ids))):
            raise ComputeInvalidArgument("prefix_cache_save_hint must be zero or within the input")
        if prefix_cache_save_hint:
            payload["prefix_cache_save_hint"] = prefix_cache_save_hint
        if mm_payload_path:
            payload["mm_payload_path"] = str(mm_payload_path)
            payload["mrope_delta"] = int(mrope_delta)
        if presence_penalty != 0.0:
            payload["presence_penalty"] = float(presence_penalty)
        if ignore_eos:
            payload["ignore_eos"] = True
        if reasoning_budget_tokens > 0:
            payload["reasoning_budget_tokens"] = int(reasoning_budget_tokens)
            if reasoning_soft_close_tokens:
                payload["reasoning_soft_close_tokens"] = [
                    int(token) for token in reasoning_soft_close_tokens
                ]
        if (reasoning_budget_tokens > 0 or
                (grammar is not None and grammar.after_reasoning) or
                post_thinking is not None):
            payload["reasoning_close_token"] = int(reasoning_close_token)
        if post_thinking is not None:
            payload["post_thinking"] = dict(post_thinking)
            if reasoning_open_token >= 0:
                payload["reasoning_open_token"] = int(reasoning_open_token)
        if grammar is not None:
            payload["grammar"] = True
            payload["bitmask"] = grammar.next_mask()
            if grammar.after_reasoning:
                payload["grammar_after_reasoning"] = True
        await self._send(payload)

    async def cancel(self, request_id: int) -> None:
        try:
            await self._send({"op": "cancel", "request_id": request_id})
        except ComputeError:
            pass

    async def _drain_terminal(self, mailbox: asyncio.Queue, timeout: float = 30.0) -> None:
        if self._reader_error is not None or self._stdout_task is None or self._stdout_task.done():
            return
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return
            try:
                event = await asyncio.wait_for(mailbox.get(), timeout=remaining)
            except asyncio.TimeoutError:
                return
            if isinstance(event, Exception):
                return
            if event.get("event") in ("done", "clef_done", "kv_fork_done", "error"):
                return

    async def kv_fork_generate(self, payload: dict, timeout: float = 1800.0) -> Optional[dict]:
        async with self._state_changed:
            if (self._inflight != 0 or self._queued != 0
                    or self._closing or self._reader_error is not None):
                return None
            request_id = self._next_request_id
            self._next_request_id += 1
            mailbox: asyncio.Queue = asyncio.Queue()
            self._mailboxes[request_id] = mailbox
            self._inflight = self._max_inflight
        sent = False
        completed = False
        try:
            wire = dict(payload)
            wire["op"] = "kv_fork_generate"
            wire["request_id"] = request_id
            await self._send(wire)
            sent = True
            try:
                event = await asyncio.wait_for(mailbox.get(), timeout=timeout)
            except asyncio.TimeoutError as exc:
                raise ComputeProtocolError("kv_fork_generate timed out") from exc
            if isinstance(event, Exception):
                raise event
            kind = event.get("event")
            completed = kind in ("error", "kv_fork_done")
            if kind == "error":
                if event.get("code") == "busy":
                    return None
                if event.get("code") == "unsupported":
                    return None
                error = self._error_from_event(event)
                if isinstance(error, ComputeFatalError):
                    await self._broadcast_error(error, terminate=False)
                raise error
            if kind != "kv_fork_done":
                raise ComputeProtocolError(f"unexpected event for kv_fork_generate: {kind}")
            return event
        finally:
            try:
                if sent and not completed:
                    await self._drain_terminal(mailbox, timeout=5.0)
            finally:
                async with self._state_changed:
                    self._mailboxes.pop(request_id, None)
                    self._inflight = 0
                    self._state_changed.notify_all()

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
        async with aclosing(self.generate_stream(
            input_ids, max_new_tokens, temperature, top_p, min_p, top_k, seed,
            prefix_cache_checkpoint_position, reasoning_budget_tokens,
            reasoning_close_token, grammar, ignore_eos=ignore_eos,
            post_thinking=post_thinking,
            reasoning_open_token=reasoning_open_token,
            presence_penalty=presence_penalty,
            reasoning_soft_close_tokens=reasoning_soft_close_tokens,
            prefix_cache_save_hint=prefix_cache_save_hint,
            mm_payload_path=mm_payload_path,
            mrope_delta=mrope_delta)) as stream:
            async for event in stream:
                if "done" in event:
                    done = event["done"]
                    if done.get("finish_reason") == "cancelled":
                        raise ComputeCancelled("request was cancelled")
                    return done
        raise ComputeProtocolError("compute stream ended without a terminal event")

    def generate_stream_batched(self, *args, **kwargs) -> AsyncIterator[dict]:
        return self.generate_stream(*args, **kwargs, _batched=True)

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
        *,
        _batched: bool = False,
    ) -> AsyncIterator[dict]:
        """各リクエストのトークンと終端を順に返し、中断時はそのリクエストだけを解放する。"""
        if grammar is not None and ignore_eos:
            raise ComputeInvalidArgument("ignore_eos is incompatible with structured output")
        request_id, mailbox = await self._begin_request()

        sent = False
        completed = False
        grammar_waiting_for_reasoning = grammar is not None and grammar.after_reasoning
        last_draft_round = -1
        pending = None

        try:
            await self._send_generate(
                request_id, input_ids, max_new_tokens, temperature,
                top_p, min_p, top_k, seed, prefix_cache_checkpoint_position,
                reasoning_budget_tokens, reasoning_close_token, grammar,
                ignore_eos=ignore_eos, post_thinking=post_thinking,
                reasoning_open_token=reasoning_open_token,
                presence_penalty=presence_penalty,
                reasoning_soft_close_tokens=reasoning_soft_close_tokens,
                prefix_cache_save_hint=prefix_cache_save_hint,
                mm_payload_path=mm_payload_path,
                mrope_delta=mrope_delta)

            sent = True

            while True:
                if pending is not None:
                    event = pending
                    pending = None
                else:
                    event = await mailbox.get()

                if isinstance(event, Exception):
                    raise event

                kind = event.get("event")

                if kind == "token":
                    token = int(event["token_id"])
                    if _batched and grammar is None:
                        batch = [token]
                        while len(batch) < 64 and not mailbox.empty():
                            nxt = mailbox.get_nowait()
                            if isinstance(nxt, dict) and nxt.get("event") == "token":
                                batch.append(int(nxt["token_id"]))
                            else:
                                pending = nxt
                                break
                        yield {"token_ids": tuple(batch)}
                    else:
                        if grammar_waiting_for_reasoning:
                            if token == reasoning_close_token:
                                grammar_waiting_for_reasoning = False
                                if event.get("need_mask", True):
                                    await self._send({"op": "mask", "request_id": request_id,
                                                      "bitmask": grammar.next_mask()})
                        elif grammar is not None and grammar.accept(token):
                            if event.get("need_mask", True):
                                await self._send({"op": "mask", "request_id": request_id,
                                                  "bitmask": grammar.next_mask()})
                        yield {"token_ids": (token,)} if _batched else {"token_id": token}

                elif kind == "draft":
                    round_id = event.get("round_id")
                    tokens = event.get("draft_tokens")
                    if (grammar is None or grammar_waiting_for_reasoning or
                        isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 0 or
                        not isinstance(tokens, list) or
                        any(isinstance(token, bool) or not isinstance(token, int) for token in tokens)):
                        raise ComputeProtocolError("invalid draft event")
                    if round_id <= last_draft_round:
                        continue
                    last_draft_round = round_id
                    valid_prefix, rows = grammar.draft_masks(tokens)
                    await self._send({"op": "draft_masks", "request_id": request_id,
                                      "round_id": round_id, "valid_prefix": valid_prefix,
                                      "bitmasks": rows})

                elif kind == "error":
                    completed = True
                    error = self._error_from_event(event)
                    if isinstance(error, ComputeFatalError):
                        await self._broadcast_error(error, terminate=False)
                    raise error

                elif kind == "done":
                    completed = True
                    yield {"done": event}
                    return

        finally:
            try:
                terminal = isinstance(pending, dict) and pending.get("event") in ("done", "error")
                if sent and not completed and not terminal:
                    await self.cancel(request_id)
                    await self._drain_terminal(mailbox)
            finally:
                await self._end_request(request_id)

    async def clef_decide(
        self,
        input_ids: list[int],
        questions: list[dict],
        *,
        prefix_cache_save_hint: int = 0,
    ) -> dict:
        if (type(prefix_cache_save_hint) is not int or prefix_cache_save_hint < 0
                or (prefix_cache_save_hint and prefix_cache_save_hint >= len(input_ids))):
            raise ComputeInvalidArgument("prefix_cache_save_hint must be zero or within the input")
        request_id, mailbox = await self._begin_request()
        completed = sent = False
        try:
            payload: dict = {
                "op": "clef_decide",
                "request_id": request_id,
                "input_ids": list(input_ids),
                "questions": questions,
            }
            if prefix_cache_save_hint:
                payload["prefix_cache_save_hint"] = prefix_cache_save_hint
            await self._send(payload)
            sent = True
            event = await mailbox.get()
            if isinstance(event, Exception):
                raise event
            kind = event.get("event")
            completed = kind in ("error", "clef_done")
            if kind == "error":
                if event.get("code") == "unsupported":
                    raise ComputeUnsupportedError("systemone is not enabled for this model")
                if event.get("code") == "busy":
                    raise ComputeUnavailableError("generation in progress")
                error = self._error_from_event(event)
                if isinstance(error, ComputeFatalError):
                    await self._broadcast_error(error, terminate=False)
                raise error
            if kind != "clef_done":
                raise ComputeProtocolError(f"unexpected event for clef_decide: {kind}")
            return event
        finally:
            try:
                if sent and not completed:
                    await self._drain_terminal(mailbox, timeout=5.0)
            finally:
                await self._end_request(request_id)

    # ----------------------------------------------------------------- shutdown

    async def shutdown(self, timeout: float = 10.0) -> None:
        async with self._state_changed:
            self._closing = True
            self._state_changed.notify_all()
            if self._shutdown_started:
                return
            self._shutdown_started = True

        proc = self._proc
        if proc is None:
            return

        if proc.returncode is None and self.fatal_error is not None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass

        async def graceful_shutdown() -> None:
            await self._send({"op": "shutdown"})
            await proc.wait()

        if proc.returncode is None:
            try:
                await asyncio.wait_for(graceful_shutdown(), timeout=timeout)
            except (ComputeError, asyncio.TimeoutError):
                pass
        self._signal_children(signal.SIGTERM)
        if self._process_group is not None:
            deadline = asyncio.get_running_loop().time() + timeout
            while self._process_group is not None and asyncio.get_running_loop().time() < deadline:
                try:
                    os.killpg(self._process_group, 0)
                except ProcessLookupError:
                    self._process_group = None
                    break
                await asyncio.sleep(0.05)
        self._signal_children(signal.SIGKILL)
        self._process_group = None
        await proc.wait()
        for task in (self._stdout_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
        self._stdout_task = None
        self._stderr_task = None
        self._proc = None
