from __future__ import annotations

import asyncio
from typing import Any

from .compute_client import (
    ComputeInvalidArgument,
    ComputeUnsupportedError,
)
from .systemone_protocol import (
    DEFAULT_MAX_LENGTH,
    MAX_LEX_TOKENS,
    MAX_OPTIONS,
    MAX_QUESTIONS,
    SystemOneProtocolError,
    SystemOneRequest,
    encode_record,
    encode_systemone_response,
    parse_systemone_request,
)


class SystemOneService:
    def __init__(
        self,
        *,
        processor: Any,
        compute: Any,
        model_name: str,
        max_seq_len: int,
    ) -> None:
        self._processor = processor
        self._compute = compute
        self.model_name = model_name
        self.max_seq_len = int(max_seq_len)

    def _limits(self) -> tuple[int, int, int, int]:
        caps = getattr(self._compute, "capabilities", None)
        cap_prompt = getattr(caps, "clef_max_prompt_tokens", None)
        cap_q = getattr(caps, "clef_max_questions", None)
        cap_o = getattr(caps, "clef_max_options", None)
        cap_lex = getattr(caps, "clef_max_lex_tokens", None)
        prompt_limit = min(self.max_seq_len, cap_prompt) if cap_prompt else min(self.max_seq_len, DEFAULT_MAX_LENGTH)
        q_limit = cap_q if cap_q else MAX_QUESTIONS
        o_limit = cap_o if cap_o else MAX_OPTIONS
        lex_limit = cap_lex if cap_lex else MAX_LEX_TOKENS
        return prompt_limit, q_limit, o_limit, lex_limit

    def parse_request(self, body: Any) -> SystemOneRequest:
        _, q_limit, o_limit, _ = self._limits()
        req = parse_systemone_request(body, max_questions=q_limit, max_options=o_limit)
        if req.model != self.model_name:
            raise SystemOneProtocolError(
                f"model not found: {req.model}",
                param="model",
                code="model_not_found",
                status=404,
            )
        return req

    async def decide(self, req: SystemOneRequest) -> dict[str, Any]:
        caps = getattr(self._compute, "capabilities", None)
        if not bool(getattr(caps, "systemone", False)):
            raise SystemOneProtocolError(
                "model does not support /v1/systemone (joint_head.safetensors not loaded)",
                code="systemone_not_supported",
                status=501,
            )
        prompt_limit, _, _, lex_limit = self._limits()
        record = {
            "state": req.state,
            "questions": req.questions,
        }
        encoded = await asyncio.to_thread(
            encode_record,
            self._processor,
            record,
            prompt_limit,
            req.max_state_tokens,
            truncate_state=req.truncate_state,
            max_lex_tokens=lex_limit,
        )
        wire_questions = [
            {
                "type_id": q.question_type,
                "question_span": [q.question_span[0], q.question_span[1]],
                "option_spans": [[s, e] for s, e in q.option_spans],
            }
            for q in encoded.questions
        ]
        hint = encoded.schema_offset if 0 < encoded.schema_offset < len(encoded.input_ids) else 0
        try:
            event = await self._compute.clef_decide(
                list(encoded.input_ids),
                wire_questions,
                prefix_cache_save_hint=hint,
            )
        except ComputeUnsupportedError as exc:
            raise SystemOneProtocolError(
                str(exc),
                code="systemone_not_supported",
                status=501,
            ) from exc
        except ComputeInvalidArgument as exc:
            raise SystemOneProtocolError(
                str(exc),
                code="invalid_request_error",
                status=400,
            ) from exc
        logits = event.get("logits")
        if not isinstance(logits, list):
            raise SystemOneProtocolError(
                "compute clef_done event missing logits",
                code="internal_error",
                status=500,
            )
        return encode_systemone_response(
            req.model,
            req.questions,
            encoded,
            logits,
            return_logits=req.return_logits,
        )
