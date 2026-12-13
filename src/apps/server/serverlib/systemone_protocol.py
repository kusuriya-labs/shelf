from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any


SYSTEM_PROMPT = (
    "Read the complete state and schema. Decide every field jointly. Each answer "
    "must be exactly one of that field's allowed options."
)
QUESTION_TYPES = {"noul": 0, "choice": 1, "score": 2}
DEFAULT_NOUL_CRITERIA = {
    "true": "The proposition is true or the answer is yes.",
    "false": "The proposition is false or the answer is no.",
}
DEFAULT_MAX_LENGTH = 16384
MAX_QUESTIONS = 64
MAX_OPTIONS = 512
MAX_LEX_TOKENS = 8192


class SystemOneProtocolError(Exception):
    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        code: str = "invalid_request_error",
        status: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
        self.code = code
        self.status = status


@dataclass(frozen=True)
class SystemOneRequest:
    model: str
    state: Any
    questions: dict[str, dict[str, Any]]
    max_state_tokens: int | None = None
    return_logits: bool = False
    truncate_state: bool = False


@dataclass(frozen=True)
class EncodedQuestion:
    question_id: str
    question_type: int
    question_span: tuple[int, int]
    option_spans: tuple[tuple[int, int], ...]
    option_ids: tuple[str, ...]


@dataclass(frozen=True)
class EncodedRecord:
    input_ids: tuple[int, ...]
    questions: tuple[EncodedQuestion, ...]
    record_id: str
    schema_offset: int


def render(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def question_options(question: dict[str, Any]) -> list[tuple[str, Any]]:
    question_type = str(question["type"])
    if question_type == "noul":
        criteria = dict(DEFAULT_NOUL_CRITERIA)
        criteria.update(question.get("criteria") or {})
        return [(key, criteria[key]) for key in ("true", "false")]
    if question_type == "choice":
        return sorted(
            ((str(key), value) for key, value in question["criteria"].items()),
            key=lambda pair: pair[0],
        )
    return [(str(index), value) for index, value in enumerate(question["criteria"])]


def _tokens(tokenizer: Any, text: str) -> list[int]:
    if callable(tokenizer):
        out = tokenizer(text, add_special_tokens=False)
        if hasattr(out, "input_ids"):
            return list(out.input_ids)
        if isinstance(out, dict) and "input_ids" in out:
            return list(out["input_ids"])
        if isinstance(out, (list, tuple)):
            return list(out)
    return list(tokenizer.encode(text, add_special_tokens=False))


def parse_systemone_request(
    body: Any,
    *,
    max_questions: int = MAX_QUESTIONS,
    max_options: int = MAX_OPTIONS,
) -> SystemOneRequest:
    if not isinstance(body, dict):
        raise SystemOneProtocolError("request body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise SystemOneProtocolError("model must be a non-empty string", param="model")
    if "state" not in body:
        raise SystemOneProtocolError("state is required", param="state")

    images = body.get("images")
    if images:
        raise SystemOneProtocolError(
            "images are not supported by this text-only /v1/systemone endpoint",
            param="images",
            code="not_implemented",
            status=501,
        )
    videos = body.get("videos")
    if videos:
        raise SystemOneProtocolError(
            "videos are not supported by this text-only /v1/systemone endpoint",
            param="videos",
            code="not_implemented",
            status=501,
        )

    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise SystemOneProtocolError(
            "questions must be a non-empty object", param="questions"
        )
    if len(questions) > max_questions:
        raise SystemOneProtocolError(
            f"questions count {len(questions)} exceeds maximum {max_questions}",
            param="questions",
        )

    validated_questions: dict[str, dict[str, Any]] = {}
    total_options = 0
    for qid, question in questions.items():
        if not isinstance(qid, str) or not qid.strip():
            raise SystemOneProtocolError("question id must be a non-empty string", param="questions")
        if not isinstance(question, dict):
            raise SystemOneProtocolError(
                f"question '{qid}' must be an object", param=f"questions.{qid}"
            )
        qtype = question.get("type")
        if not isinstance(qtype, str) or qtype not in QUESTION_TYPES:
            raise SystemOneProtocolError(
                f"{qid}: type must be noul, choice, or score",
                param=f"questions.{qid}.type",
            )
        criteria = question.get("criteria")
        if qtype == "noul":
            if criteria is not None and not isinstance(criteria, dict):
                raise SystemOneProtocolError(
                    f"{qid}: noul criteria must be an object when provided",
                    param=f"questions.{qid}.criteria",
                )
            opt_count = 2
        elif qtype == "choice":
            if not isinstance(criteria, dict) or not criteria:
                raise SystemOneProtocolError(
                    f"{qid}: choice criteria must be a non-empty object",
                    param=f"questions.{qid}.criteria",
                )
            opt_count = len(criteria)
        else:
            if not isinstance(criteria, list) or not criteria:
                raise SystemOneProtocolError(
                    f"{qid}: score criteria must be a non-empty array",
                    param=f"questions.{qid}.criteria",
                )
            opt_count = len(criteria)
        total_options += opt_count
        if total_options > max_options:
            raise SystemOneProtocolError(
                f"total option count {total_options} exceeds maximum {max_options}",
                param="questions",
            )
        validated_questions[qid] = question

    max_state_tokens = body.get("max_state_tokens")
    if max_state_tokens is not None:
        if isinstance(max_state_tokens, bool) or not isinstance(max_state_tokens, int) or max_state_tokens < 0:
            raise SystemOneProtocolError(
                "max_state_tokens must be a non-negative integer",
                param="max_state_tokens",
            )

    return_logits = body.get("return_logits", False)
    if not isinstance(return_logits, bool):
        raise SystemOneProtocolError("return_logits must be a boolean", param="return_logits")

    truncate_state = body.get("truncate_state", False)
    if not isinstance(truncate_state, bool):
        raise SystemOneProtocolError("truncate_state must be a boolean", param="truncate_state")

    return SystemOneRequest(
        model=model,
        state=body["state"],
        questions=validated_questions,
        max_state_tokens=max_state_tokens,
        return_logits=return_logits,
        truncate_state=truncate_state,
    )


def encode_record(
    tokenizer: Any,
    record: dict[str, Any],
    max_length: int = DEFAULT_MAX_LENGTH,
    max_state_tokens: int | None = None,
    *,
    truncate_state: bool = True,
    max_lex_tokens: int = MAX_LEX_TOKENS,
) -> EncodedRecord:
    if max_length <= 0 or (max_state_tokens is not None and max_state_tokens < 0):
        raise SystemOneProtocolError(
            "max_length must be positive and max_state_tokens must be nonnegative"
        )
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    schema_ids = _tokens(tok, "\n\nSCHEMA FIELDS:\n")
    questions: list[EncodedQuestion] = []
    total_lex_tokens = 0
    for question_index, (question_id, question) in enumerate(record["questions"].items()):
        schema_ids.extend(
            _tokens(
                tok,
                f"\nFIELD {question_index + 1}\nID: {question_id}\nTYPE: {question['type']}\nINSTRUCTION: ",
            )
        )
        question_start = len(schema_ids)
        instructions = question.get("instructions")
        if instructions is None or instructions == "":
            instructions = str(question_id)
        schema_ids.extend(_tokens(tok, render(instructions)))
        question_end = len(schema_ids)
        if question_end <= question_start:
            raise SystemOneProtocolError(
                f"{question_id}: instruction produced zero tokens",
                param=f"questions.{question_id}.instructions",
            )
        schema_ids.extend(_tokens(tok, "\nALLOWED OPTIONS:\n"))

        option_spans: list[tuple[int, int]] = []
        option_ids: list[str] = []
        for option_index, (option_id, description) in enumerate(question_options(question)):
            schema_ids.extend(_tokens(tok, f"OPTION {option_index + 1}: "))
            option_start = len(schema_ids)
            semantics: dict[str, Any] = {"option_id": option_id}
            if description is not None:
                semantics["description"] = description
            schema_ids.extend(_tokens(tok, render(semantics)))
            option_end = len(schema_ids)
            if option_end <= option_start:
                raise SystemOneProtocolError(
                    f"{question_id}: option '{option_id}' produced zero tokens",
                    param=f"questions.{question_id}.criteria",
                )
            total_lex_tokens += option_end - option_start
            if total_lex_tokens > max_lex_tokens:
                raise SystemOneProtocolError(
                    f"total option lexical tokens {total_lex_tokens} exceeds maximum {max_lex_tokens}",
                    param="questions",
                )
            option_spans.append((option_start, option_end))
            option_ids.append(option_id)
            schema_ids.extend(_tokens(tok, "\n"))
        schema_ids.extend(_tokens(tok, "END FIELD\n"))
        questions.append(
            EncodedQuestion(
                question_id=str(question_id),
                question_type=QUESTION_TYPES[str(question["type"])],
                question_span=(question_start, question_end),
                option_spans=tuple(option_spans),
                option_ids=tuple(option_ids),
            )
        )

    prefix_ids = _tokens(
        tok,
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n",
    )
    suffix_ids = _tokens(
        tok,
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:",
    )
    fixed_length = len(prefix_ids) + len(schema_ids) + len(suffix_ids)
    if fixed_length > max_length:
        raise SystemOneProtocolError(
            f"schema requires {fixed_length} tokens before state; maximum is {max_length}",
            code="context_length_exceeded",
            status=400,
        )
    state_ids = _tokens(tok, render(record["state"]))
    if max_state_tokens is not None:
        state_ids = state_ids[:max_state_tokens]
    if not truncate_state and fixed_length + len(state_ids) > max_length:
        raise SystemOneProtocolError(
            f"prompt requires {fixed_length + len(state_ids)} tokens; maximum is {max_length}",
            code="context_length_exceeded",
            status=400,
        )
    state_ids = state_ids[: max_length - fixed_length]
    schema_offset = len(prefix_ids) + len(state_ids)
    shifted_questions = tuple(
        EncodedQuestion(
            question_id=question.question_id,
            question_type=question.question_type,
            question_span=(
                question.question_span[0] + schema_offset,
                question.question_span[1] + schema_offset,
            ),
            option_spans=tuple(
                (start + schema_offset, end + schema_offset)
                for start, end in question.option_spans
            ),
            option_ids=question.option_ids,
        )
        for question in questions
    )
    input_ids = tuple(prefix_ids + state_ids + schema_ids + suffix_ids)
    if not input_ids or not shifted_questions:
        raise SystemOneProtocolError("record produced no model input or questions")
    return EncodedRecord(
        input_ids=input_ids,
        questions=shifted_questions,
        record_id=str(record.get("id", (record.get("_meta") or {}).get("id", "unknown"))),
        schema_offset=schema_offset,
    )


def softmax(logits: list[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [v / total for v in exps]


def systemone_answer(question: dict[str, Any], probabilities: dict[str, float]) -> dict[str, Any]:
    if question["type"] == "noul":
        return {"type": "noul", "noul": round(probabilities["true"], 4)}
    if question["type"] == "choice":
        options = [str(option) for option in question["criteria"]]
        choice = max(options, key=probabilities.__getitem__)
        return {
            "type": "choice",
            "choice": choice,
            "confidence": round(probabilities[choice], 4),
            "probabilities": {option: round(probabilities[option], 4) for option in options},
        }
    levels = [str(index) for index in range(len(question["criteria"]))]
    return {
        "type": "score",
        "score": round(sum(index * probabilities[level] for index, level in enumerate(levels)), 4),
        "confidence": round(max(probabilities[level] for level in levels), 4),
        "legend": dict(zip(levels, question["criteria"])),
        "probabilities": {level: round(probabilities[level], 4) for level in levels},
    }


def encode_systemone_response(
    model: str,
    questions: dict[str, dict[str, Any]],
    encoded: EncodedRecord,
    logits: list[list[float]],
    *,
    return_logits: bool = False,
) -> dict[str, Any]:
    if len(logits) != len(encoded.questions):
        raise SystemOneProtocolError(
            "compute returned mismatched question logits count",
            code="internal_error",
            status=500,
        )
    answers: dict[str, dict[str, Any]] = {}
    for question, question_logits in zip(encoded.questions, logits):
        if (not isinstance(question_logits, list) or len(question_logits) != len(question.option_ids)
                or any(type(x) not in (int, float) or abs(x) > 3.403e38 or not math.isfinite(x)
                       for x in question_logits)):
            raise SystemOneProtocolError(
                f"compute returned invalid option logits for {question.question_id}",
                code="internal_error",
                status=500,
            )
        probs = dict(zip(question.option_ids, softmax([float(x) for x in question_logits])))
        ans = systemone_answer(questions[question.question_id], probs)
        if return_logits:
            ans["logits"] = {
                opt_id: round(float(val), 6)
                for opt_id, val in zip(question.option_ids, question_logits)
            }
        answers[question.question_id] = ans
    return {
        "model": model,
        "answers": answers,
        "usage": {"input_tokens": len(encoded.input_ids), "output_tokens": 0},
    }
