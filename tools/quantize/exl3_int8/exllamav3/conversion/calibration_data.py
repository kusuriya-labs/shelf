from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
from typing import Sequence
import torch

PACK_MODES = ("concat", "single-doc")


@dataclass
class CalibrationBundle:
    rows: list[torch.Tensor]
    attention_masks: list[torch.Tensor]
    kl_masks: list[torch.Tensor]
    doc_ids: list[int]
    sources: list[str]


def _seed_from_env() -> int:
    return int(os.environ.get("SHELF_QUANTIZE_SEED", "0"))


def _resolve_pad_token_id(tokenizer) -> int:
    for attr in ("pad_token_id", "eos_token_id", "bos_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int) and val >= 0:
            return val
    return 0


def _encode_text(tokenizer, text: str, *, add_bos: bool = False, add_eos: bool = False) -> torch.Tensor:
    try:
        tokens = tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
    except TypeError:
        tokens = tokenizer.encode(text)
    if not isinstance(tokens, torch.Tensor):
        tokens = torch.tensor(tokens, dtype=torch.long)
    if tokens.ndim == 1:
        tokens = tokens.unsqueeze(0)
    return tokens.to(dtype=torch.long).contiguous()


def split_art(articles, rows, columns, tokenizer):
    if not articles:
        raise ValueError("校正テキストにトークンがありません")
    pieces = []
    result = []
    width = 0
    idx = 0
    empty = 0
    while len(result) < rows:
        special = len(result) % 2 == 0
        tokens = _encode_text(tokenizer, articles[idx % len(articles)], add_bos=special, add_eos=special)
        idx += 1
        if tokens.shape[-1] == 0:
            empty += 1
            if empty == len(articles):
                raise ValueError("校正テキストにトークンがありません")
            continue
        empty = 0
        while tokens.shape[-1] and len(result) < rows:
            take = min(columns - width, tokens.shape[-1])
            pieces.append(tokens[:, :take])
            tokens = tokens[:, take:]
            width += take
            if width == columns:
                result.append(torch.cat(pieces, dim=-1))
                pieces = []
                width = 0
    return result


def pack_single_doc(
    articles: Sequence[str],
    rows: int,
    columns: int,
    tokenizer,
    *,
    pad_token_id: int | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
    if not articles:
        raise ValueError("校正テキストにトークンがありません")
    if rows <= 0 or columns <= 0:
        raise ValueError("校正行数と列数には正の値を指定してください")
    pad_id = _resolve_pad_token_id(tokenizer) if pad_token_id is None else int(pad_token_id)

    packed_rows: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    doc_ids: list[int] = []
    idx = 0
    empty = 0

    while len(packed_rows) < rows:
        doc_idx = idx % len(articles)
        tokens = _encode_text(tokenizer, articles[doc_idx], add_bos=True, add_eos=True)
        idx += 1
        seq_len = int(tokens.shape[-1])
        if seq_len == 0:
            empty += 1
            if empty >= len(articles):
                raise ValueError("校正テキストにトークンがありません")
            continue
        empty = 0
        pos = 0
        while pos < seq_len and len(packed_rows) < rows:
            chunk = tokens[:, pos : pos + columns]
            valid = int(chunk.shape[-1])
            row = torch.full((1, columns), pad_id, dtype=torch.long)
            row[:, :valid] = chunk
            mask = torch.zeros((1, columns), dtype=torch.bool)
            mask[:, :valid] = True
            packed_rows.append(row)
            masks.append(mask)
            doc_ids.append(doc_idx)
            pos += columns

    return packed_rows, masks, doc_ids


def _split_wiki_articles(text: str) -> list[str]:
    articles = [a[a.find("\n") + 1 :] for a in text.split("</doc>\n")]
    return [a for a in articles if len(a) > 50]


def _split_tiny_articles(text: str) -> list[str]:
    return [a.strip() for a in text.split("<|endoftext|>") if a.strip()]


def _shuffle_line_articles(text: str, seed=None) -> list[str]:
    articles = [line for line in text.splitlines() if line.strip()]
    random.Random(_seed_from_env() if seed is None else seed).shuffle(articles)
    return articles


def _split_raw_articles(text: str) -> list[str]:
    blocks = [b for b in text.split("\n\n") if b.strip()]
    return blocks if blocks else ([text] if text.strip() else [])


def split_wiki(text, rows, columns, tokenizer):
    return split_art(_split_wiki_articles(text), rows, columns, tokenizer)


def split_tiny(text, rows, columns, tokenizer):
    return split_art([a.strip() for a in text.split("<|endoftext|>")], rows, columns, tokenizer)


def shuffle_lines(text, rows, columns, tokenizer):
    return split_art(_shuffle_line_articles(text), rows, columns, tokenizer)


def split_raw(text, rows, columns, tokenizer):
    tokens = tokenizer.encode(text)
    if not tokens.numel():
        raise ValueError("校正テキストにトークンがありません")
    required = rows * columns
    if tokens.numel() < required:
        tokens = tokens.repeat(1, (required + tokens.numel() - 1) // tokens.numel())
    return list(tokens[:, :required].split(columns, dim=-1))


def build_assistant_mask_from_spans(total_len: int, assistant_spans: Sequence[tuple[int, int]]) -> torch.Tensor:
    if total_len < 0:
        raise ValueError(f"トークン長は 0 以上である必要があります: {total_len}")
    mask = torch.zeros((1, total_len), dtype=torch.bool)
    for start, end in assistant_spans:
        lo = max(0, min(total_len, int(start)))
        hi = max(0, min(total_len, int(end)))
        if hi > lo:
            mask[:, lo:hi] = True
    return mask


def build_assistant_mask_from_delimiters(
    token_ids: torch.Tensor,
    start_tokens: Sequence[int],
    end_tokens: Sequence[int],
    *,
    include_end: bool = False,
) -> torch.Tensor:
    if not start_tokens:
        raise ValueError("start_tokens は空にできません")
    seq = token_ids.reshape(-1).tolist()
    n = len(seq)
    s_len = len(start_tokens)
    e_len = len(end_tokens)
    s_pat = list(start_tokens)
    e_pat = list(end_tokens)

    mask = torch.zeros((1, n), dtype=torch.bool)
    i = 0
    in_assistant = False
    while i < n:
        if not in_assistant:
            if i + s_len <= n and seq[i : i + s_len] == s_pat:
                in_assistant = True
                i += s_len
                continue
            i += 1
        else:
            if e_len > 0 and i + e_len <= n and seq[i : i + e_len] == e_pat:
                if include_end:
                    mask[:, i : i + e_len] = True
                in_assistant = False
                i += e_len
                continue
            mask[:, i] = True
            i += 1
    return mask


def tokenize_conversation_record(record: dict, tokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(record, dict):
        raise ValueError("キャリブレーションレコードは辞書形式である必要があります")

    token_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []

    if "messages" in record and isinstance(record["messages"], list):
        for turn in record["messages"]:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role", "")).strip().lower()
            content = str(turn.get("content", ""))
            if not content:
                continue
            prefix = f"{role}: " if role else ""
            if prefix:
                p_tok = _encode_text(tokenizer, prefix, add_bos=False, add_eos=False)
                if p_tok.shape[-1] > 0:
                    token_parts.append(p_tok)
                    mask_parts.append(torch.zeros_like(p_tok, dtype=torch.bool))
            c_tok = _encode_text(tokenizer, content, add_bos=False, add_eos=False)
            if c_tok.shape[-1] > 0:
                token_parts.append(c_tok)
                is_asst = role == "assistant"
                mask_parts.append(torch.full_like(c_tok, is_asst, dtype=torch.bool))
    elif "prompt" in record and any(k in record for k in ("response", "completion", "assistant")):
        prompt_text = str(record.get("prompt", ""))
        resp_text = str(
            record.get("response")
            if "response" in record
            else record.get("completion", record.get("assistant", ""))
        )
        if prompt_text:
            p_tok = _encode_text(tokenizer, prompt_text, add_bos=True, add_eos=False)
            if p_tok.shape[-1] > 0:
                token_parts.append(p_tok)
                mask_parts.append(torch.zeros_like(p_tok, dtype=torch.bool))
        if resp_text:
            r_tok = _encode_text(tokenizer, resp_text, add_bos=False, add_eos=True)
            if r_tok.shape[-1] > 0:
                token_parts.append(r_tok)
                mask_parts.append(torch.ones_like(r_tok, dtype=torch.bool))
    elif "text" in record:
        text = str(record["text"])
        tok = _encode_text(tokenizer, text, add_bos=True, add_eos=True)
        if tok.shape[-1] > 0:
            token_parts.append(tok)
            mask_parts.append(torch.zeros_like(tok, dtype=torch.bool))
    else:
        raise ValueError("レコードに messages / prompt+response / text のいずれも含まれていません")

    if not token_parts:
        return torch.empty((1, 0), dtype=torch.long), torch.empty((1, 0), dtype=torch.bool)
    return torch.cat(token_parts, dim=-1), torch.cat(mask_parts, dim=-1)


def pack_masked_records(
    records: Sequence[dict],
    rows: int,
    columns: int,
    tokenizer,
    *,
    pack_mode: str = "single-doc",
    assistant_only: bool = True,
    pad_token_id: int | None = None,
    source_label: str = "self_calib",
) -> CalibrationBundle:
    if pack_mode not in PACK_MODES:
        raise ValueError(f"不正な pack_mode です: {pack_mode}")
    if not records:
        raise ValueError("キャリブレーションレコードが空です")
    if rows <= 0 or columns <= 0:
        raise ValueError("校正行数と列数には正の値を指定してください")

    pad_id = _resolve_pad_token_id(tokenizer) if pad_token_id is None else int(pad_token_id)
    out_rows: list[torch.Tensor] = []
    out_attn: list[torch.Tensor] = []
    out_kl: list[torch.Tensor] = []
    out_docs: list[int] = []
    out_src: list[str] = []

    if pack_mode == "single-doc":
        idx = 0
        empty = 0
        while len(out_rows) < rows:
            doc_idx = idx % len(records)
            tok, kmask = tokenize_conversation_record(records[doc_idx], tokenizer)
            idx += 1
            seq_len = int(tok.shape[-1])
            if seq_len == 0:
                empty += 1
                if empty >= len(records):
                    raise ValueError("キャリブレーションレコードに有効なトークンがありません")
                continue
            empty = 0
            pos = 0
            while pos < seq_len and len(out_rows) < rows:
                t_chunk = tok[:, pos : pos + columns]
                k_chunk = kmask[:, pos : pos + columns]
                valid = int(t_chunk.shape[-1])
                row = torch.full((1, columns), pad_id, dtype=torch.long)
                row[:, :valid] = t_chunk
                amask = torch.zeros((1, columns), dtype=torch.bool)
                amask[:, :valid] = True
                kl = torch.zeros((1, columns), dtype=torch.bool)
                kl[:, :valid] = k_chunk if assistant_only else True
                out_rows.append(row)
                out_attn.append(amask)
                out_kl.append(kl)
                out_docs.append(doc_idx)
                out_src.append(source_label)
                pos += columns
        return CalibrationBundle(out_rows, out_attn, out_kl, out_docs, out_src)

    tok_pieces: list[torch.Tensor] = []
    kl_pieces: list[torch.Tensor] = []
    width = 0
    idx = 0
    empty = 0
    while len(out_rows) < rows:
        doc_idx = idx % len(records)
        tok, kmask = tokenize_conversation_record(records[doc_idx], tokenizer)
        idx += 1
        if tok.shape[-1] == 0:
            empty += 1
            if empty >= len(records):
                raise ValueError("キャリブレーションレコードに有効なトークンがありません")
            continue
        empty = 0
        if not assistant_only:
            kmask = torch.ones_like(kmask, dtype=torch.bool)
        while tok.shape[-1] and len(out_rows) < rows:
            take = min(columns - width, int(tok.shape[-1]))
            tok_pieces.append(tok[:, :take])
            kl_pieces.append(kmask[:, :take])
            tok = tok[:, take:]
            kmask = kmask[:, take:]
            width += take
            if width == columns:
                out_rows.append(torch.cat(tok_pieces, dim=-1))
                out_attn.append(torch.ones((1, columns), dtype=torch.bool))
                out_kl.append(torch.cat(kl_pieces, dim=-1))
                out_docs.append(-1)
                out_src.append(source_label)
                tok_pieces = []
                kl_pieces = []
                width = 0
    return CalibrationBundle(out_rows, out_attn, out_kl, out_docs, out_src)


def _read_jsonl_or_json_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf8").strip()
    if not text:
        raise ValueError(f"キャリブレーションファイルが空です: {path}")
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            records = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get("records"), list):
            records = parsed["records"]
        else:
            raise ValueError(f"JSON 形式が不正です（配列または records 配列が必要）: {path}")
    if not records:
        raise ValueError(f"キャリブレーションレコードが空です: {path}")
    return records


def _mask_values(mask: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor) or mask.ndim != 2 or mask.shape[0] < rows or mask.shape[1] < columns:
        raise ValueError(f"マスクには少なくとも ({rows}, {columns}) の 2 次元テンソルが必要です")
    mask = mask[:rows, :columns]
    if mask.is_floating_point():
        mask = mask.float()
    if not torch.isfinite(mask).all().item() or (mask < 0).any().item():
        raise ValueError("マスクには非負の有限値が必要です")
    return mask if mask.is_floating_point() else mask.bool()


def load_kl_mask_file(path: str | Path, rows: int, columns: int) -> list[torch.Tensor]:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"KL マスクファイルが存在しません: {path}")
    if p.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        data = load_file(str(p), device="cpu")
        mask_tensor = None
        for key in ("kl_mask", "assistant_mask", "loss_mask", "mask"):
            if key in data:
                mask_tensor = data[key]
                break
        if mask_tensor is None:
            raise ValueError(f"KL マスクキー (kl_mask / assistant_mask / loss_mask) が見つかりません: {path}")
    else:
        loaded = torch.load(str(p), map_location="cpu", weights_only=True)
        if isinstance(loaded, dict):
            mask_tensor = None
            for key in ("kl_mask", "assistant_mask", "loss_mask", "mask"):
                if key in loaded:
                    mask_tensor = loaded[key]
                    break
            if mask_tensor is None:
                raise ValueError(f"KL マスクキーが見つかりません: {path}")
        else:
            mask_tensor = loaded
    mask = _mask_values(mask_tensor, rows, columns)
    return [row.contiguous() for row in mask.split(1)]


def _load_safetensors_calibration(
    path: str | Path,
    rows: int,
    columns: int,
    tokenizer,
    *,
    assistant_only: bool = False,
    source_label: str = "base",
    external_mask: bool = False,
) -> CalibrationBundle:
    from safetensors.torch import load_file

    data = load_file(str(path), device="cpu")
    if "input_ids" not in data:
        raise ValueError(f"キャリブレーションファイルに input_ids がありません: {path}")
    packed = data["input_ids"]
    if packed.ndim != 2 or packed.shape[0] < rows or packed.shape[1] < columns:
        raise ValueError(
            f"Calibration file {path} is {tuple(packed.shape)} tokens, need ({rows}, {columns})"
        )
    vocab_size = getattr(tokenizer, "actual_vocab_size", None)
    if packed.is_floating_point() or packed.min().item() < 0 or (
        isinstance(vocab_size, int) and vocab_size > 0 and packed.max().item() >= vocab_size
    ):
        raise ValueError(
            f"Calibration file {path} contains token ids outside the model's vocab; "
            f"was it produced with a different tokenizer?"
        )
    out_rows = [packed[i : i + 1, :columns].to(torch.long).contiguous() for i in range(rows)]
    if "attention_mask" in data:
        am = _mask_values(data["attention_mask"], rows, columns)
        out_attn = [(am[i : i + 1, :columns] != 0).to(torch.bool).contiguous() for i in range(rows)]
    else:
        out_attn = [torch.ones((1, columns), dtype=torch.bool) for _ in range(rows)]

    kl_src = None
    for key in ("kl_mask", "assistant_mask", "loss_mask"):
        if key in data:
            kl_src = data[key]
            break
    if assistant_only and kl_src is None and not external_mask:
        raise ValueError("--assistant-only には応答位置のマスクが必要です")
    if kl_src is not None and assistant_only:
        kl_src = _mask_values(kl_src, rows, columns)
        if kl_src.is_floating_point():
            out_kl = [
                (kl_src[i : i + 1, :columns].to(torch.float32) * out_attn[i].to(torch.float32)).contiguous()
                for i in range(rows)
            ]
        else:
            out_kl = [((kl_src[i : i + 1, :columns] != 0) & out_attn[i]).contiguous() for i in range(rows)]
    else:
        out_kl = [m.clone() for m in out_attn]

    return CalibrationBundle(
        rows=out_rows,
        attention_masks=out_attn,
        kl_masks=out_kl,
        doc_ids=[-1] * rows,
        sources=[source_label] * rows,
    )


def load_self_calib_corpus(
    path: str | Path,
    rows: int,
    columns: int,
    tokenizer,
    *,
    pack_mode: str = "single-doc",
    assistant_only: bool = True,
    external_mask: bool = False,
) -> CalibrationBundle:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"self-calib ファイルが存在しません: {path}")
    if p.suffix.lower() == ".safetensors":
        return _load_safetensors_calibration(
            p,
            rows,
            columns,
            tokenizer,
            assistant_only=assistant_only,
            source_label="self_calib",
            external_mask=external_mask,
        )
    records = _read_jsonl_or_json_records(p)
    return pack_masked_records(
        records,
        rows,
        columns,
        tokenizer,
        pack_mode=pack_mode,
        assistant_only=assistant_only,
        source_label="self_calib",
    )


def _get_bundled_calibration_bundle(rows: int, columns: int, tokenizer, *, pack_mode: str = "concat", seed=None) -> CalibrationBundle:
    if pack_mode not in PACK_MODES:
        raise ValueError(f"不正な pack_mode です: {pack_mode}")
    if min(columns, rows) <= 0:
        raise ValueError("校正行数と列数には正の値を指定してください")

    data_dir = os.path.join(os.path.dirname(__file__), "standard_cal_data")
    def shuffled_articles(text):
        return _shuffle_line_articles(text, seed)

    def shuffled(text, count, width, tok):
        return split_art(shuffled_articles(text), count, width, tok)

    files = [
        ("c4.utf8", 25, shuffled, shuffled_articles),
        ("code.utf8", 25, split_raw, _split_raw_articles),
        ("multilingual.utf8", 15, shuffled, shuffled_articles),
        ("technical.utf8", 15, split_raw, _split_raw_articles),
        ("wiki.utf8", 50, split_wiki, _split_wiki_articles),
        ("tiny.utf8", 5, split_tiny, _split_tiny_articles),
    ]
    total = sum(weight for _, weight, _, _ in files)
    shares = [divmod(rows * weight, total) for _, weight, _, _ in files]
    counts = [count for count, _ in shares]
    for i in sorted(range(len(files)), key=lambda i: -shares[i][1])[: rows - sum(counts)]:
        counts[i] += 1

    out_rows: list[torch.Tensor] = []
    out_attn: list[torch.Tensor] = []
    out_docs: list[int] = []
    doc_offset = 0
    for (filename, _, concat_fn, articles_fn), count in zip(files, counts):
        if not count:
            continue
        with open(os.path.join(data_dir, filename), encoding="utf8") as f:
            raw_text = f.read()
        if pack_mode == "single-doc":
            articles = articles_fn(raw_text)
            r, m, d = pack_single_doc(articles, count, columns, tokenizer)
            out_rows.extend(r)
            out_attn.extend(m)
            out_docs.extend([doc_offset + x for x in d])
            doc_offset += len(articles)
        else:
            r = concat_fn(raw_text, count, columns, tokenizer)
            out_rows.extend(r)
            out_attn.extend([torch.ones((1, columns), dtype=torch.bool) for _ in range(len(r))])
            out_docs.extend([-1] * len(r))

    out_kl = [m.clone() for m in out_attn]
    return CalibrationBundle(
        rows=out_rows,
        attention_masks=out_attn,
        kl_masks=out_kl,
        doc_ids=out_docs,
        sources=["base"] * len(out_rows),
    )


def mix_calibration_bundles(
    base_bundle: CalibrationBundle | None,
    self_bundle: CalibrationBundle | None,
    *,
    seed: int = 0,
) -> CalibrationBundle:
    if base_bundle is None and self_bundle is None:
        raise ValueError("結合するキャリブレーションバンドルが空です")
    if base_bundle is None:
        return self_bundle
    if self_bundle is None:
        return base_bundle

    rows = list(base_bundle.rows) + list(self_bundle.rows)
    attn = list(base_bundle.attention_masks) + list(self_bundle.attention_masks)
    kl = list(base_bundle.kl_masks) + list(self_bundle.kl_masks)
    docs = list(base_bundle.doc_ids) + list(self_bundle.doc_ids)
    srcs = list(base_bundle.sources) + list(self_bundle.sources)

    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    return CalibrationBundle(
        rows=[rows[i] for i in order],
        attention_masks=[attn[i] for i in order],
        kl_masks=[kl[i] for i in order],
        doc_ids=[docs[i] for i in order],
        sources=[srcs[i] for i in order],
    )


def get_calibration_bundle(args: dict, tokenizer) -> CalibrationBundle:
    rows = int(args["cal_rows"])
    columns = int(args["cal_cols"])
    if min(rows, columns) <= 0:
        raise ValueError("校正行数と列数には正の値を指定してください")

    pack_mode = args.get("pack_mode", "concat")
    if pack_mode not in PACK_MODES:
        raise ValueError(f"不正な pack_mode です: {pack_mode}")

    assistant_only = bool(args.get("assistant_only", False))
    self_calib = args.get("self_calib") or ""
    self_ratio = float(args.get("self_calib_ratio", 0.25))
    cal_data = args.get("cal_data") or ""
    kl_mask_path = args.get("kl_mask") or ""

    if self_calib:
        if not math.isfinite(self_ratio) or self_ratio <= 0.0 or self_ratio > 1.0:
            raise ValueError(f"--self-calib-ratio は (0, 1] の範囲で指定してください: {self_ratio}")
        n_self = rows if self_ratio >= 1.0 else max(1, min(rows, int(round(rows * self_ratio))))
        n_base = rows - n_self
    else:
        n_self = 0
        n_base = rows

    base_bundle = None
    if n_base > 0:
        if cal_data:
            p = Path(cal_data)
            if p.suffix.lower() in (".json", ".jsonl"):
                records = _read_jsonl_or_json_records(p)
                base_bundle = pack_masked_records(
                    records,
                    n_base,
                    columns,
                    tokenizer,
                    pack_mode=pack_mode,
                    assistant_only=assistant_only,
                    source_label="base",
                )
            else:
                base_bundle = _load_safetensors_calibration(
                    p,
                    n_base,
                    columns,
                    tokenizer,
                    assistant_only=assistant_only,
                    source_label="base",
                    external_mask=bool(kl_mask_path),
                )
        else:
            base_bundle = _get_bundled_calibration_bundle(n_base, columns, tokenizer, pack_mode=pack_mode, seed=args.get("seed"))
            if assistant_only and not kl_mask_path:
                base_bundle.kl_masks = [torch.zeros_like(m) for m in base_bundle.attention_masks]

    self_bundle = None
    if n_self > 0:
        self_bundle = load_self_calib_corpus(
            self_calib,
            n_self,
            columns,
            tokenizer,
            pack_mode=pack_mode,
            assistant_only=assistant_only,
            external_mask=bool(kl_mask_path),
        )

    bundle = mix_calibration_bundles(base_bundle, self_bundle, seed=args["seed"] if "seed" in args else _seed_from_env()) if n_self > 0 else base_bundle

    if kl_mask_path:
        loaded_masks = load_kl_mask_file(kl_mask_path, rows, columns)
        merged_kl = []
        for lm, km in zip(loaded_masks, bundle.kl_masks):
            merged_kl.append(_mask_values(lm * km, 1, columns).contiguous())
        bundle.kl_masks = merged_kl

    if not any(m.any().item() for m in bundle.kl_masks):
        raise ValueError("校正マスクに有効なトークンがありません")
    return bundle


def get_default_calibration(args, tokenizer):
    pack_mode = args.get("pack_mode", "concat")
    bundle = _get_bundled_calibration_bundle(args["cal_rows"], args["cal_cols"], tokenizer, pack_mode=pack_mode, seed=args.get("seed"))
    return bundle.rows


def get_file_calibration(args, tokenizer):
    bundle = _load_safetensors_calibration(
        args["cal_data"],
        args["cal_rows"],
        args["cal_cols"],
        tokenizer,
        assistant_only=bool(args.get("assistant_only", False)),
        source_label="base",
    )
    return bundle.rows
