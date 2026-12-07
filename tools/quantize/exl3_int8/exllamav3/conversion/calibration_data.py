import torch
import os
import random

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
        tokens = tokenizer.encode(articles[idx % len(articles)], add_bos=special, add_eos=special)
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


def split_wiki(text, rows, columns, tokenizer):
    articles = [a[a.find("\n") + 1:] for a in text.split("</doc>\n")]
    articles = [a for a in articles if len(a) > 50]
    return split_art(articles, rows, columns, tokenizer)


def split_tiny(text, rows, columns, tokenizer):
    articles = [a.strip() for a in text.split("<|endoftext|>")]
    return split_art(articles, rows, columns, tokenizer)


def shuffle_lines(text, rows, columns, tokenizer):
    articles = [line for line in text.splitlines() if line.strip()]
    random.Random(int(os.environ.get("SHELF_QUANTIZE_SEED", "0"))).shuffle(articles)
    return split_art(articles, rows, columns, tokenizer)


def split_raw(text, rows, columns, tokenizer):
    tokens = tokenizer.encode(text)
    if not tokens.numel():
        raise ValueError("校正テキストにトークンがありません")
    required = rows * columns
    if tokens.numel() < required:
        tokens = tokens.repeat(1, (required + tokens.numel() - 1) // tokens.numel())
    return list(tokens[:, :required].split(columns, dim=-1))


def get_default_calibration(args, tokenizer):
    columns = args["cal_cols"]
    rows = args["cal_rows"]
    if min(columns, rows) <= 0:
        raise ValueError("校正行数と列数には正の値を指定してください")
    data_dir = os.path.join(os.path.dirname(__file__), "standard_cal_data")
    files = [
        ("c4.utf8", 25, shuffle_lines),
        ("code.utf8", 25, split_raw),
        ("multilingual.utf8", 15, shuffle_lines),
        ("technical.utf8", 15, split_raw),
        ("wiki.utf8", 50, split_wiki),
        ("tiny.utf8", 5, split_tiny),
    ]
    total = sum(weight for _, weight, _ in files)
    shares = [divmod(rows * weight, total) for _, weight, _ in files]
    counts = [count for count, _ in shares]
    for i in sorted(range(len(files)), key=lambda i: -shares[i][1])[:rows - sum(counts)]:
        counts[i] += 1
    result = []
    for (filename, _, process), count in zip(files, counts):
        if count:
            with open(os.path.join(data_dir, filename), encoding="utf8") as f:
                result.extend(process(f.read(), count, columns, tokenizer))
    return result


def get_file_calibration(args, tokenizer):
    """
    Calibration rows from a packed token file (safetensors with an "input_ids" tensor of shape
    (rows, cols)), e.g. a self-sampled in-domain trace from sc_trace.py. The file must have been
    produced with the same tokenizer/model family; rows/cols are cropped to the requested
    calibration size.
    """
    from safetensors.torch import load_file
    packed = load_file(args["cal_data"])["input_ids"]
    rows, columns = args["cal_rows"], args["cal_cols"]
    if packed.shape[0] < rows or packed.shape[1] < columns:
        raise ValueError(
            f"Calibration file {args['cal_data']} is {packed.shape[0]} rows x {packed.shape[1]} "
            f"tokens, need {rows} x {columns}"
        )
    if packed.max().item() >= tokenizer.actual_vocab_size:
        raise ValueError(
            f"Calibration file {args['cal_data']} contains token ids outside the model's vocab; "
            f"was it produced with a different tokenizer?"
        )
    return [packed[i : i + 1, :columns].to(torch.long).contiguous() for i in range(rows)]
