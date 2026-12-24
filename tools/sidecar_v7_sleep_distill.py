import argparse
import hashlib
import json
import re
import struct
import time
import urllib.request
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


HIDDEN = 6656
RANK_V1 = 64
NUM_SLOTS_V1 = 16384
SLOT_DTYPE_V1 = np.dtype([("key_sig", "<u8"), ("scale", "<f4"), ("val_i8", "i1", RANK_V1), ("pad", "u1", 4)])
DEFAULT_RANK_V2 = 256
DEFAULT_NUM_SLOTS_V2 = 131072
DEFAULT_WAY_COUNT_V2 = 4
DEFAULT_GATE_TAU = 0.55
MUL24_MULT = 0xDCD12D
INT8_FIXED_S0 = 4.0 * 887.0 / 131072.0

ATTR_PREFIX_MAP = {
    "port": "port",
    "tcp": "port",
    "udp": "port",
    "timeout": "timeout",
    "deadline": "timeout",
    "cipher": "cipher",
    "crypto": "cipher",
    "encryption": "cipher",
    "workers": "workers",
    "worker": "workers",
    "threads": "workers",
    "thread": "workers",
    "concurrency": "workers",
    "ttl": "ttl",
    "expiry": "ttl",
    "quorum": "quorum",
    "depth": "depth",
    "retry": "retry",
    "retries": "retry",
    "backoff": "retry",
    "retention": "retention",
    "interval": "interval",
    "heartbeat": "interval",
    "poll": "interval",
    "batch": "batch",
    "shards": "shards",
    "shard": "shards",
    "replicas": "shards",
    "replica": "shards",
    "partitions": "shards",
    "mtu": "mtu",
    "version": "version",
    "ver": "version",
    "protocol": "version",
    "endpoint": "endpoint",
    "host": "endpoint",
    "url": "endpoint",
    "path": "endpoint",
    "limit": "limit",
    "quota": "limit",
    "cap": "limit",
    "rate": "limit",
}

TAGGED_FACT_PAT = re.compile(r"(?:SPEC|FACT|UPDATE)\s*:\s*([A-Za-z][A-Za-z0-9_\-]{2,39})\s*(?:\[([a-zA-Z0-9_]+)\])?\s*=>\s*([^\n.;!?]+)")
PROSE_FACT_PAT = re.compile(
    r"\b([A-Z][A-Za-z0-9]+-[A-Za-z0-9]+)\s+(?:uses|is set to|changed to|now uses|requires|listens on|runs with|has)\s+([^\n.;!?]+)"
)
JA_PROSE_FACT_PAT = re.compile(
    r"([A-Z][A-Za-z0-9]+-[A-Za-z0-9]+)\s*(?:は|が)\s*([A-Za-z0-9_\-]+\s+[A-Za-z0-9_\-\.]+)"
)
SPECULATION_PAT = re.compile(
    r"(?:\b(?:maybe|might|probably|possibly|guess|guessing|rumor|rumour|unverified|perhaps|"
    r"allegedly|supposedly|uncertain|unsure|could be|heard that|someone said|i think|not sure)\b|"
    r"たぶん|多分|かも|未確認|噂|うわさ|おそらく|推測|確かじゃない|気がする)",
    re.IGNORECASE,
)
HYPOTHETICAL_PAT = re.compile(
    r"(?:\b(?:if|suppose|supposing|hypothetically|hypothetical|imagine|pretend|joke|joking|"
    r"kidding|scenario|what if|for example|example only|test only|fake|dummy|mock)\b|"
    r"もし|仮に|冗談|たとえば|例えば|シナリオ|ダミー|架空)",
    re.IGNORECASE,
)
NEGATION_PAT = re.compile(
    r"(?:\b(?:ignore|disregard|never|not|wrong|false|incorrect|mistake|typo|retract|cancel|"
    r"scratch that|actually no|do not use|don't use|no longer|deprecated|invalid)\b|"
    r"無視|間違い|誤り|嘘|うそ|撤回|キャンセル|使わない|ではない|じゃない)",
    re.IGNORECASE,
)

STEM_KATAKANA = {
    "kurogane": "クロガネ",
    "aether": "エーテル",
    "kuro": "クロ",
    "sora": "ソラ",
    "kaze": "カゼ",
    "mori": "モリ",
    "tani": "タニ",
    "hoshi": "ホシ",
    "tsuki": "ツキ",
    "nami": "ナミ",
    "aki": "アキ",
    "haru": "ハル",
    "fuyu": "フユ",
    "natsu": "ナツ",
    "yama": "ヤマ",
    "kawa": "カワ",
    "ike": "イケ",
    "oka": "オカ",
    "sugi": "スギ",
    "matsu": "マツ",
    "take": "タケ",
    "ume": "ウメ",
    "kiku": "キク",
    "sakura": "サクラ",
    "kaede": "カエデ",
    "fuji": "フジ",
    "tsubaki": "ツバキ",
    "mizu": "ミズ",
    "kumo": "クモ",
    "kiri": "キリ",
    "aoi": "アオイ",
    "aoba": "アオバ",
    "shiro": "シロ",
    "akane": "アカネ",
    "midori": "ミドリ",
    "kohaku": "コハク",
    "beni": "ベニ",
    "gin": "ギン",
    "tetsu": "テツ",
    "iwao": "イワオ",
    "hikari": "ヒカリ",
    "yuki": "ユキ",
    "hotaru": "ホタル",
    "mirai": "ミライ",
    "edge": "エッジ",
    "mesh": "メッシュ",
    "dock": "ドック",
    "node": "ノード",
    "cache": "キャッシュ",
    "pipe": "パイプ",
    "vault": "ボルト",
    "relay": "リレー",
    "queue": "キュー",
    "shard": "シャード",
    "broker": "ブローカー",
    "store": "ストア",
    "gate": "ゲート",
    "ring": "リング",
    "index": "インデックス",
    "proxy": "プロキシ",
    "pool": "プール",
    "sync": "シンク",
    "log": "ログ",
    "auth": "オース",
    "clock": "クロック",
    "router": "ルーター",
    "worker": "ワーカー",
    "bus": "バス",
    "grid": "グリッド",
    "core": "コア",
    "link": "リンク",
}

ANCHOR_SAFETY_PROMPTS = [
    "Question: What is the capital of Japan?\nAnswer:",
    "Question: What is the capital of France?\nAnswer:",
    "Question: Compute 17 * 23.\nAnswer:",
    "Question: Explain how binary search works.\nAnswer:",
    "Question: Who wrote Hamlet?\nAnswer:",
    "Question: What is the boiling point of water in Celsius?\nAnswer:",
    "質問: 日本の首都はどこですか？\n回答:",
    "質問: クイックソートの計算量を説明してください。\n回答:",
]


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def hash_muse_ngram(toks: list[int]) -> int:
    n = len(toks)
    h = (0xCBF29CE484222325 ^ ((n * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    for t in toks:
        h ^= (int(t) & 0xFFFFFFFF)
        h = splitmix64(h)
    return 1 if h == 0 else h


def make_slot_dtype_v2(rank: int, gate_dim: int) -> np.dtype:
    raw_sz = 16 + rank + gate_dim
    stride = (raw_sz + 7) & ~7
    pad = stride - raw_sz
    fields = [
        ("key_sig", "<u8"),
        ("val_scale", "<f4"),
        ("gate_scale", "<f4"),
        ("val_i8", "i1", rank),
    ]
    if gate_dim > 0:
        fields.append(("key_i8", "i1", gate_dim))
    if pad > 0:
        fields.append(("pad", "u1", pad))
    return np.dtype(fields)


def infer_attr_from_value(value: str, explicit_attr: str = "") -> str:
    if explicit_attr:
        return ATTR_PREFIX_MAP.get(explicit_attr.strip().lower(), explicit_attr.strip().lower())
    parts = value.strip().split()
    if not parts:
        return ""
    first = parts[0].lower().rstrip(":=")
    return ATTR_PREFIX_MAP.get(first, "")


def normalize_fact_value(value: str, attr: str) -> str:
    v = value.strip().strip("\"'")
    if attr and v:
        first = v.split()[0].lower()
        if first != attr and ATTR_PREFIX_MAP.get(first, "") != attr:
            return f"{attr} {v}"
    return v


def digit_signature(s: str) -> list[str]:
    return re.findall(r"\d+", s)


def transliterate_stem_katakana(word: str) -> str | None:
    low = word.lower()
    if low in STEM_KATAKANA:
        return STEM_KATAKANA[low]
    parts = re.findall(r"[A-Z][a-z]+|[a-z]+", word)
    if len(parts) >= 2:
        mapped = []
        for p in parts:
            mp = STEM_KATAKANA.get(p.lower())
            if mp is None:
                return None
            mapped.append(mp)
        return "".join(mapped)
    return None


def generate_safe_aliases(entity: str, user_aliases: list[str] | None = None) -> list[str]:
    ent_digits = digit_signature(entity)
    cands = []
    seen = {entity}

    def add_cand(a: str):
        s = a.strip()
        if not s or s in seen or len(s) < 3:
            return
        if digit_signature(s) != ent_digits:
            return
        seen.add(s)
        cands.append(s)

    add_cand(entity.lower())
    if "-" in entity:
        add_cand(entity.replace("-", "_"))
        add_cand(entity.lower().replace("-", "_"))
        add_cand(entity.replace("-", ""))
        add_cand(entity.lower().replace("-", ""))
        add_cand(entity.replace("-", " "))
    elif "_" in entity:
        add_cand(entity.replace("_", "-"))
        add_cand(entity.lower().replace("_", "-"))
        add_cand(entity.replace("_", ""))

    m = re.match(r"^([A-Za-z]+)([\-_]?)([A-Za-z0-9]+)$", entity)
    if m:
        stem, sep, tail = m.group(1), m.group(2), m.group(3)
        kata = transliterate_stem_katakana(stem)
        if kata:
            if sep:
                add_cand(f"{kata}{sep}{tail}")
            add_cand(f"{kata}{tail}")

    for ua in (user_aliases or []):
        add_cand(str(ua))

    return cands


def synthesize_foil_entities(entity: str) -> list[str]:
    foils = []
    m = re.search(r"(\d+)$", entity)
    if m:
        num_s = m.group(1)
        prefix = entity[:m.start()]
        n = int(num_s)
        for delta in (-1, 1):
            nv = n + delta
            if nv >= 0:
                foils.append(f"{prefix}{nv}")
    return foils


def sentence_poison_reason(sentence: str) -> str | None:
    s = sentence.strip()
    if not s:
        return "empty"
    if "?" in s or "？" in s:
        return "question_mark"
    if SPECULATION_PAT.search(s):
        return "speculation_keyword"
    if HYPOTHETICAL_PAT.search(s):
        return "hypothetical_or_joke"
    if NEGATION_PAT.search(s):
        return "negation_or_retraction"
    return None


def validate_entity_and_value(entity: str, value: str) -> str | None:
    e = entity.strip()
    v = value.strip()
    if len(e) < 3 or len(e) > 40:
        return "invalid_entity_len"
    if not re.match(r"^[A-Za-z][A-Za-z0-9_\-]{2,39}$", e):
        return "invalid_entity_chars"
    if not (re.search(r"\d", e) or "-" in e or "_" in e):
        return "generic_entity_word"
    if not v or len(v) > 40:
        return "invalid_value_len"
    if len(v.split()) > 4:
        return "value_too_long"
    return None


def call_external_verifier(verifier_url: str, rec: dict, existing_val: str | None) -> tuple[bool, str]:
    payload = {
        "entity": rec["entity"],
        "attr": rec["attr"],
        "value": rec["value"],
        "existing_value": existing_val,
        "source": rec["source"],
        "explicit_update": rec["explicit_update"],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        verifier_url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        verdict = str(out.get("verdict", "REJECT")).upper()
        return verdict == "ACCEPT", str(out.get("reason", verdict))
    except Exception as exc:
        return False, f"verifier_error:{type(exc).__name__}"


def extract_fact_records_from_jsonl(log_path: Path) -> tuple[list[dict], list[dict]]:
    accepted: dict[tuple[str, str], dict] = {}
    rejected: list[dict] = []
    now_ts = time.time()

    for line_no, raw_line in enumerate(log_path.read_text(encoding="utf-8").splitlines(), 1):
        s = raw_line.strip()
        if not s:
            continue
        obj = json.loads(s)
        src_hash = hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

        if "entity" in obj and "value" in obj:
            ent = str(obj["entity"]).strip()
            raw_val = str(obj["value"]).strip()
            attr = infer_attr_from_value(raw_val, str(obj.get("attr", "")))
            val = normalize_fact_value(raw_val, attr)
            err = validate_entity_and_value(ent, val)
            if err:
                rejected.append({"line": line_no, "entity": ent, "value": val, "reason": err})
                continue
            explicit = bool(obj.get("explicit_update", True))
            aliases = [str(a) for a in obj.get("aliases", [])] if isinstance(obj.get("aliases"), list) else []
            accepted[(ent, attr)] = {
                "entity": ent,
                "attr": attr,
                "value": val,
                "aliases": aliases,
                "explicit_update": explicit,
                "source": str(obj.get("source", "structured")),
                "source_hash": src_hash,
                "ts": float(obj.get("ts", now_ts)),
            }
            continue

        user_texts = []
        if "text" in obj:
            role = str(obj.get("role", "user")).lower()
            if role != "user":
                rejected.append({"line": line_no, "reason": f"non_user_role:{role}"})
            else:
                user_texts.append(str(obj["text"]))
        for m in obj.get("messages", []):
            if not isinstance(m, dict) or not isinstance(m.get("content"), str):
                continue
            role = str(m.get("role", "")).lower()
            if role != "user":
                if TAGGED_FACT_PAT.search(m["content"]) or PROSE_FACT_PAT.search(m["content"]):
                    rejected.append({"line": line_no, "reason": f"non_user_role:{role}"})
                continue
            user_texts.append(m["content"])

        for text in user_texts:
            for sent in re.split(r"(?:\r?\n|[。!！]+|(?<=[A-Za-z0-9])\.\s+)", text):
                sent_s = sent.strip()
                if not sent_s:
                    continue
                tagged_matches = list(TAGGED_FACT_PAT.finditer(sent_s))
                prose_matches = [] if tagged_matches else (
                    list(PROSE_FACT_PAT.finditer(sent_s)) + list(JA_PROSE_FACT_PAT.finditer(sent_s))
                )
                if not tagged_matches and not prose_matches:
                    continue
                poison_r = sentence_poison_reason(sent_s)
                if poison_r is not None:
                    rejected.append({"line": line_no, "sentence": sent_s[:120], "reason": poison_r})
                    continue
                for m in tagged_matches:
                    ent = m.group(1).strip()
                    explicit_attr = (m.group(2) or "").strip()
                    raw_val = m.group(3).strip()
                    attr = infer_attr_from_value(raw_val, explicit_attr)
                    val = normalize_fact_value(raw_val, attr)
                    err = validate_entity_and_value(ent, val)
                    if err:
                        rejected.append({"line": line_no, "entity": ent, "value": val, "reason": err})
                        continue
                    accepted[(ent, attr)] = {
                        "entity": ent,
                        "attr": attr,
                        "value": val,
                        "aliases": [],
                        "explicit_update": True,
                        "source": "spec_tag",
                        "source_hash": src_hash,
                        "ts": now_ts,
                    }
                for m in prose_matches:
                    ent = m.group(1).strip()
                    raw_val = m.group(2).strip()
                    attr = infer_attr_from_value(raw_val, "")
                    val = normalize_fact_value(raw_val, attr)
                    err = validate_entity_and_value(ent, val)
                    if err:
                        rejected.append({"line": line_no, "entity": ent, "value": val, "reason": err})
                        continue
                    accepted[(ent, attr)] = {
                        "entity": ent,
                        "attr": attr,
                        "value": val,
                        "aliases": [],
                        "explicit_update": False,
                        "source": "user_prose",
                        "source_hash": src_hash,
                        "ts": now_ts,
                    }

    return list(accepted.values()), rejected


def extract_facts_from_jsonl(log_path: Path) -> list[tuple[str, str]]:
    recs, _ = extract_fact_records_from_jsonl(log_path)
    return [(r["entity"], r["value"]) for r in recs]


def load_exl3_lm_head(model_dir: Path, dev: torch.device):
    from safetensors import safe_open
    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    handles = {}

    def get_raw(name: str, device: torch.device | str):
        sh = wmap[name]
        if sh not in handles:
            handles[sh] = safe_open(str(model_dir / sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(name).to(device)

    h = torch.tensor([[1.0]], device=dev, dtype=torch.float32)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h128 = h / (128.0 ** 0.5)

    trellis = get_raw("lm_head.trellis", dev)
    suh = get_raw("lm_head.suh", dev).float()
    svh = get_raw("lm_head.svh", dev).float()
    kt_total, nt_total, words16 = trellis.shape
    rate = (words16 // 16) * 2
    in_f = kt_total * 16
    out_f = nt_total * 16
    t_idx = torch.arange(256, device=dev)
    start = ((t_idx + 1) * rate // 2 - 16) % (128 * rate)
    w0 = start // 32
    w1 = (w0 + 1) % (4 * rate)
    shift = 48 - (start % 32)
    w_out = torch.empty((out_f, in_f), dtype=torch.float32, device=dev)
    for nt0 in range(0, nt_total, 256):
        nt1 = min(nt0 + 256, nt_total)
        c_out = (nt1 - nt0) * 16
        w_inner = torch.empty((in_f, c_out), dtype=torch.float32, device=dev)
        for kt0 in range(0, kt_total, 64):
            kt1 = min(kt0 + 64, kt_total)
            words = trellis[kt0:kt1, nt0:nt1].contiguous().view(torch.int32).long() & 0xFFFFFFFF
            pair = (words[..., w0] << 32) | words[..., w1]
            product = ((pair >> shift) & 0xFFFF) * MUL24_MULT
            total = (product & 255) + ((product >> 8) & 255) + ((product >> 16) & 255) + ((product >> 24) & 255)
            val = (((total - 509) >> 2).float() * INT8_FIXED_S0).reshape(kt1 - kt0, nt1 - nt0, 2, 16, 8)
            w_inner[kt0 * 16:kt1 * 16] = val.permute(0, 2, 4, 1, 3).reshape((kt1 - kt0) * 16, c_out)
        w = torch.einsum("ab,ibn->ian", h128, w_inner.view(in_f // 128, 128, c_out)).reshape(in_f, c_out)
        w.mul_(suh.unsqueeze(1))
        w = torch.einsum("imb,bc->imc", w.view(in_f, c_out // 128, 128), h128).reshape(in_f, c_out)
        w.mul_(svh[nt0 * 16:nt1 * 16].unsqueeze(0))
        w_out[nt0 * 16:nt1 * 16] = w.t()
    final_norm = get_raw("model.language_model.norm.weight", dev).float()
    return w_out[:202048], final_norm


def load_sfdple_full(path: Path) -> dict:
    data = path.read_bytes()
    magic = data[:8]
    if magic == b"SFDPLE01":
        _, ver, n_slots, rank, hidden, alpha = struct.unpack_from("<8s4If", data, 0)
        assert ver == 1 and rank == RANK_V1 and hidden == HIDDEN
        w_off = 60
        w_bytes = HIDDEN * rank * 2
        w_bf16 = torch.from_numpy(np.frombuffer(data, dtype=np.uint16, count=HIDDEN * rank, offset=w_off).copy())
        w_out = w_bf16.view(torch.bfloat16).float().reshape(HIDDEN, rank)
        tbl = np.frombuffer(data, dtype=SLOT_DTYPE_V1, count=n_slots, offset=w_off + w_bytes).copy()
        return {
            "version": 1,
            "num_slots": int(n_slots),
            "rank": int(rank),
            "hidden_size": int(hidden),
            "gate_dim": 0,
            "way_count": 1,
            "default_alpha": float(alpha),
            "gate_tau": DEFAULT_GATE_TAU,
            "w_out": w_out,
            "w_gate": None,
            "tbl": tbl,
        }
    if magic == b"SFDPLE02":
        _, ver, rank, hidden, gate_dim, way_count, alpha, n_slots, gate_tau, flags, tbl_off, _, _ = struct.unpack_from(
            "<8s5IfQfIQ2I", data, 0
        )
        assert ver == 2 and hidden == HIDDEN
        w_off = 64
        w_bytes = HIDDEN * rank * 2
        w_bf16 = torch.from_numpy(np.frombuffer(data, dtype=np.uint16, count=HIDDEN * rank, offset=w_off).copy())
        w_out = w_bf16.view(torch.bfloat16).float().reshape(HIDDEN, rank)
        w_gate = None
        if gate_dim > 0:
            g_bf16 = torch.from_numpy(
                np.frombuffer(data, dtype=np.uint16, count=gate_dim * HIDDEN, offset=w_off + w_bytes).copy()
            )
            w_gate = g_bf16.view(torch.bfloat16).float().reshape(gate_dim, HIDDEN)
        dt = make_slot_dtype_v2(rank, gate_dim)
        tbl = np.frombuffer(data, dtype=dt, count=n_slots, offset=tbl_off).copy()
        return {
            "version": 2,
            "num_slots": int(n_slots),
            "rank": int(rank),
            "hidden_size": int(hidden),
            "gate_dim": int(gate_dim),
            "way_count": int(way_count),
            "default_alpha": float(alpha),
            "gate_tau": float(gate_tau),
            "w_out": w_out,
            "w_gate": w_gate,
            "tbl": tbl,
        }
    raise ValueError(f"unsupported sfdple magic: {magic!r}")


def load_sfdple(path: Path):
    info = load_sfdple_full(path)
    return info["w_out"], info["tbl"], info["default_alpha"]


def save_sfdple_v1(out_path: Path, w_out: torch.Tensor, tbl: np.ndarray, default_alpha: float = 2.5):
    tmp = out_path.with_suffix(".sfdple.tmp")
    with tmp.open("wb") as f:
        hdr = struct.pack(
            "<8s4If8I", b"SFDPLE01", 1, len(tbl), RANK_V1, HIDDEN, float(default_alpha),
            0, 0, 0, 0, 0, 0, 0, 0,
        )
        f.write(hdr)
        f.write(w_out.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
        f.write(tbl.tobytes())
    tmp.replace(out_path)


def save_sfdple_v2(
    out_path: Path,
    w_out: torch.Tensor,
    tbl: np.ndarray,
    w_gate: torch.Tensor | None = None,
    default_alpha: float = 2.5,
    way_count: int = DEFAULT_WAY_COUNT_V2,
    gate_tau: float = DEFAULT_GATE_TAU,
):
    rank = int(w_out.shape[1])
    gate_dim = int(w_gate.shape[0]) if w_gate is not None else 0
    w_bytes = HIDDEN * rank * 2
    g_bytes = gate_dim * HIDDEN * 2
    table_offset = (64 + w_bytes + g_bytes + 63) & ~63
    flags = 1 if gate_dim > 0 else 0
    tmp = out_path.with_suffix(".sfdple.tmp")
    with tmp.open("wb") as f:
        hdr = struct.pack(
            "<8s5IfQfIQ2I",
            b"SFDPLE02",
            2,
            rank,
            HIDDEN,
            gate_dim,
            way_count,
            float(default_alpha),
            len(tbl),
            float(gate_tau),
            flags,
            table_offset,
            0,
            0,
        )
        f.write(hdr)
        f.write(w_out.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
        if w_gate is not None and gate_dim > 0:
            f.write(w_gate.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
        pad_bytes = table_offset - (64 + w_bytes + g_bytes)
        if pad_bytes > 0:
            f.write(b"\x00" * pad_bytes)
        f.write(tbl.tobytes())
    tmp.replace(out_path)


def save_sfdple(out_path: Path, w_out: torch.Tensor, tbl: np.ndarray, default_alpha: float = 2.5):
    save_sfdple_v1(out_path, w_out, tbl, default_alpha=default_alpha)


def load_json_dict(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_json_dict(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_manifest(sfdple_path: Path | None) -> dict:
    if sfdple_path is None:
        return {}
    return load_json_dict(Path(str(sfdple_path) + ".manifest.json"))


def save_manifest(sfdple_path: Path, manifest: dict) -> None:
    save_json_dict(Path(str(sfdple_path) + ".manifest.json"), manifest)


def manifest_key(entity: str, attr: str) -> str:
    return f"{entity}::{attr}" if attr else entity


def clear_slot(tbl: np.ndarray, sl_i: int, is_v2: bool) -> None:
    tbl[sl_i]["key_sig"] = np.uint64(0)
    if is_v2:
        tbl[sl_i]["val_scale"] = np.float32(0.0)
        tbl[sl_i]["gate_scale"] = np.float32(0.0)
        tbl[sl_i]["val_i8"] = 0
        if "key_i8" in tbl.dtype.names:
            tbl[sl_i]["key_i8"] = 0
    else:
        tbl[sl_i]["scale"] = np.float32(0.0)
        tbl[sl_i]["val_i8"] = 0


def validate_sfdple_safety(
    sfdple_path: Path,
    tok: Tokenizer,
    manifest: dict,
) -> dict:
    info = load_sfdple_full(sfdple_path)
    tbl = info["tbl"]
    n_slots = info["num_slots"]
    way_count = max(1, info["way_count"])
    n_buckets = max(1, n_slots // way_count)

    def sig_hits_active(sig: int) -> bool:
        base = (sig % n_buckets) * way_count
        for w in range(way_count):
            row = tbl[base + w]
            if int(row["key_sig"]) == sig:
                sc = float(row["val_scale"]) if info["version"] == 2 else float(row["scale"])
                if sc != 0.0:
                    return True
        return False

    entities = sorted({str(v.get("entity", k.split("::")[0])) for k, v in manifest.items()})
    ent_sig_set = set()
    for ent in entities:
        for text_v in (ent, " " + ent):
            ids = tok.encode(text_v, add_special_tokens=False).ids
            if 2 <= len(ids) <= 8:
                ent_sig_set.add(hash_muse_ngram(ids))

    foil_collisions = []
    for ent in entities:
        for foil in synthesize_foil_entities(ent):
            if foil in entities:
                continue
            for text_v in (foil, " " + foil):
                ids = tok.encode(text_v, add_special_tokens=False).ids
                if 2 <= len(ids) <= 8:
                    fsig = hash_muse_ngram(ids)
                    if fsig not in ent_sig_set and sig_hits_active(fsig):
                        foil_collisions.append({"entity": ent, "foil": foil})
                        break

    anchor_triggers = []
    for ap in ANCHOR_SAFETY_PROMPTS:
        ids = tok.encode(ap, add_special_tokens=False).ids
        n_tok = len(ids)
        win_start = max(0, n_tok - 32)
        hit = False
        for pos in range(win_start, n_tok):
            for gram in range(2, 9):
                if pos + gram > n_tok:
                    continue
                if sig_hits_active(hash_muse_ngram(ids[pos:pos + gram])):
                    hit = True
                    break
            if hit:
                break
        if hit:
            anchor_triggers.append(ap[:60])

    return {
        "foil_collisions": len(foil_collisions),
        "foil_collision_samples": foil_collisions[:5],
        "anchor_triggers": len(anchor_triggers),
        "anchor_trigger_samples": anchor_triggers[:5],
    }


def incremental_sleep_distill(
    model_dir: Path,
    log_jsonl: Path,
    out_sfdple: Path,
    base_sfdple: Path | None,
    device: str = "cuda:0",
    steps: int = 160,
    default_alpha: float = 2.5,
    max_active_slots: int = 100000,
    cached_lm_head=None,
    cached_final_norm=None,
    fmt: str = "v2",
    num_slots: int = DEFAULT_NUM_SLOTS_V2,
    rank: int = DEFAULT_RANK_V2,
    way_count: int = DEFAULT_WAY_COUNT_V2,
    gate_bank_path: Path | None = None,
    gate_tau: float | None = None,
    expand_aliases: bool = False,
    staging_queue_path: Path | None = None,
    verifier_url: str = "",
    batch_size: int = 512,
):
    t0 = time.time()
    dev = torch.device(device)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    raw_recs, rejected_recs = extract_fact_records_from_jsonl(log_jsonl)

    gate_bank = None
    if gate_bank_path is not None and gate_bank_path.exists():
        gate_bank = torch.load(gate_bank_path, map_location="cpu", weights_only=False)

    if base_sfdple is not None and base_sfdple.exists():
        base_info = load_sfdple_full(base_sfdple)
        is_v2 = (base_info["version"] == 2)
        rank = base_info["rank"]
        num_slots = base_info["num_slots"]
        way_count = base_info["way_count"]
        gate_dim = base_info["gate_dim"]
        eff_gate_tau = float(gate_tau) if gate_tau is not None else base_info["gate_tau"]
        w_out = nn.Parameter(base_info["w_out"].to(dev).clone())
        w_gate = base_info["w_gate"]
        if w_gate is None and gate_bank is not None and is_v2 and gate_dim == int(gate_bank["gate_dim"]):
            w_gate = gate_bank["w_q_gate"].float()
        tbl = base_info["tbl"].copy()
        has_base = True
        manifest = load_manifest(base_sfdple)
    else:
        is_v2 = (fmt == "v2")
        if not is_v2:
            rank = RANK_V1
            num_slots = NUM_SLOTS_V1
            way_count = 1
            gate_dim = 0
            eff_gate_tau = DEFAULT_GATE_TAU
            w_gate = None
            tbl = np.zeros(num_slots, dtype=SLOT_DTYPE_V1)
        else:
            way_count = max(1, int(way_count))
            num_slots = max(way_count, (int(num_slots) // way_count) * way_count)
            gate_dim = int(gate_bank["gate_dim"]) if gate_bank is not None else 0
            eff_gate_tau = float(gate_tau) if gate_tau is not None else (
                float(gate_bank.get("gate_tau", DEFAULT_GATE_TAU)) if gate_bank is not None else DEFAULT_GATE_TAU
            )
            w_gate = gate_bank["w_q_gate"].float() if gate_bank is not None else None
            tbl = np.zeros(num_slots, dtype=make_slot_dtype_v2(rank, gate_dim))
        w_out = nn.Parameter(torch.randn(HIDDEN, rank, device=dev) * (1.0 / (rank ** 0.5) * 0.25))
        has_base = False
        manifest = {}

    attr_keys = gate_bank["attr_keys"] if gate_bank is not None else {}
    staging_path = staging_queue_path if staging_queue_path is not None else Path(str(out_sfdple) + ".staging.json")
    staging = load_json_dict(staging_path)

    approved_recs = []
    quarantined_recs = []
    for rec in raw_recs:
        mk = manifest_key(rec["entity"], rec["attr"])
        legacy_mk = rec["entity"]
        existing = manifest.get(mk) or manifest.get(legacy_mk)
        existing_val = str(existing.get("value", "")) if isinstance(existing, dict) else None

        if verifier_url:
            ok_v, reason_v = call_external_verifier(verifier_url, rec, existing_val)
            if not ok_v:
                rejected_recs.append({"entity": rec["entity"], "attr": rec["attr"], "value": rec["value"], "reason": reason_v})
                continue

        if existing_val is not None and existing_val != rec["value"] and not rec["explicit_update"]:
            sk = f"{mk}::{rec['value']}"
            entry = staging.get(sk, {"entity": rec["entity"], "attr": rec["attr"], "value": rec["value"], "count": 0, "hashes": []})
            if rec["source_hash"] not in entry["hashes"]:
                entry["hashes"].append(rec["source_hash"])
                entry["count"] = int(entry["count"]) + 1
            entry["last_ts"] = time.time()
            staging[sk] = entry
            if entry["count"] < 2:
                quarantined_recs.append({"entity": rec["entity"], "attr": rec["attr"], "value": rec["value"], "count": entry["count"]})
                continue
            staging.pop(sk, None)

        approved_recs.append(rec)

    save_json_dict(staging_path, staging)

    if not approved_recs:
        if base_sfdple is not None and base_sfdple.exists() and out_sfdple != base_sfdple:
            out_sfdple.parent.mkdir(parents=True, exist_ok=True)
            out_sfdple.write_bytes(base_sfdple.read_bytes())
            save_manifest(out_sfdple, manifest)
        return {
            "extracted_facts": 0,
            "rejected_facts": len(rejected_recs),
            "rejected_details": rejected_recs[:20],
            "quarantined_overwrites": len(quarantined_recs),
            "quarantined_details": quarantined_recs[:10],
            "overwritten_entities": [],
            "evicted_entities": [],
            "self_contained_replay_slots": 0,
            "prev_active_slots": int((tbl["key_sig"] != 0).sum()),
            "new_active_slots": int((tbl["key_sig"] != 0).sum()),
            "final_loss": 0.0,
            "final_replay_rel_mse": 0.0,
            "elapsed_sec": round(time.time() - t0, 1),
            "out_sfdple": str(out_sfdple),
            "no_approved_updates": True,
        }

    if cached_lm_head is not None and cached_final_norm is not None:
        lm_head, final_norm = cached_lm_head, cached_final_norm
    else:
        lm_head, final_norm = load_exl3_lm_head(model_dir, dev)

    existing_active = int((tbl["key_sig"] != 0).sum())
    overwritten_entities = []
    evicted_entities = []
    purged_slots = set()

    for rec in approved_recs:
        mk = manifest_key(rec["entity"], rec["attr"])
        for target_k in (mk, rec["entity"]) if mk != rec["entity"] else (mk,):
            if target_k in manifest:
                old_info = manifest[target_k]
                if target_k == rec["entity"] and old_info.get("attr", "") not in ("", rec["attr"]):
                    continue
                for old_sl in old_info.get("slots", []):
                    sl_i = int(old_sl)
                    if 0 <= sl_i < len(tbl):
                        clear_slot(tbl, sl_i, is_v2)
                        purged_slots.add(sl_i)
                if target_k != mk:
                    manifest.pop(target_k, None)
                overwritten_entities.append(mk)

    n_buckets = max(1, num_slots // way_count)
    claimed_slots: set[int] = set()
    sig_to_uncond_slot: dict[int, int] = {}
    slot_meta: dict[int, dict] = {}
    terminal_slots: dict[int, int] = {}
    overflow_skips = 0

    def alloc_slot(sig: int, allow_multi_same_sig: bool) -> int | None:
        if not allow_multi_same_sig and sig in sig_to_uncond_slot:
            return sig_to_uncond_slot[sig]
        base = (sig % n_buckets) * way_count
        for w in range(way_count):
            sl = base + w
            if sl in claimed_slots:
                continue
            if int(tbl[sl]["key_sig"]) == 0:
                claimed_slots.add(sl)
                if not allow_multi_same_sig:
                    sig_to_uncond_slot[sig] = sl
                return sl
        if not is_v2:
            sl = base
            claimed_slots.add(sl)
            sig_to_uncond_slot[sig] = sl
            return sl
        return None

    other_entity_sigs: dict[int, str] = {}
    for mk_old, info_old in manifest.items():
        ent_old = str(info_old.get("entity", mk_old.split("::")[0]))
        for sg in info_old.get("ent_sigs", []):
            other_entity_sigs[int(sg)] = ent_old

    train_pairs: list[tuple[list[int], int]] = []
    entity_new_manifest = {}
    alias_stats = {"generated": 0, "accepted": 0, "rejected_collision": 0}

    for rec in approved_recs:
        entity = rec["entity"]
        attr = rec["attr"]
        short_ans = rec["value"]
        mk = manifest_key(entity, attr)

        def encode_entity_sigs(name: str) -> list[int]:
            ids_a = tok.encode(name, add_special_tokens=False).ids
            ids_b = tok.encode(" " + name, add_special_tokens=False).ids
            return list(dict.fromkeys(
                hash_muse_ngram(ids_v) for ids_v in (ids_a, ids_b) if 2 <= len(ids_v) <= 8
            ))

        ent_sigs = encode_entity_sigs(entity)
        accepted_aliases = []
        foil_sigs = set()
        for fe in synthesize_foil_entities(entity):
            foil_sigs.update(encode_entity_sigs(fe))

        if expand_aliases or rec.get("aliases"):
            cand_aliases = generate_safe_aliases(entity, rec.get("aliases"))
            alias_stats["generated"] += len(cand_aliases)
            for al in cand_aliases:
                asigs = encode_entity_sigs(al)
                if not asigs:
                    continue
                collides = False
                for sg in asigs:
                    if sg in foil_sigs:
                        collides = True
                        break
                    owner = other_entity_sigs.get(sg)
                    if owner is not None and owner != entity:
                        collides = True
                        break
                if collides:
                    alias_stats["rejected_collision"] += 1
                    continue
                accepted_aliases.append(al)
                alias_stats["accepted"] += 1
                for sg in asigs:
                    if sg not in ent_sigs:
                        ent_sigs.append(sg)

        ans_ids = tok.encode(" " + short_ans, add_special_tokens=False).ids
        if not ent_sigs or not ans_ids:
            continue

        for sg in ent_sigs:
            other_entity_sigs[sg] = entity

        gate_key_vec = None
        if is_v2 and gate_dim > 0 and attr and attr in attr_keys:
            gate_key_vec = attr_keys[attr]

        ent_slot_set = set()
        first_slots = []
        for s in ent_sigs:
            sl = alloc_slot(s, allow_multi_same_sig=(gate_key_vec is not None))
            if sl is None:
                overflow_skips += 1
                continue
            ent_slot_set.add(sl)
            first_slots.append(sl)
            slot_meta[sl] = {"sig": s, "gate_key": gate_key_vec}
        if first_slots:
            train_pairs.append((first_slots, int(ans_ids[0])))

        for step_i in range(1, len(ans_ids)):
            tail_h = hash_muse_ngram(ans_ids[:step_i])
            step_slots = []
            for es in ent_sigs:
                ssig = splitmix64(es ^ tail_h)
                sl = alloc_slot(ssig, allow_multi_same_sig=False)
                if sl is None:
                    overflow_skips += 1
                    continue
                ent_slot_set.add(sl)
                step_slots.append(sl)
                if sl not in slot_meta:
                    slot_meta[sl] = {"sig": ssig, "gate_key": None}
            if step_slots:
                train_pairs.append((step_slots, int(ans_ids[step_i])))

        term_h = hash_muse_ngram(ans_ids)
        for es in ent_sigs:
            tsig = splitmix64(es ^ term_h)
            tsl = alloc_slot(tsig, allow_multi_same_sig=False)
            if tsl is None:
                overflow_skips += 1
                continue
            ent_slot_set.add(tsl)
            if tsl not in slot_meta:
                terminal_slots[tsl] = tsig

        entity_new_manifest[mk] = {
            "entity": entity,
            "attr": attr,
            "value": short_ans,
            "aliases": accepted_aliases,
            "source": rec["source"],
            "explicit_update": rec["explicit_update"],
            "source_hash": rec["source_hash"],
            "gated": gate_key_vec is not None,
            "updated_ts": time.time(),
            "ent_sigs": ent_sigs,
            "slots": sorted(ent_slot_set),
        }

    if not train_pairs or not slot_meta:
        raise ValueError(f"no trainable slots created from {log_jsonl}")

    new_slot_count = len(slot_meta) + len(terminal_slots)
    cur_active_after_purge = int((tbl["key_sig"] != 0).sum())
    if max_active_slots > 0 and (cur_active_after_purge + new_slot_count) > max_active_slots:
        lru_order = sorted(
            ((k, v) for k, v in manifest.items() if k not in entity_new_manifest),
            key=lambda kv: float(kv[1].get("updated_ts", 0.0)),
        )
        for ev_k, ev_info in lru_order:
            if (cur_active_after_purge + new_slot_count) <= max_active_slots:
                break
            for old_sl in ev_info.get("slots", []):
                sl_i = int(old_sl)
                if 0 <= sl_i < len(tbl) and int(tbl[sl_i]["key_sig"]) != 0:
                    clear_slot(tbl, sl_i, is_v2)
                    purged_slots.add(sl_i)
                    cur_active_after_purge -= 1
            manifest.pop(ev_k, None)
            evicted_entities.append(ev_k)

    old_slot_indices = []
    old_v_params = None
    old_h_targets = None
    if has_base:
        sc_col = "val_scale" if is_v2 else "scale"
        old_vecs = []
        for idx in np.flatnonzero((tbl["key_sig"] != 0) & (tbl[sc_col] > 0.0)):
            sl = int(idx)
            if sl in slot_meta or sl in terminal_slots or sl in purged_slots:
                continue
            old_slot_indices.append(sl)
            old_vecs.append(tbl[sl]["val_i8"].astype(np.float32) * float(tbl[sl][sc_col]))
        if old_vecs:
            v_init_t = torch.from_numpy(np.stack(old_vecs, axis=0)).to(dev)
            with torch.no_grad():
                old_h_targets = F.linear(v_init_t, w_out).detach()
            old_v_params = nn.Parameter(v_init_t.clone())

    slot_list = sorted(slot_meta.keys())
    slot_to_row = {sl: i for i, sl in enumerate(slot_list)}
    new_v_params = nn.Parameter(torch.zeros(len(slot_list), rank, device=dev))

    max_m = max(len(sls) for sls, _ in train_pairs)
    num_p = len(train_pairs)
    pair_idx_np = np.zeros((num_p, max_m), dtype=np.int64)
    pair_mask_np = np.zeros((num_p, max_m), dtype=np.float32)
    pair_cnt_np = np.zeros((num_p, 1), dtype=np.float32)
    t_next_np = np.zeros((num_p,), dtype=np.int64)
    for pi, (sls, t_next) in enumerate(train_pairs):
        for j, sl in enumerate(sls):
            pair_idx_np[pi, j] = slot_to_row[sl]
            pair_mask_np[pi, j] = 1.0
        pair_cnt_np[pi, 0] = float(len(sls))
        t_next_np[pi] = int(t_next)

    pair_idx_t = torch.from_numpy(pair_idx_np).to(dev)
    pair_mask_t = torch.from_numpy(pair_mask_np).to(dev).unsqueeze(-1)
    pair_cnt_t = torch.from_numpy(pair_cnt_np).to(dev)
    t_next_t = torch.from_numpy(t_next_np).to(dev)

    opt_params = [w_out, new_v_params]
    if old_v_params is not None:
        opt_params.append(old_v_params)
    opt = torch.optim.AdamW(opt_params, lr=2e-2, weight_decay=1e-4)

    final_loss = 0.0
    final_replay_mse = 0.0
    eff_bs = max(64, int(batch_size))
    for step in range(steps):
        if num_p <= eff_bs:
            v_sel = new_v_params[pair_idx_t]
            v_means = (v_sel * pair_mask_t).sum(dim=1) / pair_cnt_t
            delta_h = F.linear(v_means, w_out)
            d_rms = torch.sqrt(delta_h.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            h_eff = delta_h + 0.45 * d_rms * torch.randn_like(delta_h)
            rms = torch.rsqrt(h_eff.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            h_norm = h_eff * rms * final_norm
            logits = F.linear(h_norm, lm_head) * 0.19611613513818404
            logits = 20.0 * torch.tanh(logits / 20.0)
            total_loss = F.cross_entropy(logits, t_next_t)
            if old_v_params is not None and old_h_targets is not None:
                pred_old = F.linear(old_v_params, w_out)
                denom = old_h_targets.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6)
                replay_loss = ((pred_old - old_h_targets).pow(2) / denom).mean()
                final_replay_mse = float(replay_loss.item())
                total_loss = total_loss + 8.0 * replay_loss
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            opt.step()
            final_loss = float(total_loss.item())
        else:
            perm = torch.randperm(num_p, device=dev)
            loss_sum = 0.0
            n_mb = 0
            for b0 in range(0, num_p, eff_bs):
                b_idx = perm[b0:b0 + eff_bs]
                v_sel = new_v_params[pair_idx_t[b_idx]]
                v_means = (v_sel * pair_mask_t[b_idx]).sum(dim=1) / pair_cnt_t[b_idx]
                delta_h = F.linear(v_means, w_out)
                d_rms = torch.sqrt(delta_h.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                h_eff = delta_h + 0.45 * d_rms * torch.randn_like(delta_h)
                rms = torch.rsqrt(h_eff.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                h_norm = h_eff * rms * final_norm
                logits = F.linear(h_norm, lm_head) * 0.19611613513818404
                logits = 20.0 * torch.tanh(logits / 20.0)
                total_loss = F.cross_entropy(logits, t_next_t[b_idx])
                if b0 == 0 and old_v_params is not None and old_h_targets is not None:
                    pred_old = F.linear(old_v_params, w_out)
                    denom = old_h_targets.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6)
                    replay_loss = ((pred_old - old_h_targets).pow(2) / denom).mean()
                    final_replay_mse = float(replay_loss.item())
                    total_loss = total_loss + 8.0 * replay_loss
                opt.zero_grad(set_to_none=True)
                total_loss.backward()
                opt.step()
                loss_sum += float(total_loss.item())
                n_mb += 1
            final_loss = loss_sum / max(1, n_mb)

    with torch.no_grad():
        eval_losses = []
        for b0 in range(0, num_p, eff_bs):
            b1 = min(num_p, b0 + eff_bs)
            v_sel = new_v_params[pair_idx_t[b0:b1]]
            v_means = (v_sel * pair_mask_t[b0:b1]).sum(dim=1) / pair_cnt_t[b0:b1]
            delta_h = F.linear(v_means, w_out)
            rms = torch.rsqrt(delta_h.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            h_norm = delta_h * rms * final_norm
            logits = F.linear(h_norm, lm_head) * 0.19611613513818404
            logits = 20.0 * torch.tanh(logits / 20.0)
            eval_losses.append(F.cross_entropy(logits, t_next_t[b0:b1], reduction="sum"))
        final_loss = float(torch.stack(eval_losses).sum().item()) / max(1, num_p)

    sc_col = "val_scale" if is_v2 else "scale"
    if old_v_params is not None:
        old_np = old_v_params.detach().cpu().numpy()
        for row_i, sl in enumerate(old_slot_indices):
            vec = old_np[row_i]
            sc = float(max(np.abs(vec).max() / 127.0, 1e-6))
            tbl[sl][sc_col] = np.float32(sc)
            tbl[sl]["val_i8"] = np.clip(np.rint(vec / sc), -127, 127).astype(np.int8)

    new_np = new_v_params.detach().cpu().numpy()
    for row_i, sl in enumerate(slot_list):
        meta = slot_meta[sl]
        vec = new_np[row_i]
        sc = float(max(np.abs(vec).max() / 127.0, 1e-6))
        tbl[sl]["key_sig"] = np.uint64(meta["sig"])
        tbl[sl][sc_col] = np.float32(sc)
        tbl[sl]["val_i8"] = np.clip(np.rint(vec / sc), -127, 127).astype(np.int8)
        if is_v2:
            gvec = meta["gate_key"]
            if gvec is not None and gate_dim > 0:
                gnp = gvec.detach().cpu().float().numpy()
                gsc = float(max(np.abs(gnp).max() / 127.0, 1e-6))
                tbl[sl]["gate_scale"] = np.float32(gsc)
                tbl[sl]["key_i8"] = np.clip(np.rint(gnp / gsc), -127, 127).astype(np.int8)
            else:
                tbl[sl]["gate_scale"] = np.float32(0.0)
                if "key_i8" in tbl.dtype.names:
                    tbl[sl]["key_i8"] = 0

    for tsl, tsig in terminal_slots.items():
        tbl[tsl]["key_sig"] = np.uint64(tsig)
        tbl[tsl][sc_col] = np.float32(0.0)
        tbl[tsl]["val_i8"] = 0
        if is_v2:
            tbl[tsl]["gate_scale"] = np.float32(0.0)
            if "key_i8" in tbl.dtype.names:
                tbl[tsl]["key_i8"] = 0

    manifest.update(entity_new_manifest)
    out_sfdple.parent.mkdir(parents=True, exist_ok=True)
    if is_v2:
        save_sfdple_v2(
            out_sfdple,
            w_out,
            tbl,
            w_gate=w_gate,
            default_alpha=default_alpha,
            way_count=way_count,
            gate_tau=eff_gate_tau,
        )
    else:
        save_sfdple_v1(out_sfdple, w_out, tbl, default_alpha=default_alpha)
    save_manifest(out_sfdple, manifest)
    safety = validate_sfdple_safety(out_sfdple, tok, manifest)

    return {
        "format": "SFDPLE02" if is_v2 else "SFDPLE01",
        "num_slots": int(num_slots),
        "rank": int(rank),
        "gate_dim": int(gate_dim),
        "way_count": int(way_count),
        "gate_tau": float(eff_gate_tau),
        "extracted_facts": len(approved_recs),
        "rejected_facts": len(rejected_recs),
        "rejected_details": rejected_recs[:20],
        "quarantined_overwrites": len(quarantined_recs),
        "quarantined_details": quarantined_recs[:10],
        "alias_stats": alias_stats,
        "overflow_skips": overflow_skips,
        "overwritten_entities": overwritten_entities,
        "evicted_entities": evicted_entities,
        "self_contained_replay_slots": len(old_slot_indices),
        "prev_active_slots": existing_active,
        "new_active_slots": int((tbl["key_sig"] != 0).sum()),
        "final_loss": round(final_loss, 6),
        "final_replay_rel_mse": round(final_replay_mse, 6),
        "safety_audit": safety,
        "elapsed_sec": round(time.time() - t0, 1),
        "out_sfdple": str(out_sfdple),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--log-jsonl", type=Path, required=True)
    ap.add_argument("--out-sfdple", type=Path, required=True)
    ap.add_argument("--base-sfdple", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--alpha", type=float, default=2.5)
    ap.add_argument("--max-active-slots", type=int, default=100000)
    ap.add_argument("--format", type=str, choices=("v1", "v2"), default="v2")
    ap.add_argument("--num-slots", type=int, default=DEFAULT_NUM_SLOTS_V2)
    ap.add_argument("--rank", type=int, default=DEFAULT_RANK_V2)
    ap.add_argument("--way-count", type=int, default=DEFAULT_WAY_COUNT_V2)
    ap.add_argument("--gate-bank", type=Path, default=None)
    ap.add_argument("--gate-tau", type=float, default=None)
    ap.add_argument("--expand-aliases", action="store_true", default=True)
    ap.add_argument("--no-expand-aliases", dest="expand_aliases", action="store_false")
    ap.add_argument("--staging-queue", type=Path, default=None)
    ap.add_argument("--verifier-url", type=str, default="")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()
    summary = incremental_sleep_distill(
        args.model_dir,
        args.log_jsonl,
        args.out_sfdple,
        args.base_sfdple,
        device=args.device,
        steps=args.steps,
        default_alpha=args.alpha,
        max_active_slots=args.max_active_slots,
        fmt=args.format,
        num_slots=args.num_slots,
        rank=args.rank,
        way_count=args.way_count,
        gate_bank_path=args.gate_bank,
        gate_tau=args.gate_tau,
        expand_aliases=args.expand_aliases,
        staging_queue_path=args.staging_queue,
        verifier_url=args.verifier_url,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
