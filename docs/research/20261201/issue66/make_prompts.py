"""M3 と同じ chat template で、受理長の評価に使う長めの生成を促すプロンプト（英語・日本語・コード各 4）を作る。"""
import json
from pathlib import Path
from tokenizers import Tokenizer

model = Path("/home/homelab1/datapool/ai_models/safetensors/Inkling-2-Mini")
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
enc = lambda text: tok.encode(text, add_special_tokens=False).ids  # noqa: E731
PROMPTS = {
    "en": [
        "Explain in about 300 words how a transformer language model generates text, step by step.",
        "Write a short story of about 300 words about a lighthouse keeper who discovers a message in a bottle.",
        "Describe the main differences between TCP and UDP and when each should be used. Use about 250 words.",
        "Give a detailed explanation of how photosynthesis works, in about 300 words.",
    ],
    "ja": [
        "Transformer 言語モデルがテキストを生成する仕組みを、約 400 字で順を追って説明してください。",
        "灯台守が瓶に入った手紙を見つける短い物語を、約 400 字で書いてください。",
        "TCP と UDP の主な違いと、それぞれを使う場面を約 400 字で説明してください。",
        "光合成の仕組みを、約 400 字で詳しく説明してください。",
    ],
    "code": [
        "Write a Python function that merges overlapping intervals, with a docstring and three unit tests.",
        "Implement a least-recently-used cache class in Python with get and put methods, and explain its complexity.",
        "Write a C++ function that reverses a singly linked list iteratively, and show a small main that tests it.",
        "Write a Python script that reads a CSV file and prints the average of each numeric column.",
    ],
}
out = Path(__file__).parent / "prompts"
meta = {}
for lang, texts in PROMPTS.items():
    for i, text in enumerate(texts, 1):
        ids = [200002, 200004] + enc("Thinking effort level: 0") + [200010, 200000, 200004] + enc(text) + [200010]
        (out / f"{lang}{i}.ids").write_text(" ".join(map(str, ids)) + "\n")
        meta[f"{lang}{i}"] = {"text": text, "tokens": len(ids)}
(out / "prompts.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
print(json.dumps({k: v["tokens"] for k, v in meta.items()}))
