#!/usr/bin/env python3
"""実モデルの第 0 層だけを Full Attention に差し替えた派生チェックポイントで test_inkling2_gpu real を実行する。

第 5 層の Full 専用テンソル（q/k/v_input_norm、k/v_sconv の static_w と weight_proj）を第 0 層へ複製する。
主 shard は reflink で複製し、先頭のヘッダーだけを同じ長さで書き換える（ZFS block cloning 等が無ければ skip）。
usage: inkling2_full0_fixture.py <test_inkling2_gpu> <model_dir>
"""
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

SWA_ONLY = ["attn_norm.weight", "attn.k_sconv.weight", "attn.v_sconv.weight"]
FULL_ONLY = ["q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight", "attn.k_sconv.static_w",
             "attn.k_sconv.weight_proj", "attn.v_sconv.static_w", "attn.v_sconv.weight_proj"]
EXTRA = "layer0-full.safetensors"


def name(layer, key):
    return f"model.llm.layers.{layer}.{key}"


def read_header(path):
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        return n, json.loads(f.read(n))


def main(binary, source):
    source = Path(source)
    shard = source / "model-00001-of-00001.safetensors"
    index = json.loads((source / "model.safetensors.index.json").read_text())
    if index["weight_map"].get(name(0, SWA_ONLY[0])) != shard.name:
        raise SystemExit("unexpected checkpoint layout")
    n, header = read_header(shard)
    base = 8 + n

    work = source.parent / f".inkling2_full0_{os.getpid()}"
    work.mkdir()
    try:
        for item in source.iterdir():
            if item.name not in ("config.json", "hf_quant_config.json", "model.safetensors.index.json", shard.name):
                (work / item.name).symlink_to(item)
        if subprocess.run(["cp", "--reflink=always", shard, work / shard.name]).returncode:
            print("reflink copy is unavailable; skipping")
            return 77
        for key in SWA_ONLY:
            del header[name(0, key)]
        raw = json.dumps(header, separators=(",", ":")).encode()
        with open(work / shard.name, "r+b") as f:
            f.seek(8)
            f.write(raw.ljust(n, b" "))

        extra, payload, offset = {}, [], 0
        with open(shard, "rb") as f:
            for key in FULL_ONLY:
                entry = header[name(5, key)]
                begin, end = entry["data_offsets"]
                f.seek(base + begin)
                payload.append(f.read(end - begin))
                extra[name(0, key)] = dict(dtype=entry["dtype"], shape=entry["shape"],
                                          data_offsets=[offset, offset + end - begin])
                offset += end - begin
        raw = json.dumps(extra, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        (work / EXTRA).write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(payload))

        config = json.loads((source / "config.json").read_text())
        config["text_config"]["local_layer_ids"].remove(0)
        (work / "config.json").write_text(json.dumps(config))

        quant = json.loads((source / "hf_quant_config.json").read_text())
        for group in quant["model"]["parameter_groups"]:
            if name(5, FULL_ONLY[0]) in group["tensors"]:
                group["tensors"] = [t for t in group["tensors"] if t not in {name(0, k) for k in SWA_ONLY}]
                group["tensors"] += [name(0, k) for k in FULL_ONLY]
        (work / "hf_quant_config.json").write_text(json.dumps(quant))

        for key in SWA_ONLY:
            del index["weight_map"][name(0, key)]
        index["weight_map"].update({name(0, key): EXTRA for key in FULL_ONLY})
        (work / "model.safetensors.index.json").write_text(json.dumps(index))

        env = dict(os.environ, SHELF_INKLING2_FULL0_DIR=str(work))
        return subprocess.run([binary, "real", "SHELF_INKLING2_FULL0_DIR"], env=env).returncode
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    if not os.environ.get(sys.argv[2]):
        print(f"Set {sys.argv[2]} to run the full-first-layer real-checkpoint test")
        sys.exit(77)
    sys.exit(main(sys.argv[1], os.environ[sys.argv[2]]))
