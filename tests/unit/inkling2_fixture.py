import copy
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def checkpoint(gpu=False):
    local = [i for i in range(24) if i % 6 != 5]
    d, experts, top = (256, 9, 8) if gpu else (64, 3, 2)
    text = dict(model_type="inkling2_loop_text", num_hidden_layers=24, hidden_size=d,
                vocab_size=17, intermediate_size=32, n_routed_experts=experts, num_experts_per_tok=top,
                n_shared_experts=0, q_bias=False, o_bias=False, use_gate_bias=True,
                use_value_norm_no_gamma=True, unpadded_vocab_size=16, model_max_length=1024,
                log_scaling_n_floor=2 if gpu else 128, log_scaling_alpha=0.1,
                qk_l2_clip_threshold=.3 if gpu else 22.6274,
                rel_l2_clip_threshold=.35 if gpu else 8, final_logit_softcapping=30, mlp_gate_softcap=4,
                mlp_up_softcap=25, route_scale=8,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=4,
                sconv_kernel_size=4, d_rel=3, rel_extent=4 if gpu else 16,
                sliding_window_size=3 if gpu else 16,
                rms_norm_eps=1e-6, attn_res_normalize_values=True, local_layer_ids=local,
                n_layers_per_attn_res_block=6, loop_config=dict(core_start=6, core_end=18,
                num_passes=3, gate_rank=64, is_varloop=False))
    config = dict(model_type="inkling2_loop", text_config=text,
                  quantization_config=dict(quant_method="modelopt", quant_algo="NVFP4"))
    groups = {key: dict(compute_dtype=key, output_dtype=output, weight_transform=transform,
                        tensors=[], required_activation_quantization=act, weight_block_shape=block)
              for key, output, transform, act, block in (
                  ("float32", "float32", "cast", None, []),
                  ("bfloat16", "bfloat16", "cast", None, []),
                  ("nvfp4", "uint8", "nvfp4_nearest", dict(amax_type="per_token", block_size=16,
                   format="nvfp4_e2m1", rounding="nearest", scale_dtype="float8_e4m3fn",
                   scale_selection_rule="fouroversix_mae"), [1, 16]),
                  ("mxfp8", "float8_e4m3fn", "mxfp8_nearest", dict(block_size=32,
                   format="mxfp8_e4m3", rounding="nearest", scale_dtype="ue8m0"), [32, 32]))}
    groups["nvfp4"]["weight_scale_format"] = "amax_denominator"
    tensors = {}

    def add(name, shape, group="bfloat16"):
        name = "model.llm." + name
        groups[group]["tensors"].append(name)
        tensors[name] = (dict(float32="F32", bfloat16="BF16", nvfp4="U8",
                              mxfp8="F8_E4M3")[group], shape)
        return name

    for name in ("embed", "unembed"):
        add(name + ".weight", [17, d])
    for name in ("norm", "embed_norm"):
        add(name + ".weight", [d])
    for name in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
        add(name, [24, d], "float32")
    add("attn_res.output_query", [d], "float32")
    for i in range(24):
        p = f"layers.{i}."
        full = i not in local
        if i:
            add(f"attn_res.attn_queries.{i-1}", [3, d] if full else [d], "float32")
        add(f"attn_res.mlp_queries.{i}", [d], "float32")
        q, kv, dim = (4, 16, 8) if full else (2, 4, 4)
        for key, shape in {
            "attn.attn_sink_proj.weight": [q, d], "attn.gate_attn.weight": [q * dim, d],
            "attn.wq_du.weight": [q * dim, d], "attn.wo_ud.weight": [d, q * dim],
            "attn.wr_du.weight": [q * 3, d], "attn.wk_dv.weight": [kv, d],
            "attn.wv_dv.weight": [kv, d], "attn.q_l2_clip.scale": [q, dim],
            "attn.rel_l2_clip.scale": [q, 3],
            "attn.rel_logits_proj.proj": [3, text["rel_extent" if full else "sliding_window_size"]],
            "attn_sconv.weight": [d, 1, 4], "mlp_sconv.weight": [d, 1, 4],
            "mlp_norm.weight": [d], "mlp.gate.weight": [experts, d],
        }.items():
            add(p + key, shape)
        for key in (("q_input_norm", "k_input_norm", "v_input_norm") if full else ("attn_norm",)):
            add(p + key + ".weight", [d])
        for stream in ("k", "v"):
            conv = p + f"attn.{stream}_sconv."
            if full:
                add(conv + "static_w", [4, 16])
                add(conv + "weight_proj", [8, d])
            else:
                add(conv + "weight", [4, 1, 4])
        add(p + "mlp.gate.bias", [experts], "float32")
        if 6 <= i < 18:
            for s in ("attn", "k", "v", "mlp"):
                for weight, shape in (("down", [64, 2 * d]), ("gain", [d, 64]), ("forget", [d, 64])):
                    add(p + f"controllers.{s}.{weight}_weight", shape)
        for part, rows, k in (("w13", 64, d), ("w2", d, 32)):
            nv = i < 20
            name = add(p + f"mlp.experts.{part}_weight", [experts, rows, k // 2 if nv else k],
                       "nvfp4" if nv else "mxfp8")
            tensors[name + "_scale"] = ("F8_E4M3" if nv else "U8", [experts, rows, k // (16 if nv else 32)])
            if nv:
                tensors[name + "_amax"] = ("F32", [experts])
                tensors[name + "_outer_scale_denominator"] = ("F32", [1])
    for name in ("model.visual.patch.weight", "model.vision.norm.weight", "mtp.mask_embed"):
        groups["bfloat16"]["tensors"].append(name)
        tensors[name] = ("BF16", [1])
    head = "model.llm.unembed.weight"
    groups["bfloat16"]["tensors"].remove(head)
    groups["head"] = dict(groups["bfloat16"], tensors=[head], fwd_output_dtype="float32")
    return config, dict(quant_method="inkling2", model=dict(parameter_groups=list(groups.values()))), tensors


def write_shard(path, tensors, gpu=False):
    header = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        end = offset + math.prod(shape) * dict(BF16=2, F32=4, U8=1, F8_E4M3=1, I8=1, F16=2)[dtype]
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw)
        if gpu:
            rng = random.Random(3612)
            fp4 = bytes(range(256))
            fp8 = bytes([0, 1, 32, 40, 44, 48, 56, 62, 128, 129, 160, 168, 172, 176, 184, 190])
            for name, (dtype, shape) in tensors.items():
                n = math.prod(shape)
                if dtype == "I8":
                    out.write(bytes((((x % 255) - 127) & 0xFF) for x in rng.randbytes(n)))
                elif dtype == "F16":
                    scale = 1 / 8192 if ".controllers." in name else 1 / 2048
                    word = struct.pack("<e", scale)
                    out.write(word * n)
                elif dtype == "BF16":
                    if "norm.weight" in name or "_l2_clip.scale" in name:
                        vals = (0.75 + ((j * 7) % 9) / 16 for j in range(n))
                    else:
                        scale = (
                            1/8 if "embed.weight" in name else
                            1/64 if "controllers." in name or ".gate.weight" in name else
                            1/16 if "_sconv." in name and "weight_proj" not in name else
                            1/4 if "rel_logits_proj" in name else 1/32
                        )
                        if "wo_ud.weight" in name or ".controllers." in name:
                            scale /= 8
                        if any(key in name for key in ("wq_du.weight", "wv_dv.weight",
                                                       "wk_dv.weight", "wr_du.weight")):
                            scale /= 2
                        if "unembed.weight" in name:
                            scale /= 8
                        vals = ((x % 17 - 8) * scale for x in rng.randbytes(n))
                    table = [struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16) for v in vals]
                    out.write(b"".join(table))
                elif dtype == "F32":
                    if name.endswith("_amax"):
                        vals = [(i + 12) / 64 for i in range(n)]
                        if ".w2_" in name:
                            vals = [v / 16 for v in vals]
                    elif name.endswith("_denominator"):
                        vals = [2.0]
                    elif name.endswith("gate.bias"):
                        layer = int(name.split(".")[3])
                        vals = [((i + layer) % n - 4) / 3 for i in range(n)]
                        vals[layer % n] = -2
                    else:
                        vals = [(x % 33 - 16) / 76 for x in rng.randbytes(n)]
                    out.write(struct.pack(f"<{n}f", *vals))
                elif dtype == "F8_E4M3":
                    codes = bytes([28, 32, 36, 40]) if name.endswith("_scale") else fp8
                    out.write(bytes(codes[x % len(codes)] for x in rng.randbytes(n)))
                elif name.endswith("_scale"):
                    out.write(bytes(120 + (x % 4) for x in rng.randbytes(n)))
                else:
                    out.write(rng.randbytes(n).translate(fp4))
            return
        payload = out.tell()
        for name, (dtype, shape) in tensors.items():
            n = math.prod(shape)
            if dtype == "F16":
                out.write(b"\x5a\x3c" * n)
            else:
                byte_len = n * dict(BF16=2, F32=4, U8=1, F8_E4M3=1, I8=1)[dtype]
                out.write(b"\x5a" * byte_len)
        for layer, nv in [(19, True), (20, False)]:
            name = f"model.llm.layers.{layer}.mlp.experts.w13_weight"
            row = 64 + 3
            segments = [("", row * (32 if nv else 64), b"\xb2" * 32 if nv else b"\xb8" * 64),
                        ("_scale", row * (4 if nv else 2), bytes([56, 64, 48, 56] if nv else [128, 126]))]
            if nv:
                segments += [("_amax", 4, struct.pack("<f", 6)),
                             ("_outer_scale_denominator", 0, struct.pack("<f", 2))]
            for suffix, position, data in segments:
                if name + suffix in header:
                    out.seek(payload + header[name + suffix]["data_offsets"][0] + position)
                    out.write(data)


def is_inkling2_aux_key(name):
    return name.endswith(".attn.gate_attn.weight") or (
        ".controllers." in name and name.endswith(("_weight",))
    )


def convert_tensors_to_int8_w32(tensors):
    out = {}
    ts = {}
    for name, (dtype, shape) in tensors.items():
        if is_inkling2_aux_key(name):
            prefix = name[:-7] if name.endswith(".weight") else name
            rows, cols = shape
            c_name = prefix + ".int8_w32"
            s_name = prefix + ".int8_w32_scales"
            s_shape = [rows, cols // 32]
            out[c_name] = ("I8", [rows, cols])
            out[s_name] = ("F16", s_shape)
            ts[prefix] = {
                "stored_tensors": {
                    c_name: {"shape": [rows, cols], "n_bytes": rows * cols, "dtype": "torch.int8"},
                    s_name: {"shape": s_shape, "n_bytes": rows * (cols // 32) * 2, "dtype": "torch.float16"},
                }
            }
        else:
            out[name] = (dtype, shape)
    return out, ts


def exercise(dir, program):
    config, quant, tensors = checkpoint()

    def put(file, value):
        (dir / file).write_text(json.dumps(value))

    def run(error=None):
        p = subprocess.run([program, dir], capture_output=True, text=True)
        if error is None:
            assert p.returncode == 0, (p.returncode, p.stderr)
        else:
            assert p.returncode == 1 and error in p.stderr, (error, p.returncode, p.stderr)

    put("config.json", config)
    put("hf_quant_config.json", quant)
    shard = dir / "model.safetensors"
    write_shard(shard, tensors)
    run()
    leaf = "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator"
    for name, replacement, error in [
        (leaf, None, "missing tensor"), (leaf, ("F32", [2]), "wrong dtype or shape"),
        (leaf, ("BF16", [1]), "wrong dtype or shape"),
        ("model.llm.unexpected", ("BF16", [1]), "unexpected tensor"),
    ]:
        changed = tensors.copy()
        if replacement is None:
            del changed[name]
        else:
            changed[name] = replacement
        write_shard(shard, changed)
        run(error + ": " + name)
    parts = [dict(list(tensors.items())[j::2]) for j in range(2)]
    index = {}
    for j, part in enumerate(parts):
        name = f"part-{j}.safetensors"
        write_shard(dir / name, part)
        index.update(dict.fromkeys(part, name))
    index["mtp.separate"] = "not-present.safetensors"
    put("model.safetensors.index.json", dict(weight_map=index))
    run()
    original = index[leaf]
    index[leaf] = "../outside.safetensors"
    put("model.safetensors.index.json", dict(weight_map=index))
    run("invalid text shard")
    index[leaf] = "part-1.safetensors" if original.startswith("part-0") else "part-0.safetensors"
    put("model.safetensors.index.json", dict(weight_map=index))
    run("not indexed in shard")
    for change, error in [
        (lambda g: g[2]["tensors"].pop(), "missing parameter group"),
        (lambda g: g[2]["tensors"].append(g[2]["tensors"][0]), "duplicate parameter"),
        (lambda g: g[3].update(weight_block_shape=[1, 32]), "unsupported parameter group"),
        (lambda g: g[2].update(weight_scale_format="unknown"), "unsupported parameter group"),
        (lambda g: g[3]["required_activation_quantization"].update(rounding="other"), "unsupported parameter group"),
        (lambda g: g[4].update(fwd_output_dtype="bfloat16"), "unsupported fwd_output_dtype"),
    ]:
        bad = copy.deepcopy(quant)
        change(bad["model"]["parameter_groups"])
        put("hf_quant_config.json", bad)
        run(error)
    for change, error in [
        (lambda t: t.update(model_type="other"), "wrong text model_type"),
        (lambda t: t["loop_config"].update(is_varloop=True), "unsupported text topology"),
        (lambda t: t.update(scoring_func="softmax"), "unsupported text topology"),
        (lambda t: t["local_layer_ids"].append(0), "duplicate local_layer_ids"),
        (lambda t: t.update(hidden_size=-32), "hidden_size"),
    ]:
        bad = copy.deepcopy(config)
        change(bad["text_config"])
        put("config.json", bad)
        run(error)

    for eos in (-1, config["text_config"]["unpadded_vocab_size"], "3"):
        put("config.json", dict(config, eos_token_id=eos))
        run("invalid eos_token_id")

    put("config.json", config)
    put("hf_quant_config.json", quant)
    if (dir / "model.safetensors.index.json").exists():
        (dir / "model.safetensors.index.json").unlink()
    i8_tensors, ts = convert_tensors_to_int8_w32(tensors)
    write_shard(shard, i8_tensors)
    p = subprocess.run([program, dir, "int8"], capture_output=True, text=True)
    assert p.returncode == 0, (p.returncode, p.stderr)

    g_prefix = "model.llm.layers.0.attn.gate_attn"
    bad = i8_tensors.copy()
    del bad[g_prefix + ".int8_w32_scales"]
    write_shard(shard, bad)
    run("missing tensor: " + g_prefix + ".int8_w32_scales")

    bad = i8_tensors.copy()
    bad[g_prefix + ".weight"] = ("BF16", [8, 64])
    write_shard(shard, bad)
    run("unexpected tensor")

    bad = i8_tensors.copy()
    bad["model.llm.layers.0.attn.wr_du.int8_w32"] = ("I8", [6, 64])
    bad["model.llm.layers.0.attn.wr_du.int8_w32_scales"] = ("F16", [6, 2])
    write_shard(shard, bad)
    run("unexpected tensor")

    bad = i8_tensors.copy()
    bad[g_prefix + ".int8_w32_scales"] = ("F16", [8, 4])
    write_shard(shard, bad)
    run("wrong dtype or shape: " + g_prefix + ".int8_w32_scales")

    write_shard(shard, i8_tensors)
    put("quantization_config.json", {"quant_method": "modelopt", "tensor_storage": {}})
    run("tensor_storage missing int8_w32 module")
    bad_ts = copy.deepcopy(ts)
    bad_ts[g_prefix]["stored_tensors"][g_prefix + ".weight"] = {
        "shape": [8, 64], "n_bytes": 1024, "dtype": "torch.bfloat16"
    }
    put("quantization_config.json", {"quant_method": "modelopt", "tensor_storage": bad_ts})
    run("tensor_storage references missing tensor")
    (dir / "quantization_config.json").unlink()


def exl_bundle(directory, int8_w32=False):
    config, quant, tensors = checkpoint(gpu=True)
    cfg = config["text_config"]
    cfg.update(head_dim=128, swa_head_dim=128, intermediate_size=128, n_routed_experts=2, num_experts_per_tok=2)
    config["quantization_config"] = dict(quant_method="exl3", bits=4, head_bits=6,
                                         codebook="mul1", out_scales="always")
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "hf_quant_config.json").write_text(json.dumps(quant))
    dense, packed = {}, {}
    rng = random.Random(48)
    def projection(prefix, n, k, bits):
        packed[prefix + ".trellis"] = ("I16", [k//16, n//16, 16*bits], rng.randbytes(n*k*bits//8))
        for key, width in ((".suh", k), (".svh", n)):
            packed[prefix + key] = ("F16", [width], struct.pack("<e", .125) * width)
        packed[prefix + ".mul1"] = ("I32", [], struct.pack("<I", 0xdcd12d))
    for name, (dtype, shape) in tensors.items():
        if not name.startswith("model.llm."):
            continue
        if ".layers." in name:
            layer = int(name.split(".")[3])
            q, kv = (2, 1) if layer in cfg["local_layer_ids"] else (4, 2)
            k = cfg["hidden_size"]
            if ".mlp.experts." in name:
                if name.endswith("_weight"):
                    gu = name.endswith("w13_weight")
                    for e in range(cfg["n_routed_experts"]):
                        projection(name.rsplit(".", 1)[0] + f".{e}." + ("w13" if gu else "w2"),
                                   256, k if gu else 128, 4)
                continue
            if any(name.endswith(s + ".weight") for s in ("wq_du", "wk_dv", "wv_dv", "wo_ud")):
                n, cols = ((k, q*128) if "wo_ud" in name else
                           ((q if "wq_du" in name else kv)*128, k))
                projection(name[:-7], n, cols, 4)
                continue
            if "gate_attn.weight" in name:
                shape = [q*128, k]
            elif "q_l2_clip.scale" in name:
                shape = [q, 128]
            elif ".k_sconv." in name or ".v_sconv." in name:
                if name.endswith("static_w"):
                    shape = [4, kv*128]
                elif name.endswith(".weight"):
                    shape = [kv*128, 1, 4]
            elif ".mlp.gate." in name:
                shape = [2, *shape[1:]]
        elif name == "model.llm.unembed.weight":
            projection(name[:-7], 128, cfg["hidden_size"], 6)
            continue
        dense[name] = (dtype, shape)
    if int8_w32:
        dense, ts = convert_tensors_to_int8_w32(dense)
        (directory / "quantization_config.json").write_text(
            json.dumps({"quant_method": "exl3", "tensor_storage": ts})
        )
    write_shard(directory / "dense.safetensors", dense, gpu=True)
    with (directory / "packed.safetensors").open("wb") as f:
        offset = 0
        header = {}
        for n, (dtype, shape, data) in packed.items():
            header[n] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset+len(data)])
            offset += len(data)
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        f.write(struct.pack("<Q", len(raw)) + raw)
        for _, _, data in packed.values():
            f.write(data)
    index = dict.fromkeys(dense, "dense.safetensors") | dict.fromkeys(packed, "packed.safetensors")
    (directory / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))


if __name__ == "__main__":
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        directory = Path(tmp)
        if len(sys.argv) > 2 and sys.argv[2] == "exl3":
            exl_bundle(directory)
            subprocess.run([sys.argv[1], "exl3", directory], check=True)
            with TemporaryDirectory(dir=Path.cwd()) as tmp_i8:
                i8_dir = Path(tmp_i8)
                exl_bundle(i8_dir, int8_w32=True)
                subprocess.run([sys.argv[1], "exl3", i8_dir], check=True)
                dense_shard = i8_dir / "dense.safetensors"
                with dense_shard.open("r+b") as f:
                    size, = struct.unpack("<Q", f.read(8))
                    spec = json.loads(f.read(size))["model.llm.layers.0.attn.gate_attn.int8_w32_scales"]
                    f.seek(8 + size + spec["data_offsets"][0])
                    f.write(struct.pack("<H", 0xbc00))
                bad_s = subprocess.run([sys.argv[1], "exl3", i8_dir], capture_output=True, text=True)
                if bad_s.returncode != 1 or "invalid int8_w32 scale" not in bad_s.stderr:
                    raise AssertionError(f"負の int8_w32 scale を検出できません: {bad_s.stderr}")
            shard = directory / "packed.safetensors"
            with shard.open("r+b") as f:
                size, = struct.unpack("<Q", f.read(8))
                spec = json.loads(f.read(size))["model.llm.layers.12.mlp.experts.1.w2.mul1"]
                f.seek(8 + size + spec["data_offsets"][0])
                f.write(struct.pack("<I", 0x83dcd12d))
            bad = subprocess.run([sys.argv[1], "exl3", directory], capture_output=True, text=True)
            if bad.returncode != 1 or "wrong mul24 marker" not in bad.stderr:
                raise AssertionError(f"不正な expert codebook を検出できません: {bad.stderr}")
            raise SystemExit(0)
        if len(sys.argv) > 2 and sys.argv[2] == "gpu":
            config, quant, tensors = checkpoint(gpu=True)
            (directory / "config.json").write_text(json.dumps(config))
            (directory / "hf_quant_config.json").write_text(json.dumps(quant))
            write_shard(directory / "model.safetensors", tensors, gpu=True)
            subprocess.run([sys.argv[1], directory], check=True)
            if len(sys.argv) > 3:
                prompt = directory / "input_ids.txt"
                prompt.write_text("1 8 5\n")
                cli = subprocess.run([sys.argv[3], "inkling2", directory, prompt, "4", "64"],
                                     check=True, capture_output=True, text=True)
                print(cli.stdout, end="")
                ids = next(line for line in cli.stdout.splitlines() if line.startswith("GENERATED_IDS="))
                tokens = list(map(int, ids.partition("=")[2].split(",")))
                if len(tokens) != 4 or any(x < 0 or x >= config["text_config"]["unpadded_vocab_size"] for x in tokens):
                    raise ValueError("invalid generated tokens")
                (directory / "config.json").write_text(json.dumps(dict(config, eos_token_id=tokens[0])))
                eos = subprocess.run([sys.argv[3], "inkling2", directory, prompt, "4", "64"],
                                     check=True, capture_output=True, text=True)
                if f"GENERATED_IDS={tokens[0]}\nGENERATED_TOKENS=1\n" != eos.stdout:
                    raise ValueError("generation did not stop at EOS")
            if len(sys.argv) > 4:
                corpus = directory / "corpus.txt"
                corpus.write_text("1 8 5 12 2 10 0\n")
                common = ["--model-dir", directory, "--tokens-file", corpus, "--arena-gib", "0.0625"]

                def bench(mode, *options, path="fast"):
                    return subprocess.check_output([sys.argv[4], mode, *common, *options], text=True,
                                                   env=dict(os.environ, SHELF_INKLING2_EXPERTS=path))

                if "PP_TOKENS=3" not in bench("pp", "--prompt-tokens", "3", "--runs", "1"):
                    raise ValueError("Inkling prefill bench did not run")
                if "TG_TOKENS=3" not in bench("tg", "--context", "3", "--tokens", "3"):
                    raise ValueError("Inkling decode bench did not run")
                baseline, candidate = [directory / name for name in ("baseline.quality", "candidate.quality")]
                opts = ("--context", "2", "--positions", "3")
                bench("quality", *opts, "--dump", baseline, path="reference")
                result = bench("quality", *opts, "--dump", candidate, "--compare", baseline)
                if ("QUALITY_TOP1_AGREEMENT=1\n" not in result or "QUALITY_KL_MEAN=0\n" not in result or
                        baseline.read_bytes() != candidate.read_bytes()):
                    raise ValueError("Inkling quality bench differs between expert paths")
            i8_tensors, _ = convert_tensors_to_int8_w32(tensors)
            write_shard(directory / "model.safetensors", i8_tensors, gpu=True)
            subprocess.run([sys.argv[1], directory], check=True)
            raise SystemExit(0)
        exercise(directory, sys.argv[1])
