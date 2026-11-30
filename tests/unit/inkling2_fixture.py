import copy
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def checkpoint():
    local = [i for i in range(24) if i % 6 != 5]
    text = dict(model_type="inkling2_loop_text", num_hidden_layers=24, hidden_size=64,
                vocab_size=17, intermediate_size=32, n_routed_experts=3, num_experts_per_tok=2,
                n_shared_experts=0, q_bias=False, o_bias=False, use_gate_bias=True,
                use_value_norm_no_gamma=True, unpadded_vocab_size=16, model_max_length=1024,
                log_scaling_n_floor=128, log_scaling_alpha=0.1, qk_l2_clip_threshold=22.6274,
                rel_l2_clip_threshold=8, final_logit_softcapping=30, mlp_gate_softcap=4,
                mlp_up_softcap=25, route_scale=8,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=4,
                sconv_kernel_size=4, d_rel=3, rel_extent=16, sliding_window_size=16,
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
        add(name + ".weight", [17, 64])
    for name in ("norm", "embed_norm"):
        add(name + ".weight", [64])
    for name in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
        add(name, [24, 64], "float32")
    add("attn_res.output_query", [64], "float32")
    for i in range(24):
        p = f"layers.{i}."
        full = i not in local
        if i:
            add(f"attn_res.attn_queries.{i-1}", [3, 64] if full else [64], "float32")
        add(f"attn_res.mlp_queries.{i}", [64], "float32")
        q, kv, dim = (4, 16, 8) if full else (2, 4, 4)
        for key, shape in {
            "attn.attn_sink_proj.weight": [q, 64], "attn.gate_attn.weight": [q * dim, 64],
            "attn.wq_du.weight": [q * dim, 64], "attn.wo_ud.weight": [64, q * dim],
            "attn.wr_du.weight": [q * 3, 64], "attn.wk_dv.weight": [kv, 64],
            "attn.wv_dv.weight": [kv, 64], "attn.q_l2_clip.scale": [q, dim],
            "attn.rel_l2_clip.scale": [q, 3], "attn.rel_logits_proj.proj": [3, 16],
            "attn_sconv.weight": [64, 1, 4], "mlp_sconv.weight": [64, 1, 4],
            "mlp_norm.weight": [64], "mlp.gate.weight": [3, 64],
        }.items():
            add(p + key, shape)
        for key in (("q_input_norm", "k_input_norm", "v_input_norm") if full else ("attn_norm",)):
            add(p + key + ".weight", [64])
        for stream in ("k", "v"):
            conv = p + f"attn.{stream}_sconv."
            if full:
                add(conv + "static_w", [4, 16])
                add(conv + "weight_proj", [8, 64])
            else:
                add(conv + "weight", [4, 1, 4])
        add(p + "mlp.gate.bias", [3], "float32")
        if 6 <= i < 18:
            for s in ("attn", "k", "v", "mlp"):
                for weight, shape in (("down", [64, 128]), ("gain", [64, 64]), ("forget", [64, 64])):
                    add(p + f"controllers.{s}.{weight}_weight", shape)
        for part, k in (("w13", 64), ("w2", 32)):
            nv = i < 20
            name = add(p + f"mlp.experts.{part}_weight", [3, 64, k // 2 if nv else k],
                       "nvfp4" if nv else "mxfp8")
            tensors[name + "_scale"] = ("F8_E4M3" if nv else "U8", [3, 64, k // (16 if nv else 32)])
            if nv:
                tensors[name + "_amax"] = ("F32", [3])
                tensors[name + "_outer_scale_denominator"] = ("F32", [1])
    for name in ("model.visual.patch.weight", "model.vision.norm.weight", "mtp.mask_embed"):
        groups["bfloat16"]["tensors"].append(name)
        tensors[name] = ("BF16", [1])
    head = "model.llm.unembed.weight"
    groups["bfloat16"]["tensors"].remove(head)
    groups["head"] = dict(groups["bfloat16"], tensors=[head], fwd_output_dtype="float32")
    return config, dict(quant_method="inkling2", model=dict(parameter_groups=list(groups.values()))), tensors


def write_shard(path, tensors):
    header = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        end = offset + math.prod(shape) * dict(BF16=2, F32=4, U8=1, F8_E4M3=1)[dtype]
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw)
        payload = out.tell()
        out.write(b"\x5a" * offset)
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
        (lambda t: t["local_layer_ids"].append(0), "duplicate local_layer_ids"),
        (lambda t: t.update(hidden_size=-32), "hidden_size"),
    ]:
        bad = copy.deepcopy(config)
        change(bad["text_config"])
        put("config.json", bad)
        run(error)


if __name__ == "__main__":
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        exercise(Path(tmp), sys.argv[1])
