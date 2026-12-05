import argparse
from collections import Counter
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

QUANT = Path(__file__).resolve().parent
EXT = QUANT / "exl3_int8"
for path in (EXT, QUANT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from embed_int8_w32 import (
    _update_quantization_config_json,
    is_inkling2_int8_key,
    quantize_bf16_to_int8_w32_host,
    strip_weight_suffix,
    validate_int8_w32_pair,
)
from inkling2_calibration import QKVO, ROOT, expert_weight, layer, mix, norm, swiglu
from validate_exl3 import validate


def corpus(model, rows, cols):
    path = Path(__file__).parent / "exl3_int8/exllamav3/conversion/calibration_data.py"
    spec = importlib.util.spec_from_file_location("calibration_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    class Adapter:
        actual_vocab_size = tok.get_vocab_size()

        def encode(self, text, add_bos=False, add_eos=False):
            ids = tok.encode(text, add_special_tokens=False).ids
            if add_bos:
                ids.insert(0, tok.token_to_id("<|begin_of_text|>"))
            if add_eos:
                ids.append(tok.token_to_id("<|content_model_end_sampling|>"))
            return torch.tensor([ids], dtype=torch.long)
    result = torch.cat(mod.get_default_calibration(dict(cal_rows=rows, cal_cols=cols), Adapter()))
    if result.shape != (rows, cols):
        raise ValueError("校正データの形状が一致しません")
    return result


def capture(tensors, cfg, ids, work, device):
    def tensor(name):
        return tensors.get_tensor(ROOT + name).to(device)
    stack = [norm(tensor("embed.weight")[ids], tensor("embed_norm.weight")).float()]
    bank = prelude = None
    visits = Counter()
    for i in [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]:
        p = visits[i]
        if i == 6:
            if p == 0:
                prelude = list(stack)
            else:
                bank, stack = stack[len(prelude):], list(prelude)
                if len(bank) != 2:
                    raise ValueError("Core の残差ブロック数が不正です")
        prefix = ROOT + f"layers.{i}."
        w = {n[len(prefix):]: tensors.get_tensor(n).to(device) for n in tensors.keys()
             if n.startswith(prefix) and ".mlp.experts." not in n}
        queries = {"mlp": tensor(f"attn_res.mlp_queries.{i}")}
        if i:
            queries["attn"] = tensor(f"attn_res.attn_queries.{i-1}").reshape(-1, cfg["hidden_size"])
        if p:
            j = 2 * (i - 6)
            am, kv = (tensor("middle_cycle_cross_pass_" + key)[j:j+2] for key in ("queries", "kv_queries"))
            queries["cross"] = (am[0], kv[0], kv[1], am[1])
        data = layer(tensors, w, stack, bank if p else None, cfg, i, queries, device)
        save_file({n: x.cpu().contiguous().clone() for n, x in data.items()}, str(work / f"{i}-{p}.st"))
        visits[i] += 1
        print(f"校正 層 {i} パス {p + 1}", flush=True)
    head = norm(mix(stack, tensor("attn_res.output_query")), tensor("norm.weight")).flatten(0, 1)
    return visits, head


def hessian(k, samples, device, name):
    H = torch.zeros((k, k), device=device)
    count = 0
    for x in samples:
        x = x.to(device=device, dtype=torch.float32)
        H.addmm_(x.T, x)
        count += len(x)
    if not count or not torch.isfinite(H).all() or not H.diag().mean() > 1e-20:
        raise ValueError(f"有効な実活性がありません: {name}")
    return dict(H=H, count=count, first_key=name, finalized=False)


def parts(name, args, out):
    if args["q_fallback"] or set(out) != {"suh", "svh", "trellis", "mul1"} or out["mul1"].item() != 0xDCD12D:
        raise ValueError(f"校正または codebook が不正です: {name}")
    if not all(torch.isfinite(out[key]).all() for key in ("suh", "svh")):
        raise ValueError(f"scale に非有限値があります: {name}")
    return {name + "." + key: value.cpu().contiguous() for key, value in out.items()}


def packed(weight, samples, bits, name):
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    H = hessian(weight.size(1), samples, weight.device, name)
    n = (-weight.size(0)) % 128
    w = torch.nn.functional.pad(weight, (0, 0, 0, n)).T.contiguous().float()
    args = dict(K=bits, devices=[weight.device], mul1=True, apply_out_scales=True, seed=0)
    _, _, out = quantize_exl3(w, H, args, False)
    return parts(name, args, out)


def coverage(visits, batches, experts):
    bounds = {}
    missing = set()
    for i, passes in visits.items():
        counts = torch.zeros(experts, dtype=torch.int64)
        for batch in batches:
            for p in range(passes):
                with safe_open(batch / f"{i}-{p}.st", framework="pt") as tr:
                    counts += tr.get_tensor("ids").flatten().bincount(minlength=experts)
        missing.update((i, e) for e in torch.where(counts == 0)[0].tolist())
        bounds[i] = [int(counts.min()), int(counts.max())]
    return bounds, missing


def convert(tensors, config, visits, head, batches, output, device, aux_quant="int8_w32"):
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch
    index = {}
    fallback = {}
    def write(name, values):
        save_file(values, str(output / name))
        index.update(dict.fromkeys(values, name))
    for i, passes in visits.items():
        prefix = ROOT + f"layers.{i}."
        result = {}
        with ExitStack() as files:
            traces = [files.enter_context(safe_open(batch / f"{i}-{p}.st", framework="pt"))
                      for batch in batches for p in range(passes)]
            for key in QKVO:
                name = prefix + "attn." + key
                result.update(packed(tensors.get_tensor(name + ".weight").to(device),
                                     (tr.get_tensor(key) for tr in traces), 4, name))
            routes = [tr.get_tensor("ids") for tr in traces]
            for src in ("w13", "w2"):
                for begin in range(0, config["n_routed_experts"], 8):
                    weights, hdata, names, args = [], [], [], []
                    for e in range(begin, min(begin + 8, config["n_routed_experts"])):
                        name = prefix + f"mlp.experts.{e}.{src}"
                        weight = expert_weight(tensors, prefix + "mlp.experts." + src + "_weight", e, device)
                        names.append(name)
                        samples = []
                        for tr, ids in zip(traces, routes):
                            row, slot = torch.where(ids == e)
                            samples.append(tr.get_tensor("x")[row] if src == "w13" else
                                           tr.get_tensor("active")[row, slot])
                        if not any(len(x) for x in samples):
                            samples = [tr.get_tensor("x")[::16].to(device) for tr in traces]
                            if src == "w2":
                                gu = expert_weight(tensors, prefix + "mlp.experts.w13_weight", e, device)
                                samples = [swiglu(torch.nn.functional.linear(x, gu), config, 1.) for x in samples]
                            item = fallback.setdefault((i, e), dict(layer=i, expert=e, routed_samples=0))
                            item[src] = dict(samples=sum(map(len, samples)), method=(
                                "layer_input_stride16" if src == "w13" else "expert_swiglu_stride16_route1"))
                        hdata.append(hessian(weight.size(1), samples, device, name))
                        weights.append(weight.T.contiguous())
                        args.append(dict(K=4, devices=[device], mul1=True, apply_out_scales=True, seed=0))
                    encoded = quantize_exl3_batch(weights, hdata, args)
                    for name, qa, (_, out) in zip(names, args, encoded):
                        result.update(parts(name, qa, out))
        write(f"layer-{i:02}.safetensors", result)
        print(f"量子化 層 {i}", flush=True)
    write("head.safetensors", packed(tensors.get_tensor(ROOT + "unembed.weight").to(device),
                                      [head], 6, ROOT + "unembed"))
    keep = {}
    converted_summary = []
    for n in tensors.keys():
        if not (n.startswith(ROOT) and ".mlp.experts." not in n and n != ROOT + "unembed.weight"
                and not any(n.endswith(f".attn.{key}.weight") for key in QKVO)):
            continue
        t = tensors.get_tensor(n)
        if aux_quant == "int8_w32" and is_inkling2_int8_key(n):
            prefix = strip_weight_suffix(n)
            codes, scales = quantize_bf16_to_int8_w32_host(t)
            validate_int8_w32_pair(codes, scales, prefix)
            keep[f"{prefix}.int8_w32"] = codes
            keep[f"{prefix}.int8_w32_scales"] = scales
            converted_summary.append({
                "prefix": prefix,
                "shard": "other.safetensors",
                "shape": [int(t.shape[0]), int(t.shape[1])],
            })
        else:
            keep[n] = t
    write("other.safetensors", keep)
    if converted_summary:
        qc_bytes = _update_quantization_config_json(
            None,
            converted_summary,
            [("other.safetensors", keep, None)],
            seed_obj={"quant_method": "exl3"},
        )
        (output / "quantization_config.json").write_bytes(qc_bytes)
    (output / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}, indent=2))
    return list(fallback.values())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for arg in ("model", "output", "work"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--cols", type=int, default=256)
    parser.add_argument("--aux-quant", choices=("int8_w32", "bf16"), default="int8_w32",
                        help="attn.gate_attn と controllers の保存形式 (既定: int8_w32)")
    args = parser.parse_args()
    if args.rows < 7 or args.cols < 1 or args.output.exists():
        parser.error("rows は 7 以上、cols は正数、出力先は新規にしてください")
    from exllamav3.ext import exllamav3_ext
    if exllamav3_ext.exl3_mul1_multiplier() != 0xDCD12D:
        raise ValueError("mul24 拡張が必要です")
    cfg = json.loads((args.model / "config.json").read_text())
    text = cfg["text_config"]
    if cfg["model_type"] != "inkling2_loop" or text["loop_config"] != {
            "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": False}:
        raise ValueError("未対応のループ構造です")
    device = torch.device("cuda:0")
    os.environ["SHELF_QUANTIZE_SEED"] = "0"
    start = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    args.work.mkdir(exist_ok=True, parents=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.work) as work, tempfile.TemporaryDirectory(dir=args.output.parent) as stage:
        work, out = Path(work), Path(stage) / "bundle"
        out.mkdir()
        with safe_open(args.model / "model-00001-of-00001.safetensors", framework="pt") as tensors:
            batches, heads = [], []
            for j, ids in enumerate(corpus(args.model, args.rows, args.cols).split(16)):
                batch = work / str(j)
                batch.mkdir()
                visits, head = capture(tensors, text, ids.to(device), batch, device)
                batches.append(batch)
                heads.append(head.cpu())
            bounds, missing = coverage(visits, batches, text["n_routed_experts"])
            extra = []
            if missing:
                long_rows = corpus(args.model, 128, 1024)
                for offset in (0, 48, 96, 120, 16, 64, 112, 24, 32, 40, 56, 72, 80, 88, 104, 8):
                    batch = work / f"long-{offset}"
                    batch.mkdir()
                    _, head = capture(tensors, text, long_rows[offset:offset+8].to(device), batch, device)
                    new_bounds, remaining = coverage(visits, batches + [batch], text["n_routed_experts"])
                    if remaining == missing:
                        shutil.rmtree(batch)
                        continue
                    bounds, missing = new_bounds, remaining
                    batches.append(batch)
                    heads.append(head.cpu())
                    extra.append(offset)
                    if not missing:
                        break
            fallback = convert(tensors, text, visits, torch.cat(heads), batches, out, device,
                               aux_quant=args.aux_quant)
            if {(item["layer"], item["expert"]) for item in fallback} != missing:
                raise ValueError("代替 Hessian と未訪問 expert の一覧が一致しません")
        for item in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                     "chat_template.jinja", "hf_quant_config.json"):
            shutil.copyfile(args.model / item, out / item)
        cal = dict(rows=args.rows, cols=args.cols, extra_rows=8, extra_cols=1024, extra_offsets=extra)
        cfg["quantization_config"] = dict(quant_method="exl3", codebook="mul1", bits=4.0, head_bits=6,
                                          out_scales="always", calibration=cal)
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        prefixes = validate(out)
        report = dict(prefixes=prefixes, mul1_marker="0x00DCD12D", has_mcg_or_s0=False,
                      aux_quant=args.aux_quant,
                      quantization_config=cfg["quantization_config"], visits=dict(visits),
                      routed_samples_min_max=bounds, fallback=fallback, gpu=torch.cuda.get_device_name(device),
                      torch=torch.__version__, seconds=time.monotonic()-start)
        (out / "quantize_report.json").write_text(json.dumps(report, indent=2))
        out.rename(args.output)


if __name__ == "__main__":
    main()
