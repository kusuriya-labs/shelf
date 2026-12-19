import os
import shutil
import json
import tempfile
from pathlib import Path
import torch
from ..loader.safetensors import SafetensorsCollection
from ..version import __version__
from ..loader.safetensors_alt import save_file
from ..util.memory import free_mem
from ..modules import Module, Linear
from .quant_config import update_config, create_quantization_config_json

def tsize(t):
    return t.nelement() * t.element_size()

def dsize(d):
    size = 0
    for _, v in d.items(): size += tsize(v)
    return size


def _atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    fd, temporary = tempfile.mkstemp(prefix = f".{path.name}.", suffix = ".tmp", dir = str(path.parent))
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        writer(str(temporary_path))
        with temporary_path.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(temporary_path, path)
        directory_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _cleanup_stale_shards(out_dir, expected_shards, num_files):
    root = Path(out_dir)
    for path in root.glob("model*.safetensors"):
        if path.name in expected_shards:
            continue
        if path.is_symlink():
            raise ValueError(f"旧シャードにシンボリックリンクは使用できません: {path}")
        path.unlink()
    if num_files == 1:
        index = root / "model.safetensors.index.json"
        if index.is_symlink():
            raise ValueError(f"旧索引にシンボリックリンクは使用できません: {index}")
        index.unlink(missing_ok = True)


def compile_model(args, model, config, tokenizer, mtp_model = None, vision_model = None):

    in_dir = args["in_dir"]
    out_dir = args["out_dir"]
    if args.get("model_stc"):
        qtensors_stc = config.stc
    else:
        work_dir = args["work_dir"]
        qtensors_dir = os.path.join(work_dir, "qtensors")
        qtensors_stc = SafetensorsCollection(
            qtensors_dir,
            load_method = getattr(config.stc, "load_method", None),
            tensor_name_fixes = config.get_tensor_name_fixes(),
        )

    # Prepare output directory
    if not os.path.exists(out_dir):
        print(f" -- Creating directory {out_dir}")
        os.makedirs(out_dir)
    else:
        print(f" -- Writing into {out_dir}")
        if len(os.listdir(out_dir)) != 0:
            print(f" !! Warning, output directory is not empty")

    # Allocate shards
    total_size = 0
    max_shard_bytes = args["shard_size"] * 1024**2
    out_map = []
    out_map.append([])
    current_shard_size = 0
    modules = model.modules
    if mtp_model:
        modules = modules + mtp_model.modules
    if vision_model:
        modules = modules + vision_model.modules
    walked_modules = modules
    for module in modules:
        sizes = module.get_compile_sizes(qtensors_stc)
        if len(sizes) == 0:
            continue
        size = sum(sizes)
        if size > max_shard_bytes:
            print(f" !! Warning, unable to fit module {module.key} in single shard of {args['shard_size']} MB")
        if current_shard_size + size > max_shard_bytes and current_shard_size > 0:
            current_shard_size = 0
            out_map.append([])
        current_shard_size += size
        total_size += size
        out_map[-1].append(module)

    # Additional tensors. Skip any that the walked modules already emit: a tensor under a walked
    # module's key prefix and present in the compiled qtensors is copied through by that module,
    # and .weight/.bias belonging to a walked Linear are superseded by its EXL3 tensors. Presence
    # in a qtensors file alone is NOT enough: modules collect output tensors by key prefix, so a
    # tensor saved outside its module's prefix (e.g. the DFlash fc norm) still relies on the
    # extras fallback
    covered_linears = set()
    module_prefixes = []
    for module in walked_modules:
        module_prefixes.append(module.key + ".")
        for m in module:
            if isinstance(m, Linear):
                covered_linears.add(m.key + ".weight")
                covered_linears.add(m.key + ".bias")

    def under_module_prefix(key):
        return any(key.startswith(p) for p in module_prefixes)

    extra_tensors = {}
    for _, cls in config.model_classes.items():
        extra_tensors.update(cls.get_additional_compiled_tensors(config))
    skipped = 0
    for key in list(extra_tensors.keys()):
        produced = (
            not args.get("model_stc")
            and under_module_prefix(key)
            and qtensors_stc.has_tensor(key)
        )
        if produced or key in covered_linears:
            del extra_tensors[key]
            skipped += 1
    if skipped:
        print(f" -- Skipping {skipped} source tensor(s) already covered by compiled modules")
    for key, data in extra_tensors.items():
        size = data["n_bytes"]
        if size > max_shard_bytes:
            print(f" !! Warning, unable to fit tensor {key} in single shard of {args['shard_size']} MB")
        if current_shard_size + size > max_shard_bytes and current_shard_size > 0:
            current_shard_size = 0
            out_map.append([])
        current_shard_size += size
        total_size += size
        out_map[-1].append(key)

    # Write model tensors
    map_dict = {}
    remaining = {}
    keep_for_resume = args.get("reuse_exl3") and not args.get("no_checkpoint")
    if args.get("low_disk") and not args.get("model_stc") and not keep_for_resume:
        for key, filename in qtensors_stc.tensor_file_map.items():
            remaining.setdefault(filename, set()).add(key)
    total_size = 0
    num_files = len(out_map)
    for file_idx, modules in enumerate(out_map):
        filename = (
            "model.safetensors" if num_files == 1 else
            f"model-{file_idx+1:05}-of-{num_files:05}.safetensors"
        )
        print(f" -- Writing {filename}")
        file_dict = {}
        for m in modules:
            if isinstance(m, Module):
                tensors = m.get_compile_tensors(qtensors_stc)
                tensors = {k: v.contiguous() for k, v in tensors.items()}
                qtensors_stc.close()
            elif isinstance(m, str):
                tensor = config.stc.get_tensor(m, allow_bf16 = True)
                tensors = {m: tensor.contiguous()}
            file_dict.update(tensors)
        if args.get("inline_normalize_gdn"):
            for name, tensor in file_dict.items():
                if tensor.dtype == torch.float32 and name.endswith((".linear_attn.norm.weight", ".linear_attn.A_log")):
                    file_dict[name] = tensor.to(torch.bfloat16)
        total_size += dsize(file_dict)
        for name in file_dict.keys():
            map_dict[name] = filename
        _atomic_write(
            os.path.join(out_dir, filename), lambda temporary: save_file(file_dict, temporary)
        )
        if remaining:
            for name in file_dict:
                source = qtensors_stc.tensor_file_map.get(name)
                if source in remaining:
                    remaining[source].discard(name)
            for source in [path for path, keys in remaining.items() if not keys]:
                qtensors_stc.release_file(source)
                os.unlink(source)
                del remaining[source]
        del file_dict
        free_mem()

    # Every tensor the quantizer produced must have reached the shards: a module whose compile
    # collection misses its own outputs (e.g. a submodule-owned tensor outside the parent's key
    # prefix) would otherwise ship a silently incomplete model
    if not args.get("model_stc"):
        dropped = sorted(k for k in qtensors_stc.tensor_file_map
                         if k != "__metadata__" and k not in map_dict)
        if dropped:
            print(f" !! {len(dropped)} quantized tensor(s) were not collected by any module:")
            for k in dropped[:10]:
                print(f"     - {k}")
            if len(dropped) > 10:
                print(f"     - (+ {len(dropped) - 10} more)")
            raise RuntimeError("Compile dropped quantized tensors, output model is incomplete (see above)")

    # Copy non-tensor files
    from ..model.decision import package_decision_weights
    package_decision_weights(in_dir, out_dir, tokenizer)
    print(f" -- Copying non-tensor files from {in_dir}")
    filtered_files = []
    ignored_files = []
    for f in os.listdir(in_dir):
        if not os.path.isfile(os.path.join(in_dir, f)):
            continue
        if f.endswith(".safetensors"):
            continue
        if f == "config.json":
            continue
        if f in ("model.safetensors.index.json", "consolidated.safetensors.index.json", "SHA256SUMS"):
            continue
        if any(f.endswith(x) for x in [".bin", ".ckpt", ".pth", ".pt"]):
            ignored_files.append(f)
            continue
        filtered_files.append(f)
    for f in filtered_files:
        print(f"     - {f}")
        source_file_path = os.path.join(in_dir, f)
        target_file_path = os.path.join(out_dir, f)
        shutil.copy(source_file_path, target_file_path)
    compat_dir = os.path.join(in_dir, "tokenizer-compat")
    if os.path.isdir(compat_dir):
        shutil.copytree(compat_dir, os.path.join(out_dir, "tokenizer-compat"), dirs_exist_ok = True)
        compat_tok = os.path.join(compat_dir, "tokenizer.json")
        root_tok = os.path.join(out_dir, "tokenizer.json")
        if os.path.isfile(compat_tok) and not os.path.exists(root_tok):
            shutil.copy(compat_tok, root_tok)
    if ignored_files:
        print(f" !! Warning, the following file(s) will not be included in output model:")
        for f in ignored_files[:10]:
            print(f"     - {f}")
        if len(ignored_files) > 10:
            print(f"     - (+ {len(ignored_files) - 10} more)")

    if args.get("adapter_dir"):
        config.stc.weight_adapter.copy_tokenizer_files(out_dir)

    # Write new model.safetensors.index.json maybe
    if num_files > 1:
        print(f" -- Writing model.safetensors.index.json")
        safetensors_index = {
            "metadata": {
                "total_size": total_size,
            },
            "weight_map": map_dict
        }
        _atomic_write(
            os.path.join(out_dir, "model.safetensors.index.json"),
            lambda temporary: Path(temporary).write_text(json.dumps(safetensors_index, indent = 4)),
        )

    # Update and write config.json
    print(f" -- Writing config.json")
    in_config_path = os.path.join(in_dir, "config.json")
    if os.path.isfile(in_config_path):
        with open(in_config_path, "r", encoding = "utf-8") as f:
            config_dict = json.load(f)
    elif hasattr(config, "to_hf_config_dict"):
        config_dict = config.to_hf_config_dict()
    else:
        raise FileNotFoundError(f"config.json not found in {in_dir}")

    if config_dict.get("model_type") == "mistral5" and hasattr(config, "params_dict"):
        config_dict["mistral5_params"] = config.params_dict

    qcfg = {
        "quant_method": "exl3",
        "version": __version__,
        "bits": args["final_bits"],
        "head_bits": args["head_bits"],
    }
    if "cal_rows" in args:
        qcfg.update({
            "calibration": {
                "rows": args["cal_rows"],
                "cols": args["cal_cols"],
            }
        })
    if "apply_out_scales" in args:
        qcfg.update({
            "out_scales": {True: "always", False: "never", None: "auto"}[args["apply_out_scales"]]
        })
    if "codebook" in args:
        qcfg.update({
            "codebook": args["codebook"]
        })
    # Round 2 of the W8A8 prefill work: loaders use this flag to know that
    # per-tensor s0 grid steps are stored and that MoE gate/up experts share
    # one hidden-side input vector per layer. Old models lack the flag (and
    # the s0 tensors) and load exactly as before.
    if args.get("int8_grid") or args.get("share_input_su"):
        qcfg.update({
            "exl3_int8_format": {
                "int8_grid": bool(args.get("int8_grid")),
                "shared_input_rotation": bool(args.get("share_input_su")),
            }
        })

    if "quantization_config" in config_dict:
        orig_qcfg = config_dict["quantization_config"].copy()
        if orig_qcfg.get("quant_method") == "exl3":
            qcfg = orig_qcfg
            qcfg.update({
                "bits": args["final_bits"],
                "head_bits": args["head_bits"],
            })
            if "codebook" in args:
                qcfg.update({
                    "codebook": args["codebook"]
                })
        else:
            qcfg.update({
                "original_quantization_config": orig_qcfg
            })

    if vision_model and args.get("vision_bits", 16) != 16:
        qcfg["vision_bits"] = args["vision_bits"]

    if mtp_model:
        qcfg["mtp_bits"] = args["mtp_bits"]

    if args.get("adapter"):
        qcfg["adapter"] = args["adapter"]

    update_config(config_dict)
    config_dict["quantization_config"] = qcfg
    _atomic_write(
        os.path.join(out_dir, "config.json"),
        lambda temporary: Path(temporary).write_text(json.dumps(config_dict, indent = 4)),
    )
    if num_files == 1:
        index = Path(out_dir) / "model.safetensors.index.json"
        if index.is_symlink():
            raise ValueError(f"旧索引にシンボリックリンクは使用できません: {index}")
        index.unlink(missing_ok = True)

    # Add extra metadata to quant_config
    print(f" -- Creating quantization_config.json")
    create_quantization_config_json(
        out_dir,
        [side for side in (mtp_model, vision_model) if side],
        load_method = getattr(config.stc, "load_method", None),
    )
    _cleanup_stale_shards(out_dir, set(map_dict.values()), num_files)

    print(f" -- Finished compiling model to {out_dir}")
