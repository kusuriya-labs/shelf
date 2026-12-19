from ..model import Config, Model
import os, json
import tempfile


def _atomic_write_json(path, payload):
    path = os.fspath(path)
    directory = os.path.dirname(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=4))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def update_config(
    config_dict: dict
):
    """
    Make necessary updates to config.json
    """
    if "tied_word_embeddings" in config_dict:
        config_dict["tied_word_embeddings"] = True


def create_quantization_config_json(
    model_dir: str, side_models=(), load_method: str | None = None
):
    # Create model instance without loading
    if load_method is None:
        config = Config.from_directory(model_dir)
    else:
        config = Config.from_directory(model_dir, load_method = load_method)
    model = Model.from_config(config)

    keys = dict.fromkeys(module.key for module in model if not module.modules)
    for side in side_models:
        keys.update(dict.fromkeys(m.key for block in side.modules for m in block if not m.modules))
    linear_keys = {
        name.removesuffix(".trellis") for name in config.stc.tensor_file_map
        if name.endswith(".trellis") and config.stc.has_tensor_group(
            name.removesuffix(".trellis"), [["su", "suh"], ["sv", "svh"]]
        )
    }
    keys.update(dict.fromkeys(sorted(linear_keys)))
    storage_dict = {}
    for key in keys:
        stored = config.stc.list_tensors(key, only_serializable=True)
        entry = {"stored_tensors": stored}
        if key in linear_keys:
            trellis = stored[f"{key}.trellis"]
            shape = trellis["shape"]
            entry["quant_format"] = "exl3"
            if len(shape) == 3:
                entry["bits_per_weight"] = shape[-1] / 16
            else:
                k = stored[f"{key}.suh"]["shape"][0]
                n = stored[f"{key}.svh"]["shape"][0]
                entry["bits_per_weight"] = trellis["n_bytes"] * 8 / (k * n)
            for suffix in ("mul1", "mcg"):
                if f"{key}.{suffix}" in stored:
                    mult = config.stc.get_tensor(f"{key}.{suffix}", no_defer=True)
                    entry[f"{suffix}_multiplier"] = int(mult.item()) & 0xffffffff
        storage_dict[key] = entry
    config.stc.close()

    # Grab quantization_config from config.json
    with open(os.path.join(model_dir, "config.json"), "r") as f:
        config_dict = json.load(f)
        assert "quantization_config" in config_dict, f"{model_dir} does not appear to be a quantized model"
        quantization_config = config_dict["quantization_config"]

    # Update config with storage data
    quantization_config["tensor_storage"] = storage_dict

    # Write
    _atomic_write_json(os.path.join(model_dir, "quantization_config.json"), quantization_config)
