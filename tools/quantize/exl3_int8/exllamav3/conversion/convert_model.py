import argparse
import hashlib
import math
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, nullcontext
from quant_devices import resolve_devices
import torch
import time
import sys
from .. import Config, Model, Tokenizer
from ..modules import Linear
from ..modules.block_sparse_mlp_routing import pool_sparse_down_hessians
from ..modules.linear import convert_exl3_group
from ..modules.quant.exl3_lib.quantize import auto_split, get_temp_buffers
from ..modules.quant import LinearFP16, LinearEXL3
from ..util.device_copy import to_device
from ..util.progress import ProgressBar
from ..util.memory import free_mem, malloc_trim
from ..util import Timer, human_time
from ..util.tensor import save_tensor_image
from ..util.measures import cosine_error, sqnr
from .calibration_data import PACK_MODES, get_calibration_bundle, get_default_calibration, get_file_calibration
from .compile import compile_model, dsize
from .allocation import QTarget, allocate_expert_rates, allocate_sensitivity_rates, create_q_strategy, create_q_strategy_from_recipe, print_strategy
from .sensitivity_alloc import load_sensitivity_file
from ..modules.quant.exl3_lib.twosided import TWOSIDED_TARGET_MODES, load_h_out_for_linears
from ..loader.safetensors_alt import save_file, safe_open
import os, shutil
import json
from .low_disk import atomic_write as _atomic_write
import threading
from pathlib import Path
from collections import Counter, deque
import re

col_default = "\u001b[0m"
col_red = "\u001b[31;1m"

torch.set_printoptions(precision = 5, sci_mode = False, linewidth = 200)


def monkeypatch_triton_autotuner_thread_safety():
    try:
        from triton.runtime.autotuner import Autotuner
    except ImportError:
        return
    if getattr(Autotuner.run, "_exl3_device_cache", False):
        return
    run = Autotuner.run

    def guarded_run(tuner, *args, **kwargs):
        lock = tuner.__dict__.setdefault("_exl3_run_lock", threading.RLock())
        with lock:
            caches = tuner.__dict__.setdefault("_exl3_caches", {})
            tuner.cache = caches.setdefault(torch.cuda.current_device(), {})
            return run(tuner, *args, **kwargs)

    guarded_run._exl3_device_cache = True
    Autotuner.run = guarded_run


parser = argparse.ArgumentParser(allow_abbrev = False)
parser.add_argument("-i", "--in_dir", type = str, default = None, help = "Input (model) directory")
parser.add_argument("-w", "--work_dir", type = str, default = None, help = "Working directory")
parser.add_argument("-o", "--out_dir", type = str, default = None, help = "Output directory")
parser.add_argument("-ss", "--shard_size", type = int, help = "Max shard size in MB, default: 8192")
parser.add_argument("-b", "--bits", type = float, help = "Bits per weight")
parser.add_argument("--seed", type = int, default = None, help = "Seed for deterministic rotation signs")
parser.add_argument("--projection-bpw", default=None)
parser.add_argument("--sigma-reg", type=float, choices=(0.01, 0.025), default=None)
parser.add_argument("--expert-heat", default=None)
parser.add_argument("--heat-alloc", action="store_true", default=None)
parser.add_argument("--sensitivity-file", type=str, default=None, help="Per-tensor/per-expert sensitivity or 2-point KL JSON file")
parser.add_argument("--alloc-mode", choices=("legacy", "optimal"), default=None, help="Bit allocation mode: legacy or optimal")
parser.add_argument("--dense-w8", action="store_true", default=None, help="Protect dense trunk linear projections at 8 bpw")
parser.add_argument("--dense-head-w8", action="store_true", default=None, help="Protect dense trunk linear projections and lm_head at 8 bpw")
parser.add_argument("--cholesky-precision", choices=("fp64", "fp32"), default=None, help="Hessian Cholesky precision: fp64 (default) or fp32")
svh_refit_group = parser.add_mutually_exclusive_group()
svh_refit_group.add_argument("--svh-refit", dest="svh_refit", action="store_true", default=None, help="Refit output channel scales (svh) after LDLQ (default enabled)")
svh_refit_group.add_argument("--no-svh-refit", dest="svh_refit", action="store_false", default=None, help="Disable post-LDLQ output channel scale refit")
parser.add_argument("--h-out", type=str, default=None, help="Shared [D, D] output Hessian safetensors file for two-sided LDLQ")
parser.add_argument("--two-sided-targets", choices=TWOSIDED_TARGET_MODES, default=None, help="Target projections for two-sided LDLQ")
parser.add_argument("--h-out-sigma-reg", type=float, default=None, help="Diagonal damping for output Hessian H_out")
parser.add_argument("--pack-mode", choices=PACK_MODES, default=None, help="Calibration packing mode: concat (default) or single-doc")
parser.add_argument("--assistant-only", action="store_true", default=None, help="Restrict calibration Hessian / KL mask to assistant response tokens")
parser.add_argument("--kl-mask", type=str, default=None, help="External per-token KL / loss mask file (.safetensors or .pt)")
parser.add_argument("--self-calib", type=str, default=None, help="Self-generated response corpus (.safetensors, .jsonl, or .json) to mix into calibration")
parser.add_argument("--self-calib-ratio", type=float, default=None, help="Fraction of calibration rows drawn from --self-calib (default: 0.25)")
parser.add_argument("--rowblk-mixed", action="store_true", default=None)
parser.add_argument("--no-min-attn-shared-5bit", dest="min_attn_shared_5bit", action="store_false", default=None,
                    help="Disable default 5-bit floor for self_attn (excluding indexer) and shared_expert")
parser.add_argument("--reuse-exl3", type=str, default=None,
                    help="Reuse compatible linear weights from the same source checkpoint and out_scales policy")
parser.add_argument("-rcp", "--recipe", type = str, default = None, help = "Per-tensor bitrate recipe (YAML from sc_optimize.py), used in place of the budgeted allocation from --bits / --head_bits.")
parser.add_argument("-hb", "--head_bits", type = int, default = None, help = "Bits per weight, output (head) layer, default: 6")
parser.add_argument("-mb", "--mtp_bits", type = int, default = None, help = "Bits per weight, MTP layers, default: 4")
parser.add_argument("-vb", "--vision_bits", type = int, default = None, help = "Bits per weight, vision model layers, 1-8, or 16 to store unquantized, default: architecture's default (6 for validated towers, else 16)")
parser.add_argument("-hq", "--hq", action = "store_true", help = "Increase bitrate of select layers for supported models (MoE mostly)")
parser.add_argument("-ngb", "--ngram_bits", type = int, default = None, help = "Bits per weight for hashed n-gram embedding tables, 1-8, default: --bits rounded")
parser.add_argument("-ngf", "--ngram_file", type = str, default = None, help = "Pre-quantized n-gram table file (from util/convert_ngram.py) to use instead of quantizing the table")
parser.add_argument("--legacy-exl3-ngram", action = "store_true", help = "Allow legacy exl3_ngram_trellis ngram_embedding.safetensors generation (unsupported by Shelf)")
parser.add_argument("-r", "--resume", action = "store_true", help = "Resume interrupted job from working directory")
parser.add_argument("-cd", "--cal_data", type = str, default = None, help = "Calibration data file (safetensors with packed token rows, e.g. from sc_trace.py) used instead of the bundled corpus mix")
parser.add_argument("-cr", "--cal_rows", type = int, help = "Calibration data size, rows, default: 250")
parser.add_argument("-cc", "--cal_cols", type = int, help = "Calibration data size, columns, default: 2048")
parser.add_argument("-cpi", "--checkpoint_interval", type = int, default = None, help = "Minimum checkpoint interval, in seconds")
parser.add_argument("--hf-repo", default = None)
parser.add_argument("--hf-revision", default = None)
parser.add_argument("--adapter", default = None)
parser.add_argument("--adapter-revision", default = None)
parser.add_argument("--low-disk", action = "store_true")
parser.add_argument("--checkpoint-dtype", choices = ("fp32", "bf16", "fp16"), default = None)
parser.add_argument("--no-checkpoint", action = "store_true")
parser.add_argument("--inline-normalize-gdn", action = "store_true")
parser.add_argument("-lcpi", "--last_checkpoint_index", type = int, default = None, help = "Last module index to checkpoint (for debug purposes)")
parser.add_argument("-v", "--verbose", action = "store_true", help = "Verbose mode")
parser.add_argument("-d", "--devices", type = str, default = None, help = "List of devices to use for quantization, e.g. --devices 0,1,2")
parser.add_argument("-dr", "--device-ratios", "--device_ratios", dest="device_ratios", type = str, default = None, help = "Split ratio for devices, e.g. --device_ratio 2,2,4")
parser.add_argument("-img", "--image_dump", action = "store_true", help = "Save model tensors as images (saved to working directory)")
parser.add_argument("-cb", "--codebook", type = str, default = None, help = "Codebook: mul1 (default), mcg or 3inst")
parser.add_argument("--int8-grid", action = "store_true", default = None, help = "DEPRECATED (rejected): per-tensor s0 int8 grid. Superseded by the fixed grid + mul24 codebook, see doc/exl3_int8.md")
parser.add_argument("--share-input-su", action = "store_true", default = None, help = "Share one hidden-side input vector across a layer's routed-expert gate/up projections (EXLR8-style shared rotation; default from EXL3_SHARE_INPUT_SU=1)")
parser.add_argument("-pm", "--parallel_mode", action = "store_true", help = "Deprecated (no-op): parallel mode is now the default; layers with fewer tensors than devices fall back to tile splitting")
parser.add_argument("--max_module", type = int, help = "End quantization after this many modules, includes embedding and norm layers (for debug purposes)", default = None)
head_capture = parser.add_mutually_exclusive_group()
head_capture.add_argument("--fast_head_capture", action="store_true", default=None,
                          help="Skip unused terminal-head logits during capture (default enabled)")
head_capture.add_argument("--no_fast_head_capture", dest="fast_head_capture", action="store_false", default=None,
                          help="Compute all terminal-head logits during capture (debug comparison)")

group = parser.add_mutually_exclusive_group()
group.add_argument("--out_scales", choices=("always", "never", "auto"), default=None, help = "Enable out channel scales (always/never/auto, default: always)")

parser.add_argument("--override_anyway", action = "store_true", help = argparse.SUPPRESS)

num_ref_states = 5

def check_system():
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") is not None:
        print(
            "\n"
            f" !! {col_red}IMPORTANT: The environment variable TORCH_ALLOW_TF32_CUBLAS_OVERRIDE is set!{col_default}\n"
            f" !! {col_red}This causes Torch to run in reduced precision mode, which is likely to cause this "
            f"script to fail or result in broken models.{col_default}\n"
            "\n"
        )


def save_dict(filename, dict_, args):
    path = os.path.join(args["work_dir"], filename)
    payload = json.dumps(dict_, indent = 4)
    _atomic_write(path, lambda temporary: Path(temporary).write_text(payload, encoding = "utf8"))


def load_dict(filename, args):
    path = os.path.join(args["work_dir"], filename)
    with open(path, "r", encoding = "utf8") as f:
        return json.load(f)


def load_tensor(filename, args):
    path = os.path.join(args["work_dir"], filename)
    with safe_open(path, framework = "pt", device = "cpu") as f:
        if "tensor" in f.keys():
            return f.get_tensor("tensor")
        else:
            tensors = []
            i = 0
            while f"tensor.{i}" in f.keys():
                tensors.append(f.get_tensor(f"tensor.{i}"))
                i += 1
            return tensors


def save_tensor(tensor, filename: str, args):
    path = os.path.join(args["work_dir"], filename)
    if isinstance(tensor, dict):
        payload = {k: v for k, v in tensor.items()}
    elif isinstance(tensor, list):
        payload = {f"tensor.{i}": t for i, t in enumerate(tensor)}
    else:
        payload = {"tensor": tensor}
    _atomic_write(path, lambda temporary: save_file(payload, temporary))


def prepare_env(args):
    from .low_disk import recover_checkpoint
    recover_checkpoint(
        args["work_dir"], model_dir=args.get("in_dir"), out_dir=args.get("out_dir")
    )
    qtensors_dir = os.path.join(args["work_dir"], "qtensors")
    ckpt_dir = os.path.join(args["work_dir"], "ckpt")
    images_dir = os.path.join(args["work_dir"], "images")
    os.makedirs(args["work_dir"], exist_ok = True)
    os.makedirs(qtensors_dir, exist_ok = True)
    os.makedirs(ckpt_dir, exist_ok = True)
    os.makedirs(images_dir, exist_ok = True)


def prepare(args) -> (dict, dict, bool, str):
    check_system()

    if args.resume and (args.override_anyway or args.no_checkpoint):
        raise ValueError("--resume に --override_anyway または --no-checkpoint は使用できません")
    if not args.work_dir:
        return None, None, False, "Must specify --work_dir"
    if not args.in_dir and not args.resume:
        return None, None, False, "Specify either --in_dir to start a new job or --resume to resume an interrupted job"
    if not args.out_dir and not args.resume:
        return None, None, False, "Must specify --out_dir or --resume"
    if args.codebook is not None and args.codebook != "mul1":
        return None, None, False, "Codebook must be mul1"
    if args.bits is not None and (not math.isfinite(args.bits) or not 1 <= args.bits <= 8):
        return None, None, False, "--bits must be between 1 and 8"
    if args.seed is not None and args.seed < 0:
        return None, None, False, "--seed must be non-negative"
    if args.mtp_bits is not None and args.mtp_bits not in (*range(1, 9), 16):
        raise ValueError("--mtp_bits は 1〜8 または 16 を指定してください")
    if args.vision_bits is not None and args.vision_bits not in (0, *range(1, 9), 16):
        raise ValueError("--vision_bits は 0、1〜8 または 16 を指定してください")
    if args.head_bits is not None and (args.head_bits > 8 or args.head_bits < 1) and args.head_bits != 16:
        return None, None, False, "--head_bits must be between 1 and 8, or 16"
    if not args.resume and args.bits is None and not args.recipe:
        return None, None, False, "Specify either --bits or --recipe"
    if (args.ngram_bits is not None or args.ngram_file) and not args.legacy_exl3_ngram:
        return None, None, False, "Legacy exl3_ngram_trellis is disabled by default; use shelf_quantize.py convert --ngram ngram4 or ngram_quantize.py"
    if args.reuse_exl3:
        if not os.path.isdir(args.reuse_exl3):
            return None, None, False, f"--reuse-exl3 directory not found: {args.reuse_exl3}"
        args.reuse_exl3 = str(Path(args.reuse_exl3).resolve())
        if args.adapter:
            return None, None, False, "--reuse-exl3 cannot be combined with --adapter"
    if args.h_out and not os.path.isfile(args.h_out):
        return None, None, False, f"--h-out file not found: {args.h_out}"
    if args.h_out_sigma_reg is not None and (not math.isfinite(args.h_out_sigma_reg) or args.h_out_sigma_reg < 0):
        return None, None, False, "--h-out-sigma-reg must be >= 0"
    if args.kl_mask and not os.path.isfile(args.kl_mask):
        return None, None, False, f"--kl-mask file not found: {args.kl_mask}"
    if args.self_calib and not os.path.isfile(args.self_calib):
        return None, None, False, f"--self-calib file not found: {args.self_calib}"
    if args.self_calib_ratio is not None and not (0.0 < args.self_calib_ratio <= 1.0):
        return None, None, False, "--self-calib-ratio must be in (0, 1]"
    if args.sensitivity_file and not os.path.isfile(args.sensitivity_file):
        return None, None, False, f"--sensitivity-file not found: {args.sensitivity_file}"
    if not args.resume and args.h_out_sigma_reg is not None and not args.h_out:
        raise ValueError("--h-out-sigma-reg には --h-out が必要です")
    if not args.resume and args.self_calib_ratio is not None and not args.self_calib:
        raise ValueError("--self-calib-ratio には --self-calib が必要です")
    if not args.resume and args.alloc_mode == "optimal" and not (args.sensitivity_file or args.heat_alloc or args.expert_heat):
        raise ValueError("--alloc-mode optimal には感度ファイルまたはルーティング頻度が必要です")
    if args.h_out and args.rowblk_mixed:
        raise ValueError("--h-out と --rowblk-mixed は併用できません")
    if args.sensitivity_file and (args.expert_heat or args.heat_alloc):
        raise ValueError("--sensitivity-file とルーティング頻度による配分は併用できません")
    if args.recipe and (args.sensitivity_file or args.dense_w8 or args.dense_head_w8 or args.alloc_mode == "optimal"):
        raise ValueError("--recipe と自動ビット配分は併用できません")
    if args.dense_head_w8:
        args.dense_w8 = True
        if args.head_bits is None:
            args.head_bits = 8

    # Per-tensor recipe: parsed up front so its bitrates can stand in for --bits/--head_bits.
    # The tensor map is stored in the job args below, so a resumed job keeps quantizing to the
    # strategy it started with even if the recipe file changes on disk
    recipe_tensors = None
    recipe_bits = None
    recipe_head_bits = None
    if args.recipe:
        if not os.path.isfile(args.recipe):
            return None, None, False, f"Recipe file not found: {args.recipe}"
        import yaml
        with open(args.recipe, "r", encoding = "utf8") as f:
            recipe = yaml.safe_load(f)
        recipe_tensors = recipe.get("tensors") if isinstance(recipe, dict) else None
        if not isinstance(recipe_tensors, dict) or not recipe_tensors:
            return None, None, False, "Recipe must contain a non-empty 'tensors' mapping"
        bad = [k for k, v in recipe_tensors.items()
               if not isinstance(v, int) or not (1 <= v <= 8 or v == 16)]
        if bad:
            return None, None, False, f"Recipe bitrates must be integers 1-8 or 16, bad keys e.g.: {bad[:5]}"
        recipe_bits = recipe.get("achieved_bpw") or recipe.get("target_bpw")
        if args.bits is None and recipe_bits is None:
            return None, None, False, "Recipe has no target_bpw/achieved_bpw; pass --bits for reporting"
        recipe_head_bits = recipe.get("head_bits")
        if args.bits is not None:
            print(" !! Warning: --recipe given, --bits is used for reporting only")
        if args.hq:
            print(" !! Warning: --hq has no effect with --recipe")

    in_args = { "work_dir": args.work_dir }
    if args.resume:
        in_args = load_dict("args.json", in_args)
        if in_args.get("no_checkpoint"):
            raise ValueError("--no-checkpoint で開始した変換は再開できません")
        if "seed" not in in_args and args.seed is None:
            raise ValueError("シードを保存していない旧ジョブには元の --seed が必要です")
        if recipe_tensors is not None and in_args.get("recipe_strategy") != recipe_tensors:
            raise ValueError("保存済みのレシピとテンソル別のビット幅が一致しません")
        in_args["work_dir"] = args.work_dir
        in_args.setdefault("min_attn_shared_5bit", False)
        in_args.setdefault("reuse_exl3", "")
        in_args.setdefault("cholesky_precision", "fp32")
        in_args.setdefault("svh_refit", False)
        in_args.setdefault("h_out", "")
        in_args.setdefault("two_sided_targets", "down_and_dense_out")
        in_args.setdefault("h_out_sigma_reg", None)
        in_args.setdefault("pack_mode", "concat")
        in_args.setdefault("assistant_only", False)
        in_args.setdefault("kl_mask", "")
        in_args.setdefault("self_calib", "")
        in_args.setdefault("self_calib_ratio", 0.25)
        in_args.setdefault("sensitivity_file", "")
        in_args.setdefault("alloc_mode", "legacy")
        in_args.setdefault("dense_w8", False)
        in_args.setdefault("dense_head_w8", False)
        if in_args["reuse_exl3"]:
            in_args["reuse_exl3"] = str(Path(in_args["reuse_exl3"]).resolve())
        if "apply_out_scales" in in_args:
            in_args["out_scales"] = {True: "always", False: "never", None: "auto"}[in_args["apply_out_scales"]]
        if in_args.pop("hessian_fp16", False):
            raise ValueError(
                "This checkpoint used the removed hessian_fp16 mode. "
                "Start a new conversion in a fresh work directory; its existing weights and states "
                "cannot be resumed as an FP32-Hessian conversion."
            )

    from .low_disk import validate_conversion_dirs
    validate_conversion_dirs(
        args.in_dir or in_args.get("in_dir"),
        in_args["work_dir"],
        args.out_dir or in_args.get("out_dir"),
        reuse_dir=args.reuse_exl3 or in_args.get("reuse_exl3") or None,
    )

    def override(arg, can_override, default):
        if (arg not in args or vars(args)[arg] is None) and (arg not in in_args or in_args[arg] is None):
            if default is not None or arg == "h_out_sigma_reg":
                in_args[arg] = default
            else:
                raise ValueError(f" ## Missing required argument: {arg}")
        if arg in args and vars(args)[arg] is not None:
            new = vars(args)[arg]
            same = arg in in_args and in_args[arg] == new
            path_args = ("in_dir", "out_dir", "recipe", "h_out", "cal_data", "reuse_exl3", "kl_mask", "self_calib", "sensitivity_file", "ngram_file")
            if arg in in_args and not same and arg in path_args and in_args[arg] and new:
                same = Path(in_args[arg]).resolve() == Path(new).resolve()
            if arg in in_args and not same:
                if new is False and arg in ("hq", "legacy_exl3_ngram", "low_disk", "no_checkpoint", "inline_normalize_gdn"):
                    return
                if can_override:
                    print(
                        f" !! Warning: Overriding {arg} from existing job, was: {in_args[arg]}, "
                        f"new value: {new}"
                    )
                else:
                    raise ValueError(
                        f" ## Error: Resuming job with {arg} = {in_args[arg]}, "
                        f"cannot override with new value of {new}. "
                        f"Please start a new job to change this value."
                    )
            in_args[arg] = new

    prev_devices = in_args.get("devices") if args.resume else None

    fixed_fields = set()
    for arg_, can_override, default in [
        ("in_dir", False, None),
        ("out_dir", True, None),
        ("shard_size", True, 8192),
        ("bits", False, recipe_bits),
        ("seed", False, int(os.environ.get("SHELF_QUANTIZE_SEED", "0")) if not args.resume and args.seed is None else 0),
        ("projection_bpw", False, "{}"),
        ("sigma_reg", False, 0.025),
        ("expert_heat", False, ""),
        ("heat_alloc", False, False),
        ("sensitivity_file", False, ""),
        ("alloc_mode", False, "legacy"),
        ("dense_w8", False, False),
        ("dense_head_w8", False, False),
        ("cholesky_precision", False, "fp64"),
        ("svh_refit", False, True),
        ("h_out", False, ""),
        ("two_sided_targets", False, "down_and_dense_out"),
        ("h_out_sigma_reg", False, None),
        ("pack_mode", False, "concat"),
        ("assistant_only", False, False),
        ("kl_mask", False, ""),
        ("self_calib", False, ""),
        ("self_calib_ratio", False, 0.25),
        ("rowblk_mixed", False, False),
        ("min_attn_shared_5bit", False, True),
        ("reuse_exl3", False, ""),
        ("out_scales", False, "always"),
        ("recipe", False, ""),
        ("head_bits", False, recipe_head_bits or 6),
        ("mtp_bits", False, 4),
        ("vision_bits", False, 0),  # 0 = auto: architecture's default_vision_bits cap, or 16
        ("hq", False, False),
        ("ngram_bits", False, 0),  # 0 = auto: --bits rounded
        ("ngram_file", False, ""),
        ("legacy_exl3_ngram", False, False),
        ("cal_data", False, ""),
        ("cal_rows", False, 250),
        ("cal_cols", False, 2048),
        ("fast_head_capture", True, True),
        ("hf_repo", False, ""),
        ("hf_revision", False, ""),
        ("adapter", False, ""),
        ("adapter_revision", False, ""),
        ("low_disk", False, False),
        ("checkpoint_dtype", False, ""),
        ("no_checkpoint", True, False),
        ("inline_normalize_gdn", False, False),
        ("checkpoint_interval", True, 120),
        ("last_checkpoint_index", True, -1),
        ("devices", True, "0"),
        ("device_ratios", True, ""),
        ("codebook", True, "mul1"),
        ("int8_grid", False, os.environ.get("EXL3_INT8_GRID", "0") != "0"),
        ("share_input_su", False, os.environ.get("EXL3_SHARE_INPUT_SU", "0") != "0"),
    ]:
        override(arg_, can_override, default)
        if not can_override:
            fixed_fields.add(arg_)

    for key in ("in_dir", "out_dir", "work_dir", "recipe", "h_out", "cal_data", "kl_mask", "self_calib", "sensitivity_file", "ngram_file"):
        if in_args.get(key):
            in_args[key] = str(Path(in_args[key]).resolve())
    if min(in_args["cal_rows"], in_args["cal_cols"], in_args["shard_size"]) <= 0:
        raise ValueError("校正の行数・列数とシャードサイズは正の値が必要です")
    if type(in_args.get("seed")) is not int or in_args["seed"] < 0:
        raise ValueError("seed must be non-negative")

    if args.resume and prev_devices != in_args.get("devices") and not args.device_ratios:
        in_args["device_ratios"] = ""

    if not in_args.get("checkpoint_dtype"):
        in_args["checkpoint_dtype"] = "bf16" if in_args.get("low_disk") else "fp32"
    if in_args.get("low_disk"):
        in_args["inline_normalize_gdn"] = True

    if in_args.get("codebook") != "mul1" or in_args.get("int8_grid"):
        raise ValueError("mul24 以外の codebook と int8-grid は使用できません")
    if in_args.get("reuse_exl3"):
        if not os.path.isdir(in_args["reuse_exl3"]):
            return None, None, False, f"--reuse-exl3 directory not found: {in_args['reuse_exl3']}"
        if in_args.get("adapter"):
            return None, None, False, "--reuse-exl3 cannot be combined with --adapter"

    # Recipe strategy travels with the job; a stored map from a resumed job wins over the file
    if recipe_tensors is not None and "recipe_strategy" not in in_args:
        in_args["recipe_strategy"] = recipe_tensors
    if in_args.get("sensitivity_file") and "sensitivity_map" not in in_args:
        in_args["sensitivity_map"] = load_sensitivity_file(in_args["sensitivity_file"])

    # Momentary args
    in_args["image_dump"] = args.image_dump
    in_args["verbose"] = args.verbose
    in_args["apply_out_scales"] = {"always": True, "never": False, "auto": None}[in_args["out_scales"]]
    in_args["max_module"] = args.max_module

    wrapper = os.environ.get("SHELF_QUANTIZE_WRAPPER_ARGS")
    if wrapper:
        stage = Path(os.environ["SHELF_QUANTIZE_STAGE"])
        destination = Path(in_args["out_dir"])
        if (not stage.is_dir() or stage.is_symlink() or stage.parent != destination.parent
                or not stage.name.startswith(f".{destination.name}.") or any(stage.iterdir())):
            raise ValueError("変換用の一時ディレクトリが不正です")
        validate_conversion_dirs(in_args["in_dir"], in_args["work_dir"], stage, reuse_dir=in_args.get("reuse_exl3") or None)
        in_args["wrapper_args"] = json.loads(wrapper)
    fixed = {key: in_args[key] for key in fixed_fields}
    fixed["recipe_strategy"] = in_args.get("recipe_strategy")
    fixed["sensitivity_map"] = in_args.get("sensitivity_map")
    meta = in_args.get("wrapper_args", {})
    for key in ("lm_head_quant", "embed_quant", "hc_quant", "hc_quant_min_layer", "hc_no_mixer",
                "ngram", "ngram_model_family", "ple_q8"):
        fixed[key] = meta.get(key)
    fingerprint = hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()
    if not args.resume and (Path(in_args["work_dir"]) / "args.json").exists():
        raise ValueError("既存の作業ディレクトリです。--resume または新しい作業ディレクトリを指定してください")
    prepare_env(in_args)
    if args.resume:
        job_state = load_dict("ckpt/job.json", in_args)
        if job_state.get("settings_sha256", fingerprint) != fingerprint:
            raise ValueError("チェックポイントと量子化設定が一致しません")
        job_state["settings_sha256"] = fingerprint
        idx = job_state.get("next_module_idx")
        if type(idx) is not int or idx < 0:
            raise ValueError("チェックポイントの再開位置が不正です")
        from .low_disk import checkpoint_complete
        if not checkpoint_complete(Path(in_args["work_dir"]) / "ckpt"):
            raise ValueError("チェックポイントが不完全です")
        save_dict("args.json", in_args, in_args)
        print(f" -- Resuming existing job")
    else:
        print(f" -- Creating new job")
        job_state = {
            "next_module_idx": 0,
            "settings_sha256": fingerprint,
            "q_strategy": None,
        }
        if not in_args.get("no_checkpoint"):
            save_dict("ckpt/job.json", job_state, in_args)
        save_dict("args.json", in_args, in_args)

    warn_experimental = False
    print(f"    Input directory: {in_args['in_dir']}")
    print(f"    Output directory: {in_args['out_dir']}")
    print(f"    Working directory: {in_args['work_dir']}")
    print(f"    Calibration size: {in_args['cal_rows']} rows, {in_args['cal_cols']} columns")
    if in_args.get("cal_data"):
        print(f"    Calibration data: {in_args['cal_data']}")
    print(f"    Target bitrate: {in_args['bits']} (decoder), {in_args['head_bits']} (head)")
    if in_args.get("recipe_strategy"):
        print(f"    Recipe: {in_args.get('recipe')} ({len(in_args['recipe_strategy'])} tensors)")
    print(f"    Output scales: " + {True: "always", False: "never", None: "auto"}[in_args["apply_out_scales"]])
    print(f"    Codebook: {in_args['codebook']}")
    if in_args.get("int8_grid"):
        sys.exit(" !! --int8-grid (per-tensor s0) is deprecated. EXL3-INT8 uses the fixed grid with the mul24 codebook: "
                 "build the extension with EXL3_MUL1_MULT=0xDCD12D and convert normally (doc/exl3_int8.md).")
    if in_args.get("share_input_su"):
        print(f"    Shared hidden-side input rotation: on (MoE gate/up)")

    if warn_experimental:
        print(
            f" !! {col_red}WARNING, experimental options are selected. The quantized model may not work in future "
            f"versions of ExLlamaV3 {col_default}"
        )

    if not args.resume:
        qt_dir = Path(in_args["work_dir"]).resolve() / "qtensors"
        if qt_dir.is_symlink():
            raise ValueError(f"作業サブディレクトリ {qt_dir} にシンボリックリンクは使用できません")
        clear = [
            p for p in qt_dir.glob("*.safetensors")
            if not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(qt_dir)
        ] if qt_dir.exists() else []
        if len(clear):
            print(f" !! Deleting {len(clear)} safetensors file(s) from {qt_dir}")
        in_args["clear_files"] = clear

    if wrapper:
        in_args["out_dir"] = str(stage)
        in_args["_defer_cleanup"] = True
    return in_args, job_state, True, None


def get_base_model(args):
    from .low_disk import HFShardFetcher, ShardManager, LoraAdapter
    manager = None
    if args.get("hf_repo"):
        fetcher = HFShardFetcher(args["hf_repo"], args.get("hf_revision") or None)
        fetcher.prepare(args["in_dir"])
        manager = ShardManager(args["in_dir"], fetcher)
    if manager:
        import importlib
        config_module = importlib.import_module("exllamav3.model.config")
        original = config_module.SafetensorsCollection
        def collection(*a, **kw):
            return original(*a, **kw, shard_fetcher = manager.fetch)
        config_module.SafetensorsCollection = collection
        try:
            config = Config.from_directory(args["in_dir"])
        finally:
            config_module.SafetensorsCollection = original
    else:
        config = Config.from_directory(args["in_dir"])
    config.shard_manager = manager
    if args.get("adapter"):
        adapter_dir = Path(args["adapter"])
        if not adapter_dir.is_dir():
            adapter_dir = Path(args["work_dir"]) / "adapter"
            HFShardFetcher(args["adapter"], args.get("adapter_revision") or None).prepare(adapter_dir, adapter=True)
        config.stc.weight_adapter = LoraAdapter(adapter_dir, config.stc.tensor_file_map, args["adapter"])
        args["adapter_dir"] = str(adapter_dir)
    print(f" -- Loaded model config")
    print(f"    Architecture: {config.architecture}")
    model = Model.from_config(config)
    use_reference_state = not model.caps.get("uncalibrated_quantize", False)
    assert model.caps.get("can_quantize", True), "Cannot quantize this model type."
    print(f" -- Created model instance:")
    print(model.get_layout_tree(4))
    mtp_model = model.from_config(config, component = "mtp") if "mtp" in config.model_classes else None
    if mtp_model:
        print(f" -- Created MTP model instance:")
        print(mtp_model.get_layout_tree(4))
    vision_bits = args.get("vision_bits", 0)
    assert vision_bits in (0, 16) or 1 <= vision_bits <= 8, \
        f" ## --vision_bits must be 1-8, or 16 to store the vision model unquantized"
    if vision_bits not in (0, 16) and "vision" not in config.model_classes:
        print(f" !! Warning, --vision_bits given but model has no vision component, ignoring")
        vision_bits = 16
    vision_model = model.from_config(config, component = "vision") \
        if vision_bits != 16 and "vision" in config.model_classes else None
    if vision_bits == 0:
        # Auto: architectures whose towers are validated for (effectively lossless) low-bpw
        # quantization declare a default in the vision model's caps; anything else stays fp16.
        # --vision_bits 16 remains the explicit override to copy the tower unquantized
        vision_bits = vision_model.caps.get("default_vision_bits", 16) if vision_model else 16
        if vision_bits == 16:
            vision_model = None
    args["vision_bits"] = vision_bits
    if vision_model:
        print(f" -- Created vision model instance (quantizing to {vision_bits} bpw):")
        print(vision_model.get_layout_tree(4))
    if use_reference_state:
        tokenizer = Tokenizer.from_config(config)
        print(f" -- Loaded tokenizer")
        print(f"    Vocab size: {tokenizer.actual_vocab_size}")
    else:
        tokenizer = None
    if hasattr(config, "rope_settings"):
        if config.rope_settings:
            config.rope_settings.print()
        else:
            print(f" -- No RoPE settings")
    return config, model, mtp_model, vision_model, tokenizer, use_reference_state


def prepare_state_with_masks(args, job_state, config, model, tokenizer):
    idx = job_state["next_module_idx"]
    token_masks = None
    use_bundle = bool(
        args.get("pack_mode", "concat") != "concat"
        or args.get("assistant_only")
        or args.get("kl_mask")
        or args.get("self_calib")
        or Path(args.get("cal_data") or "").suffix.lower() in (".json", ".jsonl")
    )
    if idx < 0 or (idx and idx > len(model.modules)):
        raise ValueError("チェックポイントの再開位置がモデルの範囲外です")
    if idx == 0:
        print(f" -- Preparing input state")
        if use_bundle:
            bundle = get_calibration_bundle(args, tokenizer)
            state = bundle.rows
            token_masks = bundle.kl_masks
        elif args.get("cal_data"):
            print(f"    Calibration data: {args['cal_data']}")
            state = get_file_calibration(args, tokenizer)
        else:
            state = get_default_calibration(args, tokenizer)
        original_input_ids = None
    else:
        if idx < len(model.modules):
            print(f" -- Resuming at: {model.modules[idx].key}")
        else:
            print(f" -- Resuming after: {model.modules[idx - 1].key}")
        state = load_tensor("ckpt/state.safetensors", args)
        if args.get("checkpoint_dtype", "fp32") != "fp32":
            if isinstance(state, list):
                state = [t.float() if t.dtype in (torch.float16, torch.bfloat16) else t for t in state]
            else:
                state = state.float() if state.dtype in (torch.float16, torch.bfloat16) else state
        original_input_ids = load_tensor("ckpt/original_input_ids.safetensors", args)
        if use_bundle:
            token_masks = load_tensor("ckpt/token_masks.safetensors", args)
            if len(token_masks) != len(state) or any(m.shape != ids.shape for m, ids in zip(token_masks, original_input_ids)):
                raise ValueError("チェックポイントのマスクと入力の形状が一致しません")
    return state, original_input_ids, token_masks


def prepare_state(args, job_state, config, model, tokenizer):
    state, original_input_ids, token_masks = prepare_state_with_masks(args, job_state, config, model, tokenizer)
    if token_masks is not None:
        args["_token_masks"] = token_masks
    return state, original_input_ids


def get_state_error(x, ref):
     x = x.view(-1, x.shape[-1]).float()
     ref = ref.view(-1, ref.shape[-1]).float()
     err = torch.linalg.norm(x - ref, 'fro') / torch.linalg.norm(ref, 'fro')
     sq = sqnr(x, ref)
     cos = cosine_error(x, ref)
     return err.item(), cos, sq


def rotation_seed(key, side, seed = None):
    if seed is None:
        seed = os.environ.get('SHELF_QUANTIZE_SEED', '0')
    data = f"{seed}/{side}/{key}".encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def make_quant_args(args, idx, K, devices, device_ratios = None, key = None, qmap = None, h_out = None):
    if K not in (1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8):
        raise ValueError(f"交互幅トレリスで表現できないレート: {K}")
    quant_args = {
        "seed": rotation_seed(key or idx, "output", args.get("seed", 0)),
        "input_seed": rotation_seed(qmap or key or idx, "input", args.get("seed", 0)),
        "K": int(K),
        "sigma_reg": args.get("sigma_reg", 0.025),
        "fp64_cholesky": args.get("cholesky_precision", "fp64") == "fp64",
        "svh_refit": bool(args.get("svh_refit", True)),
        "half_bit": K != int(K),
        "rowblk_mixed": bool(args.get("rowblk_mixed") and K != int(K) and key and ".experts." not in key),
        "devices": devices,
        "device_ratios": device_ratios,
        "apply_out_scales": args["apply_out_scales"],
        "debug_dir": os.path.join(args["work_dir"], "debug"),
    }
    if h_out is not None:
        quant_args["H_out"] = h_out
        if args.get("h_out_sigma_reg") is not None:
            quant_args["h_out_sigma_reg"] = float(args["h_out_sigma_reg"])
    if args["codebook"] == "mcg":
        quant_args.update({"mcg": True})
    elif args["codebook"] == "mul1":
        quant_args.update({"mul1": True})
    # Round 2 of the W8A8 prefill work: INT8-exact codebook (per-tensor grid
    # step s0, Viterbi rounds every codebook output to the grid) and the
    # EXLR8-style shared hidden-side rotation for MoE experts (gate/up
    # projections of a layer share one input vector; down projections keep
    # per-expert Hessians and are unaffected).
    if args.get("int8_grid"):
        quant_args["int8_grid"] = True
    if args.get("share_input_su") and key is not None and _is_gate_up_expert(key):
        quant_args["share_input_su"] = True
    return quant_args


def _is_gate_up_expert(key: str) -> bool:
    # Gate/up projections of routed experts across the supported MoE
    # architectures (gate_proj/up_proj, w1/w3, gate/up suffixes). Down
    # projections are excluded (per-expert Hessians, nothing to share).
    if ".experts." not in key:
        return False
    tail = key.rsplit(".", 1)[-1]
    if tail in ("gate_proj", "up_proj", "w1", "w3", "gate", "up", "w_gate", "w_up"):
        return True
    return False


def print_quantized_linear(config, linear, quant_args, proxy_err, time_str = ""):
    flags = "o" if quant_args["apply_out_scales"] else "."
    flags += "f" if quant_args["q_fallback"] else "."
    flags += "8" if quant_args.get("int8_grid") else "."
    flags += "s" if quant_args.get("share_input_su") else "."
    proxy_err_str = (
        "(zero)  " if quant_args["zeros"] else
        "(big)   " if proxy_err >= 9.9 else
        f"{proxy_err:8.6f}" if proxy_err >= 0.0 else
        "(OoM)   "
    )
    proxy_err_label = "proxy_err" if not quant_args["q_fallback"] else "rmse     "
    print(
        f" -- Quantized: {linear.key:{config.stc.max_key_len() + 8}}"
        f"  bpw: {quant_args['K'] + 0.5 * quant_args.get('half_bit', False):5.2f}"
        f"  {proxy_err_label}: {proxy_err_str}"
        f"  {flags}"
        f"  g_sc: {quant_args['g_scale']:.6f}"
        f"{time_str}",
        flush = True
    )


def group_quant_linears(linears, strategy, capture_H, max_cat_cols = 32768, max_stack = 16, h_out_by_key = None):
    """
    Partition linears into groups for batched quantization. Tensors sharing a Hessian (same qmap) at the same
    bitrate concatenate along out_features; leftover same-shape, same-bitrate tensors with individual Hessians
    (block-sparse down projections) stack with per-tensor L. Group sizes are capped so the LDLQ work buffers
    stay modest. Returns a list of groups; singleton groups take the plain per-tensor path.
    """
    if capture_H is None:
        return [[linear] for linear in linears]

    groups = []
    shared = {}
    for linear in linears:
        K = strategy[linear.key]
        has_h_out = bool(h_out_by_key and linear.key in h_out_by_key)
        if K == 16 or linear.qmap not in capture_H or has_h_out:
            groups.append([linear])
        else:
            shared.setdefault((linear.qmap, K, linear.in_features), []).append(linear)

    loners = {}
    for (qmap, K, k), ls in shared.items():
        if len(ls) == 1:
            linear = ls[0]
            loners.setdefault((linear.in_features, linear.out_features, K), []).append(linear)
            continue
        # Shared-Hessian group: chunk by total column count
        cap = max(ls[0].out_features, min(max_cat_cols, int(3.5e8) // k))
        chunk, cols = [], 0
        for linear in ls:
            if chunk and cols + linear.out_features > cap:
                groups.append(chunk)
                chunk, cols = [], 0
            chunk.append(linear)
            cols += linear.out_features
        if chunk:
            groups.append(chunk)

    for (k, n, K), ls in loners.items():
        # Same-shape stacking group: chunk by batch size
        cap = max(1, min(max_stack, int(3.5e8) // (k * n)))
        for i in range(0, len(ls), cap):
            groups.append(ls[i : i + cap])

    return groups


def group_label(group):
    prefix = os.path.commonprefix([linear.key for linear in group])
    return f"{prefix}* ({len(group)} tensors)"


def _tile_split_devices(numel, devices, device_ratios):
    """Cap the device count for tile-splitting one tensor: shredding a small tensor
    across many GPUs leaves shards too thin for a meaningful global-scale search
    (observed as g_sc collapsing to the search floor and proxy_err blowing up). Require
    ~1M weights per participating device, preferring the fastest devices."""
    max_dev = max(1, min(len(devices), numel // (1 << 20)))
    if max_dev >= len(devices):
        return devices, device_ratios
    if device_ratios is not None:
        order = sorted(range(len(devices)), key = lambda i: -device_ratios[i])[:max_dev]
        order.sort()
        return [devices[i] for i in order], [device_ratios[i] for i in order]
    return devices[:max_dev], None


def _release_H_data(H_data: dict | None) -> None:
    """校正行と分解結果を破棄し、共有プールの利用を終える。"""
    if not isinstance(H_data, dict):
        return
    rows = H_data.pop("routed_rows", None)
    if isinstance(rows, list):
        rows.clear()
    dev_cache = H_data.pop("dev_cache", None)
    if isinstance(dev_cache, dict):
        dev_cache.clear()
    pool_state = H_data.pop("pool_state", None)
    if isinstance(pool_state, dict):
        with pool_state["lock"]:
            pool_state["remaining"] -= 1
            if pool_state["remaining"] == 0:
                pool_state["pooled"] = None
    for key in ("H", "L", "diag", "su", "inf_nan", "H_swap_device", "deferred_materialize", "shared_su_state"):
        H_data.pop(key, None)


def _release_capture_H(capture_H: dict | None) -> None:
    if not isinstance(capture_H, dict):
        return
    for hd in list(capture_H.values()):
        _release_H_data(hd)
    capture_H.clear()


def _non_shared_qmaps(linears, strategy, capture_H) -> set[str]:
    if not isinstance(capture_H, dict):
        return set()
    counts = Counter(linear.qmap for linear in linears)
    aliases = Counter(id(entry) for entry in capture_H.values())
    return {
        linear.qmap for linear in linears
        if linear.qmap in capture_H and counts[linear.qmap] == 1
        and aliases[id(capture_H[linear.qmap])] == 1
        and "deferred_materialize" in capture_H[linear.qmap]
        and strategy[linear.key] != 16
    }


def _consume_deferred(entry, device):
    try:
        return entry["deferred_materialize"](entry, device)
    finally:
        _release_H_data(entry)


def _acquire_hessian(linear, capture_H, device, release_qmaps, capture_lock):
    qmap = linear.qmap
    with capture_lock or nullcontext():
        entry = capture_H[qmap]
        if "deferred_materialize" not in entry:
            return entry
        if not release_qmaps or qmap not in release_qmaps:
            entry.update(_consume_deferred(entry, device))
            return entry
        del capture_H[qmap]
    hd = _consume_deferred(entry, device)
    hd["_ephemeral"] = True
    return hd


def _release_ephemeral(hessians):
    released = False
    for hd in hessians:
        if hd is not None and hd.get("_ephemeral"):
            _release_H_data(hd)
            released = True
    if released:
        malloc_trim()


def quantize_linears_single(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state, h_out_by_key = None, max_stack = 16):

    allow_grouping = not args.get("rowblk_mixed") and state is not None and not args["image_dump"] and not args["verbose"]
    groups = group_quant_linears(linears, strategy, capture_H if allow_grouping else None, max_stack = max_stack, h_out_by_key = h_out_by_key)

    if state is None and args.get("share_input_su"):
        capture_H = {}
        for linear in linears:
            if _is_gate_up_expert(linear.key) and linear.qmap not in capture_H:
                capture_H[linear.qmap] = linear.init_H_data(False)

    release_qmaps = _non_shared_qmaps(linears, strategy, capture_H)
    extra_kwargs = {}
    if h_out_by_key:
        extra_kwargs["h_out_by_key"] = h_out_by_key
    if release_qmaps:
        extra_kwargs["release_qmaps"] = release_qmaps

    try:
        for group in groups:
            quantize_group(args, group, config, strategy, idx, devices, device_ratios, capture_H, state, True, **extra_kwargs)
    except BaseException:
        _release_capture_H(capture_H)
        raise


def quantize_group(args, group, config, strategy, idx, devices, device_ratios, capture_H, state, show_progress, h_out_by_key = None, release_qmaps = None, capture_lock = None):
    if len(group) > 1:
        quant_args_list = [
            make_quant_args(
                args,
                idx,
                strategy[l.key],
                *_tile_split_devices(l.weights_numel(), devices, device_ratios),
                key = l.key, qmap = l.qmap
            ) for l in group]
        acquired = []
        try:
            with Timer() as t:
                for l, qa in zip(group, quant_args_list):
                    acquired.append(_acquire_hessian(
                        l, capture_H, qa["devices"][0], release_qmaps, capture_lock
                    ))
                proxy_errs = convert_exl3_group(
                    group,
                    acquired,
                    quant_args_list,
                    progress_str = f" -- <step>: {group_label(group)}" if show_progress else None,
                )
                for linear in group:
                    assert isinstance(linear.inner, LinearEXL3)
                    linear.inner.swap_cpu()
        finally:
            _release_ephemeral(acquired)
        time_str = f"  [{t.interval / len(group):4.2f} s]"
        for linear, quant_args, proxy_err in zip(group, quant_args_list, proxy_errs):
            print_quantized_linear(config, linear, quant_args, proxy_err, time_str)
        return

    linear = group[0]
    if strategy[linear.key] == 16:
        print(
            f" -- Unquantized: {linear.key:{config.stc.max_key_len() + 6}}"
            f"  bpw: {16:5.2f}",
            flush = True
        )
    else:
        quant_args = make_quant_args(
            args,
            idx,
            strategy[linear.key],
            *_tile_split_devices(linear.weights_numel(), devices, device_ratios),
            key = linear.key, qmap = linear.qmap,
            h_out = h_out_by_key.get(linear.key) if h_out_by_key else None,
        )

        hessian = None
        try:
            with Timer() as t:
                sr = os.path.join(args["work_dir"], f"images/{linear.key}.reg.jpg") \
                    if args["image_dump"] else None
                if state is not None or (capture_H is not None and quant_args.get("share_input_su")):
                    hessian = _acquire_hessian(
                        linear, capture_H, quant_args["devices"][0], release_qmaps, capture_lock
                    )
                else:
                    hessian = linear.init_H_data(False)
                proxy_err = linear.convert_exl3(
                    hessian,
                    quant_args = quant_args,
                    progress_str = f" -- <step>: {linear.key}" if show_progress else None,
                    verbose = args["verbose"],
                    save_reg = sr,
                )
                assert isinstance(linear.inner, LinearEXL3)
                linear.inner.swap_cpu()
        finally:
            _release_ephemeral((hessian,))
        print_quantized_linear(config, linear, quant_args, proxy_err, f"  [{t.interval:4.2f} s]")


def quantize_linears_parallel(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state, h_out_by_key = None, max_stack = 16):
    allow_grouping = not args.get("rowblk_mixed") and state is not None and not args["verbose"]
    groups = group_quant_linears(linears, strategy, capture_H if allow_grouping else None, max_stack = max_stack, h_out_by_key = h_out_by_key)
    jobs = [(sum(l.weights_numel() for l in group), group) for group in groups]
    queues = [deque() for _ in devices]
    loads = [0] * len(devices)
    speeds = device_ratios or [1] * len(devices)
    for cost, group in sorted(jobs, key=lambda job: -job[0]):
        owner = min(range(len(devices)), key=lambda i: (loads[i] + cost) / speeds[i] if speeds[i] else float("inf"))
        queues[owner].append((cost, group))
        loads[owner] += cost

    lock = threading.Lock()
    capture_lock = threading.Lock() if capture_H is not None else None
    release_qmaps = _non_shared_qmaps(linears, strategy, capture_H)
    extra_kwargs = {}
    if h_out_by_key:
        extra_kwargs["h_out_by_key"] = h_out_by_key
    if release_qmaps:
        extra_kwargs["release_qmaps"] = release_qmaps
    if capture_lock is not None:
        extra_kwargs["capture_lock"] = capture_lock
    progress_count = [0]

    def work(i, cancelled):
        device = devices[i]
        started = time.monotonic()
        done = 0
        while True:
            with lock:
                if cancelled.is_set():
                    return
                owner = i if queues[i] else max(
                    range(len(queues)),
                    key=lambda j: (loads[j] / speeds[j] if speeds[j] else float("inf")) if queues[j] else -1,
                )
                if not queues[owner]:
                    break
                cost, group = queues[owner].popleft()
                loads[owner] -= cost
            quantize_group(args, group, config, strategy, idx, [device], None, capture_H, state, False, **extra_kwargs)
            done += cost
            with lock:
                progress_count[0] += len(group)
        torch.cuda.synchronize(device)
        auto_split.report("quant_thread", device, done, time.monotonic() - started)

    try:
        run_device_workers(" -- Quantizing (parallel)", len(linears), devices, work, progress_count)
    except BaseException:
        _release_capture_H(capture_H)
        raise


def check_bad_rows(bad_rows, num_rows, max_fraction = 0.10):
    """Abort the job when too much of the calibration set has been excluded as non-finite: past
    this point the remaining rows no longer represent the calibration distribution, and the
    breakage itself indicates something structurally wrong worth investigating (see the Hessian
    debug dumps in <work_dir>/debug/)."""
    if len(bad_rows) > max_fraction * num_rows:
        raise RuntimeError(
            f"{len(bad_rows)} of {num_rows} calibration rows have produced non-finite states "
            f"(> {max_fraction:.0%}), aborting job. Rows: {sorted(bad_rows)}"
        )


def calibration_row_shards(num_rows, devices, device_ratios):
    """
    Split calibration row indices into one contiguous shard per device, proportional to device_ratios if given.
    Row 0..num_ref_states-1 land in the first device's shard whenever it is non-empty, which keeps the reference
    states on the primary device.
    """
    w = device_ratios if device_ratios else [1] * len(devices)
    tot = sum(w)
    targets = [num_rows * (r / tot) for r in w]
    counts = [int(target) for target in targets]
    residual_order = sorted(range(len(counts)), key=lambda i: targets[i] - counts[i], reverse=True)
    for i in residual_order[:num_rows - sum(counts)]:
        counts[i] += 1
    shards, start = [], 0
    for c in counts:
        shards.append(range(start, start + c))
        start += c
    return shards


def unload_calib_replicas(replicas):
    with ExitStack() as cleanup:
        cleanup.callback(free_mem)
        for replica in replicas:
            cleanup.callback(replica.unload)


def load_parallel_calib_modules(replica_models, idx, devices, load_slice, source = None):
    """
    Load replicas of module idx onto secondary devices for parallel calibration passes. Returns the list of
    replica modules, or None if replication is unavailable (caller falls back to the serial path).
    """
    if not replica_models:
        return None
    replicas = []
    try:
        for rm, dev in zip(replica_models, devices[1:]):
            rep = rm.modules[idx]
            replicas.append(rep)
            with torch.cuda.device(dev):
                if source is None and rep.can_defer_load():
                    rm.config.stc.begin_deferred_load()
                    try:
                        rep.load(torch.device(dev), load_slice = load_slice)
                    finally:
                        rm.config.stc.end_deferred_load()
                else:
                    rep.load(torch.device(dev), load_slice = load_slice,
                             **({"source": source} if source is not None else {}))
        return replicas
    except Exception as e:
        print(f" !! Parallel calibration disabled for module {idx}: {e}")
        unload_calib_replicas(replicas)
        return None


def run_device_workers(title, total, devices, work, progress_count):
    cancelled = threading.Event()

    def worker(i):
        try:
            with torch.cuda.device(devices[i]), torch.inference_mode():
                work(i, cancelled)
        except BaseException:
            cancelled.set()
            raise

    try:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            try:
                pending = {pool.submit(worker, i) for i in range(len(devices))}
                with ProgressBar(title, total) as progress:
                    while pending:
                        finished, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                        for result in finished:
                            result.result()
                        progress.update(progress_count[0])
            finally:
                cancelled.set()
    except BaseException as error:
        from ..modules.quant.exl3_lib.quantize import _drain_failed_devices
        _drain_failed_devices(devices, error)
        raise


def capture_module_parallel(
    model,
    modules,
    devices,
    device_ratios,
    state,
    original_input_ids,
    get_preserve,
    put_preserve,
    slicing,
    current_slice,
    title,
    bad_rows,
    fast_head=False,
    token_masks=None,
):
    """
    Run the Hessian-capture forward pass with calibration rows split across devices, each device forwarding its
    shard through its own replica of the module. Per-device capture dicts are merged by summing H (the proxy is
    a plain sum over token batches), counts and inf/nan counters onto the primary device.
    """
    shards = calibration_row_shards(len(state), devices, device_ratios)
    captures = [{} for _ in modules]
    ref_map = {}
    lock = threading.Lock()
    progress_count = [0]

    def work(t_idx, cancelled):
        module = modules[t_idx]
        t0 = time.time()
        done_rows = 0
        for i in shards[t_idx]:
            if cancelled.is_set():
                return
            if i in bad_rows:
                with lock:
                    progress_count[0] += 1
                continue
            params = {
                "attn_mode": "flash_attn_nc",
                "capture": captures[t_idx],
                "defer_routed_down": True,
                "capture_only_input": fast_head and i >= num_ref_states,
                "activate_all_experts": model.calibration_all_experts,
                "input_ids": original_input_ids[i],
            }
            if token_masks is not None:
                params["token_mask"] = token_masks[i]
            if slicing:
                params["q_mlp_slice"] = current_slice
            get_preserve(i, params)
            rs = module.prepare_for_device(state[i], params)
            rs = module.forward(rs, params)
            put_preserve(i, params)
            if i < num_ref_states:
                if model.calibration_all_experts:
                    # Do not activate all experts for reference state, for error measurement
                    params = {
                        "attn_mode": "flash_attn_nc",
                        "input_ids": original_input_ids[i],
                    }
                    if slicing:
                        params["q_mlp_slice"] = current_slice
                    get_preserve(i, params)
                    rs = module.prepare_for_device(state[i], params)
                    rs = module.forward(rs, params)
                    put_preserve(i, params)
                if torch.isfinite(rs).all().item():
                    with lock:
                        ref_map[i] = rs.cpu()
                else:
                    with lock:
                        bad_rows.add(i)
                    print(f" !! Non-finite reference state in calibration row {i}, excluding row")
            rs = None
            done_rows += 1
            with lock:
                progress_count[0] += 1
        torch.cuda.synchronize(torch.device(devices[t_idx]))
        auto_split.report("calib", devices[t_idx], done_rows, time.time() - t0)

    run_device_workers(title, len(state), devices, work, progress_count)

    # Merge secondary capture dicts into the primary one
    capture_H = captures[0]
    device = torch.device(devices[0])
    for cap in captures[1:]:
        for qmap, hd in cap.items():
            if "routed_rows" in hd:
                capture_H.setdefault(qmap, {"routed_rows": []})["routed_rows"].extend(hd["routed_rows"])
            elif qmap not in capture_H:
                hd["H"] = to_device(hd["H"], device)
                hd["inf_nan"] = to_device(hd["inf_nan"], device)
                hd["device"] = device
                capture_H[qmap] = hd
            else:
                m = capture_H[qmap]
                m["H"] += to_device(hd["H"], device)
                m["count"] += hd["count"]
                m["num_total"] += hd["num_total"]
                m["inf_nan"] += to_device(hd["inf_nan"], device)
        cap.clear()

    # Keyed by row index: rows excluded as non-finite leave gaps, so a list would misalign
    return capture_H, ref_map


def advance_state_parallel(
    model,
    modules,
    devices,
    device_ratios,
    state,
    original_input_ids,
    get_preserve,
    put_preserve,
    ref_states,
    have_linears,
    is_last_module,
    title,
    bad_rows,
):
    """
    Advance the calibration state through the (re-quantized) module with rows split across devices. Returns
    summed rfn/cos/sqnr over the reference rows and the number of rows measured. Rows in bad_rows are
    skipped; rows whose advanced state comes out non-finite are added to it.
    """
    shards = calibration_row_shards(len(state), devices, device_ratios)
    lock = threading.Lock()
    progress_count = [0]
    sums = [0.0, 0.0, 0.0, 0]

    def work(t_idx, cancelled):
        module = modules[t_idx]
        t0 = time.time()
        done_rows = 0
        for i in shards[t_idx]:
            if cancelled.is_set():
                return
            if i in bad_rows:
                with lock:
                    progress_count[0] += 1
                continue
            params = {
                "attn_mode": "flash_attn_nc",
                "input_ids": original_input_ids[i],
            }
            state[i] = module.prepare_for_device(state[i], params)
            row_bad = False
            if i < num_ref_states or not is_last_module:
                get_preserve(i, params)
                rs = module.forward(state[i], params)
                if not torch.isfinite(rs).all().item():
                    row_bad = True
                    with lock:
                        bad_rows.add(i)
                    print(f" !! Non-finite hidden state in calibration row {i}, excluding row")
                state[i] = rs.cpu()
                put_preserve(i, params)
            ref = ref_states.get(i) if i < num_ref_states else None
            if ref is not None and have_linears and not row_bad:
                ref = ref.to(state[i].device)
                rfn, cos, sq = get_state_error(state[i], ref)
                ref_states[i] = None
                with lock:
                    sums[0] += rfn
                    sums[1] += cos
                    sums[2] += sq
                    sums[3] += 1
            done_rows += 1
            with lock:
                progress_count[0] += 1
        torch.cuda.synchronize(torch.device(devices[t_idx]))
        auto_split.report("calib", devices[t_idx], done_rows, time.time() - t0)

    run_device_workers(title, len(state), devices, work, progress_count)
    return sums[0], sums[1], sums[2], sums[3]


def image_dump(args, linears):
    if args["image_dump"]:
        for linear in linears:
            filename = f"images/{linear.key}.jpg"
            print(f" -- Saving image: {filename}")
            w = linear.inner.get_weight_tensor()
            assert w.dim() == 2
            save_tensor_image(w, os.path.join(args["work_dir"], filename))


def host_rss_str():
    """Resident set size of this process, for the per-module feedback line (empty string where
    /proc is unavailable)."""
    try:
        with open("/proc/self/statm") as f:
            rss_pages = int(f.read().split()[1])
        return f"  rss: {rss_pages * os.sysconf('SC_PAGE_SIZE') / 1024**3:.2f} GB"
    except Exception:
        return ""


def feedback_module(state, module, config, final_bpw, error, cos_error, sqnr_, module_time):
    if state:
        print(
            f" -- Quantized: {module.key:{config.stc.max_key_len() + 8}}" +
            (f"  bpw: {final_bpw:5.2f}" if final_bpw else f"  no_weights") +
            (f"  rfn: {error:.6f}" if module.num_slices == 1 else "        rfn: N/A     ") +
            f"  cos: {cos_error:.6f}"
            f"  sqnr: {sqnr_:.6f}"
            f"  [{module_time:.2f} s]" +
            host_rss_str(),
            flush = True
        )
    else:
        print(
            f" -- Quantized: {module.key:{config.stc.max_key_len() + 8}}" +
            (f"  bpw: {final_bpw:5.2f}" if final_bpw else f"  no_weights") +
            f"  [{module_time:.2f} s]" +
            host_rss_str(),
            flush = True
        )

timed_blocks = 0
eta_window = deque(maxlen = 8)

def feedback_eta(idx, model, module_time):
    global timed_blocks, eta_window
    if idx >= model.first_block_idx:
        timed_blocks += 1
        eta_window.append(module_time)
        remaining_blocks = max(0, len(model.modules) - idx - 1)
        if timed_blocks < 3:
            print(
                " -- Estimated remaining time: warming up "
                f"({timed_blocks}/3 timed blocks)"
            )
        else:
            avg_block_time = sum(eta_window) / len(eta_window)
            est_remaining = avg_block_time * remaining_blocks
            print(
                f" -- Estimated remaining time: {human_time(est_remaining)} "
                f"(avg over last {len(eta_window)} blocks)"
            )


def clear_temp_files(args):
    clear_files = args.get("clear_files")
    if clear_files:
        import stat
        from .low_disk import _paths_overlap, validate_conversion_dirs
        validate_conversion_dirs(
            args.get("in_dir"),
            args["work_dir"],
            args.get("out_dir"),
            reuse_dir=args.get("reuse_exl3") or None,
        )
        work_path = Path(args["work_dir"]).resolve()
        qt_dir = work_path / "qtensors"
        model_path = Path(args["in_dir"]).resolve() if args.get("in_dir") else None
        open_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        work_fd = os.open(str(work_path), open_flags)
        qt_fd = None
        try:
            try:
                qt_fd = os.open("qtensors", open_flags, dir_fd=work_fd)
            except OSError as exc:
                raise ValueError(f"安全チェックにより qtensors ディレクトリを開けません: {qt_dir}") from exc
            for p in clear_files:
                raw_p = Path(p)
                name = raw_p.name
                if raw_p.parent.resolve() != qt_dir or "/" in name or name in ("", ".", ".."):
                    raise ValueError(f"安全チェックにより qtensors 直下以外のファイルを削除できません: {raw_p}")
                if model_path is not None and _paths_overlap(model_path, qt_dir / name):
                    raise ValueError(f"安全チェックにより入力モデルと重複するファイルを削除できません: {raw_p}")
                st = os.lstat(name, dir_fd=qt_fd)
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(f"安全チェックにより通常ファイル以外を削除できません: {raw_p}")
                os.unlink(name, dir_fd=qt_fd)
        finally:
            if qt_fd is not None:
                os.close(qt_fd)
            os.close(work_fd)
        del args["clear_files"]


@torch.inference_mode()
def main(args, job_state):
    global timed_blocks

    from .low_disk import validate_conversion_dirs
    validate_conversion_dirs(
        args.get("in_dir"),
        args["work_dir"],
        args.get("out_dir"),
        reuse_dir=args.get("reuse_exl3") or None,
    )

    torch.set_printoptions(precision = 5, sci_mode = False, linewidth = 200)

    torch.set_grad_enabled(False)

    devices, device_ratios = resolve_devices(args["devices"], args.get("device_ratios") or None,
                                             torch.cuda.device_count())
    device = torch.device(devices[0])
    torch.cuda.set_device(device)
    if len(devices) > 1:
        monkeypatch_triton_autotuner_thread_safety()
    if device_ratios:
        largest = max(device_ratios)
        device_ratios = [w / largest for w in device_ratios]

    # Without explicit --device_ratios, split workloads start even and adapt: each split
    # workload reports per-device busy times, and subsequent modules divide work in proportion
    # to the measured speeds (see AutoSplit). Workload kinds are tracked separately since
    # per-unit costs differ between quantization and calibration forwards
    def eff_ratios(kind):
        if device_ratios is not None or len(devices) == 1:
            return device_ratios
        return auto_split.ratios(kind, devices)

    last_auto_split = [None]
    def report_auto_split():
        if device_ratios is not None or len(devices) == 1:
            return
        parts = []
        for kind, label in (("quant_thread", "quant"), ("quant_tiles", "tiles"), ("calib", "calib")):
            if not auto_split.has_measured(kind, devices):
                continue
            r = auto_split.ratios(kind, devices)
            if r:
                tot = sum(r)
                parts.append(label + " " + ":".join(f"{100 * x / tot:.0f}" for x in r))
        if parts:
            line = ", ".join(parts)
            if line != last_auto_split[0]:
                last_auto_split[0] = line
                print(f" -- Auto device split: {line}")

    timed_blocks = job_state.get("timed_blocks", 0)
    eta_window.clear()
    eta_window.extend(job_state.get("eta_window", ()))
    last_checkpoint_time = time.time()

    # Get model
    config, model, mtp_model, vision_model, tokenizer, use_reference_state = get_base_model(args)

    # Models with a hashed n-gram embedding table get it quantized (or copied from --ngram_file)
    # into the output directory up front, so the calibration forward pass runs on the quantized
    # table; resumable and skipped when already complete
    if args.get("legacy_exl3_ngram"):
        from .ngram import prepare_ngram_table_for_conversion
        prepare_ngram_table_for_conversion(args, config, model)

    # Check caps
    can_resume_quant = model.caps.get("can_resume_quant", use_reference_state)
    if not can_resume_quant:
        print(" !! Warning, resuming an interrupted quant is not possible for this architecture.")
        print(" !! Checkpoints will not be saved because they are redundant.")
        assert job_state["next_module_idx"] == 0, \
            "Current implementation of this architecture does not support resuming an interrupted quant job."

    # Get initial state or resume state
    token_masks = None
    if use_reference_state:
        args.pop("_token_masks", None)
        state, original_input_ids = prepare_state(args, job_state, config, model, tokenizer)
        token_masks = args.pop("_token_masks", None)
        if original_input_ids is None:
            original_input_ids = (
                state.copy()
                if job_state["next_module_idx"] == 0 else
                [{} for _ in range(len(state))]
            )
        quant_preserves = [{} for _ in range(len(state))]
        # Rows whose hidden state (or unquantized reference) has gone non-finite are excluded
        # from all further capture, state advancement and error measurement. Persisted through
        # checkpoints; the job aborts if more than 10% of all rows break
        bad_rows = set(job_state.get("bad_rows") or [])
        if bad_rows:
            print(f" -- Resuming with {len(bad_rows)} excluded calibration rows")
    else:
        print(" -- Performing uncalibrated quantization")
        state = None
        bad_rows = set()

    def get_preserve(si, params_):
        params_.update(quant_preserves[si])
        params_["quant_preserve"] = quant_preserves[si]

    def put_preserve(si, params_):
        quant_preserves[si] = params_["quant_preserve"]

    # Get quantization strategy for model @bitrate
    print(" -- Deciding quantization strategy")
    hq = args["hq"]
    if args.get("recipe_strategy"):
        print(f"    Applying recipe: {args.get('recipe')}")
        strategy, final_bpw = create_q_strategy_from_recipe(
            model, mtp_model, config, args["recipe_strategy"], args["head_bits"], args["mtp_bits"],
            vision_model = vision_model, vision_bpw = args.get("vision_bits", 16),
        )
    else:
        sensitivity_map = args.get("sensitivity_map")
        strategy, final_bpw = create_q_strategy(
            model, mtp_model, config, args["bits"], args["head_bits"], args["mtp_bits"], hq,
            vision_model = vision_model, vision_bpw = args.get("vision_bits", 16),
            projection_bpw=json.loads(args["projection_bpw"]),
            expert_heat=json.loads(args["expert_heat"]) if args["expert_heat"] else None,
            min_attn_shared_5bit=args.get("min_attn_shared_5bit", True),
            sensitivity_map=sensitivity_map,
            dense_w8=bool(args.get("dense_w8", False)),
            alloc_mode=args.get("alloc_mode", "legacy"),
            online_heat=bool(args.get("heat_alloc")),
        )
    two_sided_targets = args.get("two_sided_targets", "down_and_dense_out")
    args["final_bits"] = round(final_bpw, 2)
    print(" -- Quantization strategy, summary:")
    print(print_strategy(strategy))
    print(f" -- Final bitrate (excluding head): {final_bpw:4.2f}" + (" (--hq enabled)" if hq else ""))

    reuse_stc = None
    reusable_keys = set()
    if args.get("reuse_exl3"):
        from ..loader.safetensors import SafetensorsCollection
        from .reuse import check_reusable_linear, load_reused_exl3_tensors, plan_exl3_reuse
        reuse_stc = SafetensorsCollection(args["reuse_exl3"], tensor_name_fixes = config.get_tensor_name_fixes())
        mul1_cache = {}
        reusable_keys, reuse_stats = plan_exl3_reuse(
            model,
            mtp_model,
            vision_model,
            config,
            strategy,
            reuse_stc,
            args,
            is_gate_up_expert=_is_gate_up_expert,
            mul1_cache=mul1_cache,
        )
        print(
            f" -- EXL3 reuse: reusing {reuse_stats['reused']:,} / {reuse_stats['total']:,} linear tensors "
            f"from {args['reuse_exl3']} (re-quantizing {reuse_stats['requant']:,})",
            flush=True,
        )

    # With multiple devices, run the capture and state-advance forward passes with calibration rows split
    # across replicas of the current module, one per device. Calibration rows are independent and the H proxy
    # is a sum over token batches.
    parallel_calib = (
        state is not None and
        len(devices) > 1
    )
    replica_models = [Model.from_config(config) for _ in devices[1:]] if parallel_calib else []

    manager = getattr(config, "shard_manager", None)
    all_modules = []
    if manager:
        from .low_disk import plan_shards
        all_modules = list(model.modules)
        if mtp_model:
            all_modules += list(mtp_model.modules)
        if vision_model:
            all_modules += list(vision_model.modules)
        extra_keys = set()
        for cls in config.model_classes.values():
            extra_keys.update(cls.get_additional_compiled_tensors(config))
        plan_shards(manager, config.stc, all_modules, extra_keys)

    # Iterate over modules
    for idx, module in enumerate(model.modules):

        get_temp_buffers.cache_clear()
        free_mem()

        start_module_time = time.time()
        if idx == model.first_block_idx and idx >= job_state["next_module_idx"]:
            timed_blocks = 0
            eta_window.clear()

        # If resuming, skip along to checkpoint index
        if idx < job_state["next_module_idx"]:
            saved_module = Path(args["work_dir"]) / "qtensors" / f"{module.key}.safetensors"
            if saved_module.is_symlink() or not saved_module.is_file():
                raise ValueError(f"再開に必要な量子化済みテンソルがありません: {module.key}")
            continue

        if args["max_module"] is not None and idx > args["max_module"]:
            print(" !! --max_module reached, stopping job")
            sys.exit()

        phase_times = {"capture": 0.0, "quantize": 0.0, "advance": 0.0}
        q_tensors = {}
        capture_H = None
        ref_states = {}
        linears = []
        mod_linears = [m for m in module if isinstance(m, Linear) and m.qmap is not None]
        all_reused = bool(
            reuse_stc is not None
            and mod_linears
            and not args.get("heat_alloc")
            and all(l.key in reusable_keys for l in mod_linears)
        )
        already_loaded = False
        skip_advance = False

        if all_reused:
            reused_tensors = load_reused_exl3_tensors(mod_linears, reuse_stc)
            print(f" -- Reusing EXL3 module: {module.key} ({len(mod_linears)} tensors)", flush = True)
            if isinstance(module, Linear) and idx == len(model.modules) - 1:
                q_tensors = reused_tensors
                skip_advance = True
            else:
                config.stc.set_new_tensors(reused_tensors)
                try:
                    module.load(torch.device("cpu") if module.caps.get("prefer_cpu") else device)
                finally:
                    config.stc.set_new_tensors(None)
                    config.stc.close()
                for m in module:
                    if isinstance(m, Linear) and m.key in reusable_keys:
                        continue
                    q_tensors.update(m.get_tensors())
                q_tensors.update(reused_tensors)
                already_loaded = True
            del reused_tensors
        else:
            slicing = module.num_slices > 1
            for current_slice in range(module.num_slices):

                slice_str = f" (slice {current_slice + 1}/{module.num_slices})" if slicing else ""
                print(f" -- Loading unquantized module: {module.key}" + slice_str)
                defer = module.can_defer_load()
                if defer:
                    module.config.stc.begin_deferred_load()
                try:
                    module.load(
                        torch.device("cpu") if module.caps.get("prefer_cpu") else device,
                        load_slice = current_slice if slicing else None
                    )
                finally:
                    if defer:
                        module.config.stc.end_deferred_load()
                for m in module:
                    if m.used_alt_key and not slicing:
                        print(f"     - Cloned {m.key} from {m.alt_key}")
                module.config.stc.close()

                heat_counts = {}
                qmaps = module.get_qmaps()
                if len(qmaps) > 0:

                    if state is not None:
                        capture_start = time.monotonic()
                        fast_head = (args["fast_head_capture"] and isinstance(module, Linear)
                                     and idx == len(model.modules) - 1)
                        capture_replicas = None
                        if parallel_calib and not args.get("heat_alloc") and not module.caps.get("prefer_cpu"):
                            capture_replicas = load_parallel_calib_modules(
                                replica_models, idx, devices, current_slice if slicing else None)
                        if capture_replicas is not None:
                            try:
                                capture_H, ref_states = capture_module_parallel(
                                    model,
                                    [module] + capture_replicas,
                                    devices,
                                    eff_ratios("calib"),
                                    state,
                                    original_input_ids,
                                    get_preserve,
                                    put_preserve,
                                    slicing,
                                    current_slice,
                                    f" -- Capturing: {module.key}" + slice_str,
                                    bad_rows,
                                    fast_head=fast_head,
                                    token_masks=token_masks,
                                )
                            finally:
                                unload_calib_replicas(capture_replicas)
                        else:
                            with ProgressBar(f" -- Capturing: {module.key}" + slice_str, len(state)) as progress:
                                capture_H = {}
                                ref_states = {}
                                for i in range(len(state)):
                                    progress.update(i)
                                    if i in bad_rows:
                                        continue
                                    params = {
                                        "attn_mode": "flash_attn_nc",
                                        "capture": capture_H,
                                        "defer_routed_down": True,
                                        "activate_all_experts": model.calibration_all_experts,
                                        "input_ids": original_input_ids[i],
                                    }
                                    if token_masks is not None:
                                        params["token_mask"] = token_masks[i]
                                    if args.get("heat_alloc"):
                                        params["expert_heat_counts"] = heat_counts
                                    if slicing:
                                         params["q_mlp_slice"] = current_slice
                                    if fast_head and i >= num_ref_states:
                                        params["capture_only_input"] = True
                                    get_preserve(i, params)
                                    rs = module.prepare_for_device(state[i], params)
                                    rs = module.forward(rs, params)
                                    put_preserve(i, params)
                                    if i < num_ref_states:
                                        if model.calibration_all_experts:
                                            params = {
                                                "attn_mode": "flash_attn_nc",
                                                "input_ids": original_input_ids[i],
                                            }
                                            if slicing:
                                                params["q_mlp_slice"] = current_slice
                                            get_preserve(i, params)
                                            rs = module.prepare_for_device(state[i], params)
                                            rs = module.forward(rs, params)
                                            put_preserve(i, params)
                                        if torch.isfinite(rs).all().item():
                                            ref_states[i] = rs.cpu()
                                        else:
                                            bad_rows.add(i)
                                            print(f" !! Non-finite reference state in calibration row {i}, excluding row")
                                    rs = None
                        for submodule in module:
                            if getattr(submodule, "routed_down_calibration", False) and hasattr(submodule, "downs"):
                                if hasattr(submodule, "prepare_streaming_down_hessians"):
                                    submodule.prepare_streaming_down_hessians(capture_H)
                                else:
                                    if hasattr(submodule, "materialize_down_hessians"):
                                        submodule.materialize_down_hessians(capture_H)
                                    pool_sparse_down_hessians(submodule.downs, capture_H)
                        phase_times["capture"] += time.monotonic() - capture_start
                        print(f" -- Captured: {module.key}" + slice_str, flush = True)

                        if len(capture_H):
                            hfb_keys = [re.sub(r'\d+', '*', k) for k in capture_H.keys()]
                            hfb_keys = sorted(list(set(hfb_keys)))
                            print(f" -- Hessians: " + ", ".join(hfb_keys))
                        else:
                            print(f" !! Hessians: None")

                        for k, v in capture_H.items():
                            if "deferred_materialize" in v:
                                continue
                            infs, nans = v["inf_nan"][0].item(), v["inf_nan"][1].item()
                            if infs or nans:
                                numel = v["num_total"]
                                print(f" !! Warning: {k} state has {infs:,} inf values and {nans:,} NaN values (out of {numel:,})")

                        for k, v in capture_H.items():
                            if "deferred_materialize" in v:
                                continue
                            v["H_swap_device"] = v["H"].device
                            v["H"] = v["H"].cpu()

                linears = [m for m in module if isinstance(m, Linear) and m.qmap and m.device is not None]
                for linear in linears:
                    assert linear.key in strategy, \
                        f" ## Logic error, no quantization strategy for module {linear.key}"
                assert all(isinstance(linear.inner, LinearFP16) for linear in linears)

                if heat_counts:
                    heat = {}
                    for expert_names, counts in heat_counts.items():
                        heat.update(zip(expert_names, counts.cpu().tolist()))
                    targets = {l.key: QTarget(l.weights_numel(), strategy[l.key], 0, 0)
                               for l in linears if ".experts." in l.key}
                    if args.get("alloc_mode") == "optimal":
                        layer_budget = (
                            sum(t.numel * t.target_bpw for t in targets.values())
                            / max(1, sum(t.numel for t in targets.values()))
                        )
                        projections = json.loads(args["projection_bpw"])
                        locked = {k for k in targets if k.rsplit(".", 1)[-1].removesuffix("_proj") in projections}
                        if hq:
                            for linear in linears:
                                if linear.key in targets:
                                    base = args["bits"] if args["bits"] in (2.5, 3.5, 4.5) else math.floor(args["bits"])
                                    targets[linear.key].min_bpw = min(8, base + linear.select_hq_bits)
                        allocate_sensitivity_rates(targets, heat, layer_budget, locked_keys=locked)
                    else:
                        allocate_expert_rates(targets, heat)
                    strategy.update({key: t.target_bpw for key, t in targets.items()})

                reused_slice_tensors = {}
                quant_linears = linears
                if reuse_stc is not None and linears:
                    reused_linears = []
                    quant_linears = []
                    for linear in linears:
                        if args.get("heat_alloc") and args.get("share_input_su") and _is_gate_up_expert(linear.key):
                            can_reuse = False
                        elif args.get("heat_alloc") and ".experts." in linear.key:
                            can_reuse, _ = check_reusable_linear(
                                linear,
                                strategy[linear.key],
                                reuse_stc,
                                config.stc,
                                rowblk_mixed=bool(args.get("rowblk_mixed")),
                                mul1_cache=mul1_cache,
                            )
                        else:
                            can_reuse = linear.key in reusable_keys
                        if can_reuse:
                            reused_linears.append(linear)
                        else:
                            quant_linears.append(linear)
                    if args.get("share_input_su") and any(_is_gate_up_expert(l.key) for l in quant_linears):
                        moved = [l for l in reused_linears if _is_gate_up_expert(l.key)]
                        if moved:
                            reused_linears = [l for l in reused_linears if not _is_gate_up_expert(l.key)]
                            quant_linears = quant_linears + moved
                    if reused_linears:
                        for linear in reused_linears:
                            linear.unload()
                        reused_slice_tensors = load_reused_exl3_tensors(reused_linears, reuse_stc)
                        print(
                            f" -- Reused {len(reused_linears)} / {len(linears)} linear tensor(s) in {module.key}" + slice_str,
                            flush = True,
                        )

                image_dump(args, quant_linears)

                for linear in quant_linears:
                    linear.inner.swap_cpu()

                quant_start = time.monotonic()
                h_out_by_key = load_h_out_for_linears(
                    args["h_out"], quant_linears, two_sided_targets,
                ) if args.get("h_out") and quant_linears else None
                if quant_linears:
                    if (
                        len(devices) > 1 and len(quant_linears) >= len(devices) and
                        not args["image_dump"] and not args.get("share_input_su") and
                        all(strategy[l.key] <= 8 for l in quant_linears)
                    ):
                        quantize_linears_parallel(args, quant_linears, config, strategy, idx, devices, eff_ratios("quant_thread"), capture_H, state, h_out_by_key=h_out_by_key)
                    else:
                        quantize_linears_single(args, quant_linears, config, strategy, idx, devices, eff_ratios("quant_tiles"), capture_H, state, h_out_by_key=h_out_by_key)
                del h_out_by_key
                _release_capture_H(capture_H)
                capture_H = None
                malloc_trim()
                phase_times["quantize"] += time.monotonic() - quant_start

                for m in module:
                    q_tensors.update(m.get_tensors())
                q_tensors.update(reused_slice_tensors)
                del reused_slice_tensors

                if not module.caps.get("retain_during_quant"):
                    module.unload()
                config.stc.close()

        clear_temp_files(args)
        save_tensor(q_tensors, f"qtensors/{module.key}.safetensors", args)

        num_bytes = dsize(q_tensors)
        num_bits = num_bytes * 8
        final_bpw = num_bits / module.weights_numel() if module.weights_numel() else None

        advance_replicas = None
        if not skip_advance:
            config.stc.set_new_tensors(q_tensors)
            try:
                if not already_loaded:
                    module.load(
                        torch.device("cpu") if module.caps.get("prefer_cpu") else device,
                        source = q_tensors
                    )
                if state is not None and parallel_calib and not module.caps.get("prefer_cpu"):
                    advance_replicas = load_parallel_calib_modules(
                        replica_models, idx, devices, None, source = q_tensors)
            finally:
                config.stc.set_new_tensors(None)
        del q_tensors

        error = 0
        cos_error = 0
        sqnr_ = 0
        advance_start = time.monotonic()
        if state is not None and not skip_advance:
            if advance_replicas is not None:
                try:
                    error, cos_error, sqnr_, num_measured = advance_state_parallel(
                        model,
                        [module] + advance_replicas,
                        devices,
                        eff_ratios("calib"),
                        state,
                        original_input_ids,
                        get_preserve,
                        put_preserve,
                        ref_states,
                        len(linears) > 0,
                        idx >= len(model.modules) - 1,
                        f" -- Forward pass: {module.key}",
                        bad_rows,
                    )
                finally:
                    unload_calib_replicas(advance_replicas)
                n = max(num_measured, 1)
                error /= n
                cos_error /= n
                sqnr_ /= n
                check_bad_rows(bad_rows, len(state))
            else:
                num_measured = 0
                with ProgressBar(f" -- Forward pass: {module.key}", len(state)) as progress:
                    for i in range(len(state)):
                        progress.update(i)
                        if i in bad_rows:
                            continue
                        params = {
                            "attn_mode": "flash_attn_nc",
                            "input_ids": original_input_ids[i],
                        }
                        state[i] = module.prepare_for_device(state[i], params)
                        if i < num_ref_states or idx < len(model.modules) - 1:
                            get_preserve(i, params)
                            rs = module.forward(state[i], params)
                            if not torch.isfinite(rs).all().item():
                                bad_rows.add(i)
                                print(f" !! Non-finite hidden state in calibration row {i}, excluding row")
                            state[i] = rs.cpu()
                            put_preserve(i, params)
                        ref = ref_states.get(i) if i < num_ref_states else None
                        if ref is not None and len(linears) and i not in bad_rows:
                            ref = ref.to(state[i].device)
                            rfn, cos, sq = get_state_error(state[i], ref)
                            error += rfn
                            cos_error += cos
                            sqnr_ += sq
                            num_measured += 1
                            ref_states[i] = None
                n = max(num_measured, 1)
                error /= n
                cos_error /= n
                sqnr_ /= n
                check_bad_rows(bad_rows, len(state))
        phase_times["advance"] = time.monotonic() - advance_start
        print(" -- Phase times: " + ", ".join(f"{k}={v:.3f}s" for k, v in phase_times.items()), flush=True)

        # Feedback after module. Trim first so the reported RSS reflects what the job actually
        # retains, not what the allocator happens to be holding
        malloc_trim()
        module_time = time.time() - start_module_time
        feedback_module(state, module, config, final_bpw, error, cos_error, sqnr_, module_time)
        report_auto_split()
        feedback_eta(idx, model, module_time)

        # Unload current module
        if not module.caps.get("retain_during_quant"):
            module.unload()

        if manager:
            manager.release(idx, config.stc)

        # Checkpoint
        job_state["next_module_idx"] = idx + 1
        if can_resume_quant and not args.get("no_checkpoint") and \
            time.time() > last_checkpoint_time + args["checkpoint_interval"] and \
            (args.get("last_checkpoint_index", -1) < 0 or idx <= args["last_checkpoint_index"]):
            print(f" -- Saving checkpoint")
            from .low_disk import save_checkpoint
            job_state["bad_rows"] = sorted(bad_rows)
            job_state["timed_blocks"] = timed_blocks
            job_state["eta_window"] = list(eta_window)
            save_checkpoint(args, job_state, state, original_input_ids, save_dict, save_tensor, token_masks=token_masks)
            last_checkpoint_time = time.time()

    # Quantize additional modules (uncalibrated side models: MTP head, vision tower)
    side_offset = len(model.modules)
    def quantize_side_model(side_model, title, offset):
        print(f" -- Quantizing {title} tensors")

        for idx, module in enumerate(side_model.modules):
            assert module.num_slices <= 1
            get_temp_buffers.cache_clear()   # see main loop
            free_mem()
            start_module_time = time.time()

            q_tensors = {}
            mod_linears = [m for m in module if isinstance(m, Linear) and m.qmap is not None]
            all_reused = bool(
                reuse_stc is not None
                and mod_linears
                and all(l.key in reusable_keys for l in mod_linears)
            )
            if all_reused:
                reused_tensors = load_reused_exl3_tensors(mod_linears, reuse_stc)
                print(f" -- Reusing EXL3 module: {module.key} ({len(mod_linears)} tensors)", flush = True)
                if isinstance(module, Linear):
                    q_tensors = reused_tensors
                else:
                    config.stc.set_new_tensors(reused_tensors)
                    try:
                        module.load(torch.device("cpu") if module.caps.get("prefer_cpu") else device)
                    finally:
                        config.stc.set_new_tensors(None)
                        config.stc.close()
                    for m in module:
                        if isinstance(m, Linear) and m.key in reusable_keys:
                            continue
                        q_tensors.update(m.get_tensors())
                    q_tensors.update(reused_tensors)
                    module.unload()
                del reused_tensors
            else:
                print(f" -- Loading unquantized module: {module.key}")
                defer = module.can_defer_load()
                if defer:
                    module.config.stc.begin_deferred_load()
                try:
                    module.load(torch.device("cpu") if module.caps.get("prefer_cpu") else device)
                finally:
                    if defer:
                        module.config.stc.end_deferred_load()
                for m in module:
                    if m.used_alt_key:
                        print(f"     - Cloned {m.key} from {m.alt_key}")
                module.config.stc.close()

                linears = [m for m in module if isinstance(m, Linear) and m.qmap and m.device is not None]
                for linear in linears:
                    assert linear.key in strategy, \
                        f" ## Logic error, no quantization strategy for module {linear.key}"
                assert all(isinstance(linear.inner, LinearFP16) for linear in linears)

                reused_slice_tensors = {}
                quant_linears = linears
                if reuse_stc is not None and linears:
                    reused_linears = [l for l in linears if l.key in reusable_keys]
                    quant_linears = [l for l in linears if l.key not in reusable_keys]
                    if args.get("share_input_su") and any(_is_gate_up_expert(l.key) for l in quant_linears):
                        moved = [l for l in reused_linears if _is_gate_up_expert(l.key)]
                        if moved:
                            reused_linears = [l for l in reused_linears if not _is_gate_up_expert(l.key)]
                            quant_linears = quant_linears + moved
                    if reused_linears:
                        for linear in reused_linears:
                            linear.unload()
                        reused_slice_tensors = load_reused_exl3_tensors(reused_linears, reuse_stc)
                        print(
                            f" -- Reused {len(reused_linears)} / {len(linears)} linear tensor(s) in {module.key}",
                            flush = True,
                        )

                image_dump(args, quant_linears)

                for linear in quant_linears:
                    linear.inner.swap_cpu()

                if quant_linears:
                    if (
                        len(devices) > 1 and len(quant_linears) >= len(devices) and
                        not args["image_dump"] and not args.get("share_input_su") and
                        all(strategy[l.key] <= 8 for l in quant_linears)
                    ):
                        quantize_linears_parallel(args, quant_linears, config, strategy, idx, devices, eff_ratios("quant_thread"), None, None)
                    else:
                        quantize_linears_single(args, quant_linears, config, strategy, idx, devices, eff_ratios("quant_tiles"), None, None)

                for m in module:
                    q_tensors.update(m.get_tensors())
                q_tensors.update(reused_slice_tensors)
                del reused_slice_tensors

                module.unload()
                config.stc.close()

            # Save layer tensors to working directory
            clear_temp_files(args)
            save_tensor(q_tensors, f"qtensors/{module.key}.safetensors", args)

            # Output final bpw for layer
            num_bytes = dsize(q_tensors)
            num_bits = num_bytes * 8
            final_bpw = num_bits / module.weights_numel() if module.weights_numel() else None

            # Feedback after module
            malloc_trim()
            module_time = time.time() - start_module_time
            feedback_module(state, module, config, final_bpw, 0, 0, 0, module_time)

            # Unload current module
            module.unload()
            del q_tensors
            if manager:
                manager.release(offset + idx, config.stc)

    if mtp_model:
        quantize_side_model(mtp_model, "MTP", side_offset)
        side_offset += len(mtp_model.modules)
    if vision_model:
        quantize_side_model(vision_model, "vision model", side_offset)

    # Compile model
    compile_model(args, model, config, tokenizer, mtp_model, vision_model)
    if args.get("low_disk") and not args.get("_defer_cleanup"):
        from .low_disk import safe_rmtree, validate_conversion_dirs
        validate_conversion_dirs(args.get("in_dir"), args["work_dir"], args.get("out_dir"))
        for name in ("ckpt", "ckpt_old", "qtensors"):
            path = os.path.join(args["work_dir"], name)
            safe_rmtree(path, model_dir=args.get("in_dir"), work_dir=args["work_dir"])
    if manager:
        manager.release(len(all_modules), config.stc)

    # All done
    print(" -- All done")


if __name__ == "__main__":
    _args = parser.parse_args()
    _in_args, _job_state, _ok, _err = prepare(_args)
    if not _ok:
        print(f" !! Error: {_err}")
    else:
        main(_in_args, _job_state)
