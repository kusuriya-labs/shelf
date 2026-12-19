import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
QUANT = Path(__file__).resolve().parent
EXT = QUANT / 'exl3_int8'
sys.path.insert(0, str(QUANT))
sys.path.insert(0, str(EXT))
from quant_devices import DeviceSelectionError, resolve_devices
from build_ext import resolve_backend, verify_extension
from embed_int8_w32 import (
    has_qwen4_hc_tensors,
    quantize_dflash2_codebooks_dir,
    quantize_embed_dir,
    quantize_inkling2_int8_dir,
    quantize_lm_head_dir,
    quantize_qwen4_hc_dir,
)


def run(*args, env=None):
    subprocess.run([str(x) for x in args], check=True, env=env)


def normalize_gdn_weights(output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    converted = set()
    for path in sorted(output.glob('*.safetensors')):
        with safe_open(path, framework='pt', device='cpu') as source:
            names = [name for name in source.keys()
                     if name.endswith(('.linear_attn.norm.weight', '.linear_attn.A_log'))
                     and source.get_slice(name).get_dtype() == 'F32']
            metadata = source.metadata()
        if not names:
            continue
        tensors = load_file(path, device='cpu')
        for name in names:
            tensors[name] = tensors[name].to(torch.bfloat16)
        with tempfile.TemporaryDirectory(prefix='.shelf-', dir=output) as temp:
            target = Path(temp) / path.name
            save_file(tensors, str(target), metadata=metadata)
            os.replace(target, path)
        converted.update(names)
    config_path = output / 'quantization_config.json'
    if converted and config_path.exists():
        config = json.loads(config_path.read_text())
        for module in config.get('tensor_storage', {}).values():
            for name, tensor in module.get('stored_tensors', {}).items():
                if name in converted:
                    tensor['dtype'] = 'torch.bfloat16'
                    tensor['n_bytes'] //= 2
        _atomic_write_json(config_path, config)


def _find_source_bf16_tensor(model_dir: Path, tensor_name: str):
    from safetensors import safe_open

    if not model_dir.is_dir():
        return None
    candidate_paths = []
    for index_name in ('model.safetensors.index.json', 'consolidated.safetensors.index.json'):
        index_path = model_dir / index_name
        if index_path.is_file():
            idx = json.loads(index_path.read_text(encoding='utf-8'))
            shard = (idx.get('weight_map') or {}).get(tensor_name)
            if shard is not None:
                if not isinstance(shard, str) or Path(shard).is_absolute() or '..' in Path(shard).parts:
                    raise ValueError(f'不正な shard パス: {shard}')
                candidate_paths.append(model_dir / shard)
            break
    single = model_dir / 'model.safetensors'
    if single.is_file():
        candidate_paths.append(single)
    for path in candidate_paths:
        if not path.resolve().is_relative_to(model_dir.resolve()) or not path.is_file():
            raise ValueError(f'shard が存在しないか入力ディレクトリ外です: {path}')
        with safe_open(path, framework='pt', device='cpu') as src:
            if tensor_name in src.keys() and src.get_slice(tensor_name).get_dtype() == 'BF16':
                return src.get_tensor(tensor_name)
    return None


def _is_mistral5_model_dir(model_dir: Path) -> bool:
    for fname in ('config.json', 'params.json'):
        path = model_dir / fname
        if not path.is_file():
            continue
        try:
            obj = json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get('model_type') == 'mistral5' or 'Mistral5ForCausalLM' in (obj.get('architectures') or ()):
            return True
        if isinstance(obj.get('mistral5_params'), dict):
            return True
        if isinstance(obj.get('gdp'), dict) and isinstance(obj.get('hybrid_layer_pattern'), str):
            return True
    return False


_MISTRAL5_BF16_PROTECTED_SUFFIXES = (
    '.routed_expert_down_proj.weight',
    '.routed_expert_up_proj.weight',
    '.attention.indexer.wq_b.weight',
    '.attention.indexer.wk.weight',
    '.attention.indexer.weights_proj.weight',
    '.gate.weight',
    '.attention.w_decay.weight',
    '.attention.w_beta.weight',
)


def restore_mistral5_bf16_protected(
    model_dir: Path,
    output_dir: Path,
    *,
    restore_head: bool = True,
) -> list[str]:
    """Mistral 5 の BF16 保護対象（Latent / DSA / Router / GDP 小射影 / 任意で output.weight）を原典 BF16 へ復元する。"""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    restored = []
    for path in sorted(output_dir.glob('*.safetensors')):
        with safe_open(path, framework='pt', device='cpu') as source:
            names = [
                name for name in source.keys()
                if (
                    name.endswith(_MISTRAL5_BF16_PROTECTED_SUFFIXES)
                    or (restore_head and name == 'output.weight')
                )
                and source.get_slice(name).get_dtype() != 'BF16'
            ]
            metadata = source.metadata()
        if not names:
            continue
        tensors = load_file(path, device='cpu')
        for name in names:
            orig = _find_source_bf16_tensor(model_dir, name)
            if orig is not None and orig.shape == tensors[name].shape:
                tensors[name] = orig
            else:
                tensors[name] = tensors[name].to(torch.bfloat16)
        with tempfile.TemporaryDirectory(prefix='.shelf-', dir=output_dir) as temp:
            target = Path(temp) / path.name
            save_file(tensors, str(target), metadata=metadata)
            os.replace(target, path)
        restored.extend(names)

    config_path = output_dir / 'quantization_config.json'
    if restored and config_path.exists():
        restored_set = set(restored)
        config = json.loads(config_path.read_text(encoding='utf-8'))
        for module in config.get('tensor_storage', {}).values():
            for name, tensor in module.get('stored_tensors', {}).items():
                if name in restored_set:
                    tensor['dtype'] = 'torch.bfloat16'
                    shape = tensor.get('shape')
                    if isinstance(shape, list) and all(isinstance(x, int) for x in shape):
                        tensor['n_bytes'] = math.prod(shape) * 2
        _atomic_write_json(config_path, config)
    return restored


def inherit_mistral5_artifacts(model_dir: Path, output_dir: Path) -> dict:
    """Mistral 5 の `params.json` / `tekken.json` / `LICENSE.md` を出力ディレクトリへ継承し、ライセンス表記を検証する。"""
    copied = []
    for name in ('params.json', 'tekken.json', 'LICENSE.md'):
        src = model_dir / name
        dst = output_dir / name
        if src.is_file():
            if not dst.exists() or src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            copied.append(name)

    license_dst = output_dir / 'LICENSE.md'
    has_attribution = False
    has_commercial_restriction = False
    if license_dst.is_file():
        text = license_dst.read_text(encoding='utf-8', errors='replace')
        has_attribution = '2026 - Mistral' in text
        has_commercial_restriction = (
            'Model as a Service' in text and '1 billion US dollars' in text
        )

    notice = (
        '# Mistral 5 Derivative Weight Notice\n\n'
        '- **Attribution notice:** 2026 - Mistral\n'
        '- **License:** Mistral 5 Ecosystem Open-Weight License (`LICENSE.md`)\n'
        '- **Commercial Restriction (Section 2):** Operating a Model as a Service (MaaS) '
        'business, or use by an organization whose aggregate revenue with affiliates '
        'exceeds 1 billion US dollars over any consecutive 12 months, requires a separate '
        'commercial license from Mistral (<https://mistral.ai/contact/>).\n'
    )
    (output_dir / 'LICENSE_NOTICE.md').write_text(notice, encoding='utf-8')

    return {
        'copied_files': copied,
        'license_file': 'LICENSE.md' if license_dst.is_file() else None,
        'license_name': 'mistral-5-ecosystem-open-weight-license',
        'attribution': '2026 - Mistral',
        'has_source_attribution': has_attribution,
        'has_maas_and_1b_usd_restriction': has_commercial_restriction,
        'notice_file': 'LICENSE_NOTICE.md',
    }


def restore_bf16_lm_head(model_dir: Path, output_dir: Path, *, merged_adapter=False,
                         restore_head=True, restore_mixer=False) -> list[str]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    restored = []
    for path in sorted(output_dir.glob('*.safetensors')):
        if path.name == 'joint_head.safetensors':
            continue
        with safe_open(path, framework='pt', device='cpu') as source:
            names = [
                name for name in source.keys()
                if ((restore_head and (name in ('lm_head.weight', 'output.weight') or name.endswith('.lm_head.weight')))
                    or (restore_mixer and name.startswith(('model.language_model.hyper_connection_mixer.',
                                                            'model.hyper_connection_mixer.'))
                        and name.endswith('.weight')))
                and source.get_slice(name).get_dtype() != 'BF16'
            ]
            metadata = source.metadata()
        if not names:
            continue
        tensors = load_file(path, device='cpu')
        for name in names:
            orig = _find_source_bf16_tensor(model_dir, name)
            if orig is not None and orig.shape != tensors[name].shape:
                raise ValueError(f'原典と変換後の重みの形状が異なります: {name}')
            if orig is None and (model_dir / 'joint_head.safetensors').is_file():
                raise ValueError(f'原典の BF16 重みを復元できません: {name}')
            if merged_adapter and orig is not None and not torch.equal(orig.to(tensors[name].dtype), tensors[name]):
                orig = None
            tensors[name] = orig if orig is not None else tensors[name].to(torch.bfloat16)
        with tempfile.TemporaryDirectory(prefix='.shelf-', dir=output_dir) as temp:
            target = Path(temp) / path.name
            save_file(tensors, str(target), metadata=metadata)
            os.replace(target, path)
        restored.extend(names)

    config_path = output_dir / 'quantization_config.json'
    if restored and config_path.exists():
        restored_set = set(restored)
        config = json.loads(config_path.read_text(encoding='utf-8'))
        for module in config.get('tensor_storage', {}).values():
            for name, tensor in module.get('stored_tensors', {}).items():
                if name in restored_set:
                    tensor['dtype'] = 'torch.bfloat16'
                    shape = tensor.get('shape')
                    if isinstance(shape, list) and all(isinstance(x, int) for x in shape):
                        tensor['n_bytes'] = math.prod(shape) * 2
        _atomic_write_json(config_path, config)
    return restored


def _effective_backend(cli_backend):
    if cli_backend is not None:
        return cli_backend
    env_val = os.environ.get('EXL3_BACKEND')
    return env_val.strip().lower() if env_val and env_val.strip() else 'auto'


_RESUME_METADATA_NAME = 'shelf_quantize_args.json'
_RESUME_FIELD_MAP = {
    'model': 'in_dir',
    'output': 'out_dir',
    'bpw': 'bits',
    'calibration': 'cal_data',
}
_RESUME_PATH_FIELDS = {
    'model', 'output', 'calibration', 'reuse_exl3', 'expert_heat', 'sensitivity_file',
    'h_out', 'kl_mask', 'self_calib',
}
_RESUME_FIELDS = (
    'model', 'output', 'work', 'devices', 'device_ratios', 'bpw', 'head_bits',
    'lm_head_quant', 'embed_quant', 'hc_quant', 'hc_quant_min_layer', 'hc_no_mixer',
    'projection_bpw', 'no_min_attn_shared_5bit', 'reuse_exl3', 'rowblk_mixed',
    'heat_alloc', 'expert_heat', 'sensitivity_file', 'alloc_mode', 'dense_w8',
    'dense_head_w8', 'ple_q8', 'cholesky_precision', 'svh_refit', 'h_out',
    'two_sided_targets', 'h_out_sigma_reg', 'pack_mode', 'assistant_only', 'kl_mask',
    'self_calib', 'self_calib_ratio', 'ngram', 'ngram_model_family', 'threads', 'seed',
    'calibration', 'cal_rows', 'cal_cols', 'sigma_reg', 'low_disk', 'hf_repo',
    'hf_revision', 'adapter', 'adapter_revision', 'checkpoint_dtype', 'no_checkpoint',
    'shard_size',
)
_RESUME_ESSENTIAL_FIELDS = {
    'model', 'bpw', 'head_bits', 'lm_head_quant', 'embed_quant', 'hc_quant',
    'hc_quant_min_layer', 'hc_no_mixer', 'projection_bpw', 'no_min_attn_shared_5bit',
    'reuse_exl3', 'rowblk_mixed', 'heat_alloc', 'expert_heat', 'sensitivity_file',
    'alloc_mode', 'dense_w8', 'dense_head_w8', 'ple_q8', 'cholesky_precision',
    'svh_refit', 'h_out', 'two_sided_targets', 'h_out_sigma_reg', 'pack_mode',
    'assistant_only', 'kl_mask', 'self_calib', 'self_calib_ratio', 'ngram',
    'ngram_model_family', 'seed', 'calibration', 'cal_rows', 'cal_cols', 'sigma_reg',
    'hf_repo', 'hf_revision', 'adapter', 'adapter_revision', 'checkpoint_dtype', 'low_disk',
}
_RESUME_MISSING = object()
_RESUME_WRAPPER_ONLY_FIELDS = {
    'head_bits', 'lm_head_quant', 'embed_quant', 'hc_quant', 'hc_quant_min_layer',
    'hc_no_mixer', 'ngram', 'ngram_model_family', 'ple_q8',
}


def _mark_explicit_options(parser):
    explicit = set()
    actions = parser._option_string_actions
    for token in sys.argv[1:]:
        option = token.split('=', 1)[0]
        action = actions.get(option)
        if action is not None:
            explicit.add(action.dest)
    return explicit


def _json_compatible(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value


def _atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent))
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
            f.flush()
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


def _load_resume_files(work):
    work = Path(work).resolve()
    args_path = work / 'args.json'
    if not args_path.is_file():
        raise ValueError(f'再開に必要な args.json がありません: {args_path}')
    saved = json.loads(args_path.read_text(encoding='utf-8'))
    if not isinstance(saved, dict):
        raise ValueError(f'args.json が object ではありません: {args_path}')
    metadata = saved.get('wrapper_args')
    metadata_path = work / _RESUME_METADATA_NAME
    if metadata is None and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if not isinstance(metadata, dict):
        raise ValueError('ラッパーの保存設定がないため再開できません')
    if saved.get('no_checkpoint') or metadata.get('no_checkpoint'):
        raise ValueError('--no-checkpoint で開始した変換は再開できません')
    for key in ('in_dir', 'out_dir', 'bits', 'seed'):
        if saved.get(key) is None:
            raise ValueError(f'args.json に {key} がありません')
    for field in ('model', 'bpw', 'seed', 'head_bits', 'cholesky_precision', 'svh_refit',
                  'sigma_reg', 'calibration', 'cal_rows', 'cal_cols', 'low_disk'):
        key = _RESUME_FIELD_MAP.get(field, field)
        if field in metadata and key in saved:
            value = metadata[field]
            if value is None:
                value = {'head_bits': 6, 'cal_rows': 250, 'cal_cols': 2048, 'calibration': ''}.get(field)
            if not _resume_values_equal(field, saved[key], value):
                raise ValueError(f'保存済みの設定が一致しません: {field}')
    return saved, metadata


def _saved_resume_value(field, saved, metadata):
    if field in ('devices', 'device_ratios', 'output', 'checkpoint_dtype', 'cal_rows', 'cal_cols', 'shard_size'):
        key = _RESUME_FIELD_MAP.get(field, field)
        if key in saved:
            return saved[key]
    if field in metadata:
        return metadata[field]
    key = _RESUME_FIELD_MAP.get(field, field)
    if key in saved:
        return saved[key]
    if field in saved:
        return saved[field]
    return _RESUME_MISSING


def _coerce_resume_value(field, value):
    if value is _RESUME_MISSING:
        return value
    if field in _RESUME_PATH_FIELDS:
        if value in (None, ''):
            return None
        return Path(value)
    if field == 'device_ratios' and not value:
        return None
    if field in ('devices', 'device_ratios') and isinstance(value, (list, tuple)):
        return ','.join(map(str, value)) if value else None
    if field == 'projection_bpw' and isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return value
    if field == 'projection_bpw' and isinstance(value, dict):
        return [f'{key}={item}' for key, item in value.items()]
    if field in ('bpw', 'sigma_reg', 'h_out_sigma_reg', 'self_calib_ratio') and value is not None:
        return float(value)
    if field in ('seed', 'head_bits', 'hc_quant_min_layer', 'cal_rows', 'cal_cols', 'shard_size') and value is not None:
        return int(value)
    return value


def _resume_values_equal(field, old, new):
    if old is None and field in ('cal_rows', 'cal_cols', 'checkpoint_dtype'):
        old = {'cal_rows': 250, 'cal_cols': 2048, 'checkpoint_dtype': 'fp32'}[field]
    if field in _RESUME_PATH_FIELDS:
        if old in (None, '') or new in (None, ''):
            return old in (None, '') and new in (None, '')
        return Path(old).resolve() == Path(new).resolve()
    return old == new


def _effective_head_pair(model_dir, head_bits, lm_head_quant):
    is_mistral5 = _is_mistral5_model_dir(Path(model_dir)) if model_dir else False
    if lm_head_quant == 'auto':
        if is_mistral5 and head_bits is None:
            return 16, 'int8_w32'
        if head_bits == 16:
            return 16, 'bf16'
        return head_bits or 6, 'exl3'
    if lm_head_quant in ('int8_w32', 'bf16'):
        return 16, lm_head_quant
    return head_bits or 6, lm_head_quant


def _apply_resume_args(args):
    if getattr(args, 'resume', False) is not True:
        return args
    if args.work is None:
        raise ValueError('--resume には --work を指定してください')
    saved, metadata = _load_resume_files(args.work)
    explicit = set(getattr(args, '_explicit_options', ()))
    saved_values = {}
    for field in _RESUME_FIELDS:
        if field == 'work':
            continue
        value = _saved_resume_value(field, saved, metadata)
        if value is _RESUME_MISSING:
            continue
        saved_values[field] = value
        if field in explicit:
            if (field in _RESUME_ESSENTIAL_FIELDS and field not in ('head_bits', 'lm_head_quant')
                    and not _resume_values_equal(field, value, getattr(args, field))):
                raise ValueError(
                    f'--resume で保存済み設定 {field} を変更できません: 保存値={value!r}, 指定値={getattr(args, field)!r}'
                )
            continue
        setattr(args, field, _coerce_resume_value(field, value))
    missing = sorted(_RESUME_WRAPPER_ONLY_FIELDS - saved_values.keys())
    if missing:
        raise ValueError('再開に必要な保存設定がありません: ' + ', '.join(missing))
    if args.no_checkpoint:
        raise ValueError('--resume と --no-checkpoint は併用できません')
    if 'head_bits' in explicit or 'lm_head_quant' in explicit:
        old_model = saved_values.get('model', saved.get('in_dir'))
        old_head = saved_values.get('head_bits', getattr(args, 'head_bits'))
        old_lm = saved_values.get('lm_head_quant', getattr(args, 'lm_head_quant'))
        old_pair = _effective_head_pair(old_model, old_head, old_lm)
        new_pair = _effective_head_pair(args.model, args.head_bits, args.lm_head_quant)
        if old_pair != new_pair:
            raise ValueError(
                f'--resume で head／embedding 形式を変更できません: 保存値={old_pair!r}, 指定値={new_pair!r}'
            )
    if 'devices' in explicit and 'device_ratios' not in explicit:
        old_devices = saved_values.get('devices', saved.get('devices'))
        if not _resume_values_equal('devices', old_devices, args.devices):
            args.device_ratios = None
    return args


def _wrapper_metadata(args, head_bits, lm_head_quant):
    metadata = {
        field: _json_compatible(getattr(args, field))
        for field in _RESUME_FIELDS if hasattr(args, field)
    }
    for field in _RESUME_PATH_FIELDS | {'work'}:
        if metadata.get(field):
            metadata[field] = str(Path(metadata[field]).resolve())
    metadata['head_bits'] = head_bits
    metadata['lm_head_quant'] = lm_head_quant
    return metadata


def _has_exl3_declaration(model_dir: Path) -> bool:
    for fname in ('config.json', 'quantization_config.json'):
        p = model_dir / fname
        if p.is_symlink() or not p.is_file():
            continue
        try:
            obj = json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        candidates = [obj] if fname == 'quantization_config.json' else [
            obj.get('quantization_config'),
            (obj.get('text_config') or {}).get('quantization_config')
            if isinstance(obj.get('text_config'), dict) else None,
        ]
        for cand in candidates:
            if isinstance(cand, dict) and str(cand.get('quant_method', '')).lower() in ('exl3', 'exl3_int8'):
                return True
    return False


def _validate_conversion_dirs(model_dir, work_dir, out_dir, reuse_dir=None):
    import importlib.util
    spec = importlib.util.spec_from_file_location('exl3_low_disk_check', EXT / 'exllamav3/conversion/low_disk.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.validate_conversion_dirs(model_dir, work_dir, out_dir, reuse_dir=reuse_dir)
    return mod


def _should_auto_quantize_qwen4_hc(model_dir: Path) -> bool:
    cfg_path = model_dir / 'config.json'
    if not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    except Exception:
        return False
    if not isinstance(cfg, dict):
        return False
    text = cfg.get('text_config') if isinstance(cfg.get('text_config'), dict) else {}
    mt_root = cfg.get('model_type')
    mt_text = text.get('model_type')
    mt = mt_text if isinstance(mt_text, str) else mt_root
    if mt not in ('qwen4_moe', 'qwen4_moe_text'):
        return False

    def _pick(key: str):
        for src in (text, cfg):
            val = src.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
        return None

    return _pick('num_hidden_layers') == 40 and _pick('hc_lowrank') == 256


PROJECTION_BPW_NAMES = ('gate', 'up', 'down', 'attn_kvo', 'attn_q', 'attn', 'shared_expert')
VALID_HEAD_BITS = (1, 2, 3, 4, 5, 6, 7, 8, 16)
DECISION_HEAD_FILES = ('joint_head.safetensors', 'joint_head_config.json', 'joint_schema_model.py')


def package_decision_head_files(model_dir: Path, output_dir: Path) -> list[str]:
    packaged = []
    if not model_dir.is_dir():
        return packaged
    if not (model_dir / 'joint_head.safetensors').is_file():
        return packaged
    for name in DECISION_HEAD_FILES:
        src = model_dir / name
        if not src.is_file():
            continue
        dst = output_dir / name
        if dst.exists() or dst.is_symlink():
            if dst.is_file() and src.resolve() == dst.resolve():
                packaged.append(name)
                continue
            dst.unlink()
        if name.endswith('.safetensors'):
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)
        packaged.append(name)
    return packaged


def convert(args):
    _apply_resume_args(args)
    import torch
    raw_reuse = getattr(args, 'reuse_exl3', None)
    reuse_exl3 = raw_reuse if isinstance(raw_reuse, (str, os.PathLike)) else None
    no_min_attn_shared_5bit = getattr(args, 'no_min_attn_shared_5bit', False) is True
    head_bits = getattr(args, 'head_bits', None)
    raw_lm_head_quant = getattr(args, 'lm_head_quant', 'auto')
    lm_head_quant = raw_lm_head_quant if isinstance(raw_lm_head_quant, str) else 'auto'
    is_mistral5 = _is_mistral5_model_dir(args.model)
    if lm_head_quant not in ('auto', 'exl3', 'int8_w32', 'bf16'):
        raise ValueError(f'--lm-head-quant は auto / exl3 / int8_w32 / bf16 を指定してください: {lm_head_quant}')
    effective_lm_head_quant = lm_head_quant
    if effective_lm_head_quant == 'auto':
        if is_mistral5 and head_bits is None:
            effective_lm_head_quant = 'int8_w32'
            head_bits = 16
        elif head_bits == 16:
            effective_lm_head_quant = 'bf16'
        else:
            effective_lm_head_quant = 'exl3'
    elif effective_lm_head_quant in ('int8_w32', 'bf16'):
        if head_bits is not None and head_bits != 16:
            raise ValueError(f'--lm-head-quant {effective_lm_head_quant} と --head-bits {head_bits} は併用できません')
        head_bits = 16
    elif effective_lm_head_quant == 'exl3' and head_bits == 16:
        raise ValueError('--lm-head-quant exl3 と --head-bits 16 は併用できません')
    hc_no_mixer = getattr(args, 'hc_no_mixer', False) is True
    dense_w8 = getattr(args, 'dense_w8', False) is True
    dense_head_w8 = getattr(args, 'dense_head_w8', False) is True
    ple_q8 = getattr(args, 'ple_q8', False) is True
    raw_chol = getattr(args, 'cholesky_precision', 'fp64')
    cholesky_precision = raw_chol if isinstance(raw_chol, str) else 'fp64'
    svh_refit = getattr(args, 'svh_refit', True) is not False
    raw_h_out = getattr(args, 'h_out', None)
    h_out = raw_h_out if isinstance(raw_h_out, (str, os.PathLike)) else None
    raw_ts_targets = getattr(args, 'two_sided_targets', 'down_and_dense_out')
    two_sided_targets = raw_ts_targets if isinstance(raw_ts_targets, str) else 'down_and_dense_out'
    raw_h_out_sigma = getattr(args, 'h_out_sigma_reg', None)
    h_out_sigma_reg = raw_h_out_sigma if isinstance(raw_h_out_sigma, (int, float)) and not isinstance(raw_h_out_sigma, bool) else None
    raw_pack_mode = getattr(args, 'pack_mode', 'concat')
    pack_mode = raw_pack_mode if isinstance(raw_pack_mode, str) else 'concat'
    assistant_only = getattr(args, 'assistant_only', False) is True
    raw_kl_mask = getattr(args, 'kl_mask', None)
    kl_mask = raw_kl_mask if isinstance(raw_kl_mask, (str, os.PathLike)) else None
    raw_self_calib = getattr(args, 'self_calib', None)
    self_calib = raw_self_calib if isinstance(raw_self_calib, (str, os.PathLike)) else None
    raw_self_ratio = getattr(args, 'self_calib_ratio', None)
    self_calib_ratio = raw_self_ratio if isinstance(raw_self_ratio, (int, float)) and not isinstance(raw_self_ratio, bool) else None
    raw_sens = getattr(args, 'sensitivity_file', None)
    sensitivity_file = raw_sens if isinstance(raw_sens, (str, os.PathLike)) else None
    raw_alloc_mode = getattr(args, 'alloc_mode', 'legacy')
    alloc_mode = raw_alloc_mode if isinstance(raw_alloc_mode, str) else 'legacy'
    if h_out is not None and args.rowblk_mixed:
        raise ValueError('--h-out と --rowblk-mixed は併用できません')
    if sensitivity_file is not None and (args.heat_alloc or args.expert_heat):
        raise ValueError('--sensitivity-file とルーティング頻度による配分は併用できません')
    if dense_head_w8:
        dense_w8 = True
        if head_bits is None:
            head_bits = 8
    raw_ngram = getattr(args, 'ngram', 'none')
    ngram_mode = raw_ngram if isinstance(raw_ngram, str) else 'none'
    if ple_q8:
        if ngram_mode not in ('none', 'ngram8'):
            raise ValueError(f'--ple-q8 は --ngram {ngram_mode} と同時指定できません')
        ngram_mode = 'ngram8'
    if head_bits is not None and (type(head_bits) is not int or head_bits not in VALID_HEAD_BITS):
        raise ValueError(f'--head-bits は 1〜8 または 16 を指定してください: {head_bits}')
    if cholesky_precision not in ('fp64', 'fp32'):
        raise ValueError(f'--cholesky-precision は fp64 または fp32 を指定してください: {cholesky_precision}')
    if h_out is not None and not Path(h_out).is_file():
        raise ValueError(f'--h-out ファイルが存在しません: {h_out}')
    if h_out_sigma_reg is not None and (not math.isfinite(h_out_sigma_reg) or h_out_sigma_reg < 0.0):
        raise ValueError(f'--h-out-sigma-reg は 0 以上の有限数で指定してください: {h_out_sigma_reg}')
    if pack_mode not in ('concat', 'single-doc'):
        raise ValueError(f'--pack-mode は concat または single-doc を指定してください: {pack_mode}')
    if kl_mask is not None and not Path(kl_mask).is_file():
        raise ValueError(f'--kl-mask ファイルが存在しません: {kl_mask}')
    if self_calib is not None and not Path(self_calib).is_file():
        raise ValueError(f'--self-calib ファイルが存在しません: {self_calib}')
    if self_calib_ratio is not None and (not math.isfinite(self_calib_ratio) or self_calib_ratio <= 0.0 or self_calib_ratio > 1.0):
        raise ValueError(f'--self-calib-ratio は (0, 1] の範囲で指定してください: {self_calib_ratio}')
    if sensitivity_file is not None and not Path(sensitivity_file).is_file():
        raise ValueError(f'--sensitivity-file ファイルが存在しません: {sensitivity_file}')
    if self_calib_ratio is not None and self_calib is None:
        raise ValueError('--self-calib-ratio には --self-calib が必要です')
    if h_out_sigma_reg is not None and h_out is None:
        raise ValueError('--h-out-sigma-reg には --h-out が必要です')
    if alloc_mode == 'optimal' and not (sensitivity_file or args.expert_heat or args.heat_alloc):
        raise ValueError('--alloc-mode optimal には感度ファイルまたはルーティング頻度が必要です')
    if alloc_mode not in ('legacy', 'optimal'):
        raise ValueError(f'--alloc-mode は legacy または optimal を指定してください: {alloc_mode}')
    disk = _validate_conversion_dirs(args.model, args.work, args.output, reuse_dir=reuse_exl3)
    has_head = (args.model / 'joint_head.safetensors').is_file()
    if has_head != (args.model / 'joint_head_config.json').is_file():
        raise ValueError('joint_head.safetensors と joint_head_config.json は両方必要です')
    if has_head and head_bits != 16:
        raise ValueError('joint_head 搭載モデルには --head-bits 16 が必要です')
    if reuse_exl3 is not None:
        if not Path(reuse_exl3).is_dir():
            raise ValueError(f'--reuse-exl3 ディレクトリが存在しません: {reuse_exl3}')
        if args.adapter:
            raise ValueError('--reuse-exl3 と --adapter は同時指定できません')
    if not math.isfinite(args.bpw) or not 1 <= args.bpw <= 8:
        raise ValueError('--bpw は 1 以上 8 以下の有限値で指定してください')
    backend = resolve_backend(_effective_backend(args.backend))
    devices, ratios = resolve_devices(getattr(args, "devices", "0"), getattr(args, "device_ratios", None),
                                     torch.cuda.device_count())
    info = verify_extension(backend)
    if args.hf_repo and ngram_mode != 'none':
        raise ValueError('--hf-repo と --ngram の同時指定は未対応です。ローカル展開後に ngram_quantize.py を実行してください')
    started = datetime.now(timezone.utc).isoformat()
    env = os.environ.copy()
    env.update(SHELF_QUANTIZE_SEED=str(args.seed), OMP_NUM_THREADS=str(args.threads), EXL3_BACKEND=backend)
    cmd = [sys.executable, EXT / 'convert.py', '-i', args.model, '-o', args.output,
           '-w', args.work, '-b', args.bpw, '-cb', 'mul1', '--seed', str(args.seed),
           '--devices', ','.join(map(str, devices))]
    if ratios is not None:
        cmd.extend(['--device-ratios', ','.join(map(str, ratios))])
    if head_bits is not None:
        cmd.extend(['-hb', str(head_bits)])
    projections = {}
    for rule in args.projection_bpw:
        name, value = rule.split("=", 1)
        rate = float(value)
        if name not in PROJECTION_BPW_NAMES or name in projections or rate not in (1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8):
            raise ValueError(f"射影レートの指定が不正です: {rule}")
        projections[name] = rate
    if projections:
        cmd.extend(["--projection-bpw", json.dumps(projections)])
    if no_min_attn_shared_5bit:
        cmd.append("--no-min-attn-shared-5bit")
    if reuse_exl3 is not None:
        cmd.extend(["--reuse-exl3", str(reuse_exl3)])
    if args.heat_alloc:
        cmd.append("--heat-alloc")
    if args.expert_heat:
        heat = json.loads(args.expert_heat.read_text())
        if not isinstance(heat, dict) or not heat or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in heat.values()):
            raise ValueError("expert の頻度は非負の有限数で指定してください")
        cmd.extend(["--expert-heat", json.dumps(heat)])
    if args.rowblk_mixed:
        if args.bpw not in (2.5, 3.5, 4.5) and not any(v in (2.5, 3.5, 4.5) for v in projections.values()):
            raise ValueError("行ブロック配分には半ビットの目標レートを指定してください")
        cmd.append("--rowblk-mixed")
    sigma_reg = getattr(args, "sigma_reg", 0.025)
    for option, value in [('-cd', args.calibration), ('-cr', args.cal_rows), ('-cc', args.cal_cols),
                          ('--sigma-reg', sigma_reg)]:
        if value is not None:
            cmd.extend([option, value])
    for option, value in [('--hf-repo', args.hf_repo), ('--hf-revision', args.hf_revision),
                          ('--adapter', args.adapter), ('--adapter-revision', args.adapter_revision),
                          ('--checkpoint-dtype', args.checkpoint_dtype), ('--shard_size', args.shard_size)]:
        if value is not None:
            cmd.extend([option, value])
    if args.low_disk:
        cmd.append('--low-disk')
    if args.no_checkpoint:
        cmd.append('--no-checkpoint')
    if getattr(args, 'resume', False) is True:
        cmd.append('--resume')
    if cholesky_precision != 'fp64':
        cmd.extend(['--cholesky-precision', cholesky_precision])
    if not svh_refit:
        cmd.append('--no-svh-refit')
    if h_out is not None:
        cmd.extend(['--h-out', str(h_out)])
        if two_sided_targets != 'down_and_dense_out':
            cmd.extend(['--two-sided-targets', two_sided_targets])
        if h_out_sigma_reg is not None:
            cmd.extend(['--h-out-sigma-reg', str(h_out_sigma_reg)])
    if pack_mode != 'concat':
        cmd.extend(['--pack-mode', pack_mode])
    if assistant_only:
        cmd.append('--assistant-only')
    if kl_mask is not None:
        cmd.extend(['--kl-mask', str(kl_mask)])
    if self_calib is not None:
        cmd.extend(['--self-calib', str(self_calib)])
        if self_calib_ratio is not None:
            cmd.extend(['--self-calib-ratio', str(self_calib_ratio)])
    if sensitivity_file is not None:
        cmd.extend(['--sensitivity-file', str(sensitivity_file)])
    if alloc_mode != 'legacy':
        cmd.extend(['--alloc-mode', alloc_mode])
    if dense_w8:
        cmd.append('--dense-w8')
    metadata = _wrapper_metadata(args, head_bits, effective_lm_head_quant)
    metadata['devices'] = ','.join(map(str, devices))
    metadata['device_ratios'] = ','.join(map(str, ratios)) if ratios is not None else None
    env['SHELF_QUANTIZE_WRAPPER_ARGS'] = json.dumps(metadata)
    with disk.staged_output(args.output) as stage:
        env['SHELF_QUANTIZE_STAGE'] = str(stage)
        run(*cmd, env=env)
        normalize_gdn_weights(stage)
        if is_mistral5:
            restore_mistral5_bf16_protected(
                args.model,
                stage,
                restore_head=(head_bits == 16),
            )
        elif head_bits == 16 or hc_no_mixer:
            restore_bf16_lm_head(args.model, stage, merged_adapter=bool(args.adapter),
                                 restore_head=head_bits == 16, restore_mixer=hc_no_mixer)
        if args.embed_quant == 'int8_w32':
            quantize_embed_dir(stage, in_place=True)
        if effective_lm_head_quant == 'int8_w32':
            quantize_lm_head_dir(stage, in_place=True)
        mistral5_license_info = inherit_mistral5_artifacts(args.model, stage) if is_mistral5 else None
        hc_quant = getattr(args, 'hc_quant', 'auto')
        hc_quant_min_layer = getattr(args, 'hc_quant_min_layer', 20)
        should_quantize_hc = (
            hc_quant == 'int8_w32'
            or (hc_quant == 'auto' and _should_auto_quantize_qwen4_hc(stage))
        )
        if should_quantize_hc and has_qwen4_hc_tensors(stage):
            hc_kwargs = {'in_place': True, 'hc_quant_min_layer': hc_quant_min_layer}
            if hc_no_mixer:
                hc_kwargs['include_mixer'] = False
            quantize_qwen4_hc_dir(stage, **hc_kwargs)
            effective_hc_quant = 'int8_w32'
        else:
            effective_hc_quant = 'bf16'
        decision_head_files = package_decision_head_files(args.model, stage)
        if ngram_mode != 'none':
            with tempfile.TemporaryDirectory(prefix='shelf-ngram-', dir=args.work) as temp:
                target = Path(temp) / 'bundle'
                run(sys.executable, QUANT / 'ngram_quantize.py', 'convert', args.model, target,
                    '--profile', ngram_mode, '--model-family', args.ngram_model_family, '--threads', args.threads)
                for item in target.iterdir():
                    dest = stage / item.name
                    if dest.exists():
                        raise FileExistsError(dest)
                    shutil.move(str(item), str(dest))
        run(sys.executable, QUANT / 'validate_exl3.py', stage)
        report = {'model': str(args.model.resolve()), 'output': str(args.output.resolve()),
                  'work': str(args.work.resolve()), 'bpw': args.bpw, 'ngram': ngram_mode,
                  'embed_quant': args.embed_quant, 'devices': devices, 'device_ratios': ratios,
                  'hc_quant': effective_hc_quant,
                  'hc_quant_arg': hc_quant,
                  'hc_quant_min_layer': hc_quant_min_layer,
                  'hc_include_mixer': not hc_no_mixer,
                  'head_bits': head_bits,
                  'lm_head_quant': effective_lm_head_quant,
                  'mistral5_license': mistral5_license_info,
                  'dense_w8': dense_w8,
                  'dense_head_w8': dense_head_w8,
                  'ple_q8': ple_q8,
                  'cholesky_precision': cholesky_precision,
                  'svh_refit': svh_refit,
                  'h_out': str(Path(h_out).resolve()) if h_out is not None else None,
                  'two_sided_targets': two_sided_targets if h_out is not None else None,
                  'h_out_sigma_reg': h_out_sigma_reg,
                  'pack_mode': pack_mode,
                  'assistant_only': assistant_only,
                  'kl_mask': str(Path(kl_mask).resolve()) if kl_mask is not None else None,
                  'self_calib': str(Path(self_calib).resolve()) if self_calib is not None else None,
                  'self_calib_ratio': (self_calib_ratio or 0.25) if self_calib is not None else None,
                  'sensitivity_file': str(Path(sensitivity_file).resolve()) if sensitivity_file is not None else None,
                  'alloc_mode': 'optimal' if sensitivity_file else alloc_mode,
                  'decision_head_files': decision_head_files,
                  'sigma_reg': sigma_reg, 'projection_bpw': projections, 'rowblk_mixed': args.rowblk_mixed,
                  'min_attn_shared_5bit': not no_min_attn_shared_5bit,
                  'reuse_exl3': str(Path(reuse_exl3).resolve()) if reuse_exl3 is not None else None,
                  'heat_alloc': args.heat_alloc, 'expert_heat': str(args.expert_heat) if args.expert_heat else None,
                  'ngram_model_family': args.ngram_model_family, 'threads': args.threads,
                  'seed': args.seed, 'low_disk': args.low_disk, 'hf_repo': args.hf_repo,
                  'hf_revision': args.hf_revision, 'adapter': args.adapter, 'adapter_revision': args.adapter_revision,
                  'checkpoint_dtype': args.checkpoint_dtype or ('bf16' if args.low_disk else 'fp32'),
                  'no_checkpoint': args.no_checkpoint,
                  'shard_size': args.shard_size or 8192,
                  'calibration': str(args.calibration.resolve()) if args.calibration else 'bundled',
                  'cal_rows': args.cal_rows or 250, 'cal_cols': args.cal_cols or 2048,
                  'shelf_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                  'source_commit': 'b922ccbd558237b13cc2e3bb25b87bc7cb2cbfe3',
                  'pytorch': torch.__version__, 'backend': backend, 'cuda': torch.version.cuda,
                  'rocm': torch.version.hip, 'extension': info,
                  'started_at': started, 'finished_at': datetime.now(timezone.utc).isoformat()}
        _atomic_write_json(stage / 'quantize_report.json', report)
    if args.low_disk:
        disk.validate_conversion_dirs(args.model, args.work, args.output, reuse_dir=reuse_exl3)
        for name in ('ckpt', 'ckpt_old', 'ckpt_new', 'qtensors'):
            disk.safe_rmtree(args.work / name, model_dir=args.model, work_dir=args.work)


def quality(args):
    cfg_path = args.reference / 'config.json'
    if not cfg_path.is_file():
        cfg_path = args.reference / 'params.json'
    with cfg_path.open() as f:
        config = json.load(f)
    vocab = config.get('vocab_size') or config.get('text_config', {}).get('vocab_size')
    if not isinstance(vocab, int) or vocab <= 0:
        raise ValueError('参照モデルの vocab_size を取得できません')
    with tempfile.TemporaryDirectory(prefix='shelf-quality-') as temp:
        baseline, candidate = Path(temp) / 'bf16.dump', Path(temp) / 'candidate.dump'
        common = ['quality', '--tokens-file', args.tokens, '--context', args.context,
                  '--positions', args.token_count, '--prefill-chunk', max(256, args.context),
                  '--arena-gib', 'auto', '--device', args.device, '--kv-cache-dtype', 'bf16']
        run(args.bench, *common, '--model-dir', args.reference, '--dump', baseline)
        print(f'語彙サイズ: {vocab}', flush=True)
        run(args.bench, *common, '--model-dir', args.model, '--dump', candidate, '--compare', baseline)


def _run_int8_w32_subcommand(args, parser, fn, label):
    model_arg = args.model or args.model_pos
    if not model_arg:
        parser.error(f'{label} には --model または位置引数でモデルディレクトリを指定してください')
    validator_fn = None
    if not args.no_validate:
        from validate_exl3 import validate
        require_exl3 = _has_exl3_declaration(Path(model_arg))
        validator_fn = lambda d: validate(d, require_exl3=require_exl3)
    t0 = time.monotonic()
    res = fn(
        model_arg,
        out_dir=args.out_dir,
        in_place=args.in_place,
        validator=validator_fn,
    )
    elapsed = time.monotonic() - t0
    if res.get('stale_old_shards'):
        print(
            f"警告: 切替完了後に不要な旧シャードの削除に失敗しました: {res['stale_old_shards']}",
            file=sys.stderr,
        )
    before_mb = res['before_bytes'] / (1024 * 1024)
    after_mb = res['after_bytes'] / (1024 * 1024)
    print(
        f"{label} 完了: {res['model_dir']} "
        f"({before_mb:.1f} MiB -> {after_mb:.1f} MiB, {elapsed:.2f}s)"
    )


def main():
    p = argparse.ArgumentParser(description='EXL3-INT8 mul24 量子化ツール')
    sub = p.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build-ext', help='ROCm / CUDA 拡張をビルドして検証')
    build.add_argument('--backend', choices=['auto', 'rocm', 'cuda'], default=None)
    c = sub.add_parser('convert', aliases=['quantize'], allow_abbrev=False, help='モデルを量子化して検証')
    c.add_argument('--backend', choices=['auto', 'rocm', 'cuda'], default=None)
    for name in ('model', 'output', 'work'):
        c.add_argument('--' + name, type=Path, required=False)
    c.add_argument('--devices', default='0', help='使用する GPU 番号の一覧または auto（既定は 0）')
    c.add_argument('--device-ratios', help='GPU ごとの相対的な処理速度をカンマ区切りで指定')
    c.add_argument('--bpw', type=float, required=False)
    c.add_argument('--head-bits', type=int, default=None,
                   help='出力層 (lm_head / output) のビット幅 (1〜8 または 16 で BF16 保持、既定: convert.py の 6)')
    c.add_argument('--lm-head-quant', choices=('auto', 'exl3', 'int8_w32', 'bf16'), default='auto',
                   help='出力層 (lm_head / output) の保存形式 (既定: auto = Mistral 5 は int8_w32、その他は --head-bits に従う。bf16 で比較切替可)')
    c.add_argument('--embed-quant', choices=('int8_w32', 'bf16'), default='int8_w32',
                   help='embed_tokens の保存形式 (既定: int8_w32)')
    c.add_argument('--hc-quant', choices=('auto', 'int8_w32', 'bf16'), default='auto',
                   help='Qwen4 HyperConnection (input_mix_weight_{down,up}) の保存形式 (既定: auto = Qwen4-35B-A3B 構成のみ int8_w32)')
    c.add_argument('--hc-quant-min-layer', type=int, default=20,
                   help='int8_w32 化する Qwen4 HyperConnection の最小層番号 (既定: 20)')
    c.add_argument('--hc-no-mixer', action='store_true',
                   help='Qwen4 の最終 hyper_connection_mixer を int8_w32 化せず BF16 維持する')
    c.add_argument('--projection-bpw', metavar='射影=bpw', action='append', default=[],
                   help='gate、up、down、shared_expert、主幹 self_attn の attn / attn_q / attn_kvo のレートを個別に指定。繰り返し指定できます')
    c.add_argument('--no-min-attn-shared-5bit', action='store_true',
                   help='既定の self_attn（indexer 除く）および shared_expert の 5-bit 最低保護を無効化')
    c.add_argument('--reuse-exl3', type=Path, default=None,
                   help='同じ元モデル・out_scales の EXL3-INT8 から、ビット幅と格納形式が一致する線形重みを再利用')
    c.add_argument('--rowblk-mixed', action='store_true', help='128 出力行ごとに再構成誤差でビットを配分')
    heat = c.add_mutually_exclusive_group()
    heat.add_argument('--heat-alloc', action='store_true', help='校正コーパスのルーティング回数で expert に配分')
    heat.add_argument('--expert-heat', type=Path, help='expert の完全名から頻度を引く JSON ファイル')
    c.add_argument('--sensitivity-file', type=Path, default=None,
                   help='2 点の FP32 KL またはテンソル別感度を記録した JSON による予算内のビット配分')
    c.add_argument('--alloc-mode', choices=('legacy', 'optimal'), default='legacy',
                   help='ビット配分ソルバー方式 (legacy / optimal、既定: legacy)')
    c.add_argument('--dense-w8', action='store_true',
                   help='ルーテッド expert 以外の Dense 主幹線形層を 8 bpw で保護')
    c.add_argument('--dense-head-w8', action='store_true',
                   help='Dense 主幹線形層および lm_head（--head-bits 未指定時）を 8 bpw で保護')
    c.add_argument('--ple-q8', action='store_true',
                   help='PLE / N-gram 埋め込みテーブルを 8-bit 行スケール形式 (ngram8) で量子化')
    c.add_argument('--cholesky-precision', choices=('fp64', 'fp32'), default='fp64',
                   help='Hessian Cholesky / block-LDL の計算精度 (既定: fp64)')
    svh_grp = c.add_mutually_exclusive_group()
    svh_grp.add_argument('--svh-refit', dest='svh_refit', action='store_true', default=True,
                         help='LDLQ 完了後に Hessian 重み付き閉形式で出力行スケール (svh) を再適合 (既定: 有効)')
    svh_grp.add_argument('--no-svh-refit', dest='svh_refit', action='store_false',
                         help='LDLQ 後の出力行スケール (svh) 再適合を無効化')
    c.add_argument('--h-out', type=Path, default=None,
                   help='両側 LDLQ 用の共有 [D, D] 出力側 Hessian safetensors ファイル')
    c.add_argument('--two-sided-targets', choices=('down', 'dense_out', 'down_and_dense_out', 'all'),
                   default='down_and_dense_out',
                   help='両側 LDLQ を適用する射影対象 (既定: down_and_dense_out)')
    c.add_argument('--h-out-sigma-reg', type=float, default=None,
                   help='出力側 Hessian H_out の対角減衰係数 (省略時は --sigma-reg を使用)')
    c.add_argument('--pack-mode', choices=('concat', 'single-doc'), default='concat',
                   help='キャリブレーション行のパッキング方式 (concat / single-doc、既定: concat)')
    c.add_argument('--assistant-only', action='store_true',
                   help='キャリブレーションの Hessian / KL マスクを assistant 応答トークンのみに限定')
    c.add_argument('--kl-mask', type=Path, default=None,
                   help='トークン単位 KL / 損失マスクファイル (.safetensors または .pt)')
    c.add_argument('--self-calib', type=Path, default=None,
                   help='自己生成応答コーパス (.safetensors / .jsonl / .json) をキャリブレーションへ混入')
    c.add_argument('--self-calib-ratio', type=float, default=None,
                   help='--self-calib から採用する校正行比率 (0, 1] (既定: 0.25)')
    c.add_argument('--ngram', choices=['none', 'ngram4', 'ngram5', 'ngram6', 'ngram8'], default='none')
    c.add_argument('--ngram-model-family', choices=['auto', 'hy4', 'qwen4exp'], default='auto')
    c.add_argument('--threads', type=int, default=8)
    c.add_argument('--seed', type=int, default=0)
    c.add_argument('--calibration', type=Path)
    c.add_argument('--cal-rows', type=int)
    c.add_argument('--cal-cols', type=int)
    c.add_argument('--sigma-reg', type=float, choices=(0.01, 0.025), default=0.025)
    c.add_argument('--low-disk', action='store_true')
    c.add_argument('--hf-repo')
    c.add_argument('--hf-revision')
    c.add_argument('--adapter')
    c.add_argument('--adapter-revision')
    c.add_argument('--checkpoint-dtype', choices=['fp32', 'bf16', 'fp16'])
    c.add_argument('--no-checkpoint', action='store_true')
    c.add_argument('--resume', action='store_true')
    c.add_argument('--shard-size', type=int)
    d = sub.add_parser('distill', help='Qwen3.5 系の量子化済みモデルのスケールと Norm を KL 蒸留')
    for name in ('model', 'bundle', 'output'):
        d.add_argument('--' + name, type=Path, required=True)
    d.add_argument('--seed', type=int, default=52)
    d.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    d.add_argument('--gpu-linear-gib', type=float, help='GPU に常駐させる主幹の線形重みの上限（GiB）')
    v = sub.add_parser('validate', help='bundle を検証')
    v.add_argument('bundle', type=Path)
    v.add_argument('--allow-non-exl3', action='store_true', help='EXL3 テンソルを含まない int8_w32 モデルも検査')
    q = sub.add_parser('quality', help='BF16 と KLD / top-1 を比較')
    q.add_argument('--model', type=Path, required=True)
    q.add_argument('--reference', type=Path, required=True)
    q.add_argument('--tokens', type=Path, required=True)
    q.add_argument('--token-count', type=int, required=True)
    q.add_argument('--context', type=int, default=256)
    q.add_argument('--device', type=int, default=0)
    q.add_argument('--bench', type=Path, default=ROOT / 'build/shelf-bench')
    qe = sub.add_parser('quantize-embed', help='既存モデルの embed_tokens を int8_w32 へ事前量子化')
    qe.add_argument('model_pos', nargs='?', type=Path, help='モデルディレクトリ')
    qe.add_argument('--model', dest='model', type=Path, help='モデルディレクトリ')
    qe_dst = qe.add_mutually_exclusive_group(required=True)
    qe_dst.add_argument('--out-dir', type=Path, help='出力ディレクトリ (他シャードはハードリンクで再利用)')
    qe_dst.add_argument('--in-place', action='store_true', help='対象シャードを原子的置換で直接更新')
    qe.add_argument('--no-validate', action='store_true', help='変換後の検証を省略')
    qc = sub.add_parser(
        'quantize-dflash2-codebooks',
        aliases=['quantize-codebooks'],
        help='DFlash2 の candidate_selector codebook を int8_w32 へ事前量子化',
    )
    qc.add_argument('model_pos', nargs='?', type=Path, help='DFlash2 モデルディレクトリ')
    qc.add_argument('--model', dest='model', type=Path, help='DFlash2 モデルディレクトリ')
    qc_dst = qc.add_mutually_exclusive_group(required=True)
    qc_dst.add_argument('--out-dir', type=Path, help='出力ディレクトリ (他シャードはハードリンクで再利用)')
    qc_dst.add_argument('--in-place', action='store_true', help='対象シャードを原子的置換で直接更新')
    qc.add_argument('--no-validate', action='store_true', help='変換後の検証を省略')
    qi = sub.add_parser(
        'quantize-inkling2-int8',
        aliases=['quantize-inkling2-int8w32'],
        help='Inkling-2 の attn.gate_attn と controllers を int8_w32 へ事前量子化',
    )
    qi.add_argument('model_pos', nargs='?', type=Path, help='Inkling-2 モデルディレクトリ')
    qi.add_argument('--model', '--model-dir', dest='model', type=Path, help='Inkling-2 モデルディレクトリ')
    qi_dst = qi.add_mutually_exclusive_group(required=True)
    qi_dst.add_argument('--out-dir', type=Path, help='出力ディレクトリ (他シャードはハードリンクで再利用)')
    qi_dst.add_argument('--in-place', action='store_true', help='対象シャードを原子的置換で直接更新')
    qi.add_argument('--no-validate', action='store_true', help='変換後の検証を省略')
    qh = sub.add_parser(
        'quantize-qwen4-hc',
        aliases=['quantize-hc'],
        help='Qwen4 HyperConnection の input_mix_weight_{down,up} を int8_w32 へ事前量子化',
    )
    qh.add_argument('model_pos', nargs='?', type=Path, help='Qwen4 モデルディレクトリ')
    qh.add_argument('--model', '--model-dir', dest='model', type=Path, help='Qwen4 モデルディレクトリ')
    qh_dst = qh.add_mutually_exclusive_group(required=True)
    qh_dst.add_argument('--out-dir', type=Path, help='出力ディレクトリ (他シャードはハードリンクで再利用)')
    qh_dst.add_argument('--in-place', action='store_true', help='対象シャードを原子的置換で直接更新')
    qh.add_argument('--hc-quant-min-layer', type=int, default=20,
                    help='int8_w32 化する最小層番号 (既定: 20、L0..min-1 は元 dtype を維持)')
    qh.add_argument('--no-mixer', action='store_false', dest='include_mixer', default=True,
                    help='model.language_model.hyper_connection_mixer を変換対象から除外')
    qh.add_argument('--no-validate', action='store_true', help='変換後の検証を省略')
    args = p.parse_args()
    if args.command in ('convert', 'quantize'):
        args._explicit_options = _mark_explicit_options(c)
    if args.command == 'build-ext':
        requested_backend = _effective_backend(args.backend)
        if requested_backend not in ('auto', 'rocm', 'cuda'):
            p.error('EXL3_BACKEND は auto、rocm、cuda のいずれかにしてください')
        run(sys.executable, EXT / 'build_ext.py', '--backend', requested_backend)
    elif args.command == 'distill':
        from distillation import distill
        distill(args)
    elif args.command == 'validate':
        val_cmd = [sys.executable, QUANT / 'validate_exl3.py', args.bundle]
        if args.allow_non_exl3:
            val_cmd.append('--allow-non-exl3')
        run(*val_cmd)
    elif args.command in ('convert', 'quantize'):
        if args.resume:
            if args.work is None:
                p.error('--resume には --work を指定してください')
        else:
            missing = [name for name in ('model', 'output', 'work', 'bpw') if getattr(args, name) is None]
            if missing:
                p.error('convert には --model / --output / --work / --bpw が必要です: ' + ', '.join(missing))
        if args.threads < 1 or args.seed < 0 or (args.shard_size is not None and args.shard_size < 1):
            p.error('threads と shard-size は正数、seed は 0 以上にしてください')
        try:
            convert(args)
        except DeviceSelectionError as e:
            p.error(str(e))
    elif args.command == 'quantize-embed':
        _run_int8_w32_subcommand(args, p, quantize_embed_dir, 'quantize-embed')
    elif args.command in ('quantize-dflash2-codebooks', 'quantize-codebooks'):
        _run_int8_w32_subcommand(
            args, p, quantize_dflash2_codebooks_dir, 'quantize-dflash2-codebooks'
        )
    elif args.command in ('quantize-inkling2-int8', 'quantize-inkling2-int8w32'):
        _run_int8_w32_subcommand(
            args, p, quantize_inkling2_int8_dir, 'quantize-inkling2-int8'
        )
    elif args.command in ('quantize-qwen4-hc', 'quantize-hc'):
        _run_int8_w32_subcommand(
            args,
            p,
            lambda m, **kw: quantize_qwen4_hc_dir(
                m,
                hc_quant_min_layer=args.hc_quant_min_layer,
                include_mixer=args.include_mixer,
                **kw,
            ),
            'quantize-qwen4-hc',
        )
    else:
        quality(args)


if __name__ == '__main__':
    main()
