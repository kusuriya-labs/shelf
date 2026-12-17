from collections.abc import Callable
import contextlib
import errno
import fcntl
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import warnings
import zlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INT8_W32_BLOCK = 32
INT8_W32_MAX = 127.0
INT8_W32_MIN_SCALE = 2.0 ** -24
EMBED_TENSOR_CANDIDATES = (
    'model.language_model.embed_tokens.weight',
    'model.embed_tokens.weight',
    'model.llm.embed.weight',
    'tok_embeddings.weight',
)
LM_HEAD_TENSOR_CANDIDATES = (
    'lm_head.weight',
    'output.weight',
)
DFLASH2_CODEBOOK_KEYS = (
    'candidate_selector.predecessor_codebook',
    'candidate_selector.successor_codebook',
)
_INKLING2_GATE_ATTN_RE = re.compile(r'^model\.llm\.layers\.(\d+)\.attn\.gate_attn$')
_INKLING2_CTRL_RE = re.compile(
    r'^model\.llm\.layers\.(\d+)\.controllers\.(attn|k|v|mlp)\.(down|gain|forget)_weight$'
)
_QWEN4_HC_LAYER_RE = re.compile(
    r'^((?:model\.language_model|model)\.layers\.(\d+)\.(?:attn|mlp)_hyper_connection\.input_mix_weight_(?:down|up))$'
)
_QWEN4_HC_MIXER_RE = re.compile(
    r'^((?:model\.language_model|model)\.hyper_connection_mixer\.input_mix_weight_(?:down|up))$'
)
_TORCH_DTYPE_NAMES = {
    torch.bool: 'torch.bool',
    torch.uint8: 'torch.uint8',
    torch.int8: 'torch.int8',
    torch.int16: 'torch.int16',
    torch.float16: 'torch.float16',
    torch.bfloat16: 'torch.bfloat16',
    torch.int32: 'torch.int32',
    torch.float32: 'torch.float32',
    torch.int64: 'torch.int64',
    torch.float64: 'torch.float64',
}


def strip_weight_suffix(name: str) -> str:
    if name.endswith('.weight'):
        return name[:-len('.weight')]
    return name


def is_embed_prefix(prefix: str) -> bool:
    return (
        prefix in ('model.language_model.embed_tokens', 'model.embed_tokens', 'model.llm.embed', 'tok_embeddings')
        or prefix.endswith(('.embed_tokens', '.tok_embeddings'))
        or (prefix.endswith('.embed') and not prefix.endswith(('.patch_embed', '.pos_embed')))
    )


def is_lm_head_prefix(prefix: str) -> bool:
    return prefix in ('lm_head', 'output') or prefix.endswith('.lm_head')


def find_embed_prefixes_in_names(names) -> list[str]:
    found = []
    seen = set()
    for name in names:
        prefix = None
        if name in EMBED_TENSOR_CANDIDATES:
            prefix = strip_weight_suffix(name)
        elif name.endswith(('.embed_tokens.weight', '.tok_embeddings.weight')):
            prefix = strip_weight_suffix(name)
        elif name.endswith('.embed.weight') and not name.endswith(('.patch_embed.weight', '.pos_embed.weight')):
            prefix = strip_weight_suffix(name)
        elif name.endswith((
            '.embed_tokens.int8_w32',
            '.embed_tokens.int8_w32_scales',
            '.tok_embeddings.int8_w32',
            '.tok_embeddings.int8_w32_scales',
        )) or name in ('tok_embeddings.int8_w32', 'tok_embeddings.int8_w32_scales'):
            prefix = name.rsplit('.', 1)[0]
        elif name.endswith('.embed.int8_w32') or name.endswith('.embed.int8_w32_scales'):
            cand = name.rsplit('.', 1)[0]
            if not cand.endswith(('.patch_embed', '.pos_embed')):
                prefix = cand
        if prefix is not None and prefix not in seen:
            seen.add(prefix)
            found.append(prefix)
    return found


def find_lm_head_prefixes_in_names(names) -> list[str]:
    found = []
    seen = set()
    for name in names:
        prefix = None
        if name in LM_HEAD_TENSOR_CANDIDATES or name.endswith('.lm_head.weight'):
            prefix = strip_weight_suffix(name)
        elif name in (
            'lm_head.int8_w32',
            'lm_head.int8_w32_scales',
            'output.int8_w32',
            'output.int8_w32_scales',
        ) or name.endswith(('.lm_head.int8_w32', '.lm_head.int8_w32_scales')):
            prefix = name.rsplit('.', 1)[0]
        if prefix is not None and prefix not in seen:
            seen.add(prefix)
            found.append(prefix)
    return found


def find_dflash2_codebook_prefixes_in_names(names) -> list[str]:
    found = []
    seen = set()
    for name in names:
        prefix = None
        if name in DFLASH2_CODEBOOK_KEYS:
            prefix = name
        else:
            for cb in DFLASH2_CODEBOOK_KEYS:
                if name in (f'{cb}.int8_w32', f'{cb}.int8_w32_scales'):
                    prefix = cb
                    break
        if prefix is not None and prefix not in seen:
            seen.add(prefix)
            found.append(prefix)
    return found


def is_inkling2_int8_key(name: str) -> bool:
    if name.endswith('.weight'):
        return bool(_INKLING2_GATE_ATTN_RE.match(name[:-len('.weight')]))
    return bool(_INKLING2_CTRL_RE.match(name))


def find_inkling2_int8_keys_in_names(names) -> list[str]:
    found = []
    seen = set()
    for name in names:
        canonical = None
        if is_inkling2_int8_key(name):
            canonical = name
        elif name.endswith('.int8_w32'):
            base = name[:-len('.int8_w32')]
            if _INKLING2_GATE_ATTN_RE.match(base):
                canonical = f'{base}.weight'
            elif _INKLING2_CTRL_RE.match(base):
                canonical = base
        elif name.endswith('.int8_w32_scales'):
            base = name[:-len('.int8_w32_scales')]
            if _INKLING2_GATE_ATTN_RE.match(base):
                canonical = f'{base}.weight'
            elif _INKLING2_CTRL_RE.match(base):
                canonical = base
        if canonical is not None and canonical not in seen:
            seen.add(canonical)
            found.append(canonical)
    return found


def find_qwen4_hc_keys_in_names(
    names,
    *,
    hc_quant_min_layer: int = 20,
    include_mixer: bool = True,
) -> list[str]:
    if hc_quant_min_layer < 0:
        raise ValueError(f'hc_quant_min_layer は 0 以上にしてください: {hc_quant_min_layer}')
    found = []
    seen = set()
    for name in names:
        if name.endswith('.weight'):
            cand = name[:-len('.weight')]
        elif name.endswith('.int8_w32'):
            cand = name[:-len('.int8_w32')]
        elif name.endswith('.int8_w32_scales'):
            cand = name[:-len('.int8_w32_scales')]
        else:
            continue
        prefix = None
        m_layer = _QWEN4_HC_LAYER_RE.match(cand)
        if m_layer is not None:
            if int(m_layer.group(2)) >= hc_quant_min_layer:
                prefix = m_layer.group(1)
        elif include_mixer:
            m_mixer = _QWEN4_HC_MIXER_RE.match(cand)
            if m_mixer is not None:
                prefix = m_mixer.group(1)
        if prefix is not None:
            canonical = f'{prefix}.weight'
            if canonical not in seen:
                seen.add(canonical)
                found.append(canonical)
    return found


def has_qwen4_hc_tensors(model_dir: Path | str) -> bool:
    src_dir = Path(model_dir)
    index_path = src_dir / 'model.safetensors.index.json'
    if index_path.exists():
        index_obj = json.loads(index_path.read_text(encoding='utf-8'))
        weight_map = index_obj.get('weight_map')
        names = weight_map.keys() if isinstance(weight_map, dict) else ()
    else:
        single = src_dir / 'model.safetensors'
        if not single.exists():
            return False
        with safe_open(str(single), framework='pt', device='cpu') as f:
            names = list(f.keys())
    return bool(find_qwen4_hc_keys_in_names(names, hc_quant_min_layer=0, include_mixer=True))


def quantize_bf16_to_int8_w32_host(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.ndim != 2:
        raise ValueError(f'int8_w32 量子化対象は 2 次元テンソルのみです: shape={tuple(weight.shape)}')
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if rows <= 0 or cols <= 0 or (cols % INT8_W32_BLOCK) != 0:
        raise ValueError(
            f'int8_w32 の形状が不正です (rows > 0 かつ cols % 32 == 0 必須): shape={tuple(weight.shape)}'
        )
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f'int8_w32 量子化は BF16/F16/F32 のみ対応です: dtype={weight.dtype}')

    blocks_per_row = cols // INT8_W32_BLOCK
    codes_out = torch.empty((rows, cols), dtype=torch.int8, device='cpu')
    scales_out = torch.empty((rows, blocks_per_row), dtype=torch.float16, device='cpu')

    chunk_rows = 4096
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        chunk = weight[start:end].detach().cpu().to(torch.float32).contiguous()
        if not torch.isfinite(chunk).all():
            raise ValueError('int8_w32 量子化対象テンソルに NaN/Inf が含まれています')
        grouped = chunk.view(end - start, blocks_per_row, INT8_W32_BLOCK)
        amax = grouped.abs().amax(dim=-1)
        raw = amax / INT8_W32_MAX
        scale_f32 = torch.where(
            amax > 0.0,
            torch.clamp(raw, min=INT8_W32_MIN_SCALE),
            torch.ones_like(raw),
        )
        stored_scales = scale_f32.to(torch.float16)
        stored_f32 = stored_scales.to(torch.float32)
        if not torch.isfinite(stored_f32).all() or (stored_f32 <= 0.0).any():
            raise ValueError('int8_w32 scale が FP16 の範囲を超過しました (scale overflow)')
        inv = 1.0 / stored_f32
        q = torch.clamp(torch.round(grouped * inv.unsqueeze(-1)), -INT8_W32_MAX, INT8_W32_MAX).to(torch.int8)
        codes_out[start:end] = q.view(end - start, cols)
        scales_out[start:end] = stored_scales

    return codes_out.contiguous(), scales_out.contiguous()


def validate_int8_w32_pair(codes: torch.Tensor, scales: torch.Tensor, prefix: str) -> None:
    if codes.dtype != torch.int8:
        raise ValueError(f'{prefix}.int8_w32 の dtype が int8 ではありません: {codes.dtype}')
    if scales.dtype != torch.float16:
        raise ValueError(f'{prefix}.int8_w32_scales の dtype が float16 ではありません: {scales.dtype}')
    if codes.ndim != 2 or scales.ndim != 2:
        raise ValueError(f'{prefix} の int8_w32 ランクが 2 ではありません')
    rows, cols = int(codes.shape[0]), int(codes.shape[1])
    if rows <= 0 or cols <= 0 or (cols % INT8_W32_BLOCK) != 0:
        raise ValueError(f'{prefix}.int8_w32 の形状が不正です: {tuple(codes.shape)}')
    expected_scales = (rows, cols // INT8_W32_BLOCK)
    if tuple(scales.shape) != expected_scales:
        raise ValueError(
            f'{prefix}.int8_w32_scales の形状不一致: actual={tuple(scales.shape)} expected={expected_scales}'
        )
    scales_f = scales.to(torch.float32)
    if not torch.isfinite(scales_f).all() or (scales_f < 0.0).any():
        raise ValueError(f'{prefix}.int8_w32_scales に非有限値または負値が含まれています')


def _current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _new_file_mode() -> int:
    return 0o666 & ~_current_umask()


def _new_dir_mode() -> int:
    return 0o777 & ~_current_umask()


def _ensure_safe_path(path: Path, root: Path, *, allow_missing: bool = False) -> Path:
    if path.is_symlink():
        raise ValueError(f'シンボリックリンクは許可されていません: {path}')
    if not allow_missing and not path.exists():
        raise FileNotFoundError(f'ファイルが見つかりません: {path}')
    resolved_root = root.resolve(strict=True)
    candidate = path.resolve(strict=not allow_missing)
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f'ルート外のパスは許可されていません: {path}') from exc
    return path


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def _reject_symlinks_recursive(root: Path) -> None:
    if root.is_symlink():
        raise ValueError(f'モデルディレクトリにシンボリックリンクは使用できません: {root}')
    for dirpath, dirnames, filenames in os.walk(
        root, topdown=True, followlinks=False, onerror=_raise_walk_error
    ):
        base = Path(dirpath)
        for d in dirnames:
            p = base / d
            if p.is_symlink():
                raise ValueError(f'モデルディレクトリ配下にシンボリックリンクが存在します: {p}')
        for fn in filenames:
            p = base / fn
            if p.is_symlink():
                raise ValueError(f'モデルディレクトリ配下にシンボリックリンクが存在します: {p}')


def _reject_existing_symlink_prefixes(path: Path) -> None:
    cur = Path(os.path.abspath(os.fspath(path)))
    while True:
        if cur.is_symlink():
            raise ValueError(f'出力パスにシンボリックリンクは使用できません: {cur}')
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def _resolve_output_candidate(dst_dir: Path) -> tuple[Path, Path]:
    _reject_existing_symlink_prefixes(dst_dir)
    norm_dst = Path(os.path.normpath(os.path.abspath(os.fspath(dst_dir))))
    _reject_existing_symlink_prefixes(norm_dst)
    if dst_dir.is_symlink() or dst_dir.exists() or norm_dst.is_symlink() or norm_dst.exists():
        raise ValueError(
            f'出力ディレクトリは既に存在するかシンボリックリンクです (新規ディレクトリを指定してください): {dst_dir}'
        )
    cur = norm_dst
    tail: list[str] = []
    while True:
        if cur.is_symlink():
            raise ValueError(f'出力パスにシンボリックリンクは使用できません: {cur}')
        if cur.exists():
            resolved = Path(os.path.realpath(cur))
            if tail:
                resolved = Path(os.path.normpath(os.path.join(resolved, *reversed(tail))))
            return norm_dst, resolved
        parent = cur.parent
        if parent == cur:
            return norm_dst, norm_dst
        tail.append(cur.name)
        cur = parent


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _validate_rel_shard(shard: str) -> None:
    p = Path(shard)
    if p.is_absolute() or p.name != shard or shard in ('', '.', '..') or not shard.endswith('.safetensors'):
        raise ValueError(f'不正な shard 名です: {shard}')


def _fresh_int8_shard_name(old_shard: str, reserved: set[str]) -> str:
    stem = old_shard[:-len('.safetensors')] if old_shard.endswith('.safetensors') else old_shard
    candidate = f'{stem}.int8_w32.safetensors'
    if candidate not in reserved:
        return candidate
    idx = 2
    while True:
        candidate = f'{stem}.int8_w32_{idx}.safetensors'
        if candidate not in reserved:
            return candidate
        idx += 1


def _stage_bytes_file(target: Path, data: bytes, *, mode: int | None = None) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{target.name}.tmp.', dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, _new_file_mode() if mode is None else mode)
        return tmp_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _stage_safetensors_file(
    target: Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict | None,
    *,
    mode: int | None = None,
) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{target.name}.tmp.', dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(tensors, str(tmp_path), metadata=metadata or None)
        with open(tmp_path, 'rb') as f:
            os.fsync(f.fileno())
        os.chmod(tmp_path, _new_file_mode() if mode is None else mode)
        return tmp_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _create_backup_file(target: Path) -> Path:
    mode = stat.S_IMODE(target.stat().st_mode)
    fd, bak_name = tempfile.mkstemp(prefix=f'.{target.name}.bak.', dir=str(target.parent))
    os.close(fd)
    bak_path = Path(bak_name)
    bak_path.unlink(missing_ok=True)
    try:
        try:
            os.link(target, bak_path)
            return bak_path
        except OSError:
            shutil.copy2(target, bak_path)
            os.chmod(bak_path, mode)
            return bak_path
    except BaseException:
        bak_path.unlink(missing_ok=True)
        raise


@contextlib.contextmanager
def _acquire_dir_lock(src_dir: Path):
    fd = os.open(str(src_dir), os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BlockingIOError(
                errno.EWOULDBLOCK,
                f'別の --in-place 変換が既にこのディレクトリで実行中です: {src_dir}',
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


def _copy_or_link_file(src: Path, dst: Path, *, allow_hardlink: bool, umask: int | None = None) -> None:
    if dst.exists():
        dst.unlink()
    mask = _current_umask() if umask is None else umask
    src_mode = stat.S_IMODE(src.stat().st_mode)
    if allow_hardlink and (src_mode & mask) == 0:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copyfile(src, dst)
    os.chmod(dst, (src_mode & 0o666) & ~mask)


def _copy_tree_respecting_umask(src_tree: Path, dst_tree: Path, *, umask: int | None = None) -> None:
    mask = _current_umask() if umask is None else umask
    pending_dir_modes: list[tuple[Path, int]] = []
    dst_tree.mkdir(mode=0o700)
    os.chmod(dst_tree, 0o700)
    pending_dir_modes.append((dst_tree, (stat.S_IMODE(src_tree.stat().st_mode) & 0o777) & ~mask))
    for dirpath, dirnames, filenames in os.walk(
        src_tree, topdown=True, followlinks=False, onerror=_raise_walk_error
    ):
        rel = Path(dirpath).relative_to(src_tree)
        dirnames[:] = [d for d in dirnames if d != '__pycache__']
        for d in dirnames:
            d_src = Path(dirpath) / d
            d_dst = dst_tree / rel / d
            d_dst.mkdir(mode=0o700)
            os.chmod(d_dst, 0o700)
            pending_dir_modes.append((d_dst, (stat.S_IMODE(d_src.stat().st_mode) & 0o777) & ~mask))
        for fn in filenames:
            f_src = Path(dirpath) / fn
            f_dst = dst_tree / rel / fn
            shutil.copyfile(f_src, f_dst)
            os.chmod(f_dst, (stat.S_IMODE(f_src.stat().st_mode) & 0o666) & ~mask)
    for d_dst, final_mode in reversed(pending_dir_modes):
        os.chmod(d_dst, final_mode)


def _rmtree_force(root: Path) -> None:
    def _make_writable_and_retry(func, path):
        parent = Path(path).parent
        if parent.exists():
            try:
                os.chmod(parent, 0o700)
            except OSError:
                pass
        if os.path.isdir(path):
            try:
                os.chmod(path, 0o700)
            except OSError:
                pass
        func(path)

    if root.exists():
        if sys.version_info >= (3, 12):
            shutil.rmtree(root, onexc=lambda func, path, _exc: _make_writable_and_retry(func, path))
        else:
            shutil.rmtree(root, onerror=lambda func, path, _exc_info: _make_writable_and_retry(func, path))
        if root.exists():
            raise OSError(errno.ENOTEMPTY, f'一時ディレクトリを削除できませんでした: {root}')


def _reconcile_qc_backup(
    qc_src: Path,
    qc_bak: Path | None,
    *,
    has_qc_json: bool,
    already_committed: bool,
) -> None:
    if not already_committed:
        if qc_bak is not None and qc_bak.exists():
            os.replace(qc_bak, qc_src)
            qc_bak.unlink(missing_ok=True)
        elif not has_qc_json:
            qc_src.unlink(missing_ok=True)
    elif qc_bak is not None:
        qc_bak.unlink(missing_ok=True)


def _read_exl3_config_declaration(src_dir: Path) -> dict | None:
    cfg_path = src_dir / 'config.json'
    if not cfg_path.exists() or cfg_path.is_symlink() or not cfg_path.is_file():
        return None
    try:
        cfg_obj = json.loads(cfg_path.read_text(encoding='utf-8'))
    except Exception:
        return None
    if not isinstance(cfg_obj, dict):
        return None
    text = cfg_obj.get('text_config') if isinstance(cfg_obj.get('text_config'), dict) else {}
    for cand in (cfg_obj.get('quantization_config'), text.get('quantization_config')):
        if isinstance(cand, dict) and str(cand.get('quant_method', '')).lower() in ('exl3', 'exl3_int8'):
            return dict(cand)
    return None


def _link_or_copy_for_validation(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _tensor_byte_size(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def _torch_dtype_str(t: torch.Tensor) -> str:
    return _TORCH_DTYPE_NAMES.get(t.dtype, str(t.dtype))


def _update_quantization_config_json(
    qc_path: Path | None,
    converted_summary: list[dict],
    prepared_shards: list[tuple[str, dict[str, torch.Tensor], dict | None]],
    *,
    seed_obj: dict | None = None,
) -> bytes:
    if qc_path is not None:
        qc_obj = json.loads(qc_path.read_text(encoding='utf-8'))
        if not isinstance(qc_obj, dict):
            raise ValueError('quantization_config.json が object ではありません')
    else:
        qc_obj = dict(seed_obj or {'quant_method': 'exl3'})
    shard_tensors_by_name = {shard: tensors for shard, tensors, _ in prepared_shards}
    ts = qc_obj.get('tensor_storage')
    if ts is None:
        ts = {}
        qc_obj['tensor_storage'] = ts
    elif not isinstance(ts, dict):
        raise ValueError('quantization_config.json の tensor_storage が object ではありません')
    for item in converted_summary:
        prefix = item['prefix']
        shard = item['shard']
        shard_tensors = shard_tensors_by_name[shard]
        weight_name = f'{prefix}.weight'
        empty_mods: list[str] = []
        for mod_key, mod_entry in ts.items():
            if mod_key == prefix or not isinstance(mod_entry, dict):
                continue
            mod_stored = mod_entry.get('stored_tensors')
            if isinstance(mod_stored, dict):
                removed = mod_stored.pop(weight_name, None) is not None
                removed = (mod_stored.pop(prefix, None) is not None) or removed
                if removed and not mod_stored and set(mod_entry.keys()) == {'stored_tensors'}:
                    empty_mods.append(mod_key)
        for mod_key in empty_mods:
            ts.pop(mod_key, None)
        entry = ts.get(prefix)
        if entry is None:
            entry = {}
            ts[prefix] = entry
        if not isinstance(entry, dict):
            raise ValueError(f'quantization_config.json の tensor_storage[{prefix}] が不正です')
        rebuilt_stored: dict[str, dict] = {}
        dot_prefix = f'{prefix}.'
        for tname in sorted(shard_tensors):
            if not tname.startswith(dot_prefix):
                continue
            leaf = tname[len(dot_prefix):]
            if '.' in leaf:
                continue
            t = shard_tensors[tname]
            rebuilt_stored[tname] = {
                'shape': [int(d) for d in t.shape],
                'n_bytes': _tensor_byte_size(t),
                'dtype': _torch_dtype_str(t),
            }
        entry['stored_tensors'] = rebuilt_stored
    return (json.dumps(qc_obj, indent=4, ensure_ascii=False) + '\n').encode('utf-8')


def _crc32_hex(tensor: torch.Tensor) -> str:
    raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
    return f'0x{zlib.crc32(raw) & 0xFFFFFFFF:08x}'


def _update_shelf_quantization_json(
    sq_path: Path,
    converted_summary: list[dict],
    prepared_shards: list[tuple[str, dict[str, torch.Tensor], dict | None]],
    before_bytes: int,
    after_bytes: int,
) -> bytes:
    sq_obj = json.loads(sq_path.read_text(encoding='utf-8'))
    if not isinstance(sq_obj, dict) or not isinstance(sq_obj.get('tensors'), dict):
        raise ValueError('shelf_quantization.json の tensors が不正です')
    shard_tensors_by_name = {shard: tensors for shard, tensors, _ in prepared_shards}
    tensors_meta = sq_obj['tensors']
    for item in converted_summary:
        prefix = item['prefix']
        shard = item['shard']
        shard_tensors = shard_tensors_by_name[shard]
        codes_name = f'{prefix}.int8_w32'
        scales_name = f'{prefix}.int8_w32_scales'
        codes = shard_tensors[codes_name]
        scales = shard_tensors[scales_name]
        rows, cols = item['shape']
        tensors_meta[prefix] = {
            'domain': 'weight',
            'logical_shape': [rows, cols],
            'quant': {
                'encoding': 'int8_w32_fp16_g32',
                'scale': {
                    'granularity': 'matrix_block',
                    'block_shape': {'n': 1, 'k': INT8_W32_BLOCK},
                    'dtype': 'FP16',
                    'application': 'multiply',
                },
            },
            'layout': {
                'layout_id': 'int8_w32_row_major_block32_v1',
                'storage_order': 'row_major',
                'physical_shape': [int(codes.shape[0]), int(codes.shape[1])],
                'k_padded': cols,
            },
            'payloads': [
                {
                    'role': 'codes',
                    'tensor': codes_name,
                    'dtype': 'I8',
                    'shape': [int(codes.shape[0]), int(codes.shape[1])],
                    'crc32': _crc32_hex(codes),
                },
                {
                    'role': 'scale',
                    'tensor': scales_name,
                    'dtype': 'FP16',
                    'shape': [int(scales.shape[0]), int(scales.shape[1])],
                    'crc32': _crc32_hex(scales),
                },
            ],
        }
    if isinstance(sq_obj.get('payload_bytes'), int):
        new_payload = max(0, sq_obj['payload_bytes'] - before_bytes + after_bytes)
        sq_obj['payload_bytes'] = new_payload
        total_params = sq_obj.get('logical_parameter_count')
        if isinstance(total_params, int) and total_params > 0:
            sq_obj['effective_payload_bpw'] = 8.0 * new_payload / total_params
    return (json.dumps(sq_obj, indent=2, ensure_ascii=False) + '\n').encode('utf-8')


def _copy_validation_tree(src_tree: Path, dst_tree: Path) -> None:
    dst_tree.mkdir(mode=0o700)
    os.chmod(dst_tree, 0o700)
    for dirpath, dirnames, filenames in os.walk(
        src_tree, topdown=True, followlinks=False, onerror=_raise_walk_error
    ):
        rel = Path(dirpath).relative_to(src_tree)
        dirnames[:] = [d for d in dirnames if d != '__pycache__']
        for d in dirnames:
            d_dst = dst_tree / rel / d
            d_dst.mkdir(mode=0o700)
            os.chmod(d_dst, 0o700)
        for fn in filenames:
            _link_or_copy_for_validation(Path(dirpath) / fn, dst_tree / rel / fn)


def _populate_validation_view(
    src_dir: Path,
    val_dir: Path,
    *,
    excluded_files: set[str],
    staged_overrides: list[tuple[Path, str]],
) -> None:
    for entry in src_dir.iterdir():
        if entry.name.startswith('.') and ('.tmp.' in entry.name or '.bak.' in entry.name):
            continue
        if entry.name in excluded_files:
            continue
        if entry.is_dir():
            if entry.name == '__pycache__':
                continue
            _copy_validation_tree(entry, val_dir / entry.name)
            continue
        _link_or_copy_for_validation(entry, val_dir / entry.name)
    for src_file, target_name in staged_overrides:
        _link_or_copy_for_validation(src_file, val_dir / target_name)


def _quantize_int8_w32_dir(
    model_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    in_place: bool = False,
    target_keys_arg: list[str] | None = None,
    target_kind: str = 'embed',
    hc_quant_min_layer: int = 20,
    include_mixer: bool = True,
    validator: Callable[[Path], object] | None = None,
) -> dict:
    src_dir = Path(model_dir)
    if src_dir.is_symlink():
        raise ValueError(f'モデルディレクトリにシンボリックリンクは使用できません: {src_dir}')
    if not src_dir.is_dir():
        raise FileNotFoundError(f'モデルディレクトリが存在しません: {src_dir}')
    if bool(out_dir is not None) == bool(in_place):
        raise ValueError('--out-dir と --in-place はどちらか一方のみ指定してください')
    _reject_symlinks_recursive(src_dir)
    resolved_src = Path(os.path.realpath(src_dir))

    dst_dir: Path
    if in_place:
        dst_dir = src_dir
    else:
        dst_dir, resolved_dst = _resolve_output_candidate(Path(out_dir))
        if _paths_overlap(resolved_src, resolved_dst):
            raise ValueError(
                f'入力ディレクトリと出力ディレクトリを重複または親子包含させることはできません: {src_dir} vs {out_dir}'
            )

    stale_old_shards: list[str] = []
    with contextlib.ExitStack() as lock_stack:
        if in_place:
            lock_stack.enter_context(_acquire_dir_lock(resolved_src))

        index_path = src_dir / 'model.safetensors.index.json'
        has_index = index_path.exists()
        if has_index:
            _ensure_safe_path(index_path, src_dir)
            index_obj = json.loads(index_path.read_text(encoding='utf-8'))
            weight_map = index_obj.get('weight_map')
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError('model.safetensors.index.json の weight_map が不正です')
            for shard in set(weight_map.values()):
                _validate_rel_shard(shard)
                _ensure_safe_path(src_dir / shard, src_dir)
        else:
            single = src_dir / 'model.safetensors'
            _ensure_safe_path(single, src_dir)
            with safe_open(str(single), framework='pt', device='cpu') as f:
                weight_map = {k: 'model.safetensors' for k in f.keys()}
            index_obj = None

        if target_keys_arg:
            target_keys = list(target_keys_arg)
        elif target_kind == 'dflash2_codebooks':
            prefixes = find_dflash2_codebook_prefixes_in_names(weight_map.keys())
            if not prefixes:
                raise ValueError(
                    '変換対象の DFlash2 codebook テンソル '
                    '(candidate_selector.predecessor_codebook / successor_codebook) が見つかりません'
                )
            target_keys = prefixes
        elif target_kind == 'inkling2_int8':
            cfg_path = src_dir / 'config.json'
            if not cfg_path.exists() or cfg_path.is_symlink():
                raise ValueError('config.json が見つからないかシンボリックリンクです')
            cfg_obj = json.loads(cfg_path.read_text(encoding='utf-8'))
            if not isinstance(cfg_obj, dict) or cfg_obj.get('model_type') != 'inkling2_loop':
                raise ValueError('quantize-inkling2-int8 は inkling2_loop モデルのみ対応です')
            target_keys = find_inkling2_int8_keys_in_names(weight_map.keys())
            if not target_keys:
                raise ValueError(
                    '変換対象の Inkling-2 attn.gate_attn / controllers テンソルが見つかりません'
                )
        elif target_kind == 'qwen4_hc_int8':
            target_keys = find_qwen4_hc_keys_in_names(
                weight_map.keys(),
                hc_quant_min_layer=hc_quant_min_layer,
                include_mixer=include_mixer,
            )
            if not target_keys:
                raise ValueError(
                    '変換対象の Qwen4 HyperConnection (input_mix_weight_{down,up}) テンソルが見つかりません'
                )
        elif target_kind == 'lm_head':
            prefixes = find_lm_head_prefixes_in_names(weight_map.keys())
            if not prefixes:
                raise ValueError('変換対象の lm_head / output.weight テンソルが見つかりません')
            target_keys = [f'{p}.weight' for p in prefixes]
        else:
            prefixes = find_embed_prefixes_in_names(weight_map.keys())
            if not prefixes:
                raise ValueError('変換対象の embed_tokens / tok_embeddings / embed.weight テンソルが見つかりません')
            target_keys = [f'{p}.weight' for p in prefixes]

        shards_to_rewrite: dict[str, list[str]] = {}
        for key in target_keys:
            prefix = strip_weight_suffix(key)
            i8_name = f'{prefix}.int8_w32'
            scale_name = f'{prefix}.int8_w32_scales'
            if key not in weight_map:
                if i8_name in weight_map or scale_name in weight_map:
                    raise ValueError(f'{prefix} は既に int8_w32 形式です')
                raise KeyError(f'チェックポイントに {key} が存在しません')
            if i8_name in weight_map or scale_name in weight_map:
                raise ValueError(f'{key} と既存の int8_w32 テンソルが競合しています')
            shard = weight_map[key]
            shards_to_rewrite.setdefault(shard, []).append(key)

        qc_src = src_dir / 'quantization_config.json'
        has_qc_json = qc_src.exists()
        if has_qc_json:
            _ensure_safe_path(qc_src, src_dir)
        exl3_seed = None if has_qc_json else _read_exl3_config_declaration(src_dir)
        write_qc_json = has_qc_json or exl3_seed is not None

        sq_src = src_dir / 'shelf_quantization.json'
        has_sq_json = target_kind == 'dflash2_codebooks' and sq_src.exists()
        if has_sq_json:
            _ensure_safe_path(sq_src, src_dir)

        shard_rename: dict[str, str] = {}
        if in_place and has_index:
            reserved = {p.name for p in src_dir.iterdir()}
            for old_shard in shards_to_rewrite:
                new_shard = _fresh_int8_shard_name(old_shard, reserved)
                reserved.add(new_shard)
                shard_rename[old_shard] = new_shard

        before_bytes = 0
        after_bytes = 0
        converted_summary: list[dict] = []
        prepared_shards: list[tuple[str, dict[str, torch.Tensor], dict | None]] = []

        for old_shard, keys in shards_to_rewrite.items():
            src_shard = _ensure_safe_path(src_dir / old_shard, src_dir)
            out_shard = shard_rename.get(old_shard, old_shard)
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(src_shard), framework='pt', device='cpu') as f:
                metadata = f.metadata()
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)

            for key in keys:
                w = tensors.pop(key)
                prefix = strip_weight_suffix(key)
                codes, scales = quantize_bf16_to_int8_w32_host(w)
                validate_int8_w32_pair(codes, scales, prefix)
                before_bytes += _tensor_byte_size(w)
                after_bytes += _tensor_byte_size(codes) + _tensor_byte_size(scales)
                tensors[f'{prefix}.int8_w32'] = codes
                tensors[f'{prefix}.int8_w32_scales'] = scales
                del weight_map[key]
                weight_map[f'{prefix}.int8_w32'] = old_shard
                weight_map[f'{prefix}.int8_w32_scales'] = old_shard
                converted_summary.append({
                    'prefix': prefix,
                    'shard': out_shard,
                    'shape': [int(w.shape[0]), int(w.shape[1])],
                    'codes_bytes': _tensor_byte_size(codes),
                    'scales_bytes': _tensor_byte_size(scales),
                    'before_bytes': _tensor_byte_size(w),
                })

            prepared_shards.append((old_shard, tensors, metadata))

        if shard_rename and weight_map is not None:
            for tname, mapped in list(weight_map.items()):
                if mapped in shard_rename:
                    weight_map[tname] = shard_rename[mapped]

        prepared_for_qc = [
            (shard_rename.get(old_shard, old_shard), tensors, metadata)
            for old_shard, tensors, metadata in prepared_shards
        ]

        index_bytes: bytes | None = None
        if has_index:
            meta = index_obj.get('metadata')
            if isinstance(meta, dict) and isinstance(meta.get('total_size'), int):
                meta['total_size'] = max(0, meta['total_size'] - before_bytes + after_bytes)
            index_bytes = (json.dumps(index_obj, indent=2, ensure_ascii=False) + '\n').encode('utf-8')

        meta_updates: list[tuple[Path, str, bool, bytes]] = []
        if write_qc_json:
            qc_bytes = _update_quantization_config_json(
                qc_src if has_qc_json else None,
                converted_summary,
                prepared_for_qc,
                seed_obj=exl3_seed,
            )
            meta_updates.append((qc_src, 'quantization_config.json', has_qc_json, qc_bytes))
        if has_sq_json:
            sq_bytes = _update_shelf_quantization_json(
                sq_src,
                converted_summary,
                prepared_for_qc,
                before_bytes,
                after_bytes,
            )
            meta_updates.append((sq_src, 'shelf_quantization.json', True, sq_bytes))

        if in_place:
            if has_index:
                created_new_shards: list[Path] = []
                tmp_files: list[Path] = []
                val_dir: Path | None = None
                meta_backups: list[tuple[Path, Path | None, bool]] = []
                committed = False
                try:
                    for old_shard, tensors, metadata in prepared_shards:
                        old_shard_path = _ensure_safe_path(src_dir / old_shard, src_dir)
                        old_mode = stat.S_IMODE(old_shard_path.stat().st_mode)
                        new_shard_path = src_dir / shard_rename[old_shard]
                        tmp_shard = _stage_safetensors_file(new_shard_path, tensors, metadata, mode=old_mode)
                        tmp_files.append(tmp_shard)
                        created_new_shards.append(new_shard_path)
                        os.replace(tmp_shard, new_shard_path)
                        tmp_files.remove(tmp_shard)

                    staged_metas: list[tuple[Path, str, bool, Path]] = []
                    for m_src, m_name, m_existed, m_bytes in meta_updates:
                        m_mode = stat.S_IMODE(m_src.stat().st_mode) if m_existed else None
                        tmp_m = _stage_bytes_file(m_src, m_bytes, mode=m_mode)
                        tmp_files.append(tmp_m)
                        staged_metas.append((m_src, m_name, m_existed, tmp_m))

                    idx_mode = stat.S_IMODE(index_path.stat().st_mode)
                    assert index_bytes is not None
                    tmp_idx = _stage_bytes_file(index_path, index_bytes, mode=idx_mode)
                    tmp_files.append(tmp_idx)

                    if validator is not None:
                        val_dir = Path(tempfile.mkdtemp(prefix='.validate.tmp.', dir=str(src_dir)))
                        excluded = set(shards_to_rewrite.keys()) | {'model.safetensors.index.json'} | {
                            m_name for _, m_name, _, _ in meta_updates
                        }
                        overrides: list[tuple[Path, str]] = [(tmp_idx, 'model.safetensors.index.json')]
                        for _, m_name, _, tmp_m in staged_metas:
                            overrides.append((tmp_m, m_name))
                        _populate_validation_view(
                            src_dir,
                            val_dir,
                            excluded_files=excluded,
                            staged_overrides=overrides,
                        )
                        validator(val_dir)
                        try:
                            _rmtree_force(val_dir)
                        finally:
                            val_dir = None

                    for m_src, _, m_existed, tmp_m in staged_metas:
                        m_bak = _create_backup_file(m_src) if m_existed else None
                        meta_backups.append((m_src, m_bak, m_existed))
                        os.replace(tmp_m, m_src)
                        tmp_files.remove(tmp_m)
                    os.replace(tmp_idx, index_path)
                    committed = True
                    tmp_files.remove(tmp_idx)
                except BaseException:
                    if val_dir is not None:
                        try:
                            _rmtree_force(val_dir)
                        except BaseException:
                            pass
                    for p in tmp_files:
                        p.unlink(missing_ok=True)
                    disk_referenced_shards: set[str] = set()
                    if index_path.exists():
                        try:
                            disk_idx = json.loads(index_path.read_text(encoding='utf-8'))
                            disk_wm = disk_idx.get('weight_map') if isinstance(disk_idx, dict) else None
                            if isinstance(disk_wm, dict):
                                disk_referenced_shards = {v for v in disk_wm.values() if isinstance(v, str)}
                        except Exception:
                            disk_referenced_shards = {p.name for p in created_new_shards}
                    already_committed = committed or any(
                        new_p.name in disk_referenced_shards for new_p in created_new_shards
                    )
                    for m_src, m_bak, m_existed in meta_backups:
                        _reconcile_qc_backup(
                            m_src,
                            m_bak,
                            has_qc_json=m_existed,
                            already_committed=already_committed,
                        )
                    if not already_committed:
                        for new_p in created_new_shards:
                            if new_p.name not in disk_referenced_shards:
                                new_p.unlink(missing_ok=True)
                    raise

                for _, m_bak, _ in meta_backups:
                    if m_bak is not None:
                        try:
                            m_bak.unlink(missing_ok=True)
                        except OSError:
                            pass
                for old_shard in shards_to_rewrite:
                    try:
                        (src_dir / old_shard).unlink()
                    except OSError as exc:
                        stale_old_shards.append(old_shard)
                        warnings.warn(
                            f'切替完了後に不要な旧シャード {old_shard} を削除できませんでした: {exc}',
                            RuntimeWarning,
                            stacklevel=2,
                        )
            else:
                old_shard, tensors, metadata = prepared_shards[0]
                src_shard = _ensure_safe_path(src_dir / old_shard, src_dir)
                shard_mode = stat.S_IMODE(src_shard.stat().st_mode)
                tmp_files = []
                val_dir = None
                backup_shard: Path | None = None
                meta_backups = []
                committed = False
                try:
                    tmp_shard = _stage_safetensors_file(src_shard, tensors, metadata, mode=shard_mode)
                    tmp_files.append(tmp_shard)
                    staged_metas = []
                    for m_src, m_name, m_existed, m_bytes in meta_updates:
                        m_mode = stat.S_IMODE(m_src.stat().st_mode) if m_existed else None
                        tmp_m = _stage_bytes_file(m_src, m_bytes, mode=m_mode)
                        tmp_files.append(tmp_m)
                        staged_metas.append((m_src, m_name, m_existed, tmp_m))

                    if validator is not None:
                        val_dir = Path(tempfile.mkdtemp(prefix='.validate.tmp.', dir=str(src_dir)))
                        excluded = {old_shard} | {m_name for _, m_name, _, _ in meta_updates}
                        overrides = [(tmp_shard, old_shard)]
                        for _, m_name, _, tmp_m in staged_metas:
                            overrides.append((tmp_m, m_name))
                        _populate_validation_view(
                            src_dir,
                            val_dir,
                            excluded_files=excluded,
                            staged_overrides=overrides,
                        )
                        validator(val_dir)
                        try:
                            _rmtree_force(val_dir)
                        finally:
                            val_dir = None

                    backup_shard = _create_backup_file(src_shard)
                    for m_src, _, m_existed, tmp_m in staged_metas:
                        m_bak = _create_backup_file(m_src) if m_existed else None
                        meta_backups.append((m_src, m_bak, m_existed))
                        os.replace(tmp_m, m_src)
                        tmp_files.remove(tmp_m)
                    os.replace(tmp_shard, src_shard)
                    committed = True
                    tmp_files.remove(tmp_shard)
                except BaseException:
                    if val_dir is not None:
                        try:
                            _rmtree_force(val_dir)
                        except BaseException:
                            pass
                    for p in tmp_files:
                        p.unlink(missing_ok=True)
                    shard_switched_on_disk = False
                    if src_shard.exists():
                        try:
                            with safe_open(str(src_shard), framework='pt', device='cpu') as f_disk:
                                disk_keys = set(f_disk.keys())
                            shard_switched_on_disk = any(
                                f'{strip_weight_suffix(k)}.int8_w32' in disk_keys
                                for k in target_keys
                            )
                        except Exception:
                            shard_switched_on_disk = committed
                    already_committed = committed or shard_switched_on_disk
                    for m_src, m_bak, m_existed in meta_backups:
                        _reconcile_qc_backup(
                            m_src,
                            m_bak,
                            has_qc_json=m_existed,
                            already_committed=already_committed,
                        )
                    if backup_shard is not None:
                        backup_shard.unlink(missing_ok=True)
                    raise

                for m_bak in [b for _, b, _ in meta_backups] + [backup_shard]:
                    if m_bak is not None:
                        try:
                            m_bak.unlink(missing_ok=True)
                        except OSError:
                            pass
        else:
            proc_umask = _current_umask()
            dst_dir.parent.mkdir(parents=True, exist_ok=True)
            stage_dir = Path(tempfile.mkdtemp(prefix=f'.{dst_dir.name}.tmp.', dir=str(dst_dir.parent)))
            try:
                os.chmod(stage_dir, _new_dir_mode())
                excluded_names = {'model.safetensors.index.json'} | {
                    m_name for _, m_name, _, _ in meta_updates
                }
                for entry in src_dir.iterdir():
                    if entry.is_dir():
                        if entry.name == '__pycache__':
                            continue
                        _copy_tree_respecting_umask(entry, stage_dir / entry.name, umask=proc_umask)
                        continue
                    if entry.name in excluded_names:
                        continue
                    if entry.name in shards_to_rewrite:
                        continue
                    _copy_or_link_file(
                        entry,
                        stage_dir / entry.name,
                        allow_hardlink=entry.suffix == '.safetensors',
                        umask=proc_umask,
                    )
                for shard, tensors, metadata in prepared_shards:
                    tmp_shard = _stage_safetensors_file(stage_dir / shard, tensors, metadata)
                    os.replace(tmp_shard, stage_dir / shard)
                for _, m_name, _, m_bytes in meta_updates:
                    tmp_m = _stage_bytes_file(stage_dir / m_name, m_bytes)
                    os.replace(tmp_m, stage_dir / m_name)
                if index_bytes is not None:
                    tmp_idx = _stage_bytes_file(stage_dir / 'model.safetensors.index.json', index_bytes)
                    os.replace(tmp_idx, stage_dir / 'model.safetensors.index.json')
                if validator is not None:
                    validator(stage_dir)
                if dst_dir.is_symlink() or dst_dir.exists():
                    raise ValueError(f'出力ディレクトリが既に存在します: {dst_dir}')
                stage_dir.rename(dst_dir)
            except BaseException:
                _rmtree_force(stage_dir)
                raise

    return {
        'model_dir': str(dst_dir),
        'before_bytes': before_bytes,
        'after_bytes': after_bytes,
        'tensors': converted_summary,
        'stale_old_shards': stale_old_shards,
    }


def quantize_embed_dir(
    model_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    in_place: bool = False,
    embed_keys: list[str] | None = None,
    validator: Callable[[Path], object] | None = None,
) -> dict:
    return _quantize_int8_w32_dir(
        model_dir,
        out_dir=out_dir,
        in_place=in_place,
        target_keys_arg=embed_keys,
        target_kind='embed',
        validator=validator,
    )


def quantize_lm_head_dir(
    model_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    in_place: bool = False,
    lm_head_keys: list[str] | None = None,
    validator: Callable[[Path], object] | None = None,
) -> dict:
    return _quantize_int8_w32_dir(
        model_dir,
        out_dir=out_dir,
        in_place=in_place,
        target_keys_arg=lm_head_keys,
        target_kind='lm_head',
        validator=validator,
    )


def quantize_dflash2_codebooks_dir(
    model_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    in_place: bool = False,
    codebook_keys: list[str] | None = None,
    validator: Callable[[Path], object] | None = None,
) -> dict:
    return _quantize_int8_w32_dir(
        model_dir,
        out_dir=out_dir,
        in_place=in_place,
        target_keys_arg=codebook_keys,
        target_kind='dflash2_codebooks',
        validator=validator,
    )


def quantize_inkling2_int8_dir(
    model_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    in_place: bool = False,
    target_keys: list[str] | None = None,
    validator: Callable[[Path], object] | None = None,
) -> dict:
    return _quantize_int8_w32_dir(
        model_dir,
        out_dir=out_dir,
        in_place=in_place,
        target_keys_arg=target_keys,
        target_kind='inkling2_int8',
        validator=validator,
    )


def quantize_qwen4_hc_dir(
    model_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    in_place: bool = False,
    hc_quant_min_layer: int = 20,
    include_mixer: bool = True,
    target_keys: list[str] | None = None,
    validator: Callable[[Path], object] | None = None,
) -> dict:
    return _quantize_int8_w32_dir(
        model_dir,
        out_dir=out_dir,
        in_place=in_place,
        target_keys_arg=target_keys,
        target_kind='qwen4_hc_int8',
        hc_quant_min_layer=hc_quant_min_layer,
        include_mixer=include_mixer,
        validator=validator,
    )
