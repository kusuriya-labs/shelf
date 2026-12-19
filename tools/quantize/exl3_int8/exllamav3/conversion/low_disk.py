from contextlib import contextmanager
import ctypes
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open


class LoraAdapter:
    def __init__(self, directory, base_keys, identifier=None):
        self.directory = Path(directory)
        self.identifier = identifier or str(directory)
        self.config = json.loads((self.directory / 'adapter_config.json').read_text())
        if self.config.get('use_dora') or self.config.get('fan_in_fan_out') or self.config.get('bias', 'none') != 'none':
            raise ValueError('Unsupported PEFT adapter configuration')
        self.pairs = {}
        self.replacements = {}
        keys = set(base_keys)
        entries = {}
        for path in sorted(self.directory.glob('*.safetensors')):
            with safe_open(path, framework='pt', device='cpu') as f:
                for name in f.keys():
                    if name in entries:
                        raise ValueError(f'Duplicate adapter tensor: {name}')
                    entries[name] = path
        def resolve(name):
            candidates = [name]
            while candidates[-1].startswith(('base_model.model.', 'base_model.')):
                old = candidates[-1]
                candidates.append(old[len('base_model.model.'):] if old.startswith('base_model.model.') else old[len('base_model.'):])
            matches = [x for x in candidates if x in keys]
            if len(matches) != 1:
                raise ValueError(f'Cannot uniquely resolve adapter tensor {name}: {matches}')
            return matches[0]
        for name, path in entries.items():
            if '.lora_A.' in name:
                before, after = name.split('.lora_A.', 1)
                b_name = before + '.lora_B.' + after
                if b_name not in entries:
                    raise ValueError(f'Missing LoRA B tensor: {name}')
                target = resolve(before + '.weight')
                if target in self.pairs:
                    raise ValueError(f'Duplicate LoRA target: {target}')
                module = target.removesuffix('.weight')
                rank = self._pattern('rank_pattern', module, self.config['r'])
                alpha = self._pattern('alpha_pattern', module, self.config['lora_alpha'])
                if not isinstance(rank, int) or rank <= 0:
                    raise ValueError(f'Invalid LoRA rank for {target}: {rank}')
                scale = alpha / (math.sqrt(rank) if self.config.get('use_rslora') else rank)
                self.pairs[target] = ((path, name), (entries[b_name], b_name), scale, rank)
            elif '.modules_to_save.' in name:
                before, after = name.split('.modules_to_save.', 1)
                parts = after.split('.', 1)
                if len(parts) != 2:
                    raise ValueError(f'Invalid modules_to_save tensor: {name}')
                target = resolve(before + '.' + parts[1])
                if target in self.replacements:
                    raise ValueError(f'Duplicate replacement: {target}')
                self.replacements[target] = (path, name)
            elif any(name.endswith('.' + module + '.weight') or name.endswith('.' + module + '.bias') for module in (self.config.get('modules_to_save') or [])):
                target = resolve(name)
                if target in self.replacements:
                    raise ValueError(f'Duplicate replacement: {target}')
                self.replacements[target] = (path, name)
            elif '.lora_B.' not in name:
                raise ValueError(f'Unsupported adapter tensor: {name}')
        for name in entries:
            if '.lora_B.' in name and name.replace('.lora_B.', '.lora_A.') not in entries:
                raise ValueError(f'Missing LoRA A tensor: {name}')

    def _pattern(self, field, module, default):
        patterns = self.config.get(field) or {}
        matches = [(len(k), v) for k, v in patterns.items() if module == k or module.endswith('.' + k)]
        return max(matches)[1] if matches else default

    def has(self, key):
        return key in self.pairs or key in self.replacements

    def _tensor(self, item, device):
        path, name = item
        with safe_open(path, framework='pt', device='cpu') as f:
            return f.get_tensor(name).to(device)

    def apply(self, key, tensor):
        if key in self.replacements:
            result = self._tensor(self.replacements[key], tensor.device)
            if result.shape != tensor.shape:
                raise ValueError(f'Adapter replacement shape mismatch for {key}')
            return result.to(tensor.dtype)
        if key not in self.pairs:
            return tensor
        a_ref, b_ref, scale, rank = self.pairs[key]
        a = self._tensor(a_ref, tensor.device).float()
        b = self._tensor(b_ref, tensor.device).float()
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank or (b.shape[0], a.shape[1]) != tuple(tensor.shape):
            raise ValueError(f'LoRA shape mismatch for {key}')
        return (tensor.float() + scale * (b @ a)).to(tensor.dtype)

    def copy_tokenizer_files(self, out_dir):
        names = ('chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json', 'tokenizer.model', 'vocab.json', 'merges.txt')
        for name in names:
            source = self.directory / name
            if source.is_file():
                shutil.copy2(source, Path(out_dir) / name)


class ShardManager:
    def __init__(self, directory, fetcher):
        self.directory = Path(directory).resolve()
        self.fetcher = fetcher
        self.fetched = set()
        self.last_use = {}

    def fetch(self, filename):
        path = Path(os.path.realpath(filename)).resolve()
        if path.parent != self.directory or path.suffix != '.safetensors':
            raise ValueError(f'Invalid shard path: {filename}')
        if not path.exists():
            self.fetcher(path.name, path)
            if not path.is_file():
                raise FileNotFoundError(path)
            self.fetched.add(path)
        return str(path)

    def read_header(self, filename, fixes):
        if hasattr(self.fetcher, "read_header"):
            return self.fetcher.read_header(Path(filename).name, fixes)
        from ..loader.safetensors import read_header
        return read_header(self.fetch(filename), fixes)

    def release(self, index, collection):
        for path in tuple(self.fetched):
            resolved = os.path.realpath(path)
            if self.last_use.get(resolved, float('inf')) <= index:
                collection.evict_shard(resolved)
                Path(resolved).unlink(missing_ok=True)
                self.fetched.remove(path)


class HFShardFetcher:
    def __init__(self, repo_id, revision=None):
        self.repo_id = repo_id
        self.revision = revision
        self.remote_shards = None

    def download(self, name, destination):
        import tempfile
        from huggingface_hub import hf_hub_download
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as cache:
            source = hf_hub_download(self.repo_id, name, revision=self.revision, cache_dir=cache)
            Path(source).resolve().replace(destination)

    def read_header(self, name, fixes):
        import struct
        import requests
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers
        from ..loader.safetensors import MAX_HEADER_SIZE, validate_header
        url = hf_hub_url(self.repo_id, name, revision=self.revision)
        headers = build_hf_headers()
        headers['Range'] = 'bytes=0-7'
        response = requests.get(url, headers=headers, timeout=60)
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != 8:
            raise ValueError(f'Server does not support range requests for {name}')
        total = int(response.headers['Content-Range'].split('/')[-1])
        size = struct.unpack('<Q', response.content)[0]
        if not 0 < size <= MAX_HEADER_SIZE or size + 8 > total:
            raise ValueError(f'Invalid safetensors header size for {name}')
        headers['Range'] = f'bytes=8-{size + 7}'
        response = requests.get(url, headers=headers, timeout=60)
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != size:
            raise ValueError(f'Invalid safetensors header response for {name}')
        header = json.loads(response.content)
        validate_header(header, name, size + 8, total)
        for key in list(header):
            for old, new in fixes.items():
                if key.endswith(old):
                    header[key[:-len(old)] + new] = header.pop(key)
                    break
        header['_header_offset'] = size + 8
        return header

    def __call__(self, name, destination):
        self.download(name, destination)

    def prepare(self, directory, adapter=False):
        from huggingface_hub import list_repo_files
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        shards = []
        for name in list_repo_files(self.repo_id, revision=self.revision):
            path = Path(name)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError(f'Invalid repository filename: {name}')
            if not adapter and name.endswith('.safetensors') and len(path.parts) == 1:
                shards.append(name)
            if not adapter and (name.endswith(('.safetensors', '.bin', '.pt', '.pth', '.ckpt'))):
                continue
            if adapter and name.endswith(('.bin', '.pt', '.pth', '.ckpt')):
                continue
            destination = root / path
            if not destination.exists():
                self.download(name, destination)
        if not adapter:
            self.remote_shards = sorted(shards)


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def validate_conversion_dirs(in_dir, work_dir, out_dir=None, reuse_dir=None):
    if not work_dir:
        return
    model_path = Path(in_dir).resolve() if in_dir else None
    work_path = Path(work_dir).resolve()
    out_path = Path(out_dir).resolve() if out_dir else None
    reuse_path = Path(reuse_dir).resolve() if reuse_dir else None
    if out_path is not None and work_path.is_relative_to(out_path):
        raise ValueError("出力先の中に作業ディレクトリは配置できません")
    if model_path is not None and _paths_overlap(model_path, work_path):
        raise ValueError(f'入力モデルディレクトリ ({model_path}) と work_dir ({work_path}) を重複・包含させることはできません')
    if out_path is not None and model_path is not None and _paths_overlap(model_path, out_path):
        raise ValueError(f'入力モデルディレクトリ ({model_path}) と out_dir ({out_path}) を重複・包含させることはできません')
    if reuse_path is not None:
        if _paths_overlap(reuse_path, work_path):
            raise ValueError(f'再利用元ディレクトリ ({reuse_path}) と work_dir ({work_path}) を重複・包含させることはできません')
        if out_path is not None and _paths_overlap(reuse_path, out_path):
            raise ValueError(f'再利用元ディレクトリ ({reuse_path}) と out_dir ({out_path}) を重複・包含させることはできません')
        if model_path is not None and _paths_overlap(reuse_path, model_path):
            raise ValueError(f'再利用元ディレクトリ ({reuse_path}) と入力モデルディレクトリ ({model_path}) を重複・包含させることはできません')
    for sub in ('ckpt', 'ckpt_old', 'ckpt_new', 'qtensors'):
        raw_sub = work_path / sub
        if raw_sub.is_symlink():
            raise ValueError(f'作業サブディレクトリ {raw_sub} にシンボリックリンクは使用できません')
        resolved_sub = raw_sub.resolve()
        if resolved_sub == work_path or not resolved_sub.is_relative_to(work_path):
            raise ValueError(f'作業サブディレクトリ {raw_sub} が work_dir ({work_path}) の外 ({resolved_sub}) を指しています')
        if out_path is not None and out_path.is_relative_to(resolved_sub):
            raise ValueError(f'out_dir ({out_path}) を作業サブディレクトリ {resolved_sub} に配置できません')
        if model_path is not None and _paths_overlap(model_path, resolved_sub):
            raise ValueError(f'入力モデルディレクトリ ({model_path}) と work_dir/{sub} ({resolved_sub}) を重複・包含させることはできません')
        if reuse_path is not None and _paths_overlap(reuse_path, resolved_sub):
            raise ValueError(f'再利用元ディレクトリ ({reuse_path}) と work_dir/{sub} ({resolved_sub}) を重複・包含させることはできません')


def safe_rmtree(target, model_dir=None, work_dir=None):
    raw_target = Path(target)
    if raw_target.is_symlink():
        raise ValueError(f'安全チェックによりシンボリックリンク先を削除できません: {raw_target}')
    target_path = raw_target.resolve()
    if work_dir:
        work_path = Path(work_dir).resolve()
        if target_path == work_path or not target_path.is_relative_to(work_path):
            raise ValueError(f'安全チェックにより work_dir ({work_path}) 外のディレクトリを削除できません: {target_path}')
    if model_dir:
        model_path = Path(model_dir).resolve()
        if _paths_overlap(model_path, target_path):
            raise ValueError(f'安全チェックにより入力モデルと重複するディレクトリを削除できません: {target_path}')
    if target_path.exists():
        shutil.rmtree(target_path)


def plan_shards(manager, collection, modules, extra_keys):
    prefixes = {}
    for index, module in enumerate(modules):
        for item in module:
            for key in (item.key, getattr(item, 'alt_key', None)):
                keys = [key] if isinstance(key, str) else key if isinstance(key, (tuple, list)) else []
                for prefix in keys:
                    if isinstance(prefix, str):
                        prefixes[prefix] = max(index, prefixes.get(prefix, -1))
    last = {}
    for key, filename in collection.tensor_file_map.items():
        parts = key.split('.')
        matches = [prefixes['.'.join(parts[:end])] for end in range(1, len(parts) + 1)
                   if '.'.join(parts[:end]) in prefixes]
        key_last = len(modules) if key in extra_keys or not matches else max(matches)
        filename = os.path.realpath(filename)
        last[filename] = max(last.get(filename, -1), key_last)
    manager.last_use = last


def sync_directory(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        writer(temporary)
        with open(temporary, "rb") as f:
            os.fsync(f.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


_MODEL_SHARD = re.compile(r"model(?:-[0-9]+-of-[0-9]+)?(?:[.]int8_w32(?:_[0-9]+)?)*[.]safetensors")


@contextmanager
def staged_output(output):
    output = Path(output)
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ValueError(f"出力先には通常のディレクトリが必要です: {output}")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        for old in output.iterdir():
            if old.is_symlink() or (old.is_dir() and old.name != "tokenizer-compat"):
                raise ValueError(f"出力先に別のディレクトリまたはシンボリックリンクがあります: {old}")
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temp:
        stage = Path(temp)
        yield stage
        index = stage / "model.safetensors.index.json"
        if index.is_file():
            expected = set(json.loads(index.read_text())["weight_map"].values())
        else:
            expected = {"model.safetensors"}
        for shard in stage.glob("model*.safetensors"):
            if _MODEL_SHARD.fullmatch(shard.name) and shard.name not in expected:
                raise ValueError(f"出力の索引に含まれないシャードがあります: {shard.name}")
        if output.exists():
            for old in output.iterdir():
                target = stage / old.name
                if old.is_symlink():
                    raise ValueError(f"既存の出力にシンボリックリンクがあります: {old}")
                if old.is_dir():
                    if old.name != "tokenizer-compat":
                        raise ValueError(f"出力先に別のディレクトリがあります: {old}")
                    shutil.copytree(old, target, symlinks=True, dirs_exist_ok=True,
                                    copy_function=lambda src, dst: dst if os.path.exists(dst) else os.link(src, dst))
                elif not old.is_file():
                    raise ValueError(f"出力先に通常ファイル以外の項目があります: {old}")
                elif not target.exists() and not _MODEL_SHARD.fullmatch(old.name) and old.name not in (
                    "model.safetensors.index.json", "quantize_report.json", "SHA256SUMS",
                    "joint_head.safetensors", "joint_head_config.json", "decision_rows.safetensors",
                ):
                    os.link(old, target)
            stage.chmod(output.stat().st_mode & 0o777)
        sync_directory(stage)
        if output.exists():
            rename = ctypes.CDLL(None, use_errno=True).renameat2
            rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
            if rename(-100, os.fsencode(stage), -100, os.fsencode(output), 2):
                code = ctypes.get_errno()
                raise OSError(code, os.strerror(code), str(output))
        else:
            stage.rename(output)
        sync_directory(output.parent)


def checkpoint_complete(path):
    try:
        if (path / "job.json").is_symlink():
            return False
        job = json.loads((path / "job.json").read_text(encoding="utf-8"))
        idx = job["next_module_idx"]
        if type(idx) is not int or idx < 0:
            return False
        if idx == 0:
            return True
        names = ["state", "original_input_ids"]
        if job.get("has_token_masks"):
            names.append("token_masks")
        rows = None
        for name in names:
            tensor_path = path / f"{name}.safetensors"
            if tensor_path.is_symlink():
                return False
            with safe_open(tensor_path, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                if keys != {"tensor"} and (not keys or keys != {f"tensor.{i}" for i in range(len(keys))}):
                    return False
                if rows is not None and rows != len(keys):
                    return False
                rows = len(keys)
        return True
    except (OSError, ValueError, TypeError, KeyError, SafetensorError):
        return False


def recover_checkpoint(work_dir, model_dir=None, out_dir=None):
    validate_conversion_dirs(model_dir, work_dir, out_dir)
    work = Path(work_dir).resolve()
    current, old, new = (work / name for name in ("ckpt", "ckpt_old", "ckpt_new"))
    recovered = False
    if not checkpoint_complete(current):
        source = next((p for p in (old, new) if checkpoint_complete(p)), None)
        if source is None:
            return False
        if current.exists():
            safe_rmtree(current, model_dir=model_dir, work_dir=work)
        source.rename(current)
        sync_directory(work)
        recovered = True
    for stale in (old, new):
        if stale.exists():
            safe_rmtree(stale, model_dir=model_dir, work_dir=work)
    return recovered


def save_checkpoint(args, job_state, state, original_input_ids, save_dict, save_tensor, *, token_masks=None):
    if args.get('no_checkpoint'):
        return False
    validate_conversion_dirs(args.get('in_dir'), args['work_dir'], args.get('out_dir'))
    work = Path(args['work_dir']).resolve()
    current, old, new = (work / name for name in ('ckpt', 'ckpt_old', 'ckpt_new'))
    recover_checkpoint(work, model_dir=args.get('in_dir'), out_dir=args.get('out_dir'))
    if args.get('low_disk') and old.exists():
        safe_rmtree(old, model_dir=args.get('in_dir'), work_dir=work)
    if new.exists():
        safe_rmtree(new, model_dir=args.get('in_dir'), work_dir=work)
    new.mkdir(exist_ok=True)
    dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.get('checkpoint_dtype', 'fp32')]
    def cast(t):
        return t.to(dtype) if t.is_floating_point() and dtype != torch.float32 else t
    checkpoint_state = [cast(t) for t in state] if isinstance(state, list) else cast(state)
    save_tensor(checkpoint_state, 'ckpt_new/state.safetensors', args)
    save_tensor(original_input_ids, 'ckpt_new/original_input_ids.safetensors', args)
    if token_masks is not None:
        save_tensor(token_masks, 'ckpt_new/token_masks.safetensors', args)
    save_dict('ckpt_new/job.json', dict(job_state, has_token_masks=token_masks is not None), args)
    sync_directory(new)
    if old.exists():
        safe_rmtree(old, model_dir=args.get('in_dir'), work_dir=work)
    try:
        if current.exists():
            current.rename(old)
        new.rename(current)
        sync_directory(work)
    except BaseException:
        if not current.exists() and old.exists():
            old.rename(current)
        raise
    return True
