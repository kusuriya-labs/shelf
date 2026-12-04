import argparse
import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MULTIPLIER = 0x00DCD12D


def verify_extension(backend=None):
    backend = resolve_backend(os.environ.get('EXL3_BACKEND', 'auto') if backend is None else backend)
    import torch
    sys.path.insert(0, str(ROOT))
    ext = importlib.import_module('exllamav3_ext')
    value = ext.exl3_mul1_multiplier()
    if value != MULTIPLIER:
        raise RuntimeError(f'拡張の multiplier が不正です: {value:#x}')
    path = Path(ext.__file__).resolve()
    if path.parent != ROOT:
        raise RuntimeError(f'想定外の拡張が読み込まれました: {path}')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'backend': backend, 'multiplier': value, 'path': str(path), 'sha256': digest}


def detect_cuda_arch_list():
    import torch
    if getattr(torch.version, 'hip', None) or not getattr(torch.version, 'cuda', None):
        return None
    is_avail = getattr(torch.cuda, 'is_available', None)
    if not callable(is_avail) or is_avail() is not True:
        return None
    count_fn = getattr(torch.cuda, 'device_count', None)
    cap_fn = getattr(torch.cuda, 'get_device_capability', None)
    if not callable(count_fn) or not callable(cap_fn):
        return None
    count = count_fn()
    if not isinstance(count, int) or count <= 0:
        return None
    caps = sorted({f'{cap[0]}.{cap[1]}' for cap in (cap_fn(i) for i in range(count))})
    return ';'.join(caps) if caps else None


def resolve_backend(value):
    value = (value or 'auto').strip().lower()
    if value not in ('auto', 'rocm', 'cuda'):
        raise ValueError(f'EXL3_BACKEND は auto、rocm、cuda のいずれかにしてください: {value}')
    import torch
    is_hip = bool(getattr(torch.version, 'hip', None))
    is_cuda = bool(getattr(torch.version, 'cuda', None)) and not is_hip
    if value == 'auto':
        if is_hip:
            return 'rocm'
        if is_cuda:
            return 'cuda'
        raise RuntimeError('torch から CUDA または ROCm を検出できません')
    if value == 'cuda' and not is_cuda:
        raise RuntimeError('EXL3_BACKEND=cuda ですが、現在の PyTorch は CUDA 版ではありません')
    if value == 'rocm' and not is_hip:
        raise RuntimeError('EXL3_BACKEND=rocm ですが、現在の PyTorch は ROCm 版ではありません')
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('auto', 'rocm', 'cuda'),
                        default=os.environ.get('EXL3_BACKEND', 'auto'))
    args = parser.parse_args()
    backend = resolve_backend(args.backend)
    env = os.environ.copy()
    env['EXL3_BACKEND'] = backend
    env['EXL3_MUL1_MULT'] = '0x00DCD12D'
    if backend == 'rocm':
        env.setdefault('PYTORCH_ROCM_ARCH', 'gfx1201')
        env.setdefault('MAX_JOBS', '8')
    elif not env.get('TORCH_CUDA_ARCH_LIST'):
        arch_list = detect_cuda_arch_list()
        if arch_list:
            env['TORCH_CUDA_ARCH_LIST'] = arch_list
    env.pop('EXLLAMA_NOCOMPILE', None)
    subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace', '--force'], cwd=ROOT, env=env, check=True)
    info = verify_extension(backend)
    print(f"multiplier: {info['multiplier']:#010x}\n拡張: {info['path']}\nSHA-256: {info['sha256']}")


if __name__ == '__main__':
    main()
