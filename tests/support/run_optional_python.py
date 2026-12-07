import argparse
import ctypes
import importlib
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--module', action='append', default=[])
    parser.add_argument('--ngram-library')
    parser.add_argument('--torch-gpu', action='store_true')
    parser.add_argument('--pytest', action='store_true')
    parser.add_argument('script')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        for module in args.module:
            if module == 'exllamav3_ext':
                sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/quantize/exl3_int8'))
            importlib.import_module(module)
        if args.ngram_library:
            ctypes.CDLL(args.ngram_library)
            os.environ['SHELF_NGRAM_LIB'] = args.ngram_library
        if args.torch_gpu:
            import torch
            if not torch.cuda.is_available():
                print('SKIP: PyTorch が利用できる GPU がありません')
                return 77
    except (ImportError, OSError) as exc:
        print(f'SKIP: {exc}')
        return 77

    command = [sys.executable]
    if args.pytest:
        command.extend(['-m', 'pytest', '-q'])
    os.execv(sys.executable, [*command, args.script, *args.args])


if __name__ == '__main__':
    sys.exit(main())
