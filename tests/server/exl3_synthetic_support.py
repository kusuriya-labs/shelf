from pathlib import Path
import json
import math
import struct
import subprocess
import tempfile

BF16_ONE = 0x3F80
MUL24_MARKER = 0xDCD12D
BAD_CODEBOOK_MARKER = 0x83DCD12D - (1 << 32)


def add_exl3_linear_tensors(tensors, key, rows, cols, tile_k=64):
    tensors[key + '.trellis'] = ('I16', (cols // 16, rows // 16, tile_k), 0)
    tensors[key + '.suh'] = ('F16', (cols,), 1)
    tensors[key + '.svh'] = ('F16', (rows,), 1)
    tensors[key + '.mul1'] = ('I32', (), MUL24_MARKER)


def write_checkpoint(path, tensors):
    formats = {'BF16': '<H', 'F16': '<e', 'I16': '<h', 'I32': '<i'}
    header = {}
    offset = 0
    for key, (dtype, shape, _) in tensors.items():
        end = offset + math.prod(shape) * struct.calcsize(formats[dtype])
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header).encode()
    raw += b' ' * (-len(raw) % 8)
    with path.open('wb') as stream:
        stream.write(struct.pack('<Q', len(raw)) + raw)
        for dtype, shape, value in tensors.values():
            stream.write(struct.pack(formats[dtype], value) * math.prod(shape))


def run_exl3_synthetic_check(build_dir, tmp_prefix, config, tensors_fn, bad_mul1_key):
    with tempfile.TemporaryDirectory(prefix=tmp_prefix, dir=build_dir) as tmp:
        root = Path(tmp)
        (root / 'config.json').write_text(json.dumps(config))
        (root / 'input.txt').write_text('1 2 3 4')
        tensors = tensors_fn()
        checkpoint = root / 'model.safetensors'
        write_checkpoint(checkpoint, tensors)
        command = [
            str(build_dir / 'shelf-compute'),
            '--model-dir', str(root),
            '--input-ids-file', str(root / 'input.txt'),
            '--max-new-tokens', '4',
            '--max-seq-len', '128',
            '--kv-cache-dtype', 'bf16',
            '--no-mtp',
            '--arena-gib', '2',
            '--device', '0',
            '--temperature', '0',
        ]
        good = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if good.returncode or 'GENERATED_IDS=0,0,0,0' not in good.stdout.splitlines():
            raise RuntimeError(f'valid fixture failed: {good.stdout}\n{good.stderr}')
        tensors[bad_mul1_key] = ('I32', (), BAD_CODEBOOK_MARKER)
        write_checkpoint(checkpoint, tensors)
        bad = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if bad.returncode == 0 or 'exl3 codebook is not mul24' not in bad.stderr:
            raise RuntimeError(f'unexpected marker check (exit {bad.returncode}): {bad.stdout}\n{bad.stderr}')
