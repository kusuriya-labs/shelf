from pathlib import Path
import json
import subprocess
import tempfile

MUL24_MARKER = 0xDCD12D
BAD_CODEBOOK_MARKER = 0x83DCD12D - (1 << 32)


def add_exl3_linear_tensors(tensors, torch_mod, key, rows, cols, tile_k=64):
    tensors[key + '.trellis'] = torch_mod.zeros((cols // 16, rows // 16, tile_k), dtype=torch_mod.int16)
    tensors[key + '.suh'] = torch_mod.ones(cols, dtype=torch_mod.float16)
    tensors[key + '.svh'] = torch_mod.ones(rows, dtype=torch_mod.float16)
    tensors[key + '.mul1'] = torch_mod.tensor(MUL24_MARKER, dtype=torch_mod.int32)


def run_exl3_synthetic_check(build_dir, model_dir, tmp_prefix, config_updates,
                             tensors_fn, bad_mul1_key, torch_mod, save_file_fn):
    with tempfile.TemporaryDirectory(prefix=tmp_prefix, dir=build_dir) as tmp:
        root = Path(tmp)
        config = json.loads((model_dir / 'config.json').read_text())
        config.update(config_updates)
        (root / 'config.json').write_text(json.dumps(config))
        (root / 'input.txt').write_text('1 2 3 4')
        tensors = tensors_fn()
        checkpoint = root / 'model.safetensors'
        save_file_fn(tensors, str(checkpoint))
        command = [
            str(build_dir / 'shelf-compute'),
            '--model-dir', str(root),
            '--input-ids-file', str(root / 'input.txt'),
            '--max-new-tokens', '4',
            '--max-seq-len', '128',
            '--arena-gib', '2',
            '--device', '0',
            '--temperature', '0',
        ]
        good = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if good.returncode or 'GENERATED_IDS=0,0,0,0' not in good.stdout:
            raise RuntimeError(f'valid fixture failed: {good.stdout}\n{good.stderr}')
        tensors[bad_mul1_key] = torch_mod.tensor(BAD_CODEBOOK_MARKER, dtype=torch_mod.int32)
        save_file_fn(tensors, str(checkpoint))
        bad = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if bad.returncode == 0 or 'hf exl3 codebook is not mul24' not in bad.stderr:
            raise RuntimeError(f'invalid marker accepted: {bad.stdout}\n{bad.stderr}')
