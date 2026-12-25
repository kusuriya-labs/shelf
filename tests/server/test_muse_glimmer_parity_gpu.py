#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
REF_PATH = ROOT / "tools/quantize/exl3_int8/exllamav3/util/exl3_int8_ref.py"
_spec = importlib.util.spec_from_file_location("exl3_int8_ref", REF_PATH)
assert _spec is not None and _spec.loader is not None
exl3_int8_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exl3_int8_ref)

MUL24_MARKER = 0x00DCD12D
BAD_CODEBOOK_MARKER = 0x83DCD12D - (1 << 32)


def _hadamard128() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return h / math.sqrt(128.0)


H128 = _hadamard128()


def _block_fwht128(x: torch.Tensor, dim: int) -> torch.Tensor:
    if dim == 0:
        n = x.shape[0]
        return torch.einsum("ij,gjk->gik", H128, x.view(n // 128, 128, -1)).reshape_as(x)
    n = x.shape[1]
    return torch.einsum("gki,ij->gkj", x.view(-1, n // 128, 128), H128).reshape_as(x)


def _rms(x: torch.Tensor, weight: torch.Tensor | None, eps: float, constant_bias: float = 0.0) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        w = weight.float()
        if constant_bias != 0.0:
            w = w + constant_bias
        y = y * w
    return y


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    if theta == 0.0:
        return q, k
    _, length, _, dim = q.shape
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = torch.einsum("t,f->tf", torch.arange(length, dtype=torch.float32), inv)
    sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).view(1, 1, length, dim)
    cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).view(1, 1, length, dim)
    qt = q.float().transpose(1, 2)
    kt = k.float().transpose(1, 2)
    qt = qt * cos + _rotate_half(qt) * sin
    kt = kt * cos + _rotate_half(kt) * sin
    return qt.transpose(1, 2), kt.transpose(1, 2)


def _reference_forward(config: dict, weights: dict[str, torch.Tensor], input_ids: list[int]) -> torch.Tensor:
    text = config["text_config"]
    q_heads = text["num_attention_heads"]
    kv_heads = text["num_key_value_heads"]
    head_dim = text["head_dim"]
    eps = text["rms_norm_eps"]
    post_eps = text["post_norm_eps"]
    ids = torch.tensor([input_ids], dtype=torch.long)
    x = F.embedding(ids, weights["model.language_model.embed_tokens.weight"].float())
    x = _rms(x, None, eps)
    for idx, layer_type in enumerate(text["layer_types"]):
        prefix = f"model.language_model.layers.{idx}"
        ap = f"{prefix}.self_attn"
        y = _rms(x, weights[f"{prefix}.input_layernorm.weight"], eps, 1.0)
        q = F.linear(y, weights[f"{ap}.q_proj.weight"].float()).view(1, -1, q_heads, head_dim)
        k = F.linear(y, weights[f"{ap}.k_proj.weight"].float()).view(1, -1, kv_heads, head_dim)
        v = F.linear(y, weights[f"{ap}.v_proj.weight"].float()).view(1, -1, kv_heads, head_dim)
        gate = F.linear(y, weights[f"{ap}.gate_proj.weight"].float())
        q = _rms(q, None, eps)
        k = _rms(k, None, eps)
        q, k = _apply_rope(q, k, float(text["layer_rope_theta"][idx]))
        group = q_heads // kv_heads
        k_exp = k.repeat_interleave(group, dim=2)
        v_exp = v.repeat_interleave(group, dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k_exp) * (text["qk_scale_factor"] / math.sqrt(head_dim))
        length = q.shape[1]
        q_pos = torch.arange(length)
        k_pos = torch.arange(length)
        valid = k_pos[None, :] <= q_pos[:, None]
        if layer_type == "sliding_attention":
            valid &= k_pos[None, :] >= q_pos[:, None] - (text["sliding_window"] - 1)
        scores = scores.masked_fill(~valid.view(1, 1, length, length), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("bhqk,bkhd->bqhd", probs, v_exp).reshape(1, length, q_heads * head_dim)
        attn = attn * torch.sigmoid(gate)
        attn = F.linear(attn, weights[f"{ap}.o_proj.weight"].float())
        x = x + _rms(attn, weights[f"{prefix}.post_attention_layernorm.weight"], post_eps, 1.0)
        y = _rms(x, weights[f"{prefix}.pre_feedforward_layernorm.weight"], eps, 1.0)
        mlp_g = F.linear(y, weights[f"{prefix}.mlp.gate_proj.weight"].float())
        mlp_u = F.linear(y, weights[f"{prefix}.mlp.up_proj.weight"].float())
        mlp = F.linear(F.silu(mlp_g) * mlp_u, weights[f"{prefix}.mlp.down_proj.weight"].float())
        x = x + _rms(mlp, weights[f"{prefix}.post_feedforward_layernorm.weight"], post_eps, 1.0)
    x = _rms(x, weights["model.language_model.norm.weight"], eps, 0.0)
    logits = F.linear(x, weights["lm_head.weight"].float()) * float(text["output_multiplier"])
    cap = float(text["final_logit_softcapping"])
    if cap > 0.0:
        logits = cap * torch.tanh(logits / cap)
    return logits[0]


def _reference_greedy(config: dict, weights: dict[str, torch.Tensor], prompt: list[int], steps: int) -> tuple[list[int], np.ndarray]:
    seq = list(prompt)
    gen = []
    step_logits = []
    for _ in range(steps):
        logits = _reference_forward(config, weights, seq)[-1]
        step_logits.append(logits.numpy().astype(np.float32))
        tok = int(torch.argmax(logits).item())
        gen.append(tok)
        seq.append(tok)
    return gen, np.stack(step_logits, axis=0)


def _make_muse_config() -> dict:
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "image_token_id": 252,
        "video_token_id": 253,
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 128,
            "num_hidden_layers": 1,
        },
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": 256,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "max_position_embeddings": 1024,
            "sliding_window": 8,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "tie_word_embeddings": False,
            "hidden_activation": "silu",
            "attention_bias": False,
            "mlp_bias": False,
            "bos_token_id": 1,
            "eos_token_id": [254, 255],
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
        },
    }


def _build_bf16_checkpoint(directory: Path, config: dict) -> dict[str, torch.Tensor]:
    directory.mkdir(parents=True, exist_ok=True)
    text = config["text_config"]
    h = text["hidden_size"]
    f = text["intermediate_size"]
    q_dim = text["num_attention_heads"] * text["head_dim"]
    kv_dim = text["num_key_value_heads"] * text["head_dim"]
    v = text["vocab_size"]
    g = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}

    def mat(name: str, rows: int, cols: int, scale: float = 0.08):
        tensors[name] = (torch.randn((rows, cols), generator=g) * scale).bfloat16()

    mat("model.language_model.embed_tokens.weight", v, h, scale=0.35)
    tensors["model.language_model.norm.weight"] = (
        torch.cat((torch.full((h // 2,), 0.4), torch.full((h // 2,), 1.7)))
        + 0.1 * torch.randn((h,), generator=g)
    ).bfloat16()
    mat("lm_head.weight", v, h, scale=0.45)

    for idx in range(text["num_hidden_layers"]):
        p = f"model.language_model.layers.{idx}"
        for norm_name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            tensors[f"{p}.{norm_name}.weight"] = (-0.25 + 0.2 * torch.randn((h,), generator=g)).bfloat16()
        mat(f"{p}.self_attn.q_proj.weight", q_dim, h, scale=0.09)
        mat(f"{p}.self_attn.k_proj.weight", kv_dim, h, scale=0.09)
        mat(f"{p}.self_attn.v_proj.weight", kv_dim, h, scale=0.09)
        mat(f"{p}.self_attn.gate_proj.weight", q_dim, h, scale=0.12)
        mat(f"{p}.self_attn.o_proj.weight", h, q_dim, scale=0.09)
        mat(f"{p}.mlp.gate_proj.weight", f, h, scale=0.08)
        mat(f"{p}.mlp.up_proj.weight", f, h, scale=0.08)
        mat(f"{p}.mlp.down_proj.weight", h, f, scale=0.08)

    tensors["model.vision_tower.dummy.weight"] = torch.ones((16, 16), dtype=torch.bfloat16)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf8")
    save_file(tensors, str(directory / "model.safetensors"))
    return tensors


def _build_exl3_checkpoint(directory: Path, base_config: dict, bf16_tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    directory.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(json.dumps(base_config))
    cfg["quantization_config"] = {"quant_method": "exl3"}
    text = cfg["text_config"]
    h = text["hidden_size"]
    f = text["intermediate_size"]
    q_dim = text["num_attention_heads"] * text["head_dim"]
    kv_dim = text["num_key_value_heads"] * text["head_dim"]
    rng = np.random.default_rng(777)

    out_tensors: dict[str, torch.Tensor] = {}
    eff_weights: dict[str, torch.Tensor] = {}
    for k, val in bf16_tensors.items():
        if k.startswith("model.vision_tower."):
            out_tensors[k] = val
            continue
        if k in ("model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight") or "layernorm" in k:
            out_tensors[k] = val
            eff_weights[k] = val

    def pack_exl3(prefix: str, rows: int, cols: int, bits: int = 4, scale: float = 0.08):
        kt = cols // 16
        nt = rows // 16
        trellis_u16 = rng.integers(0, 65536, size=(kt, nt, 16 * bits), dtype=np.uint16)
        suh = torch.tensor(rng.choice([-1.0, 1.0], size=(cols,)).astype(np.float16), dtype=torch.float16)
        svh = torch.tensor((rng.choice([-1.0, 1.0], size=(rows,)) * scale).astype(np.float16), dtype=torch.float16)
        out_tensors[prefix + ".trellis"] = torch.from_numpy(trellis_u16.view(np.int16).copy())
        out_tensors[prefix + ".suh"] = suh
        out_tensors[prefix + ".svh"] = svh
        out_tensors[prefix + ".mul1"] = torch.tensor(MUL24_MARKER, dtype=torch.int32)

        q = exl3_int8_ref.decode_q(trellis_u16, mult=exl3_int8_ref.MUL24).astype(np.float32)
        w = torch.from_numpy(q * exl3_int8_ref.S_FIX)
        w = _block_fwht128(w, dim=1) * suh.float().unsqueeze(0)
        w = _block_fwht128(w, dim=0) * svh.float().unsqueeze(1)
        eff_weights[prefix + ".weight"] = w

    for idx in range(text["num_hidden_layers"]):
        p = f"model.language_model.layers.{idx}"
        for suffix, rows, cols, sc in (
            ("self_attn.q_proj", q_dim, h, 0.09),
            ("self_attn.k_proj", kv_dim, h, 0.09),
            ("self_attn.v_proj", kv_dim, h, 0.09),
            ("self_attn.gate_proj", q_dim, h, 0.12),
            ("self_attn.o_proj", h, q_dim, 0.09),
            ("mlp.gate_proj", f, h, 0.08),
            ("mlp.up_proj", f, h, 0.08),
            ("mlp.down_proj", h, f, 0.08),
        ):
            pack_exl3(f"{p}.{suffix}", rows, cols, bits=4, scale=sc)

    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    save_file(out_tensors, str(directory / "model.safetensors"))
    return eff_weights


def _build_dflash2_checkpoint(directory: Path, base_config: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    text = base_config["text_config"]
    h = text["hidden_size"]
    f = text["intermediate_size"]
    q_heads = text["num_attention_heads"]
    kv_heads = text["num_key_value_heads"]
    head_dim = text["head_dim"]
    v = text["vocab_size"]
    taps = [1, 2]
    conv_k = 2
    conv_g = 16
    sel_rank = 32
    sel_top_k = 8
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": f,
        "num_hidden_layers": 2,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "vocab_size": v,
        "is_causal": False,
        "tie_word_embeddings": False,
        "sliding_window": 16,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 250,
            "target_layer_ids": taps,
            "conv_kernel_size": conv_k,
            "conv_group_size": conv_g,
            "selector_rank": sel_rank,
            "selector_top_k": sel_top_k,
        },
    }
    g = torch.Generator().manual_seed(909)
    tensors: dict[str, torch.Tensor] = {}

    def mat(name: str, *shape: int, scale: float = 0.06):
        tensors[name] = (torch.randn(shape, generator=g) * scale).bfloat16()

    def norm(name: str, dim: int):
        tensors[name] = (1.0 + 0.05 * torch.randn((dim,), generator=g)).bfloat16()

    mat("fc.weight", h, len(taps) * h)
    norm("hidden_norm.weight", h)
    norm("norm.weight", h)
    for idx in range(2):
        p = f"layers.{idx}"
        norm(f"{p}.input_layernorm.weight", h)
        norm(f"{p}.post_attention_layernorm.weight", h)
        mat(f"{p}.self_attn.q_proj.weight", q_heads * head_dim, h)
        mat(f"{p}.self_attn.k_proj.weight", kv_heads * head_dim, h)
        mat(f"{p}.self_attn.v_proj.weight", kv_heads * head_dim, h)
        mat(f"{p}.self_attn.o_proj.weight", h, q_heads * head_dim)
        norm(f"{p}.self_attn.q_norm.weight", head_dim)
        norm(f"{p}.self_attn.k_norm.weight", head_dim)
        proj_out = 2 * conv_k * (h // conv_g)
        for conv in ("attention_conv", "mlp_conv"):
            mat(f"{p}.{conv}.base_kernel", 2, conv_k, h, scale=0.05)
            mat(f"{p}.{conv}.kernel_projection.weight", proj_out, h, scale=0.05)
        mat(f"{p}.mlp.gate_proj.weight", f, h)
        mat(f"{p}.mlp.up_proj.weight", f, h)
        mat(f"{p}.mlp.down_proj.weight", h, f)
    mat("candidate_selector.hidden_projection.weight", sel_rank, h)
    mat("candidate_selector.predecessor_codebook", v, sel_rank)
    mat("candidate_selector.successor_codebook", v, sel_rank)

    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    save_file(tensors, str(directory / "model.safetensors"))
    return cfg


def _parse_generated_ids(stdout: str) -> list[int]:
    for line in stdout.splitlines():
        if line.startswith("GENERATED_IDS="):
            body = line.split("=", 1)[1].strip()
            return [int(x) for x in body.split(",") if x]
    raise RuntimeError(f"GENERATED_IDS missing in stdout:\n{stdout}")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0.0 else 0.0


def _run_compute(binary: Path, model_dir: Path, prompt: list[int], steps: int, kv_dtype: str,
                 extra_args: list[str] | None = None, dump_logits: Path | None = None,
                 vocab_size: int = 256, max_seq_len: int = 128) -> tuple[list[int], np.ndarray | None, str, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(" ".join(str(x) for x in prompt))
        prompt_path = Path(tf.name)
    try:
        cmd = [
            str(binary),
            "--model-dir", str(model_dir),
            "--input-ids-file", str(prompt_path),
            "--max-new-tokens", str(steps),
            "--max-seq-len", str(max_seq_len),
            "--kv-cache-dtype", kv_dtype,
            "--no-mtp",
            "--arena-gib", "2",
            "--device", "0",
            "--temperature", "0",
        ]
        if dump_logits is not None:
            if dump_logits.exists():
                dump_logits.unlink()
            cmd.extend(["--dump-logits", str(dump_logits)])
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"shelf-compute failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        ids = _parse_generated_ids(proc.stdout)
        logits = None
        if dump_logits is not None:
            raw = np.fromfile(dump_logits, dtype=np.float32)
            logits = raw.reshape(steps, vocab_size)
        return ids, logits, proc.stdout, proc.stderr
    finally:
        prompt_path.unlink(missing_ok=True)


def _run_serve_leak_check(binary: Path, model_dir: Path, draft_dir: Path, prompt: list[int], expected_ids: list[int]):
    cmd = [
        str(binary),
        "--serve-stdio",
        "--model-dir", str(model_dir),
        "--dflash2-model-dir", str(draft_dir),
        "--dflash2-drafts", "7",
        "--max-seq-len", "128",
        "--max-concurrent-requests", "4",
        "--kv-cache-dtype", "bf16",
        "--no-mtp",
        "--arena-gib", "2",
        "--device", "0",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    try:
        proc.stdin.write(json.dumps({"op": "ping"}) + "\n")
        proc.stdin.flush()
        pong = json.loads(proc.stdout.readline())
        assert pong.get("event") == "pong", f"unexpected pong event: {pong}"
        assert pong.get("capabilities", {}).get("spec_mode") == "dflash2", f"unexpected caps: {pong}"
        reqs = [
            {"op": "generate", "request_id": 1, "input_ids": prompt, "max_new_tokens": len(expected_ids), "temperature": 0.0, "ignore_eos": True},
            {"op": "generate", "request_id": 2, "input_ids": prompt, "max_new_tokens": len(expected_ids), "temperature": 0.0, "ignore_eos": True},
        ]
        for req in reqs:
            proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        done: dict[int, list[int]] = {}
        while len(done) < len(reqs):
            line = proc.stdout.readline()
            assert line, f"unexpected EOF from serve process; stderr={proc.stderr.read()}"
            ev = json.loads(line)
            if ev.get("event") == "done":
                done[int(ev["request_id"])] = [int(x) for x in ev["generated_ids"]]
            elif ev.get("event") == "error":
                raise RuntimeError(f"serve error: {ev}")
        assert done[1] == expected_ids, f"serve req 1 mismatch: {done[1]} vs {expected_ids}"
        assert done[2] == expected_ids, f"serve req 2 mismatch: {done[2]} vs {expected_ids}"
        proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
        proc.stdin.flush()
        proc.stdin.close()
        stderr = proc.stderr.read()
        rc = proc.wait(timeout=60)
        assert rc == 0, f"serve exited {rc}: {stderr}"
        assert "SERVE_POOL_USAGE kv=0 seq=0 gdn=0" in stderr, f"pool leak detected:\n{stderr}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


def main():
    build_dir = Path(os.environ.get("SHELF_BUILD_DIR", str(ROOT / "build-gfx1201")))
    binary = build_dir / "shelf-compute"
    assert binary.is_file(), f"missing binary: {binary}"

    config = _make_muse_config()
    vocab = config["text_config"]["vocab_size"]
    prompt = [5, 17, 23, 41, 59, 73, 89, 101, 113, 127, 139, 149]
    prompt_perturbed = [200] + prompt[1:]
    steps = 6

    with tempfile.TemporaryDirectory(prefix="muse-glimmer-parity-", dir=build_dir) as tmp:
        root = Path(tmp)
        bf16_dir = root / "bf16"
        exl3_dir = root / "exl3"
        draft_dir = root / "dflash2"
        logits_path = root / "logits.bin"

        bf16_tensors = _build_bf16_checkpoint(bf16_dir, config)
        ref_ids, ref_logits = _reference_greedy(config, bf16_tensors, prompt, steps)
        ref_ids_p, ref_logits_p = _reference_greedy(config, bf16_tensors, prompt_perturbed, steps)
        assert np.max(np.abs(ref_logits[0] - ref_logits_p[0])) > 1e-4, "global NoPE layer must observe token 0"

        gpu_ids, gpu_logits, _, gpu_err = _run_compute(binary, bf16_dir, prompt, steps, "bf16", dump_logits=logits_path, vocab_size=vocab)
        assert gpu_logits is not None and np.all(np.isfinite(gpu_logits))
        assert "embedding (pinned)" in gpu_err, f"missing host pinned embedding report in stderr:\n{gpu_err}"
        max_abs = float(np.max(np.abs(gpu_logits - ref_logits)))
        cos = _cosine(gpu_logits, ref_logits)
        print(f"[BF16 AR] ids={gpu_ids} ref={ref_ids} max_abs={max_abs:.5f} cos={cos:.6f}")
        assert gpu_ids == ref_ids, f"BF16 AR greedy mismatch: {gpu_ids} != {ref_ids}"
        assert max_abs < 0.25 and cos > 0.9995, f"BF16 AR parity failed: max_abs={max_abs} cos={cos}"

        tied_dir = root / "bf16_tied"
        tied_dir.mkdir()
        tied_cfg = json.loads(json.dumps(config))
        tied_cfg["text_config"]["tie_word_embeddings"] = True
        tied_tensors = {k: v for k, v in bf16_tensors.items() if k != "lm_head.weight"}
        (tied_dir / "config.json").write_text(json.dumps(tied_cfg), encoding="utf8")
        save_file(tied_tensors, str(tied_dir / "model.safetensors"))
        tied_ref_tensors = dict(tied_tensors)
        tied_ref_tensors["lm_head.weight"] = tied_tensors["model.language_model.embed_tokens.weight"]
        tied_ref_ids, tied_ref_logits = _reference_greedy(tied_cfg, tied_ref_tensors, prompt, steps)
        tied_gpu_ids, tied_gpu_logits, _, tied_err = _run_compute(
            binary, tied_dir, prompt, steps, "bf16", dump_logits=logits_path, vocab_size=vocab
        )
        assert tied_gpu_logits is not None and np.all(np.isfinite(tied_gpu_logits))
        assert "embedding (pinned)" in tied_err, f"missing host pinned embedding report for tied model:\n{tied_err}"
        tied_cos = _cosine(tied_gpu_logits, tied_ref_logits)
        tied_max = float(np.max(np.abs(tied_gpu_logits - tied_ref_logits)))
        print(f"[BF16 tied host-embed/vram-head] ids={tied_gpu_ids} ref={tied_ref_ids} max_abs={tied_max:.5f} cos={tied_cos:.6f}")
        assert tied_gpu_ids == tied_ref_ids, f"Tied BF16 AR greedy mismatch: {tied_gpu_ids} != {tied_ref_ids}"
        assert tied_max < 0.25 and tied_cos > 0.9995, f"Tied BF16 parity failed: max_abs={tied_max} cos={tied_cos}"

        gpu_ids_p, gpu_logits_p, _, _ = _run_compute(binary, bf16_dir, prompt_perturbed, steps, "bf16", dump_logits=logits_path, vocab_size=vocab)
        assert gpu_logits_p is not None
        max_abs_p = float(np.max(np.abs(gpu_logits_p - ref_logits_p)))
        cos_p = _cosine(gpu_logits_p, ref_logits_p)
        print(f"[BF16 SWA+NoPE boundary] ids={gpu_ids_p} ref={ref_ids_p} max_abs={max_abs_p:.5f} cos={cos_p:.6f}")
        assert gpu_ids_p == ref_ids_p, f"SWA boundary greedy mismatch: {gpu_ids_p} != {ref_ids_p}"
        assert max_abs_p < 0.25 and cos_p > 0.9995

        for kv_mode in ("fp8", "rotg4:k4v4", "rotg4:k5v4"):
            kv_ids, kv_logits, _, _ = _run_compute(binary, bf16_dir, prompt, steps, kv_mode, dump_logits=logits_path, vocab_size=vocab)
            assert kv_logits is not None and np.all(np.isfinite(kv_logits))
            cos_p0 = _cosine(kv_logits[0], ref_logits[0])
            cos_d1 = _cosine(kv_logits[1], ref_logits[1])
            max_p0 = float(np.max(np.abs(kv_logits[0] - ref_logits[0])))
            max_d1 = float(np.max(np.abs(kv_logits[1] - ref_logits[1])))
            print(f"[KV {kv_mode}] ids={kv_ids} cos_prefill={cos_p0:.6f} cos_decode1={cos_d1:.6f} max_p0={max_p0:.5f} max_d1={max_d1:.5f}")
            assert kv_ids[:2] == ref_ids[:2], f"KV {kv_mode} prefill+decode1 greedy mismatch: {kv_ids[:2]} != {ref_ids[:2]}"
            assert cos_p0 > 0.995 and cos_d1 > 0.995, f"KV {kv_mode} cosine too low: prefill={cos_p0} decode1={cos_d1}"

        exl3_eff = _build_exl3_checkpoint(exl3_dir, config, bf16_tensors)
        exl3_ref_ids, _ = _reference_greedy(config, exl3_eff, prompt, steps)
        exl3_gpu_ids, exl3_gpu_logits, _, _ = _run_compute(binary, exl3_dir, prompt, steps, "bf16", dump_logits=logits_path, vocab_size=vocab)
        assert exl3_gpu_logits is not None and np.all(np.isfinite(exl3_gpu_logits))
        teacher_exl3 = np.stack([
            _reference_forward(config, exl3_eff, prompt + exl3_gpu_ids[:s])[-1].numpy().astype(np.float32)
            for s in range(steps)
        ], axis=0)
        exl3_cos = _cosine(exl3_gpu_logits, teacher_exl3)
        exl3_max = float(np.max(np.abs(exl3_gpu_logits - teacher_exl3)))
        print(f"[EXL3-INT8 4-bit AR] ids={exl3_gpu_ids} ref0={exl3_ref_ids[0]} teacher_cos={exl3_cos:.6f} teacher_max_abs={exl3_max:.5f}")
        assert exl3_gpu_ids[0] == exl3_ref_ids[0], f"EXL3 step-0 greedy mismatch: {exl3_gpu_ids[0]} != {exl3_ref_ids[0]}"
        assert exl3_cos > 0.998 and exl3_max < 0.45, f"EXL3 teacher-forced parity failed: cos={exl3_cos} max_abs={exl3_max}"

        _build_dflash2_checkpoint(draft_dir, config)
        df_ids, _, df_out, _ = _run_compute(
            binary, bf16_dir, prompt, steps, "bf16",
            extra_args=["--dflash2-model-dir", str(draft_dir), "--dflash2-drafts", "7"],
            vocab_size=vocab,
        )
        print(f"[DFlash2 chain] ids={df_ids} ref={ref_ids}")
        assert df_ids == ref_ids, f"DFlash2 chain greedy mismatch: {df_ids} != {ref_ids}"

        df_tree_ids, _, _, _ = _run_compute(
            binary, bf16_dir, prompt, steps, "bf16",
            extra_args=["--dflash2-model-dir", str(draft_dir), "--dflash2-drafts", "7", "--dflash2-tree-budget", "8"],
            vocab_size=vocab,
        )
        print(f"[DFlash2 tree] ids={df_tree_ids} ref={ref_ids}")
        assert df_tree_ids == ref_ids, f"DFlash2 tree greedy mismatch: {df_tree_ids} != {ref_ids}"

        df_exl3_ids, _, _, _ = _run_compute(
            binary, exl3_dir, prompt, steps, "rotg4:k4v4",
            extra_args=["--dflash2-model-dir", str(draft_dir), "--dflash2-drafts", "7"],
            vocab_size=vocab,
        )
        exl3_rot_ids, _, _, _ = _run_compute(binary, exl3_dir, prompt, steps, "rotg4:k4v4", vocab_size=vocab)
        print(f"[EXL3 + RotG4 + DFlash2] ids={df_exl3_ids} ar={exl3_rot_ids}")
        assert df_exl3_ids == exl3_rot_ids, f"EXL3+RotG4+DFlash2 greedy mismatch: {df_exl3_ids} != {exl3_rot_ids}"

        _run_serve_leak_check(binary, bf16_dir, draft_dir, prompt, ref_ids)
        print("[Serve + DFlash2 pool leak check] SERVE_POOL_USAGE kv=0 seq=0 gdn=0 PASS")

        long_prompt = [int((i * 37 + 11) % 240) for i in range(136)]
        long_steps = 3
        long_ref_ids, long_ref_logits = _reference_greedy(config, bf16_tensors, long_prompt, long_steps)
        long_margins = [
            float(np.sort(long_ref_logits[s])[-1] - np.sort(long_ref_logits[s])[-2])
            for s in range(long_steps)
        ]
        for kv_mode in ("bf16", "fp8"):
            lp_ids, lp_logits, _, _ = _run_compute(
                binary, bf16_dir, long_prompt, long_steps, kv_mode,
                dump_logits=logits_path, vocab_size=vocab, max_seq_len=256,
            )
            assert lp_logits is not None and np.all(np.isfinite(lp_logits))
            lp_teacher = np.stack([
                _reference_forward(config, bf16_tensors, long_prompt + lp_ids[:s])[-1].numpy().astype(np.float32)
                for s in range(long_steps)
            ], axis=0)
            cos_p0 = _cosine(lp_logits[0], lp_teacher[0])
            cos_d1 = _cosine(lp_logits[1], lp_teacher[1])
            cos_all = _cosine(lp_logits, lp_teacher)
            max_p0 = float(np.max(np.abs(lp_logits[0] - lp_teacher[0])))
            max_all = float(np.max(np.abs(lp_logits - lp_teacher)))
            print(f"[Long prefill 136 qks=3.87 KV {kv_mode}] ids={lp_ids} ref={long_ref_ids} margins={[round(m,4) for m in long_margins]} cos_p0={cos_p0:.6f} cos_d1={cos_d1:.6f} cos_all={cos_all:.6f} max_p0={max_p0:.5f} max_all={max_all:.5f}")
            assert lp_ids[0] == long_ref_ids[0], f"Long prefill {kv_mode} step-0 mismatch: {lp_ids[0]} != {long_ref_ids[0]}"
            if kv_mode == "bf16":
                assert cos_all > 0.999 and max_all < 0.25, f"Long prefill bf16 parity failed: cos={cos_all} max={max_all}"
            else:
                assert cos_p0 > 0.993 and cos_d1 > 0.993 and cos_all > 0.993, f"Long prefill {kv_mode} parity failed: cos_p0={cos_p0} cos_d1={cos_d1} cos_all={cos_all}"

        cfg_rot_pf = json.loads(json.dumps(config))
        cfg_rot_pf["text_config"]["qk_scale_factor"] = 1.0
        rot_pf_dir = root / "bf16_qks1"
        rot_pf_tensors = _build_bf16_checkpoint(rot_pf_dir, cfg_rot_pf)
        rot_pf_ref_ids, rot_pf_ref_logits = _reference_greedy(cfg_rot_pf, rot_pf_tensors, long_prompt, 2)
        for kv_mode in ("bf16", "fp8", "rotg4:k4v4", "rotg4:k5v4"):
            rp_ids, rp_logits, _, _ = _run_compute(
                binary, rot_pf_dir, long_prompt, 2, kv_mode,
                dump_logits=logits_path, vocab_size=vocab, max_seq_len=256,
            )
            assert rp_logits is not None and np.all(np.isfinite(rp_logits))
            rp_teacher = np.stack([
                _reference_forward(cfg_rot_pf, rot_pf_tensors, long_prompt + rp_ids[:s])[-1].numpy().astype(np.float32)
                for s in range(2)
            ], axis=0)
            cos_p0 = _cosine(rp_logits[0], rp_teacher[0])
            cos_d1 = _cosine(rp_logits[1], rp_teacher[1])
            max_p0 = float(np.max(np.abs(rp_logits[0] - rp_teacher[0])))
            print(f"[Long prefill 136 qks=1.0 KV {kv_mode}] ids={rp_ids} ref={rot_pf_ref_ids} cos_p0={cos_p0:.6f} cos_d1={cos_d1:.6f} max_p0={max_p0:.5f}")
            assert rp_ids[0] == rot_pf_ref_ids[0], f"Long prefill qks=1.0 {kv_mode} step-0 mismatch: {rp_ids[0]} != {rot_pf_ref_ids[0]}"
            if kv_mode == "bf16":
                assert cos_p0 > 0.9995 and cos_d1 > 0.9995 and max_p0 < 0.15
            elif kv_mode == "fp8":
                assert cos_p0 > 0.995 and cos_d1 > 0.995
            elif kv_mode == "rotg4:k4v4":
                assert cos_p0 > 0.990 and cos_d1 > 0.990
            else:
                assert cos_p0 > 0.993 and cos_d1 > 0.993

        bad_exl3_dir = root / "exl3_bad_mul1"
        bad_exl3_dir.mkdir()
        (bad_exl3_dir / "config.json").write_text((exl3_dir / "config.json").read_text(encoding="utf8"), encoding="utf8")
        from safetensors.torch import load_file
        bad_tensors = load_file(str(exl3_dir / "model.safetensors"))
        bad_tensors["model.language_model.layers.0.self_attn.q_proj.mul1"] = torch.tensor(BAD_CODEBOOK_MARKER, dtype=torch.int32)
        save_file(bad_tensors, str(bad_exl3_dir / "model.safetensors"))
        bad_in = root / "bad_in.txt"
        bad_in.write_text("1 2 3 4", encoding="utf8")
        bad_proc = subprocess.run([
            str(binary), "--model-dir", str(bad_exl3_dir), "--input-ids-file", str(bad_in),
            "--max-new-tokens", "2", "--max-seq-len", "64", "--kv-cache-dtype", "bf16",
            "--no-mtp", "--arena-gib", "2", "--device", "0", "--temperature", "0",
        ], capture_output=True, text=True, timeout=60)
        assert bad_proc.returncode != 0 and "mul24" in bad_proc.stderr.lower(), (
            f"bad mul1 marker was not rejected: rc={bad_proc.returncode}\n{bad_proc.stderr}"
        )
        print("[EXL3 bad mul1 rejection] PASS")

    print("test_muse_glimmer_parity_gpu: ALL PASS")


if __name__ == "__main__":
    main()
