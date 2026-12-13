# Shelf

[日本語](README.md) | **English**

A lightweight, minimal-dependency, practicality-first LLM inference engine designed from scratch for AMD RDNA4 GPUs (Radeon AI PRO R9700 / `gfx1201`).

- **RDNA4-Native × EXL3-INT8**: Custom `EXL3-INT8` (`mul24`) trellis quantization that decodes directly onto an INT8 grid, paired with dedicated WMMA and fused megakernels for high throughput from single-stream decode to 16-way concurrency and long-context prefill
- **VRAM-Efficient 1Mi Context**: Rotated quantized KV cache (`rotg4:k4v4` / `k5v4`), Radix Prefix Cache, and compressed PLE/Engram tables fit `Qwen4-35B-A3B` with a 1Mi context window and multi-request serving on a single 32 GiB R9700
- **Integrated Speculative Decoding**: MTP, DFlash2, DFly2, and Online N-gram hybrid speculation integrated with continuous batching and HIP Graphs for high effective speeds on coding and agentic workloads
- **1–4 GPU Scaling in One Repository**: Multi-GPU execution (TP / EP / PP), an OpenAI-compatible server (`shelf-server`) with tool calling and structured outputs, and the built-in quantizer (`tools/quantize/`) with minimal dependencies

## Benchmarks & Launch Examples (Qwen4-35B-A3B / R9700)

**Full benchmark site with reproduction steps**: [English](https://jyohukuchan.github.io/r9700-local-llm-bench-en/) | [日本語](https://jyohukuchan.github.io/r9700-local-llm-bench/)

### 1× R9700

| Engine | Decode c=1 (tok/s) | Decode c=4 total (tok/s/user) | Decode c=16 total (tok/s/user) | Prefill 16Ki (tok/s) | KLD |
|---|---:|---:|---:|---:|---:|
| **shelf** | **185.4** | **399.0** (99.7) | **583.7** (36.5) | **8,709** | 0.0272 |
| llama.cpp | 88.3 | 171.0 (42.8) | 203.6 (12.7) | 2,663 | 0.0189 |
| Strata (Balanced) | 100.4 | 38.5 (9.6) | — | 1,833 | 0.0231 |
| Strata (GSQ-RCO) | 75.8 | 118.5 (29.6) | — | 2,210 | 0.0395 |

### 2× R9700 (`shelf`)

| Config | Decode c=1 (tok/s) | Decode c=4 total (tok/s/user) | Decode c=16 total (tok/s/user) | Prefill 16Ki (tok/s) |
|---|---:|---:|---:|---:|
| **EP=2 (MTP K=2)** | **209.2** | 490.6 (122.7) | **760.3** (47.5) | **10,202** |
| **TP=2 (MTP K=2)** | 208.2 | **502.4** (125.6) | 753.4 (47.1) | 9,743 |

### Build & Run (Qwen4-35B-A3B)

Build:
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build --parallel
```

Download model ([Qwen4-35B-A3B-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8): `--revision 4bpw` body + PLE-Ngram [`ple-ngram4` (default) / `ple-ngram6` / `ple-ngram8`]):
```bash
MODEL_DIR=models/Qwen4-35B-A3B-EXL3-INT8-4bpw
hf download kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8 --revision 4bpw --local-dir "$MODEL_DIR"
# For PLE-Ngram, choose ple-ngram4 (default), ple-ngram6, or ple-ngram8
hf download kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8 --revision ple-ngram4 \
    --include 'ngram_manifest.json' --include 'table_*.safetensors' \
    --local-dir "$MODEL_DIR"
```

Run (1× R9700 — minimal launch automatically selects `rotg4:k4v4` + `MTP` + `auto` context up to 128K):
```bash
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --port 8123
```

Use `--no-mtp --kv-cache-dtype bf16 --max-seq-len 32768` to restore the previous 32K context with BF16 KV and autoregressive decoding. An explicit context length stays fixed. Startup fails if the KV cache does not fit.

These examples request a 1Mi context on one GPU or two GPUs with EP=2.
```bash
# 1× R9700, 1Mi context
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --max-seq-len 1048576 \
    --port 8123

# 2× R9700, EP=2, 1Mi context
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --device 0,1 --expert-parallel 2 \
    --max-seq-len 1048576 \
    --port 8123
```

> **Recommended Qwen4 Sampling & Reasoning Control**: For Qwen4 models, `shelf-server` defaults to `presence_penalty=1.0` (automatically paired with `post_thinking.presence_penalty=0.0` after `</think>` when thinking is enabled) to discourage repeated tokens during reasoning (override server-wide with `--default-presence-penalty`, or pass `"presence_penalty": 0.0` per request to disable). When capping thinking length, prefer `presence_penalty` + `soft_close` (`reasoning_budget_tokens >= 4096` with default `reasoning_close_mode="soft"`) over small hard thinking budgets (`< 4096`). See [docs/user/server.md](docs/user/server.md) for details.

## Documentation

> Note: The linked documents under `docs/` and `AGENTS.md` are currently written in Japanese.

The canonical references for supported features, design specifications, and performance numbers live in [docs/](docs/README.md). See [AGENTS.md](AGENTS.md) for development philosophy and coding conventions.

### User Guides ([docs/user/](docs/user/README.md))

- [build.md](docs/user/build.md) — Requirements, build steps, CMake options, and ROCm troubleshooting
- [quantize.md](docs/user/quantize.md) — EXL3-INT8 (`mul24`) and Ngram4 / Ngram5 conversion, verification, and quality checks
- [compute.md](docs/user/compute.md) — `shelf-compute` (single-shot inference, `--serve-stdio`, DFlash2 / MTP / Prefix Cache)
- [server.md](docs/user/server.md) — Chat Completions and Responses API (`/v1/responses`), replicas (`--data-parallel`), host KV offload (`--kv-vram-tokens`), and tiered caching (`--kv-tier-dir`)
- [hy4_flash.md](docs/user/hy4_flash.md) — Hy4-flash placement and DFly2 settings
- [multi-gpu.md](docs/user/multi-gpu.md) — Multi-GPU execution via PP / EP / TP and per-model support
- [bench.md](docs/user/bench.md) — `shelf-bench` (`pp` / `tg` / `quality` / microbench)
- [env_vars.md](docs/user/env_vars.md) — `SHELF_*` environment variable reference (canonical)
- [recipes/](docs/user/recipes/) — Recipe index

### Developer, Performance, and R&D

- [docs/developer/README.md](docs/developer/README.md) — Developer documentation (architecture, runtime, quantization, kernels, and test contracts)
- [docs/perf/README.md](docs/perf/README.md) — Performance and benchmarks (current numbers, methodology, and quality evaluation)
  - [Qwen3.8-27B Inference Engine Comparison Report (Single R9700)](docs/perf/engine-compare-qwen38-27b-r9700.en.md)
- [docs/research/README.md](docs/research/README.md) — R&D records (experiment logs, adoption decisions, and rejection rationale)

## Supported Models & Pre-Quantized Checkpoints

Pre-quantized checkpoints (EXL3-INT8, PLE/Engram Ngram, and DFlash2 / DFly2 drafters) are published in unified Hugging Face repositories (select variants via `--revision`):

- **Hugging Face**: [https://huggingface.co/kusuriya-labs](https://huggingface.co/kusuriya-labs)
  - [Qwen4-35B-A3B-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8): `--revision 4bpw`, `ple-ngram4` (default) / `ple-ngram6` / `ple-ngram8`
  - [Qwen3.8-Flash-Next-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8): `--revision 4bpw`, `3.05bpw`, `ple-ngram4`
  - [Hy4-flash-EXL3-INT8](https://huggingface.co/kusuriya-labs/Hy4-flash-EXL3-INT8): `--revision 4bpw`, `3.5bpw`, `engram-ngram4` (for `--engram-dir`), `dfly-4bpw` (for `--dfly-dir`)
  - [Qwen3.8-27B-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen3.8-27B-EXL3-INT8): `--revision 4bpw`, `3.05bpw`, `dflash2-4bpw`, `dflash2-fp8`

| Model Family | Notable Models | Key Features |
|---|---|---|
| **Qwen4** | `Qwen4-35B-A3B` | EXL3-INT8, PLE-Ngram4 / 6 / 8, MTP / DFlash2 / Online N-gram, 1× / 2× GPU (EP / TP) |
| **Qwen3.8-Flash-Next** | `Qwen3.8-Flash-Next` | EXL3-INT8 / MXFP4, PLE-Ngram4, MTP, 4× GPU (EP / TP / PP) |
| **Hy4-Flash** | `Hy4-flash` | EXL3-INT8, Engram-Ngram4, DFly2, 4× GPU (TP=4 / TP=2×EP=2) |
| **Qwen3.8 / 3.6 / 3.5** | `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, etc. | EXL3-INT8 / MXFP4, DFlash2 / MTP, PP / TP |
| **Inkling-2** | `Inkling-2-Mini` | EXL3-INT8 |
| **Translation** | `Hy-MT3` (`7B` / `1.8B`), `PLaMo-3-Translate` (`2B` / `8B`) | EXL3-INT8 |

## Contributors

- **jyohukuchan** — EXL3-INT8 development / EXL3-INT8 kernel optimization / structured outputs, etc.

## License

MIT — [LICENSE](LICENSE)
