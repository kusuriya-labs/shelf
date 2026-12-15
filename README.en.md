# Shelf

[Japanese](README.md) | **English**

Shelf is a lightweight LLM inference engine built from scratch for AMD RDNA4 GPUs (Radeon AI PRO R9700 / `gfx1201`, plus experimental unverified support for Radeon RX 9060 XT / `gfx1200`) with minimal dependencies.

- **Inference on RDNA4** — Shelf's `EXL3-INT8` (`mul24`) format decodes trellis weights directly onto an INT8 grid. Dedicated WMMA kernels and persistent megakernels handle single requests, 16 concurrent streams, and long-context prefill.
- **Long contexts and KV caching** — Shelf supports `Ngram4`, `Ngram5`, `Ngram6`, and `Ngram8` compression for PLE tables. On a single GPU or with TP / EP, `--kv-vram-tokens` offloads older RotG4 KV pages (`rotg4:k4v4` / `rotg4:k5v4`) to host RAM. A 2Mi-token context requires sufficient memory and a model context limit or YaRN setting that supports that length.
- **Prefix reuse** — In addition to the radix prefix cache, the optional `kv-tier` backend supports 3 storage tiers (VRAM, host RAM, and NVMe) on a single GPU with one replica (`--prefix-cache 1`, `--kv-tier-dir`).
- **Speculative decoding** — Supported Qwen models can combine online N-gram speculation with MTP or DFlash2. It is enabled by default for single-GPU MTP. Use `--ngram` with DFlash2. Hy4-flash uses DFly2.
- **Multi-GPU inference and serving** — Shelf supports TP / EP / PP and data parallelism across replicas (`--data-parallel`). The `shelf-server` API supports Chat Completions, stateless Responses (`POST /v1/responses`), tool calling, and structured outputs. Quantization tools are in `tools/quantize/`.

## Benchmarks & Launch Examples (R9700 / ROCm 10.2)

**Benchmark details and reproduction steps** — [English](https://jyohukuchan.github.io/r9700-local-llm-bench-en/) | [Japanese](https://jyohukuchan.github.io/r9700-local-llm-bench/)

### 1× R9700 Speed Guidelines & Engine Comparison (`Qwen4-35B-A3B`)

The [2026-12-15 UTC official benchmark (`2026-12-15_6c6949d7`)](https://jyohukuchan.github.io/r9700-local-llm-bench-en/data/snapshots/2026-12-15_6c6949d7.json) was measured on 1× Radeon AI PRO R9700 (ROCm 10.2) using the `shelf-server` multi-prompt daily chat benchmark (code generation `pp2048 → tg1024`, up to 512 thinking tokens; thinking disabled for RAD). Note that these serving numbers differ in protocol from single-shot `shelf-bench` runs (such as `pp_2048`). The `shelf` (`6c6949d7`) configuration used `Qwen4-35B-A3B` EXL3-INT8 4 bpw, mixed BF16 / INT8 HyperConnection weights, PLE-Ngram4, `rotg4:k4v4`, built-in MTP K=2, and the default `SHELF_MCU=auto` (headless GPU-MCU enabled automatically without manual environment variables).

Quality against the official BF16 reference is mean **KLD `0.0269` / Top-1 match `95.9%`** (`95.91%`, evaluated across 20,841 positions; YASAKANI in the comparison table uses 5,351 positions).

**`shelf` (`6c6949d7`, default `SHELF_MCU=auto`) concurrency throughput guidelines (`shelf-server`, `pp2048 → tg1024`)**

| Concurrency | Total Decode (tok/s) | Per-User Decode (tok/s/user) | Notes |
|---|---:|---:|---|
| `c=1` | **222.9** (~223) | 222.9 | **1.68×** vs. AR `132.8 tok/s` (MTP-2 + default `SHELF_MCU=auto`) |
| `c=2` | **325.5** (~326) | 162.8 | |
| `c=4` | **444.6** (~445) | 111.2 | |
| `c=8` | **547.9** (~548) | 68.5 | |
| `c=16` | **687.4** (~687) | 43.0 | Quality: KLD `0.0269` / Top-1 `95.9%` vs. BF16 reference |

**`shelf` (`6c6949d7`, default `SHELF_MCU=auto`) long-context guidelines (`shelf-server`, single request, thinking off, MTP-2, `tg128`)**

| Context Length | Decode (tok/s) | Prefill (tok/s) |
|---|---:|---:|
| `2Ki` (2,048) | **245.1** (~245) | **8,516** |
| `16Ki` (16,384) | **215.1** (~215) | **8,360** |
| `128Ki` (131,072) | **207.7** (~208) | **8,012** |

**1× R9700 Engine Comparison (`2026-12-15_6c6949d7`, `pp2048 → tg1024`)**

Throughput is reported in tok/s. The value of `c` is the number of concurrent requests. For c=4 and c=16, the per-user rate follows the total in parentheses. The table retains measured rates below 10 tok/s per user. A dash (—) means no measurement was available.

| Engine | Decode c=1 (tok/s) | Decode c=4 total (tok/s/user) | Decode c=16 total (tok/s/user) | Prefill 16Ki (tok/s) | KLD (Top-1) |
|---|---:|---:|---:|---:|---:|
| **shelf** (`6c6949d7`, default `SHELF_MCU=auto`) | **222.9** | **444.6** (111.2) | **687.4** (43.0) | **8,360** | 0.0269 (95.9%) |
| Radiance | 247.4 | 507.4 (126.8) | 760.1 (47.5) | 9,286 | 0.0208 (96.5%) |
| YASAKANI | 203.0 | — | — | 7,967 | 0.0459 (92.5%) |
| hipfire | 164.8 | 150.9 (37.7) | — | 5,941 | 0.0371 (95.1%) |
| RAD (thinking off) | 159.5 | 207.4 (51.9) | 270.9 (16.9) | 2,858 | 0.0270 (95.8%) |
| TensorFold | 116.6 | 131.7 (32.9) | 173.3 (10.8) | 2,381 | 0.0185 (96.6%) |
| Strata (Balanced) | 99.4 | 38.0 (9.5) | — | 1,848 | 0.0231 (96.0%) |
| llama.cpp | 95.8 | 155.5 (38.9) | 148.5 (9.3) | 2,823 | 0.0187 (96.6%) |
| Strata (GSQ-RCO) | 80.8 | 127.6 (31.9) | — | 2,184 | 0.0395 (94.9%) |

### `shelf` 1× / 2× / 4× R9700 Scaling Measurements

The [2026-12-13 measurements](https://jyohukuchan.github.io/r9700-local-llm-bench-en/data/snapshots/2026-12-13_87def929.json) used `shelf 87def929` (baseline prior to `SHELF_MCU=auto` defaultization), 32 GiB R9700 cards, and EXL3-INT8 4 bpw. For the latest 1× R9700 `Qwen4-35B-A3B` numbers (`6c6949d7`, default `SHELF_MCU=auto`), see the section above. Qwen used `rotg4:k4v4`. Hy4-flash used FP8 Engram tables fully resident in host RAM and DSA/SWA BF16 KV.

Code generation used `pp2048 → tg1024` with a 512-token thinking budget for Qwen and no thinking cap for Hy4-flash. The c=1 results average 2 runs. The c=4 and c=16 results each come from 1 run with speculation enabled. Both the 16Ki and 128Ki measurements used a single request with thinking and speculation disabled (AR, `tg128`).

| Model / Config | Speculative c=1 (AR in parentheses) | Decode c=4 total (tok/s/user) | Decode c=16 total (tok/s/user) | Prefill 16Ki (tok/s) | 128Ki AR Decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** · 1× R9700 (MTP K=2) | **184.1** (130.5) | 362.5 (90.6) | 542.3 (33.9) | 7,847 | 127.2 |
| **Qwen4-35B-A3B** · 2× R9700 EP=2 (MTP K=2) | **198.5** (143.2) | 473.1 (118.3) | **762.5** (47.7) | **9,688** | 138.6 |
| **Qwen4-35B-A3B** · 2× R9700 TP=2 (MTP K=2) | 197.9 (145.8) | **480.4** (120.1) | 738.2 (46.1) | 9,091 | **141.2** |
| **Qwen3.8-Flash-Next** · 4× R9700 TP=4 Persistent MK (MTP K=2) | **160.7** (110.3) | **327.1** (81.8) | 483.1 (30.2) | 4,001 | **107.3** |
| **Qwen3.8-Flash-Next** · 4× R9700 EP=4 + BB-TP=2 (MTP K=2) | 124.9 (77.1) | 310.2 (77.5) | **496.8** (31.1) | **4,653** | 70.4 |
| **Hy4-Flash** · 4× R9700 TP=4, EP=1 (DFly2) | **73.2** (42.9) | **154.5** (38.6) | 292.9 (18.3) | **3,144** | **37.5** |
| **Hy4-Flash** · 4× R9700 TP=2, EP=2 (DFly2) | 68.7 (39.7) | 151.2 (37.8) | **299.9** (18.7) | 2,581 | 35.1 |

### Automatic parallelism by model and GPU count

List the GPUs with `--device` to select TP or EP based on the model and weight format. Setting any of `--tensor-parallel`, `--expert-parallel`, `--pipeline-parallel`, `--backbone-tp`, or the server's `--data-parallel` disables automatic selection. See the [model-specific requirements](docs/user/multi-gpu.md).

| GPUs | Model | Automatic selection | Explicit option |
| --- | --- | --- | --- |
| **1× R9700** | `Qwen4-35B-A3B` / `Qwen3.8-27B` | Single GPU. The server enables RotG4 and embedded MTP when supported. | Use `--no-mtp --kv-cache-dtype bf16` on the server for BF16 KV without speculation. |
| **2× / 4× R9700** | `Qwen4-35B-A3B` | **TP=2** on two GPUs. On four GPUs, **TP=4** for EXL3 and **EP=4** for Block FP8. | For high concurrency on two GPUs, use `--expert-parallel 2`. |
| **2× / 4× R9700** | `Qwen3.8-Flash-Next` (EXL3) | **EP=2 + BB-TP=2** on two GPUs and **TP=4** on four. | For high concurrency on four GPUs, use `--expert-parallel 4 --backbone-tp 2`. |
| **4× R9700** | `Hy4-Flash` | `--device 0,1,2,3 --placement …` selects **TP=4, EP=1**. | For a two-group placement table, use `--tensor-parallel 2 --expert-parallel 2`. |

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

> **RX 9060 XT (`gfx1200`) support is experimental and untested on hardware.** [Build](docs/user/build.md) with `-DCMAKE_HIP_ARCHITECTURES=gfx1200`. A 16-WGP guard automatically skips the Qwen4 family's 128-CTA cooperative megakernels and GPU-MCU and falls back to the standard HIP Graph and RDNA4 WMMA path.
>
> **Using the GPU for display as well** (R9700 / RX 9070 XT / RX 9060 XT)? Set a fixed `--arena-gib` value to leave VRAM for the desktop. The default `SHELF_MCU=auto` detects display-attached GPUs via strict `/sys/class/drm` PCI BDF matching and automatically disables GPU-MCU for safety. If you opt in with `SHELF_MCU=1` on a display-attached GPU and notice desktop stuttering, switch back to `SHELF_MCU=0` (or the default unset `auto`).

Download model ([Qwen4-35B-A3B-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8): `--revision 4bpw` body + PLE-Ngram [`ple-ngram4` (default) / `ple-ngram6` / `ple-ngram8`]):
```bash
MODEL_DIR=models/Qwen4-35B-A3B-EXL3-INT8-4bpw
hf download kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8 --revision 4bpw --local-dir "$MODEL_DIR"
# For PLE-Ngram, choose ple-ngram4 (default), ple-ngram6, or ple-ngram8
hf download kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8 --revision ple-ngram4 \
    --include 'ngram_manifest.json' --include 'table_*.safetensors' \
    --local-dir "$MODEL_DIR"
```

Run (1× R9700 — minimal launch automatically applies the recommended defaults):
```bash
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --port 8123
```

Launching `shelf-server` with just `--model-dir` automatically selects the recommended serving configuration (see [docs/user/server.md](docs/user/server.md#%E8%B5%B7%E5%8B%95)):

- **KV cache (`--kv-cache-dtype auto`)** — For RotG4-compatible Qwen models (including Qwen4, Qwen3.8-Flash-Next, and Qwen3.8 with `head_dim=256`), the server selects `rotg4:k4v4` or `rotg4:k4v4:s0` when `--kv-tier-dir` is set. It selects `octave` for Hy4-flash and `bf16` for other models.
- **Built-in MTP** — The server enables MTP automatically when the checkpoint includes the weights, the configuration supports it, and no other speculative option conflicts.
- **Automatic GPU-MCU (`SHELF_MCU=auto`, default)** — For single-GPU `Qwen4-35B-A3B` on headless `gfx1201` GPUs (such as R9700, confirmed via strict `/sys/class/drm` PCI BDF matching excluding `*-Writeback-*` connectors), Shelf automatically enables GPU-MCU (equivalent to `SHELF_MCU_MTP=2`, `SHELF_MCU_BATCH_DECODE=1`, `SHELF_MCU_BATCH_MTP=1`, and `SHELF_MCU_SHARED_WGP=1`) with no manual environment variables required. On display-attached GPUs or when DRM state cannot be confirmed, GPU-MCU stays safely disabled and logs a one-time notice to stderr. On `gfx1200` (16 WGPs), the small-GPU guard automatically bypasses it (see [docs/user/env_vars.md](docs/user/env_vars.md)).
- **Automatic context sizing (`--max-seq-len auto`)** — The server targets the lower of the model limit and `131072` (at most `2048` for PLaMo 3) and shortens the context to fit the available KV capacity. An explicit `--max-seq-len N` stays fixed. Startup fails if the KV cache does not fit.
- **Automatic multi-GPU parallelism** — Passing multiple GPUs such as `--device 0,1` or `--device 0,1,2,3` without parallel flags automatically selects the parallel configuration (`EP=2 + BB-TP=2` for 2-GPU EXL3 `Qwen3.8-Flash-Next`, `TP=4, EP=1` for 4-GPU `Hy4-Flash`). See [docs/user/multi-gpu.md](docs/user/multi-gpu.md) for details.

Explicit `SHELF_MCU` override examples (force-disabling on headless GPUs, or opting in on a display-attached GPU):
```bash
# Force-disable GPU-MCU on a headless GPU
SHELF_MCU=0 ./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --port 8123

# Opt in to GPU-MCU on a display-attached GPU (32 GiB R9700 example)
# Note: persistent GPU-MCU kernels may affect desktop display responsiveness
SHELF_MCU=1 ./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --arena-gib 28 \
    --port 8123
```

To run Qwen4 with BF16 KV, MTP disabled, and a fixed 32Ki context, use the following command.
```bash
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --kv-cache-dtype bf16 --no-mtp --max-seq-len 32768 \
    --port 8123
```

Examples requesting a 1Mi context on 1× or 2× R9700 (EP=2). See [docs/user/server.md](docs/user/server.md) and [docs/user/multi-gpu.md](docs/user/multi-gpu.md) for L2 Host KV offload (`--kv-vram-tokens`) and multi-replica Data Parallel (`--data-parallel`):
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

> The linked documentation is primarily in Japanese.

The canonical references for supported features, design specifications, and performance numbers live in [docs/](docs/README.md). See [AGENTS.md](AGENTS.md) for development philosophy and coding conventions.

### User Guides ([docs/user/](docs/user/README.md))

- [build.md](docs/user/build.md) — Requirements, build steps, CMake options (including `-DSHELF_ENABLE_KV_TIER=ON` and `-DSHELF_KV_TIER_DIR=<path>`), and ROCm troubleshooting
- [quantize.md](docs/user/quantize.md) — EXL3-INT8 (`mul24`) and `Ngram4` / `Ngram5` / `Ngram6` / `Ngram8` (PLE and offline Engram) conversion, verification, and quality checks
- [compute.md](docs/user/compute.md) — `shelf-compute` (single-shot inference, `--serve-stdio`, MTP / DFlash2 / Online N-gram speculation, Prefix Cache, L2 Host KV offload `--kv-vram-tokens`, and 3-tier `kv-tier` `--kv-tier-dir`)
- [server.md](docs/user/server.md) — `shelf-server` Chat Completions and OpenAI Responses API (`/v1/responses`), minimal-launch defaults, multi-replica Data Parallel (`--data-parallel` / `ReplicaRouter`), L2 Host KV offload (`--kv-vram-tokens`), and 3-tier KV Prefix Cache (`--kv-tier-dir` / `--kv-tier-l2-mib` / `--kv-tier-l3-mib`)
- [hy4_flash.md](docs/user/hy4_flash.md) — Hy4-flash placement, TP=4 / TP=2×EP=2, Engram, DFly2 speculation, and CPU-hybrid MoE (`--moe-cpu`)
- [multi-gpu.md](docs/user/multi-gpu.md) — Multi-GPU execution via PP / EP / TP / DP (`--data-parallel` / `ReplicaRouter`) and per-model support (including Qwen3.8-Flash-Next 2-GPU `3.05bpw` `EP=2+BB-TP=2` and 4-GPU `TP=4` persistent megakernel)
- [bench.md](docs/user/bench.md) — `shelf-bench` (`pp` / `tg` / `batch` / `suite` / `kv-tier` / `multi-turn` / `quality` / microbench)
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
  - [Hy4-flash-EXL3-INT8](https://huggingface.co/kusuriya-labs/Hy4-flash-EXL3-INT8): `--revision 4bpw`, `3.5bpw`, `engram-ngram4` (offline evaluation only, inference requires separate FP8 tables for `--engram-dir`), `dfly-4bpw` (for `--dfly-dir`)
  - [Qwen3.8-27B-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen3.8-27B-EXL3-INT8): `--revision 4bpw`, `3.05bpw`, `dflash2-4bpw`, `dflash2-fp8`

| Model Family | Notable Models | Key Features |
|---|---|---|
| **Qwen4** | `Qwen4-35B-A3B` | EXL3-INT8, PLE-`Ngram4` / `Ngram6` / `Ngram8`, MTP / DFlash2 / Online N-gram, L2 Host KV (`--kv-vram-tokens`), `kv-tier`, 1 GPU / 2 GPUs (EP / TP) / 4 GPUs (DP) |
| **Qwen3.8-Flash-Next** | `Qwen3.8-Flash-Next` | EXL3-INT8 (4bpw / 3.05bpw) / MXFP4, PLE-`Ngram4`, MTP, 2× GPU (`3.05bpw` `EP=2+BB-TP=2`), 4× GPU (`TP=4` Persistent Megakernel / `EP=4+BB-TP=2` / PP), single-GPU MoE with CPU offload (`--moe-cpu`) |
| **Hy4-Flash** | `Hy4-flash` | EXL3-INT8, FP8 Engram, DFly2 (`--dfly-dir`, optional adaptive draft count with `--dfly-adaptive`), 4× GPU (`TP=4` / `TP=2×EP=2`), single-GPU MoE with CPU offload (`--moe-cpu`) |
| **Qwen3.8 / 3.6 / 3.5** | `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, etc. | EXL3-INT8 / MXFP4, DFlash2 / MTP / Online N-gram, L2 Host KV, `kv-tier`, PP / TP |
| **Inkling-2** | `Inkling-2-Mini` | EXL3-INT8 |
| **Translation** | `Hy-MT3` (`7B` / `1.8B`), `PLaMo-3-Translate` (`0.8B` / `2B` / `8B`) | BF16 and EXL3-INT8 (verified on `2B` for PLaMo) |

## Contributors

- **jyohukuchan** — EXL3-INT8 development / EXL3-INT8 kernel optimization / structured outputs, etc.

## License

MIT — [LICENSE](LICENSE)
