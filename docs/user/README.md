# Shelf 利用者ガイド（docs/user）

Shelf は AMD RDNA4 GPU（`gfx1201`）向けの推論ランタイムである。初めて利用する場合は、以下の順に進める。

## 導入フロー

1. **要件確認とビルド** — [build.md](build.md)
   - Linux・ROCm clang/hipcc・host libc++ 23・`gfx1201` GPU を準備し、`shelf-compute` / `shelf-server` / `shelf-bench` をビルドする。
   - ROCm 10 以降（ROCm 10.2 等）の hipBLASLt / `libstdc++` ABI の注意点も [build.md](build.md#rocm-バージョンごとの注意とトラブルシュート) に記載している。
2. **モデルの入手または量子化変換** — [quantize.md](quantize.md)
   - BF16・HF FP8・Quark MXFP4 に加え、Shelf の **EXL3-INT8（mul24、`0x00DCD12D`）** および事前量子化 **`Int8W32`（`embed_tokens` / DFlash2 `candidate_selector` codebook / Qwen4-35B-A3B HyperConnection / Inkling-2 `attn.gate_attn`・`controllers`）** checkpoint をそのまま読み込める。
   - 公開済み EXL3-INT8 モデル（例: [Qwen3.8-27B-EXL3-INT8 (`--revision 3.05bpw`)](https://huggingface.co/kusuriya-labs/Qwen3.8-27B-EXL3-INT8/tree/3.05bpw)）を使うか、`tools/quantize/shelf_quantize.py`（ROCm / CUDA C++ 対応）で BF16 checkpoint から変換する。N-gram table を持つモデルでは `--ngram ngram4` / `ngram5` / `ngram6` / `ngram8` も指定できる。
3. **メモリ設定の確認** — 下節「対応ハードウェアとメモリ見積もり」および [recipes/qwen3.8-27b-128k-16gib.md](recipes/qwen3.8-27b-128k-16gib.md)
   - GPU の VRAM 容量（16 GiB / 32 GiB / マルチ GPU）に応じて `--arena-gib`、`--kv-cache-dtype`、`--prefill-chunk`、`--max-seq-len` を決める。
4. **推論の起動** — [compute.md](compute.md) / [server.md](server.md) / [multi-gpu.md](multi-gpu.md)
   - 単発実行・標準入出力エンジンは `shelf-compute`、OpenAI 互換 API（Chat Completions / Responses API、OpenCode / Codex CLI 等からの接続）は `shelf-server` を使う。
5. **品質確認とベンチマーク** — [quantize.md](quantize.md#品質確認) / [bench.md](bench.md)
   - 変換したモデルや KV 量子化設定の精度は `shelf_quantize.py quality`・`tools/quality/kld-vs-bf16.sh`・`shelf-bench quality` で BF16 基準との KLD / top-1 一致率を確認する。速度は `shelf-bench pp` / `tg` で測る。
6. **環境変数とトラブルシュート** — [env_vars.md](env_vars.md) / [build.md](build.md#rocm-バージョンごとの注意とトラブルシュート)
   - EXL3-INT8 prefill 経路（既定 `8a8_rb32_gemmd` + プロデューサ融合）・chunked GDN prefill・Online N-gram L2 共有キャッシュや各種診断フラグはすべて [env_vars.md](env_vars.md) に一元化している。

---

## 対応モデルと主な機能

- **Qwen3.5 / Qwen3.8 Dense**（`qwen3_5`）: BF16 / HF FP8 / EXL3-INT8（mul24）。DFlash2 / MTP / Online N-gram 投機デコード（GDN `compact_log`・木検証・L2 共有キャッシュ対応）、chunked GDN prefill、EXL3 `8a8_rb32_gemmd` + プロデューサ融合、後付け中間層ループ（`--loop-adapter`, `loopedqwen v3.1`・`<think>` ゲート付き `LoopCD-Hidden`・DFlash2 並列ツリー Verify）、静的 YaRN、Prefix Cache に対応。
- **Qwen3.5 / Qwen3.6 MoE・Qwen4Exp（Qwen3.8-Flash-Next）・Qwen4-35B-A3B**（`qwen3_5_moe` / `qwen4_exp` / `qwen4_moe`）: Block FP8（Qwen4-35B-A3B）/ Quark MXFP4 / EXL3-INT8。TP / EP / PP 並列（4 GPU 語彙分割・`--backbone-tp 2` 対応）、単一リクエスト AR decode 融合・少数行 MoE 検証融合（Qwen3.5/3.6 MoE）、Decode / Verify / BatchDecode Megakernel（`ROTG4 M <= 64` / `BF16 BatchDecode M <= 16・Verify M <= 8`、TP=1 / TP=2 / EP=2 対応）・QSA バッチ並列 Top-K / 128-CTA・WMMA `qsa_sparse` Prefill・MoE grouped prefill 高再利用タイル・1 層 MTP（既定 `--mtp-drafts 2`）・DFlash2（Verify Megakernel 直結・複数要求適応制御＋ハイブリッド N-gram）・ハイブリッド `Int8W32` HyperConnection（Qwen4-35B-A3B）、外部 BF16 MTP（`--mtp-dir`）・DFlash2 8-tap 投機、QSA・PLE（並列 mmap prefault 対応）・`Looped-Qwen3.8-Flash-Next (alesha_v3)`（`--loop-adapter`）・単一 GPU 向け AVX2 CPU+GPU ハイブリッド MoE（`--moe-cpu`）（Qwen4Exp）に対応。
- **PLaMo 3 Translate**（`plamo3`・実験的）: 0.8B / 2B / 8B BF16 および 2B EXL3-INT8（単一要求 decode の Persistent Megakernel 対応）。[compute.md](compute.md) / [server.md](server.md#plamo-3-translate)。
- **Hy-MT3**（`hunyuan_v1_dense`）: 1.8B / 7B BF16 および EXL3-INT8（単一要求 decode の層内融合対応）。[../developer/hunyuan_dense.md](../developer/hunyuan_dense.md)。
- **Hy4-flash**: 専用ローダ・MLA / sliding attention・EP / TP 並列・FP8 Engram・単一 GPU 向け AVX2 CPU+GPU ハイブリッド MoE（`--moe-cpu` / `--moe-host-experts`）対応。[hy4_flash.md](hy4_flash.md)。
- **Inkling-2-Mini**（`inkling2_loop`・実験的）: 単一 GPU・単一シーケンスの BF16 / NVFP4 / MXFP8 および EXL3-INT8（`attn.gate_attn`・`controllers` 事前量子化 `Int8W32` 対応）実行・decode 融合（`shelf-bench` で DSpark 投機評価対応）。[compute.md](compute.md#inkling-2-mini-テキスト実行実験的) / [bench.md](bench.md#inkling-2-mini)。
- **Prefix Cache / オプショナル `kv-tier` L2・L3 オフロード**: Radix / Slot 方式の GPU-resident KV 共有とホスト checkpoint に加え、`-DSHELF_ENABLE_KV_TIER=ON` ビルドで L2 RAM / L3 NVMe（`--kv-tier-dir`）への退避・冷復元に対応。[build.md](build.md) / [compute.md](compute.md#prefix-cache)。

---

## 対応ハードウェアとメモリ見積もり

### 対応ハードウェア

Shelf がビルド・実行対象とするのは **`gfx1201`（RDNA4）のみ**である（`cmake/options.cmake` で `CMAKE_HIP_ARCHITECTURES=gfx1201` 以外は configure エラーになる）。

| 構成の目安 | 想定 GPU | 推奨される使い方 |
| --- | --- | --- |
| **16 GiB VRAM**（表示共有時は実効約 15 GiB） | RX 9070 XT など | Qwen3.8-27B **EXL3-INT8 3.05bpw** + `--kv-cache-dtype rotg4:k5v4` + `--arena-gib 14` + `--prefill-chunk 512` で 128Ki コンテキストを目指す（投機なし、新仕様では未検証）。詳細は [recipes/qwen3.8-27b-128k-16gib.md](recipes/qwen3.8-27b-128k-16gib.md) |
| **32 GiB VRAM** | Radeon AI PRO R9700 | Qwen3.8-27B **EXL3-INT8 4bpw** + DFlash2 投機 + `rotg4:k5v4`（または `rotg4`）で 128Ki コンテキスト・4 並列。BF16 / FP8 KV も余裕をもって利用可能 |
| **マルチ GPU（2〜8 枚）** | R9700 × 2 / 4 / 8 | 27B FP8（単一 32 GiB に収まらないため TP=2）や Qwen3.8-Flash-Next（MoE、TP / EP / PP 併用）。詳細は [multi-gpu.md](multi-gpu.md) |

> [!NOTE]
> **デスクトップ共有環境（NixOS デスクトップ等）での注意**: 表示（Wayland / X11 コンポジタ等）に同じ GPU を使っている場合、起動時の空き VRAM や実効上限が物理容量より 0.5〜1 GiB 以上少なくなる。`--arena-gib auto` は空き VRAM のほぼ全量を KV に割り当てるため、表示共有環境や 16 GiB カードでは `--arena-gib 14` のように固定値を指定する方が安定する。

### `--arena-gib` と KV キャッシュの消費量

- `--arena-gib auto`（既定）: 起動時の空き VRAM（`hipMemGetInfo`）から **0.8 GiB**（820 MiB）を引いた値を arena 容量とする。
- `--arena-gib -N`: 総 VRAM から `N + 0.3` GiB を引いた値を使う。
- `--arena-gib N`: arena 容量を `N - 0.3` GiB に固定する（`N > 0.3`）（再現測定や 16 GiB 運用向け）。
- arena 内では model weights → drafter（使用時）→ working set reserve（`--prefill-chunk` / `--max-num-batched-tokens` に応じて決まる）→ prefix cache capture slot を確保した**残りをすべて KV pool に割り当てる**。`embed_tokens` と prefix checkpoint 本体は pinned host RAM に置くため VRAM を消費しない。起動時の `MEMORY_PLAN`（stderr）で実際の内訳と収容可能 token 数を確認できる。

**Qwen3.8-27B（full-attention 16 層・KV heads 4・head_dim 256）の KV キャッシュ消費量目安:**

| `--kv-cache-dtype` | 1 token あたり | 32Ki (32,768) | 128Ki (131,072) | 備考 |
| --- | ---: | ---: | ---: | --- |
| `bf16` | 65,536 B | 2.00 GiB | 8.00 GiB | 既定。量子化なし |
| `fp8` | 33,280 B | 1.02 GiB | 4.06 GiB | BF16 の約半分。decode 速度は BF16 と同等 |
| `rotg4:k5v4` | 19,456 B | 0.59 GiB | 2.38 GiB | `g=32` 6-bit 階層スケール + FP16 WMMA + `Sink-16`（4.75 bpw）。高精度・16 GiB / 128Ki 推奨 |
| `rotg4` (`rotg4:k4v4`) | 17,408 B | 0.53 GiB | 2.13 GiB | `g=32` 6-bit 階層スケール + Adaptive 2-Mode (`Gauss4`/`MidRise16`) + `Sink-16`（4.25 bpw）。既定の 4-bit RotG4 |

詳細は [../perf/kv-rotg4.md](../perf/kv-rotg4.md) と [../perf/qwen-embed-host.md](../perf/qwen-embed-host.md) を参照する。

---

## ドキュメント一覧

- [build.md](build.md) — 要件・ビルド手順・CMake オプション・ROCm 10.2 / hipBLASLt ABI トラブルシュート
- [quantize.md](quantize.md) — EXL3-INT8（mul24）・事前量子化 `Int8W32`（`embed_tokens` / DFlash2 codebook / Qwen4 HC / Inkling-2 `gate_attn`・`controllers`）・Ngram4 / Ngram5 / Ngram6 / Ngram8 の変換・形式検証・品質評価（BF16 基準 KLD / top-1）
- [compute.md](compute.md) — `shelf-compute`（単発推論・`--serve-stdio`・EXL3-INT8 prefill・DFlash2 / MTP / Online N-gram・`--ja-langmix-guard`・`post_thinking` 思考終了後サンプリング切り替え・`--prefill-decode-interval`・YaRN・Prefix Cache / `kv-tier`・PLaMo 3 / Hy-MT3 / Inkling-2-Mini）
- [hy4_flash.md](hy4_flash.md) — Hy4-flash の expert 並列
- [server.md](server.md) — `shelf-server`（OpenAI Chat Completions / Responses API・`--ja-langmix-guard`・`post_thinking`・エージェント接続・構造化出力）
- [bench.md](bench.md) — `shelf-bench`（`pp` / `tg` / `batch` / `suite` / `kv-tier` / `multi-turn` / `quality` / microbench）
- [multi-gpu.md](multi-gpu.md) — PP / EP / TP によるマルチ GPU 実行とモデル別対応
- [env_vars.md](env_vars.md) — `SHELF_*` 環境変数リファレンス（正本）
- [recipes/qwen3.8-27b-128k-16gib.md](recipes/qwen3.8-27b-128k-16gib.md) — 16 GiB VRAM で Qwen3.8-27B 128Ki コンテキストを動かす構成例
