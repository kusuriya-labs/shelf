# Shelf

**日本語** | [English](README.en.md)

AMD RDNA4（Radeon AI PRO R9700 / `gfx1201`）向けにゼロから設計した、最小依存・実用重視の軽量 LLM 推論エンジンです。

- **RDNA4 ネイティブ × EXL3-INT8**: トレリス復号結果を直接 INT8 格子へ乗せる独自 `EXL3-INT8`（`mul24`）形式と専用 WMMA / メガカーネルにより、単発生成から 16 並列・長文 Prefill まで高いスループットを維持
- **省 VRAM・1Mi コンテキスト対応**: 回転量子化 KV キャッシュ（`rotg4:k4v4` / `k5v4`）・Radix Prefix Cache・圧縮 PLE/Engram により、R9700 1 枚（32 GiB）で `Qwen4-35B-A3B` の 1Mi コンテキストと多並列サービングを両立
- **高速な投機デコード統合**: MTP / DFlash2 / DFly2 と Online N-gram ハイブリッド投機を連続バッチング・HIP Graph 上で統合し、コーディングやエージェント用途の実効速度を大幅に向上
- **1〜4 GPU スケーリング＆完結した構成**: TP / EP / PP によるマルチ GPU 実行、ツール呼び出し・構造化出力対応の OpenAI 互換サーバー（`shelf-server`）、専用量子化器（`tools/quantize/`）まで最小依存の単一リポジトリで提供

## ベンチマーク・起動例（Qwen4-35B-A3B / R9700）

**再現手順を含む詳細なベンチマークサイトはこちら！**: [日本語](https://jyohukuchan.github.io/r9700-local-llm-bench/) | [English](https://jyohukuchan.github.io/r9700-local-llm-bench-en/)

### R9700 × 1

| エンジン | Decode c=1 (tok/s) | Decode c=4 合計 (tok/s/user) | Decode c=16 合計 (tok/s/user) | Prefill 16Ki (tok/s) | KLD |
|---|---:|---:|---:|---:|---:|
| **shelf** | **185.4** | **399.0** (99.7) | **583.7** (36.5) | **8,709** | 0.0272 |
| llama.cpp | 88.3 | 171.0 (42.8) | 203.6 (12.7) | 2,663 | 0.0189 |
| Strata (Balanced) | 100.4 | 38.5 (9.6) | — | 1,833 | 0.0231 |
| Strata (GSQ-RCO) | 75.8 | 118.5 (29.6) | — | 2,210 | 0.0395 |

### R9700 × 2（`shelf`）

| 構成 | Decode c=1 (tok/s) | Decode c=4 合計 (tok/s/user) | Decode c=16 合計 (tok/s/user) | Prefill 16Ki (tok/s) |
|---|---:|---:|---:|---:|
| **EP=2 (MTP K=2)** | **209.2** | 490.6 (122.7) | **760.3** (47.5) | **10,202** |
| **TP=2 (MTP K=2)** | 208.2 | **502.4** (125.6) | 753.4 (47.1) | 9,743 |

### ビルド・起動（Qwen4-35B-A3B）

ビルド
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build --parallel
```

モデル取得（[Qwen4-35B-A3B-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8): `--revision 4bpw` 本体 + PLE-Ngram [`ple-ngram4`（既定）/ `ple-ngram6` / `ple-ngram8`]）
```bash
MODEL_DIR=models/Qwen4-35B-A3B-EXL3-INT8-4bpw
hf download kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8 --revision 4bpw --local-dir "$MODEL_DIR"
# PLE-Ngram テーブルは既定の ple-ngram4 のほか、ple-ngram6 / ple-ngram8 も選択可能
hf download kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8 --revision ple-ngram4 \
    --include 'ngram_manifest.json' --include 'table_*.safetensors' \
    --local-dir "$MODEL_DIR"
```

起動（R9700 × 1・最小起動で `rotg4:k4v4` + `MTP` + `auto` 最大 128K コンテキストを自動選択）
```bash
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --port 8123
```

従来の BF16 KV・投機なし・32K の構成に戻すには `--no-mtp --kv-cache-dtype bf16 --max-seq-len 32768` を指定する。コンテキスト長を明示すると、VRAM が不足しても自動縮小しない。

次の例では、1 GPU と 2 GPU（EP=2）で 1Mi トークンを指定する。
```bash
# R9700 × 1・1Mi コンテキスト
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --max-seq-len 1048576 \
    --port 8123

# R9700 × 2・EP=2・1Mi コンテキスト
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --device 0,1 --expert-parallel 2 \
    --max-seq-len 1048576 \
    --port 8123
```

> **Qwen4 の推奨サンプリング・思考制御**: `shelf-server` は Qwen4 系統で `presence_penalty=1.0` を既定適用し（思考有効時は `</think>` 後の回答フェーズで自動的に `post_thinking.presence_penalty=0.0` へ切り替え）、思考中のトークンの反復を抑えます（`--default-presence-penalty` でサーバー既定を変更可能、リクエスト単位の `presence_penalty: 0.0` 指定で無効化可能）。思考長を制限したい場合は、精度劣化を招く短いハード上限（`4096` 未満）ではなく、`presence_penalty` と `soft_close`（`reasoning_budget_tokens >= 4096`、既定 `reasoning_close_mode="soft"`）の組み合わせを推奨します。詳細は [docs/user/server.md](docs/user/server.md) を参照してください。

## ドキュメント

対応機能・設計仕様・性能値の正本は [docs/](docs/README.md) に置いている。開発方針やコーディング規約は [AGENTS.md](AGENTS.md) を参照。

### 利用者ガイド（[docs/user/](docs/user/README.md)）

- [build.md](docs/user/build.md) — 要件・ビルド手順・CMake オプション・ROCm トラブルシュート
- [quantize.md](docs/user/quantize.md) — EXL3-INT8（mul24）・Ngram4 / Ngram5 の変換・検証・品質確認
- [compute.md](docs/user/compute.md) — `shelf-compute`（単発推論・`--serve-stdio`・DFlash2 / MTP / Prefix Cache）
- [server.md](docs/user/server.md) — `shelf-server` の Chat Completions・Responses API（`/v1/responses`）、複数レプリカ（`--data-parallel`）、KV のホスト退避（`--kv-vram-tokens`）と階層キャッシュ（`--kv-tier-dir`）
- [hy4_flash.md](docs/user/hy4_flash.md) — Hy4-flash の配置と DFly2 の設定
- [multi-gpu.md](docs/user/multi-gpu.md) — PP / EP / TP によるマルチ GPU 実行とモデル別対応
- [bench.md](docs/user/bench.md) — `shelf-bench`（`pp` / `tg` / `quality` / microbench）
- [env_vars.md](docs/user/env_vars.md) — `SHELF_*` 環境変数リファレンス（正本）
- [recipes/](docs/user/recipes/) — レシピ一覧

### 開発・性能・R&D

- [docs/developer/README.md](docs/developer/README.md) — 開発者向け（アーキテクチャ・ランタイム・量子化・カーネル・テスト契約）
- [docs/perf/README.md](docs/perf/README.md) — 性能・ベンチマーク（現在の性能値・測定手順・品質評価）
  - [Qwen3.8-27B 推論エンジン比較レポート（R9700 単体）](docs/perf/engine-compare-qwen38-27b-r9700.md)
- [docs/research/README.md](docs/research/README.md) — R&D 記録（実験経緯・採否判断・棄却根拠）

## 対応モデル・量子化済みモデル配布

量子化済みチェックポイント（EXL3-INT8・PLE/Engram Ngram・DFlash2 / DFly2 ドラフター）は Hugging Face の統合リポジトリ（`--revision` ブランチで量子化・テーブル種別を指定）で公開しています。

- **Hugging Face**: [https://huggingface.co/kusuriya-labs](https://huggingface.co/kusuriya-labs)
  - [Qwen4-35B-A3B-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8): `--revision 4bpw`, `ple-ngram4`（既定） / `ple-ngram6` / `ple-ngram8`
  - [Qwen3.8-Flash-Next-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8): `--revision 4bpw`, `3.05bpw`, `ple-ngram4`
  - [Hy4-flash-EXL3-INT8](https://huggingface.co/kusuriya-labs/Hy4-flash-EXL3-INT8): `--revision 4bpw`, `3.5bpw`, `engram-ngram4`（`--engram-dir` 用）, `dfly-4bpw`（`--dfly-dir` 用）
  - [Qwen3.8-27B-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen3.8-27B-EXL3-INT8): `--revision 4bpw`, `3.05bpw`, `dflash2-4bpw`, `dflash2-fp8`

| モデル系統 | 主な対応モデル | 主な対応機能 |
|---|---|---|
| **Qwen4** | `Qwen4-35B-A3B` | EXL3-INT8・PLE-Ngram4 / 6 / 8・MTP / DFlash2 / Online N-gram・1× / 2× GPU (EP / TP) |
| **Qwen3.8-Flash-Next** | `Qwen3.8-Flash-Next` | EXL3-INT8 / MXFP4・PLE-Ngram4・MTP・4× GPU (EP / TP / PP) |
| **Hy4-Flash** | `Hy4-flash` | EXL3-INT8・Engram-Ngram4・DFly2・4× GPU (TP=4 / TP=2×EP=2) |
| **Qwen3.8 / 3.6 / 3.5** | `Qwen3.8-27B`, `Qwen3.6-35B-A3B` 等 | EXL3-INT8 / MXFP4・DFlash2 / MTP・PP / TP |
| **Inkling-2** | `Inkling-2-Mini` | EXL3-INT8 |
| **翻訳モデル** | `Hy-MT3` (`7B` / `1.8B`), `PLaMo-3-Translate` (`2B` / `8B`) | EXL3-INT8 |

## Contributors

- **jyohukuchan** — EXL3-INT8 開発 / EXL3-INT8 カーネル最適化 / 構造化出力 etc

## License

MIT — [LICENSE](LICENSE)
