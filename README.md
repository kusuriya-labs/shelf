# Shelf

**日本語** | [English](README.en.md)

AMD RDNA4（Radeon AI PRO R9700 / `gfx1201`、および実験的・実機未検証対応として Radeon RX 9060 XT / `gfx1200`）向けにゼロから設計した、最小依存・実用重視の軽量 LLM 推論エンジンです。

- **RDNA4 向けの推論** — 独自の `EXL3-INT8`（`mul24`）形式でトレリスから INT8 格子へ直接復号します。専用の WMMA カーネルと永続メガカーネルで、単一要求の生成から 16 並列の処理、長文のプリフィルまで対応します。
- **長文と KV キャッシュ** — PLE テーブルは `Ngram4` / `Ngram5` / `Ngram6` / `Ngram8` で圧縮できます。RotG4 KV（`rotg4:k4v4` / `rotg4:k5v4`）の古いページは、単一 GPU や TP / EP 構成でホスト RAM に退避できます（`--kv-vram-tokens`）。2Mi トークンの利用には、対応するモデルのコンテキスト上限または YaRN の設定と、十分なメモリが必要です。
- **プレフィックスの再利用** — Radix Prefix Cache に加え、単一 GPU・単一レプリカでは、オプションの `kv-tier` で VRAM、ホスト RAM、NVMe の 3 階層に保存できます（`--prefix-cache 1`、`--kv-tier-dir`）。
- **投機デコード** — 対応する Qwen では MTP や DFlash2 と Online N-gram を併用できます。単一 GPU の MTP では既定で有効です。DFlash2 では `--ngram` を指定します。Hy4-flash では DFly2 を使います。
- **マルチ GPU と配信** — TP / EP / PP と、複数レプリカによるデータ並列（`--data-parallel`）に対応します。`shelf-server` は Chat Completions、ステートレスな Responses API（`POST /v1/responses`）、ツール呼び出し、構造化出力を提供します。量子化ツールは `tools/quantize/` にあります。
- **画像入力（Qwen4 Vision）** — 対応モデルを単一 GPU で MTP を有効にして使う場合、`shelf-server` に `--vision` を指定すると、Chat Completions でテキストと画像を一緒に送れます。[設定と画像形式](docs/user/server.md#画像入力qwen4-vision--オプトイン)をご覧ください。

## ベンチマーク・起動例（R9700 / ROCm 10.2）

**ベンチマークの詳細と再現手順** — [日本語](https://jyohukuchan.github.io/r9700-local-llm-bench/) | [English](https://jyohukuchan.github.io/r9700-local-llm-bench-en/)

### R9700 1 枚での処理速度とエンジン比較（`Qwen4-35B-A3B`）

[2026-12-15（UTC）のベンチマーク](https://jyohukuchan.github.io/r9700-local-llm-bench/data/snapshots/2026-12-15_6c6949d7.json)では、Radeon AI PRO R9700 1 枚と ROCm 10.2 を使い、各エンジンのチャット API でコード生成速度を測定しました。同時実行の測定条件は `pp2048 → tg1024`、思考は最大 512 トークンです（RAD のみ思考を無効化）。

`shelf-server`（`6c6949d7`）は EXL3-INT8 4 bpw、BF16 / INT8 混合の HyperConnection、PLE-Ngram4、`rotg4:k4v4`、内蔵 MTP K=2 の構成です。画面出力のない環境で、既定の `SHELF_MCU=auto` により GPU-MCU が有効になりました。同時要求数の上限は 16、プレフィックスキャッシュは無効です。条件の異なる `shelf-bench suite` の結果は[性能測定の詳細](docs/perf/current.md)に掲載しています。

公式 BF16 モデルを基準とした別の品質評価で、`shelf` の **平均 KLD は `0.026860`、Top-1 一致率は `95.91%`** でした。評価位置数は YASAKANI が 5,351、ほかは 20,841 です。

**`shelf` の同時要求数（`c`）別の生成速度**

| 同時数 | 合計 Decode (tok/s) | 1 ユーザーあたり (tok/s/user) |
|---|---:|---:|
| `c=1` | **222.9** | 222.9 |
| `c=2` | **325.5** | 162.8 |
| `c=4` | **444.6** | 111.2 |
| `c=8` | **547.9** | 68.5 |
| `c=16` | **687.4** | 43.0 |

`c=1` では MTP K=2 で自己回帰デコード（AR、`132.8 tok/s`）の **1.68 倍** の速度でした。両方とも `SHELF_MCU=auto` で測定しました。

**`shelf` のコンテキスト長別の処理速度（単一要求、思考無効、MTP K=2、`tg128`）**

| コンテキスト長 | Decode (tok/s) | Prefill (tok/s) |
|---|---:|---:|
| `2Ki` (2,048) | **245.1** | **8,516** |
| `16Ki` (16,384) | **215.1** | **8,360** |
| `128Ki` (131,072) | **207.7** | **8,012** |

**R9700 1 枚でのエンジン比較（`c=1` の生成速度順）**

`shelf_mcu` は `SHELF_MCU_MTP=2`、`SHELF_MCU_BATCH_DECODE=1`、`SHELF_MCU_SHARED_WGP=1` を明示した構成です。既定の `shelf` でも、この環境では同じ設定が自動で有効になりました。Decode は同時実行の測定値、Prefill は別に測定した 16Ki の値です。合計値の後の括弧内は 1 ユーザーあたりの速度（tok/s）、「—」は測定値がない欄です。

| エンジン | Decode c=1 (tok/s) | Decode c=4 合計 (tok/s) | Decode c=16 合計 (tok/s) | Prefill 16Ki (tok/s) | KLD (Top-1) |
|---|---:|---:|---:|---:|---:|
| Radiance | 247.4 | 507.4 (126.8) | 760.1 (47.5) | 9,286 | 0.0208 (96.5%) |
| `shelf_mcu`（個別指定） | 224.0 | 440.1 (110.0) | 679.2 (42.5) | 8,356 | 0.0269 (95.9%) |
| **shelf**（`6c6949d7`・既定 `SHELF_MCU=auto`） | **222.9** | **444.6** (111.2) | **687.4** (43.0) | **8,360** | 0.0269 (95.9%) |
| YASAKANI | 203.0 | — | — | 7,967 | 0.0459 (92.5%) |
| hipfire | 164.8 | 150.9 (37.7) | — | 5,941 | 0.0371 (95.1%) |
| RAD（思考無効） | 159.5 | 207.4 (51.9) | 270.9 (16.9) | 2,858 | 0.0270 (95.8%) |
| TensorFold | 116.6 | 131.7 (32.9) | 173.3 (10.8) | 2,381 | 0.0185 (96.6%) |
| Strata (Balanced) | 99.4 | 38.0 (9.5) | — | 1,848 | 0.0231 (96.0%) |
| llama.cpp | 95.8 | 155.5 (38.9) | 148.5 (9.3) | 2,823 | 0.0187 (96.6%) |
| Strata (GSQ-RCO) | 80.8 | 127.6 (31.9) | — | 2,184 | 0.0395 (94.9%) |

### `shelf` 1× / 2× / 4× R9700 スケーリング実測

[2026-12-13 の実測値](https://jyohukuchan.github.io/r9700-local-llm-bench/data/snapshots/2026-12-13_87def929.json)は `shelf 87def929`（`SHELF_MCU=auto` が既定になる前の版）、R9700 32 GiB、EXL3-INT8 4 bpw の構成です。1× R9700 の `Qwen4-35B-A3B` 最新実測値（`6c6949d7`・既定 `SHELF_MCU=auto`）は前節を参照してください。Qwen は `rotg4:k4v4`、Hy4-flash は全表を RAM に読み込んだ FP8 Engram と DSA/SWA BF16 KV を使用しました。

コード生成は `pp2048 → tg1024` で、思考は Qwen が最大 512 トークン、Hy4-flash が上限なしです。c=1 は 2 回の平均、c=4 と c=16 は各 1 回の投機デコードです。16Ki と 128Ki はいずれも思考と投機を無効にした単一要求（AR、`tg128`）で測定しました。

| モデル / 構成 | 投機 c=1（括弧内は AR） | Decode c=4 合計 (tok/s/user) | Decode c=16 合計 (tok/s/user) | Prefill 16Ki (tok/s) | 128Ki AR Decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** · 1× R9700 (MTP K=2) | **184.1** (130.5) | 362.5 (90.6) | 542.3 (33.9) | 7,847 | 127.2 |
| **Qwen4-35B-A3B** · 2× R9700 EP=2 (MTP K=2) | **198.5** (143.2) | 473.1 (118.3) | **762.5** (47.7) | **9,688** | 138.6 |
| **Qwen4-35B-A3B** · 2× R9700 TP=2 (MTP K=2) | 197.9 (145.8) | **480.4** (120.1) | 738.2 (46.1) | 9,091 | **141.2** |
| **Qwen3.8-Flash-Next** · 4× R9700 TP=4 永続 MK (MTP K=2) | **160.7** (110.3) | **327.1** (81.8) | 483.1 (30.2) | 4,001 | **107.3** |
| **Qwen3.8-Flash-Next** · 4× R9700 EP=4 + BB-TP=2 (MTP K=2) | 124.9 (77.1) | 310.2 (77.5) | **496.8** (31.1) | **4,653** | 70.4 |
| **Hy4-Flash** · 4× R9700 TP=4, EP=1 (DFly2) | **73.2** (42.9) | **154.5** (38.6) | 292.9 (18.3) | **3,144** | **37.5** |
| **Hy4-Flash** · 4× R9700 TP=2, EP=2 (DFly2) | 68.7 (39.7) | 151.2 (37.8) | **299.9** (18.7) | 2,581 | 35.1 |

### GPU 枚数 × モデル → 推奨構成（早見表）

複数の GPU を `--device` に並べると、モデルと量子化方式に応じて TP または EP を選びます。`--tensor-parallel`、`--expert-parallel`、`--pipeline-parallel`、`--backbone-tp`、サーバーの `--data-parallel` のいずれかを指定すると、自動選択は無効になります。[モデル別の条件](docs/user/multi-gpu.md)も確認してください。

| GPU 枚数 | モデル | 自動選択 | 明示指定の例 |
| --- | --- | --- | --- |
| **1× R9700** | `Qwen4-35B-A3B` / `Qwen3.8-27B` | 単一 GPU。サーバーは対応時に RotG4 と内蔵 MTP を有効化 | サーバーで投機を無効にして BF16 KV を使う場合は `--no-mtp --kv-cache-dtype bf16` |
| **2× / 4× R9700** | `Qwen4-35B-A3B` | 2 枚は **TP=2**。4 枚は EXL3 で **TP=4**、Block FP8 で **EP=4** | 2 枚で高並列処理を重視する場合は `--expert-parallel 2` |
| **2× / 4× R9700** | `Qwen3.8-Flash-Next`（EXL3） | 2 枚は **EP=2 + BB-TP=2**、4 枚は **TP=4** | 4 枚で高並列処理を重視する場合は `--expert-parallel 4 --backbone-tp 2` |
| **4× R9700** | `Hy4-Flash` | `--device 0,1,2,3 --placement …` で **TP=4, EP=1** | 2 グループ用の配置表では `--tensor-parallel 2 --expert-parallel 2` |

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

> **RX 9060 XT（`gfx1200`）は実験対応で、実機では未検証です。** [ビルド時](docs/user/build.md)に `-DCMAKE_HIP_ARCHITECTURES=gfx1200` を指定してください。16 WGP では Qwen4 系の 128 CTA 協調メガカーネルと GPU-MCU を使わず、通常の HIP Graph と RDNA4 WMMA の経路に切り替えます。
>
> **画面出力と兼用する場合**（R9700 / RX 9070 XT / RX 9060 XT）は、表示用の VRAM を残すため `--arena-gib` を固定してください。`SHELF_MCU=1` を試して描画がカクつく場合は、個別設定を解除し、`SHELF_MCU=0` にするか、`SHELF_MCU` を未設定にして既定の `auto` に戻してください。[設定例](docs/user/README.md#画面出力と兼用する場合)

モデル取得（[Qwen4-35B-A3B-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8): `--revision 4bpw` 本体 + PLE-Ngram [`ple-ngram4`（既定）/ `ple-ngram6` / `ple-ngram8`]）
```bash
MODEL_DIR=models/Qwen4-35B-A3B-EXL3-INT8-4bpw
hf download kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8 --revision 4bpw --local-dir "$MODEL_DIR"
# PLE-Ngram テーブルは既定の ple-ngram4 のほか、ple-ngram6 / ple-ngram8 も選択可能
hf download kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8 --revision ple-ngram4 \
    --include 'ngram_manifest.json' --include 'table_*.safetensors' \
    --local-dir "$MODEL_DIR"
```

起動（R9700 × 1・最小起動で推奨既定値を自動適用）
```bash
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --port 8123
```

`shelf-server` は `--model-dir` のみの最小起動で、以下の推奨構成を自動適用します（詳細は [docs/user/server.md](docs/user/server.md#起動)）：

- **KV キャッシュ（`--kv-cache-dtype auto`）** — RotG4 対応の Qwen（`head_dim=256` の Qwen4、Qwen3.8-Flash-Next、Qwen3.8 など）では `rotg4:k4v4` を選び、`--kv-tier-dir` 指定時は `rotg4:k4v4:s0` を使います。Hy4-flash では `octave`、その他のモデルでは `bf16` を選びます。
- **内蔵 MTP の自動有効化** — チェックポイントに内蔵 MTP 重みがあり、構成が対応していて競合する投機オプションがない場合に有効になります。
- **GPU-MCU（既定は `SHELF_MCU=auto`）** — `Qwen4-35B-A3B` を `gfx1201` の GPU 1 枚で実行する場合、Linux DRM で画面出力がないと確認できたときに GPU-MCU を有効にします。画面出力がある場合や判定できない場合は無効にし、標準エラー出力に一度だけ案内を表示します。16 WGP の `gfx1200` では `SHELF_MCU=1` を指定しても起動しません。[環境変数の詳細](docs/user/env_vars.md)
- **コンテキスト長の自動調整（`--max-seq-len auto`）** — モデルの上限と `131072` の小さい方を目標とし（PLaMo 3 は最大 `2048`）、KV 容量が足りない場合は自動で短縮します。`--max-seq-len N` で長さを明示した場合は短縮せず、容量不足で起動に失敗します。
- **複数 GPU の並列構成** — 並列フラグを省略して `--device 0,1` や `--device 0,1,2,3` を指定すると、モデルに合った並列構成（`Qwen3.8-Flash-Next` EXL3 2 GPU では `EP=2 + BB-TP=2`、`Hy4-Flash` 4 GPU では `TP=4, EP=1`）を自動選択します。詳細は [docs/user/multi-gpu.md](docs/user/multi-gpu.md) を参照してください。

`SHELF_MCU_MTP`、`SHELF_MCU_BATCH_DECODE`、`SHELF_MCU_BATCH_MTP`、`SHELF_MCU_SHARED_WGP` の個別設定は `SHELF_MCU=0` よりも優先されます。次の例を試す前に、これらの個別設定を解除してください。
```bash
# ヘッドレス環境で GPU-MCU を無効にする
SHELF_MCU=0 ./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --port 8123

# 画面出力にも使う R9700（32 GiB）で GPU-MCU を試す
# 常駐カーネルによりデスクトップの描画が遅くなる場合があります
SHELF_MCU=1 ./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --arena-gib 28 \
    --port 8123
```

Qwen4 で BF16 KV を使い、MTP を無効にして 32Ki に固定する例です。
```bash
./build/shelf-server \
    --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
    --kv-cache-dtype bf16 --no-mtp --max-seq-len 32768 \
    --port 8123
```

R9700 × 1 / 2（EP=2）での 1Mi コンテキスト起動例（L2 Host KV オフロード `--kv-vram-tokens` やマルチレプリカ Data Parallel `--data-parallel` の詳細は [docs/user/server.md](docs/user/server.md) / [docs/user/multi-gpu.md](docs/user/multi-gpu.md) を参照）:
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

> **Qwen4 の推奨サンプリング・思考制御** — `shelf-server` は Qwen4 系統で `presence_penalty=1.0` を既定適用し（思考有効時は `</think>` 後の回答フェーズで自動的に `post_thinking.presence_penalty=0.0` へ切り替え）、思考中のトークンの反復を抑えます（`--default-presence-penalty` でサーバー既定を変更可能、リクエスト単位の `presence_penalty: 0.0` 指定で無効化可能）。思考長を制限したい場合は、精度劣化を招く短いハード上限（`4096` 未満）ではなく、`presence_penalty` と `soft_close`（`reasoning_budget_tokens >= 4096`、既定 `reasoning_close_mode="soft"`）の組み合わせを推奨します。詳細は [docs/user/server.md](docs/user/server.md) を参照してください。

## ドキュメント

以下の文書は主に日本語で記載しています。対応機能・設計仕様・性能値の正本は [docs/](docs/README.md) にまとめています。開発方針やコーディング規約は [AGENTS.md](AGENTS.md) を参照してください。

### 利用者ガイド（[docs/user/](docs/user/README.md)）

- [build.md](docs/user/build.md) — 要件・ビルド手順・CMake オプション（`-DSHELF_ENABLE_KV_TIER=ON` と `-DSHELF_KV_TIER_DIR=<path>` など）・ROCm トラブルシュート
- [quantize.md](docs/user/quantize.md) — EXL3-INT8（mul24）・`Ngram4` / `Ngram5` / `Ngram6` / `Ngram8`（PLE、オフライン変換用の Engram）の変換・検証・品質確認
- [compute.md](docs/user/compute.md) — `shelf-compute`（単発推論・`--serve-stdio`・MTP / DFlash2 / Online N-gram 投機・Prefix Cache・L2 Host KV オフロード `--kv-vram-tokens`・3 階層 `kv-tier` `--kv-tier-dir`）
- [server.md](docs/user/server.md) — `shelf-server` の Chat Completions・OpenAI Responses API（`/v1/responses`）、最小起動既定値、マルチレプリカ Data Parallel（`--data-parallel` / `ReplicaRouter`）、L2 Host KV オフロード（`--kv-vram-tokens`）と 3 階層 KV Prefix Cache（`--kv-tier-dir` / `--kv-tier-l2-mib` / `--kv-tier-l3-mib`）
- [hy4_flash.md](docs/user/hy4_flash.md) — Hy4-flash の配置・TP=4 / TP=2×EP=2・Engram・DFly2 投機・CPU 併用 MoE（`--moe-cpu`）
- [multi-gpu.md](docs/user/multi-gpu.md) — PP / EP / TP / DP（`--data-parallel` / `ReplicaRouter`）によるマルチ GPU 実行とモデル別対応（Qwen3.8-Flash-Next 2-GPU `3.05bpw` `EP=2+BB-TP=2`・4-GPU `TP=4` 永続 Megakernel 含む）
- [bench.md](docs/user/bench.md) — `shelf-bench`（`pp` / `tg` / `batch` / `suite` / `kv-tier` / `multi-turn` / `quality` / microbench）
- [env_vars.md](docs/user/env_vars.md) — `SHELF_*` 環境変数リファレンス（正本）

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
  - [Hy4-flash-EXL3-INT8](https://huggingface.co/kusuriya-labs/Hy4-flash-EXL3-INT8): `--revision 4bpw`, `3.5bpw`, `engram-ngram4`（オフライン評価用。推論時の `--engram-dir` には別途 FP8 表が必要）, `dfly-4bpw`（`--dfly-dir` 用）
  - [Qwen3.8-27B-EXL3-INT8](https://huggingface.co/kusuriya-labs/Qwen3.8-27B-EXL3-INT8): `--revision 4bpw`, `3.05bpw`, `dflash2-4bpw`, `dflash2-fp8`

| モデル系統 | 主な対応モデル | 主な対応機能 |
|---|---|---|
| **Qwen4** | `Qwen4-35B-A3B` | EXL3-INT8・PLE-`Ngram4` / `Ngram6` / `Ngram8`・MTP / DFlash2 / Online N-gram・L2 Host KV（`--kv-vram-tokens`）・`kv-tier`・1 GPU / 2 GPU（EP / TP）/ 4 GPU（DP） |
| **Qwen3.8-Flash-Next** | `Qwen3.8-Flash-Next` | EXL3-INT8（4bpw / 3.05bpw） / MXFP4・PLE-`Ngram4`・MTP・2× GPU（`3.05bpw` `EP=2+BB-TP=2`）・4× GPU（`TP=4` 永続 Megakernel / `EP=4+BB-TP=2` / PP）・単一 GPU での CPU 併用 MoE（`--moe-cpu`） |
| **Hy4-Flash** | `Hy4-flash` | EXL3-INT8・FP8 Engram・DFly2（`--dfly-dir`、候補数の自動調整は `--dfly-adaptive`）・4× GPU（`TP=4` / `TP=2×EP=2`）・単一 GPU での CPU 併用 MoE（`--moe-cpu`） |
| **Qwen3.8 / 3.6 / 3.5** | `Qwen3.8-27B`, `Qwen3.6-35B-A3B` 等 | EXL3-INT8 / MXFP4・DFlash2 / MTP / Online N-gram・L2 Host KV・`kv-tier`・PP / TP |
| **Inkling-2** | `Inkling-2-Mini` | EXL3-INT8 |
| **翻訳モデル** | `Hy-MT3` (`7B` / `1.8B`), `PLaMo-3-Translate` (`0.8B` / `2B` / `8B`) | BF16・EXL3-INT8（PLaMo は `2B` で検証） |

## License

MIT — [LICENSE](LICENSE)

## Main Contributors

- **CopenDeCamp** — エンジンベース部分 / GPU-MCU基盤 etc
- **jyohukuchan** — EXL3-INT8 開発・カーネル最適化 / MCUの静的妥当性確認 etc
