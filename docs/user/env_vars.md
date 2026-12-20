# 環境変数リファレンス

Shelf のビルド・実行・ベンチマーク・量子化ツール・テストで有効な環境変数（`SHELF_*` および ROCm / HSA 変数）の正本一覧である。CLI オプションの詳細は [compute.md](compute.md)・[server.md](server.md)・[bench.md](bench.md)・[quantize.md](quantize.md) を参照する。

R9700 / RX 9070 XT / RX 9060 XT を[画面出力と兼用する場合](README.md#画面出力と兼用する場合)は、表示用の VRAM を残すため `--arena-gib` を固定する。GPU-MCU で描画がカクつく場合は個別指定を解除して `SHELF_MCU=0` にする。RX 9060 XT（実験対応、実機未検証）の 16 WGP では、環境変数で有効にしても常駐型 GPU-MCU は起動しない。

## 1. ビルド・ROCm 関連

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `ROCM_PATH` | 未設定 | build | `rocm-sdk` CLI が無い環境で ROCm root を指定する（`-DSHELF_ROCM_ROOT` の代替） |
| `ROCR_VISIBLE_DEVICES` | 未設定 | runtime / quantize | 使用する GPU を UUID または index で絞り込む |
| `HIP_VISIBLE_DEVICES` | 未設定 | runtime / quantize | HIP 側に見える GPU index を指定する |
| `HSA_USERPTR_FOR_PAGED_MEM` | 標準構成では `0` | compute (`--serve-stdio`) / server | ROCr が paged host allocation に USERPTR を使うかを指定する。`1` で有効 |
| `HSA_USE_SVM` | 標準構成では `0` | compute (`--serve-stdio`) / server | ROCr が KFD の SVM API を使うかを指定する。`0` ではホストメモリの一時登録に従来の登録・解除経路を使う |

CMake オプション（`SHELF_ROCM_ROOT` / `SHELF_LIBCXX_LLVM_ROOT` / `SHELF_LOAD_LIBSTDCXX_FIRST` / `SHELF_HIP_GRAPH` / `SHELF_ENABLE_KV_TIER` / `SHELF_KV_TIER_DIR` 等）は [build.md](build.md) を参照する。

`HSA_USERPTR_FOR_PAGED_MEM`、`HSA_USE_SVM`、`HSA_SVM_FOR_PAGED_MEM` のいずれかを起動環境で設定すると、compute はこの 3 変数を起動時のまま ROCr に渡す。標準構成では、ホストに常駐する embedding、prefix checkpoint（既定の `--prefix-cache-max-entries auto` では利用可能ホスト RAM の 12.5% を目安に最大 16 GiB で自動決定）、offload 用バッファもドライバの GTT 容量を消費する。ホストへの大規模な offload で GTT が不足する場合は、`HSA_USERPTR_FOR_PAGED_MEM=1` で従来の割り当て方式を選べる。

## 2. GPU-MCU・Megakernel・HIP Graph・通信制御

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `SHELF_MCU` | `auto` | compute / server / runtime | GPU-MCU の統一ポリシーを指定する（`auto` / `1`・`on`・`true` / `0`・`off`・`false`）。既定の `auto` では、対象 GPU が `gfx1201` かつ Linux DRM でヘッドレスと確認できた場合のみ既定有効化する。`0` または不正値は安全側で全項目無効。個別の `SHELF_MCU_*` が明示指定されている場合はその項目のみ優先される |
| `SHELF_MCU_MTP` | `SHELF_MCU` に追従（ヘッドレス `gfx1201` で `2`） | compute / server (`c=1`) | Qwen4-35B-A3B 単一 GPU の GPU-MCU MTP モード。`0` で無効、`1` は検証のみ、`2` は自律ループ（ドラフト＋検証）を有効化する |
| `SHELF_MCU_BATCH_DECODE` | `SHELF_MCU` に追従（ヘッドレス `gfx1201` で `1`） | runtime | `1` で Qwen4-35B-A3B（単一 GPU または TP=2）の純粋なバッチデコード（2〜16 リクエスト）に GPU-MCU を使う。TP=2 の FP8 KV では明示指定時のみ有効 |
| `SHELF_MCU_BATCH_MTP` | `SHELF_MCU` に追従（ヘッドレス `gfx1201` で `1`） | runtime | `1` で Qwen4-35B-A3B のバッチ MTP（単一 GPU 1〜16 件、TP=2 は Greedy 最大 4 件）を有効にする |
| `SHELF_MCU_SHARED_WGP` | `SHELF_MCU` に追従（ヘッドレス `gfx1201` で `1`） | runtime | `1` で GPU-MCU の制御用 WGP をワーカーと共有する。`0` で 1 WGP を隔離する |
| `SHELF_MCU_TP_P2P` | `0` | runtime | `1` で TP=2 の BF16 ワンショット AllReduce（1〜4 行、幅 2,048 以下）に GPU-MCU 融合カーネルを使う。[適用条件](../developer/multi-gpu.md) |
| `SHELF_QWEN4_35B_MEGAKERNEL` | `1` | runtime | `0` で Qwen4-35B-A3B の融合 Megakernel 経路全体を無効化する |
| `SHELF_FLASHNEXT_MEGAKERNEL` | `1` | runtime | `0` で Qwen3.8-Flash-Next の永続 Megakernel 経路全体を無効化する |
| `SHELF_MCU_FLASHNEXT` | `SHELF_MCU=1` のときのみ既定で有効 | compute / server / runtime | Qwen3.8-Flash-Next の TP=2 で GPU-MCU を使う。個別指定が優先され、`0` で無効。共有 WGP と 128 CTA の常駐が必要。未設定の `SHELF_MCU` や `auto` では自動で有効にならない |
| `SHELF_MCU_FLASHNEXT_STATS` | 未設定 | runtime | `1` で Qwen3.8-Flash-Next GPU-MCU のエポック・自律バースト・語彙連鎖・MTP 確定・kick 統計を stderr へ出力する |
| `SHELF_MCU_FLASHNEXT_TIMEOUT_MS` | `30000` | runtime | Qwen3.8-Flash-Next GPU-MCU の 1 エポック完了待機上限（100〜600000 ms） |
| `SHELF_PLAMO3_MEGAKERNEL` | `1` | runtime | `0` で PLaMo 3 Translate 2B EXL3-INT8 の単一トークン decode 融合経路を無効化する |
| `SHELF_TP_TRANSPORT` | `auto` | compute / server / bench | TP 通信方式。`host` で全方向ホスト経由、`auto`（未設定）で P2P 検査済み peer 転送を使う |
| `SHELF_TP_HIP_GRAPH` | `1` | runtime | `0` でマルチ GPU の TP Segment / Continuous HIP Graph 経路を無効化する |
| `SHELF_SPEC_SAMPLING_COUPLING` | `auto` | compute / server / bench | 提案と検証のサンプリング乱数共有ポリシー（`auto` / `0` / `1`）。詳細は [サンプリング仕様](../developer/sampling.md#投機サンプリングカップリングshelf_spec_sampling_coupling) を参照 |
| `SHELF_QSA_INDEX_DTYPE` | `int8` | Qwen4 / Flash-Next | QSA Indexer Key の格納形式（`int8` または `bf16`）。それ以外は起動エラー |
| `SHELF_ARENA_VMM` | `0` | runtime | `1` で GPU arena に VMM 割り当て経路を使用する |
| `SHELF_KV_HOST_ALLOW_OVERCOMMIT` | `0` | runtime | `1` で RotG4 L2 ホスト KV 確保時のホスト RAM 余裕チェック（`max(4 GiB, 10%)`）を無効化する |
| `SHELF_MOE_CPU_THREADS` | `64` | runtime | `--moe-cpu` 有効時の CPU エキスパート実行スレッド数（1〜128、利用可能 CPU 数が上限） |
| `SHELF_PLE_SHARED_FD` | 内部連携 | server → compute | `--data-parallel > 1` 起動時に `shelf-server` が共有 PLE memfd を子プロセスへ引き渡すための内部変数 |

## 3. Hy4-Flash 固有設定

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `SHELF_HY4_GRAPH` | `1` | runtime | `0` で Hy4-Flash 本体の専用 HIP Graph 再生を無効化する |
| `SHELF_HY4_DRAFT_GRAPH` | `1` | runtime | `0` で Hy4-Flash DFly2 ドラフタの専用 HIP Graph 再生を無効化する |
| `SHELF_HY4_TP_TRANSPORT` | `push` | runtime | Hy4-Flash の TP 転送方式（`push` / `peer` / `host`） |
| `SHELF_HY4_LM_HEAD_TP` | `1` | runtime | `0` で Hy4-Flash マルチ GPU 時の `lm_head` 語彙分割を無効化する |

## 4. Mistral 5 固有設定

`shelf-compute mistral5` および同 `serve` で使用する。

| 変数名 | 既定値 | 用途 |
| --- | --- | --- |
| `SHELF_MISTRAL5_PREFIX_CACHE_MIB` | `8192` | `serve` のプレフィックスキャッシュに使うホストメモリの上限（MiB、正の整数） |
| `SHELF_MISTRAL5_MAX_BATCH_ROWS` | `1024` | 入力を分割する行数の上限（`--max-batch-rows` を優先） |
| `SHELF_MISTRAL5_GRAPH` | `auto` | HIP Graph キャプチャ・再生の制御（`off` で無効化） |
| `SHELF_MISTRAL5_MK` | `1` | `0` / `off` / `false` でデコード融合 Megakernel を無効化する |
| `SHELF_MISTRAL5_MTP_DRAFTS` | 自動 | 内蔵 MTP のドラフト数上書き |
| `SHELF_MISTRAL5_DYN_K` | `auto` | 動的 K 調整の制御（`--dyn-k` を優先） |
| `SHELF_MISTRAL5_MTP_PRUNING` | `1` | MTP 受理率に基づく早期打ち切り制御 |
| `SHELF_MISTRAL5_MXFP8` | `1` | MXFP8 線形演算経路の制御 |
| `SHELF_MISTRAL5_SPLITK_MQA` | `1` | `0` で少数行 MQA のキー分割を無効化する |
| `SHELF_MISTRAL5_MULTICTA_TOPK` | `1` | `0` で DSA 候補選択を 1 行 1 CTA に切り替える |
| `SHELF_MISTRAL5_DCP_TOPK_PACKED` | `1` | `0` で DCP 候補転送を常に 32 bit 位置＋FP32 スコアにする |
| `SHELF_MISTRAL5_PROFILE` | `0` | `1` でランク 0 のグラフ外処理時間を標準エラーへ出力する |

## 5. Server・Vision・診断・量子化ツール・テスト

| 変数名 | 既定値 | 対象範囲 | 用途 |
| --- | --- | --- | --- |
| `SHELF_API_KEY` | 未設定 | server / webui | HTTP API キー認証を有効化する（`--api-key` が優先） |
| `SHELF_COMPUTE` | 自動探索 | server | `shelf-server` が起動する `shelf-compute` 実行ファイルのパス（`--compute` が優先） |
| `SHELF_SERVER_LIB` | 自動探索 | server | `shelf-server-lib` ディレクトリのパスを上書きする |
| `SHELF_VISION` | 未設定 | compute / server | `1` で Vision（画像入力）を有効化する（既定 OFF、`--no-vision` が優先） |
| `SHELF_VISION_DEVICE` | `auto` | compute / server | Vision 実行場所（`auto` / `gpu` / `cpu`、`--vision-device` が優先） |
| `SHELF_VISION_CPU_DTYPE` | `auto` | server | CPU ViT の計算形式（`auto` / `fp32` / `int8` / `bf16`、`--vision-cpu-dtype` が優先） |
| `SHELF_VISION_MAX_IMAGES` | `16` | server | 1 リクエストあたりの最大画像枚数（上限 64） |
| `SHELF_VISION_MAX_IMAGE_SOURCE_PIXELS` | `36000000` | server | 1 枚あたりの元画像最大画素数（RGB 展開前にヘッダー検査） |
| `SHELF_VISION_MAX_PATCHES` | `16384` | server | 1 リクエストあたりの Vision パッチ総数（上限 65,536） |
| `SHELF_COMPUTE_LOG` | 未設定 | server | `shelf-compute` との JSONL 通信ログを書き出すファイルパス |
| `SHELF_SERVER_REQUEST_LOG` | 未設定 | server | 受信した HTTP リクエストログを書き出すファイルパス |
| `SHELF_SERVER_TOKEN_LOG` | 未設定 | server | 生成トークンログを書き出すファイルパス |
| `SHELF_QWEN35_KERNEL_MODE` | `optimized` | runtime | `correctness` で参照実装（correctness path）を実行する |
| `SHELF_QWEN35_PERF_STATS` | `0` | bench / runtime | `1` と `--perf-stats-output` の併用で dispatch 統計 JSON を出力する |
| `SHELF_BATCH_TRACE` | 未設定 | compute | 設定すると step ごとの batch・`arena_used` トレースを標準エラーへ出力する |
| `SHELF_DEBUG_HIDDEN_FILE` | 未設定 | compute | `--hidden-taps` で取得した中間 hidden のバイナリ出力ディレクトリ |
| `SHELF_NGRAM_LIB` | `build*/libshelf_ngram_quant_c.so` | quantize | `libshelf_ngram_quant_c.so` の絶対パスを指定する |
| `SHELF_QUANTIZE_SEED` | `0` | quantize | 量子化キャリブレーションの乱数 seed（通常は `--seed` で指定） |
| `SHELF_MODEL_DIR` / `SHELF_MODEL_DIR_MTP` / `SHELF_MODEL_DIR_DFLASH2` / `SHELF_TP_MODEL_DIR` / `SHELF_BUILD_DIR` / `SHELF_TEST_DEVICE` | 未設定 / `build` / `0` | tests | 外部モデルを使う結合テスト・Python テストランナー用の設定 |
