# Shelf 利用者ガイド（docs/user）

Shelf は AMD RDNA4 GPU（`gfx1201`、実験対応の `gfx1200`）向けの推論ランタイムである。初めて利用する場合は、以下の順に進める。

## 最短クイックリファレンス

### 4 コマンドの最短起動例

```bash
# 1. HTTP API サーバー起動（既定: SHELF_MCU=auto、対応モデルで rotg4:k4v4 / 内蔵 MTP を自動有効化）
./build/shelf-server --model-dir /path/to/model

# 2. 単発推論（既定: BF16 KV / MTP 無効。--kv-cache-dtype auto や --mtp は必要に応じて指定）
./build/shelf-compute --model-dir /path/to/model \
  --input-ids-file /path/to/prompt_ids.txt --max-new-tokens 128

# 3. 単一ロード連続ベンチマーク（pp / tg / batch / quality / serve）
./build/shelf-bench suite --model-dir /path/to/model \
  --case 'serve:mode=ar,concurrencies=1+4,prompt_tokens=2048,gen=128' \
  --json-out /tmp/suite_result.json

# 4. BF16 モデルから EXL3-INT8（mul24）への変換と形式検証
python3 tools/quantize/shelf_quantize.py convert \
  --model /path/to/model-bf16 --output /path/to/model-exl3 \
  --work /path/to/work --bpw 4.0 --threads 8
```

### まず押さえる主要オプションと環境変数

| オプション / 環境変数 | 主な対象 | 用途・要点 |
| --- | --- | --- |
| `--model-dir PATH` | `server` / `compute` / `bench` | モデルディレクトリ（BF16 / FP8 / MXFP4 / EXL3-INT8 を自動検出） |
| `--kv-cache-dtype TYPE` | `server` / `compute` / `bench` | KV 形式（`auto` / `bf16` / `fp8` / `rotg4:k4v4` / `rotg4:k5v4` 等） |
| `--arena-gib N\|auto\|-N` | `server` / `compute` / `bench` | VRAM アリーナ容量（既定 `auto` = 空き VRAM − 0.8 GiB。画面出力兼用時は固定値推奨） |
| `--max-seq-len N\|auto` | `server` / `compute` | 最大系列長（`server` 既定 `auto` = 最大 131,072、`compute` 既定 `512`） |
| `--mtp` / `--no-mtp` | `server` / `compute` | 内蔵 MTP 投機デコードの明示有効化 / 無効化（`server` は対応モデルで自動有効） |
| `--dflash2-model-dir PATH` | `server` / `compute` / `bench` | DFlash2 ドラフトモデルを指定して投機デコードを有効化（`--mtp` とは排他） |
| `--device` / `--tensor-parallel` / `--expert-parallel` / `--data-parallel` | `server` / `compute` / `bench` | 複数 GPU 実行のデバイス一覧と TP / EP / DP（`--data-parallel` は `server` のみ）。複数 GPU で並列フラグ省略時は自動選択 |
| `--kv-tier-dir PATH` | `server` / `compute` | L2 RAM / L3 NVMe 3 階層プレフィックスキャッシュ保存先（要 `-DSHELF_ENABLE_KV_TIER=ON`、単一 GPU・Hy4-flash 対象外） |
| `SHELF_MCU=auto\|1\|0` | `server` / `compute` / runtime | GPU-MCU 統一ポリシー（既定 `auto` はヘッドレス `gfx1201` のみ有効、`0` で全面無効、`1` で表示兼用 GPU でも opt-in） |
| `ROCR_VISIBLE_DEVICES` | 全バイナリ / 量子化 | 実行プロセスから可視にする ROCm GPU の制限（UUID またはインデックス指定） |

### よくある落とし穴 5 選

1. **画面出力兼用 GPU での VRAM 確保と GPU-MCU**: デスクトップ描画と兼用する場合は `--arena-gib` を固定する（16 GiB カードでは `14` 目安）。既定の `SHELF_MCU=auto` は画面出力を検出すると GPU-MCU を自動回避する。`SHELF_MCU=1` で強制有効化すると描画がカクつく場合があるため、不調時は `SHELF_MCU=0` または未設定（`auto`）に戻す。
2. **`--kv-cache-dtype` の既定値差**: `shelf-server` は既定 `auto`（対応 Qwen で `rotg4:k4v4`、`--kv-tier-dir` 併用時は `rotg4:k4v4:s0`、Hy4-flash で `octave`）だが、`shelf-compute` は既定 `bf16` である。比較・再現時は明示指定する。
3. **`gfx1200`（16 WGP）の実験的サポート制約**: ビルド時に `-DCMAKE_HIP_ARCHITECTURES=gfx1200` が必要。128 CTA 協調メガカーネルと GPU-MCU は `SHELF_MCU=1` を指定しても起動せず、通常の HIP Graph + WMMA 経路へ自動で切り替わる。
4. **モデル系統別の対応範囲**: `Inkling-2-Mini` は単一 GPU の `shelf-compute` / `shelf-bench` のみ対応、`Hy4-flash` は `--kv-tier-dir` 対象外かつマルチ GPU で `--placement` が必要、`PLaMo 3 Translate` は単一 GPU・最大 2,048 トークンまで（TP / MTP / DFlash2 未対応）。
5. **現行フラグの最終確認は `--help` を優先**: オプション追加・変更が最速で反映されるのは実バイナリのヘルプ出力である。迷ったら `./build/shelf-server --help`、`./build/shelf-compute --help`、`./build/shelf-bench <subcommand> --help`、`python3 tools/quantize/shelf_quantize.py --help` で確認する。

### 目的別・詳細ドキュメントへの見出しジャンプ

| やりたいこと | 参照先セクション |
| --- | --- |
| ビルド要件・CMake オプション・ROCm 10 系の注意点 | [build.md#手順](build.md#手順) / [build.md#rocm-バージョンごとの注意とトラブルシュート](build.md#rocm-バージョンごとの注意とトラブルシュート) |
| サーバー起動の既定挙動・API・構造化出力・Data Parallel | [server.md#起動](server.md#起動) / [server.md#options](server.md#options) / [server.md#responses-api](server.md#responses-api) / [server.md#構造化出力](server.md#構造化出力) |
| 単発推論・`--serve-stdio`・CPU 併用 MoE・EXL3 Prefill | [compute.md#options](compute.md#options) / [compute.md#serve-stdio](compute.md#serve-stdio) / [compute.md#qwen38-flash-next--hy4-flash-の-cpu-併用](compute.md#qwen38-flash-next--hy4-flash-の-cpu-併用) |
| 性能計測（`suite` / `pp` / `tg` / `kv-tier`）・品質比較 | [bench.md#suite](bench.md#suite) / [bench.md#quality](bench.md#quality) / [bench.md#統一ベンチマークスイートtoolsbenchshelf_bench_suitepy](bench.md#統一ベンチマークスイートtoolsbenchshelf_bench_suitepy) |
| `SHELF_*` 環境変数の全体一覧（GPU-MCU / EXL3 / Graph / KV） | [env_vars.md#2-実行メモリ通信compute--server--bench--runtime](env_vars.md#2-実行メモリ通信compute--server--bench--runtime) / [env_vars.md#4-hip-graphgdnrotg4-kvplamo-3-制御](env_vars.md#4-hip-graphgdnrotg4-kvplamo-3-制御) |
| EXL3-INT8 / `Int8W32` / N-gram 量子化と BF16 基準 KLD 確認 | [quantize.md#変換と検査](quantize.md#変換と検査) / [quantize.md#品質確認](quantize.md#品質確認) |
| マルチ GPU 並列（TP / EP / PP / DP）の自動選択と構成例 | [multi-gpu.md#複数-gpu-での自動選択](multi-gpu.md#複数-gpu-での自動選択) / [multi-gpu.md#モデルと量子化方式ごとの対応](multi-gpu.md#モデルと量子化方式ごとの対応) |
| Hy4-flash 固有の配置・Engram・DFly2・CPU 併用 MoE | [hy4_flash.md#ep2--tp2-の例](hy4_flash.md#ep2--tp2-の例) / [hy4_flash.md#単一-r9700-での-cpu-併用-moe--moe-cpu](hy4_flash.md#単一-r9700-での-cpu-併用-moe--moe-cpu) |

---

## 導入フロー

1. **要件確認とビルド** — [build.md](build.md)
   - Linux・ROCm clang/hipcc・host libc++ 23・RDNA4 GPU を準備し、`shelf-compute` / `shelf-server` / `shelf-bench` をビルドする。3 階層のプレフィックスキャッシュを使う場合は、外部の `kv-tier` を `cargo build --release` でビルドし、CMake に `-DSHELF_ENABLE_KV_TIER=ON` と `-DSHELF_KV_TIER_DIR=<path>` を指定する。
   - ROCm 10 以降（ROCm 10.2 等）の hipBLASLt / `libstdc++` ABI の注意点も [build.md](build.md#rocm-バージョンごとの注意とトラブルシュート) に記載している。
2. **モデルの入手または量子化変換** — [quantize.md](quantize.md)
   - BF16・HF FP8・Quark MXFP4 に加え、Shelf の **EXL3-INT8（mul24、`0x00DCD12D`）** および事前量子化 **`Int8W32`（`embed_tokens` / DFlash2 `candidate_selector` codebook / Qwen4-35B-A3B HyperConnection / Inkling-2 `attn.gate_attn`・`controllers`）** checkpoint をそのまま読み込める。
   - 公開済み EXL3-INT8 モデル（例: [Qwen4-35B-A3B-EXL3-INT8（本体 `4bpw` と PLE 表 `ple-ngram4` など）](https://huggingface.co/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8)、[Qwen3.8-27B-EXL3-INT8 (`--revision 3.05bpw`)](https://huggingface.co/kusuriya-labs/Qwen3.8-27B-EXL3-INT8/tree/3.05bpw)）を使うか、`tools/quantize/shelf_quantize.py`（ROCm / CUDA C++ 対応）で BF16 checkpoint から変換する。N-gram table を持つモデルでは `--ngram ngram4` / `ngram5` / `ngram6` / `ngram8` も指定できる。
3. **メモリ設定の確認** — 下節「[対応ハードウェアとメモリ見積もり](#対応ハードウェアとメモリ見積もり)」
   - GPU の VRAM 容量（16 GiB / 32 GiB / マルチ GPU）に応じて `--arena-gib`、`--kv-cache-dtype`、`--prefill-chunk`、`--max-seq-len`、必要に応じ L2 Host KV オフロード（`--kv-vram-tokens`）や 3 階層 `kv-tier`（`--kv-tier-dir`）を決める。
4. **推論の起動** — [compute.md](compute.md) / [server.md](server.md) / [multi-gpu.md](multi-gpu.md) / [hy4_flash.md](hy4_flash.md)
   - 単発実行・標準入出力エンジンは `shelf-compute`、OpenAI 互換 API（Chat Completions・Responses API `/v1/responses`、OpenCode / Codex CLI 等からの接続）は `shelf-server` を使う。
   - [サーバーの起動時の既定値](server.md#起動)はモデルによって異なる。`--kv-cache-dtype auto` は対応する Qwen（`head_dim=256`）で `rotg4:k4v4`（`--kv-tier-dir` 指定時は `rotg4:k4v4:s0`）、Hy4-flash で `octave`、その他で `bf16` を選ぶ。内蔵 MTP 重みがあり、構成が対応していれば MTP を自動で有効にする。
   - `Qwen4-35B-A3B` を `gfx1201` の GPU 1 枚で実行する場合、既定の `SHELF_MCU=auto` は画面出力がないと確認できたときだけ GPU-MCU を有効にする。画面出力がある場合や判定できない場合、または `gfx1200` の場合は無効になる。[サーバーの設定例](server.md#起動)と[環境変数の詳細](env_vars.md)を参照。
   - `--max-seq-len auto` はモデルの上限と 131,072 の小さい方（PLaMo 3 は最大 2,048）を目標に、KV 容量に合わせて短縮する。Qwen4 で BF16 KV、MTP 無効、32Ki 固定にするには `--kv-cache-dtype bf16 --no-mtp --max-seq-len 32768` を指定する。
   - 複数 GPU で並列フラグを省略して `--device 0,1` や `--device 0,1,2,3` を指定すると、モデルと枚数に応じた並列構成（`Qwen3.8-Flash-Next` EXL3 の 2 GPU では `EP=2 + BB-TP=2`、`Hy4-flash` 4 GPU では `TP=4, EP=1`）を自動選択する。`--tensor-parallel` / `--expert-parallel` / `--pipeline-parallel` / `--data-parallel` / `--backbone-tp` の明示指定が優先される。詳細は [multi-gpu.md](multi-gpu.md) を参照。
5. **品質確認とベンチマーク** — [quantize.md](quantize.md#品質確認) / [bench.md](bench.md)
   - 変換したモデルや KV 量子化設定の精度は `shelf_quantize.py quality`・`tools/quality/kld-vs-bf16.sh`・`shelf-bench quality` で BF16 基準との KLD / top-1 一致率を確認する。速度は `shelf-bench suite` / `pp` / `tg` / `kv-tier` / `multi-turn` で測る。
6. **環境変数とトラブルシュート** — [env_vars.md](env_vars.md) / [build.md](build.md#rocm-バージョンごとの注意とトラブルシュート)
   - EXL3-INT8 prefill 経路（既定 `8a8_rb32_gemmd` + プロデューサ融合）・chunked GDN prefill・Online N-gram L2 共有キャッシュや各種診断フラグはすべて [env_vars.md](env_vars.md) に一元化している。

---

## 対応モデルと主な機能

- **Qwen3.5 / Qwen3.8 Dense**（`qwen3_5`）: BF16 / HF FP8 / EXL3-INT8（mul24）。DFlash2 / MTP / Online N-gram 投機デコード（`--ngram`、GDN `compact_log`・木検証・L2 共有キャッシュ対応）、chunked GDN prefill、EXL3 `8a8_rb32_gemmd` + プロデューサ融合、後付け中間層ループ（`--loop-adapter`, `loopedqwen v3.1`・`<think>` ゲート付き `LoopCD-Hidden`・DFlash2 並列ツリー Verify）、静的 YaRN、Prefix Cache に対応。
- **Qwen3.5 / Qwen3.6 MoE**（`qwen3_5_moe`）は Quark MXFP4 や EXL3-INT8 に対応し、単一要求の自己回帰デコードと少数行の投機検証で融合カーネルを使う。単一 GPU では外部 BF16 MTP（`--mtp --mtp-dir`）も利用できる。
- **Qwen4-35B-A3B**（`qwen4_moe`）は Block FP8、EXL3-INT8、ハイブリッド `Int8W32` HyperConnection、QSA、圧縮 PLE、1 層 MTP（既定 `--mtp-drafts 2`）、DFlash2 と Online N-gram の併用に対応する。単一 GPU、TP=2、EP=2 では、メガカーネルによるバッチデコードと投機検証の上限は RotG4 でともに 64 行、BF16 でそれぞれ 16 行と 8 行である。
- **Qwen3.8-Flash-Next**（`qwen4_exp`）は Quark MXFP4、EXL3-INT8、QSA、圧縮 PLE、MTP、DFlash2、`--loop-adapter` に対応する。単一 GPU では AVX2 対応 CPU と MoE の処理を分担できる（`--moe-cpu`）。[マルチ GPU 構成](multi-gpu.md)には 2 GPU の `3.05bpw`（EP=2、バックボーンは TP=2）、4 GPU の TP=4（永続メガカーネル）や EP=4（バックボーンは TP=2）がある。
- **Hy4-flash**: 専用ローダ・MLA / sliding attention・4 GPU `TP=4` / `TP=2×EP=2` 並列・FP8 Engram（`--engram-dir`、`Ngram4` はオフライン評価用）・DFly2 投機デコード（`--dfly-dir` / `--dfly-drafts` / `--dfly-adaptive`）・単一 GPU 向け AVX2 CPU+GPU ハイブリッド MoE（`--moe-cpu` / `--moe-host-experts`）対応。[hy4_flash.md](hy4_flash.md)。
- **PLaMo 3 Translate**（`plamo3`・実験的）: 0.8B / 2B / 8B BF16 および 2B EXL3-INT8（単一要求 decode の Persistent Megakernel 対応）。[compute.md](compute.md) / [server.md](server.md#plamo-3-translate)。
- **Hy-MT3**（`hunyuan_v1_dense`）: 1.8B / 7B BF16 および EXL3-INT8（単一要求 decode の層内融合対応）。[../developer/hunyuan_dense.md](../developer/hunyuan_dense.md)。
- **Inkling-2-Mini**（`inkling2_loop`・実験的）: 単一 GPU・単一シーケンスの BF16 / NVFP4 / MXFP8 および EXL3-INT8（`attn.gate_attn`・`controllers` 事前量子化 `Int8W32` 対応）実行・decode 融合（`shelf-bench` で DSpark 投機評価対応）。[compute.md](compute.md#inkling-2-mini-テキスト実行実験的) / [bench.md](bench.md#inkling-2-mini)。

### KV キャッシュとサーバー機能

- **ホスト RAM への KV 退避** — `--kv-vram-tokens` で VRAM に保持するトークン数を制限し、古い RotG4 ページをホスト RAM に移す。単一 GPU や TP / EP 構成で、プレフィックスキャッシュや投機デコードと併用できる。先頭の保護範囲は `--kv-vram-sink-tokens`、遠方ページを再利用する VRAM 容量は `--kv-l2-cache-mb` で調整する。2Mi トークンの利用には、対応するモデルのコンテキスト上限または YaRN の設定と、十分なメモリが必要になる。
- **プレフィックスキャッシュの 3 階層化** — `kv-tier` を有効にしたビルドでは、VRAM からホスト RAM や NVMe に退避したキャッシュを再利用できる。単一 GPU・単一レプリカで `--prefix-cache 1` と `--kv-tier-dir` を指定する。Hy4-flash は対象外。容量は `--kv-tier-l2-mib` と `--kv-tier-l3-mib` で指定する。[ビルド](build.md) / [compute](compute.md#prefix-cache) / [server](server.md#prefix-cache-1)
- **データ並列と API** — `shelf-server` の `--data-parallel`（`--dp`）で複数レプリカを起動すると、`ReplicaRouter` がプレフィックスの一致と負荷に応じてリクエストを振り分ける。Chat Completions とステートレスな Responses API（`POST /v1/responses`）を利用できる。[server.md](server.md) / [multi-gpu.md](multi-gpu.md)

---

## 対応ハードウェアとメモリ見積もり

### 対応ハードウェア

既定は `gfx1201`。RX 9060 XT（`gfx1200`）は実験対応で実機未検証のため、[ビルド](build.md)時に `-DCMAKE_HIP_ARCHITECTURES=gfx1200` を指定する。16 WGP では Qwen4 系の 128 CTA 協調メガカーネルと GPU-MCU を使わず、通常の HIP Graph と RDNA4 WMMA の経路に自動で切り替える。

| 構成の目安 | 想定 GPU | 推奨される使い方 |
| --- | --- | --- |
| **16 GiB VRAM**（表示共有時は実効約 15 GiB） | RX 9070 XT など | Qwen3.8-27B **EXL3-INT8 3.05bpw** + `--kv-cache-dtype rotg4:k5v4` + `--arena-gib 14` + `--prefill-chunk 512` で 128Ki コンテキストを目指す（`shelf-server` では `--no-mtp` を指定。この構成は未検証） |
| **32 GiB VRAM** | Radeon AI PRO R9700 | `Qwen4-35B-A3B` **EXL3-INT8 4bpw**（内蔵 MTP 重みがあれば、最小構成で `rotg4:k4v4`、MTP、最大 128Ki を自動選択。画面出力がなければ GPU-MCU も自動で有効になる。1Mi も明示指定可）、または `Qwen3.8-27B` **EXL3-INT8 4bpw** + DFlash2 + `rotg4:k5v4` / `rotg4:k4v4` |
| **マルチ GPU（2 枚または 4 枚）** | R9700 × 2 / 4 | `--device 0,1` / `--device 0,1,2,3` で並列構成を自動選択（`Qwen4-35B-A3B` 2× `TP=2`、`Qwen3.8-Flash-Next` 2× `3.05bpw` `EP=2+BB-TP=2`・4× `TP=4` 永続 MK、`Hy4-flash` 4× `TP=4, EP=1` は `--placement` 必須）。高並列や DP 構成は `--expert-parallel` / `--data-parallel` を明示。詳細は [multi-gpu.md](multi-gpu.md) / [hy4_flash.md](hy4_flash.md) |

### 画面出力と兼用する場合

R9700 / RX 9070 XT / RX 9060 XT をデスクトップ表示にも使う場合は、描画用の VRAM を残すため `--arena-gib` を固定する。16 GiB 搭載カードでは `--arena-gib 14` を目安に、ほかのアプリの使用量に合わせて減らす。画面出力中の `gfx1201` でも `SHELF_MCU=1` で [GPU-MCU](env_vars.md) を試せる。描画がカクつく場合は、GPU-MCU の個別設定を解除し、`SHELF_MCU=0` にするか、`SHELF_MCU` を未設定にして既定の `auto` に戻す。16 WGP の `gfx1200` では明示的に有効にしても常駐カーネルは起動しない。

### `--arena-gib` と KV キャッシュの消費量

- `--arena-gib auto`（既定）: 起動時の空き VRAM（`hipMemGetInfo`）から **0.8 GiB**（820 MiB）を引いた値を arena 容量とする。
- `--arena-gib -N`: 総 VRAM から `N + 0.3` GiB を引いた値を使う。
- `--arena-gib N`: arena 容量を `N - 0.3` GiB に固定する（`N > 0.3`）（再現測定や 16 GiB 運用向け）。
- arena 内では model weights → drafter（使用時）→ working set reserve（`--prefill-chunk` / `--max-num-batched-tokens` に応じて決まる）→ prefix cache capture slot を確保した**残りをすべて KV pool に割り当てる**。`embed_tokens` と prefix checkpoint 本体は pinned host RAM に置くため VRAM を消費しない。起動時の `MEMORY_PLAN`（stderr）で実際の内訳と収容可能 token 数を確認できる。

**Qwen3.8-27B（full-attention 16 層・KV heads 4・head_dim 256）の KV キャッシュ消費量目安:**

| `--kv-cache-dtype` | 1 token あたり | 32Ki (32,768) | 128Ki (131,072) | 備考 |
| --- | ---: | ---: | ---: | --- |
| `bf16` | 65,536 B | 2.00 GiB | 8.00 GiB | `shelf-compute` 既定。量子化なし（`shelf-server` で使う場合は明示指定） |
| `fp8` | 33,280 B | 1.02 GiB | 4.06 GiB | BF16 の約半分。decode 速度は BF16 と同等 |
| `rotg4:k5v4` | 19,456 B | 0.59 GiB | 2.38 GiB | `g=32` 6-bit 階層スケール + FP16 WMMA + `Sink-16`（4.75 bpw）。高精度・16 GiB / 128Ki 推奨 |
| `rotg4` (`rotg4:k4v4`) | 17,408 B | 0.53 GiB | 2.13 GiB | `g=32` 6-bit 階層スケール + Adaptive 2-Mode (`Gauss4`/`MidRise16`) + `Sink-16`（4.25 bpw）。`shelf-server` の `--kv-cache-dtype auto` 既定（`--kv-tier-dir` 併用時は `rotg4:k4v4:s0`） |

詳細は [../perf/kv-rotg4.md](../perf/kv-rotg4.md) と [../perf/qwen-embed-host.md](../perf/qwen-embed-host.md) を参照する。

---

## ドキュメント一覧

- [build.md](build.md) — 要件・ビルド手順・CMake オプション（`-DSHELF_ENABLE_KV_TIER=ON` 等）・ROCm 10.2 / hipBLASLt ABI トラブルシュート
- [quantize.md](quantize.md) — EXL3-INT8（mul24）・事前量子化 `Int8W32`（`embed_tokens` / DFlash2 codebook / Qwen4 HC / Inkling-2 `gate_attn`・`controllers`）・`Ngram4` / `Ngram5` / `Ngram6` / `Ngram8` の変換・形式検証・品質評価（BF16 基準 KLD / top-1）
- [compute.md](compute.md) — `shelf-compute`（単発推論・`--serve-stdio`・EXL3-INT8 prefill・DFlash2 / MTP / Online N-gram・`--ja-langmix-guard`・`post_thinking` 思考終了後サンプリング切り替え・`--prefill-decode-interval`・YaRN・L2 Host KV オフロード `--kv-vram-tokens`・Prefix Cache / 3 階層 `kv-tier`・PLaMo 3 / Hy-MT3 / Inkling-2-Mini）
- [hy4_flash.md](hy4_flash.md) — Hy4-flash の配置・TP=4 / TP=2×EP=2・Engram・DFly2 投機・CPU 併用 MoE（`--moe-cpu`）
- [server.md](server.md) — `shelf-server`（最小起動既定値・OpenAI Chat Completions / Responses API `/v1/responses`・マルチレプリカ Data Parallel `--data-parallel` / `ReplicaRouter`・L2 Host KV オフロード `--kv-vram-tokens`・3 階層 `kv-tier` `--kv-tier-dir`・`--ja-langmix-guard`・`post_thinking`・エージェント接続・構造化出力）
- [bench.md](bench.md) — `shelf-bench`（`pp` / `tg` / `batch` / `suite` / `kv-tier` / `multi-turn` / `quality` / microbench）
- [multi-gpu.md](multi-gpu.md) — PP / EP / TP / DP（`--data-parallel` / `ReplicaRouter`）によるマルチ GPU 実行とモデル別対応（Qwen3.8-Flash-Next 2-GPU `3.05bpw` `EP=2+BB-TP=2`・4-GPU `TP=4` 永続 Megakernel 含む）
- [env_vars.md](env_vars.md) — `SHELF_*` 環境変数リファレンス（正本）
