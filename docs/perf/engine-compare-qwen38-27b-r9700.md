# Qwen3.8-27B 推論エンジン比較レポート（AMD Radeon AI PRO R9700 単体）

**日本語** | [English](engine-compare-qwen38-27b-r9700.en.md)

計測日: 2026-11-23 / 環境: AMD Radeon AI PRO R9700（GPU 1 枚・TP=1・ROCm 10.2・同時実行数 1）

> [!NOTE]
> `4c6effca` 以降の最新 `shelf` Prefill 実測は [prefill_ab_merged_verify.md](../research/20261202/prefill_ab_merged_verify.md)、また旧 `octave` KV から現行 `rotg4` KV（FP16 WMMA + `Sink-16`）への置換・比較実測は [kv-rotg4.md](kv-rotg4.md) を参照してください。

AMD Radeon AI PRO R9700 単体環境で `Qwen3.8-27B` を実行する主要 4 エンジン（`shelf` / `saber-engine` / `hipfire` / `llama.cpp`）について、**生成速度・出力品質・モデルサイズとメモリ効率・ストリーミング安定性・再現性**を同一基準で比較した結果です。

---

## エグゼクティブサマリー

- **速度・品質・モデルサイズのバランス**: `shelf 3.05bpw`（DFlash2 有効）は実務タスク平均 **`104.66 tok/s`**（`chat` は **`87.33 tok/s`** で全構成中 1 位）と高速エンジン群（`saber` `106.56 tok/s`、`hipfire` `103.88 tok/s`）と同水準の生成速度を示しつつ、テキスト推論の実質サイズは **`3.82 bpw`（11.96 GiB）** と `saber W4A8`（`5.27 bpw` / `16.52 GiB`）より約 28% 軽量です。精度重視の `shelf 4bpw` は BF16 基準で **`KL 0.0212` / `top-1 94.76%`** と全構成中最も高い一致度を達成し、実務タスク平均 **`93.98 tok/s`** を記録しました。
- **KV キャッシュ圧縮によるメモリ削減**: 外部考案の KV キャッシュ圧縮方式 `octave:c5v5` に対応しており（今回比較した他 3 エンジンは未対応）、32k コンテキスト分の KV 容量を **`2.00 GiB → 約 0.63 GiB`**（約 68% 削減）に抑えられます。品質への影響は小さく（`4bpw` で `KL 0.0212 → 0.0239`）、DFlash2 併用時の実務タスク平均は `96.65〜98.53 tok/s` です。
- **安定したストリーミング応答**: 停止対策後の連続 200 リクエスト試験（stdio / HTTP × BF16 / `octave:c5v5` 各 50 リクエスト、全 37,783 更新間隔）で **300 ms 以上の停止 0 件（最大 `115.9 ms`）**、さらに今回の 3 構成追加計測（計 114 試行）でも **300 ms 以上の停止 0 件（最大 `117.57 ms`）** を確認しています。
- **量子化から評価までリポジトリ内で再現可能**: 量子化器・形式検証・速度ベンチマーク・BF16 基準の品質評価ツールをリポジトリに同梱しています。配布済み量子化モデルに依存せず、独自にファインチューニングや LoRA マージを行った BF16 モデルも同一手順で量子化・評価できます。

---

## 主要 4 エンジン 一覧比較

各エンジンの主力となる投機デコード有効構成（`DFlash2` / `DFlash`）の比較です。

| エンジン / 構成 | 位置づけ | 実質サイズ<br>(bpw ↓ / GiB ↓) | 品質<br>(KL ↓ / top-1 ↑) | 実タスク速度<br>(`real-v1` 平均) | 開発 / 対話速度<br>(`code` / `chat`) | 長文読込<br>(`pp2048`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`shelf 4bpw`**<br>(EXL3-INT8 / BF16 KV + DFlash2) | 高品質重視 | 4.68 / 14.66 | **0.0212 / 94.76%** | 93.98 tok/s | 124.38 / 75.26 tok/s | 2,324.6 tok/s |
| **`shelf 3.05bpw`**<br>(EXL3-INT8 / BF16 KV + DFlash2) | 標準バランス | **3.82 / 11.96** | 0.0597 / 91.11% | 104.66 tok/s | 145.37 / **87.33** tok/s | 2,350.8 tok/s |
| **`saber W4A8`**<br>(MACaQ W4A8 / FP8 KV + DFlash2) | 高速・重み大 | 5.27 / 16.52 | 0.0595 / 90.62% | **106.56 tok/s** | 137.72 / 74.83 tok/s | 4,236.5 tok/s\* |
| **`hipfire MQ4-XTS`**<br>(MQ4-XTS / FP8 KV + DFlash) | 高速・省 VRAM | 4.46 / 13.96 | 0.0851 / 88.53% | 103.88 tok/s | **152.29** / 80.51 tok/s | **5,480.9 tok/s** |
| **`llama.cpp UD-Q4_K_S`**<br>(GGUF / FP16 KV + DFlash2) | 高精度・汎用 | 4.55 / 14.25 | 0.0407 / 93.39% | 34.46 tok/s | 53.41 / 42.19 tok/s | 1,438.5 tok/s |

- **実質サイズ（bpw / GiB）**: テキスト推論に使用する重み（未使用の `vision` / `MTP` テンソルを除外）を分母 `26,895,998,464` パラメータで割った 1 パラメータあたりの平均ビット数と合計容量。
- **品質（KL / top-1）**: 元モデル（BF16）の出力分布を基準とした full KL ダイバージェンス（小さいほど近い）と top-1 一致率（高いほど一致）。
- **`real-v1` / `code` / `chat`**: 英語・日本語のコード編集タスク 6 種（`2k` / `8k` / `16k`）の平均生成速度と、汎用ベンチマークの `code` / `chat` 中央値（`tok/s`）。
- **`pp2048`**: 2,048 トークンのプロンプト初回読み込み速度（Prefill）。\*`saber` の `pp2048` は非投機 API の応答時間（TTFT）から算出した近似値（詳細は「トレードオフと留意点」を参照）。
- **起動時 VRAM について**: `shelf` と `saber` は既定では空き VRAM の大半（32 GiB GPU で約 `31.5〜31.7 GiB`）を KV / Prefix キャッシュ用に一括予約するため、上表からは省いています。`shelf` では `--arena-gib` オプションにより、生成速度への影響をほとんど伴わずに起動時 VRAM を調節できます（詳細は「トレードオフと留意点」を参照）。

---

## `shelf` の特徴と実測データ

### 1. 量子化精度とモデルサイズ

- **`shelf 4bpw` は全構成中で最も BF16 に近い品質**: `KL 0.0212` / `top-1 94.76%` を記録しました。2 番手の `llama.cpp UD-Q4_K_S`（`KL 0.0407` / `93.39%`）と比べても KL を約半分に抑えつつ、実タスク平均 `93.98 tok/s` で動作します。
- **`shelf 3.05bpw` は軽量さと品質を両立**: 実質サイズ `3.82 bpw`（`11.96 GiB`）と、`saber W4A8`（`5.27 bpw` / `16.52 GiB`）より約 28% 軽量ながら、`saber` と同等の KL（`0.0597` 対 `0.0595`）および上回る top-1 一致率（`91.11%` 対 `90.62%`）を維持しています。`hipfire MQ4-XTS`（`4.46 bpw` / `KL 0.0851` / `88.53%`）に対しては、モデルサイズ・品質の両面で上回っています。

### 2. 生成速度とストリーミング安定性

- **高速エンジン群と同水準の実用速度**: 同一入力条件での `real-v1` 平均は `shelf 3.05bpw` が **`104.66 tok/s`**（英語 `108.69` / 日本語 `100.64`）となり、`saber`（`106.56 tok/s`）・`hipfire`（`103.88 tok/s`）と同水準、`llama.cpp`（`34.46 tok/s`）の約 3 倍です。
- **汎用タスクでの性能**: `shelf 3.05bpw`（DFlash2）は **`chat 87.33 tok/s`（全構成中 1 位）**、`code 145.37 tok/s`、`json 151.44 tok/s`、`math 160.27 tok/s` を記録しています。
- **量子化ドラフターの品質維持と途切れのない配信**: 量子化版 DFlash2 ドラフター（EXL3-INT8 4bpw）の期待受理長は元 BF16 版と劣化がありません（`4.253` 対 `4.249`）。また、停止対策後の連続 200 リクエスト試験（全 37,783 更新間隔）で **300 ms 以上の停止 0 件（最大 `115.9 ms`）**、今回の追加 3 構成（`4bpw BF16` / `4bpw octave:c5v5` / `3.05bpw octave:c5v5`、計 114 試行）でも **300 ms 以上の停止 0 件（最大 `117.57 ms`）** を確認しています。

### 3. KV キャッシュ圧縮（`octave:c5v5`）

外部考案の KV キャッシュ圧縮方式 **`octave:c5v5`** に対応しており（今回比較した他 3 エンジンは未対応）、32k トークン分の常駐 KV 容量を **`2.00 GiB → 約 0.63 GiB`**（約 68% 削減）に圧縮できます。なお現行版では旧 `octave` を廃止して FP16 WMMA + `Sink-16` の **`rotg4`**（`rotg4:k4v4` / `rotg4:k5v4`）へ統一しています（比較と現行性能は [kv-rotg4.md](kv-rotg4.md) を参照）。

| `shelf` 構成（KV 方式） | 32k KV 容量 | 品質（KL ↓ / top-1 ↑） | 基礎速度 `pp2048` / `tg ctx2048` | DFlash2 `real-v1` 平均 | DFlash2 `code` / `chat` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `4bpw`（BF16） | 2.00 GiB | 0.0212 / 94.76% | 2,324.6 / 31.78 tok/s | 93.98 tok/s | 124.38 / 75.26 tok/s |
| `4bpw`（`octave:c5v5`） | **約 0.63 GiB** | 0.0239 / 94.19% | 2,305.6 / 31.57 tok/s | 96.65 tok/s | 134.24 / 86.27 tok/s |
| `3.05bpw`（BF16） | 2.00 GiB | 0.0597 / 91.11% | 2,350.8 / 35.18 tok/s | 104.66 tok/s | 145.37 / 87.33 tok/s |
| `3.05bpw`（`octave:c5v5`） | **約 0.63 GiB** | 0.0636 / 90.43% | 2,316.9 / 34.93 tok/s | 98.53 tok/s | 145.70 / 76.08 tok/s |

品質変化は小さく（`4bpw + octave:c5v5` でも `KL 0.0239` / `94.19%` と他エンジンより高精度）、非投機の基礎速度への影響も約 1% 前後にとどまります。DFlash2 有効時の `real-v1` 平均は BF16 KV に対して `4bpw` で +2.8%、`3.05bpw` で -5.9% となっており、生成内容や受理率によって変動します。

### 4. 量子化・検証・ベンチマークの再現性

推論ランタイムに加え、変換・検証・計測ツールがリポジトリ内に統合されています。

- **量子化と形式検証**: [../user/quantize.md](../user/quantize.md)（`tools/quantize/shelf_quantize.py`・`validate_exl3.py`）により、外部の配布モデルを待たずに、独自にファインチューニングや LoRA マージを行った BF16 モデルも同一手順で量子化・検証できます。
- **速度ベンチマーク**: [../user/bench.md](../user/bench.md) および [methodology.md](methodology.md)（`shelf-bench`・`tools/bench/shelf_bench_suite.py`）で基礎速度から実務タスクまで再現計測できます。
- **品質評価**: [quality-bf16/README.md](quality-bf16/README.md) および [../user/quantize.md](../user/quantize.md) の手順に従い、元 BF16 モデル基準の full KL・top-1 一致率を同じ基準で検証できます。

---

## 用途別の構成選定

| 重視する要件 | 候補となる構成 | 選定の根拠 |
| --- | --- | --- |
| **速度・品質・軽さのバランス**<br>対話・コーディング支援・一般業務 | **`shelf 3.05bpw`**<br>(DFlash2) | 最小クラスの実質サイズ（`3.82 bpw`）と実用的な品質（`KL 0.0597` / `91.11%`）を保ちつつ、`real-v1` `104.66 tok/s`・`chat` `87.33 tok/s`（1 位）を達成。 |
| **BF16 に最も近い出力品質**<br>精度検証・専門文書・コード品質重視 | **`shelf 4bpw`**<br>(DFlash2) | 全構成中で最も低い KL（`0.0212`）と高い top-1（`94.76%`）を維持しながら `93.98 tok/s` を記録。`octave:c5v5` 併用時も `KL 0.0239`・`96.65 tok/s`。 |
| **独自モデル・LoRA の量子化と検証**<br>配布モデルに依存せず再現検証したい | **`shelf`**<br>(`4bpw` / `3.05bpw`) | 量子化器・形式検証・ベンチマーク・BF16 基準品質評価が同一リポジトリに統合済み。 |
| **長文入力の初回応答（TTFT）最優先**<br>大量文書の一括要約・Prefill 重視 | **`hipfire MQ4-XTS`**<br>または **`saber W4A8`** | `pp2048` が `4,236.5〜5,480.9 tok/s` と高速。`hipfire` は省 VRAM だが品質差（`KL 0.0851`）に留意、`saber` は重みサイズ（`5.27 bpw`）が大きい点に留意。 |
| **他プロセスとの GPU 共有・省 VRAM**<br>推論以外の用途と VRAM を分けたい | **`hipfire MQ4-XTS`**<br>または **`shelf`（`--arena-gib` 指定）** | `hipfire` は既定で必要分のみ確保（32k 起動時約 `16.88 GiB`）。`shelf` も `--arena-gib` で生成速度をほとんど変えずに確保量の上限・空き枠を指定可能。 |

---

## トレードオフと留意点

- **Prefill 速度（`pp2048`）の差**: `shelf` の `pp2048` は `2,305.6〜2,350.8 tok/s` であり、`saber`（`4,236.5 tok/s`）・`hipfire`（`5,480.9 tok/s`）の約半分です（`llama.cpp` `1,438.5 tok/s` の約 1.6 倍）。長文プロンプトを毎回新規入力するワークロードでは初回応答時間に差が出ます。
- **KV キャッシュ圧縮の出自**: `octave:c5v5` は外部で考案された KV キャッシュ圧縮方式を `shelf` に実装したものです。
- **既定の起動時 VRAM 一括予約と調整**: `shelf` と `saber` は既定では起動時に空き VRAM の大半（32 GiB GPU で約 `31.5〜31.7 GiB`）を一括予約し、余剰領域をすべて KV / Prefix キャッシュへ割り当てます（一方、`hipfire` は 32k 起動時で約 `16.88 GiB`、`llama.cpp` は約 `19.00 GiB` と必要分のみ確保します）。他プロセスと GPU を共有する場合、`shelf` では `--arena-gib N`（使用上限の目安）または `--arena-gib -N`（他プロセス用に残す空き VRAM の目安）により、生成速度をほとんど変えずに起動時 VRAM を調整できます（減らした分は KV / Prefix キャッシュの余裕容量のみが縮小します）。
- **エンジン間の量子化方式・KV 型の違い**: 各エンジンは異なる量子化形式と既定 KV キャッシュ型を採用しています（`shelf`: EXL3-INT8 + BF16 / `octave:c5v5` KV、`saber`: MACaQ W4A8 + FP8 KV、`hipfire`: MQ4-XTS + FP8 KV、`llama.cpp`: UD-Q4_K_S + FP16 KV）。本レポートは各エンジンの代表的な実用構成どうしの比較です。
- **`saber` の `pp2048` 計測方法**: `saber` では W4A8 パック重みに対する step-capture 計測が利用できなかったため、非投機 API 応答の初回応答時間（TTFT）から算出した近似値を掲載しています（合成 `ctx2048` の decode も出力トークン数が 3 トークンにとどまったため不採用としています）。
- **`shelf 3.05bpw BF16` の計測リビジョン**: 比較表の `shelf 3.05bpw BF16`（DFlash2）速度はストリーミング停止対策前（`9c7be540`）の計測値であり、当時 1 秒以上の停止が発生した 1 試行を除外した正常 38 試行の集計値です。停止対策後（`b9002443`）の連続 200 リクエスト試験および他 3 構成の計 114 試行では、300 ms 以上の停止は 0 件です。

---

## 計測環境・対象構成

### 共通環境

| 項目 | 条件 |
| --- | --- |
| 計測日 | 2026-11-23 |
| GPU | AMD Radeon AI PRO R9700（単体・TP=1） |
| ツールチェーン | ROCm 10.2（`gfx1201`・Release ビルド） |
| 実行条件 | 同時実行数 1、最大コンテキスト長 32,768 |
| 品質評価基準 | 元モデル（`Qwen3.8-27B` BF16）に対する full KL ダイバージェンスおよび top-1 一致率 |

### 比較対象エンジン・リビジョン・モデル

| エンジン | リポジトリ / リビジョン | 対象モデル（Target） | 投機ドラフター（Drafter） |
| --- | --- | --- | --- |
| `shelf` | 本リポジトリ<br>`9c7be540`（`3.05bpw BF16` DFlash2 速度）<br>`b9002443`（`4bpw BF16`・`4bpw octave:c5v5`・`3.05bpw octave:c5v5` 速度およびストリーミング安定性）<br>`dffb8851`（基礎速度 `pp2048` / `tg`） | `EXL3-INT8 (mul24)` 4bpw / 3.05bpw | `DFlash2 EXL3-INT8 (mul24)` 4bpw |
| `saber-engine` | `GGZ14/saber-engine` @ `e43b8877` | `Launch80/Qwen3.8-27B-MACaQ-W4A8-SABER` | `Launch80/Qwen3.8-27B-DFlash2-Drafter-W4A8-SABER` |
| `hipfire` | `warpfront/hipfire` @ `d435a753` | `hipfire-models/qwen3.8-27b` (`qwen3.8-27b.mq4-xts`) | `hipfire-models/qwen3.8-27b` (`qwen38-27b-dflash-mq4.hfq`) |
| `llama.cpp` | `ggml-org/llama.cpp` @ `8d60873d` | `unsloth/Qwen3.8-27B-GGUF` (`UD-Q4_K_S`) | `Akicou/Qwen3.8-27B-DFlash2-GGUF` (`Q4_K_M`) |

### 再現用ドキュメント・ツール

- 量子化・形式検証: [../user/quantize.md](../user/quantize.md)（`tools/quantize/shelf_quantize.py`・`validate_exl3.py`）
- 速度ベンチマーク・測定手順: [../user/bench.md](../user/bench.md) / [methodology.md](methodology.md)（`shelf-bench`・`tools/bench/shelf_bench_suite.py`）
- 品質評価（BF16 基準 full KL / top-1）: [quality-bf16/README.md](quality-bf16/README.md) / [../user/quantize.md](../user/quantize.md)
