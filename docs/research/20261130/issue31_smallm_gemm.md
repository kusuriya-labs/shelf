# rows 8〜64 の BF16 / FP8 small-M GEMM 効率化

実験 ID: `SMALLM-BF16-2`（Issue #31）

[20261116/bf16_small_rows.md](../20261116/bf16_small_rows.md) は block-per-output-row の
`SmallRows` と M=9..16 の WMMA 切替を試し、非投機 decode が横ばいだったため production
selector へ接続しなかった。この実験は対象を **DFlash2 の verify / drafter と multi-request
serving が踏む rows 17〜128** に絞り、BF16 の WMMA small-M kernel `WmmaSmallM` を追加して
selector へ接続した記録である。FP8 は DRAM 起点で測り直し、改善余地を判定した。

## 1. 結論

| 項目 | 判定 | 根拠 |
| --- | --- | --- |
| BF16 `WmmaSmallM`（rows 17〜128、K が 64 の倍数） | **ACCEPT** | 単体 rows 24〜64 で geomean 1.90 倍（56 セル全勝）、rows 72〜112 で 2.4〜8.1 倍、DFlash2 serving の aggregate tok/s が c=4/8/16 で +11.1% / +15.7% / +6.6% |
| BF16 rows ≤16 | 変更なし | `ExactRows` は M=8 で DRAM 床の 1.04 倍。batch 不変順序の契約を保つ |
| BF16 out 257〜512 の chunked `ExactRows`（rows 17〜64） | 変更なし | rows 1 と byte 一致する順序を保つ（selector で `WmmaSmallM` から除外） |
| BF16 rows ≥128 の hipBLASLt | 変更なし | rows 128 は hipBLASLt が `WmmaSmallM` と同等以上（0.8〜1.06 倍） |
| FP8 | **DEFER** | DRAM 起点では床の 1.05〜1.3 倍で rows に対して平坦。例外は `17408:5120`・`12288:5120` の rows ≥48 のみ（第 7 節） |

## 2. 計測方法の修正

[bench `gemm`] の既定は、同じ重みを連続して起動する。重みが 64 MiB の L3 に収まる形状は
DRAM ではなく L3 から読むため、production（層ごとに別の重みを読む）の rows 依存を過小評価する。
`shelf-bench gemm --cold` を追加し、重みを 256 MiB 以上になる枚数だけ複製して起動ごとに
巡回させる。以降の表は断りがない限り `--cold` で測った p50 である。FP8 の `--cold` は
実際の重みバイト数（`n_tiled × k_padded`）で複製枚数を決める。

DRAM 床は 636 GB/s（[AGENTS.md](../../../AGENTS.md)）で重みを 1 回読む時間とする。

## 3. 現行 kernel のギャップ（変更前）

`shelf-bench gemm --dtype bf16 --cold`、R9700、p50 µs。rows 17 以上は `Wmma`
（1 wave / block、K を順に回す）が選ばれていた。

| shape | 床 | rows 16 | rows 24 | rows 32 | rows 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17408:5120 | 280 | 366 | 1066 | 1110 | 1942 |
| 5120:17408 | 280 | 367 | 310 | 319 | 661 |
| 5120:5120 | 82 | 119 | 115 | 114 | 188 |
| 4096:5120 | 66 | 99 | 101 | 95 | 142 |
| 1024:5120 | 17 | 34 | 79 | 79 | 71 |
| 248320:5120（lm_head） | 4000 | 5723 | 10130 | 10243 | 18589 |

rows 17 以上で床の 1.4〜7 倍まで落ちる。rows ≤16 の `ExactRows` は M=8 で
17408:5120 が 291 µs（床の 1.04 倍）で、改善余地は小さい。

DFlash2 では drafter（BF16）の gate / up / down / fc と target の BF16 lm_head が rows
`8 × 同時要求数` で呼ばれるため、c≥3（rows 24 以上）でこの崖に入る。drafter の 1 forward は
c=3 / c=4 で 19.3 / 20.8 ms で、rows 8 の 9.2 ms の 2 倍以上だった。

FP8 の DRAM 起点の値は第 7 節にまとめる。

## 4. 設計: `WmmaSmallM`

`src/shelf/kernels/optimized/linear/bf16.hip` の `gemm_bf16_wmma_smallm_kernel<MT, OT, KW, KP>`。

- WMMA `f32_16x16x16_bf16`。A = 重み（16 出力）、B = 活性（16 token）。
- **K 順列の自由度を使う。** 1 回の WMMA は 16 個の K を縮約するが、どの K を A / B に
  割り当てるかは A と B で揃っていれば任意である。lane の half `h` が 8 BF16（16 byte）を
  連続に読み、64 K を 4 回の WMMA で消化する。各 lane は重み・活性ともに 16 byte の load を
  4 本ずつ発行する。従来の kernel は重み・活性それぞれ 8 byte の load を k tile ごとに 2 本ずつ発行していた。
- 1 block = `KW` wave。K の 64 要素 chunk を `KP`（論理分割数）個の連続区間に分け、区間 `q` は
  wave `q mod KW`、ラウンド `q / KW` が担う。各区間の F32 accumulator を LDS に書き、区間番号の
  昇順に足す。`KP` は out_features だけで決まり rows と K に依存しない。`KW < KP` のときも
  部分和の区切りと加算順は `KW = KP` と同一なので、縮約順は rows に依存しない（第 10 節）。
- 1 wave が `OT` 個の 16 出力 tile と `MT` 個の 16 token tile を持つ。`OT > 1` は活性
  fragment を出力 tile 間で共有し、活性の L2 トラフィックを減らす。
- rows の端と out の端は pointer を最終行へ clamp し、store で mask する。
- 前提は K が 64 の倍数、weight と input が 16 byte 整列、input stride が 8 の倍数。
  満たさないときは selector が従来経路を返し、launcher は `hipErrorNotSupported` を返す。
- LDS は `KW × OT × MT ≤ 32` KiB。`MT > 4` では `OT = 1` のみ。VGPR は Round 1 の最大 240 から
  Round 2 で最大 251 になった。spill と private segment はいずれも 0（第 6 節・第 10.2 節）。

### 4.1 選択規則

`bf16_smallm_config(rows, out_features)`（`config.h`）。

| 条件 | `OT` | `KW` | `KP` |
| --- | ---: | ---: | ---: |
| rows ≤64 かつ out ≤2048 | 1 | 8 | 8 |
| rows ≤64 かつ 2048 < out < 8192 | 1 | 4 | 4 |
| rows ≤64 かつ out ≥8192 | 2 | 4 | 4 |
| rows 65〜128 かつ out ≤2048 | 1 | 4 | 8 |
| rows 65〜128 かつ out > 2048 | 1 | 4 | 4 |

掃引（`--impl smallm --bf16-ot {1,2,4} --split {1,2,4,8}`、rows 16〜64、34 shape）の要点:

- out ≤2048 は `KW=8` が最良（2048:2048 で `KW=8` 19 µs、`KW=4` 30 µs）。
- 2048 より広い shape は `KW=4`。`KW=2` は 3〜20% 遅く、`KW=8` は rows 64 で並ぶか遅い。
- `OT=2` は out ≥8192 で `OT=1` より 2〜3% 速い。`OT=4` は rows 64 で VGPR が増えて遅い。

### 4.2 selector

`select_bf16_gemm_config` は、rows 17〜128 で上の前提を満たせば `WmmaSmallM` を返す。
次は変えない。

- rows 1〜16 は `ExactRows` / `ExactRowsDot2` のまま。
- `allow_exact_rows` かつ out 257〜512 の rows 17〜64（chunked `ExactRows`）は
  `WmmaSmallM` にしない。この経路は rows 1 と byte 一致する。
- rows ≥129 は `WmmaWide`。target の BF16 linear は rows ≥128 で hipBLASLt を使う。
- `proposal_shard` の BF16 lm_head は rows >16 のとき `WmmaSmallM` を選ぶ
  （以前は固定で `Wmma`）。

`PhysicalBf16Variant::WmmaSmallM` を追加し、physical dispatch が grid と workgroup を計算する。

## 5. 実測

### 5.1 ミクロ: 5 ペア交互 AB/BA

R9700（`ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`）、`--cold`、p50。A は変更前の経路
（rows 17〜64 は `--impl wmma`、out ≤256 は `--impl splitk`、rows 65〜127 は `--impl wide`、
rows 128 は `--impl lt`）、B は新 selector。ペア奇数は A→B、偶数は B→A。
表は 5 ペアの中央値と A/B の比。すべてのセルで 5 ペアとも B が速かった（rows 128 を除く）。

rows 24〜64（56 セル、geomean **1.90 倍**）の代表:

| shape | rows 24 | rows 32 | rows 48 | rows 64 |
| --- | --- | --- | --- | --- |
| 17408:5120 | 1086 → 297（3.66x） | 1106 → 299（3.70x） | 1413 → 301（4.69x） | 1956 → 305（6.41x） |
| 5120:17408 | 330 → 294（1.12x） | 335 → 296（1.13x） | 480 → 300（1.60x） | 669 → 307（2.18x） |
| 5120:5120 | 121 → 96（1.26x） | 123 → 91（1.35x） | 152 → 92（1.65x） | 190 → 95（2.00x） |
| 6144:5120 | 144 → 109（1.32x） | 153 → 109（1.41x） | 201 → 112（1.80x） | 234 → 118（1.99x） |
| 4096:5120 | 104 → 74（1.40x） | 105 → 74（1.41x） | 117 → 76（1.54x） | 157 → 80（1.96x） |
| 5120:25600 | 471 → 429（1.10x） | 473 → 428（1.11x） | 715 → 433（1.65x） | 999 → 437（2.29x） |
| 7680:2560 | 122 → 72（1.68x） | 125 → 73（1.71x） | 164 → 73（2.27x） | 195 → 74（2.65x） |
| 1024:5120 | 80 → 23（3.52x） | 81 → 23（3.53x） | 80 → 24（3.29x） | 81 → 26（3.16x） |
| 48:5120 | 15.4 → 8.1（1.89x） | 14.8 → 8.1（1.83x） | 13.5 → 8.8（1.52x） | 13.5 → 10.2（1.33x） |
| 248320:5120（lm_head） | 10185 → 4121（2.47x） | 10319 → 4150（2.49x） | 14440 → 4188（3.45x） | 18599 → 4223（4.40x） |

単位は µs（A → B）。rows 64 の B は 17408:5120 が床 280 µs の 1.09 倍、lm_head が床 4000 µs の
1.06 倍、5120:5120 が床 82 µs の 1.16 倍に入る。

rows 72 / 96 / 112（旧 `WmmaWide`）は 2.4〜8.1 倍（geomean 全体 2.65 倍、40 セル中 rows 128
を除く 30 セルで全ペア勝ち）。例: 17408:5120 rows 112 は 1377 → 344 µs（4.01x）、lm_head
rows 96 は 14399 → 4538 µs（3.17x）。

rows 128 は production が hipBLASLt を使う。`WmmaSmallM` は 17408:5120 で 0.99x、
5120:17408 で 1.02x、5120:25600 で 1.06x、それ以外は 0.80〜0.98x だった。hipBLASLt の
経路は変えない。`WmmaSmallM` は hipBLASLt を通らない drafter の rows 128
（c=16）だけに効く（旧 `WmmaWide` の 1578 µs → 367 µs、17408:5120）。

### 5.2 E2E: DFlash2 batched verify（`test_dflash2_batch_perf`）

target `Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`、drafter `Qwen3.8-27B-DFlash2`、合成 prompt 64 token、
128 token 生成、10 run（AB/BA を 5 ペア）の中央値。A は `origin/main`、B は本変更。

| 同時要求数 | rows | draft ms/round（A → B） | round ms（A → B） | tok/s（A → B） |
| ---: | ---: | --- | --- | --- |
| 1 | 8 | 9.15 → 12.14（外れ値を含む） | 49.3 → 54.1 | 63.4 → 62.7 |
| 2 | 16 | 9.24 → 9.23 | 48.7 → 48.8 | 124.5 → 134.1 |
| 3 | 24 | 19.29 → 9.22 | 75.3 → 65.6 | 137.2 → 140.8 |
| 4 | 32 | 20.77 → 9.71 | 82.0 → 71.2 | 164.8 → 169.7 |

rows 24 / 32 の drafter forward は半減する。rows 8 / 16 は kernel が同じで、n=1 の draft ms の
差は run 間のばらつき（原因は未特定、process 先頭の測定が大きく動く）で、`verify ms/round` は
A 38.0 と B 37.8 で一致する。
合成 prompt は生成が不安定で受理長が run ごとに動く（mean accepted は A 8.21 / B 7.03 ほか）ため、
tok/s の差は round 時間の短縮より小さく出る。

### 5.3 E2E: shelf-server + DFlash2（実 prompt、同時 4 / 8 / 16）

`shelf-server --dflash2-model-dir Qwen3.8-27B-DFlash2 --dflash2-drafts 7
--max-concurrent-requests 16 --prefix-cache 0 --max-seq-len 4096`、target は
`Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`、R9700 1 枚。client は
`tools/bench/shelf_bench_suite.py track-d --mode decode --max-tokens 1024 --temperature 0
--concurrency 4,8,16 --requests 16`。server を 10 回（AB/BA 5 ペア）起動した中央値。

| 同時数 | aggregate tok/s（A → B） | 比 | 要求別 decode 中央値 tok/s | 受理率 | 完了率 |
| ---: | --- | ---: | --- | --- | ---: |
| 4 | 182.7 → 202.9 | **1.111x** | 47.8 → 53.3 | 0.441 → 0.442 | 1.0 |
| 8 | 229.1 → 265.0 | **1.157x** | 29.8 → 34.7 | 0.441 → 0.442 | 1.0 |
| 16 | 209.9 → 223.7 | **1.066x** | 17.9 → 19.6 | 0.441 → 0.442 | 1.0 |

5 ペアのペア内比は c=4 が 1.108〜1.112、c=8 が 1.156〜1.158、c=16 が 1.065〜1.067 で、
すべて B が速い。受理率と verify 行数 / token は同じで、増分は drafter forward と lm_head の短縮による。

## 6. 検証

- Class 0（`cpu`）: Release build、`ctest -L '^cpu$'` が 162 件 PASS。
- `tools/check_kernel_spills.py` PASS。`WmmaSmallM` 全 instantiation は spill 0 / private 0、
  VGPR 48〜240、LDS 最大 32 KiB。**このスクリプトは host 側 assembly を読んでいて kernel を
  1 つも検査しておらず、契約が空振りで PASS していた。** `--offload-device-only` を付けて
  device の assembly を読むよう直し、`WmmaSmallM` を契約対象に加えた。直したあとも
  FP8 / MXFP4 / `WmmaSmallM` は契約を満たす。
- Class 1（`shared`）: `test_gemm_bf16_smallm`（新規）、`test_gemm_bf16_wmma`、
  `test_gemm_bf16_exact_rows`、`test_gemm_bf16_verify_exact`、`test_gemm_bf16_correctness`、
  `test_qwen35_linear_selector`、`test_dflash2_bf16_geometry`、`test_dflash2_proposal_shard`、
  `test_gemm_fp8_optimized` が PASS。
  `test_gemm_bf16_smallm` の内容: rows 1,7,8,9,15,16,17,18,24,31,32,33,47,48,49,63,64 と
  65,72,80,96,111,112,127,128 の精度（F32 / BF16 出力、out 12〜4100 の非 16 倍数、
  K 64〜5120、in stride > K、out stride > N）、(OT, KW) の全 LDS 許容組合せ、行数不変性
  （同じ行の出力が rows 17〜127 で byte 一致）、未対応条件（rows 129、K が 64 の倍数でない、
  stride が 8 の倍数でない、不正な `OT` / `KW`、LDS 超過）が `hipErrorNotSupported`。
- 実モデル品質（`shelf-bench quality`、context 128 / positions 128、corpus は gsm8k・humaneval）。
  baseline は `origin/main`、candidate は本変更、`--prefill-chunk 64` と `100` で rows 64 / 100 の
  prefill を通す。ノイズ床は baseline 同士で chunk だけを変えた比較（`4096` 対 `64`）で測った。

  | model | 比較 | KL mean | top-1 一致 | max abs delta |
  | --- | --- | ---: | ---: | ---: |
  | Qwen3.5-9B-BF16 | 本変更 対 baseline（gsm8k、chunk 64 / 100） | 3.0e-4 / 2.2e-4 | 1.000 / 1.000 | 0.51 / 0.54 |
  | Qwen3.5-9B-BF16 | 本変更 対 baseline（humaneval、chunk 64 / 100） | 2.8e-4 / 2.7e-4 | 1.000 / 0.984 | 0.39 / 0.46 |
  | Qwen3.5-9B-BF16 | ノイズ床（chunk 4096 対 64、gsm8k / humaneval） | 2.0e-4 / 3.7e-4 | 1.000 / 1.000 | 0.55 / 0.42 |
  | Qwen3.8-27B-FP8 | 本変更 対 baseline（gsm8k、chunk 64 / 100） | 0.021 / 0.040 | 0.953 / 0.945 | 7.1 / 10.3 |
  | Qwen3.8-27B-FP8 | 本変更 対 baseline（humaneval、chunk 64 / 100） | 0.013 / 0.009 | 0.992 / 0.969 | 3.2 / 3.5 |
  | Qwen3.8-27B-FP8 | ノイズ床（chunk 100 / 4096 対 64、gsm8k） | 0.034 / 0.044 | 0.945 / 0.930 | 8.8 / 8.5 |

  純 BF16 では本変更の差がノイズ床と同じ桁に収まる。FP8 は活性の FP8 量子化で丸めの境界が
  動くため、baseline 同士でも KL 0.03〜0.04、max abs delta 約 9 の差が出る。本変更の差はその範囲内で、
  PPL の符号は 2 corpus で揃わない（gsm8k chunk 100 は -3.2%、humaneval は -1.0% / -0.6%、
  gsm8k chunk 64 は +0.7%）ため改善とは結論しない。
- `test_dflash2_bf16_geometry` と `test_dflash2_proposal_shard` が PASS（drafter と lm_head shard の
  幾何）。

## 7. FP8 の判定

`shelf-bench gemm --dtype fp8 --cold`、p50 µs、現行 selector、floor は 636 GB/s での重み 1 回読み。

| shape | 床 | rows 8 | rows 16 | rows 32 | rows 48 | rows 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17408:5120 | 140 | 150 | 152 | 154 | 184 | 188 |
| 5120:17408 | 140 | 146 | 147 | 150 | 152 | 158 |
| 12288:5120 | 99 | 106 | 106 | 111 | 116 | 117 |
| 10240:5120 | 82 | 89 | 90 | 93 | 99 | 99 |
| 6144:5120 | 49 | 56 | 56 | 57 | 59 | 60 |
| 5120:5120 | 41 | 52 | 47 | 49 | 49 | 52 |
| 4096:5120 | 33 | 39 | 39 | 40 | 41 | 41 |
| 1024:5120 | 8 | 16 | 14 | 14 | 15 | 15 |

- 大半は床の 1.05〜1.3 倍で、rows 8 から 64 までほぼ平坦。DFlash2 verify の rows 増加に対して
  FP8 GEMM は時間を増やさず、BF16 のような崖がない。
- 差が残るのは `17408:5120` の rows ≥48（床の 1.31 倍）と `12288:5120` の rows ≥48
  （1.18 倍）。`rowblock1 / 2 / 4` を `--cold` で比べると、rows 48〜64 の最良は `RowBlock4`
  （17408:5120 で 184〜187 µs）で、現行 selector が既に最良である。これ以上は新しい
  kernel（重み fragment の再利用と WMMA の発行数の両立）が要る。
- `1024:5120` は launch と縮約が支配する帯で、床 8 µs に対して 14〜16 µs。
- 判定: FP8 は **DEFER**。`17408:5120` rows ≥48 の差は、gate / up の 2 本 × 64 層 × 約 40 µs の
  見積もりで 1 verify round あたり約 5 ms（rows 48〜64 のとき）だが、新 kernel の設計に見合う根拠が
  この実験では得られなかった。

## 8. 残課題

1. FP8 `17408:5120` と `12288:5120` の rows ≥48（上記）。
2. drafter の rows 9〜16（c=2）。`--cold` の rows 16 は `ExactRows`（dot2 なし）366 µs、
   `WmmaSmallM`（MT=1、`OT=1`、`KW=8`）292 µs で、17408:5120 では約 20% 短い。`ExactRowsDot2` は
   未計測で、drafter だけ `allow_exact_rows=false` を渡す selector の契約変更も要る。
   rows 8 は `ExactRows` が床の 1.04 倍で対象外。
3. `WmmaSmallM` の rows 128 を hipBLASLt と比べた結果は 0.8〜1.06 倍で、hipBLASLt の
   しきい値は変えていない。しきい値の見直しは `kLtMinRows` と graph capture への影響を
   別途確認してからにする。
4. rows 17〜64 の out 257〜512（chunked `ExactRows`）は rows 1 と byte 一致する順序を持つ。
   この契約を外してよい用途（router など）が確認できれば `WmmaSmallM` へ移せる
   （512:2560 rows 64 で 47.8 → 10.0 µs）。

## 9. 再現

```sh
export ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55

./build/shelf-bench gemm --dtype bf16 --cold \
  --shapes 17408:5120,5120:17408,5120:5120,4096:5120,1024:5120,248320:5120 \
  --rows 24,32,48,64 --warmup 10 --samples 6 --launches 6 --device 0

./build/shelf-bench gemm --dtype bf16 --cold --impl wmma \
  --shapes 17408:5120,5120:5120 --rows 32,64 --device 0

./build/shelf-bench gemm --dtype bf16 --cold --impl smallm --bf16-ot 1 --split 4 \
  --shapes 17408:5120 --rows 72,96,112,128 --device 0

./build/shelf-bench gemm --dtype bf16 --cold --impl lt \
  --shapes 17408:5120 --rows 128 --device 0

./build/shelf-bench gemm --dtype fp8 --cold \
  --shapes 17408:5120,5120:5120 --rows 8,16,32,64 --device 0

./build/tests/test_gemm_bf16_smallm
python3 tools/check_kernel_spills.py --build-dir build

SHELF_MODEL_DIR_DFLASH2=models/Qwen3.8-27B-DFlash2 \
SHELF_MODEL_DIR_DFLASH2_TARGET=models/Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52 \
./build/tests/test_dflash2_batch_perf
```

## 10. Round 2: 行数に依存しない縮約順（Verifier 差し戻し対応）

### 10.1 差し戻し内容と原因

Verifier（`run-20261130T173503Z-38dfb236`）は `N=1024, K=2560` で rows 64 → 65 を実行し、共通する
先頭 64 行が F32 で 51,208 / 65,536、BF16 で 10 個ビット不一致になることを示した。原因は
`bf16_smallm_config` が narrow 出力で rows ≤64 のとき `KW=8`、rows 65〜128 のとき `KW=4` を返し、
K の部分和の区切りが rows で変わることだった。既存の行数不変性テストは `KW` を固定していたので
検出できなかった。

### 10.2 修正

- `Bf16GemmConfig` に論理 K 分割数 `k_parts` を追加した。`bf16_smallm_config` は `k_parts` を
  out_features だけで決め（out ≤2048 は 8、それ以外は 4）、物理 wave 数 `k_waves` だけを rows の
  LDS 上限（`KW × OT × MT ≤ 32`）に合わせて選ぶ。
- kernel は `KP / KW` ラウンドで区間を処理する。ラウンド `r` の wave `w` が区間 `r × KW + w` の
  accumulator を作り LDS に書き、担当 tile の owner wave が区間番号の昇順に running sum へ足す。
  区間境界は `chunks × q / KP`、加算は 0 から区間 0, 1, …, KP-1 の順で、`KW = KP` の従来
  kernel と同じ演算列になる。LDS は `KW` 枠のまま増えない。
- ラウンド loop は `#pragma unroll 1`。unroll すると rows 128 の narrow 出力（8 row tile）で
  p50 が 2 倍（`1024:2560` 16.8 → 32.7 µs）になったため止めた。
- launcher は `k_waves == k_parts` の 4 通りと `(4, 8)` だけを受け付け、それ以外は
  `hipErrorNotSupported`。`k_parts == 0` も同様。
- ISA 契約: `check_kernel_spills.py` は small-M 67 kernel（従来 53）で VGPR 最大 251、LDS 最大
  32 KiB、VGPR / SGPR spill と private segment は全て 0。

### 10.3 回帰テスト

- `test_gemm_bf16_smallm`: 本番 `select_bf16_gemm_config` を通し、rows 17〜127 の全行数で
  先頭 rows 行を rows 128 の出力と F32 / BF16 双方でビット比較する。rows 64 / 65 を含み、
  rows 128 経由の比較は任意の `(M1, M2)` の先頭 `min(M1, M2)` 行の一致を含意する。
  形状は `1024:2560`、`1024:5120`、`48:5120`、`2560:5120`、`4096:5120`、`5120:6144`、
  `8192:4096`、`12288:5120`。**F32 / BF16 とも不一致 0 件**（126/126 PASS）。
- `test_qwen35_linear_selector`: rows 17〜128 の全行で `k_parts` が rows に依存せず、
  `k_parts` が `k_waves` の倍数であることを 6 shape で確認する。rows 65 narrow は
  `OT=1, KW=4, KP=8`。

### 10.4 再計測

`shelf-bench gemm --dtype bf16 --cold --warmup 10 --samples 6 --launches 6 --device 0`。A は Round 1
（`2300eeea`）、B は本修正。AB/BA 交互 5 ペア。表は各側 p50 の中央値と A/B の中央値（1 より大きいほど B が速い）。

| shape | rows | A p50 (µs) | B p50 (µs) | A/B | B が同等以上（≥0.99）のペア |
| --- | ---: | ---: | ---: | ---: | --- |
| 1024:2560 | 32 | 14.14 | 14.08 | 1.004 | 5/5 |
| 1024:2560 | 64 | 15.20 | 15.22 | 0.997 | 5/5 |
| 1024:2560 | 65 | 15.11 | 16.92 | 0.893 | 0/5 |
| 1024:2560 | 96 | 15.48 | 17.08 | 0.903 | 0/5 |
| 1024:2560 | 128 | 16.83 | 17.99 | 0.930 | 0/5 |
| 1024:5120 | 32 | 22.80 | 22.77 | 1.003 | 5/5 |
| 1024:5120 | 64 | 25.61 | 25.46 | 1.003 | 5/5 |
| 1024:5120 | 65 | 24.71 | 24.92 | 0.994 | 4/5 |
| 1024:5120 | 128 | 28.92 | 29.73 | 0.977 | 0/5 |
| 5120:5120 | 32 | 91.38 | 91.44 | 1.000 | 5/5 |
| 5120:5120 | 64 | 98.47 | 98.58 | 1.001 | 5/5 |
| 5120:5120 | 128 | 115.69 | 115.77 | 0.999 | 5/5 |
| 17408:5120 | 32 | 299.06 | 299.11 | 0.999 | 5/5 |
| 17408:5120 | 64 | 305.16 | 304.93 | 1.001 | 5/5 |
| 17408:5120 | 128 | 361.08 | 360.73 | 1.001 | 5/5 |
| 5120:17408 | 32 | 295.92 | 295.26 | 1.002 | 5/5 |
| 5120:17408 | 64 | 308.73 | 311.16 | 0.993 | 3/5 |
| 5120:17408 | 128 | 363.49 | 366.76 | 0.989 | 2/5 |

測定した 6 shape × rows 17 / 32 / 64 / 65 / 96 / 128 の 36 セル（上の表は抜粋）で、退行は narrow 出力（out ≤2048）の rows 65〜128 だけだった。この帯は 8 分割の縮約順を
rows 17〜64 と揃えるため 4 wave が 2 ラウンドで処理する代償で、`1024:2560` で +1.8 µs
（約 10%）、`1024:5120` で +0.2〜0.8 µs。Round 1 の第 5.1 節で `main` の WmmaWide は `1024:5120` rows 65〜127 を 80〜81 µs で実行しており、
本修正の 24.9〜27.0 µs でも改善は維持される。rows 17〜64 の narrow 出力は `KW = KP = 8` で
Round 1 と同じ演算列、同じ速度。wide 出力は `KW = KP = 4` で変更なし。
rows 17 では 2 回の AB/BA 計測それぞれで 1〜2 セルに 0.78〜0.95 の最悪ペアが出たが、
セルが毎回異なり中央値は 0.999〜1.001 のため、ノイズと判断した。

### 10.5 再検証

- Class 0（`cpu`）: Release ビルド成功。`ctest -L '^cpu$'` 162 件中 160 PASS、2 件は
  外部チェックポイントがなく skip（`test_plamo3_checkpoint`、`test_qwen4exp_ple_prefetch`）。
  `tools/check_kernel_spills.py` PASS。
- Class 1（`shared`）: `ctest -L gpu1 -L required` 98 件中 96 PASS。`test_gemm_bf16_smallm`、
  `test_gemm_bf16_wmma`、`test_gemm_bf16_correctness`、`test_gemm_bf16_exact_rows`、
  `test_gemm_bf16_verify_exact`、`test_dflash2_bf16_geometry` は PASS。失敗 2 件は
  `test_moe_layer_e2e` と `test_qwen35_gdn_gate_reference` で、どちらも `oracle*.safetensors`
  の header が読めない fixture 不在（git LFS 未取得）が原因であり、BF16 small-M とは無関係。
- 実モデル（DFlash2 compute / server / KL）は Round 2 では再実行していない。rows 17〜64 の
  演算列は Round 1 と同一で、rows 65〜128 の narrow 出力だけが 4 分割から 8 分割へ変わる。
