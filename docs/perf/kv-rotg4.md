# RotG4 KV cache

## 概要と設計

`rotg4`（旧 `octave` KV キャッシュの後継・統一形式）は、RHT-256 直交前処理・`g=32` 6-bit 階層スケール・exact-MSE Adaptive 2-Mode コードブック（`Gauss4` / `MidRise16`）・イミュータブル `Sink-16` 保護・FP16 WMMA attention を統合した低ビット paged KV キャッシュである。

- **指定形式（`--kv-cache-dtype`）**:
  - `rotg4` / `rotg4:k4v4`（既定 `Sink-16`）: K 4 bit・V 4 bit（`136 B/vec`、`4.25 bpw`）
  - `rotg4:k5v4`（既定 `Sink-16`）: K 5 bit・V 4 bit（K `168 B/vec`・V `136 B/vec`、`4.75 bpw`）
  - `:s0` / `:s16` サフィックスで `Sink-16` の無効化／明示指定が可能（例: `rotg4:k4v4:s0`, `rotg4:k5v4:s16`）。
- **物理レイアウトと 16B アラインメント**:
  - `136 B` = 128 B（4-bit packed code）+ 8 B ヘッダ（`15b FP16 s_vec + 1b mode + 8×6b r_g`）
  - `168 B` = 128 B（下位 4-bit）+ 32 B（1-bit MSB 平面）+ 8 B ヘッダ
  - 両者とも `8 B` 倍数のため、`page_tokens=16` かつ `TP=1/2/4` すべてで 16B 整列を満たす。
- **イミュータブル `Sink-16`**:
  - シーケンス先頭 16 トークン（`pos < 16`）は RHT-256 回転済み FP16 のまま独立プール（`k_sink_pool_` / `v_sink_pool_`、`page 0` に 1:1 対応）へ書き込まれる。
  - 投機中は未確定の行を再利用できる。位置 16 未満で始まる投機ラウンドでは候補を直列に検証し、採用した行の FP16 値を保持する。最後のシーケンス参照とキャッシュ参照が外れた時点でスロットを返す。64 スロットを使い切った場合、新しい先頭ページは量子化本体を使う。L2/L3 退避には `:s0` を指定する。
- **カーネル資源契約（gfx1201, ROCm 10.2, `tools/check_kernel_spills.py` 検証済み）**:
  - `kv_append_rotg4_kernel`: 56 VGPR / 30 SGPR / **0 spill / 0 private / 0 B LDS**
  - `rotg4_split_wmma`: 142–149 VGPR / 64–70 SGPR / **0 spill / 0 private / 21,760–21,764 B LDS**（FP16 WMMA `v_wmma_f32_16x16x16_f16_w32_gfx12`）
  - `rotg4_reduce`: 8 VGPR / 20 SGPR / **0 spill / 0 private / 1,024 B LDS**
  - `rotg4_dequant_kernel`: 18 VGPR / 38 SGPR / **0 spill / 0 private / 1,024 B LDS**
  - `verify_pages`（ROTG4 対応後）: 234–255 VGPR / 29–58 SGPR / **0 spill / 0 private**
  - `qsa_sparse_attention_kernel`（ROTG4 対応後）: 90–93 VGPR (ROTG4) / 105–107 SGPR / **0 spill / 0 private / 3,328–6,656 B LDS**（`qsa_sparse_reduce_kernel`: 8 VGPR / 20 SGPR / **0 spill / 0 private**）

## 容量比較（Qwen3.8-27B: full-attention 16 層・KV heads 4・head_dim 256）

| 形式 | 実質 bpw | cache B/token/head/layer | cache B/token (16L×4H) | 32Ki (32,768) | 128Ki (131,072) | 備考 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bf16` | 16.00 | 1024 | 65,536 | 2.000 GiB | 8.000 GiB | 既定・量子化なし |
| `fp8` | 8.125 | 520 | 33,280 | 1.016 GiB | 4.063 GiB | per-(tok, head) f32 scale |
| 旧 `octave:c5v5` *(廃止)* | 5.063 | 324 | 20,736 | 0.633 GiB | 2.531 GiB | 参照のみ（コード削除済み） |
| **`rotg4:k5v4`** | **4.75** | **304** | **19,456** | **0.594 GiB** | **2.375 GiB** | **Sink-16 共有スロット枠 64 MiB 別途** |
| **`rotg4` (`k4v4`)** | **4.25** | **272** | **17,408** | **0.531 GiB** | **2.125 GiB** | **Sink-16 共有スロット枠 64 MiB 別途** |
| 旧 `octave:c4v4` *(廃止)* | 4.063 | 260 | 16,640 | 0.508 GiB | 2.031 GiB | 参照のみ（コード削除済み） |
| 旧 `octave:b4n3v3` *(廃止)* | 3.281 | 212 | 13,568 | 0.414 GiB | 1.656 GiB | 参照のみ（コード削除済み） |

*(Sink-16 共有スロット上限 `max_sink_slots = min(64, num_pages)` で、Qwen3.8-27B では最大 `64 × 16 × 16 × 4 × 256 × 2 × 2 B = 64 MiB`)*

## 旧 `octave` リファレンス実測値（比較用・廃止前リビジョン `641ffe4`）

`rotg4` 導入効果の前後対比用に、廃止前の `docs/perf/kv-octave.md`（Qwen3.8-27B EXL3 4bpw mul24 / R9700 TP=1）記録値を保存する。

- **Decode (`shelf-bench tg`, tok/s p50)**:
  - `2048`: `BF16 27.19` / `FP8 27.18` / 旧 `c4v4 27.17` / 旧 `c5v5 27.11` / 旧 `b4n3v3 27.10`
  - `8192`: `BF16 26.32` / `FP8 26.04` / 旧 `c4v4 26.55` / 旧 `c5v5 26.48` / 旧 `b4n3v3 26.52`
  - `32768`: `BF16 23.41` / `FP8 23.48` / 旧 `c4v4 24.49` / 旧 `c5v5 24.29` / 旧 `b4n3v3 24.29`
- **Prefill (`shelf-bench pp`, tok/s p50, chunk 2048)**:
  - `2048`: `FP8 1871.07` / 旧 `c4v4 1886.47` / 旧 `c5v5 1879.03` / 旧 `b4n3v3 1876.65`
  - `8192`: `FP8 1738.02` / 旧 `c4v4 1740.70` / 旧 `c5v5 1738.45` / 旧 `b4n3v3 1741.13`
  - `32768`: `FP8 1434.63` / 旧 `c4v4 1379.02` / 旧 `c5v5 1376.45` / 旧 `b4n3v3 1378.57`
- **DFlash2 (`--dflash2-drafts 7`, 19 input)**:
  - `BF16`: `2.826 accepted/round`, `67.50 tok/s` / `FP8`: `2.856`, `68.09 tok/s`
  - 旧 `c4v4`: `2.788`, `68.13 tok/s` / 旧 `c5v5`: `2.827`, `68.18 tok/s`
- **品質比較（旧 `octave` 実測および同一モデル PoC `job-20261202T152550Z-0c9e4fb9`）**:
  - `kv-octave.md` (`641ffe4`): 旧 `c4v4` の `s2k_0..s2k_2` (2K) KL は `0.002215 / 0.007214 / 0.007516`（平均 `0.005648`）。
  - 同一モデル・同一評価条件での対照 PoC（2K+4K Core 平均 KL / `math_reason_2k` KL / `coding_8320` KL / Top-1）:
    - `fp8_e4m3`: Core `0.002610` / `0.00862` / `0.00230` / Top-1 `0.9921`
    - 旧 `octave:c4v4`: Core `0.033294` / `0.11631` (`>0.05` 超過) / `0.00664` / Top-1 `0.9725`
    - 旧 `octave:c5v5`: Core `0.062614` / `0.24483` (`>0.05` 超過) / `0.00277` / Top-1 `0.9823`
    - 新 `RotG4-g32` (`g32_gm_s16_l0`, 4.25 bpw): Core **`0.011376`**（`c4v4` 比 **2.93x 低誤差**）/ `math_reason_2k` **`0.03405`** / `coding_8320` **`0.00382`** / Top-1 **`0.9882`**（参考: 保護なし `s=0, l=0` で Core `0.009043` / `math_reason_2k 0.02491` / `coding_8320 0.00353`）
    - 新 `RotG4-g32 k5v4` (`4.75 bpw`): Core **`0.005823`**（`c5v5` 比 **10.75x 低誤差**）/ Top-1 **`0.9941`**（FP8 超）

## 実機ベンチマーク（2026-12-03, `exp/a15-kv-rotg4-fp16`）

同一 R9700（`gfx1201`・ROCm 10.2・`Qwen3.8-27B EXL3-4bpw-mul24`）上で、`bf16` / `fp8` / `rotg4:k4v4` / `rotg4:k5v4`（および `:s0` アブレーション）を同条件実測した（`shelf-lab` ジョブ `job-20261202T165929Z-7076fd43`）。

### 品質（`shelf-bench quality`, vs `bf16` KV）

| コーパス (`context` / `pos`) | 指標 | `fp8` | `rotg4:k4v4` (`Sink-16`) | `rotg4:k5v4` (`Sink-16`) | `rotg4:k4v4:s0` (`Sink-0`) |
|---|---|---:|---:|---:|---:|
| `natural_2k` (`2048` / `128`) | KL / Top-1 | `0.001855` / `96.88%` | `0.007712` / **`98.44%`** | **`0.004061`** / **`98.44%`** | `0.007760` / `98.44%` |
| `natural_4k` (`3968` / `128`) | KL / Top-1 | `0.000004` / `100.00%` | `0.000008` / `100.00%` | `0.000007` / `100.00%` | `0.000010` / `100.00%` |
| `code_4k` (`3968` / `128`) | KL / Top-1 / dPPL | `0.001427` / `96.88%` / `-0.95%` | `0.003056` / **`97.66%`** / `-1.09%` | **`0.001676`** / **`97.66%`** / **`-0.60%`** | `0.001844` / `97.66%` / `+0.59%` |
| `coding_8k` (`8064` / `255`) | KL / Top-1 | `0.001669` / `98.43%` | `0.001962` / `98.43%` | **`0.001820`** / **`99.61%`** | `0.002303` / `98.04%` |

- 全ケースで品質ゲート（`KL ≤ 0.05`, `Top-1 ≥ 95%`）を大きく上回った（最大 `KL = 0.007760`、最小 `Top-1 = 97.66%`）。
- 8K コーパス `coding_8k` では、保護なし `:s0` に対し `Sink-16` が KL を `0.002303 → 0.001962`（`-14.8%`）、`k5v4` が Top-1 を **`99.61%`**（`fp8` `98.43%` 超）へ引き上げた。

### Decode（`shelf-bench tg --mode forward --tokens 64 --warmup 3`）・KV 確保量

以下は初版での実測値。監査後は 256 ページ未満のプールにも `min(64, num_pages)` を適用するため、129 ページの例では 17 スロットから 64 スロットに増え、各 RotG4 形式の予約量は表の値より 47 MiB 多い。

| 文脈長 | `bf16` (tok/s p50 / KV B) | `fp8` (tok/s p50 / KV B) | `rotg4:k4v4` (tok/s p50 / KV B) | `rotg4:k5v4` (tok/s p50 / KV B) |
|---:|---:|---:|---:|---:|
| `2048` (`129p`) | `33.29` / `136,314,880 B` | `32.97` / `69,222,400 B` | `32.80` / `54,034,952 B` | `32.79` / `58,294,792 B` |
| `8192` (ABBA 中央値) | `32.09` (`32.34`/`31.83`) / `538,968,064 B` | `31.58` (`31.72`/`31.44`) / `273,694,720 B` | **`31.55`** (`31.61`/`31.49`) / `210,274,312 B` | **`31.48`** (`31.50`/`31.46`) / `227,117,064 B` |
| `32768` (`2049p`) | `27.97` / `2,149,580,800 B` | `27.17` / `1,091,584,000 B` | **`27.47`** / **`638,099,464 B`** (`-70.3%`) | **`27.39`** / **`705,273,864 B`** (`-67.2%`) |

- `32768` 文脈の予約 KV VRAM は `bf16` `2,149.6 MB` (`2.002 GiB`) に対し `rotg4:k4v4` が **`638.1 MB` (`0.594 GiB`, `-70.3%` / `fp8` 比 `-41.5%`)**、`rotg4:k5v4` が **`705.3 MB` (`0.657 GiB`, `-67.2%`)** であり、`Sink-16` 固定スロット上限（64 スロット = `64 MiB`）を含めても大幅削減を達成しつつ、Decode p50 は `fp8` と同等〜上回った（`8K`: `k4v4 31.55` vs `fp8 31.58`、`32K`: `k4v4 27.47`, `k5v4 27.39` vs `fp8 27.17 tok/s`）。なお `8K` の KV 確保量欄（`513p`）は `job-20261202T165929Z-7076fd43` 時の値、`9de7e639` の `--context 8192 --tokens 64` 計測時は `543,162,368 / 275,824,640 / 211,388,440 / 228,362,264 B`。

### Prefill（`shelf-bench pp --mode forward --prefill-chunk 2048 --warmup 1 --runs 3`, `gpu_tps_median`）

| Prompt tok | `bf16` | `fp8` | `rotg4:k4v4` | `rotg4:k5v4` |
|---:|---:|---:|---:|---:|
| `2048` (ABBA 中央値) | `3047.80` (`671.97 ms`) | `3029.15` (`676.10 ms`) | **`3034.43`** (`674.92 ms`) | **`3031.23`** (`675.63 ms`) |
| `8192` | `2393.89` | `2771.35` | **`2666.16`** (`3072.59 ms`) | **`2657.39`** (`3082.73 ms`) |
| `32768` | `1943.06` | `2110.05` (`15529.51 ms`) | **`1915.51`** (`17106.63 ms`) | **`1910.45`** (`17151.95 ms`) |

- 初回バッチ (`job-20261202T165929Z-7076fd43`) で見られた単独ランの一過性低下（`8K tg rotg4:k4v4 12.21`、`2K pp bf16 1057.97 / k4v4 1134.23`、`32K pp fp8 1551.24`）について、`job-20261202T182322Z-9de7e639` で 2 サイクル ABBA 交互再計測（`A→B→C→D / D→C→B→A`）および `32K pp` 再計測を実施した結果、上記の通り `rotg4:k4v4`/`k5v4` ともに `8K tg` `31.55 / 31.48 tok/s`・`2K pp` `3034.43 / 3031.23 tok/s` で安定しており、`fp8`（`8K tg 31.58`, `2K pp 3029.15`）と同等以上の性能を確認した（`32K pp k4v4` 再計測も `1915.51 tok/s` で初回 `1915.57` と 0.003% 以内の一致）。

### DFlash2 投機デコード（`--dflash2-drafts 7`, `code_1024`, 128 tok 生成）

| KV dtype | `decode_tps` | `prefill_ms` | `decode_ms` | `mean_accepted` | `emitted/round` | Greedy BF16 一致長 |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` | `143.57 tok/s` | `53.4 ms` | `884.6 ms` | `6.056` | `7.056` | `128 / 128` |
| `fp8` | `142.55 tok/s` | `53.4 ms` | `890.9 ms` | `6.056` | `7.056` | `128 / 128` |
| `rotg4:k4v4` | **`141.32 tok/s`** | `53.9 ms` | `898.7 ms` | **`6.056`** | **`7.056`** | **`128 / 128`** |
| `rotg4:k5v4` | **`141.05 tok/s`** | `52.7 ms` | `900.4 ms` | **`6.056`** | **`7.056`** | **`128 / 128`** |

### 再現コマンド（R9700 単体）

```bash
ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 HIP_VISIBLE_DEVICES=0 SHELF_TEST_DEVICE=0 \
  build/shelf-bench tg --model-dir <MODEL_DIR> --mode forward --context 8192 --tokens 64 --warmup 3 --kv-cache-dtype rotg4:k4v4
ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 HIP_VISIBLE_DEVICES=0 SHELF_TEST_DEVICE=0 \
  build/shelf-bench pp --model-dir <MODEL_DIR> --mode forward --prompt-tokens 2048 --prefill-chunk 2048 --warmup 1 --runs 3 --kv-cache-dtype rotg4:k4v4
ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 HIP_VISIBLE_DEVICES=0 SHELF_TEST_DEVICE=0 \
  build/shelf-bench quality --model-dir <MODEL_DIR> --kv-cache-dtype rotg4:k5v4 --prompt-file docs/perf/prompts/coding_8320.txt
```
