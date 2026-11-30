# Issue #17: EXL3 dense prefill rowprepare の決定的化

[Issue #17](https://github.com/jyohukuchan/shelf-swarm-lab/issues/17) で報告された、`main`（`b5e873ed`）の `exl3_mul24_rowprepare_kernel` における長文 prefill 非決定性の修正・検証記録である。測定原則は `docs/perf/methodology.md` に従う。

## 背景と原因

既定経路（`SHELF_DISABLE_EXL3_ROW_FUSE` 未指定）で呼ばれる `launch_exl3_mul24_rowscale_fused`（`src/shelf/kernels/fused/exl3/row_prepare.hip`）は、1 行 1 ブロックの `exl3_mul24_rowprepare_kernel` 内で `atomicAdd(count, 1u) < cap` により高精度 per-group 経路へ送る flagged 行を先着順で決定していた。

`flagged > cap`（`cap = exl3_mul24_flag_cap(rows)`、`rows/8` の 16 切り上げ）となるバッチでは、GPU ブロックの実行順によってどの行が `slot >= 0` を得るかが毎回変動するため、同一入力・同一モデルでも prefill 出力および後続の decode logits が変化していた。

実モデル `/home/homelab1/datapool/ai_models/safetensors/Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`（`context=1024`, `positions=256`, `prefill-chunk=2048`, `kv-cache-dtype=bf16`）での修正前（`main` `b5e873ed`）実測（2 回連続実行の比較）:

- `decode_dump_exact=False` / `prefill_dump_exact=False`
- `QUALITY_KL_MEAN=0.0536189697`
- `QUALITY_LOGIT_MAX_ABS_DELTA=12.9799347`
- `QUALITY_TOP1_AGREEMENT=0.9765625`
- `QUALITY_PPL_DELTA_PCT=-4.31709016`

## 実験比較

ブロック実行順に依存せず、行インデックス昇順で先頭 `cap` 行を決定的に選択する 2 方式を実装・計測した。

### EXP-ISSUE17-1: 1-WG `rowplan` + `rowfinish_f4`（2 launch）

- 実装: `exl3_mul24_rowplan_kernel<<<1, 1024>>>` が 32 行ずつ `scales` の peak / 二乗和を計算して 1 WG 内で warp prefix-sum により `slots` と `*count` を確定し、`exl3_mul24_rowfinish_f4_kernel<<<rows, 256>>>` が `uint4` 単位で `codes_f` / `scales_f` への退避または in-place 再丸めを実施する。
- 結果（`pp 8192`, `prefill-chunk=4096`, `warmup=1`, `runs=3`, 5 ペア AB/BA、R9700 `GPU-a8e9ddefa2d60f55`）:
  - `base` 中央値: `3529.48 ms`（`2321.02 tok/s`, spread `2.03%`）
  - `cand` 中央値: `3602.76 ms`（`2273.82 tok/s`, spread `0.73%`）
  - 差: `+73.28 ms`（**`+2.08%`**、`speedup=-2.03%`）
- 判定: **REJECT**
  - 理由: `quality` の決定性（`KL=0`, `LOGIT_MAX_ABS_DELTA=0`, `TOP1=1`）は達成したが、1 WG で全行の `scales`（`chunk=4096` で 640 KB〜2.2 MB/call）を読むためメモリ並列度が不足し、PP 8192 で `+2.08%` 退行した。

### EXP-ISSUE17-2: `rowstat_warp` + `rowslot_fast` + `rowfinish_f4`（3 launch）

- 実装:
  1. `exl3_mul24_rowstat_warp_kernel<<<(rows + 7) / 8, 256>>>`: 1 wave = 1 行で全 CU 並列に `scales` を読み、`rowscale[m]` と `slots[m] = (flagged ? 1 : -1)` を書く（LDS 0、barrier 0）。
  2. `exl3_mul24_rowslot_fast_kernel<<<1, 1024>>>`: `slots` 配列を 1024 行単位で読み、`__shfl_up` による 2 段 warp prefix-sum で昇順先頭 `cap` 行へ `0..count-1`（超過分と非 flagged は `-1`）を割り当て、`*count = min(running, cap)` を書く。
  3. `exl3_mul24_rowfinish_f4_kernel<<<rows, 256>>>`: 確定済み `slots[m]` と `rowscale[m]` に従い、`uint4` 単位で `codes_f` / `scales_f` コピーまたは in-place 再丸めを実行する。
- 判定: 決定性は合格したが、Verifier の測定で PP 8192 が `+0.510%`、PP 16384 が `+0.595%` となり差し戻し。EXP-ISSUE17-4（後述）で置き換えた。

## 実測結果（EXP-ISSUE17-2）

### 1. Class 0（CPU ビルド・テスト・ISA 契約）

- ビルド: ROCm 10.2 (`gfx1201`), Release, Ninja
- CPU CTest (`ctest -L "^cpu$"`): **162 / 162 PASS**（`required` 158 件を含む）
- `python3 tools/check_kernel_spills.py --build-dir build`: **OK**（spill / private segment 超過なし）

### 2. Class 1（Shared GPU 単体テスト, `--vram-gb 4`）

- 実行コマンド: `ctest --test-dir build --output-on-failure -V -R "^(test_exl3_contracts|test_exl3_track1_paths|test_exl3_mul24_linear|test_exl3_mul24_grouped|test_exl3_mul24_tp|test_plamo_exl3_prefill|test_plamo_exl3_projection|test_dflash2_exl3_head)$"`
- 結果: **8 / 8 PASS**
- 新規追加テスト `rowprepare_deterministic`（`tests/kernels/linear/test_exl3_mul24_linear.hip`）:
  - `rows=1024, k=5120, flagged=341 > cap=128` および `rows=512, k=5120, flagged=32 <= cap=64` の 2 条件で各 16 回連続実行し、昇順先頭 `cap` 行の選択と全出力バッファ（`count`, `slots`, `rowscale`, `codes`, `codes_f`, `scales_f`）の byte 完全一致を確認。

### 3. Class 2（実モデル決定性・PP 8192 AB/BA 性能検証）

対象モデル: `/home/homelab1/datapool/ai_models/safetensors/Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`、コーパス: `/tmp/shelf-prefill-32768.psktok`、GPU: R9700 (`GPU-a8e9ddefa2d60f55`)

#### 決定性（`quality`, `context=1024`, `positions=256`, `prefill-chunk=2048`, `kv-cache-dtype=bf16`）

| 比較 | `decode_dump_exact` | `prefill_dump_exact` | `QUALITY_KL_MEAN` | `LOGIT_MAX_ABS_DELTA` | `TOP1_AGREEMENT` | `PPL_DELTA_PCT` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 修正前 (`base_default` run1 vs run2) | False | False | 0.053619 | 12.9799 | 0.9765625 | -4.3171% |
| 修正後 (`cand_default` run1 vs run2) | **True** | **True** | **0** | **0** | **1** | **0%** |
| 修正後 vs `SHELF_DISABLE_EXL3_ROW_FUSE=1` | **True** | — | **0** | **0** | **1** | **0%** |

#### 速度非退行（`pp 8192`, `mode=forward`, `prefill-chunk=4096`, `kv-cache-dtype=bf16`, `warmup=1`, `runs=3`, 5 ペア AB/BA）

| Pair | `base` (`gpu_ms_median`) | `cand` (`gpu_ms_median`) | `base` tok/s | `cand` tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 (A/B) | 3555.05 ms | 3544.00 ms | 2304.33 | 2311.51 |
| 2 (B/A) | 3530.31 ms | 3551.27 ms | 2320.47 | 2306.78 |
| 3 (A/B) | 3526.10 ms | 3547.08 ms | 2323.25 | 2309.51 |
| 4 (B/A) | 3531.04 ms | 3574.75 ms | 2319.99 | 2291.63 |
| 5 (A/B) | 3529.13 ms | 3539.87 ms | 2321.25 | 2314.21 |
| **中央値** | **3530.31 ms** (spread 0.82%) | **3547.08 ms** (spread 0.98%) | **2320.47** | **2309.51** |

- 差: `+16.77 ms`（`delta_ms = +0.47%` / `speedup = -0.47%`）、±0.5% 非退行基準内。

## 差し戻し後の最適化（EXP-ISSUE17-3 / EXP-ISSUE17-4）

Verifier が `f363160f`（EXP-ISSUE17-2）を実モデル `context=4096 / prefill-chunk=4096` の 5 ペア AB/BA で測定し、決定性（`KL=0` / `LOGIT_MAX_ABS_DELTA=0` / `TOP1=1`）は合格したが、PP 8192 が `+0.510%`、PP 16384 が `+0.595%` で ±0.5% 非退行基準を超過したため差し戻された。

### 律速の切り分け（`rocprofv3 --kernel-trace`、4096 行 chunk、400 呼び出し）

| 版 | カーネル構成 | 1 呼び出しあたりの GPU 時間 |
| --- | --- | ---: |
| `main`（`b5e873ed`） | `rowprepare`（1 カーネル） | **64.3 µs** |
| `f363160f`（3 起動） | `rowstat_warp` + `rowslot_fast` + `rowfinish_f4` | 約 24.6 + 4.3 + 60.7 = 約 89.6 µs |
| EXP-ISSUE17-3（2 起動） | `rowstat_scan`（統計 + 最終ブロックの slot 割当）+ `rowfinish_f4` | 25.7 + 61.3 = 87.0 µs |
| **EXP-ISSUE17-4（1 起動）** | `rowprepare_ordered` | **70.7 µs** |

- `rowfinish_f4` 自体は旧 1 カーネルより速い（61.3 µs 対 64.3 µs）。退行の主因は、全行の統計を別カーネルとして直列に実行する約 25 µs である。この時間は `k=5120`（655 KB）でも `k=17408`（2.2 MB）でもほぼ同じで、データ量ではなく遅延が律速だった。旧 1 カーネルは、ある行の統計と別行のコピーをブロック間で重ねて隠していた。
- そのため起動数だけを減らしても効果は小さい。

### EXP-ISSUE17-3: 2 起動化（統計と slot 割当を融合）

- 実装: `rowstat_scan` が行ごとの統計を求め、チケット（`count`）で最後に終了したブロックが 1 パスで昇順 slot を割り当てる。続けて `rowfinish_f4` を実行する。
- 結果（5 ペア AB/BA）: PP 8192 は `+0.490%`、PP 16384 は `+0.471%`。起動 1 回分の削減では基準を満たさなかった。
- 判定: **REJECT**（決定性は合格）

### EXP-ISSUE17-4: 1 起動の順序付き rowprepare（採用）

- 実装（`exl3_mul24_rowprepare_ordered_kernel<<<rows, 256>>>`）:
  1. 各ブロックは `count` へのチケットで担当行を決める。ブロックの起動順に依存せず、担当行より小さい行のブロックは必ず実行中になる。
  2. 各ブロックは旧カーネルと同じ統計を求め、flagged 判定を `slots[m]` に即座に公開する（`+1` が flagged、`-1` が非 flagged）。
  3. flagged 行と最終行だけが、下位行の公開を待ってから、下位の flagged 行数を数える。これがその行の slot で、先頭 `cap` 行のみが採用され、残りは `-1`。最終行のブロックが `count = min(flagged, cap)` を書く。
  4. 非 flagged 行は待たずに、旧カーネルと同じ再丸めへ進む。
- 前提条件（呼び出し側）: 入口で `*count == 0`、かつ全 `slots[m]` が `kExl3RowSlotPending`（`-2`）であること。`launch_exl3_mul24_rotate_quantize` に `reset_slots` 引数を追加し、既存の `reset_count` と同様に前段で初期化する。他の呼び出し元は既定値 `nullptr` のため変更なし。
- slot の決定性: flagged 行の slot は行インデックスの昇順順位であり、ブロックのスケジュール順に依存しない。`cap` を超えた flagged 行が `-1` に書き換わっても、後続行はすでに `cap` 個の flagged 行を下位に持つため、採用判定（`rank < cap`）に影響しない。
- デッドロック回避: 待つのは自分より小さいチケットの行だけで、それらは公開前に待たない。

### 検証結果（EXP-ISSUE17-4）

- Class 0（`cpu`）: Release ビルド成功、`ctest -L "^cpu$"` **162 / 162 PASS**、`tools/check_kernel_spills.py` **OK**。
- Class 1（`shared`, `--vram-gb 4`）: EXL3 GPU テスト **8 / 8 PASS**。`rowprepare_deterministic` は 5 ケース（`rows=1024/512/8192/4099/1025`）すべて、16 回反復で CPU の期待 slot・`count` と全出力バッファが一致。テストは `count=0` と `slots=kExl3RowSlotPending` を事前設定する。
- DFlash2（`tests/server/test_compute_dflash2.py`）: **99 / 99 PASS**。
- Class 2（`perf`、R9700 `GPU-a8e9ddefa2d60f55`、`Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`、BF16 KV）:
  - 決定性（`quality`, `context=4096`, `prefill-chunk=4096`, `positions=256`、連続 2 回）: `KL=0` / `LOGIT_MAX_ABS_DELTA=0` / `TOP1=1` / `PPL_DELTA=0%`。ダンプの SHA-256 は `b105881f1e1eb540c1f6a663557ffc8bd9f1fec0e77c4e34f9c30d99a0fdea05` で `f363160f` と一致し、再実行でも `cmp` で完全一致。
  - 既定経路と `SHELF_DISABLE_EXL3_ROW_FUSE=1`（3 カーネル fallback）のダンプも完全一致（`KL=0` / `MAX_ABS_DELTA=0` / `TOP1=1`）。
  - 速度（`mode=forward`, `prefill-chunk=4096`, `warmup=1`, `runs=3`, 5 ペア AB/BA、A = `main` `b5e873ed`）:

| PP | `main` 中央値 | 候補中央値 | 差 | spread（`main` / 候補） |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 3529.08 ms | 3532.73 ms | **+0.104%** | 0.91% / 0.95% |
| 16384 | 7817.80 ms | 7827.77 ms | **+0.127%** | 0.19% / 0.32% |

  - 比較の内訳（GPU 時間 ms、A/B）: PP 8192 は `3546.21/3561.08`・`3519.33/3544.67`・`3527.02/3532.73`・`3551.19/3527.66`・`3529.08/3528.73`、PP 16384 は `7817.80/7843.31`・`7811.25/7818.68`・`7822.85/7818.24`・`7823.03/7827.77`・`7808.25/7830.24`。
  - 1 呼び出しあたりのカーネル時間は 70.7 µs（`main` 64.3 µs、`f363160f` 約 89.6 µs）。

### 判定

EXP-ISSUE17-4 を **ACCEPT**。完全決定性を維持したまま、退行を PP 8192 で `+0.510%` から `+0.104%`、PP 16384 で `+0.595%` から `+0.127%` に削減し、`+0.3%` 以下の目標を満たした。`main` との差（約 6.4 µs/呼び出し）は、チケット取得と flagged 行の公開待ちに由来する。さらに詰める場合は、下位行の公開確認を 4 バイト単位の読み出しから、ビットマスクのワード単位に変える案がある。
