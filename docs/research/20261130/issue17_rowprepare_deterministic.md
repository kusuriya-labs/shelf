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
- 判定: **ACCEPT**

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
