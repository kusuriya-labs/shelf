# EXL3-INT8 prefill super64 カーネルの scratch spill 解消と rotate_quantize 融合（Issue #10）

Issue #10 に対する実験記録である。測定原則は [methodology.md](../../perf/methodology.md) に従う。

## 結論（ACCEPT）

- **EXP-ISSUE10-1（`prefill_super64` scratch spill ゼロ化 + LDS 共用化 + spill 監視追加）: ACCEPT**
  - `exl3_mul24_prefill_super64_kernel<true, true>` の private scratch spill を **544 B/thread → 0 B**（`vgpr_spill=0`, `sgpr_spill=0`）へ解消し、共有メモリ `smem` と `scratch` を `union` 化して LDS 使用量を **34,816 B → 18,432 B** へ半減、VGPR を **226 → 205** へ削減した。
  - `tools/check_kernel_spills.py` に `src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip` を登録し、4 テンプレート変種すべてについて `vgpr_spill=0 / sgpr_spill=0 / private=0` を継続監視するようにした。
- **EXP-ISSUE10-2（`rotate_quantize` + `rowprepare` 1 カーネル融合 `row_rq_fuse`）: ACCEPT**
  - `exl3_mul24_rotate_quantize_rowprepare_kernel`（`launch_exl3_mul24_rotate_quantize_rowscale`）を追加し、dense EXL3 prefill 1 回あたりの physical kernel launch 数を 6 → 5（PP 8192 で `6,408 → 5,608`、**-800 launch**）へ削減した。
  - R9700 上の 5 ペア AB/BA 計測で `main`（`b5e873ed`）比 **PP 8192 +2.46%**（`3533.70 ms → 3448.95 ms`、`2318.25 → 2375.22 tok/s`）、**PP 16384 +1.86%**（`7802.82 ms → 7660.66 ms`、`2099.75 → 2138.72 tok/s`）を達成し、`correctness_fallbacks = 0` を確認した。
- **品質・決定性切り分け**
  - 決定的経路（`SHELF_DISABLE_EXL3_ROW_FUSE=1` および `SHELF_EXL3_INT8_FLAG=1.0` の `row_rq_fuse` 経路）の双方で、`cand vs base` は `--dump-prefill` の SHA-256 が完全一致し、`KL_MEAN = 0` / `LOGIT_MAX_ABS_DELTA = 0` / `TOP1_AGREEMENT = 1` / `PPL_DELTA_PCT = 0` となった。
  - 既定条件（`SHELF_EXL3_INT8_FLAG=0.5`）で見られる `KL ~ 0.023–0.026` の揺らぎは `base vs base` 同士でも同程度発生しており、既存 `rowprepare` の `atomicAdd(count, 1u) < cap` 先着順による非決定性由来であることを切り分けた（Issue #17 として別管理）。

---

## 変更内容

1. **`src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip`**
   - `FUSE=true` エピローグの `for (uint32_t g = 0; g < kGroups; ++g)` から `#pragma unroll 1` を外し `#pragma unroll` に変更して、`acc[mt][nt][i]` への動的インデックスによるレジスタ退避（544 B/thread spill）を解消した。
   - K-loop 用 `smem[2u * kASize]`（18,432 B）とエピローグ用 `scratch[16u * kBlockN]`（16,384 B）の生存期間が重ならないことを利用し、`__shared__ union` へ統合して LDS を 34,816 B → 18,432 B に削減した。
   - ロード基準アドレスの前計算と `af` の逐次ロード化、`detail::lds_barrier()` 化により `<true, true>` の VGPR を 226 → 205 に低減した。
2. **`include/shelf/kernels/fused/exl3/row_prepare.h`・`src/shelf/kernels/fused/exl3/row_prepare.hip`・`src/shelf/inference/execution/optimized_dispatch.hip`**
   - `launch_exl3_mul24_rotate_quantize_rowscale`（`exl3_mul24_rotate_quantize_rowprepare_kernel`）を実装し、`row_fuse && n_rows >= 32u && k <= 32768u` かつストライド整合を満たす場合に `rotate_quantize` と `rowscale_fused` を 1 カーネルで実行する経路（`row_rq_fuse`）を追加した。
   - なお、flagged 行の後続経路（`launch_exl3_mul24_gemm` + `launch_exl3_mul24_rotate_out_i32_flagged` 等）の追加統合は本 PR のスコープ外とし、後続課題として切り分けた。
3. **`tests/kernels/linear/test_exl3_mul24_linear.hip`**
   - `test_fused_rotate_quantize_rowscale(64, 5120, 301)` および `(64, 17408, 302)` を追加し、分離実行（`rotate_quantize` + `rowscale_fused`）との出力一致を検証した。
4. **`tools/check_kernel_spills.py`**
   - `src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip`（`exl3_mul24_prefill_super64_kernel`、`vgpr_spill=0, sgpr_spill=0, private=0`）を契約検査対象に追加した。
   - `ccache` プレフィックス除去、`--offload-device-only -S` の明示、一致カーネル 0 件時のエラー検知を追加した。

---

## ISA 資源計測結果

ビルド環境: ROCm `/opt/rocm/core-10.2`、Release、`gfx1201`。

| カーネル変種 (`<FULL, FUSE>`) | 版 | VGPR | vgpr_spill | SGPR | sgpr_spill | private (B) | LDS (B) |
|---|---|---:|---:|---:|---:|---:|---:|
| `exl3_mul24_prefill_super64_kernel<true, true>` | `main` (`b5e873ed`) | 226 | — | 22 | — | **544** | 34,816 |
| `exl3_mul24_prefill_super64_kernel<true, true>` | candidate | **205** | **0** | 21 | **0** | **0** | **18,432** |
| `exl3_mul24_prefill_super64_kernel<true, false>` | `main` (`b5e873ed`) | 196 | 0 | — | 0 | 0 | 18,432 |
| `exl3_mul24_prefill_super64_kernel<true, false>` | candidate | 206 | 0 | 18 | 0 | 0 | 18,432 |
| `exl3_mul24_prefill_super64_kernel<false, true>` | candidate | 229 | 0 | 21 | 0 | 0 | 18,432 |
| `exl3_mul24_prefill_super64_kernel<false, false>` | candidate | 232 | 0 | 20 | 0 | 0 | 18,432 |

- `python3 tools/check_kernel_spills.py --build-dir build --list`: 全 60 カーネルエントリ（`exl3_mul24_prefill_super64_kernel` 4 変種含む）で `spill=0`, `priv=0` (`OK`)。

---

## Class 0 / Class 1 検証結果

- **Class 0 (`cpu;required`)**: `ctest --test-dir build -L "cpu" -LE "optional" --output-on-failure` で **158/158 PASS**（`test_fp8_kernel_spill_contract` 等を含む）。
- **Class 1 (`shared`, `--vram-gb 4`)**: R9700 上で EXL3 関連 GPU 単体テスト **8/8 PASS**（所要 32.69 s）。
  - `test_exl3_contracts`
  - `test_exl3_track1_paths`
  - `test_exl3_mul24_linear`（`fused_rotate_quantize_rowscale rows=64 k=5120 count=4: PASS`、`rows=64 k=17408 count=4: PASS` 含む）
  - `test_exl3_mul24_grouped`
  - `test_exl3_mul24_tp`
  - `test_dflash2_exl3_head`
  - `test_plamo_exl3_projection`
  - `test_plamo_exl3_prefill`

---

## Class 2 (`perf`) 実機計測結果

### 計測条件

- **GPU**: AMD Radeon AI PRO R9700 (`gfx1201`, `ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`, `shelf-lab --class perf`)
- **モデル**: `/home/homelab1/datapool/ai_models/safetensors/Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`
- **トークン入力**: `/tmp/shelf-prefill-32768.psktok`
- **比較対象**: `base` = `main` (`b5e873ed`) Release ビルド、`cand` = 本ブランチ Release ビルド
- **PP 計測条件**: `shelf-bench pp --mode forward --prefill-chunk 4096 --kv-cache-dtype bf16 --warmup 1 --runs 3 --device 0` を AB/BA 交互順で 5 ペア実施

### PP 8192（5 ペア AB/BA）

| ペア | 順 | base `gpu_ms_median` | base `tok/s` | cand `gpu_ms_median` | cand `tok/s` |
|---:|---|---:|---:|---:|---:|
| 1 | base → cand | 3563.0134 | 2299.18 | 3497.2563 | 2342.41 |
| 2 | cand → base | 3554.4663 | 2304.71 | 3471.3584 | 2359.88 |
| 3 | base → cand | 3528.8330 | 2321.45 | 3448.9463 | 2375.22 |
| 4 | cand → base | 3530.3535 | 2320.45 | 3448.1531 | 2375.76 |
| 5 | base → cand | 3533.7002 | 2318.25 | 3448.5518 | 2375.49 |

- **base 中央値**: `3533.7002 ms`（`431.36 us/token`、`2318.25 tok/s`、spread `0.97%`）
- **cand 中央値**: `3448.9463 ms`（`421.01 us/token`、`2375.22 tok/s`、spread `1.42%`）
- **改善率**: **+2.46%**（`-84.75 ms`、`cand/base = 0.9760`）
- **`--perf-stats-output`（PP 8192, `runs=1`, `SHELF_QWEN35_PERF_STATS=1`）**:
  - `logical_dispatches`: `2,791` → `2,791`（うち `LINEAR_EXL3_INT8 = 802`）
  - `physical_kernel_launches`: `6,408` → `5,608`（**-800 launch**, `-12.48%`）
  - `correctness_fallbacks`: `0` → `0`

### PP 16384（5 ペア AB/BA）

| ペア | 順 | base `gpu_ms_median` | base `tok/s` | cand `gpu_ms_median` | cand `tok/s` |
|---:|---|---:|---:|---:|---:|
| 1 | base → cand | 7847.2773 | 2087.86 | 7659.2017 | 2139.13 |
| 2 | cand → base | 7809.3789 | 2097.99 | 7655.0000 | 2140.30 |
| 3 | base → cand | 7799.3828 | 2100.68 | 7660.6611 | 2138.72 |
| 4 | cand → base | 7802.8188 | 2099.75 | 7668.9746 | 2136.40 |
| 5 | base → cand | 7800.7266 | 2100.32 | 7667.2354 | 2136.88 |

- **base 中央値**: `7802.8188 ms`（`476.25 us/token`、`2099.75 tok/s`、spread `0.61%`）
- **cand 中央値**: `7660.6611 ms`（`467.57 us/token`、`2138.72 tok/s`、spread `0.18%`）
- **改善率**: **+1.86%**（`-142.16 ms`、`cand/base = 0.9818`）

### 決定性・品質検証（`shelf-bench quality`）

条件: `--context 1024 --score-start-position 1025 --positions 256 --prefill-chunk 2048 --kv-cache-dtype bf16 --device 0`

| 条件 | 比較 | `--dump-prefill` SHA-256 一致 | `PPL_DELTA_PCT` | `KL_MEAN` | `TOP1_AGREEMENT` | `TOP5_OVERLAP` | `LOGIT_MAX_ABS_DELTA` |
|---|---|---|---:|---:|---:|---:|---:|
| `SHELF_DISABLE_EXL3_ROW_FUSE=1` | `base vs base` | — | `0` | `0` | `1` | `1` | `0` |
| `SHELF_DISABLE_EXL3_ROW_FUSE=1` | `cand vs base` | **一致** (`2190ade3...`) | **`0`** | **`0`** | **`1`** | **`1`** | **`0`** |
| `SHELF_EXL3_INT8_FLAG=1.0` (`row_rq_fuse` 活性・flagged 行 0) | `base vs base` | — | `0` | `0` | `1` | `1` | `0` |
| `SHELF_EXL3_INT8_FLAG=1.0` (`row_rq_fuse` 活性・flagged 行 0) | `cand vs base` | **一致** (`a4c4b332...`) | **`0`** | **`0`** | **`1`** | **`1`** | **`0`** |
| 既定 (`SHELF_EXL3_INT8_FLAG=0.5`) | `base vs base` | — | `+4.9157%` | `0.0259958` | `0.988281` | `0.914844` | `14.1437` |
| 既定 (`SHELF_EXL3_INT8_FLAG=0.5`) | `cand vs base` | 不一致 | `+2.1432%` | `0.0231304` | `0.992188` | `0.910156` | `12.0269` |

`SHELF_DISABLE_EXL3_ROW_FUSE=1`（`prefill_super64` 単体検証）および `SHELF_EXL3_INT8_FLAG=1.0`（`row_rq_fuse` + `prefill_super64` 結合検証）の双方で `cand vs base` がビット完全一致しており、本変更が数値退行を持たないことを確認した。既定設定での揺らぎは既存 `rowprepare` の `atomicAdd(count, 1u) < cap` 先着順競合によるものであり、Issue #17 で別途解消する。
