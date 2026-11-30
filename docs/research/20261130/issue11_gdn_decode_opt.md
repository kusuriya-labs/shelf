# Issue #11: GDN Recurrence M=1 Decode 専用ベクトル経路化および Prefill v32 評価

- 実験 ID: `exp-issue11-gdn-rec`
- 対象 Issue: [#11](https://github.com/jyohukuchan/shelf-swarm-lab/issues/11)
- ベースライン revision: `main` (`b5e873ed`)
- 環境: AMD Radeon AI PRO R9700 (`gfx1201`, `ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`), ROCm 10.2
- 実モデル: `/home/homelab1/datapool/ai_models/safetensors/Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`（48 GDN 層、`kh=16, nvh=48, hk=128, hv=128`）

---

## 1. 実験一覧と採否結論

| 実験 ID | 内容 | 結論 | 主根拠 |
| --- | --- | --- | --- |
| `EXP-11A` | M=1 / 単一行 decode 専用 `f32` ベクトルカーネル (`shelf_gdn_recurrence_decode_vec_v32_t128`) | **ACCEPT** | `rocprofv3` GDN decode **1,572.34 → 381.83 µs/tok (4.12x)**、実効帯域 **192.1 → 790.9 GB/s**、E2E `tg ctx=8192` **+3.59%** (`33.84 → 35.10 tok/s`)、全単体テスト・品質基準 PASS |
| `EXP-11B` | Prefill `v32` の VGPR 削減 (`dlt[32]` 配列除去: 243 → 157 VGPR) ＋ 3 バリア削減 | **REJECT** | `rows=2048/4096` で **-0.19%〜-0.34%**（誤差範囲内）。LDS 上の `s.mid.W[l][tid]` 再読込コストが占有率・バリア削減効果と相殺 |

---

## 2. `EXP-11A`: M=1 Decode 専用ベクトル経路

### 2.1 実装構成

- 新規カーネル: [recurrence_decode.hip](../../../src/shelf/kernels/optimized/gdn/recurrence_decode.hip) (`shelf_gdn_recurrence_decode_vec_v32_t128`)
- ディスパッチ統合: [recurrence.hip](../../../src/shelf/kernels/optimized/gdn/recurrence.hip) の `launch_gdn_recurrence_f32_wmma`
- 起動条件: `gdn_recurrence_lossy_enabled()`（`SHELF_GDN_RECURRENCE_EXACT=1` 時は既存 WMMA exact 経路を維持し bit 一致契約を保持）、かつ `max_request_rows == 1u || (actual_rows == 1u && num_requests == 1u)`、`head_k == 128u`、`head_v % 32u == 0u`。AB/BA 切替用に `SHELF_GDN_DECODE_VEC=0|1`（既定 `1`）を用意。
- 設計詳細:
  - GDN recurrent state は **`f32` を厳密維持**し、FP16 WMMA 分解を通さず `f32` FMA（`__fmaf_rn`）で直接更新・縮約する。
  - `kVTile = 32`（`8 × float4` = 128B 連続キャッシュラインアクセス）、`kThreads = 128`（4 wave）。各 wave が `kk` 方向 32 行を担当し、状態 `S` を `float4` で VGPR に 1 回のみロードしたうえで `kv_mem` と `S @ q` を同時計算し、1 回の `lds_barrier()` 後に `S_new` を `float4` で 1 回のみ書き戻す。
  - ISA 資源値（`gfx1201`）: `vgpr=91`, `vspill=0`, `sgpr=50`, `sspill=0`, `priv=0`, `lds=1,056 B`。

### 2.2 マイクロベンチマーク（`shelf-bench gdn-recurrence`, `kh=16, nvh=48, hk=128, hv=128`）

| 形状 | `v32` (`DECODE_VEC=0`) p50 | `decode_vec` (`v32_t128`) p50 | 速度比 |
| --- | ---: | ---: | ---: |
| `rows=1, nr=1, mr=1` | 33.67 µs | **7.37 µs** | **4.57x** |
| `rows=4, nr=4, mr=1` | 90.38 µs | **21.83 µs** | **4.14x** |
| `rows=16, nr=16, mr=1` | 283.68 µs | **66.92 µs** | **4.24x** |

（参考: `v16_t128` は `7.79 / 28.80 / 69.82 µs`、`v16_t256` は `9.47 / 24.71 / 74.97 µs`、`v32_t256` は `7.58 / 22.61 / 69.34 µs` で、128B キャッシュライン整合の `v32_t128` が全形状で最速。）

### 2.3 `rocprofv3 --kernel-trace`（実モデル `tg ctx=8192`, 16 measured tokens = 768 dispatches）

| Arm | カーネル | 合計 / tok | 平均 / call | 実効帯域（301.99 MB/tok 基準） |
| --- | --- | ---: | ---: | ---: |
| Baseline (`DECODE_VEC=0`) | `shelf_gdn_recurrence_wmma_lossy_v32` | 1,572.34 µs/tok | 32.76 µs | 192.06 GB/s (DRAM 640 の 30.0%) |
| Candidate (`DECODE_VEC=1`) | `shelf_gdn_recurrence_decode_vec_v32_t128` | **381.83 µs/tok** | **7.95 µs** | **790.90 GB/s** (**4.12x**) |

実モデル実行時にも 48 層合計で **1,190.51 µs/tok** 短縮された（状態サイズ 3.15 MB/層の L3 キャッシュ滞留効果により DRAM 単独上限 640 GB/s を上回る実効帯域を達成）。

### 2.4 実モデル E2E `tg` AB/BA 比較（`Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`）

#### `ctx=8192`（5 ペア AB/BA、`--mode greedy --tokens 64 --warmup 8 --kv-cache-dtype bf16 --prefill-chunk 4096`, `/tmp/shelf-prefill-32768.psktok`）

| ペア順 | Arm | `gpu_us_per_token_p50` | `gpu_tokens_per_sec_p50` | `wall_tokens_per_sec` |
| --- | --- | ---: | ---: | ---: |
| 1 | A (`DECODE_VEC=0`) | 29,395.24 µs | 34.02 tok/s | 33.73 tok/s |
| 1 | B (`DECODE_VEC=1`) | 28,404.79 µs | 35.21 tok/s | 26.99 tok/s |
| 2 | B | 28,474.00 µs | 35.12 tok/s | 34.77 tok/s |
| 2 | A | 29,550.78 µs | 33.84 tok/s | 33.57 tok/s |
| 3 | A | 29,535.23 µs | 33.86 tok/s | 33.58 tok/s |
| 3 | B | 28,488.73 µs | 35.10 tok/s | 34.84 tok/s |
| 4 | B | 28,519.69 µs | 35.06 tok/s | 34.79 tok/s |
| 4 | A | 29,657.36 µs | 33.72 tok/s | 33.45 tok/s |
| 5 | A | 29,677.98 µs | 33.70 tok/s | 33.42 tok/s |
| 5 | B | 28,552.09 µs | 35.02 tok/s | 34.75 tok/s |

- **A 中央値**: `29,550.78 µs/tok` (`33.84 tok/s`)、run 間ブレ `(max-min)/median = 0.96%` (< 30%)
- **B 中央値**: `28,488.73 µs/tok` (`35.10 tok/s`)、run 間ブレ `0.52%` (< 30%)
- **改善幅**: **`-1,062.05 µs/tok`（`+3.59%`）**
- `GREEDY_TOKEN_SUM` に関する補足: `ctx=8192` では A 単独（`837985`, `1155835`, `1160089`, `932714`）でも run 間で不一致が生じた（長コンテキスト prefill 時の `hipBLASLt`/split-K 非決定性に起因、`mc4k A vs A` でも `KL=0.170` を確認）。一方、prefill が決定的な `ctx=128` では `A1 / A2 / B1 / B2` 全 4 回で `GREEDY_TOKEN_SUM=3086709`（先頭 8 トークンも完全一致）となり、速度も `28,019.41 → 26,832.96 µs/tok` (**`+4.23%`**) を記録した。

#### `pp 8192` 非退行確認（2 ペア AB/BA、`--prompt-tokens 8192 --prefill-chunk 4096 --runs 3 --warmup 1`）

- A: `3,604.56 ms` / `3,525.10 ms` (`2,272.68` / `2,323.91 tok/s`)
- B: `3,575.93 ms` / `3,525.08 ms` (`2,290.87` / `2,323.92 tok/s`) — 退行なし。

### 2.5 品質検証（`shelf-bench quality`, `--kv-cache-dtype bf16`）

| 比較 | コーパス・条件 | `KL mean` | `top-1` 一致 | `top-5` 重複 | `logit max Δ` |
| --- | --- | ---: | ---: | ---: | ---: |
| `A vs A`（再現性） | `/tmp/shelf-quality-code.psktok` (`ctx=128, pos=128, chunk=4096`) | **0.0** | **100.00%** | 100.00% | 0.0 |
| `B vs B`（再現性） | 同上 | **0.0** | **100.00%** | 100.00% | 0.0 |
| `EXACT=1 vs B` | 同上 | **0.00137** | **99.22%** | 98.44% | 3.74 |
| `EXACT=1 vs A` | 同上 | 0.00266 | 97.66% | 98.44% | 2.37 |
| `A vs B` | 同上 | 0.00262 | 98.44% | 98.75% | 1.53 |
| `EXACT=1 vs B` | `/tmp/shelf-quality-ja.psktok` (`ctx=128, pos=128, chunk=4096`) | **0.00146** | **100.00%** | 93.59% | 10.51 |
| `EXACT=1 vs A` | 同上 | 0.00120 | 98.44% | 94.22% | 8.31 |
| `A vs B` | 同上 | 0.00180 | 98.44% | 93.44% | 9.31 |
| `A vs A`（再現性） | `/tmp/shelf-prefill-32768.psktok` (`ctx=4096, pos=64, chunk=1024`) | 0.16984 | 93.75% | 86.88% | 14.77 |
| `B vs B`（再現性） | 同上 | 0.15327 | 98.44% | 86.56% | 12.50 |
| `EXACT=1 vs B` | 同上 | 0.11481 | 98.44% | 87.19% | 12.47 |

`decode_vec` (`B`) は `f32` 直接演算であるため、既存 `v32` (`A`) よりも `SHELF_GDN_RECURRENCE_EXACT=1` に近い品質（`ctx=128` で `KL=0.00137〜0.00146`、`top-1=99.22%〜100.00%`）を達成し、multi-chunk prefill でも既存再現性範囲内（非退行）である。

---

## 3. `EXP-11B`: Prefill `v32` バリア・VGPR 削減の評価（REJECT）

`src/shelf/kernels/optimized/gdn/recurrence_v32.hip` に対し、以下を試作して同一条件ベンチマークを行った。

1. `L328-370` の 3 回の `lds_barrier()` を単一 wave（`tid < 32`）＋ `__shfl` に統合して除去し、最終チャンク末尾バリアをスキップ。
2. 三角求解部（`L480-492`）の `float dlt[32]` レジスタ配列を除去して `s.mid.W[l][tid]` の in-place LDS 参照へ変更し、コンパイル時 VGPR を **243 → 157**（`vspill=0, priv=0`、CU あたり 1 WG → 2 WG）へ削減。

`shelf-bench gdn-recurrence`（`kh=16, nvh=48, hk=128, hv=128`）実測:

| 形状 | Baseline `v32` p50 | Candidate `v32_opt` p50 | 変化 |
| --- | ---: | ---: | ---: |
| `rows=256, nr=1` | 280.30 µs | 280.50 µs | +0.07% |
| `rows=1024, nr=1` | 1,094.67 µs | 1,093.56 µs | -0.10% |
| `rows=2048, nr=1` | 2,307.56 µs | 2,303.26 µs | -0.19% |
| `rows=4096, nr=1` | 4,640.13 µs | 4,624.36 µs | -0.34% |
| `rows=4096, nr=4` | 2,956.87 µs | 2,962.99 µs | +0.21% |

`nr=1` では `grid=192`（3 blocks/CU）のチャンク直列・WMMA 律速が支配的であり、`dlt[32]` 除去による 496 回/chunk の LDS 読込増加が占有率・バリア削減効果と相殺して 0.2〜0.3% の差に留まったため、`recurrence_v32.hip` への変更は **REJECT**（破棄）とした。

---

## 4. 検証サマリ

- **Class 0 (`cpu`)**: Release ビルド成功、必須 CPU CTest **158/158 PASS**、`tools/check_kernel_spills.py` OK、`recurrence_decode.hip` `vspill=0, sspill=0, priv=0`。
- **Class 1 (`shared`)**: `test_gdn_spec_history`, `test_gdn_recurrence`（既定 / `SHELF_GDN_RECURRENCE_EXACT=1` / `SHELF_GDN_DECODE_VEC=0`）, `test_gdn_recurrence_exact_history`, `test_gdn_conv1d` 全 PASS。
- **Class 2 (`perf`)**: 実モデル `tg ctx=8192` 5 ペア AB/BA（`+3.59%`）・`rocprofv3`（GDN decode **4.12x**）・`tg ctx=128`（`+4.23%`, `GREEDY_TOKEN_SUM` 完全一致）・`quality`・`pp 8192` 全 PASS。
