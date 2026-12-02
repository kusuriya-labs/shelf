# EXL3-INT8 (mul24) Prefill コア高速化（Qwen3.8-27B / gfx1201）

- 対象作業ブランチ: `exp/exl3-prefill-core`（ベース `ff5b44e9`）
- 対象ハードウェア / 環境: AMD Radeon AI PRO R9700 (`gfx1201`, `Cu_Count=64`, `Simd_Count=128`, Wave32, `Lds_Size_In_Kb=64`, `Max_Engine_Clk_Fcompute=2350 MHz`, `ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`), ROCm 10.2 (`AMD clang 24.0.0git`), `Release`, `SHELF_HIP_GRAPH=ON`, `shelf-lab` 排他 (`--class perf`) および共用 (`--class shared`) 実行
- 対象モデル: Qwen3.8-27B EXL3-INT8-4bpw-mul24 (`/home/homelab1/datapool/rocm-exl3-rdna2/models/qwen38-27b-exl3-4bpw-mul24`、全 64 層: GDN 48 層 + Full Attention 16 層、重み形式 `mul24` 自体は未変更)

## 結論

EXL3-INT8 (`mul24`) モデルの重み形式を変更せず、Track A 範囲（Prefill GEMM 本体 `8a8_rb32_gemmd` への置き換え、および正規化・残差加算・SwiGLU・GDN norm-gate・Attention sigmoid×mul への回転量子化 A3 融合）を実装した結果、以下を達成した。

- **E2E Prefill 高速化 (`--class perf`, R9700 排他)**:
  - `pp512`: `260.7600 ms` (`1963.49 tok/s`) → **`225.3325 ms` (`2272.20 tok/s`)**（`-35.43 ms`, **+15.72%**）
  - `pp2048`: `809.5770 ms` (`2529.72 tok/s`) → **`773.0458 ms` (`2649.26 tok/s`)**（`-36.53 ms`, **+4.73%**）
  - `pp4096`: `1640.3768 ms` (`2496.99 tok/s`) → **`1570.9194 ms` (`2607.39 tok/s`)**（`-69.46 ms`, **+4.42%**）
  - `pp8192`: `3400.2756 ms` (`2409.22 tok/s`) → **`3314.3159 ms` (`2471.70 tok/s`)**（`-85.96 ms`, **+2.59%**）
- **カーネル起動数・Track A 時間削減 (`rocprofv3 pp2048`)**:
  - 総起動数 **3,465 → 1,129（−2,336 起動、−67.42%）**
  - Track A カーネル合計時間 **`619.157 ms` → `570.951 ms`（−48.206 ms、−7.79%）**
  - `recon_x4` / `rowprepare` / `reset_slots` / `rotate_out_i32` / `swiglu_bf16` / `gdn_norm_gate` / `attn sigmoid+mul` の独立起動は **すべて 0 回** に削減（`execution_workspace_bytes` も増加なし）。
- **テスト・品質・非回帰**:
  - レジスタスピル検査 (`tools/check_kernel_spills.py`): **239 エントリすべて VGPR/SGPR spill `0` / private segment `0`**。
  - CPU CTest `162/162` PASS、詳細単体テスト `6/6` PASS、GPU EXL3 単体・CTest `15/15` + `test_exl3_mul24_linear` + `test_rmsnorm` + `test_elementwise` すべて PASS（skip 0）。
  - `tg ctx0` / `tg ctx2048` greedy 出力は Baseline と **完全ビット一致**（`GREEDY_TOKEN_SUM` `6368` / `1043576` 一致、`tg ctx0` `33.93 -> 33.81 tok/s`, `ctx2048` `33.25 -> 33.12 tok/s`）。
  - BF16 対比 KLD (`cases-v1` 2,632 位置): `mean_kld` `0.02074514` → **`0.02202412`**（`+0.001279`、`FLAG=1.0` の `0.02252466` より `-0.000501` 良好）、`top1_agreement` `0.948708` → **`0.940350`**。`8a8_rb32_gemmd` が外れ値行分割（flagged row fallback）を行わないため、特に `arithmetic_65`（`0.100726 -> 0.127353`, `top1 0.8769 -> 0.8462`）で `FLAG=1.0` と同等の KLD 上昇が見られる点には留意が必要である（必要時は `SHELF_EXL3_PREFILL_MODE=super64_gemmd` で切替可能）。

## 1. 基準プロファイル（Baseline: `ff5b44e9`）

`rocprofv3 --kernel-trace`（`pp2048 --prefill-chunk 2048 --kv-cache-dtype bf16 --warmup 1 --runs 1`、`job-20261202T024807Z-88d3783a`、最終 run のみ集計: 3,465 カーネル起動、GPU カーネル合計時間 `802.581 ms`、`shelf-bench` 報告 `gpu_ms_median=826.3765 ms`）の分析結果は以下の通りである。

- EXL3 Prefill GEMM 本体（`exl3_mul24_prefill_super64_kernel`、656 回）: `453.915 ms` (`56.56%`)
- 従来型 EXL3 周辺カーネル群:
  - `exl3_mul24_recon_x4_kernel` (400 回): `44.820 ms` (`5.58%`)
  - `exl3_mul24_rotate_quantize_rowprepare_kernel` (400 回): `36.115 ms` (`4.50%`)
  - `exl3_mul24_gemm_kernel` (400 flagged + 1 `lm_head`): `25.973 ms` (`3.24%`)
  - `exl3_mul24_rotate_out_i32_fused_f4_kernel` (400 回): `4.683 ms` (`0.58%`)
  - `exl3_mul24_reset_slots` (400 回): `0.729 ms` (`0.09%`)
- 独立起動されていた活性化・正規化前処理（Track A 範囲）:
  - `shelf_swiglu_bf16` (64 回): `22.141 ms` (`2.76%`)
  - `shelf_residual_add_bf16` (128 回): `12.430 ms` (`1.55%`)
  - `gdn_norm_gate` (48 回): `7.903 ms` (`0.98%`)
  - `shelf_rmsnorm_bf16_pf_oneplus` (129 回): `4.949 ms` (`0.62%`)
  - `shelf_mul_f32_f32_bf16` (16 回 `4.011 ms`) + `shelf_sigmoid_bf16_f32` (16 回 `1.479 ms`): `5.490 ms` (`0.68%`)
- Track A 対象小計: **`619.157 ms` (`77.15%`)**
- Track B / 外部カーネル小計（`gdn_recurrence` 48 回 `122.176 ms`, `attention_paged_prefill` 16 回 `26.884 ms`, `silu` 48 回 `11.628 ms`, `conv1d` 48 回 `9.110 ms`, `Cijk_` hipBLASLt BF16 96 回 `3.598 ms`, 等）: **`183.424 ms` (`22.85%`)**

Baseline の性能と品質（`cases-v1`, 2,632 位置対 BF16）:
- `job-20261202T024437Z-71fd1779`:
  - `pp512`: `260.7600 ms` (`1963.49 tok/s`)
  - `pp2048`: `809.5770 ms` (`2529.72 tok/s`)
  - `pp4096`: `1640.3768 ms` (`2496.99 tok/s`)
  - `pp8192`: `3400.2756 ms` (`2409.22 tok/s`)
  - `tg ctx0` (64 tokens, greedy): `1886.2682 ms` (`33.93 tok/s`, p50 `34.10 tok/s`, `GREEDY_TOKEN_SUM=6368`, `GREEDY_FIRST_TOKENS=198,1,198,1,198,1,198,1`)
  - `tg ctx2048` (64 tokens, greedy): `1925.0894 ms` (`33.25 tok/s`, p50 `33.49 tok/s`, `GREEDY_TOKEN_SUM=1043576`, `GREEDY_FIRST_TOKENS=248046,198,248045,248068,198,760,1156,369`)
- BF16 対比 KLD (`docs/perf/quality-bf16/`):
  - `B`（通常経路）: `mean_kld=0.02074514`, `top1_agreement=0.948708` (`195.96 s`)
  - `A-fused`（既存小規模融合比較）: `mean_kld=0.02117609`, `top1_agreement=0.947568` (`196.54 s`)

## 2. 設計と実装（Track A）

### 2.1 `8a8_rb32_gemmd` 統合 EXL3 Prefill GEMM カーネル
`src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip` に `exl3_mul24_prefill_8a8_rb32_gemmd_kernel<8, 8, 8u>`（`launch_exl3_mul24_prefill_8a8_rb32_gemmd`）を追加・既定化した。

- 従来経路では 1 回の `LINEAR_EXL3_INT8` にあたり、`rotate_quantize_rowprepare`（異常値フラグ検出＋32 スロット回転量子化）→ `super64` → `recon_x4`（flagged row 用重み再構成）→ `gemm_kernel`（flagged row 再計算）→ `rotate_out_i32_fused` → `reset_slots` と最大 6 回の起動と中間再構成を要していた。
- 新カーネルでは、CTAs 間で `ctl` 同期しながらオンデマンド重みデコード（`wdec_strip_4bit_g`）を行い、128 要素ブロックごとの INT8 スケール `Sa` を直接用いる。WMMA 累積には整数→浮動小数点バイアス（`kRbBias = 0x4B400000` / `12582912.0f`）を用いて、`RB_FLUSH=8u` ブロックごとに `fma(-kRbBiasF, corr[j], out)` でまとめて補正しつつ、出力 H128 回転・`svh` スケール・`bf16x2_rne_g` パックをエピローグで単一実行し、外れ値行専用のスロット分岐・`recon_x4`・`flagged gemm`・`rotate_out_i32_fused`・`reset_slots` を完全に廃止した。また、`exl3_mul24_norm_rotate_multi_kernel` や各融合プロデューサ先頭（`reset_ctl_if_first_block`）で `ctl` 配列を先頭ブロックのみゼロ初期化することで独立 `reset_slots` 起動も不要化した。
- LDS バンク衝突と VGPR 使用数のバランスを保ち（`kP=72u`, `uint2` ストア, `kPBM=128u`, `kPBN=128u`, VGPR `189`, VGPR/SGPR spill `0`, private segment `0`, LDS `19,460 B`）、2x4 WMMA + BF16 出力直書きを行う（`split_cols=false`）。

### 2.2 A3 融合プロデューサ（正規化・活性化・残差＋回転量子化）
`include/shelf/kernels/fused/exl3/rotate_quantize.h` および `src/shelf/kernels/fused/exl3/rotate_quantize.hip`、ディスパッチ層 `src/shelf/inference/execution/optimized_dispatch.hip` にて以下を統合した（`test_architecture_boundaries` `passed=1395 failed=0`）。

1. **Multi-plane Residual + RMSNorm + Rotate/Quantize 融合 (`exl3_mul24_norm_rotate_multi_kernel`, `<1..3, HAS_RESIDUAL>`)**:
   - Residual Add + `bf16_pf_oneplus` RMSNorm + 最大 3 平面（例: Attention `q_proj`/`k_proj`/`v_proj`、GDN `in_proj_qkv`/`in_proj_z`、MLP `gate_proj`/`up_proj`）への INT8 回転量子化（+ 必要時の `reset_ctl` 初期化）を単一カーネルで実行する。
   - **重要修正 (`norm_out` BF16 書き出し対応)**: 当初 `optimized_dispatch.hip` の `try_launch_exl3_norm_prefill_multi` は、`mxfp4_value_is_exclusive(...)` により下流に別消費者がある場合に融合をスキップしていたため、48 層ある GDN の `input_layernorm` 出力を後続の `in_proj_b`/`in_proj_a`（`LINEAR_BF16`, hipBLASLt）が参照するケースすべて（47 `residual_add` + 48 `rmsnorm_pf` + 96 `rotate_quantize_fast` = 191 起動）が未融合のまま残っていた。`norm_out`（オプショナル出力、exclusive 時は `nullptr`）と非重複チェックを追加し、`norm_out != nullptr` 時のみ正規化後 BF16 も同時に書き出すことで全 48 GDN 層でも安全に融合が成立するようにした。
2. **SwiGLU + Rotate/Quantize 融合 (`exl3_mul24_swiglu_rotate_f4_kernel`)**: `down_proj` 直前の `shelf_swiglu_bf16` + 回転量子化を単一起動化。
3. **GDN Norm/Gate + Rotate/Quantize 融合 (`exl3_mul24_gdn_norm_gate_rotate_f4_kernel`)**: `out_proj` 直前の `gdn_norm_gate` + 回転量子化を単一起動化。
4. **Attention Sigmoid * Mul + Rotate/Quantize 融合 (`exl3_mul24_attn_sigmoid_mul_rotate_f4_kernel`)**: Full Attention 16 層の `o_proj` 直前にある `sigmoid_bf16_f32` + `mul_f32_f32_bf16` + 回転量子化を単一起動化。
5. デバッグ／比較用切替: `SHELF_EXL3_PREFILL_MODE=super64_gemmd` により従来 `super64_gemmd` 経路へ切り替え可能。

## 3. 採用見送り・実験比較結果（Microbenchmarks & 品質実験）

| 実験 / 候補 | 主な実測値 | 却下・不採用理由 |
| --- | --- | --- |
| `SHELF_EXL3_INT8_FLAG=1.0` (`job-20261202T030327Z-da9044d2`, `939337dd`) | `pp2048` `798.9385 ms` (`-10.64 ms`), `mean_kld=0.02252466`, `top1=0.941109` (`arithmetic_65` KLD `0.1007 -> 0.1274`) | 速度改善が小さく、`top1` と特に `arithmetic_65` KLD が大幅悪化。 |
| `SHELF_EXL3_PREFILL_DENSE=999999` (`job-20261202T030408Z-67fcc1c7`) | `pp2048` `1808.1477 ms` (`1132.65 tok/s`) | 基準比 2.23 倍低速のため不採用。 |
| `hipBLASLt` INT8 GEMM (`baa3c188`, `84d999a0`) | ランダム入力 `GEMM only` で `433.72 ms` (`229.6 TOPS`) | これ単体に `rotate_out_i32`・転置・`recon` 等が別途加算され、さらに行単位量子化品質問題（`flagged row` 相当の品質劣化）を伴うため不採用。 |
| `8a8_wide_rb32_gemmd` (`84d999a0`) | `571.83 ms` (`174.2 TOPS`) | `bench_exl3_a3.s` 上で 24–25 本の VGPR spill が発生し大幅低速化。 |
| `8a8_rb32` で `col-split` (`1f0b0b74`) | `M=2048`: `no split` `583.92 ms` vs `col-split` `608.54 ms` (`+24.62 ms`) | `M=2048` で明確に退行（`+24.6 ms`）するため `split_cols=false` を採用。 |
| `kP=80 uint4` パディング (`job-20261202T032938Z-fdee1f51`) | `kP=72 wpe=8 uint2`: `520.29 ms` (`191.4 TOPS`) vs `kP=80 wpe=8 uint4`: `537.34 ms` (`185.4 TOPS`), `wpe=6 single_w`: `554.01 ms` | `kP=72 uint2` が `+17.05 ms` 速く占有率も良好なため `kP=72` を維持。 |
| `super64_gemmd` 単体 E2E 比較 (`job-20261202T032701Z-47fa426e`) | Phase 1 `pp2048`: `8a8_rb32+A3` 中央値 `784.2343 ms` (`min 774.5907 ms`) vs `super64_gemmd` `822.3937 ms` (`min 820.3945 ms`) | `8a8_rb32+A3` が実モデルで `-38.16 ms`（定常 `-45.8 ms`）優位。 |

## 4. 検証結果（最終コード）

### 4.1 ビルド・レジスタスピル検査・CPU テスト
- `tools/check_kernel_spills.py --build-dir build --list`（`job-20261202T035316Z-89f921d0`、`prefill_super64.hip` を `exl3_mul24_prefill_` へ拡張し、`rotate_quantize.hip` の `exl3_mul24_` を検査対象へ追加）: 全検査対象 239 エントリで **`OK`（VGPR/SGPR spill `0`、private segment `0`）**。
  - `exl3_mul24_prefill_8a8_rb32_gemmd_kernel`: VGPR `189`, spill `0`, SGPR `44`, spill `0`, priv `0`, LDS `19460`
  - `exl3_mul24_norm_rotate_multi_kernel`: VGPR `25 / 32 / 31`, spill `0`, SGPR `24..38`, spill `0`, priv `0`, LDS `16416`
  - `exl3_mul24_gdn_norm_gate_rotate_f4_kernel`: VGPR `29`, spill `0`, SGPR `21`, spill `0`, priv `0`, LDS `0`
  - `exl3_mul24_attn_sigmoid_mul_rotate_f4_kernel`: VGPR `23`, spill `0`, SGPR `20`, spill `0`, priv `0`, LDS `0`
  - `exl3_mul24_swiglu_rotate_f4_kernel`: VGPR `23`, spill `0`, SGPR `20`, spill `0`, priv `0`, LDS `0`
- `ctest --test-dir build -L "^cpu$" -LE optional --output-on-failure`（`job-20261202T035447Z-a8f83914`）: **162 / 162 PASS (`86.39 sec`)**。
- 詳細検証（`job-20261202T040503Z-891dca18`）: `test_exl3_mul24_codec_decode`, `test_exl3_mul24_workspace`, `test_exl3_variant`, `test_exl3_dispatch_decision`, `test_executor_footprint`, `test_architecture_boundaries`（`passed=1395 failed=0`）すべて PASS（6 / 6 PASS, `0.33 sec`）。

### 4.2 GPU 単体テスト（`--class shared`, R9700 4 GiB 枠, `contamination_flag=0`）
- `job-20261202T035747Z-5b9903e3`:
  - `./build/tests/test_exl3_mul24_linear`: **`ALL PASS`**（新規 `norm_out` BF16 ビット一致テスト含む）
  - `ctest --test-dir build -R exl3 -LE optional --output-on-failure`: **`15 / 15` PASS (`30.82 sec`, skip 0)**（`test_inkling2_exl3_gpu`, `test_exl3_mul24_tp`, `test_plamo_exl3_projection`, `test_plamo_exl3_prefill`, `test_qwen35moe_exl3` 含む）
- `job-20261202T040132Z-7c5bacba`:
  - `ctest --test-dir build -R "^(test_rmsnorm|test_elementwise)$" --output-on-failure`: **`2 / 2` PASS (`6.48 sec`)**

### 4.3 品質基準データ（対 BF16、`cases-v1` 2,632 位置、`--context 256`）

#### 全体比較
| 構成 | `mean_kld` | `top1_agreement` | `arithmetic_65` KLD / top1 | 計測時間 |
| --- | ---: | ---: | ---: | ---: |
| Baseline `B` | `0.02074514` | `0.948708` | `0.100726 / 0.8769` | `195.96 s` |
| `A-fused` | `0.02117609` | `0.947568` | `0.100726 / 0.8769` | `196.54 s` |
| `SHELF_EXL3_INT8_FLAG=1.0` (`939337dd`) | `0.02252466` | `0.941109` | `0.127353 / 0.8462` | `198.60 s` |
| **Final (`after_rb32_a3`, `ea9ce524`)** | **`0.02202412`** | **`0.940350`** | `0.127353 / 0.8462` | `189.57 s` |

#### 全 8 ケース内訳（`mean_kld / top1_agreement`）
| ケース | `B` | `A-fused` | `FLAG=1.0` | **Final (`after_rb32_a3`)** |
| --- | ---: | ---: | ---: | ---: |
| `en_prose_129` | `0.079034 / 0.8605` | `0.079034 / 0.8605` | `0.081801 / 0.8295` | `0.081801 / 0.8295` |
| `ja_prose_129` | `0.023063 / 0.9380` | `0.023063 / 0.9380` | `0.023570 / 0.9380` | `0.023570 / 0.9380` |
| `zh_tech_257` | `0.017454 / 0.9300` | `0.017236 / 0.9261` | `0.018955 / 0.9300` | `0.018088 / 0.9377` |
| `rust_code_257` | `0.023268 / 0.9300` | `0.023796 / 0.9416` | `0.025320 / 0.9222` | `0.023566 / 0.9300` |
| `python_code_513` | `0.018292 / 0.9513` | `0.017386 / 0.9454` | `0.019760 / 0.9318` | `0.018894 / 0.9357` |
| `sql_code_1025` | `0.011374 / 0.9659` | `0.012046 / 0.9649` | `0.011812 / 0.9639` | `0.011914 / 0.9551` |
| `arithmetic_65` | `0.100726 / 0.8769` | `0.100726 / 0.8769` | `0.127353 / 0.8462` | `0.127353 / 0.8462` |
| `structured_257` | `0.013136 / 0.9805` | `0.016366 / 0.9767` | `0.014754 / 0.9805` | `0.013567 / 0.9844` |

### 4.4 E2E 性能比較（Baseline vs Final、`--class perf`, R9700 排他, `contamination_flag=0`）
Baseline は `job-20261202T024437Z-71fd1779`、Final は `job-20261202T035822Z-0d2a05b0`。両者とも `/tmp/shelf-prefill-32768.psktok`、`--kv-cache-dtype bf16 --device 0 --warmup 1`、`pp` は `--runs 5`、`tg` は `--mode greedy --tokens 64 --compute-logits 1` の同条件で実行した。

#### Prefill（`pp`）および実行ワークスペース
| 長さ | Baseline GPU 中央値 / tok/s | Final GPU 中央値 / tok/s | 差分 (ms) | スループット変化 | `execution_workspace_bytes` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp512` | `260.7600 ms` (`1963.49 tok/s`) | `225.3325 ms` (`2272.20 tok/s`, min `222.5161`) | `-35.4275 ms` | **+15.72%** | `393,089,024`（不変） |
| `pp2048` | `809.5770 ms` (`2529.72 tok/s`) | `773.0458 ms` (`2649.26 tok/s`, min `772.0854`) | `-36.5312 ms` | **+4.73%** | `741,746,688`（不変） |
| `pp4096` | `1640.3768 ms` (`2496.99 tok/s`) | `1570.9194 ms` (`2607.39 tok/s`, min `1566.0563`) | `-69.4574 ms` | **+4.42%** | `1,259,096,064`（不変） |
| `pp8192` | `3400.2756 ms` (`2409.22 tok/s`) | `3314.3159 ms` (`2471.70 tok/s`, min `3287.8782`) | `-85.9597 ms` | **+2.59%** | `2,293,794,816`（不変） |

#### Decode（`tg`、greedy 64 tokens 非回帰・出力一致確認）
| 条件 | Baseline GPU / tok/s (p50) | Final GPU / tok/s (p50) | `GREEDY_TOKEN_SUM` | `GREEDY_FIRST_TOKENS` |
| --- | ---: | ---: | ---: | --- |
| `tg ctx0` | `1886.2682 ms` / `33.93` (`34.10`) | `1892.7860 ms` / `33.81` (`33.98`) | `6368` → `6368`（一致） | `198,1,198,1,198,1,198,1`（一致） |
| `tg ctx2048` | `1925.0894 ms` / `33.25` (`33.49`) | `1932.4103 ms` / `33.12` (`33.35`) | `1043576` → `1043576`（一致） | `248046,198,248045,248068,198,760,1156,369`（一致） |

### 4.5 `rocprofv3 --kernel-trace`（`pp2048 --prefill-chunk 2048 --warmup 1 --runs 1`）
Baseline は `job-20261202T024807Z-88d3783a`（`shelf-bench` 報告 `826.3765 ms`）、Final は `job-20261202T035822Z-0d2a05b0`（同 `783.0561 ms`）。いずれも最終 `embedding` 以降の単一計測 run（run 0）全区間を集計した。総起動数は **3,465 → 1,129（−2,336 起動、−67.42%）**、Track A カーネル時間合計は **`619.157 ms` → `570.951 ms`（−48.206 ms、−7.79%）** へ減少した。

| カーネル分類（Track A / 外部） | Baseline 回数 / ms | Final 回数 / ms | 差分 (ms) |
| --- | ---: | ---: | ---: |
| `exl3_mul24_prefill_super64_kernel` | 656 / `453.915` | 0 / `0.000` | `-453.915` |
| `exl3_mul24_prefill_8a8_rb32_gemmd_kernel` | 0 / `0.000` | 400 / `513.429` | `+513.429` |
| `exl3_mul24_recon_x4_kernel` | 400 / `44.820` | 0 / `0.000` | `-44.820` |
| `exl3_mul24_rotate_quantize_rowprepare_kernel` | 400 / `36.115` | 0 / `0.000` | `-36.115` |
| `exl3_mul24_gemm_kernel`（flagged + `lm_head`） | 401 / `25.973` | 1 / `1.542` | `-24.431` |
| `exl3_mul24_rotate_out_i32_fused_f4_kernel` | 400 / `4.683` | 0 / `0.000` | `-4.683` |
| `exl3_mul24_reset_slots` | 400 / `0.729` | 0 / `0.000` | `-0.729` |
| `exl3_mul24_norm_rotate_multi_kernel`（`<2,true>` 64 / `<2,false>` 48 / `<3,false>` 16） | 0 / `0.000` | 128 / `18.347` | `+18.347` |
| `shelf_swiglu_bf16` → `exl3_mul24_swiglu_rotate_f4_kernel` | 64 / `22.141` | 64 / `22.016` | `-0.125` |
| `gdn_norm_gate` → `exl3_mul24_gdn_norm_gate_rotate_f4_kernel` | 48 / `7.903` | 48 / `7.124` | `-0.779` |
| `attn_sigmoid` + `mul` → `exl3_mul24_attn_sigmoid_mul_rotate_f4_kernel` | 32 / `5.490` | 16 / `2.155` | `-3.335` |
| `shelf_residual_add_bf16` | 128 / `12.430` | 64 / `6.323` | `-6.107` |
| `shelf_rmsnorm_bf16_pf_oneplus` | 129 / `4.949` | 1 / `0.006` | `-4.942` |
| `exl3_mul24_rotate_out_f4` + `rotate_quantize` (`lm_head` 系) | 2 / `0.009` | 2 / `0.009` | `0.000` |
| **Track A 小計** | **3,060 / `619.157`** | **724 / `570.951`** | **`-48.206`** |
| Track B / 外部カーネル小計（`gdn_recurrence` 48 `138.321 ms`, `attention` 16 `28.770 ms`, 等） | 405 / `183.424` | 405 / `201.712` | `+18.288` |
| **全カーネル合計** | **3,465 / `802.581`** | **1,129 / `772.663`** | **`-29.918`** |

(`norm_out` 書き出し対応により 48 GDN 層すべての `input_layernorm` も融合され、`exl3_mul24_rotate_quantize_fast_f4_kernel` の起動数は `0`、単独 `shelf_rmsnorm_bf16_pf_oneplus` も `lm_head` 直前の 1 回のみへ削減された。)

## 5. `shelf-lab` ジョブ証跡（すべて `contamination_flag=0`）

| 区分 | `shelf-lab` ジョブ ID |
| --- | --- |
| Baseline E2E (`pp512/2048/4096/8192`, `tg ctx0/2048`) | `job-20261202T024437Z-71fd1779` |
| Baseline `rocprofv3` (`pp2048`) | `job-20261202T024807Z-88d3783a` |
| 却下実験 `FLAG=1.0` 速度 / KLD | `job-20261202T030327Z-da9044d2` / `job-20261202T030507Z-939337dd` |
| 却下実験 `PREFILL_DENSE=999999` | `job-20261202T030408Z-67fcc1c7` |
| Microbenchmarks (`a1..a4`, `a3_prod`, `a5 kP=80 vs 72`) | `job-20261202T025316Z-baa3c188`, `job-20261202T025645Z-81a60916`, `job-20261202T030252Z-84d999a0`, `job-20261202T030821Z-1f0b0b74`, `job-20261202T031407Z-583d928a`, `job-20261202T032938Z-fdee1f51` |
| Phase 1 `pp2048` vs `super64_gemmd` | `job-20261202T032701Z-47fa426e` |
| 最終コード ビルド・レジスタスピル検査 (`check_kernel_spills.py`) | `job-20261202T035316Z-89f921d0` |
| 最終コード CPU CTest (`162/162`) / 詳細検証 (`6/6`) | `job-20261202T035447Z-a8f83914` / `job-20261202T040503Z-891dca18` |
| 最終コード GPU EXL3 単体 & CTest (`15/15`) | `job-20261202T035747Z-5b9903e3` |
| 最終コード GPU `test_rmsnorm` + `test_elementwise` (`2/2`) | `job-20261202T040132Z-7c5bacba` |
| 最終コード E2E (`pp512..8192`, `tg ctx0/2048`) + `rocprofv3` | `job-20261202T035822Z-0d2a05b0` |
| 最終コード KLD (`cases-v1` vs BF16) | `job-20261202T035828Z-ea9ce524` |

## 6. 変更ファイル一覧（Track A 範囲限定）

- `include/shelf/kernels/optimized/linear/exl3_mul24.h`
- `src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip`
- `include/shelf/kernels/fused/exl3/rotate_quantize.h`
- `src/shelf/kernels/fused/exl3/rotate_quantize.hip`
- `src/shelf/inference/execution/optimized_dispatch.hip`
- `tests/kernels/linear/test_exl3_mul24_linear.hip`
- `tools/check_kernel_spills.py`
- `docs/research/20261202/exl3_prefill_core_opt.md`（本レポート）

Track B（GDN / Attention カーネル）・`fixedcost_lucebox.hip`・`mul24` 重みファイルおよび `~/reference/` には一切変更を加えていない。
