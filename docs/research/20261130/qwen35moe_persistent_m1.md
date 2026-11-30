# Qwen3.5-35B-A3B EXL3-INT8 向け Persistent-M1 MoE Megakernel 実機検証

- 実験 ID: `exp-megakernel-m1`
- 対象 Issue: `jyohukuchan/shelf-swarm-lab#1`
- 基点 `main`: `b5e873ed`
- 実装コミット: `63feee19`（Base-Opt）、`92a1d570`（Persistent-M1）
- 判定: **ACCEPT**

## 概要と判定根拠

Qwen3.5-35B-A3B EXL3-INT8（mul24、`num_experts=256`、`top_k=8`、`hidden_size=2048`、`moe_intermediate_size=512`）の `B=1` decode において、MoE サブブロック 16 dispatch（Router GEMV → Router Plan Scan/Scatter → Routed Gate/Up → SwiGLU → Routed Down → Shared Gate/Up/SwiGLU/Down → Shared Scale Linear/Sigmoid → MoE Combine → Residual Add）を単一 persistent kernel（`launch_moe_b1_persistent_m1`、`grid=64`、`block=256`）へ統合した。

R9700（`gfx1201`）上の実測で以下を確認したため **ACCEPT** とする。

1. **数値・生成の完全一致**: 単体テスト `test_moe_persistent_m1` で `bit_diff=0/2048`, `max_abs=0`、`shelf-bench quality`（256 pos、`Unfused` 基準）で `QUALITY_KL_MEAN=0`, `QUALITY_LOGIT_MAX_ABS_DELTA=0`, `QUALITY_TOP1_AGREEMENT=1`, `QUALITY_TOP5_OVERLAP=1` を達成。`tg`（256 tokens greedy）全 run の `GREEDY_TOKEN_SUM` も完全一致した。
2. **E2E decode 高速化**: Graph ON（`build/`）5 ペア AB/BA で `Base-Opt` 中央値 `107.97 tok/s` に対し `Persistent-M1` 中央値 `130.18 tok/s`（**1.2057 倍 / +20.57%**、run 間ばらつき `0.21%`）。Graph OFF（`build-nograph/`）5 ペア AB/BA で `95.90 tok/s` に対し `120.36 tok/s`（**1.2551 倍 / +25.51%**、run 間ばらつき `19.41% < 30%`）。
3. **非退行**: `pp`（512 tokens）および `batch`（`B=4`, `B=8`）で退行なし。CPU CTest（158 required PASS）・`check_kernel_spills.py`（OK）・GPU 単体テスト（`test_moe_persistent_m1`, `test_qwen35moe_exl3` PASS）をすべて満たした。

---

## 設計概要

- **構成**: `include/shelf/kernels/fused/moe/persistent_m1.h` / `src/shelf/kernels/fused/moe/persistent_m1.hip` / `src/shelf/inference/execution/moe_dispatch.hip` / `src/shelf/runtime/executor.hip`
- **実行切替**: `SHELF_MOE_PERSISTENT=0` で `Base-Opt`（`SHELF_MOE_B1_OPT=1`）へフォールバック、未指定または `1` で `Persistent-M1` を有効化。
- **制御構造体 `MoePersistentCtrl`**:
  - 64 CTA 常駐の epoch-based `grid_barrier`（`arrival`, `flag`, `plan_ready`）と動的ワークキュー（`queue_p1`, `queue_p2`）を保持。
  - `router_logits[256]` および `shared_logit` を制御構造体内に配置し、workspace 上の中間バッファ再利用によるエイリアス衝突を回避。
- **4 フェーズ単一カーネル実行**:
  1. **Phase 0**: 64 CTA が各 4 行分（計 256 エキスパート）の Router GEMV を実行し、CTA 0 warp 4 が Shared Scale GEMV を並行実行。
  2. **Phase 1**: CTA 0 が `run_one_row_router_plan`（top-8 softmax・昇順ソート・plan 配列構築）を実行する間に、CTA 1..8 が Shared Gate/Up GEMM（N-major、`n_block=0..3` × 2）を先行実行。`plan_ready` 解放後、全 64 CTA で Routed Gate/Up（K-major、`8 × 8 = 64` タイル）を動的取得・実行。
  3. **Phase 2**: 全 64 CTA で Shared Down（N-major、16 タイル）および Routed Down（K-major、`8 × 16 = 128` タイル）を SwiGLU 融合付きで動的実行。
  4. **Phase 3**: 全 64 CTA（各 32 要素）で top-8 昇順マージ・`shared_gate` 乗算加算・BF16 丸め・Residual Add を実行し `layer_output` へ出力。

---

## 精度完全一致（`KL=0` / `LOGIT_MAX_ABS_DELTA=0`）の修正根拠

初期試作時の `quality` 比較（256 pos）では、`Persistent-M1` は `Unfused` に対し `QUALITY_KL_MEAN=0.00242012879`・`QUALITY_TOP1_AGREEMENT=0.98828125`・`QUALITY_LOGIT_MAX_ABS_DELTA=7.04245543` の乖離を生じていた。原因を切り分け、以下の 6 点を修正したことで `Unfused` と **bit-exact 一致**（`QUALITY_KL_MEAN=0`, `QUALITY_LOGIT_MAX_ABS_DELTA=0`）に到達した。

1. **N-major Shared Expert の FMA 縮約防止と積の結合順固定**
   - `gemm_exl3_k2048_n128<true>` / `gemm_exl3_swiglu_k512_n128<true>` の `input * suh`、`swiglu * suh`、`acc * kExl3Int8GridStep` に `fp_barrier`（`asm("" : "+v"(x))`）を入れ、後続 FWHT バタフライや加算への FMA 縮約を禁止した。
   - 出力スケール乗算を `v * scale * svh` から `(v * scale) * svh` に固定し、既存 `exl3_mul24` カーネルと丸め順を揃えた。
2. **量子化除算の丸め一致（`__fdiv_rn`）**
   - `quantize_chunk_128<true>`（N-major 側）で `v * (1.0f / scale)` ではなく `__fdiv_rn(v, scale)` を使用し、既存 `exl3_mul24_rotate_quantize` との 1-ULP 境界差を解消した。
3. **Shared Gate/Up の split-K=2 加算順の一致**
   - 既存 `exl3_mul24_gemm` が `exl3_mul24_gemm_splits(split_rows, 512, 2048, shared_gu_scratch_rows, 4)` に従って `k_splits=2` で中間和を統合するのに合わせ、`args.shared_gate_up_splits` を渡して `kc == 6` で前半部分和 `acc_split0` を確定・スケーリングし、最後に `acc_split0[j] + v1` で合算する構成へ一致させた。
4. **`shared_logit` の BF16 丸め整合**
   - Graph 上で Shared Scale の `LINEAR_BF16` 出力スロット（`d12.output_slots[0]`）が BF16 型である場合、`SIGMOID` 入力前に BF16 丸めが入る。`args.shared_logit_bf16` を追加し、`__bfloat162float(__float2bfloat16(val))` を適用して一致させた。
5. **`router_logits` の `MoePersistentCtrl` 隔離**
   - プログラム上で死ぬ中間スロット `v_logits`（`d0.output_slots[0]`）が後続バッファや `layer_output` と同一メモリへ割り当てられる場合に備え、カーネル内の logit 読み書き先を `args.ctrl->router_logits[256]` へ移し、`executor.hip` の `MoePersistentCtrl` 確保サイズも拡張した。
6. **`moe_dispatch.hip` のエイリアス判定整理**
   - 上記隔離に伴い `s_logits` の重複拒否を外し、代わりに `plan_range`・`s_rd`・`s_sd` と `s_out`（および scratch 群）の非重複チェックを明確化した。

---

## 再現条件

| 項目 | 条件 |
| --- | --- |
| GPU / 実行環境 | AMD Radeon AI PRO R9700 (`gfx1201`), `shelf-lab` 経由で排他実行（`TP=1, EP=1`） |
| ビルド | `build/` (`CMAKE_BUILD_TYPE=Release`, `SHELF_HIP_GRAPH=ON`), `build-nograph/` (`SHELF_HIP_GRAPH=OFF`), ROCm `/opt/rocm/core-10.2` |
| モデル | `/home/homelab1/datapool/ai_models/safetensors/Qwen3.5-35B-A3B-EXL3-INT8-mul24-E4Q-colab` (`exl3` v1.5.0, `bits=4.0`, `head_bits=6`, `codebook="mul1"`) |
| コーパス (`quality` / `pp` / `tg` 追加検証) | `/tmp/qwen35moe_corpus.psktok` (7,898 tokens, SHA-256: `8d3fb5514584072bfc747ed4755785c7778a7f03ee1ee72c10c698a0fa9f1a2b`) |
| 測定原則 | [docs/perf/methodology.md](../../perf/methodology.md) に従う（5 ペア AB/BA 交互実行、warmup=1、run 間ばらつき 30% 未満確認） |

---

## 検証結果

### 1. ビルド・CPU 必須テスト・Spill Check・GPU 単体テスト

| チェック項目 | 実行クラス | 結果 | 備考 |
| --- | --- | --- | --- |
| `cmake --build build` / `build-nograph` | `cpu` | **PASS** | 警告・エラーなし |
| `ctest --test-dir build -L cpu` | `cpu` | **PASS** | 162 件中 160 件 PASS（158 `required` 全 PASS、2 `external_files` optional skip: `test_plamo3_checkpoint`, `test_qwen4exp_ple_prefetch`） |
| `python3 tools/check_kernel_spills.py --build-dir build` | `cpu` | **PASS** | `kernel spill / private segment contract: OK` |
| `test_moe_persistent_m1` | `shared` (`vram=4GB`) | **PASS** | `Single-layer parity vs ref: bit_diff=0/2048 max_abs=0`、2 層 Graph replay 一致確認 |
| `test_qwen35moe_exl3` | `shared` (`vram=4GB`) | **PASS** | `PASS: 0 failures` |

### 2. 品質評価（`shelf-bench quality`, Graph ON, 256 pos, `context=128`, `bf16` KV）

基準 dump: `SHELF_MOE_PERSISTENT=0 SHELF_MOE_B1_OPT=0`（`Unfused`）

| 候補 | `PPL_BASELINE` | `PPL_CANDIDATE` | `PPL_DELTA_PCT` | `KL_MEAN` | `TOP1_AGREEMENT` | `TOP5_OVERLAP` | `LOGIT_MAX_ABS_DELTA` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base-Opt` (`SHELF_MOE_PERSISTENT=0`) | 3.46241675 | 3.46241675 | 0 | **0** | **1** | **1** | **0** |
| `Persistent-M1` (`SHELF_MOE_PERSISTENT=1`) | 3.46241675 | 3.46241675 | 0 | **0** | **1** | **1** | **0** |

### 3. `shelf-bench tg` 5 ペア AB/BA 計測（`--mode greedy --context 128 --tokens 256 --warmup 1 --kv-cache-dtype bf16`）

#### Graph ON（`./build/shelf-bench`）

全 10 run で `GREEDY_TOKEN_SUM=25472`・`GREEDY_FIRST_TOKENS=198,1,198,1,198,1,198,1` が完全一致。

| Pair | 実行順 | `Base-Opt` (`tok/s`) | `Base-Opt` p50 (`tok/s`) | `Persistent-M1` (`tok/s`) | `Persistent-M1` p50 (`tok/s`) | 倍率 (`Cand/Base`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A → B | 108.19 | 108.75 | 130.18 | 130.80 | 1.2033x |
| 2 | B → A | 107.97 | 108.54 | 130.28 | 130.93 | 1.2066x |
| 3 | A → B | 108.03 | 108.62 | 130.01 | 130.73 | 1.2035x |
| 4 | B → A | 107.89 | 108.60 | 130.26 | 130.85 | 1.2073x |
| 5 | A → B | 107.17 | 108.14 | 130.10 | 130.72 | 1.2140x |
| **中央値** | — | **107.97** | **108.60** | **130.18** | **130.80** | **1.2057x (+20.57%)** |

- run 間ばらつき (`(max - min) / max`): `Base-Opt` **0.94%**、`Persistent-M1` **0.21%**（30% 未満）。

#### Graph OFF（`./build-nograph/shelf-bench`）

全 10 run で `GREEDY_TOKEN_SUM=25472`・`GREEDY_FIRST_TOKENS=198,1,198,1,198,1,198,1` が完全一致。

| Pair | 実行順 | `Base-Opt` (`tok/s`) | `Base-Opt` p50 (`tok/s`) | `Persistent-M1` (`tok/s`) | `Persistent-M1` p50 (`tok/s`) | 倍率 (`Cand/Base`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | A → B | 93.60 | 95.10 | 120.36 | 120.48 | 1.2859x |
| 2 | B → A | 96.09 | 96.21 | 120.42 | 120.55 | 1.2532x |
| 3 | A → B | 95.90 | 96.04 | 120.46 | 120.57 | 1.2561x |
| 4 | B → A | 95.94 | 96.04 | 97.08 | 106.64 | 1.0119x |
| 5 | A → B | 92.84 | 95.81 | 120.11 | 120.27 | 1.2937x |
| **中央値** | — | **95.90** | **96.04** | **120.36** | **120.48** | **1.2551x (+25.51%)** |

- run 間ばらつき (`(max - min) / max`): `Base-Opt` **3.38%**、`Persistent-M1` **19.41%**（Pair 4 の単発揺らぎを含むが 30% 未満）。

#### 自然コーパス `tg` 一致確認（`--tokens-file /tmp/qwen35moe_corpus.psktok`, Graph ON）

- `Base-Opt`: `GREEDY_TOKEN_SUM=1615338`、`GREEDY_FIRST_TOKENS=606,1622,1257,16884,816,8,313,198`、`108.01 tok/s`（p50: `108.52 tok/s`）
- `Persistent-M1`: `GREEDY_TOKEN_SUM=1615338`、`GREEDY_FIRST_TOKENS=606,1622,1257,16884,816,8,313,198`、`130.01 tok/s`（p50: `130.70 tok/s`、**+20.37%**）

### 4. 非退行確認（`pp` 512 tokens / `batch` B=4, B=8, Graph ON）

| ベンチマーク | 条件 | `Base-Opt` | `Persistent-M1` | 変化 |
| --- | --- | --- | --- | --- |
| `shelf-bench pp` | 512 tokens, runs=5, warmup=1 | `gpu_ms_median=109.9113` (`4658.30 tok/s`) | `gpu_ms_median=109.7833` (`4663.73 tok/s`) | **+0.12%（非退行）** |
| `shelf-bench batch` | `B=4`, prefix=512, suffix=8, max_new=32, warmup=1 | `step_tokens=3154, steps=53, wall_ms=2285.2` | `step_tokens=3154, steps=53, wall_ms=2025.1` | **-11.38% wall_ms**（`GEN[0..3]` 完全一致） |
| `shelf-bench batch` | `B=8`, prefix=512, suffix=8, max_new=32, warmup=1 | `step_tokens=5251, steps=78, wall_ms=2923.2` | `step_tokens=5251, steps=78, wall_ms=2786.8` | **-4.67% wall_ms**（非退行） |
