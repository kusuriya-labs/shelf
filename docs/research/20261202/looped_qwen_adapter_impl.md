# 後付け中間層ループ（`jasontitus/loopedqwen v3.1`）＋ `<think>` ゲート付き LoopCD-Hidden ＋ 1-pass DFlash2 並列ツリー Verify 実装・検証記録

YASAKANI 論文（`yasakani_looped_spec.txt`）および MIT ライセンスの公開アダプタ [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen)（`v3.1/ckpt_200.safetensors`, 251.49 MB / 239.84 MiB, F32 682 テンソル）に基づく後付け中間層ループ推論を `shelf` へ統合し、`Qwen3.8-27B-EXL3-INT8-4bpw`（`qwen38-27b-exl3-4bpw-mul24`）と無改造 1-pass DFlash2 ドラフタを用いた R9700 実機検証を行う。

## 1. アーキテクチャと数式仕様

### 1.1 アダプタ構成と Eq. (6) Slot Clamping

- **チェックポイント配置先**: `loopedqwen-v3.1/ckpt_200.safetensors`（SHA256 先頭 `f2f8e31f596384ce` 一致確認済み）および `ckpt_200.json`。
- **対象ブロック構造**: Qwen3.8-27B（$L_0 = 64$, 3:1 GDN:Attention 構成, `hidden=5120`, `intermediate=17408`）を以下の 3 区間へ分割し、実効層数 $L_{\text{eff}}(T) = 64 + 16(T - 1)$ を構成する。
  - **Prelude**: layers `[0, 24)`（アダプタなし）
  - **Middle Core**: layers `[24, 40)`（16 層: GDN 12 層 + Attention 4 層）を $T \ge 1$ 回反復。追加パス $e = 0 \dots T-2$ の先頭に `WorkspaceEntry`（rank `128`）、各 Core 層前に `CrossPassMixer`（rank `128`）、対象 Linear 後に rank-16 LoRA（`lora_alpha=32.0`, スケール $\alpha / r = 2.0$）を適用する。
  - **Coda**: layers `[40, 64)`（先頭 `coda_lora_layers = 12` 層 `[40, 52)` に対象 Linear の rank-16 LoRA を適用）
- **Slot Clamping（Eq. 6）**: 学習済みスロット（$T_{\max} = 4$、すなわち $T_{\max} - 2 = 2$ を上限）に対し、追加パス番号 $e \in \{0, \dots, T-2\}$ から以下で射影スロット $\hat{p}$・残余パススロット $\hat{q}$ をロード時に事前畳み込み（F32 デバイス定数化）する：
  $$\hat{p} = \min(e,\, T_{\max} - 2), \qquad \hat{q} = \min(T - 2 - e,\, T_{\max} - 2)$$
  - `WorkspaceEntry`: $\tanh(g_{\text{state}})$・$g_{\text{mix}}$ を事前計算し、直前パス末尾 $m_{\text{prev}}$ と Prelude 出力 `anchor` を正規化・低ランクゲート合成して次パス入力を構成。
  - `CrossPassMixer`: $\gamma = \gamma_{\mathrm{base}} + \Delta_{\text{pass}} + \Delta_{\text{rem}}$、$\delta\kappa$ を事前合成して現層入力と $m_{\text{prev}}$ を混合。
  - `LoRA`: $(1 + \Delta_{\text{pass}} + \Delta_{\text{rem}}) \cdot (\alpha / r)$ を F32 ゲート配列として保持。

### 1.2 独立 KV / GDN 状態スロットと DFlash2 Tap 接続

- `lower_to_primitives.cpp` にて、$T = 1$（または `--loop-adapter` 未指定時）は従来の単一パス lowering・HIP Graph・KV/GDN 配置を一切変更しない（ゼロオーバーヘッド保証）。
- $T \ge 2$ では各ループパスごとに独立した論理 KV 層インデックス（計 $16 + 4(T - 1)$ 層）および論理 GDN 層インデックス（計 $48 + 12(T - 1)$ 層）を割り当て、`PagedKVPool`（BF16 / `octave:c5v5` 対応）および `GdnStatePool`（投機 Verify 用 `compact_log` 復元・ロールバック対応）で管理する。
- DFlash2 ドラフタの `target_hidden_taps` が Core 区間 `[core_start, core_end)` 内を指す場合は、最終 Core パス（`pass == T - 1`）の出力を接続し、既存 1-pass DFlash2 ドラフタを無改造のまま利用する。

### 1.3 `<think>` ゲート付き LoopCD-Hidden（Tree-Exact・HIP Graph 安全）

- Core ループ完了直後、直前パス出力 $m^{(T-2)}$ と最終パス出力 $m^{(T-1)}$ に対して LoopCD-Hidden（Eq. 7–8）を適用する：
  $$\tilde{h}_m = m_m^{(T-1)} + \alpha \bigl(m_m^{(T-1)} - m_m^{(T-2)}\bigr), \qquad h_m^{\text{cd}} = \frac{\|m_m^{(T-1)}\|_{\text{rms}}}{\|\tilde{h}_m\|_{\text{rms}} + \epsilon}\,\tilde{h}_m$$
  既定値（`--loop-cd-alpha < 0`）では論文通り $T \ge 3$ で $\alpha = 0.15$、$T \le 2$ で $\alpha = 0.0$ とする。
- **HIP Graph 安全な状態機械**:
  - `looped_think_mask_kernel` がバッチ行 `[0, M)` ごとの `<think>`（ID `248068`）・`</think>`（ID `248069`）および `tree_row_parent` をデバイス側で評価し、`include_end_token = false`（`</think>` トークン自身も非適用）で $\mu_m \in \{0, 1\}$ を生成する。
  - `looped_cd_hidden_kernel` は $\mu_m = 1$（または `--loop-gate always`）の行のみ上記外挿を適用し、prefill でも同じゲートを評価し、対象外の行では最終パスの出力をそのまま渡す。
  - 通常 Decode（非 Verify）ステップは最終行の状態を自動更新し、DFlash2 Verify 完了後は `commit_loop_think_row` が受理末尾行 $m^*$ の状態を `loop_think_state[slot]` へ確定する。Prefix Cache ヒット時は `scan_loop_think_state` でプロンプト由来初期状態を復元する。

### 1.4 変更ファイル一覧

| コンポーネント | 主なファイル |
| --- | --- |
| `<think>` 状態・Eq. (6) 計算ヘルパ | [loop_gate.h](../../../include/shelf/runtime/loop_gate.h) |
| Looped アダプタローダ & 事前畳み込み | [looped_adapter.h](../../../include/shelf/models/qwen35/model/looped_adapter.h), [looped_adapter.cpp](../../../src/shelf/models/qwen35/model/looped_adapter.cpp) |
| HIP カーネル・Dispatch・プリミティブ | [looped_qwen.h](../../../include/shelf/kernels/fused/looped_qwen.h), [looped_qwen.hip](../../../src/shelf/kernels/fused/looped_qwen.hip), [looped_qwen_dispatch.h](../../../include/shelf/inference/execution/looped_qwen_dispatch.h), [looped_qwen_dispatch.hip](../../../src/shelf/inference/execution/looped_qwen_dispatch.hip) |
| Lowering・Executor・DFlash2 / Batcher 連携 | [lower_to_primitives.cpp](../../../src/shelf/models/qwen35/model/lower_to_primitives.cpp), [executor.hip](../../../src/shelf/runtime/executor.hip), [dflash2_spec_decoder.cpp](../../../src/shelf/runtime/dflash2_spec_decoder.cpp), [continuous_batcher.cpp](../../../src/shelf/runtime/continuous_batcher.cpp) |
| セッション・CLI・Bench・サーバ・正本ドキュメント | [compute_session.hip](../../../src/shelf/engine/compute_session.hip), [compute_cli.cpp](../../../src/apps/compute/compute_cli.cpp), [tg.hip](../../../src/apps/bench/tg.hip), [shelf_server.py](../../../src/apps/server/shelf_server.py), [compute.md](../../../docs/user/compute.md), [server.md](../../../docs/user/server.md), [bench.md](../../../docs/user/bench.md), [qwen35.md](../../../docs/developer/qwen35.md) |
| 単体テスト | [test_looped_qwen_contract.cpp](../../../tests/unit/test_looped_qwen_contract.cpp), [test_looped_qwen_kernels.hip](../../../tests/unit/test_looped_qwen_kernels.hip) |

## 2. ビルド・ISA Spill・CPU 単体テスト結果

- **ジョブ**: `job-20261202T095600Z-99409baf`（`shelf-lab submit --class cpu`, ROCm 10.2, `gfx1201`, Release, `exit_code=0`, `contamination_flag=0`, `run_sec=183.91s`）— フルリビルド＋全カーネル spill 検査＋CPU CTest 再実行
- **CPU CTest**: **167 件中 165 件成功、2 件スキップ**（`required` 163 / 163 完了、`test_looped_qwen_contract` PASS、`test_cli_docs_sync` 0.35s PASS、`test_bench_help*` 全 PASS、`test_fp8_kernel_spill_contract` PASS。外部チェックポイント依存の既存 `test_plamo3_checkpoint`・`test_qwen4exp_ple_prefetch` は既定通り Skipped）
- **ISA レジスタ・Spill 検査**（`python3 tools/check_kernel_spills.py --build-dir build --list` -> `kernel spill / private segment contract: OK`）:

| カーネル名 | VGPR | VGPR spill | SGPR | SGPR spill | Private | LDS (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `looped_ws_entry_stats_kernel` | 17 | 0 | 24 | 0 | 0 | 32 |
| `looped_ws_entry_proj_a_kernel` | 38 | 0 | 70 | 0 | 0 | 320 |
| `looped_ws_entry_out_kernel` | 27 | 0 | 33 | 0 | 0 | 4160 |
| `looped_mixer_stats_kernel` | 7 | 0 | 14 | 0 | 0 | 32 |
| `looped_mixer_proj_a_kernel` | 27 | 0 | 46 | 0 | 0 | 288 |
| `looped_mixer_out_kernel` | 18 | 0 | 28 | 0 | 0 | 4096 |
| `looped_lora_proj_a_kernel` | 16 | 0 | 46 | 0 | 0 | 256 |
| `looped_lora_add_b_kernel` | 19 | 0 | 30 | 0 | 0 | 4096 |
| `looped_think_mask_kernel` | 14 | 0 | 23 | 0 | 0 | 1284 |
| `looped_cd_hidden_kernel` | 23 | 0 | 22 | 0 | 0 | 32 |
| `looped_think_commit_from_mask_kernel` | 2 | 0 | 12 | 0 | 0 | 0 |
| `looped_think_state_set_kernel` | 2 | 0 | 6 | 0 | 0 | 0 |

## 3. R9700 GPU 検証・実測結果

### 3.1 GPU 単体テスト・回帰チェック（`shelf-lab --class shared`）

- **全量対象 19 テスト（`job-20261202T092414Z-65cebdbe`）**: `ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`, `exit_code=0`, `contamination_flag=0`, `run_sec=18.33s` → **19 / 19 PASS**（`test_looped_qwen_kernels` 0.21s PASS のほか、`test_qwen35_tp_weight_load`, `test_qwen35_lowering_contract`, `test_dflash2_*`, `test_gdn_spec_history`, `test_gdn_recurrence*`, `test_kv_append`, `test_kv_octave`, `test_paged_attention`, `test_executor_state_reserve`, `test_prefix_cache*` の既存回帰ゼロ）
- **最終コード整理後再検証（`job-20261202T103818Z-217aaece`）**: `ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`, `exit_code=0`, `contamination_flag=0`, `run_sec=4.31s` → **6 / 6 PASS**（`test_looped_qwen_kernels` 0.22s, `test_dflash2_weight_contract` 0.19s, `test_gdn_spec_history` 0.32s, `test_prefix_cache_batcher` 1.19s, `test_qwen35_lowering_contract` 0.11s, `test_kv_octave` 2.21s）

### 3.2 実機 R9700 推論実測（`shelf-lab --class perf`）

- **ジョブ**: `job-20261202T094427Z-65d72580`（`shelf-lab submit --class perf`, `ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`, `exit_code=0`, `contamination_flag=0`, `run_sec=1903.23s`）
- **対象モデル**: `Qwen3.8-27B-EXL3-INT8-4bpw`（`qwen38-27b-exl3-4bpw-mul24`）＋ `loopedqwen v3.1/ckpt_200.safetensors`
- **無改造 1-pass DFlash2 ドラフタ**:
  - BF16: `Qwen3.8-27B-DFlash2`（`block_size=8`, `target_layer_ids=[5, 19, 33, 47, 61]`, 重み `3.58 GiB`）
  - EXL3 4bpw: `dflash2-drafter-exl3-4bpw-mul24`

#### 3.2.1 `serve-stdio` スループット・$\tau(T)$・並列加速 $S(T)$・VRAM（`max_new=512`, `max_seq_len=2048`）

| KV 型 | $T$ | Gate | ドラフタ | OFF Decode (`tok/s`) | ON Decode (`tok/s`) | Decode $S(T)$ | ON E2E (`tok/s`) | $\tau(T)$ | 受理 / ラウンド | OFF KV 枠 (容量トークン) | ON KV 枠 (容量トークン) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | 1 | `off` | DFlash2 BF16 | 33.61 | 132.55 | 3.94x | 128.60 | 6.04 | 1294 / 257 | 17.85 GiB (292,512) | 13.43 GiB (220,080) |
| `bf16` | 2 | `think` | DFlash2 BF16 | 24.06 | 91.96 | 3.82x | 88.88 | 6.11 | 1298 / 254 | 17.66 GiB (231,440) | 13.19 GiB (172,864) |
| `bf16` | 2 | `always` | DFlash2 BF16 | 24.07 | 91.97 | 3.82x | 88.89 | 6.11 | 1298 / 254 | 17.66 GiB (231,440) | 13.19 GiB (172,864) |
| `bf16` | 3 | `think` | DFlash2 BF16 | 19.45 | 74.43 | 3.83x | 71.88 | 6.13 | 1298 / 253 | 17.62 GiB (192,464) | 13.10 GiB (143,120) |
| `bf16` | 4 | `think` | DFlash2 BF16 | 16.39 | 61.10 | 3.73x | 59.01 | 5.99 | 1293 / 259 | 17.59 GiB (164,624) | 13.02 GiB (121,872) |
| `octave:c5v5` | 1 | `off` | DFlash2 BF16 | 33.38 | 137.03 | 4.11x | 132.68 | 6.33 | 1305 / 245 | 17.86 GiB (924,544) | 13.43 GiB (695,600) |
| `octave:c5v5` | 2 | `think` | DFlash2 BF16 | 24.00 | 91.08 | 3.79x | 88.02 | 6.11 | 1298 / 254 | 17.66 GiB (731,520) | 13.19 GiB (546,368) |
| `octave:c5v5` | 3 | `think` | DFlash2 BF16 | 19.40 | 71.20 | 3.67x | 68.84 | 5.90 | 1288 / 263 | 17.62 GiB (608,336) | 13.11 GiB (452,384) |
| `octave:c5v5` | 4 | `think` | DFlash2 BF16 | 16.36 | 60.19 | 3.68x | 58.14 | 5.92 | 1290 / 262 | 17.59 GiB (520,352) | 13.02 GiB (385,248) |
| `octave:c5v5` | 2 | `think` | DFlash2 EXL3 4bpw | 23.96 | **93.37** | 3.90x | 90.17 | 5.90 | 1288 / 263 | 17.66 GiB (731,520) | **15.42 GiB (638,864)** |
| `octave:c5v5` | 3 | `think` | DFlash2 EXL3 4bpw | 19.42 | **78.40** | **4.04x** | 75.54 | 6.16 | 1300 / 252 | 17.62 GiB (608,336) | **15.34 GiB (529,456)** |

- **無改造 DFlash2 との親和性**: $T=2, 3, 4$ にわたって BF16 ドラフタで $\tau \in [5.90, 6.13]$、EXL3 4bpw ドラフタでも $\tau = 5.90$（$T=2$）〜 $6.16$（$T=3$）を維持し、Decode 加速 $S(T) = 3.67\text{x} \sim 4.04\text{x}$ を達成した（`T=3` EXL3 併用時 `78.40 tok/s` で、非ループ $T=1$ AR ベースライン `33.61 tok/s` の 2.33 倍の速度を維持）。
- **追加 VRAM 実測（`MEMORY_PLAN` + `SHELF_MEM_DEBUG=1`）**:
  - ターゲット重みは `T=1`: `12.28 GiB` → `T>=2`: `12.39 GiB`（**`+0.11 GiB`**、F32 ゲート＋BF16 低ランクアダプタ全展開分）。
  - GDN 状態プールはパスあたり 12 Core GDN 層分が線形増加し、`T=1`: `615,776,256 B`（`587.25 MiB`）→ `T=2`: `769,720,320 B`（`+146.81 MiB`）→ `T=3`: `923,664,384 B`（`+293.63 MiB`）→ `T=4`: `1,077,608,448 B`（`+440.44 MiB`）。
  - `octave:c5v5` 併用により $T=4$ + DFlash2 BF16 でも KV 枠 **385,248 tokens**（EXL3 ドラフタ時は $T=3$ で **529,456 tokens** / `15.34 GiB`）を確保し、`shelf-bench tg` での 11 ページ実測 KV 使用量も `bf16`（`T=1..4`: `12.00` / `15.00` / `18.00` / `21.00 MiB`）に対し `octave:c5v5`（`3.80` / `4.75` / `5.69` / `6.64 MiB`）へ約 3.16 分の 1 に圧縮された。

#### 3.2.2 Greedy Parity 検証（Single-Request Tree Verify & `serve-stdio`）

- **`single_request`（`SHELF_MEM_DEBUG=1`, `bf16` KV, `max_new=256`）**:
  - `T=1`: `crt_math` **256/256 完全一致**（`31.75 -> 132.81 tok/s`, $\tau=7.08$）、`post_think_short` **19/19 完全一致**
  - `T=2`: `crt_math` **256/256 完全一致**（`24.21 -> 90.29 tok/s`, $\tau=6.89$）、`post_think_short` **20/20 完全一致**
  - `T=3`: `post_think_short` **20/20 完全一致**、`crt_math` は 252 トークン一致後に位置 `252` で `OFF='\n'` vs `ON=','` の同値タイ分岐（`serve-stdio` 上の `crt_math` では 512/512 完全一致）
  - `T=4`: `crt_math` **256/256 完全一致**（`15.98 -> 63.19 tok/s`, $\tau=7.08$）、`post_think_short` **20/20 完全一致**
- **`serve-stdio`（`bf16`, `max_new=512`）および BF16 ULP タイ分析**:
  - アダプタ未適用のベースライン `T=1` 自体でも `M=1` matvec（OFF）と `M>1` Tree Verify GEMM（ON）の積和演算順序差により、長文では BF16 微小差の top-1/top-2 タイ分岐（`T=1` `cpp_parens @311`: `" '('"` vs `"\n"`）が発生する。`bf16 T=3` は `crt_math`（512/512）・`comb_count`（512/512）・`post_think_short`（20/20）の 3/4 件が完全一致、`cpp_parens` のみ `@312`（`" unmatched"` vs `" that"`）で分岐、`T=2` `comb_count @423` も `8 × 729 × 2 = 11664` vs `8 × 1458 = 11664` の表現上の同値分岐であった。

#### 3.2.3 `shelf-bench tg` 単体デコード性能（`context=128`, `warmup=4`, `tokens=32`, greedy）

| KV 型 | $T$ | `wall tok/s` | `gpu p50 tok/s` | `gpu_ms` | `kv_reserved_bytes` (11 pages) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bf16` | 1 | 33.39 | 33.90 | 958.26 | 12,582,912 |
| `bf16` | 2 | 24.01 | 24.37 | 1332.51 | 15,728,640 |
| `bf16` | 3 | 19.35 | 19.71 | 1653.93 | 18,874,368 |
| `bf16` | 4 | 16.21 | 16.54 | 1974.44 | 22,020,096 |
| `octave:c5v5` | 1 | 33.18 | 33.57 | 964.42 | 3,981,312 |
| `octave:c5v5` | 2 | 23.90 | 24.27 | 1338.95 | 4,976,640 |
| `octave:c5v5` | 3 | 19.22 | 19.62 | 1665.16 | 5,971,968 |
| `octave:c5v5` | 4 | 16.16 | 16.47 | 1980.71 | 6,967,296 |

#### 3.2.4 推論品質・`<think>` 圧縮効果・`</think>` 境界 Parity 検証

追加の `--class perf` ジョブ（`job-20261202T103830Z-5f732659`, `contamination_flag=0`, `exit_code=0`, `run_sec=468.10s`, `bf16` KV, `max_seq_len=2560`, `max_new_tokens=1536`, DFlash2 BF16）にて、長文思考を要する 5 問（`mod_sys`, `knights_knaves`, `crt_math`, `comb_count`, `cpp_parens`）に対する $T=1, 2, 3$ の推論結果と `<think>` トークン長変化、および `</think>` 閉鎖境界を跨ぐ OFF/ON Parity を測定した。

| 問題 | $T=1$ (`think_close` / `gen` / 判定 / E2E `tok/s`) | $T=2$ (`think_close` / `gen` / 判定 / E2E `tok/s`) | $T=3$ (`think_close` / `gen` / 判定 / E2E `tok/s`) |
| --- | --- | --- | --- |
| `mod_sys` ($n \equiv 3 \pmod 7, 5 \pmod{11}$) | `350` / `714` (`stop`, `\boxed{38}`, `155.30`) | `310` (**-11.4%**) / `724` (`stop`, `\boxed{38}`, `101.32`) | `311` (**-11.1%**) / `723` (`stop`, `\boxed{38}`, `82.74`) |
| `knights_knaves` (論理パズル) | `324` / `586` (`stop`, 正答, `132.69`) | `308` (**-4.9%**) / `566` (`stop`, 正答, `90.99`) | `347` / `610` (`stop`, 正答, `76.06`) |
| `crt_math` (3元 CRT) | `-1` (1536 到達, `<think>` 内で `77 mod 13` 計算錯綜) | **`680` / `1347` (`stop`, `\boxed{423}` 完答, `104.34`)** | `-1` (1536 到達, 再検算ループで予算超過) |
| `comb_count` (5桁7含み5の倍数) | `568` / `1149` (`stop`, `\boxed{6336}`, `136.43`) | `586` / `1312` (`stop`, `\boxed{6336}`, `98.14`) | `577` / `1221` (`stop`, `\boxed{6336}`, `80.37`) |
| `cpp_parens` (O(1) 空間 C++) | `-1` (1536 到達, `<think>` 未脱出) | **`982` / `1536` (`</think>` 脱出・コード＋解説出力, `81.96`)** | **`1052` / `1536` (`</think>` 脱出・コード＋解説出力, `67.50`)** |

- **思考圧縮と推論安定化（$T=2$ の実効性）**:
  - `crt_math` では $T=1$ が `<think>` 内で `77 mod 13 = 2` と取り違えて 1536 トークンを使い切ったのに対し、$T=2$ は `think_close=680` で思考を閉じ `\boxed{423}` の厳密検算まで `stop` 完答した。
  - `cpp_parens` でも $T=1$ が 1536 トークンすべてを `<think>` 内で消費してコードを出力できなかった一方、$T=2$（`think_close=982`）および $T=3$（`think_close=1052`）では思考を閉じて完全な C++ 実装とトレース表を出力した（$\tau$ も `T=1`: `4.61` → `T=2`: `5.64` → `T=3`: `5.71` へ上昇）。
  - `mod_sys` と `knights_knaves` では $T=2$ で `<think>` 長がそれぞれ `350 -> 310`（**-11.4%**）、`324 -> 308`（**-4.9%**）へ短縮された。
- **`</think>` 境界を跨ぐ Greedy Parity（OFF vs ON）**:
  - `T=3` の `mod_sys`（`</think>` @311, 全 `723` トークン）および `knights_knaves`（`</think>` @347, 全 `610` トークン）、ならびに `T=1` の `mod_sys`（`</think>` @350, 全 `714` トークン）は、`<think>` 閉鎖による LoopCD-Hidden の適用区間の終了を投機検証途中で跨いだ後も **EOS まで 100% トークン完全一致** した。
  - なお `T=1 knights_knaves`（@178: `' So Bob...'` vs `' This is consistent...'`）・`T=2 mod_sys`（@145: `'×11'` vs `' × 11'`）・`T=2 knights_knaves`（@84: `' Since Alice...'` vs `' If Alice...'`）の不一致はいずれも `</think>`（308〜324）より十分前の `<think>` 内で発生した通常の BF16 演算順タイ分岐であり、`</think>` 境界のステートマシン切替に伴う不整合は確認されなかった。

## 4. 独立監査と回帰検証

初版 `24d1d852` では、複数要求のツリー検証が先頭要求のスロットをすべてのルートで参照し、同じ反復内で複数スレッドが共有メモリの完了フラグを読み書きしていた。修正版は要求ごとに親行のマスクを参照する。新規系列は接頭辞長 0 で初期化し、キャッシュからの復元時には復元されたトークンだけを走査する。n-gram 検証でも受理末尾行を確定する。

自動 VRAM 見積もりに要求スロット数分の状態と行数分のマスクを加えた。`always` は状態とマスクを確保せず、外挿を直接実行する。式 (8) は分母の RMS に ε を加える。ノルムが非有限の場合と外挿後のノルムが 0 の場合は最終パスの入力行を返す。ローダはテンソル形状と学習済みスロット数を添字の使用前に検査する。

| 検証 | 結果 | shelf-lab ジョブ |
| --- | --- | --- |
| Release・spill・CPU CTest | 必須 163 件を含む 165 件成功。外部ファイルに依存する任意テスト 2 件はスキップ。追跡対象カーネルの VGPR spill、SGPR spill、private segment はいずれも 0 | `job-20261202T113842Z-b820f033` |
| R9700 必須 GPU 回帰 | 28 件すべて成功。rank-16 の Coda、非有限入力からの復帰、要求別のツリー・prefill、チャンク間の状態継承、GDN 履歴、prefix cache を含む | `job-20261202T114233Z-bff9f3c8` |
| 実チェックポイントと CLI | `ckpt_200` の全 682 テンソルの名前・形状・型が一致。compute・bench・server の不正なオプション指定 21 ケースを拒否 | `job-20261202T114303Z-2c4c81d0` |
| 単一パス比較 | ベース `cf8e710e`、修正版のアダプタ未指定、修正版のアダプタ指定 `T=1` の 3 条件で、34 トークンの入力に対する logits ダンプ、生成 8 トークン、arena 内訳、decode の HIP Graph ノード数（1,325）が一致 | `job-20261202T113426Z-1addb193`（ベースのビルド）、`job-20261202T113651Z-b59c88e2`（比較） |
| `T=3` 自動メモリ割り当て・キャッシュ復元 | 72 論理 GDN 層、24 論理 KV 層。通常生成と DFlash2 ツリー検証で 8 トークンが一致。75 トークンの入力を再送し、開いた思考区間を含む 64 トークンを復元。残り 11 トークンを処理した後の生成 4 トークンが初回と一致 | `job-20261202T114130Z-8d83562d` |
| `T=3` 複数要求の DFlash2 | 思考区間内と区間外の 2 要求を同時にツリー検証し、各 12 トークンが要求別の通常生成と一致。15 行のバッチで、2 スロットの受理ドラフト数はそれぞれ 6 と 1 | `job-20261202T114410Z-7e9a21b7` |

実モデルの比較には Qwen3.8-27B EXL3 4bpw と BF16 KV を使用した。単一パスで取得した 43,704,320 バイトの logits ダンプの SHA-256 は `393f39d928907d64f0daee011521d230ca2e79dad198717e3af774675e511036`。他のモデル系統は共通 lowering・dispatch の差分と既存回帰テストで確認した。`T > 1` と MTP の併用は、状態の復元とメモリ見積もりがこの構成に対応していないため起動時に拒否する。

公開先の最終確認では、`kusuriya-labs/shelf` の `main` が監査ベースから `6b07d33d` に進んでいた。指定ベース上の実装は上記の検証を通過した。公開先との試験マージでは `include/shelf/runtime/program/kernel_id.h`、`src/apps/compute/compute_cli.cpp`、`tools/check_kernel_spills.py` の 3 ファイルが競合したため、この履歴のままの直接 fast-forward は **REJECT** とする。公開版のカーネル ID と CLI の変更を保持して統合した版は、別途検証を要する。
