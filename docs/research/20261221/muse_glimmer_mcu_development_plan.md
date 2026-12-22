# MuseGlimmer 1.5 (`muse_glimmer`) Megakernel / GPU-MCU・Lossless-Fallback SparseAttention 開発計画書・手順書

- 作成日: 2026-12-21
- 対象モデル: `models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`（および外部 DFlash2 ドラフター `Muse-Glimmer-1.5-30B-DFlash2-EXL3-INT8-4bpw`）
- 対象プラットフォーム: 1× AMD Radeon AI PRO R9700 (`gfx1201`, 32 WGP / 64 CU, GDDR6 公称 640 GB/s・streaming read 実測 623.82 GB/s, TP=1)
- 着手前提: **Inside-Out Stage 2 以降（`src/shelf/models/muse_glimmer/model/direct_forward.hip` を含む直接 C++ 実行基盤）が `main` にマージ済み**であること（参照: [Shelf_InsideOut_Stage2_Dense3_DirectForward_Guide.md](../../refactor/Shelf_InsideOut_Stage2_Dense3_DirectForward_Guide.md)）
- 関連構想: [project_sugar_gpu_mcu_cheats_roadmap.md](../../mcu/project_sugar_gpu_mcu_cheats_roadmap.md)（Priority 3・6.3 節）
- 作業 worktree: `<repo>/.worktrees/muse-glimmer-mcu`（ブランチ例: `feat/muse-glimmer-mcu`）
- ステータス: **Phase 0〜4b（Split-AQL Verify `barrier=1/0` 混在＋Lossless-Fallback REWIND＋FFN スキップ PoC）実装および実機検証完了（すべてオプトイン）**

> [!NOTE]
> 本書は [docs/research/README.md](../README.md) の記録規約に従う。既存の確定実測値と未検証の仮説・試算を明確に区別し、各 Phase の実験完了時に実測値および `ACCEPT` / `REJECT` の判定と根拠を追記する。測定原則は [docs/perf/methodology.md](../../perf/methodology.md) を正本とし、本書には複製しない。

---

## 1. 背景・ベースラインと帯域試算

### 1.1 確定ベースライン（通常 HIP Graph 経路）

モデル同梱 `models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw/README.md` に記載の 1× R9700・`rotg4:k5v4` 実測値（`accd1db6`+）:

| ワークロード | 実測スループット | 平均受理長 ($\tau$) | 備考 |
| --- | ---: | ---: | --- |
| Prefill (`pp2048`) | 2,891 tok/s | — | `attention_paged_prefill_d128_fast` |
| Autoregressive Decode (`c=1`) | **32.40 tok/s** | — | 30.86 ms/tok、通常 HIP Graph |
| DFlash2（短文プロンプト） | **85.93 tok/s** | 3.984 | 外部ドラフター 2.77B EXL3-INT8 |
| DFlash2（128K コンテキスト） | **63.19 tok/s** | 3.542 | 外部ドラフター 2.77B EXL3-INT8（短文比 -26.5%） |

### 1.2 1 トークンあたりの活性重み量と DRAM 帯域天井（試算）

`models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw/quantization_config.json` の `tensor_storage` 集計:

| 構成要素 | サイズ (GB / GiB) | Decode (`c=1`) での扱い |
| --- | ---: | --- |
| Text 52 層（Attention 5 bpw + MLP 4 bpw + Norms） | 13.152 GB（12.248 GiB） | 毎トークン全量読込 |
| `lm_head`（6 bpw、パディング語彙 `202112`） | 1.009 GB（0.940 GiB） | 毎トークン全量読込（`head_screen` 時は候補行） |
| `embed_tokens`（BF16） | 2.690 GB（2.505 GiB） | 1 行ルックアップのみ |
| Vision Tower / Adapter / Projection | 1.447 GB（1.348 GiB） | テキスト推論では不使用 |
| **活性重み合計（Text 52 層 + `lm_head`）** | **14.161 GB（13.188 GiB）** | **Decode 1 トークンあたり最小読込量** |

- R9700 実測 streaming read（623.82 GB/s）基準の AR 物理天井: **44.05 tok/s**（公称 640 GB/s 基準: 45.19 tok/s）
- 現行通常 HIP Graph の AR（32.40 tok/s）の実効重み帯域: **458.8 GB/s（実測天井の 73.5%）**
- 128K コンテキストにおける Global 13 層（`kv_heads=2`, `head_dim=128`, `rotg4:k5v4`）の KV サイズは約 0.52 GiB（SWA 39 層込み約 0.55 GiB）であり、R9700 の 32 GiB VRAM 内に全量収まる。一方で DFlash2 Verify（`M=8` 行で重みロードを償却）や同時実行（`c >= 2`）では、Global 13 層の KV Read・`rotg4:k5v4` 復号・オンライン softmax 実時間コストが顕在化し、短文 85.93 tok/s → 128K 63.19 tok/s の失速要因となる。

### 1.3 段階導入の設計方針（仮説）

1. **仮説（律速構造と Megakernel の優先度）**: 30B Dense は 1 トークンに約 31 ms を要するため、活性 3B 級 MoE（1 ステップ 2〜4 ms）と比べてホスト往復削減単独のゲインは小さい。まず **Phase 0（プロファイル）** で AR・DFlash2（短文および 128K 長文）の消費時間を分解し、**Phase 1（B=1 Persistent Decode MK）**・**Phase 2（DFlash2 向け M=2..8 Persistent Verify MK＋5 層 Tap）** で帯域効率を詰める。
2. **仮説（`kv_hybrid_hot_cold_design` 非依存の Lossless-Fallback SparseAttention）**:
   - Lossless-Fallback SparseAttention の必須条件は「**Full Write（Evict 禁止）＋ Sparse Read ＋ 異常時のみ REWIND Full 引き直し**」であり、未実装の `KVCacheDType::HYBRID`（[kv_hybrid_hot_cold_design.md](kv_hybrid_hot_cold_design.md)、RHT-256 前提）には依存しない。
   - MuseGlimmer 1.5 は 128K でも KV 全量が VRAM に収まり、かつ既存の `ROTG4` 2 層ティアリング（VRAM + PinnedHostRAM + `RotG4FarLruDeviceView`）も利用可能なため、**既存 `rotg4:k5v4` 上でそのまま実装できる**（将来の `HYBRID` 導入を妨げない疎結合ページ参照とする）。
   - さらに **Phase 3（GPU-MCU 不要・HIP Graph/Megakernel 完結の NoPE Global 13 層 Quest 型動的 Sparse Read）** と **Phase 4a（GPU-MCU 内サブミリ秒 REWIND による Lossless-Fallback 完成）** に分離することで、早期に長文速度を回収しつつ GPU-MCU 化の明確な価値（通常 Graph では不可能な途中 REWIND 救済）を確保する。
3. **Inside-Out 整合**: Stage 2 完了後の `src/shelf/models/muse_glimmer/model/direct_forward.hip` から直接ディスパッチする構成とし、旧 `PrimitiveGraph` / `lower_to_primitives` への依存を一切作らない。

---

## 2. MuseGlimmer 1.5 固有のアーキテクチャ・カーネル要件

既存の Dense Megakernel（`plamo3`・`hunyuan_dense`）や GPU-MCU（`qwen4`）との差分を整理する。数式契約の正本は [docs/developer/museglimmer.md](../../developer/museglimmer.md) を参照する。

| 要件項目 | MuseGlimmer 1.5 の仕様 | 既存実装との主な差分・対応事項 |
| --- | --- | --- |
| 形状 | `L=52`, `H=6656`, `I=19968`, `Q=32×128=4096`, `KV=2×128=256`（GQA 16:1）, `V=202048`（`lm_head` 行数 `202112`） | `H=6656`（`52×128`）、`I=19968`（`156×128`）は 128 境界整列。GQA 16:1 は Q ヘッド 16 個が KV 1 ヘッドを共有 |
| 重み量子化 | Attention 5 射影（`q/k/v/o/gate_proj`）= **EXL3-INT8 5 bpw**、MLP 3 射影 = **4 bpw**、`lm_head` = **6 bpw**（すべて `mul24=0x00DCD12D`） | `hunyuan_dense` の `decode.hip` は 4 bpw 専用。**5 bpw + 4 bpw 混在**をスピル 0・Waterfall 0 で実装する必要がある |
| 正規化 | `embed_norm`（weightless, `1e-5`）、Sandwich 4 正規化（`input`/`pre_ff`: `1+w, 1e-5`、`post_attn`/`post_ff`: `1+w, 1e-8`）、Q/K weightless per-head RMSNorm（`1e-5`）、`final_norm`（`0+w DIRECT, 1e-5`） | 層内に 2 種類の `eps`（`1e-5` と `1e-8`）と `post_*_layernorm` → 残差加算の順を厳密再現する必要がある |
| Gated Attention | `input_layernorm` 出力から独立 `self_attn.gate_proj`（`4096×6656`, 5 bpw）を計算し、`context * sigmoid(gate)` 後に `o_proj` | `q/k/v/attn_gate` の 4-way 共有入力回転（`suh` 独立 or 同一ステージ共有）＋ `context` への `sigmoid` 要素積融合 |
| Attention 構造 | 3:1 ハイブリッド: `sliding_attention` 39 層（`sliding_window=2048`, `rope_theta=500000.0`）と `full_attention` 13 層（**NoPE**: `layer_rope_theta=0`, `sliding_window=0`）、`qk_scale_factor=3.87`（`sm_scale = 3.87 / sqrt(128)`） | Global 13 層は NoPE かつ `kv_heads=2` のため、**学習不要の Quest 型ページ `min/max` バウンド**を極めて軽量に保持できる |
| KV キャッシュ・状態 | 既定 **`rotg4:k5v4`**（`head_dim=128`, RHT-128 4 グループ×32 要素, 88 B/slot）。**Recurrent State ゼロ**（`gdn_key_heads=0`、Short-Conv なし）かつ線形 Paged KV | `rotg4:k5v4` のインライン書込・復号が必須。一方、Recurrent State が無いため **任意 Anchor 位置への GPU 内 REWIND コストが実質ゼロ**（Lossless-Fallback SparseAttention に最適） |
| 出力ヘッド | 6 bpw `lm_head` + `output_multiplier=0.19611613513818404` + `final_logit_softcapping=20.0 * tanh(x/20.0)` + 3-bit `head_screen` | Phase 1〜3 では `direct_forward.hip` の標準経路を共用。Phase 4 では MCU LM Head ワーカーと In-WGP Sampling へ `ScaleNode` 等価計算を組み込む |
| 投機デコード | 内蔵 MTP なし。外部 **DFlash2**（2.77B EXL3-INT8、`target_layer_ids=[1,13,25,37,49]`、`block_size=8`） | Phase 2 で 5 層 hidden tap 出力対応の `M=2..8` Verify MK、Phase 3 で `M` 行 Unique Pages 和集合 Sparse Read、Phase 4b で Micro-FSM 統合 |

---

## 3. 全体ロードマップと Go/No-Go ゲート

```mermaid
flowchart LR
    P0["Phase 0<br/>プロファイル・律速分解<br/>(exp-muse-mcu-p0)"]
    P1["Phase 1<br/>B=1 Persistent Decode MK<br/>(exp-muse-mcu-p1)"]
    P2["Phase 2<br/>DFlash2 M=2..8 Verify MK<br/>+ 5層 Tap (exp-muse-mcu-p2)"]
    P3A["Phase 3a<br/>NoPE Global 13層<br/>Sparse Prefill<br/>(exp-muse-mcu-p3a)"]
    P3B["Phase 3b<br/>NoPE Global 13層<br/>動的 Sparse Decode/Verify<br/>(exp-muse-mcu-p3b)"]
    P4A["Phase 4a<br/>GPU-MCU AR 自律ループ<br/>+ Lossless-Fallback REWIND<br/>(exp-muse-mcu-p4a)"]
    P4B["Phase 4b<br/>GPU-MCU DFlash2 統合<br/>+ Lossless-Fallback Verify<br/>(exp-muse-mcu-p4b)"]
    P0 --> P1
    P0 -->|"Stage 2 直後から先行可"| P3A
    P1 --> P2
    P2 --> P3B
    P3A --> P3B
    P3B --> P4A
    P4A -->|"効果確認後に Go"| P4B
```

| Phase | 実験 ID | 主な成果物 | 想定規模（目安） | Go/No-Go 判定基準（次 Phase 進出条件） | 現状 |
| --- | --- | --- | --- | --- | --- |
| **Phase 0** | `exp-muse-mcu-p0` | Prefill（長文）・AR・DFlash2（短文 & 128K）の `rocprofv3` トレースと ISA 分析記録 | 計測のみ | 長文 Prefill の $O(L^2)$ Global 13 層比率、AR / Verify の非 GEMV・同期・launch 隙間・Global 13 層負荷の内訳が定量化されていること | 完了（ACCEPT） |
| **Phase 1** | `exp-muse-mcu-p1` | `muse_glimmer` B=1 Persistent Decode Megakernel（`rotg4:k5v4` + BF16 + 5/4-bit EXL3） | 約 1,800〜2,500 行 | スピル 0・Waterfall 0・HSACO 安全・KLD/ID パリティ PASS・AR (`c=1`) が有意改善 | 完了（ACCEPT・オプトイン） |
| **Phase 2** | `exp-muse-mcu-p2` | `M=2..8` Persistent Verify Megakernel＋5 層 hidden tap＋DFlash2 接続 | 約 1,500〜2,500 行 | DFlash2 chain/tree greedy 完全一致・リーク `(0,0,0)`・DFlash2 短文/長文で `ms/round` が有意短縮 | 完了（オプトイン維持） |
| **Phase 3a** | `exp-muse-mcu-p3a` | NoPE Global 13 層 **Centroid $\mu$ + 最大半径 $r$** メタデータ＋**Sparse Prefill**（`block_mask` 連携＋選択ページ Compact Unpack・Full Write 維持・最終プロンプトチャンク自動 Full 保護・最大 1M 対応） | 約 1,250 行 | 32K〜512K Prefill（TTFT）で Global 13 層 Attention が有意短縮・全選択マスク時に Full Prefill と完全一致・Needle 再現率 99%+ | 完了（ACCEPT・オプトイン） |
| **Phase 3b** | `exp-muse-mcu-p3b` | NoPE Global 13 層 **Centroid $\mu$ + $r$ GQA 16:1 協調・動的 Top-P ∩ Top-K** Sparse Decode / Verify（Phase 3a メタデータ共用・Full Write 維持・`HYBRID` 不要・最大 1M / 65,536 ページ対応） | Decode/Verify MK 統合 | 64K〜512K で Global 13 層 KV Read 帯域削減・256K 1.70× / 512K 2.26× 実測加速・Needle 6/6 完全一致 | 完了（ACCEPT・オプトイン） |
| **Phase 4a** | `exp-muse-mcu-p4a` | `gpu_mcu` 共通基盤＋`muse_glimmer` AR 自律ループ・6-bit LM Head・並列 Top-1/Top-2 マージン＋**学習不要 異常検知 GPU 内 REWIND Full Fallback** | 約 2,000 行 | CPU 静的防御ゲート全 PASS（VGPR 170〜175・スピル 0・Waterfall 0・`max_blocks_per_wgp=4`）・実機パリティ / REWIND / 速度検証 | 完了（ACCEPT・オプトイン） |
| **Phase 4b** | `exp-muse-mcu-p4b` | Split-AQL Verify（`barrier=1/0` 混在＋Lane 1 並列＋`occ=16.0` 5/4/6-bit WMMA＋5 層 Tap＋Centroid+$r$ Sparse＋GPU 内 Lossless-Fallback REWIND＋PC ジャンプ動的 FFN スキップ PoC） | 約 2,000 行 | スピル 0・Waterfall 0・HSACO 安全・強制 REWIND 96/96 完全一致・短文 DFlash2 で通常 HIP Graph 同等超・64K/128K Needle 自動 REWIND 救済 | 完了（ACCEPT・オプトイン） |

---

## 4. 段階別 開発・検証手順書

### 事前準備（全 Phase 共通）

1. **Stage 2 以降が `main` へ取り込まれていることを確認し、専用 worktree を作成する**。
   ```bash
   git status -sb
   git worktree add .worktrees/muse-glimmer-mcu -b feat/muse-glimmer-mcu main
   cd .worktrees/muse-glimmer-mcu
   ```
2. **`muse_glimmer` の直接 C++ 実行経路（Stage 2 成果物）が存在することを確認する**。
   - `src/shelf/models/muse_glimmer/model/direct_forward.hip` と `executor_definition.cpp` の `DirectForwardHooks` 接続箇所を読み、ワークスペース割当・HIP Graph キャプチャ境界・DFlash2 hidden tap の引き渡し仕様を把握する。
3. **Release ビルドを作成する**（[docs/developer/workflow.md](../../developer/workflow.md#2-cpu-から始める検証手順) 準拠）。
   ```bash
   export ROCM_PATH="$(rocm-sdk path --root)"
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
     -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
     -DSHELF_ROCM_ROOT="${ROCM_PATH}" \
     -DCMAKE_PREFIX_PATH="${ROCM_PATH}" \
     -DCMAKE_HIP_COMPILER_ROCM_ROOT="${ROCM_PATH}" \
     -DCMAKE_HIP_ARCHITECTURES=gfx1201
   cmake --build build --parallel
   ```

---

### Phase 0: ベースライン計測・プロファイル・律速分解（`exp-muse-mcu-p0`）

**目的**: 現行の通常 HIP Graph（長文 Prefill、AR `c=1` および DFlash2 `c=1` の短文・128K 長文）で「どのカーネル・どの隙間・どのメモリアクセスが時間を消費しているか」を定量化し、Phase 1〜4 の優先度と改善上限を確定する。

#### 手順

1. **実モデル基準スループットの再現測定**（`--kv-cache-dtype auto`＝`rotg4:k5v4`、`pp` は `2048` / `32768` / `65536` / `131072`、`tg` は `context=128` / `32768` / `131072`）。
   - 測定原則（生成長 `tg` 選択・非反復プロンプト・ウォームアップ除外・排他実行）は [docs/perf/methodology.md](../../perf/methodology.md) に従う。
   - 負荷実行中は `rocm-smi` / `amd-smi metric` / `gpu_metrics` を読み出さない（直前・直後のみ温度確認）。
2. **`rocprofv3` によるカーネルトレース取得と集計**（長文 Prefill・AR・DFlash2・短文/128K 長文）。
   ```bash
   rocprofv3 --kernel-trace --output-format csv --output-file /tmp/muse_ar_trace -- \
     ./build/shelf-bench tg \
       --model-dir ./models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw \
       --kv-cache-dtype auto --mode greedy --context 128 --tokens 128 --warmup 1
   python3 tools/analyze_kernel_isa.py trace /tmp/muse_ar_trace_kernel_trace.csv \
     --split-gap-ms 0.4 --burst -1 --top 30 --top-gaps 15
   ```
   - 長文 Prefill（`shelf-bench pp --prompt-tokens 32768 / 65536 / 131072`）でもトレースを取得し、`attention_paged_prefill_rotg4_unpack_block<128u>` と `attention_paged_prefill_d128_fast` が Prefill 全体に占める比率（Global 13 層 vs SWA 39 層）を分離する。
   - 同様に `context=65536` / `131072` および DFlash2 併用時（`--dflash2-model-dir` 指定）でもトレースを取得し、**1 ラウンドあたりの Target Verify（52 層中 Global 13 層 Attention 比率を分離）/ DFlash2 Drafter / ホスト同期・起動隙間**を分解する。
3. **ホットカーネルの静的 ISA 診断**。
   ```bash
   python3 tools/analyze_kernel_isa.py loop --build-dir build --kernel '<主要EXL3 5bit/4bit・attentionカーネル名>'
   python3 tools/analyze_kernel_isa.py resources --build-dir build --filter 'exl3|rotg4|paged_verify|v_decode' --sort waterfall
   ```
4. **律速分類と Go/No-Go 記録**:
   - 各演算カテゴリ（5-bit QKV+Gate / QK-Norm+RoPE+RotG4 Append / SWA 39 層 Attention / Global 13 層 Attention / 5-bit O+PostNorm / 4-bit MLP Gate+Up+SwiGLU / 4-bit Down+PostNorm / LM Head+Scale+Sampling / Launch 隙間）の `dispatch/token` と `ms/token`・実効帯域を第 6 節へ記録する。

---

### Phase 1: B=1 Persistent Decode Megakernel（`exp-muse-mcu-p1`）

**目的**: 単一要求・単一トークン decode（`actual_rows == 1`, `num_requests == 1`, `rotg4:k5v4` / `rotg4:k4v4` / `bf16`）の 52 層本体を 1 回の cooperative kernel launch に統合し、層間の DRAM 中間読み書き・小粒度 launch・バリア待ちを排除する。

#### 1. 配置ファイル構成（案）

- `include/shelf/models/muse_glimmer/kernels/megakernel.h` — Launch 引数 POD（`MuseGlimmerMegakernelArgs`, `MuseGlimmerLayerDesc`）、ワークスペース容量定数、ディスパッチ宣言
- `src/shelf/models/muse_glimmer/kernels/decode_megakernel.hip` — `muse_glimmer_persistent_decode_kernel` 本体（RDNA4 向け `64 CTA × 256 threads` または占有率検査を通る最大常駐 CTA 数）
- `src/shelf/models/muse_glimmer/model/megakernel_dispatch.hip` — 適用条件判定・cooperative launch 常駐確認・環境変数制御（`SHELF_MUSE_GLIMMER_MEGAKERNEL` / `SHELF_MUSE_GLIMMER_MEGAKERNEL_DEBUG`）・`MuseGlimmerMegakernelArgs` 構築
- `src/shelf/models/muse_glimmer/model/direct_forward.hip` — B=1 Decode 経路の先頭で `try_muse_glimmer_megakernel(...)` を試行し、未適用時は標準の直接 C++ レイヤーループへフォールバック（層外の `embed_tokens` + `embed_norm` と `final_norm` + 6-bit `lm_head` + `ScaleNode` + Sampling は標準直接関数を共用）
- `cmake/targets.cmake` — 新規 `.hip` を `shelf_models`（または `muse_glimmer` 所属ターゲット）へ追加

#### 2. カーネル設計の要点

1. **グリッド同期とワークスペース**:
   - `hunyuan_dense`（[decode.hip](../../../src/shelf/models/hunyuan_dense/kernels/decode.hip)）と同じく、`arrival` と `epoch` を別 128 B キャッシュラインへ分離したデバイススコープ release/acquire グリッドバリアを採用する。
   - ワークスペースは `HostExecutionContext` の事前確保領域から固定オフセットで借り、HIP Graph キャプチャ互換（不変デバイスアドレス、`position`・`seq_slot`・`arrival`/`epoch` 初期化をストリーム上で処理）を保つ。
2. **5-bit + 4-bit EXL3-INT8 (`mul24`) M=1 GEMV**:
   - 4-bit（MLP 3 射影）は `hunyuan_dense` の `gemv_exl3_4bit_m1`（RDNA4 `v_dot4_i32_iu8` / `__builtin_amdgcn_sudot4` + `0x80C0` バイアス融合 + 2 段 SW パイプライン）または `include/shelf/kernels/fused/exl3/group_body.h` を流用する。
   - 5-bit（Attention 5 射影）は同一カーネル内でレジスタ圧力を跳ね上げないよう注意する。SGPR/VGPR スピルが出た場合は、`plamo3`（[issue53_plamo3_megakernel.md](../20261201/issue53_plamo3_megakernel.md#L49)）と同様に WMMA/dot 本体の共通化・長寿命ポインタの VGPR 退避・ワークスペース展開の比較で **スピル 0・private segment 0・Waterfall 0** を達成する。
3. **1 層内のステージ構成（52 層ループ）**:
   - **Stage 1（Pre-Attn Norm + 4-way 5-bit EXL3）**: `input_layernorm`（`1+w`, `eps=1e-5`）→ 4 射影（`q_proj` 4096, `k_proj` 256, `v_proj` 256, `attn_gate_proj` 4096）の入力回転＋タイル分割 GEMV＋`svh` 出力回転。
   - **Stage 2（Weightless QK-Norm + 条件付き RoPE/NoPE + KV Append）**:
     - Q（32 head × 128）・K（2 head × 128）に per-head weightless RMSNorm（`eps=1e-5`）。
     - `is_sliding_layer[l] == 1`（`layer_rope_theta > 0`）のみ RoPE（`theta=500000.0`, float32 周波数）を適用し、Global 層（`layer_rope_theta == 0`）は NoPE 通過。
     - 既存デバイス関数（[rotg4_encode.h](../../../include/shelf/kernels/fused/detail/rotg4_encode.h) / [rotg4_common.h](../../../include/shelf/kernels/fused/detail/rotg4_common.h)）を用いて `rotg4:k5v4`（および `rotg4:k4v4` / `bf16`）ページへ K/V を書き込む。
   - **Stage 3（Split-K Attention + Gate Sigmoid）**:
     - GQA 16:1（`q=32, kv=2, d=128`）、スケール `3.87 / sqrt(128)`。
     - `is_sliding_layer[l] == 1` の層は可視開始位置を `max(0, pos - 2047)` へクランプ。
     - 複数 CTA による split-K オンライン softmax 還元後、出力へ `sigmoid(attn_gate)` を要素積し、そのまま `o_proj` 用の入力回転・量子化へ接続する。
     - **Phase 3 拡張ポイント**: Global 13 層のページ走査ループは、連続ページ `[0..num_pages)` だけでなく「デバイス上の選択ページリスト `selected_pages[0..active_k)`」を同一ループで読めるよう抽象化しておく。
   - **Stage 4（5-bit `o_proj` + Post-Attn Norm + Residual）**:
     - `o_proj`（`6656×4096`, 5 bpw）→ `post_attention_layernorm`（`1+w`, **`eps=1e-8`**）→ `x = x + attn_post`。
   - **Stage 5（Pre-FF Norm + 2-way 4-bit MLP Gate/Up + SwiGLU）**:
     - `pre_feedforward_layernorm`（`1+w`, `eps=1e-5`）→ 2 射影（`mlp_gate_proj` 19968, `mlp_up_proj` 19968, 4 bpw）→ 出力回転 + `silu(gate) * up` + `mlp_down_proj` 用 `suh` 入力回転量子化。
   - **Stage 6（4-bit `mlp_down_proj` + Post-FF Norm + Residual）**:
     - `mlp_down_proj`（`6656×19968`, 4 bpw）→ `post_feedforward_layernorm`（`1+w`, **`eps=1e-8`**）→ `x = ar + mlp_post`。
4. **安全なフォールバック条件**:
   - `actual_rows != 1`、`num_requests != 1`、BF16 重み、未対応 KV 形式、値トレース／デバッグダンプ（`SHELF_OP_DUMP` 等）、cooperative launch 常駐数不足、`SHELF_MUSE_GLIMMER_MEGAKERNEL=0` の場合は即座に標準直接 C++ 経路へ戻す。
   - ページ表境界・物理ページ番号の境界検査をカーネル内に置き、異常時はエラーフラグを立てて即終了させる（無限スピン防止）。

#### 3. 検証手順（Phase 1）

1. CPU 事前防御ゲート（第 5 節）を GPU 実行前に全通過させる。
2. `tests/server/test_muse_glimmer_parity_gpu.py` を拡張（または `test_muse_glimmer_megakernel_gpu` を新規追加し、`cmake/tests.cmake` で `RESOURCE_LOCK qwen4_megakernel` と `LABELS "gpu1;required"` を付与）し、1 層 / 4 層（3:1 SWA+NoPE）、ページ境界（pos 0, 15, 16, 2047, 2048 超）、`rotg4:k5v4` / `rotg4:k4v4` / `bf16`、HIP Graph replay、スロット切替で `SHELF_MUSE_GLIMMER_MEGAKERNEL=0` vs `1` の一致を確認する。
3. 実モデル KLD スモーク（`scripts/check_real_model_kld_smoke.py --mode quality+compute`）と `shelf-bench tg` ABBA 交互計測を実施し、第 6 節へ結果を記録する。

---

### Phase 2: DFlash2 向け M=2..8 Persistent Verify Megakernel＋5 層 Tap（`exp-muse-mcu-p2`）

**目的**: MuseGlimmer 1.5 の本番主力モードである DFlash2 投機デコード（既定 `block_size=8`, `M <= 8` 行のターゲット検証）を Persistent Verify Megakernel 化し、ターゲット側検証時間（`ms/round`）を短縮する。

#### 1. 実装手順

1. **Verify Megakernel（`src/shelf/models/muse_glimmer/kernels/verify_megakernel.hip`）の実装**:
   - 対象: `2 <= M <= 8`（単一要求 chain、tree mask 引数拡張余地あり）、`rotg4:k5v4` / `rotg4:k4v4` / `bf16`、EXL3-INT8 5/4 bpw。
   - **EXL3 小バッチ GEMM (`M <= 8`)**: 同一の重みロードで最大 8 行の入力コード・スケールを同時に内積計算する（`qwen4_35b/detail/mcu_exl3_dotm.h` および `verify_megakernel.hip` を参考に 5-bit + 4-bit 両対応）。
   - **Attention (`M <= 8`)**: 既存 `src/shelf/kernels/optimized/attention/paged_verify.hip`（`paged_verify_d128`）の仕様（`q=32, kv=2, d=128`, `qk_scale_factor=3.87`, SWA 2048 クランプ, `rotg4:k5v4` 復号, 検証行間の因果マスク）を統合し、Phase 3 の選択ページリスト参照口も揃える。
   - **5 層 Hidden Tap 書き出し**: `target_layer_ids`（既定 `[1, 13, 25, 37, 49]`、最大 `kDFlash2MaxTargetTaps=8`）に一致する層の最終残差出力 `x` を Stage 6 末尾で `tap_out` へ直接書き出す。
2. **ディスパッチ接続**:
   - `direct_forward.hip` の Verify 分岐（`executor_config.target_hidden_tap_count > 0` かつ `2 <= actual_rows <= 8`）から `try_muse_glimmer_verify_megakernel(...)` を呼び出す。
   - 環境変数 `SHELF_MUSE_GLIMMER_VERIFY_MEGAKERNEL=0/1` で A/B 切替可能にする。

#### 2. 検証手順（Phase 2）

1. CPU 事前防御ゲート全通過（スピル 0・Waterfall 0・HSACO 静的安全性）。
2. `test_muse_glimmer_parity_gpu.py` の DFlash2 chain / tree テスト、`--serve-stdio` 複数リクエスト・リーク 0 チェック（`SERVE_POOL_USAGE kv=0 seq=0 gdn=0`）を Verify MK ON/OFF 両方で PASS させる。
3. 実モデル＋DFlash2 実ドラフター（短文 + 128K コンテキスト）で ABBA 交互計測し、`ms/round`・`accepted`・`tok/round`・`tok/s`・Greedy 出力 ID 完全一致・公式 Sampling（固定シード）1 回の結果を記録する。

---

### Phase 3: NoPE Global 13 層 Quest 型 動的 SparseAttention 基盤（Prefill + Decode/Verify）

**目的**: `kv_hybrid_hot_cold_design`（`KVCacheDType::HYBRID`）に依存せず、既存の `rotg4:k5v4`（VRAM 全量、または既存 `ROTG4` 2 層ティアリング＋`RotG4FarLruDeviceView`）上で **Full Write + 動的 Sparse Prefill / Sparse Read** を実現する。
Phase 3a（Sparse Prefill）と Phase 3b（Sparse Decode/Verify）で **Quest 型ページ `min/max` メタデータを完全共用** し、Phase 3a は Megakernel（Phase 1/2）を待たずに Stage 2 完了直後から単独先行着手することも可能とする。

#### 共通基盤: Full Write 維持 ＋ Quest 型ページ `min/max` メタデータ

1. **KV 破棄（Evict）の完全禁止（Full Write）**:
   - Prefill・Decode・Verify のいずれでも、全トークンの KV を欠損なく既存 `PagedKVPool`（`rotg4:k5v4`）へ書き込む。これにより、同一コンテキスト上でいつでも Full Attention へフォールバックできる構造を保証する（Phase 4a の REWIND 前提条件）。
2. **NoPE Global 13 層向け Quest 型ページ `min/max` メタデータ**:
   - Global 13 層は NoPE（位置回転なし）かつ `kv_heads=2, head_dim=128` であり、ページ（16 トークン）ごとの各次元 `(k_min, k_max)`（FP16 / BF16、1 ページあたり `2 × 2 × 128 × 2 B = 1,024 B/layer` → 全 13 層・128K トークン＝8,192 ページでも約 **104 MiB**）を KV Append 時に更新する。
   - `qk_scale_factor=3.87` により 1 トークンに鋭く尖る分布に対して、ページ平均キーではなく要素別 `max(q_i * k_min_i, q_i * k_max_i)` の上界スコア（Quest 型）を用いることで、針（関数定義・型定義等）の見落としを抑える。
   - **回転空間 vs 非回転空間の確定**: Phase 3a 冒頭の精度実験で、RHT-128 回転後空間と非回転空間のどちらで `(k_min, k_max)` を持つ方が Needle 再現率と計算コストのバランスに優れるかを実測比較して確定する。
3. **将来の `KVCacheDType::HYBRID` との疎結合**:
   - ページ読み出しは `phys` 解決を 1 層ラップしておき、現行は `rotg4:k5v4`（および既存 `ROTG4` Host ティアリング＋Far-LRU）を使い、将来 `HYBRID` を導入する際は `phys < vram_num_pages` 分岐を差し込むだけで統合できる設計にする。

#### Phase 3a: NoPE Global 13 層 Sparse Prefill（`exp-muse-mcu-p3a`、Stage 2 直後から先行可）

**目的**: 32K〜128K 長文 Prefill（TTFT）においてボトルネックとなる Global 13 層の $O(L^2)$ Attention を、既存 [paged_prefill.hip](../../../src/shelf/kernels/optimized/attention/paged_prefill.hip) の `block_mask` 機構と Compact Unpack により **$O(L \cdot K)$ へ圧縮**する（SWA 39 層はもともと `sliding_window=2048` で厳密 $O(L)$ のため無変更）。

1. **既存カーネル機構の活用ポイント**:
   - [paged_attention.h](../../../include/shelf/kernels/optimized/attention/paged_attention.h#L109-L118) の `PagedAttentionCommonArgs` にはすでに `block_mask` / `mask_stride` / `mask_blocks` / `mask_block_shift` が定義されており、[paged_prefill.hip](../../../src/shelf/kernels/optimized/attention/paged_prefill.hip#L1553-L1559) の `attention_paged_prefill_d128_fast<3u, true>` は未選択ページペアを `if (!sel0 && !sel1) continue;` でスキップする実装を持つ。
   - ただし現行 `launch_attention_paged_prefill_rotg4_splitkv`（[paged_prefill.hip](../../../src/shelf/kernels/optimized/attention/paged_prefill.hip#L2089-L2108)）は、全 2,048 トークンブロック（128 ページ）ごとに `attention_paged_prefill_rotg4_unpack_block<128u>` を無条件実行しているため、WMMA だけ飛ばしても `rotg4` 復号・逆 WHT-128 のコストが残る。
2. **2 段階実装手順**:
   - **Step 1（64-row Q タイル単位の Quest ブロックマスク生成＋既存 `block_mask` 接続）**:
     - Global 13 層かつ可視コンテキスト長が閾値超（例: `visible_tokens > prefill_sparse_min_context`、既定 8,192〜16,384）のチャンクのみ適用する。
     - チャンク内の各 64-row Q タイル（`attention_paged_prefill_d128_fast` の `tile_rows=64` に整合）ごとに、タイル内 Q の次元別 `(q_min, q_max)`（または代表集約 Q）と既存 KV ページの `(k_min, k_max)` から Quest 上界スコアを計算する。
     - **無条件保護領域**: 先頭 Sink 領域（例: 先頭 4 ページ＝64 トークン）＋因果対角ローカル帯（直近 `local_pages`、例: 64〜128 ページ＝1K〜2K トークン）＋現在チャンク内ページを無条件 ON とする。
     - 遠方ページを動的 Top-K（上限 `prefill_topk_pages`）で選択し、64-row タイル単位の `block_mask` と、チャンク全体の和集合ビットマップ `chunk_page_bits` を同時に書き出す。
     - **品質保護オプション**: 生成直前の最終チャンク（または末尾 `tail_full_tokens`）だけ Full Prefill に戻せるスイッチ（`SHELF_MUSE_GLIMMER_SPARSE_PREFILL_FULL_TAIL`）を用意し、最終ロジットの劣化を防ぐ。
   - **Step 2（`rotg4` Compact Unpack による復号コスト削減）**:
     - `attention_paged_prefill_rotg4_unpack_block<128u>` へ選択ページリスト（`chunk_selected_pages[0..chunk_active_k)`）を渡す経路を追加し、未選択ページの `rotg4:k5v4` 復号・逆 WHT-128 を完全スキップする。
     - 選択ページのみを `k_scratch` / `v_scratch` の連続スロットへ詰めて展開し、続く `attention_paged_prefill_d128_fast` の反復回数自体を `total_pages → chunk_active_k` へ縮小する（チャンク選択ページ数が `kRotG4PrefillKvBlockTokens / 16`＝128 ページを超える場合は複数バッチに分割）。
3. **検証手順（Phase 3a）**:
   - **恒等検証**: 全ページを 1 とした `block_mask` および全ページ Compact Unpack で、標準 Full Prefill と logits / 書き込み済み KV が完全一致することを確認。
   - **長文 Prefill 品質 & 速度評価**: `32K` / `64K` / `128K` の `shelf-bench pp` で TTFT 短縮率、および Prefill 後の KLD・Needle-in-a-Haystack 再現率（目標 99%+）を ABBA 計測で記録する。
   - 注意: Sparse Prefill 自体は近似（Lossy）だが、KV Write は全トークン欠損なく行う（Full Write）ため、後続 Decode 側のロスレス引き直し基盤を損なわない。

#### Phase 3b: NoPE Global 13 層 動的 Sparse Decode / Verify（`exp-muse-mcu-p3b`）

**目的**: Phase 3a で生成・蓄積した Quest 型ページ `min/max` メタデータをそのまま使い、64K〜128K 長文での AR Decode（`M=1`）および DFlash2 Verify（`M=2..8`）の Global 13 層 KV Read 帯域を削減する。通常 HIP Graph / Megakernel のまま CPU 往復ゼロで動作する。

1. **Device-Driven Count による難易度連動の動的 Top-K**:
   - 先頭保護（Sink-16＝先頭 1 ページ）＋直近ローカル窓（例: 直近 64〜128 ページ＝1K〜2K トークン）は**無条件採用（常時参照）**とする。
   - 残りの遠方ページに対して Quest 上界スコアを算出し、分布の散らばり（上位スコアからの相対閾値 / 累積質量、および上下限 `[k_min_pages, k_max_pages]`）に応じて層ごと・トークンごとに必要ページ数 `active_k` と `selected_pages[0..active_k)` をデバイスバッファへ書き出す。
   - 続く Attention ステージ（または Split-K カーネル）は固定グリッドのまま `active_k` をデバイスから読み、範囲外の CTA は即 `return` する（**HIP Graph キャプチャ互換・CPU 往復ゼロ**）。
   - **DFlash2 Verify（`M=2..8`）のページ和集合共有**: 各行の選択ページをビットセットまたはソート結合で **Unique Pages の和集合**にまとめ、1 回の KV ページ読み込みを全 `M` 行で共有する。
2. **副次検証モード（完全ロスレス・通常 Graph 完結）**:
   - **Draft 側のみ Sparse・Target Verify 側は Full** とする構成は、Phase 4 の GPU-MCU なしでも数学的 100% Lossless となるため、DFlash2 併用時のベース比較対象として同時計測する。
3. **配置ファイル構成（Phase 3a / 3b 共通・案）**:
   - `include/shelf/models/muse_glimmer/kernels/sparse_page_index.h` — Quest 型ページ `min/max` プール定義・Prefill / Decode / Verify 共通の選択パラメータ（`MuseGlimmerSparseConfig`）・選択ページリスト ABI
   - `src/shelf/models/muse_glimmer/kernels/sparse_page_select.hip` — KV Append 時の `min/max` 更新、Prefill 64-row Q タイル単位の `block_mask`＋`chunk_selected_pages` 生成、Decode/Verify 向け動的 Top-K 選択＋`M` 行 Unique Pages 和集合生成
   - `src/shelf/kernels/optimized/attention/paged_prefill.hip` — `rotg4` Compact Unpack 経路の追加
   - `src/shelf/models/muse_glimmer/kernels/decode_megakernel.hip` / `verify_megakernel.hip` — Global 13 層 Attention ステージへの `sparse_mode`（`0=Full`, `1=SelectedPages`）切替追加
   - 環境変数スイッチ: `SHELF_MUSE_GLIMMER_SPARSE_PREFILL=0/1`、`SHELF_MUSE_GLIMMER_SPARSE=0/1`、`SHELF_MUSE_GLIMMER_SPARSE_TOPK_MIN` / `MAX`、`SHELF_MUSE_GLIMMER_SPARSE_LOCAL_PAGES`（既定 OFF で検証開始）
4. **検証手順（Phase 3b）**:
   - **恒等検証（必須）**: `k_max_pages >= total_pages`（全ページ選択）および `sparse_mode=0` 時に、Phase 1/2 の Full Attention と logits が一致することを確認する。
   - **合成 Needle-in-a-Haystack（GPU テスト）**: 16K / 64K / 128K コンテキストの任意位置（先頭・中央・末尾直前）に配置した単一トークンキーに対して、Quest 型 `min/max` 選択が該当ページを捕捉することを検証する。
   - **実モデル長文評価（64K / 128K）**:
     - AR および DFlash2 で `SHELF_MUSE_GLIMMER_SPARSE=0` vs `1`（および `SPARSE_PREFILL` 併用）の ABBA 計測を実施。
     - **測定項目**: Global 13 層の実効 KV Read 帯域削減率（目標 50〜70%）、64K/128K `tok/s`、長文 KLD・Top-1 一致率・Needle 再現率。
     - **重要観測**: ここで「どのトークン・どの条件で Sparse Read が Full Attention から乖離するか（エントロピー・トップ 2 マージン・粗スコア尾部質量との相関）」のログを採取し、Phase 4a の異常検知トリガー設計へ直結させる。

---

### Phase 4: フル GPU-MCU 化 ＋ Lossless-Fallback SparseAttention（`exp-muse-mcu-p4a` / `p4b`）

**目的**: モデル非依存の `src/shelf/components/gpu_mcu/` 上に MuseGlimmer 1.5 の常駐 Micro-FSM を構築し、**通常 HIP Graph では原理的に不可能な「異常検知 → サブミリ秒 GPU 内 REWIND → Full Attention 引き直し」による Lossless-Fallback SparseAttention** を完成させる。

#### Phase 4a: AR 自律ループ ＋ Lossless-Fallback SparseAttention（`exp-muse-mcu-p4a`）

1. **モデル非依存基盤の再利用**:
   - `src/shelf/components/gpu_mcu/`（`GpuMcuPersistentSession`、`micro_fsm`、`worker_runtime`、`mcu_policy`、`in_wgp_sampling_engine.h`）をそのまま利用し、モデル固有 ABI・ワーカー HSACO のみを `src/shelf/models/muse_glimmer/` 配下に追加する（`shelf_gpu_mcu` へモデル依存を持ち込まない）。
2. **新規追加するモデル固有コンポーネント**:
   - `include/shelf/models/muse_glimmer/kernels/mcu_abi.h` — MuseGlimmer 用ワーカー引数 ABI（`sparse_mode`、`anchor_pos`、`full_fallback_steps`、異常検知スコア出力スロットを含む）
   - `src/shelf/models/muse_glimmer/kernels/mcu_lm_head.hip` — `final_norm` (`DIRECT`) + 6-bit EXL3 `lm_head`（パディング語彙 `202112`）+ `output_multiplier` + `final_logit_softcapping (20.0)` の MCU ワーカー
   - `src/shelf/models/muse_glimmer/model/mcu_decode.hip` / `mcu_worker_images.cpp` — 常駐セッション初期化・HSACO 解決・`SHELF_MCU=auto` ポリシー連携
   - In-WGP Sampling 側で有効語彙 `202048` 境界と停止トークン（`200001`, `200008`）を厳守する。
3. **Lossless-Fallback SparseAttention 制御ループ（2 段階の異常検知）**:
   - **通常走行（`sparse_mode = 1`）**: Full Write（KV＋Quest `min/max` 更新）を維持しつつ、Global 13 層は Phase 3 の Sparse Read でトークンを生成する。一定間隔（例: `anchor_interval = 4〜8` トークン）または文脈境界を最新 Anchor 位置として GPU 上の制御構造体に記録する。
   - **異常検知トリガー（段階的導入）**:
     - **第 1 段（学習不要・即時検証可能）**: In-WGP Sampling 直後のロジット統計（Top-1/Top-2 マージン低下・上位エントロピー急増）および Global 13 層の粗スコア尾部質量（選択外ページに高上界スコアが残存した比率）から `sparse_risk` を算出する。
     - **第 2 段（必要時・軽量監視ヘッド追加）**: 第 1 段でフォールバック率（目標 2〜5% 以下）と再現率（99%+）の両立が足りない場合のみ、`project_sugar_gpu_mcu_cheats_roadmap.md` Priority 3 記載の軽量監視ヘッド（`sparse_risk` 出力・`+256 B` 相当）を追加する。
   - **サブミリ秒 GPU 内 REWIND → Full 引き直し**:
     - `sparse_risk > threshold` を検知した瞬間、Micro-FSM が CPU へ戻らず GPU 内で `pos` を直近 Anchor（または直前トークン `pos - 1`）へ巻き戻し、`sparse_mode = 0`・`full_fallback_steps = W`（例: 4〜8 ステップ）へ遷移する。
     - MuseGlimmer 1.5 は **Recurrent State 0 B・線形 Paged KV** かつ Full Write 済みのため、**KV スナップショット退避も状態復元も不要**で、ポインタ位置のロールバックと `sparse_mode = 0` での再実行のみで完全にクリーンな Full Attention 引き直しが成立する。
     - `full_fallback_steps` 消化後、自動的に `sparse_mode = 1` へ復帰する。
4. **GPU-MCU 上流実装規約（必須・例外なし）**:
   - 生 AQL は `validate_aql_kernarg_buffer` / `prepare_and_build_aql_packet` / `submit_host_checked` を必ず経由する。
   - 無期限 `hipStreamSynchronize` を置かず、`GpuMcuPersistentSession::wait_stream` または `gpu_mcu_wait_stream_bounded` を使う。
   - 常駐 FSM 稼働中の `hipMalloc`・バッファ再確保・未同期 H2D を一切行わない。
   - 新規 GPU テストすべてに `RESOURCE_LOCK qwen4_megakernel` を付与し、単一 GPU では `ctest -j 1` で実行する。
5. **検証手順（Phase 4a）**:
   - CPU 防御ゲート＋ASan/UBSan＋`test_gpu_mcu_fsm_fault_injection_cpu` / `test_gpu_mcu_bounds_fuzz_cpu` に REWIND 遷移（正常復帰・連続フォールバック・バースト境界・最大長到達・停止トークン出現）を追加して PASS させる。
   - 64K / 128K の Needle-in-a-Haystack および長文コード編集ベンチマークで、**フォールバック率（目標 2〜5% 以下）・再現率（Full Attention 比 99%+）・実測 tok/s・KLD** を計測する。

#### Phase 4b: DFlash2 自律ループ ＋ Lossless-Fallback Verify 統合（`exp-muse-mcu-p4b`、条件付き Go/No-Go）

> [!IMPORTANT]
> **着手ゲート**: Phase 4a が ACCEPT となり、かつ DFlash2 併用時の長文ワークロードにおいて「Micro-FSM による DFlash2 ラウンド間ホスト往復削減＋Verify 中の Sparse→Full REWIND 統合」が投資に見合うとプロファイルで確認できた場合のみ着手する。

1. **新規設計範囲**（前例なしのため事前設計レビュー必須）:
   - Micro-FSM に DFlash2 ラウンド状態機械を追加: `TARGET_VERIFY (M=8, 5-layer tap, sparse_mode=1/0)` → `SPARSE_RISK_CHECK（異常時は即 REWIND して sparse_mode=0 再 Verify）` → `DFLASH2_DRAFT (Conv + Attn + Selector + 3-bit head_screen)` → `IN_WGP_SAMPLE_AND_COMPARE` → `KV_COMMIT_OR_ROLLBACK`。
   - `formal/gpu_mcu/` の Lean 4 制御プレーン仕様を拡張し、Sparse REWIND・DFlash2 ロールバック・ページ境界・最大バースト長・エラー脱出経路の不変条件を形式証明する。
2. **段階的実機投入**:
   - CPU ゲート・サニタイザー・Lean 4 証明をすべて通した後、再起動可能なローカル実機で単体スモーク（1 ラウンド → REWIND 強制発火 → 複数ラウンド）を確認してから共有／本番計測環境へ投入する。

---

## 5. 共通検証ゲート・完了基準（全 Phase 共通）

各 Phase は GPU テストを 1 本も実行する前に、以下の **CPU 事前防御ゲート** を順にすべて通過させる（詳細: [docs/developer/workflow.md](../../developer/workflow.md)）。

### 5.1 CPU 事前防御ゲート（必須）

```bash
cmake --build build --parallel
python3 tools/check_kernel_spills.py --build-dir build
python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench
pytest -v tests/python/test_check_mcu_hsaco_static_safety.py
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
```

- Phase 4（FSM / 制御プレーン変更時）は追加で以下を必須とする:
  - AddressSanitizer / UndefinedBehaviorSanitizer ビルドによるホスト側境界・リーク検査。
  - Lean 4 形式検証:
    ```bash
    (cd formal/gpu_mcu && lake clean && lake build)
    python3 tools/check_lean_hygiene.py --axioms --verbose
    python3 tests/unit/test_gpu_mcu_lean_verify.py --require-lake
    ```

### 5.2 GPU 必須受入・品質・性能ゲート

```bash
CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build
```

- 必須受入テストは **SKIP 0・FAIL 0**。
- `-DSHELF_HY4_ONLY=ON` のビルド健全性も確認する。
- 実モデル同一入力 KLD スモーク: `scripts/check_real_model_kld_smoke.py --mode quality+compute` で KLD・Top-1 一致・Greedy 出力 ID・終了時リソース `(kv=0, seq=0, gdn=0)` を確認する。
- 性能比較は同一 GPU・ABBA 交互計測・速度連動 `tg`・非反復プロンプトで実施し、Greedy 中央値＋`CV%` および公式 Sampling（固定シード）1 回を併記する。
- Phase 3 / 4a / 4b（SparseAttention 関連）では、上記に加えて **64K / 128K Needle-in-a-Haystack 再現率・フォールバック発火率・長文コード編集品質**を必須評価項目とする。

### 5.3 ドキュメント・既定ポリシー同期（マージ前必須）

- **既定ポリシー再評価**: 各 Phase 完了時に [docs/developer/default_policies.md](../../developer/default_policies.md) の `MuseGlimmer 1.5` 行を確認し、既定値（Megakernel ON/OFF、Sparse 既定 ON/OFF、DFlash2 検証行予算、KV 既定等）を変更するか否かとその根拠を記録する。変更する場合は同一コミットで同期する。
- **契約・性能正本の同期**:
  - 確定した実行契約・環境変数・フォールバック条件: [docs/developer/museglimmer.md](../../developer/museglimmer.md)
  - 新しい確定実測値: [docs/perf/current.md](../../perf/current.md)
  - 実験経緯・実測表・ACCEPT/REJECT 結論: 本ファイル（第 6 節へ追記）
- **コード衛生**: コード内コメント 0 件、public ヘッダは `<shelf/...>` プレフィックス、単発スクリプトを残さない、`git diff --check` クリーン。

---

## 6. 実験ログ・実測結果と採否判定

### 6.1 設計改訂（Centroid $\mu$ + 最大半径 $r$・512K/1M 長文拡張・最終チャンク自動 Full 保護）

Phase 3a/3b の実装・実機検証過程で、当初の Quest 型 `(k_min, k_max)` 固定 Top-K から以下の設計へ発展・確定した（Quest 型は `SHELF_MUSE_GLIMMER_SPARSE_METRIC=quest` の A/B 比較用オプトインとして保持）。

1. **重心 $\mu$ + 最大半径 $r$ による厳密コーシー・シュワルツ上界**:
   - 各ページ（16 トークン）の Key ベクトル重心 $\mu$（BF16）と丸め後の重心からの最大距離 $r$（FP32 スカラー 1 個）のみを保持し、メタデータ容量を Quest 比ほぼ半減（1 ページ 520 B/layer）。
   - Weightless QK-Norm により $\|q\|_2 \le \sqrt{128}$ が成立するため、Decode 上界は $\langle q, \mu \rangle + \sqrt{128} \cdot r$ の 1 回の内積で厳密に抑えられる。Prefill 64 行タイル上界は $\min(\langle q_\mu, k_\mu \rangle + \|q_\mu\|_2 r_k + r_q \sqrt{128},\ \langle q_\mu, k_\mu \rangle + \sqrt{128} r_k + r_q \|k_\mu\|_2,\ 128)$ とし、$r_q r_k$ の二乗発散を排除した。
2. **GQA 16:1 協調選択 ＋ 動的 Top-P ∩ Top-K**:
   - KV ヘッド（2 本）を共有する 16 本の Query ヘッド全体で最大マージンを集約し、グループ共通の採用ページリングへ格納することで GQA 帯域効率を維持。
   - 先頭 Sink + 直近 Local の実測 LSE に対し、確率質量寄与 $\epsilon$（既定 `0.01`）未満のページを自動打ち切りつつ、文脈長に応じて上限を自動スケール（最大 1M トークン＝`kMaxCtrlPages=65536`、`kRingCap=2048`、16 段二分探索）。
3. **最終プロンプトチャンク自動 Full Attention 保護（`SHELF_MUSE_GLIMMER_SPARSE_PREFILL_FULL_FINAL_CHUNK=1` 既定 ON）**:
   - 256K / 512K の Needle-in-a-Haystack 実験において、フィラー主体の中間チャンクでは Sparse Prefill で 2.74×〜4.8× の大幅短縮を得られる一方、質問文を含む最終チャンクだけ 64 行タイル平均化で単一針ページを取りこぼす事象を確認。
   - 最終チャンク（`ctx.actual_outputs > 0 || req.compute_logits != 0`）のみ自動で Full Attention へ切り替えることで、総 Prefill 時間の増加を 1〜3% に抑えながら **256K・512K 双方で Needle 6/6 完全一致**を達成した。

### 6.2 実測ログ一覧（1× R9700 `gfx1201`・`rotg4:k5v4` 中心・基点 SHA `c9e36e2a`）

| 実験 ID | 実施日 | 基点 SHA | 条件（KV / モード / context / tg） | 基準 (A) | 候補 (B) | KLD / Top-1 / 再現率 / Fallback 率 | スピル / Waterfall | 判定 | 根拠メモ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exp-muse-mcu-p0` | 2026-12-21 | `c9e36e2a` | `rotg4:k5v4` Prefill (`pp 2K/16K/32K/64K`)・AR (`tg 64`, `ctx=128/32K/64K`)・DFlash2 (`rotg4:k5v4` & `bf16`) | `pp`: `2352.8 / 2078.8 / 1835.1 / 1475.3 tok/s`<br>`tg`: `29.37 / 28.44 / 27.93 tok/s`<br>DFlash2 (`rotg4`): `46.03 tok/s` (`37.25 ms/round`, 36 acc / 37 rnd)<br>DFlash2 (`bf16`): `45.52 tok/s` (`34.55 ms/round`, 22 acc / 25 rnd) | — | — | 0 / 0 | **ACCEPT** | `rocprofv3` で BF16 DFlash2 基準の EXL3 GEMM が `26.86 ms/round`（`occ=12.0`, 624 GB/s 帯域の 89.5%）を占めることを確定 |
| `exp-muse-mcu-p1` | 2026-12-21 | `c9e36e2a` | B=1 Persistent Decode MK（`rotg4:k5v4`, `shelf-bench tg 64`, `ctx=128`, 96 CTA + KLD スモーク） | `29.37 tok/s` (`34.05 ms/tok`) | **`32.47 tok/s` (`30.80 ms/tok`, +10.6%)** | KLD スモーク: **`mean_kld=0.00000732 nats`**, `max_kld=0.00002149`, **`top1=1.000` (0 flips)**, **`16/16` 一致**, リーク `(0,0,0)` | VGPR 200〜215, 0 spill / 0 WF (`occ=6.0`) | **ACCEPT** | 52 層 5/4-bit 混在 EXL3 + `rotg4:k5v4` を単一 cooperative launch 化。+10.6% の実測高速化（`SHELF_MUSE_GLIMMER_MEGAKERNEL=1`） |
| `exp-muse-mcu-p2` | 2026-12-21 | `c9e36e2a` | DFlash2 `M=1..8` Persistent Verify MK + 5 層 Tap（`bf16` 48 tok, `--dflash2-drafts 7 --no-dflash2-adaptive` + 32K Needle） | `34.55 ms/round`（`exl3_mul24_gemm` `occ=12.0`） | `37.14 ms/round`（Persistent MK `occ=6.0`, VGPR 239） | **BF16 48/48 完全一致**・32K Needle `'849261<\|eot\|>'` **6/6 一致** | VGPR 239, 0 spill / 0 WF (`occ=6.0`) | **オプトイン維持** | 短文では 52 層永続化による `occ=6.0` が既存 GEMM (`occ=12.0`) に `2.59 ms/round` 劣るため既定 OFF（`SHELF_MUSE_GLIMMER_VERIFY_MEGAKERNEL=1` で選択可） |
| `exp-muse-mcu-p3a` | 2026-12-21 | `c9e36e2a` | NoPE Global 13 層 Centroid+$r$ Sparse Prefill + Compact Unpack + 最終チャンク Full 保護（32K / 256K / 512K Needle, `rotg4:k5v4`） | 256K Full Prefill: `370.68 s` (`707 tok/s`, 末尾 `426 tok/s`)<br>512K Full 推定: ~`1,400 s` | 32K: **`15.1 s` (`2,252 tok/s`)**<br>256K: **`135.42 s` (`1,936 tok/s`, `2.74×` / `-235.3 s`)**<br>512K: **`290.10 s` (`1,807 tok/s`, 520K 末尾も `1,579 tok/s`, 約 `4.8×`)** | 32K `'849261'` **6/6**<br>256K `'739184'` **6/6**<br>512K `'618429'` **6/6**<br>VRAM `30.50 / 30.66 GiB` | VGPR 9〜35, 0 spill / 0 WF (`occ=16.0`) | **ACCEPT** | Full Write 維持のまま 256K〜512K Prefill を 2.74×〜4.8× 加速し、全 Needle 6/6 完全再現（`SHELF_MUSE_GLIMMER_SPARSE_PREFILL=1`） |
| `exp-muse-mcu-p3b` | 2026-12-21 | `c9e36e2a` | NoPE Global 13 層 Centroid+$r$ GQA 16:1 動的 Top-P ∩ Top-K Sparse Decode（`rotg4:k5v4`, `shelf-bench tg 64`, `ctx=64K / 256K / 512K`） | 64K 基準 FULL: `27.93 tok/s`<br>256K MK FULL: `16.22 tok/s` (`61.65 ms`)<br>512K MK FULL: `10.99 tok/s` (`91.01 ms`) | 64K SPARSE: **`29.33 tok/s` (`34.09 ms`)**<br>256K SPARSE: **`27.51 tok/s` (`36.35 ms`, `1.70×` / +69.6%)**<br>512K SPARSE: **`24.82 tok/s` (`40.30 ms`, `2.26×` / +125.8%)** | 64K/512K token sum `15091` 完全一致・256K/512K Needle **6/6 完全一致**・512K VRAM `27.12 GiB` (`kv_reserved=8.78 GiB`) | 0 spill / 0 WF (`occ=6.0`) | **ACCEPT** | 512K で 2.26×（`-50.71 ms/tok`）の実測加速と 6/6 Needle 完全再現を両立（`SHELF_MUSE_GLIMMER_SPARSE=1`） |
| `exp-muse-mcu-p4a` | 2026-12-21 | `c9e36e2a` | GPU-MCU AR 自律ループ + 6-bit LM Head + 学習不要 Lossless-Fallback REWIND（92 CTA, `rotg4:k5v4`, `ctx=128 / 64K / 256K` + 32K Needle + KLD スモーク） | `ctx=128` 基準: `29.37 tok/s`<br>64K 基準 FULL: `27.93 tok/s` | `ctx=128`: **`30.67 tok/s` (`p50 31.25 tok/s`, +4.4〜6.4%)**<br>64K SPARSE: **`27.03 tok/s` (`p50 27.50 tok/s`, `fallbacks=0`)**<br>256K 合成反復 (Fallback 発火実測): `10.91 tok/s` (`fallbacks=8, rewinds=8`, 低マージン `0.0729` で自動救済) | KLD スモーク: **`mean_kld=0.00000950 nats`**, `max_kld=0.00005621`, **`top1=1.000` (0 flips)**, **`16/16` 一致**, リーク `(0,0,0)`<br>強制 REWIND: **16/16 トークン完全一致** + 8 ステップ後 `sparse_mode=1` 自動復帰・32K Needle `'849261<\|eot\|>'` **6/6 一致** | VGPR 170〜175 / 83, 0 spill / 0 WF (`occ=8.0/16.0`, `max_blocks_per_wgp=4/7`), MCU HSACO 静的検査 OK (`--build-dir` & `--binary`) | **ACCEPT** | 既存 Control CU FSM の `kMcuNodeMtpLoopBranch` 無改修で GPU 内サブミリ秒 REWIND＋自動復帰を実証。オプトイン（`SHELF_MUSE_GLIMMER_MCU=1`）で提供 |
| `exp-muse-mcu-p4b` | 2026-12-22 | `1b4662b5` | Split-AQL GPU-MCU Verify（26 専用カーネル・`barrier=1/0` 混在＋Lane 1 並列 `Gemm5Gate`・8-tile WMMA・内蔵 6-bit LM Head + REWIND＋FFN スキップ PoC、`rotg4:k5v4` / `bf16`） | 短文 DFlash2 通常 HIP Graph: `52.07 tok/s` (`42.05 ms/rnd`)<br>Phase 2 Verify MK: `53.88 tok/s` (`occ=6.0`, VGPR 239)<br>BF16 AR 基準: `29.63 tok/s` (`p50 30.00`) | **Split-AQL MCU (FFN-Skip OFF)**: 短文 DFlash2 **`52.68 tok/s`** (`52 層 32.75 ms`, `MlpGU 545.6 GB/s`, `Qkv+Gate 628 GB/s` 相当, `last=34.20 ms`) / BF16 AR `p50 30.61 tok/s`<br>**FFN-Skip PoC**: `Static Mid8 (15.4%)` で `HOST_EPOCH_AVG 36.96 → 34.02 ms` (`last=31.39 ms`, `-2.94 ms` 理論通り短縮)<br>**64K/128K Needle DFlash2**: 64K Prefill `45.36s → 32.14s` (`1.41×`), 128K Prefill `123.97s → 65.22s` (`1.90×`) | **BF16 AR 16/16 完全一致** (`SUM=2618`)<br>**強制 REWIND 96/96 完全一致**<br>**64K Needle `'941728'` (`rewinds=1` 自動救済)・128K Needle `'583204'` (`rewinds=1` 自動救済)** いずれも **6/6 一致**<br>FFN-Skip PoC: 無学習モデルでの静的 15% 飛ばしは DFlash2 受理長が低下（`54→43`）、単純 $\rho_l$ 閾値＋REWIND は REWIND 1 回 `+34 ms` のコストが障壁であることを定量確認 | 全 26 カーネル VGPR 8〜107（EXL3 WMMA すべて VGPR 83〜87, **`occ=16.0` MAX**）, 0 spill / 0 WF, MCU HSACO 静的検査 OK (`--build-dir` & `--binary`), `test_muse_glimmer_direct_contract` PASS | **ACCEPT（オプトイン）** | Verify を巨大 MK にせず `barrier=1/0` 混在 AQL へ分割することで `occ=6.0 → 16.0` 回復と通常 HIP Graph 超え・既存 `micro_fsm` 無改修の PC ジャンプ FFN スキップ・64K/128K 実データ自動 REWIND 救済を実証（`SHELF_MUSE_GLIMMER_SPLIT_MCU=1`） |
| `exp-muse-mcu-p4b-opt1` | 2026-12-22 | `dda4854a` | Split-AQL Verify 最適化 5 施策（B1 Attention 毎ページ Global R/W 解消・B2 小グリッド融合＆`w.norm` LDS 化・B4 `MlpGU` `rows<=2` 適応 Split-K=2・A6 極小後処理 `kChain`＋`s_dcache_inv`・B6 固定 2-Stage 3-bit `head_screen` → Top-32 6-bit LM Head、`rotg4:k5v4` ABBA） | 最適化前 Split-MCU:<br>AR `ctx=128`: `29.30 tok/s` (`33.94 ms`)<br>AR `ctx=4096`: `27.72 tok/s` (`35.87 ms`)<br>DFlash2 (`drafts=7`): `62.87 tok/s` (`VERIFY_GPU 37.51 ms/rnd`, `epoch_avg 37.10 ms`, `last 34.26 ms`)<br>通常 HIP Graph ABBA:<br>AR `ctx=128`: `29.63/29.64 tok/s`<br>DFlash2: `VERIFY_GPU 36.77 ms/rnd` (`70.24/70.14 tok/s`, 43 rnd) | **最適化後 Split-MCU (ABBA)**:<br>AR `ctx=128`: **`32.13/32.12 tok/s`** (`epoch_avg 30.95 ms`, 最適化前比 **`-2.99 ms` / `+9.7%`**, HIP Graph 比 **`+8.4%`**)<br>AR `ctx=4096`: **`30.19 tok/s`** (`p50 30.24`, `epoch_avg 32.94 ms`, **`-2.93 ms` / `+8.9%`**)<br>DFlash2 (`drafts=7`): **`65.38/65.52 tok/s`** (`VERIFY_GPU 36.15 ms/rnd` で HIP Graph `36.77 ms/rnd` を **`-0.62 ms/rnd`** 上回る, `epoch_avg 35.29 ms`, `last 31.30 ms`) | B6 `head_screen`: 6-bit 全語彙と AR `ctx=128/4096` (`last_margin=0.0073` 含む) および DFlash2 **128/128 トークン完全一致**・強制 REWIND 完全一致・`test_muse_glimmer_parity_gpu` PASS・CPU required **253/253 PASS**<br>KLD (`quality`, `rotg4:k5v4`): `mean_kld=0.00174`, `top1=1.000 (0 flips)`, `token_match=32/32`, `leak=(0,0,0)`（BF16: `mean_kld=0.00013`, 32/32 一致）<br>知見: RDNA4 で `load_nt_u32` を EXL3 WMMA 重みへ適用すると L2/L3 プリフェッチを阻害し `+3.6〜4.1 ms` 悪化するため不採用 | 全 31 カーネル 0 spill / 0 WF（Attention 6 本 VGPR 101〜117 `occ=12.0`、融合 2 本 VGPR 40/47 `occ=16.0`、3-bit `head_screen` 3 本 VGPR 24/70/88 `occ=16.0`）、HSACO 静的検査 OK (`--build-dir` & `--binary`) | **ACCEPT（オプトイン）** | 52 層本体＋LM Head の非 MCU 律速を `-1.8〜-3.0 ms/epoch` 圧縮し、DFlash2 Verify ラウンド単価・AR `ctx=128/4096` とも通常 HIP Graph を実測で上回った。次段階は A1（DFlash2 完全自律ループ）および A2（部分層 REWIND）へ進む |
| `exp-muse-prefill-opt` | 2026-12-22 | `c4475899` | 短中長文 Prefill 最適化（RoPE 行単位 LDS 共有・GQA 共有転置 FP16 WMMA Prefill Attention＋RNE/正確オンライン softmax・EXL3 `prefill_super64` 4-bit 高速復号＋128-bit XOR LDS＋`WPE=6` スケジュール・MuseGlimmer 2-Norm＋残差＋多平面回転融合、`pp 2K/8K/32K`） | `pp2048` (`rotg4:k5v4`): `818.80 ms` (`2,501.2 tok/s`, 1,518 launches)<br>`pp2048` (`bf16`): `816.77 ms` (`2,507.4 tok/s`) | `pp2048` (`rotg4:k5v4`): **`694.56 ms`** (**`2,948.7 tok/s`**, **`-124.2 ms` / `+17.9%`**, 845 launches)<br>`pp2048` (`bf16`): **`707.70 ms`** (**`2,893.9 tok/s`**, **`-109.1 ms` / `+15.4%`**)<br>`pp8192`: **`2,905.53 ms`** (**`2,819.5 tok/s`**)<br>`pp32768` (Dense): **`12,991.63 ms`** (**`2,522.2 tok/s`**) | `test_rope` 42/42・`test_paged_attention` 218/218・`test_exl3_mul24_linear`・`test_muse_glimmer_parity_gpu`・`test_kv_rotg4` 全 PASS・実モデル 256 tok 入力 `chunk=2048` vs `32` で **32/32 Greedy ID 完全一致** | 全 2,825 カーネル 0 spill / 0 WF、MCU HSACO 静的検査 OK、CPU required 253/253 PASS | **ACCEPT** | Radiance 2.11.0 (IQ4R 1× R9700, `2,560〜2,970 tok/s`) と同帯域へ到達。残差は EXL3-INT8 構造差（128-K スケール畳み込み・出力 FWHT128・独立 `suh`・dense scratch 展開）。`split_cols` は `gemmd` の活性再読増で悪化するため不採用（`70f29967`） |
| `exp-muse-dflash2-diag` | 2026-12-22 | `70f29967` | DFlash2 受理長・タスク別ベンチ切り分け（`rotg4:k5v4`, 512 tok 生成, `--no-dflash2-adaptive`, 文章/コード/JSON × 思考あり/オフ × Greedy/Sampled × `d=7/d=15/tree16`） | 思考あり文章 (`d=7` HIP): `66.54 tok/s` (`41.29 ms/rnd`, `emit=2.747`)<br>思考オフ文章 (`d=7` HIP): `54.47 tok/s` (`41.51 ms/rnd`, `emit=2.261`) / Sampled `46.50 tok/s` (`emit=1.943`)<br>思考オフコード (`d=7` HIP): `94.89 tok/s` (`41.74 ms/rnd`, `emit=3.961`) / Sampled `86.12 tok/s` (`emit=3.599`) | 思考オフ文章 `tree16_d7`: **`56.82 tok/s`** (`49.14 ms/rnd`, `ver=42.36 ms`, `emit=2.792`, +23.5% 受理増)<br>思考オフコード `chain_d15`: **`99.38 tok/s`** (`48.06 ms/rnd`, `ver=42.05 ms`, `emit=4.776`)<br>構造化 JSON `chain_d7`: **`144.59 tok/s`** (`41.58 ms/rnd`, `emit=6.012`, 全受理 `51.8%`)<br>構造化 JSON `chain_d15`: **`177.80 tok/s`** (`47.90 ms/rnd`, `ver=41.83 ms`, **`emit=8.517`**) | `head_screen` ON/OFF で受理長完全一致（`3.961`）、`bf16` KV 比は `4.121` vs `3.961`（+4%）。`tap` 位置・`embed_norm` 非適用・`F16→BF16` 変換・`grouped_dynamic_conv` は正常を確認 | — | **診断完了** | DFlash2 実装にバグなし。`M=16` Verify（`d=15` / `tree16`）が `M=8`（`36.1 ms`）比 **`+6.0 ms/rnd`（`42.1 ms`）** 重いことが Tree / `d=15` の伸びを抑える主因であり、次施策 B3（`M=16` 1-pass WMMA＋Tree Verify）・A5（Split-MCU Sample）・A1（自律ループ）・A2（部分層 REWIND）の優先順を確定 |
| `exp-muse-mcu-b3-a5-a1-a2` | 2026-12-22 | `70f29967` | Split-MCU 拡張（**B3**: 1-pass `M=16` WMMA＋Tree Verify＋WMMA 転置 `codes` `[p][g][s][h][m][8B]`＋512t 融合 Norm＋`kSplitAttnSplits=16`・**A5**: 確率的サンプリング `temp>0`＋3-bit `head_screen` 結合 `top_k<=64` / 全語彙 `sampling_sample_row`・**A1**: MCU 内融合 `embed+rmsnorm`＋coherent mapped `dev_dyn`＋アイドル時 `wait_stream` 省略・**A2 PoC**: 部分層チェックポイント REWIND、`rotg4:k5v4`） | **B3 (`M=16`)**: 最適化前 Split-MCU `M=16` `39.37 ms` (`ctx=180`), HIP Graph `d=15` `ver_gpu=41.66〜41.95 ms` / `tree16` `42.27〜42.86 ms`<br>**A5 Sampled (`temp=1.0, top_p=0.95, top_k=64`)**: HIP Graph `d=15` `ver_gpu=41.64 ms` (`62.26 tok/s` code) / `42.02 ms` (`73.06 tok/s` prose), `m1_full` (`top_k=0`) `29.34 tok/s`<br>**A1 (`M=1` Decode)**: HIP Graph `30.22 tok/s`<br>**A2 REWIND**: Layer 0 全戻し (`full_rw_L32_m2.0`) `epoch_avg=42.09 ms` (`last=63.13 ms`, 罰則 **`+32.50 ms/rewind`**) | **B3**: `ctx=180` で `M=1` **`29.88 ms`**・`M=8` **`34.20 ms`**・`M=16` **`36.30 ms`**（`M8→M16` 差を `+6.0 ms → +2.10 ms` へ約 1/3 圧縮）。512 tok 実測で `mcu_d15` `ver_gpu=39.49〜41.06 ms`（code `80.39 tok/s` vs HIP `71.67`）・`mcu_tree16` `ver_gpu=40.58〜40.81 ms`（json `95.50` / prose `76.59 tok/s`、HIP 比 **`-1.7〜-2.1 ms/rnd`**）<br>**A5 Sampled**: `mcu_d15_k64` `ver_gpu=39.63〜40.34 ms`（code **`68.35 tok/s`** +9.8% / prose **`74.57 tok/s`**）・`mcu_m1_full` **`31.24 tok/s`** (+6.5%)<br>**A1**: `mcu_m1_fused_embed` **`31.71 tok/s`** (`epoch_avg=30.63 ms`, +4.9%)、`d=15` `epoch_avg=39.01 ms`<br>**A2 PoC**: 部分層 REWIND @ L32 `epoch_avg=35.00 ms` (`last=43.89 ms`, 罰則 **`+13.26 ms/rewind`**, **2.45× 削減**)、@ L40 `last=40.00 ms`（罰則 **`+9.37 ms/rewind`**, **3.47× 削減**） | **B3**: `d=15` / `tree16` とも HIP Graph と 50〜105 トークン連続一致<br>**A5 Sampled**: `d7_k64` / `d15_k64` で 45〜74 トークン連続一致、`m1_full` 57/64・`d7_full` 63/64 一致<br>**A1**: `hip_m1` と **64/64 完全一致**<br>**A2 PoC**: 100% 強制部分 REWIND（63/63 回）で L32・L40 とも **64/64 完全一致**、`part_rw_L40_m2.0`（16 回 REWIND）も **64/64 完全一致**。一方、非融合 FFN-Skip プランの基底税（`+0.7 ms`）と密 52 層モデルの再計算率により FFN-Skip 自体は依然オプトイン OFF が妥当 | 全 2,827 カーネル（Split-MCU 33 本）0 spill / 0 WF（WMMA すべて `occ=16.0`、Attention `occ=10.0〜12.0`）、MCU HSACO 静的検査 OK、CPU required **253/253 PASS**、`test_architecture_boundaries` 5,322/5,322 PASS | **ACCEPT（B3/A5/A1 採用・A2 は PoC 記録のみ）** | B3 で `M=16` 1-pass Verify・Tree Verify を HIP Graph 比 `-1.7〜-2.1 ms/rnd` 優位に引き上げ、A5 で公式 Sampled (`temp>0`, `top_k<=64` Head-Screen 結合＋全語彙) を Split-MCU 完結化。A1 の `rocprofv3` 解析で DFlash2 ドラフター（`5.32 ms`）は 1-launch HIP Graph で既に帯域律速・ホスト往復は `~0.85 ms/rnd` と判明したため、3,142 行のドラフター HSACO 複製は見送り、MCU 内融合 Embed＋ゼロコピー `dev_dyn` を採用。A2 は 64/64 ロスレス部分層 REWIND（罰則 3.47× 圧縮）を実証したが、密 52 層・無学習 FFN-Skip では `節約 < 再計算罰則` で `tok/s` がベースライン（`31.71 tok/s`）に届かないため実装は取り下げ、PoC 記録のみ保持 |
