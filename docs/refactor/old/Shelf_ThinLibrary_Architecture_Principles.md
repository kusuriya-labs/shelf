# Shelf — 縦切りモデル＋薄い共通ライブラリ設計大方針

## 0. 本文書の位置付け

本書は、Shelf における縦切りモデル（`mistral5`・`hy4_flash`・`inkling2` および将来の新規モデルファミリー）と共通基盤（`runtime`・`inference`・`weights`・`apps/compute`）の間で重複している**非カーネル部品**を整理するための上位設計方針である。

本ディレクトリ（`docs/refactor/`）の文書は段階的リファクタリングのための作業手順書である。各 Gate の完了後は、現在有効な契約のみを [docs/developer/architecture.md](../developer/architecture.md) 等の開発者文書へ反映し、実験・採否の経緯は `docs/research/` へ分離する。

実装着手前に、現行の [AGENTS.md](../../AGENTS.md)、[docs/developer/architecture.md](../developer/architecture.md)、[docs/developer/workflow.md](../developer/workflow.md)、[tests/unit/test_architecture_boundaries.cpp](../../tests/unit/test_architecture_boundaries.cpp) および実コードとの整合性を確認すること。矛盾がある場合は根拠を明示し、解消せずに既存契約を変更しない。

本書に示す新規ターゲット名・ヘッダ名・型名は設計上の候補である。同等の既存機構がある場合はそれを正本として再利用し、同じ責務を持つ型や層を二重化しない。

---

## 1. 目的と基本方針

Shelf のモデル実装には、現在 2 つの系統が存在する。

1. **共通 Runtime 搭載型**: `qwen35` / `qwen4` / `plamo3` / `hunyuan_dense`（`ModelDefinition` → `Program` → `Executor` → `ContinuousBatcher` 上で動作）。
2. **縦切り自己完結型**: `mistral5` / `hy4_flash` / `inkling2`（極小カーネルと薄い境界のみを共有し、実行ループ・融合カーネル・独自 TP 通信をモデル内で完結）。

本リファクタリングの目的は、**縦切りモデルを共通 `Executor` フレームワークへ無理に統合することではない**。代わりに、以下の設計原則を確立する。

> **計算パス（Forward・融合カーネル・モデル固有 TP/DCP 通信・HIP Graph 区間・投機状態ロールバック）は縦切りモデル側に残し、モデル計算と直交する制御ロジック・データ構造・プロトコルだけを「制御の反転を行わない薄いライブラリ」として抽出する。**

設計の優先順位は次のとおりとする。

1. 推論結果の正しさ、数値決定性、投機デコードおよびキャンセル時の状態整合性を維持する。
2. RDNA4（gfx1201）上での性能・VRAM 効率・Launch 数を維持する。共通化のために性能を犠牲にしない。
3. モデル間の機能格差（あるモデルだけ presence penalty・grammar・ループ防止・prefix cache が未対応になる状態）を解消する。
4. 同一アルゴリズム・データ構造・プロトコルの正本を 1 つにし、バグ修正の横展開コストを削減する。
5. 将来の新モデル立ち上げ時に、既存の薄いライブラリを組み合わせるだけでサービング品質・Prefix Cache・TP ホスト管理を即座に揃えられる状態を作る。

---

## 2. 責務の線引き（ライブラリ化するもの vs モデル個別に残すもの）

### 2.1 薄いライブラリとして共通化する対象

| 領域 | 責務（ライブラリ側） | モデル側に残す実体 | 既存のお手本 |
|---|---|---|---|
| **Logit Processor・ガード** | grammar bitmask、presence/repetition penalty、ループ防止、logit bias、`ja_langmix_guard` の純粋ロジック | ロジット生成、GPU 融合サンプリング高速経路、トークン確定ループ | `shelf_spec_coupling` |
| **stdio JSONL サービング** | JSONL 入出力、`batch_frames`、`op` 解析、`cancel`/`mask`/`reconfigure`、`ThinkingBudget`・`PostThinkingSamplingState`・delayed grammar の状態遷移、`done` 整形 | Prefill / Decode / Verify 実行、モデル固有能力フラグ | `stdio_request_parse.h` / `stdio_mask.h` |
| **Prefix Radix・ページ管理** | 圧縮 Radix 木、ランク別ページ表、refcount、FreeList、CoW 計画（`PageCopy`）、`PrefixCachePolicy`（LRU / Geometric / TipOnly）、Banker 予約判定 | GPU 物理ページの実コピー、モデル固有状態（GDP / SWA / GDN / QSA / PLE）の D2H / H2D | `prefix_retention.h` |
| **TP ホスト基盤・トポロジ** | `RankWorkerPool`（epoch dispatch・`hipSetDevice`・エラー回収・abort 伝播）、`AbortableBarrier`、`ServeFatalState`、4-GPU PCIe switch トポロジ検出、P2P 疎通プローブ | AllReduce＋Residual/Norm 融合、DCP Top-K / LSE 通信、P2P リング上の独自プロトコル | — |
| **HIP Graph 管理** | `HipGraphLruCache<Key, MaxRanks>`、`ScopedGraphCapture` RAII、全ランク確実破棄とエラー集約 | Graph キー定義、ステップ記述子、キャプチャ区間の境界 | — |
| **投機統計・Adaptive K** | ラウンド・位置別受理率統計、ヒストグラム、EMA / ヒステリシス K 選択、Margin Early-Stop 判定、`merge_tp_top2` | ドラフト生成・検証実行、状態スナップショットとロールバック | `shelf_spec_budget` |
| **量子化テンソル補助** | Safetensors 上の EXL3 / `int8_w32` / MXFP4 のサフィックス解決・形状検証・TP N/K スライス・バイト数見積もり・KV 自動トリム計算 | チェックポイントの層名マッピング、モデル固有の重み構造体への格納 | `shelf_quant_reference` / `shelf_weights` |
| **GPU-MCU 実行基板＋In-WGP 部品** | AQL・Doorbell・連鎖起動・CU/WGP 分割・常駐 FSM コア・Lean 4 検証済み制御プレーン・In-WGP 汎用制御部品（DRY / Presence / JSON DFA / Shadow N-gram） | モデル固有 Worker HSACO（`qwen4_*` 等）、モデル固有ロールバック ABI・実行プラン（オプトイン採用） | `shelf_gpu_mcu` + `qwen4_batch_mtp_draft` 埋め込み方式 |

### 2.2 意図的にモデル個別実装へ残す対象（共通化しない）

- **モデル固有のアーキテクチャ演算・融合カーネル**: DSA・QSA・PLE・GDP・GDN・MLA・Engram・WideResidual、およびそれらと前後の Norm / Residual / Quantize を融合するカーネル。
- **モデル固有の GPU 通信融合カーネル**: `all_reduce_bf16_wr_fused_tp2`、`all_gather_dcp_topk`、`reduce_scatter_dcp_lse`、`tp_sum_f32_bcast` 等。
- **1 ステップ実行ループと Descriptor**: `Mistral5BatchDescriptor`、`Hy4StepParams`、`GraphPlan` の具体的な実行シーケンス。
- **GPU 状態のスナップショット・ロールバック**: GDP 5-slot ring、SWA snapshot、DFlash2 ring 等。
- **GPU-MCU のモデル固有 Worker HSACO・Megakernel**: 各モデルが自分のターゲットへ `shelf_embed_gpu_mcu_worker_hsaco` で埋め込み、HIP Graph で十分なモデルには強制導入しない（オプトイン原則）。

---

## 3. アーキテクチャ図と依存方向

```text
apps/compute (CLI・共通 stdio プロトコル層)
    ├── shelf_engine / shelf_runtime (共通 Executor 系統: qwen35 / qwen4 / plamo3 / hunyuan_dense)
    └── 縦切りモデル (mistral5 / hy4_flash / inkling2 / 将来の新モデル)
            ↓ （必要な部品だけを選択して呼ぶ・制御権はモデル側が保持）
    薄い共通ライブラリ群（相互依存を最小化・具体モデル非依存）
      ├── shelf_spec_budget        (既存: 検証行予算・Gate 6 で統計/Adaptive K 拡充)
      ├── shelf_spec_coupling      (既存: Gumbel-Max 投機結合)
      ├── shelf_logit_processors   (Gate 1: grammar / penalty / loop・langmix ガード / logit bias)
      ├── shelf_prefix_radix       (Gate 3: 純粋 Radix 木・Refcount・CoW・Banker・Retention)
      ├── shelf_tp_host            (Gate 4: RankWorkerPool・AbortableBarrier・PCIe トポロジ・P2P プローブ)
      ├── shelf_hip_graph_util     (Gate 5: HipGraphLruCache・ScopedGraphCapture RAII)
      ├── shelf_quant_io           (Gate 7: 量子化テンソル検証・TP スライス・サイズ見積もり)
      ├── shelf_gpu_mcu            (既存・Gate 8 で純粋化: AQL/Doorbell/常駐 FSM 基板＋In-WGP 汎用部品; オプトイン)
      └── shelf_cpu_moe_runtime    (既存: ホスト CPU MoE)
            ↓
    kernels (極小プリミティブ・融合カーネル) / weights / quantization / io / gpu / core
```

### 3.1 依存ルール（`test_architecture_boundaries` との整合）

1. **具体モデル非依存**: すべての薄いライブラリは `shelf/models/<family>` を include してはならず、`mistral5` / `hy4_flash` / `qwen35` / `qwen4` 等の具体モデル型・モデル名を参照しない。
2. **`shelf_runtime` への逆依存禁止**: 薄いライブラリは `Executor`・`ContinuousBatcher`・`ScheduledBatch`・`PagedKVPool` に依存しない。逆に `shelf_runtime` / `shelf_inference` が薄いライブラリを利用する方向とする。
3. **`SHELF_HY4_ONLY` ビルド互換**: `cmake/targets.cmake` の `if(SHELF_HY4_ONLY) return() endif()` より前に薄いライブラリターゲットを定義し、単体ビルドを壊さない。
4. **フレームワーク化の禁止**: 薄いライブラリがモデルの実行ループを所有しない。必要な拡張点は関数引数・POD 構造体・戻り値（計画データ）で受け渡し、仮想継承階層を持ち込まない。
5. **public ヘッダ規則**: すべての public ヘッダは `<shelf/...>` プレフィックスで include する。

---

## 4. RDNA4 性能契約・リソースライフサイクル契約

以下を全 Gate 共通の禁止事項とする。

- ホットパス（1 トークン / 1 バッチの GPU 実行ループ）への新たな動的メモリ確保、仮想ディスパッチ、余分なストリーム同期、不要な D2H / H2D / D2D コピーの追加。
- 共通化のための既存融合カーネルの分割、Launch 数増加、VGPR/SGPR スピルまたは Waterfall の導入。
- 構造リファクタリングのコミットに、合意のないアルゴリズム変更・既定値変更・性能退行を混在させること。
- テストのスキップ・しきい値緩和による通過の偽装。
- 移行完了後の旧実装・互換 alias・forwarding wrapper の恒久残存。

GPU リソース（`hipGraphExec_t`・`hipEvent_t`・`hipStream_t`・P2P バッファ等）を扱うユーティリティは、以下のライフサイクル契約を満たすこと。

- 明示的な `shutdown()` / `invalidate_and_destroy()` 経路を用意し、デストラクタは最終フォールバックとする。
- cleanup 途中でエラーが起きても残りのリソースをすべて解放し、最初の失敗を落とさず報告する。
- 解放順序を決定的にする（各リソースの所有デバイスへ `hipSetDevice` してから破棄する）。

---

## 5. Gate 構成と実施順序

各 Gate は独立した worktree（`<repo>/.worktrees/`）で実施し、単体でビルド・テスト・レビューが完了できる粒度とする。

| Gate | 手順書 | 主対象 | 完了状態 |
|---|---|---|---|
| **Gate 1** | [Shelf_ThinLib_Gate1_LogitProcessor_Guards_Guide.md](Shelf_ThinLib_Gate1_LogitProcessor_Guards_Guide.md) | `presence_penalty`・grammar bitmask・`logit_bias`・`ja_langmix_guard`・ループ防止フック | `ScheduledRequest` 非依存の `shelf_logit_processors` が確立し、`mistral5`・`hy4_flash`・共通 `runtime` から同一契約で利用できる |
| **Gate 2** | [Shelf_ThinLib_Gate2_StdioServing_Protocol_Guide.md](Shelf_ThinLib_Gate2_StdioServing_Protocol_Guide.md) | `apps/compute/{stdio_server.hip, mistral5_compute.cpp, hy4_compute.cpp}` | JSONL プロトコル・リクエスト状態遷移・`commit_token`・`done` 整形が共通化され、モデル別の重複ループが解消される |
| **Gate 3** | [Shelf_ThinLib_Gate3_PrefixRadix_PagePool_Guide.md](Shelf_ThinLib_Gate3_PrefixRadix_PagePool_Guide.md) | `mistral5/slot_pool.*`・`hy4_flash` prefix/page 管理・`inference/prefix/*` | `PagedKVPool` 非依存の `shelf_prefix_radix` が確立し、Radix 木・Refcount・CoW・Banker・Retention の正本が一本化される |
| **Gate 4** | [Shelf_ThinLib_Gate4_TpHost_Topology_Guide.md](Shelf_ThinLib_Gate4_TpHost_Topology_Guide.md) | `mistral5/{tp_team.*, graph.cpp, serve_state.h}`・`hy4_flash/{tp_team.h, sync.h, residency.cpp}` | `RankWorkerPool`・`AbortableBarrier`・`ServeFatalState`・PCIe 4-GPU トポロジ検出・P2P プローブが `shelf_tp_host` に一本化される |
| **Gate 5** | [Shelf_ThinLib_Gate5_HipGraph_Cache_Capture_Guide.md](Shelf_ThinLib_Gate5_HipGraph_Cache_Capture_Guide.md) | `mistral5/graph.*`・`hy4_flash/graph.*`・`inkling2/executor.h` | `HipGraphLruCache<Key, MaxRanks>` と `ScopedGraphCapture` が `shelf_hip_graph_util` に確立し、重複するキャッシュ・破棄コードが解消される |
| **Gate 6** | [Shelf_ThinLib_Gate6_SpecStats_DynK_Guide.md](Shelf_ThinLib_Gate6_SpecStats_DynK_Guide.md) | `mistral5/mtp.*`・`hy4_flash/generate.*`・`shelf_spec_budget` | 投機統計・Adaptive K・Margin Early-Stop・`merge_tp_top2` が `shelf_spec_budget` 周辺に整理される |
| **Gate 7** | [Shelf_ThinLib_Gate7_QuantCheckpoint_Helpers_Guide.md](Shelf_ThinLib_Gate7_QuantCheckpoint_Helpers_Guide.md) | `mistral5/checkpoint.cpp`・`hy4_flash/checkpoint.cpp`・`inkling2/checkpoint.cpp`・`shelf_weights` | EXL3 / `int8_w32` / MXFP4 の検証・TP スライス・バイト数見積もりの低レベル部品が `shelf_quant_io`（または `shelf_weights` 下位層）へ正本化される |
| **Gate 8** | [Shelf_ThinLib_Gate8_GpuMcu_Substrate_Decoupling_Guide.md](Shelf_ThinLib_Gate8_GpuMcu_Substrate_Decoupling_Guide.md) | `cmake/gpu_mcu/substrate.cmake`・`runtime/gpu_mcu/`・`shelf_qwen4` | `shelf_gpu_mcu` から Qwen4 固有 HSACO・ABI が分離され、純粋基板＋In-WGP 汎用部品（DRY / Presence / JSON DFA / Shadow N-gram）を他モデルからもオプトイン利用できる |

Gate 1〜8 は原則この順で進めるが、Gate 3〜8 は互いに依存が小さいため、優先度に応じて前後させてもよい。ただし **Gate 2（stdio 共通化）は Gate 1（Logit Processor 共通化）の後** に実施する方が、`hy4_flash` / `mistral5` の機能フラグ整理が一度で済む。

---

## 6. 全 Gate 共通の検証・受入基準

各 Gate は [docs/developer/workflow.md](../developer/workflow.md) に従い、以下を順に満たした時点で完了とする。

1. **CPU ビルドと警告ゼロ維持**: Release ビルド（および `SHELF_HY4_ONLY=ON` ビルド）で新たなコンパイラ警告を増やさない。
2. **境界テスト**: `test_architecture_boundaries` を更新・実行し、新規薄いライブラリから具体モデル・上位 runtime への逆依存がないことを静的に検証する。
3. **CPU 必須テスト・新規単体テスト**: `ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure` および新規追加した単体テスト（ASan/UBSan 含む）を全件通す。
4. **カーネル資源・静的 ISA 検査**（`.hip` に触れた Gate のみ）: `tools/check_kernel_spills.py`（スピル 0）および `tools/analyze_kernel_isa.py resources --fail-on-waterfall`（Waterfall 0）を通す。
5. **GPU 必須受入テスト・性能確認**（GPU 経路に触れた Gate のみ）: `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build` を通し、既存基準に対して出力一致・精度・VRAM・速度の有意な劣化がないことを確認する。未実測の条件は「未検証」と明記する。
6. **コーディング規約確認**: コード内にコメントを残さない（[AGENTS.md](../../AGENTS.md)）。`git diff --check` で空白・改行不備がないことを確認する。
7. **文書同期**: 契約が変わった場合は同一コミットまたは最終小工程で `docs/developer/` の該当箇所を更新し、既定値に影響する場合は [docs/developer/default_policies.md](../developer/default_policies.md) を再評価する。
