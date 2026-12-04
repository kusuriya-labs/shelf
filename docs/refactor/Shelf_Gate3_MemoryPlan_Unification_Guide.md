# Shelf Gate 3 実施手順書 — ExecutorPlan / MemoryPlan の正本化

対象: Gate 1・Gate 2 完了後の Shelf（`feature/qwen4-35b-fp8` 起点）  
目的: モデル・Topology ごとに重複するメモリ容量計算を一つの Runtime の計画機構に集約し、予約と実割当の整合性を保証する。

## 0. 作業指示

作業前に `AGENTS.md`、`docs/developer/architecture.md`、`docs/perf/methodology.md`、`Shelf_Runtime_Architecture_Principles.md`、Gate 1/2 手順書および実施結果を読む。専用 worktree は `<repo>/.worktrees/` に作る。既存作業を変更しない。

本書は添付 ZIP `shelf-feature-qwen4-35b-fp8.zip` の Gate 1 前のコードを調査して作成した。Gate 1/2 完了後の実装は未取得である。パス、型、関数名は旧実装の調査起点であり、現在の正本へ読み替えること。Gate 1 の中立契約や Gate 2 の生成経路を後退させない。

Gate 2 までの検証記録を確認し、比較可能な baseline を確定する。実装の未完了項目がある場合は先行 Gate として解決する。GPU 計測の未実施項目は引き継ぎ、最終合格とはしない。

### 0.1 範囲

| 今回行う | 今回行わない |
|---|---|
| 共通 ExecutorPlan の必要容量の正本化 | Single/TP/PP の生成・所有権・worker の統合（Gate 4） |
| 予約概算とコンパイル済み計画の区別 | family 別 Runtime API の最終廃止（Gate 5） |
| 各 rank/stage の予算決定・KV 容量計算の共通化 | backbone・family・loader の再編（Gate 6/7） |
| 同一 MemoryPlan と計画/実測の報告形式 | 投機推論のアルゴリズム・状態管理の統合（Gate 8） |
| 計算の重複・二重計上・単位の不一致を整理 | メモリ削減のための新 Kernel、量子化、KV 形式、性能 tuning |

初期化失敗時の解放は既存の所有権で検証する。新規 LocalRuntime や全 rank の二段階 allocation lifecycle は Gate 4 の責務とする。メモリの過小予約等を発見した場合は独立した修正として扱い、リファクタリングに紛れ込ませない。

## 1. 目標と正本

```mermaid
flowchart TD
    A[中立 Model Definition] --> B[共通 plan_executor]
    B --> E[ExecutorPlan / ProgramSet / allocation requirements]
    C[既存 weights / pools の実測と geometry] --> M[共通 Memory Planner]
    E --> M
    S[Prefix / MTP / DFlash2 /通信の必要容量] --> M
    P[ユーザー設定 / topology policy / device budget] --> M
    M --> L[rank / stage MemoryPlan と KV pages]
    L --> R[既存の allocation / coordinator]
    R --> V[実測と計画の照合]
```

- `ExecutorPlan` はコンパイル済み ProgramSet、shape、必要 Workspace/State の正本である。同じ graph を別のモデル別計算で見積り直さない。
- `MemoryPlan` は特定 device/rank/stage の資源配置と予算決定の結果である。ExecutorPlan を所有し直したりコピーしたりする第二の実行計画ではない。
- `PagedKVPool::page_bytes` / `sink_overhead_bytes` / `pages_for_budget`、各 pool の既存サイズ関数、Program workspace/staging 計算、MTP/DFlash2 footprint を物理サイズの正本として利用する。
- Memory Planner は pure な計算を中心とする。GPU allocation、HIP stream creation、モデルロード、Graph capture は実行しない。
- Family は形状や必要な状態の定義を返す。空き VRAM を読んで KV 容量を決定しない。
- 共通計算と topology 固有ポリシーは区別する。全構成を一つの安全マージンや実行経路に強制しない。

## 2. G3-A: 現状の棚卸しと baseline

### 2.1 ZIP で確認した主な重複

| ファイル（旧パス） | 現状 | Gate 3 の処置 |
|---|---|---|
| `src/shelf/runtime/executor.hip` | `plan_executor` 後半が `arena_bytes`、workspace、各 allocation を算出。`create_executor_from_plan` が実割当 | 同一の形状・layout・alignment・必要容量から plan と allocation を導く |
| `include/shelf/runtime/executor.h` | `ExecutorPlan` に `max_program_workspace_bytes`、`exec_workspace_bytes`、`max_staging_bytes`、`arena_bytes` | 既存の計画を正本化し、意味を明記 |
| `src/shelf/runtime/executor_footprint.cpp` | `executor_reserve_bytes` の概算（row/FFN/vocab、EXL3/QSA など） | compile 前の見積りと実計画を分離 |
| `src/shelf/models/loaded_model.cpp` | `LoadedModel::executor_reserve_bytes` が family 分岐、grouped FFN、QSA/PLE の概算 | 実計画がある consumer はそちらへ。必要な概算は中立 geometry に限定 |
| `src/shelf/models/qwen35moe/runtime/executor_footprint.cpp` | `moe_executor_grouped_bytes` | shape/rows 等の汎用計算へ寄せる |
| `src/shelf/models/common/qwen4_hybrid/executor_footprint.cpp` | `mtp_grouped_executor_bytes` | MTP 用の物理サイズ計算と family 解決を分離 |
| `src/shelf/engine/compute_session.hip` | ローカル `MemoryPlan`、`print_memory_plan`、Single の予約・KV 容量決定 | 共通計画関数と共通結果型を利用 |
| `src/shelf/runtime/tp/tensor_parallel.cpp` | `TpRankRuntime::create` に TP の予約、prefix、draft、KV 容量決定 | 共通計画関数に TP policy を渡す |
| `include/shelf/runtime/tp/tensor_parallel.h` | `TpRankMemoryPlan` | 共通 MemoryPlan の必要な view/型に統一 |
| `src/shelf/runtime/tp/pipeline_parallel.cpp` | `PipelineStageRuntime::create` の予算計算と 2 GiB の安全余裕、先頭 stage の pages 引継ぎ | 共通計算。差分を PP policy として明示 |
| `src/shelf/runtime/mtp/mtp_drafter.cpp` | `mtp_drafter_reserve_bytes`、`mtp_shared_draft_reserve_bytes`、`mtp_batch_rank_state_reserve_bytes` | drafter の概算/実計画の境界整理 |
| `src/shelf/runtime/dflash2/dflash2_footprint.cpp` | draft weight/scratch/spec batch/session/coarse head 等 | 既存算出関数を利用し、重複計上しない |
| `src/shelf/models/model_policy.cpp` | MTP reserve などの family 経由計算 | geometry/要件から共通算出 |
| `src/shelf/inference/state/paged_kv_pool.cpp` | page/sink/budget の物理計算 | KV サイズ計算の唯一の正本として維持 |
| `src/shelf/core/memory/arena.hip` | `GpuArena::allocate_aligned` と VMM commit | alignment、used、committed の意味を監査 |

Gate 1/2 の移動済みファイルは現在の正本を使う。まだ残っている旧 namespace や型を復活させない。

### 2.2 作業前の調査コマンド

```bash
git rev-parse HEAD
git status --short
rg -n 'MemoryPlan|TpRankMemoryPlan|MEMORY_PLAN|arena_bytes' include src tests
rg -n 'executor_reserve_bytes|ffn_workspace_reserve_bytes|token_row_ffn_size|executor_state_reserve_bytes|prefix_capture_state_bytes|mtp_grouped_reserve_bytes' include src tests
rg -n 'pages_for_budget|page_bytes|sink_overhead_bytes|kv_pool_pages|working_set_reserve_bytes' include src tests
rg -n 'prefix_cache_bytes|drafter_reserve_bytes|DFlash2Footprint|mtp_.*reserve_bytes' include src tests
rg -n 'allocate_aligned|add_arena_alloc|arena.*used\(|hipMemGetInfo|committed' src/shelf/{runtime,inference,engine,core,models}
```

全 caller を「ロード前概算」「ロード済み compile」「実割当直前の予算決定」「診断表示のみ」に分類する。未使用の API は全 caller・リンクを確認してから削除する。

各項目について、物理領域、所有者、device、寿命、arena 内外、既に割当済みか、サイズの正本、reserve/estimate/actual、重複対象を台帳に記録する。特に draft weight と target weight の共有、stage 間のバッファ、QSA/PLE main state と prefix checkpoint/capture state は別物か alias かを確認する。

### 2.3 基準値の記録

各対応構成について次の値を同じ設定で記録する。Gate 2 完了コミットを直接の比較対象とし Gate 0/1 の結果も参照する。

- device ごとの Arena capacity / used / 実 commit / arena 外の GPU allocation。
- target weight ロード後、slot/GDN pool 後、KV pool 後、Executor 後、Prefix/MTP/DFlash2 初期化後、Graph capture 後、終了後の各スナップショット。
- `ExecutorPlan::arena_bytes`、workspace、staging、各 pool の要求 bytes、reserve の内訳、実測増分、peak。
- max context、row bucket、max output rows、max concurrent、physical pages、sink page、usable pages、scheduler が認識する容量。
- Single/TP/PP/EP の現行対応組合せ、auto/fixed/margin arena、明示 workspace/KV pages、prefix mode、drafter の有無。
- host pinned / offloaded experts / shared PLE table の host 側容量。GPU arena の予算へ足さない。

計測は初期化時のデバッグ・テストに限定し、毎 batch の同期・allocation・ログを増やさない。

**完了条件:** 各計算式と allocation の対応が追跡でき、基準値を再現できる。過小予約・過大予約・二重計上の疑いを記録する。

## 3. G3-B: ExecutorPlan と実割当を一致させる

### 3.1 `ExecutorPlan::arena_bytes` の意味を確定する

ZIP では `plan_executor` の後半（旧 `executor.hip` 2470〜2590 行付近）に次が含まれる。

- ProgramSet 内の最大 workspace と host staging。
- 固定 scratch（`3145728 * sizeof(float)`）、Decode attention partial、EXL3/QSA workspace、MoE control 等の合成。
- row bucket による token/input/output、logits、sampling top-k、target hidden taps。
- first/last stage と pipeline hidden 幅、外部 hidden/mask、normed token hidden。
- device batch descriptors、loop 用の state/row flags、RoPE table。
- executor が所有する QSA main state（pooled/partial/counts）、PLE convolution main state。

`max_staging_bytes` を GPU arena の合計へ足すかは、実際に何がどこに割り当てられるかを確認する。host staging の値を無条件に加算しない。最大 workspace を各 Program 分の総和にしない。排他的に利用される scratch と同時に存続する scratch の区別を維持する。

SequenceSlotPool、GdnStatePool、PagedKVPool は呼出し元から渡され、ExecutorPlan の外で確保される。QSA/PLE main state は ExecutorPlan の内側に含まれる。この区別を明文化する。

### 3.2 実装手順

1. `create_executor_from_plan` の allocation、`device_batch_context`、各 pool 作成、alignment と plan 側の `add_arena_alloc` を一つずつ対応付ける。
2. 既存の plan が保持している shape/bytes から create が必要サイズを取得できるようにする。create 側で再び model config や row 公式から同じ値を導かない。
3. 同じ物理 allocation の size/alignment が二箇所にある場合は、既存の layout helper や小さな共通 descriptor に寄せる。必要な場合だけ小さな allocation layout を追加し、全 buffer を string ベースの registry にする等の過剰抽象化は禁止する。
4. `GpuArena::allocate_aligned` の開始 offset、alignment、末尾 padding、zero bytes、overflow、VMM commit granularity を確認する。現在の plan が安全上の上界であるなら「exact」と表記しない。
5. `arena_bytes` が開始 offset に依存する場合は、開始 offset を含む正確な計算または証明できる保守的上界に統一する。過去の余裕を削って性能・容量を増やす施策は別変更にする。
6. plan 内の QSA/PLE geometry は Gate 1/2 の解決済み layout を使用。Prefix Cache 用の再解釈を禁止する。
7. post_create hook が追加で確保する領域、graph capture、外部 workspace、通信等は別予約・実測項目として明記する。

### 3.3 過小/過大予約の判定

同じ arena starting offset で `used_after - used_before` と計画値を比較する。

- exact と宣言した領域: alignment を含む一致が必要。
- conservative bound: 実割当が上界を超えない。差の理由を記録する。
- arena 外: 別途計測・予約。arena 内の `used` と比較して異常判定しない。
- VMM: 論理 `capacity`、`used`、物理 committed を混同しない。

テストで過小予約を検出した場合は隠さない。修正を独立コミットにし、従来の KV 容量・初期化可否が変わる場合はその差を報告する。根拠のない padding を増やしてテストだけ通すことは禁止。

**完了条件:** 共通 ExecutorPlan の必要容量と実割当の対応がテストで確認できる。family 別に同じ Executor の実容量を計算する必要がない。

## 4. G3-C: 概算と実計画を区別し、重複 API を減らす

### 4.1 正本の選択

`runtime/executor_footprint.cpp::executor_reserve_bytes` は ZIP では FFN 中間幅、hidden/vocab、TP size、row bucket、EXL3/QSA の有無に基づく概算である。`plan_executor` が実際に作った ProgramSet と同じ情報量ではない。

| 用途 | 利用する値 |
|---|---|
| checkpoint / graph 未ロード時の admission・予測 | 中立 geometry による保守的な estimate |
| Target の ProgramSet が生成済み | `ExecutorPlan` の必要容量 |
| Draft Program が未生成 | MTP/DFlash2 の既存 footprint（estimate と明記） |
| Draft Program が生成済み | 当該 draft の実 plan と方式固有の追加要件 |
| GPU allocation 後の報告 | 実測値。計画を上書きせず並記 |

estimate と plan を同じ領域に両方加算しない。estimate を消すために weight load や compile を繰り返さない。必要な caller が残っている場合は名前または文書で概算と区別する。

### 4.2 Family 固有の予約 API の処置

- `LoadedModel::executor_reserve_bytes` の実 caller を確認する。Target compile 後の容量決定なら ExecutorPlan へ切替。ロード前概算に必要なら薄い geometry 変換に限定する。
- Qwen4Exp/Qwen4MoE では、旧 `LoadedModel` が `Qwen35MoeTextConfig` を組み立てて `moe_executor_grouped_bytes` を呼んでいる。中立な grouped geometry（実際の rows、top-k、hidden、中間幅、TP/EP 分割、dtype 等）を引数とする既存/抽出 helper に変更する。family Config を偽造しない。
- `TpRankModel` / `PipelineStageModel` の `token_row_ffn_size`、`ffn_workspace_reserve_bytes`、`uses_exl3_linear`、`executor_state_reserve_bytes`、`mtp_grouped_reserve_bytes` は caller ごとに要否を判定する。使われなくなった仮想関数を削除する。必要な物理要件だけ残す。
- `prefix_capture_state_bytes` は ZIP の `LoadedModel` では 0 を返す。無条件に TP の値を足さない。実際の Prefix Cache allocation と合致するか検証する。
- `model_policy.cpp` と `mtp_drafter.cpp` の shared/grouped reserve は、既存の方式・partition を維持したまま物理計算だけ共通化する。
- `executor_reserve_bytes` の既存テストにある上界/関係を削除しない。estimate の契約を変えるなら根拠と検証結果を明示する。

### 4.3 MTP/DFlash2 の予約

MTP の `mtp_drafter_reserve_bytes` / `mtp_shared_draft_reserve_bytes` / `mtp_batch_rank_state_reserve_bytes` は、draft executor、ring KV、slot、spec batch、grouped workspace 等の実際の所有者に合わせて分ける。target と共有する weight/埋め込み/LM head は重複して device allocation を予約しない。一方、別の GPU/rank に物理コピーする場合は別領域として計上する。

DFlash2 の `DFlash2Footprint`、proposal shard/leader/peer bytes、coarse head、session 数、tree/verify batch の既存算出関数を再利用する。Single/TP の reserve は「共通の方式固有見積り + 実際の rank 固有追加容量」で構成し、方式ごとのアルゴリズムを統合しない。

**完了条件:** 同じ領域に対する estimate と exact/upper-bound plan の併用加算がない。実 plan が存在する場合の予算判断に旧モデル別概算が使われない。残存概算の用途が明確。

## 5. G3-D: 共通 MemoryPlan と予算入力を定義する

### 5.1 最小限の契約

ZIP の `engine/compute_session.hip` 内ローカル `MemoryPlan` と `runtime/tp/tensor_parallel.h::TpRankMemoryPlan` の重複を解消する。Gate 1/2 後に同等型があればそちらを正本とする。

推奨配置: `include/shelf/runtime/memory_plan.h` と `src/shelf/runtime/memory_plan.cpp`（既存 planning モジュールに適切な正本があれば新設しない）。CPU で評価できる純粋関数を中心とする。共通型に family config、model name、GPU pointer、stream、executor の所有権を入れない。

概念上の必要項目:

| 入力/結果 | 意味 |
|---|---|
| arena capacity / used at snapshot | 計画時点の使用量。既に割当済みの領域を含む |
| target/draft resident footprint | 診断用の内訳。already allocated か future かを明示 |
| required executor arena bytes | 共通 ExecutorPlan から取得 |
| additional workspace reserve | ユーザー指定や既存 policy による余裕。required と重複しない |
| future prefix/spec/draft/transport allocations | まだ arena を消費していない別領域 |
| optional/conditional reservations | coarse head 等。fit 判定と選択結果を保持 |
| safety margin | 既存 Topology の reserve policy |
| KV geometry / requested context / pages | page_tokens、local attention layers、heads、head_dim、dtype、RotG4 format、max_seq_len、明示 pages |
| decided KV pages / usable tokens | sink page 込みの物理 pages と usable pages を別値で保持 |
| measured allocation delta | allocation 後の計測。plan の予測と別の値 |
| host/external device allocations | arena 外の分類・予算。arena の引き算に混ぜない |

既存フィールドで足りれば使用する。`MemoryPlan` と表示用の `TpRankMemoryPlan` が同じ値を二重保持するのは避ける。plan の参照/view や print 関数の入力を共通型にする。メモリ項目すべてを一つの `size_t total` に潰さない。

### 5.2 二重計上を防ぐ不変条件

予算計算は snapshot 時点を基準とする。

```text
arena_free = arena_capacity - used_at_snapshot
future_reserve = 未割当で必要な各領域の合計 + safety margin
kv_budget = arena_free - future_reserve
```

すでに `used_at_snapshot` に含まれる target weights、slot/GDN state 等は `future_reserve` に追加しない。全使用量表示は actual resident + future reserve + KV allocation の意味を明示し、alignment や padding と重複しないようにする。

`workspace_reserve` が「Executor を含めた予約量」なら必要 Executor 容量との合成は既存の `max`/policy に従う。`required_executor + workspace_reserve` と機械的に足さない。QSA/PLE main state は ExecutorPlan 内、prefix 用に追加確保される state は別。共有領域は物理所有者単位で一度だけ計上する。

host pinned / CPU expert / PLE shared table は host 領域。GPU arena budget から差し引かない。ただし GPU へ配置する実データは別途計上する。外部 HIP allocation や Graph の物理 VRAM 使用は arena と別予算で扱い、`hipMemGetInfo` と論理 Arena capacity を同じ値と見なさない。

### 5.3 エラー・整数演算

bytes は size_t/uint64_t で、ページ数/shape の既存 uint32_t への変換境界を検証する。ceil division、積、alignment、reserve の和、capacity-used の underflow をチェックする。浮動小数の GiB 表示を容量決定に使用しない。

既存の `Status::insufficient_memory` / `invalid_argument` / `unsupported` の意味を維持し、失敗時は device/rank/stage、必要 bytes、free bytes、内訳、対処可能な設定を報告する。エラーの文字列の互換性が必要な既存テストは維持する。

**完了条件:** Single/TP/PP が利用できる共通型と純粋な予算計算が存在し、重複計上と単位の取り違えを CPU テストで検出できる。

## 6. G3-E: KV 容量決定を共通化する

### 6.1 正本の計算

KV page の実サイズは `PagedKVPool::page_bytes`、sink の追加領域は `sink_overhead_bytes`、予算からの物理ページ数は `pages_for_budget` を用いる。BF16/FP8/RotG4 等の格納形式に依存する計算式を planner 内に再実装しない。

ZIP の通常の計算は次の関係を持つ（現行の関数の意味を再確認すること）。

```text
physical_pages_fit = pages_for_budget(kv_budget, geometry...)
usable_pages_fit   = physical_pages_fit - 1  // sink page を除く
min_context_pages  = ceil_div(max_seq_len + 1, page_tokens)
usable_tokens      = (selected_physical_pages - 1) * page_tokens
```

`physical_pages_fit <= 1`、単一 request の context に必要な pages 不足、zero geometry、不正な dtype/head_dim、overflow を既存の拒否条件とともに扱う。SequenceSlotPool の block table 容量（`ceil_div(max_seq_len + 1, page_tokens) + 1` 等）と usable KV capacity を混同しない。

### 6.2 既存 policy を保存する（重要）

以下は ZIP で確認した挙動であり、Gate 1/2 後に変更済みなら現行 baseline を優先する。共通化のために挙動を黙って平均化しない。

| 条件 | Single | TP | PP |
|---|---|---|---|
| workspace 自動 | `exec_plan.arena_bytes` | 同左 | 同左 |
| workspace 明示 | `max(指定, plan.arena_bytes)` に補正 | 指定が非ゼロならその値を使用する旧経路 | 指定が非ゼロならその値を使用する旧経路 |
| auto arena | KV 必要量・draft を引き、`kAutoWorkspaceMinimumBytes` と plan を下限に縮小する旧処理 | 呼出し元の現行 policy | 呼出し元の現行 policy |
| prefix | GDN/QSA/PLE layout と capture bytes を使用 | prefix bytes と rank 固有 capture bytes | 現行の対応範囲のみ |
| draft | draft reserve と条件付き coarse head | draft footprint + rank proposal + MTP batch reserve 等 | 現行の対応範囲のみ |
| KV 自動の追加安全余裕 | ZIP の現行 Single 処理 | ZIP の現行 TP 処理 | 2 GiB の `kKvSafetyBytes` |
| KV 明示 pages | 現行の config/経路を確認 | `config.kv_pool_pages` と fit を検査 | 指定値を利用する旧経路 |

旧 TP/PP には、明示 workspace が plan 必要量を下回っても補正しない箇所、明示 KV pages に対する最小 context の検証が自動選択と異なる箇所がある。これらは調査対象であって、この時点で全構成で障害が起きると断定しない。

まず純粋関数への移植と parity test を行う。過小予約や context 不足が再現された場合は、別コミットで拒否または安全側補正を行う。どちらを選ぶかは既存 CLI 契約とエラー挙動に基づき、差異を明記する。異常入力を許容することを新しい標準としない。正常な構成の容量・性能を変える場合は理由と測定結果が必要。

### 6.3 実装順序

1. 既存の reserve 内訳を受け取る純粋関数を作る。`arena_free`、reserve、page geometry、max context、explicit pages、safety policy から同じ決定を返す。
2. 先に Single の計算を移植し baseline と比較する。auto workspace 調整と DFlash2 coarse head の選択順序を保持する。
3. TP の計算を移植し、rank 固有の footprint、proposal、MTP、prefix 追加領域を中立入力にする。
4. PP の計算を移植し、2 GiB の auto safety と明示 pages の扱いを保持する。
5. 通常経路で旧計算式を残さない。diagnostic の再計算は plan の値に置換する。

### 6.4 Topology 全体の整合性

ZIP の `PipelineCoordinator` の stage 初期化は先頭 stage の KV pages を後続 stage へ引き継ぐ。TP も各 rank の予算が異なる可能性がある。既存 coordinator が何を共通化し、scheduler がどの容量を使用しているかを棚卸しする。

各 rank/stage の `MemoryPlan` から、分散全体で利用可能な slot/page/token 容量を検証する共通計算を用意する。共有容量は実際に同じ sequence/page 番号を使う範囲の最小利用可能容量以下でなければならない。rank ごとに page geometry が異なる場合は bytes の最小値ではなく、意味が揃った usable token/page 容量で比較する。rank ごとに別 page namespace を持つ既存構成はその契約を維持する。

Gate 3 では次を区別する。

- 計画の整合性を CPU で検査し、既存の coordinator が利用できる計算の正本を用意する。
- 既に全 rank/stage の plan が得られる経路は、既存の決定と比較し正本を利用する。
- 全 rank のメモリを確保前に収集するため初期化順序の大幅変更が必要な場合は Gate 4 に残す。仮の LocalRuntime/二重ロードを作らない。
- 実際に不整合がある場合は既存ライフサイクルで検証・安全に失敗させ、解放を確認する。成功したと見せかけない。

**完了条件:** KV 容量算出の正本は共通関数。既存の policy の差が見える。分散全体の容量整合性を検査できる。新しい lifecycle の導入は不要。

## 7. G3-F: Prefix / Speculation / offload の内訳を接続する

### 7.1 Prefix Cache

`prefix_cache_bytes` を物理サイズの正本とする。ZIP の Single では `ExecutorPlan` の QSA/PLE layout を使用している一方、TP では `prefix_cache_bytes(prefix_config, gdn_layout_result)` と追加 capture reserve の経路がある。

両者の実 allocation を追跡し、何が含まれるかを確認する。単純に QSA/PLE を両方に足さない。`PrefixCacheStrategy::Slot` の `checkpoints = slot_count + 1`、`capture_slots = 0`、spec ring、tier cache の host/device 区分を維持する。

### 7.2 Draft / MTP

`drafter_total_bytes` に含まれる draft weight と `draft_bytes` の関係を維持し、実際に別途ロードする weight を一度だけ reserve する。TP の proposal shard と leader/peer の追加量は実際の rank へ割り当てる。coarse head は既存の条件で KV 必要量と reserve が fit するときだけ選択し、その decision を plan に記録する。

MTP の single/shared/batch 予約がどの main/draft pool を含むかを確認し、main state の二重予約を禁止する。DFlash2 tree budget や draft count、proposal rows、accept/rollback の意味は変更しない。

### 7.3 Expert residency と host memory

GPU 常駐 expert、expert cache の arena、動的に使用する GPU/host 領域、CPU offload の host resident bytes を区別する。量子化形式を根拠に一律の上限を設定しない。shared PLE table や host pinned embedding は process 単位の報告と device 単位の報告を分ける。既存の residency 方針、cache step、通信順序はそのまま。

**完了条件:** 各 optional subsystem の reserve/actual/owner が明示され、未対応構成を新規サポートしたと主張しない。

## 8. G3-G: 呼出し側・ログ・旧 API の整理

- `engine/compute_session.hip` 内の `MemoryPlan` と `print_memory_plan` を共通型/表示関数へ移行する。TP の `rank_plan` から表示専用 plan を手でコピーする重複を除去する。
- `TpRankRuntime::create`、`PipelineStageRuntime::create` は共通計算から得た値を使用する。slot/GDN/KV pool、executor、stream の現行生成順序を維持する。
- `MEMORY_PLAN` の従来の項目名は可能な限り維持し、計画/実測、使用済み/予約、arena 内/外を区別する。ログ consumer（benchmark/script）を検索して更新する。
- 結果として不要になった `executor_footprint` の重複 wrapper、family 予約 API、`TpRankMemoryPlan` 旧型を削除する。Gate 4 に必要な既存 adapter は削除しない。
- CMake の `shelf_runtime` 等の正しい target へ登録する。新規の family link dependency を追加しない。`tests/unit/test_architecture_boundaries.cpp` の既存境界を維持する。
- 変更前後のコード量を production とテストに分けて記録する。共通化のために二重の型/計算/報告を増やさない。

**完了条件:** 全共通 Runtime 対応経路で一つの MemoryPlan 契約と容量計算を使う。表示に別の容量計算式が残らない。未使用旧 API を削除済み。

## 9. G3-H: テストと受入

### 9.1 ビルド

Gate 1/2 と同じ環境を使用する。既存の正式 build 手順を優先する。

```bash
cmake -S . -B build-gate3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON
cmake --build build-gate3 --parallel
ctest --test-dir build-gate3 -N
ctest --test-dir build-gate3 -L '^cpu$' --output-on-failure
ctest --test-dir build-gate3 -R '^test_architecture_boundaries$' --output-on-failure
```

`cmake/tests.cmake` と `ctest -N` の登録、label、GPU wrapper、外部 checkpoint を確認する。HIP Graph ON/OFF の既存構成を両方確認する。

### 9.2 既存テストの重点対象

| 領域 | ZIP/Gate 1 で確認済みのテスト名 |
|---|---|
| 予約 | `test_executor_footprint`, `test_executor_state_reserve`, `test_mtp_reserve`, `test_dflash2_footprint` |
| 境界/所有権 | `test_architecture_boundaries`, `test_executor_move_assignment`, `test_parallel_topology` |
| Program | `test_program_workspace_lifetime`, `test_program_moe_plan`, `test_program_activation_planes`, `test_program_quant_contract` |
| state/prefix | `test_qsa_state_pool`, `test_qsa_spec_state_replay`, `test_prefix_cache`, `test_prefix_cache_batcher`, `test_gdn_spec_history` |
| TP/PP | `test_qwen35_tp_execution`, `test_qwen35_tp_e2e`, `test_qwen35_pipeline_stage`, `test_qwen35_pipeline_lowering`, `test_qwen35moe_tp_execution` |
| MTP/DFlash2 | `test_qwen35_mtp_lowering`, `test_dflash2_executor_alloc`, `test_dflash2_tp_e2e`, `test_qwen4exp_mtp` |
| MoE / Qwen4 | `test_qwen35moe_executor`, `test_qwen4exp_lower`, `test_qwen4moe_load`, `test_qwen4moe_fp8_grouped` |

名前は現行 CMake 登録を確認し、必要なら移動後の名前を用いる。上記は全テストの代替ではない。

### 9.3 CPU の追加テスト（既存 test の拡張を優先）

`test_memory_plan` 相当がなければ小さな純粋計算テストを追加し CMake 登録する。

| ID | 入力/操作 | 合格条件 |
|---|---|---|
| M1 | resident weights/slot/GDN がすでに used に含まれる | future reserve に再加算しない |
| M2 | required workspace と明示 reserve | 適用 policy の結果が baseline と一致し、二重加算なし |
| M3 | exact fit、1 byte 不足、free=reserve | 正しい物理 pages または Status、underflow なし |
| M4 | page_tokens の倍数/非倍数の context | sink page と +1 token を含む境界で正しい最小 pages |
| M5 | explicit pages が 0/1/最小未満/fit/fit+1 | 正常・拒否の契約を確認。異常旧挙動は独立修正の対象 |
| M6 | BF16/FP8/RotG4 の geometry | `PagedKVPool` の物理サイズと一致、sink overhead を含む |
| M7 | max uint32/size_t 付近の値、zero geometry | overflow/不正入力を検出。巨大 allocation を行わない |
| M8 | QSA/PLE main state と prefix capture/checkpoint | distinct/alias の所有権に応じた一回計上 |
| M9 | prefix slot strategy / checkpoint strategy | 旧 capture/checkpoint 数と同一 |
| M10 | DFlash2 coarse head fit/不足、MTP、TP proposal | 現行 optional reserve の条件・内訳を維持 |
| M11 | 同じ geometry で異なる Single/TP/PP policy | 共通計算に policy 差だけが反映される |
| M12 | rank/stage の容量非対称 | 共通実行容量が制限 rank の容量を超えない |
| M13 | host shared/pinned/offload bytes | arena GPU budget に誤加算しない |
| M14 | exact/upper bound/estimate/actual の表示 | 区分が正しく、plan 値が実測で上書きされない |

数値例（純粋 budget arithmetic のテスト用であり、実 GPU の page bytes ではない）: arena capacity=1000、used=400、未割当 reserve=200 の場合、KV budget=400。resident weight 300 をもう一度引いて 100 としてはならない。実際の pages_fit はこの budget を既存 `PagedKVPool::pages_for_budget` に渡して求める。

### 9.4 GPU の検証

- 既存の小型 fixture/実モデルで、Executor の plan と実際の `arena.used()` 増分を比較する。alignment と arena 内外、committed を記録。
- Single/TP/PP の通常起動で KV physical/usable pages、slot 数、Prefix、MTP/DFlash2 の追加 allocation を baseline と比較する。
- 低 VRAM、明示 reserve 不足、無効 geometry、途中 rank の失敗、Executor post_create エラーを既存テスト fixture で安全に再現する。部分初期化済み owner が正しく shutdown されること。無制限に GPU メモリを消費する試験はしない。
- max context 境界、mixed ScheduledBatch、prefix restore、verify rollback、Looped state、expert cache の実行に成功する。
- 変更前後で Program/Kernel/launch 数、TTFT、Prefill/Decode/Verify throughput、peak memory、init time、通信・同期を測定する。共通 planner による余計な compile や GPU sync を禁止する。

性能劣化ゼロを目標にする。従来の 2% は調査開始の暫定閾値であり、許容劣化ではない。メモリ過小予約修正によって KV 容量が減る等、必要な挙動変更は旧値/新値/理由/影響を独立して報告する。GPU や checkpoint が不足する場合は未実施とし PASS と混同しない。

## 10. コミット順序と成果物

| 工程 | コミット内容 |
|---|---|
| G3-A | 容量計算台帳、baseline、疑わしい差異の一覧 |
| G3-B | ExecutorPlan と実 allocation の正本化、parity test |
| G3-C | estimate/plan の分離、family 別の重複計算除去 |
| G3-D | 共通 MemoryPlan / budget 型・pure function |
| G3-E | Single/TP/PP の KV budget 移行、topology 整合性 |
| G3-F | Prefix/Draft/MTP/DFlash2/host の予約内訳接続 |
| G3-G | ログ、旧 API、CMake と境界の整理 |
| G3-H | CPU/GPU 回帰、性能、失敗時解放、設計文書 |

工程の一時 adapter は必要最小限とし、最終状態で二つの planner を残さない。過小予約/overflow/不正入力等の挙動変更は独立コミットに分離し、再現テストと理由を添付する。Gate 4 へ越境する大規模な allocation lifecycle の再設計は行わない。

### 10.1 終了報告テンプレート

```markdown
# Gate 3 実施結果
- baseline / final commit:
- Gate 1/2 からの未検証事項:
- MemoryPlan と ExecutorPlan の正本:
- 旧計算式 / API → 新正本、残存 estimate と用途:
- 各 device/rank/stage の allocation 台帳:
- policy 差分 (Single/TP/PP、auto/fixed、explicit pages/reserve):
- 計画値と実割当の比較 (bytes、alignment、exact/upper bound):
- KV pages/usable tokens の before/after:
- 検出した不具合、独立修正 commit、影響:
- CPU/GPU/外部 checkpoint テスト PASS/FAIL/SKIP/未実施:
- 精度・性能・peak memory・初期化時間:
- production/test 別の追加削除行数:
- Gate 4 へ残す lifecycle / owner / topology 計画の引継ぎ:
- 総合判定:
```

### 10.2 最終チェックリスト

- [ ] `ExecutorPlan` が共通 Executor の必要容量の唯一の正本。
- [ ] exact/保守的上界/概算の意味を明記し実割当を検証した。
- [ ] 同じ領域を family 別に算出していない。残存概算には実 caller と用途がある。
- [ ] Single/TP/PP の予算と KV pages 決定が共通関数を使う。
- [ ] sink page、+1 token、local geometry、alignment、overflow を正しく扱う。
- [ ] 使用済み/未割当、arena 内/外、host/VRAM、共有/複製を区別する。
- [ ] QSA/PLE、Prefix、MTP/DFlash2、MoE cache の二重計上がない。
- [ ] Topology 全体の容量整合性を検査できる。
- [ ] 正常構成の既存 policy と性能を維持。必要な仕様変更は別途説明済み。
- [ ] 旧 MemoryPlan、重複 helper、ログ上の再計算を残していない。
- [ ] Gate 1/2 の中立契約・正しさ・依存境界を維持する。
- [ ] 未検証項目を明記し、GPU 検証の skip を PASS として扱わない。

## 11. Gate 4 への引継ぎ

Gate 3 の到達点は、すべての共通 Runtime 経路が同じ計算で必要容量・KV budget を決定できることである。Single/TP/PP に異なる pool 生成、stream/arena/owner、Coordinator の起動経路が残ることは許容する。

Gate 4 ではこの MemoryPlan を利用し、rank/stage 共通のローカル実行単位と初期化ライフサイクルを一本化する。全 rank の事前 plan 収集・確定が必要ならその段階で実装する。Gate 3 の成果として、各 allocation の owner、作成順序、destroy/shutdown 順序、失敗時の解放範囲、topology 共通容量の未解決項目を引き継ぐ。
