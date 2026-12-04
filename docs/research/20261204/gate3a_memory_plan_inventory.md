# Gate 3-A: 容量計算の棚卸しと baseline

- 実施日: 2026-12-04
- 対象: `docs/refactor/Shelf_Gate3_MemoryPlan_Unification_Guide.md` の G3-A
- baseline commit: `eb449e09`（Gate 2 完了時点）
- GPU: AMD Radeon AI PRO R9700 (gfx1201) 1 台、VRAM 31.86 GiB
- モデル: `models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw`

## 1. 正本と現行の構造

| 役割 | 正本 | 備考 |
|---|---|---|
| 必要容量の計画 | `ExecutorPlan::arena_bytes` (`src/shelf/runtime/executor.hip`) | ProgramSet と全 allocation から上界を計算 |
| 実割当 | `create_executor_from_plan` | plan と同一ファイルで arena を消費 |
| KV 物理サイズ | `PagedKVPool::page_bytes` / `sink_overhead_bytes` / `pages_for_budget` | KV サイズ計算の唯一の正本 |
| ロード前概算 | `executor_reserve_bytes` (`runtime/executor_footprint.cpp`) | MTP/DFlash2 の draft 予約だけが現役 |
| rank の内訳 | `TpRankMemoryPlan` (`runtime/tp/tensor_parallel.h`) | 表示専用 |
| Single の内訳 | `MemoryPlan` (`src/shelf/engine/compute_session.hip` ローカル) | 表示専用 |

## 2. 呼出し台帳

### 2.1 `executor_reserve_bytes`（概算）

| 呼出し元 | 用途 | 分類 |
|---|---|---|
| `runtime/mtp/mtp_drafter.cpp:902` (`mtp_drafter_reserve_bytes`) | draft executor の概算 | estimate |
| `runtime/mtp/mtp_drafter.cpp:958` (`mtp_shared_draft_reserve_bytes`) | shared draft executor の概算 | estimate |
| `models/qwen35/runtime/executor_footprint.h:16` (`qwen35_executor_reserve_bytes`) | 型変換ラッパー | adapter |
| `models/loaded_model.cpp:361` (`LoadedModel::executor_reserve_bytes`) | family 別の概算 | 未使用（実 caller なし） |
| `tests/unit/test_executor_footprint.cpp` | 上界・関係の固定 | test |

`LoadedModel::executor_reserve_bytes` は production の呼出し元が存在しない。Gate 3-C の削除候補。

### 2.2 `plan_executor`（計画）

| 呼出し元 | 用途 | 経路 |
|---|---|---|
| `engine/compute_session.hip:426` | Single GPU の plan | `LoadedModel::plan_executor` |
| `runtime/tp/tensor_parallel.cpp:184` | 各 rank の plan | `TpRankModel::build_model_definition` |
| `runtime/tp/pipeline_parallel.cpp:137` | 各 stage の plan | `PipelineStageModel::build_model_definition` |

### 2.3 `create_executor_from_plan`（実割当）

| 呼出し元 | 計測 |
|---|---|
| `engine/compute_session.hip:594` | `executor_bytes = arena.used() - executor_before` |
| `runtime/tp/tensor_parallel.cpp:359` | `arena.used() - executor_before` |
| `runtime/tp/pipeline_parallel.cpp:196` | `arena.used() - executor_before` |

### 2.4 reserve 系 API

| API | 呼出し元 | 状態 |
|---|---|---|
| `TpRankModel::executor_state_reserve_bytes` | `tensor_parallel.cpp:218` | 現役（QSA/PLE capture） |
| `TpRankModel::mtp_grouped_reserve_bytes` | `models/model_policy.cpp:226,239` | 現役（MTP batch reserve） |
| `TpRankModel::ffn_workspace_reserve_bytes` | なし | 未使用 |
| `TpRankModel::token_row_ffn_size` | `models/model_policy.cpp:225,238` | 現役 |
| `LoadedModel::prefix_capture_state_bytes` | `compute_session.hip:447` | 現役だが常に 0 |

### 2.5 MTP / DFlash2 reserve

| 関数 | 呼出し元 | 用途 |
|---|---|---|
| `mtp_drafter_reserve_bytes` | `model_policy.cpp:237`, `compute_session.hip:684` | per-request draft |
| `mtp_shared_draft_reserve_bytes` | `model_policy.cpp:224`, `loaded_model.cpp:644` | shared draft |
| `mtp_batch_rank_state_reserve_bytes` | `model_policy.cpp:230,244` | fused verify の rank state |
| `dflash2_footprint` | `compute_session.hip:717`, `tensor_parallel.cpp:242` | DFlash2 draft + proposal |

## 3. ポリシー差

| 項目 | Single | TP | PP |
|---|---|---|---|
| workspace 自動 | `exec_plan.arena_bytes` | `exec_plan.arena_bytes` | `exec_plan.arena_bytes` |
| workspace 明示 | `max(指定, plan)` | 指定値をそのまま使用 | 指定値をそのまま使用 |
| auto arena 縮小 | あり（KV と draft を引く） | なし | なし |
| KV 自動の安全余裕 | なし | なし | 2 GiB (`kKvSafetyBytes`) |
| KV 明示 pages | 経路による | `kv_pool_pages` を fit と比較 | `kv_pool_pages` |
| prefix capture | `prefix_capture_state_bytes` (常に 0) | `executor_state_reserve_bytes` | 対象外 |
| coarse head | `SHELF_DFLASH2_COARSE_HEAD` | 未対応 | 未対応 |

## 4. 計測 baseline

### 4.1 Single GPU（`--max-seq-len 4096`、prefix cache 有効）

```text
MEMORY_PLAN mode=auto
  target weights    12.28 GiB
  draft weights     0.00 GiB
  drafter runtime   0.00 GiB
  runtime workspace 0.29 GiB
  KV budget         17.27 GiB (282912 tokens)
  prefix cache      0.57 GiB
  required          30.41 GiB
  available         30.98 GiB
  arena capacity    30.98 GiB
  left              0.00 GiB
```

`SHELF_BATCH_TRACE=1` の実測:

```text
SHELF_ARENA_PLAN capacity=33269219328 weights=13183619332 pools=615780860
  kv=18541969408 kv_tokens=282912 prefix_est=615776256 rest=926860544
  left=989184 reserve=311085817
```

計画と実割当の差:

- `plan.arena_bytes` = `311085817`
- executor 実割当 = `0.29 GiB`（表示は丸め）
- `rest` は executor と、その後に確保する prefix cache の合計なので、
  `rest - reserve = 615774727` はほぼ `prefix_est = 615776256` に一致する（差 1529 bytes）。
  つまり executor 本体の plan は実割当を ~1.5 KB 上回るだけで、二重計上はない。

### 4.2 Single GPU（prefix cache 無効）

```text
SHELF_ARENA_PLAN capacity=33269219332 weights=13183619332 pools=615780860
  kv=19158532096 kv_tokens=292320 prefix_est=0 rest=311084160
  left=202880 reserve=311085817
```

`rest` と `reserve` がほぼ一致し、plan の上界が実割当を ~1.7 KB 上回る。

### 4.3 TP=2

```text
MEMORY_PLAN tp rank 0 weights: 6.14 GiB
MEMORY_PLAN tp prefix cache: 0.29 GiB (capture state 0.00 GiB)
MEMORY_PLAN tp rank 0 kv budget: free_after_weights=24.56 GiB reserve=0.46 GiB kv_budget=24.10 GiB
MEMORY_PLAN tp rank 0 executor footprint: 0.17 GiB (reserve 0.46 GiB)
```

Workspace は `0.46 GiB`、executor 実割当は `0.17 GiB`。reserve は prefix を含む。

### 4.4 PP=2

```text
MEMORY_PLAN auto pipeline stage 0..32: working set reserve 0.31 GiB
MEMORY_PLAN pipeline stage 0..32 executor footprint: 0.31 GiB
MEMORY_PLAN auto pipeline stage 32..64: working set reserve 0.32 GiB
MEMORY_PLAN pipeline stage 32..64 executor footprint: 0.32 GiB
```

### 4.5 DFlash2

```text
MEMORY_PLAN mode=auto
  draft weights     1.17 GiB
  drafter runtime   1.20 GiB
  KV budget         14.90 GiB (244112 tokens)
```

### 4.6 MTP

```text
MEMORY_PLAN mode=auto
  drafter runtime   0.42 GiB
  left              0.42 GiB
```

MTP 有効時の `--max-seq-len 512` は、`left 0.42 GiB` に対して executor 構築時に
`0.14 GiB` の追加 allocation が失敗する。main build でも同一。予約不足の疑いがあり、
Gate 3-B/3-C の調査対象として記録する。

### 4.7 MoE の plan と実割当（fixture）

`test_qwen35moe_executor` の計測:

```text
PLAN_ACTUAL bucket  16 planned=46356465 actual=46354816
PLAN_ACTUAL bucket  64 planned=46977457 actual=46975488
PLAN_ACTUAL bucket 128 planned=47805361 actual=47803392
```

差は 1649 / 1969 / 1969 bytes で、alignment 上界として妥当。

## 5. 二重計上の疑い

- Single の `make_plan` は `prefix` を `prefix_bytes.total() + prefix_capture_bytes` として
  表示するが、`reserved_bytes` の計算では `prefix_bytes.total()` と
  `prefix_capture_bytes` を別々に加算している。合計は同じで二重計上ではない。
- `TpRankMemoryPlan::draft_weights` は `config.drafter_weights_bytes` をそのまま使うが、
  `drafter_runtime` は `footprint.total() - footprint.draft_weights` を使う。合計では
  二重計上しない。
- `mtp_batch_rank_state_reserve_bytes` と `mtp_drafter_reserve_bytes` は
  shared snapshot と drafter 本体を別々に数える。fused verify の有効/無効で
  同じ plan を使い分けており、二重計上はない。

## 6. 過小/過大予約の候補

| 項目 | 状態 |
|---|---|
| Single の `rest - reserve` | prefix cache 有効時も executor 本体は実割当を約 1.5 KB 上回るだけ。残差は prefix cache で、別項目として正しく計上される |
| TP の workspace 0.46 GiB / 実測 0.17 GiB | plan が prefix と capture を含むため。内訳の表示分離が未整理 |
| MTP の `--max-seq-len 512` | `left 0.42 GiB` に対し executor が 0.14 GiB 追加で失敗。予約と実割当の不一致候補 |
| `LoadedModel::executor_reserve_bytes` | production caller なし。残存 API |
| `ffn_workspace_reserve_bytes` | production caller なし。残存 API |
| `prefix_capture_state_bytes` | 常に 0 を返す。契約が空 |

## 7. Gate 3-B 以降への引継ぎ

- `LoadedModel::executor_reserve_bytes` と `ffn_workspace_reserve_bytes` の削除可否を
  全 caller / リンクで確認する
- `MemoryPlan`（Single ローカル）と `TpRankMemoryPlan` を単一契約へ寄せる
- MTP 有効時の予約不足を再現テストにし、独立修正として扱う
- `prefix_capture_state_bytes` が常に 0 である理由を確認し、実 allocation と一致させる
