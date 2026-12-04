# Gate 4 受入記録 — ローカル実行単位と初期化ライフサイクルの統一

- 実施日: 2026-12-04
- worktree: `/opt/zen/work/shelf/.worktrees/refactor-gate1`
- branch: `refactor/gate1`
- base commit: `2386dc92`
- Gate 4 開始 commit: `79bff4c8`（Gate 3 受入記録の直後）
- 最終 commit: `9990652a`
- build: `build-gate1`（Release、gfx1201、`SHELF_BUILD_TESTS=ON`、ROCm は `rocm-sdk path`）
- 比較 baseline: `2386dc92` の `/opt/zen/work/shelf/build/shelf-compute`

## 1. Gate 1〜3 の再利用

- Gate 1 の family 非依存 builder / owner / view と境界テストをそのまま使用した。
- Gate 2 の `runtime::ModelDefinition` と共通 `plan_executor(ModelDefinition&&, max_sequences)`
  を唯一の compile 経路として使用した。Gate 4 で第二の planner を作っていない。
- Gate 3 の `MemoryPlanInputs` / `MemoryBudgetDecision` / `MemoryReserveTerms` /
  `MemoryPlanReport` / `plan_memory_budget` / `topology_capacity` /
  `check_inherited_pages` をそのまま使用した。予算式は変更していない。

## 2. 共通 owner と lifecycle

### 2.1 実装場所

| 役割 | 正本 |
|---|---|
| 物理 GPU ごとの owner | `include/shelf/runtime/local_runtime.h` / `src/shelf/runtime/local_runtime.cpp` |
| compile / prepare / finalize | `include/shelf/runtime/local_runtime_prepare.h` / `src/shelf/runtime/local_runtime_prepare.cpp` |
| 容量決定 | `include/shelf/runtime/memory_plan.h` / `src/shelf/runtime/memory_plan.cpp` |
| 代表 runtime の参照 | `src/shelf/engine/compute_session_impl.h` の `local_runtime()` |
| server 側の Session 破棄 | `src/shelf/engine/compute_session.hip` の `shutdown()` |

`LocalRuntime` は device / arena / stream を借用し、`SequenceSlotPool` / `GdnStatePool` /
`PagedKVPool` / `Executor` / resolved `MemoryPlanReport` を一組だけ所有する。
copy / move 不可で、アドレスを安定させる。

### 2.2 3 段階 API

```cpp
Result<ExecutorPlan> compile_local_plan(ModelDefinition&&, std::uint32_t max_sequences);
Result<LocalRuntimePrepare> prepare_local_runtime(LocalRuntimePrepareRequest&&);
Result<std::size_t> finalize_local_runtime(LocalRuntime&, LocalRuntimePrepare&&, ...);
```

- `prepare_local_runtime` は `budget.required_executor_bytes` を常に `plan.arena_bytes` で
  置き換える。呼び出し側の概算は受け付けない。
- `finalize_local_runtime` は未作成の state pool、KV pool、executor の順に確保し、
  失敗時は作成済み resource を解放する。戻り値は executor が実際に消費した bytes。
- Single は drafter reserve の計算に GDN pool を先に必要とするため、state pool を
  prepare 前に作成する。`finalize_local_runtime` は既存 pool を再利用する。

### 2.3 owner 構成

| 構成 | target Executor / Pool の owner | 代表 runtime の参照 |
|---|---|---|
| Single | `ComputeSession::Impl::local_` | `local_` |
| TP / EP | `TpRankRuntime::local_`（rank ごと） | `ComputeSession::Impl::borrowed_local_ = rank0.local()` |
| PP non-TP | `PipelineStageRuntime::local_`（stage ごと） | `pp_coordinator_->stage(0).local()` |
| PP 内 TP | `TpRankRuntime::local_`（stage 内 rank ごと） | `stage(0).tp()->rank(0).local()` |

`ComputeSession::Impl` から `tp_executor_` / `tp_slots_` / `tp_gdn_` / `tp_kv_` /
`tp_arena_` / `tp_stream_` を削除した。Single / TP / PP のどれか一つだけが有効で、
accessor は `local_runtime()` 一箇所に集約した。

## 3. 生成箇所の変化

production で state pool / KV pool / target executor を生成する箇所:

| 対象 | Gate 4 前 | Gate 4 後 |
|---|---|---|
| `SequenceSlotPool::create` | Single、TP rank、PP stage | `LocalRuntime` のみ（production） |
| `GdnStatePool::create` | Single、TP rank、PP stage | `LocalRuntime` のみ（production） |
| `PagedKVPool::create` | Single、TP rank、PP stage | `LocalRuntime` のみ（production） |
| `create_executor_from_plan` | Single、TP rank、PP stage | `LocalRuntime` のみ（production） |

draft / aux executor（MTP、DFlash2）と `src/apps/bench` の独立 fixture は別目的として
そのまま残した。`tests/unit/test_architecture_boundaries.cpp` に、`src/shelf/engine` と
`src/shelf/runtime/tp` が pool / executor を直接生成しないことを検査する rule を追加した。

## 4. 受入結果

### 4.1 build と test

| 項目 | 結果 |
|---|---|
| full build (`cmake --build build-gate1`) | PASS（error なし） |
| `test_local_runtime_lifecycle` | PASS |
| `test_entry_point_parity` | PASS（single / rank / stage の planned=46513041、actual=46511504） |
| `test_qwen35_pipeline_stage` | PASS |
| `test_qwen35_tp_execution` | PASS |
| `test_qwen35moe_executor` | PASS |
| `test_executor_state_reserve` | PASS |
| `test_prefix_cache` / `test_prefix_cache_batcher` | PASS |
| `test_kv_pages` / `test_arena_budget` / `test_gpu_memory_manager` | PASS |
| `test_architecture_boundaries` | PASS（passed=1672、failed=0） |
| CPU suite (`ctest -L '^cpu$'`) | 174 件中 1 件 skip、1 件は既存失敗 `test_fp8_kernel_spill_contract`、残り PASS |

`test_fp8_kernel_spill_contract` は base commit `2386dc92` でも失敗する既存不具合である。
Gate 4 の変更に起因しない。

### 4.2 runtime 等価性（実 checkpoint）

checkpoint: `/opt/zen/work/shelf/models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw`
prompt: `/tmp/opencode/shelf-prompt.txt`

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single、`--max-seq-len 64` | 30.983 | 18541969408 | 16362,32392,48,32392 |
| TP=2、`--max-seq-len 128` | 30.984 | 25877282816（usable 789696） | 16362,32392,48,32392 |
| PP=2、`--max-seq-len 128`、`--prefix-cache 0` | 28.984 | 24362614784 | 16362,32392,48,32392 |

3 構成とも base commit `2386dc92` の `/opt/zen/work/shelf/build/shelf-compute` と一致した。
executor footprint も Single 0.29 GiB、TP rank 0.17 GiB（reserve 0.46 GiB）、
PP stage 0.31 / 0.32 GiB で baseline と一致した。

TP=2 は `SHELF_TP_HIP_GRAPH=0` と `=1` の両方で同じ token を返した。

## 5. shutdown と失敗経路

- `LocalRuntime` / `TpRankRuntime` / `PipelineStageRuntime` の destructor は
  `ScopedDevice` の寿命内で `shutdown()` を呼ぶよう修正した。以前は scope が
  `if` block 内で終了し、別 device の current device で cleanup する可能性があった。
- `ComputeSession::shutdown()` の順序を、request cancel → prefix cache → batcher →
  TP worker / PP stage → `LocalRuntime` → model → `GpuMemoryManager` に変更した。
- `LocalRuntime::shutdown()` と各 runtime の `shutdown()` は idempotent である。
- prepare / finalize の失敗時は、その時点までに作成した pool / executor を解放する。

失敗注入（pool allocation 失敗、transport verify 失敗、worker 起動途中の失敗、
prefetch / loader 失敗、PP stage k 失敗、host pinned buffer 失敗）は今回の実機では
実行していない。コード上の分岐は残っているが、再現試験は未実施である。

## 6. 未検証

- 実 checkpoint の EP、TP=4、PP>2、PP 内 TP の起動と token 等価性。
- Qwen4Exp（74 GiB） / Qwen4MoE（57 GiB）は 31.86 GiB VRAM に収まらず未検証。
- MTP 実 checkpoint は `--mtp --max-seq-len 512` で
  `arena capacity exceeded: ... requested 0.14 GiB` となり、base commit でも同じ。
  Gate 4 の変更に起因しない。
- looped real checkpoint。
- HIP Graph の decode capture / replay を強制した kernel 数・性能の比較。
- 性能（Prefill tok/s、Decode tok/s、TTFT、startup 時間、peak VRAM）の再測定。
  今回は token、arena used、KV reserved bytes の等価性だけを確認した。
- 明示 pages 不足、sink page 境界、異なる arena capacity、弱い rank/stage の失敗注入。
- shutdown 二回、部分初期化からの再作成を実 GPU で明示的に呼ぶ試験。

## 7. Gate 5 へ残すもの

- family 別の rank / stage builder、Definition producer、PLE input、MTP model adapter。
- `LoadedModel` の `borrow_rank_model` / `borrow_stage_model` と `TpGroup` の接続。
- `LoadedModel::create_executor_from_plan` と family 側 wrapper（production caller は
  すでにないが、test fixture が使用している）。
- MTP / DFlash2 の draft executor を LocalRuntime の外に置く現在の契約。

## 8. 変更規模（Gate 4 のみ、`79bff4c8..9990652a`）

- production (`src/` + `include/`): 10 files、+516 / -259
- tests + cmake: 4 files、+187 / -0
- docs: 2 files、+47 / -14

## 9. 判定

- 構造移行: PASS。Single / TP=2 / PP=2 は同じ `LocalRuntime` 構築本体を使い、
  target pool / executor の owner は物理 GPU ごとに一つである。
- 等価性: PASS。3 構成の token、arena used、KV reserved bytes が baseline と一致した。
- 性能・失敗注入・EP / TP=4 / PP>2 / PP 内 TP / MTP: 未検証。
- Gate 4 全体の判定: **未検証**（構造と Single/TP=2/PP=2 の等価性は PASS、
  上記の未検証項目が残る）。
