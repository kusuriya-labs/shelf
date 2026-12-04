# Gate 5 受入記録 — family 別 executor 生成の除去

- 実施日: 2026-12-04
- worktree: `/opt/zen/work/shelf/.worktrees/refactor-gate1`
- branch: `refactor/gate1`
- base commit: `2386dc92`
- Gate 5 開始 commit: `21d105f4`（Gate 4 受入記録の直後）
- 最終 commit: `6e64002a`
- build: `build-gate1`（Release、gfx1201、`SHELF_BUILD_TESTS=ON`）
- 比較 baseline: `2386dc92` の `/opt/zen/work/shelf/build/shelf-compute`

## 1. Gate 4 の前提

`LocalRuntime`、`compile_local_plan` / `prepare_local_runtime` /
`finalize_local_runtime`、共通 `plan_executor` / `MemoryPlan` が Gate 4 の正本である。
Gate 5 では第二の compile 経路や確保経路を作っていない。

## 2. family ごとの責務（Gate 5 後）

| 実装 | 残した責務 | 削除した責務 |
|---|---|---|
| `qwen35/model/executor_definition.*` | `build_model_definition`（Graph / geometry / loop adapter / RoPE / weight slot）（`runtime/` から移動） | `plan_model_executor` / `create_model_executor` |
| `qwen35/weights/tp_rank_model.cpp` | dense rank の weight load、local context、owner（`runtime/` から移動） | target executor の plan/create |
| `qwen35/weights/pipeline_stage_model.cpp` | stage の layer range / first-last / state layout（`runtime/` から移動） | target executor の plan/create |
| `qwen35moe/runtime/tp_rank_model.cpp` | `build_moe_model_definition`、expert range、rank loader | `plan_moe_model_executor` / `create_moe_model_executor` |
| `qwen35moe/runtime/pipeline_stage_model.cpp` | MoE stage の load / geometry | target executor の plan/create |
| `qwen35moe/runtime/executor_footprint.cpp` | MTP / drafter の予約見積もり（reserve 用途） | target executor の必要量算出 |
| `qwen4exp/runtime/tp_rank_model.cpp` | `build_qwen4exp_model_definition`、EXL3 / QSA / PLE / MTP hook、rank loader | `plan_qwen4exp_model_executor` / `create_qwen4exp_model_executor` |
| `qwen4exp/runtime/pipeline_stage_model.cpp` | Qwen4Exp stage と PLE 入力補助 | target executor の plan/create |
| `qwen4exp/runtime/ple_input.*` | 削除（`qwen4_hybrid/ple_input.h` を直接参照） | family 別 forwarding |
| `qwen4exp/runtime/executor_footprint.h` | 削除（`qwen4_hybrid/executor_footprint.h` を直接参照） | family 別 forwarding |
| `qwen35moe/weights/expert_residency.*` | routed expert residency の記述（`runtime/` から移動） | target executor の plan/create |
| `qwen4moe/model/executor_definition.*` | `build_model_definition`、FP8 grouped producer（`runtime/` から移動） | `plan_model_executor` / `create_model_executor` |
| `qwen4moe/runtime/tp_rank_model.cpp` | FP8 rank loader、local context、owner | target executor の plan/create |
| `models/loaded_model.*` | checkpoint 選択、`build_model_definition`、family 情報 | `plan_executor` / `create_executor_from_plan` / `create_executor` の単純委譲 |

Inkling2 の独自 `create_inkling2_executor` は Gate 5 の共通 Graph/Program 適合が
確認できないため例外として維持した。

## 3. 削除した API

- `LoadedModel::plan_executor`
- `LoadedModel::create_executor_from_plan`
- `LoadedModel::create_executor`
- `shelf::qwen35::plan_model_executor` / `create_model_executor`
- `shelf::qwen35moe::plan_moe_model_executor` / `create_moe_model_executor`
- `shelf::qwen4exp::plan_qwen4exp_model_executor` / `create_qwen4exp_model_executor`
- `shelf::qwen4moe::plan_model_executor` / `create_model_executor`

production の呼び出し側は次の共通経路へ移行した。

- Single: `LoadedModel::build_model_definition` → `runtime::compile_local_plan`
- TP / PP: 既存の共通 lifecycle（Gate 4）
- bench: `src/apps/bench/executor_build.h` の `build_executor` →
  `runtime::create_executor(ModelDefinition&&, ...)`
- tests: `tests/support/model_executor.h` の `create_model_executor` /
  `plan_loaded_model` → 共通 `runtime::create_executor` / `runtime::plan_executor`

### 物理配置

- `qwen35moe/runtime/expert_residency.{h,cpp}` を
  `qwen35moe/weights/expert_residency.{h,cpp}` へ移動した。expert plane と
  slot map / route freq の記述であり、weight 側の責務である。
- `qwen4exp/runtime/ple_input.{h,cpp}` を削除し、`qwen4_hybrid/ple_input.h` を
  直接参照するよう変更した。
- `qwen4exp/runtime/executor_footprint.h` を削除し、
  `qwen4_hybrid/executor_footprint.h` を直接参照するよう変更した。
- `qwen35/runtime/executor_model.cpp` を `qwen35/model/executor_definition.cpp` へ、
  `qwen35/runtime/tp_rank_model.cpp` と `pipeline_stage_model.cpp` を
  `qwen35/weights/` へ移動した。宣言も `model/executor_definition.h`、
  `weights/tp_rank_model.h`、`weights/pipeline_stage_model.h` へ移した。
- `qwen4moe/runtime/executor.{h,cpp}` を
  `qwen4moe/model/executor_definition.{h,cpp}` へ移動した。型は `qwen35` alias ではなく
  `runtime::ModelDefinition` / `runtime::ExecutorConfig` を直接使う。
- `cmake/targets.cmake` の source 登録を移動先へ更新した。

## 4. 境界検査

`tests/unit/test_architecture_boundaries.cpp` に次を追加した。

- `src/shelf/engine` と `src/shelf/runtime/tp` が `SequenceSlotPool::create` /
  `GdnStatePool::create` / `PagedKVPool::create` / `create_executor_from_plan` を
  直接呼ばない。
- `include/shelf/models/{qwen35,qwen35moe,qwen4exp,qwen4moe}` と
  `src/shelf/models/{qwen35,qwen35moe,qwen4exp,qwen4moe}` が family 別
  `plan_*executor` / `create_*executor` を定義・呼び出ししない。
- 同じ family ディレクトリが state pool を直接生成しない。

qwen35 の `model/` / `weights/` は、`ExecutorConfig` / `ModelDefinition` という
Definition 契約の型を許可し、旧 `qwen35/runtime` alias の include、`ContinuousBatcher`、
`LocalRuntime`、pool 生成、`plan_executor` / `create_executor_from_plan` の直接呼び出しを
禁止する規則へ更新した。

結果: `test_architecture_boundaries: passed=1777 failed=0`。

## 5. 検証結果

| 項目 | 結果 |
|---|---|
| full build (`cmake --build build-gate1`) | PASS（error なし） |
| clean build (`build-gate5-clean`) | PASS（`shelf-compute` / tests まで） |
| `test_entry_point_parity` | PASS |
| `test_qwen4_definition_contract` | PASS（Definition を 2 回生成し plan を比較） |
| `test_qwen35moe_executor` | PASS（failed=0） |
| `test_qwen35_tp_execution` | PASS |
| `test_qwen35_pipeline_stage` | PASS |
| `test_prefix_cache_batcher` | PASS |
| `test_qwen35moe_rows_parity` | PASS |
| `test_qwen35moe_exl3` | PASS |
| `test_qwen35moe_spec_verify_rollback` | PASS |
| `test_local_runtime_lifecycle` | PASS |
| `test_architecture_boundaries` | PASS（passed=1777） |
| `test_entry_point_parity` | PASS |
| `test_qwen35_tp_execution` / `test_qwen35_pipeline_stage` | PASS |
| `test_qwen35_tp_context` / `test_weight_load` | PASS |
| CPU suite (`ctest -L '^cpu$'`) | 174 件中 1 件 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

### 実 checkpoint の等価性

checkpoint: `/opt/zen/work/shelf/models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw`

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single、`--max-seq-len 64` | 30.983 | 18541969408 | 16362,32392,48,32392 |
| TP=2、`--max-seq-len 128` | 30.984 | 25877282816 | 16362,32392,48,32392 |
| PP=2、`--max-seq-len 128`、`--prefix-cache 0` | 28.984 | 24362614784 | 16362,32392,48,32392 |

3 構成とも base commit `2386dc92` の値と一致した。

追加の topology 実測:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS | Decode tok/s |
|---|---|---|---|---|
| TP=4、`--max-seq-len 128` | 30.984 | 29545201664 | 16362,32392,48,32392 | 4.31 |
| PP=4、`--max-seq-len 128`、`--prefix-cache 0` | 28.984 | 27574140928 | 16362,32392,48,32392 | 28.46 |
| EP=2 Qwen4Exp、`--max-seq-len 128` | 30.984 | 7021854720 | 487,198,262,328 | 14.20-16.15 |

- TP=4 と PP=4 は base commit の同じコマンドと arena / KV / token / Decode tok/s が
  一致した（TP=4 は 4.31、PP=4 は 28.46-28.50）。
- EP=2 は `Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw`（74 GiB）を 2 GPU に分割して起動できた。
  arena、KV、token、Decode tok/s は base と一致した。
- Qwen4Exp の TP=2 は
  `EXL3 expert TP requires N/128 and K/128 to be divisible by tp_size`
  で拒否される。base と同じ既存の alignment 制約であり、Gate 5 の変更に起因しない。

## 6. 残存するもの

- family の `runtime/` ディレクトリ自体は残る。中身は model 接続、weight load、
  Definition producer、MTP / loop adapter の補助であり、Executor / Pool の
  lifecycle は持たない。
- `shelf_qwen35_runtime` target は dense の model adapter と Definition producer の
  ために残る。空 alias target ではない。
- family header の `using ::shelf::runtime::create_executor;` などの共通型 alias は
  Gate 9 の整理対象として残る。
- 移動した qwen35 の producer / rank / stage loader は、呼び出し側の互換のため
  namespace `shelf::qwen35::runtime` を維持している。旧 `qwen35/runtime/*.h` は新しい
  declaration header を include する alias として残り、削除は Gate 9 で行う。
- qwen4exp / qwen4moe の rank / stage loader はまだ `runtime/` 配下にある。
  これらは Definition producer / loader / owner であり、Executor lifecycle を持たない
  ことを確認済みである。
- qwen4moe の Definition producer は `model/executor_definition.*` へ移動済みである。
- `qwen35moe/runtime/pipeline_stage_model.cpp` と `executor_footprint.*` は
  `runtime/` に残る。前者は stage adapter、後者は MTP reserve 用のモデル固有見積もりで
  ある。

## 7. 未検証

- MTP 実 checkpoint（base でも `arena capacity exceeded`）。
- loop adapter 実 checkpoint。
- 新しい build directory からの clean build。今回は既存 `build-gate1` の incremental build。
- failure injection（load / plan / pool / hook / transport / worker の途中失敗）。
  `prepare_local_runtime` の予算不足・不正入力と、未 bind の `LocalRuntime` の
  二重 shutdown だけを CPU test で確認した。
- 新しい family を追加したときの境界テスト（実装追加を伴う検証）。
- Qwen4Exp/Qwen4MoE の PP、PP 内 TP、TP=4。
- 長い context / 長時間 decode の性能比較。

## 8. Gate 6/7/8 への引継ぎ

- Gate 6: `qwen_hybrid` / `qwen4_hybrid` と各 family の GDN / GatedAttention / RoPE /
  QSA / PLE / HyperConnection の API、config 依存、weight binding、caller。
- Gate 7: Qwen35 Dense/MoE、Qwen4Exp/MoE の checkpoint identity、config / weight /
  loader の差分と重複、残存 family 間依存。`qwen4moe -> qwen4exp` の weight contract
  依存は Gate 7 で扱う。
- Gate 8: MTP / DFlash2 / N-gram の proposal、verify、commit / rollback、aux executor、
  state / owner、prefix / transport の契約。

## 9. 変更規模（Gate 5 のみ、`21d105f4..b62d5732`）

- production (`src/` + `include/`): 23 files、+86 / -243
- tests + cmake: 18 files、+157 / -52（`tests/support/model_executor.h` を含む）
- qwen35 producer / rank / stage loader の移動 (`6e64002a`): 12 files、+90 / -33
- docs: 本記録と `docs/developer/architecture.md`

## 10. 判定

- family 別の target executor 生成 API は production から削除され、Single / TP / PP /
  bench は共通 Definition と共通 Runtime を使う。この範囲は PASS。
- EP=2（Qwen4Exp 実 checkpoint）、TP=4、PP=4 の起動、arena / KV / token / 短時間の
  Decode tok/s は base commit と一致した。この範囲は PASS。
- forwarding alias 2 件の削除と expert residency の weights/ 移動を実施した。
- family の model producer / loader / owner の `runtime/` から `model/` / `weights/` への
  全面移動、clean build、failure injection、MTP / loop 実 checkpoint、Qwen4 の
  PP / TP=4 は未検証または未実施である。
- Gate 5 全体の判定: **未検証**（API 除去・主要 topology の等価性は PASS、
  物理再配置の残りと未測定項目が残る）。
