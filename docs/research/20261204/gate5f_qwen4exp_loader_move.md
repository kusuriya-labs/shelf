# Gate 5-F 残作業 受入記録 — qwen4exp rank / stage loader の移動

- 実施日: 2026-12-04
- 基点 commit: `5d5ae6b7`（Gate 6-F）
- build: `build-gate1`、clean build `build-gate5e-clean`

## 1. 移動したもの

| 旧 | 新 |
|---|---|
| `qwen4exp/runtime/tp_rank_model.h` | `qwen4exp/weights/tp_rank_model.h` |
| `qwen4exp/runtime/tp_rank_model.cpp` | `qwen4exp/weights/tp_rank_model.cpp` |
| `qwen4exp/runtime/pipeline_stage_model.h` | `qwen4exp/weights/pipeline_stage_model.h` |
| `qwen4exp/runtime/pipeline_stage_model.cpp` | `qwen4exp/weights/pipeline_stage_model.cpp` |
| `build_qwen4exp_model_definition`（tp_rank_model.cpp 内） | `qwen4exp/model/executor_definition.{h,cpp}` |
| `Qwen4ExpStatePoolLayouts` / `qwen4exp_state_pool_layouts`（無名 namespace） | `qwen4exp/model/state_pool_layouts.h` |

`src/shelf/models/qwen4exp/runtime/` と `include/shelf/models/qwen4exp/runtime/` は
空になり削除した。

## 2. 新しい構成

```text
src/shelf/models/qwen4exp/
  model/    qwen4exp_config.cpp, qwen4exp_model.cpp, looped_adapter.cpp,
            executor_definition.cpp      <- Definition producer
            (state_pool_layouts.h は model/ の共有 header)
  weights/  qwen4exp_load.cpp,
            tp_rank_model.cpp            <- rank loader / owner
            pipeline_stage_model.cpp     <- stage loader / owner
```

- `build_qwen4exp_model_definition` は `runtime::ModelDefinition` /
  `runtime::ExecutorConfig` を直接使い、`qwen35` alias に依存しない。
- `qwen4exp_state_pool_layouts` は QSA / PLE conv の state 要件を返す純粋関数で、
  Executor も pool も作らない。
- rank / stage loader は `TpRankModel` / `PipelineStageModel` の実装と weight owner に
  限定した。

## 3. caller の更新

| caller | 変更 |
|---|---|
| `models/tp_rank_model.cpp` | `qwen4exp/weights/tp_rank_model.h` |
| `models/pipeline_stage_model.cpp` | `qwen4exp/weights/pipeline_stage_model.h` |
| `models/loaded_model.cpp` | `qwen4exp/weights/tp_rank_model.h` |
| `test_qwen4_definition_contract.cpp` | `qwen4exp/model/executor_definition.h` |
| `cmake/targets.cmake` | 3 source を新しい path に登録 |

## 4. 境界テスト

`tests/unit/test_architecture_boundaries.cpp` に追加した。

- `include/shelf/models/qwen4exp` と `src/shelf/models/qwen4exp` が
  `qwen4exp/runtime/`、`SequenceSlotPool::create`、`GdnStatePool::create`、
  `PagedKVPool::create`、`create_executor_from_plan(`、`LocalRuntime` を参照しない。

## 5. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS |
| clean build (`build-gate5e-clean`) | PASS（`shelf-compute` まで） |
| `test_architecture_boundaries` | passed=1931, failed=0 |
| `test_qwen4_definition_contract` | PASS |
| `test_entry_point_parity` | PASS |
| `test_qwen4exp_ple_prefetch` | PASS |
| `test_qwen4exp_ngram` | PASS |
| `test_qwen4exp_load` | SKIP（checkpoint 未指定。ctest でも optional として未実行） |
| `test_qwen35_rope_profile` / `test_model_identity` / `test_ple_batch_gather` | PASS |

実 checkpoint（`Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw`、EP=2）:

```text
PLE table            24.44 GiB
ARENA_USED_GB=30.984
KV_POOL_RESERVED_BYTES=7021854720
GENERATED_IDS=487,198,262,328
```

移動前と一致した。rank loader は TP=1 で model を load し、PleInputRuntime を
`qwen_backbone` から生成する経路を通る。

## 6. 未実施

- EP / TP=2 / PP の Qwen4Exp 実 checkpoint 起動（TP=2 は EXL3 alignment 制約で
  既存どおり拒否、PP は未検証）。
- failure injection（loader / plan / pool / hook / transport / worker の途中失敗）。
- MTP / loop adapter の実 checkpoint。
- `Qwen4ExpStatePoolLayouts` を使う `qwen4moe` 側の共通化。
- 性能比較。

## 7. 判定

qwen4exp の rank / stage loader と Definition producer を `runtime/` から
`model/`・`weights/` へ移し、`qwen4exp/runtime/` を削除した。clean build、
境界テスト、EP=2 実 checkpoint の等価性は PASS。failure injection、TP / PP、
MTP / loop 実 checkpoint、性能比較が残るため、Gate 5 全体は **未検証**。
