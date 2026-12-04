# Gate 7-D 受入記録 — qwen4_hybrid / qwen4exp / qwen4moe の shelf::qwen4 集約

- 実施日: 2025-12-05
- 基点 commit: `2016fc8c`（G7-C block geometry）
- build: `build-gate1`

## 1. ディレクトリ構成

`common/qwen4_hybrid`、`qwen4exp`、`qwen4moe` を `models/qwen4/` 配下へ統合した。

```text
include/shelf/models/qwen4/
  model/    config.h  weights.h  layer_lowering.h  lower_to_primitives.h
            qsa_lowering.h  executor_footprint.h  logical_names.h
            looped_adapter_types.h  ple_geometry.h
  weights/  rank_load.h  rank_reader.h  tensor_alloc.h  tp_plan.h
            weight_load_helpers.h  weight_validation.h
  moe/      model.h  executor_definition.h  weights.h  tp_rank_model.h
            moe_lowering.h  expert_residency.h
  exp/      model.h  config.h  weights.h  executor_definition.h
            state_pool_layouts.h  tp_rank_model.h  pipeline_stage_model.h
            hyper_connection_lowering.h  layer_lowering.h  looped_adapter.h
            lower_to_primitives.h  moe_lowering.h  ple_lowering.h  qsa_lowering.h
src/shelf/models/qwen4/  （同じ構成 + load.cpp / model.cpp / config.cpp 等）
```

旧ディレクトリ `common/qwen4_hybrid`、`qwen4exp`、`qwen4moe` は削除した。
`qwen4exp/weights/ple_table.h` は `qwen_backbone::PleTable` の alias だけだったため削除した。

## 2. namespace

`namespace qwen4_hybrid` を `namespace shelf::qwen4` に統一した。

- 176 箇所の `qwen4_hybrid::` 参照を `qwen4::` へ置換。
- `Q4 = ::shelf::qwen4_hybrid` alias を `::shelf::qwen4` へ変更。
- 互換のため `qwen4exp::` / `qwen4moe::` namespace は checkpoint 契約ごとに残した
  （Exp と MoE で同名関数 `build_model_definition` / `load_rank` などがあるため、
  1 namespace に潰すと衝突する）。

## 3. CMake

source list のパスを新配置へ更新した。target 名
`shelf_qwen4_hybrid` / `shelf_qwen4exp` / `shelf_qwen4moe` は残した。理由は
vendor の `shelf_qwen4_hybrid` などの名前を一度に変えると、境界テストと
tests.cmake の link を同時に全面改訂する必要があり、Gate 7-D の受入範囲を
超えるためである。target 統合は G7-F/G で扱う。

## 4. 検証

| 項目 | 結果 |
|---|---|
| configure / incremental build | PASS |
| `test_architecture_boundaries` | passed=1852, failed=0 |
| `test_qwen4_definition_contract` | PASS |
| `test_qwen4exp_lower` | PASS（22 passed） |
| `test_qwen4exp_layer` / `qsa_layer` / `qsa_site` / `ple_site` / `hyper_site` / `gdn_gate` | PASS |
| `test_ple_batch_gather` / `test_qwen4exp_ngram` / `test_qwen4exp_ple_prefetch` | PASS |
| `test_qwen4moe_fp8_grouped` / `test_qwen4moe_embedding` | PASS |
| `test_qwen4exp_load`（実 checkpoint 74 GiB） | PASS |
| `test_qwen4moe_load`（実 checkpoint 57 GiB） | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | — | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328 |

## 5. 未実施

- target 名の統合（`shelf_qwen4` への一本化）。G7-F/G で扱う。
- `qwen4exp::` / `qwen4moe::` namespace の完全統合。同名関数の衝突を解消してから。
- Qwen4 Dense の追加（未公開仕様のため対象外）。
- G7-F、G7-G、G7-H、Gate 8〜9。

## 6. 判定

Qwen4 の 3 ディレクトリは `models/qwen4/` 配下に集約され、`qwen4_hybrid` は解消した。
build、境界テスト、Qwen4 の lowering / load / FP8 grouped、実 checkpoint は PASS。
target 名と namespace の完全統合、G7-F 以降が残るため Gate 7 全体は **未検証**。
