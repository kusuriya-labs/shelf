# Gate 7-F 受入記録 — 旧 alias header 削除・Qwen4 target 統合・docs 更新

- 実施日: 2025-12-05
- 基点 commit: `353e1623`（G7-E routed expert orchestration）
- build: `build-gate1`

## 1. 目的

`docs/refactor/Shelf_Gate7_QwenFamily_Unification_Guide.md` §7（G7-F）のうち、
Qwen4 に残っていた旧 family の互換層を整理する。

- 旧 `qwen4exp` / `qwen4moe` 配下の alias-only header を残さない
- `shelf_qwen4_hybrid` / `shelf_qwen4exp` / `shelf_qwen4moe` を単一 family target
  `shelf_qwen4` に統合する
- current `docs/developer` の target / ownership 記述を実態へ合わせる

## 2. 削除した alias-only header

次の header は canonical 型・関数の forwarding だけを持っていたため削除した。

```text
include/shelf/models/qwen4/exp/config.h
include/shelf/models/qwen4/exp/lower_to_primitives.h
include/shelf/models/qwen4/exp/state_pool_layouts.h
include/shelf/models/qwen4/exp/moe_lowering.h
include/shelf/models/qwen4/exp/layer_lowering.h
include/shelf/models/qwen4/exp/hyper_connection_lowering.h
include/shelf/models/qwen4/exp/qsa_lowering.h
include/shelf/models/qwen4/exp/ple_lowering.h
src/shelf/models/qwen4/exp/config.cpp
```

`src/shelf/models/qwen4/exp/config.cpp` は削除した header を include するだけの
translation unit だったため、source list からも外した。

残した `qwen4/exp` の header は実体を持つものだけである。

- `model.h` / `executor_definition.h` / `tp_rank_model.h` /
  `pipeline_stage_model.h` / `looped_adapter.h`: checkpoint adapter の実体
- `weights.h`: `load_qwen4exp_rank` / `validate_*` / `qwen4exp_rank_logical_names`
  の宣言。alias も、実際に使う `RankWeights` / `MoeWeights` / `LoadOptions` /
  `HyperConnectionWeights` / `LayerWeights` に絞った

## 3. 呼び出し側の canonical 化

`Qwen4ExpTextConfig` / `Qwen4ExpLowerOptions` / `lower_qwen4exp_to_primitives` /
`read_qwen4exp_text_config` などの旧名を canonical へ置換した。

| 旧 | 新 |
|---|---|
| `Qwen4ExpTextConfig` | `Qwen4TextConfig` |
| `Qwen4ExpLowerOptions` | `Qwen4LowerOptions` |
| `lower_qwen4exp_to_primitives` | `lower_qwen4_to_primitives` |
| `lower_qwen4exp_mtp_to_primitives` | `lower_qwen4_mtp_to_primitives` |
| `read_qwen4exp_text_config` | `qwen4::moe::read_qwen4_moe_text_config` |
| `qwen4exp_ple_*` | `qwen4_ple_*` |

tests も canonical header（`model/qsa_lowering.h`、`moe/moe_lowering.h`、
`qwen_backbone/hyper_connection/lowering.h`、`qwen_backbone/ple/lowering.h`）を
直接 include する形にした。

## 4. CMake target 統合

`SHELF_QWEN4_HYBRID_SOURCES` / `SHELF_QWEN4EXP_SOURCES` / `SHELF_QWEN4MOE_SOURCES`
を 1 つの `SHELF_QWEN4_SOURCES` にまとめ、`shelf_qwen4` を追加した。
`shelf_qwen4_hybrid` / `shelf_qwen4exp` / `shelf_qwen4moe` は削除した。

```text
add_library(shelf_qwen4 STATIC ${SHELF_QWEN4_SOURCES})
target_link_libraries(shelf_qwen4 PUBLIC
    shelf_moe shelf_qwen_backbone shelf_qwen_hybrid shelf_io shelf_quant_format
    shelf_quant_reference shelf_runtime shelf_weights shelf_quant_bundle shelf_gpu
    shelf_quant_ngram shelf_qwen35_runtime shelf_inference_state)
```

`target_link_libraries(shelf_models ...)` と `cmake/tests.cmake` の link を
`shelf_qwen4` に置換した。target 数は 39 から 37 になった（3 削除・1 追加）。

`test_architecture_boundaries` の禁止 edge も単一 target に更新した。

- `shelf_engine` / `shelf_mtp` / `shelf_moe` / `shelf_qwen_backbone` /
  `shelf_model_common` から `shelf_qwen4` への link を禁止
- compute app が `shelf_qwen4` を直接 link しないことを検査
- `shelf_qwen_backbone` から `shelf_qwen4` への link を禁止

## 5. docs 更新

`docs/developer/architecture.md`:

- Qwen4 の target 記述を `shelf_qwen4` 1 つに統合
- dependency 図を `shelf_qwen4 -> shelf_moe + shelf_qwen_hybrid + ...` に更新
- `qwen4/exp` / `qwen4/moe` の checkpoint adapter が独立 target ではないことを明記

`docs/developer/qwen4exp.md`:

- `Qwen4ExpLowerOptions` を `Qwen4LowerOptions` に更新

## 6. 検証

| 項目 | 結果 |
|---|---|
| configure / incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=1955, failed=0 |
| `test_qwen4_definition_contract` | PASS |
| `test_qwen4exp_lower` | PASS（22 passed）。署名は baseline と一致 |
| `test_qwen4exp_layer` / `qsa_layer` / `qsa_site` / `ple_site` / `hyper_site` / `gdn_gate` | PASS |
| `test_qwen4exp_ngram` / `ple_prefetch` / `test_ple_batch_gather` | PASS |
| `test_qwen4moe_fp8_grouped` / `test_qwen4moe_embedding` | PASS |
| `test_looped_qwen4exp_contract` | PASS |
| `test_model_identity` / `test_executor_footprint` | PASS |
| `test_qwen4exp_load`（実 checkpoint 74 GiB） | PASS |
| `test_qwen4moe_load`（実 checkpoint 57 GiB） | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

Graph/Program 署名:

```text
$ diff base3_test_qwen4exp_lower.log test_qwen4exp_lower.log
（差分なし）
```

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.980 | 18537775104 | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.980 | 7017529344 | 487,198,262,328 |

どちらも auto arena の起動時空き VRAM が `31.78 GiB` だったため、記録済みの
`18541969408` / `7021854720` より小さい。token は一致しており、コード由来の差では
ない。空き VRAM が `31.79 GiB` の状態では記録済みの値に戻る。

## 7. 未実施

- `test_qwen4exp_mtp` は `SHELF_BUILD_OPTIONAL_TESTS=OFF` のため未登録。MTP 実
  checkpoint は未検証。
- G7-G の target / include 監査の追加強化（旧名の禁止を実質的な制約へ置換する作業の
  うち、target 名は今回の統合で解消）。
- G7-H の clean build・全 test・性能受入。
- Gate 8〜9。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。
- Gate 6-H の未検証項目。

## 8. 判定

Qwen4 の旧 alias header は削除され、checkpoint adapter の header だけが残った。
family target は `shelf_qwen4` に一本化され、docs の target / ownership 記述も
実態に一致した。build、境界テスト、Qwen4 lowering / load、実 checkpoint は PASS。
G7-G / G7-H と Gate 8〜9 が残るため Gate 7 全体は **未検証**。
