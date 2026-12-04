# Gate 6-G 受入記録 — `shelf_qwen_backbone` target の分離

- 実施日: 2026-12-04
- 基点 commit: `26d93914`（Gate 6-E）
- build: `build-gate1`、clean build `build-gate6g-clean`

## 1. 新しい target

`cmake/targets.cmake` に `shelf_qwen_backbone` を追加した。

```cmake
find_package(Threads REQUIRED)
add_library(shelf_qwen_backbone STATIC
    src/shelf/models/common/qwen_backbone/rope/profile.cpp
    src/shelf/models/common/qwen_backbone/hyper_connection/lowering.cpp
    src/shelf/models/common/qwen_backbone/ple/lowering.cpp
    src/shelf/models/common/qwen_backbone/ple/table.cpp
    src/shelf/models/common/qwen_backbone/ple/input.cpp
)
target_link_libraries(shelf_qwen_backbone PUBLIC
    shelf_core shelf_weights shelf_io shelf_quant_reference shelf_quant_ngram
    shelf_inference_scheduling shelf_runtime shelf_qwen_hybrid
    Threads::Threads)
```

分離前は `rope/profile.cpp` が `shelf_qwen_hybrid` に、`hyper_connection/lowering.cpp` /
`ple/lowering.cpp` / `ple/table.cpp` / `ple/input.cpp` が `shelf_qwen4_hybrid` に
混在していた。分離後はどちらの source list からも外れ、各 1 回だけ
`shelf_qwen_backbone` に登録される。

link 方向:

```text
shelf_qwen35      -> shelf_qwen_backbone + shelf_qwen_hybrid
shelf_qwen35moe   -> shelf_qwen_backbone + shelf_qwen_hybrid
shelf_qwen4_hybrid -> shelf_qwen_backbone + shelf_qwen_hybrid
shelf_qwen_backbone -> shelf_runtime / shelf_inference_scheduling / shelf_weights / shelf_io
```

`qwen_backbone` から qwen35 / qwen35moe / qwen4exp / qwen4moe / models / engine への
link は境界テストで禁止した。

## 2. 境界テストの追加

`tests/unit/test_architecture_boundaries.cpp` に次を追加した。

- `shelf_qwen_backbone` が `shelf_qwen35` / `shelf_qwen35moe` / `shelf_qwen35_runtime` /
  `shelf_qwen4exp` / `shelf_qwen4moe` / `shelf_models` / `shelf_engine` を link しない。
- `shelf_runtime` / `shelf_inference_state` / `shelf_inference_scheduling` /
  `shelf_inference_execution` / `shelf_weights` / `shelf_io` が
  `shelf_qwen_backbone` を link しない。
- backbone の 5 source が `cmake/targets.cmake` にちょうど 1 回だけ登録される。

## 3. 検証

| 項目 | 結果 |
|---|---|
| configure / incremental build | PASS |
| clean build (`build-gate6g-clean`) | PASS（`shelf-compute` / tests まで） |
| `libshelf_qwen_backbone.a` | 生成確認 |
| `test_architecture_boundaries` | passed=1804, failed=0 |
| `test_qwen35_rope_profile` / `test_model_identity` | PASS |
| `test_qsa_indexer_lowering` | PASS（12 passed） |
| `test_qwen4exp_ple_site` / `hyper_site` / `layer` / `lower` | PASS（3 / 2 / 7 / 22 passed） |
| `test_qwen35_lowering_contract` / `test_qwen35moe_lowering` | PASS（69 passed） |
| `test_ple_batch_gather` / `test_qwen4exp_ngram` / `test_qwen4exp_ple_prefetch` | PASS |
| `test_qwen4_definition_contract` / `test_qwen35moe_executor` / `test_entry_point_parity` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

`libshelf_qwen_backbone.a` の symbol 一覧で `qwen_backbone::` の RoPE / HyperConnection / PLE 実装がこの target に
だけ含まれることを確認した。

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | 18541969408 | 16362,32392,48,32392 |
| TP=2 Qwen3.8-27B EXL3 | 30.984 | 25877282816 | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328（PLE 24.44 GiB） |

分離前と同じ値である。

## 4. 残る結合

- `shelf_qwen_backbone` は `shelf_qwen_hybrid` に link している。理由は
  `Emitter` / `LoraLoweringBinding` / `geometry_check.h` / `check_config_identity` を
  まだ `qwen_hybrid` から借用しているためである。
- GDN / GatedAttention / QSA indexer の lowering は header-only のため target に
  source が無い。これらを独立した翻訳単位にするかは Gate 7 で判断する。
- `qwen4_ple_*` の hash 生成関数は `qwen4_hybrid/config.cpp` に残している。

## 5. 判定

`common/qwen_backbone` 専用 target の分離、link 方向の固定、重複登録の禁止、
clean build と boundary test は PASS。`qwen_hybrid` への借用依存と header-only
component の扱いが残るため、Gate 6 全体は **未検証**。
