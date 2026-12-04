# Gate 6-B/F 受入記録 — backbone の `qwen_hybrid` 借用依存の解消

- 実施日: 2026-12-04
- 基点 commit: `423fd69b`（Gate 6-G）
- build: `build-gate1`、clean build `build-gate6b-clean`

## 1. 家族非依存の正本

| 旧 | 新 |
|---|---|
| `qwen_hybrid/emitter.h` | `common/emitter.h`（`shelf::models::Emitter` / `LoraLoweringBinding`） |
| `qwen_hybrid/geometry_check.h` | `common/geometry_check.h`（`shelf::models::checked_*` / `MatrixwiseShapeKey` / `validate_matrix`） |
| `qwen_hybrid/config.cpp` の identity gate | `common/model_identity.h` / `model_identity.cpp`（`shelf::models::DeclaredIdentity` / `check_config_identity` / `supported_model_identities`） |

- `qwen_hybrid/emitter.h` と `qwen_hybrid/geometry_check.h` は
  `shelf::models` の using alias だけを持つ互換 header にした。
- `qwen_hybrid/config.h` は `check_config_identity` / `supported_model_identities` を
  `shelf::models` から using する。実装は `model_identity.cpp` に移した。
- `read_qwen_hybrid_config` は identity を `shelf::models::DeclaredIdentity` で組み立て、
  `gate_model_identity` に渡す。config 全体の parse は従来どおり family 側に残る。

新しい target:

```cmake
add_library(shelf_model_common STATIC
    src/shelf/models/common/model_identity.cpp
)
target_link_libraries(shelf_model_common PUBLIC shelf_core shelf_weights shelf_runtime)
```

## 2. backbone の依存方向

```cmake
add_library(shelf_qwen_backbone STATIC ...)
target_link_libraries(shelf_qwen_backbone PUBLIC
    shelf_core shelf_model_common shelf_weights shelf_io shelf_quant_reference
    shelf_quant_ngram shelf_inference_scheduling shelf_runtime
    Threads::Threads)
```

`shelf_qwen_hybrid` への link を外した。`qwen_backbone` の source / header から
`qwen_hybrid` への参照は 0 件である。

```text
$ rg -n "qwen_hybrid" include/shelf/models/common/qwen_backbone src/shelf/models/common/qwen_backbone
（なし）

$ nm -C build-gate6b-clean/libshelf_qwen_backbone.a | grep " U " | grep -c qwen_hybrid
0
```

`qwen_backbone` が未解決で参照する namespace は `shelf::models` / `shelf::io` /
`shelf::quantization` / `shelf::qwen_backbone` だけである。

## 3. caller の移行

- `qwen4_hybrid` / `qwen4exp` の lowering 宣言と実装は `::shelf::models::Emitter` /
  `LoraLoweringBinding` を直接使う。
- `qwen35` / `qwen35moe` / `plamo3` / `hunyuan_dense` は従来の
  `qwen_hybrid::Emitter` alias 経由で同じ型を使う（互換 header が `models` を再公開）。
- tests は `shelf::models::Emitter` を直接使う。
- `qwen_backbone/rope/profile.cpp` は `shelf::models::check_config_identity` を呼ぶ。

## 4. 境界テスト

`tests/unit/test_architecture_boundaries.cpp` に追加した。

- `shelf_qwen_backbone` が `shelf_qwen_hybrid` / `shelf_qwen4_hybrid` を link しない。
- `shelf_model_common` が family / backbone / models / engine を link しない。
- `model_identity.cpp` と backbone の 5 source が `cmake/targets.cmake` に
  ちょうど 1 回ずつ登録される。
- `include/shelf/models/common` と `src/shelf/models/common` が `qwen4exp` /
  `qwen4moe` を参照しない。

## 5. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS |
| clean build (`build-gate6b-clean`) | PASS（`shelf-compute` まで） |
| `libshelf_model_common.a` / `libshelf_qwen_backbone.a` | 生成確認 |
| `test_architecture_boundaries` | passed=1890, failed=0 |
| `test_model_identity` | PASS |
| `test_qwen35_rope_profile` | PASS |
| `test_qsa_indexer_lowering` | PASS（12 passed） |
| `test_qwen4exp_gdn_gate` / `hyper_site` / `ple_site` / `qsa_site` / `qsa_layer` / `layer` / `lower` | PASS |
| `test_qwen35_lowering_contract` / `test_qwen35moe_lowering` | PASS（69 passed） |
| `test_ple_batch_gather` / `test_qwen4exp_ngram` | PASS |
| `test_qwen4_definition_contract` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | 18541969408 | 16362,32392,48,32392 |
| TP=2 Qwen3.8-27B EXL3 | 30.984 | 25877282816 | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328（PLE 24.44 GiB） |

いずれも移動前と一致した。

## 6. 未実施

- `qwen_hybrid` という互換 alias header の削除。Gate 9 の整理対象として残す。
- GDN / GatedAttention / QSA indexer の header-only component を独立した翻訳単位に
  するかどうかの判断。
- `qwen4_ple_*` hash 生成関数の配置。
- Gate 6-F の weight view / block / head の本格的な整理。
- Gate 7〜9、Gate 5 の qwen4exp loader 移動、failure injection、MTP/loop 実 checkpoint。

## 7. 判定

`qwen_backbone` は `shelf_qwen_hybrid` に link せず、`Emitter` /
`LoraLoweringBinding` / `geometry_check.h` / identity gate を家族非依存の
`shelf::models` から使う状態になった。clean build、境界テスト、実 checkpoint の
Single / TP=2 / EP=2 は PASS。weight view / block / head 整理と Gate 7 以降が残るため、
Gate 6 全体は **未検証**。
