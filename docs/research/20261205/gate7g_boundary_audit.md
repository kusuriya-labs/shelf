# Gate 7-G 受入記録 — target / include 境界監査の強化

- 実施日: 2025-12-05
- 基点 commit: `a8d675c7`（G7-F alias header 削除・target 統合）
- build: `build-gate1`

## 1. 目的

`docs/refactor/Shelf_Gate7_QwenFamily_Unification_Guide.md` §8（G7-G）の完了条件
「clean build、全 test 登録、target/include の直接・間接依存監査が成功し、設計違反が
自動検出できる」を満たす。

G7-F で family target は `shelf_qwen4` に統合されたが、境界テストは
`target_link_libraries` の直接 edge と文字列 scan が中心だった。推移的依存、
include パス、source 重複登録、旧 family 面の再出現は検査していなかった。

## 2. 実装の修正（監査で見つかった違反）

強化した監査を先に通すため、実際に存在した family 間依存を解消した。

### 2.1 Qwen4 → Qwen35 の include / target 依存

`src/shelf/models/qwen4/moe/tp_rank_model.cpp` が
`shelf/models/qwen35/runtime/{executor,executor_footprint,tensor_parallel}.h` を
include し、`shelf_qwen4` が `shelf_qwen35_runtime` を link していた。実体は
`TpRankModel` の `apply` で `Executor` / `ModelDefinition` の型名を使うだけで、
実装は共通 `shelf_runtime` にあった。

- include を `shelf/runtime/executor.h` / `shelf/runtime/executor_footprint.h` /
  `shelf/runtime/tp/tensor_parallel.h` に変更
- `q35::Qwen35TensorParallelContext` → `::shelf::runtime::TensorParallelContext`
- `q35::ModelDefinition` / `ExecutorConfig` / `Executor` → `::shelf::runtime::*`
- `shelf_qwen4` から `shelf_qwen35_runtime` の link を削除
- `src/shelf/models/qwen4/exp/tp_rank_model.cpp` も同じ canonical 型へ変更

### 2.2 公開ヘッダの family 依存

`include/shelf/models/tp_rank_model.h` が `loaded_model.h` を include し、
`TpGroup` を同居させていたため、`TpRankModel` を include するだけで全 family の
具体型が見えていた。

- `TpGroup` を `include/shelf/models/tp_group.h` へ分離
- `tp_rank_model.h` から `loaded_model.h` / `<optional>` を削除
- `src/shelf/models/tp_rank_model.cpp` と engine の 2 file に `tp_group.h` を追加

これで Qwen4 の rank model は他 family の具体型を include しない。

### 2.3 テスト・補助ヘッダの include 追随

`tp_run_harness.h` / `test_qwen35_tp_execution.cpp` /
`test_qwen35moe_tp_layer_trace.cpp` は `qwen35::Executor` などを使うが、
公開ヘッダから推移的に見えていた。`qwen35/runtime/executor.h` を明示 include した。

## 3. 追加した監査

`tests/unit/test_architecture_boundaries.cpp` に次を追加した。

| 監査 | 内容 |
|---|---|
| `check_family_target_graph` | CMake の `target_link_libraries` を解析し、推移閉包で family 間 link を検出 |
| `check_family_include_graph` | qwen35 / qwen4 が互いのヘッダを include しないこと、共有層が具体 family を include しないことを検査 |
| `check_no_duplicate_sources` | `src/shelf/models/**` が複数の source list に登録されていないことを検査 |
| `check_removed_family_surfaces` | 削除済みディレクトリ・target 名・旧 include パスの再出現を検出。identity allowlist の `qwen4_exp` / `qwen4_moe` / `qwen3_5_moe` は維持を検査 |
| `check_all_test_sources_registered` | `tests/unit/test_*` がすべて `cmake/tests.cmake` に登録されていることを検査 |
| Qwen4 body/FFN 分離 | `qwen4/model/layer_lowering.*` と `qwen4/model/weights.h` が `qwen4/moe` を include しないことを検査 |

追加した target graph 監査は次を検証する。

- `shelf_qwen35` / `shelf_qwen4` / `shelf_plamo3` / `shelf_hunyuan_dense` が
  互いに到達しない
- `shelf_runtime` / `shelf_weights` / `shelf_io` / `shelf_qwen_backbone` /
  `shelf_model_common` / `shelf_qwen_hybrid` / `shelf_moe` / `shelf_mtp` /
  `shelf_inference_*` / `shelf_kernels_optimized` が family に到達しない
- `shelf_models` が qwen35 / qwen4 に到達する（選択層の唯一の接続点）
- qwen35 / qwen4 が `shelf_qwen_backbone` に到達する
- `shelf_engine` が family へ到達する場合、`shelf_models` 経由である

## 4. 監査の実効性確認

故意の違反を注入し、検出されることを確認した。

```text
$ # qwen4/model/weights.h に qwen35 header を include
$ # shelf_qwen4 に shelf_qwen35 を link
FAIL: shelf_qwen4 links (directly or transitively) shelf_qwen35
FAIL: .../qwen4/model/weights.h includes shelf/models/qwen35/model/qwen35_model.h (shelf/models/qwen35)
test_architecture_boundaries: passed=3037 failed=2
```

復元後は違反 0 に戻る。

## 5. 検証

| 項目 | 結果 |
|---|---|
| configure / incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=3251, failed=0 |
| `test_qwen4_definition_contract` | PASS |
| `test_qwen4exp_lower` | PASS（22 passed）。署名は baseline と一致 |
| `test_qwen4exp_layer` / `qsa_site` | PASS |
| `test_qwen4moe_fp8_grouped` / `test_qwen4moe_embedding` | PASS |
| `test_looped_qwen4exp_contract` | PASS |
| `test_qwen35_lowering_contract` / `test_qwen35moe_lowering` | PASS |
| `test_qwen35_tp_execution` | PASS |
| `test_qwen35moe_tp_layer_trace` | SKIP（model dir 未指定。既存挙動） |
| `test_model_identity` | PASS |
| `test_qwen4exp_load`（実 checkpoint 74 GiB） | PASS |
| `test_qwen4moe_load`（実 checkpoint 57 GiB） | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |
| `tests/unit/test_*` の CMake 登録 | 全件登録済み（未登録 0） |
| `src/shelf/models/**` の source 重複登録 | 0 |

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

auto arena の起動時空き VRAM が `31.78 GiB` だったため KV 値は記録済みより小さい。
token は一致しており、コード由来の差ではない。

## 6. 未実施

- G7-H（clean build を新規 build directory で実施、全 test、性能受入）。
- Gate 8〜9。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。
- Gate 6-H の未検証項目。
- `test_qwen4exp_mtp` は `SHELF_BUILD_OPTIONAL_TESTS=OFF` のため未登録。

## 7. 判定

Qwen4 は Qwen35 のヘッダも target も参照しなくなり、公開 `TpRankModel` は
他 family の具体型を引き込まない。target graph・include graph・source 重複・
旧 family 面・test 登録の監査が自動で走り、故意の違反を検出できることを確認した。
G7-H が残るため Gate 7 全体は **未検証**。
