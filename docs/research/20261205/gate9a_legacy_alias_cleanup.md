# Gate 9 受入記録 — 旧 alias / forwarding header / facade の廃止

- 実施日: 2025-12-05
- 基点 commit: `99de03a9`（G8-H）
- build: `build-gate1`

## 1. G9-A: 棚卸し

`docs/refactor/Shelf_Gate9_Legacy_Implementation_Cleanup_Guide.md` §2.1 の対象を確認した。

| 対象 | 状態 |
|---|---|
| `models/qwen35/runtime/**` | 14 header が残存（うち 1 つは 206 行の re-export） |
| `models/qwen35/dflash2/` | 実体あり（`config.h` / `context_state.h` / `executor.h` / `weights.h`） |
| `models/common/qwen_hybrid/**` | 5 header が forwarding 専用 |
| `qwen35moe` / `qwen4exp` / `qwen4moe` / `common/qwen4_hybrid` | 既に削除済み（存在しない） |
| `cmake/targets.cmake` | family target は `shelf_qwen35` / `shelf_qwen4` に統合済み |

### 1.1 台帳

| 旧 path / symbol | 正本 | 処置 |
|---|---|---|
| `qwen35/runtime/executor.h`（186 using） | `shelf/runtime/executor.h` 等 | DELETE |
| `qwen35/runtime/tensor_parallel.h` | `shelf/runtime/tp/tensor_parallel.h` | DELETE |
| `qwen35/runtime/pipeline_parallel.h` | `shelf/runtime/tp/pipeline_parallel.h` | DELETE |
| `qwen35/runtime/{dflash2_*,gdn_spec_history,prefix_cache,selector_types,spec_decode}`（8） | `shelf/runtime/**` | DELETE |
| `qwen35/runtime/exl3_dense_workspace.h` | `shelf/runtime/exl3_dense_workspace.h` | DELETE |
| `qwen35/runtime/executor_footprint.h` | `qwen35_executor_reserve_bytes` は family adapter として `qwen35/model/executor_footprint.h` へ移動、`qwen35_padded_row_count` は正本へ統合 | MIGRATE_THEN_DELETE |
| `qwen_hybrid/{emitter,block_lowering,geometry_check,head_lowering,weight_slot}.h` | `models/common/emitter.h` / `qwen_backbone/**` | DELETE |
| `shelf::qwen35::runtime` namespace | `shelf::qwen35` | DELETE |
| `build_dense_tp_rank_model` / `build_dense_pipeline_stage_model` | `build_tp_rank_model` / `build_pipeline_stage_model` | MIGRATE_THEN_DELETE |
| `qwen35::qwen35_executor_reserve_bytes` | `shelf::runtime::executor_reserve_bytes` | KEEP_SPECIALIZATION（config → geometry adapter） |
| `common/qwen_hybrid/text_config.h`（`QwenHybridTextConfig`） | `qwen_hybrid::QwenHybridConfig` | KEEP（dense checkpoint 契約） |
| `rope.legacy_theta` / `Exl3PrefillMode::Legacy` / `tp_reduce_legacy()` | 各 API | KEEP（実行戦略 / ABI 名） |
| `virtual_dense_model()` 等の family 型 | 変更なし | KEEP（Gate 7 の owner 契約） |

## 2. G9-B / G9-D: facade と namespace の廃止

### 2.1 `qwen35/runtime/` の削除

`models/qwen35/runtime/` の 14 header を全削除した。最大のものは
`executor.h`（206 行、186 `using`）で、`Executor` / `ExecutorConfig` /
`ExecutorPlan` / `ScheduledBatch` / `GdnSpecHistoryDeviceView` / `KernelDispatchCounters`
など 186 個の型と関数を再公開していた。

呼び出し元 23 file を移行した。

- `q35::Executor` → `::shelf::runtime::Executor`（同型の 40 名）
- `q35::execute_batch` → `::shelf::runtime::execute_batch`
- `shelf::qwen35::Qwen35TensorParallelContext` → `::shelf::runtime::TensorParallelContext`
- `q35::perf_stats_*` / `semantic_timing_*` → `::shelf::runtime::*`
- include を `shelf/runtime/executor.h` 等の正本へ変更

### 2.2 `shelf::qwen35::runtime` namespace の廃止

Dense の builder を `qwen35::runtime` から `qwen35` 直下へ移し、MoE 側と対称にした。

| 旧 | 新 |
|---|---|
| `qwen35::runtime::build_dense_tp_rank_model` | `qwen35::build_tp_rank_model` |
| `qwen35::runtime::build_dense_pipeline_stage_model` | `qwen35::build_pipeline_stage_model` |
| `qwen35::runtime::build_model_definition` | `qwen35::build_model_definition` |

MoE は既に `qwen35::moe::build_tp_rank_model` / `qwen35::moe::build_model_definition`
だったため、`dense` 接頭辞と `runtime` 階層が不要になっていた。

### 2.3 `qwen_hybrid` の forwarding header 削除

5 header（実装 0 行）を削除し、13 caller を正本へ移行した。

| 旧 | 正本 |
|---|---|
| `qwen_hybrid/emitter.h` | `models/common/emitter.h` |
| `qwen_hybrid/weight_slot.h` | `qwen_backbone/weight_slot.h` |
| `qwen_hybrid/block_lowering.h` | `qwen_backbone/block_lowering.h` |
| `qwen_hybrid/head_lowering.h` | `qwen_backbone/head_lowering.h` |
| `qwen_hybrid/geometry_check.h` | `models/common/geometry_check.h` |

同時に、facade 経由でしか見えていなかった名前を正本の owner へ置換した。

- `qwen_hybrid::make_weight_slot` → `qwen_backbone::make_weight_slot`
- `qwen_hybrid::Emitter` / `LoraLoweringBinding` → `models::*`
- `qwen_hybrid::checked_*` / `validate_matrix` → `models::*`
- `qwen_hybrid::emit_hybrid_block` / `HybridBlockLowering` 等 → `qwen_backbone::*`

`plamo3` と `hunyuan_dense` の `namespace QH = shelf::qwen_hybrid` alias も、
正本 namespace を直接使う形にした。

### 2.4 `qwen35_executor_reserve_bytes` は残した

これは `QwenHybridConfig` から `ModelGeometry` / `ResolvedRopeGeometry` を組み立てて
`runtime::executor_reserve_bytes` を呼ぶ family adapter で、単なる forwarding ではない。
`qwen35/model/executor_footprint.h` に移し、正本（`runtime::executor_reserve_bytes`）を
明示した。`qwen35_padded_row_count` は `runtime::padded_row_count` の単純 forwarding
だったため削除し、caller を正本へ移した。

## 3. G9-F: 境界テストの強化

`tests/unit/test_architecture_boundaries.cpp` に追加した。

| 検査 | 内容 |
|---|---|
| facade 再出現 | `models/qwen35/**` の code に `qwen35::runtime` / `namespace runtime {` が現れたら失敗 |
| 削除ディレクトリ | `include/shelf/models/qwen35/runtime` / `src/shelf/models/qwen35/runtime` が存在したら失敗 |
| forwarding header | `qwen_hybrid/{block_lowering,emitter,geometry_check,head_lowering,weight_slot}.h` が存在したら失敗 |

G8-G で追加した逆依存検査（runtime / inference / engine / common → family）と合わせて、
Gate 9 の構造が継続的に検査される。

## 4. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=3541, failed=0 |
| `test_entry_point_parity` | PASS |
| `test_executor_footprint` | PASS |
| `test_qwen35_tp_execution` | PASS |
| `test_qwen35_spec_verify` | passed=236, failed=0 |
| `test_qwen35_lowering_contract` | PASS（baseline と byte 一致） |
| `test_qwen35moe_lowering` | PASS（69 passed、baseline と byte 一致） |
| `test_qwen4exp_lower` | PASS（22 passed、baseline と byte 一致） |
| `test_qwen4_definition_contract` / `test_looped_qwen4exp_contract` | PASS |
| `test_plamo3_lowering` / `test_hunyuan_dense_lowering` | PASS |
| `test_mtp_reserve` / `test_prefix_cache_batcher` | PASS |
| `test_qwen4exp_load` / `test_qwen4moe_load`（実 checkpoint） | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗 |

Graph/Program 署名:

```text
$ diff base3_test_qwen4exp_lower.log test_qwen4exp_lower.log        → 一致
$ diff base3_test_qwen35_lowering_contract.log …                    → 一致
$ diff base3_test_qwen35moe_lowering.log …                          → 一致
```

実 checkpoint:

| 指標 | 値 |
|---|---|
| ARENA_USED_GB | 30.983 |
| KV_POOL_RESERVED_BYTES | 18541969408 |
| DECODE_TOKENS_PER_SEC | 32.68 |
| GENERATED_IDS | 16362,32392,48,32392,50,759,52,21556,53,55,9763,15050,59,87197,62,63 |

G8-H と一致した（16 token の比較）。

## 5. 削減効果

削除した header は 19（`qwen35/runtime` 14、`qwen_hybrid` 5）。

```text
production (src/shelf + include/shelf)   added=103 deleted=559 net=-456
```

- `qwen35/runtime/executor.h` の 186 個の `using` を削除
- `qwen35::runtime` namespace 階層を削除
- `build_dense_*` の 2 関数名を `build_*` に改名（caller 8 file）
- forwarding-only header 5 個を削除

## 6. KEEP したもの（理由付き）

| 項目 | 理由 |
|---|---|
| `qwen35::qwen35_executor_reserve_bytes` | config → geometry の family adapter。正本は runtime |
| `qwen_hybrid::QwenHybridTextConfig` / `DenseFfnConfig` | dense checkpoint の config 契約 |
| `rope.legacy_theta` | rope profile の既存 field。ABI 名 |
| `Exl3PrefillMode::Legacy` / `tp_reduce_legacy()` | 実行戦略の選択肢（env） |
| `models/qwen35/dflash2/**` | 実体のある DFlash2 family 型 |
| `virtual dense_model()` 等 | Gate 7 の owner 契約 |

## 7. clean build / 全 test（`build-gate9`）

新規 directory で configure / build した。

| 結果 | warning | error |
|---|---|---|
| 856/856 成功（rc=0） | 6（既存のみ） | 0 |

| suite | passed | skipped | failed |
|---|---:|---:|---:|
| CPU | 172 | 1 | 1（`test_fp8_kernel_spill_contract`、base でも失敗） |
| GPU1 | 117 | 10 | 4（G8-H と同一の既知 4 件） |
| 境界 | 3541 | — | 0 |

`test_qwen4exp_load` / `test_qwen4moe_load` は環境変数で checkpoint を渡すと rc=0。
実 checkpoint の smoke は G8-H と一致した。

| 指標 | 値 |
|---|---|
| ARENA_USED_GB | 30.983 |
| KV_POOL_RESERVED_BYTES | 18541969408 |
| GENERATED_IDS | G8-H と同一 |

## 8. 未検証

- GPU2 / GPU4 suite の再実行（G8-H の結果を継承）。
- MTP 実 checkpoint（VRAM 不足で BLOCKED）。
- multi-request / mixed batch、cancel / 部分失敗。
- Gate 5 failure injection、Gate 6-H 未検証項目。
- Gate 9-G の tools / README 全体の再確認（主要 docs は更新済み）。

## 9. 判定

旧 `qwen35::runtime` facade（14 header、186 using）、`qwen_hybrid` の forwarding header
5 個、`dense` 接頭辞付き builder 2 個を廃止し、呼び出し元を正本へ移行した。
境界テストは facade の再出現を拒否する。新規 `build-gate9` の clean build（error 0・新規 warning 0）、CPU / GPU1 suite、
境界テスト、lowering / loader 回帰、実 checkpoint は PASS。GPU2 / GPU4 と
MTP 実 checkpoint が未検証のため Gate 9 全体は **未検証**。
