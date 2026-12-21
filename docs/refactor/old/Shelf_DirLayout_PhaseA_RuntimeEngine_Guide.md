# Shelf DirLayout Phase A — `runtime/` 直下の正規化と `engine/` の純化

上位方針: [Shelf_Directory_Architecture_Guide.md](Shelf_Directory_Architecture_Guide.md)

## 0. 目的とスコープ

本 Phase は、最も低リスクかつ視認性改善効果が高い **`include/shelf/runtime/` 直下の整理（全 45 ファイルの仕分け・重複排除・サブフォルダ統合）** と **`include/shelf/engine/` からの重複・具体モデル名排除** を実施する。

| 本 Phase で行う | 本 Phase で行わない |
| --- | --- |
| `runtime/` 直下の旧 `using` 転送ヘッダ 4 本の削除と呼び出し元の正本化 | `components/`（第 3 層）の新設・移管（Phase B） |
| `dflash2_*.h` → `runtime/dflash2/`、`spec_*` / `online_ngram` / `gdn_spec_history` → `runtime/spec/`、`runtime/parallel/` → `runtime/tp/` の統合 | `models/` 内のサブフォルダ分割（Phase C） |
| `engine/inference_backend.h` の重複除去と `engine/inkling2_generation.{h,cpp}` の `engine/` からの撤去 | `kernels/` 内の移動（Phase D） |
| C++ namespace・アルゴリズム・性能契約の完全維持 | 新規機能追加・動作変更 |

---

## 1. `include/shelf/runtime/` 直下 全 45 ファイルの確定仕分け表

### 1.1 削除する旧 `using` 転送ヘッダ（4 本）

これらは `shelf::inference::*` を `shelf::runtime` へ再公開するだけの旧ラッパーである。呼び出し元を正本ヘッダと正本 namespace（または呼び出し側の最小 `using`）へ直接書き換え、4 本すべてを削除する。

| 削除するヘッダ | 正本（移行先 include） | 備考 |
| --- | --- | --- |
| `include/shelf/runtime/execution_types.h` | `<shelf/inference/execution/*.h>` | `runtime/execution/execution_types.h` との同名衝突を解消 |
| `include/shelf/runtime/scheduling_types.h` | `<shelf/inference/scheduling/*.h>` | `ScheduledBatch`, `SamplingConfig`, `KVBanker*` 等の正本 |
| `include/shelf/runtime/state_types.h` | `<shelf/inference/state/*.h>`, `<shelf/kernels/kv_types.h>` | `PagedKVPool`, `SequenceSlotPool`, `GdnStatePool` 等の正本 |
| `include/shelf/runtime/selector_types.h` | `<shelf/inference/execution/selectors/*.h>` | 各 selector 型の正本 |

### 1.2 サブフォルダへ統合するファイル（直下 8 本 ＋ `parallel/` 2 本）

| 現状のヘッダ / ソース | 移動先 | 理由 |
| --- | --- | --- |
| `include/shelf/runtime/dflash2_config.h`<br>`src/shelf/runtime/dflash2_config.cpp` | `include/shelf/runtime/dflash2/dflash2_config.h`<br>`src/shelf/runtime/dflash2/dflash2_config.cpp` | `runtime/dflash2/` との分裂解消 |
| `include/shelf/runtime/dflash2_reserve.h` | `include/shelf/runtime/dflash2/dflash2_reserve.h` | 同上 |
| `include/shelf/runtime/dflash2_spec_config.h` | `include/shelf/runtime/dflash2/dflash2_spec_config.h` | 同上 |
| `include/shelf/runtime/dflash2_spec_decoder.h`<br>`src/shelf/runtime/dflash2_spec_decoder.cpp` | `include/shelf/runtime/dflash2/dflash2_spec_decoder.h`<br>`src/shelf/runtime/dflash2/dflash2_spec_decoder.cpp` | 同上 |
| `include/shelf/runtime/spec_decode.h`<br>`src/shelf/runtime/spec_decode.cpp` | `include/shelf/runtime/spec/spec_decode.h`<br>`src/shelf/runtime/spec/spec_decode.cpp` | `runtime/spec/` との分裂解消 |
| `include/shelf/runtime/spec_verify_options.h` | `include/shelf/runtime/spec/spec_verify_options.h` | 同上 |
| `include/shelf/runtime/online_ngram.h`<br>`src/shelf/runtime/online_ngram.cpp` | `include/shelf/runtime/spec/online_ngram.h`<br>`src/shelf/runtime/spec/online_ngram.cpp` | 投機ドラフターの一種であり `spec/` に統一 |
| `include/shelf/runtime/gdn_spec_history.h`<br>`src/shelf/runtime/gdn_spec_history.hip` | `include/shelf/runtime/spec/gdn_spec_history.h`<br>`src/shelf/runtime/spec/gdn_spec_history.hip` | 投機ロールバック履歴であり `spec/` に統一 |
| `include/shelf/runtime/parallel/parallel_topology.h`<br>`src/shelf/runtime/parallel/parallel_topology.cpp` | `include/shelf/runtime/tp/parallel_topology.h`<br>`src/shelf/runtime/tp/parallel_topology.cpp` | `runtime/parallel/` を廃止して `runtime/tp/` へ統合 |
| `include/shelf/runtime/parallel/tensor_parallel_context.h` | `include/shelf/runtime/tp/tensor_parallel_context.h` | 同上（空になった `parallel/` ディレクトリを削除） |

### 1.3 Phase B で `components/` へ移管予約（本 Phase では位置を維持・7 本）

以下は ThinLib の独立ターゲット所属であり、Phase B で一括して `components/` へ移す。本 Phase では動かさない。

- `logit_processor.h`, `logit_bias.h`, `ja_langmix_guard.h`（`shelf_logit_processors` → Phase B で `components/sampling/`）
- `speculative_budget.h`, `spec_dyn_k.h`, `spec_stats.h`, `spec_sampling_coupling.h`（`shelf_spec_budget` / `shelf_spec_coupling` → Phase B で `components/spec/`）

### 1.4 `runtime/` 直下に残存するコアランタイムヘッダ（26 本）

これらは共通 `Executor`・`LocalRuntime`・`ContinuousBatcher` のコア契約およびそれに密結合する部品であり、`runtime/` 直下に残す。

- コア実行・スケジューリング: `executor.h`, `executor_footprint.h`, `local_runtime.h`, `local_runtime_prepare.h`, `continuous_batcher.h`, `memory_plan.h`, `model_geometry.h`, `decode_backend.h`, `inference_backend.h`, `request_handle.h`, `runtime_request.h`, `token_budget_scheduler.h`, `stream_bridge.h`, `staging_layout.h`
- 共通 Executor 結合補助: `prefix_cache.h`, `presence_penalty.h`（`ScheduledRequest` / `device_batch_context.h` 依存のため `shelf_runtime` 所属）, `kv_pages.h`, `kv_tier_adapter.h`, `rope_profile.h`, `loop_gate.h`, `clef_types.h`, `cvec.h`, `exl3_dense_workspace.h`, `gdn_checkpoint.h`, `gdn_state_layout.h`, `ple_prefetch_worker.h`

---

## 2. `include/shelf/engine/` の純化

現状の `include/shelf/engine/`（6 本）と `src/shelf/engine/` の重複・モデル名漏れを解消する。

| 対象ファイル | 処置 | 詳細 |
| --- | --- | --- |
| `include/shelf/engine/inference_backend.h`<br>`src/shelf/engine/inference_backend.cpp` | **純化または統合** | 1. 重複している `create_inkling2_backend` / `create_mistral5_backend` を `engine/inference_backend.h` と `engine/inference_backend.cpp` から削除し、既存の正本 `include/shelf/models/backend_factory.h` へ一本化する。<br>2. `IInferenceBackend` 等の型は正本 `include/shelf/runtime/inference_backend.h` を直接参照させ、`create_standard_engine_backend` は `engine/compute_session.h` へ移して `engine/inference_backend.h` の同名重複を解消する。 |
| `include/shelf/engine/inkling2_generation.h`<br>`src/shelf/engine/inkling2_generation.cpp` | **削除し `apps/compute/` へ移管** | 呼び出し元は `src/apps/compute/inkling2_compute.cpp` のみであり、`models::create_inkling2_backend` を呼ぶだけの薄いラッパー。`src/apps/compute/inkling2_compute.cpp` へ直接記述し、`engine/` から具体モデル名ファイルを完全削除する。 |
| `compute_session.h`, `serve.h`, `speculation.h`, `mm_payload.h` | **維持** | `engine/` の本来責務（セッション・サービング制御・投機ランナー・マルチモーダルペイロード）として維持。 |

---

## 3. 実装小工程と連動更新ファイル

| 小工程 | 作業内容 | 完了状態 |
| --- | --- | --- |
| **PA-1** | `runtime/{execution,scheduling,state,selector}_types.h` の全呼び出し元を正本へ置換し、4 ファイルを削除 | `rg "shelf/runtime/(execution\|scheduling\|state\|selector)_types\.h"` が 0 件 |
| **PA-2** | `dflash2_*.{h,cpp}`・`spec_*` / `online_ngram` / `gdn_spec_history`・`parallel/` を各サブフォルダへ移動し、`cmake/targets.cmake` と全 include を更新 | `runtime/parallel/` が消滅し、`runtime/` 直下の `dflash2_*`・`spec_decode`・`spec_verify_options` が 0 件 |
| **PA-3** | `engine/inkling2_generation.{h,cpp}` を削除して `src/apps/compute/inkling2_compute.cpp` へ統合し、`engine/inference_backend.h` の重複宣言を撤去 | `include/shelf/engine/` と `src/shelf/engine/` に具体モデル名（`inkling2`, `mistral5`）が 0 件 |
| **PA-4** | `tests/unit/test_architecture_boundaries.cpp`・`tests/unit/architecture/source_scan.cpp` に再出現禁止ルールを追加し、文書同期 | 境界テスト・CPU 必須テスト・`SHELF_HY4_ONLY=ON` ビルドが全件 PASS |

### 同時更新が必要な主なファイル

- `cmake/targets.cmake`（`shelf_runtime`, `shelf_dflash2`, `shelf_engine` のソースパス）
- `cmake/tests.cmake`
- `src/apps/compute/inkling2_compute.cpp`
- `tests/unit/test_architecture_boundaries.cpp`（削除した旧転送ヘッダ 4 本と `engine/inkling2_generation.h`・`runtime/parallel/` の再出現を禁止）
- `docs/developer/architecture.md`

---

## 4. 検証手順

```bash
cmake --build build --parallel
cmake -S . -B build-hy4 -DSHELF_HY4_ONLY=ON && cmake --build build-hy4 --parallel
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
python3 tools/check_kernel_spills.py --build-dir build
git diff --check
```

- `test_architecture_boundaries` が PASS すること。
- `gdn_spec_history.hip` を移動したため、GPU 環境があれば `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build` で回帰がないことを確認する。
