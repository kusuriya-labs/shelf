# Shelf ArchRefactor Step 1 — 死んだ地層の撤去と `kernels/` 逆依存の切断（設計書兼手順書）

- 上位方針: [Shelf_Directory_Architecture_Guide.md](Shelf_Directory_Architecture_Guide.md) / [shelf.html](shelf.html)
- 前提: **DirLayout Phase D（`e90f9ccf`）完了済み**であること
- 対象ブランチ / 作業形態: `refactor_engine` から `<repo>/.worktrees/arch-step1` を作成して作業する

---

## 0. 目的・スコープ・非目標

### 目的
DirLayout Phase D（`e90f9ccf`）によってモデル固有 Megakernel の `models/<family>/kernels/` への帰属と `kernels/arch/` 分離は完了した。しかし、**バイナリ依存グラフ（CMake リンク）と `#include` 方向の逆転**、および**本番未接続の死んだ抽象層・共通層へのモデル固有リーク**が依然として残っている。

Step 1 では以下 3 点を達成し、後続 Step 2〜5 が安全に進行できる「純粋な下位層 DAG」を確立する。

1. **本番未接続の死んだ地層を撤去する**:
   - `load_model_weights()` / `LoadedModelWeights`（`model_weights_factory.{h,cpp}` 内の dead path）
   - `create_mtp_spec_drafter()`（`runtime/mtp/mtp_spec_drafter.{h,cpp}`）
   - 本番未接続の `IInferenceBackend` ファクトリ群（`create_standard_engine_backend`, `create_hy4_backend`, `create_mistral5_backend`）※ `inkling2` のみ Step 4 統合まで維持
2. **`kernels/` 層から上位層（`runtime/`・`inference/`・`components/` 実装ライブラリ）への逆リンク・逆 include を切断する**:
   - `shelf_kernels_optimized -> shelf_runtime, shelf_inference_state` の公開リンクを撤去し、`shelf_kernels_*` を下位層（`shelf_core`, `shelf_gpu`, `shelf_kernels_types`, ヘッダオンリー ABI）のみに依存させる
3. **共通層に残留したモデル固有コード・ABI を所有モデル（`models/qwen4/`）へ移管する**:
   - `include/shelf/components/gpu_mcu/workers/moe_exl3_abi.h`（869 行）のうち Qwen4 固有定義（`hyper_connection` / `ple` / `qsa` / `gdn` 関連）
   - `include/shelf/runtime/ple_prefetch_worker.h`（180 行）
   - `include/shelf/runtime/clef_types.h`（41 行）
   - `src/shelf/inference/execution/mcu_moe_dispatch.hip`（3,809 行）

### 非目標（Step 1 でやらないこと）
- Phase D で完了済みの Megakernel 移管や `kernels/arch/` 分離の再移動
- Lean 4 形式検証のダイジェスト対象パス（`include/shelf/components/gpu_mcu/infrastructure/mcu_chain.h`、`include/shelf/components/tp/p2p_protocol_contract.h`、`formal/gpu_mcu/`）の物理移動（`lake` 未導入環境でのダイジェスト破損を防ぐため、ファイル移動ではなくヘッダオンリー INTERFACE ターゲット化で依存方向を解決する）
- `models/common/qwen_backbone`・`qwen_hybrid` の解体（Step 2）
- 不透明状態アリーナ基盤の整備（Step 3）
- `IModelRunner` によるサーブ統合（Step 4）
- 38 命令 `PrimitiveGraph` の退役（Step 5）
- ホットパスカーネルの演算ロジック変更（性能・レジスタ・スピル・数値決定性は完全不変）

---

## 1. 現状の正確な実態（`e90f9ccf` 時点）

### 1-1. 本番未接続の死んだ抽象層

| 対象 | ファイル | 現状の参照実態 | 処置方針 |
| --- | --- | --- | --- |
| `load_model_weights` / `LoadedModelWeights` / `model_family` | `include/shelf/models/model_weights_factory.h`<br>`src/shelf/models/model_weights_factory.cpp` | 本番呼び出し **0 件**（`test_plamo3_load_real.hip`, `test_plamo3_policy.cpp` のみ） | **削除**。同ファイル内の本番利用中シンボル（`ModelArchitecture`, `FfnKind`, `CheckpointContract`, `ModelClassification`, `ModelFamily`, `classify_model_dir`, `probe_model_dir`, `family_of`）を `model_classification.{h,cpp}` へ純粋抽出する |
| `create_mtp_spec_drafter` | `include/shelf/runtime/mtp/mtp_spec_drafter.h`<br>`src/shelf/runtime/mtp/mtp_spec_drafter.cpp` | 本番呼び出し **0 件**（`test_spec_coordinator.cpp`, `test_spec_drafter.cpp` のみ） | **削除**。単体テストは本番稼働するドラフタまたは最小モックへ切替 |
| `IInferenceBackend` 未使用ファクトリ | `src/shelf/engine/inference_backend.cpp` (`create_standard_engine_backend`)<br>`src/shelf/models/hy4_flash/backend.cpp` (`create_hy4_backend`)<br>`src/shelf/models/mistral5/backend.cpp` (`create_mistral5_backend`) | 本番呼び出し **0 件**（`test_hy4_backend.cpp` のみ。`inkling2_compute.cpp` のみ `create_inkling2_backend` を使用） | `create_standard_engine_backend`, `create_hy4_backend`, `create_mistral5_backend` と `StandardEngineBackend` / `Hy4Backend` / `Mistral5BackendImpl` の `IInferenceBackend` ラッパーを撤去（`inkling2` と `IInferenceBackend` 本体は Step 4 で `IModelRunner` へ統合廃止） |

### 1-2. `kernels/` 層の逆リンクと逆 `#include`

`cmake/targets.cmake` の現状リンク:
- `shelf_kernels_optimized -> PUBLIC shelf_exl3_prefill shelf_head_screen shelf_gpu shelf_runtime shelf_inference_state shelf_kernels_fused`
- `shelf_kernels_fused -> PUBLIC shelf_core shelf_gpu shelf_cpu_moe_doorbell`
- `shelf_kernels_correctness -> PUBLIC shelf_gpu shelf_runtime shelf_inference_state`（テスト検証用ターゲット）

`include/shelf/kernels/`・`src/shelf/kernels/` から上位層を `#include` している具体原因は、以下の **5 種類のデータ構造（POD / 定数 / ABI）** である:

| 上位層の被参照ヘッダ | 参照元カーネル（抜粋） | 解決方針 |
| --- | --- | --- |
| `shelf/runtime/batch/device_batch_context.h` | `kernels/arch/{gdn/conv1d,gdn/recurrence,looped_qwen,ple/ple_conv,qsa/qsa}.h`, `kernels/fused/{fp8,mxfp4}_activation_producer.h`, `kernels/optimized/{output_gather,sampling,sampling_common,stochastic_sampling}.h` | **`include/shelf/kernels/types/device_batch_context.h`** へ純粋 POD 定義を降格し、`runtime/` から参照する正方向へ反転 |
| `shelf/runtime/program/device_program.h`<br>`shelf/runtime/graph/{grouped_row_shape,value_type}.h` | `kernels/optimized/{sampling_common.h,embedding.hip}`, `kernels/fused/moe/{router.h,router.hip,persistent_m1.hip}`, `kernels/dflash2/candidate_selector.hip` | 参照される純粋 POD（`GroupedRowShape`, `ValueType`, カーネル引数用の軽量ビュー/定数）を **`include/shelf/kernels/types/`** へ分離 |
| `shelf/inference/state/{gdn_state,rotg4_far_lru}.h`<br>`shelf/kernels/model_dispatch_state.h` | `kernels/arch/gdn/recurrence.h`, `kernels/fused/{kv_append_rotg4.h,detail/rotg4_far_lru_device.h}`, `kernels/model_dispatch_state.h`（`paged_kv_pool.h` 等 5 本を参照） | 1. デバイス側 POD 定義（`GdnState`, `RotG4FarLruTableView`）を `include/shelf/kernels/types/` へ降格<br>2. `include/shelf/kernels/model_dispatch_state.h` は状態プール束ね構造体でありカーネルではないため **`include/shelf/inference/execution/model_dispatch_state.h`** へ移管 |
| `shelf/runtime/presence_penalty.h`<br>`shelf/components/sampling/logit_bias.h` | `kernels/optimized/sampling.h` | `sampling.h` が参照するデバイス引数 POD（`PresenceRow`, `LogitBiasDeviceView` 相当）を `include/shelf/kernels/types/sampling_types.h` へ抽出 |
| `shelf/components/gpu_mcu/infrastructure/mcu_chain.h`<br>`shelf/components/tp/p2p_protocol_contract.h`<br>`shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h`<br>`shelf/components/gpu_mcu/workers/moe_exl3_abi.h` | `src/shelf/kernels/arch/*`, `src/shelf/kernels/fused/{bf16_linear_pair,exl3/grouped,moe/combine,moe/router}.hip`, `src/shelf/kernels/optimized/linear/head_screen.hip` | 1. `mcu_chain.h`, `p2p_protocol_contract.h`, `in_wgp_sampling_engine.h` は **Lean 4 ダイジェスト保護のため物理移動せず**、ヘッダオンリー INTERFACE ターゲット `shelf_gpu_mcu_abi` として公開し、カーネル群が `shelf_gpu_mcu` 実装ライブラリへ逆リンクしない構成にする<br>2. `moe_exl3_abi.h` は「汎用 MoE Router/Combine ABI」と「Qwen4 固有 ABI」に厳密分割する（1-3 節） |

### 1-3. 共通層へのモデル固有リーク

| ファイル（行数） | 現状の問題と実コード上の参照関係 | 移管先・解消方針 |
| --- | --- | --- |
| `include/shelf/components/gpu_mcu/workers/moe_exl3_abi.h` (869 LOC) | 汎用 MoE Router/Combine ABI（`McuMoeDecodePlanArgs`, `McuMoeCombineVec8Args` — `micro_fsm_run_once.h`, `micro_fsm_in_wgp_router.h`, `kernels/fused/moe/{router,combine}.hip` が直接参照）と、Qwen4 固有 ABI（`hyper_connection.h`, `ple_gather.h`, `qsa_key_cache.h`, `gdn/*.h`, `qsa.h` の include と各引数構造体・シンボル定数）が混在 | 1. **汎用 MoE Worker ABI のみ** `include/shelf/components/gpu_mcu/workers/moe_worker_abi.h` へ残す（`micro_fsm_*` と `kernels/fused/moe/{router,combine}.hip` の依存を完全に維持）<br>2. **Qwen4 固有 ABI と `kernels/arch/*` include** をすべて `include/shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h` へ移管し、`moe_exl3_abi.h` を削除 |
| `include/shelf/runtime/ple_prefetch_worker.h` (180 LOC) | Qwen4 PLE 専用のホスト非同期プリフェッチワーカーが `runtime/` に直置きされ `continuous_batcher.h` / `serve.hip` / `mtp_drafter.cpp` が直接 include | 実体を `include/shelf/models/qwen4/model/ple_prefetch_worker.h` へ移管。共通ランタイム側はモデル非依存の `ITokenPrefetcher`（または opaque コールバック構造体 `TokenPrefetchHook`）のみを受け取る形へ反転 |
| `include/shelf/runtime/clef_types.h` (41 LOC) | Qwen4 Clef 補助ヘッド固有の型が `runtime/` に存在し `compute_session.h` / `stdio_request_parse.h` / `models/clef_head.h` から参照 | 実体を `include/shelf/models/qwen4/clef/clef_types.h` へ移管。`compute_session.h` の CLEF 接続口は `models/clef_head.h` のモデル境界経由へ集約し、`runtime/` から `clef_types.h` を完全削除 |
| `src/shelf/inference/execution/mcu_moe_dispatch.hip` (3,809 LOC)<br>`include/shelf/inference/execution/mcu_moe_dispatch.h` | Qwen4 向け GPU-MCU MoE 発射器が汎用 `inference/execution` に存在し、`optimized_dispatch.hip` / `moe_dispatch.hip` / `qwen4/model/{megakernel_dispatch,mcu_batch_decode}.hip` から参照 | `src/shelf/models/qwen4/model/mcu_moe_dispatch.hip`・`include/shelf/models/qwen4/model/mcu_moe_dispatch.h` へ移管し、`shelf_qwen4` ターゲット所属へ変更。`inference/execution` からは関数ポインタフック（`CustomDecodeHooks` と同型のモデル登録コールバック）経由で呼び出し、直接 include を切断 |

---

## 2. 設計仕様

### 2-1. `kernels/types/` 純粋 POD 層の契約
- 配置: `include/shelf/kernels/types/`（ヘッダオンリー、`shelf_kernels_types` INTERFACE ターゲット）
- 許可依存: `<cstdint>`, `<cstddef>`, `<hip/hip_runtime.h>`, `shelf/core/` のみ
- 禁止依存: `shelf/runtime/`, `shelf/inference/`, `shelf/models/`, `shelf/engine/`, `shelf/components/`（例外なし）
- すべての構造体は `trivially_copyable`（`static_assert(std::is_trivially_copyable_v<T>)`）とし、ホスト/デバイス ABI を 100% 維持する

### 2-2. `shelf_kernels_*` CMake DAG 契約（目標状態）

```text
shelf_core, shelf_gpu, shelf_kernels_types, shelf_gpu_mcu_abi (INTERFACE)
    ├── shelf_kernels_fused        (汎用融合プリミティブ: EXL3, MoE, PagedKV, RotG4 等)
    ├── shelf_kernels_optimized    (汎用基本プリミティブ: Linear, RMSNorm, RoPE, Sampling 等)
    └── shelf_kernels_arch         (Phase D で分離した GDN/QSA/PLE/HC/LoopedQwen/MTP を独立ターゲット化)
```

- `shelf_kernels_optimized` の `target_link_libraries` から `shelf_runtime` と `shelf_inference_state` を **完全削除**する。
- `shelf_mistral5_model`・`shelf_hy4_model` が `shelf_kernels_optimized` をリンクしても、`shelf_runtime`・`shelf_inference_state`・`shelf_kernels_arch` が推移的に引き込まれないことを `target_graph.cpp` で静的検証する。
- `shelf_kernels_arch` は `shelf_inference_execution`・`shelf_qwen4`・`shelf_qwen35`（および必要なテスト）のみがリンクする（`shelf_mistral5_model`, `shelf_hy4_model` はリンクしない。なお `plamo3`・`hunyuan_dense` は独立ターゲットではなく `shelf_models` に含まれるため、`plamo3/`・`hunyuan_dense/` のソースから `shelf/kernels/arch/` を include しないことを `source_scan.cpp` で検証する）。

### 2-3. `model_classification.{h,cpp}` の純粋化
- `include/shelf/models/model_weights_factory.h` から `LoadedModelWeights`, `model_family()`, `load_model_weights()`, および 5 モデル分の `model_weights.h` include を削除する。
- `ModelArchitecture`, `FfnKind`, `CheckpointContract`, `ModelClassification`, `ModelFamily`, `family_of()`, `classify_model_dir()`, `probe_model_dir()` を **`include/shelf/models/model_classification.h`** / **`src/shelf/models/model_classification.cpp`** へ分離し、`model_weights_factory.{h,cpp}` を削除する。

---

## 3. ファイル単位の移管・変更・削除マッピング表

### 3-1. 削除対象（Dead Layers）

| 操作 | 対象ファイル / シンボル | 備考 |
| --- | --- | --- |
| 削除 | `include/shelf/models/model_weights_factory.h`<br>`src/shelf/models/model_weights_factory.cpp` | 分類関数のみ `model_classification.{h,cpp}` へ抽出後、削除 |
| 削除 | `include/shelf/runtime/mtp/mtp_spec_drafter.h`<br>`src/shelf/runtime/mtp/mtp_spec_drafter.cpp` | `cmake/targets.cmake` から登録削除 |
| 削除 | `src/shelf/engine/inference_backend.cpp` (`StandardEngineBackend`, `create_standard_engine_backend`)<br>`include/shelf/engine/compute_session.h` の宣言 | 本番呼び出し 0 件 |
| 削除 | `include/shelf/models/hy4_flash/backend.h` (`create_hy4_backend`)<br>`src/shelf/models/hy4_flash/backend.cpp` (`Hy4Backend`) | `hy4_compute.cpp` は `hy4_flash/generate.{h,hip}` を直接呼んでおり未使用。`test_hy4_backend.cpp` は `hy4` 実エンジン検証へ整理 |
| 修正 | `include/shelf/models/mistral5/backend.h`<br>`src/shelf/models/mistral5/backend.cpp`<br>`include/shelf/models/backend_factory.h` | `Mistral5BackendImpl` の `IInferenceBackend` 継承と `create_mistral5_backend()` 宣言を削除（内部実装は Step 4 の `IModelRunner` 統合まで維持） |

### 3-2. 下位降格・移管対象（`kernels` 逆依存切断 & 共通層リーク回収）

| 現パス | 新パス | 備考 |
| --- | --- | --- |
| `include/shelf/runtime/batch/device_batch_context.h` | `include/shelf/kernels/types/device_batch_context.h` | `runtime/` からは新パスを直接 include |
| `include/shelf/runtime/graph/value_type.h`<br>`include/shelf/runtime/graph/grouped_row_shape.h` | `include/shelf/kernels/types/value_type.h`<br>`include/shelf/kernels/types/grouped_row_shape.h` | 純粋 enum / POD のみ |
| `include/shelf/inference/state/gdn_state.h` | `include/shelf/kernels/types/gdn_state.h` | デバイスレイアウト POD |
| `include/shelf/inference/state/rotg4_far_lru.h`（デバイスビュー部） | `include/shelf/kernels/types/rotg4_far_lru_view.h` | ホスト LRU 管理部のみ `inference/state/rotg4_far_lru.h` に残置 |
| `include/shelf/runtime/presence_penalty.h`・`logit_bias.h` のデバイス引数 POD | `include/shelf/kernels/types/sampling_types.h` | `kernels/optimized/sampling.h` から上位層 include を除去 |
| `include/shelf/kernels/model_dispatch_state.h` | `include/shelf/inference/execution/model_dispatch_state.h` | カーネルではなく状態プール束ねヘッダ |
| `include/shelf/components/gpu_mcu/workers/moe_exl3_abi.h` | 汎用部 → `include/shelf/components/gpu_mcu/workers/moe_worker_abi.h`<br>Qwen4 固有部 → `include/shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h` | 汎用 MoE Router/Combine ABI は `components/gpu_mcu/` に維持し、Qwen4 固有 struct と `kernels/arch/*` include を分離して旧ファイル削除 |
| `include/shelf/runtime/ple_prefetch_worker.h` | `include/shelf/models/qwen4/model/ple_prefetch_worker.h` | 共通ランタイムは `ITokenPrefetcher`（コールバックフック）のみ参照 |
| `include/shelf/runtime/clef_types.h` | `include/shelf/models/qwen4/clef/clef_types.h` | `runtime/` から完全削除 |
| `include/shelf/inference/execution/mcu_moe_dispatch.h`<br>`src/shelf/inference/execution/mcu_moe_dispatch.hip` | `include/shelf/models/qwen4/model/mcu_moe_dispatch.h`<br>`src/shelf/models/qwen4/model/mcu_moe_dispatch.hip` | `cmake/targets.cmake` で `shelf_inference_execution` → `shelf_qwen4` へ移管 |

---

## 4. 同時更新が必須のツール・境界テスト・文書一覧

| ファイル | 更新内容 |
| --- | --- |
| `cmake/targets.cmake` | 1. `shelf_kernels_types`（INTERFACE）・`shelf_gpu_mcu_abi`（INTERFACE）・`shelf_kernels_arch` 新設<br>2. `shelf_kernels_optimized` の `target_link_libraries` から `shelf_runtime`・`shelf_inference_state` を削除<br>3. `mcu_moe_dispatch.hip` を `shelf_inference_execution` から `shelf_qwen4` へ移管<br>4. `mtp_spec_drafter.cpp`・`model_weights_factory.cpp`・`inference_backend.cpp`・`hy4_flash/backend.cpp` を削除し `model_classification.cpp` を登録 |
| `cmake/gpu_mcu/substrate.cmake` | `moe_exl3_abi.h` 参照を `moe_worker_abi.h` へ更新（Qwen4 側 HSACO 埋め込みは `cmake/targets.cmake` で `mcu_qwen4_abi.h` を明示指定） |
| `cmake/tests.cmake` | `test_plamo3_load_real.hip`, `test_plamo3_policy.cpp`, `test_spec_coordinator.cpp`, `test_spec_drafter.cpp`, `test_hy4_backend.cpp`, `test_ple_batch_gather.cpp` の参照・リンク更新 |
| `tests/unit/test_architecture_boundaries.cpp`<br>`tests/unit/architecture/source_scan.cpp` | 以下の静的禁止ルールを追加:<br>1. `include/shelf/kernels/{types,optimized,fused,arch}`・`src/shelf/kernels/{optimized,fused,arch}` から `shelf/runtime/`, `shelf/inference/`, `shelf/engine/` への `#include` 禁止<br>2. `include/shelf/runtime/`・`src/shelf/runtime/` から `ple_prefetch_worker`, `clef_types` の参照禁止<br>3. `include/shelf/components/gpu_mcu/` から `kernels/arch/`, `hyper_connection`, `qsa`, `ple` への参照禁止<br>4. `src/shelf/models/{plamo3,hunyuan_dense}` から `shelf/kernels/arch/` への `#include` 禁止 |
| `tests/unit/architecture/target_graph.cpp` | `forbidden_edges` に以下を追加:<br>- `{"shelf_kernels_optimized", "shelf_runtime"}`, `{"shelf_kernels_optimized", "shelf_inference_state"}`<br>- `{"shelf_kernels_fused", "shelf_runtime"}`, `{"shelf_kernels_fused", "shelf_inference_state"}`<br>- `{"shelf_kernels_arch", "shelf_runtime"}`, `{"shelf_kernels_arch", "shelf_inference_state"}`<br>- `{"shelf_mistral5_model", "shelf_kernels_arch"}`, `{"shelf_hy4_model", "shelf_kernels_arch"}` |
| `tools/check_kernel_spills.py`<br>`scripts/check_mcu_hsaco_static_safety.py` | 移管した `mcu_moe_dispatch.hip`・`mcu_qwen4_abi.h` のパス・キー参照を同期。増分ビルド時は `build/CMakeFiles/` 内の旧 `.hip.o` を掃除してから `test_kernel_spill_contract` を実行する |
| `docs/developer/architecture.md`<br>`docs/mcu/architecture.md` | 下位 `kernels/types/` 層・`shelf_kernels_arch`・Qwen4 固有 MCU ABI の所有境界を同期 |

---

## 5. 実装小工程と検証手順

| 小工程 | 作業内容 | 完了状態（Gate） |
| --- | --- | --- |
| **S1-1** | `model_classification.{h,cpp}` 分離＋`load_model_weights` / `mtp_spec_drafter` / 未使用 `IInferenceBackend` 3 系統の削除＋関連テスト更新 | 全ビルド・CPU 必須テスト PASS。dead factory への参照が `rg` で 0 件 |
| **S1-2** | `include/shelf/kernels/types/` 切り出し＋`model_dispatch_state.h` の `inference/execution/` 移管＋`shelf_gpu_mcu_abi`・`shelf_kernels_arch` 独立ターゲット化＋`shelf_kernels_optimized` から `shelf_runtime` / `shelf_inference_state` リンク削除 | `shelf_kernels_{optimized,fused,arch}` の上位層 include が 0 件、`SHELF_HY4_ONLY=ON` ビルド含む全ビルド PASS |
| **S1-3** | `moe_exl3_abi.h` を汎用 `moe_worker_abi.h` と Qwen4 `mcu_qwen4_abi.h` へ分割＋`ple_prefetch_worker.h` / `clef_types.h` / `mcu_moe_dispatch.hip` の `models/qwen4/` 移管 | `build/gpu_mcu_images.txt` のエントリ集合が変更前と完全一致、HSACO 静的検査・スピル検査・Lean 静的検査 PASS |
| **S1-4** | `test_architecture_boundaries.cpp`・`source_scan.cpp`・`target_graph.cpp` 強化＋ドキュメント同期 | 境界テスト・全 CPU 必須テスト・Python テスト・`git diff --check` が全件 PASS |

### 検証コマンド
```bash
export PATH="/home/zen/.venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/llvm/bin:$PATH"
cmake --build build --parallel
cmake -S . -B build-hy4 -G Ninja -DSHELF_HY4_ONLY=ON \
  -DCMAKE_CXX_COMPILER=/home/zen/.venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/home/zen/.venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/llvm/bin/clang++ \
  && cmake --build build-hy4 --parallel
python3 tools/check_kernel_spills.py --build-dir build
python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench
python3 tests/unit/test_gpu_mcu_lean_verify.py
pytest -v tests/python/test_check_mcu_hsaco_static_safety.py
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
git diff --check
```

GPU 環境がある場合は `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build` を実行し、Qwen4 / PLaMo3 / HunyuanDense / Mistral5 / HY4 の全受入テスト PASS と性能・数値決定性の維持を確認する。
