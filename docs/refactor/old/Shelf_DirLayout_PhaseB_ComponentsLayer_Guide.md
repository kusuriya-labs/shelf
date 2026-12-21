# Shelf DirLayout Phase B — 第 3 層 `components/` の物理分離

上位方針: [Shelf_Directory_Architecture_Guide.md](Shelf_Directory_Architecture_Guide.md)
前提: [Phase A](Shelf_DirLayout_PhaseA_RuntimeEngine_Guide.md) 完了済みであること。

## 0. 目的とスコープ

ThinLib Gate 1〜8 で切り出した「縦切りモデルと共通ランタイムの双方から参照できる独立ライブラリ群」を、`runtime/`・`inference/` から物理分離して **`include/shelf/components/`・`src/shelf/components/`** へ集約する。

- **C++ namespace は変更しない**（既存の `shelf::runtime`, `shelf::inference::prefix`, `shelf::gpu_mcu` 等を維持し、ファイルパスと `#include` パスのみを正規化する）。
- `core/gpu/hip_graph_cache.h` と `weights/quant_tensor_io.h` は既に自然な層に配置されているため本 Phase では移動しない。
- `runtime/presence_penalty.{h,cpp}` は `ScheduledRequest` / `device_batch_context.h` に依存するため `runtime/` に留める。

---

## 1. 確定移管マッピング表（全対象）

| CMake ターゲット | 現状のパス | 移動先（`components/` 配下） |
| --- | --- | --- |
| `shelf_logit_processors` | `include/shelf/runtime/{logit_processor,logit_bias,ja_langmix_guard}.h`<br>`src/shelf/runtime/{logit_processor,logit_bias,ja_langmix_guard}.cpp`<br>`src/shelf/runtime/ja_langmix_tables.h` | `include/shelf/components/sampling/{logit_processor,logit_bias,ja_langmix_guard}.h`<br>`src/shelf/components/sampling/{logit_processor,logit_bias,ja_langmix_guard}.cpp`<br>`src/shelf/components/sampling/ja_langmix_tables.h` |
| `shelf_prefix_radix` | `include/shelf/inference/prefix/{paged_radix_pool,prefix_retention}.h`<br>`src/shelf/inference/prefix/{paged_radix_pool,prefix_retention}.cpp` | `include/shelf/components/prefix/{paged_radix_pool,prefix_retention}.h`<br>`src/shelf/components/prefix/{paged_radix_pool,prefix_retention}.cpp` |
| `shelf_tp_host` | `include/shelf/runtime/tp/{rank_worker_pool,abortable_barrier,pcie_topology}.h`<br>`src/shelf/runtime/tp/{rank_worker_pool,pcie_topology}.cpp` | `include/shelf/components/tp/{rank_worker_pool,abortable_barrier,pcie_topology}.h`<br>`src/shelf/components/tp/{rank_worker_pool,pcie_topology}.cpp` |
| `shelf_spec_budget`<br>`shelf_spec_coupling` | `include/shelf/runtime/{speculative_budget,spec_dyn_k,spec_stats,spec_sampling_coupling}.h`<br>`src/shelf/runtime/{speculative_budget,spec_dyn_k,spec_sampling_coupling}.cpp` | `include/shelf/components/spec/{speculative_budget,spec_dyn_k,spec_stats,spec_sampling_coupling}.h`<br>`src/shelf/components/spec/{speculative_budget,spec_dyn_k,spec_sampling_coupling}.cpp` |
| `shelf_gpu_mcu` | `include/shelf/runtime/gpu_mcu/**`<br>`src/shelf/runtime/gpu_mcu/**` | `include/shelf/components/gpu_mcu/**`<br>`src/shelf/components/gpu_mcu/**` |

注記:
- `include/shelf/runtime/tp/p2p_protocol_contract.h` は `formal/gpu_mcu/ShelfMcu/{Constants,P2pBarrierSafety}.lean` および `gpu_mcu/p2p/` から参照される純粋ヘッダ契約である。`shelf_gpu_mcu` の独立性を徹底するため、本 Phase で `include/shelf/components/tp/p2p_protocol_contract.h` へ同時移管する。
- `include/shelf/inference/prefix/prefix_kv_cache.h` は `PagedKVPool` 結合部であるため `inference/prefix/` に残す。

---

## 2. 同時更新が必須のハードコードパス・ツール・形式検証一覧

特に `gpu_mcu` は Lean 4 形式検証・マニフェスト生成・静的 HSACO 安全検査とパスで連動しているため、以下の全ファイルを必ず同時更新する。

| ファイル | 該当箇所・更新内容 |
| --- | --- |
| `cmake/targets.cmake` | `shelf_logit_processors`, `shelf_prefix_radix`, `shelf_tp_host`, `shelf_spec_budget`, `shelf_spec_coupling`, `shelf_gpu_mcu`, `shelf_qwen4` のソース・依存ヘッダパス |
| `cmake/gpu_mcu/substrate.cmake` | `src/shelf/runtime/gpu_mcu/`・`include/shelf/runtime/gpu_mcu/` への全パス参照を `components/gpu_mcu/` へ更新 |
| `cmake/tests.cmake` | 該当テストのソース・依存パス（あれば） |
| `formal/gpu_mcu/ShelfMcu/Codegen.lean` | L31 の出力先パス `"include/shelf/runtime/gpu_mcu/generated/verified_control_plane.h"` → `"include/shelf/components/gpu_mcu/generated/verified_control_plane.h"` |
| `formal/gpu_mcu/ShelfMcu/{AqlRingSafety,Constants,CuPartitionCoop,P2pBarrierSafety,PersistentFsmLifecycle,WraparoundArith}.lean` | ドキュメントコメント内の参照パスを `components/gpu_mcu/`・`components/tp/` へ同期 |
| `tools/generate_mcu_verification_manifest.py` | `HEADER_REL = Path("include/shelf/components/gpu_mcu/generated/verified_control_plane.h")` |
| `tests/unit/test_gpu_mcu_lean_verify.py` | `verified_control_plane.h`, `mcu_chain.h`, `micro_fsm.h`, `fsm_contract.h`, `cu_partition.h` の各パスを `include/shelf/components/gpu_mcu/...` へ更新 |
| `tests/unit/test_mcu_verification_manifest.py` | マニフェスト内パスの照合があれば同期（および必要ならマニフェスト再生成） |
| `scripts/check_mcu_hsaco_static_safety.py` | `COOP_ELF_SOURCES` の `"src/shelf/runtime/gpu_mcu/execution/micro_fsm.hip"` → `"src/shelf/components/gpu_mcu/execution/micro_fsm.hip"` |
| `tests/python/test_check_mcu_hsaco_static_safety.py` | `micro_fsm_run_once.h` の読み取りパスを更新 |
| `tests/unit/test_architecture_boundaries.cpp`<br>`tests/unit/architecture/source_scan.cpp` | 旧 `runtime/gpu_mcu` 検査を `components/gpu_mcu` へ更新し、**`include/shelf/components/`・`src/shelf/components/` 全体から `shelf/runtime/`・`shelf/inference/`・`shelf/engine/`・`shelf/models/` への include を一律禁止**するルールを追加 |
| `docs/developer/architecture.md`<br>`docs/mcu/architecture.md` | ディレクトリ表・構成記述を同期 |

---

## 3. 実装小工程

| 小工程 | 作業内容 | 完了状態 |
| --- | --- | --- |
| **PB-1** | `sampling/`, `prefix/`, `tp/`（`p2p_protocol_contract.h` 含む）, `spec/` を `components/` へ移管し、全 include と `cmake/targets.cmake` を更新 | CPU テストおよび `SHELF_HY4_ONLY=ON` ビルドが PASS |
| **PB-2** | `runtime/gpu_mcu/**` を `components/gpu_mcu/**` へ移管し、`cmake/gpu_mcu/substrate.cmake`・全 include・第 2 節の Lean/Python/検査スクリプトを同時更新 | `build/gpu_mcu_images.txt` のイメージ集合が移動前と一致し、Lean 4 検証・静的 HSACO 安全検査が PASS |
| **PB-3** | `test_architecture_boundaries.cpp` に第 3 層の一律禁止ルールを追加し、ドキュメントを同期 | 全 CPU 必須テスト・Python テスト・境界テストが PASS |

---

## 4. 検証手順

GPU-MCU および Lean 4 形式検証パスに触れるため、以下の事前防御ゲートをすべて通過させる。

```bash
cmake --build build --parallel
cmake -S . -B build-hy4 -DSHELF_HY4_ONLY=ON && cmake --build build-hy4 --parallel
python3 tools/check_kernel_spills.py --build-dir build
python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench
pytest -v tests/python/test_check_mcu_hsaco_static_safety.py
pytest -v tests/unit/test_mcu_verification_manifest.py
(cd formal/gpu_mcu && lake clean && lake build)
python3 tools/check_lean_hygiene.py --axioms --verbose
python3 tests/unit/test_gpu_mcu_lean_verify.py --require-lake
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
git diff --check
```

GPU 環境がある場合は `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build` で GPU 必須受入および GPU-MCU 協調カーネルテストの全件 PASS を確認する。
