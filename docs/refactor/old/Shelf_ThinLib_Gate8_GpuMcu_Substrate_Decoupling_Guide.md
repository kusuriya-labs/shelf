# Shelf ThinLib Gate 8 — GPU-MCU 実行基板とモデル固有 Worker HSACO・ABI の分離

上位方針: [Shelf_ThinLibrary_Architecture_Principles.md](Shelf_ThinLibrary_Architecture_Principles.md)

## 0. 実行前の前提と禁止事項

- [AGENTS.md](../../AGENTS.md)、[docs/developer/architecture.md](../developer/architecture.md)、[docs/mcu/architecture.md](../mcu/architecture.md)、[docs/developer/gpu_mcu_formal_verification.md](../developer/gpu_mcu_formal_verification.md)、[docs/developer/workflow.md](../developer/workflow.md) を確認し、`<repo>/.worktrees/` に専用 worktree を作成して作業する。
- コード内にコメントを書かない。
- 本 Gate の目的は、GPU-MCU の **モデル非依存なハードウェア実行基板（AQL・Doorbell・連鎖起動・CU/WGP 分割・常駐 FSM・Lean 4 検証済み制御プレーン・In-WGP 汎用制御部品）** から、現在混入している **Qwen4 固有の Worker HSACO 埋め込み・シンボル名・ABI・ロールバック定義** をモデル層（`shelf_qwen4`）へ分離することである。
- GPU-MCU の利用は **オプトイン原則** を守る。HIP Graph で十分な縦切りモデル（`mistral5`・`hy4_flash`・`inkling2`）へ GPU-MCU を強制導入しない。
- 本 Gate では既存の Qwen4 GPU-MCU 経路（`mcu_batch_decode`・`mcu_batch_mtp`・`mcu_mtp_verify`・`mcu_tp_p2p`・共有／隔離 WGP 自動切替・Tree M13 等）の性能・数値決定性・安全性契約（`spill=0`, `Waterfall=0`, Lean 4 証明、常駐 CTA 収容判定）を 1 ミリも劣化させない。

| 本 Gate で行う | 本 Gate で行わない |
|---|---|
| `substrate.cmake` / `worker_image.cpp` から Qwen4 固有 HSACO を `shelf_qwen4` 側へ移管 | 全モデル共通の単一 Megakernel / 汎用 FSM フレームワーク化 |
| `batch_mtp_abi.h`・`multi_req_batch_abi.h` 内の Qwen4 専用シンボル名・GDN/QSA/PLE 構造体の分離 | `mistral5` / `hy4_flash` / `inkling2` への新規 GPU-MCU 経路実装 |
| `in_wgp_sampling_engine.h` からの Qwen 固有参照除去（DRY / Presence / JSON DFA / Shadow N-gram の汎用化） | AQL 公開プロトコル・Doorbell・Lean 4 制御プレーン契約（`verified_control_plane.h`）の仕様変更 |
| `micro_fsm_in_wgp_router.h`・`moe_exl3_abi.h` のモデル固有前提の整理と境界テスト追加 | GPU-MCU の既定有効化ポリシー変更 |

---

## 1. 現状の棚卸し（3 層の混在状況）

GPU-MCU は実態として次の 3 層で構成されているが、現在は第 3 層の一部が第 1 層（`shelf_gpu_mcu`）に混入している。

| 層 | 現状の配置 | 混入・課題 |
|---|---|---|
| **第 1 層: 純粋実行基板** | `src/shelf/runtime/gpu_mcu/infrastructure/{aql,cu_partition,worker_runtime,worker_probe,wall_clock}.*`, `execution/{persistent_session,micro_fsm}.hip`, `p2p/{p2p_ring_setup,p2p_allreduce_mcu}.hip`, `mcu_policy.cpp`, `formal/gpu_mcu/` | 基板本体は既にモデル非依存だが、`worker_image.cpp` が Qwen4 系 `.inc` を直接 include しアクセサを公開しているため、`shelf_gpu_mcu` が Qwen4 固有 HSACO のビルドに結合している |
| **第 2 層: In-WGP 汎用制御部品** | [in_wgp_presence_penalty.h](../../include/shelf/runtime/gpu_mcu/sampling/in_wgp_presence_penalty.h), [in_wgp_dry.h](../../include/shelf/runtime/gpu_mcu/sampling/in_wgp_dry.h), [in_wgp_json_dfa.h](../../include/shelf/runtime/gpu_mcu/sampling/in_wgp_json_dfa.h), [shadow_ngram.h](../../include/shelf/runtime/gpu_mcu/execution/shadow_ngram.h)＋汎用 HSACO（`head_screen`, `moe_router`, `exl3_grouped`, `moe_combine`, `bf16_linear_pair`, `mtp_batch_ops`） | `in_wgp_sampling_engine.h` 内に約 45 箇所の Qwen 系参照が混在し、他モデルから DRY / JSON DFA / Shadow N-gram を単独利用しづらい |
| **第 3 層: Qwen4 固有 Worker HSACO・ABI** | [cmake/gpu_mcu/substrate.cmake](../../cmake/gpu_mcu/substrate.cmake#L111-L229)（`qwen4_verify`, `qwen4_batch_decode`, `qwen4_batch_decode_m16`, `qwen4_mtp_draft`, `gdn_*`, `qsa_*`, `ple_gather`, `hyper_connection`）、[batch_mtp_abi.h](../../include/shelf/runtime/gpu_mcu/execution/batch_mtp_abi.h)、[multi_req_batch_abi.h](../../include/shelf/runtime/gpu_mcu/execution/multi_req_batch_abi.h)、[micro_fsm_in_wgp_router.h](../../src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_in_wgp_router.h)、[moe_exl3_abi.h](../../include/shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h) | `qwen4_batch_mtp_draft` のみ [cmake/targets.cmake](../../cmake/targets.cmake#L633-L645) で `shelf_qwen4` 側へ正しく埋め込まれているが、残りの Qwen4 系 HSACO と ABI が `shelf_gpu_mcu` 側に残存している |

---

## 2. 目標設計

### 2.1 HSACO 所有権の正規化（`qwen4_batch_mtp_draft` 方式へ統一）

`cmake/gpu_mcu/substrate.cmake` の `shelf_embed_gpu_mcu_worker_hsaco(name source owner ...)` マクロとグローバルリスト `SHELF_MCU_IMAGES`（`gpu_mcu_images.txt` → `check_mcu_hsaco_static_safety.py` による全イメージ自動検査）の仕組みはそのまま維持し、**`owner`（埋め込み先ターゲット）だけを責務どおりに分離**する。

- **`shelf_gpu_mcu` が所有する HSACO（モデル非依存のみ）**:
  - `probe_worker`、`micro_fsm`、`p2p_allreduce_mcu`
  - 汎用プリミティブ Worker（`moe_router`, `exl3_grouped`, `moe_combine`, `bf16_linear_pair`, `head_screen`, `mtp_batch_ops` — 複数モデルから共通利用できる演算のみ）
- **`shelf_qwen4`（または `shelf_qwen_backbone`）が所有する HSACO**:
  - `qwen4_verify`、`qwen4_batch_decode`、`qwen4_batch_decode_m16`、`qwen4_mtp_draft`、`qwen4_batch_mtp_draft`
  - `gdn_conv1d`、`gdn_recurrence`、`qsa_key_cache`、`qsa_select`、`qsa_sparse`、`ple_gather`、`hyper_connection`
  - これらを返すアクセサ（`GpuMcuWorkerImage` 返却関数）は `src/shelf/models/qwen4/model/mcu_worker_images.cpp`（または `models/common/qwen_backbone/`）へ移し、`shelf_gpu_mcu` の `worker_image.cpp` から Qwen 系 `.inc` を全削除する。

重要: `shelf_embed_gpu_mcu_worker_hsaco` は引き続き `SHELF_MCU_IMAGES` へ自動登録されるため、移管後も `scripts/check_mcu_hsaco_static_safety.py --build-dir build` および `--binary` の静的検査対象から 1 つも漏れない。

### 2.2 ABI と In-WGP デバイス部品の分離

1. **モデル固有 ABI の移管**:
   - `batch_mtp_abi.h` と `multi_req_batch_abi.h` を次の 2 層に分割する:
     - `runtime/gpu_mcu/execution/`: モデル非依存の汎用スロット・完了通知・サンプル部分和・チェーン構造体のみ。
     - `models/qwen4/model/`（例: `qwen4_mcu_batch_mtp_abi.h` / `qwen4_mcu_multireq_abi.h`）: `shelf_gpu_mcu_qwen4_35b_*` シンボル定数、GDN / QSA / PLE のロールバック引数構造体、`qwen4_35b/megakernel.h` への include。
2. **In-WGP 制御部品のクリーン化**:
   - `in_wgp_presence_penalty.h`・`in_wgp_dry.h`・`in_wgp_json_dfa.h`・`shadow_ngram.h` は既にモデル非依存の設計を維持し、`in_wgp_sampling_engine.h` から Qwen4 固有の定数・型参照を取り除いて、任意の縦切りモデルのデバイスコードから `#include` できる純粋ヘッダライブラリとする。
3. **`micro_fsm` と `moe_exl3_abi.h` の段階的分離**:
   - `micro_fsm` コア（epoch 待ち・AQL 展開・Doorbell・WaitChain・watchdog・completion）は Lean 4 形式検証契約（`formal/gpu_mcu/`）と密結合しているため、**形式検証対象の構造体・定数（`verified_control_plane.h`）は変更しない**。
   - `micro_fsm_in_wgp_router.h` や `moe_exl3_abi.h` に残る Qwen 固有のシンボル名・ハードコード形状は、モデル側から渡される定数／パラメータ（または `models/qwen4/` 側バインディング）へ徐々に外出しする。

### 2.3 `SHELF_HY4_ONLY`・縦切りモデルからの利用経路

- `shelf_gpu_mcu` が Qwen4 固有 HSACO を持たなくなることで、将来 `mistral5` や `hy4_flash` で GPU-MCU を実験・採用したくなった場合も、`shelf_qwen4` を引きずらずに `target_link_libraries(<model> PUBLIC shelf_gpu_mcu)` と `shelf_embed_gpu_mcu_worker_hsaco(<model_worker> ... <model>)` だけでオプトイン接続できるようになる。
- なお、`shelf_gpu_mcu` は `hsa-runtime64` に依存するため、`SHELF_HY4_ONLY=ON` のデフォルトビルド要件を不要に重くしないよう、未利用モデルから無条件リンクはしない。

---

## 3. 実装手順（小工程）

| 小工程 | 作業内容 | ビルド可能な完了状態 |
|---|---|---|
| **G8-A** | `runtime/gpu_mcu/` 内の全モデル固有参照（HSACO・ABI・テスト）の棚卸し | `worker_image.cpp`・`substrate.cmake`・各 ABI ヘッダの呼び出し元一覧が確定 |
| **G8-B** | Qwen4 固有 HSACO 埋め込みと `GpuMcuWorkerImage` アクセサを `shelf_qwen4` 側へ移管 | `shelf_gpu_mcu` から `qwen4_*` / `gdn_*` / `qsa_*` / `ple_*` / `hyper_connection` の `.inc` が消え、`gpu_mcu_images.txt` に全イメージが引き続き列挙される |
| **G8-C** | `batch_mtp_abi.h` / `multi_req_batch_abi.h` の Qwen4 専用定義を `models/qwen4/` 側へ分離 | `include/shelf/runtime/gpu_mcu/` から `qwen4_35b` ヘッダ include とシンボル定数が消える |
| **G8-D** | `in_wgp_sampling_engine.h`（および `moe_exl3_abi.h` / `micro_fsm_in_wgp_router.h` の参照）のモデル非依存化 | DRY / Presence / JSON DFA / Shadow N-gram が Qwen4 非依存で単独コンパイル・テスト可能 |
| **G8-E** | `test_architecture_boundaries.cpp` の検査強化・静的 HSACO 安全検査・文書同期 | 境界テスト・静的検査・Lean 4・GPU 回帰がすべて PASS |

### G8-A: 事前調査

以下を実行し、`shelf_gpu_mcu` 側のモデル固有参照と `gpu_mcu_*_image()` の全呼び出し元を列挙する。

```bash
rg -n 'gpu_mcu_.*_image\(' include/shelf src/shelf tests
rg -ni 'qwen|qsa|gdn|ple_|hyper_connection' include/shelf/runtime/gpu_mcu src/shelf/runtime/gpu_mcu cmake/gpu_mcu
```

### G8-B: HSACO 移管時の注意点

1. `cmake/gpu_mcu/substrate.cmake` 内の `if("${CMAKE_SOURCE_DIR}/src/shelf/kernels/fused/qwen4_35b/detail/common_device.h" IN_LIST ARGN)` のようなモデル固有の暗黙依存追記をやめ、各 `shelf_embed_gpu_mcu_worker_hsaco(...)` 呼び出し側（`shelf_qwen4` 定義箇所）で明示的に依存ヘッダを渡す。
2. `shelf_qwen4` 側へ移管した HSACO が、`shelf-bench`・`shelf-compute`・単体 GPU テストのいずれからも欠落せずリンクされることを確認する。
3. 移管前後で `build/gpu_mcu_images.txt` のエントリ集合が完全一致することを確認し、静的検査漏れを防ぐ。

### G8-C / G8-D: デバイスコード・ABI 変更時の厳守事項

- 構造体サイズ・アライメント・オフセット（特に kernarg の 384 B 上限および 416 B 以上の `McuChainRec` 契約）を変更しない。必要に応じて `static_assert(sizeof(...))` で固定する。
- `micro_fsm.hip` の `-Os` ビルドオプションおよび VGPR / 静的 LDS 使用量を悪化させない（共有 WGP 0 の収容容量 `gpu_mcu_compute_shared_wgp_capacity` が低下しないこと）。

### G8-E: 境界テストの強化

`tests/unit/test_architecture_boundaries.cpp` に以下を追加する:
- `include/shelf/runtime/gpu_mcu`・`src/shelf/runtime/gpu_mcu`・`cmake/gpu_mcu` に `qwen4`・`qwen4_35b`・`shelf/kernels/fused/qwen4`・`mistral5`・`hy4_flash` が存在しないことの静的検査。
- [docs/developer/architecture.md](../developer/architecture.md) と [docs/mcu/architecture.md](../mcu/architecture.md) のソース構成・HSACO 所有者記述を現行実装に同期する。

---

## 4. 検証手順・受入条件

GPU-MCU・協調カーネルに触れるため、[docs/developer/workflow.md](../developer/workflow.md) の **完全 CPU 事前防御ゲート** を GPU テストより前にすべて通過させること。

### 必須 CPU 事前防御ゲート（GPU テスト 1 本目の前に全件通過）

```bash
cmake --build build --parallel
python3 tools/check_kernel_spills.py --build-dir build
python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench
pytest -v tests/python/test_check_mcu_hsaco_static_safety.py
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
```

確認すべき主な既存 CPU テスト:
- `test_gpu_mcu_fsm_fault_injection_cpu`
- `test_gpu_mcu_bounds_fuzz_cpu`
- `test_gpu_mcu_policy_cpu`
- `test_gpu_mcu_batch_mtp_cpu`
- `test_gpu_mcu_multireq_cpu`
- `test_gpu_mcu_in_wgp_sampling_cpu`
- `test_gpu_mcu_chain_contract`
- `test_gpu_mcu_verified_control_plane`
- `test_architecture_boundaries`
- `pytest tests/unit/test_mcu_verification_manifest.py`

Lean 4 形式検証（`formal/gpu_mcu/` または `verified_control_plane.h` に触れた場合は必須）:

```bash
(cd formal/gpu_mcu && lake clean && lake build)
python3 tools/check_lean_hygiene.py --axioms --verbose
python3 tests/unit/test_gpu_mcu_lean_verify.py --require-lake
```

サニタイザー・単体ビルド確認:
- ホスト側 CPU テスト（`test_gpu_mcu_batch_mtp_cpu`, `test_gpu_mcu_policy_cpu`, `test_gpu_mcu_in_wgp_sampling_cpu`）を ASan + UBSan で実行。
- `-DSHELF_HY4_ONLY=ON` ビルドが影響を受けないことを確認する。

### GPU 回帰検証（R9700 GPU 環境がある場合）

- `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build`
- 協調カーネルテスト（`RESOURCE_LOCK qwen4_megakernel` 対象を含む `test_gpu_mcu_shared_wgp_gpu`, `test_gpu_mcu_batch_mtp_gpu`, `test_gpu_mcu_multireq_gpu`, `test_gpu_mcu_in_wgp_sampling_gpu`, `test_gpu_mcu_p2p_barrier_gpu`, `test_qwen4_35b_mcu_mtp_gdn_rollback_gpu`, `test_qwen4_35b_mcu_tree_m13_gpu`, `test_serve_c1_mcu_mtp_bridge_gpu`）が全件 PASS し、共有／隔離 WGP の常駐 CTA 数・性能（tok/s）・出力 ID に退行がないことを確認する。
- マルチ GPU テスト（`test_gpu_mcu_p2p_tp2_qwen4_gpu` 等）が環境制約で実行できない場合は「未検証」と明記する。
