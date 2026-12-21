# Inside-Out Stage 5 — `PrimitiveGraph` / `Program` / `ProgramExecutor` 完全退役 & 最終クリーンアップ

- 上位方針: [Shelf_InsideOut_IR_Retirement_Overview.md](Shelf_InsideOut_IR_Retirement_Overview.md)
- 前提: **Stage 2・Stage 3・Stage 4 がすべて完了し、全 5 ファミリー＋MTP ドラフターが `DirectForward` へ移行済み**であること
- worktree: `<repo>/.worktrees/insideout-stage5`（ブランチ `insideout/stage5`）

---

## 1. 目的とスコープ

全モデルの参照がゼロになった 38 命令グラフ IR 層を一括削除し、あわせて Stage 1 時点で残存していた未接続プロトタイプコード・境界テスト・開発者ドキュメント・リポジトリ衛生項目を最終状態へ確定させる。

### 絶対に削除しない本番資産（Stage 1〜4 で無傷維持したもの）
- `ComputeSession` / `ServeController` / `SpeculationRunner`
- `MemoryPlan` / `PrefixCache` / `KvTierAdapter` / `RotG4 FarLru` / `ColdPageCodec`
- `MtpDrafter`（window/sink・`MtpDraftShared`・`MtpSnapshotCache`・TP MTP） / `DFlash2` / `OnlineNgram` + `SharedNgramCache`
- `ExpertCache` / `CpuMoe` / `SequenceMirrors` / `StreamSignal` / `CVec` / Vision / CLEF
- `shelf-bench` 全サブコマンド（`tg`, `pp`, `batch`, `quality`, `suite`, `kv_tier`, `multi_turn`, 単体カーネルベンチ）
- `models/qwen4/kernels/qwen4_35b/`・`qwen4_flashnext/`・GPU-MCU 基盤・縦切りモデル（`hy4_flash`, `mistral5`, `inkling2`）

---

## 2. 削除・移管・整理マッピング表

| 対象 | 処置 | 備考 |
| --- | --- | --- |
| `{include,src}/shelf/runtime/graph/*` | **全削除** | `PrimitiveGraph`, `PrimitiveNode`, `LoweredPrimitives`, `ShapeSpec` |
| `{include,src}/shelf/runtime/program/{program,program_pass,device_program,kernel_id,workspace_layout,activation_workspace_layout}.*` | **全削除** | 再利用する純粋 POD（`Int8ActivationWorkspaceLayout`, `qsa_mask_policy.h`, `linear_quant_contract.h`, `moe_plan_scratch.h`）のみ `kernels/` または `models/common/` へ移管 |
| `{include,src}/shelf/inference/execution/program_executor.{h,hip}` および IR `DispatchRecord` 専用ラッパー | **全削除** | Stage 1 で脱 IR 化した直接カーネル発射・融合関数群のみ残す |
| `Executor::program_set` / `build_program_set` / `LoweredPrimitives` 参照（`executor.h`, `executor.hip`） | **削除** | `DirectForwardHooks` + `DirectForwardPlanSpec` のみの単純構造へ純化 |
| `{include,src}/shelf/kernels/arch/{ple,hyper_connection,qsa,mtp}/*` | **`models/qwen4/kernels/` へ移管** | 旧 `inference/execution/` の `switch(PrimitiveKind)` 消滅後なので境界違反ゼロで移管可能（`gdn`, `looped_qwen` のみ複数ファミリー共有のため `kernels/arch/` に残置） |
| `tests/unit/test_program_*.cpp`, `tests/unit/test_*_lowering*.{cpp,hip}`, `tests/unit/test_moe_program_execute.hip`, `tests/unit/test_hyper_apply_rmsnorm_program.hip`, `tests/unit/test_qsa_decode_prep_program.hip` | **削除** | グラフ IR 専用テストのみ削除（本番カーネル・Megakernel・MCU・Prefix・DFlash2・TP テストは **全件維持**） |
| 未接続の旧 Step 4〜S5-3 重複プロトタイプ（使われない `models/{hunyuan_dense,plamo3,muse_glimmer,qwen35,qwen4}/runner.{h,hip}`, `legacy_graph_model_runner.{h,hip}` 等） | **採否を確定して整理** | `inkling2`（`BatchScheduler` 経由で本番利用中）および `hy4_flash` / `mistral5` で利用中の `P2pRingGroup` / `OpaqueStatePool` 等は残し、本番未到達の死んだ重複ラッパーは `AGENTS.md`（production 到達不能な placeholder を作らない）に従い削除 |
| `docs/refactor/`（作業ガイド・`old/`・`shelf.html`・`memo.md`） | **衛生ルール準拠処理** | `AGENTS.md` の `docs lifecycle` に従い、作業完了後は `docs/refactor/` を削除し、残すべき R&D 判断記録のみ `docs/research/` の規約に沿って配置 |

---

## 3. 同時更新が必須のツール・境界テスト・文書

1. **`cmake/targets.cmake` / `cmake/tests.cmake`**:
   - `runtime/graph/`・`runtime/program/`・`program_executor.hip` のソース定義を削除。
   - `shelf_kernels_arch` を `gdn`・`looped_qwen` のみに縮小。
2. **`tools/check_kernel_spills.py` / `scripts/check_mcu_hsaco_static_safety.py`**:
   - `kernels/arch/{ple,hyper_connection,qsa,mtp}` → `models/qwen4/kernels/` 移管に伴うパスキーを更新（クリーンビルドで旧 `.hip.o` を残さない）。
3. **`tests/unit/test_architecture_boundaries.cpp` / `tests/unit/architecture/{source_scan,target_graph}.cpp`**:
   - 以下を最終不変条件として静的ロック:
     - `include/shelf/runtime/graph`, `include/shelf/runtime/program`, `program_executor.hip` が存在しないこと
     - `include/shelf/kernels/arch/` 配下に `ple`, `qsa`, `hyper_connection`, `mtp` が存在しないこと
     - `runtime/`・`inference/` が `shelf/models/` へ逆依存しないこと
     - 全 `models/<family>/` が相互にリンクしない完全並列 DAG であること
4. **`docs/developer/*.md` / `docs/mcu/architecture.md` / `AGENTS.md`**:
   - 現行アーキテクチャ（明示的 C++ `DirectForward` + 薄い共通 `components/` + 既存本番 `Executor` / `ServeController`）のみを現在形で記載（完了した Stage 履歴は書かない）。

---

## 4. 最終完了ゲート

```bash
ROCM_ROOT="/home/zen/.venv/lib/python3.12/site-packages/_rocm_sdk_devel"
export PATH="${ROCM_ROOT}/lib/llvm/bin:$PATH"
export SHELF_MODEL_DIR_QWEN4_35B="/mnt/nvme0n1/models/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8-4bpw"

# 1. クリーンビルド（通常 + HY4_ONLY）
rm -rf build build-hy4
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="${ROCM_ROOT}/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER="${ROCM_ROOT}/lib/llvm/bin/clang++" \
  -DSHELF_ROCM_ROOT="${ROCM_ROOT}" -DCMAKE_PREFIX_PATH="${ROCM_ROOT}/lib/cmake" \
  && cmake --build build --parallel
cmake -S . -B build-hy4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHELF_HY4_ONLY=ON \
  -DCMAKE_CXX_COMPILER="${ROCM_ROOT}/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER="${ROCM_ROOT}/lib/llvm/bin/clang++" \
  -DSHELF_ROCM_ROOT="${ROCM_ROOT}" -DCMAKE_PREFIX_PATH="${ROCM_ROOT}/lib/cmake" \
  && cmake --build build-hy4 --parallel

# 2. 静的安全性・スピル・Waterfall
python3 tools/check_kernel_spills.py --build-dir build
python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench

# 3. 全テスト（CPU + Python + 全 GPU 必須受入 + サーバー回帰）
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build --no-build
python3 tests/server/run_server_regression.py --all
git diff --check
```

- 上記全項目が新規警告 0・FAIL 0・SKIP 0 で PASS し、主要モデル（`Qwen4-35B-A3B`, `Qwen3.8-27B` 等）の PP / TG / Verify / KLD / VRAM が `c12ebb28` 基準と同等以上であること、および [docs/developer/default_policies.md](../developer/default_policies.md) の再評価要否を最終レポートへ明記して完了とする。
