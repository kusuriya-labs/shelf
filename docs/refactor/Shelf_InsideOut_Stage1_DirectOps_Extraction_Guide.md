# Inside-Out Stage 1 — 汎用カーネル発射・融合部品の脱 IR 化 & `DirectForward` 差し替え口導入

- 上位方針: [Shelf_InsideOut_IR_Retirement_Overview.md](Shelf_InsideOut_IR_Retirement_Overview.md)
- 監査メモ: [memo.md](memo.md)
- worktree: `<repo>/.worktrees/insideout-stage1`（ブランチ `insideout/stage1`）

---

## 1. 目的とスコープ

Stage 2〜4 で各モデルが明示的 C++ レイヤーループを書く際、**EXL3 Prefill（recon+dense WMMA）・層境界遅延回転融合・FP8/PTPC/MXFP4 プロデューサ融合・GDN/QK 融合・QSA 行タイル・GPU サンプリングを 1 つも取りこぼさず、かつ旧 `ProgramExecutor` と二重実装しない土台** を作る。

### 本 Stage でやること
1. `src/shelf/inference/execution/` の発射・融合ロジックから `PrimitiveNode` / `Program` / `DispatchRecord` への依存を剥がし、**型付き引数（ポインタ・ストライド・`WeightSlot` / `MatrixWeight`・`HostExecutionContext`・`hipStream_t`）を直接受け取る C++ 関数群** へ整理する。
2. 既存の `program_executor.hip` 内の `switch (op)` 側も、切り出した直接 C++ 関数を呼ぶ薄いラッパーへ寄せる（これにより Stage 1 完了時点で既存 413 テストにより新ヘルパー関数の正しさと性能が 100% 検証される）。
3. `Executor`（[executor.h](../../include/shelf/runtime/executor.h) / [executor.hip](../../src/shelf/runtime/executor.hip)）に **モデル直結の明示的 C++ 実行口（`DirectForwardHooks`）** と **A/B 比較用切替（旧グラフ vs 新 C++）** を導入する。

### 本 Stage でやらないこと
- まだどのモデルの `lower_to_primitives` も削除しない。
- `ComputeSession` / `ServeController` / `PrefixCache` / `MtpDrafter` / `DFlash2` / `shelf-bench` の挙動を変更しない。

---

## 2. 脱 IR 化する発射・融合部品の一覧（`src/shelf/inference/execution/` 全 20,413 行の仕分け）

| カテゴリ | 対象ファイル（現在行数） | 処置（Stage 1） | 確保すべき最適化・契約（[memo.md](memo.md) 第 10〜12 節） |
| --- | --- | --- | --- |
| **そのまま再利用（IR 非依存）** | `gemm_lt.hip` (266), `cpu_moe.cpp` (331), `drafter_linear.hip` (309), `decode_perf_stats.cpp` (166), `weight_slot_validation.cpp` (249), `physical_launch.hip` (246), `selectors/*` (900) | そのまま維持（必要に応じ `WeightSlot` / 直接引数版オーバーロードを追加） | `kOptimizedMaxRows = 8192`, `validate_host_weight_slot`, `CpuMoe` の `swiglu_limit`・`hipEventSynchronize` |
| **EXL3 / 層境界 / 最終段融合（最重要）** | `launch_boundary.hip` (152), `launch_boundary_fast.hip` (126), `launch_final_rotate.hip` (116), `fixedcost_lucebox.hip` (256), `launch_attn.hip` (281) | `DispatchRecord` 依存を剥がし、直接 C++ 関数（`launch_boundary_residual_norm`, `launch_final_gather_norm_rotate`, `launch_gdn_norm_gate`, `launch_gdn_qk_norm` 等）を公開 | `BoundaryDeferred` の split-K `yprime` 還元 + `svh` + Residual + RMSNorm + `suh` 量子化、`final_gather_norm_rotate` の `reset_ctl` ゼロ化 |
| **線形・量子化・融合** | `optimized_dispatch.hip` (4,023), `fp8_ptpc_dispatch.hip` (114), `exl3_dispatch_decision.h` | 線形実行（BF16 / FP8 Block128 / FP8 PTPC / MXFP4 / EXL3 `mul24` Direct & Prefill recon+dense WMMA / `Int8W32`）およびプロデューサ融合（RMSNorm→FP8/MXFP4、SwiGLU→FP8/MXFP4、weightless QK Norm + RoPE）を直接関数化 | `exl3_mul24_use_dense`, `exl3_prefill_rb32`, `exl3_prefill_swiglu`, `Int8ActivationWorkspaceLayout`, `launch_weightless_qk_norm_rope_d128_bf16` |
| **基本演算・Attention・サンプリング** | `embedding_dispatch.hip` (193), `elementwise_dispatch.hip` (735), `l2_normalize_dispatch.hip` (119), `rope_dispatch.hip` (211), `kv_append_dispatch.hip` (297), `paged_attention_dispatch.hip` (1,447), `sampling_dispatch.hip` (334) | `HostExecutionContext` + 直接バッファ引数を取る関数を分離し、既存ディスパッチャはそれを呼ぶ形にする | `sliding_window`, `rotg4` KV append/attention, GPU Presence ビットセット・`logit_bias`・`ja_langmix_guard`・`token_bitmask`・分割 Top-K GPU サンプリング |
| **モデル固有ディスパッチャ** | `gdn_conv_dispatch.hip` (403), `gdn_recurrence_dispatch.hip` (392), `looped_qwen_dispatch.hip` (295), `moe_dispatch.hip` (3,585), `hyper_connection_dispatch.hip` (1,286), `qsa_dispatch.hip` (1,024), `ple_dispatch.hip` (269) | 核となる発射関数（`qsa_multi_window_dense_row_tile`、MoE ルーティング＋グループ GEMM＋`ExpertCache` / `CpuMoe` 分岐、HC mix/apply/inject、PLE gate/conv/dot 等）を直接引数関数として公開 | `qsa_mask_policy.h` の行タイル分割、`ExpertCache` `slot_map` / `route_freq`、`CpuMoe` doorbell、GDN/QSA/PLE の spec 履歴記録 |
| **Stage 5 で削除する IR 制御本体** | `program_executor.hip` (2,261) | Stage 1 では上記直接関数への薄い呼び出しへ整理し、Stage 5 で削除 | TP セグメントグラフ (`TpSegmentGraphCache`) の汎用ヘルパーのみ救出 |

---

## 3. `Executor` 内側の `DirectForwardHooks` 契約設計

[executor.h](../../include/shelf/runtime/executor.h) の `ExecutorConfig` に、既存の `CustomDecodeHooks` と並べて（または統合拡張して）以下の直接実行口を追加する:

```cpp
struct DirectForwardPlanSpec {
    std::size_t workspace_bytes = 0u;
    bool needs_exl3_workspace = false;
    bool needs_qsa_workspace = false;
    bool uses_gdn_state = false;
    bool uses_qsa_state = false;
    bool uses_ple_conv_state = false;
    std::uint32_t head_screen_weight_slot = UINT32_MAX;
    std::uint32_t num_layers = 0u;
};

using DirectForwardFn = Status (*)(
    void* model_state,
    execution::HostExecutionContext& ctx,
    hipStream_t stream);

using DirectTpForwardFn = Status (*)(
    void* model_state,
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    runtime::TpBarrierHook* tp_barrier,
    int tp_rank);

using DirectForwardDestroyFn = void (*)(void*) noexcept;
```

### `launch_program_run()`（`executor.hip:512-636`）での動作順序
1. 既存の高速経路（`whole_program_dispatch` / `tp_whole_program_dispatch`：Megakernel / GPU-MCU）はそのまま最優先で維持する。
2. それが `false`（Prefill や非対象バッチ）のとき:
   - `executor.config.direct_forward.run != nullptr` かつ A/B 比較用の強制グラフモードでない場合、**`direct_forward.run(state, ctx, stream)`（TP 時は `run_tp`）を実行**する。
   - 未設定ファミリー、または A/B 比較のオラクル実行時のみ既存の `execute_program_range` / `execute_program_tp_ranges` へフォールバックする。
3. **重要**: `DirectForward` は `ctx` がすでに保持している以下すべてをそのまま受け取るため、周辺エンジンを 1 行も変えずに全機能を自動で継承できる:
   - `PagedKVPool`（BF16 / FP8 / RotG4 + FarLRU + ColdPageCodec）
   - `GdnStatePool` / `QsaKeyStatePool` / `PleConvStatePool` + 投機履歴（`GdnSpecHistory` / QSA / PLE）
   - `execution_workspace`（固定アドレス＝HIP Graph 互換）
   - `presence_bitsets` / `graph_token_bitmask_staging` / `dflash_target_hidden` / `cvec_device` / `loop_think_state` / `head_screen_codes` / `cpu_moe` / `moe_aux` / `after_batch`（`ExpertCache`）

### `plan_executor()` の段階的脱 `ProgramSet` 準備
- Stage 2〜4 の移行中は、A/B 比較のために `lowered.graph` が渡されたときは従来どおり `program_set` も構築可能とし、移行完了ファミリーは `DirectForwardPlanSpec` のみで `plan_executor` が完結できる（`lowered.graph` 空でも動く）分岐を Stage 1 で用意する。

---

## 4. 実装順序と検証コマンド

1. `include/shelf/inference/execution/direct/`（または既存ヘッダ内 `direct_*` 関数群）に IR 非依存の発射・融合 API を整理し、既存ディスパッチャから呼ぶようリファクタ。
2. `ExecutorConfig::DirectForwardHooks` と `plan_executor` の `DirectForwardPlanSpec` 分岐を追加。
3. 最小の単体 CPU テストで `DirectForwardHooks` のライフサイクル（move / destroy / fallback 順序）と `DirectForwardPlanSpec` ワークスペース計算を検証。
4. 全ゲート実行:

```bash
ROCM_ROOT="/home/zen/.venv/lib/python3.12/site-packages/_rocm_sdk_devel"
export PATH="${ROCM_ROOT}/lib/llvm/bin:$PATH"
export SHELF_MODEL_DIR_QWEN4_35B="/mnt/nvme0n1/models/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8-4bpw"

cmake --build build --parallel
cmake --build build-hy4 --parallel
python3 tools/check_kernel_spills.py --build-dir build
python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench
pytest tests/python
CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build --no-build
git diff --check
```
