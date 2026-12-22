# Inside-Out IR 退役（Stage 1〜5）採否記録

## 背景

38 命令の `PrimitiveGraph` / `Program` / `ProgramExecutor` IR 層を廃止し、全モデルファミリーを明示的な C++ `DirectForwardHooks` へ直接移行しつつ、本番の `Executor` / `ComputeSession` / `ServeController` / `SpeculationRunner` / KV Tier / Prefix Cache / `MtpDrafter` / `DFlash2` / `OnlineNgram` / `ExpertCache` / `CpuMoe` / GPU-MCU / TP / `shelf-bench` を無傷で維持した。

## 採否判断

- **EXP-IR-RETIRE-01 — ACCEPT**: 層単位の抽象化（`runner.h` 全面差し替え）ではなく、内側のディスパッチ層から `DirectOps` / `DirectForwardHooks` を抽出し、ファミリー単位（`hunyuan_dense`, `plamo3`, `muse_glimmer` → `qwen35` → `qwen4/{moe,exp}` + MTP）で段階移行し、最後に IR 層を一括削除する Inside-Out 方針を採用した。
- **EXP-ARCH-MOVE-01 — REJECT（見送り）**: `kernels/arch/{ple,hyper_connection,qsa,mtp}` の `models/qwen4/kernels/` への移管は、現時点では `inference/execution/{ple,hyper_connection,qsa}_dispatch.{h,hip}`・`runtime/mtp/mtp_drafter.cpp`・`runtime/dflash2/dflash2_spec_decoder.cpp`・`components/gpu_mcu/execution/micro_fsm.hip`・`kernels/arch/mcu_arch_abi.h` が参照しており、`runtime/`・`inference/`・`components/` → `models/` の逆依存ゼロ境界（`test_architecture_boundaries`）に違反するため見送った。

## 実施結果

- Stage 5a（`f9ef210b`）: Megakernel / MCU の旧 `Program` マッチャーを削除（-2,727 行）。
- Stage 5b（`4bad1da4`）: 未接続の旧重複 `runner.{h,hip}` プロトタイプと S5 パリティテストを削除（-8,140 行）。
- Stage 5c（`8bd4e894`）: `runtime/graph/`・`runtime/program/`・`program_executor.{h,hip}`・`models/common/emitter.h`・`staging_layout.h`・IR 専用 `try_launch_*` ラッパーおよび IR 専用テストを削除し、非 IR POD を `runtime/execution/`・`inference/execution/execution_context.{h,hip}` へ移管（+744 / -29,307 行）。
- `test_architecture_boundaries` で旧 IR パスの非存在を静的ロックした。
