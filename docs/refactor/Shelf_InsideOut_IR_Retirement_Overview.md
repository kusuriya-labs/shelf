# Shelf Inside-Out IR 退役計画 — 上位方針・全体ロードマップ

- 関連監査メモ: [memo.md](memo.md)
- 旧手順書アーカイブ: [old/](old/)
- 起点コミット: `main` = `c12ebb28`（ThinLib Gate 1〜8 + DirLayout Phase A〜D + ArchRefactor Step 1〜3 + 413/413 必須受入 PASS 済み）

---

## 1. 旧 Step 4〜5 の 2 つの敗因（なぜ設計を切り替えるか）

旧 `refactor_engine` の Step 4〜5（S5-4 の一括退役）が大量の機能欠落・118 テスト削除・CPU サンプリング退行を引き起こした根本原因は、次の 2 点の掛け算にある。

### 敗因 ①：融合で層境界が一致しないのに、モデルの組み方・実行単位を抽象化した
RDNA4 上の本番高速パスは、**「1 層」や「1 演算」という論理抽象を意図的にまたいで融合する**ことで性能を出している。
- EXL3-INT8（`mul24`）の層境界遅延回転融合（`BoundaryDeferred` / `launch_boundary`：前段 split-K 還元 + `svh` 出力回転 + Residual Add + 次段 RMSNorm + `suh` 入力回転量子化）
- `final_gather_norm_rotate`（Output Gather + Final RMSNorm + `suh` 回転量子化 + `reset_ctl` 初期化の 1 カーネル融合）
- FP8 / MXFP4 のプロデューサ量子化融合、GDN `gdn_norm_gate` / `gdn_qk_norm`、weightless QK Norm + RoPE 融合
- モデル固有 Megakernel（`qwen4_35b` / `qwen4_flashnext` / `plamo3` / `hunyuan_dense`）と GPU-MCU の最大 8 ラウンド自律バースト

これらを「38 命令の汎用グラフ IR（`PrimitiveGraph`）」に押し込めるとモデル専用命令と融合パスが際限なく膨張し、逆に「1 ステップ 1 関数の `IModelRunner::forward_step` / `draft_propose`」へ無理に丸めると融合・自律バースト・状態履歴リプレイが表現できず性能・機能が崩れる。

### 敗因 ②：「グラフ IR の退役」と「完成済み周辺エンジンの全面作り直し」を混ぜた
本来撤去したかったのは **38 命令のグラフ IR 層（`runtime/graph/`, `runtime/program/`, `program_executor.hip` の `switch (PrimitiveKind)` 群）だけ** である。
にもかかわらず旧 Step 4〜5 では、すでに本番で鍛え抜かれた周辺エンジン一式まで同時に捨てて `IModelRunner` + `BatchScheduler` の外側にゼロから書き直そうとした:
- `ComputeSession`（1,994 行）・`ServeController`（3,978 行）・`SpeculationRunner`（858 行）
- `MemoryPlan`（2 段階の空き VRAM 自動 KV 配分 + `create_borrowed` + `arena->rewind`）
- `PrefixCache` / `KvTierAdapter` / `RotG4 FarLru` / `ColdPageCodec`
- `MtpDrafter` の 5 大機構（独立 FP8 KV + window/sink、`MtpDraftShared`、`MtpSnapshotCache` + 遅延 warmup、TP 分散 MTP、`AsyncVerifyProfile`）
- `DFlash2`（`DFlash2TpProposal`, `DFlash2SessionPool`, `DFlash2TargetSnapshot`, Structured draft mask）
- `ExpertCache`（Hot/Cold 動的スワップ + `PcieBudget` + `after_batch`）・`CpuMoe` + `cpu_doorbell`
- `SharedNgramCache`・`SequenceMirrors`・CVec・PLE 共有 FD・Vision（mRoPE）・CLEF・`shelf-bench` 全サブコマンド・413 本の必須受入テスト

---

## 2. Inside-Out 方針（新アプローチの鉄則）

1. **モデルの組み方・層またぎ融合は抽象化しない**
   - 各 `models/<family>/` が明示的な C++ レイヤーループで好きなように層境界融合・Megakernel・GPU-MCU を直書きする。
   - 共有するのは「IR 非依存の純粋なカーネル発射・融合ヘルパー関数」だけとする。
2. **完成済みの周辺エンジンは 1 行も捨てない**
   - `ComputeSession`・`ServeController`・`MemoryPlan`・`PrefixCache`・`MtpDrafter`・`DFlash2`・`ExpertCache`・`CpuMoe`・`shelf-bench`・413 本の必須受入テストはそのまま維持する。
3. **差し替え点は `Executor` の一番内側 1 箇所だけ**
   - [executor.hip](../../src/shelf/runtime/executor.hip) の `launch_program_run()`（L512-L636）は、全モデルの `execute_program_range` / `execute_program_tp_ranges` 呼び出しの唯一の本流であり、すでに `ExecutorConfig::CustomDecodeHooks::whole_program_dispatch` / `tp_whole_program_dispatch` が存在する。
   - ここにモデル直結の明示的 C++ 実行口（`DirectForwardFn` / `DirectTpForwardFn`）を追加し、**1 ファミリーずつ同一 `Executor`・同一重み・同一 KV プール上で旧グラフ vs 新 C++ の A/B 比較（出力一致・KLD・PP/TG 速度）を通してから旧 `lower_to_primitives` を削除する**。
4. **すべての Stage 完了時点で `main` 品質（413/413 PASS・性能無劣化）を維持する**
   - どの Stage で止めても本番サービング・ベンチ・全テストが 100% 動く状態を崩さない。

---

## 3. 全体ロードマップ（Stage 1〜5）

```mermaid
flowchart LR
    S1["Stage 1<br/>発射・融合部品の脱 IR 化<br/>& DirectForward 口導入"]
    S2["Stage 2<br/>Dense 3 ファミリー移行<br/>(hunyuan / plamo3 / muse)"]
    S3["Stage 3<br/>Qwen3.5 本体 + MTP 移行<br/>(実モデル A/B 検証)"]
    S4["Stage 4<br/>Qwen4 本体 + MTP 移行<br/>(moe / exp / 実モデル A/B)"]
    S5["Stage 5<br/>PrimitiveGraph / Program 退役<br/>& 重複プロトタイプ整理"]
    S1 --> S2 --> S3 --> S4 --> S5
```

| Stage | 手順書 | 主対象 | 削除・純化の成果 |
| --- | --- | --- | --- |
| **Stage 1** | [Shelf_InsideOut_Stage1_DirectOps_Extraction_Guide.md](Shelf_InsideOut_Stage1_DirectOps_Extraction_Guide.md) | `inference/execution/` の汎用・融合カーネル発射部品を `Program` 非依存の直接 C++ API へ抽出＋`Executor` に `DirectForwardFn` と A/B 比較スイッチを追加 | `ProgramExecutor` と新 C++ 実行が同一の発射・融合実装を共有（二重実装ゼロ） |
| **Stage 2** | [Shelf_InsideOut_Stage2_Dense3_DirectForward_Guide.md](Shelf_InsideOut_Stage2_Dense3_DirectForward_Guide.md) | `hunyuan_dense`・`plamo3`・`muse_glimmer` の直接 C++ `forward` 実装＋Megakernel 前後の `execute_program_range` 借用解消 | 3 ファミリーの `lower_to_primitives.{h,cpp}`（計 683 行）を削除 |
| **Stage 3** | [Shelf_InsideOut_Stage3_Qwen35_DirectForward_Guide.md](Shelf_InsideOut_Stage3_Qwen35_DirectForward_Guide.md) | `qwen35`（GDN + GatedAttention + Looped + DFlash2 taps + MTP ドラフター + TP）の直接 C++ 移行＋`Qwen3.5-4B` / `Qwen3.8-27B` 実モデル A/B 検証 | `qwen35` の `*_lowering.{h,cpp}`（計 1,786 行）を削除 |
| **Stage 4** | [Shelf_InsideOut_Stage4_Qwen4_DirectForward_Guide.md](Shelf_InsideOut_Stage4_Qwen4_DirectForward_Guide.md) | `qwen4`（`qwen4_moe` → `qwen4_exp` → MTP ドラフター）の段階移行＋`Qwen4-35B-A3B` 実モデル全経路 A/B 検証（既存 Megakernel・GPU-MCU 維持） | `qwen4` の `*_lowering.{h,cpp}`（計 2,530 行）を削除 |
| **Stage 5** | [Shelf_InsideOut_Stage5_IR_Retirement_Cleanup_Guide.md](Shelf_InsideOut_Stage5_IR_Retirement_Cleanup_Guide.md) | `runtime/graph/`・`runtime/program/`・`program_executor.hip`・`switch(PrimitiveKind)` 群の退役＋未接続 S5 プロトタイプ整理＋`docs/developer/` 同期 | 約 20,000 行超のグラフ IR 層を無劣化撤去、最終境界テスト固定 |

---

## 4. 全 Stage 共通の完了ゲート（妥協禁止）

各 Stage は独立した worktree（`<repo>/.worktrees/insideout-stage<N>`）で作業し、以下をすべて満たしてから `main` へマージする。

1. **ビルド（新規警告 0）**: 通常 Release および `-DSHELF_HY4_ONLY=ON` の両方でビルド成功。
2. **静的安全性・レジスタ契約**:
   - `python3 tools/check_kernel_spills.py --build-dir build`（スピル 0）
   - `python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall`（Waterfall 0）
   - `python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build` および `--binary build/shelf-bench`
3. **全自動テスト（SKIP 0・FAIL 0）**:
   - `ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure`
   - `pytest tests/python`
   - `SHELF_MODEL_DIR_QWEN4_35B=/mnt/nvme0n1/models/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8-4bpw CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build`（**413 / 413 PASS**）
4. **A/B 数値一致・性能無劣化（Stage 2〜4）**:
   - 旧グラフ実行と新 C++ 実行で greedy token 100% 一致・logits `max_abs_diff < 1e-4`（または量子化非決定境界内で KLD 劣化 0）・PP / TG / Verify スループット退行なし。
   - 性能変更を伴った場合は [docs/developer/default_policies.md](../developer/default_policies.md) の再評価要否を明記する。
5. **規約・衛生**: コード内コメント 0 件、public ヘッダは `<shelf/...>` プレフィックス、`git diff --check` クリーン。
