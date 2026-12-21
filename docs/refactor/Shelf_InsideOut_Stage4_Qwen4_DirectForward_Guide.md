# Inside-Out Stage 4 — `qwen4`（`qwen4_moe` / `qwen4_exp` / MTP ドラフター）直接 C++ 移行

- 上位方針: [Shelf_InsideOut_IR_Retirement_Overview.md](Shelf_InsideOut_IR_Retirement_Overview.md)
- 前提: **Stage 3 完了・`main` マージ済み**
- worktree: `<repo>/.worktrees/insideout-stage4`（ブランチ `insideout/stage4`）

---

## 1. 目的とスコープ

最大規模・最主要ターゲットである `qwen4` ファミリー（`Qwen4-35B-A3B`・`Qwen3.8-Flash-Next`）の非 Megakernel 経路（主に Prefill・一部 Verify・フォールバック・MTP ドラフター）から `PrimitiveGraph` / `lower_to_primitives`（計 2,530 行）を完全撤去する。

**重要原則**: 既存の高速経路（`qwen4_35b` / `qwen4_flashnext` Megakernel 4,498 行、GPU-MCU C1/M16/Tree M13/Shadow N-gram/Dyn-K、In-WGP 制約サンプリング、`ServeController`、Prefix Cache / KV Tier / FarLRU）は **1 行も壊さずそのまま維持** し、Megakernel 末尾で `execute_program_range` を借用していた 3 箇所（`qwen4/model/megakernel_dispatch.hip` L2199・L2240、`qwen4/exp/megakernel_dispatch.hip` L2214）だけを直接 C++ 呼び出しへ置き換える。

削除対象 lowering 群:
- `include/shelf/models/qwen4/{hyper_connection/lowering,model/gated_attention_lowering,model/gdn_lowering,model/head_lowering,model/layer_lowering,model/lower_to_primitives,model/qsa_lowering,moe/moe_lowering,ple/lowering,qsa/indexer_lowering}.h`
- `src/shelf/models/qwen4/{hyper_connection/lowering,model/layer_lowering,model/lower_to_primitives,model/qsa_lowering,moe/moe_lowering,ple/lowering}.cpp`

---

## 2. 3 サブマイルストーンへの分割（リスク最小化）

### Stage 4a: `qwen4_moe`（Block FP8 / EXL3 routed experts + GDN + QSA + PLE + HyperConnection）
- `src/shelf/models/qwen4/model/direct_forward.hip` に共通ブロック群を実装し、まず `qwen4/moe/executor_definition.cpp` で `DirectForwardHooks` を接続。
- `qwen4/model/megakernel_dispatch.hip` の `execute_program_range` 末尾借用（L2199, L2240）を直接 C++（Final Norm / Gather / LM Head / Sampling）へ置換。
- 必須再現項目:
  - **HyperConnection**: `repeat_streams` / `hyper_mix` / `hyper_apply` / `hyper_inject` / `mean_streams` + **CVec**（`cvec_device` 層ごと steering vector 注入）
  - **PLE**: `ple_gate` / `ple_broadcast_mul` / `ple_conv`（`PleConvStatePool` + 投機履歴 `ple_conv_history_store`） / `ple_stream_dot` + 非同期先読み（`ITokenPrefetcher` / `SHELF_PLE_SHARED_FD` そのまま維持）
  - **GDN**: `gdn_conv1d` / `gdn_recurrence` / `gdn_norm_gate` / `GdnSpecHistory`
  - **QSA**: `qsa_key_cache`（`QsaKeyStatePool` + 投機履歴 `partial/count/journal`、`SHELF_QSA_INDEX_DTYPE`） / `qsa_select`（`qsa_mask_policy.h` の `qsa_multi_window_dense_row_tile` 行タイル分割＋full/short bitmask 切替） / `qsa_rope` / `qsa_sparse`
  - **MoE**: Router + Grouped Linear（BF16 / FP8 Block128 / FP8 PTPC / MXFP4 / EXL3 `mul24`）+ `swiglu_limit` + Combine + **`MoeAuxStream`** + **Expert Hot/Cold 動的スワップ（`ExpertCache` + `after_batch`）** + **`--moe-cpu`（`CpuMoe` + `cpu_doorbell` + 排他制約）**
  - **Vision / CLEF**: `MmPayloadHostData`（mRoPE 3D + Decode `mrope_delta`）および CLEF 用最終隠れ状態出力（`output_hidden`）
  - **EXL3 Prefill & 境界融合**: `exl3_mul24_use_dense`、`BoundaryDeferred` / `launch_boundary`、`final_gather_norm_rotate`、`HeadScreen`

### Stage 4b: `qwen4_exp`（`Qwen3.8-Flash-Next` EXL3 / MXFP4 + `alesha_v3` Looped + `--moe-cpu`）
- `qwen4/exp/executor_definition.cpp` で `DirectForwardHooks` を接続。
- `qwen4/exp/megakernel_dispatch.hip` の `execute_program_range` 末尾借用（L2214）を直接 C++ へ置換。
- 必須再現項目:
  - **`alesha_v3` Looped Adapter**: 中間層反復・`loop_think_state` / `loop_think_mask`・LoRA / CD hidden ミキシング
  - **`ExpertCache`（`--moe-host-experts`）および `--moe-cpu`（`CpuMoe`）** の実機検証
  - **DFlash2 `target_hidden_taps`** と **TP（2〜4 GPU、`TpSegmentGraphCache`・`SequenceMirrors`）**

### Stage 4c: `qwen4` 組み込み MTP ドラフター & `lower_to_primitives` 一括削除
- `mtp_drafter.cpp` が `qwen4` MTP ブロック用に構築している `Executor`（wide residual `external_hidden_width = hc * hidden`、独立 FP8 KV + `mtp_window` / `mtp_sink`、MTP HyperConnection + QSA/Attention + MoE）を `DirectForwardHooks` へ切替。
- `qwen4` 側全経路の A/B 検証完了後、`qwen4` の `*_lowering.{h,cpp}` と lowering 専用テストを削除。

---

## 3. 実モデル A/B 検証手順（ローカル実機 4× R9700）

対象実モデル: `/mnt/nvme0n1/models/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8-4bpw`（および利用可能な FP8 / FlashNext / Looped モデル）

1. **`shelf-bench quality --compare`**: Prefill / Decode / Verify（BF16 / FP8 / RotG4 KV）で旧グラフ vs 新 `DirectForward` の logits 差分・KLD 退行 0・greedy 100% 一致を確認。
2. **`shelf-bench pp` / `tg` / `batch` / `suite` / `multi_turn`**:
   - EXL3 Prefill（長文含む：QSA 行タイル分割・`kOptimizedMaxRows` 分割・EXL3 recon+dense WMMA が稼働すること）で PP 退行ゼロ。
   - TG・C1 MCU MTP・M16 Batch・Tree M13・Shadow N-gram・Dyn-K でスループット退行ゼロ。
3. **実モデル GPU 必須テスト**:
   - `test_serve_c1_mcu_mtp_bridge_gpu`（C1 MCU / Prefix / Thinking / Shadow N-gram / Auto Dyn-K）
   - `test_serve_mcu_mtp_coexist_gpu`（Batch MTP 共存）
   - `test_qwen4_35b_megakernel`, `test_qwen4_flashnext_megakernel`, `test_qwen4_35b_mcu_tree_m13_gpu`, `test_qwen4_35b_mcu_mtp_gdn_rollback_gpu`, `test_qwen4_tp_plan`, `test_cvec`

---

## 4. 完了ゲート

- `qwen4_moe` / `qwen4_exp` / `qwen4` MTP すべてで `lower_to_primitives` 依存ゼロ、`megakernel_dispatch.hip` から `execute_program_range` 参照ゼロ。
- 413 必須受入テスト全件 PASS（SKIP 0・FAIL 0）、サーバー回帰テスト（`tests/server/run_server_regression.py`）PASS。
- スピル 0・Waterfall 0・HSACO 静的安全性 OK・`-DSHELF_HY4_ONLY=ON` ビルド OK。
- 実測ベンチ比較結果と [docs/developer/default_policies.md](../developer/default_policies.md) 再評価結果をレポートに明記。
