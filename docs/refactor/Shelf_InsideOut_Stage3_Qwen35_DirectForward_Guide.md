# Inside-Out Stage 3 — `qwen35`（本体＋MTP ドラフター＋Looped＋DFlash2＋TP）直接 C++ 移行

- 上位方針: [Shelf_InsideOut_IR_Retirement_Overview.md](Shelf_InsideOut_IR_Retirement_Overview.md)
- 前提: **Stage 2 完了・`main` マージ済み**
- worktree: `<repo>/.worktrees/insideout-stage3`（ブランチ `insideout/stage3`）

---

## 1. 目的とスコープ

主要ハイブリッド（GDN + GatedAttention）ターゲットである `qwen35`（`Qwen3.5-4B`, `Qwen3.8-27B` 等）の本体および組み込み MTP ドラフターから `PrimitiveGraph` / `lower_to_primitives`（計 1,786 行）を完全撤去する。

削除対象 lowering 群:
- `include/shelf/models/qwen35/model/{block_lowering,gated_attention_lowering,gdn_lowering,head_lowering,lower_to_primitives}.h`
- `src/shelf/models/qwen35/model/lower_to_primitives.cpp`（1,180 行）

---

## 2. `qwen35` の必須再現チェックリスト（[memo.md](memo.md) 網羅）

`src/shelf/models/qwen35/model/direct_forward.hip` は以下をすべて `HostExecutionContext` 上の明示的 C++ レイヤーループで再現する:

1. **演算・融合パス**
   - GDN 層: `gdn_conv1d` → `gdn_recurrence`（Decode / Prefill / Verify 履歴記録 `GdnSpecHistory`）→ `gdn_norm_gate` / `gdn_qk_norm`（`fixedcost_lucebox` 融合）
   - GatedAttention 層: QKV + Gate 分割、QK Norm + RoPE（`launch_weightless_qk_norm_rope_d128_bf16` 含む）、KV Append（BF16 / FP8 / RotG4 `k4v4`・`k5v4` + `FarLru` + `ColdPageCodec`）、Paged Attention（Prefill / Decode / Verify / Tree Verify）
   - EXL3-INT8（`mul24`）: Prefill recon+dense WMMA 切替（`exl3_mul24_use_dense`）、層境界遅延回転融合（`BoundaryDeferred` / `launch_boundary`）、最終段 `final_gather_norm_rotate`
   - FP8 Block128 / FP8 PTPC / MXFP4: プロデューサ量子化融合（RMSNorm→Quant, SwiGLU→Quant）
   - `Int8W32`・`tie_word_embeddings`・`SHELF_QWEN35_KERNEL_MODE`・`SHELF_QWEN35_PERF_STATS`
2. **拡張機能**
   - **`alesha_v3` Looped Adapter**: 中間層反復（`loop_core_start..loop_core_end`, `loop_depth`, `loop_gate` + GPU 状態 `loop_think_state` / `loop_think_mask`, `loop_cd_alpha` LoRA/CD hidden ミキシング）
   - **DFlash2 隠れ状態タップ**: `target_hidden_taps` 指定層の隠れ状態を `ctx.dflash_target_hidden[t]` へ直接出力（`DFlash2SpecDecoder`・`DFlash2SessionPool`・`DFlash2TpProposal`・`DFlash2TargetSnapshot` は無変更でそのまま稼働）
   - **組み込み MTP ドラフター**: `mtp_drafter.cpp` が呼ぶ `Executor` 実行（独立 FP8 KV + `mtp_window` / `mtp_sink` ブロックマスク `input_mask` + `MtpDraftShared` + `MtpSnapshotCache`）の内部 `forward` を直接 C++ 化
3. **マルチ GPU（TP = 2〜4）＆ HIP Graph**
   - `DirectTpForwardFn` で AllReduce 境界（`tp_barrier`）と **TP セグメント間 HIP Graph（`TpSegmentGraphCache`）** を維持する。
   - 単 GPU の row-bucket HIP Graph・batch graph・DFlash verify graph をすべて維持する。

---

## 3. 実モデル A/B 検証手順（ローカル実機 R9700 × 1〜4）

ローカル配置済みモデルを使用して、旧グラフ実行と新 `DirectForward` を同一バイナリ内で A/B 比較する:
- `/mnt/nvme0n1/models/Qwen/Qwen3.5-4B`（BF16）
- `/mnt/nvme0n1/models/kusuriya-labs/Qwen3.5-4B-EXL3-INT8`（EXL3）
- `/mnt/nvme0n1/models/Qwen/Qwen3.8-27B`（BF16）
- `/mnt/nvme0n1/models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8`（EXL3、TP=1 & TP=2/4）

検証項目:
1. **`shelf-bench quality --compare`**: Prefill / Decode / Verify で logits 差分・KLD 退行ゼロ・greedy token 100% 一致。
2. **`shelf-bench pp` & `tg` & `batch`**: BF16 / EXL3 / RotG4 KV / TP=1〜4 で PP・TG スループットが旧グラフ比で退行なし（特に EXL3 Prefill の recon+dense 切替と層境界融合が効いていることを実測確認）。
3. **DFlash2 / MTP / Prefix Cache / `alesha_v3` Looped**: 既存の `test_dflash2_*`, `test_qwen35_tp_*`, `test_qwen35_mtp_*`, `test_prefix_cache*` が無変更のまま全件 PASS。

---

## 4. 完了ゲート

- `qwen35` 本体および MTP ドラフターで `lower_to_primitives` 依存ゼロ（旧 `*_lowering.{h,cpp}` と lowering 専用テストを削除し、`direct_forward` テストへ置換）。
- 実モデル（`Qwen3.5-4B` / `Qwen3.8-27B` の BF16 & EXL3）で A/B 出力一致・KLD 維持・PP/TG/TP 性能無劣化を記録。
- 413 必須受入テスト全件 PASS（SKIP 0・FAIL 0）・スピル 0・Waterfall 0・HSACO 静的安全性 OK・`-DSHELF_HY4_ONLY=ON` ビルド OK。
- 既定ポリシー（[docs/developer/default_policies.md](../developer/default_policies.md)）の再評価要否をレポートに明記。
