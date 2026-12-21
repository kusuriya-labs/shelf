# Inside-Out Stage 2 — Dense 3 ファミリー（`hunyuan_dense`・`plamo3`・`muse_glimmer`）直接 C++ 移行

- 上位方針: [Shelf_InsideOut_IR_Retirement_Overview.md](Shelf_InsideOut_IR_Retirement_Overview.md)
- 前提: **Stage 1 完了・`main` マージ済み**
- worktree: `<repo>/.worktrees/insideout-stage2`（ブランチ `insideout/stage2`）

---

## 1. 目的とスコープ

最も構造が単純な小規模 Dense 3 ファミリーで **「Inside-Out `DirectForward` パターン＋A/B オラクル検証＋`lower_to_primitives` 削除」の完全な実績** を確立する。

対象ファミリー（計 683 行の `lower_to_primitives` を撤去）:
1. **`hunyuan_dense`**（`Hy-MT3`：`lower_to_primitives.cpp` 164 行、`decode_dispatch.hip` 534 行）
2. **`plamo3`**（`PLaMo-3-Translate`：`lower_to_primitives.cpp` 177 行、`megakernel_dispatch.hip` 435 行）
3. **`muse_glimmer`**（`lower_to_primitives.cpp` 295 行）

---

## 2. 各ファミリーの固有要件・見落とし防止チェックリスト

| ファミリー | 固有仕様・最適化（必ず維持すること） | 旧 Megakernel の `execute_program_range` 借用解消 |
| --- | --- | --- |
| **`hunyuan_dense`** | EXL3-INT8（`mul24`）4bit Decode Megakernel、FP8 / BF16 KV、fused QK、EXL3 Prefill recon+dense 切替、境界遅延融合、`tie_word_embeddings` | `src/shelf/models/hunyuan_dense/model/decode_dispatch.hip` L385 / L398 の前後 `execute_program_range` 呼び出しを直接 C++ の Embedding / Final Norm + LM Head + GPU Sampling 呼び出しへ置換 |
| **`plamo3`** | EXL3 2b（`kExl3LayoutLinearDense2b`, `kExl3LayoutSplit4`）および BF16 Megakernel、`sliding_window_pattern`（層周期 Sliding Window Attention）、`plamo_max_seq_len`、EXL3 Prefill recon+dense 切替 | `src/shelf/models/plamo3/model/megakernel_dispatch.hip` L414 / L430 の前後 `execute_program_range` 呼び出しを直接 C++ 呼び出しへ置換 |
| **`muse_glimmer`** | `sliding_window`、`final_logit_softcapping`、`tie_word_embeddings`、FP8 / BF16 / EXL3 量子化形式、weightless QK Norm + RoPE 融合（該当する場合） | Megakernel なし（全経路を直接 C++ レイヤーループで記述） |

### 全 3 ファミリー共通の必須チェック
- `HostExecutionContext` の固定ワークスペースからオフセット割当し、**HIP Graph キャプチャ互換（不変デバイスアドレス）** を保つ。
- `kOptimizedMaxRows = 8192u` 制約・`validate_host_weight_slot`・GPU サンプリング（`presence_bitsets`, `token_bitmask`, `logit_bias`, `ja_langmix_guard`）を Stage 1 の共通直接関数経由で無劣化維持する。
- `ComputeSession`・`ServeController`・`PrefixCache`・`shelf-bench` は一切変更しない（既存の `Executor` 外側がそのまま動く）。

---

## 3. 段階作業手順（1 ファミリーずつ A/B 証明してから削除）

1. **`hunyuan_dense` 直接 `forward` 実装**
   - `src/shelf/models/hunyuan_dense/model/direct_forward.hip` を追加し、`executor_definition.cpp` で `DirectForwardHooks` を登録。
   - `decode_dispatch.hip` の `execute_program_range` 借用 2 箇所を直接 C++ 呼び出しへ置換。
   - **A/B 検証**: 合成重み（BF16 / FP8 / EXL3）で旧グラフ vs 新 `DirectForward` の Prefill / Decode / Mixed / HIP Graph の logits 差分（`max_abs_diff < 1e-4`）・greedy 100% 一致・速度比較を確認。
   - 合格後、`hunyuan_dense/model/lower_to_primitives.{h,cpp}` と `test_hunyuan_dense_lowering.cpp` を削除し、代わりに `direct_forward` の数値・契約テストへ差し替える。
2. **`plamo3` 直接 `forward` 実装**
   - `src/shelf/models/plamo3/model/direct_forward.hip` を追加し、`megakernel_dispatch.hip` の前後 `execute_program_range` 借用を解消。
   - `sliding_window_pattern` の全層パターン・EXL3 2b・BF16 Megakernel で旧グラフと A/B 検証。
   - 合格後、`plamo3/model/lower_to_primitives.{h,cpp}` と `test_plamo3_lowering.cpp` を削除・置換。
3. **`muse_glimmer` 直接 `forward` 実装**
   - `src/shelf/models/muse_glimmer/model/direct_forward.hip` を追加。
   - `sliding_window`・`final_logit_softcapping`・`tie_word_embeddings` を含め旧グラフと A/B 検証。
   - 合格後、`muse_glimmer/model/lower_to_primitives.{h,cpp}` と `test_muse_glimmer_lowering.cpp` を削除・置換。

---

## 4. 完了ゲート

- 3 ファミリーすべてで `lower_to_primitives` 依存ゼロ、`decode_dispatch.hip` / `megakernel_dispatch.hip` から `execute_program_range` 参照ゼロ。
- 既存 GPU テスト（`test_hunyuan_dense_megakernel`, `test_plamo3_megakernel`, `test_plamo3_megakernel_bf16`, `test_s5_1_dense_runners_parity_gpu` 等）および全 413 必須受入テストが PASS（SKIP 0・FAIL 0）。
- スピル 0・Waterfall 0・HSACO 静的安全性 OK・`-DSHELF_HY4_ONLY=ON` ビルド OK・`git diff --check` クリーン。
- 3 ファミリーの PP / TG スループットが旧グラフ比で退行なし。
