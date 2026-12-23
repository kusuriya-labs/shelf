# MuseGlimmer 1.5 × SidecarV6 統合設計・実証計画書（案 B）

- **作成日**: 2026-12-23
- **作業 worktree / ブランチ**: `.worktrees/muse-glimmer-sidecar-v6`（`feat/muse-glimmer-sidecar-v6`）
- **対象モデル**: `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`（52L Dense, `H=6656`, `I=19968`, 39 SWA `W=2048` + 13 NoPE Global, `V=202,048`）＋ `DFlash2`
- **対象プラットフォーム**: AMD RDNA4 Radeon AI PRO R9700（`gfx1201`, 32 WGP / 64 CU, 64 MB MALL, GDDR6 640 GB/s）
- **上位参照**:
  - [muse_glimmer_sidecar_mcu_treasures.md](../20261222/dual_engram_mcu_plan/muse_glimmer_sidecar_mcu_treasures.md)
  - [dual_engram_mcu_plan/README.md](../20261222/dual_engram_mcu_plan/README.md)
  - [stage4_learned_engram_consolidation.md](../20261222/dual_engram_mcu_plan/stage4_learned_engram_consolidation.md)

---

## 0. 着工前診断（Gate 0）と着工目的の明記

`tools/perf_model/roi_oracle.py`（TP=1, `rotg4:k5v4`）の診断結果：
- 理論ベースライン: AR c=1 `29.12 tok/s`（`34.34 ms/tok` = wt `32.75 ms` + kv `0.06 ms` + oh `0.15 ms`, active_wt `13.43 GB`）
- VerifyBudget 初期値: `B*=24`（`slots=8`）
- GPU-MCU Ceiling: AR `+0.14%`, Spec `+0.37%` → **`LOW_ROI`（floor=99.5%）**

**着工理由（`LOW_ROI` 時の目的明記）**:
本拡張の目的は純粋 AR スループットの底上げではなく、既存 `MuseGlimmer` GPU-MCU 常駐基盤の上へ **SidecarV6（神経修飾連続状態 $\mathbf{m}_t$ × Latent PRM / 適応トポロジ × Global 13 層 ACh/KV マスク浄化 × 後付け Shared-KV 可変ループ Layer 24–36 × MALL 常駐 LoRA / 睡眠時文脈蒸留ブースター）** を既定 OFF のオプトインとして統合し、**推論精度・思考制御・順向干渉遮断・継続学習（睡眠焼き込み）** を実機で成立させることである。

---

## 1. SidecarV6 統一アーキテクチャ

`MuseGlimmer 1.5` は GDN / Short-Conv 再帰状態を持たず、**39 SWA + 13 NoPE Global** の純 Attention 構成である。この物理特性を活かし、以下の 5 機構を 1 つのオプトイン実行経路へ統合する。

1. **神経修飾連続状態エンジン $\mathbf{m}_t = (\text{NE}, \text{DA}, \text{5-HT}, \text{ACh}, \text{CORT}) \in [0, 1]^5$**
   - GPU-MCU 側 `MuseMcuControlState` が毎ステップ記録するゼロコスト観測量（`last_min_margin`, `last_approx_entropy`, `last_tap_cos_mid_deep`, `last_hidden_drift`, 反復率, 予算進捗, 外部オラクル成否）から Leaky Integrator＋ホメオスタシスで更新。
   - セッション間慣性（ミス後警戒モード：高 ACh/5-HT・低 DA）および **サリエンススコア**（高 NE 苦戦→高 DA 解決＋外部検証 PASS）を算出して L1 学習 Engram の Write Gate / 睡眠昇格優先度へ供給する。
2. **Global 13 層（NoPE）への物理神経修飾＆KV スパンマスク浄化**
   - `attn_split_rotg4_wmma_impl`, `attn_verify_rotg4_wmma_impl`, `attn_split_bf16_impl` の Global 層（`sliding_window == 0`）へ以下を実装：
     - **Attention 逆温度ゲイン**: `sm_scale * global_attn_scale_mult`（NE 高＝発散探索、DA 高＝集中収束）
     - **ACh ボトムアップ問題文ゲイン**: `tok_pos < ach_prompt_end` へ `+ach_prompt_bias` を直接加算（文字トークン追加ゼロ）
     - **KV スパンマスク浄化**: 最大 8 スパン `[kv_mask_begin[i], kv_mask_end[i])` を読み出し時に `-1e30f` マスクし、古い上書き値・棄却仮説・エラーログによる順向干渉をゼロ帯域で物理遮断。
3. **後付け Shared-KV 可変潜在ループ（Layer 24–36 反復）＋ MALL 常駐 LoRA 統一カーネル**
   - `McuPlanNode` グラフへ Layer 24–36 の **Loop Pass 2 / Pass 3 ノード群**（`kMuseLoopFlagReadOnlyKv` で KV 書込スキップ＝Shared-KV 維持）と、軽量残差カーネル `shelf_muse_mcu_sidecar_lora_add`（Rank `<= 32`, MALL 常駐）を組み込む。
   - 既定 `loop_extra_passes == 0` 時はノード `enabled = 0u` で完全スキップ（追加帯域・追加遅延 0）。
   - 最終層（Layer 51）出口にも同じ MALL 常駐 Rank-32 Residual Booster（`shelf_muse_mcu_sleep_lora_renorm`）を配置し、**睡眠時文脈蒸留（Sleep-Cycle Consolidation）** で学習した重み差分を EXL3 本体無変更のまま即時適用・ロールバック可能にする。
4. **学習済み SidecarV6（680 KB 級）＋ DFlash2 適応トポロジ制御**
   - 16D 無次元メタ＋差分隠れ状態（Tap 層 `H=6656 → 64` 圧縮）＋ Residual Causal 1D-Conv（`K=5`）→ 6 ヘッド `[prm_survive, fork_risk, stop, abstain, loop_depth, ne_drive]`。
   - `MuseGlimmer` 実機トレースからオフライン学習（5-Fold + LODO 検証）し、平常（直列）↔ 不確実（2 枝比較・ACh 増強）↔ 超難所（Layer 24–36 ループ）↔ 知識欠如（`abstain` → L1 想起＋自己検算）を駆動する。
5. **睡眠時文脈蒸留（Sleep-Cycle Consolidation）＋ `varloop` 学習レシピ実証**
   - 逆伝播を伴う可変潜在ループ（`varloop`）と睡眠時文脈蒸留（Teacher = L1 知識あり分布、Student = L1 なし＋MALL Rank-32 アダプタ、一般アンカー KL 保護付き）を、まず手元の `Qwen3.5-4B` BF16 で厳密対照実験（$k=1$ 固定 LoRA 対照・LODO OOD・KLD 劣化ゲート）により完全実証し、さらに **`MuseGlimmer 1.5` 30B 実機でも最終層出口 Rank-32 Sleep-Booster の文脈蒸留→GPU-MCU 実ロード推論**まで一貫検証する。

---

## 2. 安全契約・受入ゲート

1. **既定 OFF 完全ロスレス**: SidecarV6 未指定時（および中立パラメータ指定時）に `MAX_DELTA_LOGIT == 0.0`（ビット一致）、ABBA スループット劣化 `< 1%`、終了時リソース `(0, 0, 0)`。
2. **HSACO / ISA 静的安全性**: 全カーネルで `vgpr_spill_count == 0`, `sgpr_spill_count == 0`, `private_segment_fixed_size == 0`, `uses_dynamic_stack == false`, `Waterfall == 0`。
3. **明示的ライフサイクル管理**: LoRA / SidecarV6 GPU バッファには明示的 `shutdown()` を実装し、途中失敗時も残余リソースを必ず解放する。
4. **必須テスト全件 PASS**: CPU 必須テスト・新規 SidecarV6 ユニットテスト・GPU 必須テスト（`run_required_acceptance.py`）全件通過（skip 不可）。
