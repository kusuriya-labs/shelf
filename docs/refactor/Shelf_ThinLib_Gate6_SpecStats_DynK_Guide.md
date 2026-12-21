# Shelf ThinLib Gate 6 — 投機統計・Adaptive K・Margin Early-Stop の `shelf_spec_budget` 周辺への統合

上位方針: [Shelf_ThinLibrary_Architecture_Principles.md](Shelf_ThinLibrary_Architecture_Principles.md)

## 0. 実行前の前提と禁止事項

- [AGENTS.md](../../AGENTS.md)、[docs/developer/architecture.md](../developer/architecture.md)、[docs/developer/default_policies.md](../developer/default_policies.md)、[docs/developer/workflow.md](../developer/workflow.md) を確認し、`<repo>/.worktrees/` に専用 worktree を作成して作業する。
- コード内にコメントを書かない。
- 本 Gate の目的は、すでに成功している薄いライブラリ **`shelf_spec_budget`**（[speculative_budget.h](../../include/shelf/runtime/speculative_budget.h)）を拡張し、各縦切りモデルに散在している**純粋な CPU 側の投機統計・Dyn-K / Adaptive K 制御・Margin Early-Stop 判定・TP top-2 マージ**を正本化することである。
- 各モデル（MTP / DFly2 / DFlash2）の**既定パラメータ（閾値、EMA alpha、AR プローブ間隔、verify budget）を無断で変更しない**。構造整理のみを行い、既定値チューニングは別作業とする。

| 本 Gate で行う | 本 Gate で行わない |
|---|---|
| `SpecRoundStats`（位置別受理率・ヒストグラム）の共通化 | MTP / DFly2 / DFlash2 のドラフト実行・検証カーネルの統合 |
| `AdaptiveKController`・`DynKPolicy`・`should_early_stop_draft_margin` の純粋ロジック抽出 | 既定ポリシー（[default_policies.md](../developer/default_policies.md)）の閾値変更 |
| `merge_tp_top2` のモデル非依存化 | GPU 状態ロールバック（GDP ring / SWA / DFlash2 ring）の共通化 |

---

## 1. 現状の棚卸し

| 実装箇所 | 現状の型・関数 | 重複・共通化できる性質 |
|---|---|---|
| [speculative_budget.h](../../include/shelf/runtime/speculative_budget.h) | `SpecSessionBudgetState`、`SpecBudgetConfig`、`allocate_spec_draft_budget`、`default_*_auto_verify_budget` | **既存正本（`shelf_spec_budget`）**。`mistral5`・`hy4_flash`・共通 `runtime` がすでに利用中 |
| [mistral5/mtp.h](../../include/shelf/models/mistral5/mtp.h) / [mtp.hip](../../src/shelf/models/mistral5/mtp.hip) | `MtpStats`（rounds, draft/accepted/emitted, early_stopped_rounds, `dyn_k_histogram`, `pos_drafted`, `pos_accepted`）、`DynKPolicyConfig`、`DynKPlan`、`mistral5_draft_k_cap`、`plan_mistral5_dyn_k`、`should_early_stop_draft_margin`、`merge_tp_top2` | `mistral5` の型名が付いているが、すべて純粋な CPU 数値計算でありモデル構造に依存しない |
| [hy4_flash/generate.h](../../include/shelf/models/hy4_flash/generate.h) / [generate.hip](../../src/shelf/models/hy4_flash/generate.hip) | `Hy4DflyStats`、`Hy4DflyAdaptiveController`（EMA 更新・min_switch_interval・ar_probe_interval・`select_k`・`observe`・`observe_ar`） | `SpecSessionBudgetState` と EMA 追跡の責務が重複しており、バッチ単位の Adaptive K 制御ロジックが `hy4_flash` 内に閉じている |

---

## 2. 目標設計

### 2.1 対象ターゲット: `shelf_spec_budget`（既存ターゲットを拡充）

新規ターゲットを増やさず、既存の `shelf_spec_budget`（`shelf_core` 程度の最小依存・`SHELF_HY4_ONLY` より前に配置済み）に純粋 CPU ヘッダ／ソースを追加する。

配置候補:
- `include/shelf/runtime/spec_stats.h`（位置別受理率・ヒストグラム付き統計 `SpecRoundStats<MaxDepth>`）
- `include/shelf/runtime/spec_dyn_k.h` / `src/shelf/runtime/spec_dyn_k.cpp`（セッション別 Dyn-K 計画、Margin Early-Stop、バッチ適応 K コントローラ `AdaptiveDraftKController`、`merge_tp_top2`）

### 2.2 最小契約

1. **`SpecRoundStats<size_t MaxDepth>`**
   - `rounds`, `draft_tokens`, `accepted_tokens`, `emitted_tokens`, `early_stopped_rounds`, `k_switches`, `dyn_k_histogram[MaxDepth + 1]`, `pos_drafted[MaxDepth]`, `pos_accepted[MaxDepth]`。
   - `avg_accept_len()`, `avg_accepted_drafts()`, `accept_rate()`, `pos_accept_rate(pos)`, `record_round(...)`, `reset()`。
   - `mistral5` は `SpecRoundStats<kMistral5MaxMtpDepth>`、`hy4_flash` は `SpecRoundStats<max_draft_tokens>`（または既存の `Hy4DflyStats` 互換フィールド）として利用できる。
2. **セッション別 Dyn-K・Margin Early-Stop**
   - `SpecDynKPolicy`（`enabled`, `max_drafts`, `verify_row_budget`, `margin_stop_threshold`, `min_acc_ema_for_full_k`, `min_acc_ema_for_any_k`, `min_rounds_for_k_scale`, `min_rounds_for_k0_fallback`, `budget_policy`）。
   - `plan_session_dyn_k(sessions, policy, max_batch_rows)` → `SpecDynKPlan`。
   - `should_early_stop_draft_margin(completed_drafts, planned_k, top1_minus_top2_margin, policy)`。
   - `merge_tp_top2(...)`（同点時は小さい語彙 ID を優先する決定論ルールを単体テストで固定）。
3. **バッチ適応 K コントローラ（`AdaptiveDraftKController`）**
   - `hy4_flash::Hy4DflyAdaptiveController` のヒステリシス切替・AR プローブ復帰・EMA 追跡をモデル非依存の `AdaptiveDraftKConfig`（閾値・`min_switch_interval`・`ar_probe_interval`・`ema_alpha`・`min_k`・`max_k`）でパラメータ化して抽出する。
   - `hy4_flash` の既定パラメータを引数で渡すことで、既存挙動を 100% ビット一致で維持する。

---

## 3. 実装手順（小工程）

| 小工程 | 作業内容 | ビルド可能な完了状態 |
|---|---|---|
| **G6-A** | `spec_stats.h`・`spec_dyn_k.{h,cpp}` を `shelf_spec_budget` に追加＋網羅的 CPU テスト作成 | `shelf_spec_budget` が単独ビルドでき、新規テストが全件 PASS |
| **G6-B** | `mistral5/mtp.{h,hip}` の `MtpStats`・Dyn-K・`merge_tp_top2` を共通実装へ移行 | `mistral5` 内の重複実装を削除し、全 `mistral5` テストが PASS |
| **G6-C** | `hy4_flash` の `Hy4DflyAdaptiveController` / 統計を共通実装へ移行 | `hy4_flash` 既存テストと数値挙動が完全一致で PASS |
| **G6-D** | 境界テスト・`SHELF_HY4_ONLY` ビルド確認・文書同期 | 全必須テスト PASS、既定ポリシー非変更を確認 |

### G6-A: 必須 CPU 単体テスト項目

既存の `test_speculative_budget.cpp` を拡張（または `test_spec_dyn_k_cpu.cpp` を追加）し、以下を検証する:
1. `SpecRoundStats`: 0 ラウンド時のゼロ除算回避、`MaxDepth` 境界クランプ、`pos_accept_rate` の計算。
2. `plan_session_dyn_k`: セッション数による cap 計算、EMA しきい値による K 縮退・K=0 AR フォールバック、`verify_row_budget` 制約。
3. `should_early_stop_draft_margin`: 境界値（`margin == threshold`、NaN、`completed_drafts == 0`、`planned_k <= completed_drafts`）。
4. `merge_tp_top2`: 全 2 ランクの候補から決定論的に上位 2 件が選ばれ、同点時に小さい語彙 ID が優先されること。
5. `AdaptiveDraftKController`: `min_switch_interval` 内の切替抑制、低受理率での AR サスペンド、`ar_probe_interval` 後のプローブ復帰、既定パラメータでの移行前 `Hy4DflyAdaptiveController` との出力完全一致。

---

## 4. 検証手順・受入条件

### 必須 CPU 検証

```bash
cmake --build build --parallel
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
```

対象テスト:
- 既存＋拡張: `test_speculative_budget`, `test_mistral5_cpu`, `test_hy4_session`, `test_hy4_backend`, `test_architecture_boundaries`
- サニタイザー（ASan + UBSan）で新規・拡張 CPU テストを通す。
- `-DSHELF_HY4_ONLY=ON` ビルドが通ること。

### GPU 回帰検証（GPU 環境がある場合）

- `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build`
- `mistral5`（MTP + Dyn-K）および `hy4_flash`（DFly2 + adaptive）で、移行前と受理長・K 切替履歴・生成 ID が一致することを確認する。
- [docs/developer/default_policies.md](../developer/default_policies.md) の既定値に変更がないことを確認・記録する。
