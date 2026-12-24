# MuseGlimmer 1.5 (30B) — `StopToAnswer` × `surgical_loop_mode` 共存診断・実機検証レポート

- 検証日: 2026-12-25
- ブランチ / worktree: `feat/muse-surgical-loop-stop`（`.worktrees/muse-surgical-loop-stop`、ベース `42d43e59`）
- ハードウェア: AMD Radeon AI PRO R9700 (`gfx1201`) × 2（GPU 2・GPU 3 並列、`TP=1`）
- モデル・推論条件: `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw` + `Muse-Glimmer-1.5-30B-DFlash2-EXL3-INT8-4bpw` + `--ngram` + `kv-cache-dtype=rotg4:k5v4` + Greedy (`temperature=0.0, top_k=1`) + `max-seq-len=8192`
- 評価スイート（計 100 問）:
  - `easy_math`: GSM8K 先頭 30 問（`max_new_tokens=1024`）
  - `hard_math`: MATH-500 Level 3–5 先頭 40 問（`max_new_tokens=2048`）
  - `code`: LiveCodeBench Lite 先頭 30 問（`max_new_tokens=2048`、最大 5 件の公開テスト実行で正誤判定）
- 使用 Loop-LoRA: 26 スロット Layer 24–36 分散 Loop-LoRA（`muse_30b_dist_loop_lora_v7_ml_qaware.sflr`, `rank=16, slots=26, default_scale=0.25`, `11.07 MiB`）

---

## 1. 背景と検証課題

従来の `dynamic_loop_auto`（EMA 駆動・クールダウンなし・最大 `+2` 周・予算上限なし）は発火率が約 48% に達し、思考長が伸びて Code で思考切れ（`-5`）を誘発していた。一方、`StopToAnswer` 単独は思考切れを大幅に救済するが、難問の局所分岐点での計算深度は増やさない。

本検証では以下 2 つの Gate を 30B 実機 GPU-MCU トレースと 100 問 A/B で定量判定した。

1. **Gate A（早期打ち切り）**: GPU-MCU のステップメタデータ（`margin`, `entropy`, `tap_cos_mid_deep`, `tap_l2`, `du[64]`）から、「易問・過長考（`G2`）」「難問・迷走（`G4`）」を「難問・長考正解（`G3`）」から **0% FPR で分離** できるか。
2. **Gate B（`StopToAnswer` × 極限定 `surgical_loop_mode`）**: 思考中（`in_thinking`）・予算前半（`budget_frac <= 0.75`）・クールダウン付き（`cooldown=6`）・局所高不確実＋深層書き換え点（`margin <= m_th && tap_cos <= tc_th`）・最大 `+1` 周に限定したループ制御は、`StopToAnswer` と劣化なく共存し、正答率を上積みできるか。

---

## 2. Gate A 診断結果（100 問実機 GPU-MCU トレース・5-fold CV）

`StopToAnswer OFF` の 100 問基準（`66/100`: GSM8K `26/30`, MATH-500 `28/40`, LCB `12/30`, 途中切れ `30/100`）で取得した GPU-MCU トレースに対し、24 次元スカラー特徴量および `du[64]` 平均・末尾を加えた 152 次元特徴量で 5-fold CV ロジスティック回帰を評価した。

| 判定タスク（ステップ長一致） | 標本数 | 24D AUROC (`rec@0FPR`) | 152D AUROC (`rec@0FPR`) | 解釈 |
| :--- | :---: | :---: | :---: | :--- |
| 異ドメイン混合: `G2_overthink vs G3_hard_ok @T=60` | 28 vs 30 | 0.804 (`0.036`) | 0.902 (`0.036`) | **見かけの高分離（ドメイン差ショートカット）** |
| 検証: `GSM8K(>=650) vs MATH-500(ok) @T=60` | 15 vs 26 | 0.695 (`0.133`) | **0.992** (`0.867`) | `du[64]` が GSM8K と MATH-500 の文体差を識別 |
| **同一ドメイン内**: `MATH-500 fail vs ok @T=80` | 11 vs 19 | **0.498** (`0.091`) | **0.474** (`0.182`) | **ランダム水準（分離不能）** |
| **同一ドメイン内**: `MATH-500 fail vs ok @T=120` | 11 vs 14 | **0.448** (`0.000`) | **0.630** (`0.182`) | 0% FPR での安全打ち切り不可 |
| **同一ドメイン内**: `MATH-500 trunc vs comp @T=120` | 8 vs 17 | **0.551** (`0.000`) | **0.610** (`0.000`) | 0% FPR 再現率 `0.0%` |
| **同一ドメイン内**: `LCB trunc vs comp @T=180` | 18 vs 7 | 0.881 (`0.556`) | 0.849 (`0.667`) | 既に ~1,100–1,400 tok 到達後（Budget Guard 域に近接） |

### Gate A 判定: **NO-GO**

- 同一ドメイン（MATH-500）内では、思考中盤の GPU-MCU メタデータから「長考正解」と「長考不正解／途中切れ」を 0% FPR で分離できない（`AUROC ~ 0.45–0.63`）。
- したがって `StopToAnswer` はゼロ劣化の **Budget Guard 単独** を維持し、早期打ち切り分類器は導入しない。

---

## 3. Gate B 実装概要（`surgical_loop_mode`）

- `SidecarV6ControlConfig`（[sidecar_v6.h](../../../include/shelf/models/muse_glimmer/sidecar_v6.h)）へ以下を追加（既定 `surgical_loop_mode=false`）:
  - `surgical_loop_mode`, `surgical_margin_th` (`0.80`), `surgical_tap_cos_th` (`0.22`), `loop_cooldown_steps` (`6`), `loop_budget_cutoff` (`0.75`), `loop_max_extra_passes` (`1`)
- `MuseSidecarCallbacks::on_reasoning_context(in_thinking, generated_tokens, max_new_tokens)` を新設し、`ContinuousBatcher::submit`・`note_generated_token` から `SidecarV6Controller::set_reasoning_context` へ毎トークン同期。
- **TP=2 安全設計**: クールダウン更新および次ステップの `next_surgical_loop_passes_` 判定は rank 0 で単一回呼ばれる `on_step_completed` のみで更新し、`resolve_step_params` を純粋読み取りとすることで、TP=2 全ランクで同一 `want_loop_passes` を保証。

---

## 4. 30B 実機 100 問 A/B 結果

### 4.1 予約枠 `reserve=256`（旧既定）での全 100 問比較

| 条件 | 経路 | GSM8K (30) | MATH-500 L3–5 (40) | LCB Code (30) | **合計 (100)** | 途中切れ | 速度 (tok/s) | 実時間 | 発火率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OFF`（基準） | MCU | 26/30 (86.7%) | 28/40 (70.0%) | 12/30 (40.0%) | **66/100** | 30 | — | 502.3s | 0% |
| `stop_only` | 非 MCU | 29/30 (96.7%) | 33/40 (82.5%) | 24/30 (80.0%) | **86/100** | 8 | 123.18 | 499.1s | 0% |
| **`mcu_stop_only`**（同一経路対照） | **MCU** | **30/30 (100%)** | **34/40 (85.0%)** | **23/30 (76.7%)** | **87/100** | **7** | **130.91** | 466.9s | 0% |
| `stop_surgical_tight` (`m≤0.8, tc≤0.22`) | MCU | 30/30 (100%) | 33/40 (82.5%) | 21/30 (70.0%) | 84/100 | 9 | 130.28 | 468.3s | 2.5–3.4% |
| **`stop_surgical_med`** (`m≤1.0, tc≤0.25`) | **MCU** | **30/30 (100%)** | **34/40 (85.0%)** | **23/30 (76.7%)** | **87/100** | 8 | **130.30** | **459.1s** | 4.5–4.8% |

- 同一 GPU-MCU 経路対照（`mcu_stop_only` vs `stop_surgical_med`）において、**全 3 ドメイン劣化ゼロ・速度差 `-0.47%`（実時間 `-7.8s` 短縮）** で両立を確認（`math500_37` L5 論理救済 + `lcb_5` の `+2` に対し、`-2` は 2 件とも `n_gen=2048` 回答枠 256 tok 溢れ）。
- LCB の残存失敗 7 問すべてが `StopToAnswer` 発火後の **`n_gen=2048`（回答枠 256 tok 超過）** であり、回答が収まった問題は **23/23（100%）正解** であった。

### 4.2 回答枠 `reserve=384` での 70 難問対照（MATH-500 40 + LCB 30）

`MuseReasoningGuardRequestState` は実効予約枠を `min(stop_min_answer_reserve, max(32, max_new_tokens / 4))` として計算するため、`max_new_tokens <= 1024`（GSM8K 等）は `256` と完全互換（`30/30` 維持）のまま、`max_new_tokens = 2048` 以上の長文回答／コード出力に 384 tok を確保できる。

| 条件（`reserve=384`, 同一 GPU-MCU 経路） | MATH-500 L3–5 (40) | LCB Code (30) | **70 難問合計** | 100 問換算（GSM8K 30/30 込み） | 途中切れ | 速度 (tok/s) | 実時間 | 発火率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mcu_stop_r384`（Loop OFF）** | 34/40 (85.0%) | **28/30 (93.3%)** | **62/70 (88.6%)** | **92/100 (92.0%)** | **2** | **131.48** | 382.1s | 0% |
| `stop_surgical_med_r384` (`m≤1.0, tc≤0.25`) | **35/40 (87.5%)** | 24/30 (80.0%) | 59/70 (84.3%) | 89/100 (89.0%) | 6 | 129.22 | 375.3s | 4.97% |

- **`stop_min_answer_reserve: 256 → 384` 単独の効果**: LCB Code が **`23/30 (76.7%) → 28/30 (93.3%, +16.7pt)`**、途中切れ `7 → 2` へ劇的に改善し、MATH-500 は `34/40 (trunc=0)` を無劣化維持、実時間も `405.4s → 387.5s` 短縮した（`OFF 66/100 → reserve=256 87/100 → reserve=384 92/100`）。
- **`stop_surgical_med_r384` の挙動**:
  - **MATH-500 L3–5**: **`34/40 → 35/40 (87.5%, +2.5pt)`**（Level-5 `math500_37` を全 3 回の Surgical Loop 実行で一貫救済、数学劣化 `0/40`）。
  - **LCB Code**: 回答が収まった問題は `24/24 (100%)` 正解だが、`lcb_4, 15, 24, 26` の 4 問で `to=user` 解説がやや冗長化して 384 tok 予約枠を超過（`n_gen=2048` 打ち切り）したため `28/30 → 24/30`。これは現行 Loop-LoRA が 120 問の数学寄り蒸留データで学習されているためと分析される。

---

## 5. 最終採否と既定ポリシー判断

| 項目 | 判定 | 根拠 |
| :--- | :---: | :--- |
| **Gate A: Budget Guard 以前の早期打ち切り** | **× 不採用（NO-GO）** | 同一ドメイン内（MATH-500）で `AUROC ~ 0.45–0.63, recall@0FPR=0.0` |
| **`StopToAnswer` の `stop_min_answer_reserve` を `256 → 384` へ更新** | **◎ 既定採用** | LCB `23/30 → 28/30 (+16.7pt)`・100 問 `87/100 → 92/100`・MATH 劣化 0・`max_new_tokens<=1024` 完全互換・実行時間短縮 |
| **`surgical_loop_mode`（`StopToAnswer` 併用・TP=2 安全）** | **○ オプトイン採用（既定 OFF）** | 従来の `-5` 崩壊を解消し MATH-500 `34/40 → 35/40 (87.5%)`・速度影響 `-1.7%` を達成する一方、タイト予算 Code では現行 Loop-LoRA による回答冗長化で 384 tok 枠超過（`-4`）が発生するため既定 OFF とし、難問数学向けオプトイン機能として提供 |
