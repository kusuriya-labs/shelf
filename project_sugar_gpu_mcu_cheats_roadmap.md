# Project Sugar 発 GPU-MCU 特化 改善候補・設計ロードマップ詳細

対象リポジトリ: `kusuriya-labs/shelf`（ブランチ: `project_sugar` / HEAD `2adc6006`）  
対象ハードウェア: AMD RDNA4 Radeon AI PRO R9700（`gfx1201`, 32 WGP / 64 CU, 64 MB MALL, GDDR6 640 GB/s, 128 KiB LDS/WGP, 1536 VGPR/SIMD）  
作成日: 2026-12-21

---

## 1. 概要とベースライン整理

`project_sugar` で実証された GPU-MCU アーキテクチャは、ホスト（CPU）との D2H 同期を排し、WGP 0 上の常駐 FSM（`shelf_gpu_mcu_fsm_kernel`）が 64 MB MALL とサブミリ秒の GPU 内 REWIND を直接制御できる点に非対称優位がある。特に MoE モデルでは並列バッチ（空間分岐）を増やすと Coupon Collector 効果でユニーク Expert 数が爆発して GDDR6 帯域が詰まるため、「空間ではなく時間（サブミリ秒 REWIND）で分岐する」設計が物理法則と合致する。

本ドキュメントは、`project_sugar` の実験結果と `shelf` 実装コードをもとに抽出した推論・学習・モデル改造のチート候補について、エンジニア視点の構造レビュー（KV/Recurrent State の整合性、MoE 中間層 Router 崩壊、GDN 状態退避帯域、FP32 RLS の数値安定性など）を反映し、実装可能な優先度付き詳細仕様としてまとめたものである。

### 1.1 ベースライン実測値と既存資産

| 項目 | 数値・仕様（`project_sugar` / `shelf` 確認済み） | 参照元 |
| :--- | :--- | :--- |
| **Control WGP 0 FSM** | 1 CTA / 256 threads / 2 KiB dynamic LDS、常駐監視 OH `-0.08%`、D2H レス burst `8.95 → 7.82 ms/tok` | `docs/mcu/architecture.md`, `gpu_mcu_sidecar_report_and_transfer_guide.md` |
| **CI 必須安全ゲート** | `vgpr_spill_count == 0`, `sgpr_spill_count == 0`, `private_segment_fixed_size == 0`, `uses_dynamic_stack == false`, `Waterfall=0`, Lean 4 形式検証（`shelf-mcu-cert`） | `docs/mcu/architecture.md` |
| **Inkling-2-Mini** | 26.4B（EXL3-INT8-4bpw）, 24 物理層（Prelude 6 + Looped Core 12×3 + Coda 6 = 48 visits）, `hidden=2304`, 128 experts top-8（Router 重み `bf16_t`）, 48 Short-Conv (`taps=4`), 8 Full Attn (`RotG4-128` KV: 128K `4.16 → 1.28 GiB`, 32K `104.02` / 64K `91.00` / 128K `73.30 tok/s`) | `mcu_decode_abi.h`, `mcu_decode.hip`, `rotg4_128.h` |
| **Sidecar v5** | `McuSidecarV5Weights` **696,000 B（約 680 KB）**、`eval_interval=16`、入力: 16D 無次元 Z-score + `Δu_t`（2304→64 bottleneck + LN + SiLU）→ Concat(80) → Linear(80→64) → Residual Causal 1D-Conv (`K=5, hid=64`) → `w_out` (`5×64 float = 1,280 B`) `[alpha, stop, rewind, abstain, prm_fail]` | `meta_guard_abi.h`, `micro_fsm_in_wgp_meta_guard.h` |
| **Mid-token 分割・Rewind** | `kInkling2McuMidTapVisit0 = 22u`, `kInkling2McuMidTapVisit1 = 40u`, `kInkling2McuMidSplitStep = 164u`（56 ノード計画の PC `16..19`）、`kMcuMetaMaxSnapshots = 8u`, `kInkling2SwaRewindMargin = 256u`, `branch_boost_steps = 12` | `mcu_decode_abi.h`, `meta_guard_abi.h` |
| **Sealed 468 問評価** | Val 100: `58 → 66/100`（Code Hard `5 → 8/25`, false abstain `0`）、Pilot 48: 誤答 `-81.3%`（`16 → 3`）、Val 320 Factual: 誤答 `-86.5%`（`52 → 7`, 時間 `-15.8%`） | `gpu_mcu_sidecar_report_and_transfer_guide.md` |
| **OpenCode v2.6.4 統合** | `harness_guard`（`stop=1, abstain=1, hard_t_cap_ratio=0.55`）で 14 タスク `6/14 (42.9%) → 10/14 (71.4%)`（退行 0）、総時間 `-18.7%`（`1,118.5s → 909.3s`）、総トークン `-21.6%`（`64,767 → 50,762`） | `gpu_mcu_sidecar_report_and_transfer_guide.md` |
| **Qwen4-35B-A3B 特性** | 40 層（30 GDN + 10 QSA）, 256 experts top-8。30 層 FP32 GDN Recurrent State = **60 MiB**（R+W = 120 MiB ≒ 640 GB/s で **0.19 ms**）。Verify 行数増加 `M=3 → 7 → 13` で `9.9 → 13.0 → 15.8 ms`（ユニーク Expert 膨張） | `shelf_gpu_mcu_reactive_execution.md` |
| **Dense モデル特性** | `Qwen3.8-27B` 等の Dense モデルは WMMA M16 タイル（`M=1..16`）で重みロードを 1 パス共有可能 | `shelf_gpu_mcu_reactive_execution.md` |

---

## 2. 改善候補の優先度マトリクス（レビュー反映版）

当初の 9 案に対し、構造的な罠（KV 欠損、MoE 中間層 Router 事故、Sparse 時の Full Write 制約、GDN 状態退避、RLS 発散）を精査・再設計した優先度順ロードマップは以下の通り。

| 優先度 | ID | 候補名 | 領域 | 主対象モデル | 期待効果（ROI） | 主な構造的罠と今回の回避策 |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **⑦** | GPU 内「二分探索リワインド」PRM 教師収集 | 学習・データ基盤 | Qwen4 先行 / Inkling-2 | 最高（全後続チートの教師基盤） | Inkling-2 の `swa_rewind_margin=256` 制限 → SWA 上書きのない Qwen4 で先行実装し、Inkling-2 はオフライン収集時のみ線形 SWA 割当で回避 |
| **2** | **④** | 時分割 Best-of-2 潜在トーナメント（Anchor Micro-Fork） | 推論精度 | Inkling-2 / Qwen4 | 高（最短で Pass@1 底上げ） | Qwen4 での 60 MiB FP32 GDN State 退避コスト → 固定 2 スロット（Anchor + Winner = 120 MiB, 往復 0.19 ms）に限定し帯域影響を極小化 |
| **3** | **①** | 後付け Lossless-Fallback SparseAttention × Hybrid KV | モデル改造・高速化 | Inkling-2 / 長文 Qwen4 | 高（長文帯域律速打破＋VRAM 節約） | KV Evict すると REWIND 復元不可 → Write は Full 維持しつつ遠方ページを Host Cold `RotG4` へ退避し、Read のみ Sidecar ゲートで Sparse 化 |
| **4** | **②** | 4-bit 難所限定精度リカバリ（MoE / Dense 分離設計） | 量子化精度 | MoE: Qwen4・Inkling-2 / Dense: Qwen3.8-27B | 中〜高（4-bit 崩壊の根本対策） | 最終層補正だけでは MoE 中間層の Router 誤選択を直せない → MoE は Router ロジット補正 / 低マージン Top-8→10 拡張、Dense は最終層 Rank-32 ブースターに分離 |
| **5** | **⑤** | ロスレス Coda 遅延検証（LayerSkip-MCU） | 推論高速化 | Dense (`Qwen3.8-27B` 等) | 中（Coda 重みロード 1/4 圧縮） | 完全スキップで後半層 KV/State が欠損、MoE ではバッチ埋め戻し効率が落ちる → Dense 限定で `M=4` Prefill 的 GEMM 一括 KV 埋め戻し＋一致検証 |
| **6** | **⑧・⑨** | 対角オンライン適応 ＋ Sleep-Cycle Engram 蒸留 | 適応・継続学習 | Inkling-2 / Qwen4 | 中（長期・エージェント特化） | 標準 FP32 RLS の共分散行列非正定値発散 → 対角 2 次モーメント＋`w_0` L2 アンカー（約 2.5 KiB）に簡略化し LDS 内で安全動作 |

---

## 3. 改善候補 詳細設計仕様

### Priority 1（⑦）: GPU 内「二分探索リワインド」による PRM 教師収集インフラ

#### 概要と狙い
通常の PRM（Process Reward Model）や Sidecar の教師データ収集では、推論軌跡の各ステップから多数回の Monte Carlo ロールアウトを回す必要があり、単一 GPU では計算コストが破綻する。GPU-MCU のサブミリ秒 REWIND を活用し、失敗軌跡（長さ $T$）に対して GPU 内で直接二分探索を行い、「どこで正解可能性が崩壊したか（最初の致命的誤り位置 $t^*$）」を $O(\log T)$ 回の局所再展開で特定するデータ生成インフラを構築する。

#### GPU-MCU ならではの非対称優位
- CPU-GPU 間の KV 再計算（Prefill やり直し）や D2H 同期を挟まず、単一セッション内で任意アンカーへ巻き戻して複数試行を連続実行できる。
- 誤答の原因ステップ $t^*$ を高解像度に特定できるため、Sidecar v5 の `prm_fail` / `rewind` / `abstain` ヘッドおよび後続の Router 補正・Sparse ゲート用の教師ラベルにおける信用割当（Credit Assignment）ノイズを劇的に低減できる。

#### 構造的な罠と対策
- **Inkling-2 の SWA リングバッファ制約**: `mcu_meta_can_rewind_now` には `if (cur_pos >= a->swa_capacity && (cur_pos - sn.pos) > a->swa_rewind_margin) return false;`（`kInkling2SwaRewindMargin = 256u`）の保護があり、256 トークン超の任意巻き戻しができない。
- **対策（2 段階展開）**:
  1. **Phase 1（Qwen4-35B-A3B 先行）**: Qwen4 は SWA 上書き制約がなく、30 層の FP32 GDN Recurrent State（60 MiB/slot）＋ 10 層 QSA KV ポインタの退避で任意位置への二分探索 REWIND が成立する。
  2. **Phase 2（Inkling-2 拡張）**: オフラインデータ収集モード（`--meta-batch` 拡張）時のみ、SWA KV をリング上書きせず線形割当（Linear SWA Allocation）にする専用フラグを追加し、長距離二分探索を解禁する。

#### ハードウェア予算・帯域見積り
- **Qwen4 1 スナップショット**: GDN State 60 MiB（保存 0.094 ms + 復元 0.094 ms ≒ **0.19 ms** @ 640 GB/s）。二分探索の深さ $D=6$（例: 1,024 tok を 16 tok 粒度まで絞り込み）なら最大 6〜8 スロット（360〜480 MiB VRAM）で完結。
- **制御オーバーヘッド**: WGP 0 FSM の状態遷移のみ（レジスタ追加はスロットインデックスと探索区間 `[lo, hi]` の整数数個で `vgpr_spill == 0` 維持）。

#### 変更対象ファイル・実装ポイント
- `src/shelf/models/qwen4/model/mcu_batch_decode.hip` / `mcu_mtp_verify.hip`: GDN State スナップショット配列への退避・復元ノード（非同期 DMA / 帯域最適化コピー）と二分探索ステートマシン追加。
- `include/shelf/runtime/gpu_mcu/execution/meta_guard_abi.h`: オフライン探索用の区間管理フィールド（`bisect_lo`, `bisect_hi`, `bisect_budget`、デフォルト OFF）。
- 出力形式: `(prompt_id, t_star, delta_u_t, meta_16d, branch_pass_rate)` を直接バイナリダンプし、Sidecar v5 再学習パイプラインへ接続。

#### 検証指標・ゲート
- 単一 R9700 での 1,000 問 PRM ラベル生成スループット（従来 Monte Carlo 比での総トークン削減率）。
- 収集ラベルで再学習した Sidecar v5 の `prm_fail` AUC および Val 100 / Code Hard 精度向上。

---

### Priority 2（④）: 時分割 Best-of-2 潜在トーナメント（Anchor Micro-Fork）

#### 概要と狙い
推論の方向性が決まりやすい序盤（例: 約 160 トークン時点、または Sidecar の `prm_fail` / `rewind` スコアが閾値を超えた最初の難所）で Anchor スナップショットを 1 点確保し、同一 GPU 上で **Branch A → REWIND → Branch B** を時分割実行する。両ブランチの潜在状態（Sidecar v5 の `prm_fail` 累積スコア・確信度・収束指標）を WGP 0 上で比較し、優位な方をそのまま採用して後続生成を継続する。

#### GPU-MCU ならではの非対称優位
- **MoE 帯域問題の回避**: バッチ 2（並列 Best-of-2）にすると MoE で各トークンごとに別 Expert が選ばれ、ユニーク Expert 数の膨張で重みロード帯域が詰まる。時分割 REWIND なら常にバッチ 1 のまま実行でき、帯域効率を落とさずに探索できる。
- **既存カーネルの最大流用**: Inkling-2 の既存 REWIND / `branch_boost_steps` / Sidecar v5 評価パスを最小差分で流用でき、Pass@1 改善への最短ルートとなる。

#### 構造的な罠と対策
- **Qwen4 横展開時の GDN State 退避コスト**: KV ポインタ巻き戻しだけでは GDN の Recurrent State が汚染されたままになる。
- **対策**: スナップショットを **固定 2 スロット構成** に制限する。
  - `Slot 0 (Anchor)`: 分岐点（~160 tok）の状態を保持。
  - `Slot 1 (Winner)`: Branch A 終了時の状態（KV 末尾ポインタ＋Recurrent State）を退避。Branch B 完了後、スコア比較で A が勝てば `Slot 1` を復元し、B が勝てばそのまま継続（復元不要）。
- **同一バースト不変条件の遵守**: `mcu_meta_can_rewind_now` の `(cur_pos - sn.pos) == (cur_burst_step_idx - sn.output_step_idx)` を満たすよう、トーナメント区間（例: 64〜128 tok）を単一バースト内に収めるか、バースト境界でのスロット固定を明示管理する。

#### ハードウェア予算・帯域見積り
- **Inkling-2-Mini**: Short-Conv 48 層（`taps=4`）＋メタ状態を含めても 2 スロットで **約 4 MB**（64 MB MALL 内に余裕で収容可能）。
- **Qwen4-35B-A3B**: 2 スロット = 120 MiB（VRAM 常駐）、Anchor 退避＋復元＋Winner 退避の合計でも **約 0.3〜0.4 ms** であり、64〜128 tok 生成時間（数百 ms）に対し 0.1% 未満。

#### 変更対象ファイル・実装ポイント
- `include/shelf/runtime/gpu_mcu/execution/meta_guard_abi.h`: トーナメント状態（`IDLE → RUN_A → RUN_B → COMMIT`）、比較ウィンドウ長、スコア累積器を追加。
- `src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_in_wgp_meta_guard.h`: `Slot 0` / `Slot 1` の遷移ロジックとスコア勝敗判定。
- `src/shelf/models/inkling2/mcu_decode.hip`: Short-Conv / KV ポインタの 2 スロット退避・復元フック。

#### 検証指標・ゲート
- Sealed Val 100（特に Code Hard 25 問）および OpenCode 14 タスクでの Pass@1 改善幅と実測レイテンシ増分。
- `vgpr_spill == 0`, `sgpr_spill == 0`, `Waterfall=0`, 退行タスク 0。

---

### Priority 3（①）: 後付け Lossless-Fallback SparseAttention × Hybrid Hot/Cold KV 統合

#### 概要と狙い
長文デコード（32K〜128K）では Attention の KV Read 帯域が支配的になる。既存の Hybrid KV 設計（`kv_hybrid_hot_cold_design.md`）と Sidecar v5 の監視機能を統合し、通常時は Top-K ページのみを読む SparseAttention で高速走行しつつ、Sidecar が「文脈見落とし・確信度低下」を検知した瞬間だけ Anchor へ REWIND して Full Attention で引き直す、後付け・学習不要（または軽量ヘッド追加のみ）のロスレス SparseAttention 化を実現する。

#### 構造的な罠と対策
- **罠（KV Evict との矛盾）**: Sparse 走行中に不要とみなした KV ページを破棄（Evict）してしまうと、REWIND 後に Full Attention へフォールバックできない。
- **対策（Full Write ＋ Hybrid Hot/Cold 退避 ＋ Sparse Read）**:
  - **Write**: すべてのトークンの KV を欠損なく書き込む（Full Write）。
  - **VRAM 削減**: `kv_hybrid_hot_cold_design.md` の RHT-256 統一回転空間を活かし、直近・重要ページを VRAM Hot（`FP8(rot)` + `Sink-16` FP16）に置き、遠方ページは PinnedHostRAM の Cold `RotG4`（+ VRAM `RotG4FarLruDeviceView`）へ降格する。
  - **Read（Sparse 化）**: 通常デコード時は VRAM Hot ページ＋選択された少数 Cold ページのみを参照して帯域を大幅削減。Sidecar が異常検知した時のみ REWIND し、Cold `RotG4` を含む全ページを参照する Full Attention パス（1 命令分岐 `phys < vram_num_pages`）で再生成する。
  - これにより「デコード時の KV Read 帯域削減」と「VRAM 容量削減」を矛盾なく両立できる。

#### ハードウェア予算・帯域見積り
- **Sidecar 拡張コスト**: 既存 `w_out`（`5×64 float = 1,280 B`）に第 6 ヘッド `sparse_risk`（`1×64 float = +256 B`）を追加するだけ。計算量増加は無視できる水準。
- **フォールバック率の目標**: 全トークンの 2〜5% 以下に抑えられれば、実効 KV Read 帯域を 50〜70% 削減しつつ品質劣化をほぼゼロに封じ込められる。

#### 変更対象ファイル・実装ポイント
- `include/shelf/runtime/gpu_mcu/execution/meta_guard_abi.h`: Sidecar 第 6 ヘッド出力と `sparse_mode` / `full_fallback_steps` 制御フラグ。
- `include/shelf/models/inkling2/rotg4_128.h` / `mcu_decode.hip`: Attention カーネルの Sparse ページリスト参照モードと Full 参照モードのランタイム切替（同一カーネル内ブランチまたは 2 パス選択）。
- Hybrid KV 実装（`kv_hybrid_hot_cold_design.md` 準拠のページテーブル管理）との統合。

#### 検証指標・ゲート
- 64K / 128K コンテキスト（Needle-in-a-Haystack および長文コード編集）でのスループット（現行 Inkling-2 128K `73.30 tok/s` からの伸び）と再現率（Full Attention 比 99%+）。

---

### Priority 4（②）: 4-bit 難所限定精度リカバリ（MoE / Dense アーキテクチャ分離設計）

#### 概要と狙い
4-bit 量子化（EXL3 / RD4VQ）モデルでは、平易なトークンはほぼ無劣化で生成できる一方、特定の難所トークン（希薄な API 名、境界条件、数式記号、論理分岐）で量子化誤差が引き金となって推論が崩壊する。Sidecar の難所シグナルをトリガーに、難所トークン限定で 64 MB MALL 常駐の軽量補正パスを起動し、4-bit の速度を保ったまま FP16/BF16 に迫る精度を狙う。

#### 構造的な罠と対策（レビューによる最重要修正点）
- **罠**: 最終層の隠れ状態 $\mathbf{h}_t$ に Rank-32 残差を注入するアプローチは、語彙選択の微調整には効くが、**MoE の中間層で量子化誤差により Router が別 Expert を誤選択してしまった事故は最終層では取り返せない**。
- **対策（アーキテクチャ別の二系統分離）**:

| 系統 | 対象モデル | 難所リカバリ手法 | MALL 占有量 | 狙う誤差原因 |
| :--- | :--- | :--- | :--- | :--- |
| **A 系統（MoE）** | `Qwen4-35B-A3B`, `Inkling-2-Mini` | **1. 学習不要: 低マージン層・難所トークン限定 Top-8 → Top-10 動的拡張**<br>**2. 軽量学習: MALL 常駐 Router ロジット差分補正（$\Delta \mathbf{g}_l$）** | 1: **0 B**<br>2: **数十〜数百 KB** | 4-bit 誤差による中間層 Router の Top-K 境界フリップ（別 Expert への逸脱） |
| **B 系統（Dense）** | `Qwen3.8-27B` (RD4VQ) | **最終層（および主要中盤層）限定 MALL 常駐 Rank-32 残差ブースター** | **約 1.5 MB** | 量子化による表現ドリフトと希薄トークン出力ロジットの歪み |

- **A 系統の段階導入**: まず学習不要の「Router Top-8 と Top-9/10 のロジット差（マージン）が閾値未満 かつ Sidecar 難所フラグ ON のときだけ一時的に Top-10 へ拡張する」仕組みを検証する。追加計算は難所トークン（全体の数 %）かつ境界層のみなので平均スループットへの影響は極めて小さい。その上で、FP16 教師との Router 選択不一致ログ（Priority 1 のインフラで収集）から数十 KB の MALL 常駐 Router 差分補正器を学習する。

#### 変更対象ファイル・実装ポイント
- `src/shelf/models/inkling2/mcu_decode.hip` / `src/shelf/models/qwen4/model/mcu_batch_decode.hip`: Router の `bf16_t` ロジット計算直後に、難所フラグ＋低マージン条件で `k_active` を `8 → 10` に拡張する分岐、または MALL 常駐補正ベクトル加算フックを追加。
- `include/shelf/models/inkling2/mcu_decode_abi.h`: `hard_token_router_top_k_boost` 等の opt-in パラメータ（デフォルト OFF）。

#### 検証指標・ゲート
- FP16 参照出力に対する Router Top-8 一致率・KL ダイバージェンス改善。
- Code Hard / 数学ベンチマークでの Pass@1 改善と平均 tok/s 低下幅（目標 `< 2%`）。

---

### Priority 5（⑤）: ロスレス Coda 遅延検証（LayerSkip-MCU / Dense 向けバッチ KV 埋め戻し）

#### 概要と狙い
自明なトークン（定型構文、インデント、接続詞など）の生成時に後半層（Coda 層）＋ LM Head の毎回ロードを省き、ドラフトモデル不要の局所 Speculative Decoding としてデコードを加速する。

#### 構造的な罠と対策
- **罠 1（KV / Recurrent State 欠損）**: 後半層を完全にスキップしてトークンを確定すると、そのトークンの後半層 KV キャッシュや Conv/Recurrent State が欠損し、後続トークンが参照した瞬間に文脈が崩壊する。
- **罠 2（MoE との相性問題）**: 溜めた $M=4$ トークンを一括埋め戻しする際、MoE モデルでは $M=4$ でユニーク Expert 数が膨張するため重みロード圧縮効果が相殺される（`shelf_gpu_mcu_reactive_execution.md` の `M=3 → 7 → 13` 計測と整合）。
- **対策（Dense 限定の自己ドラフト＋バッチ KV 埋め戻し＋ロスレス検証）**:
  1. 対象を **Dense モデル（`Qwen3.8-27B` 等）** に絞る（WMMA M16 タイルにより $M=1..16$ の重みロードを 1 パスで共有可能）。
  2. 中間タップ（Mid-exit 軽量ヘッド）で高確信度な自明トークンを連続 3〜4 トークン先行生成（前半層のみ実行）。
  3. バッファが $M=4$ に達するか難所トークンが来たタイミングで、後半層（Coda）だけを $M=4$ の Prefill 的 GEMM で一括実行し、後半層 KV を **100% 埋め戻し** つつ、同時に各位置のトークン一致を検証（不一致があれば GPU 内 REWIND）。
  4. これにより KV 完全性と出力ロスレス性を 100% 保ったまま、後半層の重みロード回数を最大 $1/4$ に圧縮できる。

#### 検証指標・ゲート
- ロスレス一致率（Greedy 等価性 100%）および Dense モデルでの平均 Accept 長・実効 tok/s 向上。

---

### Priority 6（⑧・⑨）: 対角オンライン適応 ＋ Sleep-Cycle Engram 蒸留

#### 概要と狙い
長時間のコーディングセッション（OpenCode 等）や特定プロジェクト固有の文脈において、Sidecar v5 の最終判定層 `w_out`（`5×64 float = 1,280 B`）をセッション中に軽量適応させ（⑧）、セッション終了後のアイドル時間に失敗・成功ログからプロジェクト固有知識をオフライン蒸留する（⑨）。

#### 構造的な罠と対策
- **罠（標準 FP32 RLS の発散）**: 当初案の 16 KiB フル共分散行列による標準 RLS（逐次最小二乗法）は、FP32 でも連続更新で共分散行列の正定値性が崩れ、重みが発散するリスクが高い。また行列更新コードが WGP 0 の VGPR 予算を圧迫しやすい。
- **対策（対角 2 次モーメント＋`w_0` L2 アンカー）**:
  - フル $64 \times 64$ 共分散行列を廃止し、**対角 2 次モーメント $d \in \mathbb{R}^{64}$（256 B）**＋初期重みアンカー $\mathbf{w}_0$（1,280 B）＋現在重み $\mathbf{w}$（1,280 B）の合計 **約 2.8 KiB** で LDS 内に完結させる。
  - 更新式には初期重みへの引き戻し（L2 アンカー正則化 $\lambda (\mathbf{w} - \mathbf{w}_0)$）と更新ステップ幅クリッピングを組み込み、正定値性崩壊や破局的忘却を物理的に防止する。
  - 教師シグナルは OpenCode のビルド/テスト成否や REWIND 勝敗など検証済みフィードバックに限定する。
- **Sleep-Cycle Engram 蒸留（⑨）**: アイドル時に Priority 1（⑦）の二分探索ログとテスト通過軌跡を集約し、LoRA/Engram 層または Sidecar 重みをオフライン更新する。オンライン適応（⑧）の短期記憶を長期記憶へ昇格させる位置づけとする。

---

### 補足: 当初 9 案のうち統合・保留とした項目（③・⑥）

| ID | 原案 | 扱いと理由 |
| :---: | :--- | :--- |
| **③** | Mid-Token 分割（PC `16..19`）を活用した動的レイヤー/ループ制御 | `docs/mcu/failures.md` の `EXP-01` で、固定パス学習済みの Inkling-2（`is_varloop: false`）に対する物理ループ回数追加は位相干渉で失敗することが確認済み。動的計算配分は **Priority 2（④ 時分割フォーク）** と **Priority 4（② Router 動的 Top-10 拡張）** へ統合し、単独実装は見送る。 |
| **⑥** | 投機的ツール実行・先読みプリフェッチ | `shelf_gpu_mcu_reactive_execution.md` の知見より、帯域飽和中のバックグラウンド VRAM プリフェッチは R9700 では ROI が低〜負。ホスト側 I/O 隠蔽（OpenCode 連携でのファイル先読み等）は GPU-MCU ではなくハーネス側の責務として分離する。 |

---

## 4. 既知のデッドエンド（再発防止チェックリスト）

リポジトリの実績（`docs/mcu/failures.md`, `gpu_mcu_sidecar_report_and_transfer_guide.md`, `shelf_gpu_mcu_reactive_execution.md`）および構造レビューにより、以下のアプローチは採用しない。

1. **固定パス学習済みモデルへの物理ループ追加（`EXP-01`）**: `is_varloop: false` のモデルでは周期的位相干渉により品質が崩壊する。
2. **学習なしの EMA 隠れ状態ドリフト加算（`SD^2` Mode 2/3 型）**: コサイン類似度が `0.49 → 0.68` に上がっても、ドリフトはトークン・文脈依存であるため自然言語受容率が低下する。
3. **非ロスレス遅延検証ウィンドウ（`FLy` `W=1` 型）**: ターゲット確率マージンによるゲートなしでは事実誤認や多言語崩れが発生する。
4. **MoE における大規模バッチ Verify / `Park & Resume` / 多段 `DC-GDN`**: R9700 の GDDR6 640 GB/s 環境ではユニーク Expert 膨張による帯域ペナルティが利得を上回る。
5. **KV Evict を伴う SparseAttention からの REWIND 復元**: 破棄した KV は復元不能。必ず Full Write（遠方は Host Cold `RotG4` 退避）＋ Sparse Read に分離する。
6. **KV 埋め戻しのない後半層スキップ**: 後続トークンの参照先 KV/State が欠損して文脈が壊れる。
7. **非正則化 FP32 フル共分散 RLS**: 長期更新で正定値性が崩れ発散する。

---

## 5. 共通非機能要件・CI ゲートと次フェーズ着手順

### 共通非機能要件（全候補共通）
- **静的 WGP 0 配置**: 動的 CU マイグレーションを行わず、Control WGP 0 固定で FSM を実行する。
- **ゼロスピル保証**: すべての新規・変更カーネルで `vgpr_spill_count == 0`, `sgpr_spill_count == 0`, `private_segment_fixed_size == 0`, `uses_dynamic_stack == false` を HSACO 静的検査で通過させる。
- **デフォルト OFF の Opt-in 設計**: 既存推論パスへの影響ゼロを保証し、すべての新機能は ABI フラグで明示有効化する。
- **モデル別トポロジ分離**: Inkling-2（Looped + Short-Conv + SWA）、Qwen4（GDN + QSA + MoE）、Qwen3.8（Dense + WMMA M16）の物理特性に合わせた専用実装を維持し、過度な共通抽象化で帯域やレジスタを犠牲にしない。

### 推奨着手順（直近 3 スプリント）
1. **Sprint 1 — Priority 1（⑦）最小 PoC**: `Qwen4-35B-A3B` の MCU パス（`src/shelf/models/qwen4/model/mcu_batch_decode.hip` / `mcu_mtp_verify.hip`）へ 60 MiB GDN State スナップショット退避・復元と二分探索ループを組み込み、自動 PRM 教師データ生成パイプラインを稼働させる。
2. **Sprint 2 — Priority 2（④）最小差分実装**: `Inkling-2-Mini`（`mcu_decode.hip` + `micro_fsm_in_wgp_meta_guard.h`）に固定 2 スロット（`Slot 0` Anchor / `Slot 1` Winner）の時分割 Best-of-2 トーナメントを追加し、Sealed Val 100 / Code Hard と OpenCode 14 タスクで Pass@1 とレイテンシを実測する。
3. **Sprint 3 — Priority 4（②-A）学習不要ゲート検証**: MoE の低マージン層・難所トークン限定 `Top-8 → Top-10` 動的拡張を opt-in 実装し、4-bit 難所崩壊の抑制効果を測定。効果が確認でき次第、Priority 1 のログを用いた MALL 常駐 Router ロジット補正へ拡張する。

---

## 6. MuseGlimmer 1.5（30B Dense）向け適用評価・拡張検討（2026-12-21 追記）

本節では、第 1〜5 節の GPU-MCU チート候補および最新の自己投機・拡散デコード研究を、現行 `shelf` に実装済みの **MuseGlimmer 1.5（`muse_glimmer`）** へ適用する観点で再評価した検討結果を記録する。

### 6.1 MuseGlimmer 1.5 の物理特性と前提

| 項目 | 仕様・物理特性（`docs/developer/museglimmer.md` / `default_policies.md`） |
| :--- | :--- |
| **モデル構造** | **52 層 Dense**（EXL3-INT8 4bpw ≒ 14〜15 GB、`hidden=6656`, `intermediate=19968`, `vocab=202048`）。WMMA M16 により $M \le 16$ 行で重みロードをほぼ 1 パス共有可能。 |
| **1 層重み内訳** | 1 層 `484M` パラメータ（4bpw 約 242 MB）のうち、Attention（`q/k/v/gate/o`）が **85M（17.6%）**、SwiGLU FFN（`gate/up/down`）が **399M（82.4%）**。 |
| **Attention / KV** | **3:1 SWA / Global**（SWA 39 層 `sliding_window=2048` + Global 13 層 **NoPE**）、`q=32, kv=2, head_dim=128`、既定 `rotg4:k5v4`、`qk_scale_factor=3.87`。 |
| **状態・巻き戻し** | **Recurrent State ゼロ**（`gdn_key_heads=0`、Short-Conv なし）かつ線形 Paged KV（SWA リング上書き制約なし）→ 任意位置への巻き戻しコストが実質ゼロ。 |
| **現行実行経路** | **GPU-MCU 非対象**。通常 HIP Graph ＋ **DFlash2 外部ドラフター**（2.77B EXL3-INT8 ≒ 1.5 GB、`target_layer_ids=[1, 13, 25, 37, 49]`、`paged_verify_d128`）。 |

### 6.2 既存ロードマップ候補（①〜⑨）の適合度と「生の tok/s」仕分け

MuseGlimmer 1.5 において **生の出力スループット（tok/s）を直接押し上げられるのは実質 ①（動的 Sparse）と ⑤（LayerSkip / TriAD 化）の 2 本柱** であり、他は精度・Pass@1・教師収集・無駄トークン削減（総完了時間短縮）が主目的となる。

| 候補 | 生の tok/s | MuseGlimmer 1.5 での適合度・アレンジ方針 |
| :--- | :---: | :--- |
| **Priority 3（①）**<br>動的 SparseAttention × Hybrid KV | **上がる** | **◎ 長文実運用の重要柱**。長文コードベース＋DFlash2 Verify（$M=6..16$ 重み償却）および同時実行（`c >= 2`）で浮上する Global 13 層負荷を直接削減（6.3 節）。 |
| **Priority 5（⑤）**<br>LayerSkip-MCU（→ TriAD 化） | **上がる** | **△（従来型）→ ◎（TriAD 化）**。従来型は自己回帰 $1/r$ の天井で DFlash2 に劣るが、TriAD / DStreamer / Packed-SS 路線へ発展させると DFlash2 の上位互換を狙える（6.4 節）。 |
| **Priority 4（②-B）**<br>Dense 向け MALL 常駐 Rank-32 ブースター | 微減（< 2%） | **◎ 最有力（精度系）**。`hidden=6656` でも Rank-32 は約 850 KB/層（BF16）で MALL 常駐可能。GPU-MCU 化なしでも現行 HIP Graph へ導入可。 |
| **Priority 2（④）**<br>Best-of-2 潜在トーナメント | 微減〜減 | **◎（実装変形推奨）**。長い `to=self` 思考の Pass@1 底上げに有効。Dense は WMMA M16 で重み共有できるため、MoE 向け時分割 REWIND より **Prefix KV 共有の空間並列 `B=2`** の方が高速。 |
| **Priority 1（⑦）**<br>二分探索リワインド PRM 収集 | 変化なし | **○〜◎**。GDN 状態 0 B・SWA 上書き制約なしのため全モデル中最小コスト。ホスト制御＋DFlash2 でもオフライン収集可。 |
| **Priority 6（⑧・⑨）**<br>オンライン適応＋Sleep-Cycle 蒸留 | 変化なし※ | **○（中長期）**。ATEM ツール呼び出し等の長時間セッション向け（※Sidecar 早期停止による無駄トークン削減で総完了時間は短縮）。 |
| **補足（③・⑥）** | — | ③は非 Looped モデルのため非対象（ただし改造でループ化する場合は 6.6 節参照）。⑥はハーネス側責務。 |

### 6.3 長文コードベース実運用向け：NoPE Global 13 層の動的 SparseAttention（① 拡張）

- **なぜ長文実運用で必須になるか**:
  - 単発 AR（`c=1, M=1`）の単純バイト数比では 128K でも Global 13 層の KV Read は約 0.52 GiB（SWA 39 層込み約 0.55 GiB）だが、実運用のコード編集では **DFlash2 Verify（`M=6..16` 行で重み 14.5 GB を 1/6〜1/16 に償却）＋同時実行（KV は `c` 倍）＋`rotg4:k5v4` 復号・オンライン softmax 実時間コスト＋Prefill $O(L^2)$** が重なり、Global 13 層が明確なボトルネックになる。
- **MuseGlimmer 1.5 固有の設計ポイント**:
  - 元モデルに学習済み Indexer 重みはないが、**Global 13 層は NoPE（位置回転なし）かつ `kv_heads=2`** のため、ページ単位の静的要約メタデータを極めて軽量に作れる。
  - `qk_scale_factor=3.87` により Attention が 1 トークン（関数・型定義等）に鋭く尖りやすいため、ページ平均キーではなく **学習不要の Quest 型ページ `min/max` バウンド**（または 13 層向けの軽量蒸留 Indexer）を採用する。
  - **難易度連動の動的 Top-K**: 粗スコア分布（Min-P / Top-P 的な散らばり）から必要ページ数 `active_k` を層ごと・トークンごとに自動伸縮し、DFlash2 Verify の `M` 行で選んだ **Unique Pages の和集合** で KV ロードを共有する。
- **通常 HIP Graph と GPU-MCU の境界**:
  - **動的 Top-K（安全弁付き Lossy）**: Kernel 1 がデバイス上の `active_k` とページリストを書き、固定グリッドの Split-K Attention Kernel 2 が `active_k` を読んで余剰 CTA を即 `return` する **Device-Driven Count パターン**により、**通常 HIP Graph のまま CPU 往復ゼロで成立**する。
  - **異常検知後の途中 REWIND → Full 引き直し（準ロスレス救済）**: ここは **GPU-MCU の領域**。なお、**Draft 側（Global 4 層等）のみ動的 Sparse・Verify 側は Full** にすれば通常 HIP Graph のまま数学的 100% Lossless になる。

### 6.4 投機実行アーキテクチャ比較：DFlash2 vs LayerSkip-MCU vs TriAD / DStreamer / Packed-SS

- **従来型 LayerSkip-MCU 単独 vs DFlash2**:
  - 従来型 LayerSkip-MCU は前半層比率 $r$ を 1 トークンずつ逐次自己回帰ドラフトするため、受理率 100%・$K \to \infty$ でも速度上限が **$1/r$（50% 退出で理論上限 2.0x・実効 1.4〜1.6x）** で頭打ちになり、前半・後半の非同期 KV ズレも抱える。
  - 1 パス並列ドラフトの DFlash2（理論上限 $\approx L_{\text{acc}} / 1.1$）が単独投機アーキテクチャとして構造的に優位。
- **DFlash2 ＋ VerifyLayerSkip-MCU（階層化 Verify）のコスパ評価**:
  - Verify を前半 26 層×4 回＋後半 26 層一括（$M=16$）にすれば理論上 Verify 重みを約 34% 削減できるが、現行 `Muse-Glimmer-1.5-30B-assistant` が **`target_layer_ids=[1, 13, 25, 37, 49]`** に依存しているため、**DFlash2 前半タップ再学習＋Mid-exit 学習＋非同期 KV 埋め戻し実装** の 3 重コストが発生し、最もコスパが悪い。
- **TriAD / DStreamer / Packed-SS 系統の比較（外部ドラフター不要・モデル内並列拡散）**:

| 手法（出典） | 核心構造 | MuseGlimmer 1.5 × R9700 との相性 |
| :--- | :--- | :--- |
| **TriAD**<br>（`arXiv:2612.29567`） | 凍結本体＋後半サブセット層（FFN 1 層おきスキップ、Attention 全維持）＋切替 LoRA＋Prefix KV 再利用で 1 パス並列拡散ドラフト。 | **◎ 構造相性が抜群**。FFN が 82.4% のため後半 12〜16 層＋FFN 間引きでドラフト重みが **1.7〜2.3 GB**（DFlash2 1.5 GB に肉薄）まで縮み、3:1 SWA のおかげで後半 16 層中 Global は **わずか 4 層**。外部 2.77B 分の VRAM も節約。 |
| **DStreamer**<br>（`arXiv:2612.04814`） | モデル内単一パス拡散アダプタ＋Prefix KV 再利用（ドラフト KV ゼロ）。Consistency Distillation 初期化 → **Acceptance-Aligned RL**（受理長直接最大化）＋オンライン追従（DStreamer++）。 | **◎ 学習手法・高並列耐性が最強**。TriAD の物理軽量構造と DStreamer の Acceptance-Aligned RL 学習を掛け合わせるのが最も強力。 |
| **Packed-SS**<br>（*One Call Ahead*, 2026/10）<br>**TiDAR**（`arXiv:2511.08923`） | カスタム Attention マスクにより、AR Verify（$M$ 行）と次ブロック並列拡散 Draft（$K$ 行）を線形サイズで **単一フォワードパス（1 コール）にパック**。 | **◎◎ Dense WMMA M16 で最大効果**。$M+K \le 16$ に収めれば **ドラフト側の追加重みロード自体が実質ゼロ** になる（同一重み自己投機前提のため別重み DFlash2 単体では重み削減不可）。 |
| **DFlare**（`arXiv:2606.02091`） | 外部 DFlash の各ドラフト層へ複数ターゲット層を層別融合（+5〜11%）。 | ○（外部モデル型の正統強化。VRAM 節約は不可）。 |
| **CLaSp / Swift / FlexEE** | 学習ゼロの層スキップ自己投機。 | △（逐次ドラフト $1/r$ の壁が残る）。 |
| **LoopFlash**（2026/12） | ドラフト位置 LoRA＋浅いループでの並列自己ドラフト。 | MuseGlimmer 非対象（`Inkling-2-Mini` や 6.6 節のループ改造モデルに適合）。 |

- **GPU-MCU の要否（CPU 往復との比較）**:
  - 30B Dense の 1 Verify は約 23〜25 ms と重いため、1 ラウンドあたり 0.3〜1.0 ms の CPU 往復ロスは **2〜4% 程度**。TriAD / DStreamer / Packed-SS による生の tok/s 向上自体は **GPU-MCU 必須ではなく、現行通常 HIP Graph 経路のまま 95% 以上の性能を回収可能**。

### 6.5 新規学習コストを抑えた現実解と R9700 1 枚での限界突破構成

30B 本体での TriAD / DStreamer 蒸留が重い場合、コピードラフト（Online N-gram）に頼らず **新規生成そのものの速度を押し上げる現実解** は以下の 2 段階となる。

1. **学習ゼロ・最短ルート（既存 MuseGlimmer 1.5 ＋ 既存 DFlash2 そのまま）**:
   - **DFlash2 `tree_budget=16` 最適化**: Dense WMMA M16 の余剰枠（`M=8..16`）を N-gram ではなく DFlash2 確率分布の Top-2 分岐ツリーで埋め切り、新規生成の途中棄却を救済。
   - **FFN 3.0〜3.25 bpw 配分**: 既存 `shelf_quantize.py --projection-bpw` で Attention（17.6%）を 5〜6 bpw 保護したまま FFN（82.4%）だけ 3〜3.25 bpw 化し、全パスを +20〜25% 高速化（14.5 GB → 11〜12 GB）。
   - **NoPE Global 13 層の学習不要 Quest 型動的 Sparse**: 長文 `M=16` Verify の失速防止。
2. **軽量学習ルート（30B TriAD より 1 桁軽い）**:
   - すでに拡散モデルとして学習済みの **既存 2.77B DFlash2 アシスタントのみに LoRA を貼って DStreamer 流の On-policy 蒸留／Acceptance-Aligned RL** を適用（推論ランタイム無改造で新規生成の受理長を直接伸長）。あわせて `block_size=16` 拡張または擬似特徴量ブリッジにより `M=16` をモデル予測で使い切る。
3. **参考：R9700 1 枚（640 GB/s）で RTX 5090 DFlash2 級（300〜360 tok/s）を狙う掛け算上限**:
   - AR（`M=1`）単体のスキップ連打で 4〜5 倍は品質崩壊のため不可（単体スキップ実用上限は 1.4〜2.0 倍）。
   - 射程圏内に入れるには、**① 横方向（TriAD/DStreamer ＋ Packed-SS で ~200 tok/s）× ② 縦方向（GPU-MCU Sidecar 厳格ゲートによる適応 Verify スキップ［定型ブロックのみ TriAD 拡散爆走 → 難所または $M=16$ で一括 KV 埋め戻し］で ~300+ tok/s）× ③ 重み密度（FFN 3bpw ＋ MALL 常駐難所ブースター ②-B で 350〜400 tok/s 射程）** の 3 段掛け算が必要。

### 6.6 GPU-MCU ならではの「真のチート」再整理と、可変ループ化モデル改造路線

- **通常 HIP Graph（CPU 往復）では原理的に破綻し、GPU-MCU のみで成立する本質的チート**:
  1. **空間ではなく「時間」で分岐するサブミリ秒 GPU 内 REWIND**: ⑦ 二分探索 PRM 収集、④ MoE 時分割 Best-of-2 トーナメント。
  2. **フォワードパス途中（層間）での動的 PC ジャンプによる計算削減・撤退・救済**:
     - **内部状態の収束判定による動的 FFN（82.4%）スキップ**: Attention（17.6%）は通して KV を正常更新しつつ、重みの大半を占める FFN だけを層ごとに数 µs の PC ジャンプで飛ばす（KV 欠損ゼロ・埋め戻し不要・空打ち launch ゼロ）。
     - **適応フラッシュ付き Coda スキップ**、**① 異常検知後の即 REWIND Full 引き直し**、**Sidecar 常駐ガードによる即 Abstain / Stop**。
- **モデル改造としての可変ループ化（`varloop` × GPU-MCU）**:
  - モデル自体の継続学習・蒸留改造まで踏み込むなら、**可変ループ化 × GPU-MCU** は通常フレームワーク（固定 Graph 前提）に対する最強の差別化路線になる。
  - **物理制約と必須設計（3 点）**:
    1. **可変ループ ＋ `LoopFlash` が必須**: 30B Dense 級は 1 層約 242 MB で 64 MB MALL に入らないため、固定 3 ループ化は VRAM を 1/3 に減らすが tok/s は不変。速度を伸ばすには「平易トークン＝1 ループ即抜け、難所＝3〜4 ループ」の動的深さ制御（GPU-MCU PC ジャンプ）および `LoopFlash`（1 ループ並列自己ドラフト → 3 ループ一括 Verify）が必須。
    2. **位相干渉（`EXP-01`）回避のための「ループ別 MALL 常駐 LoRA＋専用 Norm」**: 物理 Core 重みを共有しつつ、ループ回数 `k=1..4` ごとに数 MB の MALL 常駐 LoRA を GPU-MCU で切り替える（追加 DRAM 帯域ほぼゼロ）。
    3. **早期終了時の KV 欠損を防ぐ「Shared-KV ループ」**: 改造時点で「1 ループ目のみ KV を書き込み、2〜3 ループ目は同一物理層の KV を共有参照する」構造にすれば、何ループ目で抜けても KV に穴が空かず長文 KV 容量も 1/3 に圧縮できる。
