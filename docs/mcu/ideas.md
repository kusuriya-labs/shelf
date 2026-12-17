# `shelf` GPU-MCU 実装候補・アイデア集（RDNA4 `gfx1201`）

対象アーキテクチャ: AMD RDNA4（`gfx1201` / 32 WGP、常駐 MCU＋共有 WGP 0 モデル `SHELF_MCU_SHARED_WGP=1`）

本ドキュメントは、GPU-MCU アーキテクチャ特有の優位性を活かした実装候補・発展施策・進捗状況を**目的（効く領域）別の 7 カテゴリ**に整理して集約したものである。既存の本体重み・既存ドラフターのまま**追加学習不要（トレーニングフリー）**で実装可能な施策に絞り込んでいる。GPU-MCU 自体の設計・現行実装の詳細は [architecture.md](architecture.md) を参照。

---

## 前提となるアーキテクチャの非対称性

`shelf` の GPU-MCU（R9700: 共有 WGP 0 常駐モデル `SHELF_MCU_SHARED_WGP=1`、および専有 1 WGP / 2 CU MCU + 31 WGP / 62 CU Worker 構成。`SHELF_MCU_MTP` での `Qwen4-35B-A3B-EXL3-INT8-4bpw` 実績 `280.03 tok/s`）は、通常の HIP カーネル最適化とは異なる 2 つの構造的優位性を持つ。

1. **ホスト往復 0 µs の制御プレーン**: MCU WGP 上の FSM が AQL パケット書換え・分岐・ループ・ハードウェアドアベル起動を GPU 完結で実行できる。
2. **Verify 裏の「約 7〜8 ms/rnd の無料シャドウ実行枠」**: Worker が Target Verify を回している間、MCU の 1 WGP（256 スレッド + 128 KB LDS）はほぼ `WaitChain` で待機しており、クリティカルパスに 0 µs で並行作業を差し込める。

---

## カテゴリ別インデックス

| カテゴリ | 主に効く領域 | 完了 | 未着手・進行中 | 残 P0 / P1 件数 |
| :--- | :--- | :---: | :---: | :---: |
| **A. 推論速度（単体 `tok/s`・制御遅延・帯域削減）** | 単一要求のスループット上限・AQL バリア／バブル削減・HeadScreen / MALL 帯域圧縮 | 3 件 | 7 件 | P0: 2 / P1: 2 |
| **B. 投機的デコードの高度化** | 1 ラウンド受理長の拡大・結合分布/OT 検証・動的ツリー・マルチドラフター・非 MTP / バッチ拡散 | 1 件 | 12 件 | — |
| **C. 長文コンテキスト（長文速度・長文精度・KV 効率）** | 16K〜128K+ での QSA / LSH 帯域圧縮・2bit/4bit 混合量子化・自律 KV 回収・動的トークンマージング | 0 件 | 10 件 | — |
| **D. 生成品質・推論精度・探索アルゴリズム** | 確率サンプリング解放・Thinking 制御・ハルシネーション抑止・高精度ルーティング・自律巻き戻し | 0 件 | 8 件 | P1: 2 |
| **E. 構造化出力・Tool Calling・制約生成** | JSON Schema / Regex 一般化・強制注入・ノー・ドラフト多択投機 | 0 件 | 3 件 | — |
| **F. サービング・マルチリクエスト・バッチ制御** | `shelf-server` の SSE 低遅延・無停止バッチ・KV オンデマンド確保・小バッチ投機・MLFQ 優先制御 | 2 件 | 7 件 | P1: 2 |
| **G. マルチ GPU・大容量モデルオフロード** | TP / EP の通信完全隠蔽・32 GB 超モデルの PCIe ゼロコピー先読み | 0 件 | 2 件 | — |

### 優先度クイックガイド（残 P0 / P1 着手候補）

- **P0（最優先・基盤遅延削減）**: **A-1** 同居上限 4 CTA 検証（優先度制御は完了） / **A-3** `HeadScreen` `Pick`/`Dedup` の In-WGP 吸収（`PLE Gather` 継続側は完了）
- **P1（単体速度・実用化直結）**:
  - 推論速度・投機: **A-6** 棄却行 `RefineArgmax` 早期打ち切り（動的 `hot` 圧縮は完了） / **A-7** Verify 側 `RotatePrep`・`Bit2 FwdR1` 融合（Draft 側 `RotatePrep` 融合は完了）
  - 品質・サンプリング: **D-1** 投機結合の対象拡張（確率サンプリング・`1<=top_k<=64` Gumbel-Max Coupling は完了） / **D-2** `ja_langmix_guard`・`logit_bias` 常駐化
  - サービング基盤: **F-1** `SCOPE_SYS` 即時配信＋Stop マッチャ / **F-3** Continuous Batching 無停止化（自律複数歩デコードは完了）
- **完了済み P0 / P1 / P2**: **A-2**（Deadline-Guided `s_sleep`） / **A-4**（終了テール無バリア並列化＋In-WGP 吸収） / **A-5**（Draft Hot-Vocab・既定 ON） / **B-1**（弾性ドラフト深度・Opt-In） / **F-2**（Paged KV GPU フリーリスト・既定 ON） / **F-6**（Batched GPU-MCU MTP `c=1..16`・既定 ON）

---

## A. 推論速度（単体 `tok/s`・制御遅延・帯域削減）

| ID | Priority | 状態 | テーマ | 主な対象ファイル | 難易度 | 期待インパクト・効果 |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **A-1** | **P0** | 一部実装（優先度制御済） | 共有 WGP 0 の制御優先度化＆同居枠最適化 | `aql.hip`, `micro_fsm.hip`, `cu_partition.hip` | 低〜中 | 共有 WGP での制御遅延低減と高密度化 |
| **A-2** | **P0** | 完了 | `wall_clock64()` 予測ベースの Deadline-Guided `s_sleep` | `micro_fsm_run_once.h` | 低 | 同居 Worker 干渉を抑えつつ主要バリアの起床オーバーシュートを 10〜15 µs → 1 µs 未満へ圧縮 |
| **A-3** | **P0** | 一部実装（PLE 継続側済） | `HeadScreen`（`Pick` / `Dedup`）と `PLE Gather` の In-WGP 吸収 | `mcu_mtp_verify.hip`, `micro_fsm_in_wgp_router.h` | 中 | 1 ラウンド 6〜10 回の微小ディスパッチ・AQL バリア（20〜40 µs/round）とコールドスタートを削減 |
| **A-4** | **P0** | 完了 | ループ終了テール（`co_rollback` / `co_gdn_commit` / `co_copy_hidden`）の無バリア並列化＋In-WGP 吸収 | `mcu_mtp_verify.hip`, `micro_fsm_in_wgp_router.h` | 低 | `shelf-server`（既定 `BURST=8`）や `c=1 ↔ c>=2` 切替時に頻発する終了テールの直列ロスを削減 |
| **A-5** | **P1** | 完了（既定 ON） | Draft 専用「Session Hot-Vocab 1段目ショートリスト」 | `mcu_mtp_verify.hip`, `micro_fsm_in_wgp_router.h` | 中 | Draft 段の `lm_head` HBM 読込量を最大 1/64 へ削減（出力品質劣化ゼロ） |
| **A-6** | **P1** | 一部実装（動的 `hot` 圧縮済） | Target `HeadScreen` の動的 `hot` ブロック圧縮＋棄却行 `RefineArgmax` 早期打ち切り | `head_screen.hip`, `mcu_mtp_verify.hip`, `micro_fsm_in_wgp_router.h` | 低〜中 | 高確信行の精査 HBM 読込削減と `draft0` 棄却時の後続行計算スキップ |
| **A-7** | **P1** | 一部実装（Draft 側 `RotatePrep` 融合済） | Draft 経路の `co_mtp_draft`＋`RotatePrep`＋`Bit2 FwdR1` 融合 | `mtp_draft_megakernel.hip`, `mcu_verify_megakernel.hip`, `mcu_mtp_verify.hip` | 中 | 1 ラウンド最大 4 回のフル GPU バリアと隠れ状態 VRAM 往復を消去し Draft 起動コストを最小化 |
| **A-8** | **P2** | 未着手 | `wall_clock64()` 自律テレメトリによるオンライン自己チューニング | `micro_fsm_run_once.h`, `micro_fsm_in_wgp_router.h` | 中 | コード・散文・Thinking 混在での固定閾値ロス解消 |
| **A-9** | **P2** | 未着手 | 頻度順 HeadScreen ブロック配置＋ノルム上界による Branch-and-Bound 早期打ち切り | `mcu_mtp_verify.hip`, HeadScreen 語彙表・カーネル群 | 中〜高 | MALL 常駐ヒット率向上と、Target Verify でも厳密性 100% のまま後半ブロック走査を早期打ち切り |
| **A-10** | **P3** | 未着手 | MCU 主導の能動的 MALL（64 MB）プリウォーム | `micro_fsm_run_once.h`, `micro_fsm_in_wgp_router.h` | 低〜中 | 小型高再利用テンソル先読みによる帯域端の底上げ |

### A-1. `[P0]` 共有 WGP（WGP 0）の制御優先度化＆同居枠の最適化

- [x] **Control 用 AQL キューのハードウェア優先度引き上げ（実装済み）**
  - `src/shelf/runtime/gpu_mcu/infrastructure/aql.hip` の `GpuMcuAqlQueue::create` / `create_with_mask` に `AqlQueuePriority` を追加し、`micro_fsm_host.h` から Control キューへ `HSA_AMD_QUEUE_PRIORITY_HIGH` を設定（非対応時はフォールバック）。
- [x] **MCU 側の動的 Wave 発行優先度（`s_setprio`）導入（実装済み）**
  - `src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_run_once.h` / `micro_fsm_control.h` に `mcu_set_wave_prio<3>()` / `mcu_set_wave_prio<0>()` を導入し、`WaitChain` 等の待機ループ突入時は優先度 0、制御・AQL 発行・In-WGP 処理時は優先度 3 へ動的切替。
- [ ] **常駐 FSM の VGPR / LDS 棚卸しと同居上限の検証**
  - `shelf_gpu_mcu_fsm_kernel` の `vgpr_count` / 静的＋動的 LDS バイト数を精査し、`spill=0` を維持したまま WGP 0 の Worker 同居上限（現行 `cu_partition.hip` で `3 CTA` 固定）を `4 CTA` へ引き上げ可能か検証する。
  - 変更がある場合は `cu_partition.hip` および `formal/gpu_mcu/ShelfMcu/CuPartitionCoop.lean` の容量モデルを同期更新する。

### A-2. `[P0]` `wall_clock64()` 予測ベースの Deadline-Guided `s_sleep`（`WaitChain` 遅延削減）

- **背景**: 従来の `WaitChain` は `s_sleep(2) → s_sleep(16) → s_sleep(127) × 4` の指数バックオフで待機しており、最長段では 1 回の待機粒度が約 3.2 万サイクル（10〜15 µs）に達していた。
- [x] **フェーズ別 EMA 実行時間に基づく 2 段階スリープ制御（実装済み）**
  - `micro_fsm_run_once.h` の `mcu_wait_chain_counter` に `wall_clock64()` と `wait_ema[64]` を導入し、`coarse_end`（EMA の 7/8）までは残余時間に応じた長 `s_sleep`、`fine_end` までは `s_sleep(1)` で細粒度ポーリングする 2 段階待機を実装済み。

### A-3. `[P0]` `HeadScreen`（`Pick` / `Dedup`）と `PLE Gather` の In-WGP 吸収（AQL バリア削減）

- **背景**: `mcu_mtp_verify.hip` では `RotatePrep → FwdR4 → Pick → Dedup → RefineArgmax` と Draft 側の各段が個別の Worker AQL ディスパッチ＋ハードウェアバリアとして並んでいる。
- [x] **`PLE Gather` の継続ループ側 In-WGP 吸収（実装済み）**
  - 自律ループ継続時の `PLE Gather` は `bg0`〜`bg2` の In-WGP 処理へ統合済み（計画ノードから個別 `km_ple_gather` ディスパッチを除去）。
- [ ] **`HeadScreen`（`Pick` / `Dedup`）の MCU WGP 吸収**
  - 計算量が極小な `Pick`（var 4） / `Dedup`（var 5）（数百ブロックの上位抽出・重複排除）を Worker 起動から MCU WGP（256 スレッド＋128 KB LDS）の In-WGP 処理へ吸収する。
  - 1 ラウンドあたりの微小カーネル起動・AQL バリアのバブルと小グリッドのコールドスタート削減量を実機計測する。

### A-4. `[P0]` ループ終了テール（`co_rollback` / `co_gdn_commit` / `co_copy_hidden`）の無バリア並列化＋In-WGP 吸収

- **背景**: 従来の `mcu_mtp_verify.hip` 終了経路では、`co_rollback`・`co_gdn_commit`・`co_copy_hidden` が独立したメモリ領域を触るにもかかわらず `kHwBar` 付きで直列実行されていた。
- [x] **`co_copy_hidden` の In-WGP 吸収と `co_rollback` / `co_gdn_commit` 同時実行（実装済み）**
  - `co_copy_hidden` を `micro_fsm_in_wgp_router.h` の `mcu_in_wgp_mtp_accept_copy_hidden` へ吸収済み。
  - `mcu_mtp_verify.hip` の終了経路（`pc=44..47`, `pc=59..62`）で `co_rollback`（Lane 0）と `co_gdn_commit`（Lane 1・`kHwNoBarSigLane1`）を無バリア並列実行化済み。

### A-5. `[P1]` Draft 専用「Session Hot-Vocab 1段目ショートリスト」（Draft LM Head の帯域削減）

- **背景**: 現行の `MtpDraft` は `bit2` 化しても毎ステップ（`draft0..2`）で 262K 語彙全体を走査する。一方、実ワークロード（コード・日本語・JSON）の 9 割前後は「プロンプト出現語＋直近生成語＋高頻度上位 2K〜4K 語」に集中する。
- [x] **Verify 裏でのセッション内アクティブ語彙表の維持（実装済み・既定 ON）**
  - `McuDraftHotVocabState`（`SHELF_MCU_DRAFT_HOT_VOCAB` 既定 ON、既定 32 ブロック）により、Verify 裏でセッション内アクティブ語彙ブロック表を維持し、Draft 1 段目で Hot-Vocab のみを先行評価する経路を `mcu_mtp_verify.hip` / `micro_fsm_in_wgp_router.h` に実装済み。
- [x] **マージン判定による全語彙 `HeadScreen` スキップと厳密フォールバック（実装済み・既定 ON）**
  - 1 位−2 位マージン判定（`SHELF_MCU_DRAFT_HOT_MARGIN` 既定 `5.0` / `_DROP` 既定 `3.0`）で高確信時は全語彙 `HeadScreen` をスキップし、低マージン時のみ全語彙 `HeadScreen` へフォールバック（Gumbel-Max Coupling 時は安全側で無効化）。

### A-6. `[P1]` Target `HeadScreen` の動的 `hot` ブロック圧縮＋棄却行 `RefineArgmax` の早期打ち切り

- **背景**: 従来の `HeadScreen` は各行に対して固定数の `hot` ブロックを精査し、全 $M$ 行分の `RefineArgmax` を一括で回していた。
- [x] **高確信行に対する動的 `hot` ブロック圧縮（実装済み・既定 ON）**
  - `head_screen.hip` の `prune_cfg` および `mcu_mtp_verify.hip`（`SHELF_MCU_HS_MIN_HOT` 既定 `4`、`SHELF_MCU_HS_PRUNE_GAP` 既定 `6.0`）により、粗スコア 1 位−2 位ギャップが大きい行の精査ブロック数を動的に圧縮済み。
- [ ] **`draft0` 棄却時の後続行 `RefineArgmax` 早期打ち切り**
  - Row 0 の `RefineArgmax` 結果を MCU が先に評価し、`draft0` が外れた時点で後続行（Row 1..3）の `RefineArgmax` と状態更新を即打ち切る。

### A-7. `[P1]` Draft 経路の `co_mtp_draft`＋`RotatePrep`＋`Bit2 FwdR1` 融合（バリア＆往復削減）

- **背景**: 従来の `h_plan`（`pc=0..28`）では、Draft 1 歩ごとに `co_mtp_draft` → `co_hs_rot_prep`（48 blocks）→ `co_hs_fwd_r1`（1,940 blocks）→ `co_hs_pick`（3 blocks）→ `co_hs_refine_argmax`（96 blocks）と 5 本のカーネルを `kHwBar` で直列実行していた。`M=1` の Draft 隠れ状態はわずか 1 ベクトル（数 KB）であるにもかかわらず、毎歩「VRAM 書出 → バリア → `RotatePrep` 読込・書出 → バリア → `FwdR1` 読込」が発生していた。
- [x] **`co_hs_rot_prep` の `co_mtp_draft` 末尾融合（実装済み）**
  - `mtp_draft_megakernel.hip`（`shelf_gpu_mcu_qwen4_35b_mtp_draft_fp8`）末尾へ LDS 追加なしの wave32 レジスタシャッフル FWHT-128 `rotate_prep`（`hidden == 2048`、`spill=0`・`VGPR=119`・`SGPR=66`）を融合し、`mcu_mtp_verify.hip` で独立 `rotate_prep` AQL ノード（`h_bind[3]`, `h_bind[13]`）を無効化済み（1 ラウンドあたり 2〜3 回の独立 `rotate_prep` ディスパッチおよびフル GPU バリアを削減）。
- [ ] **`co_hs_rot_prep` の `co_verify_*` 末尾融合**
  - Target Verify 側（`co_verify_*`）の末尾にも `co_hs_rot_prep` を融合し、残るフル GPU バリアと隠れ状態の VRAM 往復を削減する。
- [ ] **`Bit2 FwdR1` を含む Draft 1 メガカーネル化の検討・検証**
  - `spill=0` および共有 WGP 常駐容量を維持したまま `Bit2 FwdR1` まで 1 メガカーネル化できるか検証し、Draft 側の起動コスト最小化と E2E `tok/s` 改善幅を計測する。

### A-8. `[P2]` `wall_clock64()` 自律テレメトリによるオンライン自己チューニング

- [ ] **LDS 内軽量 EMA テレメトリの実装**
  - `micro_fsm_run_once.h` で `wall_clock64()` を用いて 1 ラウンドの経過サイクル・受理トークン数・実効 `tok/ms`・`d0/d1` 受理率を LDS の EMA 変数へ記録する（ホスト同期なし）。
- [ ] **閾値・パラメータのオンライン適応制御**
  - 実効 `tok/ms` を報酬とするヒステリシス付き EMA 制御（または軽量バンディット）を MCU 内に追加し、`DynK` 閾値（`th1`, `th3`）や `draft_hot`、MoE 疎密閾値をワークロード変化（散文 ↔ コード ↔ Thinking）に応じて自動調整する。
- [ ] **診断出力と A/B 評価**
  - 終了時にのみ統計サマリをホストへ書き出すオプトイン環境変数（例: `SHELF_MCU_AUTOTUNE_STATS=1`）を用意し、固定閾値との E2E `tok/s` 差を計測する。

### A-9. `[P2]` 頻度順 HeadScreen ブロック配置＋ノルム上界による Branch-and-Bound 早期打ち切り

- **背景**: `co_hs_fwd_r4` / `co_hs_fwd_r1`（1,940 blocks）は現在 262K 語彙をトークン ID 順に全走査している。
- [ ] **コーパス高頻度順の `bit2` / `bit3` 語彙ブロック再配置**
  - 初期化時に構築する `bit2` / `bit3` 語彙表をコーパス高頻度順にブロック並べ替えし、出現頻度の高い上位 16K〜32K 語を先頭ブロック群へ集約することで、64 MB MALL への常駐ヒット率を引き上げる。
- [ ] **ブロック重み最大ノルムによる厳密 Branch-and-Bound 早期打ち切り**
  - 各ブロックの重み最大ノルム $\Vert W_b \Vert_{\max}$ を事前計算しておき、先頭の頻出ブロック群で高い 1 位ロジットが確定した時点で「残りブロックの理論上界（$\Vert h \Vert \cdot \Vert W_b \Vert_{\max}$）が現在の 1 位を超えない」と判定できた場合、Target Verify でも数学的な厳密性を 100% 保ったまま冷たい後半ブロックの走査を早期打ち切りする。

### A-10. `[P3]` MCU 主導の能動的 MALL（64 MB）プリウォーム

- [ ] **Worker 帯域非飽和区間での小型高再利用テンソル先読み**
  - 現行の受動的 MALL 保護（Draft 重みを `RT`、Verify / HeadScreen の非再利用 `84.2 MB` を `TH_LOAD_NT` に分離）の発展形として、Worker がメモリ帯域を使い切らない区間（GDN recurrence 終盤やバリア待ち直前）に、MCU WGP が次層・次ラウンドの小型高再利用テンソル（Router、`Shared Expert`、`PLE`、Draft 重み）へ `RT` ダミーロードを打って MALL へ先読みする。

---

## B. 投機的デコードの高度化（受理長拡大・並列先走り・非 MTP 展開）

| ID | Priority | 状態 | テーマ | 主な対象ファイル | 難易度 | 期待インパクト・効果 |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **B-1** | **P1** | 完了（Opt-In） | 弾性ドラフト深度（Elastic `K=1..5`）による EXL3 帯域余剰の使い切り | `mcu_mtp_verify.hip`, `micro_fsm_in_wgp_router.h`, `mtp_drafter.cpp` | 中 | 高確信区間の 1 ラウンド受理数を 3.x → 4.5〜5.5 へ引き上げ単体 `tok/s` 上限を拡大 |
| **B-2** | **P2** | 未着手 | 2 本目 Worker AQL キューによる低占有テール（`RefineArgmax` / `PLE`）と投機 `Draft0` の並列オーバーラップ | `aql.hip`, `micro_fsm_run_once.h`, `mcu_mtp_verify.hip` | 中〜高 | 低占有区間（`Pick`/`Dedup`/`PLE`/`RefineArgmax`）の空き WGP で次ラウンド `PLE`/`Draft0` を先走り並列実行 |
| **B-3** | **P2** | 未着手 | 固定 Verify 予算内での「鎖 ↔ ツリー」毎ラウンド動的変形（Adaptive Tree Topology Morphing） | `mcu_mtp_verify.hip`, `micro_fsm_in_wgp_router.h` | 中〜高 | 毎ラウンドの確率分布に応じ深さ vs 幅の期待受理長を最大化（高確信は細長い鎖、高エントロピーは扇型ツリー） |
| **B-4** | **P2** | 未着手 | Speculative Speculative Decoding（SSD, 2026）— Verify 結果自体を投機する並列先走り | 補助 Worker AQL キュー, `micro_fsm_run_once.h`, `mcu_mtp_verify.hip` | 高 | Verify 裏で受理／棄却回復（fan-out $F$）の次 Draft を並列先走りし、単機で直列 Draft 待ちをさらに圧縮 |
| **B-5** | **P2** | 未着手 | Block Verification（Google Research, 2024）— 「結合分布 DP」によるロスレス受理長の理論上界突破 | `include/shelf/runtime/gpu_mcu/sampling/*`, `micro_fsm_in_wgp_router.h` | 中 | `K=3..5` の結合確率逆方向 DP と残差再構成を LDS 数 µs で完結させ、100% ロスレスのまま期待受理長を底上げ |
| **B-6** | **P2** | 未着手 | SpecTr（NeurIPS 2023/2024）— 最適輸送（OT）による複数ドラフト候補の最適受理 | `include/shelf/runtime/gpu_mcu/sampling/*`, `micro_fsm_in_wgp_router.h` | 中 | `InWgpMtpAccept` の LDS 内で軽量逐次 OT カップリングを解き、`temp > 0` ミニツリー受理率を理論上限近くへ引き上げ |
| **B-7** | **P2** | 未着手 | DySpec / Dynamic Depth Decoding（DDD, 2025）— 動的ツリー構築＋確率積ベースの深さ打ち切り | `mcu_mtp_verify.hip`, `micro_fsm_in_wgp_router.h` | 中〜高 | 確率積ソート・枝刈り・極小ツリーマスク生成を 128 KB LDS 内で 0 µs 完結させ、固定深さツリーを超える高速化を達成 |
| **B-8** | **P2** | 未着手 | マルチドラフター動的アンサンブル（0-Host オンラインバンディット切替） | `micro_fsm_run_once.h`, `micro_fsm_in_wgp_router.h` | 低〜中 | Shadow N-gram / MTP / SparseSpec / DFA 強制注入を直近「受理数/サイクル」で毎ラウンド 0 µs 自動切替 |
| **B-9** | **P3** | 未着手 | 非 MTP モデル向け投機制御の MCU 化（DFlash2 / 外部小型ドラフター・Draft Forest） | `dflash2_spec_decoder.cpp`, `speculative_budget.cpp`, `micro_fsm_run_once.h`, `micro_fsm_in_wgp_router.h` | 高 | MTP 非搭載モデル（Qwen3.8-27B 等）でも GPU 完結の 0-Host 投機ループを実現 |
| **B-10** | **P3** | 未着手 | Lookahead Decoding（Jacobi 反復並列デコード）の 0-Host 完結 | `micro_fsm_run_once.h`, `micro_fsm_in_wgp_router.h` | 高 | 収束判定・N-gram プール・2D マスク書換えを MCU 完結させ、ドラフター非搭載モデルでも並列デコードを実現 |
| **B-11** | **P3** | 未着手 | ブロック拡散（`dflash2` 等）の「信頼度閾値ベース動的アンマスク＆再マスク」 | `dflash2_spec_decoder.cpp`, `micro_fsm_run_once.h`, `micro_fsm_in_wgp_router.h` | 中〜高 | 確信度閾値超え位置の一括アンマスク・残存圧縮・ゼロ残数早期打ち切りを MCU 完結させ拡散ステップ数を大幅削減 |
| **B-12** | **P3** | 未着手 | バッチ・ブロック拡散の「シーケンス別・動的トークン間引き」（2026） | `dflash2_spec_decoder.cpp`, `micro_fsm_in_wgp_router.h`, Ragged Attention | 高 | 各スロットの残存未確定トークン位置を LDS 圧縮し Ragged 記述子を直接書換え、可変長バッチ拡散を 0-Host 実行 |
| **B-13** | **P2** | 未着手 | GPU 共有コーパス型 Suffix Decoding＋オンライン Adaptive Verification（vLLM MRV2, 2026-11 参考） | `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip`, `mcu_batch_decode.hip` | 中 | 完了リクエスト共有 GPU リングバッファ（2/4-gram ハッシュ＋頻度投票）と生存確率ベースの Verify 予算配分で 0-Host ノー・ドラフト投機を単体〜高並行まで拡張 |

### B-1. `[P1]` 弾性ドラフト深度（Elastic `K=1..5`）による EXL3 帯域余剰の使い切り

- **背景**: 従来の `McuMtpVerifyPayload` は `draft0..2` の最大 `K=3`（`M=4`）固定だった。
- [x] **連続高マージン時の動的ドラフト延伸（`draft3` / `draft4`）（Opt-In 実装済み）**
  - `mcu_mtp_verify.hip` / `micro_fsm_in_wgp_router.h` / `mtp_drafter.cpp` に `SHELF_MCU_MTP_ELASTIC_K=2..5`・`SHELF_MCU_MTP_ELASTIC_TH`（既定 `4.0`）を実装済み。
  - 注記: 現行 `mcu_verify_megakernel.hip` は非 WMMA 4 行タイル（`kQwen4_35bVerifyTileM = 4`）のため `M >= 5` では重み HBM が 2 パス読込になる。既定有効化には WMMA `M <= 16` 1-pass Verify（**B-3** 第 2 段階）との連携が必要であり、現時点では Opt-In 扱い。

### B-2. `[P2]` 2 本目 Worker AQL キューによる低占有テール（`RefineArgmax` / `PLE`）と投機 `Draft0` の並列オーバーラップ

- **背景**: `co_hs_pick`（3 blocks）、`co_hs_dedup`（1 block）、`co_ple_gather`（2 blocks）、`co_hs_refine_argmax`（96 blocks）などの区間は、32 WGP の大半が遊んでいる。
- [ ] **MCU 制御下の補助 Worker AQL キュー追加と投機先走り実行**
  - 同じ MCU から制御する補助 Worker AQL キューを 1 本追加し、Target 側の `RefineArgmax` 等が走っている裏の空き WGP を使って、直前候補（高確信の `draft2` や Shadow N-gram 予測トークン）向けの `PLE Gather` や `Draft0` の先走り計算を同時並列実行する。
  - Accept 結果と一致したら先走り結果をそのまま採用、不一致なら破棄する契約と、終了時の両キュー排出（`drain_after_producer_stop`）を整備する。

### B-3. `[P2]` 固定 Verify 予算内での「鎖 ↔ ツリー」毎ラウンド動的変形（Adaptive Tree Topology Morphing）

- **背景**: 現行の Top-2 ミニツリーは分岐形状がほぼ固定だが、実際にはワークロード（コード／JSON vs 自然文／Thinking）やトークン位置ごとに分布のエントロピーと受理特性が大きく変動する。
  - **実測プローブ根拠（`Qwen4-35B-A3B`, `K=2`, `rotg4:k4v4`, 384 tok, N-gram OFF）**:
    - **日本語自然文（`novel_ja`）**: `d0` 全体で Top-1 的中 `62.8%` に対し **Top-2 に `+14.0%`**（低マージン区間は `38.2%` に対し **Top-2 `+23.5%`**）、`d1` 全体で Top-1 `54.3%` に対し **Top-2 `+18.5%`**、さらに **`d1` 低マージン区間では Top-1（`25.0%`）より Top-2（`33.3%`）の方が的中**。
    - **英語自然文（`prose_cont`）**: Top-2 救済は `d0: +4.2%` / `d1: +6.7%` と確率の裾が広く、幅 2 だけでは不足し、深さ 2〜3 × 幅 2〜4（計 8〜16 ノード）のツリーが必要。
    - **コード（`code_edit`）**: 逆に `K=2 → K=3` の深さ優先（鎖）で `acc/r = 1.95 → 2.95`（`286 → 338 tok/s`）と圧倒的に伸びる。
    - **隠れ状態ドリフト要因**: 1 層 MTP の `d0` は Target 真隠れ状態（`cos = 1.0`）から予測できるのに対し、`d1` 以降は Draft 出力の劣化隠れ状態（実測 `cos = 0.42〜0.50`・Target/Draft RMS 比 `2.7〜3.2x`）を再帰入力するため、自然文・Thinking では深さを掘るほど急激に外れる（詳細は `docs/mcu/failures.md`）。
- [ ] **コード／定型区間（深さ優先）vs 自然文／Thinking 区間（幅優先）の 0 µs オンライン判定とトポロジ切替**
  - 直近ラウンドの実測受理率 EMA、`d0`/`d1` の Top-1–Top-2 マージン分布、`<think>` フェーズや生成トークン傾向から「いま深さ優先（コード・定型）か幅優先（自然文・Thinking）か」を MCU 内で 0 µs 判定する。
  - **深さ優先モード（コード・高確信区間）**: Verify 枠を細長い鎖（幅 1 × 深さ 3〜5）へ割り当てて一気に進める（**B-1** と連携）。
  - **幅優先モード（自然文・Thinking・高エントロピー区間）**: 深さは 2〜3 程度に抑え、複数候補（Top-2〜Top-4 分岐）を並列 Verify して 1 ラウンドあたりの受理率を底上げする（**D-1** と連携）。
  - LDS に保持した Draft の確率分布から毎ラウンド「深さ vs 幅」の期待受理長が最大になる木構造を算出し、Attention マスクと AQL パケットを動的に書き換える。
- [ ] **R9700（`gfx1201`）における Verify タイル幅の段階設計（`M <= 4` 1-pass vs WMMA `M <= 16` 1-pass）**
  - 現行 `mcu_verify_megakernel.hip` は `kQwen4_35bVerifyTileM = 4`（非 WMMA 4 行タイル）のため、`M >= 5` では重み HBM を 2 パス以上読み直して 1 ラウンド時間が激増する（実測 `M=4: 11.6 ms → M=6: 19.7 ms`）。
  - **第 1 段階（`M <= 4` 枠内）**: 1 パス上限の 4 行内で「鎖（`1+1+1+1`）」↔「`d0` Top-2 並列付きミニツリー（`1+2+1` や `1+3` 扇型）」を動的切替する。
  - **第 2 段階（WMMA `M <= 16` 1-pass Verify）**: `mcu_batch_decode_m16` と同様に WMMA 16×16×16 タイルで `M <= 16` を Dense 重み 1 パス読込化し、Tree-Parent GDN Recurrence および Tree QSA Mask に対応させることで、深さ 3 × 8〜16 ノードの幅優先ツリーを自然文・Thinking でも DRAM 帯域律速の枠内でペイさせる。

### B-4. `[P2]` Speculative Speculative Decoding（SSD, 2026）— 「Verify の結果自体」を投機して並列先走り

- **背景**: 通常の投機デコードは `Draft → Verify → 結果を見て次の Draft` と直列になるが、SSD は Verify の実行裏で「受理された場合／棄却された場合の回復トークン（fan-out $F$）」を先読みして次ラウンドの Draft を並列実行する（デコードはメモリ帯域律速のため追加 FLOPs のコストが小さい）。通常エンジンでは単一 GPU 内の細粒度な条件分岐・破棄をホスト同期なしで組めず、別デバイス分離が前提となっていた。
- [ ] **Verify 裏の多枝先走り Draft 投入と 0 µs コミット／破棄**
  - Verify の低占有テール区間や補助 Worker AQL キュー（**B-2**）、あるいは TP=2 の空きリソースを用いて MCU が受理枝・棄却回復枝（fan-out $F$）の先走り Draft を仕込む。
  - Verify 完了の瞬間に的中した枝だけを 0 µs でコミットし外れ枝を破棄することで、単機でも直列の Draft 待ち時間をさらに圧縮する。

### B-5. `[P2]` Block Verification（Sun et al., Google Research, 2024）— 「結合分布 DP」によるロスレス受理長の理論上界突破

- **背景**: 通常の Speculative Decoding は左から 1 トークンずつ独立に受理判定（Token-level Rejection Sampling）するため、先頭トークンが確率的に少し不利なだけで後続が全部的中していても丸ごと棄却される。ドラフト列全体の結合分布を用いる Block Verification は 100% ロスレスのまま受理トークン数の理論上界を引き上げるが、結合確率の逆方向 DP と残差分布再構成を毎ラウンド CPU へ戻すとホスト同期・DP レイテンシで利得が相殺されるため実エンジンではほぼ未採用のままだった。
- [ ] **`InWgpMtpAccept` LDS 内での結合確率逆方向 DP と残差再構成**
  - **D-1**（In-WGP 確率的サンプリング＋Rejection Sampling）を拡張し、`K=3..5` 程度の小規模な結合分布 DP と残差分布再構成を `InWgpMtpAccept` の LDS 内で数 µs で完結させる。
  - ホスト往復ゼロのまま 100% ロスレスな期待受理長の上昇と実効 `tok/s` 改善を検証する。

### B-6. `[P2]` SpecTr（NeurIPS 2023 / 2024）— 最適輸送（Optimal Transport）による複数ドラフト候補の最適受理

- **背景**: 1 ポジションに $k$ 個のドラフト候補（Top-2 / Top-k 分岐）を並べたとき、単純な独立 Rejection Sampling ではなく最適輸送（Optimal Transport / Maximal Coupling）のカップリングを用いると、100% ロスレスのまま受理確率を情報理論的上限へ近づけられる（通常の Speculative Decoding から約 1.36〜1.37 倍高速化）。しかし論文自身が「実測の wall-clock 速度はドラフト選択（OT カップリング計算）とモデル切替の実装オーバーヘッドに大きく左右される」と認めている通り、毎ステップ CPU 側で複数候補の OT カップリングを解くコストのため実用エンジンではほぼ未採用だった。
- [ ] **`InWgpMtpAccept` LDS 内での軽量逐次 OT 受理ロジック実装**
  - 既存の Top-2 ミニツリー Verify と **D-1**（In-WGP 確率的サンプリング）の受理段（`InWgpMtpAccept`）に SpecTr の軽量逐次 OT 受理ロジックを LDS 実装し、`temp > 0` 時のミニツリー受理率をホスト往復ゼロで理論上限近くまで押し上げる（**B-5** と連携）。

### B-7. `[P2]` DySpec / Dynamic Depth Decoding（DDD, 2025）— 動的ツリー構築＋確率積ベースの深さ打ち切り

- **背景**: EAGLE-2 型の動的ドラフトツリー（expand-rerank）に、各ノードの累積受理確率による動的深さ打ち切り（DDD）を組み合わせると、固定深さツリーよりさらに大きく高速化できる（DDD 論文では EAGLE-2 のスピードアップ幅を +44% 上積み）。しかし DySpec 論文が「木構造の構築オーバーヘッドを抑えるために C++ で実装し直して 2 倍縮めた」と書くほど、毎ラウンド CPU で候補木の確率積ソート・枝刈り・ツリー用 Attention マスク生成・H2D 転送を回すコストが足を引っ張っていた。
- [ ] **確率積ソート・閾値打ち切り・極小ツリーマスク生成の 128 KB LDS 完結**
  - 候補木の確率積ソート・累積受理確率による動的深さ打ち切り・極小ツリー Attention マスク生成をすべて MCU の 256 スレッド＋128 KB LDS 内で完結させ、ホスト処理・PCIe 転送ゼロで動的ツリー投機を実行する（**B-3**・**B-9** と連携）。

### B-8. `[P2]` マルチドラフター動的アンサンブル（0-Host オンラインバンディット切替）

- **背景**: 1 つの回答の中でも、コードのコピペ区間は Shadow N-gram / SAM、自然言語は 1 層 MTP、長文参照は SparseSpec（**C-1**）、構造化出力は DFA 強制注入（**E-2**）のように、最強のドラフターは数トークン単位で入れ替わる。通常エンジンは起動時にドラフターを 1 種類へ固定しないとグラフ再構築やホスト同期コストでペイしないため、局面ごとの最適ドラフターへ動的に乗り換えられなかった。
- [ ] **LDS 内オンラインバンディットによる毎ラウンド 0 µs ドラフター切替**
  - MCU の LDS に各ドラフターの直近「受理トークン数 / 実測サイクル」（**A-8** の `wall_clock64()` テレメトリ活用）を記録する軽量バンディットを持たせ、ラウンドごとに最も稼げるドラフターの AQL ブランチへ 0 µs で自動切替する。

### B-9. `[P3]` 非 MTP モデル向け投機制御の MCU 化（DFlash2 / 外部小型ドラフター・Draft Forest）

- [ ] **MTP 専用 FSM プランの一般化**
  - `micro_fsm_run_once.h` / `micro_fsm_in_wgp_router.h` の MTP 専用ループを一般化し、「ドラフター起動 → 候補木（Draft Forest）／マスク生成 → ターゲット Verify → 受理・状態更新」のループ制御自体を MCU に持たせる。
- [ ] **DFlash2 / 外部小型ドラフターおよび投機予算判定の GPU 移管**
  - `src/shelf/runtime/dflash2_spec_decoder.cpp` と `src/shelf/runtime/speculative_budget.cpp` が CPU 側で回しているブロック拡散ドラフト反復・木構造構築・予算判定を MCU 側へ移管し、MTP 非搭載モデル（Qwen3.8-27B 等）でも GPU 完結の 0-Host 投機ループを展開する。

### B-10. `[P3]` Lookahead Decoding（Jacobi 反復並列デコード）の 0-Host 完結

- **背景**: Lookahead Decoding は MTP ヘッドやドラフトモデルが一切ないモデル（Dense モデルや Qwen3.8-27B 等）でも 2D ウィンドウ上の Jacobi 不動点反復で複数トークンを並列生成できるが、通常エンジンでは毎ステップ CPU 側で行う N-gram プール更新・不動点収束判定・2D Attention マスクの H2D 転送が理論上の高速化を相殺していた。
- [ ] **収束判定・N-gram プール・2D Attention マスク書換えの MCU 完結化**
  - Jacobi 不動点収束判定、N-gram プール管理、2D Attention マスクの動的書換えをすべて MCU の 256 スレッド＋128 KB LDS に閉じ込め、**B-9** の非 MTP 投機基盤と合わせてドラフター非搭載モデルでも 0-Host 並列デコードを成立させる。

### B-11. `[P3]` ブロック拡散（`dflash2` 等）の「信頼度閾値ベース動的アンマスク＆再マスク」

- **背景**: Masked Diffusion 型の並列ドラフター（`dflash2_spec_decoder.cpp` 等）では、固定ステップで 1 個ずつマスクを外すのではなく、確信度が閾値を超えた位置を何個でも同時にアンマスクし、残ったマスク位置だけ次ステップへ回す（必要なら低確信位置を再マスクする）ことで反復ステップ数を大幅に削減できる。しかし毎ステップのアンマスク個数・残存位置・終了ステップ数が完全にデータ依存で予測不能なため、静的グラフでは固定ステップ・固定シェイプの妥協を強いられていた。
- [ ] **確信度判定・残存マスク位置圧縮・ゼロ残数早期打ち切りの MCU 完結化**
  - **B-9** の非 MTP / DFlash2 投機ループ上で、各位置の確信度判定・残存マスク位置の圧縮・再マスク判定・ゼロ残数時の早期打ち切りを MCU の LDS＋AQL ループに閉じ込め、適応的な拡散ステップ削減をそのまま実効 `tok/s` へ変換する。

### B-12. `[P3]` バッチ・ブロック拡散の「シーケンス別・動的トークン間引き」（2026）

- **背景**: ブロック拡散（Block Diffusion / `dflash2` 系）を複数リクエスト同時バッチで回す際、シーケンスごとに確定済みトークンと未確定トークンの数がバラバラになるため、確定済みを省く動的 Ragged Attention で計算量を大きく削れる。しかしステップごとに各シーケンスの有効トークン数が不規則に縮むため、CPU で Ragged メタデータと KV 索引を組み直す同期コストがボトルネックになっていた。
- [ ] **LDS によるスロット別残存トークン位置圧縮と Ragged 記述子の直接書換え**
  - **B-11** の単一拡散動的アンマスクをマルチリクエストバッチへ拡張し、バッチ各スロットの残存未確定トークン位置を MCU が LDS で圧縮して Ragged 記述子と KV 索引を直接書き換え、ホスト同期ゼロで可変長バッチ拡散を実行する。

### B-13. `[P2]` GPU 共有コーパス型 Suffix Decoding＋オンライン Adaptive Verification（vLLM MRV2, 2026-11 参考）

- **背景**: CPU 上のサフィックスツリー（Arctic Inference 等）は毎ステップのトークン D2H 同期を要求し非同期スケジューリングを阻害するため、vLLM v0.34.0（MRV2）では完全 GPU 常駐の Suffix Decoding へ刷新された。現行 `shelf` の GPU-MCU Shadow N-gram はホスト同期ゼロだが参照範囲が「自リクエスト履歴のみ」に限られ、また高並行時の固定 `K` 検証による赤字を抑える予算配分機構を持たない。
- [ ] **完了リクエスト共有 GPU リングバッファ＋2/4-gram ハッシュ表と後続頻度投票**
  - 完了した他リクエストの応答（＋冒頭ブートストラップ用のプロンプト末尾数トークン）を GPU 上の FIFO リングバッファ（既定 1M トークン ≒ 4 MB）へ蓄積し、2-gram / 4-gram の 2 本の GPU ハッシュ表で索引化する。
  - 自リクエスト履歴の最長一致走査とグローバル共有コーパスのハッシュ検索を Verify 裏（`bg0_step`）または軽量カーネルで統合し、複数ヒット時は後続トークンの頻度投票（Continuation Voting）で候補列を生成する。エージェントの連続ターン・反復コード編集・定型 JSON で新規リクエスト 1 トークン目からヒットすることを検証する。
- [ ] **`(ソース × 一致長 × 位置)` オンライン生存確率による Adaptive Verification**
  - `(一致ソース × 一致長 × スロット位置)` ごとの受理率（生存確率）を GPU 上の数 KB テーブルでオンライン更新し、バッチ全体の Verify 予算を高確信スロットへ優先配分する（低確信リクエストは自動で投機スロットを削減）。
  - 単体〜高並行（**F-6** 連携）および MTP 非搭載モデルで、ドラフト重みゼロのまま高負荷時にも非投機を下回らないことを実機計測する。

---

## C. 長文コンテキスト（長文速度・長文精度・KV メモリ効率）

| ID | Priority | 状態 | テーマ | 主な対象ファイル | 難易度 | 期待インパクト・効果 |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **C-1** | **P2** | 未着手 | SparseSpec（MLSys 2026）— ドラフト重みゼロの「超スパース自己投機」 | `qsa_indexer_batch.h`, `micro_fsm_run_once.h`, `mcu_mtp_verify.hip` | 中 | QSA ブロック上限を 1 ワード切替（例: 32 ↔ 512）し、ドラフト重みゼロ・完全ロスレスで長文 Thinking を加速 |
| **C-2** | **P3** | 未着手 | GDN 30 層の裏での QSA スパース KV 選別（Quest / ページ集約） | `qsa_indexer_batch.h`（Worker 側済）, MCU 非同期経路 | 中〜高 | 16K〜128K 長文コンテキスト時の QSA 帯域コスト圧縮 |
| **C-3** | **P3** | 未着手 | Verify 裏ローリング KV 量子化（→RotG4）＆非同期 GDN 退避 | `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip`, `aql.hip` | 中〜高 | 先頭 Sink＋直近ウィンドウ高精度維持＋4bit 帯域圧縮、Prefix Cache 退避隠蔽 |
| **C-4** | **P3** | 未着手 | シーケンス長に応じた Verify バリアントの 0 µs 自動切替（`FP8/BF16` ↔ `RotG4`） | `mcu_mtp_verify.hip`, `micro_fsm_run_once.h` | 中 | 短文時は回転レス `FP8/BF16`、長文帯域律速域は `RotG4` へ自動切替し全域で最高 `tok/s` を獲得 |
| **C-5** | **P3** | 未着手 | Progressive Sparse Attention（PSA, 2025）— 固定 Top-K を捨てる累積重み打ち切り | `qsa_indexer_batch.h`, `micro_fsm_in_wgp_router.h`, GPU KV フリーリスト | 中〜高 | 層別累積 Attention 重み（例: 95%）到達で 0 µs 打ち切り＆不均一 KV ページ配分により長文精度と帯域を両立 |
| **C-6** | **P3** | 未着手 | GPU 完結の動的 KV Eviction（H2O / Heavy-Hitter ページの自律回収） | `qsa_indexer_batch.h`, `micro_fsm_in_wgp_router.h`, GPU KV フリーリスト | 高 | ホスト同期ゼロで不要ページをフリーリスト返却し、64K〜128K+ 超長文の VRAM と QSA 帯域を一定化 |
| **C-7** | **P3** | 未着手 | MagicPIG（ICLR 2025）— LSH 重要度サンプリング Attention の GPU 完結回収 | `micro_fsm_in_wgp_router.h`, QSA Attention カーネル群 | 高 | Verify/GDN 裏で LSH バケット検索・重複排除・重要度重みを LDS 完結し、2〜5% 計算量でロングテール層精度を向上 |
| **C-8** | **P3** | 未着手 | 層別・動的トークンマージング（Dynamic Token Merging）— 可変長パイプライン | `micro_fsm_run_once.h`, `micro_fsm_in_wgp_router.h` | 高 | 層ごとのマージ後残存トークン数 $N_\ell$ に応じて次層 `grid_override` を 0 µs 書換えし、後半層の Attention/FFN 計算量を削減 |
| **C-9** | **P3** | 未着手 | Kitty（MLSys 2026 Oral）— 推論時「動的チャネル別 2bit/4bit 混合」KV 量子化 | `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip` | 高 | Verify 裏でチャネル感度評価＋Dense 2bit / Sparse 上位 2bit 分解パッキングを完結し、ほぼ無劣化で KV を約 8 倍圧縮 |
| **C-10** | **P3** | 未着手 | Slow-Fast Inference（SFI, arXiv:2603.12038, 2026）— 文内サポート安定性による Fast/Slow 2 段階 Attention | `qsa_indexer_batch.h`, `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip` | 中 | 文中は直前の選択済みスパース KV 集合を再利用（`qsa_select` スキップ）し、句読点・改行・最大間隔でのみ Slow Step 再選別して超長文／Host L2 帯域を圧縮 |

### C-1. `[P2]` SparseSpec（MLSys 2026）— ドラフト重みゼロの「超スパース自己投機」

- **背景**: 追加のドラフトモデルも MTP ヘッドの学習も不要で、長文コンテキスト時に「極端に絞ったスパース Attention で本体を回す」のをドラフターにし、「通常 Attention で一括 Verify する」完全ロスレスな自己投機デコード（SparseSpec）は長文 Thinking の KV 帯域ボトルネックを劇的に削れる。通常エンジンでは毎ラウンドの受理判定とスパース／密 KV メタデータ再構築で CPU-GPU 同期ストールが生じるため、Delayed Verification などの複雑なホスト非同期妥協を強いられていた。
- [ ] **QSA ブロック上限の 1 ワード 0 µs 切替による超スパース自己投機ループ**
  - QSA Indexer の取得ブロック上限を「Draft 時は 32 ブロック、Verify 時は 512 ブロック（または全量）」のように MCU が引数 1 ワード書き換えるだけで 0 µs 切替し、MTP 非搭載モデルでも長文の `tok/s` を完全ロスレスで引き上げる（**C-2**・**B-9** と連携）。

### C-2. `[P3]` GDN 30 層の裏での QSA スパース KV 選別（Quest / ページ集約）

- **前提**: Worker 側の Hoisted Parallel QSA Indexer は `qsa_indexer_batch.h` に実装済みだが、MCU WGP が GDN 層の裏で非同期実行する経路は未実装。
- [ ] **GDN 実行中の QSA KV ページ要約走査と動的インデックス表生成**
  - `Qwen4-35B-A3B` は 30 層が GDN（固定サイズ状態）、10 層が QSA（KV キャッシュ参照）というハイブリッド構造を持ち、GDN 層を回している最中は QSA の KV を使わない。
  - 16K〜128K の長文コンテキストにおいて、この空き時間を使って MCU WGP が QSA 層の KV ページ要約（block min/max key 等）を裏で走査し、注目ページだけのインデックス表を動的生成しておくことで QSA 帯域コストを大幅に圧縮する。

### C-3. `[P3]` Verify 裏ローリング KV 量子化（→RotG4）＆非同期 GDN チェックポイント退避

- [ ] **Verify 裏のオンライン・ローリング KV 量子化（BF16/FP8 → RotG4）**
  - 先頭 Sink＋直近ウィンドウ（例: 256 トークン）を BF16/FP8 で維持し、ウィンドウ外へ押し出された古いページを Verify 実行中（`pc=29..36` 間）に MCU WGP（256 threads + 128 KB LDS）が 1 ページずつ FWHT 回転＋4bit `RotG4` 変換する。
  - 変換完了後に KV ページ表のポインタと精度フラグを原子的に差し替え、長文時の品質維持と帯域削減を評価する。
- [ ] **非同期 GDN Recurrent State チェックポイント退避（Prefix Cache 向け）**
  - 指定トークン境界（256 トークン境界やツール呼び出し境界）の GDN FP32 State を、Verify / LM Head 裏で MCU WGP が `FP32 → BF16/FP8` 圧縮しながらチェックポイント領域へコピーする。
  - 退避負荷が 1 WGP に収まらない場合は、Worker を Main / Aux の 2 本の AQL キューへ分割して MCU から独立制御する拡張を設計する。

### C-4. `[P3]` シーケンス長に応じた Verify バリアントの 0 µs 自動切替（`FP8/BF16` ↔ `RotG4`）

- **背景**: `mcu_mtp_verify.hip` の `h_vars` にはすでに `co_verify_rotg4`（var 0）、`co_verify_bf16`（var 1）、`co_verify_fp8`（var 13）が並んでいる。短文フェーズ（例: `seq_len < 1,024〜2,048`）では QSA の KV が MALL に収まるため、`RotG4` の FWHT 回転＋4bit 復号の ALU コストが逆に足枷になる帯域がある。
- [ ] **`seq_len` 閾値に基づく MCU 側 `variant_override` 動的切替**
  - MCU が毎ラウンド把握している `seq_len` に基づき、`variant_override` を 0 µs で書き換えて短文時は回転レスの `FP8/BF16`、帯域律速へ転じる長文閾値を超えた瞬間に `RotG4` へ自動切替する（**C-3** のローリング KV 量子化と組み合わせることでシームレスに接続できる）。
  - 短文〜長文の損益分岐点を実機計測し、全域で最高 `tok/s` となる切替閾値と数値一致を確認する。

### C-5. `[P3]` Progressive Sparse Attention（PSA, 2025）— 「固定 Top-K」を捨てる累積重み打ち切り

- **背景**: 通常のスパース Attention（`shelf` の QSA Indexer を含む）は全層・全トークン一律で上位 $k$ ブロックの固定予算を採るが、実際は層・トークンごとに Attention の集中度（skewness）が大きく異なる。PSA は累積 Attention 重みが閾値（例: 95%）に達した瞬間にその層の KV 読込を打ち切ることで精度維持と KV 帯域最小化を両立するが、論文自身が指摘する通り既存エンジンではブロック粒度の逐次判定による過剰な CPU-GPU 同期と全層均等 KV 割当前提のせいで実用化が困難だった。
- [ ] **層別累積 Attention 重みの LDS 監視と不均一 KV ページ動的配分**
  - MCU が LDS 上で層別の累積 Attention 重みを監視し、閾値（例: 95%）到達で次ブロック読込を 0 µs で打ち切る。
  - GPU 側統一フリーリスト（**F-2**）から層ごとに不均一な KV ページ数を動的配分し、ホスト同期なしで層別適応スパース Attention を実現する（**C-2** と連携）。

### C-6. `[P3]` GPU 完結の動的 KV Eviction（H2O / Heavy-Hitter ページの自律回収）

- **背景**: 長文コンテキスト（64K〜128K+）で VRAM や QSA 帯域が逼迫するとき、通常エンジンはリクエスト完了まで KV を解放できないか、CPU 側で粗く切り落とすしかない。
- [ ] **ページ別 Attention スコアの EMA 累積と自律フリーリスト返却**
  - `qsa_indexer_batch.h` が毎歩算出するページ別 Attention スコアを、GDN 層や Verify 裏の空き時間に MCU が EMA で累積する。
  - KV ページ残数が閾値を割ったら、Sink と直近ウィンドウ以外の「最も参照されていないページ」を MCU が自律的に GPU フリーリスト（**F-2**）へ返却し、ホスト同期ゼロで超長文の帯域と VRAM を一定に保つ。

### C-7. `[P3]` MagicPIG（ICLR 2025）— LSH 重要度サンプリング Attention の「CPU 逃げ」を GPU 回収

- **背景**: Attention は常にスパースではなく、ロングテールな層では厳密な Top-K ですら精度が落ちる。Locality Sensitive Hashing（LSH）を使った重要度サンプリング（Importance Sampling）を行う MagicPIG はわずか 2〜5% の計算量で Top-K スパース Attention より高い精度を維持するが、ハッシュ表引きと不規則なバケット走査が GPU の SIMD 実行と相性が悪いため、論文ではハッシュ表検索と Attention 本体を CPU へ逃がす構成を強いられていた。
- [ ] **GDN / Verify 裏での In-WGP LSH バケット検索・重複排除・重要度重み算出**
  - GDN 層や Verify 裏の空き時間に、MCU の 256 スレッド＋128 KB LDS で LSH バケットの引き当て・重複排除・重要度重み算出を完結させ、選ばれた KV ブロック ID だけを Worker の QSA Attention へ渡す。
  - CPU 逃げ・PCIe 往復なしでロングテール層の高精度と低帯域を両立できることを検証する（**C-2**・**C-5** と連携）。

### C-8. `[P3]` 層別・動的トークンマージング（Dynamic Token Merging）— 層ごとに系列長が変わる可変長パイプライン

- **背景**: Prefill や長文デコードの途中で類似度の高いトークンの隠れ状態や KV を層ごとに動的にマージして系列長を縮めると、品質劣化を抑えつつ後半層の Attention・FFN 計算量を大きく削れる。しかし層を通るたびに残存トークン数 $N \to N_1 \to N_2$ が入力依存で変わるため、毎層 CPU へ残存数を戻して次層のグリッドサイズを組み直す必要があり、静的グラフが完全に壊れていた。
- [ ] **層別実効トークン数 $N_\ell$ の LDS 更新と次層 `grid_override` 0 µs 書換え**
  - MCU が層ごとのマージ後の実効トークン数 $N_\ell$ と対応表を LDS で更新し、次層の AQL `grid_override` を 0 µs で書き換え続けることで、入力に応じて層ごとに伸縮する可変長パイプラインを 1 本の GPU 完結ループで実行する。

### C-9. `[P3]` Kitty（MLSys 2026 Oral）— 推論時「動的チャネル別 2bit/4bit 混合」KV 量子化

- **背景**: 長文推論（MATH / GPQA 等）では一様な 2bit KV 量子化（KIVI 等）だと精度が崩壊するが、推論時にチャネルごとの量子化感度スコアを動的計算し、大半は 2bit・重要な少数チャネルだけ 4bit（Dense 2bit＋Sparse 上位 2bit＋`Boost_IDX_uint8` に分解）へ動的ブーストする Kitty は、ほぼ無劣化で KV メモリを約 8 倍削減・スループット 2.1〜4.1 倍を達成する。しかし推論中のチャネル別感度評価と満杯バッファの Dense-Sparse 2bit 分解パッキング・不均一ページ差替え制御が重い。
- [ ] **Verify 裏無料枠でのチャネル感度評価＋2bit/4bit 分解パッキングとページ差替え**
  - **C-3**（Verify 裏ローリング KV 量子化 →RotG4）のさらに発展形として、Verify 裏の空き時間に MCU の 256 スレッド＋128 KB LDS でチャネル感度評価と Dense 2bit＋Sparse 上位 2bit＋`Boost_IDX_uint8` への分解パッキングを完結させ、ページ表を原子的に差し替えて 4bit KV の約半分まで帯域を圧縮する。

### C-10. `[P3]` Slow-Fast Inference（SFI, arXiv:2603.12038, 2026）— 文内サポート安定性による Fast/Slow 2 段階 Attention

- **背景**: 長文コンテキストや長い Thinking（CoT）デコードでは、1 つの文（意味的に一貫した短いスパン）の内部でモデルが参照する遠方の重要 KV トークン集合（Attention Support）がほぼ変化しない。Slow-Fast Inference（SFI）は学習不要で、大半のトークンを直前の選択済みスパース KV 集合のみ再利用する **Fast Step**（ページ選別スキップ・定数 KV 読込）で進め、意味境界（句読点・改行）または最大更新間隔到達時のみフル Attention で再選別する **Slow Step** を発火させることで長文スループットを $1.6\times \sim 14.4\times$ 引き上げる。通常エンジンでは生成トークンのデリミタ判定と Fast/Slow 経路切替で CPU 同期・グラフ分断が生じやすい。
- [ ] **In-WGP 意味境界判定による QSA Fast/Slow 0 µs 切替と Host L2 遠方ページ固定**
  - `InWgpMtpAccept` / `LoopStep` 内で生成トークンのデリミタ（句読点・改行）およびリフレッシュ間隔カウンタを 0 µs 判定し、Fast Step 中は `qsa_select` をスキップして直前 Slow Step の選択済みブロック集合＋直近ページを再利用、Slow Step 時のみフル Indexer を再実行する。
  - 32K〜128K+ 超長文・長大 Thinking および RotG4 Host L2 オフロード（Far-LRU）併用時に、Slow Step で取得した遠方ページを文中で VRAM 保持し続けて PCIe 越境アクセスと QSA 帯域を削減できることを検証する（**C-1**・**C-2** と連携、非ロスレスのため Opt-In）。

---

## D. 生成品質・推論精度・探索アルゴリズム（サンプリング・Thinking・品質保証）

| ID | Priority | 状態 | テーマ | 主な対象ファイル | 難易度 | 期待インパクト・効果 |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **D-1** | **P1** | 一部実装（確率サンプリング・Gumbel-Max 結合済） | In-WGP 確率的サンプリング＋厳密 Speculative 結合サンプリング | `include/shelf/runtime/gpu_mcu/sampling/*`, `mcu_mtp_verify.hip`, `mcu_batch_mtp.hip` | 中〜高 | `temp > 0 / top_p / min_p` で MCU-MTP を無損失解放 |
| **D-2** | **P1** | 未着手 | `ja_langmix_guard` と `logit_bias` の In-WGP 常駐化 | `ja_langmix_guard.cpp`, `logit_bias.cpp`, `include/shelf/runtime/gpu_mcu/sampling/*`, `mcu_batch_decode.hip` | 低〜中 | 混入ガード・バイアス有効時でも 280+ tok/s 帯の MCU 自律ループを維持 |
| **D-3** | **P2** | 一部実装（ホスト連携の思考予算内実行済） | Thinking 予算強制＆フェーズ別サンプリング動的切替（Reasoning State Machine） | `include/shelf/runtime/gpu_mcu/sampling/*`, `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip`, `serve.hip` | 中 | 0-Host で `</think>` 強制注入とフェーズ別サンプリング切替を 0 µs 完結 |
| **D-4** | **P2** | 未着手 | 「無料」Contrastive Decoding（MTP Draft × Target 対比デコード / DoLa） | `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip` | 低 | 既存 Draft/Target ロジット差を LDS 内で 0 µs 適用し、追加学習なしでハルシネーション・反復を削減 |
| **D-5** | **P2** | 未着手 | 閉ループ制御サンプリング（Mirostat / EDT 動的温度制御） | `include/shelf/runtime/gpu_mcu/sampling/*`, `micro_fsm_in_wgp_router.h` | 低 | `InWgpMtpAccept` の FP32 3 命令で毎トークン PI 制御し、280+ tok/s バーストを止めずにパープレキシティ安定化 |
| **D-6** | **P3** | 未着手 | 外れ値トークン限定の「動的・高精度フォールバック（Outlier-Aware Per-Token Precision Routing）」 | `mcu_mtp_verify.hip`, `micro_fsm_run_once.h` | 中 | 外れ値スパイク時のみ `variant_override` で高精度経路へ逃がし、99.5% 超を最速 4bit で維持しつつ品質劣化を防止 |
| **D-7** | **P3** | 未着手 | マイクロ・バックトラッキング（高エントロピー点への自律巻き戻し探索） | `mcu_mtp_verify.hip`, `micro_fsm_in_wgp_router.h` | 中〜高 | 高エントロピー分岐点からの確信度崩壊・ループを検知し自律 16 tok 巻き戻し、約 1.2 倍コストで Best-of-8 級の正答率 |
| **D-8** | **P3** | 未着手 | 高確信スキップ付き CFG（Adaptive Classifier-Free Guidance） | `mcu_batch_decode.hip`, `micro_fsm_in_wgp_router.h` | 中 | `B=2` ペアのロジット合成を 0 µs 完結しつつ高確信トークンで無条件ブランチをスキップし 2 倍コストを約 1.2 倍へ圧縮 |

### D-1. `[P1]` In-WGP 確率的サンプリング＋厳密 Speculative 結合サンプリング

- [x] **MCU WGP 向け PRNG と決定論的シード契約（実装済み）**
  - `include/shelf/runtime/gpu_mcu/sampling/in_wgp_sampling_engine.h` に SplitMix64（`in_wgp_splitmix64` / `in_wgp_gumbel`）のデバイス／ホスト共通実装を追加し、`(seed, sample_index, attempt, token_id)` から再現可能な乱数列を生成。
- [x] **Wave32 並列 Softmax＋Top-K / Top-P / Min-P フィルタ（実装済み）**
  - 128 KB LDS 予算内で動作する `temperature` スケーリング・`top_k` / `top_p` / `min_p` フィルタを `in_wgp_sample_stochastic_wgp` へ実装済み（`SHELF_MCU_MTP=2` の Greedy 専用制限を解除）。
- [x] **Draft / Target 間の厳密結合サンプリング（Gumbel-Max Coupling 方式で実装済み）**
  - 当初案の確率比 $\min(1, p(x)/q(x))$ による Rejection Sampling＋残差再サンプリングに代わり、共有 Gumbel ノイズによる **Gumbel-Max Sampling Coupling**（既定 `SHELF_SPEC_SAMPLING_COUPLING=auto`、`1 <= top_k <= 64`）を `c=1` MTP と Batch MTP の双方へ適用済み。
- [ ] **`top_k == 0` / `top_k > 64`・DFA / DRY 併用時の投機結合拡張**
  - 現行 Gumbel-Max Coupling は同質 `1 <= top_k <= 64`（DFA / DRY 非併用）を対象としているため、それ以外の条件での投機結合対応は必要性を計測のうえ検討する。
- [x] **CPU オラクル一致テスト（実装済み）**
  - `test_gpu_mcu_in_wgp_sampling_cpu` / `test_gpu_mcu_in_wgp_sampling_gpu` および `c=1` / Batch MTP の Gumbel-Max 結合単体テストで、同一シード・同一ロジット下での CPU リファレンス一致と不偏性を検証済み。

### D-2. `[P1]` `ja_langmix_guard`（他言語混入ガード）と `logit_bias` の In-WGP 常駐化

- [ ] **語彙クラス表・疎ハッシュ表のデバイス常駐化**
  - `src/shelf/runtime/ja_langmix_guard.cpp`（`ja_langmix_tables.h`）の語彙クラス表（`uint8_t* classes` を数 bit 圧縮して数十 KB 規模に格納）と `src/shelf/runtime/logit_bias.cpp` の疎ハッシュ表を、MCU から直接参照できるデバイスバッファへ配置する。
- [ ] **In-WGP Accept / 候補採点経路での一括適用とフォールバック解除**
  - `include/shelf/runtime/gpu_mcu/sampling/in_wgp_sampling_engine.h`、`mcu_in_wgp_mtp_accept`、`mcu_batch_decode.hip`（`batch_greedy_sampling_eligible` の `logit_bias_enabled()` 除外等）を拡張し、候補採点・Accept 時に語彙クラスガードとトークン別バイアスを一括適用する。
  - 日本語生成の簡体字混入ガードや API の `logit_bias` を有効にしても通常 HIP 経路へ落とさず、280+ tok/s 帯の MCU 自律ループを維持できることを実機計測する。

### D-3. `[P2]` Thinking 予算強制＆フェーズ別サンプリング動的切替（Reasoning State Machine）

- [x] **ホスト連携による思考予算内 `c=1` MCU-MTP 実行と `</think>` 境界停止（実装済み）**
  - `serve.hip` の `ScopedMcuStopTokensGuard` / `post_thinking` により、思考予算内での `c=1` GPU-MCU MTP 実行および `</think>` 到達時のホスト側フェーズ別サンプリング切替（`presence_penalty` 等）に対応済み。
- [ ] **LDS 常駐 Reasoning State Machine の実装**
  - MCU の LDS に小さな状態機械（`IN_THINKING` → `FORCE_CLOSE_INJECT` → `IN_ANSWER`）を持たせ、`<think>` / `</think>` の通過・思考トークン数（`reasoning_budget`）・思考ループ検知を GPU 完結でカウント・監視する。
- [ ] **思考予算超過時の 0-Host `</think>` 強制注入**
  - 思考トークン上限到達または思考ループ検知時に、ホスト同期ゼロで `FORCE_CLOSE_INJECT` 状態へ遷移し、`</think>` トークン列を強制注入して回答フェーズへ移行させる。
- [ ] **フェーズ別サンプリングパラメータの GPU 内 0 µs 動的切替**
  - `in_wgp_sampling_abi.h` / `in_wgp_sampling_engine.h` にフェーズ別サンプリング設定を持たせ、「Thinking 中は DRY 強め＋高温度、回答フェーズ移行後は自動で DRY 弱め＋低温度」のような切替を 0 µs で完結させる。

### D-4. `[P2]` 「無料」Contrastive Decoding（MTP Draft × Target 対比デコード / DoLa）

- **背景**: 弱いモデル（または浅い層）のロジットを本体のロジットから引く $\text{logit}_{\text{target}} - \alpha \cdot \text{logit}_{\text{amateur}}$（Contrastive Decoding / DoLa）は追加学習なしでハルシネーションや単調な反復を大きく減らせるが、通常エンジンでは 2 モデル同期や中間層ロジットの D2H 抽出・JS ダイバージェンス計算による毎トークン CPU 往復が重く実用化が困難だった。
- [ ] **既存 Draft / Target ロジットを用いた In-WGP 対比スコア計算**
  - すでに同一 GPU 内で毎ラウンド実行している 1 層 `MtpDraft`（弱モデル）と 40 層 `Target`（強モデル）の上位候補ロジット差を `InWgpMtpAccept` の LDS 内で 0 µs 近くで算出・適用する。
  - 実用スループットをほぼ落とさずに反復抑止・ハルシネーション低減効果が得られるか評価する。

### D-5. `[P2]` 閉ループ制御サンプリング（Mirostat / EDT 動的温度制御）

- **背景**: Mirostat や EDT（Entropy-based Dynamic Temperature）は直前トークンの実測サプライザル $-\log_2 p(x_t)$ をフィードバックして次トークンの温度・`top_k` を PI 制御し、単調ループと破綻の中間にパープレキシティを自動維持できる。しかし 1 トークンごとの厳密な逐次フィードバックが静的グラフ・投機バーストと相性が悪く、主要サービングエンジンでは見送られてきた。
- [ ] **LDS 内 3 命令の PI 制御ループによる動的温度・`top_k` 更新**
  - **D-1**（In-WGP 確率的サンプリング）の上で、`InWgpMtpAccept` の LDS 内にて $\mu_{t+1} = \mu_t - \eta(s_t - \tau)$ を FP32 演算 3 命令で更新し、次トークンの温度・`top_k` へ即反映する。
  - 280〜355 tok/s 帯の自律バーストを止めずに閉ループ品質制御が維持できることを検証する。

### D-6. `[P3]` 外れ値トークン限定の「動的・高精度フォールバック（Outlier-Aware Per-Token Precision Routing）」

- **背景**: 4bit（`EXL3` / `RotG4`）や FP8 推論では、全体の 0.5% 未満の巨大アクティベーション外れ値トークン（BOS や特定記号、Attention Sink 等）が量子化誤差の連鎖を引き起こすため、通常エンジンでは安全マージンとして層丸ごと高精度へ落とす妥協を強いられる。
- [ ] **$\max(\vert h \vert)$ スパイク検知によるトークン・層単位 `variant_override` ルーティング**
  - MCU が RMSNorm / `RotatePrep` 時に算出された $\max(\vert h \vert)$ を 0 µs で監視し、外れ値スパイクを検知したトークン（または該当層）だけ `variant_override` で BF16/FP8 カーネルへ逃がし、残り 99.5% は最速の 4bit 経路で走らせる。
  - KLD 等の品質劣化抑止効果と、ほぼ全区間 4bit 速度を維持できることを計測する。

### D-7. `[P3]` マイクロ・バックトラッキング（高エントロピー点への自律巻き戻し探索）

- **背景**: 推論ミスや思考の脱線はごく少数の高エントロピー分岐トークンで起きる。分岐点を記憶しておき、その先 8〜16 トークンで平均対数確率が急落したり DRY ループに陥ったりした際に分岐点まで巻き戻して 2 位候補をやり直すだけで、Best-of-8 並みの正答率を約 1.2 倍の計算量で達成できる。通常エンジンでは毎トークンのエントロピー監視と途中ロールバックにホスト同期＋KV 管理が絡むため、丸ごと 8 本独立生成（Best-of-8）に妥協していた。
- [ ] **高エントロピー分岐点チェックポイント記憶と自律 16 トークン巻き戻し**
  - 既存の投機用 GDN / QSA / Conv1D ロールバック機構を 8〜16 トークン幅へ拡張し、MCU の LDS に直近の高エントロピー分岐点のチェックポイント番号と 2 位候補を保持する。
  - 確信度崩壊または DRY ループを検知した瞬間に MCU が自律的に分岐点へロールバックし、2 位候補へ切り替えて再生成する（ホスト側からは 1 本の正解ルートとして見える）。

### D-8. `[P3]` 高確信スキップ付き CFG（Adaptive Classifier-Free Guidance）

- **背景**: 条件付きプロンプトと無条件（またはネガティブ）プロンプトを並列実行してロジットを合成する CFG は指示追従性やスタイル制御に強力だが、通常エンジンでは計算量 2 倍に加えて毎トークンの CPU 同期合成・トークン書戻しが重い。
- [ ] **`B=2` ペアでの 0 µs ロジット合成と高確信トークンでの無条件ブランチ動的スキップ**
  - 条件付き・無条件の 2 系統を `B=2` ペアとして MCU 内でロジット合成と確定トークン同期を 0 µs 完結させる。
  - 文法記号や Top-1 マージンが大きい高確信トークンでは無条件ブランチの計算を MCU が動的にスキップし、内容語や高エントロピー箇所のみ CFG を適用することで、2 倍の計算コストを約 1.2 倍前後まで圧縮する。

---

## E. 構造化出力・Tool Calling・制約生成（DFA / 制約付き投機）

| ID | Priority | 状態 | テーマ | 主な対象ファイル | 難易度 | 期待インパクト・効果 |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **E-1** | **P2** | 一部実装（平坦 JSON 済） | In-WGP 圧縮 DFA 文法ゲートの一般化（配列・入れ子・JSON Schema / Regex） | `include/shelf/runtime/gpu_mcu/sampling/in_wgp_json_dfa.h` | 中〜高 | 実用的な構造化出力全般をホスト往復ゼロで制約生成 |
| **E-2** | **P2** | 未着手 | バッチ内の動的「強制トークン注入（Forced Prefill / Tool Output 差し込み）」 | `in_wgp_json_dfa.h`, `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip` | 中 | 定型構文・JSON キー名を一括消化し Tool Calling の実効速度を向上 |
| **E-3** | **P2** | 未着手 | 文法制約からの「ノー・ドラフト多択投機（Grammar-Guided Branch Speculation）」 | `in_wgp_json_dfa.h`, `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip` | 中〜高 | 2〜4 択に絞られた構造化出力区間で Draft・全語彙走査ゼロのまま複数トークンを一括確定 |

### E-1. `[P2]` In-WGP 圧縮 DFA 文法ゲートの一般化（配列・入れ子・JSON Schema / Regex）

- [x] **平坦な JSON オブジェクト向け圧縮 DFA（実装済み）**
  - `include/shelf/runtime/gpu_mcu/sampling/in_wgp_json_dfa.h` に実装済み。
- [ ] **配列・入れ子構造・JSON Schema / Regex への一般化**
  - VRAM / LDS 予算（128 KB）内で扱えるプッシュダウン／階層状態表現へ拡張し、配列・ネストした JSON オブジェクト・一般的な JSON Schema / Regex 制約をホスト往復ゼロのまま `HeadScreen` / `refine_argmax` 直前で適用できるようにする。

### E-2. `[P2]` バッチ内の動的「強制トークン注入（Forced Prefill / Tool Output 差し込み）」

- [ ] **DFA / Stop マッチャによる一意確定区間の In-WGP 検知**
  - `include/shelf/runtime/gpu_mcu/sampling/in_wgp_json_dfa.h` の DFA や Stop マッチャで、Tool Calling の構造化タグ（例: `{"name": "` などの確定プレフィックス）など次に出るトークン列が 1 通りに一意確定した区間を MCU が検知する。
- [ ] **サンプリング省略＋`verify_tokens` への一括流し込み**
  - 一意確定区間ではサンプリングをスキップし、ホストへ戻って Prefill をやり直さずに、その確定トークン列をそのまま次ラウンドの `verify_tokens`（複数トークン一括処理）へ流し込んで GPU 完結で一括消化する。
  - JSON キー名や定型構文を多く含む Tool Calling ワークロードで、実効生成速度の向上と出力一致を検証する。

### E-3. `[P2]` 文法制約からの「ノー・ドラフト多択投機（Grammar-Guided Branch Speculation）」

- **背景**: 強制トークン注入（**E-2**: 候補が 1 通りに一意確定した区間）のさらに発展形として、JSON Schema や Tool Calling の途中では「次に来うるキーや値が 2〜4 択に絞られる場面」（例: `"status"`, `"result"`, `"error"` の 3 択や `true` / `false` / `null`）が頻発する。
- [ ] **In-WGP DFA 列挙候補の直接検証（Draft・全語彙 HeadScreen 省略）**
  - 合法候補が 2〜4 択に絞られた区間では `MtpDraft` も 262K 語彙の `HeadScreen` も回さず、In-WGP DFA（**E-1**）が列挙した 2〜4 個の合法候補列だけをそのまま `lm_head` の 2〜4 行内積（または 1 回の Verify ツリー）へ直接流し込む。
  - Draft コストゼロ・全語彙走査ゼロで複数トークンをまとめて確定できることを検証する。

---

## F. サービング・マルチリクエスト・バッチスケジューリング（`shelf-server` / `c=2..16`）

| ID | Priority | 状態 | テーマ | 主な対象ファイル | 難易度 | 期待インパクト・効果 |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **F-1** | **P1** | 未着手 | `SCOPE_SYS` 即時トークンストリーミング＋In-WGP マルチトークン Stop マッチャ | `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip`, `serve.hip` | 中 | 長バースト維持のまま SSE 低遅延化・即停止 |
| **F-2** | **P1** | 完了（既定 ON） | Paged KV のオンデマンド・ページ確保（GPU 側フリーリスト管理） | `continuous_batcher.cpp`, `mcu_batch_decode.hip`, `mcu_batch_lm_head.hip` | 中 | 過剰予約による VRAM 浪費と予約切れバースト打ち切りを同時解消 |
| **F-3** | **P1** | 一部実装（`c=1..16` 自律複数歩済） | GPU 側 Continuous Batching スケジューラ（無停止リング差し込み・動的バッチ伸縮） | `mcu_batch_decode.hip`, `mcu_batch_decode*_megakernel.hip` | 高 | 常駐ループを止めないマルチリクエスト動的スケジューリング（サービング用途で大） |
| **F-4** | **P2** | 未着手 | Straggler 対策（LPT 事前ソート＋動的 Split-K タスク記述子表） | `micro_fsm_in_wgp_router.h`, `mcu_batch_decode*_megakernel.hip` | 中 | `B=4..16`・混在長での `grid_barrier` テール遅延削減 |
| **F-5** | **P2** | 未着手 | `logprobs` / `top_logprobs`・エントロピーの 0-Copy 抽出 | `include/shelf/runtime/gpu_mcu/sampling/*`, `mcu_mtp_verify.hip`, `mcu_batch_decode.hip` | 低〜中 | 全語彙 D2H コピーを排除し `logprobs` 有効時の減速をほぼゼロ化 |
| **F-6** | **P2** | 完了（`c=1..16` 既定 ON） | 小バッチ〜中バッチ（`c=1..16`）向け Batched GPU-MCU MTP / Shadow N-gram | `mcu_batch_mtp.hip`, `mcu_batch_mtp_draft.hip`, `batch_mtp_abi.h`, `serve.hip` | 中〜高 | 並列サービング時の 1 ユーザー `tok/s` とシステム合算 `tok/s` を重み読込増なしで同時底上げ |
| **F-7** | **P3** | 未着手 | Verify 裏での Prefix Cache 用チャンクハッシュ事前計算 | `prefix_cache.cpp`, `micro_fsm_in_wgp_router.h`, `mcu_mtp_verify.hip` | 低〜中 | リクエスト終了時の Prefix Cache 登録・次リクエスト照合の CPU 負荷を削減 |
| **F-8** | **P3** | 未着手 | バッチ内の「ライブ KV ページ重複排除（Cross-Request KV Deduplication）」 | `micro_fsm_in_wgp_router.h`, `mcu_batch_decode.hip`, GPU KV フリーリスト | 高 | `c=2..16` の共通チャンクをライブ重複排除し VRAM 節約と MALL/L2 共有ヒット率向上を同時達成 |
| **F-9** | **P3** | 未着手 | FastServe（2026）— トークン粒度の Skip-Join MLFQ プリエンプション | `mcu_batch_decode.hip`, `micro_fsm_in_wgp_router.h` | 中〜高 | `c=1..16` 常駐ループ内で生成長に応じ優先度を動的降格し、ホスト介入ゼロで Head-of-Line ブロッキングと JCT を改善 |

### F-1. `[P1]` `SCOPE_SYS` 即時トークンストリーミング＋In-WGP マルチトークン Stop マッチャ

- [ ] **Pinned Host 出力リングへの `SCOPE_SYS` 即時プッシュ**
  - `mcu_mtp_verify.hip` / `mcu_batch_decode.hip` の出力リングをホスト可視 Pinned Memory（または fine-grained 領域）へ接続し、各ラウンド／ステップ確定直後に MCU から `scope:SCOPE_SYS` で確定トークンと生成長を即時書き出す。
  - ホスト→MCU の 1-word キャンセル／新規要求割り込みフラグ（`host_abort_flag`）を MCU の毎ラウンド分岐点で確認し、クライアント切断時に 1 ラウンド以内で停止させる。
- [ ] **LDS 常駐マルチトークン Stop-Sequence マッチャ実装**
  - 複数トークンにまたがる停止列（例: `</tool_call>`, `\nUser:` 等）をホスト側でコンパクトなローリングハッシュ表（または小規模 Aho-Corasick 遷移表）にコンパイルして MCU へ渡す。
  - `mcu_in_wgp_mtp_accept` およびバッチ確定ステップ内で LDS 常駐マッチャを評価し、一致時に即座にバースト終了フラグを立てる。
- [ ] **サービング連携と長バースト計測**
  - `shelf-server` 側でバースト完了を待たずに Pinned 出力リングをポーリングして SSE 配信する経路を実装する。
  - `SHELF_MCU_SERVE_MTP_BURST` を 8 → 64〜128 へ引き上げた際の TTFT・1 トークン配信ジッタ・実効 `tok/s` を比較する。

### F-2. `[P1]` Paged KV のオンデマンド・ページ確保（GPU 側フリーリスト管理）

- [x] **GPU 側ロックフリー空き KV ページ・スタックの導入（実装済み・既定 ON）**
  - `multi_req_batch_abi.h`（`McuMultiReqKvFreeList`）・`multi_req_batch_options.h`（`SHELF_MCU_KV_FREELIST` 既定 ON）・`mcu_batch_decode.hip` でデバイス可視フリーリストを導入済み。
- [x] **ページ境界跨ぎ時の MCU 完結 `pop` とページ表の直接更新（実装済み・既定 ON）**
  - `mcu_batch_lm_head.hip` のループ確定ステップで、ページ境界を跨いだ行に対しデバイス側スタックから `pop` して `dev_block_tables` を直接更新し、`alloc_log` へ記録する経路を実装済み。
- [x] **空きページ閾値通知によるホスト補充連携（実装済み・既定 ON）**
  - 低水位到達時に `low_watermark_hit` を `SCOPE_SYS` 公開し、`src/shelf/runtime/continuous_batcher.cpp` で確保ログの会計検証と未使用ページ返却を実施（`test_gpu_mcu_multireq_gpu` で検証済み）。

### F-3. `[P1]` GPU 側 Continuous Batching スケジューラ（常駐ループ無停止化）

- [x] **複数リクエスト自律複数歩デコード基盤（実装済み）**
  - `SHELF_MCU_BATCH_DECODE=1` / `SHELF_MCU_SHARED_WGP=1` / `SHELF_MCU_BATCH_BURST` により、`c=1..16` 同時リクエストの GPU-MCU 自律複数歩デコードと欠番スロット終了処理を `mcu_batch_decode.hip` / `mcu_batch_decode*_megakernel.hip` に実装済み。
- [ ] **無停止リングバッファ差し込み・動的バッチ伸縮**
  - ホストと GPU 間にロックフリーリングバッファを 1 本だけ張り、MCU が各ラウンド末尾に 1 回だけポーリングする。
  - 新規リクエスト到着時の空レーン差し込み、EOS 到達シーケンスの即時解放、バッチサイズ `B` の動的伸縮を、永続メガカーネルを一度も止めずに GPU 完結で処理する。

### F-4. `[P2]` Straggler 対策（LPT 事前ソート＋動的 Split-K タスク記述子表）

- [ ] **MoE / QSA 向け LPT タスク記述子生成の In-WGP 実装**
  - `B=4..16` の MoE で各 Expert の割り当て行数（`hit_rows[]`）、または混在長バッチの QSA で各リクエストの KV 長を MCU WGP が読み取り、重いタスクが先頭に来る LPT 順のタスク記述子配列を生成する。
  - 平均より突出して重いタスクのみ Split-K 分割エントリへ展開する。
- [ ] **Worker ワークスティーリングとの接続**
  - `mcu_batch_decode*_megakernel.hip` の `queue_p1` / `queue_p2` 取得先を LPT タスク記述子配列へ切り替え、Worker 側に条件分岐を増やさずに負荷平準化する。
  - `rocprofv3` で `grid_barrier` 待機時間（テール遅延）の削減量を確認する。

### F-5. `[P2]` `logprobs` / `top_logprobs`・エントロピーの 0-Copy 抽出

- [ ] **確定タイミングでの In-WGP `logsumexp`・上位 N 抽出**
  - `mcu_in_wgp_mtp_accept`（および `mcu_batch_decode.hip` の確定ステップ）で、MCU の 256 スレッドが `logsumexp` と上位 N 個の `(token_id, logprob)`（必要に応じてシャノンエントロピー）のみを算出し、全語彙ロジット（約 15 万語彙 × FP16 ≒ 300 KB/tok）の CPU コピーおよび追加カーネル起動を排除する。
- [ ] **Pinned 出力リングへの相乗り転送と API 連携**
  - 算出した上位 N 件の `(token_id, logprob)` とエントロピーを Pinned 出力リングへトークン ID と一緒に格納し、OpenAI 互換 API（`logprobs=true, top_logprobs=5`）および評価ベンチマーク実行時のスループット低下をほぼゼロに抑える。

### F-6. `[P2]` 小バッチ〜中バッチ（`c=1..16`）向け Batched GPU-MCU MTP / Shadow N-gram

- **背景**: 従来の `shelf-server` では `c=1` のみ `SHELF_MCU_MTP` が動き、`c>=2` は 1 トークン/歩の通常デコードへ落ちていたが、小〜中バッチ帯でも EXL3 は依然として重み帯域律速である。
- [x] **バッチ各スロットへの MTP Draft / Shadow N-gram 付与と一括 Verify（実装済み・ヘッドレス `gfx1201` で既定 ON）**
  - `mcu_batch_mtp.hip` / `mcu_batch_mtp_draft.hip` / `batch_mtp_abi.h` により、当初想定の `c=2..4` を超えて `c=1..16` 同時要求（自律 `SHELF_MCU_BATCH_MTP_BURST=8`、スロット別 Shadow N-gram `SHELF_MCU_BATCH_MTP_NGRAM`、Greedy＋同質確率バッチ `1 <= top_k <= 64` の Gumbel-Max Coupling）へ対応し、ヘッドレス `gfx1201` の `SHELF_MCU=auto` で既定有効化済み。
  - 受理数確定後の `seq_lens[]` 更新・GDN/KV ロールバック・Attention 窓長参照はデバイス側（GPU-MCU）で完結し、CPU/GPU 単体テスト（`test_gpu_mcu_batch_mtp_cpu` / `_gpu`）で検証済み（**B-13** の共有コーパス Suffix Decoding・生存確率ベース予算配分との連携は B-13 側の実装待ち）。

### F-7. `[P3]` Verify 裏での Prefix Cache 用チャンクハッシュ事前計算

- [ ] **Verify 実行裏での 64bit ローリングハッシュ事前計算**
  - KV ページが満杯になったタイミングで、Verify 実行裏の空き時間を使って MCU WGP が 64bit ローリングハッシュ（xxHash / FNV-1a 等）を算出し、ページメタデータへ書き込んでおく。
- [ ] **`prefix_cache.cpp` の Radix Tree 登録・照合との接続**
  - `src/shelf/runtime/prefix_cache.cpp` の生成完了後・チャンク確定時の CPU 側トークン列走査ハッシュ計算を、MCU 事前計算済みハッシュの参照へ切り替え、リクエスト終了時の Prefix Cache 登録および次リクエスト照合の CPU 負荷を削減する。

### F-8. `[P3]` バッチ内の「ライブ KV ページ重複排除（Cross-Request KV Deduplication）」

- **背景**: `c=2..16` の同時推論（マルチエージェント、Best-of-N、共通システムプロンプトや RAG）では、生成途中でも複数リクエストが同一チャンクを共有することがある。
- [ ] **チャンクハッシュ照合によるページ表差し替えと重複ページ即時返却**
  - **F-7** の Verify 裏チャンクハッシュを応用し、あるリクエストの KV ページが満杯になった時点で MCU が LDS 内のアクティブページ・ハッシュ表を照合する。
  - 一致ページがあれば `block_table` のポインタを既存ページ（参照カウント付き読み取り専用共有ページ）へ差し替え、重複ページを即座に GPU フリーリスト（**F-2**）へ返却することで、VRAM 節約と MALL/L2 共有ヒット率向上を両立する（導入時は `MultiReqSlotSafety.lean` の共有ページ契約も同期更新する）。

### F-9. `[P3]` FastServe（2026）— トークン粒度の Skip-Join MLFQ プリエンプション

- **背景**: 長い生成リクエストが短い対話リクエストを詰まらせる Head-of-Line ブロッキングを防ぐため、生成長に応じて優先度キューを動的に降格・割り込みするトークン粒度の多段階フィードバックキュー（MLFQ）制御（FastServe）が有効だが、毎トークン CPU で優先度入替・プリエンプション判定を行うと同期オーバーヘッドが大きく、実エンジンは FCFS や粗いチャンク単位で妥協していた。
- [ ] **`c=1..16` 常駐ループ内での LDS 生成長監視と動的スロット優先制御**
  - `c=1..16` の常駐バッチデコード（**F-3**）内で MCU が各スロットの累積生成長を LDS で管理し、長文生成へ入ったスロットを自動で低優先スロットへ降格して新規の短文応答を優先ディスパッチする。
  - ホスト介入ゼロで JCT（完了時間）と短文応答の体感レイテンシ改善を計測する。

---

## G. マルチ GPU・大容量モデルオフロード（TP / EP / PCIe）

| ID | Priority | 状態 | テーマ | 対象構成 / 主な対象ファイル | 難易度 | 期待インパクト・効果 |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **G-1** | **P2** | 一部実装（TP=2 P2P AllReduce 済） | 0-Host P2P Tensor / Expert Parallel の高度化 | マルチ GPU / `p2p_allreduce_mcu.hip`, `mcu_tp_p2p.hip` | 高 | 独立ブランチ裏での通信隠蔽・動的 EP 展開（マルチ GPU で特大） |
| **G-2** | **P3** | 未着手 | PLE / Cold Expert の PCIe ゼロコピー先読み | 1 GPU〜 / Pinned Host 連携経路 | 高 | 32 GB 超モデルのオフロード遅延隠蔽（特定用途で大） |

### G-1. `[P2]` 0-Host P2P Tensor / Expert Parallel の高度化

- **課題**: 通常のマルチ GPU Tensor Parallel（TP）は、40 層 × 2 回 = 80 回/step の RCCL 起動・ストリーム同期が発生し、小バッチ推論ではホスト起動ジッタと同期レイテンシが支配的になる。
- [x] **0-Host P2P AllReduce（実装済み）**
  - `M=3..4, H=2048` の FP16 ペイロード（**12〜16 KB**）を、各 GPU の MCU WGP が相手 GPU の P2P マップ領域（BAR1 直接書込 / fine-grained P2P）経由でスピン待ち → In-WGP SIMD で Reduce → 次層 AQL 即起動する経路を実装済み（TP=2 選択式融合経路 `SHELF_MCU_TP_P2P=1`、`p2p_allreduce_mcu.hip` / `mcu_tp_p2p.hip`）。
- [ ] **独立ブランチ裏での通信完全隠蔽**
  - `Qwen4-35B-A3B` は各層に Routed MoE と独立した `Shared Expert` や `hc` 経路を持つ。Worker がローカル完結ブランチを計算している裏で MCU WGP だけが相手 GPU の部分和を回収・加算し、TP の通信レイテンシを見かけ上ほぼ消滅させる。
- [ ] **動的 Expert Parallel（EP）への展開**
  - ルーター結果が確定した瞬間に MCU がリモート GPU 向けトークンだけを P2P プッシュし、Worker 側の計算 occupancy を一切削らずに EP 通信を捌く。

### G-2. `[P3]` PLE / Cold Expert の PCIe ゼロコピー先読み

- [ ] **Pinned Host からの MCU 主導 PCIe 直接リード・ステージング**
  - 32 GB VRAM をわずかに超えるモデルや巨大 PLE テーブルをホスト固定メモリ（pinned host memory）に逃がす場合、MCU がトークン確定直後（あるいは Top-2 予測時点）に PCIe 経由で直接リード・ステージングすることで、CPU スレッド起床なしでオフロード遅延を隠蔽する。

---

## 実装済みベースライン（完了分）

以下の施策は現行ベースラインに組み込み済みであり、上記カテゴリ A〜G の土台となる。

| 状態 | テーマ | 実装箇所・概要 |
| :--- | :--- | :--- |
| 済 | Verify 裏 Shadow N-gram / Suffix Automaton（SAM） | `mcu_mtp_verify.hip` / `micro_fsm_in_wgp_router.h`（`McuShadowNgramState`、MTP 合意型 `full_skip` / `replace` / `extend`、全 HSACO `spill=0`） |
| 済 | 低マージン Top-2 ミニツリー Verify | `mcu_mtp_verify.hip` / `micro_fsm_in_wgp_router.h`（`McuTop2TreeState`、`M<=4` 統一葉分岐・GDN / QSA / PLE 厳密対応、全 HSACO `spill=0`） |
| 済 | In-WGP 制約付きサンプリング基盤（Presence / DRY / 平坦 JSON DFA） | `include/shelf/runtime/gpu_mcu/sampling/`（`in_wgp_dry.h`, `in_wgp_presence_penalty.h`, `in_wgp_json_dfa.h`, `in_wgp_sampling_engine.h`） |
| 済 | Deadline-Guided `s_sleep`（**A-2**）・終了テール並列化＋`co_copy_hidden` In-WGP 吸収（**A-4**） | `micro_fsm_run_once.h` / `mcu_mtp_verify.hip` / `micro_fsm_in_wgp_router.h`（`wall_clock64()` `wait_ema[64]`、Lane 0/1 無バリア並列化） |
| 済 | Draft Session Hot-Vocab（**A-5**・既定 ON）・弾性ドラフト深度（**B-1**・Opt-In） | `mcu_mtp_verify.hip` / `micro_fsm_in_wgp_router.h` / `mtp_drafter.cpp`（`SHELF_MCU_DRAFT_HOT_VOCAB`, `SHELF_MCU_MTP_ELASTIC_K`） |
| 済 | Paged KV GPU フリーリスト（**F-2**・既定 ON）・Batched GPU-MCU MTP（**F-6**・`c=1..16` 既定 ON） | `mcu_batch_decode.hip` / `mcu_batch_lm_head.hip` / `continuous_batcher.cpp` / `mcu_batch_mtp.hip` / `mcu_batch_mtp_draft.hip` |
| 一部済 | 制御優先度化（**A-1**）・`PLE Gather` In-WGP（**A-3**）・動的 `hot` 圧縮（**A-6**）・Draft `RotatePrep` 融合（**A-7**）・確率サンプリング＋Gumbel-Max Coupling（**D-1**） | `aql.hip` / `micro_fsm_run_once.h` / `head_screen.hip` / `mtp_draft_megakernel.hip` / `in_wgp_sampling_engine.h` / `mcu_mtp_verify.hip` / `mcu_batch_mtp.hip` |
| 一部済 | 0-Host P2P AllReduce（TP=2） | `p2p_allreduce_mcu.hip` / `mcu_tp_p2p.hip`（`SHELF_MCU_TP_P2P=1`、継続分は **G-1**） |
| 一部済 | 複数リクエスト自律複数歩デコード基盤（`c=1..16`） | `mcu_batch_decode.hip` / `mcu_batch_decode*_megakernel.hip`（`SHELF_MCU_BATCH_DECODE=1` / `SHELF_MCU_SHARED_WGP=1` / `SHELF_MCU_BATCH_BURST`、継続分は **F-3**） |

### ベースライン詳細

1. **Verify 裏 Shadow N-gram / Suffix Automaton（SAM）**
   - [x] **実装済み**: MTP 合意型コピーモード（`full_skip` / `replace` / `extend`、`McuShadowNgramState`）として `mcu_mtp_verify.hip` / `micro_fsm_in_wgp_router.h` に実装済み（全 HSACO `spill=0`）。
   - **仕組み**: VRAM 上のコンパクトなリングハッシュ（または Suffix Table）と MCU の 128 KB LDS ホットテーブルを使い、Worker が Verify を実行している裏で MCU が直前ラウンドの受理トークンを登録・次候補列を先行探索する（クリティカルパス加算 0 µs）。コード編集・リファクタ・JSON・反復構造で MTP Draft を補完・スキップして `K=4..6` を供給できる。
2. **低マージン時の Top-2 ミニツリー Verify**
   - [x] **実装済み**: `M<=4` 統一葉分岐・GDN / QSA / PLE 厳密対応（`McuTop2TreeState`）として `mcu_mtp_verify.hip` / `micro_fsm_in_wgp_router.h` に実装済み（全 HSACO `spill=0`）。
   - **仕組み**: `refine_argmax` の top-2 マージン $\Delta = bv_1 - bv_2$ が閾値未満のポジションで、MCU が `tok1` と `tok2` の両方を Verify に並べて投入する 2 分岐ミニツリーを動的に組み立て、対応する極小 Attention マスクと GDN 状態分岐を渡す。EXL3 Verify は重み読込帯域律速のため重み読込量を増やさずに難所トークンの受理率を底上げできる。
3. **ホスト同期ゼロの In-WGP 制約付きサンプリング基盤（Presence / DRY / 平坦 JSON DFA）**
   - [x] **In-WGP DRY / Presence ペナルティ**: MCU の 128 KB LDS に直近トークンのリングバッファを常駐させ、Verify 実行中に裏で N-gram 一致とペナルティ対象トークン集合を先行計算する（`include/shelf/runtime/gpu_mcu/sampling/in_wgp_dry.h`, `in_wgp_presence_penalty.h`, `in_wgp_sampling_engine.h`）。
   - [x] **圧縮 DFA 文法ゲート（平坦 JSON）**: 状態数の小さい JSON 用 DFA 遷移表を VRAM/LDS に置き、`HeadScreen` / `refine_argmax` 直前で許可マスクを適用する（`include/shelf/runtime/gpu_mcu/sampling/in_wgp_json_dfa.h`）。配列・入れ子・JSON Schema / Regex 一般化は **E-1** を参照。

---

## 全タスク共通の通過ゲート

- [ ] **レジスタスピルゼロ**: `shelf_gpu_mcu_fsm_kernel` および全 MTP / BatchDecode HSACO で `private_segment_fixed_size == 0`（`spill=0`）を維持する。
- [ ] **形式検証と単体テスト**: `formal/gpu_mcu` の `shelf-mcu-cert`（Stage A / Stage B）と `tests/unit/test_gpu_mcu_*` が全件 PASS すること。
- [ ] **正当性と非劣化**: 既存 Greedy 経路でのビット一致、および `gfx1201` 実機での E2E `tok/s` 計測で既存デフォルト経路に対して性能劣化がないこと。
