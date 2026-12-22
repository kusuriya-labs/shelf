# Stage 5 詳細設計・実装手順書：総合評価ベンチマーク・失敗モード対策・主力モデル横展開ガイド

- **上位計画**: [README.md](README.md)
- **実験 ID**: `exp-eng-s5`
- **目的**: Stage 1〜4 で構築した「学習 Engram（L1）＋ フランケン Engram（L2）× GPU-MCU ロスレス統合」について、本番サービング受入基準に基づく総合評価（出力一致・KLD・Paraphrase/Foil・OpenCode マルチセッション・VRAM・ABBA スループット・既定ポリシー再評価）を完了し、先行実装モデル（`Inkling-2-Mini`）から主力モデル（`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Mistral 5 / NemoChonk`）へ横展開するための標準手順を確立する。

---

## 1. 総合評価プロトコル（[docs/perf/methodology.md](../../../perf/methodology.md) 準拠）

すべての性能・品質主張には、**出力一致・精度（正答率 / KLD）・VRAM・再現条件（モデル SHA・量子化・KV dtype・CLI 引数・環境変数）** を必ず併記し、都合のよい条件だけを選別しない。required acceptance では GPU テストの skip を失敗扱いとする。

### 1.1 5 大ベンチマークスイート

| スイート | 対象データセット・条件 | 測定指標 | 合格ライン |
| :--- | :--- | :--- | :--- |
| **Suite 1: 平常時ロスレス＆ABBA 速度** | `Inkling-2-Mini`（`RotG4`, `c=1`, 256〜2048 tok）で OFF / ON（無介入区間）を ABBA 4 試行以上 | `MAX_DELTA_LOGIT`, トークン一致率, `tok/s` 差分, 追加 VRAM (MiB) | `MAX_DELTA_LOGIT == 0.0f`、一致 100%、`tok/s` 差 `< 1.0%`、VRAM 増 `<= 160 MiB`（L2 込） |
| **Suite 2: 封印 468 問（既存能力保全＋L2 底上げ）** | Val 100（Math/Code）+ Pilot 48 + 総合 Val 320（Factual 70 含む） | Baseline / Sidecar v5 単体 / **v5 + L2 (REAL vs SHUFFLED)** の正答率・誤答数・誤棄権数・総時間 | Val 100・Pilot で退行 `0`、誤棄権 `0`。L2 採択時は Factual 救済で `REAL_HASH > SHUFFLED_HASH` が有意 |
| **Suite 3: Paraphrase vs Foil vs 2-hop（L1 二律背反）** | 新規未学習 100 事実から生成した Paraphrase 200 問・Foil 200 問・2-hop 推論 100 問・保全 100 問 | 再現率、Foil 誤発火率、2-hop 正答率、TOMBSTONE 訂正反映率 | Paraphrase `>= 85%`、Foil `< 5%`、2-hop `>= 75%`、旧仕様逆戻り `0%` |
| **Suite 4: OpenCode マルチセッション知識獲得** | 既存 OpenCode 14 問 ＋ プロジェクト独自仕様課題 8 問（セッション 1 → Write Gate → セッション 2 別表現課題 → 仕様変更 TOMBSTONE → セッション 3） | PASS 率、退行タスク数、総ターン数、総時間、総トークン、誤登録件数 | 既存 14 問退行 `0`（`10/14` 以上維持）、独自課題セッション 2 の PASS 向上＆時間 `-20%` 以上、誤登録 `0` |
| **Suite 5: 安全性・耐久性・CI ゲート** | SSE ストリーミング 200 連続リクエスト（途中キャンセル・タイムアウト注入・高負荷混在）、HSACO 静的検査、Lean 4 `shelf-mcu-cert` | クラッシュ数、リーク数（`alloc_log`/KV ページ/`mmap`）、Spill/Waterfall、形式証明 | クラッシュ `0`、リーク `0`、`vgpr_spill == 0`、`Waterfall == 0`、Lean 4 全証明 PASS |

### 1.2 既定ポリシー再評価チェック（`AGENTS.md` 必須項目）
- Stage 3・Stage 4 の完了時、[docs/developer/default_policies.md](../../../developer/default_policies.md) を確認し、以下への影響と再評価要否をレポートへ明記する：
  - `auto_verify_budget (B)` / Dyn-K / Graph ON・OFF / Megakernel / 推奨トポロジ
  - 本機能は既定 OFF（オプトイン）のため既定ポリシー変更不要となる想定だが、共有 WGP 0 の VGPR/LDS 収容容量や Paged KV フリーリスト予約量に影響がある場合は、同一コミットで `default_policies.md` を同期更新する。

---

## 2. 実機運用での失敗モード・落とし穴対策チェックリスト

`project_sugar` 実機開発（`project_sugar` ブランチの `docs/research/20261220/gpu_mcu_sidecar_report_and_transfer_guide.md` 参照）および本研究固有のリスクから抽出した事前防止リスト。

| # | 失敗モード | 症状・原因 | 必須対策 |
| :---: | :--- | :--- | :--- |
| **1** | **SSE バースト跨ぎ REWIND** | `capped=16` のストリーミング中に前バーストの Anchor へ巻き戻し `done > capped` でクラッシュ | `mcu_meta_can_rewind_now` で `(cur_pos - sn.pos) == (cur_burst_step_idx - sn.output_step_idx)` を必須検査。範囲外はホスト折り返し経路へ自動委譲 |
| **2** | **SSE 途中やり直しによるクライアント出力汚染** | 1st Pass の思考冒頭を SSE 送信済み状態で `abstain` → L1/L2 再生成すると、クライアントへ二重の思考片が飛ぶ | L1/L2 有効時は最初の `abstain` 判定ウィンドウ（最大 64 tok）のみサーバー側で SSE バッファリングし、`dec=0` 確定または再生成検算通過後にフラッシュする |
| **3** | **推論予算スケールによる `stop_min_t` 膨張** | OpenCode 等が `max_tokens=8192` を送ると比率設定が膨らみ `length` 打ち切りが発生 | ハーネスプロファイルでは `hard_t_cap_ratio = 0.55` 上限を維持し、L1 知識注入分のトークン予算を差し引いた残余で制御する |
| **4** | **ツール呼び出し阻害** | `StopToAnswer` や L1 注入プロンプトがテキスト出力を強制し、エージェントの Tool Call を潰す | 橋渡しはメッセージ開始境界（Inkling-2 `[200010, 200001]` / Qwen `</think>\n\n`）で止め、L1 注入文言でもツール実行の自由を維持する |
| **5** | **モデル切替時の `u_bar` 空間不整合** | `Inkling-2` で保存した `u_bar_fp16`（2304D）を `Qwen4`（2048D）でそのままコサイン検索すると破綻 | `memory_entries.u_bar_model_hash` で厳密照合し、不一致エントリは $\bar{\mathbf{u}}$ 検索から除外して FTS5 BM25 検索へ自動フォールバック（バックグラウンド再埋め込みも可） |
| **6** | **Self-Poisoning（誤答の自己強化）** | モデルの誤答や一時的な仮定が L1 へ登録され、以後の回答を永続汚染する | Write Gate を外部オラクル（`TEST_PASSED` / `TOOL_VERIFIED` / `USER_CONFIRMED`）に限定し、`false_alarm_count` による自動降格と `TOMBSTONE` 即時無効化＋監査 JSONL を必須化 |
| **7** | **L2 ドナー I/O のページキャッシュ圧迫** | 200 GB 級ドナー `mmap` がホスト RAM を食い潰し、通常推論のページフォールトが増える | Stage 1〜3 を通じて `MADV_RANDOM` ＋ 救済時のみ必要行 `MADV_WILLNEED` に限定し、既定で `mlock` や全表 `MADV_POPULATE_READ` を行わない（`Hy4-flash` の `--moe-cpu` 併用時保護契約と同様） |
| **8** | **HSACO VGPR スピルによる共有 WGP 破綻** | メールボックスや適応更新ロジック追加で `shelf_gpu_mcu_fsm_kernel` が VGPR スピルし、WGP 0 同居容量が崩壊 | cold パス分離・`noinline` 活用＋毎コミット `scripts/check_mcu_hsaco_static_safety.py` で `spill=0`, `Waterfall=0` を確認 |

---

## 3. 主力モデル横展開ガイド（`Inkling-2-Mini` → `Qwen4` / `Qwen3.8` / `Mistral 5`）

`Inkling-2-Mini` で全 Gate を通過した後、以下の優先順で `shelf` 主力モデルファミリーへ展開する。

### 3.1 再利用コンポーネント vs モデル固有差し替え箇所

| コンポーネント | 再利用性 | モデル固有の作業 |
| :--- | :---: | :--- |
| **L1 記憶ストア（SQLite + FTS5 + RRF + Write Gate）** | **100% 再利用** | 不要（`u_bar_model_hash` でモデル別潜在ベクトルを自動分離） |
| **L2 ゼロコピー `mmap` ローダ・UTF-8 終端ブリッジ・`SHUFFLED_HASH`** | **100% 再利用** | 受給モデルの `tokenizer.json` と `lm_head` を使って `build_alignment.py` を 1 回実行し、モデル専用 `.sfeng` を生成するだけ（約 10 分） |
| **Sidecar v5 カーネル（`micro_fsm_in_wgp_meta_guard.h`）＆ `dual_engram_abi.h`** | **ほぼ完全再利用** | `hidden_dim` のパラメータ化と、制御トークン（`<think>` / `</think>` / EOS）および `epistemic_token_ids`（40〜50 語）の差し替え |
| **Sidecar v5 重み（`.bin`）** | **モデルごとに再学習** | 共通問題集 `model_extends/questions/train.jsonl`（2,663 問）で 2〜3 時間のトレース収集＋5 分のオフライン学習＋LODO 検証（`factual_abstain_auroc >= 0.88`, 誤棄権 `0`） |
| **GPU 内 REWIND 状態退避（Slot 0 / Slot 1）** | **モデル構造依存** | 各モデルの物理状態（下記 3.2〜3.4 節）に合わせて退避・復元ノードを接続 |

### 3.2 第 2 標的：`Qwen4-35B-A3B` / `Qwen3.8-Flash-Next`（`src/shelf/models/qwen4/`）
- **物理構造**: 40 層（30 GDN + 10 QSA）、`hidden=2048`、256 experts top-8、MTP 自律ループ（`mcu_mtp_verify.hip`）＋ Batched MCU MTP（`mcu_batch_mtp.hip`）稼働済み。
- **固有の実装ポイント**:
  1. **タップ点接続**: 層 24（60%）と層 34（85%）の隠れ状態から `cos_p` / `rel_d` および $\mathbf{v}_t$ を `McuMetaGuardArgs` へ接続する（非ループモデルのため `enable_alpha = 0`）。
  2. **固定 2 スロット退避**: 30 層 FP32 GDN Recurrent State（**60 MiB/slot × 2 = 120 MiB VRAM**、退避+復元 `0.19 ms` @ 640 GB/s）＋ Conv1D 状態＋ 10 層 QSA KV ポインタを退避対象にする。
  3. **MTP 投機ループとの共存契約**:
     - 通常時（`l2_active_flag == 0`）は現行の `SHELF_MCU_MTP=2`（`K=4`, `M=5` 高速 Verify, Shadow N-gram, Draft Hot-Vocab）へ一切干渉しない。
     - `abstain` 発火による L2 救済区間中だけ、安全側で一時的に `K=1`（または AR 1 行デコード）へ落とし、救済検証完了後に元の MTP 投機へ復帰させることで、多行 Verify 時の L2 バッファ複雑化を回避する。
  4. **先行導入ルート**: `harness_guard` + L1（Phase 0 サービング折り返し）なら、GDN スナップショット実装を待たずに **タップ接続＋Sidecar 再学習の 1 日規模** で即導入できる。

### 3.3 第 3 標的：`Mistral 5 / NemoChonk`（`src/shelf/models/mistral5/`）
- **物理構造**: `tekken` 262,144 語彙トークナイザ採用モデル群。
- **固有の実装ポイント**:
  1. `CausalUtf8SuffixBridge` のバイトレベル BPE 境界処理を `tekken` 語彙で単体テスト（英・日・コード 1,000 文で一致率 `>= 99.5%` 確認）。
  2. `Hy4-flash` ドナーおよび外部巨大 Engram ドナーに対する語彙アンカー数とホールドアウト整列精度を計測し、Gate 1 を再確認する。
  3. GPU-MCU 非対応の構成では、まず Stage 2（サービング層折り返し＋L1 学習 Engram）と L2 オンデマンド注入を標準 HIP 経路で稼働させ、効果確認後に MCU 化を判断する。

### 3.4 第 4 標的（参考）：`MuseGlimmer 1.5`（`src/shelf/models/muse_glimmer/`）
- **物理構造**: 52 層 Dense、`hidden=6656`、39 SWA + 13 **NoPE Global**、**Recurrent State ゼロ**。
- **特筆すべき親和性**:
  - Recurrent State がゼロかつ線形 Paged KV のため、**任意位置への REWIND コストがほぼゼロ**。
  - Global 13 層が **NoPE（位置回転なし）** であるため、Stage 4 Part A の **方式 A-2（Pre-RoPE 変換不要の `RotG4` Knowledge KV 直接アタッチ）** と最も相性が良い。
  - [muse_glimmer_mcu_development_plan.md](../../20261221/muse_glimmer_mcu_development_plan.md) の Phase 4a（GPU-MCU AR + Lossless-Fallback REWIND）完了後に接続するのが最短ルートとなる。

---

## 4. 最終ドキュメント反映とクローズ手順（`AGENTS.md` docs lifecycle 準拠）

全 Stage の実験が完了した時点で、以下のようにドキュメントを正規化してクローズする。

1. 各 Stage 文書（`stage1`〜`stage5`）の「記録テンプレート」に実測値・コミット SHA・`ACCEPT` / `REJECT` 判定をすべて記入する。
2. 採択されて本番機能となった仕様（CLI フラグ・環境変数・ABI 契約・安全ゲート）のみを現在形で `docs/developer/` および `docs/user/` へ反映する（過去の試行錯誤・棄却案は `docs/research/20261222/dual_engram_mcu_plan/` に留め、`docs/developer/` へ持ち込まない）。
3. 新規実測スループット・VRAM・品質値を `docs/perf/current.md` へ反映し、必要に応じて `docs/developer/default_policies.md` を同一コミットで同期する。
4. 単発スパイク用スクリプトで今後継続利用しないものは削除し、`tools/` の衛生規則を維持する。
