# 学習 Engram ＋ フランケン Engram × GPU-MCU ロスレス統合 総合開発計画・設計手順書

- **作成日**: 2026-12-22
- **対象リポジトリ**: `kusuriya-labs/shelf`
- **対象プラットフォーム**: AMD RDNA4 Radeon AI PRO R9700（`gfx1201`, 32 WGP / 64 CU, 64 MB MALL, 128 KiB LDS/WGP, GDDR6 公称 640 GB/s・実測 623.82 GB/s, ROCm / HIP / Linux）
- **前提資産**:
  - `project_sugar` ブランチ実証済み資産: GPU-MCU 常駐 FSM・Sidecar v5（680 KB, Residual Causal 1D-Conv）・GPU 内サブミリ秒 REWIND・`harness_guard`（参照: [project_sugar_gpu_mcu_cheats_roadmap.md](../../../mcu/project_sugar_gpu_mcu_cheats_roadmap.md)）
  - `main` 実証済み資産: GPU-MCU 基盤（[docs/mcu/architecture.md](../../../mcu/architecture.md)）、`Hy4-flash` FP8 Engram 実装（[engram.hip](../../../../src/shelf/models/hy4_flash/exec/engram.hip)）、Prefix Cache / `RotG4` KV ティアリング（[prefix_cache.md](../../../developer/prefix_cache.md)）
- **作業 worktree（推奨）**: `<repo>/.worktrees/dual-engram-mcu`（ブランチ例: `feat/dual-engram-mcu`、`project_sugar` 資産の取り込みまたはリベース上で作業）
- **ステータス**: **計画・詳細設計策定済み（未着手・ソースコード未変更）**

> [!NOTE]
> 本計画書群は [docs/research/README.md](../../README.md) の記録規約に従う。既存の実測ベースラインと未検証の仮説・試算を厳密に区別し、各 Stage 完了時に実測値および `ACCEPT` / `REJECT` の判断と根拠を追記する。測定原則は [docs/perf/methodology.md](../../../perf/methodology.md) を正本とし、本書には複製しない。

---

## 1. 構想の核心：なぜ「学習 Engram ＋ フランケン Engram × GPU-MCU Sidecar」なのか

### 1.1 先行アプローチの構造的限界と、本研究で流用する着想

本研究では、既存の外部メモリ・条件付き記憶アプローチから**有効な設計思想のみを抽出し、第三者コードを一切持ち込まずに `shelf` 独自実装として再構築する**（リポジトリ衛生規則およびクリーンライセンス維持のため）。

| 参照系譜 | 流用する考え方（採用） | 破棄する設計（不採用と理由） |
| :--- | :--- | :--- |
| **Engramer 系列** | ・ベースモデルとの残差（未学習知識の差分）に焦点を当てる発想<br>・Paraphrase（言い換え再現） vs Foil（紛らわしい別質問誤発火） vs 既存コーパス保全の 3 軸評価基準 | ・表層 2〜5 トークン suffix のみでの孤立判定（フル文脈と乖離）<br>・出力層 logit への無差別な直接加算（合成推論不可、Foil 変化率 94.3%）<br>・外部 MiniLM＋手動 `Scope`/`negative_pool` 依存の運用破綻 |
| **NemoSand 系列** | ・事前学習済み巨大モデルの静的 Engram テーブルを、異種トークナイザ・異種アーキテクチャの凍結モデルへゼロコピー `mmap` で外付けする発想<br>・因果 UTF-8 終端ブリッジによる異種トークナイザ変換<br>・共通語彙バイト完全一致アンカーによる部分空間整列 $P$<br>・**`SHUFFLED_HASH` ネガティブコントロール**による因果証明と $\alpha = 0$ ビット一致検証 | ・全トークン固定 $\alpha$ 注入（既存得意領域の劣化・非ロスレス化）<br>・毎トークン CPU 再トークン化＋NVMe ランダムリードのホットパス直列挿入（GPU-MCU 280+ tok/s 帯域ループを破壊） |
| **Project Sugar（`shelf` 既存）** | ・WGP 0 常駐 Sidecar v5（680 KB, OH `-0.08%`）による 32〜48 tok 時点での知識欠如検知（`abstain`, Val 320 Factual 誤答 `-86.5%`, 誤棄権 `0`）<br>・トピック除去動態 $\Delta\mathbf{u}_t = \mathbf{u}_t - \bar{\mathbf{u}}_{1..t}$ と静的トピック平均 $\bar{\mathbf{u}}_{1..t}$ の分離<br>・空間ではなく時間（サブミリ秒 GPU 内 REWIND）での分岐・時分割比較 | ・`abstain` 発火時に即ギブアップして終わる単方向フロー（本研究では「記憶引き当て → REWIND 再展開 → 自己検算」へ拡張する） |

### 1.2 「2 層記憶 × GPU-MCU ロスレス制御」の統一アーキテクチャ

「モデルが元々知らない広大な一般長尾知識の底上げ」と「使い込むほど増えるユーザー／プロジェクト固有の動的知識（訂正・削除可能）」は、要求性質が根本的に異なる。これらを単一の仕組みで無理やり解かず、**同一の GPU-MCU Sidecar ゲートの背後に L1（学習 Engram）と L2（フランケン Engram）の 2 層を配置する**。

```mermaid
flowchart TD
    IN["入力プロンプト / 継続生成"] --> BASE["本体 LLM 推論 (GPU-MCU 自律ループ)<br/>通常時: L1 OFF / L2 alpha=0 (100% ビット一致・I/O ゼロ)"]
    BASE -->|"16 step 毎: meta_16 + Δu_t"| SC["WGP 0 常駐 Sidecar v5 (680 KB)<br/>abstain / prm_fail / stop 評価"]
    SC -->|"dec=0 (平常・95%+)"| OUT_NORM["無介入でそのまま出力<br/>(平常時ロスレス: MAX_DELTA_LOGIT = 0)"]
    SC -->|"dec=1: abstain 発火 (32〜48 tok)<br/>または上書き訂正レーン一致"| GATE["記憶調停ゲート (Dual-Engram Arbiter)"]

    GATE -->|"1st: L1 検索 (u_bar + BM25/Entity)"| L1["L1: 学習 Engram (動的・追記/訂正/削除可)<br/>Phase 0: テキスト/Prefix注入<br/>Phase 1: 圧縮 RotG4 Knowledge KV / 動的残差"]
    L1 -->|"ヒットあり → REWIND / 再展開"| V1{"Sidecar 自己検算<br/>abstain / prm_fail 改善?"}
    V1 -->|"改善 (採択)"| OUT_L1["L1 知識付きで回答生成<br/>(寄与スコア +1)"]
    V1 -->|"未改善 / ミス → ロールバック"| L2["L2: フランケン Engram (静的・ゼロコピー mmap)<br/>ドナー事前学習 Engram (Hy4-flash / 外部 GGUF 等)<br/>UTF-8 終端ブリッジ + 整列射影 P + alpha > 0"]

    L2 -->|"REWIND + 時分割比較 (Slot 0 vs Slot 1)"| V2{"Sidecar 自己検算<br/>abstain 解除 かつ 劣化なし?"}
    V2 -->|"改善 (採択)"| OUT_L2["L2 知識付きで回答生成"]
    V2 -->|"未改善 → ロールバック"| ASK["現行通りユーザー確認 / ツール調査へ<br/>(誤答防止・ハルシネーション遮断)"]

    ASK -->|"外部オラクル解決<br/>(pytest PASS / ツール結果 / ユーザー確定)"| WRITE["Write Gate<br/>(直前 abstain 発火 OR 事後訂正 のみ許可)"]
    WRITE -->|"1件単位登録 / 古い知識 Tombstone"| L1
    L1 -.->|"Stage 4 (任意): 高頻度・高寄与知識のみ<br/>アイドル時 Sleep-Cycle 蒸留 + Sidecar 再校正"| CONSOL["MALL 常駐ブースター / 差分 Engram"]
```

### 1.3 GPU-MCU が保証する「2 重のロスレス性」

本設計が先行研究（Engramer / NemoSand / 通常 RAG）と決定的に異なるのは、以下の 2 重のロスレス契約をシステム不変条件として強制する点にある。

1. **平常時ロスレス（Zero-Touch Parity）**:
   - Sidecar が無介入（`dec=0`）かつ上書き訂正レーン非該当の区間では、L1・L2 のどちらも一切参照しない（$\alpha = 0$、ホスト I/O ゼロ、追加メモリ帯域消費ゼロ）。
   - 本体出力のロジット差は厳密に `MAX_DELTA_LOGIT == 0.0f`（ビット一致）を保証する。
2. **介入時ロスレス（Lossless-Fallback / Reversible Intervention）**:
   - L1 または L2 の注入を試行したあとも、**同じ Sidecar が 32〜48 tok の動態（`abstain`・`prm_fail`）を自己検算する**。
   - 記憶注入によって軌道が改善しない（誤ヒット・Foil 誤発火・射影ミスマッチ）場合は、GPU 内 Anchor スナップショット（または折り返し境界）へ即座にロールバックして元状態へ復帰する。これにより「記憶を足したせいで答えを壊す」事故を構造的に遮断する。

---

## 2. 対象モデルとドナー／受給マトリクス

| 区分 | 第 1 標的（先行実証） | 第 2 標的（主力横展開） | 選定根拠 |
| :--- | :--- | :--- | :--- |
| **受給モデル（本体＋Sidecar）** | `Inkling-2-Mini-EXL3-INT8-4bpw`（26.4B MoE, `hidden=2304`, 24 物理層 / 48 visits） | `Qwen4-35B-A3B-EXL3-INT8`（40 層: 30 GDN + 10 QSA, `hidden=2048`）<br>`Mistral 5 / NemoChonk` 系 | `Inkling-2-Mini` は `project_sugar` で Sidecar v5・Anchor REWIND・`harness_guard` がすでに稼働しており、最短で全 Stage を検証可能。その後、主力 `Qwen4` へ横展開する。 |
| **L2 フランケン Engram ドナー** | **ドナー A（最優先・手元資産）**: `Hy4-flash` 4 層 FP8 Engram テーブル（Layer 1, 11, 21, 31; 16 head × 98 B/head, `hidden=3072`）<br>**ドナー B（拡張検証）**: 外部巨大 Engram チェックポイント（Safetensors / GGUF の read-only `mmap`） | 同左（複数ドナー切替対応の統一バイナリコンテナ `.sfeng` / ゼロコピー `mmap` アダプタ） | `Hy4-flash` の Engram は [engram.hip](../../../../src/shelf/models/hy4_flash/exec/engram.hip) で既に完全なロード・ハッシュ仕様・FP8 復号が `shelf` 内に存在し、外部依存ゼロで即時実験できる。 |

---

## 3. 全体 Stage 構成と独立ドキュメント一覧

出力の網羅性と各 Stage の独立した実行可能性を確保するため、本計画書は **5 つの独立した詳細仕様・開発手順書** に分割する。各 Stage は明確な **Go/No-Go ゲート** を持ち、前段の仮説が棄却（`REJECT`）された場合は後続へ進まず設計を修正・撤退する。

```mermaid
flowchart LR
    S1["Stage 1<br/>フランケン Engram (L2)<br/>ゼロコピー移植 & 因果検証<br/>(exp-eng-s1)"]
    S2["Stage 2<br/>学習 Engram (L1) Phase 0<br/>Sidecar 自己検証閉ループ<br/>(exp-eng-s2)"]
    S3["Stage 3<br/>GPU-MCU ロスレス統合<br/>REWIND 時分割比較 & ABI<br/>(exp-eng-s3)"]
    S4["Stage 4<br/>学習 Engram 深化<br/>RotG4 KV 直結 & Sleep 蒸留<br/>(exp-eng-s4)"]
    S5["Stage 5<br/>総合評価・失敗対策・<br/>Qwen4/他モデル横展開<br/>(exp-eng-s5)"]

    S1 -->|"Gate 1 通過<br/>(SHUFFLED_HASH 対比で有意)"| S3
    S2 -->|"Gate 2 通過<br/>(Foil/Paraphrase 二律背反突破)"| S3
    S3 -->|"Gate 3 通過<br/>(完全ロスレス・spill=0)"| S4
    S3 --> S5
    S4 --> S5
```

> [!IMPORTANT]
> **Stage 1（L2 フランケン Engram 単独の因果検証）** と **Stage 2（L1 学習 Engram Phase 0 閉ループ）** は互いに独立しており、**並列着手が可能**かつ**片方が `REJECT` になっても他方を単独で Stage 3 へ進められるリスクヘッジ構造**になっている。

| Stage | 独立ドキュメント | 主な成果物 | 想定コード規模 | Go/No-Go ゲート（次段進出条件） |
| :---: | :--- | :--- | :---: | :--- |
| **Stage 1** | [stage1_franken_engram_causal_spike.md](stage1_franken_engram_causal_spike.md) | 独自 UTF-8 終端ブリッジ、`Hy4-flash`/外部 Engram ゼロコピー `mmap` ローダ、語彙アンカー整列 $P$（Readout / 中間層比較）、`SHUFFLED_HASH` 因果検証ツール | 約 1,200〜1,800 行 | ① $\alpha=0$ で `MAX_DELTA_LOGIT == 0.0` ② `abstain` 発火 Factual 難問で実ハッシュが `SHUFFLED_HASH` を統計的有意に上回る ③ 最適 $\alpha$ 帯と注入位置（Readout vs 中間層）の確定 |
| **Stage 2** | [stage2_learned_engram_sidecar_loop.md](stage2_learned_engram_sidecar_loop.md) | カーネル無改造 L1 記憶ストア（WAL/JSONL+SQLite）、$\bar{\mathbf{u}}$＋BM25 ハイブリッド検索、`harness_guard` `dec=1` 横取り＋再生成自己検算、外部オラクル Write Gate、上書き訂正レーン・Tombstone 管理 | 約 1,400〜2,000 行 | ① Paraphrase 再現率 $\ge 85\%$ かつ Foil 誤発火 $< 5\%$（Sidecar 自己検算あり vs なしで有意差）② Val 100 / OpenCode 既存タスク退行 `0` ③ OpenCode 2 周目知識獲得テストで明確な PASS 増 |
| **Stage 3** | [stage3_gpu_mcu_lossless_integration.md](stage3_gpu_mcu_lossless_integration.md) | `meta_guard_abi.h` / `mcu_decode_abi.h` / `micro_fsm_in_wgp_meta_guard.h` 拡張、`sidecar_u_sum` デバイス公開、固定 2 スロット時分割比較（Anchor + Candidate）、オンデマンド `SCOPE_SYS` L2 要求プロトコル、HSACO 静的検査・Lean 4 検証更新 | 約 1,800〜2,600 行 | ① 無介入時 `MAX_DELTA_LOGIT == 0.0`・`tok/s` 劣化 `< 1%` ② 全変更カーネルで `vgpr_spill == 0`, `sgpr_spill == 0`, `Waterfall == 0` ③ 同一バースト REWIND 不変条件・Lean 4 証明 PASS |
| **Stage 4** | [stage4_learned_engram_consolidation.md](stage4_learned_engram_consolidation.md) | 事前計算 `RotG4` Knowledge KV ページ直接アタッチ（テキスト再 Prefill 削減）、LDS 2.8 KiB 対角オンライン適応（Project Sugar ⑧ 接続）、アイドル時 Sleep-Cycle 文脈蒸留（MALL Rank-32 ブースター / 差分 Engram）＋ Sidecar 共進化再校正＋ L1 卒業制御 | 約 2,000〜3,000 行 | ① Knowledge KV 直結で L1 想起レイテンシをテキスト再 Prefill 比 50%+ 削減 ② オンライン適応で発散ゼロ・`spill=0` ③ 蒸留後に一般コーパス KLD 劣化ゲート通過かつ焼き込み知識で `abstain` 解除を確認 |
| **Stage 5** | [stage5_evaluation_and_cross_model_rollout.md](stage5_evaluation_and_cross_model_rollout.md) | 総合評価スイート（封印 468 問・SimpleQA・Paraphrase/Foil・OpenCode マルチセッション・ABBA スループット）、既知の失敗モード対策チェックリスト、`Qwen4-35B-A3B` / `Qwen3.8-Flash-Next` / `Mistral 5` 横展開手順 | 検証・展開手順＋軽量スクリプト | ① 全受入テスト PASS（GPU テスト skip 不可）② `docs/perf/current.md`・`docs/developer/default_policies.md` 再評価レポート完了 ③ 横展開チェックリスト全項目クリア |

---

## 4. 全 Stage 共通の非機能要件・規約・CI ゲート

本プロジェクトでは [AGENTS.md](../../../../AGENTS.md) および [docs/mcu/architecture.md](../../../mcu/architecture.md) の原則を全 Stage で厳格に遵守する。

### 4.1 コーディング・ライセンス・衛生契約
1. **独自実装の徹底（クリーンルーム原則）**: Engramer・NemoSand 等の第三者ソースコードを 1 行もコピーしない。アルゴリズム原理（UTF-8 終端ブリッジ、共通語彙線形整列、`SHUFFLED_HASH`、残差記憶、Paraphrase/Foil 評価）のみを `shelf` の C++20 / HIP / Python 規約でスクラッチ実装する。
2. **公開ヘッダ include 規則**: `include/shelf/...` の公開ヘッダは必ず `<shelf/...>` 形式で include し、相対パスや `src/...` パスを使わない。
3. **コメント禁止（コード側）**: ソースコード（`.h` / `.cpp` / `.hip` / `.py`）にコメントを書かない。設計意図・数式・契約はすべて `docs/`（日本語）へ記述する。
4. **エントリポイント制約**: 新規実行ファイルを追加しない。すべての CLI / サービング機能は既存 3 エントリポイント（`shelf-compute` / `shelf-server` / `shelf-bench`）および単体テスト（CTest）へ統合する。
5. **既定 OFF の Opt-In 契約**: L1（学習 Engram）・L2（フランケン Engram）ともに既定 OFF とし、明示フラグ指定時のみ有効化する。未指定時の既存推論経路に対する数値変化・性能劣化・メモリ増加をゼロに保つ。

### 4.2 GPU-MCU・リソース・テンソル安全契約
1. **HSACO 静的安全性ゲート**: GPU-MCU 関連カーネル（`micro_fsm.hip`, `mcu_decode_megakernel.hip`, L2 注入カーネル等）を変更した場合、`scripts/check_mcu_hsaco_static_safety.py` で以下を全件通過させる。
   - `vgpr_spill_count == 0`
   - `sgpr_spill_count == 0`
   - `private_segment_fixed_size == 0`
   - `uses_dynamic_stack == false`
   - `Waterfall == 0`
2. **同一バースト REWIND 不変条件**: `(cur_pos - sn.pos) == (cur_burst_step_idx - sn.output_step_idx)` をすべての巻き戻し分岐で検証し、SSE ストリーミング（`capped=16`）時のバーストまたぎ破綻を防止する。
3. **明示的シャットダウンと決定論的解放**: `mmap` したドナー Engram、ホスト側インデックス、GPU アリーナビューにはすべて明示的 `shutdown()` を用意し、途中失敗時も残りリソースを必ず解放する。production `Tensor` を raw pointer から生成しない。
4. **既定ポリシー再評価**: Stage 3・Stage 4 で推論経路や KV / Verify 挙動へ影響を与える場合は、[docs/developer/default_policies.md](../../../developer/default_policies.md) を確認し、再評価要否をレポートへ明記する。

---

## 5. 確定ベースライン（既存実測値）と未検証仮説の境界

[docs/research/README.md](../../README.md) に従い、現時点の確定値と本研究の仮説目標を明確に分離する。

### 5.1 確定ベースライン（`project_sugar` HEAD `2adc6006` 実測済み）
- **Control WGP 0 FSM + Sidecar v5（680 KB）**: 常駐監視オーバーヘッド `-0.08%`、D2H レス burst `8.95 → 7.82 ms/tok`。
- **封印 468 問評価（`Inkling-2-Mini-EXL3-INT8-4bpw`, `RotG4`, `effort=0.2`）**:
  - Val 100: `58/100 → 66/100`（Code Hard `5 → 8/25`、誤棄権 `0`）
  - Pilot 48: 誤答 `16 → 3`（`-81.3%`）
  - Val 320: 誤答 `90 → 40`（Factual 誤答 `52 → 7`, `-86.5%`、総時間 `-15.8%`）
- **OpenCode v2.6.4 ハーネス 14 問（`harness_guard`）**: `6/14 (42.9%) → 10/14 (71.4%)`（退行 `0`）、総時間 `-18.7%`、総トークン `-21.6%`、コーディング問題での誤棄権 `0`。

### 5.2 本研究の未検証仮説（各 Stage の実測で検証する対象）
- **仮説 H1（Stage 1）**: 異種モデルの事前学習済み Engram テーブル（`Hy4-flash` / 外部巨大 Engram）から語彙アンカー整列 $P$ を通じて注入したベクトルは、`abstain` 発火時の長尾 Factual 問題に対し、`SHUFFLED_HASH` 対照群を有意に上回る正答率改善（目標: `abstain` 発火 Factual の 15〜35% 以上を救済）をもたらす。
- **仮説 H2（Stage 2）**: `abstain` 発火を起点とした L1 動的知識のオンデマンド注入に、同じ Sidecar v5 による再評価検算（`abstain` 解除確認）を組み合わせることで、Foil 誤発火率 `< 5%` と Paraphrase 再現率 `>= 85%` を両立できる。
- **仮説 H3（Stage 3）**: GPU-MCU の時分割比較（Slot 0 Anchor vs Slot 1 記憶注入）と無介入時 $\alpha = 0$ バイパスにより、通常ワークロードの `MAX_DELTA_LOGIT == 0.0` と速度劣化 `< 1%` を維持したまま L1/L2 を統合できる。
- **仮説 H4（Stage 4）**: 事前計算 `RotG4` Knowledge KV ページの直接アタッチにより L1 想起の追加遅延を半減でき、さらに Sleep-Cycle 文脈蒸留と Sidecar 共進化キャリブレーションにより一般性能 KLD 劣化を抑えつつ頻出知識を本体側アダプタへ定着できる。

---

## 6. 推奨着手順（全体実行フロー）

1. **準備**: `project_sugar` の Sidecar v5 資産を統合した専用 worktree（`.worktrees/dual-engram-mcu`）を作成し、CPU 単体テスト＋既存 `Inkling-2-Mini` Sidecar v5 スモークが通ることを確認する。
2. **並列先行（Stage 1 ＆ Stage 2）**:
   - **トラック A**: [stage1_franken_engram_causal_spike.md](stage1_franken_engram_causal_spike.md) に従い、`Hy4-flash` ドナーを用いたフランケン Engram の `SHUFFLED_HASH` 因果検証（Gate 1）を完了する。
   - **トラック B**: [stage2_learned_engram_sidecar_loop.md](stage2_learned_engram_sidecar_loop.md) に従い、カーネル無改造の L1 学習 Engram 閉ループで Paraphrase/Foil 二律背反と OpenCode 2 周目テスト（Gate 2）を完了する。
3. **GPU-MCU 統合（Stage 3）**: Gate 1・Gate 2 の通過成果（片方のみ通過した場合は通過分のみ）を [stage3_gpu_mcu_lossless_integration.md](stage3_gpu_mcu_lossless_integration.md) に従って GPU-MCU へ統合し、完全ロスレスと `spill=0`（Gate 3）を確立する。
4. **深化・横展開（Stage 4 ＆ Stage 5）**: [stage4_learned_engram_consolidation.md](stage4_learned_engram_consolidation.md) で KV 直結・オンライン適応・睡眠蒸留へ拡張し、[stage5_evaluation_and_cross_model_rollout.md](stage5_evaluation_and_cross_model_rollout.md) の総合ベンチマークと `Qwen4-35B-A3B` 横展開を完了する。
