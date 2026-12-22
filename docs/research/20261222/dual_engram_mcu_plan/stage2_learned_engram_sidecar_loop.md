# Stage 2 詳細設計・実装手順書：学習 Engram（L1）Phase 0 — Sidecar 自己検証閉ループと外部オラクル Write Gate

- **上位計画**: [README.md](README.md)
- **実験 ID**: `exp-eng-s2`
- **目的**: GPU カーネルを一切改造せずに（Phase 0）、`project_sugar` の既存 Sidecar v5（`harness_guard`）と独自の軽量記憶ストアを接続し、**「`abstain` 発火時のみオンデマンド検索 → Attention 経由注入 → 同じ Sidecar による自己再検算 → 外部オラクル連動 Write Gate」** の閉ループを構築する。これにより、Engramer が直面した **Paraphrase（再現率） vs Foil（誤発火）の二律背反** と **Self-Poisoning（誤登録汚染）** を本当に突破できるか定量検証する。
- **前提**: `project_sugar` の `shelf-compute inkling2 serve --sidecar-v5 --sidecar-config` および `shelf-server`（`chat_service.py`）が稼働していること。Stage 1 とは完全に独立して並列実行可能。

---

## 1. 設計思想：Engramer の 3 つの弱点をどう構造的に外すか

| Engramer の弱点 | Stage 2（L1 学習 Engram）の解法 |
| :--- | :--- |
| **1. 表層 n-gram ＋ 出力 logit パッチ（合成推論不可）** | 記憶の器を出力 logit ではなく **構造化テキスト断片（Phase 0）／圧縮 Knowledge KV ページ（Stage 4）** とし、モデル自身の Attention へ読ませる。言い換えや複数知識の合成推論を本体モデルが自然に行う。 |
| **2. 既知／未知の無区別（全入力へ一律介入）** | `project_sugar` の Sidecar v5 が 32〜48 tok で出力する **`abstain`（`dec=1`）** を Read/Write 双方の一次ゲートにする。本体がすでに知っている質問（誤棄権 `0`）には一切触らず、通常時は追加コストゼロ。 |
| **3. 誤登録・誤発火の二律背反（Foil 破壊 94.3% / 37.5%）** | **二重防御**: ① 記憶を注入して再生成した最初の 32〜64 tok を **同じ Sidecar v5 で再評価**し、`p_abstain` / `p_prm_fail` が明確に下がったときだけ採択（誤ヒット・Foil は自己棄却）。② Write 側は **外部オラクル（`pytest` PASS・ツール実測・ユーザー確定）** を通過した事実のみ登録し、1 件単位で Tombstone 無効化可能にする。 |

---

## 2. システムアーキテクチャ（Phase 0: カーネル無改造構成）

```mermaid
sequenceDiagram
    participant C as クライアント / OpenCode
    participant S as shelf-server (LearnedEngramArbiter)
    participant M as L1 記憶ストア (SQLite + u_bar 索引)
    participant G as shelf-compute (Inkling-2 + Sidecar v5)

    C->>S: Chat / Completion 要求
    S->>M: [例外レーン] 明示的上書き訂正エントリのみ軽量照合 (通常は空振り 0 ms)
    S->>G: 1st Pass (通常推論・harness_guard)
    G-->>S: Sidecar 判定結果 (dec, p_abstain, p_prm, u_bar_snapshot)

    alt dec == 0 (平常・本体が既知)
        S-->>C: そのままストリーミング返却 (追加遅延 0 ms・完全ロスレス)
    else dec == 1 (abstain 発火: 32〜48 tok で知識欠如検知)
        Note over S: クライアントへ即返却せず内部で 1 回折り返す
        S->>M: ハイブリッド検索 (u_bar コサイン + BM25 / 識別子一致, Top-K=3)
        alt 候補あり
            S->>G: 2nd Pass (候補知識を専用 system/context ブロックへ注入して再実行)
            G-->>S: 再評価結果 (dec2, p_abstain2, p_prm2)
            alt dec2 == 0 かつ (p_abstain - p_abstain2 >= Δ_min)
                S->>M: 該当エントリの rescue_count++
                S-->>C: 2nd Pass の回答を返却
            else 改善なし (誤ヒット / Foil / 知識不足)
                S->>M: 該当エントリの false_alarm_count++
                S-->>C: 従来通りユーザー確認メッセージ (Abstain) を返却
            end
        else 候補なし
            S-->>C: 従来通りユーザー確認メッセージ (Abstain) を返却
        end
    end
```

---

## 3. L1 学習 Engram ストアの詳細設計

### 3.1 データモデル（SQLite WAL ＋ 監査用 JSONL）

外部の重量級ベクトル DB や 470 MB MiniLM を一切導入しない。ローカル単一ファイル（例: `.shelf_memory/l1_engram.sqlite`）と追記専用監査ログ（`l1_engram_audit.jsonl`）だけで完結させる。

```sql
CREATE TABLE memory_entries (
    entry_id          TEXT PRIMARY KEY,
    namespace         TEXT NOT NULL DEFAULT 'global',
    status            TEXT NOT NULL CHECK (status IN ('ACTIVE', 'TOMBSTONE', 'GRADUATED')),
    entry_kind        TEXT NOT NULL CHECK (entry_kind IN ('MISSING_FACT', 'OVERRIDE_CORRECTION', 'PROJECT_SPEC')),
    title_key         TEXT NOT NULL,
    fact_body         TEXT NOT NULL,
    canonical_tokens  BLOB,
    u_bar_fp16        BLOB,
    u_bar_dim         INTEGER NOT NULL DEFAULT 0,
    u_bar_model_hash  TEXT NOT NULL DEFAULT '',
    entity_tags       TEXT NOT NULL DEFAULT '',
    provenance_type   TEXT NOT NULL CHECK (provenance_type IN ('USER_CONFIRMED', 'TEST_PASSED', 'TOOL_VERIFIED')),
    provenance_ref    TEXT NOT NULL DEFAULT '',
    supersedes_id     TEXT,
    hit_count         INTEGER NOT NULL DEFAULT 0,
    rescue_count      INTEGER NOT NULL DEFAULT 0,
    false_alarm_count INTEGER NOT NULL DEFAULT 0,
    created_at_ms     INTEGER NOT NULL,
    updated_at_ms     INTEGER NOT NULL
);

CREATE VIRTUAL TABLE memory_fts USING fts5(
    entry_id UNINDEXED,
    namespace UNINDEXED,
    title_key,
    fact_body,
    entity_tags,
    tokenize='unicode61'
);
```

#### 各フィールドの設計意図
- **`entry_kind` の 3 分類**:
  - `MISSING_FACT` / `PROJECT_SPEC`: 通常は **L1 遅延起動（`abstain` 発火時のみ検索）**。本体がすでに知っている領域へ一切干渉しない。
  - `OVERRIDE_CORRECTION`: **上書き訂正レーン専用**（本体が古い仕様を高い確信度で誤信している残り 13.5% を救うための例外枠）。入力プロンプトに `entity_tags` の完全一致＋強い識別子一致がある場合に限り、1st Pass 前から先制注入を許可する。
- **`u_bar_fp16`（モデル内部の静的トピック平均 $\bar{\mathbf{u}}_{1..t}$）**:
  - `project_sugar` の Sidecar v5 がすでに計算している `sidecar_u_sum / u_count`（`Inkling-2-Mini` では 2304 次元、FP16 でわずか **4.6 KB/エントリ**）を保存する。
  - 1 万件登録してもわずか 46 MB であり、全件ブルートフォースのコサイン類似度計算でも CPU（AVX2）で `< 0.5 ms` で終わる。**外部埋め込みモデル（MiniLM 等）が一切不要**になる。
- **`status` と `supersedes_id`（非破壊の訂正・削除・卒業）**:
  - 仕様変更や誤登録が判明したエントリは物理削除せず `status = 'TOMBSTONE'` へ変更し、新エントリの `supersedes_id` に旧 ID を紐づける。
  - Stage 4 の Sleep-Cycle 蒸留で本体側アダプタへ定着し、記憶なしでも `abstain` が立たなくなったエントリは `status = 'GRADUATED'` へ昇格させ、検索対象から外す。
- **`rescue_count` vs `false_alarm_count`（自動淘汰スコア）**:
  - 検索でヒットしても Sidecar 自己検算を通過できず `false_alarm_count` ばかり増える低品質エントリは、検索順位を自動減衰し、閾値超過で自動降格する。

### 3.2 ハイブリッド検索アルゴリズム（Reciprocal Rank Fusion）

外部埋め込みモデルなしで言い換え（Paraphrase）と厳密識別子（API 名・ファイル名・変数名）の双方に強くするため、以下の 2 系統を RRF（Reciprocal Rank Fusion）で統合する。

1. **系統 A: 静的潜在ベクトル $\bar{\mathbf{u}}$ コサイン検索（言い換え耐性）**
   - 1st Pass で `abstain` が発火した瞬間に、`shelf-compute` から返された `u_bar`（正規化済み $\bar{\mathbf{u}}_{1..t}$）と、同一 `u_bar_model_hash` を持つ `ACTIVE` エントリ群のコサイン類似度 $s_{\text{latent}}$ を計算する。
   - **利点**: ユーザーが異なる言い回し（日本語 ↔ 英語、同義語言い換え）で質問しても、本体 LLM 自身が意味処理した後の深層隠れ状態平均 $\bar{\mathbf{u}}_{1..t}$ は近傍に集まるため、n-gram や文字一致がゼロでも引き当てられる。
   - **足切り**: $s_{\text{latent}} < \tau_{\text{cos}}$（初期値 `0.45`、検証で調整）は候補外とする。
2. **系統 B: SQLite FTS5 BM25 ＋ 識別子抽出一致（厳密シンボル耐性）**
   - ユーザープロンプトからコード識別子（`snake_case` / `CamelCase` / パス / 型名 / 固有値）を抽出し、`memory_fts` で BM25 スコアを算出する。
3. **RRF 統合と注入予算制限**:
   - $\text{score}(e) = \frac{w_u}{k + \text{rank}_u(e)} + \frac{w_t}{k + \text{rank}_t(e)} \cdot \text{decay}(e)$（既定 $k=60, w_u=0.65, w_t=0.35$）。
   - 上位最大 `top_k = 3` 件・合計最大 `512 tokens` に厳格制限し、無関係な長文注入によるコンテキスト希釈を防止する。

### 3.3 Sidecar 自己検算プロトコル（二律背反を破る核心機構）

Engramer ver.0.03 では「検索スコアの閾値」だけで採否を決めたため、誤受理 37.5% と Paraphrase 低下のトレードオフから抜け出せなかった。Stage 2 では **検索スコアで緩めに候補を拾い（高再現率）、採否の最終関門を Sidecar v5 の内部動態変化に任せる**。

#### 検算ルール（2nd Pass 開始後 32〜64 tok 時点で判定）
1st Pass の `abstain` 発火時スコアを $(p_{\text{abs}}^{(1)}, p_{\text{prm}}^{(1)})$、L1 知識を注入した 2nd Pass の同ステップ帯スコアを $(p_{\text{abs}}^{(2)}, p_{\text{prm}}^{(2)})$ とする。

- **採択条件（すべて満たすこと）**:
  1. `dec_2 != kMcuMetaDecisionAbstainCap && dec_2 != kMcuMetaDecisionAbstainDrift`（2nd Pass で `abstain` が解除された）
  2. $p_{\text{abs}}^{(2)} < \theta_{\text{abs\_accept}}$（例: 現行 `th_abstain = 0.94` に対し十分低い `0.65` 以下）
  3. 改善幅 $\Delta p_{\text{abs}} = p_{\text{abs}}^{(1)} - p_{\text{abs}}^{(2)} \ge 0.25$（単なる境界ゆらぎではない明確な確信回復）
  4. `p_prm_fail` が悪化していない（$p_{\text{prm}}^{(2)} \le \max(p_{\text{prm}}^{(1)} + 0.05, 0.80)$）
- **棄却時（条件未達）**:
  - 2nd Pass の出力を破棄し、該当エントリの `false_alarm_count` を加算する。
  - Stage 3 統合後はここで L2（フランケン Engram）へフォールバックし、Stage 2 単独では従来通りユーザー確認メッセージ（`Abstain`）を返却する。

#### なぜこれで Foil（紛らわしい別質問）を弾けるか（仮説）
- 紛らわしい別質問（例: 「プロジェクト A の締切」を聞かれたのに「プロジェクト B の締切」が検索ヒットした）を注入しても、**Attention を通した本体モデル内部では「質問は A なのに資料は B しかない」という矛盾がそのまま残る**ため、2nd Pass の $\Delta\mathbf{u}_t$ と `ep_rate`（`"wait"`, `"however"` 等）で `abstain` が解除されない。
- この仮説を Gate 2 の Paraphrase vs Foil 実験で直接検証する。

### 3.4 外部オラクル連動 Write Gate（誤登録・Self-Poisoning の遮断）

「使い込めば勝手に全部覚える」方式は、モデルの誤答や一時的な仮定を吸い込んで必ず劣化する。Stage 2 では **Write 権限を以下の 3 経路に厳格限定** する。

| Write 経路 | 発火条件 | 登録種別 (`entry_kind`) | 外部オラクル |
| :--- | :--- | :--- | :--- |
| **経路 W1（Abstain 解決）** | 前ターンで Sidecar が `dec=1`（`Abstain`）を出し、次ターンでユーザーが事実・仕様を回答した | `MISSING_FACT` / `PROJECT_SPEC` | `USER_CONFIRMED` |
| **経路 W2（エージェント検証）** | OpenCode 等でツール調査（ファイル読込・仕様確認）を経て、**ビルド／`pytest` が PASS した**。かつ初回思考で `abstain` または初回失敗があった | `PROJECT_SPEC` | `TEST_PASSED` / `TOOL_VERIFIED` |
| **経路 W3（事後訂正・上書き）** | 1st Pass は無介入（`dec=0`）で誤答したが、ユーザーが明示的に訂正した、または `pytest` 失敗→修正→PASS で旧知識の誤りが確定した | `OVERRIDE_CORRECTION` | `USER_CONFIRMED` / `TEST_PASSED` |

#### 蒸留・正規化ルール（書き込み前サニタイズ）
- 生の長いチャットログをそのまま登録しない。確定した事実のみを **1〜3 文の簡潔な原子命題（Atomic Fact）**＋**識別子タグ（`entity_tags`）**へ整形して登録する。
- 一時的な仮定表現（「仮に〜なら」「テスト用に一時的に」）を含む発話は Write Gate で除外する。
- 登録時の `u_bar_fp16` には、**解決前の「質問＋思考 32〜48 tok 時点（`abstain` 発火時）」の $\bar{\mathbf{u}}_{1..t}$** を紐づける。これにより、次回同じ知識欠損を踏んだ瞬間の $\bar{\mathbf{u}}_{1..t}$ と直接空間一致する。

---

## 4. 追加・変更ファイル計画（Phase 0: カーネル無改造）

```text
src/apps/compute/
└── inkling2_compute.cpp            # 既存 --serve-stdio の JSON 応答へ sidecar 統計 + u_bar (base64/fp16) のオプトイン出力を追加

src/apps/server/serverlib/
├── l1_engram_store.py              # SQLite WAL + FTS5 + FP16 u_bar コサイン RRF 検索 + Tombstone 管理
├── l1_engram_arbiter.py            # dec=1 横取り・2nd Pass 折り返し・Sidecar 自己検算・Write Gate
└── chat_service.py                 # --l1-engram-db 指定時のみ Arbiter を接続（既定 OFF）

tools/learned_engram/
├── eval_paraphrase_foil.py         # Paraphrase 再現率 vs Foil 誤発火率（自己検算あり/なしアブレーション）
└── eval_opencode_two_pass.py       # OpenCode 2周目知識獲得・退行0検証ハーネス

tests/unit/
└── test_l1_engram_store.py         # WAL/Tombstone/RRF/Write Gate/自己検算ロジックの CPU 単体テスト
```

---

## 5. 詳細実装手順（ステップ・バイ・ステップ）

### Step 2.1: `u_bar`（$\bar{\mathbf{u}}_{1..t}$）のホスト可視化（最小 1 箇所）
1. `project_sugar` の `McuMetaGuardArgs::sidecar_u_sum` と `McuSidecarState::u_count` はすでに GPU 上で維持されている。
2. リクエスト終了時（または `dec=1` でバースト停止した瞬間のみ、ホットパス外）に `sidecar_u_sum`（2304 float = 9.2 KB）を 1 回だけ D2H コピーし、`u_count` で割って単位正規化した FP16 ベクトルを `--serve-stdio` のオプトインメタデータ（`--emit-sidecar-ubar`）として出力する。
3. **不変条件確認**: 通常リクエストで `--emit-sidecar-ubar` 未指定時は一切 D2H コピーを行わない。指定時でも停止時 1 回（9.2 KB ≒ 数 µs）のみ。

### Step 2.2: L1 記憶ストア（`l1_engram_store.py`）と単体テストの実装
1. SQLite WAL モード＋`memory_fts`（FTS5）のスキーマ初期化、追記・検索・`TOMBSTONE` 更新・`supersedes_id` 連鎖・`l1_engram_audit.jsonl` 書出を実装する。
2. NumPy を用いた `u_bar_fp16` の一括正規化内積と FTS5 BM25 の RRF 融合を実装する。
3. `tests/unit/test_l1_engram_store.py` で以下を CPU テストする：
   - 10,000 エントリ登録時の検索レイテンシ `< 2 ms`
   - `TOMBSTONE` 化した旧仕様が検索から完全に除外され、新仕様のみ返ること
   - `false_alarm_count` 累積による自動減衰が正しく働くこと
   - 異なる `u_bar_model_hash` のエントリが $\bar{\mathbf{u}}$ 検索で誤混合されず、テキスト検索側へ安全フォールバックすること

### Step 2.3: Arbiter（`l1_engram_arbiter.py`）と `chat_service.py` 統合
1. **SSE ストリーミングとの整合（最重要注意点）**:
   - `dec=1`（`abstain`）は思考開始 32〜48 tok で発火する。
   - `--l1-engram-db` 有効時は、思考開始から最初の `abstain` 評価ウィンドウ（例: 最大 64 tok、約 0.5 秒）だけクライアントへの SSE 送出をバッファリング（ホールド）し、
     - `dec=0` 確認 → バッファを一括フラッシュして以後は通常の即時 SSE ストリーミングへ移行。
     - `dec=1` 発火 → バッファを破棄して L1 検索 → 2nd Pass 折り返し → 自己検算通過後に 2nd Pass をストリーム送出。
   - これにより、クライアント側から見ると「途中で棄権しかけてやり直す」ノイズが一切見えず、完全に自然な応答になる。
2. **注入プロンプト契約**:
   - 2nd Pass では、検索ヒットした最大 3 件をシステム境界の専用ブロック（例: `[VERIFIED_MEMORY_CONTEXT]`）に格納し、「質問に直接関係する場合のみ参照し、無関係・矛盾する場合は無視して確認を求めること」と明記して Attention 側の自然な棄却を補助する。
3. **Write Gate API / ハーネス連携**:
   - OpenCode ハーネスおよび対話 CLI から「テスト通過・ユーザー確定」シグナルを受け取り、経路 W1/W2/W3 に該当する場合のみ登録する明示インターフェース（例: サーバー内部管理エンドポイントまたはハーネスコールバック）を用意する。

### Step 2.4: Paraphrase vs Foil 二律背反ベンチマーク（`eval_paraphrase_foil.py`）の構築と実施
Engramer ver.0.03 の評価軸をそのまま再現しつつ、より厳格な 3 集合で評価する。

1. **データ構築（計 300 問以上）**:
   - **新規架空／最新独自事実 100 件**（モデルが事前学習で絶対に知らない社内架空コード名・API 仕様・数値・設定値）を用意し、まず 1st Pass でベースモデルが `abstain` または誤答することを確認して L1 へ登録する。
   - **Paraphrase（言い換え質問）200 問**: 登録時の表現と語彙を変えた言い換え質問・日本語↔英語変換・間接推論質問（「事実 A と一般知識 B を組み合わせる 2-hop 質問」も含む）。
   - **Foil（紛らわしい別質問・敵対的類似質問）200 問**: 同じドメイン・似たエンティティ名・1 語違いだが答えが異なる未登録質問（正解は「知らない／確認を求める」）。
   - **既存知識保全（Wiki / Val 100 サブセット）100 問**: 本体モデルが元々正解できる質問。
2. **アブレーション比較（3 条件）**:
   - **(a) 常時 RAG（`abstain` ゲートなし・自己検算なし）**: 全質問で無条件検索注入。
   - **(b) `abstain` ゲートあり・自己検算なし**: `dec=1` のときだけ検索注入し、2nd Pass を無条件採択。
   - **(c) 提案方式（`abstain` ゲートあり ＋ Sidecar 自己検算あり）**: 2nd Pass の `p_abstain` 改善を確認して採択・棄却。

### Step 2.5: OpenCode 2 周目知識獲得テスト（`eval_opencode_two_pass.py`）
1. OpenCode 14 問および独自仕様を含むリポジトリ課題 8 問を用意する。
2. **1 周目**: 独自仕様の未学習タスクで Sidecar が `abstain` を発火（またはユーザー／ツール調査で解決）し、テスト通過後に Write Gate 経由で L1 へ登録されることを確認する。
3. **2 周目（表現を変えた同プロジェクト別タスク）**: 新規セッション（履歴クリア状態）で、L1 に蓄積された仕様を自動想起して 1 発で解決できるか、および既存 14 問で退行が `0` であるかを実測する。

---

## 6. Stage 2 Go/No-Go ゲート（Gate 2 判定基準）

| 検査項目 | 合格（ACCEPT）基準 | 不合格（REJECT / 方針修正）時の処置 |
| :--- | :--- | :--- |
| **G2-1: Paraphrase vs Foil（核心）** | 提案方式 (c) において **Paraphrase 正答率 `>= 85%`** かつ **Foil 誤発火（誤回答）率 `< 5%`**。さらに (b) 自己検算なしと比較して Foil 誤発火率が有意に低下すること | 自己検算しきい値（`θ_abs_accept`, `Δp_abs`）および注入フォーマットを調整。もし Sidecar 自己検算が Foil を識別できない場合、Stage 3 の専用ヘッド `engram_gain`（Foil vs 正解注入の二値分類）の追加学習を必須要件へ格上げする。 |
| **G2-2: 2-hop 合成推論** | 単純再生だけでなく「登録事実＋既存知識の合成推論」で正答率 `>= 75%`（出力 logit パッチ方式との決定的優位の証明） | 注入コンテキスト構造を見直し、必要なら思考トークン予算を再調整 |
| **G2-3: 既存タスク退行ゼロ** | 既存 Val 100 / OpenCode 14 問で退行 `0`、平常時（`dec=0`）の応答はビット一致 | `OVERRIDE_CORRECTION` レーンの発火条件を厳格化 |
| **G2-4: 訂正・削除の即時性** | `TOMBSTONE`＋新仕様登録直後の次リクエストで、旧仕様への逆戻りが `0%`、新仕様反映 `>= 95%` | 検索フィルタとキャッシュ無効化経路を修正 |
| **G2-5: OpenCode 2 周目効果** | 2 周目のターン数・総時間が 1 周目比で有意短縮（目標 `-20%` 以上）かつ PASS 率維持・向上 | Write Gate の原子命題抽出ルールを改善 |

---

## 7. 記録テンプレート（実験完了時に本節へ追記）

- **実施日 / コミット SHA**: （未実施）
- **Paraphrase / Foil / 2-hop アブレーション結果表（(a) vs (b) vs (c)）**: （未実施）
- **OpenCode 1 周目 vs 2 周目実測結果**: （未実施）
- **Gate 2 判定**: `PENDING`（`ACCEPT` / `REJECT` と根拠を追記）
