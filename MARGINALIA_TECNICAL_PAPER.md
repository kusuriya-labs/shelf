# Shelf Marginalia — テクニカルペーパー
## NoPE Global 13 層 × QSA 長期 KV バンクによる学習ゼロ・推論合成型オンライン記憶アーキテクチャ

- **対象ランタイム**: Shelf（AMD RDNA4 / Radeon AI PRO R9700 `gfx1201` 専用推論エンジン）
- **対象モデル**: `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`（52 層：39 SWA + 13 NoPE Global）
- **作成日**: 2026-12-25
- **ステータス**: 設計仕様・Gate 0 実機実証済み（Gate 1 異セッション移植実装中、Gate 2〜3 段階検証計画）

---

## 要旨（Abstract）

本稿では、凍結された 30B パラメータモデル（`Muse-Glimmer-1.5-30B`）に対し、追加学習や再蒸留を一切行わずにセッション跨ぎのオンライン記憶・算術やコード適用を含む推論合成・即時仕様上書き・一般タスク完全無劣化を実現する **Shelf Marginalia** の次世代アーキテクチャを提案する。

従来の外付け記憶方式は、大きく 2 つの課題に直面していた。

1. **出口注入型（L1 Delta-PLE / Layer 52 Readout Patch）の限界**: 文字列ハッシュに基づく 1:0 の離散介入は固有名詞の直接想起に強い反面、モデルの思考（`to=self`）や中層の Self-Attention 回路を通らないため、同一ターン内の推論合成（「先のポートに `+1` すると？」）ができず、モデル本体による自己否定（「前回の自分の発言はハルシネーションかもしれない」）を引き起こす。
2. **外付け連続記憶行列（Multi-Bank GDN 等）の学習コスト**: 凍結 30B 本体の全層逆伝播を伴う大規模メタ学習（100M〜500M tok 規模）が必要であり、個人・小規模環境（1〜4× R9700）での継続開発 ROI に見合わない。

本設計は、`Muse-Glimmer-1.5` の **52 層のうち 13 層の Global Attention 層が NoPE（位置埋め込みなし）である** という構造的特性と、既存の **ネイティブ QSA v2（`SFQSA002` INT8 `sudot4`）** および **RotG4 `k5v4` Paged KV** を組み合わせることで、**NoPE Global 13 層の KV ページ自体を永続長期記憶バンク（`.sfkvbank`）としてセッション間で仮想マウントする** アプローチを採用する。

コード無改造の先行検証（Gate 0、SWA 窓 2,048 を 4,210 tok の無関係文脈で完全に押し出した条件）において、GA フォールバック完全禁止（`0` 回）・遠距離予算わずか `64` ブロック（256 tok 分）の強制スパース条件でも、直接想起・`+1` 等の算術推論合成・コード/翻訳適用・1 文字違い Foil 防御の全 20 問で **`20/20 (100.0%)`** を学習ゼロで達成した。

---

## 1. 背景と設計方針の転換

### 1.1 対象ハードウェアと推論制約

Shelf は汎用抽象化を排し、AMD RDNA4（`gfx1201` / Radeon AI PRO R9700）の物理特性に特化して設計されている。

- **計算・キャッシュ階層**: 32 WGP（64 CU）、L1 32 KB/CU、L2 8 MB、L3（MALL）64 MB、GDDR6 32 GiB（公称 640 GB/s、実測 623.82 GB/s）。
- **Decode 律速**: 30B EXL3-INT8 4bpw モデルの活性重みは L3 64 MB を大きく上回るため、Decode 速度の天井は DRAM 帯域 640 GB/s である。
- **GPU-MCU 協調実行**: 推論ホットパスは常駐 GPU-MCU カーネルと DFlash-2 適応投機（鎖 ↔ 親条件付きミニツリー切替）で駆動され、全 3,400 超カーネルでレジスタ spill 0 / Waterfall 0 を維持する。

### 1.2 アプローチ比較と選定理由

4× R9700 以下の個人開発リソースで、実エージェントワークロード（OpenCode 等）のセッション跨ぎ記憶と推論合成を両立するため、3 方式を比較評価した。

| アプローチ | 追加学習コスト | 推論合成（`+1`・比較・コード適用） | 仕様上書き・削除 | 1 文字違い Foil 耐性 | 採否 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **出口 L1 Delta-PLE**（L52 文字列ハッシュ） | 低（数秒） | 不可（1:0 出口パッチ・自己懐疑発生） | 差分再蒸留が必要 | 高（0%） | 主軸から除外 |
| **外付け Multi-Bank GDN**（中層 Fast Weight） | 極大（100M〜500M tok、数日〜2 週間） | 学習成立時は可 | Delta Rule 減衰 | 容量上限で混線 | 不採用 |
| **NoPE Global 13 層 × QSA 長期 KV バンク（本設計）** | **ゼロ（0 秒）** | **◎（初日から 30B 本体がそのまま思考・計算）** | **即時論理削除（Tombstone・Stale Bleed 0%）** | **◎（Gate 0 で 5/5 正答）** | **採用（本命）** |

### 1.3 本方式が成立する 3 つの物理的根拠

1. **NoPE Global 13 層の位置不変性**:
   `Muse-Glimmer-1.5` の 52 層は、39 層の Sliding Window Attention（SWA、窓 2,048、RoPE あり）と 13 層の Global Attention（層インデックス `[3, 7, 11, ..., 51]`、**NoPE：位置回転なし**）で構成される。通常の RoPE モデルでは過去セッションの KV ページを別セッションへ移設すると回転角が破綻するが、NoPE 層は位置依存の回転を持たないため、任意のセッションから切り出した KV ページを別セッションへ直接差し込める。
2. **事前学習済み推論回路の無劣化活用（学習ゼロ）**:
   Global 13 層は L3〜L51 の全深さに均等配置されている。浅〜中層の Global Attention（L3〜L19）が長期 KV バンクから事実（例: ポート番号 `47192`）を読み出せば、後続 30 層以上の Self-Attention と MLP がそのまま思考（`to=self`）・算術（`+1` → `47193`）・単位換算・コード適用を自然に遂行する。
3. **既存 QSA v2（`SFQSA002`）と KV ティアリング基盤の直接流用**:
   9.70M tok 蒸留済みの NoPE Global 13 層向け INT8 `sudot4` インデクサ（`55.4 MB`、`1M tok` 完走 `14.21 tok/s`・`read_file` 39/39 実証済み）と RotG4 `k5v4` Paged KV を、そのまま長期 KV バンクの検索・圧縮フォーマットとして転用できる。

---

## 2. 全体アーキテクチャ

### 2.1 システム構成図

```mermaid
flowchart TB
    subgraph Client["クライアント / エージェント (OpenCode / OpenAI 互換 API)"]
        U_IN["ユーザー発話 / ツール確定結果"]
        U_OUT["回答・ツール実行出力"]
    end

    subgraph Runtime["推論ノード: Shelf Marginalia on AMD RDNA4 (R9700 GPU-MCU)"]
        PRE["Prefill 実行 (凍結 30B EXL3-INT8 4bpw)"]
        CAP["KV キャプチャ (user/tool のみ・BOS 除外・assistant 書込禁止)"]

        subgraph Core30B["MuseGlimmer 1.5 30B コア (52 層・完全凍結)"]
            SWA["39 SWA 層 (窓 2048・現在会話のみ参照 / 無汚染)"]
            GA["13 NoPE Global 層 (L3..L51・位置回転なし・RotG4 k5v4)"]
            BODY["残余推論回路 (思考 to=self・算術 +1・比較・コード合成)"]
        end

        QSA["ネイティブ QSA v2 インデクサ (SFQSA002 INT8 sudot4)"]
        GATE["ゼロ発火ゲート (スコア閾値 tau_mem 未満は 0 枚マウント)"]
        MOUNT["仮想ブロックテーブル合成 (BOS Sink -> 選択バンク KV -> 現在会話 KV)"]
        DF2["DFlash-2 適応投機 (M=16/32 鎖-木切替 + Online Suffix)"]
    end

    subgraph Memory["主記憶: 長期 KV バンク (MuseKvBankRuntime / .sfkvbank / 約 8.0 KB per tok)"]
        VRAM_B["VRAM 常駐バンク (〜10 万 tok / 約 800 MB)"]
        HOST_B["Host RAM mmap アーカイブ (〜100 万 tok / 約 8.0 GB)"]
        META["チャンクメタデータ (chunk_id / role / qsa_centroid / tombstone / LRU)"]
    end

    subgraph BgOps["裏メンテナンス & 任意補助記憶 (再学習ゼロ主軸)"]
        TOMB["即時論理削除 (仕様上書き時: 類似 centroid 旧チャンクに tombstone=1)"]
        COMP["睡眠コンパクション (学習ゼロ: Tombstone 物理回収 / LRU 退避)"]
        AUX_L2["任意補助: L2 Semantic Memory (SFL2M001 / 3.27 MB MALL / 条件付き抽象ルール)"]
        AUX_SWI["任意補助: 後半 4 層 SwiGLU-LoRA (3.41 MB MALL / 全般スタイル・監査手順のみ低頻度)"]
    end

    U_IN --> PRE
    PRE --> CAP
    CAP -->|"Global 13 層 k5v4 ページ + QSA INT8 キー抽出"| VRAM_B
    CAP -->|"矛盾・上書き検出"| TOMB
    TOMB --> META
    VRAM_B <-->|"選択ページ転送 / ティアリング"| HOST_B
    VRAM_B --- META

    U_IN -->|"新規セッション質問"| SWA
    U_IN -->|"クエリ射影"| QSA
    VRAM_B -->|"有効チャンク (tombstone=0) の QSA INT8 キー"| QSA
    QSA -->|"Top-K ブロック選択 (64..256 ブロック)"| GATE
    GATE -->|"0 枚 (Baseline 完全ビット一致)"| GA
    GATE -->|"選択ページのみ仮想マウント (shifted_positions)"| MOUNT
    VRAM_B -->|"選択 Global 13 層 KV ページ"| MOUNT
    MOUNT --> GA
    SWA --> BODY
    GA --> BODY
    AUX_L2 -.->|"任意注入 (KLD 0)"| BODY
    AUX_SWI -.->|"任意注入 (Layers 48-51)"| BODY
    BODY <-->|"標準 Paged Attention 経路で Verify 共存"| DF2
    BODY --> U_OUT

    META -.->|"アイドル時"| COMP
    COMP -.->|"物理回収・退避"| VRAM_B
    COMP -.->|"全般手順のみ低頻度蒸留 (任意)"| AUX_SWI
```

### 2.2 メモリ階層の役割分担

| 階層 | 実体 | 主な役割 | 運用位置づけ |
| :--- | :--- | :--- | :--- |
| **主記憶（事実・文脈・推論合成）** | **NoPE Global 13 層 長期 KV バンク（`.sfkvbank`）＋ QSA 検索** | セッション跨ぎの短期〜長期記憶全般（固有名詞・代名詞・`+1` 合成・仕様上書き） | **主軸・常時 ON**（追加学習ゼロ） |
| **任意補助（条件付き抽象ルール）** | **L2 Semantic Memory（`SFL2M001`, 3.27 MB MALL）** | KV ページを置かずに常時即応させたい高頻度抽象ルール | 任意（一般アンカー KLD `0.000000`） |
| **任意補助（全般スタイル・手順）** | **後半 4 層 SwiGLU-LoRA（3.41 MB MALL）** | 全入力へ汎化させたい監査フォーマット・出力規約・口調 | 任意・低頻度更新（固有名詞は対象外） |

---

## 3. 物理レイアウトと仮想マウント設計

### 3.1 容量試算（`.sfkvbank`）

保存対象を 52 層のうち **NoPE Global 13 層のみ** に限定する（39 層の SWA は一切保存しないため全体の 1/4）。

- **Global 13 層 KV（`4 kv_heads × 128 head_dim`, `rotg4:k5v4`）**: 実効約 **`7.5 KB / tok`**（K 5-bit + V 4-bit + スケール）
- **QSA INT8 キー（4 tok / ブロック、`13 層 × 128 B`）**: トークン換算約 **`0.42 KB / tok`**
- **合計フットプリント**: **約 `8.0 KB / tok`**

| 記憶規模 | 想定用途 | 必要容量 | 配置階層 |
| :--- | :--- | :---: | :--- |
| **1 万トークン** | 直近数十セッションの仕様・重要文脈 | **約 80 MB** | VRAM 常駐 |
| **10 万トークン** | 数百セッション・中規模リポジトリ全体 | **約 800 MB** | R9700 32 GiB VRAM 常駐 |
| **100 万トークン** | 長期個人アーカイブ | **約 8.0 GB** | Host RAM `mmap` ＋ 選択ページのみ VRAM 転送 |

### 3.2 仮想ブロックテーブル合成（NoPE Global vs SWA 分離）

`MuseKvBankRuntime`（[kv_bank.h](file:///home/zen/work/shelf/include/shelf/models/muse_glimmer/kv_bank.h)）は、既存の Paged KV（16 tok / ページ）および QSA ブロック（4 tok / ブロック）と整合した `MuseKvBankChunk` 単位でバンクを保持し、推論ステップごとに `MuseKvBankStepView`（仮想ブロックテーブル `table` と位置オフセット `shifted_positions`）を構築する。

```mermaid
flowchart LR
    subgraph SWA_View["39 SWA 層 (RoPE あり・窓 2048)"]
        S0["現在セッション BOS + 直近会話のみ (バンク非マウント)"]
    end

    subgraph Global_View["13 NoPE Global 層 (RoPE なし・仮想ブロックテーブル)"]
        G0["Page 0: 現在セッション BOS Sink"]
        G1["Page 1..K: QSA 選択済み長期 KV バンクページ (tombstone=0)"]
        G2["Page K+1..N: 現在セッション会話 KV (shifted_positions で連結)"]
        G0 --> G1 --> G2
    end
```

- **BOS 二重化の防止**: バンク登録時に元セッション先頭の BOS / システムプロンプト領域を切り出さず、発話本体の KV ページのみ保存することで、マウント先セッションの Attention Sink 分布を乱さない。
- **SWA 無汚染**: バンクページは NoPE Global 13 層のみへ差し込むため、SWA 39 層のローカル文法・直近コード編集コンテキストには一切干渉しない。
- **DFlash-2 共存**: Global 13 層の標準 Paged Attention パスをそのまま通過するため、DFlash-2 適応投機（$M=16/32$）の Verify と自然に整合する。

### 3.3 チャンクメタデータと安全機構

各チャンクは `chunk_id`・`num_pages`・`page_tokens (16)`・`dtype (ROTG4)`・`tombstone`・`qsa_k_i8 / qsa_k_scale`・`qsa_centroid`・LRU 統計を保持する。

1. **自己中毒の遮断**: 書き込み対象は `user` 発話および `tool` 確定結果の Prefill のみに限定し、`assistant` の思考・生成出力はバンクへ書き込まない。
2. **ゼロ発火ゲート（$\tau_{\text{mem}}$）**: バンク内有効ブロックの最大 QSA スコアが閾値 $\tau_{\text{mem}}$ 未満の場合、マウントページ数を `0` とし、無関係な一般質問や 1 文字違い Foil に対して **Baseline と 100% ビット完全一致・追加レイテンシほぼゼロ** を維持する。
3. **即時上書き・削除（Tombstone）**: 仕様変更や訂正時は類似 `qsa_centroid`（または指定 `chunk_id`）の旧チャンクに `tombstone = 1` を立てて即座に QSA 検索対象から除外する（Stale Bleed 0%）。物理回収はアイドル時の睡眠コンパクション（再学習ゼロ）で行う。

---

## 4. セッション跨ぎ動作ライフサイクル

```mermaid
sequenceDiagram
    participant User as ユーザー / ツール
    participant SWA as 39 SWA 層 (現在会話のみ)
    participant GA as 13 NoPE Global 層 + 30B 本体
    participant QSA as QSA v2 + ゼロ発火ゲート
    participant Bank as 長期 KV バンク (.sfkvbank)

    Note over User,Bank: Session 1: 仕様の記録 (学習 0 秒・抽出プロンプト不要)
    User->>SWA: 発話 / ツール結果 (例: Kurogane-9 のポートは 47192)
    User->>GA: Prefill (Global 13 層 KV 生成)
    GA->>Bank: BOS 除外し発話本体の k5v4 KV + QSA INT8 キーを保存 (assistant 出力は非保存)

    Note over User,Bank: Session 2: 新規セッションでの合成推論 (SWA は空)
    User->>QSA: 質問「先の Kurogane-9 のポートに +1 すると？」
    QSA->>Bank: tombstone=0 チャンクから QSA INT8 スコアで Top-K 選択
    Bank-->>QSA: 該当ページ返却 (スコア >= tau_mem でゲート通過)
    QSA->>GA: Global 13 層のブロックテーブルへ仮想マウント (BOS 直後)
    Note right of SWA: SWA 39 層は現在質問のみ参照し汚染なし
    GA-->>User: L3..L51 の本体推論で思考・計算し「47193」を回答

    Note over User,Bank: Session 3: 無関係な一般質問 / Foil (ゼロ劣化保証)
    User->>QSA: 一般質問 / 1 文字違い Foil (Kurogane-8)
    QSA->>Bank: スコア < tau_mem (ゼロ発火ゲート遮断)
    QSA->>GA: バンク 0 枚マウント (Baseline と 100% ビット一致)
    GA-->>User: 一般回答 / Foil には「不明」

    Note over User,Bank: Session 4: 仕様上書き (Stale Bleed 0%)
    User->>Bank: 変更通知 (Kurogane-9 を 51000 へ変更)
    Bank->>Bank: 類似 qsa_centroid の旧チャンクへ tombstone=1 を即時設定 + 新チャンク追記
```
