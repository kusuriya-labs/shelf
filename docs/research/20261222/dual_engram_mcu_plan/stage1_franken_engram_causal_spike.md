# Stage 1 詳細設計・実装手順書：フランケン Engram（L2）ゼロコピー移植と因果検証基盤

- **上位計画**: [README.md](README.md)
- **実験 ID**: `exp-eng-s1`
- **目的**: 事前学習済みの異種モデル（ドナー）が持つ巨大な条件付き記憶テーブル（Engram）を、重みを 1 バイトも書き換えずにゼロコピー `mmap` で凍結受給モデルへ外付け接続し、**「本当に構造化された事実知識を引き出せているか（単なる残差ノイズではないか）」**を `SHUFFLED_HASH` ネガティブコントロール付きで科学的に検証する。
- **前提**: GPU-MCU カーネルの大改造にはまだ踏み込まず、まず単一 GPU の検証実行経路（`shelf-compute` オプトイン経路＋オフライン整列ツール）で Gate 1 の Go/No-Go を確定する。

---

## 1. アーキテクチャ設計

### 1.1 全体データフロー（L2 フランケン Engram）

```mermaid
flowchart LR
    CTX["受給側直近トークン列<br/>(例: Inkling-2 / Qwen4)"] -->|"直近 UTF-8 バイト窓 (最大 64 B)"| BRIDGE["因果 UTF-8 終端ブリッジ<br/>(C++20 / CPU ~5-10 µs/tok)"]
    BRIDGE -->|"ドナー正規化トークン列<br/>(t, t-1, t-2)"| HASH["ドナー互換ハッシュ計算<br/>mode: NORMAL / SHUFFLED_HASH"]
    HASH -->|"MADV_WILLNEED 先読み<br/>read-only mmap"| TABLE["ドナー Engram テーブル<br/>(Host RAM / NVMe ゼロコピー)<br/>例: Hy4-flash FP8 4層 / 外部 Q8"]
    TABLE -->|"必要行のみ H2D コピー<br/>(16 heads × 98 B = 1,568 B/層/tok)"| DEC["GPU 復号 & ヘッド正規化<br/>e_donor ∈ R^{D_emb}"]
    DEC -->|"事前折りたたみ済み射影<br/>W_graft = P @ W_donor (VRAM 数十〜150 MiB)"| PROJ["受給空間ベクトル<br/>δ ∈ R^{D_rec}"]
    PROJ -->|"ゲート付き注入<br/>h ← h + α · g(h, δ) · δ<br/>(α=0 で厳密スキップ)"| REC["受給モデル本体<br/>(Mode A: Readout 直前 /<br/>Mode B: 中間層残差)"]
```

### 1.2 ドナー抽象化：ゼロコピー `mmap` コンテナ契約（`FrankenEngramDonor`）

`shelf` 内の既存資産（`Hy4-flash` の 4 層 FP8 Engram）と、将来的な外部ドナー（DeepSeek 系 GGUF / Safetensors の大型 Engram）を統一インターフェースで扱うため、仮想関数を使わず固定タグ `enum class DonorFormat : uint8_t` による静的ディスパッチで実装する（`AGENTS.md` の性能優先原則に準拠）。

#### 対応フォーマット
1. **`DonorFormat::kHy4FlashFp8`（最優先・手元資産）**:
   - [src/shelf/models/hy4_flash/exec/engram.hip](../../../../src/shelf/models/hy4_flash/exec/engram.hip) の実仕様をそのまま再利用する。
   - 対象層: `layer ∈ {1, 11, 21, 31}`（4 グループ `g = 0..3`）。
   - 正規化表: `lookup_table`（`int32_t[120818]`、値域 `0..92619`、パディング/未知 ID = `120002`）。
   - 3-gram ハッシュ乗数: `multipliers[4][3]`、16 ヘッド（`h < 8` は 2-gram `mix[0] ^ mix[1]`、`h >= 8` は 3-gram `mix[0] ^ mix[1] ^ mix[2]`）、ヘッド別素数剰余 `moduli[g][h]`。
   - 行レイアウト: 1 ヘッドあたり 98 B（FP8 E4M3 96 要素 + BF16 スケール 2 B）× 16 ヘッド = 1,568 B/行/層。
   - ドナー側射影重み: `lookup_per_head_norms[0..15]`, `value_proj`（`1536 → 3072`）+ bias + `unified_pre_gamma`, `key_projs[0..3]`, `norm_key[0..3]`, `norm_query[0..3]`, `unified_per_hc_scales[0..3]`。
2. **`DonorFormat::kExternalMmapTable`（拡張・外部巨大 Engram 向け）**:
   - 外部 Safetensors / GGUF からオフライン変換せずに read-only `mmap` するための汎用記述子（ベースオフセット、エントリ数、ヘッド数、量子化形式 `FP8_E4M3` / `Q8_0` / `BF16`、ハッシュ仕様、正規化語彙マップ）。
   - ファイル本体の書き換え・コピーを一切行わず、`mmap(PROT_READ, MAP_PRIVATE)` ＋ バッチ `madvise(..., MADV_WILLNEED)` でコールドスタート遅延を圧縮する。

### 1.3 因果 UTF-8 終端ブリッジ（`CausalUtf8SuffixBridge`）

受給モデル（例: `Inkling-2-Mini` や `Qwen4` や `Mistral 5` の `tekken`）とドナーモデル（例: `Hy4-flash` や `DeepSeek`）はトークナイザが完全に異なる。トークン ID の 1 対 1 変換は不可能なため、**UTF-8 バイトストリームを経由して因果的に橋渡しする**。

#### 厳密な因果ルールとアルゴリズム
1. **受給側ローリング UTF-8 リングバッファ**:
   - 受給トークンが 1 個確定するたび、事前展開済みの受給語彙バイト表 `rec_vocab_bytes[tok_id]` から生バイト列をリングバッファ（容量 512 B、直近有効窓 `W_bytes = 64 B`）へ追記する。
   - **重要（不完全 UTF-8 シーケンス対応）**: BPE トークンはマルチバイト文字（日本語 3 バイト等）の途中で分割されることがある。末尾が不完全な UTF-8 バイト列であっても、ドナー側が Byte-Level BPE なら生バイトのまま、SentencePiece/UTF-8 境界前提なら最後の完全 UTF-8 コードポイント境界まで切り戻して渡す。
2. **軽量サフィックス再トークン化（CPU, 目標 `< 10 µs/tok`）**:
   - 毎ステップ文頭から全履歴を再トークン化すると $O(L)$ で破綻する。
   - 末尾 `W_bytes = 64 B`（UTF-8 コードポイント境界へ前方に揃えたスライス、最長でも約 15〜30 トークン分）のみを、ドナー側の BPE マージ表（ハッシュ優先度配列、動的確保なし・固定スタックバッファ）で最長一致／マージ再トークン化し、**末尾の 3 トークン `(d_{t-2}, d_{t-1}, d_t)`** のみを取り出す。
   - 特殊トークン（`<think>`, `</think>`, BOS, EOS 等）に遭遇した場合はウィンドウを即座にリセットし、制御トークンを跨いだ誤ハッシュを防止する。
3. **決定論的テスト条件**:
   - 同一テキストを最初から一括トークン化した末尾 3 トークンと、64 B 窓ブリッジの末尾 3 トークンの一致率を計測し、日本語・英語・コード混合コーパスで **99.5% 以上一致** を単体テストの必須基準とする。

### 1.4 共通語彙アンカーによる部分空間整列（`SubspaceAligner`）

ドナーの Engram 出力空間 $\mathbb{R}^{D_d}$（例: `Hy4-flash` の $D_d = 3072$）を受給モデルの表現空間 $\mathbb{R}^{D_r}$（例: `Inkling-2-Mini` の $D_r = 2304$、`Qwen4-35B-A3B` の $D_r = 2048$）へ写像する行列 $P \in \mathbb{R}^{D_r \times D_d}$ をオフラインで事前構築する。

#### アンカー集合の構築
1. ドナー語彙 $V_d$ と受給語彙 $V_r$ の双方から、制御トークン・空文字列を除外し、**デコード後の生 UTF-8 バイト列が完全一致するトークンペア** $\mathcal{A} = \{(i_k, j_k)\}_{k=1}^{N}$ を抽出する（通常 3 万〜8 万ペア程度）。
2. 各アンカーペアに対し、ドナー側ベクトル $\mathbf{x}_k \in \mathbb{R}^{D_d}$ と受給側ベクトル $\mathbf{y}_k \in \mathbb{R}^{D_r}$ を取得する（**unembedding / `lm_head` 行ベクトル**を既定とし、比較対象として `embed_tokens` 行ベクトルも評価する）。
3. 量子化モデル（EXL3-INT8）の場合は、オフライン整列時のみ `lm_head` のアンカー行を FP32 へ展開して使用する（ランタイムには影響しない）。

#### 整列行列 $P$ の 2 方式（Stage 1 で比較選定）
1. **方式 1: Ridge 回帰整列（スケール・異方性吸収型）**
   - 平均除去・行正規化（または RMS 正規化）のうえ、閉形式解を求める：
     $$P_{\text{ridge}} = Y^\top X (X^\top X + \lambda I)^{-1}$$
   - 正則化係数 $\lambda \in \{10^{-2}, 10^{-1}, 1.0, 10.0\}$ はアンカーの 10% ホールドアウト集合に対するコサイン類似度および Top-1/Top-5 近傍検索精度（Retrieval@1/@5）で選定する。
2. **方式 2: 直交 Procrustes + 等方スケール整列（ノルム保存・安定型）**
   - $D_r \le D_d$ に対し SVD $Y^\top X = U \Sigma V^\top$ を求め、半直交写像 $P_{\text{orth}} = s \cdot U V^\top$ を構成する。
   - 元の特異値スペクトルを歪めにくく、$\alpha$ を上げたときの分布崩壊リスクが低い。

#### ランタイムへの折りたたみ（Zero Extra GEMM）
- ドナー側の線形値射影 $W_{\text{donor}} \in \mathbb{R}^{D_d \times D_{\text{emb}}}$（例: `Hy4-flash` の `value_proj` `3072 × 1536`）に対し、オフラインで単一行列へ折りたたむ：
  $$W_{\text{graft}} = P \, W_{\text{donor}} \in \mathbb{R}^{D_r \times D_{\text{emb}}}$$
- 例: `Hy4-flash` 4 層 → `Inkling-2-Mini`（`2304 × 1536`）の場合、BF16 で 1 層 `7.08 MiB`、4 層合計 **わずか `28.3 MiB`** の追加 VRAM で完結する（さらに `key_proj` や簡易ゲート用の射影を足しても `< 64 MiB`）。

### 1.5 注入位置の 2 モード（Stage 1 で因果比較）

Engramer の教訓（無学習中間層注入の Replay 0%）を踏まえ、Stage 1 では注入位置を 2 モード用意して定量比較する。

| モード | 注入位置 | 計算式 | 仮説上の長所・短所 |
| :--- | :--- | :--- | :--- |
| **Mode A（既定先行）** | **Readout 直前（最終 `final_norm` 後、`lm_head` 入力直前）** | $\mathbf{h}'_{\text{final}} = \mathbf{h}_{\text{final}} + \alpha \cdot \text{RMSMatch}(\mathbf{h}_{\text{final}}, \boldsymbol{\delta})$ | 語彙アンカー（`lm_head` 行）で整列した空間と幾何学的に直接一致するため、無学習でも即座に事実トークンの確率を押し上げやすい。ただし複数層を跨ぐ深い合成推論には寄与しにくい。 |
| **Mode B（対照検証）** | **中間層残差（例: `Inkling-2` Prelude 末尾 / Core 入口、`Qwen4` 層 4・12・20）** | $\mathbf{h}'_\ell = \mathbf{h}_\ell + \alpha \cdot g_\ell(\mathbf{h}_\ell, \boldsymbol{\delta}_\ell) \cdot \boldsymbol{\delta}_\ell$<br>※少量校正データ（数千ステップ）で軽量ゲート＋線形アダプタ $A_\ell$ のみ学習 | もし中間層で効けば Attention/MLP を通じた深い推論へ乗る。ただし語彙アンカー $P$ 単体では層表現とズレる可能性が高いため、無学習 Mode B と軽量校正済み Mode B を分けて検証する。 |

> [!TIP]
> **RMS ノルム整合（`RMSMatch`）の重要性**: ドナーと受給モデルでは隠れ状態のスケールが大きく異なる。注入ベクトル $\boldsymbol{\delta}$ をそのまま足さず、$\hat{\boldsymbol{\delta}} = \boldsymbol{\delta} \cdot \frac{\text{RMS}(\mathbf{h})}{\text{RMS}(\boldsymbol{\delta}) + \epsilon}$ と無次元正規化してから $\alpha$ を掛けることで、$\alpha$ の意味を「本体隠れ状態に対する相対摂動比（例: `0.02〜0.15`）」としてモデル非依存に安定化できる。

### 1.6 因果ネガティブコントロール（`SHUFFLED_HASH`）

「$\alpha > 0$ にしたら偶然ランダム摂動で出力が変わって数問当たった（プラセボ効果）」を完全に排除するため、すべての実験で以下の 3 条件を同一入力・同一シードで比較する。

1. **`BASELINE` ($\alpha = 0$)**: L2 経路を完全バイパス。`MAX_DELTA_LOGIT == 0.0f` を確認。
2. **`REAL_HASH` ($\alpha > 0$)**: 正常な UTF-8 終端ブリッジ＋ドナーハッシュで引いた行ベクトルを注入。
3. **`SHUFFLED_HASH` ($\alpha > 0$)**: 各ヘッドの最終ハッシュインデックス `idx` に対し、同じバケット範囲 `[0, moduli[g][h])` 内で決定論的擬似乱数置換 `idx' = splitmix64(idx ^ seed) % moduli[g][h]` を適用した行ベクトルを注入。
   - **統計量（ノルム・分散・周波数分布・計算量・I/O 量）は `REAL_HASH` と 100% 同一**であり、唯一の違いは「文脈との意味的対応が壊れていること」だけになる。
   - したがって、**`REAL_HASH` が `SHUFFLED_HASH` を統計的有意に上回った分だけが、正真正銘の「移植された知識の因果効果」**である。

---

## 2. 追加・変更ファイル計画（クリーン分離）

既存の既定推論パスを一切汚さないよう、Stage 1 の新規コードは専用サブディレクトリへ隔離する。

```text
include/shelf/components/franken_engram/
├── types.h                 # DonorFormat, FrankenMode (OFF/REAL/SHUFFLED), Config, Stats
├── utf8_bridge.h           # CausalUtf8SuffixBridge 宣言
├── donor_mmap.h            # FrankenEngramDonor (Hy4-flash FP8 / 外部 mmap ゼロコピーローダ)
└── runtime.h               # FrankenEngramRuntime (GPU 復号・W_graft 射影・RMSMatch 注入)

src/shelf/components/franken_engram/
├── utf8_bridge.cpp         # 固定バッファ BPE 終端再トークン化
├── donor_mmap.cpp          # mmap + MADV_WILLNEED + SplitMix64 SHUFFLED_HASH
├── runtime.hip             # HIP 復号・射影・注入カーネル（α=0 は launch 自体スキップ）
└── CMakeLists.txt          # shelf_franken_engram 静的ライブラリ

tools/franken_engram/
├── build_alignment.py      # 共通語彙抽出・Ridge/Procrustes 整列・W_graft 折りたたみ・.sfeng 出力
└── eval_causal_spike.py    # BASELINE / REAL_HASH / SHUFFLED_HASH 3条件比較ハーネス

tests/unit/
└── test_franken_engram_cpu.cpp  # UTF-8 境界・ブリッジ一致率・SHUFFLED_HASH 分布・α=0 契約テスト
```

### 整列済みバイナリ仕様（`.sfeng` ファイルフォーマット）

| セクション | 内容 | バイト整列 |
| :--- | :--- | :---: |
| Header（256 B） | Magic (`"SFENG001"`), version, `donor_format`, `inject_mode`, `num_layers`, `donor_emb_dim`, `rec_hidden_dim`, `anchor_count`, `holdout_cos_mean`, `sha256_donor_vocab`, `sha256_rec_vocab` | 64 B |
| Layer Table | 各層メタデータ（`donor_layer_id`, `rec_tap_layer_id`, `num_heads`, `head_dim`, `moduli[16]`, `multipliers[3]`） | 64 B |
| Folded Weights | 各層の `W_graft`（BF16, `[D_r, D_emb]`）、`b_graft`（FP32, `[D_r]`）、`head_norms`（BF16, `[16, head_dim]`）、任意の中間層ゲート重み | 64 B |

---

## 3. 詳細実装手順（ステップ・バイ・ステップ）

### Step 1.1: 共通語彙アンカー整列ツール（`tools/franken_engram/build_alignment.py`）の実装と品質検証
1. ドナー側（例: `Hy4-flash`）と受給側（例: `Inkling-2-Mini`）の `tokenizer.json` を読み込み、全トークン ID を生 UTF-8 バイト列へデコードする。
2. 特殊トークン・重複バイト列を除外し、完全一致ペア $\mathcal{A}$ を構築する（ペア数 $N \ge 20,000$ を確認）。
3. 90% を学習、10% をホールドアウトに分割し、両モデルの `lm_head`（EXL3 の場合は展開ユーティリティでアンカー行のみ FP32 復号）から行列 $X, Y$ を生成する。
4. **Ridge**（$\lambda \in \{0.01, 0.1, 1.0, 10.0\}$）と **Procrustes** の双方を解き、ホールドアウトでの以下を計測・記録する：
   - 平均コサイン類似度（目標: `>= 0.55`、これ未満ならアンカー抽出バグまたは空間非線形性を疑う）
   - 近傍検索 Top-1 / Top-5 正解率
5. 最良の $P$ とドナーの `value_proj` を乗算して `W_graft = P @ W_donor` を計算し、`.sfeng` ファイルへ書き出す。

### Step 1.2: 因果 UTF-8 終端ブリッジ（`utf8_bridge.cpp`）と CPU 単体テストの実装
1. 受給語彙のバイト表（平坦な `std::vector<uint8_t> blob` + `std::vector<uint32_t> offsets`）を初期化時に 1 回だけ構築し、ホットパスのヒープ確保を完全にゼロにする。
2. `push_token(uint32_t rec_tok)` で 512 B 固定リングへ追記し、制御トークン時は `reset()` する。
3. `resolve_donor_tail3(uint32_t out_ids[3])` で末尾 64 B の UTF-8 境界整合スライスをドナー BPE で再トークン化し、末尾 3 トークンを返す。
4. `test_franken_engram_cpu` で以下を検証する：
   - 英・日・絵文字・コード（マルチバイト途中分割トークン含む）1,000 文での一括トークン化 vs 64 B 窓ブリッジの末尾 3 トークン一致率 `>= 99.5%`
   - CPU レイテンシ測定（目標: `< 10 µs/tok`）

### Step 1.3: ゼロコピー `mmap` ローダ（`donor_mmap.cpp`）と `SHUFFLED_HASH` の実装
1. `open()` → `fstat()` → `mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0)` でドナー Engram テーブルを直接マッピングし、一切コピーしない。
2. [src/shelf/models/hy4_flash/exec/engram.hip](../../../../src/shelf/models/hy4_flash/exec/engram.hip#L64-L98) のハッシュ計算契約を再現しつつ、`FrankenMode::kShuffledHash` 時は各ヘッドの `idx` へ `splitmix64(idx ^ shuffle_seed) % size` を噛ませる。
3. 複数トークン一括処理（Prefill / Verify 時）では、該当行のページオフセットを列挙して `madvise(..., MADV_WILLNEED)` をまとめて発行してから収集する。
4. `shutdown()` で `munmap()` と `close()` を決定論的順序で必ず実行し、デストラクタは最終フォールバックとする。

### Step 1.4: GPU 復号・射影・注入カーネル（`runtime.hip`）と受給モデル接続
1. `alpha == 0.0f` または `mode == FrankenMode::kOff` のときはカーネルを一切起動せず即 `return` する（**`MAX_DELTA_LOGIT == 0.0f` の物理保証**）。
2. `alpha > 0.0f` 時は以下を 1 ストリーム・最小 launch で実行する：
   - Kernel 1: パック済み FP8 行（`16 × 98 B` × 層数）を FP32/BF16 へ復号＋ヘッド別 RMSNorm（`decode_heads` 相当）。
   - Kernel 2: `W_graft`（BF16, `[D_r, 1536]`）との GEMV により $\boldsymbol{\delta} \in \mathbb{R}^{D_r}$ を算出し、4 層分を合算＋`RMSMatch` して受給側隠れ状態 $\mathbf{h}$ へ $\alpha$ 加算する。
3. 受給モデル（先行対象: `Inkling-2-Mini` の `executor.cpp` / オプトイン CLI `--franken-engram <.sfeng> --franken-donor <dir> --franken-alpha <f> --franken-mode real|shuffled`）へ接続する。

### Step 1.5: 因果検証スパイク（`eval_causal_spike.py`）の実行
1. **データセット**:
   - **標的集合（知識欠損問題）**: `project_sugar` の Val 320 Factual のうち、ベースライン `Inkling-2-Mini` が **誤答または Sidecar v5 が `abstain` を発火した問題**（約 50〜70 問）＋ SimpleQA サブセット（200 問）。
   - **保全集合（既存能力確認）**: Val 100（MATH L4-5 + LiveCodeBench）から抽出 40 問＋ Wiki PPL サンプル。
2. **スイープ条件**:
   - Mode A（Readout 直前）および Mode B（中間層）
   - $\alpha \in \{0.0, 0.01, 0.02, 0.05, 0.10, 0.20\}$
   - 各 $\alpha$ で **`BASELINE` / `REAL_HASH` / `SHUFFLED_HASH`（3 シード平均）** を実行。

---

## 4. Stage 1 Go/No-Go ゲート（Gate 1 判定基準）

| 検査項目 | 合格（ACCEPT）基準 | 不合格（REJECT / 方針修正）時の処置 |
| :--- | :--- | :--- |
| **G1-1: $\alpha=0$ パリティ** | 全ログ・全語彙で `MAX_DELTA_LOGIT == 0.0f`、トークン列 100% ビット一致 | バグ修正（未達のまま次へ進まない） |
| **G1-2: 語彙ブリッジ精度** | 64 B 窓ブリッジのドナー末尾 3 トークン一致率 `>= 99.5%`、CPU `< 10 µs/tok` | 窓幅拡大（128 B）または UTF-8 境界処理修正 |
| **G1-3: 因果リフト（核心）** | `abstain` 発火 Factual / SimpleQA において、`REAL_HASH` が `BASELINE` かつ `SHUFFLED_HASH` を統計的有意（McNemar 検定 $p < 0.05$、かつ絶対正答率 `+5pt` 以上または標的 NLL の有意改善）に上回る | **Mode A のみで未達の場合**: 少量校正データでの Mode B 軽量アライメント層（MALL 常駐 2〜4 MB）を 1 回だけ試行。それでも `SHUFFLED_HASH` と有意差が出なければ **L2 フランケン Engram は `REJECT`** と記録し、Stage 3 は **L1 学習 Engram 単独**で進行する。 |
| **G1-4: オンデマンド時の副作用** | 最適 $\alpha$ での保全集合劣化幅を把握し、「平常時 $\alpha=0$ バイパス（Stage 3）が必須であること」の根拠数値を得る | 劣化が激しい場合は $\alpha$ 上限とゲート条件を厳格化 |
| **G1-5: ゼロコピー・VRAM 上限** | ドナーファイル無変更（SHA-256 不変）、追加 VRAM `<= 160 MiB` | 量子化・層数削減で予算内に収める |

---

## 5. 記録テンプレート（実験完了時に本節へ追記）

- **実施日 / コミット SHA**: （未実施）
- **ドナー / 受給ペア**: （未実施）
- **共通語彙アンカー数 / ホールドアウト Cos / Top-1**: （未実施）
- **結果表（`BASELINE` vs `REAL_HASH` vs `SHUFFLED_HASH`）**: （未実施）
- **Gate 1 判定**: `PENDING`（`ACCEPT` / `REJECT` と根拠を追記）
