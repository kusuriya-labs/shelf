# Stage 4 詳細設計・実装手順書：学習 Engram（L1）深化 — 圧縮 Knowledge KV 直接アタッチ・LDS オンライン適応・Sleep-Cycle 蒸留

- **上位計画**: [README.md](README.md)
- **実験 ID**: `exp-eng-s4`
- **目的**: Stage 2〜3 で確立した「L1 学習 Engram ＋ GPU-MCU Sidecar ロスレス制御」をさらに 3 段階で深化させる。
  1. **Part A（高速化）**: L1 想起時のテキスト再 Prefill を **事前計算済み圧縮 `RotG4` Knowledge KV ページの直接アタッチ** へ置換し、想起レイテンシを圧縮する。
  2. **Part B（セッション内適応）**: Project Sugar Priority 6（⑧）と接続し、**LDS 内 2.8 KiB の対角 2 次モーメント＋`w_0` L2 アンカー** で Sidecar 最終層をセッション中に安全適応させる。
  3. **Part C（長期記憶昇格・任意）**: Project Sugar Priority 6（⑨）と接続し、L1 で何度も救済に成功した高信頼知識だけをアイドル時に **Sleep-Cycle 文脈蒸留** で本体側軽量アダプタ／差分 Engram へ定着させ、Sidecar 共進化再校正のうえで L1 から卒業させる。
- **前提**: Gate 2 および Gate 3 が `ACCEPT` であること。特に Part C は「オンライン 1-shot 焼き込みは壊れる」という Engramer の教訓を厳守し、オフライン・バッチ・KLD 劣化ゲート付きのみで実行する。

---

## 1. Part A: 事前計算 `RotG4` Knowledge KV ページの直接アタッチ

### 1.1 背景と解決すべき構造的罠

Stage 2 の Phase 0（テキスト注入＋2nd Pass 再 Prefill）はシンプルで確実だが、長文プロンプト（16K〜64K）中に `abstain` が発火したとき、テキストを先頭側へ差し込んで再 Prefill すると TTFT 相当の遅延が生じる。これを防ぐには、L1 知識エントリを **事前計算した圧縮 KV ページ（`RotG4`）** として保持し、Paged KV の `block_table` へ直接差し込む設計が必要になる。

しかし、素朴に KV ページを途中挿入すると **2 つの致命的な構造的罠** がある：

1. **罠 1（RoPE 位置不整合）**: 事前計算した位置 `0..L_mem-1` の Key を、任意のプロンプト位置 `pos` へそのまま貼ると回転位置が崩れて Attention スコアが壊れる。
2. **罠 2（Short-Conv / GDN 再帰状態の不整合）**: `Inkling-2-Mini`（Short-Conv 48 層）や `Qwen4-35B-A3B`（GDN 30 層）のようなハイブリッドモデルでは、Full Attention 層以外のトークン間依存は KV ではなく Conv/GDN 状態に乗るため、KV ページだけを後から差し込んでも GDN 層には知識が見えない。

### 1.2 回避設計（モデル特性別の 2 方式）

| 方式 | 仕組み | 適用対象と利点・制約 |
| :--- | :--- | :--- |
| **方式 A-1（Prefix Slot 予約 ＋ 差分 Prefill 圧縮・最優先）** | システムプロンプト直後に L1 知識を注入する際、**既存 `PrefixCache`（[prefix_cache.md](../../../developer/prefix_cache.md)）のチャンク境界（256 tok 単位）** を活用する。L1 エントリ単体の事前計算 KV を直接混ぜるのではなく、**「共通システムプロンプト（Prefix Cache ヒット）」＋「L1 知識スロット（1〜2 ページ = 256〜512 tok）」＋「ユーザー質問」** のうち、変更された末尾チャンクのみ高速 Prefill する。 | ・**RoPE 位置・Short-Conv・GDN 状態のすべてが 100% 厳密一致**。<br>・長文プロンプトが後ろに続く場合のみ、ユーザー長文をシステム直前（不変 Prefix）へ置き、L1 知識を質問直前（末尾チャンク）へ注入することで、長文 32K 部分の KV/GDN チェックポイントを 100% 再利用しつつ L1 注入の追加 Prefill を **数百トークン（数 ms）** に抑えられる！ |
| **方式 A-2（Pre-RoPE `RotG4` Knowledge KV 直接アタッチ・純 Attention / Global 層向け）** | Full Attention 層（`Inkling-2` 8 層、`Qwen4` QSA 10 層、`MuseGlimmer` NoPE Global 13 層）専用に、L1 エントリ登録時に **Pre-RoPE 状態（NoPE 層はそのまま）で `RotG4` 圧縮した KV ページ（1 ページ = 256 tok、数十 KB/件）** を Pinned Host RAM へ事前保存する。`abstain` 発火時は GPU 側 `block_table` の空きページへ H2D 転送（数十 µs）し、参照時に位置オフセット $\Delta p$ の回転を適用（NoPE 層は回転不要）して Anchor へ REWIND する。 | ・`MuseGlimmer` の NoPE Global 13 層等では極めて高速（`< 0.5 ms`）。<br>・GDN / Short-Conv を持つモデルでは、GDN 層への反映が弱いため **方式 A-1 と比較ベンチを取り、Factual 再現率が維持できるモデルのみ採用**する。 |

### 1.3 Part A 実装手順
1. **方式 A-1（末尾チャンク L1 注入＋Prefix Cache 再利用）を先行実装する**:
   - `chat_service.py` / `continuous_batcher.cpp` において、長文コードベースや会話履歴の直後（最新ユーザーターンの直前）に L1 知識ブロックを挿入する配置を標準化する。
   - これにより、長文履歴 99% の Prefix Cache（KV + GDN チェックポイント）を完全に温存したまま、2nd Pass の再計算を「L1 知識（<= 512 tok）＋最新ターン」のわずか 1 チャンクへ封じ込める。
2. **方式 A-2（Pre-RoPE `RotG4` Knowledge KV ページ直接アタッチ）のプロトタイプ検証**:
   - L1 登録時にバックグラウンドで `RotG4` Knowledge KV ページ（`k_rot_codes`, `k_rot_scales`, `v_rot_codes`, `v_rot_scales`）をシリアライズ保存する。
   - GPU フリーリスト（[ideas.md](../../../mcu/ideas.md) **F-2**）から 1〜2 ページを `pop` してアタッチし、Anchor REWIND 後に解放するライフサイクルを実装する。
   - 方式 A-1（完全一致）と方式 A-2（直接アタッチ）の **Paraphrase 正答率・2-hop 推論率・想起レイテンシ** を実測比較し、品質劣化が許容内（差 `< 2pt`）かつ遅延が半減した場合のみ A-2 を採択する。

---

## 2. Part B: LDS 2.8 KiB 対角オンライン適応（Project Sugar Priority 6-⑧ 接続）

長時間のコーディングセッション（OpenCode 等）やプロジェクト固有ドメインでは、Sidecar v5 の最終判定層 `w_out`（現行 `5×64` = `1,280 B`、7 ヘッド時は `7×64` = `1,792 B`）のしきい値や重み付けが、そのプロジェクト特有の語彙・ツール出力・L1 記憶の効き方に合わせて微調整できると誤棄権・誤発火がさらに減る。

### 2.1 数値安定設計（FP32 フル RLS 発散の回避）

[project_sugar_gpu_mcu_cheats_roadmap.md](../../../mcu/project_sugar_gpu_mcu_cheats_roadmap.md) の構造レビュー通り、$64 \times 64$ フル共分散行列の FP32 RLS は長期更新で正定値性が崩壊して発散し、WGP 0 の VGPR も圧迫する。これを物理的に防ぐため、**対角 2 次モーメント＋初期重み $\mathbf{w}_0$ への L2 アンカー正則化＋勾配／重みクリッピング** を採用する。

#### LDS メモリ予算（7 ヘッド拡張時でもわずか 3.84 KiB、5 ヘッド時は 2.82 KiB）

| 変数 | 型・形状 | サイズ（5 ヘッド / 7 ヘッド） |
| :--- | :--- | :---: |
| 初期重みアンカー $\mathbf{w}_0$ | `float[OutDim][64]` | `1,280 B` / `1,792 B` |
| 現在重み $\mathbf{w}$ | `float[OutDim][64]` | `1,280 B` / `1,792 B` |
| 対角 2 次モーメント $\mathbf{d}$ | `float[64]` | `256 B` / `256 B` |
| **合計** | — | **`2,816 B` / `3,840 B`** |

#### 更新則（検証済みフィードバック到着時のみ 1 回実行）
検証済みラベル $y \in \{0, 1\}$（例: L1 注入後のテスト PASS / ユーザー肯定なら `engram_gain = 1`、失敗・訂正なら `0`）と、判定時の Sidecar 最終 64D 特徴ベクトル $\mathbf{z} \in \mathbb{R}^{64}$ に対し：

1. 対角 2 次モーメントの指数移動平均更新（下限クリップ $\epsilon = 10^{-2}$ でゼロ割と過大ステップを防止）：
   $$d_j \leftarrow \beta \, d_j + (1 - \beta) \, z_j^2, \qquad \beta = 0.95$$
2. 予測誤差 $e_k = \sigma(\mathbf{w}_k^\top \mathbf{z} + b_k) - y_k$ による勾配＋**初期重み引き戻し（L2 アンカー）**：
   $$g_{k,j} = \text{clip}\!\left(e_k z_j,\; -g_{\max},\; g_{\max}\right), \qquad \Delta w_{k,j} = -\frac{\eta}{\sqrt{d_j + \epsilon}} g_{k,j} - \lambda (w_{k,j} - w_{0,k,j})$$
3. 重み逸脱ハードクリップ（初期重みから一定半径以上絶対に離れない安全柵）：
   $$w_{k,j} \leftarrow w_{0,k,j} + \text{clip}\!\left(w_{k,j} + \Delta w_{k,j} - w_{0,k,j},\; -\delta_{\max},\; +\delta_{\max}\right)$$
   （初期既定値: $\eta = 0.01$, $\lambda = 0.05$, $g_{\max} = 1.0$, $\delta_{\max} = 0.25$）

### 2.2 教師シグナルの厳格制限
- **自己出力だけでの更新を禁止**（Self-Reinforcement による崩壊防止）。
- 更新を許可するのは、① ビルド／`pytest` 成否、② L1/L2 自己検算後のユーザー明示承認／訂正、③ 時分割トーナメントで外部評価が確定したケースのみ。
- セッション終了時に $\mathbf{w}$ を破棄して $\mathbf{w}_0$ へ戻すモードを既定とし、永続化は次節の Sleep-Cycle 検証ゲート通過後のみ許可する。

---

## 3. Part C: アイドル時 Sleep-Cycle 蒸留統合と Sidecar 共進化（任意・長期定着層）

L1 記憶ストア（SQLite / Knowledge KV）に知識が数千件溜まったとき、**「毎回何度も参照され、かつ毎回確実に役立っている定番知識」**だけは、アイドル時間（夜間・非稼働時）にモデルの軽量アダプタ／差分 Engram へ焼き込み、推論時の検索コストすらゼロに近づける。

### 3.1 Engramer の LoRA 崩壊を回避する「文脈蒸留（Context Distillation）＋ KLD 保護ゲート」

Engramer の LoRA 実験が「保護なしで Wiki 崩壊 99.2%、保護ありで Replay 21.4%」と破綻したのは、① 1-shot の生テキストに対する単純 NLL 勾配で出力層へ無理やり押し込んだこと、② ベースモデルのフル文脈分布との乖離を無視したこと、が原因である。

Part C では以下 4 つの制約でこれを回避する：

1. **昇格対象の厳選（Promotion Filter）**:
   - L1 ストア内で `status == 'ACTIVE'`、かつ `rescue_count >= 5`、`false_alarm_count == 0`、`provenance_type ∈ {'TEST_PASSED', 'USER_CONFIRMED'}` を満たす **高信頼・高頻度な原子知識バッチ（32〜128 件単位）** だけを蒸留対象にする。
   - 一時的な仮定や最近追加されたばかりの未成熟知識は絶対に重みへ焼かない。
2. **焼き込み先パラメータの分離（本体 EXL3-INT8 は完全不変）**:
   - 量子化済みの本体重みは 1 ビットも変更しない。
   - 焼き込み先はモデル構造に応じた **専用 MALL 常駐軽量アダプタ（BF16/FP16）** に限定する：
     - **Dense / 最終層系**: Project Sugar Priority 4（②-B）の **MALL 常駐 Rank-32 残差ブースター**（約 1.5 MB、または主要 4〜8 層 Rank-16 合計 6〜12 MB）。
     - **Engram 層ネイティブ搭載モデル（`Hy4-flash` 等）**: 既存の学習済み `key_projs / value_proj` の表現空間に整合させた **差分 Engram バンク（Delta Engram Slots）**。
3. **文脈蒸留ロス（Context Distillation Loss）＋ 一般コーパス KL 保護**:
   - 各昇格知識 $m$ について、複数の言い換え質問 $q_m^{(1..r)}$ を生成（または実運用ログの質問を使用）し、
     - **Teacher 分布** $P_T(\cdot \mid q, m)$: L1 Knowledge KV ありの本体の出力分布（上位 Top-64 ロジット）
     - **Student 分布** $P_S(\cdot \mid q; \theta_{\text{adapt}})$: L1 なしの本体＋軽量アダプタ $\theta_{\text{adapt}}$ の出力分布
   - 一般アンカー集合 $\mathcal{D}_{\text{anchor}}$（Wiki + Val 100 学習側サブセット + 易問アンカー）に対するベースモデル分布 $P_0$ との KL 保護項を加えた目的関数を最小化する：
     $$\mathcal{L}(\theta_{\text{adapt}}) = \mathbb{E}_{(q, m)}\!\left[D_{\text{KL}}\!\left(P_T(\cdot \mid q, m)\,\|\,P_S(\cdot \mid q; \theta_{\text{adapt}})\right)\right] + \gamma \, \mathbb{E}_{x \in \mathcal{D}_{\text{anchor}}}\!\left[D_{\text{KL}}\!\left(P_0(\cdot \mid x)\,\|\,P_S(\cdot \mid x; \theta_{\text{adapt}})\right)\right]$$
4. **Sidecar 共進化キャリブレーション（Co-adaptation）と L1 卒業プロトコル**:
   - アダプタ $\theta_{\text{adapt}}$ 学習直後に、更新後モデルで一般アンカー＋昇格知識のトレースを取り直し、**Sidecar の最終層 `w_out`（1.28〜1.79 KB）を再校正**する（本体側の $\Delta\mathbf{u}_t$ シフトに追従させる）。
   - **自動受入ゲート（Sleep-Cycle Promotion Gate）**:
     1. 一般アンカーに対する KLD 劣化が規定上限（例: `mean_kld < 0.015`）以内、かつ封印保全ベンチの退行が `0`。
     2. 昇格対象の各知識 $m$ について、**L1 なし＋新アダプタのみで「Sidecar の `abstain` が発火せず、かつ Paraphrase 質問に正答する」** ことを個別検証する。
     3. 合格した知識 $m$ のみ L1 ストアで `status = 'GRADUATED'` へ更新する（定着不十分な知識は `ACTIVE` のまま L1 に残す）。
     4. ゲート不合格の場合は新アダプタを自動破棄し、前世代のアダプタをそのまま維持する（ロールバック完全保証）。

---

## 4. Stage 4 Go/No-Go ゲート（Gate 4 判定基準）

| サブ段階 | 合格（ACCEPT）基準 | 不合格時の処置 |
| :--- | :--- | :--- |
| **G4-A: Knowledge KV 高速化** | 方式 A-1（末尾チャンク＋Prefix Cache 再利用）または方式 A-2（Pre-RoPE `RotG4` 直接アタッチ）により、32K 長文コンテキスト下での L1 想起追加遅延を全再 Prefill 比 `>= 50%` 削減し、Paraphrase 正答率劣化 `< 2pt` | A-2 で GDN 層乖離が大きい場合は A-1 を正本採択する |
| **G4-B: LDS オンライン適応** | 1,000 回連続更新ストレステストで NaN/Inf/発散 0、`||w - w_0||_∞ <= δ_max` 厳守、HSACO `vgpr_spill == 0`、OpenCode 長時間セッションで誤発火・誤棄権の悪化なし | `λ`（アンカー強度）を引き上げ、改善が微差なら既定 OFF 維持 |
| **G4-C: Sleep-Cycle 蒸留（任意）** | ① 一般コーパス KLD 劣化 `< 0.015` & 保全タスク退行 `0` ② 昇格知識の 70% 以上が L1 なしで `abstain` 解除＋Paraphrase 正答（Engramer LoRA の 21.4% を明確に上回る）③ Sidecar 共進化後に誤棄権 `0` 維持 | 不合格の場合はアダプタを自動破棄し、**L1 記憶ストア（Part A）＋ L2 フランケン Engram（Stage 3）のみの運用を正式完了形とする**（重み焼き込みは必須ではない） |

---

## 5. 記録テンプレート（実験完了時に本節へ追記）

- **実施日 / コミット SHA**: （未実施）
- **Part A（方式 A-1 vs A-2）想起レイテンシ・正答率比較**: （未実施）
- **Part B（LDS 2.8 KiB 対角適応）安定性・HSACO 結果**: （未実施）
- **Part C（Sleep-Cycle 蒸留＋Sidecar 共進化）KLD・卒業率・退行結果**: （未実施）
- **Gate 4 判定**: `PENDING`（`ACCEPT` / `REJECT` と根拠を追記）
