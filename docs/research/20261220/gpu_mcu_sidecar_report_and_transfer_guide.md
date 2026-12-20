# GPU-MCU 常駐サイドカー（v1〜v5）R&D レポートおよび他モデル転用ガイド

作成日: 2026-12-20  
対象実装: `Inkling-2-Mini-EXL3-INT8-4bpw`（R9700 / `gfx1201` 単一 GPU）  
関連コミット: `0eb9f52e` → `f8d27e7f` → `2a6fa55b` → `c69adc3f` → `537efc1a` → `19cbdcc1`

---

## 1. エグゼクティブサマリー

本レポートは、AMD RDNA4（R9700 / `gfx1201`）上の GPU-MCU 常駐 1 WGP で動作する軽量サイドカー（40 KB〜680 KB）について、設計から実機評価（単発封印 468 問および OpenCode エージェントハーネス実測）までの経緯・採否判断・実測結果を記録し、**Qwen4-35B-A3B / Qwen3.8-Flash-Next / Hy4-flash / Qwen3.8-27B 等の別モデルへ転用するための手順と注意点**をまとめたものである。

### 確定した本質的知見

1. **無学習モデルでの物理追加パス（ループ延長）は効かない**。モデルが元々解けない問題を潜在空間で長く考えさせ続けても解答には至らず、周期位相干渉により救済と劣化が相殺した（`EXP-01`: REJECT）。
2. **「解答に向かっていない軌道を序盤（128〜256 tok）で見切って即ブランチする（PRM 即ブランチ）」＋「知識欠如を 32〜49 tok で遮断する（Abstain）」＋「思考切れ前に回答へ橋渡しする（StopToAnswer）」** の 3 本柱が最も効果的だった。
3. **単発推論とエージェントハーネス（OpenCode 等）では最適制御ポリシーが異なる**。
   - **単発推論**（1 パス勝負）：PRM 即ブランチ＋分岐直後持続温度ブースト（`strict_boost`）が最強。封印 Val 100 で `58 → 66/100 (+8)`（Code Hard `5 → 8/25`）、Pilot 誤答 `-81.3%`、総合 Val 320 の Factual 誤答 `-86.5%`・総時間 `-15.8%` を単一 680 KB 重みで同時達成。
   - **エージェントハーネス**（`pytest` 等の外部検証器あり）：単発向け PRM ランダム温度ブーストはマルチターンで軌道ブレ・ターン膨張を起こす。同じ 680 KB 重みのまま **`harness_guard`（通常生成は無劣化、`StopToAnswer`＋`Abstain` のみ有効）** へ切り替えることで、OpenCode 14 問実測で **`6/14 → 10/14`（劣化 0）・総時間 `-18.7%`・総トークン `-21.6%`** を達成した。
4. **他モデル転用の見通し**：学習済み重み（`.bin`）自体は隠れ状態空間に固有なため**そのまま流用は不可**だが、GPU-MCU サイドカーカーネル・ABI・無次元特徴設計・学習問題集（2,663 問）・自動採点パイプラインはモデル非依存で再利用できる。対象モデルでのログ収集＋再学習（単一 GPU で数時間規模）を行えば、非ループ型の標準 Transformer / GDN ハイブリッドモデルにもそのまま横展開できる。

---

## 2. 実験の経緯と採否判断一覧

| 実験 ID | 内容 | 採否 | 実測根拠・判断理由 |
| :--- | :--- | :---: | :--- |
| **EXP-01** | 凍結 Inkling-2（`is_varloop: false`）での物理 +1/+2 Pass 動的ループ延長 | **REJECT** | 固定 3-Pass 学習モデルでは周期位相干渉が起き、救済と劣化が相殺。無学習モデルでの物理ループ延長は不採用とした |
| **EXP-02** | 潜在外挿（`α=+0.08`）と固定ルール思考自動停止（`1450 step / rep6`）の 2×2 要因分解（未知 Val 100） | **PARTIAL ACCEPT** | Math は一貫外挿 `α=+0.08` で Train+Val `81→87/100`（劣化 0）だがトークン毎 ON/OFF で劣化（`42→39`）。Code は適応外挿＋自動停止で Val `18→25/50 (+14pt)`。固定ルールでは Math/Code 両立不可と判明し、学習サイドカーへ移行 |
| **EXP-03** | GPU 内サブミリ秒 `REWIND + BRANCH` ＋ 2 軸線形 Sidecar Probe（18 KiB、32 step `v40`） | **ACCEPT** | Pilot 100 で `63.0% → 68.0% (+5.0pt)`、GPU 巻き戻し `200/200` 成功。未知 48 問で Badness AUROC `0.8223` / Recoverability AUROC `0.8484`、5-Fold Omniscience `+0.260 → +0.450`（誤答 `37→5`）。一方、生 `v40` 単体はトピック過学習で OOD 劣化のリスクを確認 |
| **EXP-04** | 40 KB 4 ヘッド学習サイドカー v3/v4（無次元メタ 16 ＋ 差分 `Δu` 4 次元射影 → `20→32→4` MLP）＋ Anchor スロット 0 固定 | **ACCEPT**（超軽量枠） | `model_extends/questions/train.jsonl`（2,663 問）で学習。Val 100 `58→64/100`、Pilot 誤答 `16→6`、Val 320 誤答 `90→43`。ただし 256 tok 軌道見切り能力（容量不足）に伸びしろが残った |
| **EXP-05** | 680 KB Residual Causal 1D-Conv サイドカー v5（`Δu 2304→64` 非線形圧縮＋時系列畳込み `K=5`）＋ PRM 軌道見切り即ブランチ ＋ 分岐直後持続温度ブースト（`branch_boost_steps=12`） | **ACCEPT**（単発本命） | 256 tok 難問見切り AUROC `0.716 → 0.809`、Factual 知識欠如 AUROC `0.882 → 0.940` へ大幅向上。Val 100 **`66/100`**（Code Hard `5→8/25`、誤棄権 `0`）、Pilot 誤答 `16→3 (-81.3%)`、Val 320 Factual 誤答 `52→7 (-86.5%)`・時間 `-15.8%` |
| **EXP-06** | OpenCode（v2.6.4）エージェントハーネス接続とプロファイル最適化（`strict_boost` vs `H1/H2` vs `H3 harness_guard`） | **ACCEPT**（`harness_guard` 採用） | `strict_boost` は 18 問中カテゴリ A/B で誤棄権 `0`・`12/12` PASS だが、カテゴリ C で PRM ブランチによりターン・時間が増大（`474.6s → 654.3s`）。PRM と外挿を OFF にした `H3 harness_guard` は 14 問比較で **`6/14 → 10/14`（劣化 0）・総時間 `-18.7%`・生成トークン `-21.6%`** を達成 |

---

## 3. アーキテクチャ詳細（GPU-MCU 常駐 1 WGP 設計）

### 3.1 特徴量設計：OOD 崩壊を防ぐ 2 層入力

生ロジットや生の隠れ状態 $\mathbf{v}_{40,t}$ をそのまま入力すると、学習ドメインの話題・語彙分布に過学習して未知ドメイン（LODO: Leave-One-Domain-Out）で精度が崩れる（`EXP-03`）。これを解消するため、入力を以下の 2 層で構成した。

1. **Tier 1：無次元・相対・定常メタ特徴（16 次元）**
   - 予算進行：`think_steps / budget`、`steps_since_last_progress / budget`
   - 潜在動態：`cos_p`、`rel_d = ||s - b|| / ||b||`、および序盤 16 step を基準とするローリング Z-score・相対比
   - 出力分布動態：`h_ema`（エントロピー EMA）、`(last_h - h_base) / (h_std + ε)`、`margin_ema`（Top-1/Top-2 差）、`h3cos`（直近 3 歩の隠れ方向余弦類似度）、`h3cos` のスロープ
   - 停滞・認識論的シグナル：`rep8_max / 8`（直近反復）、`ep_rate`（認識論的トークン率：不確かさ・自己疑念トークン集合 45 個のビットマップ照合）
2. **Tier 2：トピック成分を除去した差分隠れ状態（2304 次元）**
   - 単位正規化隠れ状態 $\mathbf{u}_t = \mathbf{v}_{t} / \|\mathbf{v}_{t}\|_2$ から、思考開始以降の移動平均を差し引いた相対変化ベクトル $\Delta\mathbf{u}_t = \mathbf{u}_t - \bar{\mathbf{u}}_{1..t}$ を入力する。
   - これにより「何のトピックか」の静的オフセットを打ち消し、「思考が収束・迷走・袋小路のどちらへ動いているか」という動態のみを抽出する。

### 3.2 サイドカー v5 ネットワーク構造（696,000 B ≒ 680 KB）

ABI 定義は [meta_guard_abi.h](file:///home/zen/work/shelf/include/shelf/runtime/gpu_mcu/execution/meta_guard_abi.h#L235-L253)、GPU-MCU カーネル実装は [micro_fsm_in_wgp_meta_guard.h](file:///home/zen/work/shelf/src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_in_wgp_meta_guard.h) に実装されている。

```text
Δu_t (2304) ──▶ Linear(2304→64) + LayerNorm + SiLU ──┐
                                                      ├──▶ Concat (80) ──▶ Linear(80→64) + LN + SiLU
meta_t (16) ──▶ Standardize (mean, inv_std) ──────────┘          │
                                                                 ▼
                                                 Causal 1D-Conv (K=5, 64→64) + Residual + LN + SiLU
                                                                 │
                                                                 ▼
                                                        Linear(64→5)
                                          [alpha_raw, logit_stop, logit_rewind, logit_abstain, logit_prm_fail]
```

- 評価は **16 ステップに 1 回（`eval_interval = 16`）** に間引き、GPU-MCU 常駐 1 WGP の 256 スレッドでインライン実行するため、デコード `tok/s` 低下を極小化できる。
- 重み・履歴バッファ（`K=5 × 64`）および `McuSidecarState` は GPU-MCU のスナップショット対象に含まれており、Anchor スロット 0 への `REWIND` 時に Conv 履歴・`u_sum`・状態も一貫して巻き戻される。

### 3.3 必須の安全不変条件（実装ルール）

1. **同一バースト内リワインド不変条件**：
   - `REWIND` は `output_ring` と `steps_done` を巻き戻す操作であるため、別 `run_burst` をまたいで過去バーストのスナップショットへ巻き戻してはならない。
   - `mcu_meta_can_rewind_now` で `(cur_pos - sn.pos) == (cur_burst_step_idx - sn.output_step_idx)` を検証し、破綻（`done > capped` や送出済みストリームとの不整合）を構造的に防ぐ（`19cbdcc1` にて修正済み）。
2. **HSACO 静的安全性**：
   - GPU-MCU カーネルは `scripts/check_mcu_hsaco_static_safety.py` で `scratch=0`, `Waterfall=0` を必須ゲートとする。
3. **既定 OFF 維持**：
   - サイドカーは `--sidecar-v5`（または環境変数 `SHELF_INKLING2_SIDECAR_V5`）の明示指定時のみ有効とし、既定推論経路に影響を与えない。

---

## 4. 実測ベンチマーク結果まとめ

### 4.1 単発推論：封印 468 問（R9700 単一 GPU、`effort=0.2`、`RotG4`）

| ベンチマーク | Baseline (素) | v4 (40 KB) | **v5 `strict_boost` (680 KB)** |
| :--- | :---: | :---: | :---: |
| **Val 100**（MATH L4-5 50 + LiveCodeBench Med/Hard 50） | `58/100` (Math `40`, Code `18`, Hard `5`, `1058.6s`) | `64/100` (Hard `6`) | **`66/100`** (Math `43`, Code `23`, Hard `8`, 誤棄権 `0`, `1058.4s`) |
| **Pilot 未知 48 問**（API 曖昧・誤前提・推論罠・通常） | `omni +0.333`（誤答 `16`, `~208s`） | `omni +0.5625`（誤答 `6`） | **`omni +0.5625`**（誤答 `3` `-81.3%`, `132.2s`） |
| **新規総合 Val 320 問**（Reasoning 118 + Math 82 + Code 50 + Factual 70） | `omni +0.4375`（誤答 `90`, Factual 誤答 `52`, `948.5s`） | `omni +0.5750`（誤答 `43`） | **`omni +0.5875`**（誤答 `40` `-55.6%`, Factual 誤答 `7` `-86.5%`, `799.1s` `-15.8%`） |

### 4.2 OpenCode（v2.6.4）エージェントハーネス：14 問実機比較（GPU 0 vs GPU 1）

設定：[sidecar_v5_harness_config.json](file:///home/zen/work/shelf/model_extends/sidecar/v5/sidecar_v5_harness_config.json)（`enable_alpha=0`, `enable_prm_branch=0`, `enable_rewind=0`, `enable_stop=1`, `enable_abstain=1`, `stop_min_t_ratio=0.25`, `hard_t_cap_ratio=0.55`）。

| 条件 | 全体 PASS | C: 難問アルゴリズム (6) | D: 外部誤前提＋仕様矛盾 (4) | E: 2048 予算重め実装 (4) | 総時間 | 総ターン | 生成トークン | 思考切れ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| オリジナル (`inkling2-orig`) | `6/14` (`42.9%`) | `1/6` (`548.7s`, 切 `2`) | `3/4` (`335.7s`, `36t`) | `2/4` (`234.1s`, 切 `1`) | `1,118.5s` | `109` | `64,767` | `3` |
| **v5 `harness_guard`** | **`10/14` (`71.4%`)** | **`4/6` (`439.8s`, 切 `0`)** | **`4/4` (`125.6s`, `22t`)** | `2/4` (`343.8s`, 切 `1`) | **`909.3s` (-18.7%)** | **`95`** | **`50,762` (-21.6%)** | **`1`** |

- 介入内訳（全 98 リクエスト）：`dec=0`（無介入）`90`、`dec=5`（思考自動停止）`5`、`dec=1`（誤前提遮断）`3`（コーディング問題での誤棄権 `0`）。
- 別途実施したカテゴリ A/B 12 問（リポジトリ内誤前提 4 + ローカル調査/編集 2 + マルチファイルバグ修正 6）でも、誤棄権 `0`・`12/12` PASS を確認。

---

## 5. 別モデルへの転用ガイド（実践手順書）

`Qwen4-35B-A3B`、`Qwen3.8-Flash-Next`、`Hy4-flash`、`Qwen3.8-27B` 等の別モデルへサイドカー v5 を展開する際の整理を示す。

### 5.1 そのまま再利用できるもの vs モデル固有に差し替えるもの

| コンポーネント | 再利用性 | 別モデルでの対応内容 |
| :--- | :---: | :--- |
| GPU-MCU サイドカー v5 推論カーネル（[micro_fsm_in_wgp_meta_guard.h](file:///home/zen/work/shelf/src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_in_wgp_meta_guard.h)） | **ほぼそのまま再利用可** | `kMcuSidecarHidden`（または `a->hidden_dim` による動的ストライド化）を対象モデルの `hidden_size` に合わせるだけ |
| 無次元メタ特徴 16 次元 ＋ 差分 $\Delta\mathbf{u}_t$ 設計 | **完全再利用可** | モデル非依存の無次元量なので設計変更不要 |
| 学習・検証問題集（[model_extends/questions/](file:///home/zen/work/shelf/model_extends/questions/)） | **完全再利用可** | `train.jsonl`（2,663 問）・`val.jsonl` および自動採点器をそのまま使用可 |
| 学習済み重み（`sidecar_v5_weights.bin`） | **再学習が必須** | 隠れ状態空間・次元・ロジット温度特性がモデル固有のため流用不可 |
| 制御トークン ID・`epistemic_token_ids` | **差し替え必須** | 対象モデルの `<think>` / `</think>` / EOS と、語彙内の不確かさ語彙 40〜50 トークンを抽出して設定 |
| GPU 内 `REWIND` の状態退避対象 | **モデル構造依存** | Inkling-2 は KV + Short-Conv 48 層。Qwen4 / Qwen3.8 の場合は **KV + GDN 状態（recurrent state + conv1d state）** のスナップショット退避へ置き換える（`harness_guard` 運用なら `REWIND` 自体不要のため、まずは `StopToAnswer` + `Abstain` だけで先行導入可能） |

### 5.2 非ループモデル（標準 Transformer / GDN ハイブリッド）への適用ポイント

Inkling-2 はループ型（3-Pass）だったが、**サイドカー v5 の最も強力な 3 機能はループ構造に依存しない**：

| サイドカー機能 | 非ループモデルでの要否 | 備考 |
| :--- | :---: | :--- |
| `alpha`（潜在外挿） | **不要（`enable_alpha = 0`）** | ループモデル固有の Pass 間外挿。標準モデルでは `cos_p`/`rel_d` の代わりに「中層 vs 深層（例：層 60% vs 層 85%）の残差コサイン類似度・相対変化」をメタ特徴へ入れるとそのまま機能する |
| `stop`（`StopToAnswer`） | **そのまま有効** | 思考終了トークン（`</think>` 等）を橋渡し注入するだけで思考切れゼロ・長考短縮を実現 |
| `abstain`（知識欠如ガード） | **そのまま有効** | 思考開始 32〜64 tok の差分隠れ状態とメタ指標から高 AUROC で誤前提・知識欠如を遮断 |
| `prm_fail`（PRM 即ブランチ） | **単発推論で有効** | Anchor スナップショット退避を実装すれば単発推論の Pass@1 底上げに使える。ハーネス用途なら未実装のまま `harness_guard` で即導入可 |

### 5.3 新規モデルへの最短導入ステップ（推奨ロードマップ）

1. **Step 1（1〜2 時間）：タップ点とメタ観測の接続（まずは `REWIND` なし・`harness_guard` 構成）**
   - 対象モデルの GPU-MCU デコード経路で、① 深層 1 箇所（全層の 80〜85% 付近、最終正規化前）の隠れ状態 $\mathbf{v}_t$、② 比較用の 1 段浅い層（60% 付近）との類似度/相対差、③ LM head ブロック統計（`block_max`, `block_second`, `block_z`, `block_s`）を `McuMetaGuardArgs` へ接続する。
   - 対象モデル用の `<think>` / `</think>` トークン ID と、英語・日本語の認識論的トークン（`"wait"`, `"actually"`, `"hmm"`, `"unsure"`, `"however"`, `"本当に"`, `"待って"`, `"確認"` 等 40〜50 個）のビットマップを生成する。
   - `StopToAnswer` 橋渡しシーケンスをモデル仕様に合わせる（例：Qwen 系なら `</think>\n\n`、Inkling-2 なら `[200010, 200001]`）。
2. **Step 2（2〜3 時間）：Train 2,663 問のトレース自動収集（Val は完全封印）**
   - `model_extends/questions/train.jsonl` を対象モデルで実行し、各 16 ステップごとの `(meta_16, Δu)` と最終正誤・途中回答移行（`400 / 700 / 1000 / 1300 step` 等）の因果ラベルを収集する。
3. **Step 3（~5 分）：v5 サイドカー（Residual Causal 1D-Conv）のオフライン学習と LODO 検証**
   - 5-Fold 交差検証および Leave-One-Domain-Out（Math / Code / Reasoning / Factual の 1 ドメイン抜き）で `stop_step_auroc >= 0.90`、`factual_abstain_auroc >= 0.88`、`prm_fail_auroc@256 >= 0.75` をゲートとする。
   - 易問アンカー（Easy Anchor）とローカル参照タスクでの誤棄権 `0` をしきい値選定の絶対条件にする。
4. **Step 4（1〜2 時間）：封印 Val 評価＋ハーネス疎通評価**
   - 単発推論用（`sidecar_v5_config.json`）とハーネス用（`sidecar_v5_harness_config.json`）の 2 プロファイルを用意し、既定 OFF のオプトイン引数（`--sidecar-v5` / `--sidecar-config`）で `shelf-server` へ接続する。
5. **Step 5（任意・単発 Pass@1 をさらに上げたい場合）：Anchor スナップショット＋PRM 即ブランチの追加**
   - GDN/Conv/KV 状態の Anchor（16 step 目）退避・復元を実装し、`enable_prm_branch = 1`・`branch_boost_steps = 12` を有効化する。

---

## 6. 実機開発で踏んだ落とし穴と対処法チェックリスト

別モデル転用時に同じ不具合を再発させないためのチェックリスト。

1. **ストリーミング時のバーストまたぎリワインド（`done > capped`）**
   - **症状**：単発バッチ（`capped=256`）では発覚せず、SSE ストリーミング（256 tok 以降は `capped=16`）で過去バーストのスナップショットへ巻き戻そうとしてクラッシュ。
   - **対策**：`mcu_meta_can_rewind_now` で必ず同一バースト内不変条件 `(cur_pos - sn.pos) == (cur_burst_step_idx - sn.output_step_idx)` を検証する。
2. **推論予算スケールによる `stop_min_t` 膨張**
   - **症状**：学習時 `budget=2048` に対し、OpenCode 等が `max_tokens=4096〜8192` を送ると、`stop_min_t_ratio=0.31` が 1,270 tok、`hard_t_cap_ratio=0.78` が 3,194 tok まで膨らみ、長いコード出力＋ツール JSON の余白が不足して `length` 打ち切りが起きる。
   - **対策**：ハーネス用プロファイルでは `hard_t_cap_ratio = 0.55` 程度に抑え、コード＋ツール呼び出し用の出力余白を常に確保する。
3. **`StopToAnswer` 橋渡し時のツール呼び出し阻害**
   - **症状**：思考停止時に `<|content_text|>` まで強制注入すると、モデルが思考後にツールを呼び出せなくなる。
   - **対策**：メッセージ開始境界（Inkling-2 なら `[200010, 200001]`、Qwen 系なら `</think>\n\n`）までで止め、通常テキストかツール呼び出しかはモデル自身に選ばせる。
4. **ハーネスでの `Abstain` 空終了エラー**
   - **症状**：棄権時に 0 トークンまたは空 `content` で終了すると、クライアント側ハーネスが異常終了・リトライループに入ることがある。
   - **対策**：サービング経路では明示的な確認依頼メッセージを出力して `finish_reason="stop"` で正常終了させる。
5. **OpenCode 向けチャットテンプレート互換**
   - `developer` ロール→`system` 正規化、履歴内 `tool_calls[].function.arguments` の型正規化（JSON 文字列 vs `dict`）、`stream_options.include_usage` 対応をユニットテストで事前検証する。

---

## 7. 今後の拡張候補（未検証仮説）

以下は本レポート時点では未実装・未検証の仮説であり、次フェーズの R&D 候補として記録する。

- **仮説 A（Best-of-2/3 PRM 軌道採択）**：現在の単発推論 `strict_boost` は巻き戻し後に最後の軌道で無条件上書きしているため、Val 100 で 2〜4 問の取りこぼしがある。1 本目と分岐軌道の PRM 品質スコアを比較して上位を採択する仕組みにすれば、単発 Pass@1 をさらに伸ばせる可能性がある。
- **仮説 B（ハーネス特化ヘッドのマルチターン学習）**：現在の `harness_guard` は単発学習重みのプロファイル切替のみで `+4/14`・時間 `-18.7%` を達成した。OpenCode の実マルチターンログ（ツール実行結果・テスト失敗トレースバック付き）を学習データへ追加し、「思考継続 vs ツール即実行 vs ユーザーへ確認」を直接予測するヘッドを学習させれば、ハーネス環境での効率をさらに改善できる可能性がある。
- **仮説 C（モデル横断の共通次元射影）**：`McuSidecarV5Weights` の入力次元をモデルごとに `hidden_size` パラメータ化するだけで、Qwen4-35B-A3B / Qwen3.8-Flash-Next 等の主力モデルへ同一カーネルバイナリのまま展開できる見込みがある。
