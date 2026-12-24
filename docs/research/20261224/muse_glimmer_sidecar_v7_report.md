# MuseGlimmer 1.5 (30B) SidecarV7 R&D レポート

- 実施日: 2026-12-24
- 対象ブランチ: `feat/muse-glimmer-sidecar-v7`（基準コミット: `e41dd327` / SidecarV6 クリーン整理済み）
- 対象ハードウェア: 4× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM/GPU, ROCm / HIP / Linux)
- 対象モデル: `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`（52 層、`H=6656`、39 SWA 層 `W=2048` ＋ 13 NoPE Global 層 `[3,7,...,51]`、`q_heads=32, kv_heads=2, head_dim=128, V=202048`）
- ドナー PLE モデル: `Qwen4-35B-A3B-EXL3-INT8-4bpw`（Layer 1 `ngram4` Lloyd-Max 4-bit PLE テーブル、16 head × 10M rows × 128 dim = `2048` dim、`10.08 GB`）
- 非リポジトリ作業領域: `/home/zen/work/sidecar_v7_scratch/`（学習コーパス・セッション抽出テキスト・チェックポイント類はリポジトリ外へ完全隔離）

---

## 1. エグゼクティブサマリー（実験 ID 別 採否判定）

全 8 フェーズ（Phase 0〜7）を完走し、R9700 実機上で厳密対照・負の対照（`SHUFFLED_HASH`）・既定 OFF 互換検査を実施した。

| 実験 ID | 内容 | 判定 | 主要実測値・採否根拠 |
| :--- | :--- | :---: | :--- |
| **SV7-0** | SidecarV6 クリーン整理・既定 OFF 互換・静的安全性 | **ACCEPT** | 棄却済み `kv_mask_include_swa` 削除、`e41dd327` 確定。全 3,404 カーネル spill `0`・`muse_mcu` 全 38 カーネル waterfall `0`・HSACO 静的安全性 PASS（`build` / `shelf-compute` / `shelf-bench`）。CPU 必須 `235/235`・MuseGlimmer 必須 `10/10`・`pytest tests/python` `110 passed` 全通過。 |
| **SV7-1** | 31.1M トークン長文コーパス構築 ＋ C++ 教師ダンプフック | **ACCEPT** | `train_16k` 27.48M tok・`train_32k` 18.61M tok・封印 `val_16k` 2.23M tok・合成スパイク 54 問を構築。`SHELF_MUSE_QSA_TEACHER_DUMP_DIR`（既定 OFF）で 4 GPU 並列 8,019 tok/s 抽出、針ブロック位置完全一致を確認。 |
| **SV7-2** | 13 NoPE Global 層 QSA サイドカー蒸留（`.sfqsa`, 110.8 MB） | **ACCEPT** | 4.19M tok 学習＋符号整合 SVD 初期化で dead-ReLU を解消（`L07`: `31.0% → 94.8%`、`L31`: `23.9% → 95.7%`）。16K 封印 Val で純インデクサ平均 **Recall@2048 = 96.43%**、softmax 質量比ゲート付き **97.84%**（ロールバック率 13.4%）。32K ゼロショット外挿で `93.93% → 98.21%`（ロールバック率 38.7%）。 |
| **SV7-3** | GPU-MCU ネイティブ QSA Decode ＋ 層別 GA ロールバック | **ACCEPT** | `force_full_ga=true` で **3/3 ビット完全一致**。16K Multi-Needle/Multi-Hop/Code-Ref で `th=0.88` 時に **`14/18 (77.8%) → 15/18 (83.3%, +5.6pt)`**（ロールバック率 12.2%）。**512K Host-L2 KV ティアリング（`--kv-vram-tokens 131072`）で `4.26 → 12.41 tok/s`（`2.918×` / `+191.8%`、KV ページ 98.3% 削減、ロールバック率 19.15%）** を実証。VRAM 常駐 32K–262K 帯は 2 KV ヘッドの dense 読込みが軽いため `-3.2%〜-9.3%`（適用領域を明確化）。 |
| **SV7-4** | Gap A: 自律 FSM・`harness_guard`・`shelf-server` 本番統合 | **ACCEPT** | `ForceStopThinking` / `RequestRewindFork` / `FlagAbstain` の自律判定と `harness_guard` による単発ランダム分岐の厳密抑止を CPU 単体テストで検証。`shelf-server` CLI（`--sidecar-v7-*`）を `default` / `harness_guard` 両プロファイルで 30B 実機起動・連続会話応答・エピソード慣性引継ぎまで完走確認。 |
| **SV7-5** | Qwen4 10.08 GB PLE ゼロコピー `mmap` 接続 ＋ 因果移植検証 | **REJECT（Mode A 知識移植）** / **インフラ維持** | `PleTable::load_shared()` による 10.08 GB ゼロコピー `mmap` と `CausalUtf8SuffixBridge`（`16.51 us/tok`）、`alpha=0` ビット完全一致（`20/20`）は正常動作。しかし難問 40 問実機評価（`baseline=34/40`）で `real=34/40` vs `shuffled=34/40`、さらに 4-GPU 凍結 30B 上の 3-seed `b_val=0` 厳密残差学習（`N=768` tok）で `base=1.6022` に対し `REAL_HASH=1.4213` vs `SHUFFLED_HASH=1.4228`（差 `+0.0015`, `paired t = 0.043`）と **`SHUFFLED_HASH` 対照を超える統計的有意リフトなし**。Mode A（Layer 52 線形 readout 移植）は Gate 4 却下と正直に判定。 |
| **SV7-6** | Gap C: L1 動的 Delta-PLE（`.sfdple`, 2.06 MB MALL 常駐） | **ACCEPT** | 30B 実機で完全エンティティ N-gram ＋ step-chained `(ent_sig, tail_k)` ＋ 完了再発火抑止＋ RMS 整合加算を実装。未知パラフレーズ再現 **`0/12 → 12/12 (100.0%)`**、1 文字違い Foil 誤発火 **`0/8 (0.0%)`**、一般アンカー **`6/6 (100.0% ビット完全一致)`** を 2.06 MB で同時達成し、SidecarV6 密 LoRA の `7/8` Foil トレードオフを完全解消。 |
| **SV7-7** | Gap B: 30B Layer 24–36 層内分散 Loop-LoRA（26 slot, 11.07 MB） | **ACCEPT（条件付き: `k=+1` 完全回復・`k=+2` 部分回復）** | 4× R9700 凍結 30B BF16 パイプラインで 180 step（109 秒）学習。Val NLL は無学習 `k=0: 1.742 → k=+1: 2.347 → k=+2: 3.550` から **`k=+1: 1.204 (-0.538)` / `k=+2: 1.218 (-0.525)`** へ大幅改善、未知 OOD 日本語も `k=+2: 6.346 → 1.961 (-4.385)` 救済。30B GPU-MCU 実機で `scale=0, k=0` `6/6` 完全一致、`k=+1` が無学習 `4/6 (25.24 tok/s)` → **分散 LoRA `6/6 (24.70 tok/s)`** へ完全回復（`k=+2` は `1/6 → 2/6` の部分回復）。`.sfsv6` 自動閉ループで `6/6`・`31.40 tok/s`。 |

---

## 2. SV7-2 / SV7-3: MuseGlimmer 1.5 ネイティブ QSA サイドカー（Decode ＋ 層別 GA ロールバック）

### 2.1 アーキテクチャと蒸留手法

`MuseGlimmer 1.5` の Global 13 層（`L03, L07, ..., L51`）はすべて **NoPE（`layer_rope_theta = 0`）** である。この構造的特性により、連続 4 トークン平均プーリング（`r=4`）によるマイクロブロック圧縮で RoPE 位相誤差が原理上ゼロとなる。

- サイドカー仕様（`.sfqsa`, `110,769,632` B = 110.8 MB）: `q_heads=4, k_heads=1, head_dim=128`（BF16 重み ＋ FP32 Q/K RMSNorm ＋ ヘッド別 ReLU 閾値・スケール）。
- K キャッシュ: INT8 量子化（1 ブロック = 4 トークン = 128 B＋FP32 スケール 4 B）。
- **重要知見 1（符号整合 SVD 初期化）**: 素朴な独立 SVD では `W_Q` と `W_K` の特異ベクトル符号反転により `g01 (L07)` と `g07 (L31)` で ReLU 死滅が発生した（Recall@2048 が `31.0%`・`23.9%` に停滞）。行単位の符号整合導入で `94.81%`・`95.67%` へ即座に回復。
- **重要知見 2（softmax 確率質量比ゲート）**: ReLU 線形和比では長文の微小正値裾野によりロールバック率が約 85% へ膨張した。温度 `tau=0.5` の `exp2((sc - max_sc) / tau)` 確率質量比へ置換し、高い Recall と低いロールバック率を両立。

### 2.2 封印 Val（16K）および 32K ゼロショット外挿の蒸留品質

4.19M トークン（16K × 256 本）学習後の全 13 Global 層平均（予算 512 ブロック = 2,048 トークン）:

| 評価セット | クエリ数/層 | 純インデクサ Recall@2048 | ゲート付き Recall (`th=0.85`) | 平均層別ロールバック率 |
| :--- | :---: | :---: | :---: | :---: |
| **16K 封印 Val（64 本）** | 42,560 | **96.43%**（範囲 94.81%〜97.82%） | **97.84%** | 13.4%（最小 4.4% / L39） |
| **32K ゼロショット外挿（8 本）** | 5,832 | **93.93%** | **98.21%** | 38.7% |

### 2.3 30B 実機 GPU-MCU 検索品質と `fallback_mass_th` 感度（16K スパイク 18 問）

対象: Multi-Needle / Multi-Hop / Code-Ref 合成 16K スパイク 18 問（`rotg4:k5v4`, 1× R9700, `budget_blocks=512`）。

| 条件 | Force-GA 完全一致 | 16K 検索正答率 | 層別 GA ロールバック率 | 平均選択ページ数 | Decode 速度 (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline（Full GA） | — | 14/18 (77.8%) | — | 全ページ (~1,000) | 29.84 |
| QSA (`force_full_ga=true`) | **3/3 (100%)** | — | 100.0% | — | — |
| QSA (`th=0.75`) | 3/3 | 12/18 (66.7%) | 0.30% | 357.4 | 28.08 |
| **QSA (`th=0.88`, 既定採用)** | **3/3** | **15/18 (83.3%, +5.6pt)** | **12.20%** | **356.7** | 28.24 |

`th=0.75` ではロールバックが 0.3% と過少で難問 2 問を取りこぼしたが、`th=0.88`（ロールバック 12.2%）では曖昧層のみを GPU-MCU 内で透明に Full GA へ戻しつつ、確信層で不要コンテキストを枝刈りすることでベースラインを上回る **83.3%** を達成した。

### 2.4 超長文 Decode 速度（VRAM 常駐 32K–262K vs 512K Host-L2 KV ティアリング）

カーネル最適化として、`shelf_muse_mcu_qsa_proj` を 5-CTA 非コアレス読込みから **80-CTA・`uint2` bf16×4 コアレス wave-per-row GEMV**（30 VGPR, occ=16.0）へ刷新し、`shelf_muse_mcu_qsa_select` の bin-0 LDS アトミック競合をレジスタ集計へ置換した。

| コンテキスト長 | KV 配置 | Baseline Decode (tok/s) | QSA Decode (tok/s) | 速度比 | Prefill 時間 (Base → QSA) | ロールバック率 | 平均選択ページ / 全ページ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 32K (`th=0.75`, 最適化前) | VRAM 常駐 | 29.38 | 27.67 | -5.82% | 12.98s → 13.51s (+4.1%) | 4.52% | 382.8 / 2,048 |
| 32K (`th=0.88`, 80-CTA 後) | VRAM 常駐 | 29.21 | 28.27 | **-3.22%** | 13.47s → 13.89s (+3.1%) | 60.07% | 399.1 / 2,048 |
| 131K (`th=0.88`, 80-CTA 後) | VRAM 常駐 | 27.55 | 25.85 | -6.19% | 73.70s → 75.19s (+2.0%) | 24.54% | 431.6 / 8,192 |
| 262K (`th=0.88`, bin-0 最適化後) | VRAM 常駐 | 25.92 | 23.51 | -9.28% | 194.43s → 198.47s (+2.1%) | 16.85% | 507.6 / 16,384 (96.9% 削減) |
| **512K (`th=0.88`, Host-L2 ティア)** | **VRAM 128K + Host L2 384K** | **4.26** | **12.41** | **2.918× (+191.8%)** | 599.51s → 610.86s (+1.9%) | **19.15%** | **548.8 / 32,768 (98.3% 削減)** |

**ルーフライン分析**:
- `MuseGlimmer 1.5` は `kv_heads=2`・Global 13 層のみであり、`rotg4:k5v4` での 262K 全 Global KV は `1.09 GB` に過ぎない。VRAM 常駐時は R9700 の GDDR6 実測帯域（624 GB/s）で `~1.75 ms/tok` で読み切れるため、BF16 インデクサ重み（110.8 MB）＋ INT8 K キャッシュ（109 MB）と 39 回の追加ディスパッチが上回り `-9.3%` となる。
- 一方、**512K〜1M 帯で Host L2（PCIe 帯域制約）へ KV が溢れる領域**では、Full GA が **`4.26 tok/s`** まで失速するのに対し、QSA は **98.3% の KV ページをスキップ**して **`12.41 tok/s`（2.92 倍高速化）** を実現する。さらに 16K 学習から 32 倍長へのゼロショット外挿でもロールバック率は 19.15% に収まり、Prefill の K キャッシュ構築コストもわずか `+1.9%` であった。
- 今後の高速化余地: QSA `W_Q/W_K` の INT8 化（55.4 MB 半減）と `pre_attn_norm` への融合を行えば、VRAM 常駐 262K 帯での損益分岐点突破も見込める。

---

## 3. SV7-4 (Gap A): 自律 FSM・`harness_guard`・`shelf-server` 本番統合

- `SidecarV6Controller::evaluate_autonomous_decision(bool in_thinking)` を実装し、`ForceStopThinking`・`RequestRewindFork`・`FlagAbstain` の 3 自律アクションおよび `harness_guard`（外部テスト実行器あり環境向けに単発ランダム分岐のみを厳密抑止しつつ、`ForceStopThinking` と `FlagAbstain` は維持）を統合。
- `tests/unit/test_muse_glimmer_sidecar_v6_cpu.cpp` にて、同一高リスク条件で `default` プロファイルが `RequestRewindFork` を発火し、`harness_guard=true` で `Continue` へ厳密抑止されること、`ForceStopThinking` / `FlagAbstain` が維持されることを自動テスト化（PASS）。
- `shelf-server` に `--sidecar-v7-weights`, `--sidecar-v7-qsa`, `--sidecar-v7-profile {default,harness_guard}`, `--sidecar-v7-qsa-budget`, `--sidecar-v7-qsa-fallback-th`, `--sidecar-v7-ple-dir`, `--sidecar-v7-ple-bridge`, `--sidecar-v7-delta-ple`, `--sidecar-v7-loop-lora` を追加し、`ChatService::_complete_muse_glimmer` へエピソード慣性引継ぎ `reset_episode(keep_inertia=True)` を接続。
- 30B 実機上で `shelf-server` を `default`（起動 33.0 秒）・`harness_guard`（起動 32.9 秒）の両プロファイルで起動し、`/v1/chat/completions` 連続 2 ターン応答およびクリーン終了を検証した。

---

## 4. SV7-5: Qwen4-35B-A3B 10.08 GB PLE テーブル接続と因果移植検証（Gate 4）

### 4.1 ゼロコピー接続・トークナイザ橋渡し・無学習対照

- `shelf::qwen4::PleTable::load_shared()` を再利用し、`Qwen4-35B-A3B-EXL3-INT8-4bpw` の 16 シャード（`10.08 GB`）をゼロコピー `mmap` で接続（VRAM 追加消費 0、ブリッジ `.sfple` のみ 27.9 MB）。
- `CausalUtf8SuffixBridge`（MuseGlimmer 202K → UTF-8 バイト列 → Qwen4 248K 最長一致 suffix 3 トークン解決）は実測 **`16.51 us/tok`**。
- 共通語彙 147,298 アンカー上の Ridge 語彙空間アライメント `P` は 2,000 語ホールドアウトで **Top-1 92.48% / Top-5 96.73%** を達成。
- 30B 実機 `eval_qwen4_ple_30b.py` にて、`alpha=0.0` でベースラインと **`20/20` ビット完全一致**（1,920 回の注入パス動作を確認）。

### 4.2 非天井 40 問実機評価および 3-Seed `b_val=0` 厳密残差因果評価

1. **難問 40 問（日英百科・専門知識、`baseline = 34/40`）の 30B 実機評価**:

| 注入強度 `alpha` | Baseline | 無学習 `REAL_HASH` | 無学習 `SHUFFLED_HASH` | 学習済み `REAL_HASH` | 学習済み `SHUFFLED_HASH` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | 34/40 | 34/40 | 34/40 | 34/40 | 34/40 |
| `0.15` | 34/40 | 34/40 | 34/40 | 32/40 | 32/40 |

2. **4× R9700 凍結 30B 実隠れ状態 $h_{\text{final}}$ 上の 3-Seed `b_val=0` 厳密残差学習（`train=1,536 tok, val=768 tok`, `alpha=0.08`）**:

| 条件 | Seed 0 Val NLL | Seed 1 Val NLL | Seed 2 Val NLL | 3-Seed 平均 NLL | Baseline 比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`alpha=0`) | 1.60219 | 1.60219 | 1.60219 | **1.60219** | — |
| `REAL_HASH` (`b_val=0`) | 1.42093 | 1.43016 | 1.41281 | **1.42130** | -0.18088 |
| `SHUFFLED_HASH` (`b_val=0`) | 1.42156 | 1.42602 | 1.42073 | **1.42277** | -0.17941 |
| **因果リフト (`SHUFFLED - REAL`)** | +0.00063 | -0.00414 | +0.00792 | **+0.00147** (`paired t = 0.043`) | **Gate 4 REJECT** |

**判定根拠**: `SHUFFLED_HASH` 対照なしであれば `-0.181` の見かけ上の NLL 改善と誤認するケースであったが、`SHUFFLED_HASH` でも同一の `-0.179` 改善が生じた（ランダム PLE 行の平均方向がスタイルバイアスとして機能したため）。Qwen4 の Layer 1 内部表現に最適化された異モデル PLE テーブルを、MuseGlimmer の Layer 52 最終出力へ線形 readout 接続する Mode A 方式には、統計的に有意な知識移植効果がないと確定した（**Gate 4 REJECT**）。なおゼロコピー `mmap` と `SHUFFLED_HASH` 検証基盤自体は既定 OFF の研究用インフラとして維持する。

---

## 5. SV7-6 (Gap C): L1 動的 Delta-PLE 睡眠知識記憶（2.06 MB MALL 常駐）

SidecarV6 の密 LoRA 睡眠学習では「未知パラフレーズ再現 `12/12` 時に 1 文字違い Foil 誤発火 `7/8`（強 Foil KL 保護で `0/8` に抑えると再現率 `3/12` へ崩壊）」という構造的トレードオフが残存していた。これを解決するため、**MuseGlimmer ネイティブトークン列の 64-bit 完全一致キー署名テーブル（`.sfdple`, 16,384 slot, Rank 64, 2.06 MB）** を構築した。

### 5.1 設計の要点

- **完全エンティティキー署名（`gram ∈ 2..8`）**: 部分 2/3-gram 登録では `Kurogane-9` と `Kurogane-8` が共通プレフィックスで衝突（`7/8`）したため、エンティティ全体の完全トークン列署名のみをエントリキー化（衝突 `0/8`）。
- **step-chained `(ent_sig, tail_k)` ＋ 完了スロット＋再発火抑止**: 任意パラフレーズ文脈からエンティティを検出し、回答生成ステップごとに `splitmix64(ent_sig ^ hash(ans_prefix))` で次トークンを誘導。最終トークン到達後は `scale=0` 完了スロットで `delta_completed_ents_` へ登録し、即座に 30B 本体へ制御を返還。
- **RMS 整合加算＋ノイズ耐性学習**: `muse_delta_ple_add_kernel` で `alpha * (rms_h / rms_d)` スケール整合を行い、学習時に `0.45 * rms_d` の外乱ノイズを重畳して 30B `lm_head` 上で高マージン方向を学習（126 活性スロット、`final_loss = 0.000257`）。

### 5.2 30B 実機評価結果（`alpha = 2.5`）

| 手法 | 常駐サイズ | 未知パラフレーズ再現 | 1 文字違い Foil 誤発火 | 一般アンカー完全一致 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline（30B 本体） | 0 B | 0/12 (0.0%) | 0/8 (0.0%) | 6/6 (100%) |
| 参考: SidecarV6 密 SwiGLU-LoRA（弱 Foil 保護） | 1.43 MB | 12/12 (100%) | **7/8 (87.5%)** | 退行ゼロ |
| 参考: SidecarV6 密 SwiGLU-LoRA（強 Foil 保護） | 1.43 MB | **3/12 (25.0%)** | 0/8 (0.0%) | 退行ゼロ |
| **SidecarV7 L1 動的 Delta-PLE（step-chained）** | **2.06 MB** | **12/12 (100.0%)** | **0/8 (0.0%)** | **6/6 (100.0% ビット完全一致)** |

さらに完了スロットによる制御返還後、30B 本体が記憶値に続けて自然な補足を自動生成することを確認した（例: `TsukimiDB-3` → `"page size 24KB, 24,576 bytes."`、`YukiCache-5` → `"TTL 920s (15m20s) — 920 seconds."`、`MiraiVault-X` → `"cipher ChaCha-96 with Poly1305 MAC (AEAD)."`）。発火回数も完了抑止により `195 → 51`（純粋な回答トークンのみ）へ収束した。

---

## 6. SV7-7 (Gap B): 30B Layer 24–36 層内分散 Loop-LoRA（26 スロット, 11.07 MB）

SidecarV6 ではループ入口・出口のみの外部 LoRA だったため、`k=+1 / +2` 周回で中間表現がドリフトする課題が残っていた。SidecarV7 では `shelf_muse_mcu_post_ff_tap_next_pre_attn`（58 VGPR, occ=16.0, spill 0, WF 0）へ **Layer 24–36 × 2 周 = 26 スロットの層内分散 Rank-16 LoRA（`.sflr` v2, 11.07 MB MALL 常駐）** を直接融合し、`d.loop_lora_slots >= 26u` 時は `loop_lora_prep` 側での重複適用を自動抑止した。

### 6.1 4× R9700 凍結 30B BF16 パイプライン学習（180 step / 109 秒）

学習データ: `openthoughts_en` 120 問のみ（`ja_reasoning` は 100% 未知 OOD として完全ホールドアウト）。Deep Supervision ＋ `k0` ロジット KL アンカー（`0.08`）＋ 単調マージン損失を使用。

| Val ドメイン（各 20 問） | 条件 | `k=0` (Baseline) | `k=+1` 周回 | `k=+2` 周回 |
| :--- | :--- | :---: | :---: | :---: |
| `openthoughts_en`（学習同ドメイン） | 無学習ループ | 1.7423 | 2.3475 (+0.605 悪化) | 3.5503 (+1.808 悪化) |
| `openthoughts_en`（学習同ドメイン） | **26 スロット分散 Loop-LoRA** | 1.7423 | **1.2039 (-0.538 改善)** | **1.2177 (-0.525 改善)** |
| `ja_reasoning`（完全未知 OOD 日本語） | 無学習ループ | 1.2558 | 2.1903 (+0.934 悪化) | 6.3461 (+5.090 崩壊) |
| `ja_reasoning`（完全未知 OOD 日本語） | **26 スロット分散 Loop-LoRA** | 1.2558 | **1.4317 (-0.759 救済)** | **1.9606 (-4.385 救済)** |

### 6.2 30B GPU-MCU 実機検証（EN 4 問 ＋ 未知 OOD 日本語 2 問）

| 構成 | 正答率 | Decode 速度 (tok/s) | 備考 |
| :--- | :---: | :---: | :--- |
| `baseline_k0` | 6/6 | 31.20 | 基準 |
| `loaded_scale0_k0` | **6/6** | 30.64 | **ベースラインと 6/6 ビット完全一致** |
| `k1_no_lora` | 4/6 | 25.24 | `en_math_2` 途中切れ、`en_math_3` 計算誤り (`103`) |
| **`k1_dist_lora_025`** | **6/6** | **24.70** | **EN・未知 OOD 日本語ともに 100% 完全回復**（追加コスト -2.1%） |
| `k2_no_lora` | 1/6 | 21.57 | 数値反復・言語崩壊 |
| `k2_dist_lora_025` | 2/6 | 20.89 | 未知日本語 `ja_ood_1` を含む部分回復（EXL3 4-bit 量子化＋短学習の限界） |
| **`dynamic_auto_v7`（`.sfsv6` + 26-slot `.sflr`）** | **6/6** | **31.40** | **通常速度維持で動的ループ閉ループ完走** |

---

## 7. 静的安全性・必須テスト・既定ポリシー再評価

### 7.1 静的安全性およびテスト実績

| 検証項目 | 結果 | 詳細 |
| :--- | :---: | :--- |
| `tools/check_kernel_spills.py --build-dir build` | **PASS** | `archs=gfx1201, objects=239, device_objects=164, kernels=3404, spills=0, private=0` |
| `tools/analyze_kernel_isa.py --fail-on-waterfall --filter muse_mcu` | **PASS** | `kernels=38, waterfall_kernels=0, total_waterfalls=0`（`qsa_proj` 30 VGPR / `qsa_score` 63 VGPR / `qsa_select` 44 VGPR / `post_ff_tap_next_pre_attn` 58 VGPR、全 occ=16.0） |
| `scripts/check_mcu_hsaco_static_safety.py`（`--build-dir` / `shelf-compute` / `shelf-bench`） | **PASS** | 全 3 系統 OK（`build`: 30 hsacos / 1,693 kernels / 69,527 barriers） |
| `ctest --test-dir build -L '^cpu$' -L '^required$'` | **PASS** | **235 / 235 (100%)**（新規 `test_muse_glimmer_qsa_sidecar_cpu`, `test_muse_glimmer_franken_ple_cpu`, 拡張 `test_muse_glimmer_sidecar_v6_cpu` 含む） |
| `ctest --test-dir build -R "muse_glimmer\|dense3_direct_forward"` | **PASS** | **10 / 10 (100%)**（GPU 必須 `test_muse_glimmer_parity_gpu`, `test_muse_glimmer_verify_megakernel`, `test_muse_glimmer_vision_gpu`, `test_dense3_direct_forward_gpu` 全通過） |
| `pytest tests/python -q` | **PASS** | `110 passed, 1 skipped, 41 subtests passed` |

### 7.2 既定ポリシー（`docs/developer/default_policies.md`）再評価チェック

SidecarV7 で追加したすべての機能（QSA サイドカー、Qwen4 PLE 接続、L1 動的 Delta-PLE、自律 FSM・`harness_guard`、26 スロット層内分散 Loop-LoRA、教師ダンプフック）は **完全オプトイン（既定 OFF）** である。既定 OFF 時のホットパスは原子フラグ 1 回の検査のみで素通りし、既定の `VerifyBudget=24`・Dyn-K・DFlash2・GPU-MCU 経路・ビット一致性に一切の変更を生じないため、`docs/developer/default_policies.md` の既定値変更は **見直し不要** と判断した。

---

## 8. 今後の課題・次フェーズ候補

1. **QSA 重み INT8 化と `pre_attn_norm` 融合**: `.sfqsa` の `W_Q/W_K` を INT8 化（110.8 MB → 55.4 MB）して `pre_attn_norm` に融合することで、512K Host-L2 帯（現在 2.92×）のさらなる伸長と VRAM 常駐 262K 帯での損益分岐点突破を狙う。
2. **QSA ガイド付き Sparse Prefill 統合**: 既に構築済みの QSA K キャッシュを用い、512K Prefill（現在 610 秒）自体を高速化する。
3. **26 スロット Loop-LoRA の大規模多言語学習**: 今回 120 問・180 step で `k=+1` 完全回復と `k=+2` 大幅救済を確認済みであり、日英混在・数千問規模＋EXL3 量子化ノイズ認識学習へ拡張することで `k=+2` の実機単調伸長を完結させる。
4. **L1 動的 Delta-PLE のオンライン睡眠蒸留パイプライン化**: 対話ログから新規固有名詞・仕様変更を自動抽出し、夜間の数分間で `.sfdple` スロットへ差分焼き込みする自動ループの構築。
