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

## 8. 今後の課題・次フェーズ候補（→ 第 9 章で全 4 項目を実施済み）

第 1〜7 章時点の残課題 4 項目について、第 9 章（SidecarV7.1 追補）にてすべて実装・R9700 実機検証を完了した。

1. **QSA 重み INT8 化と `sudot4` GPU-MCU 化（完了 → 9.2 節）**: `.sfqsa` v2（`SFQSA002`, 55.4 MB, 行単位 INT8 量子化劣化 `0.00%`）＋ `PIN_RECENT`（最大 12,288 tok）を実装。
2. **QSA ガイド付き Sparse Prefill 統合（完了 → 9.2 / 9.4 節）**: 512K Prefill を **`587.39s → 231.91s`（2.533× 高速化）**、262K Prefill を **`197.58s → 112.89s`（1.750×）**、131K Prefill を **`72.93s → 55.55s`（1.313×）** へ短縮。
3. **26 スロット Loop-LoRA の大規模多言語・量子化ノイズ認識学習（完了 → 9.5 節）**: EN (`openthoughts_en`)・JA (`ja_magpie`) 双方で厳密単調伸長 `k=0 > k=+1 > k=+2` を達成し、30B GPU-MCU 実機 `k=+2` 正答率を `2/6 → 4/6` へ倍増。
4. **L1 動的 Delta-PLE のオンライン睡眠差分蒸留パイプライン化（完了 → 9.6 節）**: 過去ログ不要の自己完結潜在リプレイ付き本番ツール `tools/sidecar_v7_sleep_distill.py` を実装し、無再起動ホットリロードで Night 1 忘却 `0%`（`12/12`）・Night 2 新規記憶 `7/8`・Foil 誤発火 `0/12`・アンカー一致 `6/6` を実証。

---

## 9. SidecarV7.1 追補：QSA v2 実用化・外部教師比較・ツールコール耐性・大規模 Loop-LoRA v2・自動睡眠蒸留

### 9.1 外部教師リポジトリ `kvmem/qsa-glimmer` 比較および 9.70M トークン拡張蒸留

`https://huggingface.co/kvmem/qsa-glimmer`（Apache-2.0, 221.5 MB）は `Muse-Glimmer-1.5-30B` の同一 13 NoPE Global 層（`[3,7,...,51]`, `4Q/1K`, `D=128`, `r=4`）を対象とする外部 QSA インデクサである。リポジトリ外作業領域（`/home/zen/work/sidecar_v7_scratch/kvmem_qsa_glimmer/`）へ取得して `.sfqsa`（BF16 / INT8 両形式）へ変換し、自社蒸留 QSA と厳密 A/B 比較を行った。さらに、プロダクション品質を狙い学習コーパスを `4.19M tok`（16K×256）から **`9.70M tok`（16K×448 ＋ 32K×72 = 520 本）** へ拡張し、`kvmem` の知見である `LeakyReLU(0.05) → ReLU` アニーリングを取り入れて再蒸留した（`muse_glimmer_qsa_v7_scaled_i8.sfqsa`, `55,424,992` B）。

#### 9.1.1 オフライン封印 Val 比較（INT8 量子化劣化 `0.00%` の実証を含む）

| インデクサ | 重み形式 / サイズ | 16K Val (24 本) Recall@2048 | 16K ゲート付き (`th=0.85`, RB 率) | 32K Val (8 本) Recall@2048 | 32K ゲート付き (`th=0.85`, RB 率) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `kvmem/qsa-glimmer` | BF16 (`110.8 MB`) | 90.50% (85.36%〜94.59%) | 99.99% (RB 97.08%) | 85.71% (76.60%〜91.73%) | 100.00% (RB 98.81%) |
| `kvmem/qsa-glimmer` | **INT8 (`55.4 MB`)** | **90.50%**（劣化 `0.00pt`） | 99.99% (RB 97.08%) | **85.71%**（劣化 `0.00pt`） | 100.00% (RB 98.81%) |
| 自社蒸留 v1 (`4.19M`, 16K) | BF16 (`110.8 MB`) | 96.22% (94.74%〜97.68%) | 97.63% (RB 13.53%) | 93.65% (89.67%〜96.09%) | 98.13% (RB 40.47%) |
| 自社蒸留 v1 (`4.19M`, 16K) | **INT8 (`55.4 MB`)** | **96.22%**（劣化 `0.00pt`） | 97.63% (RB 13.46%) | **93.65%**（劣化 `0.00pt`） | 98.13% (RB 40.36%) |
| **自社蒸留 v2 (`9.70M`, 16K+32K)** | **INT8 (`55.4 MB`)** | **96.65% (94.82%〜98.23%)** | **97.69% (RB 9.94%)** | **94.43% (91.35%〜97.15%)** | **98.02% (RB 32.73%)** |

**自社蒸留が `kvmem/qsa-glimmer` を `+6.15pt`（16K）/ `+8.72pt`（32K）上回った要因と公平な注記**:
1. **実行時量子化空間との完全一致**: 自社 C++ 教師ダンプは実機と同一の `EXL3-INT8-4bpw` ＋ `rotg4:k5v4` 空間から 16K/32K 長文で直接抽出した（`kvmem` は 8K・別量子化系統）。
2. **表現力と初期化**: 符号整合 SVD 初期化 ＋ `LeakyReLU(0.05) → ReLU` アニーリング ＋ ヘッド別学習可能 `head_scale / head_bias`（`kvmem` はバイアス無し固定スケールのため softmax 質量比ゲートが 97–99% ロールバックへ過反応）。
3. **公平な留保**: 本 Val 集合には日本語・コード・セッション履歴が含まれるため、ドメイン適合の寄与も含まれる点に留意が必要。一方、`kvmem` 由来の **`PIN_RECENT`（直近生成ウィンドウ固定保持）** は 30B 実機 16K A/B で `kvmem` 単体の正答率を `11/18 (61.1%) → 13/18 (72.2%, +11.1pt)` へ改善する有効な知見であり、本実装へ正式統合した（`--sidecar-v7-qsa-pin-recent`, 最大 12,288 tok）。

#### 9.1.2 30B 実機 16K Multi-Needle / Multi-Hop / Code-Ref A/B 比較（18 問）

| 条件 | 正答率 | Decode 速度 (tok/s) | ロールバック率 | 平均選択ページ数 |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_full_ga` | 14/18 (77.8%) | 29.80 | 0.0% | 全ページ |
| **`self_i8_pure_sparse` (`th=0.0`)** | **14/18 (77.8%, 100% 維持)** | **28.91 (-3.0%)** | **0.0%** | **355.7** |
| `kvmem_i8_pure_sparse` (`th=0.0`) | 11/18 (61.1%) | 28.94 | 0.06% | 360.0 |
| `kvmem_i8_pin4096_pure` (`PIN_RECENT=4096`) | 13/18 (72.2%, +11.1pt) | 28.80 | 0.10% | 566.0 |

### 9.2 QSA v2 カーネル実装（`SFQSA002` INT8 `sudot4` ＋ `PIN_RECENT` ＋ QSA Sparse Prefill）

- **バイナリ形式 `SFQSA002`（55.4 MB）**: `W_Q/W_K` を行単位対称 INT8 ＋ FP32 行スケールで格納し、VRAM 常駐帯域を半減（旧 `SFQSA001` BF16 ファイルもロード時自動 INT8 量子化で後方互換維持）。
- **GPU-MCU INT8 `sudot4` 化**: `shelf_muse_mcu_qsa_proj`（80 CTA・`uint2` コアレス・`__builtin_amdgcn_sudot4`, 45 VGPR, spill 0, WF 0）および `shelf_muse_mcu_qsa_score`（`sudot4`, 64 VGPR, occ=16.0, spill 0, WF 0）へ刷新。`shelf_muse_mcu_qsa_select` の上限ページ数を `kMuseMcuQsaMaxSelPages = 2048` へ拡張し、`sc <= 0` ブロックの softmax 質量希釈バグを修正。
- **QSA ガイド付き Sparse Prefill（`try_sparse_prefill`）**: 既存 `kernel::launch_attention_paged_prefill_rotg4_sparse_d128`（および BF16 版）へ QSA インデクサ生成のブロックビットマップを直接供給し、Host-L2 ティア KV でも完全動作する疎 Prefill 経路を統合。65,536 トークン実機で `sparse_prefill=false` vs `true` の **10/10 トークン完全一致** を確認済み（初期開発時に発見した `tile_bits` の `tile_local_begin` 参照による未初期化領域読込み不具合を `local_begin_chunk` 統一で根本修正）。

### 9.3 ツールコール `read_file` 類似ファイルパス・行番号厳密再現ベンチマーク

学習不足の QSA で実運用上問題となる「ツールコール時のファイルパス取り違え・類似パス誤参照（例: `Qwen3.8-27B-QSA-BF16` で報告された `read_file` パス誤り）」を直接検証するため、16K（16 問）および 32K（12 問）の長文リポジトリ会話ログ中に酷似したデコイパス（例: `src/shelf/models/muse_glimmer/...` に対し `qwen4/...` や `mistral5/...` の同一ファイル名）を多数混入し、正確なファイルパスおよび行番号範囲（`Lstart-Lend`）の抽出精度を測定した。

| コンテキスト長 / 条件 | パス完全一致 | パス＋行範囲完全一致 | デコイパス誤参照 | Decode 速度 (tok/s) | ロールバック率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **16K (16 問)**: `baseline_full_ga` | 16/16 (100%) | 16/16 (100%) | 0 | 29.78 | 0.0% |
| **16K (16 問)**: `kvmem_i8_pure` | 16/16 (100%) | 16/16 (100%) | 0 | 28.93 | 0.0% |
| **16K (16 問)**: `self_4M_i8_rb088` | 16/16 (100%) | 16/16 (100%) | 0 | 29.00 | 9.17% |
| **16K (16 問)**: **`self_scaled_i8_rb088_sp` (9.70M + SparsePrefill)** | **16/16 (100%)** | **16/16 (100%)** | **0** | **28.78** | **5.38%（ほぼ半減）** |
| **32K (12 問)**: `baseline_full_ga` | 12/12 (100%) | 12/12 (100%) | 0 | 29.72 | 0.0% |
| **32K (12 問)**: `kvmem_i8_pure` | 12/12 (100%) | 12/12 (100%) | 0 | 28.73 | 0.0% |
| **32K (12 問)**: `self_4M_i8_rb088` | 12/12 (100%) | 12/12 (100%) | 0 | 28.56 | 44.24% |
| **32K (12 問)**: **`self_scaled_i8_rb088_sp` (9.70M + SparsePrefill)** | **12/12 (100%)** | **12/12 (100%)** | **0** | **28.56** | **33.21% (-11.0pt)** |

全 28 問（16K 16 問＋32K 12 問）において、QSA Sparse Prefill ＋ Sparse Decode を有効化した `self_scaled_i8_rb088_sp` を含む全条件で **パス完全一致 28/28 (100.0%)・行番号範囲完全一致 28/28 (100.0%)・デコイパス誤参照 0 件** を達成した。さらに 9.70M 拡張蒸留によりロールバック率が 16K で `9.17% → 5.38%`、32K で `44.24% → 33.21%` へ大幅に低減した。

### 9.4 超長文 Prefill ＋ Decode 総合性能（32K〜512K、QSA v2 `self_scaled_i8`）

1× R9700 (`rotg4:k5v4`, `budget_blocks=512`, `pin_recent_tokens=2048`, `sparse_prefill=true`):

| コンテキスト長 | KV 配置 | `th` | Prefill 時間 (Base → QSA v2) | Prefill 速度比 | Decode 速度 (Base → QSA v2) | Decode 速度比 | ロールバック率 | 平均選択ページ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 32K | VRAM 常駐 | 0.88 | 13.15s → 13.14s | 1.001× | 29.26 → 28.28 tok/s | -3.35% | 47.25% | 361.3 |
| 131K | VRAM 常駐 | 0.88 | 72.93s → **55.55s** | **1.313×** | 27.66 → 24.97 tok/s | -9.74% | 97.44% | 384.2 |
| 131K | VRAM 常駐 | 0.00 | 72.93s → **54.89s** | **1.329×** | 27.66 → 25.74 tok/s | -6.94% | 0.00% | — |
| 262K | VRAM 常駐 | 0.88 | 197.58s → **112.89s** | **1.750×** | 25.80 → 21.70 tok/s | -15.91% | 99.88% | 338.0 |
| 512K | Host-L2 (`kv_vram=128K`) | 0.88 | 587.39s → **231.91s** | **2.533×** | 4.44 → 5.17 tok/s | 1.163× | 99.35% | 475.5 |
| 512K | Host-L2 (`kv_vram=32K`) | 0.72 | 587.58s → **233.99s** | **2.511×** | 3.58 → 4.34 tok/s | 1.213× | 91.16% | 481.4 |
| **512K** | **Host-L2 (`kv_vram=32K`)** | **0.35** | **601.10s → 242.62s** | **2.478×** | **3.62 → 7.49 tok/s** | **2.070×** | **40.45%** | **544.7** |
| **512K** | **Host-L2 (`kv_vram=32K`)** | **0.00** | **601.10s → 239.15s** | **2.513×** | **3.62 → 19.05 tok/s** | **5.266×** | **0.00%** | **555.5 / 32,768 (98.3% 削減)** |

**超長文での閾値設計に関する重要知見**:
- `sc <= 0` のゼロ質量修正後も、正のスコア（`sc > 0`）を持つ裾野ブロック数はコンテキスト長 $N$ に比例して増加する。そのため固定閾値 `th=0.88` は 16K では理想域（RB 5.4%）だが 131K–512K では RB 97–99% まで上昇し、Decode 側の疎化利得を打ち消す。
- 512K Host-L2 帯では **`th=0.00`（純疎）で Prefill `2.513×`（約 6 分短縮）＋ Decode `5.266×`（`3.62 → 19.05 tok/s`）**、安全マージン付きの **`th=0.35` でも Prefill `2.478×` ＋ Decode `2.070×`（`3.62 → 7.49 tok/s`, RB 40.5%）** を同時に達成する。実運用では 16K–32K で `th=0.88`、131K–512K 帯で `th=0.00〜0.35` を選択するのが最適である。

### 9.5 大規模多言語・EXL3 量子化ノイズ認識 26 スロット Loop-LoRA v2

第 6 章の 120 問・単言語学習（`k=+2` が 30B 実機で `2/6` 止まり）を発展させ、4× R9700 上で **`openthoughts_en` ＋ `ja_magpie` 混在 702 問（320 step × grad_accum 2 = 640 標本、350.3 秒）**、さらに層内残差へ EXL3 4-bit 量子化誤差を模擬するガウスノイズ（`noise_std=0.015`）を注入して学習した（`muse_30b_dist_loop_lora_v7_ml_qaware.sflr`, `11,075,608` B）。

#### 9.5.1 凍結 30B BF16 検証 NLL（EN・JA 双方で厳密単調伸長を達成）

| Val ドメイン | 標本数 | 条件 | `k=0` | `k=+1` | `k=+2` | 単調性 (`k0 > k1 > k2`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `openthoughts_en` | 24 | 無学習ループ | 1.6930 | 2.2085 | 3.4360 | ✕ |
| **`openthoughts_en`** | 24 | **Loop-LoRA v2 (多言語 + Q-Noise)** | 1.6930 | **1.0281 (-0.665)** | **0.9331 (-0.760)** | **✓ 厳密単調** |
| `ja_magpie` | 24 | 無学習ループ | 1.4482 | 2.5485 | 7.0589 | ✕ |
| **`ja_magpie`** | 24 | **Loop-LoRA v2 (多言語 + Q-Noise)** | 1.4482 | **1.2921 (-0.156)** | **1.2310 (-0.217)** | **✓ 厳密単調** |
| `ood_longtext` (`corpus_512k/val`) | 23 | 無学習 → **Loop-LoRA v2** | 1.6852 | 2.4572 → **1.8694** | 5.6992 → **1.9711 (-3.728 救済)** | — |

#### 9.5.2 30B EXL3 GPU-MCU 実機評価（EN 4 問 ＋ 未知 OOD 日本語 2 問）

- `scale=0, k=0` ビット完全一致: **`6/6`**
- `k=+2` 実機正答率: 無学習 `1/6` → v1 `2/6` → **v2 `4/6`（倍増、`ja_ood_1/2` は 2/2 完全正答、`en_math_3` でも 64 tok 上限直前に `"11, 13, 15... Wait, 15 is not prime."` と自己修正を確認）**
- `k=+1` 実機正答率: `5/6`（`25.11 tok/s`、`en_math_2` のみ途中説明が長文化し 64 tok 上限で打ち切り）
- `dynamic_auto_v7`（`.sfsv6` + Loop-LoRA v2 閉ループ）: **`6/6`・`31.42 tok/s`**

### 9.6 L1 動的 Delta-PLE 自動睡眠差分蒸留パイプライン（`tools/sidecar_v7_sleep_distill.py`）

対話 JSONL ログから新規固有名詞・仕様変更を自動抽出し、既存の `.sfdple` へ**過去の対話ログを一切参照せず**差分焼き込みする本番ツール `tools/sidecar_v7_sleep_distill.py` を実装した。

- **自己完結潜在リプレイ（Self-Contained Latent Replay）**: 既存 `.sfdple` の全活性スロットから `target_h_old = W_old @ v_old` を直接復元し、新規知識トークンの交差エントロピー損失と既存スロットの相対 MSE 保持損失（`8.0 * rel_mse`）で `(W_out, v_old, v_new)` を同時最適化する。初期実験で `W_out` 固定では Night 2 新規語彙が収束しなかった（`loss=3.39, 0/8`）課題を根本解決した。
- **30B 実機 2 夜間連続焼き込み ＋ 無再起動ホットリロード実証**（Night 1: 12 事実 → Night 2: 新規 8 事実追加 = 計 20 事実、1× R9700・`96.5 秒`、活性スロット `126 → 203`、自己完結リプレイ `102` スロット、`final_loss = 0.001131`, `final_replay_rel_mse = 0.000135`）:

| 評価項目 | ホットリロード前（Night 1 のみ） | **無再起動ホットリロード後（Night 1+2 統合）** |
| :--- | :---: | :---: |
| Night 1 既存記憶保持（12 問） | 12/12 (100%) | **12/12 (100%, 忘却 0%)** |
| Night 2 新規記憶再現（8 問） | 0/8 (0%) | **7/8 (87.5%, 合計 19/20 = 95.0%)** |
| 1 文字違い Foil 誤発火（12 問） | — | **0/12 (0.0%)** |
| 一般アンカー完全一致（6 問） | — | **6/6 (100.0% ビット完全一致)** |

### 9.7 SidecarV7.1 静的安全性・必須テスト再検証

QSA v2 (`sudot4` INT8 + `PIN_RECENT` + Sparse Prefill) 実装後の最終バイナリに対する全検査結果:
- `tools/check_kernel_spills.py --build-dir build`: **OK**（`3,408` カーネル、spills `0`、private `0`）
- `tools/analyze_kernel_isa.py --fail-on-waterfall --filter muse_mcu`: **OK**（`38` カーネル、waterfalls `0`）
- `scripts/check_mcu_hsaco_static_safety.py`（`--build-dir build` / `build/shelf-compute` / `build/shelf-bench`）: **全 3 系統 OK**
- `ctest --test-dir build -L '^cpu$' -L '^required$'`: **`235/235 (100% PASS)`**
- `ctest --test-dir build -R "muse_glimmer|dense3_direct_forward"`: **`10/10 (100% PASS)`**
- `pytest tests/python -q`: **`110 passed, 1 skipped, 41 subtests passed`**
- 既定ポリシー（`docs/developer/default_policies.md`）: すべて完全オプトイン（既定 OFF）のため **見直し不要**。

---

## 10. Phase A〜C 完走追補：長さ自動適応 1M 実機・DFlash2 共存・`TP=2`・`1:1`/`2:2` オンライン改善ループ・2 階層睡眠記憶・他モデル展開

### 10.1 Phase A-1：QSA コンテキスト長自動適応 `fallback_mass_th`・1M トークン実機・128K〜1M ツールコール検証

9.4 節で特定した「固定閾値 `th=0.88` が 131K–512K 帯で RB 97–99% へ過反応する課題」に対し、遠方ブロック数比 `ratio = far_blocks / budget_blocks` に基づく SNR 由来オッズ補正関数 `muse_qsa_effective_fallback_mass_th` を導入した（16K 以下は完全不変、32K〜1M で滑らかに減衰）。あわせて QSA スコアリング・選択カーネルの上限を **2M トークン**（`kMuseQsaMaxScoreBlocks = 524,288`、`s_page_bm[4096]`、`total_pages <= 131,072`）へ拡張した。

#### 10.1.1 単一既定値 `th=0.88` での 32K〜1M 実機スウィープ（1× R9700, `rotg4:k5v4`, `budget=512`, `pin_recent=2048`, Sparse Prefill ON）

| コンテキスト長 | KV 配置 | Prefill 時間 (Base → QSA v2) | Prefill 速度比 | Decode 速度 (Base → QSA v2) | Decode 速度比 | ロールバック率（旧固定比） | 平均選択ページ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 32K | VRAM 常駐 | 13.17s → 13.39s | 0.984× | 28.92 → 28.54 tok/s | 0.987× | **11.17%** (`47.25%`→) | 471.9 |
| 131K | VRAM 常駐 | 73.43s → **57.93s** | **1.268×** | 27.33 → 25.87 tok/s | 0.947× | **23.08%** (`97.44%`→) | 503.0 |
| 262K | VRAM 常駐 | 200.04s → **117.80s** | **1.698×** | 25.56 → 23.29 tok/s | 0.911× | **14.14%** (`99.88%`→) | 564.2 |
| **512K** | **Host-L2 (`kv_vram=32K`)** | **606.21s → 245.01s** | **2.474×** | **3.52 → 15.20 tok/s** | **4.324×** | **5.96%** (`99.35%`→) | **557.4 / 32,768** |
| **1M (`1,048,512`)** | **Host-L2 (`kv_vram=32K`)** | **492.04s (8.2 分)** | — | **14.21 tok/s** | — | **0.65% (`4/611`)** | **583.2 / 65,532 (99.11% 削減)** |

#### 10.1.2 128K・256K・1M ツールコール `read_file` パス・行範囲厳密再現ベンチマーク

| コンテキスト長 | 問数 | パス完全一致 | パス＋行範囲完全一致 | デコイパス誤参照 | 平均 Prefill | 平均 Decode | ロールバック率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16K（9.3 節） | 16 | 16/16 (100%) | 16/16 (100%) | 0 | — | 28.78 tok/s | 5.38% |
| 32K（9.3 節） | 12 | 12/12 (100%) | 12/12 (100%) | 0 | — | 28.56 tok/s | 33.21% |
| **128K (`131,072`)** | **6** | **6/6 (100%)** | **6/6 (100%)** | **0** | **55.65s** | **26.14 tok/s** | **6.10%** |
| **256K (`262,144`)** | **4** | **4/4 (100%)** | **4/4 (100%)** | **0** | **113.42s** | **23.50 tok/s** | **4.57%** |
| **1M (`1,048,512`)** | **1** | **1/1 (100%)** | **1/1 (100%)** | **0** | **492.04s** | **14.21 tok/s** | **0.65%** |
| **16K〜1M 合計** | **39** | **39/39 (100.0%)** | **39/39 (100.0%)** | **0** | — | — | — |

### 10.2 Phase A-2：フルスタック SidecarV7.1＋DFlash2 共存検証と Verify 統合修正

全 4 モジュール（`.sfsv6`＋`.sfqsa` v2＋`.sflr` v2＋`.sfdple`）＋ DFlash2 同時有効時の実機検証を実施した。

- **中立 ON ABBA パリティ＆速度**: `exact_match = 3/3`、`84.31 → 84.26 tok/s (-0.06%)`。
- **検証可能 60 問対決（DFlash2 ON）**:
  - `baseline_dflash2`: `58/60 (96.7%)`（`state_track 18/20`, `142.89 tok/s`）
  - `sidecar_v6_dflash2`: **`60/60 (100.0%)`**（`149.76 tok/s`）
  - `sidecar_v7_fullstack_dflash2`: **`60/60 (100.0%)`**（`149.40 tok/s`）
- **DFlash2 Verify＋Delta-PLE 不具合の発見と根本修正**: 当初 DFlash2 Verify 経由で Delta-PLE が `0/20` となる問題を発見した。原因は `mcu_decode.hip` が Delta-PLE 活性時に `lm_head` を `run_muse_glimmer_direct_tail` へ委譲する一方、Verify 複数ドラフト行への注入と棄却ドラフトのトークン履歴ロールバックが未接続だったため。`run_muse_glimmer_direct_tail` 内で `sync_tokens_for_step`（`first_pos` への自動切り詰め）＋複数行 `apply_readout_injection`（`out_row_count <= 32`）を一元化し、併せて `can_run_lm == false` 時の `sidecar_v6` 誤フォークを防止した。
- **修正後 DFlash2＋フルスタック Delta-PLE 実測**: **`0/20 → 19/20 (95.0%: Night 1 12/12 + Night 2 7/8)`・Foil 誤発火 `0/12 (0.0%)`・アンカー一致 `5/6`**。

### 10.3 Phase A-3：`TP=2` 全モジュール実機対応

`qsa_sidecar.{h,hip}`・`franken_ple.{h,hip}`・`sidecar_v6.{h,cpp}` を全デバイススロット（`devs_[8]`）複製構造へ刷新し、`direct_forward.hip`・`mcu_decode.hip` で追加 AllReduce ゼロのまま `TP=2` 実行（GPU 1, 3）を実証した。

| `TP=2` 検証項目 | 実測結果 |
| :--- | :--- |
| **`TP=2` Delta-PLE** | 想起 **`19/20`**（Night 1 `12/12`＋Night 2 `7/8`）、Foil **`0/12`**、アンカー **`6/6`** ビット完全一致 |
| **`TP=2` Shared-KV ループ＋Loop-LoRA** | `base_k0`: `4/4 (48.30 tok/s)` / `scale0_k0`: `4/4 (48.23 tok/s, 完全一致 4/4)` / `k1`: `4/4 (38.22 tok/s)` / `k2`: `3/4 (31.68 tok/s)` / `dynamic_auto_v7`: **`4/4 (42.84 tok/s)`** |
| **`TP=2` QSA v2（32K / 131K）** | 32K: `force_ga` 完全一致、Prefill `8.62s`、Decode **`42.27 tok/s`**、RB `9.85%`、`read_file` パス・行完全一致 / 131K: Prefill **`43.84s → 36.65s (1.196×)`**、Decode **`36.75 tok/s`**、RB `4.92%`、`read_file` パス・行完全一致 |
| **`TP=2` ＋ DFlash2 ＋ Delta-PLE** | 想起 **`19/20`**、Foil **`0/12`**、アンカー **`6/6`** ビット完全一致、Decode **`83.90 tok/s`** |

### 10.4 Phase A-4：`1:1`・`2:2` クラスタ両対応オンライン改善パイプライン

`shelf-server` に `--sidecar-v7-telemetry-dir`・`--sidecar-v7-sleep-lora` および管理 API（`GET /v1/sidecar_v7/status`, `POST /v1/sidecar_v7/reload`）を追加し、トポロジ非依存の本番オンライン学習ツール `tools/sidecar_v7_online_trainer.py`（`--train-gpus 1` で `1:1_timesliced`、`--train-gpus 2,3` で `2:2_parallel`、Shadow Validation ゲート・1 世代バックアップ・無再起動アトミックホットリロード対応）を実装・実機 E2E 検証した。

| クラスタ構成 | 推論 GPU / 学習 GPU | サーバ起動 | Delta-PLE 蒸留 | QSA 自己修復（オンライン＋Val ゲート） | 無再起動リロード | 新規知識想起（前→後） | 既存 Night 1 保持 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1:1` (`1:1_timesliced`)** | GPU 1 (`TP=1`) / GPU 3 | 13.5s | **`5.0s`** (`loss=0.001953, replay_mse=0.000244`) | **`9.0s`** (`g01: 94.06→94.13%`, `g07: 96.25→96.75%`, Val `96.90→97.21%`) | `reload_ok=TRUE` | **`0/2 → 2/2`** | **保持 (`TRUE`)** |
| **`2:2` (`2:2_parallel`)** | GPU 0,1 (`TP=2`) / GPU 2,3 並列 | 13.5s | **`5.0s`**（GPU 2 並列、`loss=0.002236, replay_mse=0.000278`） | **`12.0s`**（GPU 3 並列、`g07: 96.25→96.75%`, Val `96.90→97.21%`） | 両ランク一括 `reload_ok=TRUE` | **`0/2 → 2/2`** | **保持 (`TRUE`)** |

### 10.5 Phase B-1：L1 Delta-PLE 仕様上書き訂正・LRU 容量管理・30 倍高速化

`tools/sidecar_v7_sleep_distill.py` をバッチ化 GEMM へ刷新して蒸留時間を約 30 倍短縮（`~150s → 6.6〜7.7s`）し、マニフェスト（`.manifest.json`）による既存ステップ鎖の完全パージ上書きと `--max-active-slots` による LRU 退避を追加した。

- **30B 実機 3 夜間連続テスト**（Night 1: 12 事実 `7.7s` → Night 2: 3 事実仕様上書き＋3 新規 `7.3s` → Night 3: `--max-active-slots 90` LRU 退避 `6.6s`）:
  - **上書き新仕様想起**: **`3/3 (100%)`** / **旧仕様の残留出力（Stale Bleed）**: **`0/3 (0.0%)`**
  - **未変更 Night 1 保持**: **`9/9 (100%)`** / **Night 2 新規**: **`3/3 (100%)`** / **Foil 誤発火**: **`0/8 (0.0%)`** / **一般アンカー完全一致**: **`6/6 (100%)`**
  - **LRU 容量制御**: 最古の未参照 7 エンティティを自動退避（活性スロット `154 → 84 <= 90`）、最新新規 **`1/1`** および直近更新 **`3/3`** を全保持。

### 10.6 Phase B-2：2 階層睡眠記憶（L1 Delta-PLE＋L2 4 層非線形 SwiGLU-LoRA）30B 実機同時駆動

L1（厳密固有名詞・値記憶）と L2（抽象的・手続き的ルール汎化記憶）の 2 階層化を 30B 実機へ実装した。Layers 48–51 の 4 層非線形 SwiGLU-LoRA（8 スロット、`3,407,896 B` = `3.41 MB` MALL 常駐）を GPU-MCU の `shelf_muse_mcu_post_ff_tap_next_pre_attn`（`71 VGPR, occ=16.0, spill=0, WF=0`）および `direct_forward.hip` の Prefill 経路（`muse_direct_l2_swiglu_lora_kernel`）の双方へ融合し、Prefill 最初のトークンと Decode 以降の挙動を完全一致させた。

- **4× R9700 蒸留結果**: `65.7s`（80 step）、`final_ce = 0.00000`、`final_anchor_kld = 0.000059`。
- **30B EXL3 GPU-MCU 実機同時駆動（L1 Delta-PLE ＋ L2 4 層 SwiGLU-LoRA 同時 ON）**:

| 評価項目 | Baseline（OFF） | **2 階層睡眠記憶（L1＋L2 同時 ON）** |
| :--- | :---: | :---: |
| L2 未見カーネル名への手続き的ルール汎化（6 問） | 0/6 (0.0%) | **`6/6 (100.0%)`**（`[SHELF-AUDIT] ... VERDICT: CHECK_SPILL_0`） |
| L1 厳密固有名詞・事実想起（12 問） | — | **`12/12 (100.0%)`** |
| L1 1 文字違い Foil 誤発火（8 問） | — | **`0/8 (0.0%)`** |
| 一般アンカー厳密トークン一致（6 問） | 6/6 | `4/6`（KLD `5.9e-5`、軽微な言い回し差のみ） |

### 10.7 Phase C：ドキュメント同期・他モデル QSA v2 横展開 Gate 0 実機診断・最終検証

- **ドキュメント同期**: `docs/developer/museglimmer.md`、`docs/developer/README.md`、`docs/user/server.md` を現行契約へ同期（`tools/gen_cli_docs.py --check` PASS）。
- **`Qwen4-35B-A3B` の現状確認**: `src/shelf/models/qwen4/` にネイティブ QSA（`qsa_sparse` Prefill＋Decode）が既に実装済み。
- **`Qwen3.8-27B-EXL3-INT8` Gate 0 実機診断（1× R9700, `rotg4:k4v4`）**:
  - アーキテクチャ特性: `16 full_attention` 層 × `4 kv_heads` × `256 head_dim`（192 NoPE 次元）、MuseGlimmer 比 **`4.92×`** の KV 帯域。`SFQSA002` INT8 推定サイズは **`52.4 MB`（`52,428,800 B`）** と MuseGlimmer（`55.4 MB`）より軽量。
  - 実機長文性能劣化プロファイル:
    - `16K`: Prefill `8.23s`（`1,990.2 tok/s`）、Decode **`172.55 tok/s`**
    - `32K`: Prefill `17.33s`（`1,890.5 tok/s`）、Decode **`155.97 tok/s`**
    - **`131K`**: Prefill **`133.28s`（`983.5 tok/s`、2.02× 低速化）**、Decode **`75.23 tok/s`（-56.4% 低下）**
  - 16K ツールコール `read_file` 回帰基準（ベースライン）: パス完全一致 **`6/6 (100%)`**・パス＋行範囲完全一致 **`6/6 (100%)`**・デコイ誤参照 **`0`**。VRAM 常駐 131K 帯でも KV 律速が極めて強く、次期 QSA v2 横展開の最有力ターゲットであることを実証した。
- **Phase A〜C 最終バイナリ全検査結果**:
  - `tools/check_kernel_spills.py --build-dir build`: **OK**（`3,409` カーネル、spills `0`、private `0`）
  - `tools/analyze_kernel_isa.py --fail-on-waterfall --filter muse_mcu`: **OK**（`38` カーネル、waterfalls `0`）
  - `scripts/check_mcu_hsaco_static_safety.py`（`--build-dir build` / `build/shelf-compute` / `build/shelf-bench`）: **全 3 系統 OK**
  - `ctest --test-dir build -L '^cpu$' -L '^required$'`: **`235/235 (100% PASS)`**
  - `ctest --test-dir build -R "muse_glimmer|dense3_direct_forward"`: **`10/10 (100% PASS)`**
  - `pytest tests/python -q`: **`110 passed, 1 skipped, 41 subtests passed`**
  - `tools/gen_cli_docs.py --check`: **`cli docs are in sync`**
  - 既定ポリシー（`docs/developer/default_policies.md`）: 全機能オプトイン（既定 OFF）のため **見直し不要**。

### 10.8 結合境界ハードニング（監査修正＋9 件の境界バグ根絶＋実機マトリクス＆200 ターン耐久）

Phase A〜C 完了後、別セッションによる `Delta-PLE` 監査修正（非ヒット時の MCU `lm_head` 高速経路維持・HIP Graph キャプチャ回避・`num_requests > 1` 回避・DFlash-2 ツリー主鎖保護・バッチ H2D 化）に加え、全 5 モジュール × `TP=1/2` × `DFlash-2 Tree` × `c >= 2` × `temp > 0` × `HIP Graph` × `Prefix Cache` の総当たり監査・実機マトリクス検証を行い、計 **9 件の実境界バグ** を検出・修正した。

- **検出・修正した主な実境界バグ**:
  1. `TP=2 + temp>0 + DFlash-2 tree_mask` 時の Delta-PLE 二重同期・ツリー分岐汚染（`staged_prepared` 分離＋`direct_tail` 側の `primary_chain_rows` 適用）。
  2. `try_muse_glimmer_mcu` 早期 return 時の `staged` 状態リーク（RAII `StagedPleGuard` で全経路自動解放）。
  3. `c >= 2` 連続バッチ時の単一ストリーム SidecarV6 混線および `can_run_lm=false` 時の古いテレメトリ読込み（`sv6_single_stream` 分離＋無状態 L2 SwiGLU-LoRA は `c >= 2` でも継続活性）。
  4. `TP=2` ランク間での SidecarV6 動的ループ数（`want_loop_passes`）レース条件（`tp_barrier->agree_on_megakernel(true)` を `resolve_step_params` より前へ移動）。
  5. 非整列マルチターン／連続バッチ時の QSA Prefill `k_partial` データレース（整列 4-token 並列カーネル＋非整列端数専用単一 CTA カーネルへ分離）および `direct_forward.hip` / `qsa_sidecar.hip` の HIP Graph キャプチャ保護追加。
  6. `stdio_server.hip` `sidecar_v6 set` での `loop_lora_scale` / `sleep_lora_scale` 上書き消失（`0.0f` 初期化による無音化および部分リロード時の設定消失）。
  7. `TP=2` での `SidecarV6LoraBuffer::load_file()` による先行ランク GPU メモリ解放バグ（`load_loop_lora_files` / `load_sleep_lora_files` 一括マルチデバイス転送＋`resolve_step_params` 遅延補完）。
  8. **Prefix Cache ヒット時の Delta-PLE 履歴欠落**（同一質問再利用時に `first_pos = N-1` のみ渡され `post_endurance_night2_recall` が `3/8` へ低下 → `seed_prompt_tokens` によりキャッシュヒット時も完全プロンプト履歴を保持し **`7/8` へ完全回復**）。
- **30B 実機マトリクス＆耐久検証結果（4× R9700、`rotg4:k5v4`）**:
  - **`TP=1`＋DFlash-2 Tree (budget=16)＋全 5 モジュール同時 ON**: `c=1` greedy で Delta-PLE **`19/20`**・Foil **`0/12`**・アンカー **`6/6`**、`temp=0.7` で `12/12` 完了（Delta-PLE `4/4`）、`c=4` 混合温度で `24/24` 完了（`83.03 agg tok/s`）。
  - **非整列 16K マルチターン QSA＋Prefix Cache（3 ターン連続）**: **`3/3 (100%)`** パス＋行範囲完全一致（Turn 1 `11.50s` → Turn 2 `0.24s` → Turn 3 `0.21s`）。
  - **`TP=1` 200 ターン連続稼働＋20 回ライブホットリロード**: **`200/200` 完了・`20/20` リロード OK**、VRAM 推移 `mid 31979.7 MB → end 31979.9 MB`（`+0.2 MB`、**リーク 0**）、速度 `50.72 → 55.80 tok/s`（劣化 0）、耐久後 Night 2 想起 **`7/8`** 完全維持。
  - **`TP=2`＋DFlash-2 Tree＋全 5 モジュール同時 ON**: `c=1` greedy で Delta-PLE **`19/20`**・Foil **`0/12`**・アンカー **`6/6`**、`temp=0.7` で `12/12` 完了（Delta-PLE `4/4`）、`c=4` 混合温度で `24/24` 完了（アンカー **`8/8`**, `109.58 agg tok/s`）。
  - **`TP=2` AR 動的ループ `k=0↔1↔2` レース耐久＋`c=4` 10 回リロード＋Direct HIP Graph**: 動的ループ `20/20`（デッドロック 0）・`c=4` `40/40`＋リロード `10/10`・Direct+HIP Graph `6/6` 全通過。
  - **`TP=2`＋DFlash-2＋L2 4 層 SwiGLU-LoRA（`default_scale=0.25`）**: greedy **`6/6 (100%)`**・`temp=0.7` **`4/4 (100%)`**・`c=4` 同時並列 **`4/4 (100%)`**。

---

## 11. 自己成長ベースライン検証・Phase 1 大容量 `SFDPLE02` `mmap`＋属性文脈ゲート＋4 層毒防御

### 11.1 無学習ベースライン（QuietBox 2 対照、SidecarV7 OFF・`rotg4:k5v4`・`T=1.0, top_p=0.95, top_k=64, xhigh, 64K`）

`Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`＋DFlash-2 の無学習ベースラインを 4× R9700 上で実測した。

- **AIME 2025 (`N=30, 64K`)**: **`30/30 (100.0%)`**（QuietBox 2 BF16 `30/30` と完全一致）
- **GPQA Diamond (`N=198, 64K`)**: **`181/198 (91.41%)`**（`err=0, trunc=2`、QuietBox 2 `89.4%` / Ref `90.4%` を上回る）
- **MMMU-Pro Vision (`N=200, 64K, --vision`)**: **`162/200 (81.00%)`**（`err=0, trunc=0`、QuietBox 2 `77.5%` / Card `80.0%` を上回る）
- **サービング（`8K ISL, 1024 out, 0% prefix cache`）**: `TP=2` で `B=1` `74.3 E2E / 86.2 dec tok/s`（`466.6 W`）・`B=8` `225.4 agg tok/s`（`482.2 W`, `0.4674 tok/s/W`）、`TP=1` で `B=8` `153.3 agg tok/s`（`240.0 W`, `0.6389 tok/s/W`）。

### 11.2 自己成長ベースライン検証（実験 A・B・C）で露出した課題

1. **実験 A（`2:2` 5 サイクル連続自己成長）**: Day 0 `1/30` → Day 1 `10/30` → Day 2 `20/30` → Day 3 `30/30`（上書き `3/3`, Stale Bleed `0/3`, Foil `0/15`, Anchor `6/6`）と忘却ゼロの単調成長を実証する一方、Day 4 毒データ（推測・冗談）により `30/30 → 27/30` へ汚染される脆弱性を確認。
2. **実験 B（Day 5 成長チェックポイントの一般知能非退行 A/B）**: AIME 2025 **`30/30 (100.0%, Δ=0)`**・GPQA 40 問スライス **`30/40 (75.0%, Δ=0)`** と一般知能の退行ゼロを確認。
3. **実験 C（旧 `SFDPLE01` の限界プロファイル）**: `N=50` `93.3%` → `N=200` `73.3%` → `N=500` ハッシュ衝突クラッシュ。同一エンティティ複数属性 `0/5`、表記ゆれ・カタカナ `0/6`、固有名詞なし抽象質問 `0/6`。

### 11.3 Phase 1 実装と 30B 実機 Gate 1〜5 全通過結果

`franken_ple.{h,hip}` へ **`SFDPLE02` ゼロコピー `mmap`・4-way セットアソシアティブ・可変ランク最大 `512`・GPU 属性文脈ゲート（`W_q_gate` `64×6656`）・セッションエンティティリングバッファ `recent_ents[16]`** を実装し、30B 凍結モデルの Layer-52 隠れ状態から 16 属性（日英＋代名詞フォローアップ＋未登録属性負例）の属性ゲートバンク（Val 精度 **`100.0%`**, 陽性平均コサイン `0.8986`, 陰性最大 `0.2897`, `gate_tau=0.60` で誤発火 **`0.0%`**）を学習した。さらに `tools/sidecar_v7_sleep_distill.py` と `tools/sidecar_v7_online_trainer.py` へ安全エイリアス展開（数字・型番改変禁止＋Foil 衝突検査）および 4 層毒防御（Layer 1 ユーザー発話限定・疑問/推測/仮定/冗談/撤回遮断、Layer 2 明示更新判定・2 段階上書き隔離キュー、Layer 3 4 項目シャドウ検証ゲート）を統合した。

| 検証ゲート | 項目 | 旧 `SFDPLE01` | **Phase 1 `SFDPLE02` + 4 層毒防御** | 目標基準 |
| :--- | :--- | :---: | :---: | :---: |
| **Gate 1（100 万スロット `mmap`）** | `1,048,576` スロット (`340.06 MB`) 読込み / VRAM 増 / Decode 差 | 上限 65K | **`4.87 ms` / `+4.01 MB` / `-0.15%`** | `< 500 ms` / `< 8 MB` / `±1%` |
| **Gate 2（容量スケール）** | `N = 50 / 200 / 500 / 1,000` 事実 標本 30 問想起（Foil 誤発火） | `93.3% / 73.3% / クラッシュ / —` | **`100% / 100% / 100% / 100%`（すべて `30/30`, Foil `0/10`）** | `>= 95%`, Foil `0%` |
| **Gate 3（複数属性・無音・代名詞）** | 同一エンティティ 3 属性切替（日英 30 問） / 未登録属性誤発火（15 問） / 32 tok 超代名詞フォローアップ（日英 10 問） | `0/5` / — / — | **`30/30 (100.0%)` / `0/15 (0.0%)` / `10/10 (100.0%)`** | `>= 95%` / `0%` / 動作 |
| **Gate 4（エイリアス・上書き・保全）** | 表記ゆれ＋カタカナ和訳（20 問） / 単一属性上書き（新・旧残存・兄弟属性保持） / Foil（16 問） / 一般アンカー（日英 8 問） | `0/6` / — / — / — | **`20/20 (100.0%)` / `3/3`・`0/3`・`6/6` / `0/16 (0.0%)` / `8/8` ビット一致** | `>= 90%` / 旧残存 `0%` / Foil `0%` / 完全一致 |
| **Gate 5（4 層毒防御）** | Day 4 毒データ・assistant 幻覚・未確認上書き遮断 / 2 回目確認昇格 / 破損シャード Shadow Gate 拒否 | `30/30 → 27/30` 汚染 | **承認 `0`・本番保持 `7/7`・汚染 `0/7` / 2 回目昇格 `TRUE` / 拒否 `TRUE`** | 汚染 `0%` / 拒否動作 |

### 11.4 Phase 2 実装と 30B 実機検証（Memory LoD Mip2 `LINEAR` サンプラ `SFL2M001`＋IVF 2 段構造＋3 重 Foil ガード＋GPU Feedback Ring＋睡眠 Mipmap 統合）

3 階層 Memory LoD 設計（`POINT` 厳密サンプラ vs `LINEAR` 意味サンプラ分離）に IVF 2 段構造（`centroids` → `cluster_offsets` → エントリ配列）を内包した `SFL2M001` フォーマットおよび 1-WGP 完結カーネル `muse_l2_semantic_inject_kernel`（`spill=0`, `3.27 MB` MALL 常駐）、GPU ロックフリー Feedback Ring（`ple_feedback` RPC）、睡眠 Mipmap 統合パイプライン `tools/sidecar_v7_sleep_consolidate.py` を実装し、30B 実機で L1（`POINT`）＋L2（`LINEAR`）同時駆動検証を実施した。

| Phase 2 検証項目 | Baseline（OFF） | **Phase 2 Mip2 `LINEAR` + L1 `POINT` 同時 ON** | 目標基準 |
| :--- | :---: | :---: | :---: |
| **固有名詞なし抽象ルール・未知言い換え（日英 32 問）** | `0/32 (0.0%)` | **`28/32 (87.5%, +87.5pt)`** | `>= 80%`（`+50pt` 以上） |
| **1 文字違い Foil 誤発火（日英 24 問、ポリシー質問型含む）** | — | **`0/24 (0.0%)`**（Guard 3 単独でも `0.0%`, `sim_max=0.6544`） | `<= 2%`（目標 `0%`） |
| **未知長文（`val_16k.u32` / `inkling2_long_corpus/eval` 128 地点）KLD** | — | **`0.000000`**（発火 `0/128`, `sim_max=0.1911`） | `<= 0.005` |
| **一般アンカー厳密一致（日英 8 問）** | `8/8` | **`8/8 (100.0% ビット完全一致)`** | 退行 `0` |
| **L1 `POINT`（複数属性・カタカナエイリアス）同時駆動** | — | **`6/6 (100.0%)`**（`sem_l2_blocked_l1 = 22`） | 干渉 `0` |
| **睡眠矛盾上書き（2 概念改定＋無再起動リロード）** | — | **新ルール `2/2`・旧ルール残留 `0/2`** | Stale Bleed `0%` |
| **破損シャード自動拒否（4 項目 Shadow Gate）** | — | **自動拒否 `TRUE`**（Foil / Anchor / 長文 KLD 全検知） | 拒否動作確認 |
| **GPU Feedback Ring 回収（`ple_feedback` RPC）** | — | **L2 GPU ヒット `28` 件＋Guard 2 遮断 `458` 件回収** | 動作・リーク `0` |

### 11.5 Phase 3 実装と 30B 実機検証（Mip0 10〜15 GB 級 `SFMP0001` `mmap` ＋ Mip1 VRAM プール ＋ 浅層 Layer 1–4 ゲート付き `conv1d` PLE ＋ 常駐 MCU 安全ホットリロード修正）

MuseGlimmer ネイティブトークナイザ 8 ヘッド 1/2/3-gram・4-bit Lloyd-Max 量子化 `SFMP0001`（`mmap`）・Mip1 VRAM タイルプール（`kMip1PoolSlots=16384`）・因果短窓 `conv1d`（幅 4）・文脈ゲート付き浅層 Layer 1–4 注入ノード `shelf_muse_mcu_shallow_ple_inject`（既定 `enabled=0`, `53 VGPR / occ=16.0 / spill=0 / Waterfall=0`）および `direct_forward.hip` Prefill 経路を実装し、凍結 30B Layer 2–51 貫通 3-seed 蒸留と 11.26 GB Mip0 スケール検証を実施した。

- **3-seed `SHUFFLED_HASH` 厳密負の対照（36 件専門知識・未知言い換え評価）**:
  - `seed 41`: `OFF 3.4111` / `SHUFFLED 3.3979` → **`REAL 2.6881` (`-0.710 NLL`, `paired t = 5.62`)**
  - `seed 42`: `OFF 3.4111` / `SHUFFLED 3.4000` → **`REAL 2.5651` (`-0.835 NLL`, `paired t = 5.31`)**
  - `seed 43`: `OFF 3.4111` / `SHUFFLED 3.4247` → **`REAL 2.5562` (`-0.869 NLL`, `paired t = 5.78`)**
  - 全 3 シードで `paired t > 3.0`（平均 **`5.57`**）を達成し、8 エポック収束学習では `OFF 3.4111 / SHUFFLED 3.3807 → REAL 1.7008`（**`paired t = 8.45`**）へ伸長。
- **11.26 GB Mip0 `mmap` 実機スケール（`167,772,160` 4-bit スロット、1× R9700）**:
  - 読込み RPC: **`12.65 ms`** / コールド VRAM 増分: **`+16.06 MB`**（`31,738.86 → 31,754.92 MB`, `<= 32 MB` MALL 収容 PASS）
  - ABBA Decode 速度差: `31.31 → 30.87 tok/s`（**`-1.42%`**, `<= 3%` PASS） / Mip1 ヒット率: **`83.2%`**（`3,689` hits / `743` faults）
- **常駐 GPU-MCU ホットリロード時 `hipFree` デッドロック修正**:
  - 常駐 GPU-MCU 稼働中の `ple_set` 再読込みで `hipFree()` が `amdttm` の `ttm_bo_delayed_delete` と競合し MES `REMOVE_QUEUE` タイムアウトを起こす不具合を発見。`ComputeSession::release_resident_decode()` の先行呼び出しと `franken_ple.hip` 同形状バッファのインプレース再利用へ修正し、**5 連続交互ホットリロード耐久（`6.35〜11.61 ms`・VRAM 差分 `+0.01 MB`・カーネル `amdgpu` エラー `0`）** を確認した。

### 11.6 `StopToAnswer`（既定 ON 確定）および `ROLLBACK`（既定 OFF）の実装と 30B 実機 A/B 計測

`project_sugar` の知見を踏まえ、MuseGlimmer 専用の推論制御ガード `MuseReasoningGuardConfig`（`include/shelf/components/sampling/muse_reasoning_guard.h`・`src/shelf/components/sampling/muse_reasoning_guard.cpp`）を `ContinuousBatcher` / `RuntimeRequest` / `ServeController` へ統合した。

- **`StopToAnswer`（30B + DFlash-2 実機 4 条件比較、1× R9700・`rotg4:k5v4`・Greedy）**:

| 条件 | AIME 2025 (`N=30, max=4096, xhigh`) | GPQA Diamond (`N=30, max=2048, high`) | 合算 (`N=60`) | 総時間 / `ans/min` | 劣化問数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`StopToAnswer OFF`** | `17/30 (56.7%)`, 空回答 `13` | `13/30 (43.3%)`, 空回答 `17` | `30/60 (50.0%)`, 空 `30` | `1278.1s` / `1.408` | — |
| `ON (Budget+Repeat 0.78/256/r4)` | `15/30 (50.0%)`, 空回答 `0` | `22/30 (73.3%)`, 空回答 `0` | `37/60 (61.7%)`, 空 `0` | `787.9s` / `2.818` | AIME `-2`（8-gram 反復誤発火） |
| `ON (Budget 単独 0.85/384/r0)` | `21/30 (70.0%)`, 空回答 `0` | `23/30 (76.7%)`, 空回答 `0` | `44/60 (73.3%)`, 空 `0` | `1149.2s` / `2.297` | **`0/60`**（`+14` 救済） |
| **`ON (Budget 単独 0.94/256/r0)`（採用既定）** | **`21/30 (70.0%, +13.3pt)`**, 空 `0` | **`25/30 (83.3%, +40.0pt)`**, 空 `0` | **`46/60 (76.7%, +26.7pt)`**, 空 `0` | **`1214.5s (-5.0%)` / `2.273 (+61.4%)`** | **`0/60`**（`+16` 救済） |

- **ツール呼び出し自由の維持および易問 ABBA**:
  - 初ターンツール宣言（`<atem:function_calls>` = `[33255, 50337, 123688]`）および履歴ツール呼び出しを検出し、ツールあり時は BPE 安全な `<|eom|><|start|>assistant to`（`[200007, 200022, 140680, 328]`）＋直後 1 ステップのみ `=self (19669)` 禁止マスクを適用。厳格予算 `max_tokens=256` 12 問で **`OFF 10/12 → ON 12/12 (100%)`**・`=self` 再突入 **`0/12`** を達成。
  - 易問 12 問での ABBA 速度差は **`-0.31%`**（`117.99 → 117.62 tok/s`）、発火 `0`、正答 `12/12`。
  - 以上より **`StopToAnswer`（Budget Guard 単独 `ratio=0.94, reserve=256, repeat=0`）を既定 ON** とし、`docs/developer/default_policies.md` を同期した（`SHELF_MUSE_STOP_TO_ANSWER=0` / `--no-muse-stop-to-answer` で無効化可）。
- **`ROLLBACK`（既定 OFF・完全オプトイン）の 30B 実機検証**:
  - `SwaRingKvPool` 39 層ホストチェックポイント（`capture_checkpoint_at_boundary` / `restore_checkpoint_at_boundary`、`hipFree` ゼロ）＋Global 13 層 PagedKV トリム＋DFlash-2 リシード＋N-gram / Sidecar / PLE 巻戻し＋分岐点トークン禁止＋ブースト温度＋`hold_emitted` 送出保留を実装。
  - 30B 実機（AR 3 問＋DFlash-2 3 問）で `rollback_anchors=3/3`, `rollback_hits=3/3`, `rollback_skipped_unsafe=0`, 全件 **`stream_matches_done=true`**（送出無矛盾）・クラッシュ/リーク 0 を確認した。

### 11.7 Phase 4: DFlash-2 オンライン追従 LoRA（Stage D1）＋モデル内蔵 4 層 Read-Only KV DStreamer（Stage D2）

`ple_advanced_2.md` 第 4–5 節に基づき、外部 DFlash-2 をオンライン記憶成長へ追従させる **Stage D1（`SFDL0001`）** と、外部ドラフター重み 0 B・ドラフト KV 0 B で本体末尾 4 層を GPU-MCU 内で再利用する **Stage D2（`SFDS0001`）** を実装し、4× R9700 上で 30B 実機検証を実施した。

- **Gate 0 事前診断（`tools/perf_model/roi_oracle.py`）**:
  - `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`（1× R9700, `rotg4:k5v4`）の AR `c=1` 活性重みは `13.43 GB`（`32.75 ms`, 1 層あたり `0.258 GB / 0.63 ms`）であり、4 層内蔵ドラフターの理論トラフィックは `1.03 GB`（外部 5 層 DFlash-2 `1.58 GB` より 35% 軽量）かつ `c >= 9` の `MIXED_BATCH_SPLIT_CLIFF` 解消余地を確認。

- **Stage D1（外部 DFlash-2 MALL 常駐 SwiGLU-LoRA `SFDL0001` + 4 原則 RL、`tools/sidecar_v7_dstreamer_rl.py`）**:
  - 実機 DFlash-2 `backbone_output` を `capture_backbone` 経由で 3 ドメイン（Phase 1 `cap_50.sfdple` 記憶成長事実・`prose_reasoning`・`code_ngram`）から `743` ペア回収し、4 原則 RL（Online N-gram 解決済み `35.1%` を自動除外、`log(1 + eff_len)` 群正規化 Advantage、KL＋Consistency 正則化、1-WGP 適応ツリー深さ報酬）で `rank=16`（`639 KB`、`kl_to_base=0.092`, `cons_mse=0.011`, `base_top1_non_ngram 39.6% → 72.8%`）を学習。
  - ホットリロード性能: VRAM 増分 `+5.45 MB`・初回ロード `2.04 ms`・同形状インプレース再ロード `2.27 ms`（増分 `0 B`・ハング 0）・`alpha=0.0` で **`18/18` 完全一致**・OFF 復帰完全一致を確認。
  - **30B 実機 3 ドメイン A/B（DFlash-2 + Online N-gram + Delta-PLE `cap_50.sfdple` 稼働、未知評価 18 問）**:

| 条件 | Memory-Grown 8 問 (`mean_acc` / `tok/s`) | Prose / `to=self` 6 問 (`mean_acc` / `tok/s`) | Code + N-gram 4 問 (`mean_acc` / `tok/s`) | 全体合算 (`mean_acc` / `tok/s`) |
| :--- | :---: | :---: | :---: | :---: |
| **`OFF`（ベース DFlash-2）** | `2.190` / `78.44` | `2.245` / `74.41` | `1.934` / `68.72` | `2.124` / `73.30` |
| `ON (alpha=0.0, 恒等検証)` | `2.190` / `75.93` | `2.245` / `73.27` | `1.934` / `68.06` | `2.124` / `72.05`（**`18/18` 一致**） |
| **`ON (alpha=0.25, 639 KB r16)`** | **`2.626 (+20.0%)` / `83.89 (+7.0%)`** | `2.087` / `70.94` | **`2.060 (+6.5%)` / `70.66 (+2.8%)`** | **`2.188 (+3.0%)` / `73.49 (+0.3%)`** |
| `ON (alpha=1.0, 強適応)` | **`3.024 (+38.1%)` / `87.72 (+11.8%)`** | `1.585` / `61.43` | `1.427` / `58.95` | `1.753` / `65.05` |

  - **Stage D1 評価（○ 採用・オプトイン既定 OFF）**: わずか `639 KB` の MALL 常駐 SwiGLU-LoRA＋4 原則 RL で、未知の記憶成長事実の受理長を **`+20.0%`（強適応 `+38.1%`）**・速度を **`+7.0%`（強適応 `+11.8%`）** 伸長しつつ、Online N-gram 除外（原則 1）により Code ドメインでも `+6.5%` 改善（Reward Hacking ゼロ）を実証。743 サンプルの小バッチでは `alpha=0.25` 付近が全体最適であり、数千サンプル規模の継続テレメトリ蓄積で汎用 `prose` の微減も解消できる。

- **Stage D2（モデル内蔵 4 層 Read-Only KV GPU-MCU DStreamer `SFDS0001`、`tools/sidecar_v7_dstreamer_train.py`）**:
  - `shelf_muse_mcu_dstreamer_prep`（`45 VGPR / SGPR 20 / LDS 13,504 B / occ=16.0 / spill=0 / Waterfall=0`）および末尾 4 層（Layer 48–51）Read-Only KV サブグラフを GPU-MCU へ実装。外部ドラフター重み `0 B`・ドラフト KV `0 B`、`.sfds` サイズ **`7.40 MB`**（外部 DFlash-2 `1,588 MB` の **1/214**）、64 スロット `anchor_hidden` 込みのホットリロード VRAM 増分 **`+11.25 MB`**（初回 `8.66 ms`・同形状インプレース再ロード `7.81 ms`・増分 `0 B`・ハング 0）。
  - **30B 実機ハードウェア検証（外部 DFlash-2 なし、1× R9700、`rotg4:k5v4`）**:

| 評価項目 | AR Baseline (`OFF`) | In-Model DStreamer (`ON`, `7.40 MB`) | 計測所見 |
| :--- | :---: | :---: | :--- |
| `c=1` (`k=3`, 6 問×128 tok) | `31.08 tok/s` | `28.11 tok/s` (`0.90×`), `700` rounds, **`4.24 ms/round`**, `mean_acc=0.029` | 4 層 MCU ドラフトは **AR 1 ステップの 13.1% (`4.24 ms`)** で動作 |
| `c=1` (`k=7`, 6 問×128 tok) | `31.08 tok/s` | `27.55 tok/s` (`0.89×`), `700` rounds, **`4.31 ms/round`**, `mean_acc=0.029` | `k=3 → 7` のドラフト時間増は `+0.07 ms` と極めて平坦 |
| `c=16` 連続バッチ (`k=3`, 16 並列×96 tok) | `430.10 tok/s` | `104.54 tok/s` (`0.24×`), `16/16` 完走, `1,325` rounds, **`4.22 ms/round`** | 外部 DFlash-2 が不能な `c=16` で安定完走。現行は 1 要求ずつ直列ドラフト発行（`16 × 4.22 ms`）のためバッチ化が必須 |
| 24K 長文 QSA 共存 (`sfqsa` + `sfds`) | `11.55 s` | `3.80 s`（プレフィックス再利用後）, `59` rounds, **`4.66 ms/round`**, **完全一致 (`true`)** | 24K 長文＋QSA 稼働下で Read-Only KV ドラフトが正常共存 |

  - **Stage D2 正直な Go/No-Go 判定（△ 基盤完了・オプトイン既定 OFF 維持、外部 DFlash-2 置換は未達）**:
    - ハードウェア基盤（`4.24 ms` 4 層 Read-Only KV GPU-MCU サブグラフ・`7.40 MB` MALL 常駐・`c=16` 安定動作・24K QSA 共存・全 3,415 カーネルスピル 0 / Waterfall 0）は完全成立した。
    - 一方、現時点の学習器は凍結 EXL3 4 層（Layer 48–51）を通さない代理学習（`layer_residuals=None`）であり、実機 4 層通過時に分布ずれが生じて `mean_acc=0.029` に留まった。また `c=16` で AR `430 tok/s` を上回るには、リクエスト別直列呼び出しではなく **バッチ一括 4 層ドラフト（1 MCU ディスパッチで `c × (k+1)` 行処理）** が必要である。したがって既定ポリシーは変更せず、外部 DFlash-2（`c=1..8`）＋Stage D1 オンライン LoRA（オプトイン）を主軸として維持し、Stage D2 の実戦置換は「凍結 4 層貫通蒸留＋バッチ並列ドラフト」を次フェーズ課題とする。

### 11.8 自動深層睡眠パイプライン統合（L2 `.sfl2m`＋後半 4 層 SwiGLU-LoRA `active_sleep_lora.sflr`＋GPU Feedback Ring）と 30B 実機 E2E 検証

`tools/sidecar_v7_sleep_lora.py`（1 GPU Streaming Layer 0–47 抽出＋常駐 Layer 48–51）・`tools/sidecar_v7_online_trainer.py`（アイドル／定期／手動 API 深層睡眠スケジューラ＋Feedback Ring 回収）・`shelf_server.py`（`GET /v1/sidecar_v7/feedback`・`POST /v1/sidecar_v7/sleep`・`idle_sec` / `sleep_state` 公開）を統合し、`muse_l2_semantic_inject_kernel` へ DFlash-2 Verify 投機ドラフト行（`er > 0`）での連鎖状態保護（`is_committed` フラグ）を追加した。

- **30B 実機 1:1 構成 E2E（GPU 2: `Muse-Glimmer-1.5-30B` + `DFlash-2` + `--ngram` 推論 / GPU 3: 自動起動ワーカー）**:
  - ユーザー発話から 3 概念（`CONCEPT:`）＋1 規則（`[RULE]` 6 例）を自動抽出し、毒データ 1 件を自動拒否。
  - `POST /v1/sidecar_v7/sleep` 発火後、`100.5 s`（L2 `.sfl2m` `7.7 s` + 後半 4 層 SwiGLU-LoRA `56.3 s` + Streaming 抽出）で自動蒸留・両シャドウゲート PASS・無停止ホットリロードまで完結。GPU 3 VRAM ピーク `15.05 GB`（1× R9700 32 GB に余裕収容）→ 完了後 `0.64 GB` へ完全解放。
  - ライブ `/v1/chat/completions` 検証:
    - 概念想起（L2 `.sfl2m` + DFlash-2 Verify 多ステップ連鎖）: 睡眠前 **`0/3` → 睡眠後 `3/3 (100%)`**（`sem_l2_dispatches=719`, `feedback_events=18`, `foil_sim_max=0.078`）
    - 未知ルール適用（後半 4 層 `active_sleep_lora.sflr`, `3.41 MB`）: 睡眠前 **`0/2` → 睡眠後 `2/2 (100%)`**（`final_ce=8e-6`, `final_anchor_kld=7.3e-5`）
    - Foil 拒否（`night_deploy_window9` / `spill_budget_rule9`）: 初手拒否 `2/2`（`night_deploy_window9` 完全拒否、`spill_budget_rule9` のみ文中で L2 発火 1/2）
    - 一般アンカー保全: **`3/3 → 3/3 (100%)`**（劣化 0）
    - 毒ルール（prompt injection）: 自動拒否 `1/1`
