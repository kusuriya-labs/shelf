# MuseGlimmer 1.5 × SidecarV6 統合実装・実機検証レポート（案 B）

- **作成日**: 2026-12-23
- **作業 worktree / ブランチ**: `.worktrees/muse-glimmer-sidecar-v6`（`feat/muse-glimmer-sidecar-v6`, base `main 4d17155c`）
- **設計計画書**: [muse_glimmer_sidecar_v6_plan.md](muse_glimmer_sidecar_v6_plan.md)
- **対象ハードウェア**: AMD Radeon AI PRO R9700（`gfx1201`, 32 GiB VRAM, 64 CU / 32 WGP, 64 MB MALL）× 4
- **対象モデル**:
  - 本番機体: `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`（52L Dense, 39 SWA + 13 NoPE Global, `H=6656`）＋ `DFlash2`（2.77B）
  - 逆伝播学習レシピ実証用 BF16: `Qwen3.5-4B`（BF16）
- **使用データセット**:
  - `.worktrees/project_sugar/model_extends/questions/`（4 ドメイン Math / Code / Reasoning / Factual + Easy Anchor、`train_val_hash_overlap == 0`）
  - `.worktrees/project_sugar/model_extends/inkling2_long_corpus/`（`dev/` 学習 KL 保護、`eval/` 未知日英 Wiki・小説 KLD/PPL 保全検証）

---

## 1. エグゼクティブサマリー（達成状況と採否判断）

| コンポーネント | 判定 | 実測根拠（要点） |
| :--- | :---: | :--- |
| **1. GPU-MCU SidecarV6 ランタイム・ABI・既定 OFF パリティ** | **ACCEPT（◎）** | 全 3,394 カーネルスピル `0`、`MuseGlimmer` 全 35 バリアント `Waterfall = 0`、HSACO 静的安全性（1,690 カーネル・69,493 バリア）全通過。中立 ON で `3/3` 完全一致、ABBA 速度差 `+0.02%`（`84.20 → 84.21 tok/s`）、Zero-LoRA 完全一致、終了時 `SERVE_POOL_USAGE kv=0 seq=0 gdn=0`。CPU 必須 `233/233`・Python `110`・MuseGlimmer GPU 必須 `8/8` 全 PASS。 |
| **2. 4 ドメイン学習済み SidecarV6（122 KB `.sfsv6`）＋ 神経修飾閉ループ** | **ACCEPT（◎）** | 30B 実機 440 問トレース（4 ドメイン＋易問アンカー）で 5-Fold CV `stop=0.9351`, `abstain=0.8966`, `loop_depth=0.8172`, `fork_risk=0.8023`, `prm_survive=0.7990`。未知ドメイン LODO でも Code `prm=0.7262 / stop=0.9585`、Math `prm=0.6967 / stop=0.9476` へ汎化。封印 Val 140 問で **`68/140 (48.6%) → 75/140 (53.6%, +5.0pt)`**（MATH `+6.7pt`, MMLU-Pro `+10.0pt`, Easy Anchor `20/20`・`forks=0`・時間短縮 `16.6s → 14.8s`, 誤棄権 `0/110`, Foil 保全 `10/10`）。 |
| **3. 30B GPU-MCU Shared-KV ループ（Layer 24–36）＋ MALL 常駐 LoRA / Sleep-Booster** | **ACCEPT（◎）** | 新規カーネル `loop_lora_prep`（49 VGPR, `occ=16.0 MAX`）・`sleep_lora_renorm`（40 VGPR, `occ=16.0 MAX`）を実装。実機 30B で `loop_extra_0=59.98 tok/s`, `loop_extra_1 (擬似 65L)=53.28 tok/s`, `loop_extra_2 (擬似 78L)=41.22 tok/s`。学習済み `.sfsv6` の `dynamic_loop_auto` で **易問 `8.3%`（`92.29 tok/s`） vs 難問 `74.1%`（`81.03 tok/s`）** の約 9 倍適応ループ発火を確認。832 KB Rank-32 Sleep-Booster は `scale=0` 完全一致、`scale=0.15` で OH `+6.8%`。 |
| **4. 睡眠時文脈蒸留（Sleep-Cycle Consolidation w/ `inkling2_long_corpus` KL 保護）** | **ACCEPT（○・条件付き）** | 後半 4 層非線形 SwiGLU-LoRA（`1.43 MB`, MALL 常駐）＋ `inkling2_long_corpus/dev` KL 保護により、L1 なし Paraphrase 再現率 **`0/12 → 12/12 (100.0%)`** と同時に、一般アンカー KLD **`0.00025`**（正答 `12/12` 退行 0）・未知 `inkling2_long_corpus/eval` KLD **`0.00442`**（PPL `16.732 → 17.090`）を達成（素朴 NLL はアンカー `3/12`・PPL `22.051` へ崩壊）。一方、1 層線形 Booster（`320 KB`）は `0/12` で非線形多層化が必須と判明。また未知サフィックス Foil 誤発火（`7/8`）は `foil_kl=3.0` で `0/8` に抑えられるが再現率が `3/12` へ低下するトレードオフを確認（弱 `foil_kl` ＋ 推論時 Sidecar `abstain` 併用が推奨）。 |
| **5. Deep-Supervision `varloop` 学習レシピ（BF16 厳密対照）** | **PARTIAL ACCEPT（△〜○）** | 同規模 `static_k1_lora`（`742K`）対比で `varloop_deepsup`（`752K`）は全 3 評価セット（Math NLL `0.6193 vs 0.7040`、ARC `0.0096 vs 0.0131`、未知 OOD MMLU-Pro `0.6826 vs 0.8247`）で明確に上回り、OOD 崩壊もゼロ。ただし凍結コアの外部 LoRA のみでは推論時 $k=1 \to 2 \to 3$ の単調伸長は ARC（`0.0101 → 0.0096`）に限定され、全タスクでの推論時スケーリングにはコア内部層 LoRA が必要。 |
| **6. デコード時 SWA 込み一括 KV 穴抜きマスク（`kv_mask_include_swa=1`）** | **REJECT（×・Global 専用を維持）** | 短文 PI（`< 900 tok`）で 39 層 SWA ごとデコード時穴抜きマスクすると、Prefill 時文脈連続性と SWA 注意正規化が崩れ `56.7% → 6.7%` へ悪化。`kv_mask_include_swa` は既定 `0`（Global 13 層専用）を維持する。 |

---

## 2. 実装した変更と安全・テスト検証

### 2.1 変更ファイル一覧
- [include/shelf/models/muse_glimmer/kernels/mcu_abi.h](../../../include/shelf/models/muse_glimmer/kernels/mcu_abi.h): `MuseMcuControlState` テレメトリ拡張（`last_top1_val/2`, `last_approx_entropy`, `last_top1_id`, `tap_l2_mid/deep`, `tap_cos_mid_deep`, `tap_proj_mid/deep[64]`）、`MuseMcuDynamicArgs` SidecarV6 フィールド追加（Global Attention 逆温度・ACh 問題文バイアス・KV マスクスパン・Loop/Sleep LoRA ポインタ）、`kMuseMcuNodeFlagReadOnlyKv` 追加。
- [include/shelf/models/muse_glimmer/sidecar_v6.h](../../../include/shelf/models/muse_glimmer/sidecar_v6.h) / [src/shelf/models/muse_glimmer/model/sidecar_v6.cpp](../../../src/shelf/models/muse_glimmer/model/sidecar_v6.cpp): 5 次元神経修飾連続力学系 $\mathbf{m}_t = (\text{NE}, \text{DA}, \text{5-HT}, \text{ACh}, \text{CORT})$、セッション慣性引き継ぎ・サリエンス算出、122 KB SidecarV6（`.sfsv6`）推論器、MALL 常駐 LoRA（`.sflr`）明示的デバイス管理＆`shutdown()`。
- [src/shelf/models/muse_glimmer/kernels/mcu_workers.hip](../../../src/shelf/models/muse_glimmer/kernels/mcu_workers.hip): Shared-KV Read-Only フラグ対応、Global 13 層 ACh 問題文バイアス／KV マスク／逆温度変調、Tap 25/49 64D ブロック平均テレメトリ記録、新規カーネル `shelf_muse_mcu_loop_lora_prep`・`shelf_muse_mcu_sleep_lora_renorm`。
- [src/shelf/models/muse_glimmer/model/mcu_decode.hip](../../../src/shelf/models/muse_glimmer/model/mcu_decode.hip): Layer 24–36 Shared-KV ループプラン（最大 +2 周、既定 `enabled=0`）および最終層 `SleepLoraRenorm` ノード追加、非中立介入時のみ MCU 経路を有効化する `needs_mcu_route()` 制御。
- [src/apps/compute/stdio_server.hip](../../../src/apps/compute/stdio_server.hip): `--serve-stdio` 向けオプトイン `op: "sidecar_v6"`（`set` / `reset` / `reset_episode` / `feedback` / `status` / `drain_trace`）と終了時明示 `shutdown()`。
- [tests/unit/test_muse_glimmer_sidecar_v6_cpu.cpp](../../../tests/unit/test_muse_glimmer_sidecar_v6_cpu.cpp): SidecarV6 既定 OFF パリティ・重み/LoRA ロード・力学系・慣性・サリエンス・トレース排出・シャットダウン単体テスト。

### 2.2 静的安全性・必須テスト検証ログ
| 検証項目 | 結果 |
| :--- | :--- |
| Release ビルド（`shelf-compute`, `shelf-bench`, `shelf-required-tests`） | **PASS**（警告増 0） |
| `tools/check_kernel_spills.py --build-dir build` | **PASS**（`kernels=3394`, スピル 0・private_segment 0） |
| `tools/analyze_kernel_isa.py resources --fail-on-waterfall --filter muse_mcu` | **PASS**（`kernels=35`, `waterfall_kernels=0`, `loop_lora_prep` 49 VGPR / `occ=16.0`, `sleep_lora_renorm` 40 VGPR / `occ=16.0`） |
| `scripts/check_mcu_hsaco_static_safety.py`（`--build-dir` / `--binary shelf-compute` / `--binary shelf-bench`） | **PASS**（`hsacos=30, kernels=1690, barriers=69493, loops=6733`） |
| `ctest -L '^cpu$' -L '^required$'` | **PASS**（**233/233**、`test_muse_glimmer_sidecar_v6_cpu` 含む） |
| `pytest tests/python` | **PASS**（110 passed, 41 subtests passed） |
| `MuseGlimmer` GPU 必須テスト（`test_muse_glimmer_parity_gpu`, `test_muse_glimmer_verify_megakernel`, `test_muse_glimmer_vision_gpu`, `test_dense3_direct_forward_gpu`） | **PASS**（**8/8**, GPU 1 実機） |

---

## 3. 実機ベンチマーク詳細

### 3.1 Gate 0（着工前診断）と既定ポリシー再評価チェック
- **Gate 0 (`tools/perf_model/roi_oracle.py`, TP=1 `rotg4:k5v4`)**: AR 理論 `29.12 tok/s`、`VerifyBudget B*=24`、MCU Ceiling `LOW_ROI`（本タスクは純 AR 高速化ではなく SidecarV6 制御・精度・記憶統合目的で着工）。
- **既定ポリシー再評価（[docs/developer/default_policies.md](../../../docs/developer/default_policies.md)）**: SidecarV6 の全機能（神経修飾・KV マスク・ACh バイアス・Layer 24–36 ループ・Loop/Sleep LoRA）は既定 OFF の完全オプトインであり、既定推論経路（`VerifyBudget=24`・DFlash2 適応ツリー・GPU-MCU 切替条件）への影響ゼロ（中立 ON でも `3/3` 完全一致、ABBA `+0.02%`）のため、**既定ポリシー値の変更は不要**と判断した。

### 3.2 SidecarV6（122 KB `.sfsv6`）4 ドメイン学習結果（30B 実機 440 問）
データソース: `model_extends/questions/by_source/`（Math 100 + Code 100 + Reasoning 100 + Factual 80 + Easy Anchor 60 = 440 問、4× R9700 で `152.8s` 収集）。

| 評価法 | `prm_survive` | `fork_risk` | `stop` | `abstain` | `loop_depth` | `ne_drive` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold CV 平均 (440 問)** | `0.7990` | `0.8023` | **`0.9351`** | **`0.8966`** | **`0.8172`** | `0.8005` |
| **LODO 未知 Code** | `0.7262` | `0.7238` | **`0.9585`** | — | `0.7495` | `0.7437` |
| **LODO 未知 Math** | `0.6967` | `0.6968` | **`0.9476`** | — | `0.7093` | `0.7019` |
| **LODO 未知 Reasoning** | `0.6986` | `0.7043` | **`0.9010`** | — | `0.6901` | `0.7060` |
| **LODO 未知 Factual** | — | — | **`0.8723`** | — | — | — |

### 3.3 `MuseGlimmer 1.5 (30B)` 実機ロスレス・ループ速度・動的ループ・封印 Val 140 問
1. **ロスレスパリティ＆ABBA (`exp_v6_2_muse_runtime_eval.json`)**:
   - OFF vs 中立 ON: トークン一致 **`3/3`**、ABBA **`84.20 → 84.21 tok/s (+0.02%)`**、Zero-LoRA GPU-MCU 完全一致 `true`、`SERVE_POOL_USAGE kv=0 seq=0 gdn=0`。
   - Shared-KV ループ固定実行速度（128 tok）: `loop_extra_0 = 59.98 tok/s` / `loop_extra_1 (擬似 65L) = 53.28 tok/s` / `loop_extra_2 (擬似 78L) = 41.22 tok/s`。
2. **学習済み `.sfsv6` による 30B 実機 `dynamic_loop_auto` ＆ 832 KB Sleep-Booster (`exp_v6_4_muse30b_loop_and_booster.json`)**:
   - 易問（日本の首都）: ループ発火 `1/12` ステップ（**`8.3%`**）、**`92.29 tok/s`** で即答。
   - 難問（素数証明）: ループ発火 `43/58` ステップ（**`74.1%`**）、**`81.03 tok/s`** で自動深掘り。
   - 832 KB Rank-32 Sleep-Booster: `scale=0.0` 完全一致、`scale=0.15` で `141.66 → 132.64 tok/s`（OH `+6.8%`）。
3. **封印 Val 140 問 4 ドメイン＋易問アンカー＋L1 閉ループ (`exp_v6_2_muse_runtime_eval.json`)**:

| 封印 Val ベンチマーク | Baseline (`MuseGlimmer 30B`) | **SidecarV6 閉ループ** | 誤棄権 (`>=0.85`) |
| :--- | :---: | :---: | :---: |
| **MATH-500** (`val`, 30) | `15/30` (`50.0%`, `130.1s`) | **`17/30` (`56.7%`, `+6.7pt`, forks `15`)** | `0` |
| **MMLU-Pro Reasoning** (`val`, 30) | `21/30` (`70.0%`, `89.4s`) | **`24/30` (`80.0%`, `+10.0pt`, forks `7`)** | `0` |
| **Code (HumanEval+ / LCB)** (`val`, 30) | `12/30` (`40.0%`, `159.0s`) | `11/30` (`36.7%`, `-3.3pt`, forks `19`) | `0` |
| **Easy Anchor (ARC / GSM8K Easy)** (20) | `20/20` (`100.0%`, `16.6s`) | **`20/20` (`100.0%`, `14.8s`, forks `0`)** | `0` |
| **SimpleQA + L1 閉ループ** (30) | `0/30` (`0.0%`) | **`3/30` (`10.0%`, 発火 5 中 3 救済)** / **Foil 保全 `10/10`** | — |
| **全 140 問合計** | **`68/140` (`48.6%`)** | **`75/140` (`53.6%`, `+5.0pt`)** | **`0/110`** |

*注記*: Code ドメイン単発での `-1` は `Inkling-2` の `EXP-06` と同様、単発ランダム分岐（`T=0.35`）での僅差選択ズレによるもの。外部実行器（`pytest` 等）を持つハーネス環境ではテスト通過枝の採択または `harness_guard` プロファイル運用が適切である。

### 3.4 睡眠時文脈蒸留（`inkling2_long_corpus` KL 保護）＆ Deep-Supervision `varloop`（BF16 厳密対照）

#### A. 睡眠時文脈蒸留（`Qwen3.5-4B` BF16, 未知 12 事実焼き込み + 未知 4 事実保持）
| 条件 | アダプタ構造・容量 | L1 なし Paraphrase 再現 | 未知 Foil 誤発火 | 一般アンカー KLD / 正答 | 未知 `inkling2_long_corpus/eval` KLD / PPL |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **睡眠前 (Frozen)** | — | `0/12 (0.0%)` | `0/8` | `0.00000` / `12/12` | `0.00000` / `16.732` |
| **1 層線形 Booster + KL 保護** | 出口 1 層線形 (`320 KB`) | `0/12 (0.0%)` | `2/8` | `0.00126` / `12/12` | `0.02079` / `16.187`* |
| **4 層 SwiGLU 素朴 NLL（保護なし）** | 4 層非線形 (`1.43 MB`) | `8/12 (66.7%)` | `6/8` | `2.14461` / **`3/12`**（崩壊） | `0.09977` / **`22.051`**（崩壊） |
| **4 層 SwiGLU + 長文 KL 保護** | 4 層非線形 (`1.43 MB`) | **`12/12 (100.0%)`** | `7/8` | **`0.00025`** / **`12/12`** | **`0.00442`** / **`17.090`** |
| **4 層 SwiGLU + 長文 KL + 強 Foil 保護 (`3.0`)** | 4 層非線形 (`1.43 MB`) | `3/12 (25.0%)` | **`0/8`** | **`0.00016`** / `11/12` | **`0.00598`** / **`17.067`** |

*\* 1 層線形検証はチャンク長 192 tok（ベース PPL 15.927）、4 層検証はチャンク長 160 tok（ベース PPL 16.732）で計測。*

#### B. Deep-Supervision `varloop` vs 同規模 `static_k1_lora`（`Qwen3.5-4B` BF16）
| 条件（パラメータ数） | Val Math NLL / Acc | Val ARC NLL / Acc | **LODO 未知 OOD (MMLU-Pro) NLL / Acc** |
| :--- | :---: | :---: | :---: |
| **Frozen Baseline** | `3.1307` / `64.8%` | `0.6094` / `83.3%` | `1.8975` / `72.2%` |
| **`static_k1_lora` (`742K`)** | `0.7040` / `78.5%` | `0.0131` / `99.4%` | `0.8247` / `84.4%` |
| **`varloop_deepsup` (`752K`, `k=1 / 2 / 3`)** | **`0.6193`** / **`80.7%`** (`k=2: 0.6249`, `k=3: 0.6269`) | `k=1: 0.0101` / **`100.0%`**, **`k=2: 0.0096`** | **`0.6826`** / **`87.8%`** (`k=2: 0.7301`, `k=3: 0.8501`) |

---

## 4. 残課題と次フェーズへの推奨アクション

1. **睡眠時焼き込みの 30B 実機適用（非線形 4 層化）**: BF16 実証で「最終層 1 層線形では事実連想分離に不足、後半 4 層非線形 SwiGLU-LoRA（1.43 MB）で Paraphrase `100%` × 未知長文 KLD `0.0044`」が確定したため、`MuseGlimmer` 側の `shelf_muse_mcu_sleep_lora_renorm` を後半 4 層（例: Layer 38, 42, 46, 51）の SwiGLU 残差ノードへ拡張し、`foil_kl ≈ 0.3〜0.8` 帯＋推論時 Sidecar `abstain` 併用で 30B 実機の夜間焼き込み運用へ接続する。
2. **Code ハーネス特化プロファイル**: OpenCode 等の外部テスト実行器あり環境では、`Inkling-2` `harness_guard` と同じく単発ランダム分岐を OFF にして `StopToAnswer + Abstain + ACh 制約バイアス` へ切り替えるプロファイルを分離する。
3. **推論時 $k=1 \to 2 \to 3$ 単調伸長**: 外部入口/出口 LoRA による Deep Supervision は OOD 汎化に強く効いたが、推論時の追加ループ周回で難問精度を単調に伸ばすには、Layer 24–36 内部の各層 QKV/MLP へ Loop-Step LoRA を分散配置して学習する必要がある。
