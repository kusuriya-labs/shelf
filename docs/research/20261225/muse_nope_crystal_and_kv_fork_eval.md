# MuseGlimmer 1.5 (30B) — NoPE Global 13 層 KV 物理移植（`S0-2_mass`）＋ 自前エンジン `KV-Fork` 並列探索・逆方向 Judge Pass 評価レポート

- 検証日: 2026-12-25
- ブランチ: `experimental/muse-glimmer-sidecar`
- 関連実装:
  - `include/shelf/models/muse_glimmer/kernels/nope_crystal_spike.h` / `src/shelf/models/muse_glimmer/kernels/nope_crystal_spike.hip`
  - `include/shelf/engine/muse_kv_fork.h` / `src/shelf/engine/muse_kv_fork.hip`
  - `src/shelf/models/muse_glimmer/model/direct_forward.hip` / `src/apps/compute/stdio_server.hip`
  - 既定値確定コミット: `4ef91b9c`（`StopToAnswer` `stop_min_answer_reserve: 384 -> 1024`、25% 上限維持）
- ハードウェア: AMD Radeon AI PRO R9700 (`gfx1201`) × 4
- モデル: `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`（+ `DFlash2`）

---

## 1. 実験概要と到達判定

テキスト要約・再 Prefill に頼る外部プロンプト型コンパクションではなく、`shelf-compute` 自前推論エンジンの物理特性（R9700 640 GB/s 帯域律速・NoPE Global 13 層の位置不変性・SWA 39 層固定長リングバッファ・Paged KV COW 共有）を直接活用する以下 3 段階を実装・検証した。

1. **Step 0（NoPE Global 13 層 KV 物理移植スパイク）**: **GO**（`S0-2_mass`：上位 10% KV 物理デフラグ移植 ＋ 26 KB FP32 外出し代表スロットによる `+\log(N_{\text{drop}})` Softmax 分母質量保存 ＋ SWA 39 層 0 µs `floor` 維持）。
2. **Step 1（`KV-Fork` 並列探索 ＋ 逆方向 Judge Pass）**: **基盤 GO / 継続高温ラダー REJECT**（定常 COW+SWA Fork `0.837 ms`、バッチ 1 パス逆方向 Judge Pass `197 ms`）。あわせて `StopToAnswer` 回答予約枠 `384 → 1024` の劇的効果（ホールドアウト 100 問 `81 → 84/100` 厳格 / `86/100` 単位正規化、LCB Hard `3/15 → 7/15`）を確認し単独コミット（`4ef91b9c`）で既定化。
3. **Step 2-A（`B=2` 非対称 `KV-Fork`：Branch 0 = Full KV 保護 × Branch 1 = `S0-2_mass` 結晶 KV、両方 Greedy）**: **GO**（時間切れ 5 問で相補的 Union `3/5` を単一リクエスト＋逆方向 Judge Pass で 100% 再現、Judge 10/10 ブランチで正答 vs 誤答を符号 `0.0` で完全線形分離）。

---

## 2. Step 0 実測：NoPE Global 13 層 90% KV 物理移植の物理仮説検証

- 条件: BF16 KV, AR Greedy, `max_new=4096`, `trigger=2400`, `keep_ratio=0.10`, `w_keep=192`, 難問 4 問（`code_har_stdi_val_03, 07`, `code_med_stdi_val_03`, `math_l5_val_09`）

| 条件 | SWA 制御 | Softmax 質量保存 | Q 選定 | 反復崩壊 | `kept_mass_ratio` | `math_l5_val_09` 収束長 | 発火直後の文脈保持 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `S0-0_base`（対照） | 通常 2048 | — | — | 0/4 | — | 3,827 tok | 基準 |
| `S0-1_floor` | `floor` (192) | なし (`0.0`) | `recent` | **0/4** | 0.510–0.585 | 3,757 tok (-70) | 概ね保持（一部変数で軽い揺らぎ） |
| **`S0-2_mass`** | **`floor` (192)** | **あり (`+log(N_drop)`)** | **`recent`** | **0/4** | 0.510–0.585 | **3,347 tok (-480)** | **完全保持・記憶飛び解消** |
| `S0-4_promptQ` | `floor` (192) | あり (`+log(N_drop)`) | `prompt+recent` | **0/4** | 0.504–0.549 | 3,488 tok (-339) | 完全保持 |
| `S0-3_reset`（対照） | 完全リセット (1) | なし | `recent` | **3/4 (75% 崩壊)** | 0.508–0.576 | 3,905 tok（崩壊） | 即死級のトークン連打崩壊 |

- Layer 0–2 がすべて SWA であるため完全リセットは 75% で即崩壊するが、SWA に RoPE 連続性を壊さない `swa_floor_pos`（直近 192 tok のみ可視化）を設定し、NoPE Global 13 層へ `+\log(N_{\text{drop}})` 質量保存付きで上位 10% KV を物理デフラグ移植すれば 0% 崩壊で推論継続できることを確認した。

---

## 3. 新ベースライン（`B=1`, `reserve=1024`）と Step 1（`KV-Fork`）検証

### 3.1 ホールドアウト 100 問 新ベースライン（`rotg4:k5v4` + `DFlash2` + `--ngram` + GPU-MCU, `max_new=4096`）

| サブセット | 旧 `BASE 4096 (reserve=384)` | 新 `BASE 4096 (reserve=1024)` 厳格 | 新 `BASE 4096 (reserve=1024)` 単位正規化 | `trunc` | 平均生成 tok |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GSM8K (30) | 29/30 | 28/30 | 28/30 | 0 | 934.7 |
| MATH-500 L4/L5 (40) | 36/40 | 36/40 | **38/40**（括弧省略 2 問除き実質 40/40） | 0 | 1,732.1 |
| LCB Medium (15) | 13/15 | 13/15 | 13/15 | 0 | 2,439.0 |
| **LCB Hard (15)** | **3/15 (20.0%)** | **7/15 (46.7%)** | **7/15 (46.7%)** | **5** | 3,526.3 |
| **合計 (100)** | **81/100** (`trunc=11`) | **84/100** (`trunc=5`) | **86/100** (`trunc=5`) | **5** | 1,868.0 |

### 3.2 `KV-Fork` 難問 20 問比較（`rotg4:k5v4` + GPU-MCU, `K=4`, `max_new=4096`, `reserve=1024`）

| 方式 | `Parent (b0)` | `KV-Fork (C+J)` | `Oracle Pass@4` | 途中 Kill | 物理性能 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`KVF4_8step`**（`T=0.55 × 8 step → Greedy`） | **12/20** | **12/20** | **13/20** (LCB-H 8/12) | 8 | 定常 Fork 中央値 **`0.837 ms`** / Judge **`196.9 ms`** |
| `KVF4_Ladder`（`to=self` 継続 `0.0/0.45/0.65/0.85`） | 11/20 | 11/20 | 11/20 (LCB-H 7/12) | 10 | 継続高温で論理ミス・反復増（**REJECT**） |

- 未解決 5 問（`val_01, 03, 04, 05, 06`）の生ログ検死により、`val_01` はインタラクティブ問題、`val_06` はトポロジカルソートの複数解問題（4 本とも数学的正答、逆方向 Judge も全 4 本へ `+3.90〜+4.38` 付与）、真の未解決ボトルネックは時間切れ 5 問（`val_03, 04, 05, 11`, `func_01`）であることを特定した。

---

## 4. Step 2-A 実測：時間切れ 5 問での `B=2` 非対称 `KV-Fork`（Full KV × `S0-2_mass`）

### 4.1 単独切り分け（`B=1`, `max_new=8192`, `max_seq_len=12288`, `reserve=1024`, BF16 KV, AR Greedy）

- ① 素の `B8192`: **2/5**（`val_03`, `func_01` OK、`trunc=3`、平均 `252.6 s`）
- ② `M8192`（`S0-2_mass` `@2400`）: **2/5**（`val_11`, `func_01` OK、`trunc=2`、平均 `271.8 s`）
- 相補的 Union: **3/5**（`val_03`, `val_11`, `func_01`）

### 4.2 `B=2` 非対称 `KV-Fork` 実機結合結果（同条件、単一リクエスト `fork@2400`、両方 Greedy）

| 問題 ID | `b0` (Full KV) | `b1` (`S0-2_mass`) | **Judge 選出** | `b0` Judge | `b1` Judge | `b0` 回答長 | `b1` 回答長 | Judge 時間 | 全体時間 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `code_har_stdi_val_03` | **`OK`** | `trunc` | **`b0 (OK)`** | **`+0.82`** | `-3.88` | 964 | 1018 | 317.4 ms | 310.4 s |
| `code_har_stdi_val_04` | `trunc` | `trunc` | `b0 (X)` | `-3.71` | `-3.98` | 1018 | 1018 | 333.7 ms | 314.0 s |
| `code_har_stdi_val_05` | `trunc` | `X`（完走） | `b1 (X)` | `-5.54` | `-1.15` | 1018 | 626 | 312.4 ms | 303.8 s |
| `code_har_stdi_val_11` | **`OK`** | **`OK`** | **`b1 (OK)`** | **`+1.63`** | **`+2.52`** | 997 | 867 | 309.1 ms | 304.8 s |
| `code_har_func_val_01` | `trunc` | **`OK`** | **`b1 (OK)`** | `-1.90` | **`+2.64`** | 1018 | 733 | 322.2 ms | 307.9 s |
| **合計** | **2/5** | **2/5** | **3/5 (= Oracle@2)** | — | — | — | — | **avg 319 ms** | **avg 308.2 s (+22.0%)** |

- 全 10 ブランチで正答 4 本がすべてプラス（`+0.82〜+2.64`）、誤答・途中切れ 6 本がすべてマイナス（`-1.15〜-5.54`）と符号 `0.0` で 100% 線形分離し、相補的 Union `3/5` を取りこぼし 0・退行 0 で実機再現した。

---

## 5. 本番化に向けた残課題（次フェーズ）

1. **`rotg4:k5v4` 対応**: 上位 10% KV・直近 192 tok の 88B/72B 生スロット GPU `memcpy`（再量子化ゼロ）と、既存の 26 KB FP32 外出し代表スロットの接続。
2. **前半 2,400 tok の `DFlash2` 高速ギアチェンジ**: `0..2,399 tok` は通常 `B=1 + DFlash2` で実行し、2,400 tok 超過時のみ `B=2` 非対称 `KV-Fork` へ切り替えることで易問・中問のレイテンシ影響をゼロにする。
