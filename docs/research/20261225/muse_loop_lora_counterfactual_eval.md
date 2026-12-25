# MuseGlimmer 1.5 (30B) — 26 スロット分散 Loop-LoRA Counterfactual 抽出・4 領域損失学習 評価記録

- 検証日: 2026-12-25
- ブランチ: `experimental/muse-glimmer-sidecar`
- 実験 ID: `EXP-LOOP-CF-20261225`
- 最終判定: **REJECT（不採用・方針転換）**

---

## 1. 実験目的と設計

従来の 26 スロット分散 Loop-LoRA（Layers `24..36` × 2 extra passes、`.sflr` v2 `11,075,608` バイト）は `openthoughts_en` 蒸留による CoT 冗長化のため、LiveCodeBench (LCB) で `StopToAnswer` 384 tok 回答枠を溢れる退行（`28/30 → 24/30`）を起こしていた。

本実験では以下 2 点を実装し、30B 実機（R9700 × 4）で定量検証した。

1. **On-policy Counterfactual 抽出**: `model_extends/questions/train.jsonl`（評価用 `val.jsonl` とハッシュ重複 0）から MATH-500 / MATH-lighteval Level 5 および LiveCodeBench (`lcb_stdin` / `lcb_functional`) 計 290 問を `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw` + `DFlash2` + `--ngram` + `rotg4:k5v4` + GPU-MCU で推論し、誤答軌跡に対して高温度正答軌跡との共通プレフィックス二分探索で最小単一トークン分岐点（`flip_points`）を抽出。同時に `sidecar_v6` トレースから誤発火候補点（`benign_indices`）と `to=user` 回答区間（`user_span`）を収集。
2. **疎発火 ReadOnlyKv + 4 領域損失 2-GPU 学習**:
   - `T_flip`（Counterfactual Margin + Top-64 競合抑制 + Pass 2 単調改善）
   - `T_benign`（Dead-Zone Hinged-KL + Top-1 維持ヒンジ + Coda `h_51` ドリフト抑制）
   - `T_user`（ハイブリッド KV 下での Full KL + 非対称 `<|eom|>` `200007` ガード）
   - `T_plain`（KV 伝播コンテキストのみ）
   - 3 項目シャドウ検証ゲート（`flip_rate >= 0.65`, `benign_top1_preserve >= 0.99`, `user_max_eom_drop <= 0.02` かつ `user_mean_kl <= 0.015`）

---

## 2. 実測結果

### 2.1 Counterfactual マイニング（290 問、4 GPU 並列）

- 獲得サンプル: **`FLIP` 15 件**（MATH 11 件 + LCB 4 件）、**`keep` 保護サンプル 232 件**（LCB 69 件：最大回答長 `370 tok`、MATH 163 件）
- `FLIP` 15 件の内訳:
  - **9 件**: 思考終盤の冗長継続を `<|eom|>` (`200007`) へ切り替えて回答へ移行する分岐
  - **6 件**: 思考前半〜中盤の問題固有な局所語彙分岐（例: `' the' -> ' sequence'`, `' B' -> ' Good'`）

### 2.2 2-GPU 学習・シャドウ検証ゲート（GPU 0: Layers 24..36, GPU 1: Layers 37..51 + `lm_head`）

| Run | データ構成 | `train_loss` | `train_flip` | `val_loss` | `val_flip` (3問) | `benign_top1` | `user_mean_kl` | `user_max_eom_drop` | ゲート判定 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Run 1（`1.0/1.5/1.0`, 10 ep） | train 48 (`12F+36K`) / val 12 (`3F+9K`) | `5.30 → 0.42` | — | `5.02 → 3.57` | `0.000` | `0.9742` (max) | `0.00002` | `0.332` | **FAIL**（未保存・exit 2） |
| Run 2（`1.5/3.0/1.5`, 12 ep） | train 36 (`12F+24K`) / val 9 (`3F+6K`) | `10.17 → 0.35` | `0.083 → 1.000` | `9.75 → 6.63` | `0.000` | `0.9752` (max) / `0.9587` (final) | `0.00002` | `0.309` | **FAIL**（`--force-save` で評価） |

### 2.3 ホールドアウト `val` 70 難問 実機 A/B（4 GPU 並列・`train` 重複 0）

推論条件: `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw` + `DFlash2` + `--ngram` + `rotg4:k5v4` + GPU-MCU + Greedy + `max_new_tokens=2048` + `StopToAnswer (reserve=384)`、Loop 側は `surgical_loop_mode`（`m<=1.0, tc<=0.25, cooldown=6, budget<=0.75, max_extra_passes=1`）。

| 条件 | MATH-500 `val` (40) | LCB Code `val` (30) | LCB 途中切れ | LCB 平均回答長 | 合計 (70) | 速度 (tok/s) | 発火率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BASE（Loop OFF）** | **35/40 (87.5%)** | 18/30 (60.0%) | 10 | 280.6 tok | 53/70 (75.7%) | 123.09 | 0.00% |
| **CF Loop-LoRA（Run 2）** | 33/40 (82.5%) | **20/30 (66.7%, +6.7pt)** | **8 (-2)** | **273.2 tok (-7.4)** | 53/70 (75.7%) | **131.82 (+7.1%)** | 4.51% (880/19,518) |

- 救済: `code_med_stdi_val_01`, `code_med_func_val_04`
- 退行: `math_l4_val_22`, `math_l5_val_12`

---

## 3. 棄却（REJECT）の根拠と次の方針

1. **4 領域損失による LCB 保護効果は実証された**: `T_user` KL (`0.00002`) と非対称 `<|eom|>` ガードにより、従来の LCB 回答冗長化による枠溢れ退行は解消され、LCB `+2`・途中切れ `-2`・平均回答長 `-7.4 tok`・速度 `+7.1%` を達成した。
2. **しかし Loop-LoRA による計算深度反復自体が構造的に限界・ベンチマキシング寄り**:
   - マイニングで得られた単一トークン分岐の過半数（9/15）は「推論能力向上」ではなく「思考終了の促し」であり、局所語彙分岐（6/15）は未知問題へ汎化しない。
   - 素のモデルを ReadOnlyKv で余計に回すこと自体が `benign_top1` ドリフト（`0.9587 < 0.99`）を生み、ホールドアウト MATH-500 で `-2` 退行、合計 `53/70` 引き分けに留まった。
3. **方針転換**: 凍結モデルの同一層を縦に反復して 1 トークンを押し曲げるアプローチ（Loop-LoRA 学習）は不採用とし、関連スクリプトおよび生成 `.sflr` は削除する。以降は、**NoPE Global 13 層 KV バンクおよびセッション作業メモリを最大限に活用し、「難問検知 → 問題の構造化・分解 → 小問題の独立解決と迷走破棄 → 確定した部分結果のワークメモリ保存 → 段階的統合」** により、モデル重みを劣化させずハーネスからも透過的に賢く見える推論構造へ注力する（仮説・次フェーズ設計対象）。
