# Inkling-2-Mini GPU-MCU サイドカー（v4 / v5）

AMD RDNA4（R9700 / `gfx1201`）上の `shelf-compute inkling2 --meta-batch` GPU-MCU 常駐 1 WGP で実行する軽量サイドカーの学習済み重みと設定ファイル。

## 配置ファイル

| バージョン | ファイル | サイズ | 構造・特徴 |
| :--- | :--- | :---: | :--- |
| **v5（推奨）** | `v5/sidecar_v5_weights.bin`<br>`v5/sidecar_v5_config.json`（単発推論向け）<br>`v5/sidecar_v5_harness_config.json`（OpenCode 等のハーネス向け） | `696,000 B`（約 680 KB） | `Δu (2304) → 64` 非線形圧縮＋無次元メタ 16 次元 → Residual Causal 1D-Conv（`K=5, hid=64`）→ 5 出力 `[alpha, stop, rewind, abstain, prm_fail]`。単発推論の PRM 即ブランチと、エージェントハーネス向けの無劣化ガード（`harness_guard`）を同一重みで切替可能 |
| **v4（超軽量）** | `v4/sidecar_v4_weights.bin`<br>`v4/sidecar_v4_config.json` | `40,320 B`（約 40 KB） | 無次元メタ 16 次元＋`Δu` 4 次元線形射影 → `20→32→4` SiLU MLP。4 出力 `[alpha, stop, rewind, abstain]`（`sidecar.enabled = 2`） |

## 学習条件

- 対象モデル：`Inkling-2-Mini-EXL3-INT8-4bpw`（`RotG4`, `effort=0.2`）
- 学習データ：`model_extends/questions/train.jsonl`（2,663 問・86,943 評価ステップ、易問アンカー含む）
- 封印検証データ：Val 100（MATH L4-5 + LiveCodeBench Med/Hard）、Pilot 48、新規総合 Val 320（計 468 問）

## 封印 468 問の実機評価サマリー（R9700 単一 GPU）

| ベンチマーク | Baseline | v4 (40 KB) | **v5 + PRM 即ブランチ (680 KB)** |
| :--- | :---: | :---: | :---: |
| **Val 100（難問 Math/Code）** | `58/100` (Code Hard `5`) | `64/100` (Code Hard `6`) | **`66/100`（Code Hard `8`、誤棄権 `0`）** |
| **Pilot 未知 48 問** | `omni +0.333`（誤答 `16`） | `omni +0.5625`（誤答 `6`） | **`omni +0.5625`（誤答 `3`, -81.3%）** |
| **新規総合 Val 320 問** | `omni +0.4375`（誤答 `90`） | `omni +0.5750`（誤答 `43`） | **`omni +0.5875`（誤答 `40`, Factual 誤答 -86.5%, 時間 -15.8%）** |

## 使い方（`--meta-batch` ジョブ JSON 例・v5 `strict_boost`）

```json
{
  "think_stop_to_answer": true,
  "policy": {
    "enabled": 1,
    "tok_thinking": 200008,
    "tok_text": 200004,
    "tok_end_msg": 200010,
    "stop_on_decision": 1,
    "rewind_enabled": 1,
    "max_rewinds": 2,
    "anchor_step": 16,
    "branch_max_ban": 4,
    "branch_temp_boost": 0.6,
    "branch_boost_steps": 12
  },
  "sidecar": {
    "enabled": 3,
    "eval_interval": 16,
    "budget_tokens": 2048,
    "stop_min_t": 640,
    "rewind_min_t": 32,
    "abstain_min_t": 32,
    "enable_alpha": 1,
    "enable_stop": 1,
    "enable_rewind": 1,
    "enable_abstain": 1,
    "alpha_max": 0.08,
    "alpha_ema": 0.20,
    "th_stop": 0.90,
    "th_rewind": 0.90,
    "th_abstain": 0.94,
    "hard_t_cap_ratio": 0.78,
    "prm_min_t": 128,
    "prm_max_t": 256,
    "enable_prm_branch": 1,
    "th_prm_branch": 0.85
  },
  "sidecar_v5_weights_path": "model_extends/sidecar/v5/sidecar_v5_weights.bin"
}
```

## OpenCode 等のエージェントハーネス向け利用（`shelf-server`）

外部検証器（`pytest` やコンパイラ）を反復実行できる OpenCode ハーネス上では、単発推論用の PRM ランダム温度ブーストを無効化し、**通常生成は無劣化のまま思考自動停止（`StopToAnswer`）と誤前提・知識欠如ガード（`Abstain`）のみを有効にする `harness_guard` プロファイル**（`v5/sidecar_v5_harness_config.json`）が有効である。

```bash
./build/shelf-server \
  --model-dir models/kusuriya-labs/Inkling-2-Mini-EXL3-INT8-4bpw \
  --model inkling2-v5 \
  --device 0 \
  --port 8000 \
  --max-seq-len 32768 \
  --sidecar-v5 model_extends/sidecar/v5/sidecar_v5_weights.bin \
  --sidecar-config model_extends/sidecar/v5/sidecar_v5_harness_config.json
```

### OpenCode ハーネス 14 問実機比較（R9700 単一 GPU）

| 条件 | 全体 PASS | 難問アルゴリズム (6) | 外部誤前提＋仕様矛盾 (4) | 2048 予算重め実装 (4) | 総時間 | 総ターン | 生成トークン | 思考切れ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| オリジナル (`inkling2-orig`) | `6/14` | `1/6` | `3/4` (`335.7s`) | `2/4` | `1,118.5s` | `109` | `64,767` | `3` |
| **v5 `harness_guard`** | **`10/14`** | **`4/6`** | **`4/4` (`125.6s`)** | `2/4` | **`909.3s` (-18.7%)** | **`95`** | **`50,762` (-21.6%)** | **`1`** |
