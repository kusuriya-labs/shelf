# RDNA4 性能予測・ハードウェア校正ツール（`tools/perf_model/`）

AMD RDNA4（`gfx1201` / `gfx1200`）向けに、実機投入前の CPU 事前診断を行う軽量ツール群である。詳細な運用ルールは [開発・検証・計測ワークフロー](../../docs/developer/workflow.md) を参照する。

## 構成

| ファイル | 役割 |
| --- | --- |
| `profiles/r9700_gfx1201.json` | R9700（`gfx1201`）の実測ハードウェア校正プロファイル（HBM / L3 / L2 / L1 / LDS / VALU / WMMA / ペア重畳係数 `alpha` / 起動・同期 / 協調グリッドバリア / 量子化 GEMV 帯域 / ページド KV デコード帯域 / PCIe P2P 仕様） |
| `calibrate_r9700.hip` / `calibrate.py` | 1 回限りの実機マイクロベンチマーク校正ツール（新規 GPU SKU 追加・ROCm メジャー更新・コア量子化 / WMMA プリミティブ刷新時に再実行） |
| `roi_oracle.py` | 着工前の Gate 0 事前診断ツール。`config.json` と `safetensors` JSON ヘッダのみ（重み本体は読まない）から AR / 多並列 / 長文維持率 / GPU-MCU 天井 ROI / `VerifyBudget` 初期値・`session_pool_slots` 超過崖を数秒以内に算出する |
| `static_predictor.py` | `tools/analyze_kernel_isa.py predict` / `diff` のバックエンド。`s_barrier` 区切りフェーズ分解とペア重畳係数から静的ボトルネックと相対速度比 `S = T_ref / T_cand` を算出する（スピンループ・レジスタスピルは `REFUSED`） |

## 使い方

### 1. Gate 0: 着工前の ROI / `VerifyBudget` / 理論ベースライン診断

```bash
python3 tools/perf_model/roi_oracle.py \
  --model-dir path/to/model_dir \
  --drafter-dir path/to/drafter_dir \
  --tp 1 \
  --candidate-budget 30
```

組み込みプリセットの一括確認や JSON 出力も利用できる。

```bash
python3 tools/perf_model/roi_oracle.py --all-presets
python3 tools/perf_model/roi_oracle.py --preset qwen4-35b-a3b --json
```

### 2. カーネル最適化の静的スクリーニング（`predict` / `diff`）

```bash
python3 tools/analyze_kernel_isa.py predict path/to/kernel.hip.o \
  --kernel '<pattern>' --grid 2048 --block 256 --show-phases

python3 tools/analyze_kernel_isa.py diff \
  --ref path/to/ref.hip.o::<kernel> \
  --cand path/to/cand.hip.o::<kernel> \
  --grid 2048 --block 256 --l2-reuse-ratio 0.0
```

`predict` / `diff` は GPU 投入前の方向確認とボトルネック変化の把握に用いる。最終採否と [docs/perf/current.md](../../docs/perf/current.md) への記載には必ず実機 ABBA 計測を用いる。

### 3. ハードウェアプロファイルの再校正（CPU コンパイル確認＋実機 1 回実行）

```bash
python3 tools/perf_model/calibrate.py --compile-only --arch gfx1201
python3 tools/perf_model/calibrate.py --run-binary --arch gfx1201 \
  --out tools/perf_model/profiles/r9700_gfx1201.json
```
