# EXL3-INT8 量子化と品質確認

`tools/quantize/shelf_quantize.py` は BF16 checkpoint を Shelf の **EXL3-INT8（mul24）** 形式に変換し、出力を自動検査する。元の checkpoint は変更しない。出力先と作業領域には十分な空き容量を用意する。

公開済みの EXL3-INT8（mul24）checkpoint（例: [kusuriya-labs/Qwen3.8-27B-EXL3-INT8-3.05bpw](https://huggingface.co/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-3.05bpw)）を利用する場合は、ダウンロードしたディレクトリをそのまま `--model-dir` へ渡せる。

## 形式契約（EXL3-INT8 mul24 と Ngram4 / Ngram5）

Shelf の EXL3-INT8 ランタイムおよび `tools/quantize/validate_exl3.py` が受理する形式は次のとおりである。

- **`config.json`**: `quantization_config.quant_method == "exl3"`（または `text_config.quantization_config`）。
- **線形層 tensor**: 各 `<prefix>` に `.trellis`（`I16 [k/16, n/16, 8*rate_x2]`、K と N は 128 の倍数）、`.suh`（`F16 [k]`）、`.svh`（`F16 [n]`）、`.mul1`（`I32` scalar、値は **`0x00DCD12D`**）の 4 つを持つ。
- **非対応・拒否される形式**:
  - `.s0` tensor を含む checkpoint は使用できない（検証・ロードとも拒否）。
  - 旧 int8grid 形式、`.mcg` codebook、`0x00DCD12D`（mul24）以外の multiplierは拒否される。
- **N-gram table（`Ngram4` / `Ngram5`）**: PLE / N-gram 埋め込みテーブルを持つ対応モデル（Qwen3.8-Flash-Next 等）では、bundle root に `ngram_manifest.json`（`format: "ngram-q"`, `profile: "ngram4" | "ngram5" | "mixed"`）と対応 safetensors shard を同梱できる。仕様の正本は [../developer/ngram_quantization.md](../developer/ngram_quantization.md)。

## 準備

Linux 環境で、R9700（gfx1201 / ROCm + ROCm 対応 PyTorch）または NVIDIA CUDA GPU（Turing `sm_75` 以降 + CUDA 対応 PyTorch）を用意する。Python 3.10.11 以降と、`tools/quantize/exl3_int8/pyproject.toml` に記載された Python 依存パッケージが必要である。品質確認には `transformers` も必要である。[build.md](build.md) の手順で `shelf-bench` をビルドする。

ROCm 環境では使用する GPU を `rocm-smi --showproductname --showuniqueid` と `rocminfo` で確認し、他の GPU を除外する。以下の UUID は使用する R9700 の値に置き換える。ROCr と `rocm-smi` の番号は同じとは限らない。

```bash
export ROCR_VISIBLE_DEVICES=GPU-<R9700のUUID>
export HIP_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
python tools/quantize/shelf_quantize.py build-ext --backend auto
```

CUDA 環境（NVIDIA T4 `sm_75` 等を含む）でも同じコマンドで `TORCH_CUDA_ARCH_LIST` を自動検出し、ネイティブ `exllamav3_ext` 拡張（`--backend cuda` 明示も可、Triton フォールバックなし）をビルドして mul24 multiplier（`0x00DCD12D`）を検査する。変換時も同じ検査を行う。

## 変換と検査

```bash
python tools/quantize/shelf_quantize.py convert \
  --model /path/to/model-bf16 --output /path/to/output \
  --work /path/to/work --bpw 4.0 --threads 8
```

既定の calibration データと seed 0 を使用する。必要に応じて `--calibration`、`--cal-rows`、`--cal-cols`、`--seed` を指定できる。指定した `--bpw` は主な重みの目標であり、すべての tensor が同じ bit 幅になるわけではない。変換後に形式検査（`validate_exl3.py`）が実行され、成功すると出力先に `quantize_report.json` が作られる。後から形式だけを検査するには次を実行する。

```bash
python tools/quantize/shelf_quantize.py validate /path/to/output
```

主な線形層を交互幅で量子化するには `--bpw 2.5`、`--bpw 3.5`、`--bpw 4.5` のいずれかを指定する。例えば 3.5 bpw のタイルには 3 ビットと 4 ビットのシンボルが各 128 個入る。出力ヘッドや量子化対象外の重みを含む配布ファイル全体の平均は異なる。

- `--projection-bpw gate=3 --projection-bpw up=3 --projection-bpw down=4.5` は対応する射影のレートを上書きする。
- `--rowblk-mixed` は半ビット指定の dense 射影を 128 出力行ずつに分ける。入力方向の標本で上下の整数レートの再構成誤差を比較し、改善量の大きい順に上位 4 分の 1 を高レート、同数の下位ブロックを低レートにする。残りは指定レートを使う。
- `--expert-heat heat.json` は、例えば `model.layers.0.mlp.experts.3` のような各 expert の完全名をキー、観測回数を値とした JSON オブジェクトを読み込む。頻度ファイルを持たないときは `--heat-alloc` を指定すると、校正時にルーターが選んだ回数を使う。各層・射影で頻度順にビットを配分する。基準が 3.5 bpw のときは低頻度側を 3 bpw、高頻度側を 4 bpw とし、expert 数が奇数なら中央は 3.5 bpw とする。

目安として、R9700 の `Qwen3.5-2B-BF16` を 4.0 bpw、既定 calibration、8 スレッドで変換した実測では、形式検査まで 16 分 40 秒、VRAM の観測最大約 9.6 GB、作業領域の観測最大約 15.6 GB、出力約 2.6 GB、ホストメモリの最大 RSS 約 33.4 GB だった。使用量は 2 秒間隔の観測値である。出力の整形時には出力先に一時的なコピーも作られるため、出力先にも余裕を持たせる。モデルや環境によって必要量と所要時間は変わる。

### CUDA 環境での変換と交互幅変換

`tools/quantize/shelf_quantize.py` 同梱の `tools/quantize/exl3_int8` は、`sm_75`（T4）を含む NVIDIA CUDA GPU でも `turing_fallback.cuh`、Turing 向け Viterbi / Attention / GDN (`fla`) 互換経路によりネイティブ CUDA C++（`exllamav3_ext`）で整数幅・交互半ビット幅とも直接ビルド・変換できる。

```bash
python tools/quantize/shelf_quantize.py build-ext --backend cuda
python tools/quantize/shelf_quantize.py convert --backend cuda --bpw 3.5 \
  --model /path/to/bf16 --work /path/to/work --output /path/to/output
```

独立リポジトリ [EXL3-INT8_Quantizer](https://github.com/jyohukuchan/EXL3-INT8_Quantizer/tree/3f3c34137b7f7db01a6faeceeaa64fb377bcd906) を単体利用して半ビット交互幅を使う場合は、Shelf の `tools/quantize/cuda_halfbit_mul24.patch` を適用できる。CUDA 版 PyTorch と同じ環境でビルドし、拡張が表示する multiplier が `0x00dcd12d` であることを確認する。

```bash
git checkout 3f3c34137b7f7db01a6faeceeaa64fb377bcd906
git apply /path/to/shelf/tools/quantize/cuda_halfbit_mul24.patch
python quantize.py build-ext --backend cuda
python quantize.py convert --backend cuda --bpw 3.5 \
  --model /path/to/bf16 --work /path/to/work --output /path/to/output
```

Linux の単一 GPU 構成でホスト RAM が 20 GiB 未満の場合、CUDA 量子化器に `--low-disk --no-checkpoint` を指定すると、校正用の中間活性を作業ディスクにメモリマップする。保存精度と校正トークン数を維持するため、作業ディスクには連続する 2 層の中間活性と参照出力を置く空きが必要になる。

### Inkling-2-Mini のテキスト重み

`tools/quantize/inkling2_quantize.py` は `thinkingmachines/Inkling-2-Mini` の配布形式を入力に取る。CUDA 環境では [EXL3-INT8_Quantizer](https://github.com/jyohukuchan/EXL3-INT8_Quantizer/tree/3f3c34137b7f7db01a6faeceeaa64fb377bcd906) の依存パッケージを用意し、そのリポジトリで `python quantize.py build-ext --backend cuda` を実行する。`PYTHONPATH` にその `exl3_int8` ディレクトリを指定し、Shelf 側で以下を実行する。

```bash
EXL3_BACKEND=cuda PYTHONPATH=/path/to/EXL3-INT8_Quantizer/exl3_int8 \
  python tools/quantize/inkling2_quantize.py --model /path/to/Inkling-2-Mini \
    --work /path/to/calibration-work --output /path/to/new-bundle
```

既定の校正は同梱コーパスの 128 行 × 256 トークン。Core は同じ物理層を３回訪問し、各回の実活性を記録する。未訪問の expert が残る場合は同じ標準コーパスから 1,024 トークンの行を追加する。それでも選ばれなかった expert に限り、`w13` は同じ層の実入力を 16 行おきに取り、`w2` はその入力を該当 expert の `w13` と softcap 付き SwiGLU に通した中間活性を使う。後者はルーティング係数を 1 とした校正専用の計算で、モデル本体のルーティングは変更しない。対象と件数は `quantize_report.json` の `fallback` に残る。作業用ディスクには各訪問の活性を一時保存するため、出力サイズより大きな空き容量が必要になる。

出力は Q/K/V/O とインターリーブ済み expert `w13`・`w2` が 4 bpw、`unembed` が 6 bpw。`hf_quant_config.json` は入力のパラメーター名と論理形状を検査するため保持する。実行形式は `config.json` と各射影の `mul1` マーカーで判定する。

### Ngram4 / Ngram5 の同時変換

N-gram table を持つ対応 checkpoint では、変換コマンドに `--ngram ngram4` または `--ngram ngram5` を追加すると、table も量子化して同じ出力に含めて検査する（N-gram の対象 tensor がない checkpoint には指定しない）。事前に C 共有ライブラリをビルドしておく。

```bash
cmake --build build --target shelf_ngram_quant_c
```

`libshelf_ngram_quant_c.so` が自動検出されない場所にある場合は、環境変数 `SHELF_NGRAM_LIB` に絶対パスを指定する（[env_vars.md](env_vars.md#7-server量子化ツールテスト)）。table 単体の変換・検査には `tools/quantize/ngram_quantize.py` も直接利用できる。

## 品質確認

量子化後モデルや実行経路の品質は、**BF16 基準に対する平均 KLD（KL divergence）と top-1 一致率**で評価する。

### 1. 任意の BF16 モデルとの比較（`shelf_quantize.py quality`）

原本と変換後のモデルを同じ token corpus で比較する。以下の `--bench` は使用する `shelf-bench` のパスに置き換える。

```bash
python tools/quality_gate.py corpus --model-dir /path/to/model-bf16 --out /tmp/corpus.psktok
python tools/quantize/shelf_quantize.py quality \
  --reference /path/to/model-bf16 --model /path/to/output \
  --tokens /tmp/corpus.psktok --context 256 --token-count 128 \
  --bench ./build/shelf-bench
```

比較処理と出力項目の詳細は [bench.md](bench.md#quality) を参照する。

### 2. 固定基準 logits との比較（`tools/quality/kld-vs-bf16.sh`）

Qwen3.8-27B 向けに保存済みの BF16 基準 logits（`cases-v1` の主 8 case・2,632 位置）と突き合わせる場合は `tools/quality/kld-vs-bf16.sh` を使う。このラッパは `/tmp/r9700.lock` を取得して GPU を排他する（すでにロックを取得した環境内では `--already-locked` を付ける）。

```bash
# 現行の prefill 経路で測定する（構成名は JSON のラベルになる）
./tools/quality/kld-vs-bf16.sh prefill --bench ./build/shelf-bench --model /path/to/model

# 2 つの測定 JSON を位置単位で対応比較（case bootstrap 付き）
python3 tools/quality/paired_kld.py docs/perf/quality-bf16/<A>.json docs/perf/quality-bf16/<B>.json
```

### KLD と top-1 一致率の見方

- **平均 KLD（nats）**: `KL(softmax(BF16) ‖ softmax(候補))`（温度 1・FP64）。**0 に近いほど** BF16 の確率分布に近い。
- **top-1 一致率**: BF16 と最上位予測 token が一致した位置の割合。**100% に近いほど**良い。
- 参考目安（Qwen3.8-27B、`cases-v1` 2,632 位置、BF16 KV、詳細は [../perf/exl3-int8-prefill-quality.md](../perf/exl3-int8-prefill-quality.md) および [../perf/quality-bf16/results.md](../perf/quality-bf16/results.md)）:
  - 4bpw: 平均 KLD 約 0.021、top-1 一致率 約 94.8%
  - 3.05bpw: 平均 KLD 約 0.059、top-1 一致率 約 91.2%
- corpus・測定位置数・KV dtype・prefill chunk 分割によって値は変動するため、比較時は必ず条件を揃える（測定原則は [../perf/methodology.md](../perf/methodology.md#10-モデル精度の比較) を参照）。
