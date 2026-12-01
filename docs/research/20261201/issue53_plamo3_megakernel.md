# PLaMo 3 Translate 2B の B=1 persistent decode

- 実験 ID: `exp-issue53-plamo3-megakernel`（[Issue #53](https://github.com/jyohukuchan/shelf-swarm-lab/issues/53)）
- 基点: `6a732098`。AMD Radeon AI PRO R9700 (`gfx1201`)、ROCm 10.2、Release、TP=EP=1。
- 実装コミット: `ccb0efe7`。文脈境界の再捕捉防止: `f81ab429`。
- 比較: `SHELF_PLAMO3_MEGAKERNEL=0` が標準経路（A）、`1` が候補（B）。`SHELF_PLAMO_HIP_GRAPH` で PLaMo の HIP Graph を切り替えた。
- Forge 判定: **ACCEPT**。Graph ON/OFF で起動数と decode 時間が改善し、logits と翻訳出力が一致した。

## 基点の測定と律速

`plamo-3-translate-2b-exl3-4.05bpw-mul24`、BF16 KV、ページ 16 トークン、128 トークンの文脈から greedy decode。`shelf-lab submit --class perf` で R9700 を排他使用した。

| HIP Graph | `tg 128` (tok/s) | `tg 512` (tok/s) | 有効重み帯域 `tg 128` / `tg 512` (GB/s) |
|---|---:|---:|---:|
| ON | 184.30 | 173.43 | 268.4 / 252.6 |
| OFF | 171.65 | 161.90 | 250.0 / 235.8 |

有効重み帯域は、チェックポイントの実データ量 2,006,844,068 B から全語彙埋め込み 550,502,400 B（decode は 1 行のみ参照）を除いた 1,456,341,668 B/token と、実測 `gpu_tokens_per_sec` の積。R9700 の公称 640 GB/s に対し上表は 36.8–41.9%。KV や余分な転送を含む GDDR6 の物理帯域とは区別した。

`rocprofv3 --kernel-trace --marker-trace` の `SHELF_TG_MEASURED_DECODE`（32 トークン）で、Graph ON/OFF ともに 16,066 dispatch（502.0625/token、境界に補助コピーが 2 回）を観測した。演算の内訳は次のとおり。

| 24 層の処理 | dispatch/token | Graph ON / OFF (ms/token) | カーネル分類 |
|---|---:|---:|---|
| Pre-mixer norm | 24 | 0.139 / 0.163 | `norm_rotate`（投影の入力回転を含む） |
| Q/K/V | 48 | 0.373 / 0.412 | `group_gemm` + `group_out` |
| Q/K norm | 48 | 0.135 / 0.176 | `rmsnorm_offset_bf16_kernel` |
| Q/K RoPE | 48 | 0.074 / 0.115 | `rope_bf16_rounded_kernel` |
| KV append | 24 | 0.039 / 0.064 | `shelf_kv_append_bf16` |
| Attention | 24 | 0.397 / 0.415 | `attention_paged_bf16_impl` |
| O | 54 | 0.390 / 0.429 | 18 層は `group_gemm_fused` + `group_out`、6 層は `group_rotate` + `group_gemm` + `group_out` |
| Post-mixer norm + residual | 48 | 0.175 / 0.217 | norm と add 各 24 |
| Pre-MLP norm | 24 | 0.130 / 0.150 | `norm_rotate` |
| Gate/Up | 24 | 1.252 / 1.267 | `group_gemm_out` |
| SwiGLU | 24 | 0.043 / 0.063 | `swiglu_rotate`（Down の入力回転を含む） |
| Down | 48 | 0.764 / 0.804 | `group_gemm` + `group_out` |
| Post-MLP norm + residual | 48 | 0.174 / 0.214 | norm と add 各 24 |
| **24 層の起動数** | **486** | — | |
| Final norm / LM head | 2 | 0.451 / 0.451 | `norm_rotate` + `group_gemm_out` |
| その他の層外処理とランタイム | 約 14 | — | 埋め込み 1、gather 1、logits 変換 1、argmax 2、コピー・初期化等 約 9 |

Graph ON のカーネル実行時間合計 4.57 ms/token のうち、`group_gemm`、`group_gemm_out`、`group_gemm_fused` が 3.06 ms を占めた。Norm・出力回転・RoPE などの多数の小粒度 dispatch も残っていた。RMSNorm/RoPE を繰り返し別起動することと、小さい K/V 行列が単独では GPU を使い切りにくいことに着目した。L2 フラッシュ単体の寄与は未分離。

## 実装

- Qwen3.5 MoE の [Persistent-M1](../20261130/qwen35moe_persistent_m1.md) を参考に、64 CTA × 256 スレッドの cooperative launch に 24 層をまとめた。デバイスの cooperative launch と常駐可能数を確認する。CTA 間同期は到着数と世代番号を使い、両方を各起動前にストリーム上で初期化する。
- Q/K/V と Gate/Up は、同じグリッド上で行列ごとにタイルを割り当てる。EXL3 の 4/5 bit と標準経路の split-K、BF16 中間丸めを維持する。Q/K の出力回転・head norm・RoPE、K/V のページ書き込み、Gate/Up の出力回転・SwiGLU・Down の入力回転をそれぞれまとめた。
- ページ表、KV プール、RoPE の周波数表と YaRN スケールは既存 executor から受け取る。標準の最大文脈長が 2048 トークンなので、範囲内では full/sliding 両層で同じ因果範囲を参照し、RoPE の表とスケールだけが異なる。2048 を超える可視範囲は候補経路に入れない。prefill、複数行、FP8/Octave KV、対象外の重みレイアウトは従来の処理に委ねる。
- 一時領域は executor の既存 attention partial workspace を再利用する。Graph に取り込むのは固定アドレスで、position と sequence slot は実行時にデバイスから読む。埋め込み、出力 gather、final norm、8 bit LM head、サンプリングは標準経路のまま。
- 初期版は ISA で SGPR spill が出た。各層の線形ステージで同じ WMMA 本体を再利用し、寿命の長いワークスペース等のアドレスと一部の値を VGPR に割り当てることで解消した。デバイス関数をアウトライン化した版は private segment を使ったため採用していない。

## 再現条件

```bash
lab=/home/homelab1/.local/bin/shelf-lab
model=/home/homelab1/datapool/rocm-exl3-rdna2/models/plamo-3-translate-2b-exl3-4.05bpw-mul24
"$lab" submit --class cpu --cwd "$PWD" -- cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core/lib/llvm/bin/clang++ \
  -DSHELF_LIBCXX_LLVM_ROOT=/tmp/shelf-libcxx23/root/usr/lib/llvm-23
"$lab" submit --class cpu --cwd "$PWD" -- cmake --build build -j 24
"$lab" submit --class perf --cwd "$PWD" -- env SHELF_PLAMO_HIP_GRAPH=1 \
  SHELF_PLAMO3_MEGAKERNEL=1 build/shelf-bench tg --model-dir "$model" \
  --mode greedy --context 128 --tokens 128 --warmup 1 --kv-cache-dtype bf16
```

`tg` は `--tokens 128/512`、`pp` は `--prompt-tokens 512/2048 --warmup 1 --runs 3` を指定した。測定原則は [性能計測の手順](../../perf/methodology.md) を参照。

## テストと実モデル品質

- 完成版の `ctest --test-dir build --output-on-failure -L '^cpu$'`: 163/163 PASS（外部ファイルを使う PLaMo チェックポイントと Qwen4Exp PLE テストも含む）。
- `python3 tools/check_kernel_spills.py`: 全対象 PASS。`plamo3_persistent_decode` は VGPR 202、SGPR 107、LDS 4,160 B。VGPR spill、SGPR spill、private segment はすべて 0。
- `ctest --test-dir build --output-on-failure -L '^gpu1$' -R plamo`: 4/4 PASS。新規テストは 1 層と 8 層、ページ境界を含む position 0/1/15/16/127/2046/2047、local/full RoPE、Graph replay、sequence slot 切り替えと先頭 position への復帰で BF16 hidden と KV の書き込みが標準カーネル列とビット一致することを確認した。
- `-DSHELF_HIP_GRAPH=OFF` での Release ビルドも成功。性能・品質比較の OFF は、同一バイナリで `SHELF_PLAMO_HIP_GRAPH=0` を指定した。
- 品質用入力は下記の日英・英日プロンプトの実トークン列（23 + 26 トークン）を 48 回連結した PSKLDTOK。SHA-256: `d6129da388a1ead68b43a4dc322a7e0378c0bcf36b25842540a7692237439232`。`quality` には `--prefill-chunk 512 --kv-cache-dtype bf16` を渡した。
  - 「今日は良い天気ですね。」 → “The weather is nice today, isn't it?”
  - “The train will arrive in five minutes.” → 「列車は5分後に到着します。」

再現用の入力 ID（各行を別々に `shelf-compute --input-ids-file` に渡す）:

```text
1 16 48472 19 22125 16 2225 17 1943 18 1385 19 50672 50426 52854 50282 16 4160 17 1943 18 1109 19
1 16 48472 19 22125 16 2225 17 1943 18 1109 19 1100 5009 1152 13364 48096 34923 46 16 4160 17 1943 18 1385 19
```

生成 ID（A/B 共通。末尾の `16` は翻訳終了マーカー）:

| 翻訳方向 | 生成 ID |
|---|---|
| 日 → 英 | `1100,5457,48097,3207,1781,44,4566,1106,63,16` |
| 英 → 日 | `57006,50104,53,86836,58924,50138,16` |

24 層版では下表すべてで logits dump が標準経路とバイト一致。日英・英日の実生成も、EXL3 と BF16 をそれぞれ A/B で比較し、生成 ID と raw F32 logits dump が一致した。

| KV | HIP Graph | prefill 文脈 | 比較位置数 | mean KL | max abs diff | top-1 一致率 |
|---|---|---:|---:|---:|---:|---:|
| BF16 | ON / OFF | 128 | 各 96 | 0 | 0 | 100% |
| BF16 | ON / OFF | 2044 | 各 8 | 0 | 0 | 100% |
| FP8（標準経路に戻る） | ON | 128 | 8 | 0 | 0 | 100% |

2044 の比較は `quality` の直接実行を使って、サービスでは許可されない 2048 超まで意図的に進め、標準経路への切り替えを確認した。境界で未準備の標準 dispatch を Graph に捕捉しないよう、可視範囲が上限を超えたステップでは Graph を使わない。

## R9700 排他 A/B 測定

各セルは `A / B` の tok/s。`tg` は各 run の 1 トークン時間の p50 を換算した値、`pp` は各 run 内 3 回の GPU 時間の中央値から換算した値を使った。いずれもウォームアップは 1 回。

| ペア | 順序 | ON `tg 128` | ON `tg 512` | OFF `tg 128` | OFF `tg 512` |
|---:|:---:|---:|---:|---:|---:|
| 1 | AB | 184.89 / 212.53 | 172.81 / 204.17 | 171.45 / 211.05 | 162.04 / 202.42 |
| 2 | BA | 185.11 / 213.76 | 174.09 / 202.77 | 171.44 / 210.55 | 161.94 / 201.58 |
| 3 | AB | 185.32 / 212.24 | 173.77 / 203.05 | 170.83 / 211.13 | 161.56 / 202.15 |
| 4 | BA | 184.94 / 214.17 | 174.33 / 203.17 | 171.60 / 210.75 | 162.14 / 201.48 |
| 5 | AB | 184.47 / 213.46 | 174.07 / 204.87 | 171.05 / 211.41 | 161.90 / 202.73 |
| **中央値** | — | **184.94 / 213.46** | **174.07 / 203.17** | **171.44 / 211.05** | **161.94 / 202.15** |
| **改善** | — | **+15.42%** | **+16.72%** | **+23.10%** | **+24.83%** |

EXL3 の `tg` では各条件のばらつき `(max−min)/max` は 1.03% 以下。全 run の `GREEDY_FIRST_TOKENS` は `39990,14447,14447,14447,14447,14447,14447,14447`。`GREEDY_TOKEN_SUM` は 128 で `1874759`、512 で `7422407` だった。

| ペア | 順序 | EXL3 `pp 512` | EXL3 `pp 2048` | BF16 `tg 128` |
|---:|:---:|---:|---:|---:|
| 1 | AB | 7089.00 / 7064.14 | 3232.78 / 3218.72 | 92.09 / 91.97 |
| 2 | BA | 7061.33 / 7077.82 | 3199.30 / 3215.13 | 91.92 / 92.07 |
| 3 | AB | 7019.36 / 7056.98 | 3210.52 / 3209.77 | 92.05 / 92.04 |
| 4 | BA | 7090.06 / 7019.52 | 3207.80 / 3205.27 | 91.99 / 91.92 |
| 5 | AB | 7052.93 / 7073.06 | 3217.98 / 3227.70 | 91.97 / 91.90 |
| **中央値** | — | **7061.33 / 7064.14** | **3210.52 / 3215.13** | **91.99 / 91.97** |
| **変化** | — | **+0.04%** | **+0.14%** | **−0.02%** |

非退行測定は Graph ON。`pp` と BF16 重みは候補の適用条件に入らず、差は run 間のばらつきの範囲だった。

## 起動数と帯域

候補の `rocprofv3` trace は Graph ON/OFF ともに 32 トークンで 578 dispatch、**18.0625 dispatch/token**。基点との比較で **96.4% 減**。層内のみでは **486 → 1 dispatch/token**。ランタイム側には世代番号を初期化する補助 dispatch が 1 つ増えた。候補の 24 層カーネルは Graph ON 4.102 ms/token、OFF 4.103 ms/token、別起動の `group_gemm_out`（LM head）はそれぞれ 0.442 ms、0.443 ms。デバッグログの HIP Graph ノード数も標準 500 に対し候補 16。

有効重み帯域は同じ 5 run の全体 `gpu_tokens_per_sec` の中央値から算出した。候補の帯域は公称 640 GB/s の 45.8–48.2%。

| HIP Graph | 条件 | 全体 tok/s A → B | 有効重み帯域 A → B (GB/s) |
|---|---|---:|---:|
| ON | `tg 128` | 183.85 → 211.71 | 267.75 → 308.32 |
| ON | `tg 512` | 173.34 → 202.29 | 252.44 → 294.60 |
| OFF | `tg 128` | 171.20 → 210.07 | 249.33 → 305.93 |
| OFF | `tg 512` | 161.39 → 201.14 | 235.04 → 292.93 |

物理読み出しを別途測るために `rocprofv3 --pmc FETCH_SIZE` も試したが、この環境では標準・候補、Graph ON/OFF の全条件でカウンタがすべて 0 を返した。物理帯域は未測定とし、上の有効重み帯域とは混同していない。

`shelf-lab` 実行 ID は `forge-issue53-sol`。基点の計測ジョブは `job-20261201T061622Z-71759243`、5 ペアと候補 trace は `job-20261201T063650Z-987228d8`、品質と実生成は `job-20261201T063654Z-cb97807b`、カウンタ試行は `job-20261201T063831Z-777e5b25`。
