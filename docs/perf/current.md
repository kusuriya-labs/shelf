# Current performance baseline

この文書は Shelf の qualified performance baseline を記録する。
ここに載る値は各節に記した measurement revision での実測結果であり、それ以後に追加された
変更に対する性能を保証しない。

測定原則は [methodology.md](methodology.md) を正本とする。

## 2026-12-07 Qwen4-35B-A3B EXL3-INT8 4 bpw MoE Grouped Prefill 高再利用タイル化（R9700）

Radeon AI PRO R9700（`gfx1201`）1 枚、ROCm 10.2、Release、HIP Graph 有効、`Qwen4-35B-A3B` EXL3-INT8 4 bpw（現行 EXL3-INT8 重みフォーマット無変更）、`rotg4:k4v4` KV での同一環境実測比較である。

MoE Grouped Prefill の pre-rotate 経路（`gemm_mul24_grouped_kernel_prerot`）に 1 ブロックあたり最大 4 / 6 / 8 グループ（64 / 96 / 128 行）で EXL3 トレリス復号結果を再利用する高再利用タイル経路を導入し、エキスパートあたり平均行数に応じて 2（16 行未満）・4（16〜47 行）・6（48 行以上、1 ブロック最大 96 行、`126 VGPR`・`12 KiB` LDS）を自動選択するようにした。全カーネル `spill=0, priv=0` を維持する。

### Prefill（`shelf-bench pp --kv-cache-dtype rotg4:k4v4 --prefill-chunk 2048`、`2Ki`/`16Ki` はウォームアップ 1 回後 3 回中央値、`128Ki` は 2 回中央値）

| 入力長 | 変更前（tok/s / GPU ms） | 変更後（tok/s / GPU ms） | 増減 |
| ---: | ---: | ---: | ---: |
| 2,048 | 6,834.17（299.67 ms） | **8,733.38**（**234.50 ms**） | **+27.8%**（**-65.17 ms**） |
| 16,384 | 5,843.14（2,803.97 ms） | **6,621.17**（**2,474.49 ms**） | **+13.3%**（**-329.49 ms**） |
| 131,072 | 4,080.57（32,120.97 ms） | **4,444.68**（**29,489.64 ms**） | **+8.9%**（**-2,631.33 ms**） |

### 継続バッチ Decode（`--serve-stdio`、`rotg4:k4v4`、同時 16 要求、入力 256 トークン、生成 128 トークン、同一 GPU で交互測定）

| モード | 変更前（集約 tok/s / wall） | 変更後（集約 tok/s / wall） | 増減 | 先頭要求の greedy ID 一致 |
| --- | ---: | ---: | ---: | ---: |
| `NO-MTP` | 529.30（3.914 s） | **537.05**（**3.860 s**） | **+1.5%** | **128 / 128** |
| `MTP K=2` | 512.07（4.590 s） | **514.16**（**4.577 s**） | **+0.4%** | **128 / 128** |

### 品質（`shelf-bench quality`、BF16 参照ロジット全 8 ケース・20,841 位置、`rotg4:k4v4`）

- Mean KLD: **0.027442 nats**（Macro KLD: 0.049588、Top-1 一致率: **95.60%**、Candidate PPL: 1.8925 / Ref PPL: 1.8810、`+0.61%`）。既存の inline 経路とは単体境界テスト（`M_expert = 1, 15, 16, 33, 64, 97, 128, 256`）でビット完全一致を確認済み。

## Hy4-Flash と Qwen3.8-Flash-Next の 4 GPU 推論

Radeon AI PRO R9700 32 GiB を 4 枚使用。ROCm 10.2、Release、全 GPU ペアで P2P が有効な環境。変更前と変更後で外部負荷の混入を排除できなかったため、各値はこの測定での参考値とする。

### Hy4-Flash EXL3-INT8 4 bpw

FP8 Engram、単一要求、最大系列長 49,152、温度 0、seed 1、64 トークン生成。DFly2 は EXL3-INT8 4 bpw で候補数の自動調整を有効にした。prefill はモデルロード後の初回、decode は 63 トークンの経過時間から算出した。入力長 128 と 2,048 の decode は同一プロセスの 2 回目、32,768 は 1 回目である。

| 並列構成 | 方式 | 入力長 | 初回 prefill（秒） | decode（tok/s） | decode 増減 | greedy ID |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TP4/EP1 | AR | 128 | 3.55 → 3.40 | 50.37 → 54.39 | +8.0% | 64/64 |
| TP4/EP1 | DFly2 | 128 | 2.47 → 3.45 | 78.12 → 93.33 | +19.5% | 64/64 |
| TP2/EP2 | AR | 128 | 3.86 → 3.52 | 45.73 → 50.66 | +10.8% | 64/64 |
| TP2/EP2 | DFly2 | 128 | 13.19 → 4.41 | 25.31 → 47.72 | +88.6% | 64/64 |
| TP4/EP1 | AR | 2,048 | 32.54 → 30.81 | 41.88 → 48.29 | +15.3% | 64/64 |
| TP4/EP1 | AR | 32,768 | 267.42 → 180.72 | 33.56 → 39.14 | +16.6% | 64/64 |

### Qwen3.8-Flash-Next EXL3-INT8 4 bpw

PLE-Ngram4、TP=1・EP=4。固定入力による `shelf-bench tg --mode forward --tokens 32 --warmup 1` の wall tok/s。入力長は生成開始位置を表す。

| KV 形式 | 入力長 | 変更前（tok/s） | 変更後（tok/s） | 増減 |
| --- | ---: | ---: | ---: | ---: |
| `bf16` | 128 | 33.92 | 36.68 | +8.1% |
| `rotg4:k4v4` | 128 | 33.44 | 35.94 | +7.5% |
| `fp8` | 128 | 34.21 | 36.85 | +7.7% |
| `bf16` | 32,768 | 32.04 | 34.14 | +6.6% |
| `rotg4:k4v4` | 32,768 | 28.01 | 29.62 | +5.7% |
| `fp8` | 32,768 | 32.00 | 34.18 | +6.8% |

表は先の TP 実装も含む更新全体の比較である。FP8・32,768 を直前の TP 実装と直接比較すると 33.91 → 34.18 tok/s だった。

この直前のビルドを基準にすると、FP8・2,048 トークンの単発 prefill は 3.1910 → 4.0944 秒で、通常生成は両版とも EOS までの 8 ID が一致した。MTP も両版で 10 ID が一致した。この FP8 入力は実行方式間で出力が分岐する。

21 トークンの英文、ROTG4 K4V4、候補数 2 の MTP は、`--serve-stdio` の同一プロセスで 1 回ウォームアップ後、5 回の中央値が 79.58 → 80.53 tok/s だった。最初から最後の token 通知までの 63 区間を計測し、両版の各試行と通常生成の 64 ID が一致した。単発プロセスの decode は 70.20 → 58.82 tok/s だった。

#### 2026-12-06 連続 HIP Graph・`shared_expert` 単一オーナー集約・`lm_head` 4 分割・`--backbone-tp 2` ハイブリッド（`rotg4:k4v4` 主軸）

Radeon AI PRO R9700 32 GiB × 4（同一 PCIe スイッチペア `[0,1]` / `[2,3]`、全方向 P2P 有効、ROCm 10.2、Release）、`Qwen3.8-Flash-Next` EXL3-INT8 4 bpw、`rotg4:k4v4` KV での実測比較である。`tg` は `shelf-bench tg --mode greedy --tokens 32 --warmup 4` の `wall tok/s`（括弧内は p50 `gpu tok/s`）、`--serve-stdio` はウォームアップ後 3 回の中央値（`prompt=128`, `max_new=64`, `ignore_eos=true`）を示す。同一ホスト上に他ジョブが並走していた区間を含むため参考値として記録する。

| 条件（`rotg4:k4v4`） | 変更前（`EP=4`） | backbone 複製（`--ep 4 --backbone-tp 1`） | backbone ペア内分割（`--ep 4 --backbone-tp 2`） | 変更前比（最速） |
| --- | ---: | ---: | ---: | ---: |
| `tg c=1, ctx=128`（greedy） | 27.67 tok/s | **49.79**（p50 **52.64**） | **52.25**（p50 **55.33**） | **1.89x**（p50 **2.00x**） |
| `tg c=1, ctx=32768`（greedy） | 23.36 tok/s | **39.53**（p50 **41.09**） | **41.64**（p50 **43.54**） | **1.78x**（p50 **1.86x**） |
| `--serve-stdio c=4, ctx=128`（集約 / 1 req） | 144.41 / 36.10 | **167.36** / **41.84** | **177.79** / **44.45** | **1.23x**（**+23.1%**） |
| `--serve-stdio c=1, MTP K=2`（`tok/s` / `round_ms`） | 61.86 / 37.41 ms | **70.20** / **26.74 ms** | 53.03\* / **27.10 ms** | **1.13x**（round **-28.5%**） |

\* `MTP K=2` の 1 ラウンド所要時間（`round_ms`）は変更前 `37.41 ms` → backbone 複製 `26.74 ms`（`-28.5%`）・backbone ペア内分割 `27.10 ms`（`-27.6%`）と大幅に短縮した。backbone ペア内分割 の `tok/s` が低いのは合成入力 `prompt_128` での生成分岐により採択率が低下したためである。

- **連続 HIP Graph アブレーション（`tg c=1, ctx=128, rotg4:k4v4`）**: `SHELF_TP_CONTINUOUS_GRAPH=0` → `1` で backbone 複製 は `30.98 → 49.79 tok/s`（`-12.20 ms/tok`、`1.61x`）、backbone ペア内分割 は `28.61 → 52.25 tok/s`（`-15.82 ms/tok`、`1.83x`）。ホスト同期のままでは backbone ペア内分割 が `2.67 ms/tok` 遅くなるが、2 系統のバリアを含む連続グラフにより backbone 複製 を `+0.95 ms/tok`（`+4.9%`）上回り、KV 予約容量も `+774 MB/GPU`（KV head 半減と合わせて実効文脈上限 2 倍超）に拡張される。

同じ `tg` 条件での再測定では、連続グラフを無効から有効にすると、backbone 複製で 31.31 から 51.90 tok/s、ペア内分割で 29.56 から 53.83 tok/s だった。

日本語 512 トークンのうち 128 トークンを prefill し、383 位置で全 248,320 語彙を比較した。backbone 複製を参照としたペア内分割の平均 KL は、融合有効同士で 0.01532、無効同士で 0.01491 だった。複製構成で融合だけを切り替えた場合は 0.01552 だった。融合無効で同じ単一トークンを入力し、第 1 層の GDN の QKV 投影をランク間で連結すると、10,240 要素のうち 10,238 要素が一致し、残る 2 要素はそれぞれ BF16 の 1 ULP 差だった。

<a id="flash-next-hc-quant"></a>

48 層 `qwen4_exp`（`Qwen3.8-Flash-Next`、4× R9700・`rotg4:k4v4`）での実測検証では、`--hc-quant-min-layer` `24` / `20` / `0` のいずれも英日平均 KL（`0.0591`〜`0.0675`）・Top-1 一致率（`87.2%`〜`90.2%`）で品質基準（`KL <= 0.015` かつ `TOP1 >= 95%`）を満たさず、非 Megakernel 経路では `tg` 速度も FP16 基準（`49.79 tok/s`）を上回らなかったため、自動適用の対象外としている。

[配置と起動方法](../user/multi-gpu.md)

## 2026-12-07 Qwen4-35B-A3B EXL3-INT8 4 bpw 長文脈 Prefill（`qsa_sparse` WMMA・単一パス QSA Indexer、R9700 × 1）

Radeon AI PRO R9700（`gfx1201`）1 枚、ROCm 10.2、Release、HIP Graph 有効、`Qwen4-35B-A3B` EXL3-INT8 4 bpw、`rotg4:k4v4` KV、`--prefill-chunk 2048`、`shelf-bench pp --mode forward`（`warmup 1`、`runs 3`、`65536` 以上は `runs 2`）および `shelf-bench qsa-select --top-k 512` の実測比較である。

- `qsa_sparse.hip` に `gfx1201` 向け Wave32 `16×16×16` BF16 WMMA の Prefill 専用カーネル（`qsa_sparse_prefill_wmma_kernel`、LDS `<= 32 KiB`、全テンプレート `vgpr_spill=0` / `sgpr_spill=0` / `private=0`）を追加し、`splits == 1`・`rows >= 64` の `rotg4:k4v4`（直交回転領域での直接復号・エピローグ 1 回逆変換）・`bf16`・`fp8` で自動適用した。
- `qsa.hip` と `qsa_dispatch.hip` でスコア計算（`qsa_score_wmma_kernel` / `qsa_score_slices_kernel`）をレジスタ常駐 0-LDS・0-barrier 化し、単一パス 3-pass Radix Top-K + wave-ballot マスク出力（`qsa_topk_single_pass_kernel`、LDS `8,320 B`、`spill=0`）と既存 64 MiB `qsa_scores` 内での動的行タイリングにより、8,192 ブロック単位の分割と union merge を廃止した。

### 長文脈 Prefill（`shelf-bench pp`、`rotg4:k4v4`、`chunk=2048`、中央値）

| 入力長（tokens） | 変更前（tok/s / ms） | 変更後（tok/s / ms） | 増減 |
| --- | ---: | ---: | ---: |
| `2,048` (`2Ki`) | 7,744.50 / 264.45 ms | 7,599.46 / 269.49 ms | -1.9% |
| `16,384` (`16Ki`) | 6,025.78 / 2,718.99 ms | **6,408.96** / **2,556.42 ms** | **+6.4%** |
| `32,768` (`32Ki`) | 5,261.67 / 6,227.68 ms | **6,388.20** / **5,129.46 ms** | **+21.4%** |
| `65,536` (`64Ki`) | 4,539.87 / 14,435.64 ms | **6,363.01** / **10,299.53 ms** | **+40.2%** |
| `131,072` (`128Ki`) | 3,966.08 / 33,048.24 ms | **6,218.77** / **21,076.85 ms** | **+56.8%** |

`16Ki`・`32Ki` は外部負荷なし（同一ホスト単独計測）、`64Ki`・`128Ki` は共有ホスト上での計測値（`128Ki` の別回再測定は中央値 `6,001.27 tok/s`、`run=0` `6,141.12 tok/s`）である。

### QSA Indexer マイクロベンチ（`shelf-bench qsa-select`、`rows=2048`、`top_k=512`、p50）

| ブロック数（文脈長） | 変更前 score / topk（µs） | 変更後 score / topk（µs） | score 倍率 | topk 倍率 | 合計倍率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `4,096` (`16Ki`) | 1,343.47 / 375.02 | **120.62** / **140.41** | **11.1×** | **2.67×** | **6.58×** |
| `8,192` (`32Ki`) | 2,963.63 / 593.74 | **238.65** / **261.60** | **12.4×** | **2.27×** | **7.11×** |
| `16,384` (`64Ki`) | 6,154.10 / 1,373.92 | **532.00** / **498.07** | **11.6×** | **2.76×** | **7.31×** |
| `32,768` (`128Ki`) | 13,265.72 / 2,825.63 | **1,187.26** / **967.37** | **11.2×** | **2.92×** | **7.47×** |

### パリティ・精度非回帰（`rotg4:k4v4`）

- **Decode パリティ（`temperature 0`, `seed 1`, 32 トークン生成、変更前対変更後）**: 入力長 `16,384`（`16Ki`）および `130,944`（`128Ki`）の両条件で `32/32` ID 完全一致。
- **Prefix Cache パリティ（変更後 `--prefix-cache 1` ヒット対 `--prefix-cache 0` ミス）**: `16Ki`（`hits=1, restores=1`）および `128Ki`（`hits=1, restores=1`）の両条件で `32/32` ID 完全一致。
- **長文脈 Logits 比較（変更前対変更後、`shelf-bench quality`, `chunk=2048`）**: `context=18,432`（`128` 位置）で `KL=0.006155`・Top-1 一致 `97.66%`、`context=34,816`（`64` 位置）で `KL=0.000021`・Top-1 一致 `100.00%`。
- **BF16 参照 KLD（8 ケース・20,841 位置）**: 平均 KL `0.027644`（中央値 `0.000304`）、Top-1 一致率 `95.55%`、PPL `1.8918`（参照 `1.8810`、`+0.57%`）で非回帰を確認。

## 2026-12-06 Qwen4-35B-A3B EXL3-INT8 4 bpw Verify / BatchDecode Megakernel `M <= 64` 拡張・DFlash2 適応バッチ制御（R9700 × 1 / × 2）

Radeon AI PRO R9700（`gfx1201`）1 枚および同一 PCIe スイッチ接続の 2 枚、ROCm 10.2、Release、HIP Graph 有効、`Qwen4-35B-A3B` EXL3-INT8 4 bpw、`rotg4:k4v4` KV 主軸、`code` プロンプト、256 トークン生成、`temperature 0`、`--prefix-cache 0` での同一環境ペア実測比較である。

- `ROTG4` KV の `Verify` / `BatchDecode` Megakernel 上限を `2 <= M <= 64` へ拡張（`16` 行タイル + `M > 16` の `32` 行 EXL3 重み再利用、`LDS = 15,776 B <= 32 KiB`、全テンプレート `spill = 0`）。`BF16` KV 単一 `Verify` は `2 <= M <= 8` 維持。
- 複数要求同時実行（`c > 1`）の DFlash2 で `c * (K + 1) <= 64` の Megakernel 行数予算に合わせた `K` 上限適用、TP=2 での `--dflash2-adaptive` 有効化、チェーン検証時の不要 `key_journal` 無効化による Verify Megakernel 適用、および複数要求の適応 DFlash2 での HIP Graph 再キャプチャの抑制を統合した。
- DFlash2 は `c=1` で固定幅、複数要求で `--dflash2-adaptive` を使用した。セッション上限は各測定プロセスの最大同時要求数に合わせ、最大 8 要求以上のプロセスでは `--working-set-reserve-gib 2` を指定した。共有 GPU ホスト上の測定であり、参考値として記録する。

### 継続バッチ（`--serve-stdio`、`rotg4:k4v4`、`code`、256 tokens、上段: `tok/s / user`・下段括弧内: 集約 `total tok/s`）

#### TP=1（R9700 × 1）

| モード | `c=1` (変更前 → 後) | `c=2` | `c=4` | `c=8` | `c=16` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `NO-MTP` | 120.90 → 120.47<br>(120.90 → 120.47, -0.4%) | 97.87 → 96.92<br>(195.74 → 193.84, -1.0%) | 72.14 → 71.31<br>(288.54 → 285.24, -1.1%) | 54.70 → 54.29<br>(437.62 → 434.34, -0.7%) | 36.43 → 36.21<br>(582.93 → 579.40, -0.6%) |
| `MTP K=2` | 156.76 → 156.06<br>(156.76 → 156.06, -0.4%) | 127.65 → **127.94**<br>(255.29 → **255.88**, +0.2%) | 86.42 → **86.54**<br>(345.69 → **346.16**, +0.1%) | 47.85 → **51.16**<br>(382.79 → **409.32**, **+6.9%**) | 24.90 → **31.60**<br>(398.35 → **505.58**, **+26.9%**) |
| `DFlash2 FP8` (`c>=2` 適応) | 130.13 → 130.08<br>(130.13 → 130.08, -0.0%) | 73.69 → **107.23**<br>(147.38 → **214.47**, **+45.5%**) | 47.61 → **60.30**<br>(190.46 → **241.19**, **+26.6%**) | 32.83 → **38.27**<br>(262.61 → **306.19**, **+16.6%**) | 21.10 → **24.57**<br>(337.52 → **393.18**, **+16.5%**) |

#### TP=2 / EP=2（R9700 × 2、P2P 有効）

| 構成 | モード | `c=1` (変更前 → 後) | `c=4` | `c=8` | `c=16` |
| --- | --- | ---: | ---: | ---: | ---: |
| **TP=2** | `NO-MTP` | 132.95 → **134.04**<br>(132.95 → **134.04**, +0.8%) | 87.37 → **88.48**<br>(349.48 → **353.93**, +1.3%) | 69.30 → 69.29<br>(554.41 → 554.33, -0.0%) | 46.76 → 46.42<br>(748.21 → 742.79, -0.7%) |
| **TP=2** | `MTP K=2` | 145.50 → 144.87<br>(145.50 → 144.87, -0.4%) | 74.49 → **74.71**<br>(297.97 → **298.85**, +0.3%) | 40.49 → **47.22**<br>(323.94 → **377.75**, **+16.6%**) | 21.24 → **26.95**<br>(339.81 → **431.19**, **+26.9%**) |
| **TP=2** | `DFlash2 FP8` (`c>=4` 適応) | 89.01 → **121.76**<br>(89.01 → **121.76**, **+36.8%**) | — → **58.47**<br>(— → **233.89**) | — → **37.47**<br>(— → **299.78**) | — → **24.83**<br>(— → **397.35**) |
| **EP=2** | `NO-MTP` | 131.69 → **131.94**<br>(131.69 → **131.94**, +0.2%) | 89.17 → 88.63<br>(356.69 → 354.51, -0.6%) | 70.24 → 69.73<br>(561.95 → 557.84, -0.7%) | 47.65 → 47.27<br>(762.42 → 756.30, -0.8%) |
| **EP=2** | `MTP K=2` | 136.58 → 133.79<br>(136.58 → 133.79, -2.0%) | 73.70 → 73.49<br>(294.79 → 293.96, -0.3%) | 38.00 → **46.31**<br>(303.99 → **370.51**, **+21.9%**) | 19.66 → **27.18**<br>(314.56 → **434.81**, **+38.2%**) |

### 補助測定・回帰確認・パリティ

- **補助 `gsm8k`（TP=1、`rotg4:k4v4`、256 tokens）**: `NO-MTP` `c=1` 119.15 / `c=4` 70.02（集約 280.09）、`MTP K=2` `c=1` 161.57 / `c=4` 85.56（集約 342.22）、`DFlash2 FP8 --dflash2-adaptive` `c=1` **168.39** / `c=4` **64.25**（集約 **257.00**）tok/s。
- **`bf16` KV 非回帰スモーク（TP=1、`MTP K=2`、`c=1`、128 tokens）**: 169.47 → **170.64 tok/s**（+0.7%、128/128 ID 完全一致）。
- **greedy パリティ**: `NO-MTP` は TP=1 `c=1, 2, 4, 16`、TP=2 `c=1, 4, 16`、EP=2 `c=1, 4, 8, 16` の全要求で 256/256 ID が変更前後で完全一致。`MTP K=2` の小バッチでは、測定した TP=1 の `c=1, 2, 4`、TP=2 と EP=2 の `c=1, 4` で全要求が完全一致した。従来の標準経路から Verify Megakernel に切り替わる条件では生成 ID が途中で分岐した。標準経路と同一入力を比較した合成重みの試験では、`M=24, 32, 48, 64` で logits のコサイン類似度が 0.99994 以上だった。

各要求に同じ入力（下記、チャットテンプレート適用後 46 トークン）を与え、最初の検証で入力トークン・位置・バッチ形状が一致する行の全語彙 logits を、融合経路と標準 Verify で比較した。表は行ごとのコサイン類似度の最小値、logits の最大絶対差、最大値を取るトークンが一致した行数を示す。同一プロンプトを繰り返した行を含む。標準 Verify への切り替えは検証 forward だけに適用し、チャンクの分け方をそろえた。

> Write a complete Python implementation of an LRU cache using a doubly linked list and hash map with O(1) get and put operations, including type annotations and unit tests.

| 検証方式 | 構成 | 同時要求数 | 検証行数 | 最小コサイン類似度（全体 / 採用列） | 最大絶対差（全体 / 採用列） | 最大トークン一致行数（全体 / 採用列） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MTP K=2 | TP=1 | 16 | 48 | 0.991883 / 0.991883 | 1.599 / 1.599 | 48/48 / 48/48 |
| MTP K=2 | TP=2 | 16 | 48 | 0.982798 / 0.988124 | 2.290 / 2.080 | 48/48 / 32/32 |
| MTP K=2 | EP=2 | 16 | 48 | 0.886835 / 0.934726 | 6.173 / 4.654 | 32/48 / 16/16 |
| DFlash2 FP8 適応 | TP=1 | 2 | 12 | 0.935541 / 0.997071 | 4.852 / 0.878 | 10/12 / 4/4 |
| DFlash2 FP8 適応 | TP=1 | 8 | 48 | 0.934769 / 0.992067 | 5.826 / 1.512 | 48/48 / 16/16 |
| DFlash2 FP8 適応 | TP=2 | 1 | 6 | 0.959591 / 0.993339 | 2.682 / 1.287 | 5/6 / 2/2 |
| DFlash2 FP8 適応 | TP=2 | 4 | 24 | 0.968233 / 0.988670 | 3.466 / 1.833 | 24/24 / 8/8 |

TP=2・EP=2 の Verify Megakernel AllReduce は `tp_allreduce_bf16_rows_f32` で `own + peer` を FP32 合算したまま `hyper_apply` へ渡すよう修正し、標準経路の `tp_sum_hyper_apply_bf16_kernel` と精度をそろえた（TP=2 全 3 条件で最大絶対差または一致行数が改善）。全 7 条件のうち投機検証で実際に採用される先頭列（延べ 126 行）では最大トークンが **126/126 完全一致**し、TP=1・TP=2 の全 6 条件で最小コサイン類似度 `0.988` 以上となった。最大トークンが分岐した行はすべて直前トークンで既に棄却が確定した候補後続行に限られる。

また、標準 Verify 同士でもバッチサイズや TP 構成を変えると同程度以上の変動が生じる（標準 Verify TP=1 DFlash2 `c=2` 対 `c=8`: 最小コサイン類似度 `0.923351`・最大絶対差 `7.065`、標準 Verify EP=2 MTP `c=4` 対 `c=8`: `0.928876`・`4.609`、標準 Verify TP=1 DFlash2 `c=2` 対 TP=2 `c=1`: `0.917875`・`5.842`、標準 Verify TP=2 DFlash2 `c=1` 対 `c=4`: `0.970988`・`2.937`・一致 `5/6`）。一方、融合経路同士のバッチ間変動は TP=1 DFlash2 `c=2` 対 `c=8` で `0.978890`・`2.938`、EP=2 MTP `c=4` 対 `c=16` で `0.980521`・`2.370`（先頭 `j=0` は全 248,320 語彙で完全一致）だった。標準 Verify 同士の同一条件再実行では最大絶対差が 0 で、TP=1 DFlash2 は標準経路で GDN チャンク検証を無効にしても融合経路との最大絶対差は 4.852 だった。別途、異なるコード入力を使った 32 トークン生成（7 条件・延べ 63 要求）では、標準 Verify との全 ID 一致が 12/63 要求、非投機 `NO-MTP` 基準との全 ID 一致は融合経路が **9/63** 要求（平均先頭一致長 8.31〜14.50）、標準 Verify が **4/63** 要求（同 7.94〜13.70）だった。

## 2026-12-06 Qwen4-35B-A3B EXL3-INT8 4 bpw TP=1 / TP=2 / EP=2 Megakernel 最適化（R9700 × 1 / × 2）

Radeon AI PRO R9700（`gfx1201`）1 枚および同一 PCIe スイッチ接続の 2 枚、ROCm 10.2、Release、HIP Graph 有効、`Qwen4-35B-A3B` EXL3-INT8 4 bpw、`temperature 0`、`--prefix-cache 0` での同一環境ペア実測比較である。

以下は最適化の開発時に測定した値である。現行版では BatchDecode は両 KV 形式とも 16 行まで、Verify は BF16 が 8 行まで、ROTG4 が 16 行までを融合する。表の投機生成には、この上限の確定前の計測を含む。

### 継続バッチ（`--serve-stdio`、`real4_256`、128 tokens、集約 decode tok/s）

| 構成 | KV 形式 | モード | `c=1` (変更前 → 後) | `c=4` | `c=8` | `c=16` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **TP=1** | `bf16` | `NO-MTP` | 125.50 → 124.20 | 255.11 → **276.47** (+8.4%) | 347.02 → **417.40** (+20.3%) | 414.97 → **536.47** (+29.3%) |
| **TP=1** | `rotg4:k4v4` | `NO-MTP` | 121.25 → 119.49 | 248.97 → **272.45** (+9.4%) | 322.32 → **404.94** (+25.6%) | 360.75 → **523.46** (+45.1%) |
| **TP=1** | `bf16` | `--mtp --mtp-drafts 2` | 182.19 → **187.95** (+3.2%) | 306.44 → **371.92** (+21.4%) | — | — |
| **TP=1** | `bf16` | `DFlash2 FP8` (`K=7`) | 104.16 → **106.01** (+1.8%) | — | — | — |
| **TP=2** | `bf16` | `NO-MTP` | 134.60 → **137.08** (+1.8%) | 306.54 → **347.98** (+13.5%) | 416.30 → **559.38** (+34.4%) | 437.35 → **707.92** (+61.9%) |
| **TP=2** | `rotg4:k4v4` | `NO-MTP` | 128.69 → **134.00** (+4.1%) | 307.11 → **343.94** (+12.0%) | 407.11 → **538.06** (+32.2%) | 435.62 → **691.24** (+58.7%) |
| **TP=2** | `bf16` | `--mtp --mtp-drafts 2` | 122.44 → **126.50** (+3.3%) | 210.50 → **277.57** (+31.9%) | — | — |
| **EP=2** | `bf16` | `NO-MTP` | 44.59 → **133.86** (3.00×) | 226.42 → **352.77** (1.56×) | 276.11 → **561.71** (2.03×) | 391.47 → **718.17** (1.83×) |
| **EP=2** | `rotg4:k4v4` | `NO-MTP` | 42.58 → **130.35** (3.06×) | 216.11 → **339.66** (1.57×) | 266.06 → **547.43** (2.06×) | 379.87 → **706.18** (1.86×) |
| **EP=2** | `bf16` | `--mtp --mtp-drafts 2` | 90.34 → **123.42** (1.37×) | 202.04 → **269.44** (1.33×) | — | — |

### 単発 `shelf-bench`（`tg` 64 tokens / `pp` 3 回中央値、tok/s）

| 構成 | `tg bf16 ctx=128` | `tg bf16 ctx=32768` | `tg rotg4 ctx=128` | `tg rotg4 ctx=32768` | `pp2048 bf16` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TP=1** | 126.20 → 124.96 | 118.19 → 117.05 | 122.04 → 116.47 | 111.37 → **112.61** | 7,698.21 → **7,700.12** |
| **TP=2** | 133.37 → **138.49** (+3.8%) | 125.71 → **128.22** (+2.0%) | 128.20 → **132.98** (+3.7%) | 121.12 → **126.04** (+4.1%) | 8,922.89 → 8,909.29 |

継続バッチの 31 条件で、各バッチの先頭要求の最初の 16 ID が変更前後で一致した。単発の 128 トークン入力では、開発時の TP=2 BF16 は通常生成・MTP とも TP=1 BF16 と 32 ID が一致した。EP=2 BF16 では途中で生成が分岐した。測定中に外部負荷を検出しており、速度は参考値とする。

### 行数制限を適用した構成での再測定

TP=1、`--serve-stdio`、同時要求数 1、256 トークン入力、64 トークンの greedy 生成を同じ GPU で比較した。1 回ウォームアップした後の 3 回の中央値は BF16 KV で 62.50 → 66.96 tok/s、ROTG4 K4V4 で 48.91 → 48.08 tok/s だった。両形式とも 3 回すべてで変更前後の 64 ID が一致した。外部負荷が検出されたため、約 1% の変動の原因はこの測定では特定できない。

BF16 KV の継続バッチでは、4 種類の 256 トークン入力を 4 回ずつ並べて 16 要求を同時実行した。TP=2・EP=2 とも、各要求が生成した 16 ID は同じ構成で単独実行した結果とすべて一致した。

単発生成では、同じ 128 トークンの入力から BF16 KV・温度 0・prefix cache 無効で 32 トークン生成した。表は通常生成と先頭から連続して一致した ID 数を示す。MTP は候補 2 個、DFlash2 は FP8 ドラフターで候補 7 個、いずれも既定の並列検証を使った。

| 構成 | MTP | DFlash2 |
| --- | ---: | ---: |
| TP=1 | 12/32 | 26/32 |
| TP=2 | 16/32 | 16/32 |
| EP=2 | 16/32 | 32/32 |

この短い試行での通常生成は TP=1、TP=2、EP=2 の順に 57.93、50.34、34.12 tok/s だった。構成ごとに別の時間帯に測定しており、速度は共有負荷下の参考値である。

同じ入力で ROTG4 K4V4 の MTP を比較した場合、通常生成との先頭一致は TP=2 で 12/32、EP=2 で 32/32 だった。候補を 1 行ずつ検証する設定は [複数 GPU の使い方](../user/multi-gpu.md) を参照。

## Qwen4-35B-A3B の QSA prefix cache 容量

R9700 1 枚、ROCm 10.2、Release、HIP Graph 有効。Qwen4-35B-A3B EXL3-INT8 4 bpw を
`--serve-stdio --max-concurrent-requests 4 --max-num-batched-tokens 2048 --kv-cache-dtype rotg4:k4v4 --prefix-cache 1`
で起動したときの `MEMORY_PLAN` の表示値。KV 予算のトークン数は全要求の合計である。

| 最大系列長 | Prefix cache VRAM（変更前 → 変更後） | 削減した QSA 領域 | KV 予算（変更前 → 変更後） |
| ---: | ---: | ---: | ---: |
| 131,072 | 0.55 → 0.24 GiB | 320 MiB | 2,406,384 → 2,468,064 トークン |
| 524,288 | 1.49 → 0.24 GiB | 1,280 MiB | 2,036,240 → 2,282,960 トークン |

1,920 トークンで確定する QSA キーは 10 層 × 480 ブロック × 128 要素 × 2 バイトで、
保存・復元でそれぞれ 1.17 MiB を転送する。ホストの checkpoint 容量は最大系列長で決まる。
[境界状態の保存と復元](../developer/prefix_cache.md#checkpoint-store)

## Qwen4-35B-A3B の TP=2（2 枚の R9700）

Qwen4-35B-A3B EXL3-INT8 4 bpw を、同じ PCIe スイッチに接続した Radeon AI PRO R9700 2 枚で計測した。ROCm 10.2、Release、HIP Graph 有効。実行環境の監視で外部負荷の混入を排除できなかったため、表の値は参考値とする。単位は tok/s。Prefill は 1 回ウォームアップした後の 3 回の中央値、Decode は 2 回ウォームアップした後の 64 トークンの GPU 時間から求めた。継続バッチは 256 トークンの散文を入力し、128 トークン生成時の最初の応答から最後の応答までの集約速度を示す。Prefill チャンクは変更前 512、変更後 2,048。

| 条件 | BF16 変更前 | BF16 変更後 | ROTG4 K4V4 変更前 | ROTG4 K4V4 変更後 |
| --- | ---: | ---: | ---: | ---: |
| Prefill 2,048 | 6,165.51 | 8,927.68 | 6,110.37 | 8,846.56 |
| Prefill 8,192 | 5,809.47 | 8,211.75 | 5,682.11 | 8,086.58 |
| Decode 文脈 32,768 | 58.48 | 123.30 | 48.43 | 118.14 |
| 継続バッチ c=1 | 42.20 | 132.88 | 40.73 | 129.06 |
| 継続バッチ c=2 | 77.02 | 203.86 | 74.22 | 202.58 |
| 継続バッチ c=4 | 144.75 | 304.99 | 139.26 | 307.57 |
| 継続バッチ c=8 | 249.61 | 317.44 | 243.20 | 406.68 |
| 継続バッチ c=16 | 413.06 | 512.75 | 401.63 | 434.26 |

32,768 トークンを入力した継続バッチ（同時数 1・2・4）では、通常生成・MTP とも各要求の先頭 16 ID が TP=1 に一致した。128 トークンの散文から 32 ID を生成した単発試験では、ROTG4 の TP=1 と TP=2 に分岐があった。

起動例は [マルチ GPU の使い方](../user/multi-gpu.md) を参照。

## 2026-12-06 Qwen4-35B-A3B EXL3-INT8 4 bpw 継続バッチ (`BatchDecode`/`Verify` M<=16) および長文脈 QSA 最適化（R9700）

R9700 1 枚（`gfx1201`）、ROCm 10.2、Release、`Qwen4-35B-A3B` EXL3-INT8 4 bpw、`temperature 0`、`--prefix-cache 0` での実測比較である。`Verify` / `BatchDecode` Megakernel の `M <= 16`（`ROTG4` KV は `M <= 16`、`BF16` KV は単一 `Verify` `M <= 8`・継続バッチ / 複数 `Verify` `M <= 7`）・HIP Graph `R <= 16` 拡張、および `QsaSparseRotG4Compact`（`q_per_kv=8` + 直交 ROTG4）・`qsa_dispatch.hip` ウィンドウ上限化を組み合わせている。

### 継続バッチ（`--serve-stdio`、`real4_256`、`128 tokens`、集約 decode tok/s）

| KV 形式 | モード | `c=1` (基準 → 後) | `c=2` | `c=4` | `c=8` | `c=16` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `bf16` | `NO-MTP` | 119.51 → **121.29** (1.01x) | 140.83 → **174.62** (**1.24x**) | 223.83 → **240.26** (1.07x) | 325.61 → **329.97** (1.01x) | 376.99 → **391.01** (1.04x) |
| `bf16` | `--mtp --mtp-drafts 2` | 159.91 → **174.17** (1.09x) | 210.78 → **223.10** (1.06x) | 274.81 → **285.37** (1.04x) | 426.18 → **445.51** (1.05x) | 428.40 → **453.39** (1.06x) |
| `rotg4:k4v4` | `NO-MTP` | 115.15 → **115.20** (1.00x, 単独再計測) / 46.82\* → **115.84** | 61.64\* → **169.98** | 115.28\* → **231.18** | 210.50\* → **299.44** | 247.84\* → **336.69** |
| `rotg4:k4v4` | `--mtp --mtp-drafts 2` | 77.78\* → **157.23** | 97.65\* → **211.37** | 164.24\* → **257.55** | 207.59\* → **375.74** | 253.04\* → **384.60** |

`*`: 基準側一括計測のうち後半に実行した `rotg4:k4v4` 区間は並行 CPU/GPU 負荷による干渉を受けており、単独再計測では `c=1 NO-MTP` は変更前 `115.15` → 変更後 `115.20 tok/s`（`bf16` は `119.20` → `119.23 tok/s`）で単発 decode 経路の速度は同等である。干渉なし時の先行基準値（`--mtp` 検証節 `c=1/2/4`：`NO-MTP` `112.54 / 131.78 / 213.01`、`MTP K=2` `157.72 / 199.43 / 248.69 tok/s`）との比較でも、`c=2`（**1.29x** `NO-MTP` / **1.06x** `MTP K=2`）および `c=4`（**1.09x** `NO-MTP` / **1.04x** `MTP K=2`）で `BatchDecode` / 複数リクエスト `Verify` Megakernel による高速化を確認している。

### 長文脈 `rotg4:k4v4` QSA（`shelf-bench tg` / `pp`、`--prefill-chunk 4096`）

| 文脈長 | 非 Megakernel `tg` (`mk=0`, tok/s) | Megakernel `tg` (`mk=1`, tok/s) | `pp` (tok/s) | `mk=0` launch 数/step |
| --- | ---: | ---: | ---: | ---: |
| `8192` | 41.85 → **69.59** (**1.66x**) | 107.62 → 105.64 | 5,946.59 → 5,773.47 | `-` |
| `32768` | 19.18 → **55.51** (**2.89x**) | 106.26 → 105.58 | 4,681.31 → 4,560.24 | `1,554` (`fallback=0`) |
| `65536` | 27.84 → **48.70** (**1.75x**) | 55.12 → **105.06** (**1.91x**) | 4,183.25 → 4,174.96 | `-` |
| `131072` | 21.47 → **46.82** (**2.18x**) | 105.41 → 103.77 | 3,422.56 → **3,761.97** (1.10x) | `1,614` (`fallback=0`) |

再現例:

```bash
build/shelf-compute --model-dir "$MODEL" --serve-stdio --max-seq-len 2048 \
  --max-num-batched-tokens 512 --max-concurrent-requests 16 --device 0 \
  --kv-cache-dtype rotg4:k4v4 --prefix-cache 0 --mtp --mtp-drafts 2
SHELF_QWEN4_35B_MEGAKERNEL=0 build/shelf-bench tg --model-dir "$MODEL" \
  --device 0 --kv-cache-dtype rotg4:k4v4 --mode greedy --context 32768 --tokens 32 --warmup 4
```

## 2026-12-06 Qwen4-35B-A3B EXL3-INT8 4 bpw DFlash2（Verify Megakernel `M=8` 直結）+ Hybrid N-gram（R9700）

R9700 1 枚（`gfx1201`）、ROCm 10.2、Release、`Qwen4-35B-A3B` EXL3-INT8 4 bpw、`--max-seq-len 2048 --temperature 0` での実測比較である（基点 `221af08a` 上での汎用 DFlash2 統合）。`is_causal=true` + `num_target_layers=null` の汎用 `DFlash2DraftModel`（`block_size=8` / `target_layer_ids=[19,23,27,31,35]` / `sliding_window=2048` / `Int8W32` codebook）を `--dflash2-drafts 7` で `qwen4_35b_verify_megakernel_kernel`（`M=8`）へ直接接続し、`MEAN_STREAMS` 4-stream BF16 平均 tap を統合している。

### チェーン検証時の prefill と単一トークン decode

R9700 1 枚、ROCm 10.2、Release、HIP Graph 有効、FP8 drafter、候補数 7、`--max-seq-len 4096 --temperature 0 --prefix-cache 0` で、CLI から 64 トークンを生成した。入力はコード編集プロンプトの ID 列（256 トークンと 1920 トークン）である。修正前と修正後のバイナリを同一ジョブ内で交互に 2 回ずつ実行し、表は 2 回の平均を示す。混入フラグはすべて 0 だった。「修正前」は prefill と単一トークン decode にも検証履歴を渡す構成を指す。

| 入力トークン数 | KV | Prefill 修正前 (ms) | Prefill 修正後 (ms) | Decode 修正前 (tok/s) | Decode 修正後 (tok/s) |
|---:|---|---:|---:|---:|---:|
| 256 | BF16 | 518.4 | 513.3 | 112.40 | 112.08 |
| 256 | ROTG4 K4V4 | 586.4 | 516.0 | 115.66 | 115.36 |
| 1920 | BF16 | 872.2 | 840.4 | 87.33 | 87.19 |
| 1920 | ROTG4 K4V4 | 864.1 | 854.3 | 72.71 | 72.43 |

全条件で修正前後の生成 ID、ラウンド数、受理数が一致した。Decode は ±0.4% 以内で差はなく、prefill の短縮は BF16 KV・入力 1920 の約 3.6% が最大である。同一バイナリでも prefill は 1 回ごとに最大 2 割変動する（256 トークン ROTG4 の修正前は 646.1 / 526.7 ms）ため、入力 256 の差は誤差の範囲である。BF16 KV の非投機 AR は入力 256 で 117.10 tok/s、1920 で 113.72 tok/s で、いずれも投機時と同じ 64 個の ID を生成した。

別に BF16 KV、入力 1920、生成 16 トークンをトレースしたところ、CLI の QSA キー更新に要した GPU 時間は直列カーネル 10 回の 12.848 ms から、並列ブロック処理と件数更新各 10 回の合計 0.076 ms になった。CLI と単一要求の stdio はどちらも修正前後を通じて 7 ラウンドすべてで Verify Megakernel を使用した。

### `--serve-stdio` 定常実測（ウォームアップ後、`--prefix-cache 0 --max-concurrent-requests 1`）

- **計測条件・位置づけ**: 単一 GPU 専有（ホスト内他 GPU 隔離）・ウォームアップ 32 token 除外後の **各 1 試行・短出力（92〜255 dec_tok）参考計測** であり、[methodology.md](methodology.md) §9.2 の 1,024+ token 複数試行・中央値基準ではない。
- **混入フラグの開示**: 計測対象 GPU 自体は単一プロセス専有だったものの、同一ホスト上の他 GPU に管理外プロセスが観測されたため、計測記録上は `contamination_flag=1` が立っている。

| 構成 | KV | `gsm8k` (92 dec_tok) | `code_direct` (255 dec_tok) | `prose_direct` (255 dec_tok) | `verbatim` 編集 (248 dec_tok) |
| --- | --- | ---: | ---: | ---: | ---: |
| ベース（投機なし） | `bf16` | 118.9 tok/s | 118.4 tok/s | 118.4 tok/s | 117.5 tok/s |
| `--mtp --mtp-drafts 2` | `bf16` | 165.7 tok/s | 152.2 tok/s | 136.1 tok/s | 164.5 tok/s |
| DFlash2 BF16 (`--dflash2-drafts 7`) | `bf16` | 171.9 tok/s | 125.7 tok/s | 82.2 tok/s | 158.0 tok/s |
| DFlash2 FP8 (`--dflash2-drafts 7`) | `bf16` | 183.5 tok/s | 128.7 tok/s | 83.4 tok/s | 174.3 tok/s |
| DFlash2 EXL3-INT8 4 bpw | `bf16` | 168.2 tok/s | 126.3 tok/s | 85.4 tok/s | 163.2 tok/s |
| DFlash2 FP8 + `--ngram` | `bf16` | 177.1 tok/s | 127.3 tok/s | 83.5 tok/s | **307.4 tok/s** |
| DFlash2 FP8 + `--ngram` (`rotg4`) | `rotg4:k4v4` | 179.8 tok/s | 98.1 tok/s | 84.3 tok/s | **292.1 tok/s** |
| DFlash2 FP8 + `--dflash2-adaptive --ngram` | `bf16` | **187.1 tok/s** | 137.2 tok/s | 100.6 tok/s | **309.0 tok/s** |

- `DFlash2 FP8 + --dflash2-adaptive --ngram`（全体 303 ラウンド平均）: `DFLASH2_STAGE round=19.374 ms`（`draft_gpu=2.107 ms` / `verify_gpu=16.685 ms`）、`DFLASH2_ACCEPTANCE_RATE=0.450858`、`DFLASH2_EMITTED_PER_ROUND=2.908`、`NGRAM_HITS=35`、`NGRAM_ACCEPTED_DRAFTS=183`（`NGRAM_MEAN_ACCEPTED=5.229`、`NGRAM_DFLASH_SKIPPED=35`）。
- greedy 出力一致性: `gsm8k` と `verbatim` 編集ではベースライン（投機なし）と全構成で greedy 完全一致し、`code_direct`・`prose_direct` では DFlash2 各形式（BF16 / FP8 / EXL3-INT8 / Hybrid / Adaptive）間で完全一致する（ベースラインとは計算順差により分岐する場合がある）。
- 再現構成例（`--serve-stdio` 定常計測）:
  `./build/shelf-compute --model-dir <target-exl3> --dflash2-model-dir <dflash2-fp8> --dflash2-drafts 7 --dflash2-adaptive --ngram --serve-stdio --max-seq-len 2048 --max-concurrent-requests 1 --prefix-cache 0 --kv-cache-dtype bf16`

## 2026-12-06 Qwen4-35B-A3B EXL3-INT8 4 bpw `--mtp` Verify Megakernel・既定 `K=2`（R9700）

R9700 1 枚（`gfx1201`）、ROCm 10.2、Release、`Qwen4-35B-A3B` EXL3-INT8 4 bpw、`temperature 0`、128 tokens 生成、`--prefix-cache 0` での実測比較である。Verify Megakernel（`hc_down + hc_up_mix` 融合・EXL3 ダブルバッファ・MoE tail split-K）、drafter 同期削減、および `Qwen4` 1 層 MTP の既定 `--mtp-drafts 2` を組み合わせている。

| KV 形式 | 条件 | `NO-MTP`（tok/s） | `--mtp --mtp-drafts 2`（tok/s） | 倍率 | 備考 |
| --- | --- | ---: | ---: | ---: | --- |
| `bf16` | 単発 `prose_128`（`--max-seq-len 4096`） | 119.11 | **140.46** | **1.18x** | `mean_acc=1.190` |
| `bf16` | 単発 `prose_2048`（`--max-seq-len 4096`） | 108.85 | **125.63** | **1.15x** | `mean_acc=1.228`・完全一致 128/128 |
| `bf16` | `--serve-stdio` `c=1`（`real4_256`） | 116.54 | **162.45** | **1.39x** | 完全一致 128/128 |
| `bf16` | `--serve-stdio` `c=2`（`real4_256`） | 141.00 | **214.20** | **1.52x** | 集約 decode 速度 |
| `bf16` | `--serve-stdio` `c=4`（`real4_256`） | 224.32 | **280.80** | **1.25x** | 集約 decode 速度 |
| `rotg4:k4v4` | 単発 `prose_128`（`--max-seq-len 4096`） | 114.77 | 112.67 | 0.98x | `mean_acc=0.764`（token 12 分岐差） |
| `rotg4:k4v4` | 単発 `prose_2048`（`--max-seq-len 4096`） | 104.31 | **119.90** | **1.15x** | `mean_acc=1.228`・完全一致 128/128 |
| `rotg4:k4v4` | `--serve-stdio` `c=1`（`real4_256`） | 112.54 | **157.72** | **1.40x** | 完全一致 128/128 |
| `rotg4:k4v4` | `--serve-stdio` `c=2`（`real4_256`） | 131.78 | **199.43** | **1.51x** | 集約 decode 速度 |
| `rotg4:k4v4` | `--serve-stdio` `c=4`（`real4_256`） | 213.01 | **248.69** | **1.17x** | 集約 decode 速度 |

`bf16` の `K=3` / `K=4` では単発 `prose_2048` が 105.68 / 89.75 tok/s（`--serve-stdio` `c=4` が 241.22 / 249.92 tok/s）であり、1 層 MTP では `K=2` が単発・同時処理とも最速だった。`--prefix-cache 1 --mtp-window 4096 --kv-cache-dtype bf16`（`prose_2048`、64 tokens）では `128.98 tok/s`（`mean_acc=1.333`）、`tests/correctness/test_mtp_parity.py`（64 tokens）も `MTP_PARITY: PASS` を確認済み。

再現例（`<MODEL>`・`<IDS>` はモデルおよび入力 ID ファイル）：

```bash
build/shelf-compute --model-dir "$MODEL" --input-ids-file "$IDS" \
  --max-new-tokens 128 --max-seq-len 4096 --device 0 \
  --kv-cache-dtype bf16 --temperature 0 --mtp
```

## 2026-12-04 `--serve-stdio` Prefix Cache インライン境界キャプチャ（Qwen3.8-27B EXL3-INT8 4 bpw）

R9700 1 枚、ROCm 10.2、Release、BF16 KV、`shelf-compute --serve-stdio`（`--max-seq-len 8192 --max-num-batched-tokens 8192 --prefill-chunk 8192 --prefix-cache 1`、1 試行目はウォームアップとし 2・3 試行目の中央値、A/B/B/A 交互測定の中央値）。従来の `tail` 境界（`align_down(N - 1, 16)`）による prefill 2 分割を、インライン境界キャプチャで 1 チャンク化した前後の実測比較である。

| 条件 | 基準版（tok/s） | インラインキャプチャ（tok/s） | 変化率 | TTFT 中央値（ms） |
| --- | ---: | ---: | ---: | ---: |
| `pp2048`（`--prefix-cache 1`） | 2,715.0 | 2,849.6 | +4.96% | 755 → 719 |
| `pp2048` + DFlash2 4 bpw（`--prefix-cache 1`） | 2,643.6 | 2,775.0 | +4.97% | 774 → 738 |
| `pp2047`（非境界、`--prefix-cache 1`） | 2,718.0 | 2,861.4 | +5.28% | 753 → 715 |
| `pp2050`（非境界、`--prefix-cache 1`） | 2,771.1 | 2,751.9 | -0.69% | 744 → 745 |

同一ビルドにおける `--prefix-cache 0` との比較では、`pp2048` は 2,913.5 vs 2,825.9 tok/s（-3.01%、2 境界分 150 MiB の D2H コピーを含む）、`pp2048 + DFlash2` は 2,677.0 vs 2,772.5 tok/s（+3.57%）、`pp2050` は 2,807.0 vs 2,757.4 tok/s（-1.77%）だった。

再現例（`MODEL`・`DRAFT` は各モデルディレクトリ）：

```bash
build/shelf-compute --serve-stdio --model-dir "$MODEL" --device 0 \
  --max-seq-len 8192 --max-num-batched-tokens 8192 --prefill-chunk 8192 \
  --prefix-cache 1 --dflash2-model-dir "$DRAFT"
```

## 2026-12-03 Qwen3.8-27B EXL3-INT8

R9700 1 枚、ROCm 10.2、BF16 KV での実測。pp は 1 チャンクで処理した 3 試行の中央値、tg は文脈 128、greedy 64 トークン。DFlash2 は草稿長 7 のチェーンで、通常デコードと同じ位置の生成 ID は 3.05 / 4.0 bpw が 64/64、3.5 bpw が 7/64（先頭 6 トークンが連続一致）。品質は `cases-v1` の BF16 基準に対する平均 KLD と top-1 一致率である。

| bpw | pp512（tok/s） | pp2048 | pp4096 | tg（tok/s） | DFlash2（tok/s） | KLD | top-1 一致率 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.05 | 2353 | 3020 | 3022 | 37.3 | 81.4 | 0.060103 | 91.15% | 6.2967 |
| 3.5 | 2537 | 3053 | 3015 | 36.1 | 76.1 | 0.037859 | 92.63% | 6.1490 |
| 4.0 | 2576 | 2980 | 2919 | 33.7 | 75.8 | 0.020447 | 94.60% | 6.2025 |

3.05 / 4.0 bpw は `8a9de9c1` のビルドで測定した。3.5 bpw の pp・tg は交互幅 decode を最適化したビルドの値で、`fff998f9` では pp512 / pp2048 / pp4096 が 2211 / 3009 / 2948、tg が 28.2 tok/s だった。DFlash2 の欄と生成 ID の一致数は `fff998f9` の値である。同じビルドの 4.0 bpw の tg は 33.8 tok/s。入力、メモリ使用量、基点との比較、ジョブ ID は [実験記録](../research/20261202/exl3_halfbit_mixed_35bpw.md) を参照。

## Hy-MT3 / PLaMo 3 の 128 次元 paged prefill（2026-12-03）

R9700 1 枚、gfx1201、ROCm 10.2、Release、BF16 KV、16 token/page。従来の行単位の
decode カーネルと、128 次元の BF16 WMMA prefill を比較した。表は `shelf-bench pp` の
GPU 処理速度（tok/s）。各セルは warmup 2 回に続く 5 回の中央値で、
初回は基準版→変更後、再測定は変更後→基準版の順に実行した。

| モデル | 入力 token | 基準版 | 変更後 | 倍率 | 再測定（基準版 → 変更後） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hy-MT3-7B EXL3-INT8 4 bpw mul24 | 512 | 4,287 | 7,702 | 1.80 | 4,261 → 7,763 |
| 同上 | 2048 | 1,893 | 8,555 | 4.52 | 1,888 → 8,659 |
| 同上 | 4096 | 1,016 | 7,800 | 7.67 | 1,017 → 7,783 |
| Hy-MT3-7B BF16 | 2048 | 1,858 | 7,685 | 4.14 | 1,855 → 7,750 |
| PLaMo-3-Translate-8B BF16 | 512 | 3,610 | 5,762 | 1.60 | 3,599 → 5,783 |
| 同上 | 2032 | 1,738 | 5,896 | 3.39 | 1,731 → 5,893 |

PLaMo 3 の長い入力は、ベンチが予約する追加 16 token を含めて上限の 2048 に収めた。
Hy-MT3-7B の公式 FP8 重み（`compressed-tensors`）は両版の HunYuan ローダーが
設定検査で拒否したため、FP8 重みの速度・KL・生成結果は未測定である。

Hy-MT3-7B EXL3 の pp2048 を別途 `rocprofv3 --kernel-trace` で測定した。
warmup 1 回＋計測 1 回、計 64 回の paged attention の合計は 1,794.48 ms から
85.04 ms に、全カーネル時間に占める割合は 82.80% から 18.30% になった。

品質は同じ重み・同じ入力の変更前後を比較した。平均 KL は固定の後続 token を
teacher forcing した 32 位置で計算し、greedy は別途 `shelf-compute --temperature 0`
で最大 32 token を自由生成した。

| モデル | KL の文脈長 | 平均 KL（基準版 → 変更後） | top-1 一致 | greedy の先頭一致 |
| --- | ---: | ---: | ---: | ---: |
| Hy-MT3-7B EXL3 | 512 | 0.00009352 | 32/32 | 32/32 |
| 同上 | 2048 | 0.00012292 | 32/32 | 32/32 |
| 同上 | 4096 | 0.00005253 | 32/32 | 32/32 |
| Hy-MT3-7B BF16 | 256 | 0.00271157 | 32/32 | 32/32 |
| PLaMo-3-Translate-8B BF16 | 256 | 0.00000604 | 32/32 | 17/32 |

BF16 重みの自由生成には Hy-MT3 で 366 token、PLaMo 3 で 268 token の翻訳プロンプトを使った。
PLaMo 3 の 18 token 目では、基準版で ID 58647 と 61683 の logit がともに
38.75 だった。変更後は 38.75 と 39.00 で、後者を選んだ。この例では
「メモリ消費量が多く」と「より多くのメモリを必要とし」に分かれた。

256 次元 head の回帰確認では、同じ R9700・BF16 KV・pp2048・EXL3 4 bpw で
Qwen3.8-27B と Qwen3.6-35B-A3B を測定した。5 回計測の初回と逆順で
Qwen3.8 の基準値が 2,349 / 3,061 tok/s、Qwen3.6 の変更後が 8,876 / 8,552 tok/s
と動いたため、両版を warmup 6 回・実測 9 回で再測定した。中央値はそれぞれ
2,983.55 → 2,961.66 tok/s（−0.73%）、8,844.55 → 8,831.34 tok/s（−0.15%）。
同じ 256 次元・24 query heads / 4 KV heads・2048 行・可視長 2048 の単体計測は
BF16 KV で 2,922.81 → 2,820.19 µs、FP8 KV で 3,112.71 → 3,087.05 µs
（warmup 10、15 サンプル、各 5 起動の p50）だった。

再現例（`MODEL` はチェックポイントのパス、`N` は表の入力 token 数）。

```bash
build/shelf-bench pp --model-dir "$MODEL" --device 0 --prompt-tokens "$N" \
  --prefill-chunk "$N" --mode forward --kv-cache-dtype bf16 --warmup 2 --runs 5
```

## Qwen3.8-Flash-Next 4bpw の CPU 併用（2026-12-03）

R9700 1 枚、Threadripper PRO 3995WX（64 スレッドのプール、decode 規模の層は 32 スレッド）、EXL3-INT8 mul24、各層で VRAM 192・ホスト 320 エキスパート、PLE 表は NVMe、実テキストの prompt。prefill は 2 回目以降の試行で pp512 799〜871 tok/s、pp2048 901〜1,124 tok/s、pp4096 1,343〜1,385 tok/s。greedy decode は ctx0・64 トークン（入れ替えなし、ウォームアップ 4）で平均 31.36 tok/s、1 トークン時間の中央値換算 34.86 tok/s、ctx2048 の prompt 後の 384 トークン（既定の適応キャッシュ）で 29.5〜30.6 tok/s。同じ条件の 2026-12-02 版はそれぞれ 672〜685・23.32・24.7〜26.0 tok/s。共有ホストで同時実行ジョブがあったため範囲で示す。条件・内訳・品質は [CPU 併用 MoE Phase 2 の記録](../research/20261203/cpu_moe_phase2_strata_opt.md) にまとめた。

### 2026-12-02 版

R9700 1 枚、Threadripper PRO 3995WX の 32 スレッド、EXL3-INT8 mul24、各層で VRAM 192・ホスト 320 エキスパート。実行コミット `9f2cbe2b` の greedy decode は ctx0・64 トークンで従来の 11.11 tok/s から 19.79 tok/s、ctx2048・16 トークンで 13.19 tok/s から 20.26 tok/s になった。各値は全計測トークンの経過時間から算出した。短い試行の変動、prefill、VRAM、出力品質、再現コマンドは [CPU 併用 MoE の実測記録](../research/20261202/cpu_moe_hybrid_impl.md) にまとめた。

## Hy4-flash 4bpw の CPU 併用（2026-12-04）

R9700 1 枚と Threadripper PRO 3995WX（CPU プール 64 スレッド）で `Hy4-flash-exl3-4bpw-mul24` を測定した。各層の expert は VRAM に 160 個、ホストに 352 個を配置した（`--moe-host-experts 352`、予約後の空き VRAM 約 2.87 GiB）。両モードとも DFly は無効、Engram は遅延 mmap、最大系列長は 4096、温度は 0 とした。GPU 単独ではホスト上の expert も R9700 で計算する。

| `hy4 generate` の計測区間 | GPU 単独（tok/s） | CPU 併用（tok/s） | 速度比 |
| --- | ---: | ---: | ---: |
| 64 トークン入力後の decode 63 トークン | 5.98 | 10.96 | 1.83 倍 |
| 自然言語 512 トークンの初回 prefill | 19.47 | 43.07 | 2.21 倍 |
| 同じ 512 トークン入力後の decode 15 トークン | 7.03 | 17.52 | 2.49 倍 |

各条件を別プロセスで 1 回測定した。prefill は初回の Engram ページフォルトを含み、共有ホストのページキャッシュ状態に依存する。各入力で `--chunk` を入力長に合わせ、`--dump-logits` の出力を `SHELF_MOE_CPU=0` と `1` で照合した。どちらの入力でも step-0 の全 120,832 logits がバイト単位で一致した。greedy の生成列もそれぞれ 64/64、16/16 トークン一致した。

自然言語入力の第 1 MoE 層では、CPU が担当した 3,374 ルートの重み付き BF16 出力（5,182,464 要素）と、GPU 単独の同じルートの値が全要素一致した。

同じ配置の `hy4 serve` で prefix cache を無効にし、同じ 64 トークン入力を再送すると、最初の出力から残り 63 トークンまでの速度は 13.10 tok/s だった。このプロセスに初めて送った自然言語 512 トークンの最初の出力までの時間は 11.267 秒、別の 2,048 トークン入力では 4.741 秒だった。これらはそれぞれの入力に必要な Engram ページの読み込みを含む。

## Qwen3.6-35B-A3B EXL3-INT8 の少数行 MoE と spill 修正（2026-12-05）

R9700 1枚、ROCm 10.2、Release、Qwen3.6-35B-A3B EXL3-INT8 4 bpw、BF16 KV。英語散文から256トークンを生成した。`--temperature 0 --prefix-cache 0` で基準版 `255e8dfc` と変更後の版を交互に実行した4組の中央値を示す。DFlash2 は草稿長7。採用した計測の混入フラグはすべて0だった。

| 生成モード | 基準（tok/s） | MoE 融合・spill 修正後（tok/s） | 変化 |
| --- | ---: | ---: | ---: |
| DFlash2 BF16 | 120.78 | 140.16 | +16.05% |
| DFlash2 EXL3 | 124.51 | 145.77 | +17.07% |
| 逐次生成 | 148.40 | 155.41 | +4.72% |

PLaMo の整数4 bit decode 射影は49〜64行、K=2048 または4096で、カーネル単体の所要時間が11.6〜18.5%（8〜14 µs）増加した。4組すべてで再現した。同じ比較で GDN verify の所要時間は13条件で16〜30%、Hy4 prefill は256行以上で16〜36%短縮した。測定した版と融合単独での比較は[実験記録](../research/20261204/qwen36_exl3_verify_moe_fusion.md)を参照。

## 現在の状態

**現在の build に対する qualified baseline は、2026-11-03 の long-context prefill、
2026-11-05 の MTP decode（Qwen3.8-27B MXFP4）・MoE decode / prefill / quality・
MoE MTP decode（Qwen3.6-35B-A3B MXFP4）・MoE tensor parallel prefill（Qwen3.6-35B-A3B MXFP4）・
MoE pipeline parallel（Qwen3.6-35B-A3B MXFP4）、
2026-11-04 の 9B BF16 linear allowlist である。**
2026-11-06 の model load（Flash Next MXFP4 TP4 / 27B FP8 TP2）と、同じ日の
BF16 GEMM / TP copy（Flash Next MXFP4 TP4）は reference run として下の節に記録する。

2026-11-23 に MoE の TP semantics を expert-ID split から expert matrix split へ
変更した。以下の MoE TP（Qwen3.6-35B-A3B MXFP4、Qwen3.8-Flash-Next）の値は
旧 expert-ID split の測定であり、新しい expert matrix split の性能を表さない。
再計測するまでは reference としてのみ扱う。

2026-12-03 に旧 `octave` KV キャッシュを廃止し、FP16 WMMA + `Sink-16` 保護の `rotg4`（`rotg4:k4v4` / `rotg4:k5v4`）へ統一した。下記に残っている `octave:c5v5` / `octave:c4v4` の記述・数値は廃止前リビジョンの参考値であり、現行 KV 圧縮の正本は [kv-rotg4.md](kv-rotg4.md) を参照。

これまでに記録していた値は、計測の前提だった構成がソースから削除されたため、
再現できなくなっている。該当する計測を削除した。

| 削除した計測 | 失われた前提 |
| --- | --- |
| HF FP8 E2E prefill / decode（TP=1・TP=2） | resident model host（`shelf-model-host` / `--model-host`）を削除 |
| Target prefill pp2048・non-spec decode tg128 | 計測対象が `models/Qwen3.8-27B-Quark-AWQ-MXFP4`。MXFP4 / AWQ 量子化は非対応 |
| TP=2 decode（`test_qwen35_tp_e2e`） | 計測条件の `models/Qwen3.8-27B-PSQ` を削除 |
| DFlash2 decode・batched verify scaling | 融合カーネルが有効な構成と MXFP4 model での計測 |
| BetterBench によるカテゴリ別比較 | 参照実装が MXFP4 構成。現在の build では同じ条件を作れない |
| fp8 KV prefill の leg / query tile 比較、attention kernel 実効レート | kernel 構成が変更済み |
| GPU-MCU decode backend | 実装も `exp/gpu-mcu` branch もリポジトリに無い |

削除した数値そのものは Git history に残る。実験の経緯・採否判断は
[../research/](../research/) が正本である。

## Hy4-flash の Engram 固定に関する別構成の参考測定

2026-11-19、R9700×1 と V620×2 の混在構成での測定であり、R9700×3／×4 の値ではない。4 bpw 本体、DFly2、BetterBench 0.6.1・corpus 1.0、各カテゴリ 1 warmup + 5 件、逐次 1 request、予約 2304、温度 0.7 / top_p 0.95 / top_k 20、profiling 無効。各値は decode tok/s の中央値である。

| カテゴリ | 固定前 | 全表 mlock 後 |
|---|---:|---:|
| code | 14.22 | 35.10 |
| chat | 12.31 | 28.98 |

両測定では nonce と生成列が異なり、受理率の変動も含む。固定に使用した表の tensor は 64,680,628,768 byte、観測した `VmLck` は 63,164,684 KiB。測定条件とキャッシュ状態、初回 request の fault の内訳は[研究記録](../research/20261119/hy4_engram_population.md)を参照する。この記録は R9700 同質構成の性能を保証しない。

## 再計測が必要な断面

現在の performance target（`models/Qwen3.8-27B-FP8`、Qwen3.8-27B BF16、drafter DFlash2）で
次を測る。条件・コマンドは [methodology.md](methodology.md) に従い、measurement revision・
date・build・GPU 割り当て・生成結果の一致アンカーとともに同じ節へ書く。

| 断面 | 計測口 | 主指標 |
| --- | --- | --- |
| prefill（pp2048） | `shelf-bench pp --mode forward` | `gpu_tokens_per_sec` |
| non-spec decode（tg128 / ctx2048） | `shelf-bench tg --mode greedy` | `gpu_tokens_per_sec` |
| E2E decode（BF16 / HF FP8、TP=1・TP=2） | `shelf-compute` | `DECODE_TOKENS_PER_SEC` |
| DFlash2 decode | `shelf-compute --dflash2-model-dir <dir> --dflash2-drafts 7` | `DECODE_TOKENS_PER_SEC`、`DFLASH2_ROUNDS`、`DFLASH2_MEAN_ACCEPTED` |
| DFlash2 batched verify scaling | `test_dflash2_batch_perf` | round 内訳（`draft_gpu_ms` / `verify_gpu_ms`） |
| TP=2 scaling | `test_qwen35_tp_e2e` | decode tok/s p50 |
| カテゴリ別 serving | `vendor/BetterBench`（methodology §9） | decode t/s、TTFT p50 |
| fp8 KV の数値品質 | `tools/quality_gate.py` / `shelf-bench quality` | ppl 差、mean KL、top-1 一致率 |

## 2026-11-19 27B MXFP4 decode の context 依存と server 同時数

`models/Qwen3.8-27B-Quark-AWQ-MXFP4`、R9700 1 枚、bf16 KV、greedy の decode。
context 依存は `shelf-bench tg --context <N> --tokens 64 --prefill-chunk 4096`、
server は `shelf-server --device 2 --max-concurrent-requests 4 --max-seq-len 4096
--prefill-chunk 4096` に prose 519 token・64 token 生成の streaming 要求を
同時数分だけ並べた client 計測である。

- measurement revision: `961fc78`
- GPU: Radeon AI PRO R9700 × 1（`--device 2`、sclk 未固定）

| context | per token | tok/s | 512 からの増分 |
| ---: | ---: | ---: | ---: |
| 512 | 30.5 ms | 32.8 | — |
| 8,192 | 31.9 ms | 31.4 | +1.4 ms |
| 16,384 | 33.5 ms | 29.9 | +3.0 ms |
| 32,768 | 36.7 ms | 27.3 | +6.2 ms |

32,768 では paged attention（split + reduce）が 6.29 ms/token（17 %）を占め、
KV 2.15 GB/token を実効 342 GB/s で読む。内訳と棄却した案は
[../research/20261119/decode_server_gap_long_context.md](../research/20261119/decode_server_gap_long_context.md)
に置く。

| 同時 stream | aggregate | per-stream |
| ---: | ---: | ---: |
| 1 | 28.6 tok/s | 32.8 tok/s |
| 2 | 57.9 tok/s | 30.1 tok/s |
| 4 | 102.6 tok/s | 27.1 tok/s |

単一 stream の inter-token は server 経路でも 30.0 ms で、bench と一致する。
host の折り返しは約 50 us、`hipGraphLaunch` は 11〜29 us であり、
kernel 合計 28.5 ms との差 1.9 ms は GPU 側の直列化である。

## 2026-11-19 27B MXFP4 prefill chunk 4096 と GDN f32 state

GDN recurrent state を fp16 から f32 にし、prefill chunk を 2048 から 4096 に
変えても multi-chunk が single-chunk と一致するようにした。f32 state の経緯は
[../research/20261119/prefill_chunk_quality.md](../research/20261119/prefill_chunk_quality.md)。

- measurement revision: worktree `perf/qwen38-prefill`、commit `79fba00`、2026-11-19
- GPU: Radeon AI PRO R9700 × 1（`--device 1`）、bf16 KV
- command: `shelf-bench pp --model-dir models/Qwen3.8-27B-Quark-AWQ-MXFP4 --device 1
  --prompt-tokens 8192 --prefill-chunk <2048|4096> --kv-cache-dtype bf16 --warmup 1`

| prefill-chunk | prefill p50 | tokens/s |
| ---: | ---: | ---: |
| 2048 | 3,946.0 ms | 2,076 |
| 4096 | 3,792.0 ms | 2,160 |

`--prefill-chunk 4096` で **3.9% 短縮**。MXFP4 producer の norm/residual 入力を
16B ベクトル化した後の最終値は 3,780.5 ms（2 run p50）。
ベクトル化単体の A/B は scalar 3,766.1 / 3,772.3 / 3,781.9 ms に対し
vector 3,757.3 / 3,763.5 / 3,768.4 ms で約 0.3% 短縮（3 ペア、KL 0）。

品質（`shelf-bench quality`、context 8,192、256 positions、bf16 KV、
4×2048 と 2×4096 の比較）: **KL mean 0、top-1 一致 100%**。
context 2,048 / 4,096 でも同様に KL 0。

decode への影響（`shelf-bench tg --mode forward --context 512 --tokens 128`）:
f32 state 32.41 tok/s、fp16 state 32.82 tok/s で約 1.25% 低下
（state traffic 56.6 → 113 MB/token）。prefill の品質修正と引き換えに許容する。

GDN recurrence 単体（`shelf-bench gdn-recurrence --key-heads 8 --value-heads 48
--head-k 128 --head-v 128 --nreq 1`）: rows 2,048 1.75 ms/layer、rows 4,096
2.08 ms/layer。36 層で約 75 ms、prefill 全体の約 4%。

## 2026-11-19 Qwen3.8-Flash-Next MXFP4 単一リクエスト decode の chunk 非依存化

`--moe-host-experts 448` の TP=1 単一リクエストで、`--prefill-chunk` によらず decode が
22.3〜23.0 tok/s になるよう expert cache の再配置スケジュールを修正した。修正前は
chunk が大きいほど再配置計画の消化が decode に持ち越され、14.3 tok/s まで落ちていた。
経緯と切り分けは
[../research/20261119/moe_cache_chunk_dependent_decode.md](../research/20261119/moe_cache_chunk_dependent_decode.md)。

- measurement revision: 2026-11-19 の working tree（expert cache の batch step 全数消化を含む）
- GPU: Radeon AI PRO R9700 × 1（`--device 0`）
- command: `shelf-compute --model-dir models/Qwen3.8-Flash-Next-Quark-MXFP4 --device 0
  --moe-host-experts 448 --prefill-chunk <512|1024|2048|4096> --input-ids-file
  <同一 token 4096 個> --max-new-tokens 64 --max-seq-len 8192 --kv-cache-dtype octave:c5v5`

| prefill-chunk | 修正前 decode | 修正後 decode | 修正後 prefill |
| ---: | ---: | ---: | ---: |
| 512 | 22.18 tok/s | 22.30 tok/s | 10,268.5 ms |
| 1024 | 16.41 tok/s | 22.53 tok/s | 7,652.6 ms |
| 2048 | 14.52 tok/s | 22.56 tok/s | 5,707.2 ms |
| 4096 | 14.30 tok/s | 23.04 tok/s | 5,103.4 ms |

- 修正後の prefill は再配置の一括コストを含む。同一 session の chunk 4096 は修正前
  3,564.9 ms → 修正後 5,103.4 ms で、増分は decode が担っていた約 2,474 交換
  （PCIe 往復約 12 GiB）の移動である。E2E 合計は 7,805 ms → 7,621 ms。
- `GENERATED_IDS` は修正前後で bitwise 一致する。prompt が同一 token の繰り返しのため
  受理率などの実運用分布ではない。
- prefill の絶対値は page cache の状態で変わるため、run 間の相対比較にのみ使う。
## 2026-11-19 Qwen3.8-27B MXFP4 non-spec prefill / decode

`models/Qwen3.8-27B-Quark-AWQ-MXFP4` の非投機 prefill と decode で、
MXFP4 活性の量子化を producer kernel に融合した構成の測定である。
融合の内容と棄却した候補は
[../research/20261119/mxfp4_activation_producer.md](../research/20261119/mxfp4_activation_producer.md)
に置く。

- measurement revision: `db09503`
- GPU: Radeon AI PRO R9700 × 1（`--device 1`、bf16 KV）
- command:
  `shelf-bench pp --model-dir models/Qwen3.8-27B-Quark-AWQ-MXFP4 --device 1
  --prompt-tokens 2048 --prefill-chunk 2048 --kv-cache-dtype bf16 --warmup 1 --runs 3`
  と `shelf-bench tg --mode greedy --model-dir models/Qwen3.8-27B-Quark-AWQ-MXFP4
  --device 1 --context 512 --tokens 128 --prefill-chunk 512 --kv-cache-dtype bf16
  --warmup 1`
- `SHELF_DISABLE_MXFP4_PRODUCER` の on / off を交互に 3 回ずつ実行した p50。
  sclk は固定していない

| 断面 | 分離（off） | 融合（on） | 差 |
| --- | ---: | ---: | ---: |
| prefill 2048 | 937.8 ms（2,229 tok/s） | **906.2 ms（2,260 tok/s）** | −3.4 % |
| non-spec decode ctx512 / 128 token | 31.72 tok/s | **32.87 tok/s** | +3.6 % |

- 量子化単体の thread 数を rows <= 32 で 1024 にした変更（`1e9948f`）は、
  decode 30.64 → 31.7 tok/s（+3.5 %）だった。上の fused 構成はこの変更を含む。
- 単一リクエスト E2E（prose 512 token、16 token 生成、`shelf-compute`）は
  30.86 → 32.02 tok/s で、`GENERATED_IDS` は一致した。
- profile 上の decode は 30.24 → 28.5 ms/token、launch は 1653 → 1165 になった。

## 2026-11-19 Qwen3.8-Flash-Next MXFP4 TP=2 prefill

TP=2 で `LINEAR_BF16` の `(out_features 3072, k 2560)` が allowlist から漏れ、
36 GDN 層が correctness interpreter に落ちていた。allowlist と MXFP4 の spill を
修正した後の測定である。経緯は
[../research/20261119/mxfp4_tp2_prefill_fallback_and_spills.md](../research/20261119/mxfp4_tp2_prefill_fallback_and_spills.md)
に置く。

- measurement revision: 2026-11-19 の working tree
- GPU: Radeon AI PRO R9700 × 2（device 2,3）
- command: `shelf-bench pp --model-dir models/Qwen3.8-Flash-Next-Quark-MXFP4
  --device 2,3 --tensor-parallel 2 --moe-host-experts 224 --prompt-tokens 4096
  --prefill-chunk 4096 --kv-cache-dtype octave:c5v5 --tokens-file <4096 token>
  --warmup 1 --runs 3`

| 構成 | prefill p50 |
| --- | ---: |
| TP=2（device 2,3、host 224） | **1,447.4 ms**（2,829.9 tok/s） |
| TP=1（device 1、host 448） | 2,389.5 ms（1,714.2 tok/s） |

- TP=2 の 3 run は 1,722.8 / 1,447.4 / 1,277.3 ms で、run ごとに短くなる。TP=1 は
  2,399.4 / 2,389.5 / 2,389.5 ms で安定している。
- 修正前の TP=2 は 12.65 s（device 2,3）／12.84 s（device 0,2）だった。kernel trace では
  `model_dispatch_kernel` が 1 dispatch 約 310 ms × 36 層 × 2 rank を占めていた。
- 参考: `models/Qwen3.8-27B-Quark-AWQ-MXFP4` の prefill 256 token は
  MXFP4 non-fold kernel の spill 修正で 169.8/170.8 ms → 156.8/157.0 ms（−7.7 %）。
  2048 token は 934.3/937.0 ms → 935.3 ms で変化しない。

## 2026-11-18 Qwen3.8-Flash-Next MXFP4 host offload decode

`models/Qwen3.8-Flash-Next-Quark-MXFP4`（48 層・hidden 2560・experts 512・top_k 10・
moe_intermediate 640）は 170 GiB で 1 枚の 32 GiB GPU に収まらない。
`SHELF_MOE_HOST_EXPERTS=384`（512 中 384）を host に退避した TP=1 で decode を測った。

- measurement revision: 2026-11-18 の working tree（expert cache の再配置を含む）
- GPU: Radeon AI PRO R9700 × 1（`--device 0`、sclk 1735 MHz）
- command: `SHELF_MOE_HOST_EXPERTS=384 shelf-bench tg --model-dir
  models/Qwen3.8-Flash-Next-Quark-MXFP4 --device 0 --warmup 1 --context 3072
  --kv-cache-dtype fp8 --tokens <8|128|256>`

| 配置の決め方 | ヒット率（累積） | 直近区間のヒット率 | per-token |
| --- | ---: | ---: | ---: |
| ロード時のまま（expert 0..127 が VRAM） | 21.2 % | 21.2 % | 68.9 ms |
| routing 頻度で再配置（128 token） | 69.3 % | 92.8 % | 38.0 ms |
| routing 頻度で再配置（256 token） | 70.1 % | 92.6 % | 38.6 ms |

- 再配置は decode 開始前の prefill 中に完了する。1 回の再配置は約 4 900 組の交換で、
  PCIe を約 26 GB 使う（25 GB/s で約 1.0 s の一括コスト）。
- 累積ヒット率が 70 % なのは、交換中の step が平均を押し下げるためである。定常状態は
  92-93 % で、その配置で取れる上限（95.4 %）に近い。
- 1 トークンの実測モデルは `16.5 ms + 0.669 ms × miss率(%)`。定常（miss 7.4 %）で
  約 21.5 ms、miss 79 %（再配置なし）で 68.9 ms になり、実測と一致する。
- TP=2 + offload 64 は `--tokens 8` で 58.8 ms / 17.0 tok/s。TP=4 は
  `num_key_value_heads=2` が 4 で割り切れず実行できない。

miss expert の重みは host の pinned plane から GPU が PCIe 越しに読む。PCIe の実測は
約 25 GB/s で、VRAM の約 1/25 である。routing の偏りと上限の測定は
[../research/20261118/moe_expert_offload.md](../research/20261118/moe_expert_offload.md)
に置く。

## 2026-11-19 Qwen3.8-Flash-Next MXFP4 DFlash2 decode

`models/Qwen3.8-Flash-Next-Quark-MXFP4` に `models/Qwen3.8-Flash-Next-DFlash2` を
drafter として付け、単一リクエストで decode を測った。prompt は同一 token（id=1）を
4096 個並べたもので、受理率は実運用より高く出る。

- measurement revision: 2026-11-19 の working tree（TP=2 prefill 修正 `dccef70` を含む）
- GPU: Radeon AI PRO R9700（TP=1 は 1 枚、TP=2 は 2 枚 device 2,3）
- command: `shelf-compute --input-ids-file <4096 token> --max-new-tokens 64
  --max-seq-len 8192 --max-num-batched-tokens 4096 --kv-cache-dtype octave:c5v5
  --dflash2-model-dir models/Qwen3.8-Flash-Next-DFlash2 --dflash2-drafts 6
  --dflash2-tree-budget 0`
- `--moe-host-experts` は TP=1 で 448、TP=2 で 224

| 構成 | prefill | decode | verify / round | 受理（平均 / full） |
| --- | ---: | ---: | ---: | --- |
| TP=1 | 4.88 s | 28.5 tok/s（35.1 ms/token） | 175 ms | 4.18 / 0.636 |
| TP=2 | 4.01 s | 37.3 tok/s（26.8 ms/token） | 100 ms | 3.14 / 0.500 |

- TP=2 の prefill は BF16 allowlist と MXFP4 spill の修正で 12.6 s から短縮した
  （[TP=2 prefill の節](#2026-11-19-qwen38-flash-next-mxfp4-tp2-prefill)）。
- TP=1 の decode は 11-18 ツリーの測定（21.5 ms/token、受理 5.33）から後退している。
  同じ prompt・config で verify が 129 → 175 ms/round、受理も低下しており、
  decode 経路のカーネル選択か数値の変化が疑わしい（未解決）。
- `shelf-bench tg` は DFlash2 の drafter を読み込まないため、DFlash2 の測定は
  `shelf-compute` の単一リクエスト経路で行う。tg の spec なし per-token は
  `--context 3072 --tokens 128 --moe-host-experts 384` で 37.7 ms。

## 2026-11-18 Qwen3.8-27B MXFP4 decode GEMV

`models/Qwen3.8-27B-Quark-AWQ-MXFP4` の decode linear に GEMV variant を足し、
WMMA と使い分けたときの値である。判定規則と採否は
[../research/20261118/mxfp4_gemv.md](../research/20261118/mxfp4_gemv.md) が正本。

- measurement revision: 2026-11-18 の working tree（`Mxfp4GemmConfigId::Gemv` 追加後）
- GPU: Radeon AI PRO R9700 × 1（`HIP_VISIBLE_DEVICES=1`、`--device 0`）
- command: `shelf-bench gemm --dtype mxfp4 --impl auto|gemv --rows 1,2,4,8
  --warmup 30 --samples 15 --launches 15 --device 0`

| shape | rows | WMMA us | WMMA GB/s | GEMV us | GEMV GB/s | 比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24:5120 | 1 | 47.8 | 2 | 5.1 | 16 | 9.37x |
| 48:5120 | 1 | 10.5 | 12 | 5.1 | 24 | 2.07x |
| 512:5120 | 1 | 10.9 | 120 | 5.2 | 254 | 2.12x |
| 1024:5120 | 1 | 11.6 | 227 | 5.6 | 468 | 2.07x |
| 2560:640 | 1 | 5.8 | 141 | 4.3 | 190 | 1.35x |
| 3072:5120 | 1 | 12.1 | 650 | 7.8 | 1008 | 1.55x |
| 5120:3072 | 1 | 10.9 | 722 | 7.8 | 1007 | 1.39x |
| 5120:5120 | 1 | 15.5 | 845 | 10.6 | 1241 | 1.47x |
| 5120:6144 | 1 | 18.3 | 859 | 11.8 | 1336 | 1.56x |
| 6144:5120 | 1 | 18.2 | 864 | 11.9 | 1327 | 1.54x |
| 10240:5120 | 1 | 24.5 | 1069 | 17.6 | 1493 | 1.40x |
| 12288:5120 | 1 | 27.0 | 1165 | 20.3 | 1553 | 1.33x |
| 17408:5120 | 1 | 35.3 | 1261 | 26.1 | 1710 | 1.36x |
| 34816:5120 | 1 | 150.5 | 592 | 152.8 | 583 | 0.98x |
| 5120:5120 | 4 | 16.1 | 812 | 14.2 | 924 | 1.14x |
| 17408:5120 | 4 | 34.6 | 1287 | 33.5 | 1329 | 1.03x |
| 5120:5120 | 8 | 16.7 | 785 | 22.5 | 582 | 0.74x |

- 判定は重みのロード速度である。WMMA が DRAM 天井（636 GB/s）を超えて
  650〜1400 GB/s を出す帯は命令律速で GEMV が勝ち、L3 を超えて 568〜595 GB/s に
  張り付く帯（`34816:5120`）では GEMV も 536〜583 GB/s で差がなくなる。
- L3 64 MiB の前後（rows 1）: `24576:5120`（60 MiB）は WMMA 45.1 us /
  GEMV 34.9 us（1.29x）、`28672:5120`（70 MiB）は WMMA 100.9 us /
  GEMV 108.1 us（0.93x）、`32768:5120`（80 MiB）は 136.0 us / 141.0 us（0.97x）。
- 判定規則: 重み byte が 64 MiB 以下で、rows <= 4（rows 5〜8 は
  out_features <= 2560）なら GEMV。それ以外は WMMA（SplitK / RowBlock / Prefill2D）。

E2E（`shelf-bench tg`、ctx 128、tokens 32、prefill-chunk 128、`--warmup 1`、同じ build で
selector の GEMV 選択だけを無効化した A/B）:

| 条件 | gpu_tokens_per_sec_p50 | wall tok/s |
| --- | ---: | ---: |
| SplitK / RowBlock1（GEMV 選択なし） | 28.91 | 28.51 |
| GEMV | 31.11 | 30.71 |

`SHELF_QWEN35_PERF_STATS=1` の `LINEAR_MXFP4_W4A8` は 496 dispatch /
496 optimized / fallback 0。

## 2026-11-16 Qwen3.8-27B-QSA DFlash2 reference

QSA target の spec decode で、reject された draft の QSA key state を
per-row history から復元する構成の reference run。qualified baseline ではない。

- measurement revision: `e189338`
- model: `models/Qwen3.8-27B-QSA-Quark-AWQ-MXFP4`
- drafter: `models/Qwen3.8-27B-DFlash2-FP8`
- GPU: Radeon AI PRO R9700 1 枚（`--device 0`）
- bf16 KV、greedy、`--prefix-cache 0`、prompt は `tests/data/mtp_perf/prose.txt` を
  tokenizer で encode して 3072 / 16384 token。decode は 16 token 生成。

| 条件 | decode |
| --- | ---: |
| 3k、DFlash2 chain（drafts 4、QSA state rollback なし） | 47.24 tok/s |
| 3k、DFlash2 chain（drafts 4、rollback あり） | 46.96 tok/s |
| 3k、DFlash2 tree（既定 budget 10、rollback あり） | 46.09 tok/s |
| 16k、DFlash2 tree（既定 budget 10、rollback あり） | 75.51 tok/s |

- rollback の追加は round あたり 1 launch と 40 KiB の journal 書き込みで、round 時間の
  1 % 未満だった。
- QSA state の不変条件 `4 × pool_count + partial_count == prompt + 生成 − 1` は
  single chain / single tree / 16k / serve の batched 経路で一致した。

```text
./build/shelf-compute --model-dir models/Qwen3.8-27B-QSA-Quark-AWQ-MXFP4 \
  --dflash2-model-dir models/Qwen3.8-27B-DFlash2-FP8 \
  --input-ids-file /tmp/opencode/qsa_3072.txt --max-new-tokens 16 \
  --max-seq-len 3328 --device 0 --prefix-cache 0 --kv-cache-dtype bf16 \
  --temperature 0
# chain: 上に --dflash2-drafts 4（tree auto は drafts 7 + greedy で有効）
```

## 2026-11-16 Qwen3.8-27B-QSA block-sparse attention reference

QSA の block bitmap を、page 間引きの masked attention ではなく 4-token block 単位で
読む block-sparse kernel で実行した reference run。indexer の BF16 投影と RMSNorm を
既存 allowlist に追加したうえでの値である。qualified baseline ではない。

- measurement revision: `7cbe445`
- model: `models/Qwen3.8-27B-QSA-Quark-AWQ-MXFP4`
- GPU: Radeon AI PRO R9700 1 枚（`--device 0`）
- bf16 KV、page 16、greedy、`--max-num-batched-tokens 2048`、prompt は
  `tests/data/mtp_perf/prose.txt` を model の tokenizer で encode して先頭 N token。
  decode は 16 token 生成（計測区間 15 token）。
- dense 参照は同じ checkpoint を hardlink し、`config.json` から `qsa` を除いて
  `model_type` を `qwen3_5` にしたもの。
- prefill は `max_visible_tokens >= 12288` で block-sparse、それ未満は masked tiled
  kernel を使う。

| context | dense prefill | QSA prefill | dense decode | QSA decode |
| --- | ---: | ---: | ---: | ---: |
| 3k | 1,302 ms | 1,963 ms | 26.18 tok/s | 25.54 tok/s |
| 16k | 8,328 ms | 8,394 ms | 24.64 tok/s | 25.09 tok/s |
| 32k | 20,188 ms | 17,383 ms | 22.65 tok/s | 24.70 tok/s |
| 64k | 54,247 ms | 35,082 ms | 19.85 tok/s | 23.85 tok/s |

32k / 64k の `GENERATED_IDS` は dense と一致した。

prefill の切り替え閾値は同じ 8k prompt で masked 4,332 ms / sparse 4,474 ms、
16k で masked 9,075 ms / sparse 8,568 ms だったことから 12,288 に置いた。

```text
./build/shelf-compute --model-dir models/Qwen3.8-27B-QSA-Quark-AWQ-MXFP4 \
  --input-ids-file /tmp/opencode/qsa_16384.txt --max-new-tokens 16 \
  --max-seq-len 16640 --device 0 --prefix-cache 0 --kv-cache-dtype bf16 \
  --temperature 0 --max-num-batched-tokens 2048
```

QSA model は `shelf-bench` からも実行できる。

```text
./build/shelf-bench tg --mode forward --model-dir models/Qwen3.8-27B-QSA-Quark-AWQ-MXFP4 \
  --context 3072 --tokens 8 --prefill-chunk 2048 --kv-cache-dtype bf16 \
  --device 0 --warmup 1
./build/shelf-bench pp --model-dir models/Qwen3.8-27B-QSA-Quark-AWQ-MXFP4 \
  --prompt-tokens 16384 --prefill-chunk 2048 --kv-cache-dtype bf16 \
  --device 0 --warmup 1 --runs 1
```

## 2026-11-16 Qwen3.8-27B-FP8 TP=2 FP8 activation producer fusion reference

`RESIDUAL_ADD` / `RMS_NORM` / `OUTPUT_GATHER` / `SWIGLU` の producer と FP8 activation
quantize を 1 launch に融合した構成の reference run。TP=2 では residual add が TP combine に
吸収されるため、`RMS_NORM + ACTIVATION_QUANTIZE_FP8_FINEGRAINED` の 2 dispatch 融合も
併用する。qualified baseline ではない。

- measurement revision: `267d33d`
- GPU: Radeon AI PRO R9700 2 枚（`--device 0,1`）
- decode: context 128、8 token、greedy、bf16 KV。全融合 on / off を交互に 3 ペア。
  `GREEDY_TOKEN_SUM` は全ペアで **254505** に一致した。
- decode（512 context、32 token）でも `GREEDY_TOKEN_SUM` は **142119** で一致した。
- prefill は fp8 KV、`--runs 3 --warmup 1`。SWIGLU の効果を切り分けるため、
  全融合 off と SWIGLU だけ off も測った。

| 条件 | 融合 off | SWIGLU のみ off | 全融合 on |
| --- | ---: | ---: | ---: |
| pp 2048、tok/s | 3904.74 | 3914.99 | **3954.88** |
| tg ctx128 8 token、p50 tok/s | 29.84 | - | **30.19** |

- prefill は全融合 on が off に対して **+1.28%**、SWIGLU のみ off に対して **+1.02%**。
- decode は全融合 on が off に対して **+1.17%**（3 ペア中央値）。
- decode の伸びが小さいのは weight traffic の DRAM 律速で、融合が削減するのは
  launch と SWIGLU / norm 出力の materialize だからである。

```text
./build/shelf-bench pp --model-dir models/Qwen3.8-27B-FP8 \
  --tensor-parallel 2 --device 0,1 --prompt-tokens 2048 \
  --kv-cache-dtype fp8 --runs 3 --warmup 1
SHELF_DISABLE_FP8_SWIGLU=1 ./build/shelf-bench pp --model-dir models/Qwen3.8-27B-FP8 \
  --tensor-parallel 2 --device 0,1 --prompt-tokens 2048 \
  --kv-cache-dtype fp8 --runs 3 --warmup 1
SHELF_DISABLE_FP8_BOUNDARY=1 SHELF_DISABLE_FP8_FINAL=1 SHELF_DISABLE_FP8_SWIGLU=1 \
  ./build/shelf-bench pp --model-dir models/Qwen3.8-27B-FP8 \
  --tensor-parallel 2 --device 0,1 --prompt-tokens 2048 \
  --kv-cache-dtype fp8 --runs 3 --warmup 1
./build/shelf-bench tg --mode greedy --model-dir models/Qwen3.8-27B-FP8 \
  --tensor-parallel 2 --device 0,1 --context 128 --tokens 8 \
  --kv-cache-dtype bf16 --warmup 1
SHELF_DISABLE_FP8_BOUNDARY=1 SHELF_DISABLE_FP8_FINAL=1 SHELF_DISABLE_FP8_SWIGLU=1 \
  ./build/shelf-bench tg --mode greedy --model-dir models/Qwen3.8-27B-FP8 \
  --tensor-parallel 2 --device 0,1 --context 128 --tokens 8 \
  --kv-cache-dtype bf16 --warmup 1
```

## 2026-11-11 Qwen3.8-Flash-Next EXL3 long-context decode reference

QSA の複数タイル top-k をタイルごとの radix select と 1 回の merge に変更し、
score kernel の block offset を修正した。decode の top-k は小 batch で 512 thread を
使い、BF16 KV の decode は選択 page を直接列挙する。mixed batch の masked prefill も
prefill kernel へ切り替えた。変更内容と切り分けは
[../research/20261111/qsa_long_context_decode.md](../research/20261111/qsa_long_context_decode.md)。

FP8 KV:

| context | 変更前 | 変更後 |
|---|---:|---:|
| 8K | 25.02 tok/s（39.96 ms/token） | 25.09（39.86） |
| 32K | 22.67（44.10） | **24.47（40.87）** |
| 65K | 20.48（48.84） | **23.85（41.92）** |
| 128K | 17.04（58.69） | **22.99（43.49）** |

BF16 KV:

| context | 変更前 | 変更後 |
|---|---:|---:|
| 8K | 25.30（39.52） | 25.24（39.59） |
| 65K | 21.47（46.55） | **24.03（41.61）** |
| 128K | - | 23.16（43.17） |

octave KV（`octave:c4v4`）:

| context | 変更前 | 変更後 |
|---|---:|---:|
| 8K | 25.27（39.57） | 25.28（39.57） |
| 32K | 21.81（45.85） | **24.61（40.63）** |
| 65K | 18.77（53.28） | **24.06（41.56）** |
| 128K | 14.45（69.19） | **23.15（43.19）** |

prefill（`--prefill-chunk 2048`）: FP8 KV は 32K 2,811 tok/s、64K 2,622 tok/s、
128K 2,419 tok/s。octave KV は 32K 2,766、64K 2,577、128K 2,364 tok/s
（変更前は 2,756 / 2,449 / 2,104）。

- measurement revision: `2407d24`（比較は `1c5376f`）
- GPU: R9700 × 2（device 2,3）、TP=2
- command: `shelf-bench tg --mode forward --context <N> --tokens 32 --prefill-chunk 2048 --kv-cache-dtype <fp8|bf16> --device 2,3 --tensor-parallel 2 --warmup 1`
- 32 token の p50。ctx 128 は 26.46 tok/s、変更前は 26.45 tok/s。
- この節は reference run であり、qualified baseline ではない。

## 2026-11-10 Flash Next EXL3 prefill (QSA / grouped)

QSA の prefill 経路と grouped EXL3 を変更した。QSA は key cache を圧縮ブロック単位で
並列化し、top-k を radix select に置き換え、score WMMA の warp 重複を除去した。
grouped EXL3 は gate/up の K chunk を 2 つずつ stage して barrier を半減した。
変更内容は
[../research/20261110/qsa_prefill_parallel_and_radix.md](../research/20261110/qsa_prefill_parallel_and_radix.md)、
[../research/20261110/qsa_score_warp_split.md](../research/20261110/qsa_score_warp_split.md)、
[../research/20261110/grouped_exl3_kchunk_pair.md](../research/20261110/grouped_exl3_kchunk_pair.md)。

### Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw / TP=2

| prompt | 変更前 | 変更後 |
|---|---:|---:|
| 8K | 2,928 ms / 2,798 tok/s | **2,682 ms / 3,054 tok/s** |
| 32K | 12,859 ms / 2,548 tok/s | **11,576 ms / 2,831 tok/s** |

- measurement revision: `9601271`（比較は `5110114`）
- GPU: R9700 × 2（device 2,3）、TP=2
- command: `shelf-bench pp --model-dir models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw --prompt-tokens <8192|32768> --prefill-chunk 2048 --kv-cache-dtype fp8 --device 2,3 --tensor-parallel 2 --warmup 1 --runs 3`
- 8K は 8.4%、32K は 10.0% の prefill 時間短縮。

## 2026-11-06 model load

起動時の weight load を短縮した。rank runtime を並列に生成し、Qwen4Exp MXFP4
checkpoint の PLE table（FP8 E4M3 per-tensor）を rank の weight load と同時に
prefetch する。変更内容と切り分けは
[../research/20261106/model_load_parallelism.md](../research/20261106/model_load_parallelism.md)。

### Qwen3.8-Flash-Next-Quark-MXFP4 / TP=4

| 状態 | `MODEL_LOAD_MS` | wall |
| --- | ---: | ---: |
| 変更前（warm） | 60.36 / 60.38 s | 63.35 / 64.98 s |
| 変更前（1 回目） | 69.18 s | 73.77 s |
| 変更後（warm） | **15.51 / 17.51 / 18.23 s** | 20.14 / 22.10 / 21.28 s |
| 変更後（page cache 追い出し後） | 30.42 s | 33.49 s |

- measurement revision: `4efa8de` の working tree（rank 並列化、PLE shard copy の
  16 worker 化、PLE prefetch）
- GPU: Radeon AI PRO R9700 × 4（device 0,1,2,3）
- command:
  `shelf-compute --model-dir models/Qwen3.8-Flash-Next-Quark-MXFP4 --input-ids-file <3 token> --max-new-tokens 1 --max-seq-len 256 --device 0,1,2,3 --tensor-parallel 4 --prefix-cache 0 --kv-cache-dtype bf16 --temperature 0 --arena-gib 31`
- 生成一致アンカー: `GENERATED_IDS=1118`（3 token prompt）。変更前の同じコマンドと
  一致する。5 token prompt / 8 token 生成の 2 回は
  `9338,11,321,279,7526,3177,303,4357` で一致し、`--dump-logits` も bitwise 一致した。
- PLE table 単体（`test_qwen4exp_load --skip-gpu`）は 24.57 s → **7.23 s**
  （128 shard、47.684 GiB、16 worker）。

### 他の family（参考）

| model | 変更前 | 変更後 |
| --- | ---: | ---: |
| Qwen3.8-27B-FP8 / TP=2、1 回目 | 30.08 s | **19.15 s** |
| Qwen3.8-27B-FP8 / TP=2、2 回目 | 20.91 s | **10.47 s** |
| Qwen3.6-35B-A3B MXFP4 / TP=2 | 未測 | 18.96 s |

- 27B の command は
  `shelf-compute --model-dir models/Qwen3.8-27B-FP8 --input-ids-file <3 token> --max-new-tokens 1 --max-seq-len 128 --device 0,1 --tensor-parallel 2 --prefix-cache 0 --kv-cache-dtype bf16 --temperature 0`
- MoE の command は
  `shelf-compute --model-dir models/Qwen3.6-35B-A3B-Quark-AWQ-MXFP4 --input-ids-file <3 token> --max-new-tokens 1 --max-seq-len 512 --device 0,1 --tensor-parallel 2 --prefix-cache 0 --kv-cache-dtype bf16 --temperature 0`
- いずれも `GENERATED_IDS=1118` で変更前と一致する。

page cache の状態で値が変わるため、cold / warm を混ぜた比較はしない。

## 2026-11-06 Qwen3.8-Flash-Next MXFP4 TP4

`models/Qwen3.8-Flash-Next-Quark-MXFP4` を TP4 / bf16 KV / prefix cache なしで
計測した reference run である。qualified baseline ではない。

| 条件 | target-only | DFlash2 drafts=6 |
| --- | ---: | ---: |
| prompt 5 token、64 new token | 26.77 tok/s | 61.13 tok/s |
| prefill 5 token | 106.1 ms | 113.7 ms |
| mean accepted / round | - | 2.150 |
| full accept rate | - | 0.150 |
| DFlash2 round | - | 20 rounds / 1030.1 ms |

- measurement revision: `0a715da`
- GPU: Radeon AI PRO R9700 4 枚（device 0,1,2,3）
- command（target-only）:
  `shelf-compute --model-dir models/Qwen3.8-Flash-Next-Quark-MXFP4 --input-ids-file <5 token> --max-new-tokens 64 --max-seq-len 256 --device 0,1,2,3 --tensor-parallel 4 --prefix-cache 0 --kv-cache-dtype bf16 --temperature 0 --arena-gib 31`
- command（DFlash2）: 上記に
  `--dflash2-model-dir models/Qwen3.8-Flash-Next-DFlash2 --dflash2-drafts 6` を加える
- 生成一致アンカー: `The capital of France is` →
  ` Paris. The capital of Germany is Berlin`
  （`11751,13,561,6511,314,9564,369,19241`）。drafts=6 の 64 token は target-only と
  完全一致する。drafts=7（8 行 verify）は 64 token で 46 token 目に分岐するため、
  性能値として採らない。
- 同一条件 2 回の `--dump-logits` は bitwise 一致する。

### context 128 / 512 の pp / tg

同じ revision・同じ 4 GPU で、prompt を 128 / 512 token にした断面。この表は当時
`shelf-bench` が Qwen4Exp の TP4 を扱わなかったため、`shelf-compute` の `PREFILL_MS` と
`DECODE_TOKENS_PER_SEC` で測ったものである。現在は `shelf-bench pp/tg/quality/batch` が
`--tensor-parallel 4` を受理する。DFlash2 の accept は corpus に依存する。

| 断面 | target-only | DFlash2 drafts=6 |
| --- | ---: | ---: |
| pp 128 token | 164.0 ms（780 tok/s） | 175.6 ms |
| pp 512 token | 293.1 ms（1747 tok/s） | 318.7 ms |
| tg ctx128、自然文 64 new | 25.74 tok/s | 35.95 tok/s（accepted 0.909） |
| tg ctx128、反復文 64 new | 25.79 tok/s | 129.15 tok/s（accepted 6.000） |
| tg ctx512、反復文 32 new | 20.21 tok/s | 95.33 tok/s（accepted 5.200） |

反復文は DFlash の accept が最大になる上限側の参考値であり、自然文の
`tg ctx128 = 35.95 tok/s` を通常の期待値として扱う。

### pp 2048（TP=4、shelf-bench）

`shelf-bench pp` の Qwen4Exp TP4 対応後に、同じ 4 GPU で 2048 token の prefill を
5 run ずつ 2 回測した。corpus は `vendor/BetterBench/corpus/v1` から
`tools/quality_gate.py corpus` で生成した 2203 token の先頭 2048 token である。

| 条件 | gpu_ms p50 | gpu_tokens_per_sec | run 間 |
| --- | ---: | ---: | --- |
| 1 回目 | 733.17 ms | 2793.35 | min 727.91 / p10 729.72 / p90 747.84 / stddev 10.67 ms |
| 2 回目 | 751.91 ms | 2723.74 | min 747.25 / p10 748.86 / p90 753.92 / stddev 2.78 ms |

- measurement revision: `4efa8de` の working tree（shelf-bench の TP4 対応、QSA top-k の
  radix select 化、mask 対応 prefill attention、BF16 / FP8 GEMM の出力 tile 再利用を含む）
- GPU: Radeon AI PRO R9700 × 4（device 0,1,2,3）
- command:
  `shelf-bench pp --model-dir models/Qwen3.8-Flash-Next-Quark-MXFP4 --tokens-file <2203 token corpus> --tokens-offset 0 --prompt-tokens 2048 --prefill-chunk 2048 --runs 5 --warmup 1 --device 0,1,2,3 --tensor-parallel 4 --arena-gib 31`
- `shelf-bench pp` は top-level の `TpCoordinator` 経由で 4 rank を実行する。
  `PREFILL_MS` ではなく prefill ループの GPU event 区間を測るため、`shelf-compute` の
  `PREFILL_MS` とは区間が違う。混ぜて比較しない。
- 2 回の p50 差は 2.6 %。2 回目の run 間ばらつきは 1.5 % で、5 run の p50 として採用する。
- 最適化前（同じ条件、`4efa8de` の working tree で shelf-bench TP4 対応直後）は
  1202.36 / 1208.92 ms、1703.31 / 1694.07 tok/s だった。現在は約 38 % 短い。

#### kernel 内訳

rocprofv3 1.3.5 の `--kernel-trace` で `--runs 1 --warmup 0` の 1 run を取得した。
trace 下の wall は 809.02 ms で、通常の p50 733.17〜751.91 ms より約 8〜10 % 大きい。
GPU time は trace の kernel duration、launch は physical launch の 4 rank 合計である。

| kernel | launch（4 rank 合計） | GPU time（4 rank 合計、ms） | 1 call 平均（µs） | share |
| --- | ---: | ---: | ---: | ---: |
| `gemm_bf16_wmma` | 976 | 496.413 | 508.62 | 19.1% |
| `tp_copy_bf16` | 720 | 384.721 | 534.33 | 14.8% |
| `gemm_fp8_ptpc` | 960 | 376.251 | 391.93 | 14.5% |
| `gemm_mxfp4_w4a8_grouped` | 576 | 159.162 | 276.32 | 6.1% |
| `shelf_gdn_recurrence_wmma_lossy` | 144 | 148.730 | 1032.85 | 5.7% |
| `qsa_scores_batch` | 48 | 131.861 | 2747.10 | 5.1% |
| `v_prefill_bf16::attention_paged_prefill_bf16_impl` | 48 | 77.337 | 1611.19 | 3.0% |
| `hyper_mix` | 388 | 71.371 | 183.95 | 2.7% |
| `activation_quantize_mxfp4_rowref` | 768 | 68.333 | 88.97 | 2.6% |
| `qsa_topk_batch` | 48 | 62.962 | 1311.70 | 2.4% |
| `hyper_apply` | 384 | 61.229 | 159.45 | 2.4% |
| `qsa_key_cache_batch` | 48 | 59.213 | 1233.61 | 2.3% |
| `shelf_rmsnorm_bf16_pf_oneplus` | 400 | 51.343 | 128.36 | 2.0% |
| `shelf_mul_f32_f32_bf16` | 192 | 50.582 | 263.45 | 1.9% |
| `moe_combine` | 192 | 44.511 | 231.83 | 1.7% |
| `shelf_silu_f32_bf16` | 144 | 35.885 | 249.20 | 1.4% |
| `activation_quantize_fp8_pertoken` | 384 | 31.640 | 82.40 | 1.2% |
| `qsa_expand_mask` | 48 | 29.177 | 607.86 | 1.1% |
| `shelf_swiglu_bf16` | 384 | 26.903 | 70.06 | 1.0% |
| `gemm_mxfp4_w4a8_prefill_2d` | 576 | 26.803 | 46.53 | 1.0% |
| `gemm_bf16_splitk_wmma` | 576 | 25.769 | 44.74 | 1.0% |
| `shelf_gdn_conv1d_bf16_f32` | 144 | 25.352 | 176.06 | 1.0% |
| `tp_add_peers_bf16` | 240 | 22.442 | 93.51 | 0.9% |
| `shelf_rmsnorm_f32_pg_direct` | 144 | 22.248 | 154.50 | 0.9% |
| `shelf_sigmoid_bf16_f32` | 192 | 18.432 | 96.00 | 0.7% |
| `moe_slot_scan` | 192 | 17.542 | 91.36 | 0.7% |
| `moe_router` | 192 | 9.076 | 47.27 | 0.3% |
| `shelf_rope_f32_bf16_pair` | 96 | 8.276 | 86.21 | 0.3% |
| `shelf_l2_normalize_bf16_f32` | 288 | 8.242 | 28.62 | 0.3% |
| `shelf_gemm_bf16_exact_rows_1` | 4 | 8.064 | 2016.06 | 0.3% |
| `shelf_split_bf16` | 48 | 6.941 | 144.61 | 0.3% |
| `shelf_rmsnorm_bf16_f32_pg_oneplus` | 96 | 5.035 | 52.45 | 0.2% |
| `shelf_scale_f32` | 144 | 2.889 | 20.06 | 0.1% |
| `shelf_scale_bf16` | 148 | 2.826 | 19.09 | 0.1% |
| `ple_conv` | 4 | 2.777 | 694.26 | 0.1% |
| `moe_slot_scatter` | 192 | 2.717 | 14.15 | 0.1% |
| `silu_scale_bf16` | 388 | 2.610 | 6.73 | 0.1% |
| `model_dispatch` | 192 | 2.565 | 13.36 | 0.1% |
| `shelf_residual_add_bf16` | 8 | 1.663 | 207.90 | 0.1% |
| `prepare_batch_descriptor` | 4 | 1.063 | 265.78 | 0.0% |
| `amd_rocclr_copyBuffer` | 264 | 1.035 | 3.92 | 0.0% |
| `hyper_inject` | 384 | 0.943 | 2.46 | 0.0% |
| `ple_stream_dot` | 4 | 0.724 | 181.04 | 0.0% |
| `qsa_rope` | 48 | 0.689 | 14.34 | 0.0% |
| `shelf_kv_append_bf16` | 48 | 0.687 | 14.32 | 0.0% |
| `amd_rocclr_fillBufferUnAligned` | 36 | 0.628 | 17.46 | 0.0% |
| `amd_rocclr_copyBufferRectAligned` | 48 | 0.496 | 10.33 | 0.0% |
| `rmsnorm_impl` | 48 | 0.396 | 8.24 | 0.0% |
| `repeat_streams` | 4 | 0.367 | 91.67 | 0.0% |
| `ple_broadcast_mul` | 4 | 0.365 | 91.19 | 0.0% |
| `shelf_embedding_bf16` | 4 | 0.147 | 36.77 | 0.0% |
| `ple_gate` | 4 | 0.018 | 4.62 | 0.0% |
| `output_gather` | 4 | 0.010 | 2.50 | 0.0% |
| `argmax_single_impl` | 4 | 0.009 | 2.30 | 0.0% |
| `amd_rocclr_streamOpsWrite` | 4 | 0.009 | 2.19 | 0.0% |

- 4 rank 合計の GPU time は wall と加算できない。1 rank あたりは概ね 1/4 で、
  合計 2595.3 ms、1 rank 平均 648.8 ms である。
- `shelf_scale_bf16` だけ rank0 が 1 回、他 rank が 49 回。他は 4 rank で同数。
- 上位は `gemm_bf16_wmma` 19.1 %、`tp_copy_bf16` 14.8 %、`gemm_fp8_ptpc` 14.5 %、
  `gemm_mxfp4_w4a8_grouped` 6.1 %、`gdn_recurrence_wmma_lossy` 5.7 %。
- `__amd_rocclr_*` は prefill 区間の copy / fill を含む。
- 上位 4 カーネルの ISA と律速要因、採用した対策は
  [../research/20261106/pp2048_tp4_isa_analysis.md](../research/20261106/pp2048_tp4_isa_analysis.md)
  にある。ISA dump は `build/isa/pp2048_tp4/` に置いた。

## 2026-11-06 Qwen3.8-Flash-Next MXFP4 TP4 の BF16 GEMM と TP copy

`models/Qwen3.8-Flash-Next-Quark-MXFP4` を TP4 / bf16 KV / prefix cache なしで測った
reference run である。qualified baseline ではない。

- `tp_copy_bf16` / `tp_add_peers_bf16` / `tp_copy_f32` / `tp_add_peers_f32` を
  128-bit vector load/store 化した。
- BF16 linear の `rows >= 128` を hipBLASLt に切り替えた。`rows < 128` は従来カーネル。
- FP8 PTPC の hipBLASLt 化は採らない。判断と根拠は
  [../research/20261106/fp8_ptpc_hipblaslt.md](../research/20261106/fp8_ptpc_hipblaslt.md)
  にある。

| 断面 | 変更前 | 変更後 |
| --- | ---: | ---: |
| pp 2048 | 733.17 / 751.91 ms | **633.97 / 634.35 ms** |
| pp 2048 tok/s | 2793.35 / 2723.74 | **3230.42 / 3228.49** |
| pp 512 | 293.1 ms（`shelf-compute`） | 176.71 ms / 2897.41 tok/s |
| pp 128 | 164.0 ms（`shelf-compute`） | 81.81 ms / 1564.56 tok/s |
| tg ctx128、8 new | 25.91 tok/s | 25.94 tok/s |
| trace の `tp_copy_bf16` | 384.72 ms | 313.75 ms |

- measurement revision: `981d492` の working tree（TP copy の vector 化、BF16 GEMM の
  hipBLASLt 化）
- GPU: Radeon AI PRO R9700 × 4（device 0,1,2,3）
- command（pp）:
  `shelf-bench pp --model-dir models/Qwen3.8-Flash-Next-Quark-MXFP4 --tokens-file <2203 token corpus> --tokens-offset 0 --prompt-tokens 2048 --prefill-chunk 2048 --runs 5 --warmup 1 --device 0,1,2,3 --tensor-parallel 4 --arena-gib 31`
- command（tg）:
  `shelf-bench tg --model-dir models/Qwen3.8-Flash-Next-Quark-MXFP4 --mode greedy --context 128 --tokens 8 --warmup 1 --device 0,1,2,3 --tensor-parallel 4 --arena-gib 31`
- 生成一致アンカー: `GREEDY_TOKEN_SUM=505644`。BF16 linear を全行 hipBLASLt にした場合と
  全行従来カーネルにした場合はどちらも `819968` で、prefill と decode で経路を分けた
  ときだけ分岐する。これは丸め差による greedy の分岐であり、同一性の判定には使えない。
  `shelf-compute --max-new-tokens 1` の 3 token prompt は `GENERATED_IDS=1118` で
  変更前と一致する。
- pp 2048 の改善は 733.17 → 634.35 ms（13.5 %）。

## 2026-11-06 Qwen3.8-Flash-Next EXL3 decode reference

`models/Qwen3.8-Flash-Next-exl3` を TP=2 / bf16 KV / prefix cache なしで計測した
単発の reference run である。qualified baseline ではない。

| 条件 | 値 |
| --- | ---: |
| prefill 5 token | 98.9 ms |
| decode | 22.28 tok/s（44.9 ms/token、15 token） |

- command:
  `shelf-compute --model-dir models/Qwen3.8-Flash-Next-exl3 --input-ids-file <5 token> --max-new-tokens 16 --max-seq-len 128 --device 0,1 --tensor-parallel 2 --prefix-cache 0 --kv-cache-dtype bf16 --temperature 0`
- GPU: Radeon AI PRO R9700 2 枚（GPU 0,1）
- 生成結果: `The capital of France is Paris. The capital of the United Kingdom is London.`
- decode は rank あたり 26 GiB の weight traffic による DRAM bound にほぼ一致する。

## 2026-11-23 Qwen3.8-Flash-Next EXL3 EP decode

`models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw` を bf16 KV /
prefix cache なし / greedy / context 128 / 64 token で計測した単発の reference run である。
qualified baseline ではない。TP は expert matrix split のため、この checkpoint
（routed expert intermediate 640）は TP>1 を起動できない。以下は EP のみの値である。

| 構成 | GPU | decode tok/s |
| --- | ---: | ---: |
| 旧 TP=2（clean `72dce8a7`、expert-ID split） | 0,1 | **33.62 / 34.17** |
| EP=2 / TP=1（backbone split + 別 reduce） | 0,1 | 32.63 / 32.64 |
| EP=2 / TP=1（backbone split + 単一 combine） | 0,1 | **33.24 / 33.68** |
| EP=4 / TP=1（backbone fallback） | 0,1,2,3 | 28.94〜31.44 |

- command（EP=2）:
  `shelf-bench tg --mode greedy --context 128 --tokens 64 --warmup 2 --device 0,1 --tensor-parallel 1 --expert-parallel 2 --model-dir models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw --kv-cache-dtype bf16 --arena-gib auto`
- command（EP=4）:
  `shelf-bench tg --mode greedy --context 128 --tokens 64 --warmup 2 --device 0,1,2,3 --tensor-parallel 1 --expert-parallel 4 --model-dir models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw --kv-cache-dtype bf16 --arena-gib auto`
- 旧 TP=2 は clean worktree（`72dce8a7`、変更前）で同じコマンドの
  `--tensor-parallel 2` を実行した。2 回の値は 33.62 / 34.17 tok/s
  （p50 34.14 / 34.17）で、生成 token 列の先頭 8 token は現在の EP 構成と一致した。
- EP=2 / TP=1 は EP rank を backbone の TP 軸にも使う。backbone を複製しない分、
  backbone split 前の 32.02 / 31.98 から 32.63 / 32.64 へ改善した。
- axes overlap では EP group が backbone TP group でもあるため、routed expert の
  EP 部分和と shared expert の寄与を 1 回の combine でまとめて reduce する。
  これにより layer あたりの MoE barrier が 2 回から 1 回になり、33.24 / 33.68 まで
  改善した。旧 TP=2 との差は約 1 % である。
- EP=4 は `num_key_value_heads=2` が 4 で割れないため backbone の EP-TP overlap を
  使わず、backbone を複製する fallback 経路になる。値は run 間の変動が大きい。
- 現在の build で TP=2 を指定すると、routed expert の N / K が 128 の倍数にならないため
  `EXL3 expert TP requires N/128 and K/128 to be divisible by tp_size` で失敗する。

## 2026-11-23 Qwen3.8-Flash-Next EXL3 MTP serve と kernel 内訳

同じ checkpoint の EP=2 / TP=1 で、MTP serve と kernel 時間の内訳を測った
reference run である。qualified baseline ではない。内訳と律速分類は
[../research/20261123/flashnext_exl3_ep2_bottleneck.md](../research/20261123/flashnext_exl3_ep2_bottleneck.md)
に置く。測定後に graph capture の排他 mode、expert slot map の EP 範囲、
MTP fused verify の既定を修正し、下の表は fused 既定の build で再確認した値である。

- measurement revision: `22e4f7e9` とその修正後の working tree。
- GPU: Radeon AI PRO R9700 × 2（`--device 0,1`）。1 GPU 1 process。
- prompt は同一文の繰り返し 3,162 token、greedy、61 token 生成、`octave:c5v5` KV。
- MTP は既定の fused verify（`SHELF_MTP_FUSED_VERIFY` 未設定）で、
  `SHELF_MTP_FUSED_VERIFY=0` のときだけ safe serial になる。

| 構成 | decode tok/s | ms/token |
| --- | ---: | ---: |
| target-only（MTP なし） | 34.0 | 29.4 |
| MTP safe serial（drafts 3、`SHELF_MTP_FUSED_VERIFY=0`） | 31.3 | 31.9 |
| MTP fused（drafts 3） | 49.7 | 20.1 |
| MTP fused（drafts 2） | **55.1** | 18.1 |
| MTP fused（drafts 1） | 54.7 | 18.3 |
| MTP fused（drafts 7） | 32.1 | 31.1 |

- 修正後は既定 build（`SHELF_HIP_GRAPH=ON`）で MTP serve が完走する。
  `test_compute_mtp_prefix.py` 13/13、`test_compute_mtp_batch.py`（EP=2、2 request）
  10/10、required 231/231 が PASS した。
- 3,162 token の prefill は cold 1,710 ms（1,848 tok/s、初回 hipBLASLt JIT を含む）、
  warm 1,024〜1,087 ms（2,910〜3,178 tok/s）である。
- `SHELF_TP_TRANSPORT=host` では prefill 1,257 tok/s、MTP fused decode 40.8 tok/s へ落ちる。
- `--moe-host-experts` は EP=2 でも動作する（修正後）。offload 128 では decode 19.0 tok/s
  まで落ちるため、EP=2 で VRAM に収まる構成では使わない。
- kernel trace（trace 下の相対値）では、target-only decode は 2,772 dispatch/token、
  経路時間の 46 % が EXL3 GEMM/dequant、14 % が hyper connection の BF16 GEMV
  （460 dispatch/token、1 launch 8.2 µs）、12 % が paged attention（12 層で 3.0 ms/token、
  ctx 128〜512 で 1 call 約 260 µs の固定費）である。実効 weight traffic は約 106 GB/s で、
  DRAM 帯域律速ではない。
- `shelf-bench tg --mode greedy`（bf16 KV、ctx 128、64 token、warmup 2）は 33.65 tok/s
  （29.7 ms/token）で、既存の 33.24〜33.68 と一致する。
- 同一入力の BF16 GEMM 2 本（hyper down + block_inject、GDN in_proj_a + b、
  MoE router + shared gate）を 1 launch に融合した。interleaved A/B 3 ペアで
  off 32.91 / 33.23 / 33.53、on 33.51 / 33.83 / 34.06 tok/s（中央値 +1.8 %）。
  dispatch は 460 → 280 / token。`SHELF_DISABLE_BF16_PAIR=1` で無効化できる。
- QSA の可視 block が select budget 以下なら dense attention の block mask を外す。
  ctx 512 / 64 token の interleaved A/B 3 ペアで戻し 32.32 / 32.52 / 32.53、
  適用 34.82 / 34.56 / 34.55 tok/s（中央値 **+6.3 %**）。attention 1 launch は
  258.8 → 33.4 µs。`SHELF_DISABLE_QSA_DENSE_NO_MASK=1` で戻せる。
- 2 GPU / 4 同時要求で `--max-seq-len 262144` は KV が 135,760 token しか確保できず
  起動できない。この checkpoint を EP=2 / offload なしで使う場合の上限は
  131,072 である。

## 2026-11-23 Problem #41 P0 の reference run（Flash-Next EXL3）

issue #41 の P0-1（MTP verify 方式）と P0-2（expert 交換）の比較測定である。
qualified baseline ではない。経緯と採否判断は
[../research/20261123/issue41_p0_verify_and_expert_swap.md](../research/20261123/issue41_p0_verify_and_expert_swap.md)
に置く。

### MTP verify 方式

- commit `72dce8a7` の worktree、`-DSHELF_HIP_GRAPH=OFF`
- `models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw`、TP=2（`--device 2,3`）、
  bf16 KV、prefix cache なし、greedy、自然文 48 token prompt
- `--mtp --mtp-drafts 3 --mtp-window 4096 --mtp-sink 64 --max-seq-len 1024`
- command: `shelf-compute --serve-stdio --mtp --mtp-drafts 3 --mtp-window 4096
  --max-seq-len 1024 --device 2,3 --tensor-parallel 2`

| verify | c | decode tok/s | MTP_BATCH |
| --- | ---: | ---: | --- |
| target-only | 1 | 34.84 | - |
| safe serial（既定） | 1 | 32.30 | `chunks=47 emitted=47` |
| fused（`SHELF_MTP_FUSED_VERIFY=1`） | 1 | 43.88 | `chunks=26 emitted=47` |
| fused | 2 | 60.51 合計 / 37.52 per-stream | `chunks=18 emitted=62` |

生成列は c=1 の 3 方式で一致した。HIP graph 有効の build では c=1 の fused が
`hipEventSynchronize: operation not permitted when stream is capturing` で失敗する。

### expert 交換のバッチ化

- HEAD（`75ff82de`）、`models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw`
- TP=1 / EP=1、`SHELF_MOE_HOST_EXPERTS=448`、bf16 KV、prefix cache なし
- 4096 token prompt、`--max-num-batched-tokens 4096`、greedy
- command: `shelf-compute --serve-stdio --device 2 --max-seq-len 8192
  --max-num-batched-tokens 4096 --moe-host-experts 448`

| 4096 prefill | 変更前 ms | 変更後 ms |
| --- | ---: | ---: |
| 1 本目（交換 2,562 組） | 4724.5 / 4768.2 / 4815.5 / 4822.9 / 4832.6 | 3995.2 / 4000.2 / 4005.7 / 4020.7 |
| 2 本目以降（交換なし） | 2398.2 / 2401.8 / 2407.3 | 2397.0 / 2405.5 / 2408.8 |

decode は 17.0 tok/s で変更前後ともに同じ。生成 48 token の列も一致した。

## 2026-11-24 Qwen3.8-Flash-Next EXL3 EP=2 の prefill / decode（host expert あり / なし）

`run.sh` の serving 構成（EP=2 / `octave:c5v5` KV / `--moe-host-experts 96`）に対する
prefill と decode の reference run である。qualified baseline ではない。同じ断面を
host expert offload なし（`--moe-host-experts 0`）でも測り、offload のコストを切り分けた。

- measurement revision: 作業ツリー HEAD `882b2078`（build はソースと一致。バイナリが表示する
  `git_sha` は configure 時の値 `61e30171`）
- model: `models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw`
- drafter: `models/kusuriya-labs/Qwen3.8-Flash-Next-DFlash2-EXL3-INT8-4bpw`
- GPU: Radeon AI PRO R9700 ×2（`--device 2,3`）、TP=1 / EP=2。`flock /tmp/r9700.lock` で
  排他し、1 GPU 1 process
- KV: `octave:c5v5`、`--rope-factor 2`、`--prefill-chunk 4096`、
  `--max-num-batched-tokens 4096`、prefix cache なし、greedy（`--temperature 0`）
- 入力: `tools/bench/real_v1` と `tests/data/mtp_perf/prose.txt` を tokenizer で encode し、
  先頭から 512 / 2,048 / 8,192 token を切り出した。各断面 3 run
- host 96 の run 1 は expert 交換（cold cache）、run 2〜3 は交換後である

### prefill（`shelf-compute` の `PREFILL_MS`）

`shelf-bench pp` は EP を持たないため、`shelf-compute` の prefill 区間で測った。

| prompt | host 96（run 1/2/3） | p50 | tok/s | host 0（run 1/2/3） | p50 | tok/s | 比率 |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 2,048 | 5,827 / 3,185 / 2,933 ms | 3,185 ms | 643 | 1,362 / 1,351 / 1,321 ms | 1,351 ms | 1,516 | 2.36× |
| 8,192 | 9,971 / 5,387 / 5,163 ms | 5,387 ms | 1,521 | 3,170 / 3,145 / 3,135 ms | 3,145 ms | 2,605 | 1.71× |

モデルロードは host 96 が 23.1〜23.4 s、host 0 が 17.7〜18.2 s。

### decode 単体（`shelf-bench tg --mode greedy`、128 token、実コーパス）

| context | host 96 tok/s | host 0 tok/s | 比率 |
| ---: | ---: | ---: | ---: |
| 512 | 20.88（20.82〜20.90） | 37.10（37.10〜37.23） | 1.78× |
| 2,048 | 31.26（30.66〜31.36） | 36.64（36.43〜36.71） | 1.17× |
| 8,192 | 20.52（20.14〜30.52） | 34.56（34.14〜36.18） | 1.68× |

- 数値は各 run の `gpu_tokens_per_sec_p50` の 3 run p50。括弧内は run 間の範囲。
- host 0 の ms/token は 27.0 / 27.3 / 28.9 ms、host 96 は 47.9 / 32.0 / 48.7 ms。
- host 96 の ctx 8,192 は 20.1〜30.5 tok/s の 2 峰性で、run 間の差が 30 % を超える。
  点推定ではなく範囲として扱う。
- 同一 token（id 1）の繰り返し入力では host 96 の ctx 8,192 が 35.1 tok/s になる。
  実文では routing が多様になり host expert の miss が増えるため、offload のコストは
  実文の値で評価する。

### DFlash2 投機 decode（drafts 7、128 token）

| context | host 96 tok/s | host 0 tok/s | 受理 / round | round 数 |
| ---: | ---: | ---: | --- | --- |
| 2,048 | 70.69（66.14〜76.26） | 87.56（84.21〜90.05） | host96 3.38〜4.29 / host0 3.54〜3.70 | 24〜29 |
| 8,192 | 74.73（74.14〜78.09） | 95.38（94.37〜118.42） | host96 4.08〜4.52 / host0 3.89〜5.05 | 21〜26 |

- 投機の速度は受理数に依存するため、host 96 と host 0 の差は offload のコストだけでなく
  生成内容の差を含む。`shelf-bench tg` は drafter を読み込まないため、DFlash2 は
  `shelf-compute` の単一リクエスト経路で測った。
- 同じ prompt・同じ設定でも生成列が run 間で一致しない。host 0 / ctx 512 の decode で
  最初の token が `594` と `198` に分かれた。速度の p50 は host 0 で 1 % 以内に収まるが、
  token 一致を基準にした比較はこの build では成立しない。

```text
# prefill（2048 / 8192）
shelf-compute --model-dir models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw \
  --input-ids-file /tmp/opencode/corpus_<N>.psktok --max-new-tokens 1 \
  --max-seq-len <N + 64> --max-num-batched-tokens 4096 --prefill-chunk 4096 \
  --device 2,3 --expert-parallel 2 --moe-host-experts <96|0> \
  --kv-cache-dtype octave:c5v5 --rope-factor 2 --prefix-cache 0 --temperature 0

# decode
shelf-bench tg --model-dir models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw \
  --mode greedy --context <512|2048|8192> --tokens 128 \
  --tokens-file /tmp/opencode/corpus_<N>.psktok --prefill-chunk 4096 \
  --device 2,3 --tensor-parallel 1 --expert-parallel 2 --moe-host-experts <96|0> \
  --kv-cache-dtype octave:c5v5 --rope-factor 2 --warmup 1

# DFlash2
shelf-compute --model-dir models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw \
  --dflash2-model-dir models/kusuriya-labs/Qwen3.8-Flash-Next-DFlash2-EXL3-INT8-4bpw \
  --input-ids-file /tmp/opencode/corpus_<N>.psktok --max-new-tokens 128 \
  --max-seq-len <N + 256> --max-num-batched-tokens 4096 --prefill-chunk 4096 \
  --device 2,3 --expert-parallel 2 --moe-host-experts <96|0> \
  --kv-cache-dtype octave:c5v5 --rope-factor 2 --prefix-cache 0 --temperature 0
```

## 2026-11-05 EXL3 W16A16 decode / prefill

`models/Qwen3.8-27B-exl3`（mul1、4 bpw、lm_head 6 bpw）を TP1 / bf16 KV / GPU 1 枚で
計測した。EXL3 は production target（FP8 / BF16）とは別の経路であり、以下の値は
EXL3 経路の現在値である。

| 条件 | 値 |
| --- | ---: |
| decode | 20.09 / 20.16 / 20.47 tok/s（48.9〜49.8 µs/token） |
| prefill 128 | 632.98 / 633.17 / 636.39 tok/s（1.571〜1.580 ms/token） |
| prefill 256 | 800.07 / 800.13 / 801.87 tok/s（1.247〜1.250 ms/token） |
| prefill 512 | 1096.12 / 1097.37 / 1104.84 tok/s（0.905〜0.912 ms/token） |
| prefill 1024 | 1293.05 / 1295.17 / 1298.60 tok/s（0.770〜0.773 ms/token） |
| prefill 2048 | 1389.53 / 1390.41 / 1398.79 tok/s（0.715〜0.719 ms/token） |

- measurement revision: `ca5af8f`（dense 経路の rowsum 事前計算、hipBLASLt algo の
  16 候補選択、recon の row-major 書き込み。prefill `rows >= 256` は dense recon +
  hipBLASLt、`rows < 256` / decode / verify / LM-Head は融合 W16A16）
- `feature-moe-mtp` の木（EXL3 の実行 workspace を条件つき確保へ変えた後）で同じ条件を
  `--device 0` / `--arena-gib 28` で再測した: prefill 2048 **1439.4** tok/s、decode 128
  **20.70** tok/s。上表の帯と同じかややくらい。dense recon 経路が落ちていると prefill 2048 は
  **715 tok/s** になる（落ち方の記録は
  [../research/20261105/exl3_workspace_conditional.md](../research/20261105/exl3_workspace_conditional.md) §6）
- GPU: Radeon AI PRO R9700 1 枚（`--device 1`、他プロセスなし）
- decode command:
  `shelf-bench tg --model-dir models/Qwen3.8-27B-exl3 --mode forward --context 128 --tokens 16 --warmup 1 --device 1 --arena-gib 28`
- prefill command:
  `shelf-bench pp --model-dir models/Qwen3.8-27B-exl3 --mode forward --prompt-tokens <N> --runs 3 --warmup 1 --device 1 --arena-gib 28`
- split は `grid_x <= 16 → 8`、`grid_x <= 160 → 4`、それ以上は 1 を基本に、
  K chunk 数と 12 MiB の scratch 容量で制限する。`SHELF_EXL3_SPLIT` で上書きできる。
  rows=2048 では scratch 制限により split=1 になる。
- prefill は `rows >= 256` かつ dense / accum の容量に収まるとき、recon kernel が
  trellis を row-major FP16 へ展開し、hipBLASLt の GEMM と epilogue で計算する。
  `SHELF_EXL3_DENSE` でしきい値を変更できる（0 で無効）。LM-Head、decode、verify、
  `rows < 256` は融合 W16A16 のまま。
- 融合経路の N tile は `rows >= 4` かつ `out_features % 256 == 0` かつ
  `out_features >= 1024` のとき 2。row group は `rows >= 256` かつ `grid_x >= 8` の
  とき 4、`rows >= 32` かつ `grid_x * ceil(rows/32) * splits >= 128` のとき 2。
  `SHELF_EXL3_GROUPS` で 1 / 2 / 4 を強制できる。
- 入力回転は `rows >= 4` かつ `rows * k * 2 <= 80 MiB` のとき linear ごとに 1 回だけ
  計算する。pre 経路は xrot を LDS にコピーせず global から B fragment を読む。
  `SHELF_EXL3_PRE=0` で fused 経路（毎 CTA 再計算、LDS pitch 136）に切り替えられる。
- decode（rows=1）は fused のまま。reduce kernel は平均 3.5 µs。
- 生成一致アンカー: `The capital of France is` → ` Paris.`（`11751,13,198`）。
- DFlash2（drafts=7）は EXL3 target でも動作する（DFlash2 の target lm_head に
  EXL3 経路を追加）。5 token prompt、32 new token、bf16 KV、`--arena-gib 28`:

  | 条件 | 値 |
  | --- | ---: |
  | non-spec decode | 20.82 tok/s |
  | DFlash2 drafts=3 | 40.53 tok/s（accepted 1.58/round） |
  | DFlash2 drafts=5 | 47.73 tok/s（accepted 2.10/round） |
  | DFlash2 drafts=7 | 50.59 / 51.65 / 51.67 tok/s（accepted 2.44/round） |
  | DFlash2 drafts=7、64 new token | 60.74 tok/s（accepted 3.20/round） |

  生成 32 token は non-spec と一致する。303 token の合成 random prompt では
  accepted 0.48/round まで落ち、9.81 tok/s と non-spec を下回る（自然文では有効）。

  E2E decode は 22.40 tok/s、MTP-2 は 18.3 tok/s（`--arena-gib 27`）。
- 8 warp 化前（`2504163`）の同一 decode 条件は 1.32〜1.34 tok/s。split-K 前の
  9.04〜9.06 tok/s からの内訳と棄却した実験は
  [../research/20261105/exl3_isa_analysis.md](../research/20261105/exl3_isa_analysis.md)
  を参照。

## 2026-11-07 EXL3 5 bpw decode（ka=5 fast path）

`models/Qwen3.8-27B-exl3`（5 bpw、lm_head 6 bpw）の decode に ka=5 half=0 専用の
dequant path を追加し、decode / verify の split-K 既定を rows で分けた。判断と
棄却した候補は
[../research/20261107/exl3_5bpw_decode.md](../research/20261107/exl3_5bpw_decode.md)。

TP=1、device 1、bf16 KV、`--arena-gib 28`。

| 断面 | 変更前 | 変更後 |
| --- | ---: | ---: |
| TG ctx128 / 16 token | 14.49〜14.56 tok/s | **16.79〜16.83 tok/s** |
| PP 128 | 447.96 tok/s | **504.60 tok/s** |
| PP 512 | 1042.93 tok/s | 1053.62 tok/s |
| PP 2048 | 1356.65 tok/s | 1364.05 tok/s |

TP=2。

| 断面 | 変更前 | 変更後 |
| --- | ---: | ---: |
| TG ctx128 / 16 token | 22.99 tok/s | **26.52 tok/s** |
| PP 128 | 812.89 tok/s | **902.39 tok/s** |
| DFlash2 drafts=7 | 58.44 tok/s | **63.26 tok/s** |

FlashNext-exl3（3.0 / 3.5 bpw）にも同じ固定 rate path を適用した。TP=2、device 0,1、
`--arena-gib 30`。

| 断面 | 変更前 | 変更後 |
| --- | ---: | ---: |
| TG ctx128 / 16 token | 24.45 tok/s | 24.87 tok/s |
| DFlash2 drafts=4、32 new token | - | **53.37 tok/s** |
| DFlash2 drafts=6、32 new token | 50.71 tok/s | 51.41 tok/s |

- この節の FlashNext 測定時点では MTP 未対応だった。現在は `--mtp` を TP / EP で
  実行できるが、この節と同じ条件の MTP 性能は未測定である。
- 27B-exl3 の MTP（TP1、`--mtp --mtp-drafts 4`）は **44.51〜44.67 tok/s**
  （target-only 17.09、mean accepted 2.750）。同条件の DFlash2 TP1 は drafts=6 で
  45.45〜45.84 tok/s。TP2 + DFlash2 は 32 token で 63.38 tok/s（fast path 入り）。
  TP2 MTP は次の節を参照。
- measurement revision: `exp/exl3-speed` の working tree（ka=5 / ka=3 の固定 rate
  template 実体、rows 別 split-K 既定、`SHELF_EXL3_FAST_DECODE=0` で従来経路）
- GPU: Radeon AI PRO R9700 1 枚 / 2 枚（device 1 / device 0,1）
- command（TG）:
  `shelf-bench tg --model-dir models/Qwen3.8-27B-exl3 --mode forward --context 128 --tokens 16 --warmup 1 --device 1 --arena-gib 28`
- command（PP）:
  `shelf-bench pp --model-dir models/Qwen3.8-27B-exl3 --mode forward --prompt-tokens N --runs 3 --warmup 1 --device 1 --arena-gib 28`
- command（DFlash2）:
  `shelf-compute --model-dir models/Qwen3.8-27B-exl3 --input-ids-file <5 token> --max-new-tokens 32 --max-seq-len 128 --device 0,1 --tensor-parallel 2 --prefix-cache 0 --kv-cache-dtype bf16 --temperature 0 --arena-gib 28 --dflash2-model-dir models/Qwen3.8-27B-DFlash2 --dflash2-drafts 7`
- 生成一致アンカー: DFlash2 と target-only の `GENERATED_IDS` は
  `11751,13,198,760,6511,314,9564,369,19241,13,198,760,6511,314,14898,369,21047,13,198,760,6511,314,17163,369,23327,13,198,760,6511,314,32208,369`。
  TG の `LOGITS` は ka5 の on / off で bitwise 一致した。
- `test_exl3_codec` / `test_exl3_linear` / `test_exl3_dense` / `test_exl3_grouped` は PASS。

## 2026-11-07 MTP TP=2（Qwen3.8-27B-exl3）

`models/Qwen3.8-27B-exl3`（5 bpw）の MTP を TP=2 で動かした。MTP block は rank に
分割せず、rank0 の drafter と全 rank の target verify / GDN restore で実行する。
契約は [../developer/mtp.md](../developer/mtp.md) の Tensor parallel 節。

| 条件 | 値 |
| --- | ---: |
| target-only TP2、32 token（merge 後） | 26.48 tok/s |
| MTP TP2 drafts=4、32 token（merge 後） | **61.81 tok/s** |
| DFlash2 TP2 drafts=6、32 token（merge 後） | **64.00 tok/s** |
| MTP TP2 drafts=4、128 token（fast path なし） | 59.28 tok/s |
| DFlash2 TP2 drafts=6、128 token（fast path なし） | 72.87 tok/s |
| MTP TP2 drafts=4、128 token の mean accepted | 2.750 |

- measurement revision: MTP の TP=2 対応を入れた working tree（TP partition plan に
  MTP entry なし、`emit_normed_token_hidden`、per-rank GDN snapshot / compact、
  MTP+TP の working set reserve 4 GiB）
- GPU: Radeon AI PRO R9700 2 枚（device 0,1）
- command:
  `shelf-compute --model-dir models/Qwen3.8-27B-exl3 --input-ids-file <5 token> --max-new-tokens 128 --max-seq-len 256 --device 0,1 --tensor-parallel 2 --prefix-cache 0 --kv-cache-dtype bf16 --temperature 0 --arena-gib 30 --mtp --mtp-drafts 4`
  （merge 後の 32 token は `--max-new-tokens 32 --arena-gib 30`、DFlash2 は `--dflash2-drafts 6`）
- 生成一致アンカー: target-only TP2 と MTP TP2 の 128 token `GENERATED_IDS` は一致する。
  2048 token prompt / 64 token の `test_mtp_parity_tp2` も PASS（rounds 12、
  GDN restore 5）。
- MTP は TP1 でも動く（32 token、drafts=4 で 44.51 tok/s）。TP2 で +33 %。
- DFlash2 TP2 の方が速い。MTP は drafter model の追加 load が不要な点が利点。
- merge 後の 32 token は EXL3 ka=5 fast path を含む。128 token の merge 後は未測。

## 2026-11-03 long-context prefill

Qwen3.8-27B-FP8 / TP2 / FP8 KV / `--rope-factor 2`、selector の範囲内
（`max_visible <= 262144`）で計測した。warmup 1 + 5 run の p50。

| 条件 | 値 |
| --- | ---: |
| prompt tokens | 262,128（要求 seq len 262,144） |
| prefill chunk | 2048 |
| gpu_ms p50 | 272468.22 |
| gpu_tokens_per_sec p50 | 962.05 |
| run 間 p10 / p90 | 272200.69 / 272688.71 ms |

- measurement revision: `bb2e56e` + 計測用 harness 変更
- GPU: Radeon AI PRO R9700 × 2（device 0,1）
- command: `shelf-bench pp --model-dir models/Qwen3.8-27B-FP8 --tensor-parallel 2 --device 0,1 --kv-cache-dtype fp8 --prompt-tokens 262128 --prefill-chunk 2048 --runs 5 --warmup 1`
- 524,288 は production の値が未取得（`kMeasuredMaxVisible24 = 524288` を採用済みだが、
  warmup + 5 run の production 計測は未実施。1 run の参考値のみ research 記録にあり）。詳細は
  [../research/20261103/gate6_long_context.md](../research/20261103/gate6_long_context.md)。
  2026-11-22 に EXL3 target で warmup 1 + 3 run の p50 を取得した（下節）。

## 2026-11-22 524,288 prefill（EXL3、Static YaRN 2x）

`models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw`、TP=2（`--device 0,1`）、
FP8 KV、`--rope-factor 2`。warmup 1 + 3 run の p50。

| 条件 | 値 |
| --- | ---: |
| prompt tokens | 524,272（要求 seq len 524,288） |
| prefill chunk | 2048 |
| gpu_ms p50 | 1,056,876.5 |
| gpu_tokens_per_sec p50 | 496.06 |
| run 間 p10 / p90 | 1,056,287.1 / 1,057,351.5 ms |
| gpu_ms stddev | 669.1 ms |
| kv_reserved_bytes | 22,322,892,800 |

- measurement revision: HEAD `438879e2` + 作業ツリー（`shelf-bench pp` の
  `--rope-factor` 追加）
- command: `shelf-bench pp --model-dir models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw
  --prompt-tokens 524272 --prefill-chunk 2048 --kv-cache-dtype fp8 --rope-factor 2
  --device 0,1 --tensor-parallel 2 --runs 3 --warmup 1 --arena-gib 30`
- 各 run の gpu_ms: 1,056,139.75 / 1,056,876.50 / 1,057,470.25
- run 間のばらつきは stddev 0.06% で、p10 / p90 も p50 の ±0.05% に収まる。
- HF FP8 checkpoint はこの環境に無いため EXL3-INT8-4bpw を測定対象とする。
- 1 run の E2E（DFlash2 併用、32 token 生成）は prefill 1,090,479 ms、decode 10.20 tok/s、
  生成文は発散しなかった
  （[../research/20261122/dflash2_yarn_target.md](../research/20261122/dflash2_yarn_target.md)）。

decode は同じ条件の続きで、context 524,260 / 16 token / warmup 1 の target-only。

| 条件 | 値 |
| --- | ---: |
| gpu_us_per_token p50 | 127,897.87 |
| gpu_tokens_per_sec p50 | 7.82 |
| final_position | 524,276 |
| kv_used_pages | 32,768 |
| kv_reserved_bytes | 24,596,049,920 |

- command: `shelf-bench tg --model-dir models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw
  --mode forward --context 524260 --tokens 16 --warmup 1 --prefill-chunk 2048
  --kv-cache-dtype fp8 --rope-factor 2 --device 0,1 --tensor-parallel 2 --arena-gib 30`
- 16 token の p50。DFlash2 併用時の 32 token E2E は decode 10.20 tok/s で、
  target-only より投機分だけ速い。

## 2026-11-04 Qwen3.6-35B-A3B MoE decode

`models/Qwen3.6-35B-A3B-Quark-AWQ-MXFP4`（40 層・experts 256・top_k 8）を TP=1 / bf16 KV で
計測した。decode の correctness path は `EMBEDDING_LOOKUP`（1 本 / token）だけである。

**生成一致アンカー（`GREEDY_TOKEN_SUM`）は combine の shared expert gate stride 修正で変わった**
（context 64 で 2199 → 976467）。decode 速度そのものは修正前後で変わらず、修正後の再測は
[§2026-11-05 MoE combine 修正後の再測](#2026-11-05-moe-combine-修正後の再測)。

| 条件 | 値 |
| --- | ---: |
| context tokens | 64 |
| decode tokens | 32 |
| warmup | 1 |
| gpu_ms p50（clean 6 run） | 497.27 |
| gpu_tokens_per_sec p50 | 64.35 |
| run 間 | 496.28 / 496.70 / 497.21 / 497.34 / 497.42 / 498.87 ms |
| 生成一致 anchor | `GREEDY_TOKEN_SUM=2199`（11 run すべて一致） |

- measurement revision: `4b8d413` + `RMS_NORM` @2048（per-feature）と `PAGED_ATTENTION`
  `(q_heads 16, kv_heads 2, head_dim 256)` の registered 化、split-KV splits 決定の一本化、
  `EMBEDDING_LOOKUP` @2048 の registered 化、`MOE_COMBINE` の feature 方向分割と
  `MOE_PLAN_SCAN` の expert 合計 LDS 前段（2026-11-05、
  [../research/20261105/moe_decode_launch_roofline.md](../research/20261105/moe_decode_launch_roofline.md)）
- GPU: Radeon AI PRO R9700（`--device 0`、測定時は device 0 / 1 idle）
- command: `shelf-bench tg --mode greedy --model-dir models/Qwen3.6-35B-A3B-Quark-AWQ-MXFP4 --context 64 --tokens 32 --warmup 1`
- kernel 単位 counter の内訳（`SHELF_QWEN35_PERF_STATS=1`、32 token 区間）:
  logical_dispatches 43360 = optimized_operations 43360、**correctness_fallbacks 0**
  （`physical_kernel_launches` 43392 は grouped 系の multi-launch ぶん。`EMBEDDING_LOOKUP`
  登録前は fallback 32、`RMS_NORM` / `PAGED_ATTENTION` 登録前は 2944）
- split の on / off は `physical_kernel_launches - logical_dispatches` で見てよい
  （context 4096 / 8 token で 88 = grouped の 8 + split attention の 80 = 10 層 × 8 decode）。
  context 64 では 32（grouped のみ）で split は入らない
- 前の値（同一条件、combine / plan scan 変更前）は `gpu_ms p50` 542.29 / **59.01 tok/s**。
  その前は `gpu_ms p50` 3128.75 / **10.22 tok/s**（anchor `GREEDY_TOKEN_SUM=2987`）。その前は
  5512.97 / 5.81 tok/s（anchor 15232）。登録と計測の経緯は
  [../research/20261104/moe_backbone_linear_allowlist.md](../research/20261104/moe_backbone_linear_allowlist.md) と
  [../research/20261104/moe_rmsnorm_paged_attention_allowlist.md](../research/20261104/moe_rmsnorm_paged_attention_allowlist.md)
- `shelf-compute` E2E（prompt 14 token、`--max-num-batched-tokens 64 --max-concurrent-requests 1`、
  8 decode）は DECODE_TOKENS_PER_SEC 56.52（1 run）。tg とは条件が違うので直接比較しない
- 長い context（device 1、各 2 run、`--prefill-chunk 2048`）。split-KV 有効後:
  `--context 4096` は 56.19 / 56.25 tok/s、`--context 2048` は 56.60 / 55.01 tok/s。
  capability を外した同一 tree の A/B は 51.67 / 51.73 と 55.02 / 55.11 なので、
  **context 4096 で +8.7 %、context 2048 は差が無い**（visible 2048 は attention が短く、
  split の効く余地が無い）。`q_per_kv = 8` の split-KV は bf16 で有効（`max_visible_tokens >= 2048`）、
  fp8 は非 split のまま
- 同じ条件を MoE combine / plan scan の変更後に測ると `--context 4096` は **58.79 / 61.64**
  （anchor `GREEDY_TOKEN_SUM=2192` 不変。combine だけの中間測定で 60.40 / 60.43）。
  context 4096 の run 揺れは 2.9 ms/token（5.3 %）あるので、2 run の差を性能主張に使わない
- context 2048 は split の on / off で greedy の合計が 745578 → 827368 に変わる
  （reduction 順序の差。split は softmax を可視域ごとに online で走らせ最後に合成する）。
  数値品質は context 2048 / 64 positions の A/B で mean KL 0.00623・top-1 一致 0.984・
  ppl 差 −2.70 %（TP1 と TP2 の差と同じ帯。根拠は research 記録）
- context 64 は split の閾値（2048）未満なので無変更。3 run で 58.74 / 58.86 / 59.17 tok/s、
  anchor `GREEDY_TOKEN_SUM=2199`
- MoE prefill chunk（decode、tg、device 1、各 2 run）: `--prefill-chunk 1024 / 2048 / 4096` の
  decode は 51.36 / 51.28 / 49.31 tok/s。context 8192 では chunk 4096 が 55.09 / 54.86 tok/s
  （`GREEDY_TOKEN_SUM=710`）
- MoE prefill throughput（`shelf-bench pp --prompt-tokens 8192 --runs 3 --warmup 1`、device 1、
  `LoadedModel` 配線後、group 行数 capacity 厳密化後の tree）:
  `--prefill-chunk 1024 / 2048 / 4096` で **3662 / 3807 / 3631 tok/s**（chunk 1024 は 2 rep で
  3662.29 / 3645.01、run 揺れ 0.5 %）。**chunk 2048 が最良**。grouped expert の row bucket は
  4096 token（group 36608 行）が上限で、
  chunk 8192 は allowlist 外なので `unsupported`（上限を 8192 に上げたときの値は
  3569 tok/s で最良より 5.3 % 低く、raise の根拠にはならなかった。
  経緯は `docs/research/20261104/moe_group_row_elementwise_envelope.md` と
  `docs/research/20261105/moe_group_row_capacity_exactness.md`）
- 数値の連続性は teacher-forced A/B（base の生成列をプロンプトへ埋めた 14 token 入力、
  `--dump-logits` 9 行）で top-1 一致 7/9、入力列が同一だった row 0〜6 はすべて一致。
  HF との絶対照合は未実施（§8 の 40 層 E2E gate）

## 2026-11-05 MTP decode（Qwen3.8-27B MXFP4）

`models/Qwen3.8-27B-Quark-AWQ-MXFP4` を TP=1 / BF16 KV で計測した。target-only と
MTP drafter（`--mtp --mtp-drafts 7`）を交互に実行し、各 3 run の p50 を取った。
全 run で `GENERATED_IDS` が target-only と一致した。

| prompt | target t/s | MTP K=7 t/s | speedup | accepted/7 | full accept | prefill target/MTP ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 26.07 | **91.89** | **3.52x** | 6.88 | 1.00 | 407.1 / 468.3 |
| 2048 | 26.33 | 63.55 | 2.41x | 4.25 | 0.58 | 821.8 / 938.0 |
| 4096 | 26.08 | 80.27 | 3.08x | 6.00 | 0.89 | 1657.1 / 1938.9 |

- measurement revision: executor の keepalive thread を削除した `feature-moe-mtp` build
  （combine gate 修正・MTP requant 採否なしの状態と同じ forward）
- GPU: Radeon AI PRO R9700 × 1（`--device 0`、他の GPU は idle）
- command（MTP）: `shelf-compute --model-dir models/Qwen3.8-27B-Quark-AWQ-MXFP4 --input-ids-file <prose N tokens> --max-new-tokens 64 --max-seq-len 4096（4096 は 8192） --device 0 --prefix-cache 0 --mtp --mtp-drafts 7`
- prompt: `tests/data/mtp_perf/prose.txt` を tokenizer で 1024 / 2048 / 4096 token に伸ばしたもの
- 生成一致 anchor（`GENERATED_IDS` の sha1、keepalive thread 削除前後で同一）:
  1024 `6c07c6fe36929d9ad2f750304422b1a6f6035edc`、
  2048 `08e9e2c949de068a2d18621e676067db5170e070`、4096 `4aba2b4cee835fa60e6696f5528fb4ece21d6e42`
- run 間の散布は小さい（1024 MTP 91.89 / 91.89 / 93.16、2048 MTP 63.39–63.59、
  4096 MTP 75.98–81.00）。4096 target-only の 3 run は 26.03 / 26.08 / 26.08
- verify 時間 / round は 1024 で 43.6 ms（349.0 / 8 round）、2048 で 44.0 ms（527.6 / 12 round）、
  4096 で 45.6–46.3 ms（410.1–416.8 / 9 round）。draft 時間 / round は 41.1–42.1 / 38.6–38.8 /
  40.8–45.8 ms
- 旧値（`2c3cdb1`、executor keepalive thread が既定 on だった build、5 run p50）は
  1024 target 26.03 / MTP 56.55（2.17x）、2048 26.25 / 37.91（1.44x）、
  4096 25.93 / 49.46（1.91x）で、**MTP 側は無効**。keepalive thread が verify round に
  約 1.6 倍の費用を載せていた（切り分けは
  [../research/20261105/executor_keepalive_thread.md](../research/20261105/executor_keepalive_thread.md)）。
  target-only 側は削除前後で同じ帯（26.0–26.3 t/s）
- 参考: K=4 の 5-run p50 は 1024 41.00、2048 34.95、4096 37.73。計測した範囲では K=7 が上回る
  （K=4 は keepalive on build の実測で、削除後は K の比較を改めてしていない）
- target の prefill chunk は target-only と同じ `max_batch_rows` を使う。MTP 側の first pass だけ
  512 行以下に分割するため、MTP の prefill は target より長い（上表の prefill 差）

## 2026-11-04 MoE teacher-forced quality（初回）

`shelf-bench quality` を `LoadedModel` 経由にしたことで、grouped expert checkpoint も
teacher forcing できる。

**この節の数値は combine の shared expert gate stride 欠落のある forward で測ったもので、
絶対値は無効**（修正後は [§2026-11-05 MoE combine 修正後の再測](#2026-11-05-moe-combine-修正後の再測)）。
on / off A/B という比較の形自体に関する結論は同じ節の notes を参照。

| 条件 | 値 |
| --- | ---: |
| model | Qwen3.6-35B-A3B-Quark-AWQ-MXFP4 / TP=1 / bf16 KV |
| corpus | `vendor/BetterBench/corpus/v1` を `tools/quality_gate.py corpus`（2191 token、sha256 `9136d38b…`） |
| context / scored positions | 128 / 64 |
| `QUALITY_PPL` | 75.146 |
| 再現性 | 同一条件の self-compare: mean KL 0、top-1 一致 1.000、ppl 差 0（決定論的） |

- **これは HF との絶対照合ではない**。生成列の一致 anchor は `docs/perf/current.md` の MoE
  decode 節と research 記録にあり、数値の正しさの gate は未実施のまま（§8）
- split-KV が走る条件（context 2048 / 64 positions / score start 2049）での on / off A/B:
  ppl 31.754（split）/ 30.896（非 split、−2.70 %）、mean KL 0.00623、top-1 一致 0.984、
  top-5 overlap 0.966、max abs logit delta 1.216。reduction 順序の差として
  TP1 と TP2（mean KL 0.00494・top-1 0.9375）と同じ帯
- 同じ `quality` 経路の dense 側確認（Qwen3.8-27B-FP8、corpus 2203 token、context 128 /
  positions 32）: TP1 `QUALITY_PPL` 4.3905、TP2 4.5421（+3.45 %）、mean KL 0.00494、
  top-1 一致 0.9375、top-5 overlap 0.9563。TP1 と TP2 の差は reduction 順序によるもので、
  `quality` の `LoadedModel` 化で生じた変更ではない（`--tensor-parallel 2` は dense のみ受理）

## 2026-11-04 Qwen3.5-9B BF16 linear allowlist

`models/Qwen3.5-9B`（BF16）の hidden 4096 系 linear shape を
`kLinearShapeRules` に追加した。201 token prompt / 8 decode token / BF16 KV で、
変更前と変更後をそれぞれ 5 run 計測した。

| 項目 | 変更前 p50 | 変更後 p50 |
| --- | ---: | ---: |
| prefill ms | 12392.6 | 294.3 |
| decode tok/s | 3.77 | 13.69 |

- measurement revision: 変更後 `500367c`、変更前 `5b4885f`（target-only 経路は同一。
  変更前は MTP 無効の target-only build で計測）
- GPU: Radeon AI PRO R9700 × 1（`--device 0`）
- command: `shelf-compute --model-dir models/Qwen3.5-9B --input-ids-file <prose 201 tokens> --max-new-tokens 8 --max-seq-len 512 --device 0 --prefix-cache 0`
- prompt: `tests/data/mtp_perf/prose.txt` を Qwen3.5-9B の tokenizer で 201 token に切ったもの
- 生成一致 anchor（`GENERATED_IDS` の sha1）: `db823356300f09e2258f9f9615ffd0df7abebb74`
- 変更前の decode は 5 run 中 1 run が 2.48 tok/s、他は 3.77–3.78。変更後は
  13.62–13.70 で安定。
- 変更前は `SHELF_LINEAR_DEBUG=1` で 7 shape の `LINEAR_SELECT_MISS` が出ていた。
  変更後は通常 decode で miss が出ない。生成列は correctness mode と一致する。

## 2026-11-05 MoE fp8 KV cache

`models/Qwen3.6-35B-A3B-Quark-AWQ-MXFP4`（40 層・experts 256・top_k 8）を TP=1 / device 0 で、
KV cache を bf16 と fp8 E4M3 で比べた。測定向けに `shelf-bench tg` へ
`--kv-cache-dtype bf16|fp8` を追加している。fp8 は登録前は `PAGED_ATTENTION` `(16, 2, 256)` と
`KV_APPEND` `(2, 256)` の rule が無く correctness fallback だった。

| 条件 | fp8 | bf16 |
| --- | ---: | ---: |
| `tg --context 64 --tokens 32 --warmup 1`（gpu_ms / tok/s） | 495.81 / **64.54** | 497.27 / 64.35 |
| `tg --context 4096 --prefill-chunk 2048 --tokens 8` run1 / run2（tok/s） | **62.23 / 62.23** | 62.18 / 62.07 |
| census（context 4096、fp8） | logical 10840 = optimized 10840、**fallback 0**、physical 10928（split 80 + grouped 8） | 同一内訳 |
| `quality --context 2048 --positions 64` | ppl 4.4925（bf16 4.5247、**-0.71 %**）、KL 0.00695、top-1 0.9531、top-5 0.9625 | 4.5247 |
| `quality --context 512 --positions 64` | ppl 27.4009（bf16 29.6400、-7.55 %）、KL 0.07542、top-1 0.7969、top-5 0.8563 | 29.6400 |
| `quality --context 128 --positions 64` | ppl 94.3507（bf16 75.1460、**+25.56 %**）、KL 0.16576、top-1 0.8125、top-5 0.7781 | 75.1460 |
| KV 容量（`shelf-compute --max-seq-len 8192`、auto arena） | KV budget 10.07 GiB = **1,039,728 tokens** | 10.07 GiB = **527,968 tokens** |

- **上の quality 3 行と fp8 / bf16 の生成列差は、combine の shared expert gate stride 欠落が
  入った forward での計測で無効**。修正後は fp8 KV は bf16 と同じ帯に入り、context 128 の
  ppl 差 +25.56 % は観測されなくなった。修正後の値は
  [§2026-11-05 MoE combine 修正後の再測](#2026-11-05-moe-combine-修正後の再測)

- measurement revision: `feature/moe-fp8-kv` の fp8 rule 追加後（bf16 側は同 tree の再測）
- GPU: Radeon AI PRO R9700（`--device 0`、測定中は他の GPU に workload なし）
- command: `shelf-bench tg --mode greedy --model-dir models/Qwen3.6-35B-A3B-Quark-AWQ-MXFP4 --context 64 --tokens 32 --warmup 1 --kv-cache-dtype fp8`
- 生成一致 anchor: bf16 KV の `GREEDY_TOKEN_SUM` は context 64 で 2199（既存記録）、fp8 KV では
  **14441**（生成列が変わる）。context 4096 / 8 token は fp8 / bf16 とも `GREEDY_TOKEN_SUM=8`
  （id 1 の退化列で検出力が無い）
- dense `Qwen3.8-27B-FP8` の同条件（corpus 2203 token、`--positions 64`）: context 128 で
  bf16 12.3659 → fp8 11.3385（-8.31 %、KL 0.00504）、context 2048 で bf16 5.8388 → fp8 6.1002
  （+4.48 %、KL 0.00724）。**fp8 KV の短 context 劣化は dense 側には無い**
- fp8 KV の decode 速度は bf16 と同等。kernel 単体では可視 16384 で bf16 split 178.74 µs に対し
  fp8 split 173.85 µs、非 split は bf16 701.17 µs に対し fp8 785.36 µs（fp8 非 split kernel は
  自分の roofline の 27 %）。経緯と内訳は
  [../research/20261105/moe_fp8_kv.md](../research/20261105/moe_fp8_kv.md)

## 2026-11-05 MoE MTP speculative decode

`models/Qwen3.6-35B-A3B-Quark-AWQ-MXFP4` を TP=1 / bf16 KV / device 0 で、target-only と
`--mtp` を比べた。prompt は corpus から切った 1600 token、`--max-new-tokens 32`、
`--max-seq-len 4096`。combine の shared gate stride 修正後、かつ executor の keepalive
thread を削除した build の実測。

| 条件 | t/s | vs target | rounds | accepted drafts | mean accepted | verify rows | draft ms | verify ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| target-only | 61.59 / 60.87 | 1.00x | - | - | - | - | - | - |
| `--mtp --mtp-drafts 1` | **83.83** | 1.37x | 16 | 14 | 0.875 | 32 | 43.42 | 309.89 |
| `--mtp --mtp-drafts 4` | **113.18** | **1.85x** | 9 | 22 | 2.444 | 43 | 86.89 | 186.93 |
| `--mtp --mtp-drafts 7` | 90.93 | 1.49x | 9 | 22 | 2.444 | 63 | 137.08 | 203.71 |

- 生成一致アンカー: 三条件の `GENERATED_IDS` は target-only の greedy 列と**完全一致**
  （`264,13759,506,3603,440,799,75727,13,561,25786,2942,513,220,16,11,220,17,11,220,20,11,321,220,16,15,4276,13,8771,628,5144,506,2957`）
- measurement revision: combine の shared gate stride 修正 + executor keepalive thread 削除
  （`feature-moe-mtp`）
- 直前 revision（keepalive thread を opt-in にして無効で動かした build）では
  61.56 / 61.44、84.80、115.83、93.37 t/s だった。削除後 build との差は 1.3〜2.6 % で
  GPU 共有下の run 間振れの範囲内
- verify 時間 / round は 2 行 19.4 ms、平均 4.8 行 20.8 ms、7 行 22.6 ms で行数に対して緩やかに増える。
  同じ model の 2 行 forward 単体（`shelf-bench pp --prefill-chunk 2` = 11.24 ms/token）と同じ帯で、
  **round に forward 外の費用は载っていない**
- draft 受理率は dense 対照（accepted/7 = 6.88 = 98 %、§2026-11-05 MTP decode）に対し 2.444 / 7 = 35 % のまま。
  それでも break-even を超えるため速度上の利点がある。drafts=4 の break-even:
  round 273.89 / 9 = 30.4 ms ÷ 16.2 ms/token = 1.88 token / round、実測 emitted/round = 3.444
- weight load 実測（MTP block 込み、`test_qwen35moe_model_load_real`）: load 28.6 s、
  arena 21.000 GiB（うち MTP expert 平面 0.399 GiB）、peak RSS 22.98 GiB
- 経緯（受理率の評価、verify round 費用の切り分け）は
  [../research/20261105/moe_mtp.md](../research/20261105/moe_mtp.md)、
  round 費用の原因は [../research/20261105/executor_keepalive_thread.md](../research/20261105/executor_keepalive_thread.md)
- 上記以外の条件（keepalive thread が既定 on だった build、および combine 修正前の forward
  で測った t/s 28.09 / 45.92 / 41.23 と 22.09 / 17.20 / 15.78）は無効
## 2026-11-05 MoE combine 修正後の再測

`moe_combine_kernel` が shared expert gate の平面を packed 前提で読み、**2 行目以降の token で
shared expert の寄与が落ちていた**（原因と修正は
[../research/20261105/moe_combine_gate_stride.md](../research/20261105/moe_combine_gate_stride.md)）。
この bug は multi-row forward（= prefill）に入るので、MoE の数値品質の実測と greedy 生成
アンカーはすべて修正前のものだった。修正後 build（`feature-moe-mtp`）・device 0・TP=1 で
再測した。corpus は `vendor/BetterBench/corpus/v1` を `tools/quality_gate.py corpus` した
2191 token（sha256 prefix `9136d38b`）。

`shelf-bench quality --positions 64` の `QUALITY_PPL`:

| context | bf16 KV | fp8 KV | fp8 差 | mean KL | top-1 一致 | top-5 overlap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 9.7973 | 9.7530 | **-0.45 %** | 0.008783 | 0.96875 | 0.934375 |
| 512 | 14.1440 | 14.4508 | +2.17 % | 0.017500 | 0.921875 | 0.921875 |
| 2048 | 4.1820 | 4.0059 | -4.21 % | 0.006101 | 1.0000 | 0.953125 |

- 修正前の同条件（**無効**）: context 128 で bf16 75.1460 / fp8 94.3507（+25.56 %）、
  context 512 で 29.6400 / 27.4009、context 2048 で 4.5247 / 4.4925。**fp8 KV の短 context
  劣化（+25.6 %）は bug の側で、修正後は fp8 は bf16 と同じ帯**に入っている
- `shelf-bench tg --mode greedy --tokens 32 --warmup 1 --prefill-chunk 2048`（2 run の
  gpu_ms と `GREEDY_TOKEN_SUM`）:

| context | bf16 KV | fp8 KV |
| ---: | ---: | ---: |
| 64 | 494.80 / 495.34 ms、64.67 / 64.60 tok/s、**976467** | 494.01 / 495.10 ms、64.78 / 64.63 tok/s、**976467** |
| 1024 | 512.99 / 541.72 ms、62.38 / 59.07 tok/s、**975006** | 515.70 / 543.79 ms、62.05 / 58.85 tok/s、**975269** |
| 2048 | 507.78 / 507.77 ms、63.02 / 63.02 tok/s、**975006** | 507.56 / 507.42 ms、63.05 / 63.06 tok/s、**904565** |

- decode throughput は kernel 作業が変わらないため修正前と同程度（context 64 の clean anchor
  で 497.27 → 494.80 / 495.34 ms）。**生成アンカーは変わった**（context 64 の
  `GREEDY_TOKEN_SUM` 2199 → 976467）。fp8 KV は context 64 で bf16 と同一の生成列になった
  （修正前は 14441 で不一致）
- 上表は executor の keepalive thread が既定 on だった build の実測。thread を削除した build で
  同じ条件を再測すると context 64 で 499.63 / 500.15 ms（64.05 / 63.98 tok/s）、context 2048 bf16 で
  512.11 / 512.04 ms（62.49 / 62.49 tok/s）で、`GREEDY_TOKEN_SUM`（976467 / 975006）を含む
  生成列は同一だった。差異は 1.0 % で GPU 共有下の run 間振れの範囲内。
  `shelf-bench pp --prompt-tokens 8192 --prefill-chunk 2048 --runs 3 --warmup 1` も
  3809.14 / 3762.39 tok/s で、上記の 3807 と同じ
- context 2048 の fp8 greedy は `GREEDY_FIRST_TOKENS=1,1,1,...`（id 1 の退化列）で検出力が
  無い。fp8 の比較としては上の quality 表が有効
- 行数をまたいだ teacher-forced logits の一致（walk 突合）の実測は
  [../research/20261105/moe_combine_gate_stride.md](../research/20261105/moe_combine_gate_stride.md) §3

## 2026-11-05 MoE tensor parallel（TP=2）

`models/Qwen3.6-35B-A3B-Quark-AWQ-MXFP4`（40 層・experts 256・top_k 8・moe_intermediate 512・
shared 512）を TP=2 / device 0,1 で測った。分割方針と契約は
[../developer/multi-gpu.md](../developer/multi-gpu.md)、
expert 軸を選んだ理由・数値破綻の経過・allowlist 登録の内訳は
[../research/20261105/moe_tp_expert_axis.md](../research/20261105/moe_tp_expert_axis.md) §6 / §7。

### prefill throughput（`shelf-bench pp --prompt-tokens 8192 --runs 3 --warmup 1`、median）

| prefill chunk | TP=1 bf16 KV | TP=2 bf16 KV | TP=2 / TP=1 |
| ---: | ---: | ---: | ---: |
| 1024 | 3755.3 | 6204.3 | **1.65 倍** |
| 2048 | 3782.8 | 6510.8 | **1.72 倍** |
| 4096 | 3618.7 | 6439.1 | **1.78 倍** |

- fp8 KV（chunk 2048）: TP=1 **3732.6** / TP=2 **6508.7**（1.74 倍）
- 上の値は `main`（EXL3 W16A16 系）を取り込み、EXL3 の実行 workspace を条件つき確保へ変えた
  tree の再測（measurement revision: `ef80238` 以降、required 168/168・gpu2 6/6）。同一条件の
  合体前の値は TP=1 3777.7 / 3785.0 / 3616.7、TP=2 6209.5 / 6543.6 / 6466.5 で、差は run 揺れの
  範囲（0.6 % 以下）。executor footprint は 1.31 → **1.33 GiB**（scratch 8192 → 3145728 float
  分）、KV pool は 18.86 → **18.64 GiB**（auto slack 0.20 GiB を確保した分）
- 上記は TP=2 の rank local shape を registered 側へ載せた後の値。載せる前は chunk 1024 / 2048 /
  4096 で **123.4 / 152.4 / 151.6 tok/s**（TP=1 の 1/25）で、backbone が correctness path へ
  落ちていた。kernel 別の倍率と登録した shape は research 記録 §7
- fallback 数（`SHELF_OP_FALLBACK_DEBUG=1`、`pp --prompt-tokens 512 --prefill-chunk 512 --runs 1`）:
  bf16 KV で TP=1 **0** / TP=2 **0**、fp8 KV でも TP=1 **0** / TP=2 **0**
- 上の TP=1 値は `pp` が mode にかかわらず最終 chunk の logits を計算するようになった tree の
  ものである。同じ tree で logits を計算しなかった測定は 3763.0 / 3740.6 / 3574.1（chunk 1024 /
  2048 / 4096 の median）で、差は run 揺れの範囲（1 % 未満）。logits 変更前の別 revision の
  記録値は 3662 / 3807 / 3631（§2026-11-04 Qwen3.6-35B-A3B MoE decode）
- barrier の費用は kernel 別倍率では読めない。collect 直後の op（`RESIDUAL_ADD`）に peer send /
  sum の待りが載り、per-rank 6.4 倍に見える（research 記録 §7）

### 数値一致（TP=1 vs TP=2、teacher-forced 4 位置、bf16 KV、同一 tree・同一 corpus）

corpus は `vendor/BetterBench/corpus/v1` を `tools/quality_gate.py corpus` した 2191 token
（sha256 prefix `9136d38b`）。

| context | 行ごとの最大 KL | top-1 一致 | 非有限 |
| ---: | ---: | --- | --- |
| 32 | 1.6e-3 | 4/4 | 0 |
| 64 | 3.6e-3 | 3/4 | 0 |
| 96 | 7.7e-3 | 4/4 | 0 |
| 128 | 1.4e-2 | 4/4 | 0 |
| 192 | 2.6e-3 | 4/4 | 0 |
| 256 | 4.9e-3 | 4/4 | 0 |

- 同じ tree で backbone を registered 側に載せる前は、同じ比較で最大 KL が ctx 96 で 8.2e-2、
  ctx 256 で 3.5e-2、top-1 不一致が 3 あった。**optimized kernel の方が TP=1 と近い**（correctness
  path は reduction 順序・精度が違い、registered 側は dense TP と同じ丸め経路を通る）
- 数値破綻（`NUMERIC_ERROR`）を直した直後の測定値と、破綻の切り分け・原因は
  [../research/20261105/moe_tp_expert_axis.md](../research/20261105/moe_tp_expert_axis.md) §6
- TP=1 側が prefill chunk を変えたときの KL 幅（1e-4 〜 1.4e-2）と同じ帯に入っている

### decode

- `shelf-bench tg` には `--tensor-parallel` が無いので tg では測れない。TP=1 の tg
  （`--mode greedy --context 64 --tokens 32 --warmup 1`、2 run）は **63.88 / 64.65 tok/s**、
  `GREEDY_TOKEN_SUM=976467`（combine gate stride 修正後の現行 anchor と一致）
- 合体後の tree で teacher-forced の ctx 192 を TP=1 vs TP=2 で測り直すと最大 KL **2.6e-3**・
  top-1 全一致・非有限 0 で、下表と同一の帯
- TP=2 の decode は `shelf-compute` E2E で測る（`--tensor-parallel 2` は `--prefix-cache 0` が
  必須）。prompt は上の corpus の 1200 番地以降 16 token（special token を除いたもの、
  `/tmp` 上の作業ファイルなので再現には同様のスライスを使う）、
  `--max-new-tokens 48 --max-num-batched-tokens 1024 --max-concurrent-requests 1 --max-seq-len 512`

| | TP=1 | TP=2 | DECODE_TOKENS |
| --- | ---: | ---: | ---: |
| run 1 | 64.76 | 71.39 | 47 |
| run 2 | 64.79 | 50.46 | 47 |
| `PREFILL_MS` | 41.8 / 41.8 | 49.0 / 46.5 |  |

  → **DECODE_TOKENS_PER_SEC +10 %**（run 2 の 50.46 は GPU 0 共有時の外れ値。合体前の同条件は
  TP=1 64.24 / 64.24、TP=2 71.84 / 70.53）。`GENERATED_IDS` は 48 token すべて TP=1 と TP=2 で
  一致した
- TP=2 の E2E は auto reserve の slack 修正前（row bucket 16）は
  `arena capacity exceeded` で起動できなかった。修正の経緯は
  [../research/20261105/moe_tp_expert_axis.md](../research/20261105/moe_tp_expert_axis.md) §5

## 2026-11-05 MoE pipeline parallel（PP=2）

`models/Qwen3.6-35B-A3B-Quark-AWQ-MXFP4`（40 層・experts 256・top_k 8）を device 0,1 の
PP=2（stage `[0,20)` / `[20,40)`）で測った。分割契約と stage model の interface は
[../developer/multi-gpu.md](../developer/multi-gpu.md)、
実装の経過と採否は
[../research/20261105/moe_pipeline_parallel.md](../research/20261105/moe_pipeline_parallel.md)。

command（`shelf-compute`。PP は `shelf-bench` に無いので E2E で測る。prompt は corpus
`9136d38b` の 100 番地以降で special token を除いた 512 / 1024 / 1943 token）:

```text
shelf-compute --model-dir models/Qwen3.6-35B-A3B-Quark-AWQ-MXFP4 \\
  --input-ids-file <prompt N ids> --max-new-tokens 32 --max-seq-len <N+64> \\
  --max-concurrent-requests 1 [--pipeline-parallel 2 --device 0,1]
```

| prompt token | prefill ms（PP=1） | prefill ms（PP=2） | decode tok/s（PP=1） | decode tok/s（PP=2） |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 142.8 / 142.6 | 148.4 / 145.4 | 63.01 / 62.97 | 57.70 / 57.82 |
| 1024 | 260.2 / 261.7 | 257.4 / 255.0 | 42.28 / 48.77 | 31.44 / 56.93 |
| 1943 | 600.2 / 579.0 | **487.3 / 487.3** | 58.63 / 58.66 | 55.13 / 55.11 |

- 生成列は PP=1 と PP=2 で**全 case 一致**（`GENERATED_IDS` 30〜31 token。`DECODE_TOKENS` は
  31 / 31 / 30）
- PP=2 の decode は 5〜8 % 遅い。stage 間 hand-off は pinned host 経由の直列で overlap が
  無い（1 batch を stage 順に通す）ため、1 step の壁時刻は stage 時間の合計になる
- prefill は 512 / 1024 で等価、1943 で +19 %（487.3 vs 579.0〜600.2 ms）。stage ごとに
  weight traffic は半分へ寄るが、直列なので上限は出ない。1024 の decode 側 run 値
  （31.44 / 56.93）は GPU 0 共有の揺れ
- 容量（1943 token case）: 1 stage あたり weight_bytes **11,003,576,320 B**（checkpoint
  24,600,713,248 B の layer 分割分）、`KV_POOL_RESERVED_BYTES` **20,746,240,000 B**。
  PP=1 では同一 GPU に全 weight が入り `KV_POOL_RESERVED_BYTES` **9,750,446,080 B** で、
  PP=2 は KV pool が **2.13 倍**。`ARENA_USED_GB` 30.157（PP=2、stage 每）/ 30.746（PP=1）、
  auto reserve 0.78 GiB（row bucket 1944、auto slack 0.20 GiB を含む）
- measurement revision: `a14a7ce`（stage model interface 導入後）で、required 168/168・
  gpu2 6/6。dense checkpoint の PP=2 は起動と生成を確認したが warmup + 複数 run の計測は
  していない
- 3 stage 以上は未検証（この環境は GPU 2 枚まで）。TP と PP の同時利用は非対応

## 2026-11-20 Qwen4Exp QSA block-sparse（q_per_kv=12）

Qwen4Exp の QSA 層（`q_per_kv = 12`）を block-sparse kernel の対象にした前後比較。
修正前は mask 付き paged attention にフォールバックしていた。

- measurement revision: 作業ツリー（HEAD `2053b63` + QSA `q_per_kv = 12` 対応）
- model: `models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw`
- GPU: Radeon AI PRO R9700 × 1（`--device 3`）
- `octave:c5v5` KV、DFlash2 chain verify（`--dflash2-tree-budget 0`）、greedy、
  `--moe-host-experts 448`、`--max-concurrent-requests 2`、
  `--max-num-batched-tokens 2048`、`--ple-hot-cache-gib 1`、
  `--prefix-cache-strategy radix`。prompt は `tests/data/mtp_perf/prose.txt` を
  model の tokenizer で encode した先頭 N token。16 token 生成（計測区間 15 token）。

| context | before decode | before tok/s | after decode | after tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 333.6 ms | 44.97 | 316.8 ms | **47.35** |
| 32,768 | 388.1 ms | 38.65 | 347.2 ms | **43.20** |

8,192 → 32,768 の低下は before が 14.1 %、after が 8.8 % だった。
生成結果は各 context で before / after が一致した
（`GENERATED_IDS` の sha1: 8,192 = `2e293f3dc225966c6c7bb82b0bf00b2bb9cce82b`、
32,768 = `8a12f56fc9e5f422a9339c6c37bc4bdf4c411d47`）。
各値は 1 回の測定で、同一条件の連続起動で before → after の順に取った。

## 2026-11-22 FP8 KV 品質（Native / YaRN 2x）

`models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw`、R9700 1 枚（`--device 0`）、
corpus は BetterBench v1 の 2,203 token（sha256 `99fe6aa9…`）。
BF16 KV の teacher-forced dump に対する FP8 KV の比較。

- measurement revision: HEAD `438879e2` + 作業ツリー（`shelf-bench quality` と
  `tools/quality_gate.py` の `--rope-factor` 追加）
- command: `tools/quality_gate.py run --model-dir <model> --corpus <corpus>
  --device 0 --context <N> --positions <N> --rope-factor <1|2>
  --skip-endtask --skip-gsm8k`
- `--rope-factor 1` は Native、`2` は Static YaRN factor 2。

| factor | context | positions | PPL BF16 | PPL FP8 | PPL 差 | mean KL | top-1 | gate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 128 | 2048 | 15.663659 | 15.466097 | -1.26% | 0.004362 | 0.975586 | PASS |
| 2 | 128 | 2048 | 15.782134 | 15.670305 | -0.71% | 0.003905 | 0.972656 | PASS |
| 1 | 1600 | 602 | 8.783930 | 8.707198 | -0.87% | 0.003053 | 0.985050 | PASS |
| 2 | 1600 | 602 | 9.547516 | 9.597738 | +0.53% | 0.004487 | 0.955150 | PASS |

同じ採点位置の BF16 Native と BF16 YaRN 2x の PPL 差は、context 128 で +0.76%、
context 1600 で +8.69% だった。FP8 KV の差はこの範囲より小さく、YaRN 2x 併用時に
追加される KV 量子化の劣化はこの分解能では分離できない。測定対象は EXL3-INT8-4bpw
を採用する。詳細は
[../research/20261122/fp8_kv_yarn_quality.md](../research/20261122/fp8_kv_yarn_quality.md)。

## 2026-11-22 DFlash2 + Target Static YaRN（Gate 5）

`models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw` を target、
`models/kusuriya-labs/Qwen3.8-27B-DFlash2-EXL3-INT8-4bpw` を drafter とし、
TP=2（`--device 0,1`）、温度 0、`--dflash2-drafts 6` で測った。

- measurement revision: HEAD `438879e2` + 作業ツリー
- command: `shelf-compute --model-dir <target> --dflash2-model-dir <drafter>
  --input-ids-file <ids> --max-new-tokens <N> --max-seq-len <N>
  --rope-factor <1|2|4> --device 0,1 --tensor-parallel 2
  --kv-cache-dtype <bf16|fp8> --temperature 0 --arena-gib 30 --dflash2-drafts 6`

短文は 51 token prompt、128 token 生成の 2 run。

| factor | decode tok/s（2 run） | mean accepted | rounds |
| ---: | ---: | ---: | ---: |
| 1 | 68.62 / 68.47 | 1.822 | 45 |
| 2 | 67.13 / 67.07 | 1.761 | 46 |
| 4 | 68.59 / 68.64 | 1.822 | 45 |

生成列は全 factor・全 run で一致した（`GENERATED_IDS` の sha1
`1524af36c720f586e37b24b9eed162357f4010f5`）。

長位置は 2,203 token の corpus を繰り返した 262,000 token prompt、32 token 生成、
FP8 KV。繰り返し corpus のため受理率は自然文の比較に使わない。

| factor | prefill | decode tok/s | mean accepted | rounds |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 323,215 ms | 22.34 | 2.875 | 8 |
| 2 | 323,262 ms | 19.76 | 2.444 | 9 |
| 4 | 325,715 ms | 19.76 | 2.444 | 9 |

262,000 token の生成列も全 factor で一致した（`GENERATED_IDS` の sha1
`9b613cfae22d62c18aa6c50dc354ef9031dd673a`）。

524,000 token prompt（factor 2）の 1 run は prefill 1,090,479 ms、decode 10.20 tok/s、
mean accepted 2.100（32 token 生成）。run 間のばらつきを評価していないため参考値として
扱う。生成文は発散しなかった。

Drafter は全 factor で `DFLASH2 rope: type=default ... source=checkpoint` を出し、
target の factor を継承しない。詳細は
[../research/20261122/dflash2_yarn_target.md](../research/20261122/dflash2_yarn_target.md)。

## 2026-11-24 Qwen3.8-Flash-Next EXL3 MTP draft 2 の BetterBench

revision `487468ac`、device 0,1、EP=2、`octave:c5v5` KV、prefix cache off、
`--max-concurrent-requests 4`、`--max-num-batched-tokens 8192`、
`--prefill-chunk 8192`、`--max-seq-len 8192`、MTP drafts 2 / window 4096 / sink 64。
BetterBench v1.0 corpus、greedy、`--quick`（5 passes/category）。

```bash
./build/shelf-server --model-dir models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw \
  --host 127.0.0.1 --port 8131 --model Qwen3.8 --max-seq-len 8192 \
  --max-num-batched-tokens 8192 --prefill-chunk 8192 --max-concurrent-requests 4 \
  --device 0,1 --expert-parallel 2 --kv-cache-dtype octave:c5v5 --prefix-cache 0 \
  --mtp --mtp-drafts 2 --mtp-window 4096 --mtp-sink 64
betterbench run --endpoint http://127.0.0.1:8131/v1 --model Qwen3.8 \
  --quick --greedy --name mtp2 --out mtp2.json
```

### single stream（batch 1）

| 指標 | 値 |
| --- | ---: |
| combined decode（weighted median） | **46.4 tok/s** |
| TTFT p50 | 166 ms |
| update p99 | 39.4 ms |
| tok/update（中央値） | **1.00** |

カテゴリ別 decode は 35.4〜54.2 tok/s（chat 35.4、code 42.5、file_edit 48.4、
json 52.2、math 52.6、prose 43.0、reasoning 45.4、summarization 54.2）。
40 run 中 26 run が `max_tokens` で打ち切られ、推論フェーズの計測になっている。

### concurrency / prefill

| level | aggregate t/s | TTFT p50 | per-req decode t/s |
| --: | --: | --: | --: |
| 1 | 45.9 | 135.7 ms | 48.7 |
| 2 | 72.7 | 169.1 ms | 39.1 |
| 4 | 94.7 | 187.1 ms | 26.0 |
| 8 | 95.7 | 16088.4 ms | 26.0 |

prefill は 1556 token で **3043.9 t/s**（TTFT 511.5 ms）。8000 以上は
`--max-seq-len 8192` のため skipped。

**観察**: 実タスク corpus では MTP の受理がほぼ 1 token/update で、単純な
「1 から 20 まで数える」prompt（CLI 計測で mean accepted 2.0）より大幅に低い。
draft 2 の verify コストがそのまま残るため、実タスクでは MTP の利得が小さい。

## 2026-11-24 TP combine backend（StreamSignal / Event）

`TpCombineBackend::StreamSignal` の reference run。qualified baseline ではない。
絶対値は GPU の温度・クロックで動くため、同一 boot の交互測定を正本にする。

### 27B EXL3 TP=2 decode

`shelf-bench tg --mode greedy --context 64 --tokens 8 --warmup 2`。同一 boot の交互測定。

| backend | gpu_tokens_per_sec_p50 | 生成列 |
| --- | ---: | --- |
| Event | 36.3〜36.5 | 一致（3/3） |
| StreamSignal | **41.1〜41.2** | 一致（20/20） |

+12.9%。生成一致アンカー: `GENERATED_IDS` sha1
`c75f3eea6473dd56b6e927ca29b4dbe18e5c4597`（`shelf-compute`、64 token、greedy、TP=2）。

### 27B + DFlash2（16 token）

| backend | decode tok/s | verify_ms（5 round 合計） | 生成列 |
| --- | ---: | ---: | --- |
| Event | 74.2〜75.2 | 116.9〜118.7 | 一致 |
| StreamSignal | **76.5〜77.8** | 114.6〜116.3 | 一致（3 run 同一） |

+4.2%。採択率は `DFLASH2_MEAN_ACCEPTED=2.000`、`DFLASH2_EMITTED_PER_ROUND=3.000`。

### Flash-Next EXL3 EP=2

| backend | decode tok/s | 一致 |
| --- | ---: | --- |
| Event | 34.6〜34.7 | 基準 |
| StreamSignal | **38.0〜38.1** | 10/10 |

+9.7%。`--tokens 64`、7,000 barrier 規模の生成で生成列が一致した。

### signal を kernel から書く効果

同じ boot 内の A/B ではないが、方式ごとの値は次のとおり。

| 方式 | launch / combine | 27B | DFlash2 | 生成列 |
| --- | ---: | ---: | ---: | --- |
| copy + WriteValue32 + 全スレッド fence | 4 | 38.1 | 70.5 | 一致 |
| copy + WriteValue32 + 最後の block fence | 4 | 39.7 | 76.5 | 一致 |
| copy が signal も書く | **3** | **41.2** | **77.4** | 一致 |
| copy + WriteValue32 + fence なし | 4 | 40.0 | 78.5 | 不一致 |

copy kernel の ISA は 173 命令から 222 命令へ増える。増分は末尾の 41 命令（barrier、
arrival counter、release store）で、1 スレッドあたり 1 回だけ実行する。削除した
system fence は全スレッドが毎回実行していた。fence なしの 78.5 は生成列が壊れるため
性能値として採用しない。

## 2026-11-30 BF16 small-M `WmmaSmallM`（rows 17〜128）

R9700 × 1（`ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`）、ROCm 10.2、Release、
measurement revision: `exp/issue31-smallm-gemm` の `565c88cb`。比較元は `origin/main` の
`b5e873ed`。経緯と判断は
[../research/20261130/issue31_smallm_gemm.md](../research/20261130/issue31_smallm_gemm.md)。
すべて 5 ペア交互 AB/BA の中央値で、すべてのペアで B が速かった。

`shelf-bench gemm --dtype bf16 --cold`（重みを DRAM から読む。p50 µs、A = 変更前の経路、B = 本変更）:

| shape | rows | A | B | A/B |
| --- | ---: | ---: | ---: | ---: |
| 17408:5120 | 32 | 1106 | 299 | 3.70x |
| 17408:5120 | 64 | 1956 | 305 | 6.41x |
| 5120:17408 | 64 | 669 | 307 | 2.18x |
| 5120:5120 | 64 | 190 | 95 | 2.00x |
| 1024:5120 | 32 | 81 | 23 | 3.53x |
| 248320:5120（lm_head） | 32 | 10319 | 4150 | 2.49x |
| 248320:5120（lm_head） | 64 | 18599 | 4223 | 4.40x |
| 17408:5120 | 112 | 1377 | 344 | 4.01x |

rows 24〜64 の 56 セルの geomean は 1.90 倍。DRAM 床は 636 GB/s で重みを 1 回読む時間
（17408:5120 は 280 µs、lm_head は 4000 µs）。

`shelf-server`（`--dflash2-drafts 7 --max-concurrent-requests 16 --prefix-cache 0`、
target `Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`、drafter `Qwen3.8-27B-DFlash2`）、
`track-d --mode decode --max-tokens 1024 --temperature 0`、server を AB/BA で 10 回起動:

| 同時数 | aggregate tok/s（A → B） | 比 | 受理率 |
| ---: | --- | ---: | --- |
| 4 | 182.7 → 202.9 | 1.111x | 0.441 → 0.442 |
| 8 | 229.1 → 265.0 | 1.157x | 0.441 → 0.442 |
| 16 | 209.9 → 223.7 | 1.066x | 0.441 → 0.442 |

コマンドは research 記録の「再現」節にある。rows 128 以上の BF16 は hipBLASLt のままで、
この節の値には含まない。

## 2026-12-03 RotG4 KV cache（FP16 WMMA・g=32 階層スケール・Sink-16）

旧 `octave` KV（`c4v4` / `c5v5` / `b4n3v3`）を廃止・削除し、FP16 WMMA + `g=32` 6-bit 階層スケール + exact-MSE 2-mode (`Gauss4` / `MidRise16`) + イミュータブル `Sink-16` 保護を備えた `rotg4`（`rotg4:k4v4` 4.25 bpw / `rotg4:k5v4` 4.75 bpw、および `:s0` / `:s16`）を正本化した実測記録（詳細・旧 `octave` 対比表は [kv-rotg4.md](kv-rotg4.md)・実装記録は [kv_rotg4_fp16_impl.md](../research/20261203/kv_rotg4_fp16_impl.md)）。

- measurement branch / base: `exp/a15-kv-rotg4-fp16`（base `ab3e9b3b`、ROCm 10.2 / `llvm-23`）
- GPU: Radeon AI PRO R9700 (`gfx1201`)
- model: `qwen38-27b-exl3-4bpw-mul24`（DFlash2: `dflash2-drafter-exl3-4bpw-mul24`）
- ISA spill: `288 / 288 OK`（`vgpr_spill=0, sgpr_spill=0, private=0`、`job-20261202T183808Z-883a889b`）
- 実測ジョブ: `job-20261202T165929Z-7076fd43`（初回ベンチ）・`job-20261202T182322Z-9de7e639`（ABBA 交互再検証 `8K tg / 2K pp / 32K pp`）

| 計測項目 | `bf16` | `fp8` | `rotg4:k4v4` | `rotg4:k5v4` |
|---|---:|---:|---:|---:|
| `quality` `code_4k` (KL / Top-1 / dPPL) | ref | `0.001427` / `96.88%` / `-0.95%` | `0.003056` / `97.66%` / `-1.09%` | `0.001676` / `97.66%` / `-0.60%` |
| `quality` `coding_8k` (KL / Top-1) | ref | `0.001669` / `98.43%` | `0.001962` / `98.43%` | **`0.001820`** / **`99.61%`** |
| `tg` `8192` ABBA (`gpu_tokens_per_sec_p50`) | `32.09` | `31.58` | **`31.55`** | **`31.48`** |
| `tg` `32768` (`gpu_tokens_per_sec_p50`) | `27.97` | `27.17` | **`27.47`** | **`27.39`** |
| `tg` `32768` KV 確保量 (`kv_reserved_bytes`) | `2,149,580,800 B` | `1,091,584,000 B` | **`638,099,464 B`** (`-70.3%`) | **`705,273,864 B`** (`-67.2%`) |
| `pp` `2048` ABBA (`gpu_tps_median`) | `3047.80` | `3029.15` | **`3034.43`** | **`3031.23`** |
| `pp` `8192` / `32768` (`gpu_tps_median`) | `2393.89` / `1943.06` | `2771.35` / `2110.05` | `2666.16` / `1915.51` | `2657.39` / `1910.45` |
| DFlash2 (`drafts=7`, `code_1024`) | `143.57 tok/s` (`6.056` acc, `128/128`) | `142.55 tok/s` (`6.056` acc, `128/128`) | `141.32 tok/s` (`6.056` acc, `128/128`) | `141.05 tok/s` (`6.056` acc, `128/128`) |

```text
shelf-bench tg --model-dir <qwen38-27b-exl3-4bpw-mul24> --mode forward --context <2048|8192|32768> --tokens 64 --warmup 3 --kv-cache-dtype <bf16|fp8|rotg4:k4v4|rotg4:k5v4>
shelf-bench pp --model-dir <qwen38-27b-exl3-4bpw-mul24> --mode forward --prompt-tokens <2048|8192|32768> --prefill-chunk 2048 --warmup 1 --runs 3 --kv-cache-dtype <bf16|fp8|rotg4:k4v4|rotg4:k5v4>
shelf-compute --model-dir <qwen38-27b-exl3-4bpw-mul24> --dflash2-model-dir <dflash2-drafter-exl3-4bpw-mul24> --dflash2-drafts 7 --kv-cache-dtype <bf16|fp8|rotg4:k4v4|rotg4:k5v4> --temperature 0 --max-new-tokens 128
```

## 記録規則

- 新しい計測をしていない数値は更新しない。
- 速度の数値は、生成結果が一致している rep からのみ採用する。一致アンカー
  （`GENERATED_IDS` の sha1、`GREEDY_TOKEN_SUM` など）を同じ節に併記する。
  `GENERATED_IDS` の sha1 は次で取る。

  ```sh
  grep '^GENERATED_IDS=' <output> | sed 's/^GENERATED_IDS=//' | sha1sum
  ```

- 速度に関する主張には計測条件（revision / commit / GPU / コマンド）を添える。
- 絶対値は GPU の温度・クロック状態でも振れる。同一条件の交互測定と run 間中央値で
  判定し、日付の違う値を直接比較しない。
- ここに無い性能値が必要な場合は推測せず、methodology の手順で新規計測し、
  日付・revision・commit とともに追記する。
