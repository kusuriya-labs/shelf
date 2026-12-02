# Issue #64：Qwen3.6-35B-A3B の MTP と DFlash2 の受理長監査

対象は単一 R9700（gfx1201）、ROCm 10.2、BF16 KV、greedy、同時要求数 1。
実験 ID は `issue64-qwen36-spec-mtp-dflash2`。受理判定は生成文字列ではなく、
同一ターゲットの AR が出した全トークン ID を基準にする。

**最終判定：この条件では AR を既定とする。** Qwen3.6 BF16 では、6 ドメイン各
2 問・各 256 トークンについて、MTP、DFlash2 ともに AR と **3,072/3,072 ID 一致**した。
incoai の DFlash2 は日本語解説で受理長が短く、6 ドメインのいずれでも AR より速くなかった。
MTP は数学・JSON でのみ AR を上回った。機能検証は合格、汎用的な高速化としての採用は見送る。

## ドメイン別の実測

元の 12 問を実行した排他ジョブは `job-20261201T090240Z-d7e53d8c`。
日→英の `ja-translate-2` は全方式が同じ 246 ID で自然終了した。36 測定をすべて
記録したが、256 トークンの条件で終了コードは 1 となった。原記録は残し、
長い日→英の追加問題（`ja-translate-3`）を同一条件で測定した
（`job-20261201T111238Z-7b4a2415`、終了コード 0）。両ジョブとも `contamination_flag=0`。
表は各方式が 256 トークン完走した 12 問のみ。早期終了例を含む全 13 問でも、
各方式が AR と **3,318/3,318 ID 一致**した。

|ドメイン|方式|τ|ドラフト ms/round|verify ms/round|実効 tok/s|AR 比|AR と一致した ID|
|---|---|---:|---:|---:|---:|---:|---:|
|日本語解説|AR|—|—|—|8.09|1.000|基準|
|日本語解説|MTP|1.476|15.648|307.873|7.64|0.944|512/512|
|日本語解説|DFlash2|0.815|5.643|224.105|7.87|0.972|512/512|
|翻訳（英日・日英）|AR|—|—|—|8.19|1.000|基準|
|翻訳（英日・日英）|MTP|1.727|17.872|330.434|7.83|0.956|512/512|
|翻訳（英日・日英）|DFlash2|1.440|5.198|296.653|8.08|0.987|512/512|
|日本語仕様コード|AR|—|—|—|8.27|1.000|基準|
|日本語仕様コード|MTP|1.965|15.470|358.921|7.92|0.958|512/512|
|日本語仕様コード|DFlash2|1.833|4.962|343.501|8.13|0.983|512/512|
|英語説明|AR|—|—|—|8.27|1.000|基準|
|英語説明|MTP|1.615|15.363|322.197|7.73|0.935|512/512|
|英語説明|DFlash2|1.476|4.892|389.814|6.26|0.757|512/512|
|英語コード|AR|—|—|—|8.26|1.000|基準|
|英語コード|MTP|2.355|15.422|405.566|7.97|0.965|512/512|
|英語コード|DFlash2|2.592|4.893|478.600|7.42|0.898|512/512|
|数学・JSON|AR|—|—|—|7.66|1.000|基準|
|数学・JSON|MTP|5.892|15.638|835.123|8.10|1.057|512/512|
|数学・JSON|DFlash2|6.500|5.066|1110.871|6.72|0.877|512/512|
|12 問合計（3,060 decode token）|AR|—|—|—|8.12|1.000|基準|
|12 問合計（3,060 decode token）|MTP|2.103|15.947|378.520|7.86|0.968|3,072/3,072|
|12 問合計（3,060 decode token）|DFlash2|1.818|5.168|378.090|7.34|0.904|3,072/3,072|

**日本語の受理長（定量判定）。** `incoai` DFlash2 は **日本語自然文生成において明確な受理長劣化** を示す。日本語解説（`ja-explain-1,2`）では τ = 0.815 と 1.0 未満に落ち込み、同ドメインのネイティブ MTP（τ = 1.476）比 **−44.8%**、英語説明の DFlash2（τ = 1.476）比でも **−44.8%** である。日本語仕様コードでも DFlash2 は 1.833 と英語コード（2.592）比 −29.3%、MTP（1.965）比 −6.7% となった。さらに翻訳を出力言語別に見ると、入力が英語で出力が日本語の英→日（`ja-translate-1`）では DFlash2 0.903 vs MTP 1.429（**−36.8%**）である一方、入力が日本語で出力が英語の日→英（`ja-translate-3`）では DFlash2 2.400 vs MTP 2.110（**+13.7%**、246 トークン自然終了の `ja-translate-2` も DFlash2 1.894 vs MTP 1.764）であった。英語コード（2.592 vs 2.355）および数学・JSON（6.500 vs 5.892）でも DFlash2 が MTP を上回っており、劣化の主因は入力言語ではなく **出力側の日本語自然文トークン分布に対するドラフター重みの学習偏重** と切り分けられる。

**実用上の選択。** 日本語解説・翻訳・日本語仕様コードでは、MTP のほうが長く受理したが、ドラフト時間が短い DFlash2 のほうが若干速かった。それでも AR の 0.972～0.987 倍である。英語説明・英語コードは AR、数学・JSON は MTP が最速だった。ただし数学・JSON の MTP の 1.057 倍は、AR 側の `math-json-2` が 35,757.2 ms（7.13 tok/s）へ遅延した 1 問・1 回での観測値であり、反復による再現性や量子化本体での優位は未確認。

全 39 測定のカウンタ・時間・SHA-256 ハッシュと全問の入力・方式別出力 ID の生データは公開リポジトリから除外した。
これらの結果は BF16 原本の一部 expert をホストに置く構成での実測であり、
全重みを VRAM に置く 3.6 EXL3 の性能値ではない。

## 速度倍率が伸びない要因と次段タスクへの引き継ぎ条件

### 現行 1 行逐次 verify で速度倍率が伸びない理由

1. **ターゲット forward 回数が τ に依存せず AR と同数になる構造**: `src/shelf/engine/speculation.hip` では MoE greedy 実行時に `serial_verify = true` を強制している。これにより `mtp_verify_serial` および `dflash2_spec_step_impl` は 1 ラウンドにつき `1 + accepted` 回の 1 行 `DECODE`（`run_single_target`）を逐次実行する。255 デコードトークン全体での 1 行ターゲット forward 回数は $\sum (\text{rounds} + \text{accepted\_drafts}) = 255$ 回となり、τ によらず AR 単体（255 回）と完全に等しい。実際、DFlash2 が τ = 6.727（33 ラウンド）を達成した `math-json-1` でも `verify_ms` は 30,950.43 ms であり、AR の `decode_ms`（30,796.0 ms）とほぼ同一である。ここにドラフト時間（MTP 平均 15.947 ms/round、DFlash2 D2H 込み平均 5.168 ms/round）が純増として加算されるため、原則として AR 比 < 1.0 に留まる。
2. **BF16 原本のホストオフロードによる PCIe 帯域律速と遅延揺らぎ**: `Qwen-Qwen3.6-35B-A3B`（71.9 GB）は単一 R9700 の arena 容量（30.99 GiB）に収まらず、`qwen35moe_model_load.cpp` は先頭側の一部層のみ VRAM（18.61 GiB）に常駐させ、残余層の routed expert（45.00 GiB）をページ固定ホストメモリへ配置する。`bf16_expert_gemv` が 1 トークンごとに選択された expert を PCIe 経由で読むため、1 行あたり基準約 121 ms（約 8.2 tok/s）を要し、さらにホスト帯域やメモリ参照の揺らぎが生じた回（`en-prose-2` DFlash2 の `verify_ms` 44,650.27 ms、`math-json-2` DFlash2 の 44,588.81 ms、`math-json-2` AR の `decode_ms` 35,757.2 ms）では 140〜175 ms/token まで悪化する。

### 次段タスク ①：`qwen35moe` バッチ $B=8$ verify への引き継ぎ条件

- **前提ターゲット**: `Qwen3.6-35B-A3B-EXL3-INT8-4bpw-mul24` 等、全 40 層の routed expert が単一 R9700 VRAM に収まる量子化本体を用い、`offload experts` による PCIe 律速を排除した上で着手する。
- **実装条件**: `src/shelf/engine/speculation.hip` の `serial_verify` 強制を解除し、$B=8$（anchor 1 行 + draft 7 行）を 1 回の `SPEC_VERIFY` で検証する経路および GDN snapshot / compact rollback（`MtpGdnRankState` / DFlash2 `chain_chunk`）を有効化する。
- **受け入れ基準（lossless と速度）**: MoE では `actual_rows == 1` の `one_row_gate_up_swiglu_kernel` と複数行（$B=8$）の `try_launch_moe_grouped_exl3` / `bf16_expert_gemv`、backbone 線形、GDN `SPEC_VERIFY` の間で縮約順差による near-tie argmax 反転が起こり得る。`test_qwen35moe_rows_parity` に加え、本監査と同じ 6 ドメイン 12 問（各 256 トークン）で **AR 単体（$B=1$）と 3,072/3,072 ID 一致**を維持し、かつ実効 tok/s で **AR 比 > 1.0** を確認すること。

### 次段タスク ②：ドラフター軽量量子化（FP8 / EXL3）への引き継ぎ条件

- **DFlash2 ドラフター**: 現状 BF16 で 0.98 GiB（1,052,513,456 バイト）、`draft_ms/round`（D2H 込み）平均 5.168 ms（MTP の約 1/3）。`src/shelf/runtime/dflash2/weights.cpp` は `fc.weight` および 6 層の Q/K/V/O・gate/up/down に対する **EXL3-INT8 mul24** と **block128 FP8 E4M3** の混在読み込みに対応済みである（dynamic conv・candidate selector・norm は BF16 維持）。また `incoai` 重み自体は日本語自然文 τ = 0.815 と低いため、日本語負荷には日本語対応 DFlash2 重みの検証または MTP 併用を前提とする。
- **ネイティブ MTP ドラフター**: 現状 `qwen35moe_model_load.cpp` は `mtp.layers.0.mlp.experts.*` を BF16 のまま VRAM 常駐（約 1.5 GiB）させており、7 ステップ逐次ドラフトで平均 15.947 ms/round を要する。256 routed experts および `mtp.fc.weight` への FP8 / EXL3 適用により VRAM 消費と `draft_ms/round` を圧縮する。
- **受け入れ基準**: ターゲット側の greedy 検証により **AR 出力との 100% ID 一致（lossless）を保持**しつつ、BF16 ドラフター対比で **6 ドメイン平均 τ の有意な低下がないこと**、および **ドラフター VRAM 占有量と `draft_ms/round` の実測削減**が確認できること。

## 使用する重み

- 公式 BF16 原本 `Qwen-Qwen3.6-35B-A3B` は 26 shard。index の総バイト数は
  71,903,645,408。`mtp.*` は 19 テンソルで、`mtp.fc.weight` と full attention
  1 層、router、共有 expert、融合済み BF16 expert 2 平面を含む。
- EXL3 出力に MTP がない場合は `--mtp --mtp-dir <3.6 の BF16 原本>` を指定する。
  3.5 EXL3 本体はこの読み込み経路の配線検証にのみ使う。
- [incoai の DFlash2](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2/tree/51ef7b6923ad6c14cb1bb41c37a9041446496ab6)
  は Apache-2.0。`model.safetensors` は 1,052,513,456 バイト。モデルカードの
  acceptance length は補正トークンを含む completion tokens / verify steps であり、
  本監査の τ と定義が異なる。

| ドラフター | architecture | ブロック | attention | 取り出すターゲット層（0 始まり） | mask ID |
|---|---|---:|---|---|---:|
| incoai | `DFlash2DraftModel` | 8 | sliding 6 層、窓 2048 | 1, 6, 11, 16, 22, 27, 32, 37 | 248077 |
| [zan 日本語版](https://huggingface.co/zan/Qwen3.6-35B-A3B-DFlash-ja/blob/main/config.json) | `DFlashDraftModel` | 16 | full 8 層 | 1, 10, 19, 28, 37 | 248070 |
| [z-lab](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash/blob/main/config.json) | `DFlashDraftModel` | 16 | sliding 5 層（窓 4096）＋ full 1 層 | 1, 6, 11, 16, 22, 27, 32, 37 | 248077 |

日本語版は DFlash2 の日本語向け重みではない。incoai の `selector_rank=256`、
`selector_top_k=16` の候補選択と 2 タップの動的畳み込みを持つ経路とは区別する。

## 比較方法

対象プロンプトは 6 ドメイン各 2 問（翻訳は英日・日英を別々に含む）とし、
公式 tokenizer の同じ入力 ID を各方式に渡して比較した。
各問 256 トークンを指定し、短い出力は生成数を明示して受理試験では不合格とする。
モデル読み込みと prefill を除いた `DECODE_MS` を使い、最初のトークンは速度の分子に含めない。

- τ = Σ `ACCEPTED_DRAFTS` / Σ `ROUNDS`（補正・ボーナストークンは分子に含めない）。
- ドラフト時間・verify 時間は Shelf 単発 CLI の `DRAFT_MS` / `VERIFY_MS`。
  DFlash2 は候補がホストで使えるまでの待ち時間とコピー（`DFLASH2_D2H_MS`）をドラフト時間に含める。
  ホスト側の区間計時であり、非同期 GPU の専有時間ではない。
- 実効 tok/s = 1000 × Σ `DECODE_TOKENS` / Σ `DECODE_MS`。倍率は同じドメインの AR 比。
- 出力長を含めて ID 列を比較し、最初の不一致位置と各列の SHA-256 を残す。
  食い違った場合は、速度向上があっても無劣化とは判定しない。

MoE の単発 greedy は両方式とも候補をまとめて作った後、ターゲットの 1 行 decode で検証する。
通常 decode と異なる行数の GEMM や GDN で argmax が変わる問題を避けるためであり、
τ が高くても、これだけで AR より速くなるわけではない。MTP は 1 ラウンド最大 7 提案、
DFlash2 は 8 行ブロック（anchor＋最大 7 提案）である。

（再計測用のベンチマーク手順は `tools/bench_qwen36_spec.py` を参照。）

## 検証記録

| 検証 | 結果 | shelf-lab ジョブ |
|---|---|---|
| CPU CTest（Release） | 163/163 合格、skip なし | `job-20261201T084526Z-6c0dd38c` |
| ISA 検査 | BF16 grouped GEMV、DFlash2 特徴量結合を含め spill=0、private=0 | `job-20261201T083954Z-fffa2e10` |
| DFlash2 特徴量結合・incoai 実重みの context append | 2/2 合格。5/8 タップの各要素と行末 padding を検証 | `job-20261201T083815Z-6a0dfe82` |
| qwen35moe の読み込み・lowering・executor・EXL3・行数の回帰 | 5/5 合格。外部 MTP の BF16 expert を元データとバイト比較 | `job-20261201T085247Z-058edb10` |
| BF16 GEMM の形状・3.8 DFlash2 の実重み・context append | 3/3 合格、skip なし | `job-20261201T090952Z-27d7c020` |
| 3.5 EXL3 での配線確認（16 トークン） | 外部 3.6 BF16 MTP、incoai DFlash2 ともに 3.5 AR と 16/16 ID 一致。ともに 9 ラウンド中 6 提案受理 | AR `job-20261201T083954Z-c8ef62c2`、両ドラフター `job-20261201T084714Z-c052d114` |
| 3.8 EXL3-3.05bpw の単発 E2E | AR と 3.8 DFlash2 は最初の 8 ID が一致、9 個目で分岐（AR=14、DFlash2=15）。この条件では完全一致せず | `job-20261201T090435Z-2693d717` |

3.8 の差が今回の変更によるものかを確かめるため、起点 `6a732098` を別ビルドした。
その比較ジョブ `job-20261201T130035Z-98dcc6fe` と Qwen4Exp MTP の専用 GPU テスト
`job-20261201T125936Z-ce7e7178` は開始前にキャンセルされた。したがって、この 2 件の
非退行判定は Verifier に引き継ぐ。3.6 の全 ID 一致と混同しない。

最初の GPU 回帰ジョブでは、追加ケースまで使い続けたテスト用 arena が不足し、
BF16 形状テストが失敗した。容量を 2.5 GiB に変更し、割り当て失敗時は
カーネルを起動しないよう修正してから、失敗・スキップした 3 件を再実行した。

### 3.6 BF16 原本の短時間確認

`ja-explain-1`、72 入力トークン、32 生成トークン。R9700 排他
`job-20261201T084714Z-ffcea6ac`。両方式とも AR の 32 トークンすべてと一致した。
この 1 問ではいずれも AR より遅い。短い出力のため、ドメイン比較には含めない。

|方式|τ|draft ms/round|verify ms/round|tok/s|AR 比|AR と一致|
|---|---:|---:|---:|---:|---:|---|
|AR|—|—|—|8.26|1.000|基準|
|MTP|2.444|12.750|404.333|8.00|0.969|32/32|
|DFlash2|1.818|4.924|330.871|8.12|0.984|32/32|
