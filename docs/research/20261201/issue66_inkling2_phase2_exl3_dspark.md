# Inkling-2-Mini：EXL3-INT8 の decode / prefill 統合と同梱 DSpark ドラフターの調査

[Issue #66](https://github.com/jyohukuchan/shelf-swarm-lab/issues/66)。実験 ID は `issue66`、実行 ID は `forge-issue66-202612011725`。ブランチは `exp/issue66-inkling2-phase2-exl3-dspark`（起点は PR #61 の `3ef7a270`）。

**結果：統合と EXL3 の高速化は部分的に達成、DSpark の高速化は達成できなかった。** 統合したネイティブは prefill と decode の両方を保った。EXL3 は decode が 22.85 → 90.4 tok/s（3.96 倍）、prefill が 12.2 → 2,805 tok/s（pp 2,048）になり、品質ゲートは通ったが、目標の `tg` 125〜150 tok/s、`pp` 4,500〜6,500 tok/s には届かなかった。DSpark は構造を確定して HIP で実装し、greedy 軌跡の再生で受理長を測ったが、8 行 verify が単一トークン decode の約 4 倍かかるため、実効速度は AR を下回った。

## 1. 3 本柱の統合

`3ef7a270`（PR #61）へ PR #52（`origin/exp/issue51-inkling2-prefill-fast`）と PR #55（`origin/exp/issue48-inkling2-exl3`）を順にマージした。競合は `test_inkling2_gpu.cpp`、`executor.{h,cpp}`、`gpu_ops.hip`、`cmake/tests.cmake`。EXL3 の経路は #55 が 1 トークンずつの `step` だったため、複数行に対応させた。

統合直後のネイティブ配布重み（`job-20261201T083847Z-13ded54e`、`job-20261201T084222Z-a2d888d4`）：`tg` ctx=128 が 76.86 tok/s、`pp` 2,048 が 3,098.8 tok/s で、decode と prefill が両立した。Inkling GPU 試験は合成・実チェックポイント・full0 の 3 件が合格した。

## 2. Phase 2：EXL3-INT8（4 bpw、lm_head 6 bpw）

### 実装

- **decode（HIP Graph 内）**：`exl3_decode.hip` に 4 つの専用カーネルを追加した。
  - `inkling2_exl_gemm`：各ブロックが自分の K 分割の活性だけを Hadamard 回転・INT8 量子化し、同じ起動で trellis を復号して INT8 WMMA を行う。N-major（dense）と K-tile 順（expert）の両方に対応する。
  - `inkling2_exl_project`：K 分割の総和、出力回転、BF16 丸めを行う。o 射影では attention の short conv、`w13` では softcap 付き SwiGLU とルーティング係数、`w2` では 8 expert の総和・MLP short conv・残差加算を同じ起動に含める。
  - expert の ID はデバイス上の top-k 結果から読み、Graph の再生ごとに変わっても再キャプチャしない。1 visit あたりの EXL3 関連の起動は 8 本。
- **prefill / 複数行**：256 行以上の射影は、行ごとのスケールにそろえた dense INT8 平面（trellis を一度展開）と INT8 WMMA タイルで処理する。routed expert は `group_experts` の 16 行タイルを group plan に変換し、既存の grouped カーネルを使う。`SHELF_INKLING2_EXL3_EXPERTS=plain|fused|rotated` で素の grouped、2 グループ融合、活性を 1 回だけ回転する経路を選べる（既定は `rotated`）。
- 語彙射影（6 bpw）は既存の `rotate_quantize` / GEMM / `rotate_out` の経路（Graph 内）を使い、融合していない。

### 計測（R9700 排他、5 ペア AB/BA）

`job-20261201T124229Z-a133a74d`（2,341 秒）。`shelf-lab submit --class heavy`。ネイティブの A は decode が #61 のバイナリ、prefill が #52 のバイナリ、EXL3 の A は #55 のバイナリ。B は本ブランチ。入力は M3 の `corpus.ids`、`pp` は `--runs 1`、`tg` は `--tokens 32 --warmup 4`。表は 5 ペアの中央値（tok/s）。

| 条件 | A | B | B / A | B の範囲 |
|---|---:|---:|---:|---|
| ネイティブ `tg` 128 | 76.75 | 76.79 | 1.001 | 76.46〜76.87 |
| ネイティブ `tg` 2,048 | 73.65 | 73.47 | 0.998 | 65.64〜73.68 |
| ネイティブ `pp` 512 | 2,489.5 | 2,424.3 | 0.974 | 2,407〜2,441 |
| ネイティブ `pp` 2,048 | 3,103.4 | 2,996.9 | 0.966 | 2,975〜3,004 |
| EXL3 `tg` 128 | 22.85 | **90.44** | 3.96 | 90.41〜90.60 |
| EXL3 `tg` 2,048 | 9.77 | **86.64** | 8.87 | 86.51〜86.88 |
| EXL3 `pp` 512 | 20.24 | 1,962 | 97 | 1,890〜2,063 |
| EXL3 `pp` 2,048 | 12.24 | **2,805** | 229 | 2,698〜2,824 |

- ネイティブの prefill は A に対し約 2〜3% 遅い（5 ペアすべてで B が下）。decode は同等。原因は未調査で、short conv の履歴を 16 スロットに、SWA の KV リングを window + 16 に広げた変更（§4）が候補。ネイティブ `tg` 2,048 の B に 65.64 の外れ値が 1 回ある（pair 3）。
- EXL3 の目標（`tg` 125〜150 tok/s、`pp` 4,500〜6,500 tok/s）は**未達**。EXL3 の理論上限 226.4 tok/s に対する帯域効率は decode で約 40%。

expert の経路（`pp` 2,048、各 2 回、`shared` クラス、他ジョブの影響あり）は plain 2,060 / 2,314、fused 2,174 / 2,800、rotated 2,772 / 3,032 tok/s。

### decode の GPU 時間（`rocprofv3 --kernel-trace`、`job-20261201T105655Z-170359e3`）

18 ステップ（ctx=8、`tg --tokens 16 --warmup 2`）の集計から、EXL3 の 1 ステップで主なカーネルは、expert の GEMM が約 3.1 ms（`w13` / `w2` の 96 起動、1 起動 平均 32.8 µs）、dense 射影の GEMM が約 1.2 ms、BF16 射影（R / gate / sink / tap）が約 1.5 ms、残りが mix・controller・attention・ルーター・出力側カーネル。GPU 稼働の合計は約 8.9 ms/ステップで、壁時計 11.1 ms との差（約 2 ms）は約 1,000 起動の間隙。

K 分割数（`SHELF_INKLING2_EXL3_SPLITS=qkv,o,w13,w2`、`job-20261201T121956Z-53eed377`、各 2 回）は組み合わせにより 84.7〜90.7 tok/s で、既定（3,4,2,3：87.7 / 88.9）に対して有意な改善がなかった。`2,3,1,1` が 89.4 / 90.7、`4,4,4,4` が 89.7 / 88.4。

### 品質（6 実文書、各 256 位置、1,536 位置）

`shelf-bench quality --positions 256`、文書は [Issue #47 の固定プロトコル](issue47_inkling2_perf_opt.md#事前に固定した実文書の評価法)と同じ 6 本。判定は文書を標本とした全体 PPL 差 ±0.5% かつ片側 95% 上限 < +0.5%。`job-20261201T124202Z-178aea82`、`issue66/quality_metrics.py`、`quality.sh`。

| 比較 | 全体 PPL 比の差 | 片側 95% 上限 | 判定 |
|---|---:|---:|---|
| EXL3（本ブランチ）vs EXL3-M3（#55 の旧実行系） | **−0.459%** | **+0.058%** | **合格** |
| ネイティブ（本ブランチ）vs ネイティブ M3 | −0.258% | +0.329% | 合格 |
| EXL3（本ブランチ）vs ネイティブ M3（記録） | +0.034% | +1.457% | — |
| EXL3-M3 vs ネイティブ M3（記録） | +0.496% | +2.287% | — |

文書別（EXL3 本ブランチ vs EXL3-M3）の PPL 差は −0.92 / −1.43 / −0.13 / −0.51 / −0.01 / +0.25%、top-1 一致は 245〜255 / 256。EXL3 の dump は 6 文書とも独立 2 回でバイト一致した。

### 検証

- CPU CTest 164 / 164 合格、スキップ 0（`job-20261201T131312Z-49d37697`）。
- `tools/check_kernel_spills.py`：`inkling2_exl_*` 7 カーネルと `dspark_*` 13 カーネルを含め、VGPR spill・SGPR spill・private segment がすべて 0。
- GPU 試験：`test_inkling2_gpu`（EXL3 の decode 射影・expert の 3 方式、short conv の 16 スロット履歴、verify の巻き戻しを追加）、`test_inkling2_exl3_gpu`、`test_inkling2_exl3_real_gpu`（Graph 再生と eager のバイト一致を追加）が合格（`job-20261201T121956Z-53eed377`）。EXL3 実モデルの prefill と decode の比較は cos 0.99969、KL 5.3e-5、top-1 一致で、しきい値は EXL3 の場合 cos > 0.999 とした（ネイティブは 0.9999 のまま）。decode と複数行は縮約順が異なるため、BF16 丸めの境界で logits がずれる。
- ネイティブ実モデル・full0・EXL3 実モデルの最終確認は §6。

## 3. Phase 3：同梱 DSpark（`mtp.safetensors`）

### 構造（参照実装 `~/reference/dangxingyu__megakernel-zoo/engines/inkling-2-mini_b200/offline-c/engine/c/draft.py` と `eng.py` から確定）

- 3 層・8 行ブロックのドラフター。ブロックは [anchor の埋め込み（target の embed norm 後）, mask × 7]。各層は pre-norm、Q/K の head 単位 RMS、RoPE（θ=1e6、`local_layer_ids` の層 0・2 は窓 1,024）、GQA 24/8、ブロック内は非因果、SwiGLU の MLP（中間 9,216）。
- ターゲットから 4 タップを取る：partial（現在ブロックの行）を visit 4・22・40 の後、および final norm 出力（`target_layer_ids [5, 23, 41, 48]`）。`fuse_weight` [4,4] は softmax して BF16 に丸め、行 0〜2 が各層の context K/V の混合、行 3 が Markov ヘッドの特徴の混合に使われる。context K/V は `k_proj_ctx` / `v_proj_ctx` と `k_norm_ctx` で、位置ごとに書き込む。
- Markov ヘッド（`rnn_hidden`）：`rnn_proj` [768, 5120] を再帰部 [512] と context 部 [4608]（ブロック出力と特徴）に分け、GRU 風のゲートで状態（256）を更新し、`hidden_out` と target の unembed を畳み込んだ `fold`（BF16）で logits へのバイアスを作る。base logits は target の unembed、softcap は target と同じ 30。7 ステップを逐次に argmax する。
- 1 サイクル：[anchor, d1..d7] の 8 行を target が 1 回の verify で処理し、先頭一致数 a を受理して a+1 トークンを確定、8 行の特徴を context に追加、anchor = tgt[a]。

### 実装（本ブランチ）

- `dspark.hip` / `dspark.h`：ドラフターの全体（重みの読み込み、`fold` の GPU 計算、context 追加 `append`、提案 `propose`、13 個のカーネル）。ターゲットが BF16 の語彙射影を持つ場合のみ（EXL3 は `Status::unsupported`）。
- `SHELF_INKLING2_FEATURES=1|device`：4 タップの記録。`shelf-bench tg --mode greedy` が `SHELF_INKLING2_TRACE_FILE` に軌跡（`PSFEAT01`）を書く。
- verify の巻き戻し：short conv の履歴を 16 スロット、SWA の KV リングを window + 16 にして、棄却行が以後の窓に残らないようにした。`Executor::rewind` は位置だけを戻す。合成試験（`test_inkling2_gpu`）で、verify 後の巻き戻しが連続実行と一致することを確認した。
- 投機ループ：`SHELF_INKLING2_SPEC=1`（`SHELF_INKLING2_FEATURES=device` が必要）の `tg --mode greedy`。
- `issue66/dspark_replay.py`：参照 TorchDraft の CPU（PyTorch）再現。greedy では受理数がドラフトとターゲット軌跡の先頭一致数に等しいため、軌跡の再生で τ が決まる。

### 受理長 τ（greedy 軌跡の再生）

プロンプトは英語・日本語・コード各 4（`issue66/prompts/`、M3 と同じ chat template）、各 640 トークン生成（EOS で打ち切り）。τ = 平均（受理数 + 1）、全サイクルの加重平均。`full8` は 7 ドラフトすべてを検証、`cut` は累積確率 0.3 でドラフト長を打ち切る場合（平均 verify 行数 `rows`）。

| ターゲット | 言語 | サイクル | τ（full8） | τ（cut） | rows（cut） |
|---|---|---:|---:|---:|---:|
| ネイティブ | 英語 | 1,189 | 2.10 | 2.06 | 3.88 |
| ネイティブ | 日本語 | 1,392 | 1.72 | 1.65 | 3.09 |
| ネイティブ | コード | 677 | **3.60** | 3.54 | 5.49 |
| EXL3 | 英語 | 1,221 | 2.02 | 1.97 | 3.71 |
| EXL3 | 日本語 | 1,401 | 1.74 | 1.67 | 3.00 |
| EXL3 | コード | 659 | 3.53 | 3.46 | 5.35 |

プロンプトごとの τ（ネイティブ）は英語 1.88〜2.31、日本語 1.63〜1.83、コード 3.05〜4.29。ドラフト語彙射影に使う unembed は EXL3 でもネイティブの BF16 を使った。

### verify の正確性と実効速度

- **出力の一致**：8 行ずつの verify 経路と、単一トークン decode（融合カーネル）が作った系列の argmax を 641 行比べると、不一致は 2〜21 行（0.3〜3.3%）。ネイティブの 12 軌跡は 2〜17、EXL3 は 4〜21。この数値差により、投機デコードの出力は AR 単体の greedy 出力と**バイト単位で一致しなかった**（実機の 6 実行すべてで、先頭一致が 34〜147 トークンで食い違う）。ドラフトの採否は verify の argmax が決めるので、出力は verify 経路の greedy だが、融合 decode 経路の greedy とは別。
- **verify の時間**（`pp --prompt-tokens N --runs 20`、`job-20261201T111016Z-3eae17c1`）：ネイティブ 8 行 94 ms、16 行 211 ms（単一トークン decode は 13 ms）、EXL3 8 行 40 ms、16 行 54 ms（decode は 11 ms）。ネイティブの 8 行は 1 行ずつの expert GEMV 経路で、`SHELF_INKLING2_GROUPED_MIN=8` の grouped 経路では悪化した。
- **実機の投機デコード**（ネイティブ、`job-20261201T111929Z-ded0e3a6`、384 トークン）：AR 74〜77 tok/s に対し、英語 18.3〜19.5、日本語 13.8〜14.5、コード 28.0〜32.1 tok/s。τ は英語 1.96〜2.09、日本語 1.48〜1.55、コード 2.99〜3.36。1 サイクルは約 100 ms で、verify と、ドラフトの 60 起動前後・ホスト側の argmax（8 × 200,058 の logits を CPU で走査）が支配する。
- **実効速度の見積り**（τ / サイクル時間、EXL3 の verify 40 ms を使い、ドラフトとホスト処理を 0 と仮定した上限）：コードで 3.5 / 40 ms = 約 88 tok/s、英語で約 51、日本語で約 43 tok/s。いずれも AR の約 90 tok/s 以下で、**250〜380 tok/s は達成できない**。MoE の expert は 8 トークンで約 6 倍の異なる重みを読むため、verify の重み帯域が decode の約 4 倍になる。目標に届くには verify が decode の約 1.3 倍以内になる必要がある。

### 残作業（設計）

1. verify を expert の和集合を 1 回だけ読む経路（EXL3 は group plan の `rotated` が既にある）にし、行数 8 で decode の 2 倍以内に近づける。ネイティブの小バッチ（8 行）は grouped MoE の 16 行タイルを使う経路の調整が必要。
2. argmax を GPU に移し、verify の logits 全体をホストへ転送しない。ドラフト全体を Graph にする。
3. EXL3 ターゲットでは、ドラフトの base logits に使う BF16 unembed の常駐（約 0.9 GB）か、EXL3 head を使う経路が要る。
4. 厳密な一致を保証するには、verify が decode と同じ数値を出す必要がある（decode の融合カーネルを複数行に拡張する）。

## 4. 変更の副作用

- short conv の履歴は 16 スロット、SWA のリングは window + 16 になり、KV と状態の確保量が増える（SWA は 16 位置 × 約 20 層分、数 MB）。
- `SHELF_INKLING2_EXPERTS=fast` かつ BF16 の経路の出力は変わらないが、ネイティブの prefill は §2 の表のとおり約 2〜3% 遅い。

## 5. 再現

```bash
# 品質（A: EXL3-M3 は #55 の shelf-bench）
docs/research/20261201/issue66/quality.sh <bench> <model> <out dir> <suffix> <arena GiB>
python3 docs/research/20261201/issue66/quality_metrics.py <base dir> <base suffix> <cand dir> <cand suffix>
# DSpark の τ
SHELF_INKLING2_FEATURES=1 SHELF_INKLING2_TRACE_FILE=<trace> shelf-bench tg --mode greedy --context <N> --tokens 640 ...
python3 docs/research/20261201/issue66/dspark_replay.py <Inkling-2-Mini dir> <trace>
```

すべて `shelf-lab submit` 経由、`ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`、ROCm 10.2、Release、`gfx1201`。

## 6. 最終確認

最終ビルドで `test_inkling2_real_gpu`、`test_inkling2_real_full0_gpu`、`test_inkling2_exl3_real_gpu` がすべて合格した（スキップなし、`job-20261201T135211Z-763e27fc`）。
