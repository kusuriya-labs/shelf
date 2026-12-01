# Inkling-2-Mini：EXL3-INT8 の実活性校正と R9700 実行

[Issue #48](https://github.com/jyohukuchan/shelf-swarm-lab/issues/48)。実験 `exp-issue48-inkling2-exl3`、実行 `run-20261201T004822Z-4ba8e0a9`。実装は `638a8f5a`。比較元は [M3](issue36_inkling2_m3_real_e2e.md) の `ff0306a0`。

## 変換の条件

- 原本は `thinkingmachines/Inkling-2-Mini` の `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`。テキスト 822 テンソル。Colab では原本を Hugging Face から直接取得し、別ファイルの MTP は取得対象から除いた。
- ROCm 専用の同梱ビルドには CUDA のコンパイル単位が含まれないため、Colab には [公開 CUDA 量子化器の固定版](https://github.com/jyohukuchan/EXL3-INT8_Quantizer/tree/3f3c34137b7f7db01a6faeceeaa64fb377bcd906) を使用。期待する codebook は `mul1`、乗数は `0x00DCD12D`。Q/K/V/O と expert の `w13`（gate/up が交互）・`w2` は 4 bpw、`unembed` は 6 bpw、`out_scales=always`。対象は計 6,241 射影。
- NVFP4 ではニブルを E2M1 として読み、16 要素ごとの E4M3 scale と expert ごとの `amax / denominator` を掛ける。MXFP8 では E4M3 に 32 要素ごとの E8M0 scale を掛ける。いずれも BF16 に丸めた重みで校正する。
- 標準コーパスの各行を独立した文脈とし、Prelude → Core 3 回 → Coda の 48 訪問を再現する。Core の再開時は直前の Core の２残差ブロックをメッセージバンクに退避し、Prelude のスタックを復元する。局所 attention でも再訪時の Q/K/V は個別に制御する。`w2` の入力はルーティング係数と softcap を適用した後の BF16 活性。`XᵀX` はルーティング先と物理射影でまとめてから正則化する。未訪問の expert に単位行列を代入しない。

## 校正器の照合

M3 の `quality.ids` の先頭９トークンを変換器の CPU 計算に通し、最後の位置の logits を M3 の保存済み R9700 出力（語彙 200,058）と比較した。KL（GPU → 校正器）は 0.0005174032、コサイン類似度 0.9999164、最大絶対差 0.83147、top-1 は双方 ID 13。`job-20261201T010423Z-fd26be97`。これは校正用の配布重み経路の確認であり、再量子化後の品質測定ではない。

Colab は A100 high-mem と H100 の割り当てが HTTP 503 となった。L4（23,034 MiB）、PyTorch 2.14.1+cu130 を使用。32 行 × 256 トークンでは層 19、22 に未訪問の expert があった。128 行 × 256 トークンでは層 22 の expert 123 だけが未訪問だった。この expert の router bias は −0.97732675（同層の最小値）。この観測だけではすべての入力で選ばれないとはいえない。

### Core の量子化試験

L4 で CUDA 拡張をビルドし、物理層 6 の実重み３射影を変換した。下表のサンプル数はパス 1／2／3 の順。生成したトレリスをローカルに転送し、独立した NumPy デコーダー、128 要素の Hadamard 変換、グループ単位の INT8 活性量子化で読み戻した。比較入力は校正用ではなく M3 コーパスの先頭９トークン。１射影の結果を全モデルの品質とみなさない。

| 射影 | 校正サンプル | 変換（秒） | 比較行 | 配布重みに対するコサイン類似度 | 相対 L2 |
|---|---:|---:|---:|---:|---:|
| Q | 32,768／32,768／32,768 | 5.065 | 27 | 0.998956 | 0.04569 |
| expert 0 `w13` | 237／239／674 | 1.081 | 14 | 0.998417 | 0.05626 |
| expert 0 `w2` | 237／239／674 | 0.699 | 14 | 0.998851 | 0.04793 |

## R9700 検証

| ゲート | ジョブ | 結果 |
|---|---|---|
| Class 0、ROCm 10.2／Release | `job-20261201T010326Z-3507027a` | CPU CTest 164/164、spill と private segment の契約検査に合格 |
| Class 1、R9700 | `job-20261201T010422Z-f476465a` | ネイティブ合成・ネイティブ実モデル・EXL3 合成の 3/3、スキップなし |

EXL3 の expert カーネル試験では、異なる expert を非連番で選び、broadcast 入力と個別入力の両方を CPU の独立したトレリス復号・Hadamard 計算と照合した。合成 bundle では 24 層の読み込み、6-bit head の語彙パディング、有限で入力に応じて変化する logits、prefill／逐次実行のバイト一致を確認した。ネイティブの３位置の top-1 と誤差は M3 と同じだった。
