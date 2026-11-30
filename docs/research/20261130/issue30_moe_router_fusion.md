# Issue #30: Qwen3.5 MoE の小バッチ routing 融合

**Forge 判定: ACCEPT。** `amd-Qwen3.5-35B-A3B-MXFP4-e0q` の decode で、router とスロット計画を合わせた実行時間が 58〜63% 短縮した。モデル全体でも B=1、4、16 の各条件で 5 ペアすべて候補が速く、中央値で 2.48%、1.73%、1.59% 短縮した。長文 prefill では新カーネルを選ばず、短縮は確認していない。

## 実装と適用条件

1〜16 行、256 experts、top-8、全 expert が同一デバイスにありスロット変換表が不要な場合に限定した。router、scan、scatter の 3 命令が同じスクラッチを使って連続する場合に 1 dispatch にまとめる。診断用の同期・ダンプなどでは従来の経路を使う。対象外の行数・形状は既存実装に任せる。

1 行を 1 wave が担当する。従来の 64 スレッドの softmax と同じ f32 加算順を再現し、確率の同値は小さい expert 番号から選ぶ。選択された token を expert ごとの 16 ビット相当のマスクに集約し、立っているビット数で行数と token 順の順位を得る。16 行以下では各 expert が 16 行の group を高々 1 個しか使わないため、使用 expert の prefix だけで group 番号が決まる。中間カウンターのグローバルメモリへの書き戻しや、workgroup 間の同期は不要になった。

## 5 ペアの実モデル比較

R9700 (`gfx1201`)、ROCm 10.2、Release、HIP Graph 有効のビルド。A は `b5e873ed`、B は候補。単一 GPU、BF16 KV、offload なし、arena 29 GiB。各ペアで独立したプロセスを使い、順序は AB / BA / AB / BA / AB。全ペアでブローカーの `contamination_flag=0`。

| 条件 | A 中央値 (ms) | B 中央値 (ms) | ペア別の短縮率 (%) | 短縮率の中央値 |
|---|---:|---:|---|---:|
| Decode B=1 | 13.425 | 13.088 | 2.27, 2.48, 3.08, 2.68, 2.28 | 2.48% |
| Decode B=4 | 17.828 | 17.508 | 2.46, 2.03, 1.73, 1.68, 1.64 | 1.73% |
| Decode B=16 | 26.876 | 26.454 | 1.12, 1.66, 1.59, 1.60, 1.48 | 1.59% |
| Prefill 512 | 80.134 | 80.107 | −0.26, 8.93, 0.19, 0.03, 0.04 | 0.04% |
| Prefill 2048 | 238.857 | 238.845 | −0.12, 0.00, −0.54, 0.09, 0.20 | 0.005% |
| Prefill 8192 | 1057.514 | 1057.538 | −0.02, −0.17, −0.002, 0.04, 0.11 | −0.002% |

- 入力は `tools/bench/real_v1/long_16k.txt` をモデルの tokenizer で特殊トークンなしに変換したもの。PSKLDTOK の SHA-256 は `13ba9d70df3971b4e0cd2f6c45d452e3031513312e7cd6c68dd413ce0eca332d`。
- Decode は `shelf-bench quality --context 8 --positions 32 --prefill-chunk 128 --batch-size B --dump /dev/null`。プロファイラを挟まず、語彙幅の f32 logits をホストに戻す同期 `hipMemcpy` の終了を `CLOCK_MONOTONIC_RAW` で記録。4 回目から 32 回目までの隣接する 28 区間の中央値をプロセスの代表値とした。単位はバッチ 1 step の実時間。モデルロードや初期 prefill は含まず、HTTP やサンプリングの時間でもない。
- Prefill は `shelf-bench pp --prompt-tokens N --prefill-chunk 2048 --warmup 1 --runs 3` の `wall_ms_median`。8192 は 2048 × 4 chunk。PP 512 の第 2 ペアは A のみ 87.975 ms と遅く、8.93% を融合の効果とは扱わない。

## カーネル実行時間

`rocprofv3 --kernel-trace` で取得した実モデルの 40 層分の合計。`quality --context 8 --positions 6` の decode 2〜5 について embedding を区間境界とし、各 step の routing 時間を合計して中央値を取った。ロード、prefill、終了処理は含めない。

| バッチ | A: router + scan/scatter (ms) | B: 融合 (ms) | 短縮率 | dispatch 数/step |
|---|---:|---:|---:|---:|
| 1 | 0.428 | 0.180 | 58.0% | 80 → 40 |
| 4 | 0.512 | 0.213 | 58.5% | 80 → 40 |
| 16 | 0.597 | 0.222 | 62.8% | 80 → 40 |

## 検証と実行記録

- Class 0: Release ビルド、`ctest -L '^cpu$'` は 162/162 PASS（外部モデルディレクトリが必要な PLaMo 3 と Qwen4Exp の 2 件は環境変数・モデル不在で skip、本変更とは無関係）。`check_kernel_spills.py` に device 側 assembly を明示させ、カーネルのメタデータ未検出を失敗にした。新しい 256 / 512 スレッド版はともに VGPR 43、SGPR 52、spill 0、private 0 B、LDS 2624 B。
- Class 1: router、grouped linear、combine、lowering、executor、rows parity、1 層 E2E の 7 件が PASS。1 層 E2E の LFS オブジェクトが実験用リモートになかったため、リポジトリの `tools/moe_layer_oracle_fixture.py` で HF f64 参照を再生成して使用した。追加の router テストでは 1、2、4、8、9、15、16 行を HIP Graph に capture/replay し、同値・非有限値、選択 expert/weight、頻度、スロット配置、padding を照合した。既存の 64/65/512 行のテストも PASS。
- 実モデルの teacher-forced 6 位置で B=1/4/16 のいずれも平均 KL=0、logits 最大絶対差=0。`quality` が保存する各位置の第 1 系列の全語彙 logits は、A/B のダンプファイルとしてもバイト一致した。
- 実験 `exp-issue30-moe-router`。baseline プロファイルの run は `run-20261130T134347Z-a47fd2c9`、候補は `run-20261130T140652Z-728cb928`。プロファイルの job は A `job-20261130T135641Z-d5283a65`、B `job-20261130T141934Z-cfc1e576`。
- Class 2 のペア順 job ID: `job-20261130T142300Z-d754dd68`、`job-20261130T145453Z-887bef9f`、`job-20261130T150716Z-14414243`、`job-20261130T151728Z-1bbdda85`、`job-20261130T152803Z-bd01dadf`。
