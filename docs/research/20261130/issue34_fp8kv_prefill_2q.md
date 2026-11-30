# Issue #34: FP8 KV prefill の 2-head staging

- 実験 ID: `exp-issue34-fp8kv-attn-2q`
- Run ID: `run-20261130T140957Z-861bff85`
- [Issue #34](https://github.com/jyohukuchan/shelf-swarm-lab/issues/34) /
  計測の起点: [Issue #32](https://github.com/jyohukuchan/shelf-swarm-lab/issues/32)
- A: `b5e873ed`、B1: `5f85494b`、B2: `41287f7b`。追加の `afa2fef6` は
  混在バッチの verify を除外するだけで、単一リクエストの A/B 条件は変わらない。
- R9700 (`gfx1201`)、ROCm 10.2、Release。ビルド・テスト・計測は `shelf-lab` 経由。
- `shelf-bench` の SHA-256: A は `370c8f37296b4a38c5e867b318dc2f2061429b998930209d00a8ccde9c7720ef`、
  B2 は `e9d82dfebe04244523c8cc265fe0303ba80af8703dfb881d71d0d69696f651cd`。

## 判定

**ACCEPT（Verifier に引き渡し）**。attention 単体の短縮率は全条件で
23.61〜28.97%、実モデルの EXL3 PP16K は +5.34%。短文・decode は
1% を超える低下がなく、出力のビット一致と spill 0 を確認した。
最終版の正しさと品質は、一部の `shared` ジョブが実行待ちだったため、
下記のとおり同じブローカーの `perf` で排他検証した。

## 実装と資源使用量

1 CTA を 256 から 512 スレッドにし、同一 KV head 配下の連続する 2 Q head
それぞれを既存と同じ 8 wave で 64 行ずつ処理する。K/V のロード、V byte 転置、
K/V scale のステージングは CTA 内で一度だけ行う。QK の加算順、P の FP8
量子化、online softmax の行状態、PV の積算順は各 head で独立して維持した。

選択条件は FP8 KV prefill、D=256、page=16、GQA の倍率が偶数、mask および
tree なし、64 行以上、request の最大可視長が 4096 以上。QSA が全可視で
mask を省く場合も、元の request に mask があれば既存経路を使う。
短文・奇数 GQA・マスク付き・BF16・Octave・decode・verify は既存経路を維持する。

| 版 | スレッド/CTA | VGPR | SGPR | LDS B/CTA | private B | VGPR / SGPR spill | LLVM ISA の occupancy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 単一 head | 256 | 203 | 62 | 23,192 | 0 | 0 / 0 | 7 |
| B1: scale を別配列に配置 | 512 | 147 | 40 | 32,792 | 0 | 0 / 0 | 9 |
| B2: scale を K の行パディングに配置 | 512 | 147 | 42 | 32,664 | 0 | 0 / 0 | 9 |

B1 は 32 KiB を 24 B 超過した。B2 は 128 B の scale を K の 16 行に
既にある 8 B ずつのパディングへ移し、同じ CTA の処理を 32 KiB 未満に収めた。
LLVM の `Occupancy` は ISA の資源見積もりで、実行時の常駐率の実測値ではない。
R9700 の `hipOccupancyMaxActiveBlocksPerMultiprocessor` は単一 head が
3 CTA、B2 が 2 CTA だった。CTA 当たりの wave 数を掛けると、HIP が報告する
多重プロセッサ当たりの上限は 24 wave から 32 wave に増える。
ROCm 10.2 では `-S` 単独の出力に device ISA のメタデータがなく、
従来の spill 検査が対象 0 件でも成功していた。`--offload-device-only` を追加し、
対象カーネルまたは必要フィールドが欠ける場合は失敗に変更した。

## 比較条件

- attention 単体性能: `shelf-bench paged-attention --variant prefill --kv-dtype fp8
  --q-heads 24 --kv-heads 4 --head-dim 256 --page-tokens 16 --rows 2048
  --visible 8192,16384,32768 --device 0 --seed 1 --warmup 5 --samples 7 --launches 2`。
  出力型は `--out-dtype bf16|f32`。このベンチは全行に同じ可視長を設定する。
  5 ペアを AB/BA/AB/BA/AB で実行し、表の短縮率は各ペアの
  `1 - B/A` の中央値。
- 実モデル: `Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52` と
  `Qwen3.8-27B-FP8`、TP=1、FP8 KV、page=16。#32 と同じ PSKLDTOK
 （SHA-256 `5132563ba464646f42fa0e2a7e2c3870a9dd616cf7162d290c494c72e3d72dd9`）。
  `tests/data/mtp_perf/` の `code`、`reasoning`、`prose`、`json` の順に
  token ID を連結し、16,384 token まで繰り返して切り出した。
  品質は `quality --context 8192 --prefill-chunk 2048 --positions 32`、
  EXL3 の行補正は `SHELF_DISABLE_EXL3_ROW_FUSE=1` で決定的な経路を使用した。
  性能はこの環境変数を外し、プロファイラーと性能カウンターを使わず測定した。
- 実モデル性能も 5 ペアを交互に実行した。`pp` は `--mode forward
  --warmup 1 --runs 1`（PP2048 のみ `--runs 3`）。`tg` は `--mode forward
  --context 2048 --prefill-chunk 2048 --tokens 128 --warmup 8`。
  変化率は各ペアの `B/A - 1` の中央値。

## attention 単体性能

| 出力 | visible | A p50 中央値 (µs、対 B2) | B2 p50 中央値 (µs) | B2 ペア短縮率 | B1 ペア短縮率 |
|---|---:|---:|---:|---:|---:|
| BF16 | 8,192 | 11,952.02 | 9,068.10 | 24.13% | 23.44% |
| BF16 | 16,384 | 22,418.68 | 16,881.43 | 24.70% | 26.12% |
| BF16 | 32,768 | 46,048.99 | 32,708.61 | 28.97% | 28.79% |
| F32 | 8,192 | 11,828.44 | 9,011.73 | 23.61% | 22.96% |
| F32 | 16,384 | 22,149.54 | 16,951.32 | 24.20% | 24.72% |
| F32 | 32,768 | 45,053.02 | 32,868.98 | 27.03% | 26.85% |

B2 は全条件で 15% 短縮の基準を満たした。5 ペアの短縮率は
22.50〜29.79% に収まった。B1 と B2 はそれぞれ個別に A と比較した。

## 実モデル性能

| 重み形式 | 条件 | A GPU tok/s | B2 GPU tok/s | ペア変化率の中央値 | 5 ペアの範囲 |
|---|---|---:|---:|---:|---:|
| EXL3 | PP 16,384 / chunk 2,048 | 2,003.94 | 2,110.34 | +5.34% | +5.15〜+5.40% |
| EXL3 | PP 8,192 / chunk 8,192 | 2,309.60 | 2,378.11 | +2.93% | +2.76〜+3.04% |
| EXL3 | PP 2,048 / chunk 2,048 | 2,394.10 | 2,396.48 | −0.02% | −0.10〜+0.18% |
| EXL3 | decode 128 token / context 2,048 | 34.41 | 34.42 | 0.00% | −0.17〜+0.12% |
| FP8 | PP 8,192 / chunk 2,048 | 2,298.16 | 2,369.41 | +3.12% | +3.07〜+3.21% |
| FP8 | decode 128 token / context 2,048 | 19.72 | 19.72 | 0.00% | 0.00% |

EXL3 の長文 2 条件は目標の +3%、+2% をそれぞれ上回った。
両条件の wall tok/s でも同じペア中央値だった。PP 2,048 と decode は
各ペアとも低下 1% 以内だった。decode の `--mode forward` は `--output`
に最終 logits を出す。全計測の終了後、自動集計がそのファイルを CSV として
開きエラーになったため、保存済みの標準出力から decode の速度を再集計した。
性能計測の既定 EXL3 経路では A の繰り返し間でも最終 logits が
異なったため、出力の同一性は決定的な経路で別途判定した。

## 正しさ

Release ビルド、spill 契約、CPU ラベル 162 件がすべて成功し、
skip はなかった。外部モデルを使う CPU テストには PLaMo 3 Translate 0.8B と
Ngram4 の PLE を含む Qwen4Exp のチェックポイントを指定した。
B1 は `shared` で paged attention 単体 74 件がすべて成功し、EXL3 の 32 位置で
KL=0、top-1 一致率 100%、logits dump のバイト一致を確認した。

最終版でも paged attention 単体 74 件がすべて成功し、BF16/F32 の
attention 出力は同一バイナリの単一 head 経路とビット一致した。短文、奇数 GQA、QSA マスク付きの
フォールバックも両出力型で一致した。split/reduce は 432 件が成功、
QSA sparse と Octave の回帰テストも成功した。これは R9700 排他の `perf`
ジョブでの結果。最終版の `shared` ジョブは長時間待機のため取り消した。
visible 8K / 16K / 32K の別バイナリ間の attention dump 比較は未実施。

EXL3 の最終版は、決定的経路の 32 位置で KL=0、top-1 一致率 100%、
最大 logits 差 0、dump のバイト一致を確認した。
`Qwen3.8-27B-FP8` の品質は、R9700 を `perf` で排他確保して確認した。
このモデルの PP8192 は arena を 25.67 GiB 使用し、ブローカーの
`shared` 上限 24 GiB に収まらない。A と最終候補の 32 位置で
KL=0、top-1 一致率 100%、最大 logits 差 0、dump のバイト一致を確認した。

## 解釈

2 head 分の K/V ページ staging は 2 回から 1 回になり、softmax の
scale 参照をグローバルメモリーから LDS へ移した。一方、QK/PV の WMMA
回数と online softmax の処理は変えていない。短縮率は staging と同期を
含むカーネル全体の実測であり、DRAM トラフィックの短縮率ではない。

## ブローカー記録

| 内容 | Job ID |
|---|---|
| 最終版の Release ビルド・CPU テスト | `job-20261130T142854Z-3b6709c7` |
| B2 の ISA と spill 検査 | `job-20261130T141948Z-36275070` |
| B1 の `shared` attention 単体 / EXL3 品質 | `job-20261130T141749Z-73821bfc` / `job-20261130T141823Z-38b9ec44` |
| attention 5 ペア（B1 / B2） | `job-20261130T141753Z-62c52342` / `job-20261130T142045Z-dd0dd386` |
| EXL3 長文 PP 5 ペア | `job-20261130T142104Z-ef7d3b75` |
| 残りの PP / decode 5 ペア | `job-20261130T142108Z-0c539fb2` |
| FP8 重みモデルの品質 | `job-20261130T143343Z-c4bd5ad5` |
| 最終版の GPU 回帰・EXL3 品質・HIP occupancy | `job-20261130T151454Z-e3e4d83a` |
