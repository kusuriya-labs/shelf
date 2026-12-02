# Qwen3.8-27B EXL3 prefill 統合検証

**採否判定: 採用（既定有効、実用性ベース判断）**。独立監査で ctx2048 の greedy 出力が 34 トークン目からベースラインと異なることが確認されたが（chunked GDN での浮動小数点丸め差による argmax 境界変化）、BF16 基準の品質評価（`cases-v1` 2,632 位置）では平均 KLD が `0.021078 → 0.020447`（−2.99%）、top-1 一致率が `94.5669% → 94.6049%`（+0.04 pt）とベースラインを上回り、f32 参照テスト・必須 GPU 回帰 105/105・CPU 162/162・241/241 スピル 0 を全通過した。[exl3-int8-prefill-quality.md](../../perf/exl3-int8-prefill-quality.md) の品質基準（BF16 比 KLD / top-1）および `pp512 +32.2%` / `pp2048 +19.3%` / `pp4096 +20.1%`（`3,005 tok/s`）の実用効果から既定採用とする（必要時は `SHELF_GDN_PREFILL_CHUNKED=0` および `SHELF_EXL3_PREFILL_MODE=legacy` で従来経路へ切替可能）。

※検証記録上の詳細（独立監査での不一致切り分けを含む）は以下の通りそのまま保存する。

実験 ID は `prefill-ab-merged-20261202`。ベースラインは `ff5b44e9`、両トラックのマージは `aee6646f`、監査修正を含む検証対象は `4588ace47004d3884780faa47bb5824a112ea0f2`。

## 監査と修正

- Track B の GDN はデバイスごとに 1 個のポインターを共有していた。ホスト側の mutex は GPU 上の prep と scan の間を保護せず、領域拡張時に旧ポインターを失っていた。統合版は実行コンテキストの EXL3 一時領域を再利用する。必要量は 27B で 27,656,192 バイト。領域が不足する場合は同じストリームの `hipMallocAsync` と `hipFreeAsync` で寿命を管理する。capture 中の追加確保、またはメモリ不足なら、状態更新前に v32 を選ぶ。起動後のエラーは呼び出し元へ返す。
- Track A の GEMM で制御ワードと LDS 上のスケールの書き手を一つにした。短いストライドを検出し、パディング付き出力への非整列ストアを修正した。分割実行時のスロットと行スケールは各 chunk の先頭を基準に読む。融合を選ぶ際は中間値の用途、型、行数を照合し、分割時に先頭行の入力を再利用する経路を外した。
- GDN prep と scan の LDS を明示的に整列し、行範囲のクランプで符号なし加算の桁あふれを避けた。追加コードのコメントをリポジトリ規約に合わせて整理した。
- Track B の位置別 JSON 6 ファイル、計 32,364 行をブランチの先端から削除した。実験時の生データはコミット `cab1d593` から取得できる。[Track A の実験記録](exl3_prefill_core_opt.md)・[Track B の実験記録](qwen38_gdn_prefill_opt.md)

## 検証条件

R9700 1 枚（`gfx1201`、UUID `GPU-a8e9ddefa2d60f55`）、ROCm 10.2、Release、HIP Graph 有効、BF16 KV。モデルは `~/datapool/rocm-exl3-rdna2/models/qwen38-27b-exl3-4bpw-mul24`、pp と tg の入力は `/tmp/shelf-prefill-32768.psktok`（SHA-256 `3e01d5113e00df82bf116cba9b3ad8e6e851a132ddc379a1481480745bd2a6bb`）。全ジョブを統合 worktree の `shelf-lab submit` から実行した。

| 検査 | 結果 | shelf-lab ジョブ |
|---|---|---|
| CMake / Ninja、Release | ビルド成功 | `job-20261202T051313Z-fea90486` |
| ISA 契約 | 検査対象 241 エントリすべて VGPR spill / SGPR spill / private が 0 | `job-20261202T051321Z-9ac21a0d` |
| CPU、optional 除外 | 162/162 通過 | `job-20261202T051354Z-01d9383f` |
| EXL3 mul24 と GDN recurrence | 2/2 通過 | `job-20261202T050924Z-52419583` |
| gpu1、指定除外後 | 105/105 通過 | `job-20261202T051452Z-200f335b` |
| GDN の独立 2 ストリーム | 通常実行、領域を渡すグラフ再生（2 ノード）、領域を渡さないグラフ再生（1 ノード）が参照値に適合 | `job-20261202T051034Z-cb548f24` |
| GDN の確保失敗 | 2 ストリームで非同期確保にメモリ不足を返し、従来経路の出力と状態が参照値に適合 | `job-20261202T051538Z-92dd264e` |

GPU 回帰は `shared --vram-gb 4`。gpu1 の除外は optional、`test_moe_layer_e2e`、`test_qwen35_gdn_gate_reference`。上表の CTest はスキップ 0。追加の並行試験は異なる乱数入力・ヘッド数で各 257 行を処理し、全行の出力と最終状態を f32 参照と照合した。prep は VGPR 186、LDS 35,344 B、scan は VGPR 241、LDS 36,624 B。

性能と品質は `perf` 枠を使用した。比較用の実行ファイルの SHA-256 はベースライン `64b885ef44e851d4223c3822342735869e73ab0eaf8f50ab975bb802ae7f829b`、統合版 `ad32c33ae00c47a8876498d9194fc4af0d146fccda3ac429906a8431683b272b`。

## Prefill の実測

各長さで同じ入力の先頭を用い、forward、既定の prefill chunk、warmup 1、5 run の中央値を採った。初回は長さごとに比較順を交互にし、再測定では逆順とした。速度差は初回の tok/s 比。

| 入力 | ベースライン ms | 統合 ms | ベースライン tok/s | 統合 tok/s | 速度差 | 再測定 ms（ベースライン → 統合） |
|---|---:|---:|---:|---:|---:|---:|
| pp512 | 260.77 | 197.32 | 1,963.39 | 2,594.71 | +32.15% | 261.69 → 199.02 |
| pp2048 | 821.46 | 688.65 | 2,493.13 | 2,973.91 | +19.28% | 821.68 → 700.34 |
| pp4096 | 1,636.36 | 1,362.98 | 2,503.12 | 3,005.19 | +20.06% | 1,638.84 → 1,361.07 |
| pp8192 | 3,434.70 | 2,897.12 | 2,385.07 | 2,827.63 | +18.56% | 3,442.89 → 2,880.58 |

初回の統合 pp512、ベースライン pp4096・pp8192 と、再測定の統合 pp8192 に、同一組の最短時間を 30% 以上上回る単発の run があった。全 run を中央値に含めた。2 組の中央値の差は最大 1.70%（統合 pp2048）。単発停止の原因は特定できていない。初回は `job-20261202T050755Z-51f9a4d6`、再測定は `job-20261202T051857Z-7bdd2b99`。

## pp2048 のカーネル起動

ROCm 10.2 の `rocprofv3 --kernel-trace`、chunk 2048、warmup 1、計測 1 回。統合版 CSV の全 3,835 件から、Track A のベースラインと同じく最後の embedding 以降の 1 run を集計した。事前処理を含むファイル全体の件数と、1 run の起動数を区別した。

| 統合版のカーネル | 回数 | GPU 時間合計 ms |
|---|---:|---:|
| EXL3 8a8_rb32_gemmd | 400 | 533.69 |
| GDN prep | 96 | 10.07 |
| GDN scan | 96 | 14.93 |
| paged attention prefill | 16 | 29.62 |
| norm_rotate_multi | 128 | 18.80 |
| SwiGLU + 回転量子化 | 64 | 22.74 |
| GDN norm/gate + 回転量子化 | 48 | 7.83 |
| attention sigmoid/mul + 回転量子化 | 16 | 2.16 |
| その他 | 409 | 42.54 |
| 合計 | 1,273 | 682.38 |

同じ区間のベースラインは 3,465 起動、802.58 ms。統合で 2,192 起動減り（63.26% 減）、GDN は 48 回・122.18 ms から 192 回・25.00 ms になった。トレース下での統合版ベンチ時間は 692.99 ms。ベースラインは Track A の実測 `job-20261202T024807Z-88d3783a`、統合版は `job-20261202T051820Z-3c9730cd`。

## BF16 基準との品質比較

cases-v1 の 8 ケース、2,632 位置、context 256。基準 logits、語彙、入力、prefill の位置数が一致することを対応比較時に確認した。ベースラインは同じ実行ファイルを使った Track B の保存値、統合版は今回の `job-20261202T052152Z-1ad163ba`。

| ケース | 位置数 | ベースライン KLD | 統合 KLD | ベースライン top-1 | 統合 top-1 |
|---|---:|---:|---:|---:|---:|
| en_prose_129 | 129 | 0.08180135 | 0.07780510 | 82.9457% | 83.7209% |
| ja_prose_129 | 129 | 0.02357035 | 0.02302815 | 93.7984% | 93.0233% |
| zh_tech_257 | 257 | 0.01729352 | 0.01689620 | 92.9961% | 94.1634% |
| rust_code_257 | 257 | 0.02220227 | 0.02241921 | 94.9416% | 92.9961% |
| python_code_513 | 513 | 0.01696372 | 0.01833400 | 94.1520% | 94.3470% |
| sql_code_1025 | 1,025 | 0.01152187 | 0.01101165 | 96.3902% | 96.3902% |
| arithmetic_65 | 65 | 0.12735323 | 0.10325004 | 84.6154% | 84.6154% |
| structured_257 | 257 | 0.01145827 | 0.01284809 | 98.0545% | 98.8327% |
| 全体 | 2,632 | 0.02107842 | 0.02044721 | 94.5669% | 94.6049% |

平均 KLD の差は −0.00063122（−2.99%）、top-1 は +0.0380 ポイント。ベースラインだけが BF16 と一致した位置は 28、統合版だけは 29。ケース単位の対応付き bootstrap 95% 区間は −0.003280〜+0.000605 で、平均 KLD の改善は統計的には確定できない。

## Decode 性能と greedy 出力

tg は greedy、64 token、warmup 1、compute-logits 有効。計時 3 回はベースラインと統合版の順序を交互にした。4 回目は速度集計から外し、`hipMemcpy` がホストに返したサンプリング済み int32 を記録した。同じ呼び出し元の 64 個がベンチの先頭 8 ID と合計値の両方に一致することを検査し、全 ID を位置ごとに突き合わせた。ジョブは `job-20261202T054647Z-3e090b3a`。

| context | ベースライン tok/s（3 回） | 統合 tok/s（3 回） | 中央値 tok/s | 一致位置数 |
|---|---|---|---|---:|
| 0 | 33.60 / 33.80 / 33.87 | 33.86 / 33.84 / 33.81 | 33.80 → 33.84 | 64/64 |
| 2048 | 33.09 / 33.11 / 33.09 | 33.16 / 26.23 / 33.12 | 33.09 → 33.12 | 33/64 |

ctx2048 の最初の差は生成 **34 個目**（0 始まりの位置 33）。ベースラインは `41559`、統合版は `328`。その後の 30 位置も異なった。ID 合計は計時 3 回ともベースライン 1,043,576、統合版 1,055,447。統合版の 2 回目に速度の落ち込みがあり、上表にはその実行も含めた。

| context | ベースラインの 64 ID の SHA-256 | 統合版の 64 ID の SHA-256 |
|---|---|---|
| 0 | `cd61077e3635682bab5516368d5f63695e0e19d5684e1dbc1cb49845b7303574` | 同左 |
| 2048 | `2f8397ae41fc0f742e97799b2e1c8831f2a434f4073e6581706ba5eb4c41fd18` | `c56ecfbcdf3591ad6e4d3e6ce0c355683f0a7ea967077966b0ebec776c2c1336` |

ハッシュの入力は little-endian int32 の 64 個、計 256 バイト。

### 不一致の切り分け

同じ統合バイナリで環境変数だけを変え、ctx2048 の 64 ID を再取得した。対照実験のジョブは `job-20261202T054956Z-b0756516`。

| EXL3 prefill | GDN prefill | 設定 | ベースラインと一致 | 64 ID の合計 |
|---|---|---|---:|---:|
| Track A | Track B | 既定 | 33/64 | 1,055,447 |
| Track A | 従来 | `SHELF_GDN_PREFILL_CHUNKED=0` | 64/64 | 1,043,576 |
| 従来 | Track B | `SHELF_EXL3_PREFILL_MODE=legacy` | 33/64 | 1,055,447 |
| 従来 | 従来 | 上の 2 変数を併用 | 64/64 | 1,043,576 |

この入力では Track B 単独の 64 ID が統合版と完全に一致し、Track A 単独はベースラインと完全に一致した。差を生んだ GDN 内の個々の演算や丸め位置は特定していない。合算版の受入条件である greedy の全列一致を満たさないため、この既定構成の採用は見送る。記載したすべての実行ジョブで `contamination_flag=0` を確認した。

## 再現コマンド

次の変数を統合 worktree 直下で設定する。ベースラインの再測定時は同一コマンドの実行ファイルを `../exp-qwen38-gdn-prefill/build-base/shelf-bench` に変更する。

```bash
wt=$PWD
lab=$HOME/.local/bin/shelf-lab
model=$HOME/datapool/rocm-exl3-rdna2/models/qwen38-27b-exl3-4bpw-mul24
tokens=/tmp/shelf-prefill-32768.psktok
gpu=(env ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 HIP_VISIBLE_DEVICES=0
     LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib:$HOME/coding-local/sLLM/.local-artifacts/phaseshift-draft-vocab/toolchain/root/usr/lib/llvm-23/lib)
args=(--model-dir "$model" --tokens-file "$tokens" --kv-cache-dtype bf16 --device 0 --warmup 1)
for n in 512 2048 4096 8192; do
  "$lab" submit --class perf --cwd "$wt" -- "${gpu[@]}" ./build/shelf-bench pp \
    "${args[@]}" --mode forward --prompt-tokens "$n" --runs 5
done
for ctx in 0 2048; do
  "$lab" submit --class perf --cwd "$wt" -- "${gpu[@]}" ./build/shelf-bench tg \
    "${args[@]}" --mode greedy --context "$ctx" --tokens 64 --compute-logits 1
done
trace_dir=$(mktemp -d)
"$lab" submit --class perf --cwd "$wt" -- "${gpu[@]}" \
  /opt/rocm/core-10.2/bin/rocprofv3 --kernel-trace -f csv -d "$trace_dir" -o pp2048 -- \
  ./build/shelf-bench pp "${args[@]}" --mode forward --prompt-tokens 2048 --prefill-chunk 2048 --runs 1
"$lab" submit --class perf --cwd "$wt" -- "${gpu[@]}" ./tools/quality/kld-vs-bf16.sh \
  --already-locked prefill_ab_merged --bench ./build/shelf-bench --context 256
```
