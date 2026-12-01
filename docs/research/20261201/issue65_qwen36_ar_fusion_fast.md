# Issue #65: Qwen3.5 / 3.6-35B-A3B、単一リクエストの AR decode 融合

- 実験: `issue65-qwen36-ar-fusion-fast` / `issue65-forge-20261201`
- 基準: `6a732098` 相当（候補ビルドで融合のみ OFF）、Persistent-M1 有効。実装: `9dc4c4cc`。
- 実機: R9700 (`gfx1201`)、ROCm 10.2、Release、TP=EP=1、BF16 KV、非投機、`shelf-lab` の `perf` クラスで排他実行。
- 実モデル: `Qwen3.5-35B-A3B-EXL3-INT8-mul24-E4Q-colab`（4 bpw、`lm_head` は 6 bpw）。指定の Qwen3.6 EXL3 チェックポイントはローカルに未確認のため未測定。

**判定: 部分達成、性能目標は未達。** Graph ON の `tg 512` は 135.53 → 149.90 tok/s（+10.60%）、等価重み帯域は 246.89 GB/s（公称値の 38.58%）。実モデルの logits と生成は一致し、`pp 512` は横ばい。Graph OFF の `tg 128` は wall 中央値が初回 −7.71%、再計測 +16.37% と方向が揃わず、安定した非退行は未確認。165 tok/s・42% の下限にも届いておらず、マージ承認とは判定しない。

## 基準経路のプロファイル

`rocprofv3 --kernel-trace --marker-trace --selected-regions --output-format csv` と `SHELF_QWEN35_PERF_STATS=1` を併用。Graph ON、`tg --mode greedy --context 128 --tokens 32 --warmup 1 --kv-cache-dtype bf16`、`SHELF_TG_MEASURED_DECODE` 区間。

| 区間 | 起動/token | ms/token |
| --- | ---: | ---: |
| GDN 30 層（前後の残差・隠れ幅 RMSNorm を除く） | 420 | 1.974 |
| Full Attention 10 層（同上） | 150 | 0.686 |
| Persistent-M1 40 層（共有 expert と MoE 側の残差を含む） | 40 | 2.628 |
| 残差・隠れ幅 RMSNorm | 120 | 0.241 |
| `lm_head`（gather、final norm、入出力回転を含む） | 5 | 0.631 |
| その他（埋め込み、サンプリング、ランタイム内部） | 13.06 | 0.033 |
| GPU カーネル合計 | 748.06 | 6.194 |
| カーネル間隙（非カーネル区間、ホスト待ちを含む） | — | 3.868 |
| GPU トレース全域 | — | 10.062 |

分類は埋め込みから次の埋め込みまでを 1 token とし、40 回の Persistent-M1 を層境界として行った。GDN は grouped QKV/Z GEMM `0.859 ms/token`、出力 GEMM `0.402 ms/token`、状態更新 `0.177 ms/token`。Full Attention は grouped QKV GEMM `0.234 ms/token`、出力 GEMM `0.128 ms/token`、paged attention `0.110 ms/token`。`lm_head` は GEMM 自体が `0.622 ms/token` と大半を占めた。6 bpw の trellis 約 381 MB を GEMM 時間で割ると約 614 GB/s。この値は重みサイズから求めた値で、DRAM カウンター実測ではない。

共有 expert は基準でも Persistent-M1 の内部で並行実行されるため、別カーネルとしての起動数は 0。上のカーネルトレースから共有 expert 単独の時間は求められず、Persistent-M1 の時間に二重計上していない。基準のランタイム計数は 738 物理起動、1,315 論理 dispatch、correctness fallback 0。トレースにはランタイム計数に含まれないステージング等も記録される。

トレース時は 95.79 tok/s。PR #14 の 130.18 tok/s は過去の別計測であり、この表の各時間を 7.68 ms に合わせて再配分していない。トレースなしの対照は下記の A/B の A を参照。

### 最終候補のトレース

| 区間 | 起動/token | ms/token |
| --- | ---: | ---: |
| GDN 30 層（入力回転に融合した pre-norm を含む） | 300 | 1.838 |
| Full Attention 10 層（同上） | 80 | 0.584 |
| Persistent-M1 40 層 | 40 | 2.625 |
| 残差・pre-MoE RMSNorm | 40 | 0.139 |
| `lm_head` | 3 | 0.629 |
| その他 | 13.06 | 0.033 |
| GPU カーネル合計 | 476.06 | 5.848 |
| カーネル間隙 | — | 2.443 |
| GPU トレース全域 | — | 8.291 |

ランタイム計数は **738 → 466 物理起動/token（−36.86%）**。論理 dispatch 1,315、correctness fallback 0 は基準と同じ。トレース上では 30 層の GDN と 10 層の Full Attention で追加した融合がすべて到達した。融合後も GDN の 2 本の GEMM が合計 1.258 ms/token、Full Attention の 2 本が合計 0.361 ms/token、Persistent-M1 が 2.625 ms/token 残る。`lm_head` の改善は GEMM ではなく前処理の起動数削減。

## 実装

- GDN: 既存の QKV/Z グループ化と BF16 B/A ペアを維持。pre-norm をグループ入力の回転・量子化に統合し、B/A のための BF16 norm 出力は保存する。conv1d と SiLU を単一起動にし、再帰更新後の RMSNorm・ゲート・乗算・出力射影入力回転も統合した。
- Full Attention: 同じ pre-norm 融合を QKV に適用。Q/gate 分離、Q/K RMSNorm、RoPE、BF16 KV append を単一起動で処理し、attention 出力の sigmoid gate・乗算・出力射影入力回転も統合した。paged attention 本体は従来のカーネルを使用し、別 CTA 間で未確定の KV を読むことはない。
- 両層: 出力射影直後の BF16 残差加算と pre-MoE RMSNorm を統合。Persistent-M1 のルーティング、共有 expert、最終加算は無変更。
- 最終段: 2048 幅に対し gather・final RMSNorm・6 bpw `lm_head` の入力回転を統合。既存 GEMM の split-K と加算順を変えない。
- `SHELF_QWEN35MOE_FAST_DECODE=0` で候補だけを無効化する。Prefill・投機 verify・複数行・TP を除外し、形状、dtype、KV 形式、ワークスペースの重なりの条件を満たさない場合は既存経路へ戻る。カーネル本体は `kernels/fused/moe/hybrid_decode.hip` に分離し、アーキテクチャ境界テストに合わせて共有名前空間にモデル型を持ち込まない。

## 検証条件

- 生成性能: コンテキスト 128、greedy、`tg 128` / `tg 512`、ウォームアップ 1。`pp 512` は forward、ウォームアップ 1、1 プロセス内 5 回の GPU 時間の中央値。各 Graph ビルドで OFF/ON を独立プロセスで交互に実行。
- 品質: コーパス `/tmp/qwen35moe_corpus.psktok`、SHA-256 `8d3fb5514584072bfc747ed4755785c7778a7f03ee1ee72c10c698a0fa9f1a2b`。teacher-forced full-vocab FP32 logits 256 位置 (`--context 128`) を比較。
- 単体: 短い固定入力で GDN 履歴全域、Full Attention の Q・ゲートと KV ページ全域、norm・ゲート・入力量子化を経路間で比較。GDN と Full Attention は同じ HIP Graph を、異なる slot とページ境界の前後で再実行する。

再現例（`build` は `-DSHELF_HIP_GRAPH=ON`、`build-nograph` は `OFF`。各ペア内の A/B は単一の排他ジョブで実行）:

```bash
shelf-lab submit --class perf --gpus r9700 -- bash -ec '
  export ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 SHELF_MOE_PERSISTENT=1
  model=/home/homelab1/datapool/ai_models/safetensors/Qwen3.5-35B-A3B-EXL3-INT8-mul24-E4Q-colab
  for side in 0 1; do
    SHELF_QWEN35MOE_FAST_DECODE=$side ./build/shelf-bench tg --model-dir "$model" \
      --mode greedy --context 128 --tokens 512 --warmup 1 --kv-cache-dtype bf16
  done
'
```

## 検証結果

### Graph ON

`tg` は wall tok/s、`pp` は各プロセスの GPU 時間中央値（ms）。各セルは A → B の値で、実行順は 2・4 ペア目のみ B → A。

| ペア | 順序 | `tg 128` | `tg 512` | `pp 512` |
| --- | --- | ---: | ---: | ---: |
| 1 | AB | 135.91 / 151.14 | 135.68 / 149.94 | 92.7082 / 92.8080 |
| 2 | BA | 135.70 / 129.36 | 135.59 / 117.92 | 92.4041 / 92.6106 |
| 3 | AB | 135.81 / 150.36 | 135.53 / 114.13 | 92.6204 / 92.4610 |
| 4 | BA | 135.53 / 150.63 | 135.52 / 149.90 | 92.6205 / 92.5642 |
| 5 | AB | 135.84 / 150.90 | 135.51 / 149.90 | 92.5454 / 92.4313 |
| **中央値** | | **135.81 / 150.63 (+10.91%)** | **135.53 / 149.90 (+10.60%)** | **92.6204 / 92.5642 (+0.06% tok/s)** |

候補で一部の run の wall に外れがある。最大値に対する幅は `tg 128` 14.41%、`tg 512` 23.88% で、規約の 30% 未満。トークンごとの GPU p50 の run 中央値は `tg 128` 136.98 → 151.77、`tg 512` 136.10 → 150.22 tok/s。broker の `contamination_flag=0` は外れの原因を特定するものではない。

`1.647 GB/token × wall tok/s` を使った等価重み帯域は、`tg 128` が 223.68 → 248.09 GB/s（640 GB/s の 34.95% → 38.76%）、`tg 512` が 223.22 → 246.89 GB/s（34.88% → 38.58%）。

### Graph OFF

| ペア | 順序 | `tg 128` (tok/s) | `tg 512` (tok/s) | `pp 512` (ms) |
| --- | --- | ---: | ---: | ---: |
| 1 | AB | 93.49 / 105.23 | 124.48 / 140.57 | 92.7631 / 92.5588 |
| 2 | BA | 125.00 / 102.25 | 124.32 / 140.73 | 92.5576 / 92.7047 |
| 3 | AB | 125.00 / 141.74 | 124.19 / 131.27 | 92.6448 / 92.4824 |
| 4 | BA | 125.06 / 141.93 | 124.33 / 140.44 | 92.5271 / 92.5764 |
| 5 | AB | 125.07 / 115.36 | 124.35 / 140.35 | 92.5768 / 92.5541 |
| **中央値** | | **125.00 / 115.36 (−7.71%)** | **124.33 / 140.44 (+12.96%)** | **92.5768 / 92.5588 (+0.02% tok/s)** |

`tg 128` は GPU p50 の run 中央値では 125.12 → 141.79 tok/s だが、wall では初回 5 ペアで非退行を確認できなかった（A/B の測定幅 25.25% / 27.96%、`contamination_flag=0`）。`tg 512` の GPU p50 は 124.73 → 140.76 tok/s、wall の測定幅は 0.23% / 6.72%。

等価重み帯域は、`tg 128` が 205.88 → 190.00 GB/s（32.17% → 29.69%）、`tg 512` が 204.77 → 231.30 GB/s（32.00% → 36.14%）。

### Graph OFF `tg 128` 再計測

| ペア | 順序 | Wall A / B (tok/s) | GPU p50 A / B (tok/s) |
| --- | --- | ---: | ---: |
| 1 | AB | 115.54 / 100.89 | 124.80 / 139.68 |
| 2 | BA | 117.00 / 136.46 | 122.67 / 140.63 |
| 3 | AB | 122.09 / 138.46 | 124.78 / 140.44 |
| 4 | BA | 121.32 / 138.19 | 124.28 / 140.94 |
| 5 | AB | 118.75 / 138.51 | 124.51 / 140.95 |
| **中央値** | | **118.75 / 138.19 (+16.37%)** | **124.51 / 140.63** |

Wall の測定幅は A/B で 5.36% / 27.16%、`contamination_flag=0`。等価重み帯域は 195.58 → 227.60 GB/s（30.56% → 35.56%）。先頭 8 token と ID 合計は全ペアで一致した。再計測では wall も改善したが、初回と符号が異なり、再計測にも 100.89 tok/s の候補 run が残ったため、Graph OFF 短尺の wall 非退行を確定していない。

### ビルド・GPU テスト

Graph ON / OFF のビルド成功。`ctest -L '^cpu$'` は必須 159 件すべて PASS（全体 163 件のうち 161 件 PASS、外部チェックポイント依存の任意 2 件のみ skip）。関連 GPU CTest 7 件すべて PASS。最終的に pre-norm 融合のコード・スケール比較を追加した単体テストも単独で PASS。`tools/check_kernel_spills.py` は新規融合を含め全対象で VGPR/SGPR spill 0、private segment 0。新規融合の使用 VGPR は 13〜37。

### 実モデルの品質・生成

Graph ON/OFF × A/B の full-vocab FP32 logits ファイル 4 本がすべてバイト一致した（256 位置、SHA-256 `a766e8d361c7ac6b5838baf370d954f696a9dd56f920ed59ee62ed9cd625fecb`）。従って比較位置の最大 logit 差と KL は 0、top-1 一致率は 100%。`batch --requests 1 --prefix-tokens 128 --suffix-tokens 8 --max-new-tokens 128 --warmup 1` では EOS までの全 18 token ID が Graph ON/OFF と A/B で一致。`tg 128` / `tg 512` の計測でも、出力先頭 8 token と ID 合計は全ペアで一致した（`tg` の全 ID 列比較を意味しない）。

### ジョブ証跡

| 項目 | `shelf-lab` ジョブ ID |
| --- | --- |
| 基準トレース | `job-20261201T082748Z-31820383` |
| 最終候補トレース、品質、実生成 | `job-20261201T084653Z-bfccf123` |
| Graph ON / OFF 初回 5 ペア | `job-20261201T084616Z-8f7ccf1c` / `job-20261201T084616Z-db72d093` |
| Graph OFF `tg 128` 再計測 | `job-20261201T091950Z-ca06d96e`（排他で 5 ペア完了、終了コード 0） |
| CPU CTest | `job-20261201T084427Z-fe9005a1` |
| 関連 GPU CTest / 単体テスト最終版 | `job-20261201T084057Z-d92c6ae3` / `job-20261201T084932Z-72273cb5` |
| 最終版の ISA spill 検査 | `job-20261201T084616Z-5e6bbb69` |

## 残るボトルネック

Graph ON の `tg 512` で 165 tok/s に達するには、実測の約 6.67 ms/token からさらに約 0.61 ms/token の短縮が必要。今回の融合の後も GDN・Full Attention の射影 GEMM と Persistent-M1 の実行時間が残る。次の実験では、GDN の QKV/Z と出力射影の重み読み出し・タイルを個別に計測し、その結果から融合を広げるか判断する。約 614 GB/s 相当の `lm_head` GEMM は、前処理とは分けて優先度を評価する。
