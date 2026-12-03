# CPU 併用 MoE Phase 2: Doorbell 同期・prefill の CPU/GPU 分担・多行 AVX2 カーネル

Qwen3.8-Flash-Next 4bpw（EXL3-INT8 mul24）の `--moe-cpu` について、Phase 1（`exp/a08-cpu-moe-hybrid`、ベース `4a6e1048`）の同期・スレッドプール・prefill 経路を作り直した。R9700 1 枚と Threadripper PRO 3995WX で、実テキストの prefill は 2048 トークンで Phase 1 の同条件比 1.3〜1.6 倍（Phase 1 の既定 `--prefill-chunk 128` 比 5〜6 倍）、4096 トークンで 1.5 倍、decode は 1.2〜1.5 倍になった。`--moe-cpu` を指定しない経路の速度は変わらない。

設計の参照元は Strata と XeStrata（閲覧のみ）と、計画書 `research/a08_phase2_strata_opt_plan.md` である。

## 結論

最終コードの `--runs 5`（`job-20261203T104915Z-c742b762`）。prefill は初回を除く 4 試行の範囲、decode はウォームアップ 4 トークン後の全 64 トークンの平均と 1 トークン時間の中央値。単位は tok/s。

| 実テキスト、VRAM 192・ホスト 320 エキスパート | Phase 1 | Phase 2 | 比 |
| --- | ---: | ---: | ---: |
| pp512、2〜5 回目 | 37〜168（不安定） | 799〜871 | 5 倍以上 |
| pp2048、2〜5 回目 | 672〜685 | 901〜916 | 1.3 倍 |
| pp4096、2〜5 回目 | 912〜919 | 1,343〜1,385 | 1.5 倍 |
| decode ctx0・64 トークン、入れ替えなし、平均 / 中央値 | 23.32 / 23.89 | 31.36 / 34.86 | 1.34 / 1.46 倍 |

別ジョブの比較（`job-20261203T051437Z-0ab84867`、`job-20261203T073307Z-fd0fbd2f`）も含めた範囲は次のとおり。同時実行ジョブで load average が 5〜60 の間で変動し、同じバイナリの pp2048 でも 906 と 1,124 tok/s の試行があった。

| 条件 | Phase 1 | Phase 2 |
| --- | ---: | ---: |
| pp2048、Phase 1 既定の `--prefill-chunk 128` | 173〜234 | — |
| pp2048、1 バッチ | 672〜685 | 901〜1,124 |
| pp4096、1 バッチ | 766〜919 | 1,223〜1,385 |
| decode ctx0・64 トークン、ウォームアップなし | 17.9〜19.2 | 19.6〜27.2 |
| decode ctx2048＋384 トークン、既定の適応キャッシュ | 24.7〜26.0 | 29.5〜30.6 |
| `--moe-cpu` なし、tg ctx0・64 / pp2048 | 11.51 / 661 | 11.49 / 660 |

初回の prefill 試行は PLE 表のページインなどを含み、両経路とも 66〜127 tok/s だった。`--moe-cpu` なしでも初回は 110 tok/s で、CPU 併用とは別の要因である。

- 計画の到達目標のうち decode 33〜45 tok/s は、ウォームアップ後の 1 トークン時間の中央値（34.86 tok/s）だけが範囲に入った。平均と pp2048 1,350〜1,850 tok/s には届かなかった（pp4096 は 1,385 tok/s）。decode は GPU 側の非 MoE 区間（約 17.5 ms/トークン）と CPU のコールド FFN（約 0.38 ms/層）が残る。後者は 15 MB/層の重みを DRAM から読む時間（3995WX の 4 KiB ページで約 0.2 ms/層が下限）に近い。
- Phase 1 の decode 19.79 tok/s とヒット率 39.77% はキャッシュ入れ替えを止めた条件（`--moe-cache-swap-budget 0`）の値だった。既定の適応キャッシュでは、2048 トークンの実テキスト prefill の統計で再配置した後の decode 区間のヒット率は Phase 1 で 72.8%、Phase 2 で 63〜80%（生成トークンが経路間で異なるため幅がある）だった。
- このモデルの HIP Graph は `--moe-cpu` と無関係に、PLE 行のホスト gather（`external_input_preparer`）のために無効だった。Phase 1 の Graph 無効化条件は実際には効いていなかった。

## 実装

### Doorbell 同期と HIP Graph

Phase 1 は各層で 4 回の `hipMemcpyAsync`、`hipEventRecord`、制御スレッドの `hipEventSynchronize`、futex を使い、dispatch スレッドは前の層の CPU 計算が終わるまで次の層を投入できなかった。Phase 2 は mapped-pinned（`hipHostMallocCoherent`）の `CpuMoeBell` だけで受け渡す。

1. gate の投入位置で `cpu_moe_doorbell_publish` が入力 BF16・選択 ID・係数・配置表を Doorbell 領域へ書き、最後のブロックが `request` を前回値 + 1 にする。値はデバイス側で決まるので、HIP Graph の再生ごとに引数を変える必要がない。
2. 制御スレッドは `request` をスピン待ちしてコールド FFN を計算し、`done` に同じチケットを書く。GPU はその間にヒット側と共有エキスパートを計算する。
3. combine の直前で `cpu_moe_doorbell_wait`（1 スレッド、`s_sleep` 付きポーリング、60 秒で trap）が `done` を待つ。

ホスト側の待ちが無くなったので、CPU 併用の executor でも decode と verify の Graph を有効にした。PLE 行の gather はキャプチャ外で毎ステップ pinned staging へ書き、H2D コピーだけを Graph に入れる。PLE 付きで CPU 併用でない executor は従来どおり Graph を使わない。キャプチャは 1 回（2,325 ノード、ホスト 17.8 ms）で、以降は再生した（`job-20261202T230956Z-b7a8698d`）。Graph 単独の効果は小さく、CPU 計算を止めた条件の GPU 下限は 42.5 → 46.6 tok/s（p50）だった。

### prefill の CPU/GPU 分担

Phase 1 は 32 トークンを超えるバッチで CPU を使わず、GPU がホストの全コールド平面を PCIe 越しに読んだ。Phase 2 は 4096 トークンまで CPU 経路に入れる。9 トークン以上のバッチ（split モード）では、制御スレッドがホスト expert ごとのルート数を数え、32 行以上の expert をルート数の降順に、その層で発火したコールド expert 数の 25% まで GPU 担当にする。GPU は最初のホスト平面を投入する前に `cpu_moe_doorbell_split` で `split` チケットを待ち、CPU 担当グループの `miss_rows` を 0 にする。grouped カーネルは行数 0 のグループを読まないので、ゼロコピーで読むのは GPU 担当だけになる。同じカーネルが CPU 担当だけを負値に残した配置表を作り、combine はそれを使う。

pp2048 のプロファイルでは、1 層あたり CPU 204 個・GPU 65 個のコールド expert を担当し、CPU 約 21 ms と GPU の並列区間約 21 ms がほぼ均衡した（`job-20261203T041450Z-3b80f58e`）。

実行時間から分担比を毎層調整する制御も試した。pp2048・pp4096 では効果を分離できず、pp512 では比率が上限 0.8 に張り付いた。さらに分担が実行タイミングで変わるため、同じ入力でも combine の加算順序が変わり、2 回の decode 実行で生成トークンが分岐した。再現性を優先して固定比率（`SHELF_MOE_CPU_GPU_SHARE`、`SHELF_MOE_CPU_GPU_MIN_ROWS`）に戻した。固定比率では同じ入力の KL が再実行で完全一致する（`job-20261203T091255Z-0d3c9912`）。

### AVX2 エンジン

- 1 層を 1 回の起床・合流で処理する。タスク列は「ルートごとの入力回転 → expert × 出力 128 列の gate・up → ルートごとの SwiGLU と回転 → expert × 出力 128 列の down → トークン × 出力 128 列の重み付き合算」で、ワーカーは単一の原子カウンタで取り合い、先行タスクの完了だけをスピン待ちする。Phase 1 の 4 回の `parallel()`（`std::function` と毎回の `notify_all`）と単一スレッドの最終合算をなくした。合算はルート番号の昇順に FMA するので、結果は 1 スレッドの合算とビット単位で一致する。休んでいるワーカーがいる時だけ `notify_all` を発行する。
- 同じ expert の全ルートを 1 バッチにした。9 行以上は 16 列 × 128 K の重みを 1 回だけ復号して L1 に置き、8 行単位で再利用する。エンジン単体（ランダムな 320 expert、1 トークン 6 ルート、64 スレッド）で 2048 トークン相当は 210 → 85 ms、512 トークン相当は 70 → 47 ms になった（`job-20261203T042713Z-c4fcaaf3`）。
- 4 KiB ページ境界でハードウェアプリフェッチが止まるため、4 KiB 先の重みを先読みする。B=1・6 ルートで Phase 1 の 408 µs に対し 390 µs（約 5%、`job-20261203T041424Z-4ee96d61`）。同時実行ジョブで load average が 15〜60 の環境で測ったため、差は小さい。
- `suh` の乗算、`svh` の出力スケール、BF16 入力の変換、BF16 丸めを F16C・AVX2 でベクトル化した。スカラー版と同じ演算順なので結果は変わらない。
- 既定のプールは 64 スレッドで、ルート数 128 以下の層は 2 コア/CCX の 32 スレッドを使う。decode で 64 スレッドにすると CPU 時間が 1,166 → 1,378 ms（3,072 層）に増えた（`job-20261203T040319Z-e02d9577`）。

### 採用しなかった変更

- **`u8 = q + 128` による `vpabsb`・`vpsignb` の削除**: mul24 の INT8 重みは −128〜127 の全域を使う。`vpmaddubsw` の 2 積和は `254 × 128 × 2` で int16 を飽和するため、R9700 とのビット一致が崩れる。`|w|` は各 dot で 1 回だけ計算し、行ごとに残るのは `vpsignb` 1 命令である。
- **N タイルの 64 / 32 列への細分化**: 出力側の Hadamard 回転が 128 列単位なので、分割するには別の同期段が要る。タスクを動的に取り合う形で負荷の偏りを抑えた。
- **prefill の大きなバッチで VRAM キャッシュを入れ替えない変更**: 2048 トークンの prefill 後、5,487 件の入れ替え（約 27 GB の PCIe 転送）が decode の最初の 64 ステップへ移り、384 トークンの decode 平均が 17.2 → 13.3 tok/s に下がった（`job-20261203T060343Z-35ffd88e`）。Phase 1 の動作（prefill の段で計画を消化）に戻した。
- **適応キャッシュの再配置間隔の短縮（約 820 → 100 トークン）**: decode 区間のヒット率は 66.6%（既定の間隔では同条件 65.9〜79.6%）で、改善を確認できなかった（`job-20261203T062758Z-85e44cd1`、`job-20261203T072942Z-38d2181b`）。
- **PCIe 帯域の既定値（25 GB/s）の変更**: `PcieBudget` は CPU 併用以外の経路と共有しているため変えていない。本機の実測リンクは 8 GT/s x16 なので、`--pcie-gbps 12.5` で指定できる。
- **ホストに全 expert を置く片方向スワップ、プロファイル駆動の層別配分**: ローダとホスト領域の変更（約 23 GB 増）が必要で、今回は実装していない。

## decode の内訳

`SHELF_MOE_CPU_PROFILE=1` の Doorbell には GPU の wall clock（100 MHz）で、publish から wait 開始までの区間（GPU の並列区間）、wait 時間、wait 終了から次の publish までの直列区間を積算する。ctx0・64 トークン、入れ替えなし（`job-20261203T040319Z-e02d9577`）の 1 トークンあたりは次のとおり。

| 区間 | ms/トークン |
| --- | ---: |
| CPU のコールド FFN（48 層、平均 6.0 ルート/層） | 18.2 |
| GPU の並列区間（ヒット側・共有エキスパート） | 9.7 |
| GPU が CPU を待つ時間 | 12.7 |
| GPU の直列区間（attention・GDN・HyperConnection・router など、トークン間を含む） | 22.8 |

CPU のコールド FFN を GPU の並列区間以下に収めても、直列区間が 17.5 ms/トークン残る（CPU 計算を止めた条件の値）。decode をさらに伸ばすには、ヒット率の向上と GPU 側の非 MoE 区間の短縮が要る。

rocprofv3 では、CPU 計算の有無で各 GPU カーネルの時間は変わらなかった（`job-20261203T022817Z-8817b986`）。調査の初期に、CPU を実際に計算させると直列区間が 1 トークンあたり約 28 ms 増える現象があった。原因は CPU 併用ではなく、PLE の n-gram 表（13 GB）を ZFS 上のモデルディレクトリから読んでいたことだった。実テキストでは新しいトークンごとに表の行をランダムに読み、gather に約 20 ms かかった（`job-20261203T030530Z-fc1e550c`）。CPU 計算を止めた比較条件では出力が崩れて同じトークンが続き、PLE のホットキャッシュに当たっていた。以降の計測は NVMe へ複製したモデルディレクトリを使った。Phase 1 の計測も NVMe 上で行われている。

## 品質

GPU 単独経路（`SHELF_MOE_CPU=0`、ホスト 320）を基準に `shelf-bench quality` で比較した（`job-20261203T043859Z-b8c31f67`、`job-20261203T091255Z-0d3c9912`）。

| 条件 | KL 平均 | top-1 | PPL 差 |
| --- | ---: | ---: | ---: |
| Phase 1 の 175 トークン入力、context 8・128 位置、chunk 8（decode モード）、Phase 1 | 0.014652 | 92.97% | +0.54% |
| 同上、Phase 2 | 0.014652 | 92.97% | +0.54% |
| 実テキスト、context 448（split モードの prefill）・63 位置、Phase 2 | 0.016310 | 93.65% | −1.81% |
| 同上、GPU 担当 0（`SHELF_MOE_CPU_GPU_SHARE=0`） | 0.019473 | 95.24% | +1.67% |

decode モードの Phase 2 は Phase 1 と全指標でビット単位に一致した。175 トークン入力の SHA-256 は Phase 1 の記録と同じ `624b5544…`。差は Phase 1 で特定した combine の加算順序（ホット側の後にコールド側の FP32 合計を足す）によるもので、split モードでも同程度だった。context 512 以上は GPU 単独経路でも `paged-attention: block mask does not cover max visible tokens` で停止したため、448 で測った。

単体テスト `test_cpu_moe` はスカラー参照と 3bit・4bit、B=1・8・37（9 行以上の多行カーネル）で、R9700 の grouped カーネルと B=1・8 で、Doorbell の decode モード・split モード・combine 64 回の書き換えで不一致 0 だった。

## 再現条件

- モデル: Qwen3.8-Flash-Next の EXL3-INT8 4bpw と PLE 表を NVMe へ複製。各層 VRAM 192・ホスト 320、BF16 KV、PLE ホットキャッシュ 1 GiB、greedy。
- 実テキスト: Wikipedia 日本語（20231101、`train-00014`）と FineWeb（CC-MAIN-2025-18、`000_00005`）の先頭記事を 1,500 トークンずつ交互に連結した 9,000 トークンの PSKLDTOK。
- Phase 1 は `4a6e1048` を同じ手順でビルドしたバイナリを使った。
- GPU 実行は `shelf-lab submit --class perf`、GPU テストは `shared`、ビルドと CPU テストは `cpu`。共有ホストのため、同時実行ジョブで load average が 6〜60 の間で変動した。

```bash
model="${MODEL_DIR:?NVMe 上のモデルディレクトリを指定}"
corpus=mixed_ja_en_9000.pskldtok
common=(--model-dir "$model" --device 0 --moe-host-experts 320 --ple-hot-cache-gib 1 --mode greedy)
SHELF_MOE_CPU=1 build/shelf-bench pp "${common[@]}" \
    --moe-cache-swap-budget 0 --prompt-tokens 2048 --runs 5 --tokens-file "$corpus"
SHELF_MOE_CPU=1 build/shelf-bench tg "${common[@]}" \
    --moe-cache-swap-budget 0 --context 0 --tokens 64
SHELF_MOE_CPU=1 build/shelf-bench tg "${common[@]}" \
    --context 2048 --tokens 384 --prefill-chunk 2048 --tokens-file "$corpus"
```

## 実行ログ

すべて終了コード 0、`contamination_flag=0`。ログは表のジョブ ID で参照する。

| 内容 | shelf-lab ジョブ ID |
| --- | --- |
| CPU ゲート（Release ビルド・spill 契約・CPU CTest 169 件・docs 同期）、最終コード | `job-20261203T105024Z-2389b2e1` |
| GPU テスト（`test_cpu_moe --gpu`・`test_exl3_mul24_grouped`・`test_moe_combine`・`test_qwen4exp_*`・`test_looped_qwen4exp_*`）、最終コード | `job-20261203T105421Z-e895146d` |
| 最終計測（`--runs 5`） | `job-20261203T104915Z-c742b762` |
| Phase 1 / Phase 2 / `--moe-cpu` なしの比較（分担比の自動調整を含む版） | `job-20261203T051437Z-0ab84867` |
| decode の交互 2 回計測 | `job-20261203T073307Z-fd0fbd2f` |
| 品質（decode モード、prefill 経由） | `job-20261203T043859Z-b8c31f67`、`job-20261203T091255Z-0d3c9912` |
| 固定比率での prefill・決定性 | `job-20261203T091255Z-0d3c9912` |
| decode 内訳・Graph キャプチャ・GPU 下限 | `job-20261203T040319Z-e02d9577`、`job-20261202T230956Z-b7a8698d`、`job-20261203T004811Z-7628143d` |
| rocprofv3・PLE gather の切り分け | `job-20261203T022817Z-8817b986`、`job-20261203T030530Z-fc1e550c` |
| エンジン単体 | `job-20261203T041213Z-df9a4986`、`job-20261203T041424Z-4ee96d61`、`job-20261203T042713Z-c4fcaaf3` |
| 採用しなかったキャッシュ変更 | `job-20261203T060343Z-35ffd88e`、`job-20261203T062758Z-85e44cd1`、`job-20261203T072942Z-38d2181b` |
