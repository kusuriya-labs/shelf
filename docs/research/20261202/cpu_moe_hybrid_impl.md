# A-08　R9700 と Threadripper PRO 3995WX による CPU 併用 MoE 推論

非同期起動を含む実装コミットは `7fa50e574c444c82a0fe34d55eebfc7dd68592db`、スケールのページ設定まで含む検証対象は `9f2cbe2b6d1a7fbe70bc5e1d67c59fd08325242c`、比較の起点は `cf8e710eb32e9aa81bb76be600d4a26bc20eff61`。対象の Qwen3.8-Flash-Next は PLE と HyperConnection を持つ `qwen4_exp` で、実モデルの接続先は `qwen4exp` である。操作方法は [shelf-compute](../../user/compute.md)、実行時の契約は [Qwen4Exp](../../developer/qwen4exp.md) に記載した。

## 設計の根拠

Strata と XeStrata の AVX2 実装は、同じエキスパートに当たった複数行で復号結果を再利用し、常駐プールへ出力行を割り当てる。この 2 点を採用した。mul24 の復号と 128 要素の前後回転は shelf の正本に合わせた。先行ベンチの `dirB` はバイト和に直接重みを掛ける近似を含むため、単一行でも整数コード `(B - 509) >> 2` を計算して GPU 参照との一致を優先した。

R9700 と CPU が持つエキスパートのタイル順をそろえ、頻度に基づく入れ替えには既存のスロット表を使った。1 トークン・512 エキスパート・top-10 の CPU 経路では、層ごとに入力 5120 byte、選択 ID と係数 80 byte、スロット表 2048 byte を GPU から転送する。GPU は合算済み出力 10240 byte をホストから読む。ロード時、キャッシュ入れ替え時、大きな prefill の重み転送はこの内訳に含めない。4bpw モデルのロード中にホストプロセスの `smaps` を観測し、23,808,000 KiB の匿名領域で `KernelPageSize=4 kB`、`MMUPageSize=4 kB`、`AnonHugePages=0 kB`、`VmFlags=nh` を確認した。

## 比較条件

- ROCm 10.2、gfx1201、TP=EP=1、32 GiB の R9700 を UUID で固定した。ホストは Zen 2 の 3995WX、CPU 併用は 32 スレッド。
- Qwen3.8-Flash-Next の 4bpw mul24 shard とローカルの Qwen3.8-Flash-Next Ngram4 を両経路で共用した。配布ディレクトリの `ngram_embedding.safetensors` は、この版の PLE ローダーでは利用できない。モデル本体は再量子化していない。
- 通常の速度比較は各層の 512 エキスパートを VRAM 192・ホスト 320 に固定し、BF16 KV、PLE ホットキャッシュ 1 GiB、prefill chunk 128、greedy を使用した。ベンチ入力は `shelf-bench` の既定のトークン ID 1。prefill は 1 回、decode は指定長の全トークンを計時した。コンテキスト構築と重みロードは decode 時間の外にある。
- GPU 実行は `shelf-lab submit --class perf`、GPU テストは `shared`、ビルド・CPU テスト・逆アセンブルは `cpu` を経由した。検証用のモデルディレクトリのみ作り、元の checkpoint は変更していない。

## 実測

速度はプロセス内の経過時間で計算した。VRAM は rank 0 のアリーナ使用量で、各行とも両経路で小数第 2 位まで同じだった。物理コミット量は 30.99 GiB。

| 4bpw、単一要求 | 従来のホスト配置 (tok/s) | CPU 併用 (tok/s) | 比 | アリーナ使用量 (GiB) |
| --- | ---: | ---: | ---: | ---: |
| tg、ctx0、64 トークン | 11.11 | 19.79 | 1.78 倍 | 25.09 |
| tg、ctx2048、16 トークン | 13.19 | 20.26 | 1.54 倍 | 25.14 |
| tg、ctx0、16 トークン、ウォームアップなし | 9.21、再測定 1.31 | 11.63 | 試行間変動が大きい | 25.09 |
| pp512、初回 | 136.36 | 121.60 | 0.89 倍 | 25.20 |
| pp2048、初回 | 131.33 | 159.18 | 1.21 倍 | 25.58 |

ctx0・64 トークンの 1 トークン時間の中央値を速度に換算すると 11.32 → 22.02 tok/s、ctx2048 は 13.43 → 20.87 tok/s だった。ウォームアップなしの ctx0・16 トークンでは従来経路の同じ条件でも平均が大きく変わった。初版のハイブリッドは同条件で 8.27 tok/s だったため、短い試行から固定倍率は求めない。

pp512 は同じ入力で `--warmup 1 --runs 3` も測った。中央値は従来 **713.61 tok/s**、CPU 併用 **733.51 tok/s**（1.03 倍）。計測順の各試行は従来 92.87・713.61・837.55、CPU 併用 94.71・733.51・862.58 tok/s だった。各試行でシーケンスは作り直すが、ロード済みのエキスパートキャッシュは引き継ぐ。128 行の各 chunk は GPU の grouped 経路を使う。多数のルートがある prefill では既存キャッシュが一括で入れ替わり得るため、同一入力の繰り返しと初回 prefill は別の条件である。

3.05bpw mul24 の実モデルでも、各層の VRAM・ホストを 256 個ずつにして `ctx0` を確認した。8 トークンすべての greedy ID が一致した。ウォームアップなしの短い実行の平均は従来 3.42 → CPU 併用 17.27 tok/s で、1 トークン時間の中央値を速度に換算すると 13.66 → 19.87 tok/s だった。4bpw の測定とはエキスパート配置と測定長が異なる。

## 数値照合と CPU・GPU の重なり

日本語の質問「日本の首都はどこですか。答えを一文で書いてください。」を 12 個の入力 ID に変換した。従来経路はホスト 320、CPU 併用は自動配置で VRAM 214・ホスト 298 となった。8 個の生成 ID は全数一致した。各位置の実語彙 248320 個に対して float64 の log-softmax を計算した KL（従来 ∥ CPU 併用）は平均 0.000274124 nats、最大 0.000932158 nats。logits の最大絶対差は 1.87689 だった。ダンプのパディング 3 行と重複した prefill 行は集計から除いた。

64 トークンの自由生成では先頭 8 ID が一致し、全 ID の合計は 1,387,762 と 1,167,435 に分かれた。ホット側のヒット率は従来 40.01%、CPU 併用 39.77% だった。生成列の完全一致は確認できない。CPU の FP32 部分和を GPU 側に加える方式では経路間で加算順序が変わる。

同じ履歴で分布を比較するため、日本語・英語・Python コードを含む別の入力で、両経路のホスト数を 320 にそろえて teacher-forced で 128 位置を採点した。平均 KL は **0.014652 nats**、top-1 一致は **119/128（92.97%）**、top-5 の重複率は **92.97%**。PPL は従来 14.8498、CPU 併用 14.9294（+0.54%）だった。最大 logits 絶対差は 2.5675。短い日本語の自由生成だけで品質同等とは判定できない。

この差は combine の FP32 加算順序だけで生じる。従来経路は全ルートを `slot_row_of` の昇順に 1 本の `fma` 列で加算する。CPU 併用ではホット側を同じ順で加算した後に、CPU がエキスパート順に加算したコールド側の合計を 1 回で足す。次の 3 点を確認した。

- 従来経路は配置に依存しない。ホスト 320 と 384 の 128 位置の logits はビット単位で一致し、同一条件の再実行も一致した。CPU 併用の再実行も一致したため、非同期実行による非決定性はない。
- 一時的な照合コードで、CPU のコールド側の加重和と、同じルートを R9700 の grouped GEMM で計算した BF16 行を同じ順に加重した和を全層で比べた。8 トークンの prefill と 16 位置分の decode の 768 回の combine で、2,826,240 要素の不一致は 0 だった。
- 従来経路の combine だけをホット側とコールド側の 2 系列に分けて加算する形へ一時的に変えると、CPU 併用の 128 位置の logits とビット単位で一致した。この変更だけで従来経路との KL 0.014652、top-1 119/128、PPL +0.54% がそのまま再現した。

丸め差は最初の採点位置から現れる。8 トークンの prefill 直後の位置 9 で KL は 0.041 だった。位置ごとの KL の中央値は 0.0081 で、特定の位置に偏っていない。ホット側のヒット率は従来 39.03%、CPU 併用 38.94% で、BF16 の丸めの差が後続層のルーティングを一部変えている。短い日本語の照合で KL が小さかったのは、確信度の高い 8 位置だけを比べたためである。

自動配置時の日本語プロンプト 1 件（12 トークンの prefill と 7 回の decode）を `SHELF_MOE_CPU_PROFILE=1` で計測した。下表は 384 層・5359 コールドルートの合計である。GPU 列はホット・共有エキスパートを投入したストリーム区間で、カーネルの間の待ちも含む。重なり下限は各層の両区間の合計からホストの経過時間を引き、0 から短い方の区間長までに制限した値の合計である。

| CPU 計算の起動位置 | CPU 処理 | GPU ストリーム区間 | 重なり下限 |
| --- | ---: | ---: | ---: |
| 初版、combine の呼び出し時 | 258.41 ms | 109.50 ms | 4.45 ms |
| 最終版、ルートが確定した gate の投入時 | 220.33 ms | 110.75 ms | 24.75 ms |

初版の CPU 時間にはルート収集も含み、最終版は FFN 関数の実行時間を集計する。最終版のこの診断実行では、同期・logits 保存を含む 7 トークンの decode に 17.53 秒を要した。層内の 3 列でこの遅延の原因は特定できないため、速度比較にはプロファイルを切った `shelf-bench` の独立実行を用いた。

通常のサーバーバックエンドでも同じ 12 トークンを 2 回送った。`--serve-stdio --moe-cpu --max-concurrent-requests 1 --max-num-batched-tokens 128`、自動配置 214/298、プロファイルと logits ダンプは無効。両要求とも 16 個の生成 ID が一致し、prefix 復元は 0 トークンだった。クライアントで最初と最後の token event の間隔から求めた decode は 1 回目 **21.18 tok/s**、2 回目 **27.75 tok/s**。TTFT はそれぞれ 3808.5 ms と 120.7 ms。初回 prefill の待ちと定常的な token event の間隔に大きな差があった。

スレッドプールの起動時間は同じ実装の空の処理で測定した。32 ワーカー中で最後のワーカーが処理を開始するまでの時間と、呼び出し側に戻るまでの時間を区別した。ウォームアップ 100 回の後に 1000 回測定した。各ワーカーは最大 2 ms スピンしてから待機する。

| 呼び出し間隔 | 最終ワーカー開始 p50 | 開始 p95 | 完了 p50 | 完了 p95 |
| --- | ---: | ---: | ---: | ---: |
| 連続 | 1.65 µs | 2.07 µs | 3.51 µs | 4.24 µs |
| 1 ms 待機 | 1.50 µs | 3.45 µs | 3.52 µs | 5.05 µs |

これらは起動コストの測定である。先行調査の DRAM 74.16 GB/s と 4bit GEMV 63.06 GB/s は別のマイクロベンチの値であり、今回の実モデル性能表には換算していない。

## テスト

CPU CTest は 167/167 件が通過し、skip は 0 件だった。任意テストにはローカルの PLaMo 0.8B と Ngram4 付き Flash-Next を明示した。`check_kernel_spills.py --build-dir build --list` が列挙した 241 件は VGPR spill・SGPR spill・private がすべて 0 だった。

| routed FFN の比較 | B=1 | B=8 |
| --- | ---: | ---: |
| 3bit、スカラー参照および R9700 参照 | 各 0/256 不一致 | 各 0/2048 不一致 |
| 4bit、スカラー参照および R9700 参照 | 各 0/256 不一致 | 各 0/2048 不一致 |

実モデルの層 23・expert 397 の gate/up（2560 → 640）と down（640 → 2560）も抽出した。同じ BF16 入力で CPU と R9700 の grouped GEMM を通した FFN は、B=1 で 0/2560、B=8 で 0/20480 不一致だった。この単一エキスパート照合には複数エキスパートの加算と後続の 48 層は含まれない。

独立した canonical 配列で GPU の grouped GEMM を gate・up・down に適用し、N-major の CPU 経路と比較した。CPU が書いた出力を GPU の combine がホストの写像ポインターから読む経路は、係数を変えて 64 回続けて実行し、各回の BF16 出力をホストの値と比べる。非同期制御のテストはホットとコールドを同時に選び、スロット表を入れ替えてから結果の係数も検査する。GPU の prefill 用カーネルは同一入力を canonical と N-major の両方で実行し、出力の全バイトを比較する。

R9700 の GPU 必須 CTest は 107/107 件が合格し、skip は 0 件だった。テストランナーには UUID による絞り込み後の論理番号 0 を指定した。当初は Git LFS ポインターだった 4 ファイルについて、ローカル LFS オブジェクトの SHA-256 とサイズを検証してテスト中だけ展開した。終了後に元のポインターへ戻した。

## Hy4-Flash の接続境界

`shelf_cpu_moe` は GPU ランタイムや Qwen の型に依存しない。元の Hy4 チェックポイントでは gate と up が `mlp.experts.gate_up_proj` にまとまる。既存の Hy4 向け 4bpw mul24 変換済み重みでは層 1、expert 0 の gate・up・down はそれぞれ `I16[96,96,64]`、前後のスケールは `F16[1536]`、マーカーはすべて `0xDCD12D` だった。これらの実重みを共通エンジンに渡し、合成 BF16 入力と通常の SwiGLU の条件でスカラー参照に照合した。B=1 は 1536 要素、B=8 は 12288 要素で差がなかった。

Hy4 の本番経路は引き続き GPU 上で動く。CPU に接続する位置は `decode_moe` のルート決定後、1536 幅の latent expert FFN である。`upload_experts` が持つ所有者情報と、`shelf_hy4_expert_decode` のスロットに対応するホスト平面が必要になる。Hy4 は gate の上限を 10、up の範囲を ±10 に制限し、SiLU と各ルートの重み付き出力を BF16 に丸める。この丸めと集約順序を Hy4 の GPU 出力と照合することが本番接続の次の検証項目である。

## 再現条件

```bash
wt=/home/homelab1/coding-local/shelf-swarm/.worktrees/exp-a08-cpu-moe-hybrid
model=/home/homelab1/datapool/ngram4-staging/a08-flash-next-4bpw
common=(--model-dir "$model" --device 0 --moe-host-experts 320 --moe-cache-swap-budget 0
        --ple-hot-cache-gib 1 --prefill-chunk 128 --mode greedy)
for mode in 0 1; do
    for context in 0 2048; do
        ~/.local/bin/shelf-lab submit --class perf --cwd "$wt" -- \
            env ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 SHELF_MOE_CPU="$mode" \
            build/shelf-bench tg "${common[@]}" --context "$context" --tokens 16
    done
    for length in 512 2048; do
        ~/.local/bin/shelf-lab submit --class perf --cwd "$wt" -- \
            env ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 SHELF_MOE_CPU="$mode" \
            build/shelf-bench pp "${common[@]}" --prompt-tokens "$length" --runs 1
    done
done
```

teacher-forced の入力は次の UTF-8 テキスト（末尾改行あり）を同じ checkpoint の `tokenizer.json` で ID に変換した。175 トークンの PSKLDTOK ファイルの SHA-256 は `624b5544b4a9bc01a9e03018a5a72c24b4ef85d84162fe24adf4c74d138fc775`。両経路で `shelf-bench quality --context 8 --positions 128 --prefill-chunk 8` を使用し、従来経路の `--dump` をハイブリッド経路の `--compare` に渡す。

<details><summary>品質比較の入力全文</summary>

```text
朝の観測では、川の水位は昨日より十二センチ下がった。橋の下に設置した温度計は午前六時に八度を示したが、正午には十五度を超えた。担当者は生の観測値と補正後の値を別々に保存し、欠測があればその時刻と理由を記録する。三日分の記録から日ごとの中央値を求め、観測間隔が一定かどうかも確かめる。
The station records each reading with its timestamp. A missing reading should be represented explicitly so that a daily average can be reproduced. If the sensor is replaced, keep the old calibration record and record the serial number of the replacement.
def summarize(readings):
    valid = [x for x in readings if x is not None]
    return sum(valid) / len(valid) if valid else None
```

</details>

## 実行ログ

下表のジョブはすべて終了コード 0、`contamination_flag=0`。標準出力と標準エラーはホストの `~/.local/share/shelf-swarm/logs/<job_id>.{stdout,stderr}.log` にある。

| 測定 | shelf-lab ジョブ ID |
| --- | --- |
| 4bpw 従来、ctx0 再測定 | `job-20261202T101349Z-d1b48979` |
| 4bpw 従来、ctx2048 と pp512・pp2048 | `job-20261202T094142Z-4027249a` |
| 4bpw 最終版、全 4 条件 | `job-20261202T100019Z-fe3bc690` |
| ctx0・64 トークンの両経路 | `job-20261202T094527Z-6ffc7e1b` |
| pp512 のウォームアップ付き比較 | `job-20261202T110929Z-6919c3eb` |
| 3.05bpw、両経路 | `job-20261202T095608Z-d3dbcfbd` |
| 日本語プロンプトの従来・初版・最終版 | `job-20261202T093353Z-571e6941`、`job-20261202T100005Z-7f543e1a` |
| 128 位置の固定入力品質 | `job-20261202T104741Z-45381432` |
| サーバーバックエンドの 2 要求 | `job-20261202T110221Z-9ace4458` |
| CPU CTest・spill 一覧、GPU 必須 CTest | `job-20261202T101902Z-522ac0dd`、`job-20261202T100711Z-1f4881fc` |
| プール起動時間、Hy4 実重みの接続確認 | `job-20261202T093842Z-3e6ef4ae`、`job-20261202T094052Z-99934448` |
| Qwen 実重みのスカラー・R9700 参照 | `job-20261202T112751Z-eb49e7e3`、`job-20261202T112809Z-70b5ac76` |
| 品質差の原因の切り分け（決定性・配置・コールド側照合・加算順序の再現） | `job-20261202T114620Z-4836cd93`、`job-20261202T121106Z-d0126a2a`、`job-20261202T155435Z-5a3f1e66`、`job-20261202T173315Z-4a91236f` |

従来経路の最初の ctx0（9.21 tok/s）は `job-20261202T090814Z-daf8b11f` 内で正常終了した。このジョブの次のケースは検証用ディレクトリを NVMe へ切り替えた際に loader のパス検査で停止したため、上表の成功ジョブで再測定した。

**採否判断**　CPU 併用は明示的に選ぶ実験経路として実装した。今回の R9700・3995WX 構成では 64 トークンの decode が 1.78 倍になった。128 位置の品質差、初回 prefill の変動、短い要求での初期遅延が残る。Strata と XeStrata は設計参照に用い、速度の直接比較は同一モデルの shelf の 2 経路で行った。
