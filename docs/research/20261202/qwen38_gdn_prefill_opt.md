# Qwen3.8-27B GDN prefill の chunked 化（prep + scan 分割）

実験ブランチ `exp/qwen38-gdn-prefill`（base `ff5b44e9`）。R9700（gfx1201）1 枚、ROCm 10.2、Release、
EXL3-INT8 4bpw mul24、BF16 KV。GPU 実行はすべて `shelf-lab submit --class perf` 経由で、
全ジョブ `contamination_flag=0`。

## 結論

- GDN recurrence の prefill を「並列 prep」と「逐次 scan」の 2 カーネルに分割した。
  pp2048 の GDN は **123.8 ms → 25.5 ms**（rocprofv3、1 run 換算）、E2E は **−10〜−12%**。
- 精度: T と z を f16 hi/lo に分割した 3 項 WMMA で `D = T z` を計算し、cases-v1 BF16 基準 KLD は
  base と有意差なし（case bootstrap 95% CI が 0 をまたぐ）。
- 262 µs の空白は今回の base（`ff5b44e9`）の trace では既に出ていない（後述）。新カーネルの直後の空白は 5 µs。
- decode（tg）は経路を変えておらず、非退行。

## 原因: v32 の逐次ループに chunk 内の全処理が入っていた

`shelf_gdn_recurrence_wmma_lossy_v32` は 32 行 chunk ごとに、ゲートの cumsum、K Kᵀ、Q Kᵀ、
`(I+L)` の 32 段スカラー前進代入、出力と状態更新を逐次ループの中で行う。grid は 192 block × 4 wave しかなく、
chunk あたり約 40 µs のレイテンシがそのまま 64 chunk 分（2048 行）積み上がっていた。
加えて ISA を見ると、`t < nval ? load : 0` 形の条件付きロードが 1 要素ずつ `s_wait_loadcnt 0` で直列化していた
（新カーネルでも最初は同じ問題が出たため、行をクランプした無条件ロード＋select に統一した）。

hipfire（`gdn_chunk_scan_kkt_solve` + `gdn_chunk_scan`）と saber（`sgdn_scan.h`）はいずれも
C=64 の WY 表現で、**状態に依存しない chunk 内計算（KKᵀ と三角逆行列）を別カーネルで全 chunk 並列に先に計算**し、
逐次 scan には GEMM 的な処理だけを残している。今回の分割もこの構造に合わせた。

## 実装（`src/shelf/kernels/optimized/gdn/recurrence_prefill.hip`）

`launch_gdn_recurrence_f32_wmma` の lossy 経路で、`max_request_rows ≥ 64`（`SHELF_GDN_PREFILL_CHUNKED_MIN_ROWS`）
かつ head_k=128・head_v%64=0・repeat≤4 のとき新経路を使い、それ以外は従来の v32 / decode_vec に落ちる。
`SHELF_GDN_PREFILL_CHUNKED=0` で無効化できる。verify / tree / history 経路は触っていない。

- **prep**（grid = chunk × key head、128 thread）: K/Q を f16 化して保存、KKᵀ と QKᵀ の下三角 10 tile ずつを WMMA で計算。
  key head を共有する value head（27B は 3 個）ごとに
  - ゲート `g`、`beta`、chunk 内 inclusive cumsum `G`
  - `L[i][j] = beta_i e^(G_i−G_j) k_i·k_j`（j<i）、`Sc[i][j] = e^(G_i−G_j) q_i·k_j`（j≤i、f16）
  - `T = (I+L)^-1`: 16×16 対角ブロックを f32 前進代入（4 wave 並列）、ブロック行の合成を split-f16 WMMA
    （hi·hi + hi·lo + lo·hi）で L 領域に in-place。T は f16 hi / lo の 2 面で保存。
- **scan**（grid = request × v head × head_v/64、256 thread）: 状態 128×64 を f32 レジスタに保持し、64 行 chunk ごとに
  `U = K S`、`O = Q S`、`z = beta (V − e^G U)`、`D = T z`（T と z の hi/lo 3 項）、`O = e^G O + Sc D`、
  `S = e^(G_last) S + (e^(G_last−G) K)ᵀ D`。次 chunk の K・V・ゲートは 1 chunk 先にレジスタへ先読みする。
- ワークスペースは 1 セグメント 1024 行分（27B で約 27 MB）をデバイスごとに 1 回だけ `hipMalloc` し、長い request は
  prep/scan の組を複数回起動して global の状態で連結する（各起動は 0.3 ms 未満）。確保失敗・graph capture 中の
  新規確保は従来経路へフォールバックする。
- 資源: prep VGPR 175 / LDS 35,332 B、scan VGPR 245 / LDS 36,612 B、いずれも spill 0・private 0。
  `tools/check_kernel_spills.py` の対象に `shelf_gdn_prefill_` を追加した。

### 試して戻したもの

| 試行 | 結果 |
| --- | --- |
| T を f16 1 面、`D = T z` を f16 WMMA 1 項 | 速いが KLD +5.8%（ctx256: 0.02108 → 0.02231）。hi/lo 3 項で解消 |
| scan を BV=32・4 wave（192 block） | K/Q/T/Sc の重複読みが 12 / 4 倍。BV=64・8 wave と速度はほぼ同じで、BV=64 を採用 |
| prep のスカラー合成（ブロック行を FMA で） | SGPR spill と LDS 待ちの直列化。WMMA 合成に置換（prep −15%） |
| ワークスペース 2048 行 | 2048 行で同等、8192 行で +3%。1024 行のまま |

## 計測

### 単体（`shelf-bench gdn-recurrence`、kh=16 nvh=48、nreq=1、p50）

| rows | v32（base） | 新経路 | 倍率 |
| ---: | ---: | ---: | ---: |
| 512 | 644.7 µs | 133.0 µs | 4.85× |
| 2048 | 2315.9 µs | 516.3 µs | 4.49× |
| 4096 | 4642.0 µs | 1055.9 µs | 4.40× |
| 8192 | 9310.5 µs | 1974.6 µs | 4.72× |

f32 参照（correctness kernel）との差は `--check` で mean abs 1.01e-5（v32 も 1.01e-5）。
`max_request_rows < 64` の小 batch では従来経路のままで、64 行以上の多 request（例: 1024 行 / 16 req）は
861 → 425 µs。

### E2E（`shelf-bench pp --mode forward`、既定 prefill chunk、warmup 1、5 run 中央値、base と交互）

| | base gpu_ms | 新 gpu_ms | 差 | base tok/s | 新 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| pp512 | 261.04 | 231.96 | −11.1% | 1961.1 | 2207.0 |
| pp2048 | 812.21 | 728.54 | −10.3% | 2521.4 | 2810.9 |
| pp4096 | 1645.43 | 1440.90 | −12.4% | 2489.3 | 2842.6 |
| pp8192 | 3418.39 | 3029.47 | −11.4% | 2396.4 | 2704.1 |

入力は `/tmp/shelf-prefill-32768.psktok` の先頭。

### rocprofv3 `--kernel-trace`（pp2048、warmup 1 + run 1 の trace を 1 run 換算）

| kernel | base 回数 | base ms | 新 回数 | 新 ms | 直後の空白 p50 |
| --- | ---: | ---: | ---: | ---: | --- |
| `shelf_gdn_recurrence_wmma_lossy_v32` | 48 | 123.78 | — | — | 13.7 µs（計 0.65 ms） |
| `shelf_gdn_prefill_scan` | — | — | 96 | 15.65 | 5.2 µs（計 0.51 ms） |
| `shelf_gdn_prefill_prep` | — | — | 96 | 9.89 | 5.2 µs（計 0.50 ms） |
| `attention_paged_prefill` | 16 | 27.00 | 16 | 27.82 | 13.8〜13.9 µs（計 0.24 ms） |
| カーネル合計 | | 817.64 | | 726.34 | |

GDN は 123.78 ms → 25.54 ms（−98.2 ms、4.8 倍）。
`docs/research/20261125/prefill_gap_262us.md` の 262 µs 空白（gdn 後 12.3 ms、attention 後 4.2 ms）は、
今回の base では gdn 後 13.7 µs、attention 後 13.9 µs で、すでに出ていない。どの変更で消えたかは追っていない。
このため attention の空白対策は不要と判断し、`attention_paged_prefill` 本体（27.8 ms、約 30 TFLOPS 相当）には手を入れていない。

### 品質（`tools/quality/kld-vs-bf16.sh --already-locked`、cases-v1 主 8 case、2,632 位置）

| 構成 | context | 平均 KLD | top-1 |
| --- | ---: | ---: | ---: |
| base | 256 | 0.02107842 | 94.5669% |
| 新（最終、T・z hi/lo） | 256 | 0.02109336 | 94.3769% |
| 新（T・z f16 1 項、不採用） | 256 | 0.02230683 | 94.5289% |
| base | 2048 | 0.02129633 | 94.5289% |
| 新（最終） | 2048 | 0.02155353 | 94.2629% |
| 新（不採用版） | 2048 | 0.02245027 | 94.3389% |

`tools/quality/paired_kld.py` による base との対応比較（最終版）:
ctx256 は ΔKLD +1.49e-5（case bootstrap 95% CI −0.00261〜+0.00159）、top-1 の片側一致 base 35 / 新 30 位置。
ctx2048 は ΔKLD +2.57e-4（CI −0.00258〜+0.00257）、片側一致 41 / 34 位置。どちらも有意差なし。
case 別では structured_257 が +0.0038、arithmetic_65 が −0.0241 と両方向に動いている。
context 2048 は全 case を prefill で処理する設定で、新経路を通る位置が最も多い。
位置別の生データは実験コミット `cab1d593` の `qwen38_gdn_prefill_quality/` に記録した（実行ファイル SHA-256 付き。`git_revision` は未コミット時の `ff5b44e9`）。

### decode（`shelf-bench tg --mode greedy --context 2048 --tokens 128`、3 回交互）

| | 1 | 2 | 3 | 中央値 |
| --- | ---: | ---: | ---: | ---: |
| base tok/s | 33.25 | 33.15 | 33.13 | 33.15 |
| 新 tok/s | 33.21 | 23.19 | 33.09 | 33.09 |

新の 2 回目は `gpu_tokens_per_sec_p50` が 33.25 で、1 token 程度の単発の停止による外れ値。decode の 1 行経路は
変更していない（`max_request_rows < 64` で従来経路）。

## テスト

- `tools/check_kernel_spills.py --build-dir build`: 全カーネル契約 OK。
- `ctest -L cpu`: 166/166 通過（skip 2: `test_plamo3_checkpoint`、`test_qwen4exp_ple_prefetch`。外部データ依存）。
- `ctest -R gdn`（GPU）: 13 件中 12 件通過。`test_qwen35_gdn_gate_reference` は fixture が Git LFS ポインターのまま
  （`header too large`）で失敗し、本変更とは無関係。メインリポジトリにも LFS 実体はない。
  `docs/research/20261120/gdn_state_f32_rounding.md` のとおり、実体を取得しても `lm_head_tied` 検査で失敗する既知の問題。
- `test_gdn_recurrence` に 2 ケースを追加: 27B 形状 1100 行（2 セグメント）と、3 request 混在（300 / 70 / 1 行、
  slot 入れ替え、state_index 1）。既存の 64 / 96 / 128 / 192 行、TP2 形状の prefill も新経路を通って通過。
- `shelf-bench gdn-recurrence --check` の state 比較が f32 状態を fp16 として読み書きしていたため、f32 に修正した。

## 残課題

- scan は WMMA 下限（f16 で 2048 行あたり約 120〜135 µs/層）の約 2 倍。chunk 内の barrier 6 回と、
  状態更新の Kᵀ 操作を LDS の 2 B 読み 64 回で作っている部分が主なレイテンシ。
- prep（約 10 ms/run）は scan と依存がない次セグメント分を別ストリームで重ねる余地がある（scan は 96 block しか使わない）。
- ワークスペースはプロセス全体でデバイスごとに 1 つ。同じデバイスの 2 ストリームで GDN prefill を同時に走らせる構成では
  競合するため、その場合は arena 管理のスクラッチに移す必要がある。
- `attention_paged_prefill`（27.8 ms）は未着手。

## 再現

```sh
W=/home/homelab1/coding-local/shelf-swarm/.worktrees/exp-qwen38-gdn-prefill
M=/home/homelab1/datapool/rocm-exl3-rdna2/models/qwen38-27b-exl3-4bpw-mul24
shelf-lab submit --class perf --cwd $W -- env ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 HIP_VISIBLE_DEVICES=0 \
  ./build/shelf-bench pp --model-dir $M --mode forward --prompt-tokens 2048 --kv-cache-dtype bf16 \
  --device 0 --warmup 1 --runs 5 --tokens-file /tmp/shelf-prefill-32768.psktok
shelf-lab submit --class perf --cwd $W -- env ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 HIP_VISIBLE_DEVICES=0 \
  ./build/shelf-bench gdn-recurrence --key-heads 16 --value-heads 48 --rows 512,2048,4096,8192 --nreq 1 --check
shelf-lab submit --class perf --cwd $W -- ./tools/quality/kld-vs-bf16.sh --already-locked NAME \
  --bench $W/build/shelf-bench --context 256
```

base 比較は同じコマンドを `SHELF_GDN_PREFILL_CHUNKED=0` でも再現できる（v32 経路に戻る）。
