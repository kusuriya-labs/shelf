# shelf-bench

ベンチマークアプリ。サブコマンドはカテゴリごと:

```text
E2E:
  pp                 prefill benchmark
  tg                 decode / token-generation benchmark
  batch              continuous-batching / prefix-cache benchmark
  suite              single-load multi-case benchmark suite (pp / tg / batch / quality / serve)
  kv-tier            KV cache tiering benchmark (Cold / L1 VRAM / L2 RAM / L3 NVMe)
  multi-turn         multi-turn agentic serving benchmark across KV cache tiers

Linear:
  activation-quantize A8 activation quantization micro-benchmark
  gemm               linear GEMV/GEMM micro-benchmark
  exl3-int8          EXL3-INT8 decode linear micro-benchmark

Normalization:
  rmsnorm            RMSNorm micro-benchmark
  l2-normalize       L2 normalize micro-benchmark

Attention/KV:
  kv-append          KV append benchmark
  paged-attention    paged-attention benchmark
  rope               RoPE micro-benchmark

GDN:
  gdn-recurrence     GDN recurrence benchmark
  gdn-conv1d         GDN causal conv1d benchmark

Auxiliary:
  elementwise        Qwen elementwise benchmark
  embedding          embedding lookup benchmark
  sampling           greedy argmax sampling benchmark

Memory:
  tp-reduce          TP sum_hidden transport microbenchmark
  gpu-memory         global / LDS crossover sweep

Quality:
  quality            teacher-forced logits dump / quality comparison
```

`--model-dir` は pp / tg / batch / quality / suite / kv-tier / multi-turn で必須（`suite` は JSON マニフェストの `model_dir` でも指定可）。他は model 不要。

GEMV/GEMM are compute kinds. WMMA is an internal GEMM implementation
detail and is not a `--variant` value.

各サブコマンドの全 option は `shelf-bench <sub> --help` を参照。
ベンチマーク実行時は同一 GPU 上で他プロセスと競合しないよう `flock /tmp/r9700.lock` 等の排他ロックを使用する。測定原則は [../perf/methodology.md](../perf/methodology.md)、関連する環境変数の一覧は [env_vars.md](env_vars.md) を参照。

## batch

`--prefix-tokens`、`--suffix-tokens`、`--max-new-tokens` の合計が 1 リクエストの最大長になる。
Qwen の RoPE 設定はモデルから自動で読み取り、この合計が RoPE の上限と等しい場合も実行できる。

## Inkling-2-Mini

配布チェックポイントを `--model-dir` に指定すると、`pp`、`tg`、`quality` は単一 GPU・単一シーケンス・BF16 KV の Inkling 専用経路を使う。`--tokens-file` は PSKLDTOK または空白区切りの ID ファイルを受け付ける。

- `pp` の計測にはトークン列の実行と最終行の logits 取得を含む。`--runs` と `--warmup` を指定できる。
- `tg` の forward は入力ファイルの続きで逐次 decode し、greedy は毎回 argmax を使う。`TG_PREFILL_*` は文脈準備、`TG_*` はウォームアップ後の decode の壁時計時間を示す。
- `quality` は入力の次トークンを教師として、`--dump` に FP32 logits を書く。`--compare` では同じ入力・位置で作った dump との KL と top-1 一致率を出力する。比較に `SHELF_INKLING2_EXPERTS=reference` で取得した dump を使える。
- EXL3-INT8 の Inkling チェックポイントも同じコマンドで計測できる。`SHELF_INKLING2_EXL3_EXPERTS` と `SHELF_INKLING2_EXL3_SPLITS` の意味は [Inkling-2-Mini テキスト実行](../developer/inkling2.md#exl3-int8mul24と事前量子化-int8w32-の実行) を参照。
- `SHELF_INKLING2_FEATURES=1` と `SHELF_INKLING2_TRACE_FILE=<path>` を付けた `tg --mode greedy` は、トークン列と位置ごとの 4 タップ特徴量（`PSFEAT01`）を書き、複数行 verify と単一トークン decode の argmax 不一致数（`VERIFY_ARGMAX_MISMATCH`）を出力する。`SHELF_INKLING2_FEATURES=device SHELF_INKLING2_SPEC=1` では DSpark の投機デコード（`SPEC_*`）を実行する。実験用で、出力は単一トークン decode と一致するとは限らない。
- 各コマンドが重み、KV、その他の状態、arena の確保量、`hipMemGetInfo` が示す空き VRAM の差をバイト単位で出力する。既定の `hipMalloc` 経路で確保量を抑えるには `--arena-gib` を明示する。

## pp

<!-- cli:bench-pp -->
| option | 説明 |
| --- | --- |
| `--prompt-tokens N` | (default 128) |
| `--prefill-chunk N` | (default 0 = up to 8192 tokens per batch) |
| `--ple-prefetch 0\|1` | prefetch the next PLE rows during prefill (default 1) |
| `--gap-keepalive US` | (default 0 = off; keep the CP awake) |
| `--gap-keepalive-flags N` | (default hipEventDisableSystemFence; -1 = hipEventCreate) |
| `--mode forward\|greedy` | (default forward) |
| `--device LIST` | comma separated GPUs, one per --tensor-parallel rank (default 0; e.g. --device 0,2) |
| `--tensor-parallel N` | tensor parallel degree 1 \| 2 \| 4 (default 1) |
| `--model-dir PATH` | (required) |
| `--page-tokens N` | (default 16) |
| `--kv-cache-dtype bf16\|fp8\|rotg4[:FORMAT]` | (default bf16; e.g. rotg4, rotg4:k4v4, rotg4:k5v4) |
| `--kv-vram-tokens N` | cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0) |
| `--kv-vram-sink-tokens N` | leading sink tokens kept resident in VRAM (default 512) |
| `--kv-l2-cache-mb MODE` | far VRAM 8-way LRU cache: auto \| 0 \| N (default auto) |
| `--rope-factor auto \| 1 \| 2 \| 4` | (default auto) |
| `--arena-gib N` | (default auto = free VRAM minus 1.125 GiB) |
| `--moe-cpu` | use AVX2 cold experts (single GPU, EXL3) |
| `--moe-host-experts N` | routed experts per layer kept in host memory (default 0) |
| `--moe-cache-swap-budget N` | expert cache swap budget (default 96) |
| `--moe-cache-min-gain N` | minimum frequency gain to swap (default 150) |
| `--moe-cache-rebalance-steps N` | rebalance interval in steps (default 4) |
| `--moe-cache-rebalance-routes N` | rebalance interval in routes (0 = auto) |
| `--moe-cache-decay N` | halve expert frequency at this count (default 4096) |
| `--moe-cache-log-interval N` | expert cache hit-rate log interval (default 64) |
| `--moe-cache-oracle 0\|1` | log cache oracle decisions (default 0) |
| `--ple-hot-cache-gib N` | pinned host block cache for PLE (default 0) |
| `--ple-prefault 0\|1` | prefault mmap PLE table on load when RAM allows (default 1) |
| `--lm-head-int8 0\|1` | quantize the BF16 lm head to INT8 W32 on load (default 1) |
| `--pcie-frac F` | share of PCIe the runtime may use (default 0.25) |
| `--pcie-gbps F` | assumed PCIe bandwidth in GB/s (default 25) |
| `--runs N` | (default 3) |
| `--warmup N` | (default 0) |
| `--tokens-file PATH` | PSKLDTOK corpus file used as the prompt |
| `--tokens-offset N` | corpus position to start the prompt (default 0) |
| `--perf-stats-output PATH` | (default none; per-kernel dispatch counters JSON, needs SHELF_QWEN35_PERF_STATS=1) |
| `--decode-backend TYPE` | hip (default) |
| `--output PATH` | (default none) |
<!-- /cli:bench-pp -->

`--tensor-parallel N` は `--device` の N GPU を使用する（N=1 / 2 / 4。例 `--device 0,1`、
非連続な `--device 0,2` も可。N 個の指定が必須）。`--arena-gib` は rank ごとの容量である。
`shelf-bench` では並列度を明示する。Qwen3.8-27B の FP8 は 2 枚なら `--tensor-parallel 2` を指定する。
Qwen3.8-Flash-Next の `pp` では、EXL3 は TP=4、Quark MXFP4 はメモリ容量が足りる場合に TP=2 を使う。`--mode forward` でも最終 chunk の最終行の logits を計算する
（lm_head 以降の dispatch は mode と TP で変わらない）。

`--tokens-file` を指定すると PSKLDTOK corpus の先頭（`--tokens-offset` 以降）を prompt に
使う。省略時は token id 1 の繰り返しになる。

`--moe-cpu` の prefill は token id の分布でホスト側エキスパートの発火数が大きく変わる。
既定の token id 1 の繰り返しは少数のエキスパートに偏るため、CPU 併用の測定では実テキストの
`--tokens-file` を使う。各試行は同じ prompt なので、初回の試行だけが PLE 表のページインなどの初回コストを含む。
`quality` には MoE 配置のオプションが無いので、`SHELF_MOE_HOST_EXPERTS`・`SHELF_MOE_CPU`
などの環境変数で指定する。

`SHELF_QWEN35_PERF_STATS=1 --perf-stats-output PATH` で dispatch 統計を保存できる。
さらに `SHELF_QWEN35_PERF_TIMING=1`（TP=1 と `--perf-stats-output` が必要、最大 65536 event ペア）で
`semantic_timing.csv` に各 dispatch と EXL3-INT8 dense の各段階の GPU event 時間を保存できる。
親 dispatch と内側の段階は入れ子であり合算しない。測定自体の負荷があるため、速度は timing 無効時にも測る。
CPU 側の区間時間出力（`SHELF_PP_HOST_TIMING=1`）を含む診断用環境変数は
[env_vars.md](env_vars.md#8-診断計測デバッグ開発者切り分け用) を参照。

Qwen3.6-35B-A3B の MXFP4 は `--tensor-parallel 2` で各 expert の行列を 2 分割する。EXL3 では TP=1 が必要である。rank local shape は
backbone kernel の allowlist に登録済みで、prefill の throughput は TP=2 が TP=1 の
1.64〜1.79 倍（bf16 / fp8 KV 双方。値は `docs/perf/current.md`）。MoE の prefill throughput
（TP=1）は
`--prompt-tokens 8192 --prefill-chunk 1024 / 2048 / 4096` で 3662 / 3807 / 3631 tok/s
（既定 2048 が最良。grouped expert の row bucket は 4096 token までなので、
`--prefill-chunk 8192` は `unsupported: grouped-row dispatch has no correctness path` になる。
値の根拠は `docs/perf/current.md`）。

## tg

<!-- cli:bench-tg -->
| option | 説明 |
| --- | --- |
| `--mode forward\|greedy` | (default forward) |
| `--context N` | (default 128) |
| `--tokens N` | (default 8) |
| `--prefill-chunk N` | (default 128) |
| `--warmup N` | (default 0) |
| `--compute-logits 0\|1` | (default 1) |
| `--device LIST` | comma separated GPUs, one per tensor-parallel * expert-parallel rank (default 0; e.g. --device 0,2) |
| `--tensor-parallel N` | tensor parallel degree 1 \| 2 \| 4 (default 1) |
| `--expert-parallel N` | expert parallel degree 1 \| 2 \| 4 (default 1, alias --ep) |
| `--backbone-tp N` | backbone TP degree within EP stage 0 \| 1 \| 2 (default 0 = auto) |
| `--model-dir PATH` | (required) |
| `--page-tokens N` | (default 16) |
| `--kv-cache-dtype bf16\|fp8\|rotg4[:FORMAT]` | (default bf16; e.g. rotg4, rotg4:k4v4, rotg4:k5v4) |
| `--kv-vram-tokens N` | cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0) |
| `--kv-vram-sink-tokens N` | leading sink tokens kept resident in VRAM (default 512) |
| `--kv-l2-cache-mb MODE` | far VRAM 8-way LRU cache: auto \| 0 \| N (default auto) |
| `--rope-factor auto \| 1 \| 2 \| 4` | (default auto) |
| `--arena-gib N` | (default auto = free VRAM minus 1.125 GiB) |
| `--moe-cpu` | use AVX2 cold experts (single GPU, EXL3) |
| `--moe-host-experts N` | routed experts per layer kept in host memory (default 0) |
| `--moe-cache-swap-budget N` | expert cache swap budget (default 96) |
| `--moe-cache-min-gain N` | minimum frequency gain to swap (default 150) |
| `--moe-cache-rebalance-steps N` | rebalance interval in steps (default 4) |
| `--moe-cache-rebalance-routes N` | rebalance interval in routes (0 = auto) |
| `--moe-cache-decay N` | halve expert frequency at this count (default 4096) |
| `--moe-cache-log-interval N` | expert cache hit-rate log interval (default 64) |
| `--moe-cache-oracle 0\|1` | log cache oracle decisions (default 0) |
| `--ple-hot-cache-gib N` | pinned host block cache for PLE (default 0) |
| `--ple-prefault 0\|1` | prefault mmap PLE table on load when RAM allows (default 1) |
| `--lm-head-int8 0\|1` | quantize the BF16 lm head to INT8 W32 on load (default 1) |
| `--pcie-frac F` | share of PCIe the runtime may use (default 0.25) |
| `--pcie-gbps F` | assumed PCIe bandwidth in GB/s (default 25) |
| `--output PATH` | (default none) |
| `--gap-keepalive US` | (default 0 = off; keep the CP awake) |
| `--gap-keepalive-flags N` | (default hipEventDisableSystemFence; -1 = hipEventCreate) |
| `--perf-stats-output PATH` | (default none; per-kernel dispatch counters JSON, needs SHELF_QWEN35_PERF_STATS=1) |
| `--tokens-file PATH` | PSKLDTOK corpus file used as the context |
| `--tokens-offset N` | corpus position to start the context (default 0) |
| `--decode-backend TYPE` | hip (default) |
| `--loop-adapter PATH` | retrofitted looped Qwen adapter safetensors or directory |
| `--loop-depth T` | recurrent middle-layer loop passes T >= 1 |
| `--loop-gate MODE` | LoopCD-Hidden gate: think \| always \| off (default think) |
| `--loop-cd-alpha F` | LoopCD-Hidden extrapolation alpha (< 0 = auto) |
<!-- /cli:bench-tg -->

中間層ループの対応モデル、深さ、外挿係数の範囲は [compute の Looped Adapter](compute.md#looped-adapter後付け中間層ループ--loopcd-hidden) を参照。

greedy mode は `--compute-logits 1` が必要。

`--tensor-parallel N`（N=1 / 2 / 4）は backbone と各 routed expert の matrix 軸を
N GPU に分割する。`--expert-parallel M`（M=1 / 2 / 4）は routed expert の expert ID を
M GPU に分割する。qwen4exp では EP>1 かつ TP=1 で head 数が EP で割り切れる場合、
backbone も EP rank で分割する。`--device` には `N * M` 個の GPU を指定する。
TP の decode は rank0 の stream で測り、`tp=` / `ep=` / `devices=` を出力する。
EXL3 INT8 の routed expert は local の N / K が 128 の倍数でなければならないため、
checkpoint によっては TP>1 を起動できない。
`--tokens-file` / `--tokens-offset` は prefill する context を PSKLDTOK corpus から取る。

`--kv-cache-dtype fp8` は KV cache を fp8 E4M3 にする。grouped expert checkpoint（MoE）でも
bf16 / fp8 の双方で `KV_APPEND` と `PAGED_ATTENTION` が registered geometry であり、
long context では split-KV（splits 16）が選ばれる。fp8 KV の decode 速度は bf16 と同等で、
KV の容量は半分になる（実測は [../perf/current.md](../perf/current.md)）。

`--perf-stats-output PATH` は `SHELF_QWEN35_PERF_STATS=1` と併せたときだけ、測定区間の
dispatch 内訳を JSON で書く。中身は kernel 名ごとの `logical` / `optimized` / `fallback`
と、fallback が起きた rows 範囲（`fallback_rows`）で、**どの kernel が correctness path へ
落ちているかを見る口はこれだけ**である。`SHELF_QWEN35_PERF_TIMING=1` を添えると 同じ場所に
`semantic_timing.csv`（dispatch 毎の GPU time と optimized / correctness の別）も出る。

## quality

固定 token corpus を teacher forcing し、位置ごとの full-vocab logits を raw f32 で
dump する。`--compare` で baseline dump と突き合わせ、perplexity / mean KL /
top-1 一致率 / top-5 overlap を出力する。性能ではなく品質の測定であり、
`shelf-bench pp/tg` の数値とは混ぜない。

`--batch-size N`（既定 1、最大 64）は同じ token 列を N 個の独立した sequence に
与え、最初の sequence の logits を dump・比較する。batch 用 kernel の数値確認に使える。
N が 2 以上の場合は単一 GPU のみ対応する。

複数 GPU の `quality` は単独実行と `suite` のどちらでも全語彙の正確な logits を要求し、rank 0 の系列初期化と実行に同じストリームを使う。

`--model-dir` は dense / grouped expert（MoE）/ Qwen4Exp のいずれでもよく、
`--tensor-parallel 1 / 2 / 4` が使える。Qwen3.8-Flash-Next を 4 GPU で比較する場合は `--expert-parallel 4 --device 0,1,2,3` を指定し、
`--backbone-tp 1` で backbone を複製、`--backbone-tp 2` でペア内分割する。

Qwen4 の QSA が使うブロックマスクは、採点の開始位置と採点する位置数の合計に合わせて確保する。

corpus は `vendor/BetterBench/corpus/v1` から生成する（token corpus は commit しない）。

```bash
python3 tools/quality_gate.py corpus \
  --model-dir models/Qwen3.8-27B-FP8 --out /tmp/bb_corpus.psktok

# BF16 KV baseline
./build/shelf-bench quality --model-dir models/Qwen3.8-27B-FP8 \
  --tokens-file /tmp/bb_corpus.psktok \
  --kv-cache-dtype bf16 --dump /tmp/bf16.psq

# FP8 KV candidate
./build/shelf-bench quality --model-dir models/Qwen3.8-27B-FP8 \
  --tokens-file /tmp/bb_corpus.psktok \
  --kv-cache-dtype fp8 --dump /tmp/fp8.psq --compare /tmp/bf16.psq
```

`--positions 0` は corpus 末尾まで（上限 2048）を採点する。dump は 1 位置あたり
`vocab × 4 byte + 8 byte` であり、248320 vocab では約 1 MB/位置になる。
1 プロセスの logits は row ごとに host へコピーするため、dump 全体を VRAM に
保持しない。

dump 形式は 32 byte header（`PSQUAL01`、version、vocab、positions、kv dtype）+
位置ごとの `int32 target`、`uint32 position`、`float logits[vocab]` である。
byte order は同一ホスト内での比較を前提とする。

品質 gate の合否判定と end-task は `tools/quality_gate.py` が行う。
[../developer/testing.md](../developer/testing.md) の「quality regression」を参照。

## suite

1 回のモデルロードで、単一 GPU およびマルチ GPU（TP / EP / Backbone-TP）上の複数ケース（`pp` / `tg` / `batch` / `quality` / `serve`）を連続実行し、単一の構造化 JSON を出力する。`serve` ケース（エイリアス `spec` / `concurrency`）では、同一のロード済みベースモデル上で非投機（`ar`）・MTP（`mtp`）・DFlash2（`dflash2`）・Hy4-Flash DFly2（`dfly2`）および同時接続数・文脈長スイープを再ロードなしで連続計測できる。各ケースで要求処理の状態を作り直す。Qwen の同時接続数スイープでは各測定の前後にプレフィックスキャッシュを空にし、測定後に全ランクの KV ページと要求スロットの解放を確認する。Hy4-Flash は各測定の終了時にセッションを破棄し、使用中の KV ページ数を確認する。

単一 GPU では重み以降の VRAM アリーナをケースごとに巻き戻すため、KV キャッシュ形式（`bf16` / `fp8` / `rotg4:k5v4` / `rotg4:k4v4` 等）や文脈長を自由に切り替えられる。マルチ GPU（TP / EP）では 1 回のロードで共有 KV プールを構築するため、同一スイート内の全ケースで `kv_cache_dtype`・`page_tokens`・`rope_factor` を揃える。

<!-- cli:bench-suite -->
| option | 説明 |
| --- | --- |
| `--model-dir PATH` | model directory (required via CLI or JSON spec) |
| `--spec PATH` | JSON manifest file path (or - for stdin) |
| `--case SPEC` | inline case as JSON object or kind:k=v,... (repeatable) |
| `--json-out PATH` | write structured JSON report to PATH (default stdout; - for stdout) |
| `--device LIST` | comma separated GPUs, one per TP * EP rank (default 0; e.g. --device 0,1) |
| `--tensor-parallel N` | tensor parallel degree 1 \| 2 \| 4 (default 1) |
| `--expert-parallel N` | expert parallel degree 1 \| 2 \| 4 (default 1, alias --ep) |
| `--backbone-tp N` | backbone TP degree within EP stage 0 \| 1 \| 2 (default 0 = auto) |
| `--arena-gib N` | VRAM arena limit in GiB or auto (default auto = free VRAM minus 1.125 GiB) |
| `--page-tokens N` | default KV page size in tokens (default 16) |
| `--kv-cache-dtype SPEC` | default KV cache dtype: bf16\|fp8\|rotg4[:FORMAT] (default bf16) |
| `--kv-vram-tokens N` | cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0 = full VRAM) |
| `--kv-vram-sink-tokens N` | leading sink tokens kept resident in VRAM when L2 offload is active (default 512) |
| `--kv-l2-cache-mb MODE` | far VRAM 8-way LRU cache for L2 Host KV: auto \| 0 \| N (default auto) |
| `--rope-factor FACTOR` | default RoPE scaling: auto \| 1 \| 2 \| 4 (default auto) |
| `--prefill-chunk N` | default prefill chunk size (default 0 = auto) |
| `--max-seq-len N` | default max sequence length for serve cases (default 0 = auto) |
| `--max-num-batched-tokens N` | default max batched tokens for serve cases (default 2048) |
| `--max-concurrent-requests N` | default max concurrent requests for serve cases (default 0 = auto) |
| `--prefill-decode-interval N` | prefill chunks per decode step for serve cases (default 1) |
| `--prefix-cache 0\|1` | default prefix cache enable for serve cases (default 1) |
| `--ple-dir PATH` | optional PLE table directory override |
| `--tokens-file PATH` | default PSKLDTOK corpus file for cases |
| `--tokens-offset N` | default corpus offset (default 0) |
| `--decode-backend TYPE` | default decode backend: hip (default hip) |
| `--mtp` | preload MTP drafter weights for single-load serve cases |
| `--mtp-dir PATH` | external MTP drafter weights directory |
| `--mtp-drafts N` | default MTP draft token count (default 0 = model default) |
| `--mtp-window N` | default MTP drafter attention window (default 4096) |
| `--mtp-sink N` | default MTP drafter sink tokens (default 64) |
| `--ngram` | enable online n-gram speculation by default |
| `--no-ngram` | disable online n-gram speculation by default |
| `--ngram-drafts N` | default online n-gram draft count (default 15) |
| `--ngram-min-match N` | default online n-gram minimum match length (default 0 = auto) |
| `--ngram-max-match N` | default online n-gram maximum match length (default 32) |
| `--dflash2-model-dir PATH` | default DFlash2 drafter model directory |
| `--dflash2-drafts N` | default DFlash2 draft token count (default 7) |
| `--dflash2-adaptive` | enable DFlash2 adaptive K by default (default ON) |
| `--no-dflash2-adaptive` | disable DFlash2 adaptive K by default (use fixed K) |
| `--dflash2-max-sessions N` | default max DFlash2 concurrent sessions (default 0 = auto) |
| `--engram-dir PATH` | Hy4-Flash Engram directory |
| `--placement PATH` | Hy4-Flash multi-GPU expert placement JSON |
| `--dfly-dir PATH` | Hy4-Flash DFly2 drafter model directory |
| `--dfly-drafts N` | default Hy4-Flash DFly2 draft count 2..5 (default 0 = default 4) |
| `--dfly-adaptive` | enable Hy4-Flash DFly2 adaptive K by default |
| `--spec-verify-budget N` | default speculative verify row budget sum(1 + K_i) <= N (default 0 = auto) |
| `--spec-budget-policy MODE` | default speculative budget policy: auto \| concentrate \| balanced (default auto) |
| `--kv-pool-tokens N` | Hy4-Flash paged KV pool token capacity (default 0 = auto) |
| `--moe-cpu` | use AVX2 cold experts (single GPU, EXL3) |
| `--moe-host-experts N` | routed experts per layer kept in host memory (default 0) |
| `--moe-cache-swap-budget N` | expert cache swap budget (default 96) |
| `--moe-cache-min-gain N` | minimum frequency gain to swap (default 150) |
| `--moe-cache-rebalance-steps N` | rebalance interval in steps (default 4) |
| `--moe-cache-rebalance-routes N` | rebalance interval in routes (0 = auto) |
| `--moe-cache-decay N` | halve expert frequency at this count (default 4096) |
| `--moe-cache-log-interval N` | expert cache hit-rate log interval (default 64) |
| `--moe-cache-oracle 0\|1` | log cache oracle decisions (default 0) |
| `--ple-hot-cache-gib N` | pinned host block cache for PLE (default 0) |
| `--ple-prefault 0\|1` | prefault mmap PLE table on load when RAM allows (default 1) |
| `--lm-head-int8 0\|1` | quantize the BF16 lm head to INT8 W32 on load (default 1) |
| `--pcie-frac F` | share of PCIe the runtime may use (default 0.25) |
| `--pcie-gbps F` | assumed PCIe bandwidth in GB/s (default 25) |
| `--loop-adapter PATH` | retrofitted looped Qwen adapter safetensors or directory |
| `--loop-depth T` | default recurrent middle-layer loop passes T >= 1 |
| `--loop-gate MODE` | default LoopCD-Hidden gate: think \| always \| off (default think) |
| `--loop-cd-alpha F` | default LoopCD-Hidden extrapolation alpha (< 0 = auto) |
<!-- /cli:bench-suite -->

`--spec PATH`（`-` で標準入力）に JSON マニフェストを渡すか、`--case` を複数回指定してケース列を定義する。CLI 引数は JSON トップレベルの共通設定を上書きし、各ケース内の設定は共通設定を上書きする。`--json-out PATH`（既定は標準出力）に `model_load_ms`・`total_wall_ms`・各ケースの計測結果を構造化 JSON で出力する。

ケースが失敗するとそこで停止し、終了コードを返す。JSON レポートをファイルに指定すると、全ケースが成功した時点で通常ファイルを置き換える。logits ダンプは書き込みが完了した時点で置き換える。先に完了したケースのダンプや CSV は残る。

`batch` の `wall_ms` と `step_tokens` には、共通プレフィックスを登録する最初の要求、`warmup` 件の生成なし要求、計測対象の要求がすべて含まれる。`wall_ms` は最後の要求の処理ループが終わるまでの経過時間である。先行ケースがあるとプロセス内の初期化コストが変わり得るため、単独起動と比較する場合は `batch` を最初のケースに置く。

Qwen の PLE テーブルを別の場所から読むには `--ple-dir` または `SHELF_PLE_DIR` を指定する。環境変数が空ならモデルディレクトリを使う。指定したディレクトリに適合するテーブルがない場合は、ロード時にエラーを返す。

Qwen の `suite` では `kv_vram_tokens`、`kv_vram_sink_tokens`、`kv_l2_cache_mb` を最上位に指定する。単一 GPU でも `pp`、`tg`、`batch`、`quality`、`serve` が同じ設定を継承する。Hy4-Flash の DFly2 は独自の KV 管理を使い、RotG4 のホスト退避は適用されない。

DFlash2 の適応制御は既定で有効。`--dflash2-drafts` は提案数の上限で、`--no-dflash2-adaptive` を指定しても行予算は適用される。ケースごとに `dflash2_adaptive=false` を指定することもできる。

複数 GPU の Qwen では全ケースで KV 形式、ページ長、RoPE 設定をそろえる。DFlash2 のチェックポイントはスイート内で共通とする。Hy4-Flash では可視 GPU を列挙順に指定し、DFly2 のチェックポイントを全ケースで共有する。

### JSON マニフェスト形式

トップレベルには共通設定（`model_dir`, `device`/`devices`, `tensor_parallel`/`tp`, `expert_parallel`/`ep`, `backbone_tp`, `arena_gib`, `page_tokens`, `kv_cache_dtype`, `kv_vram_tokens`, `kv_vram_sink_tokens`, `kv_l2_cache_mb`, `rope_factor`, `prefill_chunk`, `max_seq_len`, `max_num_batched_tokens`, `max_concurrent_requests`, `prefill_decode_interval`, `prefix_cache`, `ple_dir`, `tokens_file`, `tokens_offset`, `decode_backend`, `mtp`, `mtp_dir`, `mtp_drafts`, `mtp_window`, `mtp_sink`, `ngram`, `ngram_drafts`, `ngram_min_match`, `ngram_max_match`, `dflash2_model_dir`, `dflash2_drafts`, `dflash2_adaptive`, `dflash2_max_sessions`, `engram_dir`, `placement`, `dfly_dir`, `dfly_drafts`, `dfly_adaptive`, `spec_verify_budget`, `spec_budget_policy`, `kv_pool_tokens`, `loop_adapter`, `loop_depth`, `loop_gate`, `loop_cd_alpha`）と `cases` 配列を記述する。各ケース要素は `kind`（または `type`: `pp` / `tg` / `batch` / `quality` / `serve` / `spec` / `concurrency`）、任意の `name`、およびケース固有のオプションを持つ。

主なエイリアスと設定:
- `pp`: `prompt_tokens` / `prompt_len`, `runs` / `repeats`, `tokens_file` / `token_file`, `prefill_chunk`, `ple_prefetch`, `warmup`, `kv_cache_dtype`
- `tg`: `context` / `ctx`, `tokens` / `gen`, `tokens_file` / `token_file`, `prefill_chunk`, `warmup`, `mode`, `compute_logits`, `kv_cache_dtype`
- `batch`: `prefix_tokens` / `ctx`, `suffix_tokens`, `max_new_tokens` / `gen`, `requests` / `concurrency` / `repeats`, `max_sched_tokens` / `prefill_chunk`, `same_suffix`, `warmup`, `kv_cache_dtype`
- `quality`: `tokens_file` / `token_file`, `context` / `ctx`, `score_start_position` / `score_start`, `positions` / `gen`, `batch_size` / `concurrency`, `dump` / `dump_logits`, `compare` / `reference_logits`, `dump_prefill`, `prefill_chunk`, `kv_cache_dtype`
- `serve`（エイリアス `spec` / `concurrency`）:
  - `mode`: `ar` / `mtp` / `dflash2` / `dfly2`
  - `concurrencies`（配列 `[1, 2, 4, 8, 16]`、CLI 短縮指定は `concurrencies=1+2+4`）または単一の `concurrency`
  - `prompt_tokens` / `prompt_len`、`max_new_tokens` / `gen`、`prompt_file` / `input_ids_file`、`tokens_file` / `token_file`、`tokens_offset`、`unique_prompts`、`warmup`、`repeats` / `runs`
  - `min_tok_s_per_user`: 既定は `0`。ゼロ以下で打切を無効にする。正の指定値未満になった時点で以降のより高い同時接続数を自動スキップする
  - `temperature`, `top_p`, `top_k`, `seed`, `ignore_eos`, `prefix_cache`, `prefill_chunk`, `max_seq_len`, `max_num_batched_tokens`, `prefill_decode_interval`
  - 方式別オプション: `mtp_drafts`, `mtp_window`, `mtp_sink`, `ngram`, `ngram_drafts`, `ngram_min_match`, `ngram_max_match`, `dflash2_model_dir`, `dflash2_drafts`, `dflash2_adaptive`, `dflash2_max_sessions`, `dfly_dir`, `dfly_drafts`, `dfly_adaptive`, `spec_verify_budget`, `spec_budget_policy`
  - `vram_peak_gib` は、要求投入前と完了直後に各 GPU で測った VRAM 使用量の最大値。
  - `decode_tok_s_per_user` は各要求について最初のトークンを除く生成数をデコード秒数で割った値の算術平均。複数回の測定では、この値で並べた中央の測定（偶数回なら上側）の各指標を返す。
  - 出力メトリクス（`runs[]` 各要素）: `decode_tok_s_total`, `decode_tok_s_per_user`, `prefill_tok_s`, `ttft_p50_ms`, `ttft_max_ms`, `vram_peak_gib`, `vram_after_gib`, `kv_used_pages_after`, `early_eos_count`, `output_token_ids_sha256`, `lane0_output_token_ids_sha256`、および投機時の `spec_rounds`, `proposed_drafts`, `accepted_drafts`, `accept_rate`, `mean_accepted`

```bash
# 単一 GPU: 既存 pp/tg/batch/quality と AR + MTP + DFlash2 を 1 ロード連続計測
./build/shelf-bench suite --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
  --dflash2-model-dir models/Qwen4-35B-A3B-DFlash2 \
  --spec suite.json --json-out /tmp/suite_result.json

# マルチ GPU（TP=2）: AR + MTP を 1 ロード連続計測（CLI 短縮指定）
./build/shelf-bench suite --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
  --tensor-parallel 2 --device 0,1 --kv-cache-dtype rotg4:k4v4 \
  --case 'serve:mode=ar,concurrencies=1+4,prompt_tokens=2048,gen=128,min_tok_s_per_user=10.0' \
  --case 'serve:mode=mtp,concurrencies=1+4,prompt_tokens=2048,gen=128,mtp_drafts=2' \
  --json-out /tmp/suite_tp2.json

# 4 GPU（EP=4, Backbone-TP=2）: Qwen3.8-Flash-Next AR + MTP
./build/shelf-bench suite --model-dir models/Qwen3.8-Flash-Next-EXL3-INT8-4bpw \
  --expert-parallel 4 --backbone-tp 2 --device 0,1,2,3 --kv-cache-dtype rotg4:k4v4 \
  --case 'serve:mode=ar,concurrencies=1+4,prompt_tokens=512,gen=64' \
  --case 'serve:mode=mtp,concurrencies=1+4,prompt_tokens=512,gen=64,mtp_drafts=2' \
  --json-out /tmp/suite_ep4.json

# 4 GPU（TP=4, EP=1）: Hy4-Flash AR + DFly2
./build/shelf-bench suite --model-dir models/Hy4-flash-EXL3-INT8-4bpw \
  --engram-dir models/Hy4-flash-Engram-Ngram4 \
  --dfly-dir models/Hy4-flash-DFly-EXL3-INT8-4bpw \
  --placement /tmp/hy4_tp4_c4.json \
  --tensor-parallel 4 --expert-parallel 1 --device 0,1,2,3 \
  --case 'serve:mode=ar,concurrencies=1+4,prompt_tokens=512,gen=64' \
  --case 'serve:mode=dfly2,concurrencies=1+4,prompt_tokens=512,gen=64,dfly_drafts=4' \
  --json-out /tmp/suite_hy4.json
```

## kv-tier

1 回のモデルロードで、単一 GPU 上のプレフィックス再利用を Cold（再計算）・L1 VRAM・L2 Host RAM・L3 NVMe SSD の 4 階層に分離計測し、構造化 JSON（`schema_version: 1`, `benchmark: "kv-tier"`）を出力する。`-DSHELF_ENABLE_KV_TIER=ON -DSHELF_KV_TIER_DIR=<path>` でビルドする必要がある（`SHELF_ENABLE_KV_TIER=OFF` 時は引数確認と `--help` のみ動作し、実行時にエラー終了する）。

`--kv-vram-tokens` は実行中の KV を VRAM に置く上限トークン数を指定する。指定値はページ単位で切り上げる。ホストへの退避は RotG4 で有効になり、既定の `0` では全ページを VRAM に置く。外部ストアの `--l2-mib` や `--l3-mib` とは独立に設定する。

RotG4 を使用する場合は `kv-tier` の契約に従い `:s0`（既定 `rotg4:k4v4:s0`）を指定する。

<!-- cli:bench-kv-tier -->
| option | 説明 |
| --- | --- |
| `--model-dir PATH` | model directory (required) |
| `--prompt-corpus PATH` | whitespace-separated int32 token IDs (required) |
| `--suffix-corpus PATH` | optional suffix token IDs (default: slice after prefix) |
| `--out PATH` | output JSON file path (required) |
| `--contexts CSV` | comma-separated prefix lengths (default: 16384,131072) |
| `--suffix-tokens N` | suffix token count per context (default: 128) |
| `--max-new N` | decode tokens per measurement (default: 16) |
| `--kv-cache-dtype SPEC` | bf16 \| fp8 \| rotg4[:FORMAT] (default: rotg4:k4v4:s0; kv-tier requires :s0 for RotG4) |
| `--kv-vram-tokens N` | cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0) |
| `--kv-vram-sink-tokens N` | leading sink tokens kept resident in VRAM (default 512) |
| `--kv-l2-cache-mb MODE` | far VRAM 8-way LRU cache: auto \| 0 \| N (default auto) |
| `--l1-checkpoints N` | L1 prefix cache checkpoints (default: 4) |
| `--l2-mib N` | kv-tier L2 host RAM capacity in MiB (default: 2048) |
| `--l3-mib N` | kv-tier L3 NVMe SSD capacity in MiB (default: 8192) |
| `--l3-dir PATH` | temporary L3 directory (default: /tmp/shelf_kv_tier_bench) |
| `--device ID` | GPU device index (default: 0) |
| `-h, --help` | show this help |
<!-- /cli:bench-kv-tier -->

```bash
./build/shelf-bench kv-tier \
  --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
  --prompt-corpus /path/to/code_corpus_ids.txt \
  --contexts 16384,131072 \
  --out /tmp/kv_tier_result.json
```

## multi-turn

1 回のモデルロードで、複数セッション・マルチターンのエージェント負荷を `cache_off` / `l1_only` / `l1_l2_ram` / `l1_l2_l3_ssd` の各モードで連続計測し、スループット・P90 インタラクティビティ・P50/P90 TTFT・階層別ヒット率・再計算回避率を構造化 JSON（`schema_version: 1`, `benchmark: "multi-turn"`）で出力する。`l1_l2_ram` / `l1_l2_l3_ssd` / `all` には `-DSHELF_ENABLE_KV_TIER=ON` ビルドが必要。

既定の `--sessions 12 --turns 8 --max-conc 4` では 3 グループ（foreground / warm / background）の 24-wave 3 階層バーストスケジュールを使用する。その他の値でも任意のセッション数・ターン数・同時実行数で動作する一般化バーストスケジュールを用いる。

`l1_l2_ram` は SSD にページを退避できない設定で測定する。L2 が満杯になると、追加の保存に対して `kv-tier offload failed (continuing)` と `oom` が表示されることがある。推論は続行し、保存できなかった分は次回の要求で再計算する。これは階層ストアの容量に関する警告であり、GPU のメモリ使用量は別途確認する。

<!-- cli:bench-multi-turn -->
| option | 説明 |
| --- | --- |
| `--model-dir PATH` | model directory (required) |
| `--prompt-corpus PATH` | whitespace-separated int32 token IDs (required) |
| `--suffix-corpus PATH` | optional per-turn prompt token IDs |
| `--out PATH` | output JSON file path (required) |
| `--mode MODE` | all \| cache_off \| l1_only \| l1_l2_ram \| l1_l2_l3_ssd (default: all) |
| `--sessions N` | total concurrent-pool sessions (default: 12) |
| `--turns N` | turns per session (default: 8) |
| `--prefix-tokens N` | initial prefix length per session (default: 16384) |
| `--turn-prompt-tokens N` | appended user tokens per turn > 0 (default: 128) |
| `--turn-gen-tokens N` | generated tokens per turn (default: 128) |
| `--max-conc N` | concurrent sessions per wave (default: 4) |
| `--l1-checkpoints N` | L1 prefix cache checkpoints (default: 4) |
| `--l2-mib N` | kv-tier L2 host RAM capacity in MiB (default: 2048) |
| `--l3-mib N` | kv-tier L3 NVMe SSD capacity in MiB (default: 8192) |
| `--kv-cache-dtype SPEC` | bf16 \| fp8 \| rotg4[:FORMAT] (default: rotg4:k4v4:s0; kv-tier modes require :s0 for RotG4) |
| `--kv-vram-tokens N` | cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0) |
| `--kv-vram-sink-tokens N` | leading sink tokens kept resident in VRAM (default 512) |
| `--kv-l2-cache-mb MODE` | far VRAM 8-way LRU cache: auto \| 0 \| N (default auto) |
| `--prefix-cache-policy MODE` | geometric \| keep-all \| tip-only (default: geometric) |
| `--l3-dir PATH` | temporary L3 directory (default: /tmp/shelf_multi_turn_bench) |
| `--mtp` | enable MTP speculative decoding (default: off) |
| `--mtp-drafts N` | MTP draft tokens per round 1..16 (implies --mtp; default: model default) |
| `--device ID` | GPU device index (default: 0) |
| `-h, --help` | show this help |
<!-- /cli:bench-multi-turn -->

`--mtp`（または `--mtp-drafts N`）を指定すると、`ServeController` 経由で MTP 投機デコード（既定はモデル既定の `K`、Qwen4 の 1 層 MTP は基本値 `K=2`、単一 GPU の単一要求で自律ループを使う場合は最大 `K=4` の Dyn-K）と L1/L2/L3 KV キャッシュ復元を併用して計測する。出力 JSON（`schema_version: 1`）には後方互換でトップレベルに `mtp_enabled`・`mtp_drafts`、各モードに `mtp_mean_accept`・`mtp_accept_rate`・`mtp_stats` を記録する。

`mtp_mean_accept` は受容した候補数を各要求のラウンド数の合計（`lane_rounds`）で割った値で、`mtp_accept_rate` は提案した候補数に対する受容数の比率である。分母が 0 の場合は 0 を記録する。既定の AR 計測では `mtp_enabled=false` となり、`mtp_drafts` と各モードの MTP 指標はすべて 0 になる。復元時に CRC 不一致が発生するとサービングは入力を再計算するが、ベンチマークでは CRC 不一致や未解放のリースを検出した時点で計測を失敗とする。

```bash
./build/shelf-bench multi-turn \
  --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
  --prompt-corpus /path/to/code_corpus_ids.txt \
  --mode all \
  --out /tmp/multi_turn_result.json
```

## activation-quantize

```text
--variant correctness|e4m3-generic|e4m3-vec|e4m3-auto   (default e4m3-auto)
--check                                                CPU reference / correctness path と照合
```

FP8 E4M3 activation quantization (correctness 実装と optimized kernel の比較)。
`--check` は e4m3 系 variant で generic kernel と CPU reference を比較し、
model-dispatch correctness path の codes / scales も一致することを確認する。

## gemm

```text
--dtype bf16|fp8|mxfp4            (default bf16)
--variant correctness|gemm|auto   (default auto)
--rows 1,16,32,64,128             (comma list, default 1,16,32,64,128)
--n N                            (default 5120)
--k N                            (default 5120)
--shapes N:K,N:K,...             (explicit shape list)
--impl auto|...                  (dtype ごとの variant 強制)
--fp8-split N                    (fp8 split-K ways, default 8)
--fp8-split-mb N                 (fp8 split-K row tile 1|2, default auto)
--mxfp4-split N                  (mxfp4 split-K ways, default 8)
--mxfp4-split-mb N               (mxfp4 split-K row tile 1|2, default auto)
--mxfp4-fold 0|1                 (mxfp4 の row E8M0 fold)
--mxfp4-spread N                 (mxfp4 の合成 E8M0 指数幅)
--model-dir PATH                 (with --actual-qwen-shapes: read Qwen config)
--actual-qwen-shapes             (benchmark all deduped Qwen linear shapes)
--warmup N                       (default 100)
--samples N                      (default 50)
--launches N                     (default 20)
--seed N                         (default 1234)
--device N                       (default 0)
--verify-small-m                 (speculative verify rows 1,2,4,8)
--split N                        (rows を N launch に分割。bf16 --impl smallm では k wave 数)
--bf16-ot N                      (bf16 --impl smallm の出力 tile 数 1|2|4, default 2)
--cold                           (重みを複製して巡回し、L3 ではなく DRAM から読む。bf16 / fp8)
--check                          (verify selected path vs the correctness path)
--out PATH                       (append CSV rows)
```

`--impl` は dtype ごとに次を強制する。`auto` は production selector を使う。

```text
bf16   auto|wmma|wide|splitk|exact|smallrows|smallm|lt
fp8    auto|splitk|rowblock1|rowblock2|rowblock4|prefill2d
mxfp4  auto|splitk|rowblock1|rowblock2|rowblock4|prefill2d
```

`auto` の場合、選択された variant を `selected_variant` として stdout/CSV に出力する。
BF16 で `selected_variant=correctness` の場合は `--cold` を指定しても同じ重みを読むため、
DRAM 起点の比較には使わない。`selected_variant=gemm` は個々の BF16 kernel 名を区別しない。

CSV 列:

```text
dtype,requested_variant,selected_variant,shape_name,rows,n,k,
warmup,samples,launches_per_sample,min_us,p50_us,p95_us,mean_us
```

## rmsnorm

```text
--variant correctness|optimized|auto   (default optimized)
```

## kv-append

```text
--variant correctness|optimized|auto   (default optimized)
```

## paged-attention

```text
--variant correctness|optimized|auto   (default optimized)
```

## gdn-recurrence

```text
--variant correctness|optimized|optimized-verify   (default optimized)
```

`shelf-bench gdn-recurrence --row-sweep` は 16 key heads、48 value heads、head 次元 128、
48 層分の slot stride で、要求数 × 各要求の行数を 1×8、1×10、1×16、4×8、8×8、16×4、64×1 と変えて測定する。
入力と初期 state はゼロで、現行の f32 state を使う。decode、verify、全行の history 保存、
最終 state 書き込みを省く serial / chunk compact log を比較する。64×1 の lossy 実行では単一行専用カーネルも測る。
各条件の warmup は 3 回、その後の 20 回の平均を µs で表示する。この固定条件と併用できる引数は `--device N`。

## elementwise

```text
--variant correctness|optimized   (default optimized)
```

## embedding

```text
--variant correctness|optimized   (default optimized)
```

embedding lookup (bf16)。

## sampling

```text
--variant correctness|single|partitioned   (default correctness)
```

greedy argmax sampling。

## 例

```bash
./build/shelf-bench pp --model-dir models/Qwen3.8-27B-FP8 --prompt-tokens 512 --tensor-parallel 2 --device 0,1 --arena-gib 16
./build/shelf-bench tg --model-dir models/Qwen3.8-27B-FP8 --mode greedy --compute-logits 1
./build/shelf-bench pp --model-dir models/Qwen3.8-Flash-Next-EXL3-INT8-4bpw \
  --tokens-file /tmp/corpus.psktok --prompt-tokens 512 \
  --tensor-parallel 4 --device 0,1,2,3 --arena-gib 31
./build/shelf-bench tg --model-dir models/Qwen3.8-Flash-Next-Quark-MXFP4 \
  --tokens-file /tmp/corpus.psktok --context 128 --tokens 64 \
  --expert-parallel 4 --backbone-tp 2 --device 0,1,2,3 --arena-gib 31
./build/shelf-bench gemm --check --rows 1,16,128
./build/shelf-bench gemm --dtype fp8 --variant auto --actual-qwen-shapes --model-dir models/Qwen3.8-27B-FP8 --out gemm.csv
```

## exl3-int8

`rows <= 64` の EXL3-INT8 の入力回転・GEMM・出力回転と連結時間を GPU event で測る。
`--random 1` は重み・活性・符号ベクトルを決定的な乱数で埋め、`--dump FILE` は最終出力（bf16）を書き出す
（実装間の出力比較用）。
重みは合成データで、`--working-mib` 以上になるよう複数コピーを巡回する。
各値は warmup の後に取得した 5 回の中央値で、`min` と `max` はその範囲である。
`weight_GBps` は trellis のバイト数を時間で割った値で、実際の DRAM 転送量ではない。

```sh
./build/shelf-bench exl3-int8 --n 17408 --k 5120 --rows 8 --bits 4 --working-mib 256
```

`--split` を省略すると `--scratch-rows` で指定した容量を使って本番の分割数を選ぶ。
容量が実モデルと異なれば選択結果も異なる。GPU の分離と比較手順は
[計測方法](../perf/methodology.md) を参照。

## 統一ベンチマークスイート（`tools/bench/shelf_bench_suite.py`）

E2E 基礎性能・BetterBench 互換・凍結実タスク（`tools/bench/real_v1/`）・複数ターン agentic / サービング同時計測をまとめて実行し、Markdown レポートへ整形するラッパーである。4 トラックの定義・使い分け・JSON 契約は [../perf/methodology.md](../perf/methodology.md#9-統一-4-トラック体系と-shelf_bench_suitepy) を参照。

```text
サブコマンド:
  track-a   基礎性能（shelf-bench pp/tg）と投機固定チェック（1,024+ token、AB/BA 対応）
  track-b   BetterBench 互換（既定 20 pass/category・3 warmup、--quick は smoke 専用）
  track-c   凍結実タスクコーパス real-v1（5 領域 × 日英 × 3 入力長、全 30 課題）
  track-d   HTTP streaming closed-loop サービング計測（同時 1/4/8/16、agentic / prefill / decode / all）
  render    トラック別 JSON を C -> B -> A -> D の順で Markdown レポートへ整形
```

共通オプション（サブコマンドの前後に配置可能）:

- `--lock-file PATH`: 実行全体に `flock` の排他ロックを取得する
- `--output PATH`: 結果の保存先（省略時は標準出力）
- `--dry-run` / `--list`: 実測せずに実行計画または課題一覧を JSON で表示する

```bash
# 実行計画と課題一覧の確認
python3 tools/bench/shelf_bench_suite.py track-c --list

# Track A: 非投機 pp/tg + 投機固定チェック
ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 \
python3 tools/bench/shelf_bench_suite.py track-a \
  --lock-file /tmp/r9700.lock \
  --shelf-bench ./build/shelf-bench \
  --model-dir models/Qwen3.8-27B-FP8 \
  --tokens-file /tmp/corpus.psktok \
  --spec-endpoint http://127.0.0.1:8080/v1 \
  --model Qwen3.8-27B-FP8 \
  --spec-max-tokens 1024 \
  --output /tmp/track_a.json

# Track B: BetterBench 互換 full（20 pass/category・3 warmup）
python3 tools/bench/shelf_bench_suite.py track-b \
  --lock-file /tmp/r9700.lock \
  --endpoint http://127.0.0.1:8080/v1 \
  --model Qwen3.8-27B-FP8 \
  --conditions /tmp/conditions.json \
  --output /tmp/track_b.json

# Track C: 凍結 real-v1（全 30 課題）
python3 tools/bench/shelf_bench_suite.py track-c \
  --lock-file /tmp/r9700.lock \
  --endpoint http://127.0.0.1:8080/v1 \
  --model Qwen3.8-27B-FP8 \
  --output /tmp/track_c.json

# Track D: サービング同時計測（agentic / prefill / decode / all、外部凍結データセットは --dataset で指定）
python3 tools/bench/shelf_bench_suite.py track-d \
  --lock-file /tmp/r9700.lock \
  --endpoint http://127.0.0.1:8080/v1 \
  --model Qwen3.8-27B-FP8 \
  --concurrency 1,4,8,16 \
  --mode all \
  --prompt-tier mid_8k \
  --max-tokens 1024 \
  --output /tmp/track_d.json

# Markdown レポート生成（省略したトラックや欠測値は「未測定」と表示）
python3 tools/bench/shelf_bench_suite.py render \
  /tmp/track_a.json /tmp/track_b.json /tmp/track_c.json /tmp/track_d.json \
  --compare-b /tmp/other_track_b.json \
  --reviews /tmp/real_v1_reviews.json \
  --output /tmp/report.md
```

Track C で Qwen3.8 の追加の思考指示を外して比較する場合は `--reasoning-effort medium` を指定する。
Shelf Server の回答用予約も外す場合は `--no-answer-reserve` を追加する。
どちらも省略するとサーバーの既定値を使う。[思考方針と予算の設定](../developer/reasoning.md)

各サブコマンドの全オプションは `python3 tools/bench/shelf_bench_suite.py <サブコマンド> --help` を参照。
