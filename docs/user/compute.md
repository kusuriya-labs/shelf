# shelf-compute

単一request推論アプリ。greedy / temperature / top-k / top-p / min-p / presence_penalty デコード。BF16 modelと量子化model
（`shelf_quantization.json` による自動検出）の両方に対応。

通常の単発実行と `--serve-stdio` は、C++ 側の単一既定解決器（Single Source of Truth）により推奨構成を自動で選択する。`--kv-cache-dtype` の既定は `auto` で、RotG4 対応の Qwen（`head_dim=256`）では `rotg4:k4v4`（`--kv-tier-dir` 併用時も同じ）、`Hy4-flash` では `octave`、`Mistral 5` では `rotg4:k4v4:s16`（非対応の設定では `bf16`）、その他（`PLaMo 3`・`Hy-MT3`・`head_dim!=256` 等）では `bf16` を選ぶ。`--mtp` / `--no-mtp` の既定も `auto`（3 値: `Auto` / `ForceOn` / `ForceOff`）であり、競合する投機指定（`--dflash2-model-dir` / `--ngram` 単独 / `--ngram-cache` / `--dump-logits` / `--pipeline-parallel > 1` 等）がなくチェックポイントに有効な内蔵 MTP 重みが含まれる場合に自動で有効化し、重みがない場合はエラーにせず通常生成（AR）へフォールバックする。`--mtp`・`--mtp-dir`・`--mtp-drafts N (N >= 1)` は強制有効（重み欠落時は明確なエラー）、`--no-mtp` または `--mtp-drafts 0` は MTP のみを無効にする。`--ngram-cache` は N-gram 単独で使い、`--mtp` や `--dflash2-model-dir` と併用するとエラーとなる。`--max-seq-len` の既定も `auto` で、モデルの上限と 131,072 の小さい方（`PLaMo 3` は 2048、`Mistral 5` は最大 4096）を目標とし、KV 容量が足りない場合に自動縮小する。単発生成では入力と生成指定の合計が確定した上限を超えるとエラーになる。数値を明示した場合は縮小しない。無損失 BF16 KV かつ AR 単独で実行したい場合は `--kv-cache-dtype bf16 --no-mtp` を明示する。標準入出力で接続するクライアントは `pong.capabilities` から解決済みの `max_seq_len`・`kv_cache_dtype`・`mtp_enabled`・`mtp_drafts`・`spec_mode`・`kv_tier` 等を取得できる。並列フラグ（`--tensor-parallel` / `--expert-parallel` / `--pipeline-parallel` / `--backbone-tp`）を省略して複数 GPU（例: `--device 0,1`、`--device 0,1,2,3`）を指定した場合は、モデルと量子化方式に合う並列構成（`Qwen3.8-Flash-Next` EXL3 2 GPU は `EP=2 + BB-TP=2`、`Hy4-flash` 4 GPU は `TP=4, EP=1`）を自動選択し、stderr へ `AUTO_PARALLEL:` を出力する。詳細は [multi-gpu.md](multi-gpu.md) を参照。

PLaMo 3 Translate（**実験的対応**）0.8B / 2B / 8B の BF16 checkpoint は単一 GPU の `shelf-compute` で利用できる。
2B の EXL3-INT8（mul24）checkpoint も `--model-dir` に指定できる。
embedding と norm は非量子化、lm_head は BF16 または mul24 を受け付ける。
量子化モデルにも配布 tokenizer などのファイルが必要。検査用 CRC を持つ重みは `--verify-weights 1` で検証できる。
`--max-seq-len` の上限は `window_size`、`max_position_embeddings`、2048 の最小値である。局所 attention の窓内では全層を causal
attention として実行し、局所 RoPE と全域 YaRN を層ごとに切り替える。
TP、pipeline parallel、MTP、DFlash2、2048 token 超の長文は未対応。
2B の teacher-forced 比較では CPU BF16 参照との top-1 に不一致がある。
入力 ID の作り方と測定結果は [PLaMo 3 開発メモ](../developer/plamo3.md) を参照。

## Mistral 5 のテキスト生成

NemoChonk-Nano-95B-A7B-Preview の配布形式（MXFP4 のエキスパートと BF16 の重み）を直接読み込む。`params.json` と `consolidated.safetensors` またはそのインデックスと全シャードを同じディレクトリに置く。入力ファイルには Tekken v15 で符号化したトークン ID を空白区切りで記録する。必要な BOS（1）も入力に含める。

```bash
build/shelf-compute mistral5 --model-dir /path/to/model --device 0,1 \
    --input-ids-file input_ids.txt --new-tokens 32 --kv-cache-dtype auto
```

`--device` に重複のない 1、2、4 個の番号を指定すると、その台数でテンソル並列を行う。95B の重みは 32 GiB の GPU 1 台には収まらない。入力と生成の合計は `--max-seq-len`（既定は自動で最大 4096、明示指定は最大 8,388,608）以内にする。`--kv-cache-dtype` は `auto`・`fp8`・`bf16`・`rotg4`（`rotg4:k4v4` / `rotg4:k5v4`、先頭 16 トークンは常に保護され、末尾の `:s16` は省略できる）を指定できる。`auto` は DSA が有効で `dsa.fp8_kv_cache=true` かつ `head_dim=256` のとき、主層に `rotg4:k4v4:s16` を選ぶ。それ以外では `bf16` を使う。

`--mtp-kv-cache-dtype` は MTP 層の KV 形式を `auto`・`fp8`・`bf16`・`rotg4[:k4v4|k5v4][:s16]` から選択し、`auto` では主層が `rotg4` のときに自動で `fp8`、主層が `bf16` のときは `bf16`、主層が `fp8` のときは MTP の DSA 設定に従う。主層を FP8、MTP を BF16 に固定するには `--kv-cache-dtype fp8 --mtp-kv-cache-dtype bf16` を指定する。`rotg4` や `bf16` の切り替えは MQA KV のみに適用され、DSA の索引 K（128D）はモデル設定（FP8）を維持する。単発実行の既定は貪欲生成で、EOS（2）または生成上限で止まる。`--dump-logits` は最後の生成に使った FP32 ロジットを書き出す。全オプションは `build/shelf-compute mistral5 --help` で確認できる。

`--max-seq-len` はリクエストごとの上限で、複数のリクエストは空き VRAM に合わせて確保したページを共有する。`stats` の `kv.capacity_tokens` で合計容量を確認できる。Mistral 5 で `--arena-gib` を正の値に固定した場合はページを自動削減せず、全スロット分の見積もりが指定容量を超えると起動前にエラーを返す。モデルの学習範囲を超える設定での出力品質は保証されない。`pong.capabilities` の `kv_cache_dtype` と `mtp_kv_cache_dtype` は確保済みの形式を返す。MTP 未ロード時は `disabled` と表示する。形式の変更には再起動が必要で、`reconfigure` では下書き数と動的制御のみ変更できる。

画像重みを含むモデルで `mistral5 serve --vision` を指定すると、`generate` の `mm_payload_path` に [サーバー](server.md)が作成した SHLFMM01 ファイルを渡せる。`ready` と `pong` の `capabilities.vision_supported` が有効な場合に限る。入力 ID のうち `[IMG]`（10）の全位置に対応する BF16 埋め込みが必要で、区切りの 12 と 13 は置換しない。ファイルは要求完了まで保持する。画像付き要求はプレフィックスの検索と保存を行わない。単発実行と `forward_logits` はテキスト専用。

`mistral5 serve` は同じプロセスに続けて送った入力の先頭が一致すると、16 トークン単位で保存した状態を再利用する。既定は `--prefix-cache 1`。無効にするには `--prefix-cache 0` を指定する。`--prefix-cache-save-interval` は 0〜65536 の 16 の倍数（既定 4096）で、0 では入力末尾のページ境界だけに保存する。`--prefix-cache-max-entries` は 1〜65535（既定 128）。ホストメモリの上限は [環境変数](env_vars.md#mistral-5)で変更できる。

`done` は要求ごとに、`stats` は生成要求の累計で、再利用したトークン数 `prefix_cache_hit_tokens`、新たに処理した数 `prefix_cache_miss_tokens`、ヒットした要求数 `prefix_cache_hits` を返す。`stats` の `prefix_cache_entries`、`prefix_cache_bytes`、`prefix_cache_evictions` は保持件数、ホスト側の計上量、退避した件数を示す。`kv.used_pages` には待機中のキャッシュも含み、そのうち実行中の要求が参照していないページ数を `kv.cached_pages` で確認できる。`reconfigure` は状態と累計を消去する。単発実行では再利用しない。

[EXL3-INT8 変換済みの重み](quantize.md)も同じコマンドで読み込める。`--dcp auto` は 2 台または 4 台で KV と DSA 索引のページを分配する。`--dcp off` で各 GPU に全ページを置く。複数 GPU での HIP Graph は起動時に P2P の疎通を確認できた場合に使う。ホスト経由に切り替わると、標準入出力の `stats` で `p2p_enabled` が `false` になる。HIP Graph を無効にする場合は `SHELF_MISTRAL5_GRAPH=off` を指定する。

`--max-batch-rows N` で入力を一度に処理する行数の上限を指定する。既定は 1024。作業領域を節約するには、同時要求数以上の範囲で小さくする。上限とトークンごとの選択エキスパート数の積は 65,535 以下にする。`--mk auto|on|off` はデコード中の演算の融合を制御する。`auto` は既定で有効で、対応する形状だけに適用する。入力処理の WMMA や長文の注意計算は独立して選ぶ。[環境変数](env_vars.md#mistral-5) で個別に切り替えられる。

内蔵 MTP を利用できる場合、`shelf-compute mistral5` と `shelf-compute mistral5 serve` は既定（`auto`）で最大 3 個のトークンを先読みする。`--no-mtp` または `--mtp-drafts 0` で無効化し、`--mtp` で強制有効（重み欠落時はエラー）、`--mtp-drafts 1..3` で上限を指定する。省略時は `SHELF_MISTRAL5_MTP_DRAFTS` とモデルの深さに従う。`--dyn-k off` で受理率や候補の差に応じた個数調整を止める。ロジットを保存する単発実行では先読みを使わない。JSON 応答の `mtp_stats` は検証ラウンドの統計で、`dyn_k_histogram` は計画した下書き数 0〜3 の順に回数を示し、`pos_drafted`・`pos_accepted`・`pos_accept_rate` は先読み位置 1〜3 ごとの下書き数・受理数・受理率を示す。`emitted_tokens` は先頭の生成トークンを除き、EOS で出力を切り詰める前の検証結果を数える。

標準入出力で複数の要求を処理するときは `shelf-compute mistral5 serve --model-dir /path/to/model --device 0,1 --max-concurrent-requests 8` のように起動する。同時要求数は 1〜16、既定は 1。各行の `generate` に異なる `request_id`（非負整数または空でない文字列）を指定し、取り消すときは同じ ID を `cancel` に渡す。完了前に ID を再利用しない。ページの空きが足りない要求は先着順で待機する。`stats` の `kv.used_pages`、`queued_requests`、`graph_fallbacks` で使用状況を確認できる。

`--presence-penalty P` は単発実行とサーブ時の既定値を指定する（−2〜2、既定 0）。`generate` では `presence_penalty` で上書きできる。プロンプトを除く生成済みの各 ID のロジットから、出現回数にかかわらず P を 1 回だけ引く。

`--spec-verify-budget N` は 1 ステップの検証行予算を指定する（0〜8192）。既定の 0 は従来の Dyn-K と作業領域の上限に従う。正の値では要求ごとに 1 行を確保し、残りを `--spec-budget-policy auto|concentrate|balanced` に従って下書きに配る。要求数が予算以上なら下書きは 0 個で、各要求の 1 行は維持する。予算は `--dyn-k off` でも有効である。`ready` と `pong` の `capabilities` に `spec_verify_budget` と `spec_budget_policy` を返す。

`generate` の `reasoning_budget_tokens` は思考トークン数の上限で、0 は無制限。上限の次の位置から終了列を挿入する。`reasoning_soft_close_tokens` は末尾を 35 にした最大 64 個の ID で、省略時は 35 のみ。`post_thinking` には `temperature`、`top_p`、`min_p`、`top_k`、`presence_penalty` のうち変更する項目を指定する。思考開始と終了の ID は 34 と 35 である。

文法を使う場合は `grammar=true` と最初の `bitmask` を渡す。許可する ID に対応するビットを 1 にしたリトルエンディアンの 32 ビット列を Base64 にする。語彙数 131072 では変換前に 16384 バイト、262144 では 32768 バイトになる。`grammar_after_reasoning=true` なら思考を閉じた後から制約する。`token` の `need_mask=true` ごとに同じ `request_id` の `op=mask` と次の `bitmask` を送る。全ビットが 0 のマスクは拒否する。文法を使う場合は `ignore_eos=true` を指定できない。スキーマからのマスク生成には [shelf-server](server.md) を使える。

MTP と Dyn-K は起動時に指定する。Dyn-K 有効時に同時にデコードする要求が 2 件以上になると、下書きは最大 2 個に固定する。設定した上限と残りの生成長が優先される。要求ごとの `mtp_drafts` と `dyn_k` は指定できない。

実行中と待機中の要求がともに 0 件のときは、重みを再読み込みせずに `{"op":"reconfigure","id":"r1","mtp_drafts":2,"dyn_k":false}` で設定を切り替えられる。`"type":"reconfigure"` も使える。`mtp_drafts`（整数 0〜3）と `dyn_k`（真偽値または `"auto"`、`"on"`、`"off"`）の少なくとも一方を指定する。省略した設定は維持される。成功時は MTP 統計をリセットして `reconfigured` を返す。処理中や待機中の要求がある場合、不正な値を指定した場合、MTP 重みを読み込まずに起動して MTP または Dyn-K を有効にしようとした場合は、設定を変更せずに `error` を返す。

## Inkling-2-Mini テキスト実行（実験的）

ROCm から見えるデバイス 0 が `gfx1201` の環境で、`inkling2_loop` チェックポイントと入力トークン ID ファイルを指定する。

```bash
build/shelf-compute inkling2 /path/to/checkpoint input_ids.txt 4 ARENA_MIB
```

`ARENA_MIB` には重みと推論状態を収める GPU メモリ容量を MiB 単位の整数で指定する。greedy で最大 `NEW_TOKENS` 個を生成し、`config.json` の EOS を生成した時点で打ち切る。出力の `GENERATED_IDS` には EOS も含む。入力 ID は配布の tokenizer と chat template で作成する。1 シーケンス・BF16 KV の経路で、`--serve-stdio`、prefix cache、複数 GPU、Vision、および DSpark には対応しない。測定方法は [shelf-bench](bench.md#inkling-2-mini) を参照。

## Qwen3.8-Flash-Next / Hy4-flash の CPU 併用

単一の R9700 で 3bit または 4bit の EXL3-INT8（mul24）を使う場合は、`--moe-cpu` でホスト側のエキスパートを AVX2・FMA・F16C 対応の CPU に割り当てられる。既定で 64 スレッドのプールを作り、decode 規模の層では 32 スレッドを使う。prefill ではルート数の多いホスト側エキスパートを GPU が、残りを CPU が並行して計算するので、チャンク長は大きいほど重みの読み直しが減る（Qwen3.8-Flash-Next は 4096 トークンまで、Hy4-flash は 1024 行タイル単位で 1 回の prefill を CPU 経路で処理する）。Qwen3.8-Flash-Next では PLE 表を、Hy4-flash では Engram ディレクトリを使用する。PLE 表はトークンごとにランダムに読まれるため、HDD 上の配置では decode が大きく遅れる。NVMe などランダム読み出しの速い場所に置く。

```bash
ROCR_VISIBLE_DEVICES=GPU-0 build/shelf-compute \
    --model-dir /path/to/Flash-Next-4bpw-with-Ngram4 \
    --moe-cpu --input-ids-file prompt.ids --max-new-tokens 32

ROCR_VISIBLE_DEVICES=GPU-0 build/shelf-compute hy4 generate \
    --model-dir /path/to/Hy4-flash-4bpw --engram-dir /path/to/engram \
    --moe-cpu --moe-host-experts 352 --max-seq-len 4096 --chunk 2048 \
    --input-ids-file prompt.ids --max-new-tokens 32
```

ホストに置く個数は層ごとに同じである。`--moe-host-experts` を省略すると、共有層のロード後に実行用の VRAM を既定で 4096 MiB 確保できるよう個数を決める。長いコンテキストや同時要求数に応じて `SHELF_MOE_CPU_RESERVE_MIB` を増やせる。512 エキスパートの手動配置は Qwen3.8-Flash-Next では 2〜510、Hy4-flash では 1〜511 の範囲で指定する。例えば `--moe-host-experts 320` は 192 個を VRAM に残す。Hy4-flash の単一 GPU 構成（`--expert-parallel 1 --tensor-parallel 1`）では `--moe-cpu` または `--moe-host-experts` 指定時に `--placement` を省略できる。ロード時の `CPU_MOE hot=… cold=…` で各層の配置を確認できる。Hy4-flash 固有の詳細は [Hy4-flash の実行](hy4_flash.md)、スレッド数と計測設定は [環境変数](env_vars.md) を参照。

## EXL3-INT8 prefill

gfx1201 の EXL3-INT8（mul24）は、256 行以上の 4・5・6 bit prefill を既定（`SHELF_EXL3_PREFILL_MODE=rb32`）で次の融合経路で計算する。

- **プロデューサ融合（A3）**: Residual Add + RMSNorm（最大 3 平面同時）・SwiGLU・GDN norm/gate・Full Attention `sigmoid * mul` を、入力 Hadamard 回転および INT8 量子化（128 要素ブロック単位のスケール `Sa`）と 1 起動に融合する。
- **融合 GEMM（`8a8_rb32_gemmd`）**: オンデマンド重みデコード＋128 要素ブロック INT8 スケール直接適用＋出力 H128 回転・`svh` スケール・BF16 書き出しを単一カーネルで実行し、従来の `rowprepare`・`recon_x4`・`flagged gemm`・`rotate_out_i32`・`reset_slots` の分離起動を省く。
- **chunked GDN prefill**: Qwen3.5 / 3.8 系の GDN 層では、`max_request_rows >= 2` の lossy 経路において chunk サイズ 64 の並列 `prep` と逐次 `scan` の 2 カーネルへ分割して実行する（`SHELF_GDN_PREFILL_CHUNKED=0` で従来の v32 経路へ戻せる）。

均一の 5・6 ビット重みだけを行単位スケール経路に戻すには `SHELF_EXL3_PREFILL_MODE=rb32_4bpw` を指定する。`SHELF_EXL3_PREFILL_MODE=super64_gemmd` または `legacy` で従来の `super64` / `rowscale` + `recon_super64` + `flagged` 経路へ切り替えられる。出力が BF16 でない場合と PLaMo 3 は専用・int32 出力経路を使う。decode と verify は 256 行未満として融合 decode 経路を使う。

prefill の chunk 境界や prefix cache の有無、chunked GDN での浮動小数点丸め順の差によって、同じ入力の greedy 出力が bit 単位で変わる場合がある。BF16 比の品質と測定条件は [EXL3-INT8 prefill の品質](../perf/exl3-int8-prefill-quality.md) および [統合検証記録](../research/20261202/prefill_ab_merged_verify.md)、関連する環境変数の一覧は [env_vars.md](env_vars.md#3-exl3-int8mul24経路制御) を参照。

## options

<!-- cli:compute -->
| option | 説明 |
| --- | --- |
| `--model-dir PATH` | BF16 or quantized model directory (auto-detected via shelf_quantization.json) (required) |
| `--input-ids-file PATH` | whitespace separated or PSKLDTOK binary prompt token ids |
| `--max-new-tokens N` | max tokens to generate (default 32) |
| `--max-seq-len N\|auto` | max sequence length or auto (default auto: sizes up to 131072 within model/VRAM limits; PLaMo 3: 2048) |
| `--arena-gib N\|auto\|-N` | arena GiB: N - 0.3 (N > 0.3); -N = total VRAM minus (N + 0.3); auto = free VRAM minus 1.125 GiB (default auto) |
| `--page-tokens N` | paged KV page size in tokens (default 16) |
| `--max-concurrent-requests N` | max in-flight requests (default 4) |
| `--max-num-batched-tokens N` | token budget per scheduled step; also sets the executor row bucket (default 2048) |
| `--prefill-chunk N` | prompt tokens per prefill step; also caps the row bucket (default 512; serve caps max-num-batched-tokens when given) |
| `--prefill-decode-interval N` | prefill が N 回連続したら decode を優先する（既定 1、0 で無効） |
| `--ple-prefetch 0\|1` | prefetch the next PLE rows during prefill (default 1) |
| `--ple-prefault 0\|1` | prefault mmap PLE table on load when RAM allows (default 1) |
| `--device N\|N,M` | distinct GPU indices (default 0); without parallel flags, select TP or EP for supported multi-GPU models |
| `--resolve-parallel` | print TP, EP and backbone TP as JSON and exit before GPU initialization |
| `--tensor-parallel N` | tensor parallel degree 1 \| 2 \| 4 (default 1 outside auto mode) Flash-Next EXL3 TP=2/4: automatic 128-element expert sharding (EP=1) |
| `--expert-parallel N` | expert parallel degree 1 \| 2 \| 4 (default 1 outside auto mode, alias --ep) |
| `--backbone-tp N` | backbone TP degree within EP stage 0 \| 1 \| 2 (default 0 = auto) |
| `--pipeline-parallel N` | pipeline-parallel stage count (default 1) |
| `--kv-cache-dtype TYPE` | auto \| bf16 \| fp8 \| rotg4[:k4v4\|k5v4][:s16] (default auto: rotg4:k4v4 on supported models, bf16 otherwise) |
| `--rope-factor MODE` | auto \| 1 \| 2 \| 4; static YaRN rope factor (default auto = model config: native unless the checkpoint requests yarn) |
| `--decode-backend TYPE` | hip (default) |
| `--verify-weights 0\|1` | verify quantized payload CRC32 on load (default 0) |
| `--dump-logits PATH` | append per-step sampled logits rows (raw f32) to PATH row k aligns with GENERATED_IDS[k] (prefill row first) |
| `--hidden-taps LIST` | comma separated layer ids (max 8) for intermediate hidden capture; dump to SHELF_DEBUG_HIDDEN_FILE |
| `--tensor-parallel-combine-f32 0\|1` | keep row-parallel combine output in f32 (default 0 = bf16 round as today; tp only) |
| `--tp-transport NAME` | tensor parallel transport selection |
| `--temperature F` | sampling temperature (default 0 = greedy) |
| `--top-p F` | nucleus sampling threshold in (0, 1] (default 1) |
| `--min-p F` | min-p threshold in [0, 1] (default 0 = disabled) |
| `--presence-penalty F` | presence penalty in [-2, 2] (default 0 = disabled) |
| `--top-k N` | keep the N highest logits (default 0 = disabled) |
| `--seed N` | sampling seed (default 0) |
| `--post-thinking-temperature F` | temperature override after thinking close token (opt-in) |
| `--post-thinking-top-p F` | top-p override after thinking close token (opt-in) |
| `--post-thinking-min-p F` | min-p override after thinking close token (opt-in) |
| `--post-thinking-presence-penalty F` | presence penalty override after thinking close token (opt-in) |
| `--post-thinking-top-k N` | top-k override after thinking close token (opt-in) |
| `--post-thinking-close-token ID` | thinking close token ID for post-thinking override (default auto from tokenizer.json) |
| `--post-thinking-open-token ID` | thinking open token ID for post-thinking override (default auto from tokenizer.json) |
| `--moe-cpu` | use AVX2 cold experts (single GPU, EXL3) |
| `--moe-host-experts N` | routed experts per layer kept in host memory (default 0) |
| `--moe-cache-swap-budget N` | expert cache swap budget (default 96) |
| `--moe-cache-min-gain N` | minimum frequency gain to swap (default 150) |
| `--moe-cache-rebalance-steps N` | rebalance interval in steps (default 4) |
| `--moe-cache-rebalance-routes N` | rebalance interval in routes (0 = auto) |
| `--moe-cache-decay N` | halve expert frequency at this count (default 4096) |
| `--moe-cache-log-interval N` | expert cache hit-rate log interval (default 64) |
| `--moe-cache-oracle 0\|1` | log cache oracle decisions (default 0) |
| `--ple-hot-cache-gib N` | pinned host block cache for PLE; 0 = full resident (default 0) |
| `--lm-head-int8 0\|1` | quantize the BF16 lm head to INT8 W32 on load (default 1) |
| `--pcie-frac F` | share of PCIe the runtime may use (default 0.25) |
| `--pcie-gbps F` | assumed PCIe bandwidth in GB/s (default 25) |
| `--dflash2-model-dir PATH` | DFlash2 draft model directory; enables speculative decoding (greedy / stochastic) |
| `--dflash2-tree-budget N\|auto` | 木検証の行数（既定は 0 で chain を使用） auto は生成中の要求が投機中の 1 件だけなら 10 行、それ以外は 8 行 |
| `--dflash2-tree-extra B` | enable experimental tree verification (B=0,1,2,4) |
| `--dflash2-drafts N` | speculative draft tokens per round (default 7) |
| `--dflash2-adaptive` | 要求ごとの DFlash2 受理率と並列度コストに応じてドラフト数を調整する（既定 ON） |
| `--no-dflash2-adaptive` | DFlash2 の動的ドラフト数調整を無効化し固定幅で実行する |
| `--dflash2-prefill-rows N` | drafter prefill rows (default from the model) |
| `--dflash2-radix-topn N` | reserved for compatibility (no effect) |
| `--dflash2-max-sessions N` | requests that may speculate at once (serve; default min(--max-concurrent-requests, 8)); the rest decode without speculation |
| `--dflash2-stats 0\|1` | print speculative decode statistics (default 1) |
| `--mtp` | force-enable the checkpoint's MTP block as the drafter (default auto: enabled when checkpoint has embedded MTP weights and no competing drafter) |
| `--no-mtp` | disable MTP drafting even when embedded MTP weights exist |
| `--mtp-dir PATH` | load the qwen35moe MTP tensors from this checkpoint (implies --mtp on one device) |
| `--mtp-window N` | draft attention window in tokens (0 = full context) |
| `--mtp-sink N` | attention-sink tokens kept before the window |
| `--mtp-drafts N` | speculative draft tokens per round (0 disables MTP; 1..31 forces MTP; default auto: 2 for Qwen4 1-layer MTP with 1-GPU c=1 GPU-MCU K=4+Dyn-K, 7 otherwise) |
| `--mtp-stats 0\|1` | print MTP speculative decode statistics (default 1) |
| `--spec-verify-budget N` | total speculative verify row budget per step limiting sum(1 + K_i) <= N across active sessions (default 0 = auto) |
| `--spec-budget-policy MODE` | speculative verify budget allocation policy: auto \| concentrate \| balanced (default auto) |
| `--ngram-cache` | use standalone online n-gram drafting without MTP or DFlash2 |
| `--ngram` | enable online n-gram / suffix speculative decoding (standalone verify when no drafter, or hybrid prompt copy with --dflash2-model-dir / --mtp; auto-enabled with --mtp on single GPU unless --no-ngram is set) |
| `--no-ngram` | disable online n-gram hybrid speculation |
| `--vision` | enable native GPU vision encoder (opt-in; also SHELF_VISION=1) |
| `--no-vision` | disable native GPU vision encoder (overrides --vision / SHELF_VISION) |
| `--ngram-drafts N` | maximum n-gram draft tokens per round (default 15; standalone supports 3, 7, or 15 with HIP Graph verify) |
| `--ngram-min-match N` | minimum suffix match length (0 = auto: 4 greedy, 6 stochastic; default 0) |
| `--ngram-max-match N` | maximum suffix match length (default 32) |
| `--ngram-stats 0\|1` | print online n-gram statistics (default 1) |
| `--prefix-cache 0\|1` | enable prefix cache (default 1) |
| `--working-set-reserve-gib N` | arena headroom kept free for the working set (executor workspace allocated after the memory plan; 0 = size it from the row bucket, default 0) |
| `--prefix-cache-checkpoints MODE` | stored prefix checkpoints in host memory: auto \| 1..65535 (default auto) |
| `--prefix-cache-strategy MODE` | radix \| slot (default radix) |
| `--prefix-cache-policy MODE` | geometric \| keep-all \| tip-only (default geometric) |
| `--prefix-cache-save-interval N` | periodic checkpoint spacing in tokens; 0 = disable periodic checkpoints (default 4096) |
| `--kv-tier-dir PATH` | optional L2/L3 kv-tier NVMe cache directory (default disabled) |
| `--kv-tier-l2-mib N` | kv-tier L2 host RAM capacity in MiB (default 1024) |
| `--kv-tier-l3-mib N` | kv-tier L3 NVMe capacity in MiB (default 8192) |
| `--kv-vram-tokens N` | cap RotG4 VRAM KV tokens and offload older pages to Host L2 (default 0 = full VRAM) |
| `--kv-vram-sink-tokens N` | leading sink tokens kept resident in VRAM when L2 offload is active (default 512) |
| `--kv-l2-cache-mb MODE` | persistent far VRAM 8-way LRU cache for L2 Host KV: auto \| 0 \| N (default auto) |
| `--loop-adapter PATH` | retrofitted looped Qwen adapter safetensors or directory |
| `--loop-depth T` | recurrent middle-layer loop passes T >= 1 (default 2 with adapter) |
| `--loop-gate MODE` | LoopCD-Hidden gate: think \| always \| off (default think) |
| `--loop-cd-alpha F` | LoopCD-Hidden extrapolation alpha (< 0 = auto 0.15 for T >= 3) |
| `--ja-langmix-guard` | enable `post-</think>` Japanese mixed-script guard (default off) |
| `--logit-bias-file PATH` | optional token logit bias file (text `id:bias` or JSON object, <= -100 bans) |
| `--serve-stdio` | serve JSON Lines generation requests on stdin/stdout |
| `--help` | show this help |
<!-- /cli:compute -->

`--dump-logits` は生成 ID ごとに全語彙の FP32 を 1 行保存する。`LOGITS_STEP_ROWS` は各区間で書いた行数で、prefill の途中は 0、最初の生成 ID に対応する行は prefill 完了時に記録する。


`--prefill-decode-interval N` は連続する prefill chunk が `N` 回に達した時点で、
decode 待ちの request があれば prefill を中断して decode ステップを優先する。
既定は `1` で、`0` を指定すると割り込みを無効化して従来の prefill 連続実行に戻る。decode を実行すると連続回数は 0 に戻る。切り替えはスケジューラのバッチ境界で行い、実行中のカーネルを中断しない。DFlash2 や MTP の初回セッション準備は、1要求の prefill 完了を1回として数える。

`--arena-gib auto` は起動時の空き VRAM から 1.125 GiB（1152 MiB）を引いた容量を arena に使う。
`--arena-gib N`（N > 0.3）は arena 外の消費を見込んで N - 0.3 GiB を使う。
`--arena-gib -N` は VRAM の総容量から N + 0.3 GiB を引いた容量を使う。
KV の物理容量は個別に指定できない。model weight、`--working-set-reserve-gib`、
DFlash2 の drafter（weight と session pool 等の runtime 領域）、または MTP の drafter
（専用 KV pool、executor、GDN speculative history）、prefix cache の capture slot を確保した後に
残る arena の領域をすべて KV に割り当てる。

prefix cache の VRAM は rolling capture 用の slot だけで、その数は
`--max-concurrent-requests`（slot 方式は 0）で決まる。checkpoint 本体は
pinned host memory に置くため arena を使わない。`--prefix-cache-checkpoints auto`（既定）では、
モデルの 1 checkpoint あたりのホスト RAM サイズ、`--max-concurrent-requests`、`--max-seq-len`、
保持ポリシー（`--prefix-cache-policy`、既定 `geometric`）から必要枠数を算出し、
利用可能ホスト RAM の 12.5% を目安に自動決定する。最低目標の 8 枠を確保する場合も 16 GiB と空き容量から求めた上限を守る。明示数値 `1..65535` はこの自動調整の対象外となる。
KV を増やすには `--arena-gib` を増やすか、`--working-set-reserve-gib` を減らす。
prefix cache は KV を予約しない（active KV pool の page を共有する）。
既定は `0`（auto）で、executor が plan 後に確保する量を row bucket から推定して予約する。
実測値を大きくすれば KV、小さくすれば KV が増える。auto の推定と実測は起動 log の
`MEMORY_PLAN auto: working set reserve` と `MEMORY_PLAN executor footprint` で比較できる。
起動時には固定 / auto のどちらでも次の memory plan を stderr へ出す。
`auto` で `required` が `available` を超える場合は workspace を縮小し、
それでも足りなければ明示エラーで終了する。

```text
MEMORY_PLAN mode=auto
  target weights    xx.xx GiB
  draft weights     xx.xx GiB
  drafter runtime   xx.xx GiB
  runtime workspace xx.xx GiB
  KV budget         xx.xx GiB (NNNN tokens)
  prefix cache      xx.xx GiB (state xx.xx GiB + capture xx.xx GiB)
  ------------------------------
  required          xx.xx GiB
  available         xx.xx GiB
  arena capacity    xx.xx GiB
  left              xx.xx GiB
```

`target weights` は実際に arena へ load した後の使用量、`draft weights` は
`--dflash2-model-dir` の safetensors サイズ、`drafter runtime` は drafter の
scratch と session pool の領域（DFlash2 は `--max-concurrent-requests` 分、MTP は
専用 KV pool・executor・GDN speculative history）、`runtime workspace` は
`--working-set-reserve-gib` の予約量である。`KV budget` は arena 残量から導出した
physical KV capacity、`prefix cache` は capture slot の実サイズである
（checkpoint 本体は pinned host memory に置くため arena を使わない）。`prefix cache` は
`state`（checkpoint store）と `capture`（executor が capture slot 用に持つ state）の
内訳付きで出る。
`left` は prefix cache の確保後に測定した arena の未使用容量である。
テンソル並列では rank ごとに同じ表を `MEMORY_PLAN mode=auto tp=N rank=R` の見出しで
出す。`target weights` はその rank が private weight（target の embed / lm_head など）を
load した場合はそれを含むため、`KV budget` が rank 間で異なることがある。

`--arena-gib N` を明示した場合は arena 容量を N - 0.3 GiB に固定する（measurement の
再現用）。

`--max-num-batched-tokens N`（既定 2048）は 1 scheduled step で扱う token 数で、
executor の row bucket も決める。prefill は chunk 分割で進むため、prompt が N を
超えても生成は止まらない。N を小さくすると program workspace（executor の arena 確保の
大半）が減って KV が増え、大きくすると prefill の step 数が減る代わりに arena を
多く使う。grouped expert checkpoint（MoE）では 1 step の group 行数が token 数から決まる上限
（experts 256・top_k 8 で、`token 数 × 8` slot を expert ごとに 16 行 tile へ切った厳密最大値）に
増える。**MoE の `--max-num-batched-tokens` の上限は 4096**（group 36608 行）で、それを超える
chunk は allowlist の geometry 外なので実行時点で
`unsupported: grouped-row dispatch has no correctness path` を返し、誤った値で生成を続けることはない。
prefill throughput の実測は chunk 2048 が最良で（`shelf-bench pp --prompt-tokens 8192` の
chunk 1024 / 2048 / 4096 で 3662 / 3807 / 3631 tok/s）、上限を上げる理由にはならない（経緯は
`docs/research/20261104/moe_group_row_elementwise_envelope.md`）。実測（27B FP8 / TP2 / requests 4 / drafter 込み / `--max-seq-len 262144`）:

| `--max-num-batched-tokens` | rank の executor 実測 | 結果 |
| --- | --- | --- |
| 8192（`--max-seq-len` に連動していた旧動作） | 1.84 GiB | KV 上限 207,695 tokens で起動失敗 |
| 2048（既定） | 0.61 GiB | `SHELF_SERVE_READY` |


`--model-dir` は必須。`--input-ids-file` なしでは既定prompt
（`248041, 77091`）を使用。

`--model-dir` には BF16 model dir、Shelf 量子化 model dir
（`shelf_quantization.json` で自動検出）、および HF 由来の
real-quantized fp8 model dir（`quantization_config` の `quant_method: fp8` から
自動検出）のいずれも指定できる。

> **BF16 (plain safetensors) checkpoint について**: 生成結果が参照実装と一致することを
> 実測で確認済みです（`Qwen3.5-9B` の greedy 12 token が HF transformers の出力と全一致）。
> GDN 層の数値は required test `test_qwen35_gdn_gate_reference` が合成 checkpoint の
> f64 参照で固定しています。実モデルの f64 oracle fixture は `Qwen3.8-27B-FP8` の分が
> commit 済みです。

### decode backend

`--decode-backend` の既定値は `hip` で、現時点で受理する値は `hip` のみである。
gfx1201 の HIP kernel で decode を実行する既定構成である。選択結果は
`DECODE_BACKEND=hip` として stdout に出力する
（`--serve-stdio` の JSON Lines protocol には混ぜない）。

### MTP speculative decoding

`--mtp` を指定すると、checkpoint の MTP block（`mtp.*`）を drafter として使う
speculative decode 経路に入る。DFlash2 とは排他的で、`--dflash2-model-dir` と
同時に指定できない。単発生成では単一 request、`--serve-stdio` では複数 request を
同時に保持し、active な request の verify をまとめて実行する。

```bash
./build/shelf-compute \
  --model-dir models/Qwen3.8-27B-FP8 \
  --mtp --mtp-drafts 4 \
  --max-new-tokens 32 --max-seq-len 512 --device 0
```

dense checkpoint を TP=2 で動かす場合:

```bash
./build/shelf-compute \
  --model-dir models/Qwen3.8-27B-exl3 \
  --mtp --mtp-drafts 4 \
  --max-new-tokens 32 --max-seq-len 128 \
  --device 0,1 --tensor-parallel 2 \
  --prefix-cache 0 --arena-gib 30
```

制約:

- `--mtp-drafts N` はニューラルドラフト数の上限を設定する。サーブ時は検証行予算を要求間で配分する。実効予算が 0 なら同時要求数にかかわらず指定の上限を使う。単一要求の [Dyn-K](env_vars.md)、生成残数、ページ境界によって実際の検証幅は短くなることがある。
- Flash-Next の 4 ランク非同期サーブで RotG4 を使うと、既定では 64 行の検証予算を要求間で配分し、同時 33 件から通常の自己回帰生成（AR）に切り替える。正の `--spec-verify-budget` を指定するとその行予算が優先される。
- `--mtp` と `--no-mtp` は後に指定した方を使う。`--ngram` と `--no-ngram` は排他的である。
- checkpoint に MTP block（`mtp.*`）が必要。無い checkpoint で `--mtp` を指定すると起動時に失敗する。
- dense checkpoint は `--tensor-parallel 2` に対応する。qwen4exp は TP / EP に対応し、
  EP は routed expert の expert ID、TP は backbone と各 expert の matrix 軸を分割する。
  EXL3 INT8 の routed expert は local の N / K が 128 の倍数でなければならず、
  `moe_intermediate_size / (128 * tp_size)` が整数でない TP は起動時に `unsupported`
  になる。qwen4exp の単発生成と `--serve-stdio` はどちらも、各 rank が分割した
  MTP block と target の語彙射影を使って候補を選ぶ。
- `--pipeline-parallel 2`、`--dump-logits` は未対応。
- `--serve-stdio` は複数 request を同時に保持する。dense など QSA / PLE を持たない
  target は 1 round の verify を 4 request / 32 行ずつの chunk に分けて融合実行する。
  qwen4exp は MTP draft を深さ単位でまとめ、既定では複数の候補を一度に検証する。`--max-concurrent-requests` で request 数を制限する。
- partial accept は GDN の compact log replay で復元する。target の再 forward は行わない。
- prefix cache は MTP 経路でも使う。target の state に加えて MTP drafter の KV ring と
  hidden / position を保存・復元する。`done` の `restored_tokens` が復元した token 数である。
  定期保存が有効なら、最初の保存可能なチャンク末端と、前回の保存から
  `--prefix-cache-save-interval` 以上進んだチャンク末端で保存する。
  分岐点やサーバーから受けた共通部分の保存ヒントも [保存候補](../developer/prefix_cache.md) になる。
- `--mtp --serve-stdio` でも、prefill / decode 中は 3 秒ごとに `prefill_tok_s` /
  `decode_tok_s` を出し、done 時に prefill / TTFT / decode の総括を stderr に出す。
  serve の終了時には `MTP_BATCH ... chunks=... max_active=...` を出す。
- Qwen4Exp で各候補を通常の 1 行 decode で検証するには `SHELF_MTP_FUSED_VERIFY=0` を指定する。
  融合 verify では、候補のスコアが近いと通常生成と選択する ID が異なる場合がある。実測値は
  [../perf/current.md](../perf/current.md)、
  経緯は [../research/20261121/mtp_multi_request_verify.md](../research/20261121/mtp_multi_request_verify.md)。
- qwen35moe の単一 GPU 実行では、EXL3 本体に MTP がない場合に
  `--mtp --mtp-dir <同じモデルのBF16原本>` でドラフターの重みを指定できる。
- qwen35moe の greedy MTP / DFlash2 は `K+1` 行を 1 回の verify forward で確認し、
  GDN は 1 行 decode と同じ FP32 計算を使うため、生成列は非投機 greedy と一致する。
  `SHELF_MOE_SERIAL_VERIFY=1` で 1 行ずつの直列 verify に戻せる
  （[env_vars.md](env_vars.md)）。

詳細な round 契約は [../developer/mtp.md](../developer/mtp.md) を参照。

#### GPU-MCU による MTP の実験

単一 GPU の Qwen4-35B-A3B で `--mtp` を有効にし、`--mtp-drafts` を未指定（自動）または `2`〜`4` に指定すると、
統一環境変数 `SHELF_MCU`（既定 `auto`）により GPU-MCU が自動選択される。
`SHELF_MCU=auto` では、対象 GPU が `gfx1201` かつ Linux DRM（`/sys/class/drm` の PCI BDF 厳密照合、`*-Writeback-*` 除外）で画面出力なし（ヘッドレス）と確認できた場合に既定で有効（`SHELF_MCU_MTP=2`・`SHELF_MCU_BATCH_DECODE=1`・`SHELF_MCU_BATCH_MTP=1`・`SHELF_MCU_SHARED_WGP=1` 相当）になる。
画面出力ありまたは判定不能の GPU では安全側で無効化し、起動時に stderr へ 1 回案内を出力する。
画面出力あり GPU で試す場合は `SHELF_MCU=1` を明示指定する（永続カーネルによりデスクトップ応答に影響し得る旨の警告を 1 回出力する）。
全 GPU-MCU 機能を無効にするには `SHELF_MCU=0`、MTP だけ検証専用や無効に切り替えるには `SHELF_MCU_MTP=1` / `SHELF_MCU_MTP=0` のように個別変数を明示する（個別変数は `SHELF_MCU` より優先される）。
対応する EXL3 出力層と 3 ビットの HeadScreen を使う単発生成、または
`--serve-stdio` と `shelf-server` の単一要求が対象になる。
`--mtp-drafts` 未指定の自動実行では、単一要求（`c=1`）で既定で `K=4`（`M==5` 高速 Verify）+ Dyn-K（`th1=1.0`・`th3=3.0`）が有効になり、同時実行（`c>=2`）では自動的に固定 `K=2` へバイパスされる。`--mtp-drafts N` の明示指定または `SHELF_MCU_MTP_DYN_K=0`（別名 `SHELF_MTP_DYN_K=0`）で固定幅の検証へ戻せる（`SHELF_MCU_MTP_DYN_K=1` で明示 `K` に対しても強制有効化可能）。貪欲生成と対応する確率サンプリングで使える。
自律ループのドラフトには 1 ビットの近似を用いる。候補や検証幅が変わるため、
数値が近い候補では選択するトークンが変わる場合がある。

`--mtp-stats 1` の `MTP_MCU_AUTO_ROUNDS` は自律ループの回数、
`MTP_MCU_VERIFY_ROUNDS` は検証だけを MCU に委ねた回数を示す。
残りが 3 トークン未満のときは自律ループを使用しない。ロジットバイアス、
言語混在ガード、複数 GPU、直列検証では通常の MTP を使う。
貪欲生成で `--presence-penalty` を指定した場合は、検証時に全語彙から選ぶ。

単発の `SHELF_MCU_MTP=2` で `--no-ngram` とドラフト数 2〜4 を指定すると、
`SHELF_MCU_DRY_MULTIPLIER=0.8` で反復を抑えられる。
`SHELF_MCU_JSON_DFA_TOKENIZER` に同じモデルの ByteLevel 形式の `tokenizer.json` を指定すると、
値を文字列、数値、真偽値、null に限定した平坦な JSON オブジェクトを生成する。
配列、入れ子、JSON Schema には対応しない。出力上限までにオブジェクトを閉じられない場合は
エラーになる。これらの制約と温度付き生成、言語混在ガード、ロジットバイアス、
思考終了後の設定変更との併用はできない。
先頭と MCU で検証できない行はホストで選び、`MTP_HOST_SAMPLING_STEPS` にその回数を出す。
JSON では生成上限内に閉じられる候補だけを許す。

サーバーでは事前充填の待ち行列が空で、単一要求（`c=1`）のときに使用する。
`SHELF_MCU_MTP=2` の自律ループは貪欲生成に加えて、温度付きサンプリング（`temperature > 0`、`top_p`、`top_k`、`min_p`）、`presence_penalty`、`SHELF_MCU_DRY_*` による DRY ペナルティに対応する。
自律ループは今回生成できる残りが 12 トークン未満のときには新たに起動しない。
起動後は、残りが 3 とドラフト数 + 1 の大きい方を下回ると通常の検証に戻る。
思考中は思考予算の残りも上限とし、閉じタグを生成した時点でホストに戻って解答用の設定（例: 思考中 `presence_penalty=1.0` から解答時 `0.0` への切替）を適用する。
予算到達後に終了トークン列を挿入する間や、文法制約（xgrammar）、ロジットバイアス、言語混在ガード、`SHELF_MCU_JSON_DFA_TOKENIZER`、範囲外の DRY 設定、単一 WGP 計算量上限を超える極端なサンプリング条件（`top_k == 0` / `top_k > 128` かつ `top_p < 0.05` / `min_p > 0.5` や大規模履歴リング走査を要するペナルティ設定）では通常の MTP を使う。
`SHELF_MCU_SERVE_MTP_BURST` はホストへ制御を戻すまでの最大反復数で、既定は 8。
新しい要求の受付とキャンセルの処理は反復のまとまりごとに行う。複数要求や文法制約、
検証行の予算不足では通常の処理に戻る。`--mtp-window 4096` でドラフトのリング容量を
超えると自律ループを使わない。`--mtp-window 0` は窓を無効にするため、必要な KV 容量が増える。
自律ループ中は CPU による N-gram 候補の拡張を行わないため、反復の多い入力では遅くなる場合がある。
標準エラーの `SERVE_MCU_MTP` に自律反復数、生成数、検証のみの反復数を出力する。
その他の設定は [環境変数一覧](env_vars.md) を参照する。

### DFlash2 speculative decoding

`--dflash2-model-dir` 指定時のみ DFlash 経路に入る。未指定時は既存の
`ContinuousBatcher` 経路を変更しない。詳細は
[../developer/dflash2.md](../developer/dflash2.md) を参照。

DFlash2 のニューラル提案数は block size 8 で最大 7 個、block size 16 で最大 15 個。ターゲット側にも上限があり、`qwen4_exp` の実行経路を使うチェックポイント（Qwen4-35B-A3B の EXL3-INT8 形式を含む）では 6 個となる。起動時の `drafts capped` と `DFLASH2_DRAFTS` で実効値を確認できる。単一 GPU の線形検証ではコピーで補った候補を含めて最大 16 行を使える。
単発 CLI のチェーン検証では、`--dflash2-stats 1` で実際の提案総数を `DFLASH2_PROPOSED_DRAFTS`、受理率を `DFLASH2_ACCEPTANCE_RATE` で確認できる。提案総数にはコピーで補った候補も含み、生成末尾で候補数が減った分も反映する。
PLE 状態を持つ Qwen4-35B-A3B のターゲットではチェーン検証を使用する。DFlash2 の木検証を指定すると起動時にエラーになる。
block size が 16 のモデルでは、単発 CLI と 1 セッションの stdio で `--dflash2-prefill-rows 16` を指定すると、事前充填用に追加の 256 行枠を確保せずに済む。

DFlash2 有効時は既定で適応制御（`--dflash2-adaptive`）が ON になり、単発 CLI と stdio（対応する TP=2、TP=4 を含む）で要求ごとの継続率と並列度コストに応じて draft 数 `K` を調整する。`--dflash2-drafts` は提案数の上限を指定する。受理率による調整を止めるには `--no-dflash2-adaptive` を指定する。この場合も行予算や生成可能な残りトークン数によって幅は短くなる。
初期値は `min(4, --dflash2-drafts の解決値)`。`K = 1` を除外した `{0} ∪ [2, K_max(c)]` から期待スループット最大の幅を選択し、低受理率では動的 AR（`K = 0`）へ退避した上で定期プローブにより自動復帰する。設定値が `1` の場合は `0` と `1` から選ぶ。
並列度連動上限 `K_max(c)` は `c = 1` で設定値、`c = 2..4` で最大 `3`、`c >= 5` で最大 `2` とする。
Qwen4-35B-A3B の ROTG4 チェーン検証で Verify Megakernel を利用できる場合、stdio の自動予算は最大 64 行となる。実効予算が 64 行のとき、同時に生成する要求が 22 件以上になると通常デコード（AR）に移る。正の `--spec-verify-budget` または `--spec-budget-policy balanced|concentrate` を指定すると、この自動切り替えは行わない。単発 CLI と stdio のどちらも、明示予算はモデルとバッチの行数上限までとなる。
並列度が下がると、継続率と予算に応じて再び高い幅へ復帰できる。
単発 CLI の `DFLASH2_ADAPTIVE_SESSION` には有効な観測回数（`samples`）、受理数と試行数の指数移動平均の比から求めた継続率
（`acc_ema`）、切替回数（`switches`）、終了時点の制御器の幅（`final_k`）が出る。
同時に投機できる要求数の既定値は最大 8 件。16 件すべてを対象にする場合は `--dflash2-max-sessions 16` を指定し、同時要求数の上限も 16 以上に設定する。

併用できない option（いずれも model load 前に exit 2）:

- `--dump-logits`
- `--dflash2-drafts` が `block_size - 1` を超える

### Online N-gram / Suffix 投機的デコード

`--ngram` を指定すると、現在のリクエスト履歴（入力プロンプト + 生成済みトークン、直近最大 131,072 トークン）から最長 suffix 一致を検出し、ドラフタの重みを読み込まずに draft トークンを提案する。詳細は [../developer/online_ngram.md](../developer/online_ngram.md) を参照。

- **単独実行（`--ngram`）**: ドラフタ重みを使わず既定 `K=15`（`--ngram-drafts` 3/7/15）を上限に、一致長・複数候補の支持・前ラウンド受理数に応じて動的に提案長（3 / 7 / 15）を選択し、GDN 履歴には省メモリな `compact_log` を用いる。単一 GPU の Qwen GDN greedy では、一致長 12 未満で複数候補が分岐するとき予算 10 行の木検証を行う。複数要求では候補のない要求も同じバッチで 1 トークン進み、実行中の要求が 8 件以上になると通常のバッチ decode に切り替わって要求が減ると投機を再開する。GDN の途中状態を保存できないモデル形状では通常の decode を使う。
- **DFlash2 / MTP との併用**。単一 GPU の `--mtp` 構成では、`--no-ngram` を指定しない限り Online N-gram ハイブリッド投機が既定で有効になる。単一要求では、長い直接一致でドラフタ forward を省略して履歴から直接コピーし、短い一致や編集直後はドラフタ候補の確認・末尾連結で続きを補う（単一 GPU の線形検証では `--ngram-drafts` で候補を最大 15 個まで指定可能）。複数要求の共有 MTP ドラフタでは、2〜4 要求時に全スロットが強一致なら履歴を使い、混在時は通常の検証幅を保ち、5 要求以上では通常 MTP ドラフトを維持してバッチ性能と HIP Graph 効率を守る。`NGRAM_TAILS` は末尾への追加回数、`NGRAM_RESUMED` はそのうち編集後に再開した回数を示す。並列検証では、モデルと入力によって浮動小数点演算の順序が逐次デコードと異なり、greedy の生成列が分岐する場合がある。
- **L2 共有キャッシュ（オプトイン）**: `SHELF_NGRAM_SHARED_CACHE=1` を指定すると、同一バッチャー内のリクエスト横断で 8 トークン完全一致・後続 15 トークンを保持するホスト共有表（約 26 MiB）を利用できる（既定無効）。
- 既定の最小一致長（`--ngram-min-match 0`）は greedy 時 `4`、stochastic（`--temperature > 0`）時 `6`、最大照合長は `--ngram-max-match 32`。`--ngram-stats 1` で `NGRAM_ROUNDS` / `NGRAM_HITS` / `NGRAM_ACCEPTED_DRAFTS` / `NGRAM_MEAN_ACCEPTED` / `NGRAM_DFLASH_SKIPPED` / `NGRAM_CPU_US_PER_ROUND` に加え、`NGRAM_TREE_ROUNDS` / `NGRAM_SHARED_HITS` / `NGRAM_FIRST_SHARED_HITS` を出力する。

`--serve-stdio` と `--kv-cache-dtype fp8|rotg4[:k4v4|k5v4][:s16]` は併用できる。DFlash2 の
drafter ring は target の KV dtype と独立して BF16 のままである。serve mode では
`prefix_cache_checkpoint_position`（`0` のみ受理）と `temperature > 0` を
DFlash2 経路でも受け付ける。
stdio serving の DFlash2 verify は単一 request でも既定で lossy chunk を使い、
非投機 greedy と生成列が一致しない場合がある。serial verify への切替や
`--dflash2-adaptive` の上限上書きなど、DFlash2 関連の環境変数は
[env_vars.md](env_vars.md#5-dflash2-投機デコード) を参照。単発 decoder は serial のままである。

stdio serving の prefill 行数、環境変数、追加メモリは
[server の DFlash2 設定](server.md#dflash2-speculative-decoding)を参照。
この事前充填の設定は単発推論にも適用する。

### 日本語他言語混入抑止ガード（`--ja-langmix-guard`）

`--ja-langmix-guard` を指定すると、モデルディレクトリの `tokenizer.json` から語彙を自動分類し、`</think>` 以降の日本語自然文領域における簡体字（JIS 外漢字）・JIS 漢字のみで構成される純中国語特有語彙・ハングル・キリル文字等の他言語混入をマージンゲート付きロジット補正（Preset 1）で抑止する（既定はオフで、未指定時は専用の GPU メモリ確保・カーネル起動ともにゼロ。Hy4-flash では非対応）。

- CoT（`</think>` 到達前）およびコードブロック（```` ``` ```` / `~~~`）・インラインコード（`` ` ``）・URL・引用符（`"..."` / `“...”`）・ブロック数式（`$$...$$`）の内部は保護し、ロジットを変更しない。マルチターン会話で再度 `<think>` を検出すると `</think>` まで保護状態へ戻る。
- 語彙に `</think>` トークンを持たないモデルや `enable_thinking=false` でプロンプト側が既に閉じている場合は回答生成の最初から有効になる。一方で、語彙に `</think>` を持つ非 thinking Instruct モデルでは、プロンプト内に `</think>` が含まれない限り安全側の pre-think 扱いとなり発動しない。
- MTP / n-gram / DFlash2 検証の `K+1` 行はステップ開始前の FSM 状態を共有し、採択されたトークンでのみ FSM が進む。また SentencePiece の `ByteFallback` トークン（`<0xE4>` 等）は `Neutral` 扱いとなり、stochastic サンプリング（`--temperature > 0`）時の実効ペナルティは `delta / T` となる。
- 仕様の詳細は [../developer/sampling.md](../developer/sampling.md#post-think-日本語他言語混入抑止ガード--ja-langmix-guard) を参照。

### カスタムロジットバイアスファイル（`--logit-bias-file`）

`--logit-bias-file PATH` を指定すると、起動時にトークン ID ごとのロジットバイアス表を 1 回読み込み、全サンプリング行のサンプリング前に加算適用する（既定は未指定で、未指定時は専用の GPU メモリ確保・カーネル起動ともにゼロ。Hy4-flash では非対応）。`--ja-langmix-guard` とも併用できる。

- テキスト形式（各行 `token_id:bias` または `token_id bias`、`#` コメント・空行無視）および JSON オブジェクト形式（`{"12345": -12.0}`）に対応する。
- ID は 10 進表記とし、同じ ID が複数回現れる場合は最後の値を使う。値が `-100.0` 以下のエントリは `-INFINITY`（ハード禁止）として扱い、`NaN` / `Inf` や語彙範囲外の ID（負数または `vocab_size` 以上）を含むファイルは起動時にエラーで拒否する。
- 仕様の詳細は [../developer/sampling.md](../developer/sampling.md#カスタムロジットバイアスファイル--logit-bias-file) を参照。

### static YaRN（`--rope-factor`）

`--rope-factor auto|1|2|4` は RoPE の静的拡張倍率を選ぶ（既定 `auto`）。

- `auto` はチェックポイントの `text_config.rope_parameters.rope_type` に従う。`default` なら Native、`yarn` ならその `factor` を使う。
- `1` は Native を強制する。`2` / `4` は静的 YaRN を強制する。
- YaRN の元の長さは `rope_parameters.original_max_position_embeddings`、無ければ `text_config.max_position_embeddings`（Qwen3.8 は 262,144）。
- `--max-seq-len` の上限は `min(元の長さ * factor, 1,048,576)`。Qwen3.8 は Native 262,144 / 2x 524,288 / 4x 1,048,576。超える指定は起動時に拒否する。
- 起動時に `ROPE profile:` 行を stderr へ出し、type / factor / theta / rotary_dim / 元の長さ / attention factor / 決定元（cli か config）を表示する。
- KV 容量計画は factor と独立である。必要な最小ページ数は `--max-seq-len` だけで決まり、残りのページ数は arena の余りで決まる。
- 静的 YaRN は入力長に関係なく係数が一定であり、短文の品質にも影響しうる（Qwen 公式の注意）。長文を扱うときだけ有効化する。
- speculative decoding（`--dflash2-model-dir`）と併用できる。Drafter は target の factor を継承せず、自身の checkpoint の RoPE（通常は `default`）を使う。起動時に `DFLASH2 rope:` 行を stderr へ出す。
- 2x の全長（524,288）は `--kv-cache-dtype fp8 --tensor-parallel 2` で容量が成立する（FP8 KV の品質特性は別途評価が必要）。

### prefix cache

prefix cache は page（`--page-tokens` の既定 16 token）単位の radix tree で、共有 prefix の
paged KV は active KV pool の page を refcount 付きで共有する。save は page を登録するだけで、
restore は block table に page を map するだけで、KV のコピーも別の shadow pool も作らない。
GDN の状態や DFlash2 のリングをホストの固定メモリに保持し、RotG4 と外部ストアを併用するときは先頭の保護領域も含める。
共有 prefix への extension や multi-turn の output tail で prefill を省略する。
checkpoint は入力末尾の直前の page 境界、page 境界に一致する入力末尾、および
`--prefix-cache-save-interval` 間隔の prefill chunk 末端で作る。
entry が増えたときは LRU で evict するが、再利用された entry 1 個は pin する。
同一プロンプトの再実行も page 1 個手前の checkpoint から restore する。
DFlash2 経路でも prefix cache を使う。
`--kv-tier-dir` は単一ランクで `--prefix-cache 1` と併用する。保存先には既存のディレクトリか新規作成可能なパスを指定する。
`--kv-tier-l2-mib` と `--kv-tier-l3-mib` は保存先の指定が必要で、各容量は 1 以上 2⁴³ 未満の整数（MiB）とする。

`-DSHELF_ENABLE_KV_TIER=ON` でビルドした場合は、`--kv-tier-dir` / `--kv-tier-l2-mib` / `--kv-tier-l3-mib` を指定することで、ホットキャッシュから退避した KV ページとハイブリッド状態を L2 RAM / L3 NVMe へオフロードし、VRAM 破棄後も冷復元できる。RotG4 は先頭 16 トークンの FP16 保護領域も保存・復元する。

`SHELF_GDN_PREFIX_STATE_DTYPE` は prefix cache 作成時に読み込み、ホストに保存する GDN 再帰状態の形式を選ぶ。
既定の `fp32` は保存時の値をそのまま復元する。`int8` は保存容量と転送量を抑えるが、復元後の出力が変わる場合がある。
推論中の再帰状態は FP32 で計算し、畳み込み履歴は元の精度で保存する。
詳細は [../developer/prefix_cache.md](../developer/prefix_cache.md) を参照。

### Looped Adapter（後付け中間層ループ + LoopCD-Hidden）

Qwen3.5 / 3.8 Dense モデルおよび `Qwen3.8-Flash-Next`（`qwen4exp`, 単一 GPU 構成で TP・PP・EP はすべて 1）に対し、`--loop-adapter` で `ckpt_*.safetensors`（または対応する `ckpt_*.safetensors` / `ckpt_*.json` を含むディレクトリ、`qwen4exp` は `ckpt_final.safetensors`）を指定すると、Prelude (`[0, core_start)`) → Middle Core (`[core_start, core_end)` を `T` 回反復) → Coda (`[core_end, L)`) 構成で中間層ループを実行する。

- `--loop-adapter` 未指定時および `--loop-depth 1` 指定時は既存の単一パス lowering / HIP Graph / KV・GDN・QSA・PLE 配置を一切変更しない。
- `--loop-depth` の範囲は 1〜32。省略時はアダプタ指定ありで 2、指定なしで 1 になる。複数パスと MTP の併用には対応していない。
- `--loop-cd-alpha` は 2 以下の有限値を受け付ける。負の値を指定すると、`qwen35`（`version: 2`）では $T \ge 3$ で `0.15`・$T \le 2$ で `0.0` を、また `qwen4exp`（`version: 3` / `alesha_v3`）ではアダプタ JSON の `loop_config.loop_cd_omega`（公開 `ckpt_final.json` では `0.0`）を既定値として使う。
- 各追加ループ（$e = 0 \dots T-2$）は slot clamping（$\hat{p} = \min(e, \min(\text{max\_passes}-2, T_{\max}-2))$, $\hat{q} = \min(T-2-e, \min(\text{max\_passes}-2, T_{\max}-2))$）で展開されるため、学習時上限を超える $T$ でも動作する。
- KV キャッシュ（`BF16` / `FP8` / `ROTG4`）、GDN 状態（投機 Verify 用の `compact_log` ロールバックを含む）、および `qwen4exp` の QSA key state は Core 内のパスごとに独立した論理スロットを保持する。
- `qwen4exp`（`alesha_v3`）では、Prelude 側の PLE 注入層（`L1`）は 1 回のみ通過して追加 PLE 負荷を増やさず、4 本の HyperConnection stream に対して `mul_ref_rms` 方式の `WorkspaceEntry` と `core_exit` 方式の `CrossPassMixer`、さらに Core の追加パス全16層と Coda の先頭8層で Attention・GDN（`in_proj_z` 含む）・Shared Expert・MoE Router への rank-16 LoRA を適用する。
- `--loop-gate think`（既定）では `<think>...</think>`（閉じトークン自身を除く）内のトークンにのみ LoopCD-Hidden（`--loop-cd-alpha`）を適用し、`think` 状態の遷移は DFlash2 のツリー Verify でも親子関係に従って厳密追跡される。`always` は全トークン適用、`off` は無効化する。

```bash
./build/shelf-compute \
  --model-dir /path/to/qwen38-27b-exl3-4bpw-mul24 \
  --loop-adapter /path/to/loopedqwen-v3.1/ckpt_200.safetensors \
  --loop-depth 3 --loop-gate think \
  --dflash2-model-dir /path/to/Qwen3.8-27B-DFlash2 \
  --dflash2-drafts 7 --dflash2-tree-budget auto \
  --kv-cache-dtype rotg4:k5v4 --max-new-tokens 512 --max-seq-len 2048

# Qwen3.8-Flash-Next (qwen4exp) 単一 R9700 + --moe-host-experts 例
./build/shelf-compute \
  --model-dir /path/to/Qwen3.8-Flash-Next-4bpw \
  --loop-adapter /path/to/looped-qwen38-flash-next/ckpt_final.safetensors \
  --loop-depth 2 --moe-host-experts 384 \
  --kv-cache-dtype bf16 --max-new-tokens 512 --max-seq-len 2048
```

### tensor parallel

`--resolve-parallel` で TP、EP、バックボーンの TP を JSON で確認できる。GPU の初期化や重みのロードは行わない。GPU の可視範囲、空き容量、接続は起動時に確認する。

```bash
./build/shelf-compute --resolve-parallel --model-dir "$MODEL" --device 0,1
./build/shelf-compute hy4 serve --resolve-parallel --device 0,1,2 --placement owners.json
```

`--tensor-parallel 2` で 2 GPU の tensor parallel 実行。`--device` に rank ごとの GPU を
カンマ区切りで指定する（例 `--device 0,1`、非連続な `--device 0,2` も可）。
`--device` の既定は `0` であり、TP だけを `--tensor-parallel 2` としたときは 2 個の指定が必須である
（例 `--device 0,1`）。個数が `PP × EP × TP` と一致しない場合・重複している場合・
可視 device を超える場合は明示エラー。model weight は rank ごとに
順次 load するため load 時間は単 GPU より長い。MoE では backbone に加えて
routed expert の行列も TP 分割する。EXL3 INT8 は local の N / K が 128 の倍数で
なければならないため、checkpoint によっては TP>1 が起動時に拒否される。

`--serve-stdio` も同じ runtime の TP 経路を使う。
性能値は [../perf/current.md](../perf/current.md)、数値互換性・対応範囲の契約は
[../developer/multi-gpu.md](../developer/multi-gpu.md)
を参照。

### pipeline parallel

`--pipeline-parallel K` で model の layer を K stage に分割する。`--device` は
`pipeline_parallel * expert_parallel * tensor_parallel` 個を指定する。
GPU の並びは PP → EP → TP の順で解釈し、8 GPU で PP=2 / EP=2 / TP=2 なら
`0,1` が PP0/EP0、`2,3` が PP0/EP1、`4,5` が PP1/EP0、`6,7` が PP1/EP1 になる。
K128 一括セットを要求する量子化方式では、各 TP グループの後ろの rank に
重みを多く割り当てる設計だが、現状は未配線である。

```bash
./build/shelf-compute --model-dir /opt/zen/work/models/Qwen3.8-27B-FP8 \
  --input-ids-file /tmp/opencode/ids_1024.txt \
  --device 0,1 --tensor-parallel 1 --pipeline-parallel 2 \
  --max-seq-len 2048 --max-num-batched-tokens 2048 \
  --prefix-cache 0
```

- 先頭 stage が embedding、最終 stage が final norm と lm_head を持つ。
- stage 間の hidden は bf16 のまま pinned host 経由で直列に受け渡す。
- `--pipeline-parallel` は prefix cache、DFlash2、MTP、hidden taps、
  `--dump-logits` と併用できない。grouped expert checkpoint（Qwen3.6-35B-A3B MoE）も受理する
  （layer を stage で割り、担当外 layer の expert 平面は読まない）。
- pipeline stage 内の EP / TP 展開は実装済みである。MoE の routed expert ID は EP、
  backbone と各 routed expert の matrix は TP で分割し、TP reduce の後に EP reduce を
  行う。qwen35moe の shared expert は TP、qwen4exp の shared expert は replicated である。
  dense model は EP で分割せず、EP グループごとに同じ計算を複製する。
- decode と prefill が同じ batch に混在する実行は未対応である。
  `--max-concurrent-requests 1` で運用するか、phase ごとに batch が分かれる条件で使う。
- KV の page 数は stage 0 の auto-fit 結果を全 stage で共有する。

契約の詳細は [../developer/multi-gpu.md](../developer/multi-gpu.md)
を参照。

## serve-stdio

`--serve-stdio` はserver backendから利用されるengine modeである。modelとruntimeを
一度だけ初期化し、stdinからrequestを読んでstdoutへeventを返す。stdoutはJSON Lines
protocol専用で、`MODEL_*`・debug・load statusは出力しない（diagnosticはstderr）。
このmodeのstdoutは1行1 JSON objectである。

request:

```json
{"op":"generate","request_id":1,"input_ids":[1,2,3],"max_new_tokens":32,"temperature":0.0,"top_p":1.0,"top_k":0,"seed":0,"prefix_cache_checkpoint_position":0}
```

未知の request field は `invalid_argument` で拒否する。
整数 field は JSON の整数型・符号・対象型の範囲を検証してから変換し、範囲外・非整数は拒否する:

| field | 受理範囲 | 備考 |
| --- | --- | --- |
| `request_id` | 符号付き 64bit 整数（`INT64_MIN` 〜 `INT64_MAX`） | `generate` / `cancel` / `mask` / `draft_masks` 共通 |
| `prefix_ids_file` | 任意。ローカルの標準入出力プロトコルで使用する、符号付き 32 ビット整数列の通常ファイル | 内容を `input_ids` の前に連結する。ファイル指定時は空の `input_ids` も可。合計の長さと語彙範囲は同じ制限に従う |
| `input_ids` 各要素 | `0 <= id < vocab_size`（かつ 32bit 符号付き整数範囲内） | 空配列・非整数・語彙範囲外は `invalid_argument` |
| `max_new_tokens` | `1 <= v <= UINT32_MAX` | `input_ids.size() + max_new_tokens <= max_seq_len` も満たす必要がある |
| `top_k` | `0 <= v <= UINT32_MAX` | `0` は無効 |
| `seed` | 64bit 整数（`INT64_MIN` 〜 `UINT64_MAX`） | 負の 64bit 整数は 2 の補数で `uint64_t` へ変換する |
| `round_id`（`draft_masks`） | 符号なし 64bit 整数（`0` 〜 `UINT64_MAX`） | 不正時は `invalid_argument` |
| `valid_prefix`（`draft_masks`） | `0 <= v <= draft_count`（`UINT32_MAX` 以下） | `bitmasks` 長は `valid_prefix + 1` |

`prefix_cache_checkpoint_position` は整数 `0` のみ受理し、それ以外は
`invalid_argument` で拒否する。prefix の再利用位置は compute 側の prefix cache が
radix lookup で決め、checkpoint による指定は受け付けない。silent ignore はしない。
任意の `prefix_cache_save_hint`（非負 32bit 整数、省略時 `0`）を指定すると、Radix モード時に
その位置（`page_tokens` 切り下げ）を共通 prefix 境界ヒントとしてチェックポイント保存対象に含める。

thinking を生成途中で閉じる field は省略できる。

| field | 既定 | 意味 |
| --- | --- | --- |
| `reasoning_budget_tokens` | `0`（予算なし） | thinking に許す最大 token 数（`0 <= v <= UINT32_MAX`）。`0` のときは予算判定を行わない（ゼロオーバーヘッド）。未クローズでこの数に達すると `reasoning_soft_close_tokens` または単一の `reasoning_close_token` を注入して閉じる |
| `reasoning_open_token` | `-1` | thinking を開く単一 token ID（`-1` または `0 <= id < vocab_size`、省略可）。`post_thinking` 併用時のプロンプト末尾判定・マルチターン再突入に使用する |
| `reasoning_close_token` | `-1` | thinking を閉じる単一 token ID（`-1` または `0 <= id < vocab_size`、かつ 32bit 符号付き整数範囲内）。`reasoning_budget_tokens > 0` または `post_thinking` 指定時に必須 |
| `reasoning_soft_close_tokens` | 省略（`hard` 終了） | 予算到達時に追加 prefill なしで逐次注入するまとめフレーズ＋`reasoning_close_token` の整数配列（長さ `1..64`、末尾は `reasoning_close_token` と一致、末尾より前に `reasoning_close_token` や `reasoning_open_token` を含まない）。`reasoning_budget_tokens > 0` が必須。注入中は当該スロットの投機ドラフトを自動抑止し、末尾確定時に `post_thinking` へ遷移する（Hy4-flash では非対応） |
| `post_thinking` | 省略（無効） | `reasoning_close_token` 確定後のサンプリング上書きオブジェクト（オプトイン）。許可キーは `temperature` / `top_p` / `min_p` / `presence_penalty` / `top_k` のみ（最低 1 項目必須、省略項目と `seed` はベースから継承。Hy4-flash では非対応） |

`shelf-compute` 単体（CLI および `--serve-stdio` JSONL）における `presence_penalty` の既定値は常に `0.0`、`reasoning_budget_tokens` の既定値は常に `0` であり、低レベルベンチマークや決定論的パリティ検証の挙動は不変である。`reasoning_close_token` や `reasoning_soft_close_tokens` が不正、または `reasoning_budget_tokens` が `max_new_tokens` を超える場合は `invalid_argument` で拒否する。置換は停止条件ではなく token value の置換であり、commit 数・KV・position は変えない。contract は
[../developer/reasoning.md](../developer/reasoning.md)、
[../developer/sampling.md](../developer/sampling.md)、
[../developer/stop_conditions.md](../developer/stop_conditions.md) を参照。

event:

```json
{"event":"token","request_id":1,"token_id":1234}
{"event":"done","request_id":1,"generated_ids":[10,20,30],"finish_reason":"stop","prompt_tokens":3,"prefill_tokens":3,"restored_tokens":0,"cache_checkpoint_tokens":0}
{"event":"error","request_id":1,"code":"invalid_argument","message":"..."}
```

`token` eventは生成token順に送られ、その連結は `done.generated_ids` とexact一致する。
`finish_reason` は `stop` / `length` / `cancelled` / `error` / `none` のいずれかである。
`restored_tokens` は prefix cache から復元された token 数（復元なしなら `0`）、
`prefill_tokens` は `input - restored_tokens`、`cache_checkpoint_tokens` は常に `0` である。

ping / shutdown / clef_decide:

```json
{"op":"ping"}      -> {"event":"pong","protocol_version":1,"capabilities":{"prefix_cache":true,"systemone":true,"clef_max_questions":64,"clef_max_options":512,"clef_max_lex_tokens":8192,"clef_max_prompt_tokens":32768}}
{"op":"clef_decide","request_id":2,"input_ids":[1,2,3],"prefix_cache_save_hint":0,"questions":[{"type_id":1,"question_span":[0,1],"option_spans":[[1,2],[2,3]]}]}
                   -> {"event":"clef_done","request_id":2,"logits":[[0.12,-0.34]],"head_ms":4.5,"prompt_tokens":3,"prefill_tokens":3,"restored_tokens":0}
{"op":"shutdown"}  -> {"event":"shutdown"}
```

`capabilities.prefix_cache` は prefix cache の作成が成功したとき `true`、
無効化または作成失敗時は `false` である。
`capabilities.systemone` は `joint_head.safetensors` と `joint_head_config.json` をロードできたときのみ `true` となり、`clef_max_questions` / `clef_max_options` / `clef_max_lex_tokens` / `clef_max_prompt_tokens` を併せて返す。
`type_id` は `noul` が 0、`choice` が 1、`score` が 2。各区間は `input_ids` 内の空でない半開区間 `[begin, end)` で指定する。生成中の要求と ID が重複すると `invalid_argument`、別 ID で通常生成中に判定を要求すると `busy` を返す。
`op: "clef_decide"` は `lm_head` GEMM・サンプリングを行わず最終 `hyper_connection_mixer` 出力（`token_hidden`）から `JointSchemaHead` の質問別ロジットを返す（`systemone=false` の場合は `code: "unsupported"` エラーを返す）。
`capabilities` は map であり、将来の capability はここへ追加する。未知の key は client が
無視してよい。

single-shot modeの出力契約（`GENERATED_IDS` 等）は変更されない。

## sampling

`--temperature 0`（既定）は greedy で生成する。CLI と stdio では、`temperature`、`top_p`、`min_p` の範囲外の値や、単精度に変換すると 0 になる正の値を拒否する。各項目の範囲は [SamplingConfig](../developer/sampling.md#samplingconfig) を参照。
sampling は GPU 上で完結し、host は logits を読まない。logits の D2H も
vocab の host sort も行わない。

| 指定 | 挙動 |
| --- | --- |
| `--temperature 0` | deterministic greedy。`--top-p` / `--min-p` / `--top-k` は無視 |
| `--temperature 0.7 --top-p 1` | temperature softmax からの categorical sample |
| `--temperature 0.7 --top-p 0.9` | nucleus sampling |
| `--temperature 0.7 --min-p 0.05` | 最大確率の 5% 未満を除外 |
| `--temperature 0.7 --top-p 0.9 --min-p 0.05 --top-k 50` | 上位 50 語の質量の 90% に達するまで残し、最大確率の 5% 未満を除外 |
| `--temperature 0.7 --top-p 1 --top-k 1` | 最上位 token のみ |

`--top-k` は `0` で無効、`--min-p` は `0` で無効。`--top-k` / `--top-p` /
`--min-p` を厳しくすると rejection の試行回数が増える。

同じ prompt・同じ `--seed`・同じ sampling 設定なら `GENERATED_IDS` は一致する。
batch 構成には依存しない。

```bash
./build/shelf-compute \
  --model-dir models/Qwen3.8-27B-FP8 \
  --input-ids-file prompt_ids.txt \
  --max-new-tokens 32 \
  --temperature 0.7 --top-p 0.9 --min-p 0.05 --top-k 50 --seed 42
```

### 思考終了後のサンプリング切り替え（`--post-thinking-*`）

単発実行では `--post-thinking-temperature` / `--post-thinking-top-p` / `--post-thinking-min-p` / `--post-thinking-top-k` を指定すると、`</think>` 確定後の回答フェーズのみサンプリング設定を上書きできる（既定はオフで、未指定時は従来と完全に同一挙動）。

- 省略された項目と `--seed` はベース設定から継承する。
- `--post-thinking-close-token` / `--post-thinking-open-token` を省略した場合は `<model-dir>/tokenizer.json` から `</think>` / `<think>` を自動解決する。`</think>` が解決できないモデルでは起動前にエラーとなる。
- `--serve-stdio` モードでは CLI フラグではなく各 `generate` JSON リクエストの `post_thinking` フィールドで指定する。
- 境界契約（思考開始なしで応答が始まるケースやマルチターン再突入・投機デコード境界）は [../developer/sampling.md](../developer/sampling.md#思考終了後のサンプリング) を参照。

```bash
./build/shelf-compute \
  --model-dir models/Qwen4-35B-A3B-EXL3-INT8-4bpw \
  --input-ids-file prompt_ids.txt \
  --max-new-tokens 512 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --seed 42 \
  --post-thinking-temperature 0.6
```

## 出力契約

stdoutは `KEY=VALUE` 行。推論結果は以下:

```text
PROMPT_TOKENS=<prompt token数>
GENERATED_TOKENS=<生成token数>
KV_CACHE_DTYPE=bf16 | fp8 | rotg4...
KV_POOL_RESERVED_BYTES=<KV pool予約バイト数>
GENERATED_IDS=<id1>,<id2>,...
```

`GENERATED_IDS` が生成tokenのexact契約。

`--dump-logits` 指定時は追加で:

```text
LOGITS_VOCAB=<vocab size>
LOGITS_STEP_ROWS=<stepごとのlogits行数（カンマ区切り）>
LOGITS_TOTAL_ROWS=<合計行数>
```

logitsはraw f32、1行 = 1 token step（prefill行が先頭）。
`row k` は `GENERATED_IDS[k]` と対応。

## 例

```bash
./build/shelf-compute \
  --model-dir models/Qwen3.8-27B-FP8 \
  --input-ids-file prompt_ids.txt \
  --max-new-tokens 32 \
  --kv-cache-dtype fp8
```

### token bitmask

`generate` に `"grammar":true` と `"bitmask":"..."` を指定すると、最終
prefill の最初の sample から mask を適用する。bitmask は token ID を bit 番号とする
little-endian 32-bit word 列を base64 化した文字列で、長さは
`ceil(vocab_size / 32) * 4` byte である。sample された token event の後、次の
mask を次のように送る。

```json
{"op":"mask","request_id":1,"bitmask":"<base64>"}
```

次の mask を受け取るまでその request はスケジュールされない。他の request は
進行できる。完了、cancel 後の mask は無視される。

DFlash2 が有効な場合、制約付き request は通常 decode へ退避せず DFlash2 投機 decode で
動作する。draft 生成後に `{"event":"draft","request_id":1,"round_id":1,"draft_tokens":[...]}`
を返し、クライアントは `{"op":"draft_masks","request_id":1,"round_id":1,"valid_prefix":N,"bitmasks":[...]}`
で `valid_prefix + 1` 行分の bitmask を返す。DFlash2 経路で出力される `token` event には
`"need_mask":false` が付き、単一行 `mask` コマンドの送信は不要である。MTP 有効時は
引き続き通常 decode へフォールバックする。

R9700 の PLaMo 3 Translate BF16 の短文日→英（23 token、greedy）では、
0.8B / 2B / 8B の prefill は 24.7 / 40.9 / 109.0 ms、decode は
247.38 / 90.45 / 33.27 token/s（各 9 token）の実測例がある。
