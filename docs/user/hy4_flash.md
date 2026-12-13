# Hy4-flash の実行

Hy4-flash の 4 bpw EXL3-INT8 checkpoint、FP8 Engram、対応する DFly checkpoint を使用する。対象 GPU は gfx1201 の R9700 であり、`--device`（例: `--device 0` や `--device 0,1,2,3`）または `ROCR_VISIBLE_DEVICES` で使用する GPU を指定する。`--device` の番号は `ROCR_VISIBLE_DEVICES` 適用後の可視 GPU を 0 から数え、指定順にランクへ割り当てる。重複や範囲外の番号は指定できない。`shelf-server` の既定は `0` で、複数 GPU では全ランクを明示する。`shelf-compute hy4` は省略時に可視 GPU 全台を使う。複数 GPU では `--placement` が必要である。FP8 Engram はホストメモリに置くため、VRAM とは別に約 61 GiB の空きメモリが必要である。

並列フラグを省略した場合の構成と、`tools/hy4_flash/placement.py` での指定は次のとおり。容量の数値は各 GPU に合わせる。**4 bpw 本体を GPU に常駐させるには固定重みと expert だけで 64 GiB を超えるため、32 GiB の R9700 を 2 枚使っても収まらない。** 2 枚の行は配置表の解釈を示す。

| GPU 枚数 | 自動選択 | 配置表生成時の引数 |
| --- | --- | --- |
| 2 | TP=2、EP=1（所有者 0 のみ） | `--tensor-parallel 2` で容量を 1 グループ分指定 |
| 2 | TP=1、EP=2（所有者 1 を含む） | `--tensor-parallel 1` で容量を 2 グループ分指定 |
| 3 | TP=1、EP=3 | `--tensor-parallel 1 --capacity 32 32 32` |
| 4 | TP=4、EP=1（expert は物理ランク別） | `--tensor-parallel 4 --capacity 32 32 32 32` |

4 枚で EP=4 や EP=2 × TP=2 を使う場合は構成を明示し、対応する配置表を渡す。`shelf-compute hy4` で TP だけを明示すると、従来どおり GPU 枚数を TP で割った値を EP とする。`shelf-server` で並列フラグを明示した場合、省略した TP と EP はそれぞれ 1 になる。

以下は 3 台、2Mi 予約の例である。GPU UUID とパスは環境に合わせて指定する。4 台の TP=4 では上表の引数で配置表を生成し、UUID も 4 個指定する。`--work` を省くと expert の選択頻度は均等と仮定する。

```bash
python3 tools/hy4_flash/placement.py /path/to/model --draft /path/to/dfly \
  --capacity 32 32 32 --tokens 2097152 --output owners.json
export ROCR_VISIBLE_DEVICES=GPU-UUID0,GPU-UUID1,GPU-UUID2
build/shelf-compute hy4 inspect --model-dir /path/to/model --engram-dir /path/to/engram \
  --dfly-dir /path/to/dfly --placement owners.json
build/shelf-compute hy4 reserve --model-dir /path/to/model --engram-dir /path/to/engram \
  --dfly-dir /path/to/dfly --placement owners.json --max-seq-len 2097152
```

予約に必要な容量が不足する場合はエラーで停止する。予約長を 1Mi に変更する場合は、配置表も `--tokens 1048576` で再生成する。静的容量と前提は[調査記録](../research/20261119/hy4_r9700_capacity.md)を参照。

## Prefill のチャンク長

EP や TP で長い入力を処理する場合、compute では `--chunk 2048` または `--chunk 4096`、server では `--prefill-chunk 2048` または `--prefill-chunk 4096` を指定できる。Hy4 server の既定値は 1024 で、指定できる範囲は 1〜4096 である。チャンク長だけを変更する場合は同じ配置表を使える。TP 時のチャンク上限は 4096 行である。

長文の Indexer を従来の scalar 演算と照合する場合は `SHELF_HY4_INDEX_WMMA=0` を指定する。

## HIP Graph の切り替え

`SHELF_HIP_GRAPH=ON` のビルドで TP=1（EP=1〜4）、TP=2（EP=1〜2）、または TP=4（EP=1）の push 転送を使用し、すべての GPU 間で peer access が有効な場合、バッチ decode と verify に HIP Graph を使用する。物理 GPU 間の TP では各 rank の Graph 内で同期する。比較用に collective 境界で分割する場合は `SHELF_HY4_CONT_GRAPH=0` を指定する。DFly2 は `--dfly-drafts`（または環境変数 `SHELF_HY4_DFLY_DRAFTS`）で 1 ラウンドあたりの候補数 `K` を `2, 3, 4, 5` から指定でき、既定は `4` である。バッチの上限は TP=1 で 32 スロット、TP>1 で 16 スロットである。`--dfly-adaptive`（または `SHELF_HY4_DFLY_ADAPTIVE=1`、既定オフ）を指定すると、各要求が直近に受理した候補数の移動平均と稼働スロット数に応じて、その要求の K を動的に切り替える。17 スロット以上では上限は 4 になる。同じバッチに異なる K が混在しても、Target は各要求の候補をまとめて検証する。K が均一なラウンドは HIP Graph、混在するラウンドは eager で実行する。初回のバッチ形状では Graph を作成し、同じ形状と対応するコンテキスト長では再利用する。Target は `SHELF_HY4_GRAPH=0`、DFly2 は `SHELF_HY4_DRAFT_GRAPH=0` で個別に eager 実行へ切り替えられる。

`placement.py` は共有 expert を所有する TP ランクに重みを計上し、MLA の分割方向に従って trellis とスケールの容量を求める。TP=2 の各 EP グループでは使用量が大きい方のランクを使う。`peak_estimate` は Graph 用の 256 MiB を含む。実行時は、重み、KV、作業域の予約後にこの余裕を確保できる場合に Graph を有効にする。余裕不足、capture 失敗、EP のプロファイル取得時は eager 実行を使用する。DFly2 は単一行のドラフトに 3-bit の粗射影を使える。TP=1 と語彙分割を使う TP=2 で既定有効、分散 TP=4 では `SHELF_HY4_DFLY_HEAD_SCREEN=1` で有効になる。分散モードでは要求した KV 容量が優先される。複数行のドラフトと Target の出力は 6-bit で計算する。`SHELF_HY4_DFLY_SINGLE_GPU=1` を指定すると DFly2 全体を rank 0 単一 GPU の単独 HIP Graph として TP 集団通信なしで実行できる。Target 側の `lm_head` 語彙分割（既定有効、`SHELF_HY4_LM_HEAD_TP=0` で無効化）は維持される。

## EP=2 × TP=2 の例

4 台を 2 つの EP group と 2 つの TP lane で使う。配置表の値は expert の所有 EP group になる。配置表は TP 分割後の 1 lane 分の容量で生成する。

```bash
python3 tools/hy4_flash/placement.py /path/to/model --draft /path/to/dfly \
  --capacity 34 34 --workspace 1 1 --tensor-parallel 2 \
  --tokens 2097152 --output owners.json
export ROCR_VISIBLE_DEVICES=GPU-UUID0,GPU-UUID1,GPU-UUID2,GPU-UUID3
build/shelf-compute hy4 inspect --model-dir /path/to/model --engram-dir /path/to/engram \
  --dfly-dir /path/to/dfly --placement owners.json \
  --expert-parallel 2 --tensor-parallel 2
build/shelf-compute hy4 reserve --model-dir /path/to/model --engram-dir /path/to/engram \
  --dfly-dir /path/to/dfly --placement owners.json \
  --expert-parallel 2 --tensor-parallel 2 --max-seq-len 2097152
```

`generate` の予約長上限は 1Mi である。生成する場合は `--max-seq-len 1048576` を指定する。

```bash
build/shelf-compute hy4 generate --model-dir /path/to/model --engram-dir /path/to/engram \
  --dfly-dir /path/to/dfly --placement owners.json \
  --expert-parallel 2 --tensor-parallel 2 --max-seq-len 1048576 \
  --input-ids-file prompt.ids --max-new-tokens 256 --chunk 1024 --temperature 0
```

TP の all-reduce により加算順が変わるため、EP のみの構成と出力は数値比較で確認する。

## EP=1 × TP=4 の例

R9700 × 4 で Attention / Layer 0 MLP / LM head / DFly2 を 4 分割し、各層の `shared_experts` を 1 枚に配置する。routed expert は配置表に従って 4 枚に分散する（`attn_tp=4, moe_ep=4`）。配置表は `--tensor-parallel 4` を指定して生成する。

```bash
python3 tools/hy4_flash/placement.py /path/to/model --draft /path/to/dfly \
  --capacity 32 32 32 32 --tensor-parallel 4 \
  --tokens 32768 --max-concurrent-requests 16 --output owners-tp4.json
export ROCR_VISIBLE_DEVICES=GPU-UUID0,GPU-UUID1,GPU-UUID2,GPU-UUID3
build/shelf-compute hy4 generate --model-dir /path/to/model --engram-dir /path/to/engram \
  --dfly-dir /path/to/dfly --placement owners-tp4.json \
  --expert-parallel 1 --tensor-parallel 4 --max-seq-len 32768 --batch-size 4 \
  --input-ids-file prompt.ids --max-new-tokens 128 --chunk 1024 --temperature 0
```

`generate` は Engram の行を先読みする。無効化する場合は `SHELF_HY4_ENGRAM_PREFETCH=0` を指定する。GPU への重み転送後、生成前に Engram の 4 表を読み込むには `SHELF_HY4_ENGRAM_POPULATE=1` を指定する。複数台の R9700 による実機の長時間運用は未検証である。

## Engram の起動時読み込み

server は既定で GPU への重み転送後に Engram の 4 表を populate してから ready になる。起動ログの `engram_populate layer=… pages=… total=…` で、各表の常駐ページ数を確認できる。4 表すべてで `pages` と `total` が一致すれば、計測時点で全ページが常駐している。固定は既定では行わず、読み込み済みページもメモリ圧迫時に退避され得る。キャッシュ状態により全表の読み込み・固定には測定例で約 58〜242 秒かかり、固定しない populate も時間を要する。server の起動待ち時間には GPU 重み転送も加わる。

全表を RAM に固定するには、約 60.2 GiB にページ境界の余裕を加えた memlock の soft 上限と、OS や他の処理に必要な RAM を確保し、server 起動前に `SHELF_HY4_ENGRAM_MLOCK=1` を設定する。例えば十分な hard 上限が設定済みの場合、`ulimit -l` は KiB 単位で指定できる。

```bash
ulimit -l 75497472
export SHELF_HY4_ENGRAM_MLOCK=1
```

上限不足や固定失敗は起動エラーとなる。64 GB 級のホストでは全表を固定する容量を確保できないため、`SHELF_HY4_ENGRAM_MLOCK` を設定せず、`SHELF_HY4_ENGRAM_POPULATE=0` を指定すると遅延 mmap で読み込む。初回 request は遅くなる場合がある。populate を無効にした状態で mlock を要求することはできない。SSD から直接読み出す専用モードは未実装であり、今後の課題である。

## バッチ生成と Continuous Batching

`shelf-server --max-concurrent-requests N` は TP=1（EP=1〜4）で 1〜32 件、TP=2（EP=1〜2）または TP=4（EP=1）で 1〜16 件を同時に保持する。既定値は 4 件である。compute を直接起動する場合は `shelf-compute hy4 serve --max-concurrent-requests N` を使う。こちらの既定値は 1 件である。`--max-seq-len` は各リクエストの最大長を表す。DSA 12 層の KV と圧縮 index は 256 token 単位の共有ページプールから動的に割り当てられ、SWA 30 層のみ固定長のリングバッファをスロットごとに保持する。

共有 KV ページプールの総容量を明示する場合は `--kv-pool-tokens N`（または環境変数 `SHELF_HY4_KV_POOL_TOKENS`）を指定する。未指定時は残余 VRAM から自動算出する。空きページが不足すると、未使用の Prefix Cache エントリを LRU 順に解放し、それでも不足する場合は新規リクエストを `waiting` 状態に留めて Admission Control を行う。

長文 prefill 中の他リクエストの停止を防ぐため、既定（`--prefill-decode-interval 1`、または環境変数 `SHELF_HY4_PREFILL_DECODE_INTERVAL`）では prefill 1 チャンク完了ごとに decode 可能なアクティブスロットの 1 ステップを優先割り込み実行する。`0` を指定すると従来の prefill 連続実行へ戻る。

配置試算と実行には同じ最大長とスロット数を指定する。

`placement.py` は複数スロットで `--balance-experts` を既定にする。容量と安全余裕を守りながら、共有 expert を実行する rank 0 の routed expert 数を、他の同型 GPU の約 9 割にする。4 台では rank 0 の目安が 23.1% となる。`--no-balance-experts` は各 rank の合計使用量を均等側へ寄せる。単一スロットではこちらが既定である。

`--dfly-dir` を指定すると、複数スロットでも DFly2 の候補をまとめて生成・検証する。`--dfly-drafts`（`2, 3, 4, 5`、既定 `4`）および環境変数 `SHELF_HY4_DFLY_DRAFTS` は単一スロット・バッチ双方に適用される（範囲外は起動エラー）。`--dfly-adaptive`（または `SHELF_HY4_DFLY_ADAPTIVE=1`）を有効にすると、初期値 `--dfly-drafts` から開始し、直近の受理長 EMA とアクティブバッチサイズに基づきヒステリシス付きで `K` を動的調整する。受理が少ない要求は通常の AR decode に移り、16 ステップごとに候補 2 個で再試行する。AR と投機が混在するバッチではその時点で再試行する。`SHELF_HY4_DFLY_ADAPTIVE_AR_MIN=1..32` で同時要求数を指定すると、その件数以上の間は常に AR を使う。`SHELF_HY4_BATCH_DFLY=0` で複数スロットの投機を無効にできる。Target Graph と DFly2 Graph の切り替えは上記の「HIP Graph の切り替え」を参照する。

### R9700 を 3 台または 4 台使った照合

使用する R9700 の UUID を `ROCR_VISIBLE_DEVICES` に指定する。次の例では `BODY`、`ENGRAM`、`DFLY` を各 checkpoint のパス、`IDS` を入力 ID ファイルのパスとする。容量は 3 台なら `32 32 32`、4 台なら `32 32 32 32` とする。2Mi の単一スロット予約は冒頭の `reserve` で検証する。バッチの照合には別の配置表を作成する。

```bash
capacity=(32 32 32)
python3 tools/hy4_flash/placement.py "$BODY" --draft "$DFLY" --capacity "${capacity[@]}" \
  --tokens 4096 --max-concurrent-requests 16 --output owners-batch.json
common=(--model-dir "$BODY" --engram-dir "$ENGRAM" --dfly-dir "$DFLY" --placement owners-batch.json)
for transport in push peer host; do
  export SHELF_HY4_EP_TRANSPORT=$transport
  for draft in 0 1; do
    for batch in 1 2 4 8 16; do
      SHELF_HY4_BATCH_DFLY=$draft build/shelf-compute hy4 generate "${common[@]}" \
        --max-seq-len 4096 --input-ids-file "$IDS" --max-new-tokens 32 --temperature 0 --batch-size "$batch"
    done
  done
done
python3 tests/server/test_hy4_continuous_batching.py "${common[@]}"
devices=$(seq -s, 0 $((${#capacity[@]} - 1)))
build/shelf-server "${common[@]}" --device "$devices" --expert-parallel "${#capacity[@]}" \
  --max-seq-len 4096 --max-concurrent-requests 16
```

各スロットの `GENERATED_IDS[i]` を同じ転送方式の B=1 の `GENERATED_IDS` と比較する。異なるプロンプトを一括生成するには `--batch-input-files a.ids,b.ids` を、個別の生成上限を指定するには `--batch-max-new-tokens 16,32` を使う。サーバーの検証スクリプトは JSONL 経由で同時投入、待機、個別キャンセル、スロット再利用を検査する。

## 単一 R9700 での CPU 併用 MoE（`--moe-cpu`）

単一の R9700（`EP=1, TP=1`）では `--placement` を用意せずに `--moe-cpu` と `--moe-host-experts N` で routed expert の一部をホストメモリへ退避し、AVX2 対応 CPU と GPU を併用できる（全層の expert ビット幅が一様な EXL3-INT8 モデルのみ対応）。

```bash
ROCR_VISIBLE_DEVICES=GPU-UUID0 build/shelf-compute hy4 generate \
  --model-dir /path/to/model --engram-dir /path/to/engram \
  --moe-cpu --moe-host-experts 352 --max-seq-len 4096 --chunk 2048 \
  --input-ids-file prompt.ids --max-new-tokens 64 --temperature 0

ROCR_VISIBLE_DEVICES=GPU-UUID0 build/shelf-compute hy4 serve \
  --model-dir /path/to/model --engram-dir /path/to/engram \
  --moe-cpu --moe-host-experts 352 --max-seq-len 4096 --chunk 2048

build/shelf-server --model-dir /path/to/model --engram-dir /path/to/engram \
  --moe-cpu --moe-host-experts 352 --max-seq-len 4096 --prefill-chunk 2048
```

- **手動指定と自動配置**: `--moe-host-experts` は `1〜511` の範囲で指定できる。`--moe-cpu` のみを指定し `--moe-host-experts` を省略すると、`SHELF_MOE_CPU_RESERVE_MIB`（既定 `4096` MiB）の空き VRAM を残せるように層あたりホスト側 expert 数を自動計算する。
- **ホストメモリ・GTT・ファイル記述子の上限**: Hy4 4bpw モデルではコールド expert 1 個あたり 41 層合計で約 139 MiB の pinned/mapped（GTT）ホストメモリを使用する。32 GiB VRAM の R9700 でホスト RAM 128 GiB・GTT 約 55 GiB 構成を使う場合は `--moe-host-experts 352` 前後（VRAM 側 160 / ホスト側 352、GTT 約 47.8 GiB）を推奨する。`host_experts > 0` 時の server は既定で Engram を遅延 mmap する。`SHELF_HY4_ENGRAM_MLOCK=1` を明示すると、起動時に全表を読み込んで固定する。シャードを mmap した直後にファイル記述子を閉じるため、同時に必要な記述子数はシャード数に比例しない。
- **関連環境変数**: `SHELF_MOE_CPU_THREADS`、`SHELF_MOE_CPU_GPU_SHARE`、`SHELF_MOE_CPU_GPU_MIN_ROWS`、`SHELF_MOE_CPU_RESERVE_MIB`、`SHELF_MOE_CPU_PROFILE` は [環境変数](env_vars.md) を参照。
