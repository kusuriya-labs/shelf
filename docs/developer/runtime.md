# Runtime

## Execution path

```text
Qwen35TextConfig + weights
        ↓
lower_qwen35_to_primitives
        ↓
PrimitiveGraph
        ↓
build_program_set
        ↓
ProgramSet
        ↓
Executor (create_model_executor)
        ↓
program_executor (src/shelf/inference/execution/program_executor.hip)
        ↓
model_dispatch_correctness (shelf::kernel, single launcher)
```

- `lower_qwen35_to_primitives(config, weights)` は
  `Qwen35LoweredPrimitives{graph, weights[], parameters[]}` を返す。
- `build_program_set` はfree function。bucketごとに `Program` を作り
  `ProgramSet` に格納する。
- `Program` は dispatch-only（`push()`）。host resolutionとGPU launchの
  分離は `program_executor.h`（private header）の
  `HostExecutionContext` / `HostResolvedValue` で行う。
- `HostExecutionContext::external_inputs` / `external_outputs` が指す配列は
  **ctx 自身の** `external_input_storage` / `external_output_storage` が所有する。
  構築関数のローカル配列へ pointer を持たせない。
  ctx は構築関数の返却後も呼び出し側で生き続けるため、ローカル配列だと
  stack が書き換わって不正な pointer が kernel に渡る。
- device側は `DeviceProgramView`（`runtime/program/device_program.h`）を
  kernel argumentとして渡す。
- sync semantics: opごとにstaging H2D（async）→ launch →
  `hipStreamSynchronize`（pool経由でnon-synchronous opはskip）。

### Executor の stream

`Executor` は呼び出し側が渡す compute stream 上で launch する。executor 自身が所有する
host thread と追加 stream は持たない。

GPU の idle 復帰（command processor の起動）を測る口は `shelf-bench` の `--gap-keepalive` で、
app が自分の stream へ event を record する。executor 側にこの種の background activity は無い。

## Decode backend

1つの `Executor` が持つ実行経路は Host のみである。ownership は phase や
backend で分けない。

```cpp
enum class DecodeBackend { Hip = 0 };
```

- `Executor::config.backend` の既定は `DecodeBackend::Hip`。
- `--decode-backend` が受理する値は `hip` のみで、それ以外は model load 前に
  exit 2 で拒否される。

## Public API

```cpp
shelf::qwen35::create_model_executor(model, slot_pool, gdn_pool, kv_pool, arena, config)
shelf::qwen35::executor_shutdown(executor)
shelf::qwen35::submit_batch(executor, batch, stream)
shelf::qwen35::complete_batch(executor, submission, stream)
shelf::qwen35::execute_batch(executor, batch, stream)
```

## State ownership

| 要素 | 所有 | 説明 |
|---|---|---|
| `ScheduledBatch` | ContinuousBatcher / caller | 1 step分のdecode/prefill request集合（POD） |
| `ContinuousBatcher` | app | request queue / KV admission / Executor呼出。`submit` / `step` / `cancel_all` |
| `KVCapacityManager` | ContinuousBatcher | requestごとのpage reservation state |
| `KVBanker` | ContinuousBatcher | paged KVのadmission / release（pure algorithm、stateless） |
| `PagedKVPool` | `LocalRuntime` | paged KV GPU buffer（attention層 × head × page） |
| `GdnStatePool` | `LocalRuntime` | GDN linear attention state GPU buffer |
| `SequenceSlotPool` | `LocalRuntime` | sequence slot GPU buffer |
| `Executor` | `LocalRuntime` | ProgramSet / GPU scratch / submission state。RAII + 明示shutdown |
| `LocalRuntime` | `ComputeSession` / `TpRankRuntime` / `PipelineStageRuntime` | 物理 GPU ごとの device / arena / stream 借用、3 つの pool、executor、resolved memory plan。copy / move 不可 |
| `PrefixCache` | app | compute アプリが所有する radix prefix KV（active KV pool の page sharing）と GDN state / ring の shadow slot。`lookup` / `save_*` / `restore` / 明示 `shutdown` |
| `DFlash2Executor` / `DFlash2SpecBatchContext` | app | DFlash2 drafter と共有 batch scratch。serve 終了時に明示 shutdown。`ContinuousBatcher` へは非所有ポインタで bind する |
| `DFlash2ContextState` / `DFlash2SpecDecoder` | `RuntimeRequest`（`ContinuousBatcher`） | DFlash2 request の sequence state と decoder。admission で作成し `finish_request` で解放する |

`ContinuousBatcher` は `Executor` / 各poolをreference保持し、
`PrefixCache` は非所有ポインタ参照である（`set_prefix_cache` で渡し、
所有権は session に残す）。
destroy順序は session が決定的に管理する。新規 request を止め、`PrefixCache::shutdown`、
batcher、TP worker / PP stage、`LocalRuntime::shutdown`、`GpuMemoryManager::shutdown` の順で
解放する。`PrefixCache::shutdown` は必ず arena より前に実行する。

## GpuMemoryManager

`GpuMemoryManager` は physical device ごとに 1 つの `GpuArena` と 1 つの
`hipStream_t` を所有し、PP / EP / TP の実行者へ貸し出す。実行者は arena も stream も
生成も破棄もしない。

- `GpuMemoryManager::create(devices, capacity_bytes)` が全 device の arena と stream を
  まとめて生成する。`capacity_bytes == 0` は device ごとの空き VRAM から 1.125 GiB（1152 MiB）を
  引いた auto。
- `arena_for(device)` / `stream_for(device)` は所有権を移さないハンドルを返す。
- `shutdown()` は stream → arena の順で全リソースを解放し、最初の失敗を返す。
- `LocalRuntime` / `TpRankRuntime` / `TpCoordinator` / `PipelineStageRuntime` /
  `PipelineParallelCoordinator` は config で受け取った arena / stream / manager だけを使う。
  `GpuArena::create()` と `hipStreamCreate()` は `GpuMemoryManager` だけが呼ぶ。
- manager は coordinator と executor より長生きしなければならない。
  compute は全 executor / coordinator を破棄した後に `shutdown()` を呼ぶ。

## GpuArena

既定では単一の `hipMalloc` 領域を使う。`SHELF_ARENA_VMM=1` では連続した仮想アドレス範囲を予約し、割り当てに応じて物理メモリを追加する。

- `capacity()` は要求された容量、`used()` は次の割り当ての開始位置、`committed()` は確保済みの物理メモリ量を返す。
- `rewind(mark, stream)` は同じアリーナで保存した `used()` の位置に戻す。呼び出し側はそれ以降に割り当てた領域を使うオブジェクトを破棄し、新しい処理の投入を終えておく。
- 使用量を減らすときはデバイス上の先行処理を待ち、末尾領域を指定ストリーム（省略時は既定ストリーム）でゼロクリアする。完了後に使用量を更新する。VMM のマッピングと先頭のデータは保持される。

### arena budget

`Qwen35RuntimeConfig::arena_bytes == 0` は auto である。compute は起動時に
`GpuMemoryManager` を作り、manager が device ごとに `hipMemGetInfo` を 1 回呼んで
空き VRAM から 1.125 GiB（1152 MiB）を引いた値を arena の容量にする。同じ容量が PP / TP の
全 stage / rank に貸し出される（device ごとの空きが違えば容量も違う）。

追加の P2P 予約がある場合はその分も差し引く。余白を確保できない場合、追加予約がなければ空き容量の半分を使い、追加予約があればエラーを返す。

GPU-MCU のバッチ MTP では、同じ HSACO に含まれるカーネルを一つの実行イメージから解決する。キューの処理が完了するまで実行イメージを保持する。
検証用の作業領域は実行ごとに対象 executor の `execution_workspace` の位置と容量を確認して借りる。GDN の二つのバンクは実際の検証行数に合わせて確保し、容量を超えるときは常駐処理を停止してから拡張する。バッチが小さくなっても縮小しない。
初期化や GDN の拡張で HIP のメモリ不足が発生した場合は、解放の成功を確認してから通常経路に戻る。その他の HIP エラーやシンボル解決の失敗は呼び出し側に返す。

起動時 plan は stderr にだけ出す（`--serve-stdio` の stdout を汚さない）。

```text
MEMORY_PLAN mode=auto
  target weights    model load 後の arena used
  draft weights     --dflash2-model-dir の safetensors 合計
  drafter runtime   drafter の scratch + session pool slot × request 数
  runtime workspace --working-set-reserve-gib
  KV budget         arena 残量から導出した physical KV pool
  prefix cache      GDN state と ring の実サイズ（KV は KV pool を共有）
  required          target + draft + drafter runtime + workspace + KV + prefix
  available         起動時の空き VRAM（fixed では arena capacity）
  arena capacity    reserved virtual address
  left              確保完了後の arena 未使用容量
```

`draft weights` は arena からの予約であり、serve 時に drafter を load する
（single request 経路でも serve 時に load する）。
`drafter runtime` は DFlash2 の draft executor の scratch と、session pool の
slot 1 個分（context ring と spec workspace）を `--max-concurrent-requests` 倍した
値で、`dflash2_footprint.h` が単一の計算式を持つ。KV pool は arena の残りを
自動で使うため、drafter 分を先に引かないと serve 時の drafter load が
arena 超過になる。TP=2 は rank ごとに同じ計算を行い、内訳を stderr に出す。
target lm_head が shard されている TP では、`tp proposal` として `DFlash2TpProposal`
の shard buffer と peer / leader buffer も同じ reserve に含める。

```text
MEMORY_PLAN tp drafter: weights xx.xx GiB scratch xx.xx GiB spec batch xx.xx GiB session slot xx.xx GiB x N tp proposal xx.xx GiB
DFLASH2_WEIGHT_ARENA_BYTES=<bytes>
```

`MEMORY_PLAN` の `left` は prefix cache の確保後に測定した arena の未使用容量である。
`required` は表示した項目の合計であり、slot/GDN pool の arena 確保は行ごとに示さない。
executor の workspace は KV の容量を決める前に確保済みなので、予約量を重複して差し引かない。
prefix cache の capture slot に必要な GDN / QSA / PLE state は executor 生成後に確定するため、
その時点で見積もりを更新してから KV の容量を決める。

family は `ModelDefinition`（`ExecutorModelInput` と解決済み `ExecutorConfig`）を返し、
共通 `plan_executor(ModelDefinition&&, max_sequences)` がその 1 つの定義から計画を作る。
家族ごとに別のコンパイル経路を持たない。

executor が arena から確保する量は起動時に 1 行で出す。

```text
MEMORY_PLAN executor footprint: xx.xx GiB (reserve xx.xx GiB)
MEMORY_PLAN tp rank N executor footprint: xx.xx GiB (reserve xx.xx GiB)
```

内訳の支配項は program workspace（選択した row bucket の `program.workspace.total_bytes`
+ scratch + attention partials）である。単一 GPU（`ComputeSession::initialize`）・
TP（`TpRankRuntime::create`）・PP（`PipelineStageRuntime::create`）の各経路は、
`plan_executor`（host 上の graph lowering + `build_program_set` +
`build_tp_execution_schedule` + upper-bound `arena_bytes` 計算）を KV pool 確保前に
実行して実測値 `plan.arena_bytes` を得るため、auto 時の実行時見積もりにヒューリスティック
係数は入らない（KV pool 確保後に `create_executor_from_plan` で GPU / arena を割る）。

`ExecutorPlan::arena_bytes` が executor の必要容量の唯一の正本である。`plan_executor` が
同じ shape から算出し、`create_executor_from_plan` がその範囲で arena を消費する。
Single / TP / PP の各経路はこの値だけを使い、family 別の概算式で必要量を計算しない。

### Local runtime lifecycle

物理 GPU ごとの構築は `runtime/local_runtime_prepare.h` の 3 関数に集約する。

1. `compile_local_plan(ModelDefinition&&, max_sequences)` は `plan_executor` を一度だけ呼ぶ。
   prefix layout や drafter footprint を plan から読みたい経路も、compile を二度行わない。
2. `prepare_local_runtime(LocalRuntimePrepareRequest&&)` は arena snapshot と未割当 reserve を
   `plan_memory_budget` に渡し、`LocalRuntimePrepare`（compile 済み plan、budget、report）を返す。
   `required_executor_bytes` は常に `plan.arena_bytes` で置き換え、呼び出し側の概算を受け付けない。
3. `finalize_local_runtime(...)` は未作成の state pool、KV pool、executor の順に確保し、
   executor が実際に消費した bytes を返す。途中失敗では作成済み resource を解放する。

Single は GDN pool を drafter reserve の計算に先に必要とするため state pool を prepare 前に
作成する。`finalize_local_runtime` は既存 pool を再利用し、二重所有しない。
TP rank と PP stage も同じ 3 関数を使い、`TpCoordinator` / `PipelineParallelCoordinator` は
rank / stage の実行順序と通信だけを管理する。

```cpp
auto prepared = runtime::prepare_local_runtime(std::move(request));
if (!prepared.ok()) return prepared.status();
auto finalized = runtime::finalize_local_runtime(local, std::move(prepared.value()), ...);
if (!finalized.ok()) return finalized.status();
```

`executor_reserve_bytes`（`executor_footprint.h`）は MTP / DFlash2 の draft executor 予約に
だけ残る概算である。`LoadedModel::executor_reserve_bytes` は production caller がなく、
Gate 3-C で削除した。

```text
reserve = align(values_per_row × Npad × hidden × 2)
          + align(kScratchFloats × 4) + align(32 MiB)
          + 静的項 (logits {MO,V}, token_hidden ×(1+taps), sampling, batch context)

values_per_row = 44 × (hidden + intermediate / tp) / (hidden + intermediate)
```

- `Npad` は `ExecutorConfig::max_batch_rows`（executor の行容量）を row bucket へ寄せた
  行数。serve 経路では `max_batch_rows = min(--max-num-batched-tokens, 最上位 bucket)` で、
  `max_seq_len` とは独立である（prefill は chunk 分割）
- `MO` は `max(max_scheduled_output_rows, max_concurrent_requests)` を `max_batch_rows`
  で clamp した値、`R` は `max_concurrent_requests`
- 44 は TP1 の program workspace を実測した行あたり bf16 値数（実測 43.7、上ぶね）。
  program workspace の大半は `intermediate_size` に比例するため、TP では
  `intermediate / tp` で縮む。TP2 rank の実測は 22.4 値/row で、この式は 26.9 を出す
- 静的項は `create_model_executor` の確保と同一の式（`logits {MO, V}`、
  `token_hidden {Npad, H}`、target hidden taps、sampling radix、
  `create_device_batch_context` の各 buffer、scratch 32 KiB、attention partials 32 MiB）

grouped expert を持つ family の実際の必要量は `ExecutorPlan` が決める。
`TpRankModel::prefix_capture_reserve_bytes()` は prefix cache の capture slot 分の
state pool（`QsaKeyStatePool` の partial / counts、`PleConvStatePool`）を
prefix 予約にだけ加える。QSA の確定済みキー（pooled）は capture slot に持たない。
byte 数は `qsa_key_state_pool_bytes(..., QsaPoolStorage::PrefixCapture)` と
`ple_conv_state_pool_bytes()` が決め、pool の `create` と同じ関数を使う。
`test_executor_state_reserve` が arena の実消費と一致することを検証する。

executor footprint の実測内訳（TP1 / bucket 4096 / requests 4）は program workspace が
ほぼ全てである（合計 1.78 GiB のうち 1,780.66 MiB。うち max program 1,748.62 MiB）。
`logits` は 3.79 MiB、`token_hidden` + sampling で 40.24 MiB、batch context 類は 1 MiB 未満。

auto は過大評価側に置く（reserve が実測を上回れば KV がその分だけ減る）。
実測との対応は起動 log で確認する。

```text
MEMORY_PLAN auto: working set reserve 2.03 GiB (row bucket 4096)
MEMORY_PLAN executor footprint: 1.78 GiB (reserve 2.03 GiB)
MEMORY_PLAN auto tp rank 0: working set reserve 2.06 GiB (row bucket 4096)
MEMORY_PLAN tp rank 0 executor footprint: 1.16 GiB (reserve 2.06 GiB)
```
`DFLASH2_WEIGHT_ARENA_BYTES` は serve 時に drafter 重みが入った実測増分であり、
`draft weights` の見積（safetensors 合計）と対応させる。

KV の予算決定は `runtime/memory_plan.h` の純粋関数 `plan_memory_budget` が行う。
RotG4 の L2 ホストオフロードが有効（`--kv-vram-tokens` または `SHELF_KV_VRAM_TOKENS` により `host_num_pages > 0`）な場合、`PagedKVPool` は統一ページ ID 空間（`[0, vram_num_pages)` = GPU VRAM、`[vram_num_pages, total_num_pages)` = `hipHostMallocMapped | hipHostMallocPortable` の Pinned Mapped Host RAM）を構築する。先頭の保護範囲（既定 512 トークン、上限は VRAM ページ数の 4 分の 1）をアクティブな退避の対象から外しつつ、超過ページを GPU カーネル `rotg4_evict_pages_to_host_kernel` でホスト側へ無損失退避し、遠方アクセス時はオンデマンドゼロコピー読込と 8-way Set-Associative 遠方 VRAM LRU キャッシュを組み合わせる。ホストページごとの 32 ビット世代番号 `host_page_epoch`（デバイス配列 `d_host_page_epoch` を含む）を確保・退避書込・解放再利用ごとに更新し、`Executor::submit_batch` 冒頭で同期することで古い内容の参照を防ぐ。世代番号が一周すると全層のタグを消去してから世代番号を再利用する。更新と退避のページ番号はカーネル引数に値渡しする。遠方 LRU キャッシュのサイジングは純粋関数 `plan_rotg4_far_lru`（`include/shelf/inference/state/rotg4_far_lru.h`）が行い、`host_num_pages == 0` では常に無効（追加のキャッシュ確保 0 B）、`host_num_pages > 0` では既定 `auto` で `clamp_pow2(max(2048, active_seqs * 1024), 1024, 4096)` を `min(空き VRAM の 2%, 256 MiB)` でキャップし、`1024 blks/層` 未満しか収まらない場合は自動無効化する。起動時には `/proc/meminfo` の `MemAvailable` から `max(4 GiB, 10%)` の余裕を差し引いた上限に対して全ランク合計の Pinned Host KV 容量を検証し（`check_host_kv_memory_budget`、`SHELF_KV_HOST_ALLOW_OVERCOMMIT=1` で明示解除可）、起動時メモリ内訳ログには `kv l2 far-lru ...` と `KV Host L2 (pinned)` を出力し、`PagedKVPool::read_far_lru_stats()` でヒット数・ミス数・溢れフォールバック数を観測できる。L2 ホストオフロード有効時も Prefix Cache（外部 L2 RAM / L3 SSD は単一 GPU のみ）および投機デコード（MTP / DFlash2 / Online N-gram）と同時運用できる（詳細は [prefix_cache.md](prefix_cache.md) を参照）。
`MemoryPlanInputs` は snapshot 時点の `arena_capacity` / `arena_used`、compile 済みの
`required_executor_bytes`、未割当の prefix / draft / spec / transport / optional reserve、
KV geometry、明示 pages、要求 context を持つ。`MemoryBudgetDecision` は free、将来予約、
KV budget、page 数、usable pages / tokens を返す。すでに `arena_used` に含まれる領域を
再度 reserve に足さない。

トポロジ差は `MemoryTopology` の policy だけで表現する。single は明示 workspace と
compile 済み必要量の大きい方を使い、TP/PP は明示値を優先する。PP だけが
2 GiB の KV safety margin を持つ。single と PP は明示 page 数をそのまま使い、
TP だけが budget を超える page 数を拒否する。

```cpp
auto decision = shelf::runtime::plan_memory_budget(inputs, topology);
```

`MemoryBudgetDecision::reserve` は予約の内訳を項目別に持つ。`reserve.total()` は
`future_reserve_bytes` と一致し、内訳の再計算と二重計上を防ぐ。

| 項目 | 意味 |
|---|---|
| `executor` | compile 済み executor 要件、または topology policy による明示上書き |
| `prefix_state` | prefix cache の checkpoint 格納領域 |
| `prefix_capture` | capture slot 用に executor が持つ追加 state。`prefix_state` と合わせて prefix 入力になる |
| `draft_runtime` | DFlash2 の scratch / spec batch / session slot / TP proposal |
| `mtp` | `draft_runtime` のうち MTP drafter と fused verify state。表示用の内訳で再加算しない |
| `spec` | 独立した投機バッファ（N-gram history） |
| `transport` / `optional` / `safety` | 通信、coarse head 等の任意予約、topology の margin |

起動時は `MEMORY_PLAN reserve:` の 1 行でこの内訳と total を出す。TP は rank ごとに
`MEMORY_PLAN tp rank N reserve:` を出し、`workspace` / `prefix` / `draft` / `total` を
示す。住居済みの `target weights` / `draft weights` は `arena_used` に含まれ、予約へ
再加算しない。

`MEMORY_PLAN mode=...` の表は `runtime::MemoryPlanReport` と
`runtime::print_memory_plan` が唯一の実装である。Single のエンジン内型と TP の
`TpRankMemoryPlan` はこの型の別名であり、`required` / `left` / `prefix cache` の
計算式を経路ごとに持たない。

分散実行では `topology_capacity` が各 rank / stage の usable 容量を突き合わせ、共有できる
容量を最小値として返す。usable tokens が物理 pages（sink page を除く）と一致しない member は
`invalid_state` で拒否する。PP の後続 stage は stage 0 の page 数を引き継ぎ、
`check_inherited_pages` が自分の実 budget（safety margin を除く）に収まるか検証する。
TP coordinator は `usable_kv_tokens()` で全 rank が共有できる容量を公開する。

auto で `required` が `available` を超えるときは、`runtime workspace` を
KV と drafter を引いた残りへ縮小する。128 MiB を下回る場合は model load 前に
`insufficient_memory` で失敗する。prefix cache は KV を予約せず active KV pool の
page を共有するため、縮小・無効化の対象にしない。

縮小は stderr に 1 行ずつ出す。`--arena-gib N` は measurement の再現用であり、
N - 0.3 GiB を固定値として使う（auto の縮小はしない）。TP では rank ごとに同じ表を
`MEMORY_PLAN mode=auto tp=N rank=R` の見出しで出す。

```text
MEMORY_PLAN mode=auto tp=2 rank=0
  target weights    19.64 GiB
  draft weights     1.97 GiB
  drafter runtime   0.52 GiB
  runtime workspace 0.12 GiB
  KV budget         8.73 GiB (563520 tokens)
  prefix cache      0.15 GiB
  ------------------------------
  required          31.13 GiB
  available         31.78 GiB
  arena capacity    31.28 GiB
  left              0.15 GiB
```

`target weights` はその rank が private weight を load した場合はそれを含む。
`draft weights` は `--dflash2-model-dir` の safetensors 合計、`drafter runtime` は
drafter の scratch・session pool・MTP batch の予約、`runtime workspace` は
`--working-set-reserve-gib`（auto は slack を含む）、`prefix cache` は VRAM の
capture slot である。checkpoint は host memory に置かれるため arena を消費しない。
rank 間で private weight が異なるため、`KV budget` も rank ごとに違ってよい。

arena 外の host memory は、上の表とは別に 1 ブロックで出す。

```text
MEMORY_PLAN host memory tp=2
  embedding rank 0    0.52 GiB
  embedding rank 1    0.52 GiB
  PLE table           1.20 GiB
  offload experts     9.30 GiB
  prefix checkpoint   1.79 GiB
  total              13.33 GiB
```

`embedding` は rank ごとの語彙 shard を pinned host RAM に置いた量である
（tied embedding のモデルでは 0。量子化 checkpoint と BF16 checkpoint のどちらも
pinned host に置く。`qwen4_exp` も同じで、この family は tied を扱わないため常に対象）。
`PLE table` は `qwen4_exp` の ngram embedding テーブルで、
プロセス内で 1 つだけ共有するため rank ごとに重複計上しない。
`--ple-hot-cache-gib` を指定した場合は Hot ブロックキャッシュの実バイトを出し、
Cold 側の mmap 領域はここには含まれない。指定しない場合は mmap したテーブル全量の
サイズを出す。`offload experts`
は `--moe-host-experts` で VRAM から host へ移した冷たい routed expert の plane で、
rank ごとの合計を出す。`prefix checkpoint` は prefix cache が保持する
checkpoint の全 rank 分で、`MEMORY_PLAN host memory` の `total` はこれら全項目の合計である。
pipeline parallel では `MEMORY_PLAN host memory pipeline=N` の見出しで stage ごとに出す。

配置が VRAM 側の項目は `MEMORY_PLAN mode=auto` の表に含まれる。`target weights` は
weight load 直後の arena 使用量なので、offload と一緒に作られる `expert_slot_map` や
`expert_route_freq` のような GPU 上のテンソルもここに計上される。host へ移した
expert plane は arena を消費しないため `target weights` には入らず、上の
`offload experts` にのみ表示される。

`shelf-compute --serve-stdio` は ROCr の初期化前に、GPU が参照するホストメモリの
割り当て方式を設定する。ROCm 10.2 の離散 GPU では、標準構成でドライバが
常駐ホストバッファを GTT に確保する。転送元の一時登録には、転送後に登録を解除できる
KFD の経路を使う。これにより、ホストページの移動に伴う生成中のキュー退避を防ぐ。
`shelf-server` が起動する compute にも同じ設定が適用される。
起動時の上書きと容量の確認方法は [環境変数リファレンス](../user/env_vars.md) にまとめている。

## Scheduler

名前は2つに分離した。`max_num_batched_tokens` は 1 scheduled step の token 予算
（CLI は `--max-num-batched-tokens`）で、`ExecutorConfig::max_batch_rows` は executor の
行容量（`min(max_num_batched_tokens, 最上位 row bucket)` から導出）である。
旧 `max_scheduled_tokens` は両方の意味で使われていたため廃止した。

`shelf-compute --serve-stdio` の `--max-num-batched-tokens` は既定 2048、指定範囲は
16〜8192 である。単発実行ではこの値を使わず、通常は prompt 長 + 1 を最低 16 行にし、
MTP ではさらに draft 数 + 1 以上にする。DFlash2 では prompt 長と draft block の大きい方を
2048 以下に収めた行数を使う。どちらも executor の
上限は 8192 行である。行容量を増やすと executor の作業領域が増え、同じ arena を共有する
KV pool の予算が減る。
`shelf-bench pp` の既定 chunk は prompt 全体だが、prompt が 8192 を超える場合は
8192 に分割する。明示した chunk も残りの prompt 長と executor の行容量を上限とする。
pp の executor 行容量は chunk 指定ではなく prompt 長から最大 8192 行で
決まるため、chunk を小さくしても executor の予約量は小さくならない。
pp は rank 0 の `execution_workspace_bytes`、`rank0_arena_used_bytes`、
`rank0_arena_committed_bytes` と `kv_reserved_bytes` を表示する。arena の使用量には
weight や KV も含まれる。committed は arena の物理確保量であり、外部ライブラリを含む
GPU 全体のピーク使用量ではない。

`schedule_requests(span<const RuntimeRequest*>, max_num_batched_tokens,
max_scheduled_requests, page_tokens, KVBankerState*)` はfree function
（`runtime/token_budget_scheduler.h`）。token budgetとKV capacityの制約下で
`SchedulePlan`（decode / prefill requestの順序付き選択）を返す。
`SchedulePlan` は `append_decode` / `append_verify` / `append_prefill` / `finalize` で
`ScheduledBatch` を直接buildする。

region order は decode → verify → prefill で固定であり、`finalize()` が
`num_decode_requests` / `num_verify_requests` / `num_prefill_requests` を設定する。
`append_verify` は `execution_class = SPEC_VERIFY` の request を追加し、verify 行数
（`num_output_rows`）と candidate 数（`num_tokens`）を要求する。verify request が 1 つ以上
ある batch は `speculative_verify = true` になる。

`ScheduledBatch` は decode region と verify region を同時に持てる（mixed batch）。
executor は verify 行を持つ batch を `ExecutionRole::Verify` として実行し、paged
attention は verify request ごとに region を切る。

mixed batch の制約: GDN の conv spec history は mixed batch で request 相対の row index を
使うため、conv capture（partial reject の base 復元）を必要とする verify request は
1 batch につき 1 つまでとする。複数の verify request を 1 batch に載せる場合は
batch 全体が verify であること（`Σ(Kᵢ+1)` 行、絶対 row index）を要求する。

## Cancellation

`ContinuousBatcher::cancel(uint64_t id)` は対象requestが `Queued` / `Active` のとき、
`RequestState::Finished` / `FinishReason::Cancelled` へ遷移し、割り当て済みの
sequence slot / GDN state / paged KV / capacity claimを解放する。`Finished` 済みの
requestへのcancelはno-op。

`Qwen35ComputeRuntime::cancel(uint64_t id)` は `ContinuousBatcher::cancel()` へ委譲する
だけの薄いAPIで、runtime layerに新しいcancel logicを持たない。

cancel granularityは `runtime.step()` の境界である。実行中のGPU kernelはpreemptせず、
device reset / `hipStreamDestroy` / signalをcancel目的に使用しない。cancel latencyは
最大で現在実行中の1 step。

`shelf-compute --serve-stdio` の service loopはGPU runtime ownerである単一thread上で、
`poll(2)` によりstdinを non-blockingに監視する。idle時はblocking poll、in-flight request中は
timeout 0 pollと1 stepを交互に行い、各stepの前後で `ping` / `cancel` / `shutdown` を
処理できる。stdout writerも同一threadで、mutexを持たない。

## Concurrency

`Qwen35RuntimeConfig::max_concurrent_requests`（compute CLI `--max-concurrent-requests`）は
最大in-flight request数であり、`SequenceSlotPool` / `GdnStatePool` /
`SequenceSlotPool` / `GdnStatePool` の slot 数と
`ContinuousBatcher` の 1 step あたり上限に同一値として伝播する。defaultは1で、single-shotとsingle-request parityを変えない。

論理concurrencyとphysical KV budgetは別契約である。

- `max_blocks_per_sequence = ceil_div(max_seq_len + 1, page_tokens) + 1`
- `physical_capacity_tokens = fit_pages * page_tokens`
- `kv_pool_pages = fit_pages + 1`

`fit_pages` は起動時に arena の空きから model weight、prefix cache、working set reserve、
drafter weight を差し引いた後に収まる KV page 数である。実行中に KV を拡張しない。
physical capacityが不足する場合、KV BankerがActive requestのmax_claimを保証した上で
Queued requestをadmissionする。`max_concurrent_requests > 1` でも全requestが常にActiveに
なるとは限らない。

複数requestは同一`ContinuousBatcher`へ`submit`され、1回の`step()`で
`ScheduledBatch`としてco-batchされる。requestごとにHIP streamやExecutorを作らない。
`DeviceBatchContext::num_requests` が1 stepでco-batchされたrequest数である。debug時は
`SHELF_BATCH_TRACE=1` でstderrへ `SHELF_BATCH_STEP requests=R tokens=T` を出す。

注意: 通常decodeのlinear kernelはbatch行数に応じてconfigを選択する
（`inference/execution/selectors/linear_selector.cpp`）。このためco-batchされたrequestのgreedy tokenは、
single-request実行と一致しない場合がある（argmaxが僅差のとき）。これはcross-request
混入ではなく、kernel選択に依存する浮動小数の差である。bf16 GEMM は行数だけで config が
決まるため（`rows == 1` と `2 <= rows <= 16` は `ExactRows`、`rows >= 17` は WMMA 系）、
target verify も decode と同じ config になる。batch 行数に依らず bit 一致する経路は
GDN recurrence の serial variant（`role == Verify` 固定）だけである。request間の
event demultiplexと `token* == done.generated_ids` はco-batchでも保証される。

## Request retirement

`ContinuousBatcher` は `std::list<RuntimeRequest>` と `unordered_map<uint64_t, iterator>` を
持ち、address安定とO(1) eraseを両立する。`finish_request()` は`Finished`遷移と
GPU state解放（sequence slot / GDN state / paged KV / capacity claim）のみを行い、
host-side request objectは解放しない。

`ContinuousBatcher::retire(uint64_t id)` は `Finished` requestのみを`requests_`と
`request_index_`から削除する。`Queued` / `Active`のretireは `invalid_state`、unknown IDは
`invalid_argument`。serverはterminal `done` を生成した後にretireする。これにより
`generated` をterminal JSONへ書いた後にhost memoryを解放できる。

`Qwen35ComputeRuntime::retire(uint64_t id)` は `ContinuousBatcher::retire()` への薄いdelegate。

## Multi-request terminal semantics

停止条件の共通意味論（優先順位・one-way latch・zero-work との分離）は
[stop_conditions.md](stop_conditions.md) を正本とする。

`--serve-stdio` の `ServeState` は `std::map<int64_t, ServeGeneration>` でin-flight requestを
保持し、request_idでeventをdemultiplexする。request間のevent順序は保証しないが、
1 request内では `token*` の後にterminal event（`done` または `error`）が必ず1個だけ出る。
`cancel` はrequest-specificで、対象requestのみを `cancelled` にする。直前にterminalへ
遷移したrequest IDはbounded history（256件）に保持し、遅延cancelをidempotent no-opとして
吸収する。shutdown / EOFでは全in-flight requestをcancelし、全terminalの後に
`{"event":"shutdown"}` を出す。

### バッチの失敗と要求の所有権

モデル状態を更新するディスパッチの開始後に eager 実行が失敗した場合は、ストリームを同期し、該当する系列を隔離する。実行後の出力転送や検査に失敗した場合、確定済みの要求は進行位置を保ち、未確定の要求はエラー終了する。解放途中の要求は `Releasing` に置き、キャンセルを再試行すると未解放の資源から処理を再開する。全資源と KV の使用枠を返した時点で retire できる。

### DFlash2 speculative decode 経路

`--dflash2-model-dir` 指定時の serve も通常 decode と同じ `ContinuousBatcher` 経路を
通る。`Qwen35ComputeRuntime::submit()` / `step()` / `request()` / `cancel()` /
`retire()` は両モードで共通である。

- `ContinuousBatcher::set_dflash2` が drafter（`DFlash2Config` / `DFlash2Executor` /
  `DFlash2SpecBatchContext` / arena / drafts / stats）を bind する。bind 済みの
  batcher に `speculative_decode = true` で submit された request は admission 時に
  `DFlash2SessionPool` から slot を借り（`DFlash2ContextState` + `DFlash2SpecWorkspace`）、
  `DFlash2SpecDecoder` を request 専用に作成して、prefix cache の restore 後に
  `dflash2_spec_prefill` で chunk prefill する。session は `RuntimeRequest` が所有し、
  `finish_request` が decoder を shutdown → pool slot を release → sequence を解放する
  順に返す。
- `step()` は DFlash2 request を slot にまとめて `dflash2_spec_step_batch()` を 1 round
  実行し、続けて通常 decode の schedule / execute を同じ step で実行する（1 step =
  最大 2 batch）。DFlash2 request は `pending_decode_token < 0` のため通常 decode の
  scheduler には選ばれない。
- **DFlash2 prefill と最初の round は同じ step で実行しない**。admission で
  `dflash2_spec_prefill` が完走した request がある場合、`step()` はその step を
  prefill の完了として返し（`StepResult{executed=true, num_tokens=prompt-restored,
  num_requests=prefilled}`）、投機 round は次の step から始める。prefill が
  サンプルした最初のトークンを round の分（~55ms）遅らせずに emit するためで、
  TTFT がその分短くなる（8192 の BetterBench で 135 → 83ms）。
- BankerSafe では prefill と verify に必要な追加ページを投入前に判定する。共有ページは最後の系列が参照を返した時点で空き容量に算入する。
- admission / retire / cancel / prefix cache / KV Banker は通常 decode と同一契約である。
  DFlash2 専用の KV 容量自動拡張は無い（起動時に確定した KV pool を
  `ContinuousBatcher` の banker がそのまま使う）。
- `generated` / `finish_reason` / `restored_tokens` は `RuntimeRequest` が保持し、
  `done` event は通常 decode と同じ経路で出力する。
- drafter は `DFlashServeContext` が serve 間保持し、serve 終了時に
  `shutdown_dflash2_spec_batch_context()` → `dflash2_executor_shutdown()` の順で解放する。

詳細は [dflash2.md](dflash2.md) を参照。

## Prefix cache

prefix cache は compute アプリが所有する `PrefixCache`
（`shelf/runtime/prefix_cache.h`）である。radix tree 上の
page 単位 prefix KV は active KV pool の page を共有し、GDN / QSA / PLE state と
drafter ring を pinned host memory の checkpoint slot に保持する。
既定の保持ポリシーは `geometric`（`GeometricBackoff`）であり、同一枝の成長時に
先端と共通分岐点を保護しつつ過去の中間 checkpoint を $O(\log_2(\text{ctx}/\text{interval}))$
へ間引き、枠満杯時も過去の中間 checkpoint を優先追い出しする。
`--prefix-cache-checkpoints auto`（既定）は実測の 1 slot バイト数と `/proc/meminfo`
の利用可能ホスト RAM（目安 12.5%、上限 16 GiB、最低目標 8 枠）から枠数を自動決定する。
`ContinuousBatcher` が request admission 時に lookup・restore、
prefill 完了時・decode 境界通過時・出力末尾で save を行う。
作成失敗はセッションの初期化エラーになる。`--prefix-cache 0` では作成を省略し、
`ping` の `capabilities.prefix_cache` は `false` になる。詳細は
[prefix_cache.md](prefix_cache.md) を参照。
