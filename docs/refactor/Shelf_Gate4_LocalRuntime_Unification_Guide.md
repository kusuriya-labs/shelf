# Shelf Gate 4 実施手順書 — ローカル実行単位と初期化ライフサイクルの統一

対象: Shelf `feature/qwen4-35b-fp8` 系列。上位文書は `Shelf_Runtime_Architecture_Principles.md`。

本書は元の添付 ZIP の実装、および Gate 1〜3 の手順書に基づく。Gate 1〜3 実施後のソースは未取得であるため、以下のファイル名・シンボル名は元 ZIP の探索起点とする。既に中立化・移動済みの実装を正本とし、旧 API を復活させない。

## 0. OpenCode への実行指示

- `AGENTS.md`、`docs/developer/architecture.md`、`docs/developer/multi-gpu.md`、上位設計文書、Gate 1〜3 の結果を読む。日本語で記録する。
- `<repo>/.worktrees/` 内の専用 worktree で作業する。作業開始時の commit、変更状態、build 設定、利用可能な GPU/checkpoint を記録する。利用者の未コミット変更を上書きしない。
- Gate 3 の完了条件を確認する。共通 `ExecutorModelInput`、`plan_executor`、`create_executor_from_plan`、共通 MemoryPlan、容量整合性検査の正本と実装場所を記録する。未達部分を第二の planner で埋めない。
- G4-A〜G4-I を順に実行し、各工程を独立してレビュー・検証可能な commit にする。Gate 5 以降は本書の範囲外。
- 目的はコードの重複削減と所有権の明確化であり、全 topology を同じホットパスにすることではない。
- 未対応の構成を追加しない。既存の高速経路、通信 backend、HIP Graph、量子化、モデル固有演算を変更しない。計測不能な項目を PASS としない。

### 0.1 作業範囲

| 今回実施 | 今回実施しない |
|---|---|
| GPU ごとの実行リソースと生成手順を一本化 | 新しい分散実行アルゴリズムや通信方式 |
| Single、TP/EP rank、PP stage の共通構築・破棄 | family 別ロード/Definition adapter の最終整理（Gate 5） |
| 共通 MemoryPlan の利用、必要に応じた prepare / finalize | MemoryPlan の再設計、予約式の無断変更（Gate 3 の成果を使用） |
| 容量、owner、borrow、部分失敗時の解放の整合 | Qwen family/backbone のディレクトリ再編（Gate 6/7） |
| Session から共通ローカル実行単位を参照 | 投機推論アルゴリズムや方式別 lifecycle の統合（Gate 8） |

`LocalRuntime` は概念名である。既存の rank runtime、Executor、resource 集約が正本になれる場合はそれを再編する。`LocalRuntime`、`DeviceRuntime`、`ExecutionContext`、`RuntimeResources` を同時に新設して責務を分散させない。

## 1. 目標と依存方向

```text
engine / model factory
  ├─ checkpoint 選択・モデルのロード・Definition producer の接続
  ├─ GpuMemoryManager（device ごとの Arena / stream を所有）
  └─ runtime orchestration
       ├─ Single: LocalRuntime を直接所有して実行
       ├─ TP/EP: TpCoordinator ─ LocalRuntime × ranks
       └─ PP: PipelineParallelCoordinator
              ├─ stage A: LocalRuntime または TpCoordinator
              └─ stage B: LocalRuntime または TpCoordinator

LocalRuntime
  ├─ 安定したモデル・重み・context の owner（中立契約）
  ├─ 共通 ExecutorPlan / MemoryPlan の利用
  ├─ SequenceSlotPool / GdnStatePool / PagedKVPool
  ├─ Executor（Program、workspace、QSA/PLE state 等の既存所有範囲）
  └─ device_id / arena / stream（借用）
```

Stage の wrapper は PP の stage 境界や TP group の所有のために必要なら維持する。単一 GPU の stage で別の Executor や Pool の実体を所有してはいけない。Single は一つの rank に相当するが、TP Coordinator を経由させない。PP 内 TP の代表 rank は参照だけであり、stage のために追加の LocalRuntime を作らない。

Runtime は具体 family、`LoadedModel` の実装、checkpoint の `model_type` を知らない。Gate 1 の中立 builder/owner/view を利用し、必要な機能は model layer が注入する。Runtime からモデル選択関数を呼ばない。

## 2. G4-A: 現行の生成経路と所有権の棚卸し

### 2.1 元 ZIP の対象

| 起点 | 調査対象 |
|---|---|
| `src/shelf/engine/compute_session.hip` | `initialize`、`initialize_tensor_parallel`、`initialize_pipeline_parallel`、`shutdown`。Single のロード・Pool・Executor 作成と topology ごとの Batcher 接続 |
| `src/shelf/engine/compute_session_impl.h` | Single の `model_`/`slot_pool_`/`gdn_pool_`/`kv_pool_`/`executor_`、TP 用借用ポインタ、PP stage 0 経由の accessor |
| `include/shelf/runtime/tp/tensor_parallel.h` / `src/shelf/runtime/tp/tensor_parallel.cpp` | `TpRankRuntime::create`、destructor、`TpCoordinator::initialize`/`shutdown`、loaders、prefetch、workers、barriers、transport |
| `include/shelf/runtime/tp/pipeline_parallel.h` / `src/shelf/runtime/tp/pipeline_parallel.cpp` | `PipelineStageRuntime::create`、PP 内 TP、stage ごとの Pool/Executor、`PipelineParallelCoordinator::initialize`/`run_stage`、mirror、host pinned buffer |
| `src/shelf/runtime/executor.hip` / `include/shelf/runtime/executor.h` | `create_executor_from_plan`、`executor_shutdown`、move、`post_create`、Graph/状態の所有範囲 |
| `include/shelf/core/memory/{arena,gpu_memory_manager}.h` / `src/shelf/core/memory/` | Arena の寿命・再利用単位、Stream/device 所有、VMM、shutdown |
| `src/shelf/models/{loaded_model,tp_rank_model,pipeline_stage_model}.cpp` | owner / borrow、builder、`TpGroup`。Gate 5 までモデル固有 adapter を残す |
| `src/shelf/engine/{serve,speculation}.hip` | Session の参照と draft/aux executor の有効期間 |
| `runtime/continuous_batcher`、`runtime/prefix_cache`、`runtime/tp/tp_batch_hook` | Pool・Executor・rank mirror・Prefix binding の借用と shutdown |

元 ZIP では TP rank と PP stage の両方が SequenceSlotPool、GdnStatePool、PagedKVPool、Executor を所有している。Single も `ComputeSession::Impl` 内に別の実体を持つ。PP 内 TP では stage が `TpCoordinator` を保持し、先頭 rank を代表とする。これらを同じ構築機構に寄せる。

元 ZIP の TP は rank ごとに loader thread を起動し、PLE prefetch thread と join/release を組み合わせる。TP/EP group の transport 検証と fallback、workspace reserve、worker 起動は rank 作成後に行われる。PP は先頭 stage で決めた KV pages を後段へ引き継ぐ。後段の容量差、混合 TP stage の容量が Gate 3 でどこまで解消されたかを確認する。

### 2.2 調査コマンド例

```bash
rg -n 'TpRankRuntime::|PipelineStageRuntime::|ComputeSession::(initialize|shutdown)' src include
rg -n 'SequenceSlotPool::create|GdnStatePool::create|PagedKVPool::create|create_executor_from_plan|executor_shutdown' src include apps tests
rg -n 'tp_executor_|tp_slots_|tp_gdn_|tp_kv_|tp_arena_|tp_stream_|pp_model_' src include
rg -n 'ScopedDevice|prefetch_rank_model|release_rank_model|worker_loop|\.join\(|hipStreamSynchronize' src/shelf/runtime/tp src/shelf/engine
rg -n 'borrow_rank_model|borrow_stage_model|post_create|after_batch|private_lm_head|private_embed_tokens' src include
rg -n 'MemoryPlan|kv_pool_pages|kv_pages_for_context|pages_for_budget' src/shelf/runtime src/shelf/engine include/shelf/runtime
```

実際のディレクトリが Gate 1〜3 で変わっている場合は `rg --files` で正本を特定する。検索結果を機械的に置換しない。test/bench の独立 fixture と production の重複を区別する。

### 2.3 作成する台帳

各経路（Single、TP、EP、PP non-TP、PP 内 TP）について、以下を記録する。

| リソース | 現 owner | 借用元/参照先 | 確保時点 | device/stream | 失敗時の解放 | 最終 owner |
|---|---|---|---|---|---|---|
| Arena / stream | | | | | | |
| target/draft weights、private weights、PLE table、Expert Cache、parallel context | | | | | | |
| Definition、ExecutorPlan、MemoryPlan | | | | | | |
| SequenceSlot/GDN/KV/QSA/PLE state、workspace、staging、HIP Graph | | | | | | |
| Prefix Cache / KV tier / Batcher / draft / aux executor | | | | | | |
| transport / barrier / worker / mirror / PP host buffer | | | | | | |

baseline として startup 時間（weight load / compile / allocation / worker ready）、各 GPU の arena capacity/used/committed、VRAM、KV pages、slot 数、Graph capture 数、kernel launch、通信 backend、通信量、CPU thread 数、推論値を保存する。Gate 3 の baseline と同じ条件で比較し、測定手順・環境を残す。

**完了条件:** 生成・破棄・借用・エラーの全経路が確認でき、Gate 3 の MemoryPlan をどこで確定するかが明確である。

## 3. G4-B: 共通ローカル実行単位を決める

### 3.1 正本の選定

既存 `TpRankRuntime` は既に device、arena、stream、model owner、Pool、Executor、MemoryPlan をまとめているため、有力な再利用元である。TP 専用の設定・builder・context と共通 owner を分離し、既存型を拡張/置換するか、共通の小さな owner を取り出す。

推奨位置は `include/shelf/runtime/local_runtime.h` と `src/shelf/runtime/local_runtime.cpp`（HIP が必要なら `.hip`）。既に同じ役割の正本が Gate 1〜3 にあるなら新設しない。GPU ごとに Executor と Pool の実体は一組だけ。`Executor` が既に所有する workspace、QSA/PLE state、Graph を外側へ複製しない。

```cpp
// 概念例。型名・API は Gate 1〜3 の正本に合わせる。
// 以下は実装必須のクラス定義ではない。
class LocalRuntime {
    // borrowed device/arena/stream
    // stable model owner and its neutral bindings
    // existing pools + existing Executor + common MemoryPlan
public:
    // prepare: load/bind model, compile, calculate capacity
    // finalize: consume plan, create remaining pools and executor once
    // shutdown: quiesce, release in dependency order
};
```

prepare/finalize に別々の public owner 型を無条件に追加しない。移動で参照が無効になるなら、非 copy/non move の owner を `unique_ptr` で安定配置し、内部 state として準備済みの計画を保持する。二段階が不要な Single は同じ関数を連続で呼ぶ。

### 3.2 入力の区別

| 共通入力 | Topology 固有の入力 |
|---|---|
| device、借用 Arena/stream、max rows/requests/context、page_tokens、KV dtype/format | rank/stage 座標、layer range、TP/EP 分割・通信要件、PP I/O 幅 |
| Gate 2 の Definition producer、Gate 3 の MemoryPlan 入力、既存 ExecutorConfig | private weights の担当 rank、transport reserve、shared capacity policy |
| 必要な state layout、初期化 hook、安定した重み owner | loader/prefetch の戦略、mirror、worker、stage 間転送 |

共通化するために `TpCoordinatorConfig` や `ComputeConfig` 全体を LocalRuntime に渡さない。モデル選択・CLI・scheduler 設定まで抱える巨大な `RuntimeConfig` を作らない。既存中立型を値または lifetime が明示された参照で渡す。rank の local geometry を global geometry で上書きしない。

### 3.3 所有権の契約

- `GpuMemoryManager` が所有する Arena/stream を LocalRuntime は借用する。重複して stream/Arena を生成・破棄しない。外部 manager を借用する coordinator は manager 自体を shutdown しない。
- Definition の weight slot、static parameter、parallel context、callback の参照元は Executor より長寿命である。family owner を中立な既存 handle として保持する。
- SequenceSlot/GDN/KV の実体は Executor が参照する先として固定する。Pool の move 後に古いアドレスを Executor が保持しないこと。
- `PrefixCache`、Batcher、speculation/aux、mirror は LocalRuntime を借用する。独立した draft executor は既存の用途と所有契約を維持する。
- device affinity を持つ object の作成、使用、破棄を正しい device で行う。`ScopedDevice` の寿命を cleanup 全体まで確保する。
- `shutdown()` は idempotent。部分初期化状態から呼べる。失敗時は最初の Status を保存し、残りの安全な cleanup を継続する。destructor は noexcept とし、既存のエラー報告規約に従う。

**完了条件:** 一つの owner と共通構築 API が定義され、Single/TP/PP で利用可能。別の Executor 実装を追加していない。

## 4. G4-C: 共通 prepare / finalize を実装する

### 4.1 prepare（モデルロードから容量計画まで）

1. device/arena/stream、rows、requests、context、stage range 等を検証する。Gate 1/2 の unsupported 条件を維持する。
2. `ScopedDevice` を有効にし、注入された builder で既存のモデルを一度だけロードする。既にロード済みの owner を受け取る場合は再ロードしない。loop adapter、private weights、PLE table、MTP block の現行条件を保存する。
3. 解決済み model definition を生成し、既存 `plan_executor` を一度呼び出す。`max_context_tokens`、row bucket、TP/EP/stage、RoPE、draft tap、I/O 幅を既存と一致させる。
4. Gate 3 の MemoryPlan に実際の arena snapshot と未割当 reserve を渡す。Sequence/GDN が先行確保される現行経路を共通化する場合は、計上済み/未割当の分類を維持する。既存の作成順序を変えるなら plan と actual の差を検証する。
5. topology の確定前に巨大な KV Pool や Executor workspace を試しに確保して破棄しない。prepare では必要な容量・候補ページ数・最小 context・slot 要件を得る。
6. すべての参照が有効な owner と未消費の Plan を保持する。作業用 stack の pointer を残さない。

### 4.2 finalize（計画確定から実行可能状態まで）

1. 共通容量と各 rank/stage の物理的な fit を検証する。明示 pages と auto pages の Gate 3 policy を維持する。
2. 既存 `SequenceSlotPool::create`、`GdnStatePool::create`、`PagedKVPool::create` を使用して未確保のリソースだけを確保する。Pool 種別の演算や allocator を再実装しない。
3. `create_executor_from_plan(std::move(plan), ...)` を一度呼び出す。既存 `post_create`、PLE external input/restore hook、Expert Cache `after_batch` の順序と適用範囲を維持する。
4. `arena.used()` の差分と実計画を照合する。Graph capture や transport の後日確保を actual と混同しない。
5. 完全に初期化された場合だけ ready とする。途中で失敗した object を Batcher や worker に公開しない。

Gate 3 の planner を別実装で置き換えない。計画が `ExecutorPlan` と `MemoryPlan` に分かれていることは許容するが、同じ値を第三の plan に複製しない。メモリ計画のためにもう一度 Lowering/compile を呼ばない。選択済みの coarse head や optional reserve を finalize で黙って変更しない。

### 4.3 部分失敗と Arena

Arena が一括解放を前提とする場合、Pool の destructor だけで used bytes が巻き戻るとは仮定しない。既存 Arena の API、VMM、allocation の回収単位を調査し、失敗した初期化を session/manager 単位で破棄するか、実際に保証された安全な rollback を用いる。他の live allocation を巻き込む reset/rewind を追加しない。外部の借用 manager では再試行可能性と残留領域の契約を明示する。

**完了条件:** Model Load → Definition → Plan → Pool → Executor の production 本体が一つで、従来のリソース量・Graph・hook を再現する。失敗経路から ready object が返らない。

## 5. G4-D: Single GPU を移行する

対象は `ComputeSession::initialize` の Single 経路と `compute_session_impl.h`。先に Single で共通構築を検証してから分散側を移行する。

1. `ComputeSession` の CLI option 解決、`GpuMemoryManager::create`、`prepare_gemm_lt`、モデル情報の取得は接続層に維持する。Auto/Fixed/TotalMinus、arena の既存余裕を変えない。
2. 現行 `LoadedModel::load` / loop adapter / private weight の契約を中立 builder へ接続する。Gate 2 の Definition API を使用する。
3. Single 独自の Pool/Executor 生成本体を共通 LocalRuntime の prepare/finalize に置換する。既存の `slot_pool_`、`gdn_pool_`、`kv_pool_`、`executor_` の二重所有を除去する。
4. `ContinuousBatcher` は完成済み LocalRuntime を借用する。EOS/stop tokens、thinking、ngram、PrefixCache/Slot/Radix、KV tier、MTP/DFlash2 の設定を保持する。
5. Single には TP worker、barrier、mirror、host staging、rank reduction を作らない。実行は従来と同じ `ScheduledBatch` → Executor 直結経路とする。
6. `ComputeSession::pool_usage`、`memory_debug`、`model_info`、`copy_logits`、`copy_hidden`、`copy_target_hidden` 等を新しい owner/view へ接続し、公開値を変えない。
7. Single の旧初期化処理を削除する。古い path を feature flag で残して比較実行するのではなく、変更前 commit を baseline に使用する。

**完了条件:** Single の API と性能が維持され、共通 LocalRuntime 以外に同じ Pool/Executor を所有する実体がない。追加の thread/同期/コピー/launch がない。

## 6. G4-E: TP / EP rank を移行する

対象は `TpRankRuntime::create`、`TpCoordinator::initialize`、`TpRankRuntime` の accessor、`TpCoordinator::shutdown`。Gate 1/2 の builder と Gate 3 の予算計算を利用する。

### 6.1 既存機能を保存する

- `ParallelTopology` / `ParallelShape` の device mapping、`r % tp_size` / `r / tp_size` に対応する rank 配置、ExpertPartitionMode、EP の group、`axes_overlap_` を維持する。現在の意味を確認し、rank 順を変えない。
- `load_private_weights` の担当 rank と `private_lm_head` / `private_embed_tokens` の寿命を維持する。通常の sharded weight を private weight に置換しない。
- MTP split/batched reserve、DFlash2 proposal shard、Prefix capture、hidden taps、EXL3 staging、FP8 grouped dispatch、CPU Expert Cache の既存分岐を保存する。
- Qwen4 PLE の `prefetch_rank_model` / `release_rank_model` は loader と共有データの寿命に結び付ける。prefetch と loader の並列性を維持し、全 loader が参照し終える前に release しない。

### 6.2 段階的な作成

1. rank config の共通部分は一か所で生成し、rank ごとの座標/device/分割/owner だけを上書きする。値が未設定になる回帰を避けるため旧 config とフィールド単位で照合する。
2. 各 loader thread で共通 prepare を呼び、結果の slot に plan/owner/Status を格納する。既存の並列ロードを直列化しない。
3. すべての loader/prefetch を適切に join し、全 rank の候補計画を Gate 3 の容量整合性検査に渡す。失敗があれば他 rank の初期化結果も安全に解放する。thread 起動失敗・例外・中途失敗でも joinable thread の destructor で terminate しないよう既存規約に沿って RAII を使用する。
4. 同じ sequence/page 番号空間を共有する rank では、全 rank が保持可能な slot/usable page/token 容量を決める。rank ごとに独立 namespace を持つ場合は機械的に同じ pages にしない。
5. 確定した計画で finalize を呼ぶ。各 rank の pool と Executor を一組だけ作る。必要に応じて並列 finalize を維持する。
6. 全 rank が ready になった後、既存 transport / barrier の生成・検証・host-mediated fallback を行い、既存 `tp_inbox_bytes` / argmax reserve を接続する。通信 buffer の実メモリは Gate 3 の分類に従う。
7. `tp_barrier`/`ep_barrier`、rank、group を従来通り設定し、worker を起動する。aux executor の attach 先を変えない。failure 時は既に起動した worker も止める。

### 6.3 容量変更の扱い

同じページ番号を使う範囲では最小安全容量を上限とする。ただし以前から rank ごとに異なる容量が許されていた構成で、意味のない最小化を行わない。明示ページ数が fit しない場合に自動で小さくして成功扱いにしない。既存仕様に基づき明確に拒否するか、元の policy が許す場合のみ調整する。正常構成で容量が変わる場合は別途理由・影響・比較結果を記録する。

`on_sequence_created`/`on_sequence_released`/`on_prefix_restored`/`sync_mirror_state`、`on_execute`/`on_execute_aux`/`draft_sum`、worker loop の既存通信・同期を変更しない。複製リソースの生成だけを共通化する。

**完了条件:** TP/EP の全 rank が Single と同じ LocalRuntime 構築本体を使い、既存の transport backend と実行順序を維持する。初期化失敗で worker/transport/owner が残らない。

## 7. G4-F: PP と PP 内 TP を移行する

対象は `PipelineStageRuntime` と `PipelineParallelCoordinator`、engine の PP 初期化。

1. stage の layer range、first/last rule、embedding/head/final norm、pipeline_hidden_width、local attention/GDN layout を現行の Definition 契約から取得する。元 ZIP の full-attention layer がない stage の拒否など既存サポート条件を維持する。
2. PP non-TP stage は共通 LocalRuntime を所有する。`PipelineStageRuntime` 自体が別の Pool/Executor の実体を持たないようにする。
3. PP 内 TP の stage は `TpCoordinator` を所有し、代表 rank の LocalRuntime を借用する。stage 用の arena/stream/Pool/Executor を重複作成しない。rank builder の選択は engine/model factory から注入する（Gate 1 境界を維持）。
4. `PipelineParallelCoordinator::initialize` の stage 0 KV pages 引継ぎを確認する。全 stage/rank の fit を確定前に確認する必要がある場合、prepare 結果を収集し、Gate 3 の整合性検査を使用して共通容量を確定する。PP 内 TP は group の準備・確定を再利用する。stage ごとの計画を得るために checkpoint を二重ロードしない。
5. 元の先頭 stage 基準で安全に実行できる構成は既存容量を保存する。後段が不足する場合の安全な拒否/auto 調整は Gate 3 の policy と別の不具合修正判断に従う。
6. `host_hidden_`/`host_sampled_` pinned buffer、`run_stage`、stage 間 activation 転送、出力回収、同期、mirror sequence の処理は PP Coordinator の責務のままとする。既存の GPU 通信経路を変更しない。
7. `Qwen4Exp` の pipeline width など通常 hidden_size と異なる契約を保つ。未対応の Qwen4MoE PP 等を Dense の stage builder にフォールバックさせて新規サポート扱いにしない。既存挙動に問題がある場合は別途再現テストと修正判断を行う。

**完了条件:** PP の全物理 GPU が共通構築を使用し、PP Coordinator は stage 実行順序と通信を管理する。PP 内 TP は一つの rank owner に一つの Executor。既存の stage 境界と出力が一致する。

## 8. G4-G: Session / Batcher の接続と shutdown を整理する

### 8.1 参照経路

`ComputeSession::Impl` は Single の owner、TP group、PP group の所有を必要な範囲で保持してよいが、`tp_executor_`、`tp_slots_`、`tp_gdn_`、`tp_kv_`、`tp_arena_`、`tp_stream_` と個別の選択処理を重ねない。代表 LocalRuntime への一つの非所有 view/accessor を正本にする。Single/TP/PP の owner はいずれか一つが有効であることを保証する。TP/PP の `LoadedModel::borrow_*` 等は Gate 5 のモデル接続整理まで必要なら残す。

Batcher の config 生成、PrefixCache の base binding、基本的な request 設定は実際に一致する範囲だけ共通化する。TP/EP の rank binding、PP の既存制約、KV tier、DFlash2/MTP の特定経路は差分として明示する。全 topology に機能を強制的に有効化しない。`TpBatchHook` の API は変更せず、Single に不要な hook を追加しない。

### 8.2 破棄順序を依存関係から確定する

以下は順序の原則であり、現行 `executor_shutdown` や Prefix/Speculation の内部依存を調査して最終順序を決める。単に行順を反転しない。

1. 新規 request/実行を停止する。cancel/retire の既存契約を守る。分散では必要な abort/cancel を通知し、barrier wait を解除する。
2. Batcher、draft/aux、Prefix/KV tier、mirror から参照中の state を正常に解放し、実行中 GPU work がなくなるまで既存の同期で quiesce する。PrefixCache shutdown に必要な Executor/Pool/stream は残す。
3. worker を stop/join する。thread が残っている状態で rank owner、barrier、transport を破棄しない。
4. Graph、callback、Executor を `executor_shutdown` の正本で終了する。transport/barrier を参照する cleanup の有無を確認し、破棄前に切り離す。明示 shutdown と destructor が二重解放しない。
5. LocalRuntime 内の Pool、model owner、private weights、parallel context、cache、pinned memory を依存順に破棄する。すべての GPU 固有 destructor が正しい device で実行されることを確認する。
6. Coordinator の transport/host buffer を安全に解放する。代表 view を無効にする。外部 manager から借用した arena/stream は解放しない。
7. 所有者である engine/session が最後に `GpuMemoryManager::shutdown` を呼ぶ。manager shutdown 後に live Model/Executor/Pool が GPU memory を参照しない。

元 ZIP では `PipelineStageRuntime` destructor の `ScopedDevice` が if block 内で終了してから `executor_shutdown` が呼ばれる構造に見える。また `ComputeSession::shutdown` では manager shutdown 時点に Single の model/pool 等の member が残る。直ちに障害と断定せず、実際の destructor/arena 参照と device を調査し、必要な修正は再現テストと独立した commit にする。

### 8.3 失敗注入

モデルロード失敗、Definition/compile 失敗、Pool allocation 失敗、hook failure、rank k の finalize failure、prefetch/loader failure、transport reserve/verify failure、worker 起動途中、PP stage k の failure、host pinned buffer failure を検証する。全 failure で ready の公開なし、worker join、owner 一回解放、外部借用の manager 保護、Status の保持を確認する。GPU fault injection を production hot path に常設しない。

**完了条件:** 全 topology の共通 owner の生成・破棄が一致し、cancel/partial initialization/再作成が安全。公開 Session API の挙動を維持する。

## 9. G4-H: 旧生成経路の除去と境界テスト

- `rg` で production の Pool/Executor 作成箇所を再集計する。共通 target executor の生成本体は一つ。draft/aux/独自 Executor/テスト fixture の正当な別目的を分類する。
- `compute_session`、TP、PP の旧構築関数から不要な本体・field・forwarding wrapper を削除する。既存公開 API が必要なら共通正本への最小委譲と削除予定を記録する。
- `cmake/targets.cmake` で LocalRuntime を既存の共通 Runtime target に一度だけ登録する。依存方向を Gate 1 の boundary に合わせ、`shelf_models` への逆リンクを作らない。
- `tests/unit/test_architecture_boundaries.cpp` を拡張し、共通構築層から family/backbone/factory の include/link 禁止、production の旧二重生成経路、CMake 登録漏れを検査する。単なる名称検索に限定しない。
- `docs/developer/architecture.md`、`multi-gpu.md` の lifecycle/owner/接続図を更新する。Gate 5 で整理する adapter 名を無断で変えない。

**完了条件:** 共通 target Executor の LocalRuntime 正本が一つで、Single/TP/PP がそれを参照する。実行経路の特殊化は残ってよい。

## 10. G4-I: ビルド・テスト・受入

### 10.1 ビルド

Gate 3 と同じ正式 build 手順、gfx1201、Release、ROCm、HIP Graph 設定を使用する。例:

```bash
cmake -S . -B build-gate4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON
cmake --build build-gate4 --parallel
ctest --test-dir build-gate4 -N
ctest --test-dir build-gate4 -L '^cpu$' --output-on-failure
ctest --test-dir build-gate4 -R '^test_architecture_boundaries$' --output-on-failure
```

`cmake/tests.cmake` の GPU resource wrapper と label を確認し、利用可能な GPU 数/VRAM に合わせて対象を実行する。外部 checkpoint の無いテストを PASS としない。HIP Graph ON/OFF を両方検証する。

### 10.2 重点既存テスト（元 ZIP の登録名）

| 分類 | テスト |
|---|---|
| topology / state / memory | `test_parallel_topology`、`test_qwen35_pipeline_stage`、`test_qwen35_tp_context`、`test_arena_budget`、`test_gpu_memory_manager`、`test_gpu_arena_vmm`、`test_kv_pages`、`test_executor_state_reserve` |
| TP/EP | `test_tp_barrier_group`、`test_tp_transport`、`test_tp_argmax`、`test_tp_reduction`、`test_qwen35_tp_execution`、`test_qwen35moe_tp_execution`、`test_qwen35_tp_e2e` |
| PP | `test_qwen35_pipeline_lowering`、現行の PP/PP 内 TP E2E/bench（登録名は現行 `ctest -N` で確認） |
| session / executor / cache | `test_executor_move_assignment`、`test_prefix_cache`、`test_prefix_cache_batcher`、`test_serve_host_memory`、`test_kv_tier_adapter` |
| spec / MoE / Qwen4 | `test_dflash2_tp_e2e`、`test_mtp_parity_tp2`、`test_qwen35moe_spec_verify_rollback`、`test_qwen4exp_load`、`test_qwen4moe_load`、`test_qwen4exp_ple_prefetch` |

### 10.3 追加する検証

既存テストの拡張を優先し、必要なら小さな CPU/GPU lifecycle fixture を追加する。候補名は `test_local_runtime_lifecycle`。依存の少ない fake builder/allocator で検証できるものは CPU で実行するが、実 GPU の lifetime 問題まで証明したとしない。

- prepare/finalize 各一回、同じ plan の二重消費不可、部分初期化 shutdown、shutdown 二回、failure からの再作成。
- Single/TP/PP で同じ resource builder を呼び、model load/compile/Pool/Executor/hook の回数を比較する。PP 内 TP の stage に余分な Executor がない。
- 弱い rank/stage、異なる local attention layers、異なる arena capacity、explicit pages 不足、sink page と sequence slot の境界。異なる namespace を無理に統合しない。
- wrong-device cleanup、worker 起動途中、transport failure、prefix/mirror/draft が残る場合の shutdown。
- 連続 request、mixed Prefill/Decode、prefix hit/miss/restore、verify/rollback、cancel、retire、長時間繰返し。GC や同期による見かけの成功を避ける。

### 10.4 性能・正しさ

Gate 0/3 と同じ checkpoint・prompt・seed・rows・context・sampling・GPU/clock・CLI 設定を使う。現行サポートが確認できる範囲で Single、TP2/4、EP、PP、PP 内 TP を測る。未対応の構成は unsupported として記録する。

比較対象: Token/Logits、必要なら層 trace、state 更新、KV/slot 使用、Prefill tok/s、Decode tok/s、Verify tok/s、TTFT、startup 時間、peak/resident VRAM、arena used/committed、host pinned bytes、launch/同期/コピー/通信量、worker 数。決定論的経路は既存の一致基準、非決定論的経路は既存許容誤差を使用する。

性能劣化ゼロを目標とし、従来の Gate と同じ測定ばらつき・要調査閾値を使用する。2% 等の暫定閾値は許容劣化を意味しない。特に Single に追加の同期/worker/launch がなく、TP の並列ロードを直列化していないことを確認する。GPU 未実測の場合は未検証と明記する。

## 11. コミット順序・報告

| 小工程 | 推奨 commit 内容 |
|---|---|
| G4-A | baseline、所有権台帳、経路・容量契約の記録 |
| G4-B/C | 共通 local owner と prepare/finalize、最小 lifecycle test |
| G4-D | Single 移行、旧 Single 生成削除 |
| G4-E | TP/EP 移行、並列 prepare/確定、失敗 cleanup |
| G4-F | PP/PP 内 TP 移行、stage 容量整合 |
| G4-G | Session/Batcher 接続と shutdown 順序の整理 |
| G4-H/I | 旧実装・境界・文書、回帰/性能結果 |

各 commit で build/test を実施し、既存不具合の修正を構造移行から分離する。変更前後の production LOC を test/docs から分離し、削除行・追加行・純増減、重複 owner/生成箇所数、残存 adapter と理由を報告する。LOC 削減だけのためにエラー処理を省かない。

```text
# Gate 4 実施結果
- base commit / final commit:
- Gate 1〜3 の正本と再利用範囲:
- 共通 owner / prepare / finalize / shutdown の実装場所:
- Single / TP / EP / PP / PP 内 TP の owner 構成:
- 変更前後の Pool/Executor の生成箇所・実行回数:
- topology ごとの容量、plan/actual、transport、startup、性能:
- 部分失敗・shutdown・再作成のテスト結果:
- production LOC 追加/削除/純増減:
- 既存不具合の独立修正、例外、未検証と理由:
- Gate 5 に残す family adapter / 呼出し元 / owner 契約:
- 判定: PASS / FAIL / 未検証
```

### 最終チェックリスト

- [ ] 物理 GPU ごとの共通 target Executor / Pool owner が一つ。
- [ ] Single/TP/EP/PP で共通 prepare/finalize/計画を使用し、重複実装がない。
- [ ] `GpuMemoryManager` と借用者の寿命、全 device の cleanup が明確。
- [ ] 重み/Definition/Plan/hook/parallel context の参照が有効。
- [ ] 分散容量が整合し、明示指定と auto の既存 policy が維持される。
- [ ] PP 内 TP に追加の Executor/Pool がない。
- [ ] TP/EP/PP の通信・同期・fallback・worker・mirror が従来通り。
- [ ] Single に worker/barrier/コピー/同期の増加がない。
- [ ] 部分失敗、cancel、shutdown、再作成、spec/prefix の整合性を検証した。
- [ ] family への逆依存や第二の Runtime がない。
- [ ] 正しさ、性能、容量、依存境界を検証。未検証を PASS にしていない。

## 12. Gate 5 への引継ぎ

Gate 4 の到達点は「全共通 Runtime 対応モデルが同じローカル実行単位を利用し、topology ごとの coordinator がそれを接続する」状態である。まだ family 別の rank/stage builder、Definition producer、PLE input、MTP model adapter 等が残ってよい。

Gate 5 には各 adapter の役割、呼出し元、owner/view、重複する生成 API、CMake target と include 依存の台帳を渡す。Gate 5 ではこれを整理し、family 側を純粋なモデル構築・ロード・Definition producer に限定する。Backbone/family の統合は Gate 6/7、投機推論 lifecycle の追加統合は Gate 8 に残す。
