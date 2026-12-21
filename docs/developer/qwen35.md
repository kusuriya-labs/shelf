# Qwen3.5 ホストランタイム → カーネル呼び出し配線

Qwen3.5 の推論を実際に走らせる、ホスト側ランタイムから GPU カーネルの起動までの全経路を記録する。
「どうすれば速く書けるか」のための実装マップであり、抽象層の説明ではない。

コード:

- `src/shelf/runtime/executor.hip`
- `src/shelf/inference/execution/program_executor.hip`
- `src/shelf/inference/execution/optimized_dispatch.hip`
- `src/shelf/kernels/correctness/model_dispatch_correctness.hip`
- `src/shelf/models/qwen35/model/lower_to_primitives.cpp`
- `src/shelf/runtime/program/program.cpp`
- `include/shelf/runtime/program/program.h`
- `include/shelf/runtime/program/kernel_id.h`

---

## 1. 実行パスの全体像

2つのパスが同居する。

- **Correctness** : 1 dispatch ごとに `KernelId` ごとに特殊化されたカーネル `model_dispatch_kernel<Id>` を1回 launch し、op 単位で対応する `detail::exec_*` を実行する。実装は `correctness/detail/*.inc` に分割し、単一 TU に include する。`PAGED_ATTENTION` は 32 lane の wave 協調ループで実行する。
- **Optimized(Auto)** : 各 dispatch を op ごとの専用 launcher で実行する。単体 launcher は 1 dispatch を消費する。

モードは環境変数 `SHELF_QWEN35_KERNEL_MODE` で決まる。

- 未設定 / `auto` → `Auto`（optimized 優位、失敗時は correctness にフォールバック）
- `correctness` → 常に correctness
- 他 → エラー

`read_kernel_mode()` が読む。

optimized カーネルは各 launcher 内で shape / dtype / preshuffle contract を検証し、非対応なら `NotApplicable` を返す。その dispatch は correctness 経路で走る。

```
submit_batch
  └─ submit_co_batch                (executor.hip)
       ├─ validate / row layout / request descriptor
       ├─ KV・GDN reservation (reserve → commit/rollback/poison)
       ├─ DeviceBatchContext build + upload
       ├─ row bucket 解決 + program resolve
       ├─ (SHELF_HIP_GRAPH) graph capture/launch
       └─ launch_host_backend
            └─ execute_program      (program_executor.hip)
                 ├─ [Auto] try_launch_optimized   (optimized_dispatch.hip)
                 │    └─ 1 dispatch を消費
                 └─ [fallback] launch_host_binding
                      └─ fill_staging_image + launch_model_dispatch_correctness
                           └─ model_dispatch_kernel<Id><<<64, 256>>>
                                └─ 各 __device__ exec_*（detail/*.inc）
complete_batch                    (executor.hip)
  └─ event sync → status 確認 → KV・GDN commit
```

### 1.1 attention 出力ゲート

full attention 層の gated query は `q_proj` の出力を head 単位で `[q | gate]` に分割し、
attention 出力に sigmoid を掛けてから `o_proj` へ渡す。活性は常に sigmoid で、
model config からは変わらない。

```
attn = attention(q_norm(rope(q)), k_norm(rope(k)), v)
out  = o_proj(attn * sigmoid(gate))
```

### 1.2 出力ゲートの活性

2つのゲートはどちらも**固定**で、config key では変わらない。

| ゲート | 活性 | 参照実装 |
| --- | --- | --- |
| full attention の output gate | `attn * sigmoid(gate)` | `Qwen3_5Attention` |
| GDN の gated RMSNorm | norm → weight 掛け算 → `* silu(gate)` | `Qwen3_5RMSNormGated`（`activation = "silu"`） |

`text_config.output_gate_type` を宣言していても Shelf は読まない
（transformers の Qwen3.5 / Qwen3-Next modeling はこの key を参照しない）。
GDN の gate を config で切り替えると、この key を持たない checkpoint
（Qwen3.5-9B など）で gate が sigmoid になって生成が壊れる。経緯・実測・再現手順は
[../research/20261104/bf16_9b_gdn_divergence.md](../research/20261104/bf16_9b_gdn_divergence.md)。
`test_qwen35_lowering_contract` が GDN の z gate が SiLU であること（および GDN のみの
graph に Sigmoid が現れないこと）を固定する。

---

## 2. 初期化経路（`build_model_definition` / `plan_model_executor` / `create_executor_from_plan` / `create_model_executor`）

- `Result<ModelDefinition> build_model_definition(const Qwen35Model&, const ExecutorConfig&)`
  （family の graph lowering と、解決済み `ExecutorConfig` の確定だけを行う）
- `Result<ExecutorPlan> plan_model_executor(const Qwen35Model&, uint32_t, const ExecutorConfig&)`
  （`build_model_definition` の結果を共通 `plan_executor(ModelDefinition&&, uint32_t)` に渡し、
  host 上の `build_program_set` と `arena_bytes` の確定を行う）
- `Result<Executor> create_executor_from_plan(const ExecutorPlan&, const Qwen35Model&, SequenceSlotPool&, GdnStatePool&, PagedKVPool&, gpu::GpuArena&)`
  （KV pool 確定後に GPU / arena を確保する）
- `Result<Executor> create_model_executor(const Qwen35Model&, SequenceSlotPool&, GdnStatePool&, PagedKVPool&, gpu::GpuArena&, const ExecutorConfig&)`
  （上記 2 段の合成ラッパー）

### 2.1 検証

- `config.max_batch_rows` / `max_scheduled_requests` が > 0
- `kv_pool.dtype()` が `BF16` か `FP8_E4M3`
- FP8 時は body/scale の要素数と device 一致
- GDN state pool 幾何（`GdnStatePoolLayout`）と一致
- KV pool 幾何（attention 層数 / kv_heads / head_dim）と一致

### 2.2 アロケーション

`gpu::GpuArena` から連続アロケーション（`allocate_contiguous_tensor`）で割る。

- `input_ids` : `{N}` int32（N = max_batch_rows）
- `output_hidden` : `{R, H}` bf16
- `logits` : `{R, V}` f32
- `sampled_tokens` : `{R}` int32
- `execution_status` : `{1}` u32（0 に初期化）
- GDN state pool と KV pool の層数は `shelf::qwen35::count_layer_topology(text_config)`
  から決める。load 側の位相規則（`layer_is_gdn`）と同じ単一規則なので、
  `layer_types` を宣言しない checkpoint でも load 済みの層構成と pool が食い違わない
- execution workspace : `max(各 bucket の workspace.total_bytes) + 8192 * 4`（scratch 付き）
- host staging : `host_request_staging` / `host_pending_staging` / `host_sampled_staging`（pinned）

### 2.3 Lowering → Program

```
lower_qwen35_to_primitives(text_config, weights)
  → PrimitiveGraph + WeightSlot[] + StaticParameterSlot[]
build_program_set(graph, weights, params, DECODE, opts)
  → ProgramSet（R16..R8192 の10 bucket を1つずつ build）
```

- `opts.validate_workspace = true`
- `opts.max_token_rows = N`
- `opts.max_output_rows = R`
- 実行クラスは `DECODE` のみ（1つ）
- GDN / gated attention の geometry validation と Graph emit は
  `models/qwen35/model/` 配下の専用 builder（`gdn_geometry.h` / `gated_attention_geometry.h` / `gdn_lowering.h` / `gated_attention_lowering.h` / `block_lowering.h` / `head_lowering.h`）が直接所有し、モデル構造非依存の `Emitter`・`geometry_check`・`weight_slot` のみ `models/common/` を参照する。

### 2.4 定数テーブルと staging アップロード

- `upload_host_weight_table` : WeightSlot テーブルを device に up（`validate_host_weight_slot` で検証）
- `upload_host_parameter_table` : StaticParameterSlot テーブルを device に up
- `program_staging_meta` : 各 bucket の workspace ranges / states を device に up（15 バイトアライメント）
- `dispatch_staging` / `host_dispatch_staging` : 最大 staging byte 分の device/pinned 確保
- `staging_pool` : 各 (bucket, binding) ごとに offset/bytes/uploaded を保持する pool。1 回アップロードで再利用。

### 2.5 Static YaRN（`EffectiveRopeProfile`）

`--rope-factor auto | 1 | 2 | 4` は `EffectiveRopeProfile`（`include/shelf/models/qwen35/model/rope_profile.h`）に解決され、`ExecutorConfig.rope_profile` → `Qwen35LowerOptions.rope_profile` → `RoPENode` → `DispatchBinding.scalar_a`（attention factor）として実行経路に伝わる。解決は起動時に 1 回だけ行い、以後不変とする。

- 解決の入力は `<model_dir>/config.json` の `text_config.rope_parameters` と CLI。`rope_type` は `default` / `yarn` のみ受理し、それ以外は起動失敗する。
- `auto` は checkpoint の `rope_type` に従う（`yarn` なら config の factor、`default` なら Native）。CLI の `1 | 2 | 4` は checkpoint の指定より優先する。
- YaRN の `original_max_position_embeddings` は `rope_parameters` の値、無ければ `text_config.max_position_embeddings` を使う。
- `attention_factor` は config の明示値、無ければ `1 + 0.1 * ln(factor)`。`beta_fast` / `beta_slow` / `truncate` の既定は 32 / 1 / true。
- `--max-seq-len` の上限は `min(original_len * factor, 1048576)`。Native は `original_len`。
- 長文 E2E の検証対象は 2x（524,288）までとする。4x は起動と RoPE の実装までを対象とし、
  1M 級の E2E は行わない。1M 超を対応済みとして扱わない。
- YaRN 選択中も speculative decoding（`--dflash2-model-dir`）を使える。Drafter は target の factor や attention factor を継承せず、DFlash2 checkpoint の `rope_theta` と `rope_type=default` で独立に RoPE を適用する。
- 逆周波数 table は YaRN 時に `launch_rope_inv_freq_yarn_init`、Native 時に `launch_rope_inv_freq_init` で 32 要素の double を生成する。

解決結果の同一性は経路ごとに次の契約で保証する。

- **local load**: profile は compute プロセスが `<model_dir>/config.json` から独立に解決する。local load と TP load で同じ `ROPE profile:` 行と同一の生成結果になることを確認済み。
- **TP**: 1 プロセスで単一の profile を解決し、`TpCoordinatorConfig` → `TpRankRuntimeConfig` → `ExecutorConfig` へ複製する。したがって rank 間で profile がずれる経路は存在しない。TP の KV 容量は rank ごとの arena の余りから決め、`max_seq_len + 1` が入らない場合は起動を拒否する。
- **KV 容量計画**: `--rope-factor` は `required_pages` / `kv_page_bytes` に寄与しない。必要な最小ページ数は `--max-seq-len` で決まり、残りは arena の余りで決まる。
- **PrefixCache**: キーはトークン列のみで rope 識別子を含まないが、factor はプロセス起動時に固定され、キャッシュはプロセスローカルであるため、異なる factor 間で KV を流用する経路は存在しない。prefix の保存は prefill 位置が `page_tokens` の倍数のときに限られ、復元は保存済み prefix より長いプロンプトに限る。
- **server**: `--rope-factor` は `build_compute_argv` で子 compute へ転送し、入力長検証（`context length exceeded`）は factor と独立に `--max-seq-len` で判定する。

---

## 3. PrimitiveGraph → Program（`build_program`）

`build_program(graph, weights, bucket, execution_class, options)` が graph のノードを `DispatchBinding` に変換する。

### 3.1 ノード → KernelId 対応表（`emit_node`）

| PrimitiveKind | KernelId | 備考 |
|---|---|---|
| `EMBEDDING_LOOKUP` | `EMBEDDING_LOOKUP` | weight_index 付き |
| `LINEAR` | `LINEAR_BF16` / `LINEAR_FP8_FINEGRAINED` | `MatrixEncoding` で分岐（bf16=0, fp8 fine-grained=1） |
| `RMS_NORM` | `RMS_NORM` | eps / group_size / parameter_index |
| `RESIDUAL_ADD` | `RESIDUAL_ADD` | 2入力 |
| `SPLIT` | `SPLIT` | head_dim / layout flag |
| `SILU` / `SIGMOID` / `L2_NORMALIZE` / `ROPE` / `SCALE` | 同名 KernelId | scalar/rotary/group 付き |
| `MUL` / `SWIGLU` | `MUL` / `SWIGLU` | 2入力 |
| `CONCAT` | `CONCAT` | 2入力。`input_shape_a.features` を group_size に |
| `KV_APPEND` | `KV_APPEND` | state（KV_CACHE）を descriptor_slot として登録 |
| `PAGED_ATTENTION` | `PAGED_ATTENTION` | scale / head_dim / KV state |
| `STATEFUL_CAUSAL_CONV1D` | `STATEFUL_CAUSAL_CONV1D` | GDN_CONV_STATE を登録 |
| `GDN_RECURRENCE` | `GDN_RECURRENCE` | GDN_RECURRENCE_STATE + dt_bias / a_log parameter |
| `OUTPUT_GATHER` | `OUTPUT_GATHER` | |
| `SAMPLING` | `SAMPLING` | vocab_size を rotary_dim に |

### 3.2 アクティベーション量子化の挿入

`LINEAR` が量子化 weight（fp8）の場合、weight encoding に伴い、入力値に対してアクティベーション量子化 dispatch を自動挿入する。

- 挿入される KernelId: `ACTIVATION_QUANTIZE_FP8_FINEGRAINED`
- group_size = 32
- `activation_kp` / `activation_max_rows` / `code_stride` / `scale_stride` を `Int8ActivationWorkspaceLayout::make(k_padded, max_rows)` で設定する。`k_padded` は `activation_k_padded(encoding, k)`（fp8 は 128）
- 同一入力への複数 LINEAR が共通 workspace を使う場合（`activation_ws_by_input` で管理）は `k` / `k_padded` が一致するか検証

bf16 linear（非量子化）はアクティベーション量子化を挟まず、通常に `input_slots[0]` を使う。

### 3.3 state の登録

`KV_APPEND` / `PAGED_ATTENTION` / `STATEFUL_CAUSAL_CONV1D` / `GDN_RECURRENCE` は `register_state` で state を Program に登録し、`descriptor_slot = slot + 1` として binding に入れる。

GDN の conv state は bf16、recurrent state は fp32（`GdnStateScalar = float`）で保持する。
recurrence の matrix 演算は fp16 WMMA
（`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`）で行い、`kLossy=true`（既定、`SHELF_GDN_RECURRENCE_EXACT=0`）は
hi 項 1 回、`kLossy=false`（`SHELF_GDN_RECURRENCE_EXACT=1`）は hi/lo の 4 項で積む。
lossy 経路の prefill（`max_request_rows >= 2`、詳細条件は §7.4）では chunked prefill（並列 `prep` + 逐次 `scan`）を使用する。

### 3.4 workspace layout（`finalize_layout`）

- workspace 用 `ValueBinding` と activation workspace を、ライフタイム（first/last command）で管理
- `first_command` 昇順、同順位は byte 数降順にソート
- 空きブロック（`FreeBlock`）を best-fit（収まる最小ブロック）で再利用（`no_workspace_reuse` 無効時）
- `kWorkspaceAlignment = 256` でアライン
- 結果を `plan.workspace.ranges` に書き、value / activation workspace の `workspace_slot` をセット
- `validate_workspace` 時は重複 lifetime を検出

### 3.5 ProgramSet

`build_program_set` は R16 / R32 / R64 / R128 / R256 / R512 / R1024 / R2048 /
R4096 / R8192 の 10 bucket に対して `build_program` を呼ぶ。`ProgramSet::kRowBucketCount = 10`。
最上位 bucket が prefill chunk の上限であり、serve の `max_num_batched_tokens` もここで
clamp される（R8192 = 参照実装の CHUNK と同じ 8192 行）。

---

## 4. バッチ実行経路（`submit_co_batch` / `complete_batch`）

### 4.1 `submit_co_batch`

1. `active_submission_id != 0` なら in-flight バッチ存在でエラー
2. `validate_scheduled_batch(batch, max_num_batched_tokens, max_scheduled_requests)`
3. 各 request について:
   - `PendingRequestCommit`（sequence / handle / committed_tokens）
   - `DeviceRequestDescriptor` staging（request_handle / row_begin / row_count / prefix_length / sequence_length / execution_class / compute_logits / output_index）
   - `compute_logits` なら `output_index` を採番し、sampling する request 数は sampled count として保持
   - `DECODE` / `SPEC_VERIFY` / `PREFILL` ごとに count
4. 各 request の `reserve_sequence_append`（失敗時は rollback）
5. `DeviceBatchContext` を構築:
   - `actual_rows` = N
   - `num_requests` = R
   - `num_outputs` / `num_decode_requests` / `num_verify_requests` / `num_prefill_requests`
   - `token_ids` / `requests` / `row_sequence_slots` / `row_positions` / `output_rows`
6. row bucket 解決: `resolve_row_bucket(N)` → `bucket_m = row_bucket_limit(bucket)`
7. `program_set.resolve(bucket)` で Program を取得
8. `BatchExecutionOutput`（output_hidden / logits / sampled_tokens の slice）
9. `hipEventCreateWithFlags`（`hipEventDisableTiming`）で done イベント確保
10. `SHELF_HIP_GRAPH` 有効時、`graph_cache` がある bucket に対しては capture / launch を試行
    - 既存 graph があるなら `hipGraphLaunch`
    - 無いなら `hipStreamBeginCapture` → `enqueue_batch` → `hipStreamEndCapture` → `hipGraphInstantiate` → `hipGraphLaunch`
    - Qwen3.5 系 DFlash2 target の verify は [DFlash2 の Graph キャッシュ](dflash2.md#graph-cache) の条件に従う
    - tree verify は行ごとの committed end と ancestor / parent / RoPE の device 配列を使い、各 round で内容を更新する。行数と配列 pointer、GDN history / compact log の条件が一致する graph を再利用する
    - 複数 request、DFlash2 target 以外の stochastic verify、QSA / PLE history、TP schedule、および未対応の tree metadata は通常経路で実行する
    - 失敗時は `graph_failed = true` にして fallback
11. `enqueue_batch`（通常経路）:
    - `upload(input_ids, token_src, N * sizeof(int32_t))`
    - `upload(bctx_token_ids, ...)`
    - `upload(bctx_requests, staging, R * sizeof(DeviceRequestDescriptor))`
    - `upload(executor.batch_context, ctx_src, sizeof(host_ctx))`
    - `launch_prepare_batch_descriptor`
    - `launch_host_backend`
12. `active_submission_id = submission_id`、`gpu_started = true`
13. `hipEventRecord(done, stream)`

### 4.2 `complete_batch`

1. `pending.done != nullptr` を確認
2. `pending.submission_id` が `active_submission_id` と一致
3. `hipEventSynchronize(done)`
4. `hipEventDestroy(done)`
5. `hipMemcpy` で `execution_status` を読み、`ProgramStatus::COMPLETE` 以外なら poison + エラー
6. 各 commit について `validate_sequence_append_commit`
7. 各 commit について `commit_sequence_append`
8. `active_submission_id = 0`、`BatchExecutionOutput` を返す

---

## 5. `execute_program` ループ

`Status execute_program(const Program&, HostExecutionContext&, hipStream_t)`

1. `error_word` を `hipMemsetAsync` で 0 に初期化
2. `read_kernel_mode()` でモード取得
3. `for i in 0..program.dispatches.size()`:
   - `OpDumpTimer`（`SHELF_OP_DUMP` 有効時）
   - `semantic_timing_start`（`SHELF_QWEN35_PERF_TIMING` 有効時）
   - `record_logical_dispatch(kernel_id)`
   - **Auto モード**（単体 launcher を試す）:
     - `try_launch_optimized(program, i, ctx, stream)`
     - `Launched` なら `record_optimized_dispatch(kernel_id)` して 1 dispatch 消費、`++i` で継続
     - `NotApplicable` なら fallthrough
   - **fallback**:
     - value が `GROUPED_ROWS` 領域に触れていれば `Status::unsupported`（interpreter は group
       行数を数えられない。）
     - `launch_host_binding(binding, program, ctx, stream)`
     - `record_fallback_dispatch(kernel_id, rows)` / `record_physical_launch(1)`
     - `semantic_timing_finish`（`SemPath::Correctness`）
     - `i++`

このループが correctness path へ落ちたかを見る唯一の地点であり、`decode_perf_stats.h` の
kernel 単位 counter（`logical` / `optimized` / `fallback`）はその 1 箇だけで更新される。
不変式は `logical == optimized + fallback`（kernel 毎）。optimized kernel が inline の
generic 版へ下がった件数は `degraded` に別建てで、correctness fallback には含めない。
`SHELF_QWEN35_PERF_STATS=1` の dump JSON が kernel 名つきの内訳と `fallback_rows` の
min / max を出す。

---

## 6. Correctness パス（`launch_host_binding`）

`Status launch_host_binding(const DispatchBinding&, const Program&, HostExecutionContext&, hipStream_t)`

1. `batch_context` / `scratch` / `error_word` の存在確認
2. `staging_section_offsets(nval)` で staging 内の offset を取得
3. **staging pool 経路**（`SHELF_HIP_GRAPH` 有効時、staging pool が device にアップロード済み）:
   - `ctx.staging_pool->slot(bidx, bindx)` で slot を取得
   - `uploaded[slot] == 0` なら `fill_staging_image` で host staging に書き、`hipMemcpyAsync` で device に up、`hipStreamSynchronize`、`uploaded[slot] = 1`
   - `stream_capturing` 中は pool upload を禁止
4. **通常 staging 経路**（pool なし）:
   - `fill_staging_image` で host staging に書き
   - `hipMemcpyAsync` で device に up
   - `stream_capturing` 中は禁止
5. `DeviceProgramView prog_dev` を device staging から読み
   - `values` / `value_count` / `weight_table` / `parameter_table` / `workspace_ranges` / `states` / `workspace_base`
6. `launch_model_dispatch_correctness(prog_dev, binding, batch_context, model_state, scratch, error_word, stream)`
7. `via_pool` でない、`sync_each_op`、または `EMBEDDING_LOOKUP` のとき `hipStreamSynchronize`

### 6.1 `fill_staging_image`

host staging に `DispatchBinding` / `DeviceValueBinding[]` / `StagingProgramRefs` を書き込む。

- 各 input/output について `plan.find_value(vid)` で `ValueBinding` を取得し、`DeviceValueBinding` にコピー
- `EXTERNAL_INPUT` / `EXTERNAL_OUTPUT` は `ctx.external_inputs[slot]` / `ctx.external_outputs[slot]` を offset に
- `WORKSPACE` は `found->offset` をそのまま使う
- `StagingProgramRefs` に `ranges` / `states` をセット
- `DeviceProgramView` に `values` / `weight_table` / `parameter_table` / `workspace_ranges` / `states` / `workspace_base` をセット

### 6.2 `model_dispatch_kernel<Id>` と `launch_model_dispatch_correctness`

```
constexpr uint32_t kDispatchBlocks = 64;
template <KernelId Id>
__global__ void model_dispatch_kernel(
    DeviceProgramView prog,
    DispatchBinding binding,
    DeviceBatchContext* ctx,
    ModelDispatchStateView state,
    float* scratch,
    uint32_t num_blocks,
    uint32_t* error_word)
```

- `env.scratch = scratch + blockIdx.x * kScratchRowCapacity`
- `binding.kernel_id` を host 側の switch で解決し、`model_dispatch_kernel<Id>` として launch する
- 各特殊化は該当する `detail::exec_*` のみを呼び、`ProgramStatus::COMPLETE` 以外なら `atomicCAS(error_word, ...)`

### 6.3 `detail::exec_*`（family 別実装）

`KernelId` ごとに `detail::exec_*` を呼び分ける。各実装は
`correctness/detail/*.inc`（elementwise / normalization / linear / attention / gdn /
embedding / output）に置き、`model_dispatch_correctness.hip` が単一 TU に include する。
1 ファイルに複数の KernelId 実装を置いてよい（実装 family 単位）。
`PAGED_ATTENTION`（BF16 / FP8 KV）は 32 lane の wave 協調ループで Q・KV・online softmax を分担する。

---

## 7. Optimized パス

Auto モードでは `execute_program` が単体 launcher を試す。

### 7.1 単体 launcher の dispatch 順序

`try_launch_optimized` は以下のように分岐する（先着順）。

1. `EMBEDDING_LOOKUP` → `try_launch_embedding`
2. `SAMPLING` → `try_launch_sampling`
3. `ACTIVATION_QUANTIZE_FP8_FINEGRAINED` → `try_launch_activation_quantize`
4. `LINEAR_FP8_FINEGRAINED` → `try_launch_linear_fp8`
5. `LINEAR_BF16` → `try_launch_linear_bf16`
6. `RMS_NORM` → `try_launch_rmsnorm`
7. `ROPE` → `try_launch_rope`
8. `OUTPUT_GATHER` → `try_launch_output_gather`
9. `L2_NORMALIZE` → `try_launch_l2_normalize`
10. `SPLIT` → `try_launch_elementwise`
11. `KV_APPEND` → `try_launch_kv_append`
12. `PAGED_ATTENTION` → `try_launch_paged_attention`
13. `STATEFUL_CAUSAL_CONV1D` → `try_launch_gdn_conv1d`
14. `GDN_RECURRENCE` → `try_launch_gdn_recurrence`
15. `SIGMOID` / `RESIDUAL_ADD` / `SWIGLU` / `SILU` / `MUL` / `SCALE` / `CONCAT` → `try_launch_elementwise`
16. 他 → `NotApplicable`

`OptimizedLaunchResult.kind` は `Launched`（1 dispatch を消費して launch した）または `NotApplicable`（単体 launch 不成立、fallthrough）。

### 7.3 単体カーネル

- **embedding**: `try_launch_embedding`
- **sampling**: `try_launch_sampling`
- **activation quant**: `try_launch_activation_quantize`（E4M3 量子化）
- **linear**: `try_launch_linear_fp8` / `try_launch_linear_bf16`
- **rmsnorm**: `try_launch_rmsnorm`
- **l2_normalize**: `try_launch_l2_normalize`
- **elementwise**: `try_launch_elementwise`（SPLIT / SIGMOID / RESIDUAL_ADD / SWIGLU / SILU / MUL / SCALE / CONCAT）
- **kv_append**: `try_launch_kv_append`
- **paged_attention**: `try_launch_paged_attention`
- **gdn_recurrence**: `try_launch_gdn_recurrence`
- **gdn_conv1d**: `try_launch_gdn_conv1d`
- **rope**: `try_launch_rope` — head_dim=256 / rotary=64 / features%256==0 で pointer/stride aligned かつ inv_freq table が存在するなら専用 pair kernel、でなければ generic kernel を自動選択する。pair と generic は同じ `inv_freq` table を参照し、`cos`/`sin` に `attention_factor` を掛ける。correctness 経路も `DeviceBatchContext.rope_inv_freq` で同じ table と binding の `scalar_a`（attention factor）を参照する。table は `create_model_executor` が model setup 時に 32 要素の double として生成し、`HostExecutionContext.rope_inv_freq` 経由で渡す（rotary_dim=64 前提で table 長は 32 固定、half が 32 を超える geometry では table を使わず theta から計算する）
- **output_gather**: `try_launch_output_gather`

各 launcher は selector（`select_*_implementation` / `select_*_config`）で `Correctness` / `Optimized` を判定し、`Optimized` でなければ `NotApplicable` を返す。量子化 linear は対応 weight が native layout に preshuffle 済みであることも検証する。Tensor Parallel の local geometry は半分の次元になるため、各 selector（`linear_selector` / `paged_attention_selector` / `gdn_recurrence_selector` / `rope_selector` / `kv_append_selector` / `l2_normalize_selector` / `gdn_conv_selector` / `rmsnorm_selector` / `elementwise_selector`）には TP=2 の validated shape を個別に登録する（[multi-gpu.md](multi-gpu.md) の対応範囲を参照）。

`PAGED_ATTENTION` で split-KV を使うかは `plan_paged_attention` の 1 箇所だけが決め、`append_decode_region` はその `splits` を引数で受け取る（region 単位の tree 判定のみ受け手側で行う）。kernel 側の capability（kv dtype ごとに bf16 が `q_per_kv` 4 / 6 / 8、fp8 が 4 / 6）は
`paged_attention_bf16_split_supports` / `paged_attention_fp8_split_supports` を正本とし、planner
（`split_capability`）と kernel の両方がそれを読む。split kernel は capability の無い geometry で `hipErrorInvalidValue` を返す（`hipErrorNotSupported` ではない）。dispatch は `hipErrorNotSupported` だけを correctness fallback へ訳すため、planner が capability を見ずに split を選べば実行は失敗になる。

### 7.4 EXL3-INT8 Prefill 融合（`8a8_rb32_gemmd` + A3）と chunked GDN Prefill

EXL3-INT8（mul24）の均一 4・5・6 ビット重みに対する 256 行以上の dense prefill と GDN 層の prefill では、次の最適化経路を既定で使用する。

- **EXL3-INT8 融合 GEMM（`8a8_rb32_gemmd`）**
  - 実装: `src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip`（`launch_exl3_mul24_prefill_8a8_rb32_gemmd`）、`src/shelf/inference/execution/optimized_dispatch.hip`。
  - 既定モード（`SHELF_EXL3_PREFILL_MODE=rb32`）では、CTA 間 `ctl` 同期付きのオンデマンド重みデコード、128 要素ブロック単位の INT8 スケール `Sa` 直接適用、およびエピローグでの H128 出力回転・`svh` スケール・BF16 パックを単一カーネル `exl3_mul24_prefill_8a8_rb32_gemmd_kernel` に統合する。これにより従来の `rowprepare` / `recon_x4` / `flagged gemm` / `rotate_out_i32_fused` / `reset_slots` の分離起動を廃止している。
  - `SHELF_EXL3_PREFILL_MODE=super64_gemmd` または `legacy` で従来経路へ切り替えられる。
- **EXL3-INT8 A3 融合プロデューサ**
  - 実装: `include/shelf/kernels/fused/exl3/rotate_quantize.h`、`src/shelf/kernels/fused/exl3/rotate_quantize.hip`、`src/shelf/inference/execution/optimized_dispatch.hip`。
  - 既定有効（`SHELF_DISABLE_EXL3_PRODUCER` で無効化可能）。以下の前処理を回転・INT8 量子化（および先頭ブロックでの `ctl` ゼロ初期化）と 1 起動に統合する:
    - `exl3_mul24_norm_rotate_multi_kernel`: Residual Add + `bf16_pf_oneplus` RMSNorm + 最大 3 平面（QKV・GDN `in_proj_qkv`/`in_proj_z`・MLP `gate`/`up`）の回転量子化。GDN の `input_layernorm` のように下流に BF16 消費者（`in_proj_b` / `in_proj_a`）がある場合は、オプショナル出力 `norm_out` へ正規化後 BF16 も同時に書き出す。
    - `exl3_mul24_swiglu_rotate_f4_kernel`: SwiGLU + 回転量子化（`down_proj` 直前）。
    - `exl3_mul24_gdn_norm_gate_rotate_f4_kernel`: GDN norm/gate（SiLU ゲートおよび Sigmoid ゲート双方に対応）+ 回転量子化（`out_proj` 直前）。128 要素ごとの二乗和は標準 RMSNorm と同じ順序で加算し、正規化値を BF16 に丸めてから重みを掛ける。`SHELF_DISABLE_GDN_RQ` で無効化可能。単一 GPU の `super64` dense prefill 経路では `row_prepare.hip` の `launch_exl3_mul24_gdn_norm_gate_rotate_quantize_rowscale` により、スロット初期化後に正規化から行スケール算出までを 1 起動に統合する。
    - `exl3_mul24_attn_sigmoid_mul_rotate_f4_kernel`: Full Attention `sigmoid * mul` + 回転量子化（`o_proj` 直前）。単一 GPU の `super64` dense prefill 経路では `row_prepare.hip` の `launch_exl3_mul24_attn_sigmoid_mul_rotate_quantize_rowscale` により、スロット初期化後に `sigmoid`・`mul`・回転量子化・行スケール算出を 1 起動に統合する。
- **GDN Conv1D + SiLU + Q/K L2 正規化 + Q スケール融合（Prefill）**
  - 実装: `src/shelf/kernels/arch/gdn/conv1d.hip`（`shelf_gdn_conv1d_silu_qk_fused`）、`src/shelf/inference/execution/gdn_conv_dispatch.hip`（`try_launch_gdn_conv1d_silu_qk_fused`）。
  - 非 verify / 非 tree の複数行バッチ（`actual_rows >= 2`、128 ch ヘッド・history 3・整列条件充足時）において、`STATEFUL_CAUSAL_CONV1D → SILU → L2_NORMALIZE(q) → L2_NORMALIZE(k) → SCALE(q)` の 5 dispatch を単一カーネル（1 wave32 = 1 ヘッド、`uint2`/`uint4` ベクトルロード・ストア）へ融合し、conv 出力・SiLU 出力の中間 HBM 往復を省略する。SiLU 出力は BF16 に丸めてから Q/K を正規化する。系列の先頭タイルが旧履歴の読み出しと次回用の 3 行の保存を担当し、後続タイルは入力行から履歴を取る。`SHELF_DISABLE_GDN_CONV_FUSE` で無効化可能。
- **chunked GDN Prefill（`prep` + `scan` 分割）**
  - 実装: `src/shelf/kernels/arch/gdn/recurrence_prefill.hip`（`launch_gdn_recurrence_prefill_chunked`）。
  - `launch_gdn_recurrence_f32_wmma` の lossy 経路（`SHELF_GDN_RECURRENCE_EXACT=0`）で、`SHELF_GDN_PREFILL_CHUNKED` が有効（既定 `1`）、`max_request_rows >= 2`（`SHELF_GDN_PREFILL_CHUNKED_MIN_ROWS`）、`head_k == 128`、`head_v % 64 == 0`、`num_v_heads / key_heads <= 4`、Q/K の 16 バイトアライン、および作業領域 1 セグメント内のリクエスト当たりの割当（`seg_rows >= 64`）を満たすときに使用する。
  - 64 トークン単位の WY 表現を、全チャンクを並列に処理する `prep` と、状態を引き継ぐ `scan` に分ける。`max_request_rows >= 256` の高速版は Q を 16 行ずつ 4 回に分けて読み、K と Q の LDS アドレスに XOR を適用する。`prep` の LDS は 21,008 B で、64 KiB の LDS に最大 3 ブロックが収まる。4 個の Wave32 がそれぞれ 16×16 の対角ブロックを FP32 の前進代入で反転する。その結果を 32×32、64×64 の順に結合し、上三角を中間積の保存に使う。作業領域には逆行列 `T` の FP16 上位・残差と、因果マスク適用後の `sc` を下三角の 16×16 ブロックに限って書く。
  - `scan` は各スレッドブロックに 128×64 の状態を持ち、高速版の `T@z` と `sc@D` は現在のブロック行の対角までを読む。`max_request_rows <= 255` の高精度版は K、Q、状態、T、z、sc、D を上位と残差に分けた 3 項の WMMA で計算する。FP16 変換で非有限値を検出した場合は当該チャンクの出力と状態を確定する前に、そこからセグメント末尾まで因果順の FP32 計算に切り替える。
  - 作業領域は 1 セグメント最大 1,024 行。実行コンテキストの EXL3 一時領域（`exl3_accum` と `exl3_dense` の大きい方）を優先して借用し、収まるまでセグメント行数を半減する。借用できない場合は同一ストリームの `hipMallocAsync` と `hipFreeAsync` を使う。Graph 収録中に追加確保が必要な場合やメモリ不足時は `v32` を使う。投機検証、木状の検証、履歴を保存する実行にはそれぞれの専用経路を使う。
- 統合検証・品質・実測の詳細は [../research/20261202/prefill_ab_merged_verify.md](../research/20261202/prefill_ab_merged_verify.md)・[../research/20261202/exl3_prefill_core_opt.md](../research/20261202/exl3_prefill_core_opt.md)・[../research/20261202/qwen38_gdn_prefill_opt.md](../research/20261202/qwen38_gdn_prefill_opt.md) を参照。

---

## 8. KernelId 一覧

`enum class KernelId : uint32_t`:

| 値 | 名前 |
|---|---|
| 0 | `EMBEDDING_LOOKUP` |
| 1 | `LINEAR_BF16` |
| 2 | `RMS_NORM` |
| 3 | `RESIDUAL_ADD` |
| 4 | `SPLIT` |
| 5 | `SILU` |
| 6 | `SIGMOID` |
| 7 | `MUL` |
| 8 | `SWIGLU` |
| 9 | `ROPE` |
| 10 | `L2_NORMALIZE` |
| 11 | `SCALE` |
| 12 | `KV_APPEND` |
| 13 | `PAGED_ATTENTION` |
| 14 | `STATEFUL_CAUSAL_CONV1D` |
| 15 | `GDN_RECURRENCE` |
| 16 | `OUTPUT_GATHER` |
| 17 | `SAMPLING` |
| 18 | `ACTIVATION_QUANTIZE_FP8_FINEGRAINED` |
| 19 | `CONCAT` |
| 20 | `LINEAR_FP8_FINEGRAINED` |
| 21 | `VERIFY_ACCEPT` |

カウントの正本は `KernelId::COUNT`（`include/shelf/runtime/program/kernel_id.h`）である。

---

## 9. 重みエンコーディング

`WeightSlot.encoding`:

| 値 | 意味 | 条件 |
|---|---|---|
| 0 | BF16 | `device_ptr` あり、`codes` / `scales` なし |
| 1 | FP8 fine-grained（E4M3 codes + block 128x128 F32 scale） | `codes` + `scales` あり、`device_ptr` なし、`k_padded % 128 == 0` |

`validate_host_weight_slot` がこの制約を検証する。

Tensor Parallel の rank-local weight と execution は
[multi-gpu.md](multi-gpu.md) を参照
（plan builder は `include/shelf/models/qwen35/weights/tensor_parallel_plan.h`）。

weight の load 時 logical TP partition（`WeightLoadOptions.partition_plan`）は
model 層の plan builder（`include/shelf/models/qwen35/weights/tensor_parallel_plan.h`）
が生成し、generic weights layer が
`global canonical → partition → preshuffle` の順で適用する。
現行 single-GPU lowering は global geometry を前提とするため、
Qwen35 の top-level load path は partition plan を
`Status::unsupported` で拒否する。contract は
[tensor_partition.md](tensor_partition.md) を参照。

---

## 10. 関連ファイル索引

### 初期化 / バッチ

- `src/shelf/runtime/executor.hip`
  - `create_model_executor`
  - `submit_co_batch`
  - `complete_batch`
  - `launch_host_backend`

### 実行

- `src/shelf/inference/execution/program_executor.hip`
  - `execute_program`
  - `launch_host_binding`
  - `fill_staging_image`
  - `upload_host_weight_table`
  - `upload_host_parameter_table`

### Optimized

- `src/shelf/inference/execution/optimized_dispatch.hip`
  - `try_launch_optimized`
  - `try_launch_embedding` / `try_launch_sampling` / `try_launch_activation_quantize`
  - `try_launch_linear_fp8` / `try_launch_linear_bf16`
  - `try_launch_rmsnorm` / `try_launch_l2_normalize` / `try_launch_elementwise` / `try_launch_rope`
  - `try_launch_kv_append` / `try_launch_paged_attention` / `try_launch_gdn_conv1d` /
    `try_launch_gdn_recurrence` / `try_launch_output_gather`
  - `try_launch_exl3_norm_prefill_multi` / `exl3_mul24_prefill_mode`
  - `read_kernel_mode`
- `src/shelf/kernels/optimized/linear/exl3_family/mul24/prefill_super64.hip`
  - `launch_exl3_mul24_prefill_8a8_rb32_gemmd`
- `src/shelf/kernels/fused/exl3/rotate_quantize.hip`
  - `exl3_mul24_norm_rotate_multi_kernel` / `exl3_mul24_swiglu_rotate_f4_kernel` /
    `exl3_mul24_gdn_norm_gate_rotate_f4_kernel` / `exl3_mul24_attn_sigmoid_mul_rotate_f4_kernel`
- `src/shelf/kernels/arch/gdn/recurrence_prefill.hip`
  - `launch_gdn_recurrence_prefill_chunked`（`shelf_gdn_prefill_prep[_hp]` / `shelf_gdn_prefill_scan[_hp]`）。非有限値を検出した場合は同じ scan カーネル内で該当チャンクの先頭から逐次計算に切り替える。

### Correctness

- `src/shelf/kernels/correctness/model_dispatch_correctness.hip`
  - `model_dispatch_kernel<Id>`（`KernelId` 別特殊化カーネル）
  - `launch_model_dispatch_correctness`（演算ごとのカーネルを選択）
- `src/shelf/kernels/correctness/detail/`
  - `dispatch_env.h`（`ModelDispatchEnv` / `ResolvedValue` / 共通 helper）
  - `elementwise.inc` / `normalization.inc` / `linear.inc` / `attention.inc` /
    `gdn.inc` / `embedding.inc` / `output.inc`（実装 family 単位の fragment）
- `src/shelf/kernels/correctness/standalone/`
  - kernel 単体テスト用の参照実装

### Lowering / Program

- `src/shelf/models/qwen35/model/lower_to_primitives.cpp`
  - `lower_qwen35_to_primitives`
- `include/shelf/models/qwen35/model/`（Qwen3.5 専用 builder）
  - `gdn_geometry.h` / `gated_attention_geometry.h` / `gdn_lowering.h`（`emit_gdn`） /
    `gated_attention_lowering.h`（`emit_gated_attention`） / `block_lowering.h` / `head_lowering.h`
- `include/shelf/models/common/`（モデル構造非依存ヘルパー）
  - `geometry_check.h` / `emitter.h` / `weight_slot.h` / `rope_profile.h` / `looped_adapter_io.h` / `tensor_partition.h`

### Weights / Config

Qwen3.5 の config・weight・validation・TP plan は `shelf::qwen35` が直接所有する。

- `include/shelf/models/qwen35/model/qwen35_config.h` / `src/shelf/models/qwen35/model/qwen35_config.cpp`
  - `Qwen35TextConfig`（`DenseFfnConfig ffn;` を含む完結構造体）
  - `read_qwen35_text_config`：`intermediate_size` 必須。`num_experts` を宣言する
    config は dense ではないので拒否する。routed expert identity を宣言する config も
    拒否する（expert 数キーがこの build の語彙と違う綴りの場合に、dense として受理して
    expert tensor を取りこぼさないため）。identity gate は `shelf::models::gate_model_identity` を使う
- `include/shelf/models/qwen35/weights/dense_ffn_weights.h`
  - `DenseFfnWeights{gate, up, down}`
- `include/shelf/models/qwen35/weights/model_weights.h`
  - `Qwen35LayerWeights`（layernorm / attention / GDN + `DenseFfnWeights ffn`）
  - `Qwen35MtpWeights`（1 層分の full attention backbone + dense FFN + fc + norms）
  - `Qwen35ModelWeights`（embed / lm_head / final norm / `layers` / `mtp`）
  - `Qwen35LoadOptions : shelf::weights::ModelLoadOptions`
    （`load_mtp_layers` / `vocab_parallel_lm_head` は dense 固有）
- `src/shelf/models/qwen35/weights/model_weights.cpp`
  - Qwen3.5 の embed / lm_head / final norm・各層 attention / GDN / dense FFN・MTP のロードを完結所有する
  - BF16 (plain safetensors) 経路の LM head は `model.language_model.lm_head.weight` を
    優先し、無い場合は `lm_head.weight` を読む（HF は出力 head に prefix を付けない）。
    quantized 経路と同じ別名規則
  - 行列は row-major `[out, in]` の bf16 そのまま（preshuffle はしない）。small vector の
    dtype が checkpoint 側で F32（`linear_attn.norm.weight`、`linear_attn.A_log` など）でも、
    GDN kernel が bf16 を読むため **bf16 へ変換して**ロードする。layernorm 系は
    `load_bf16_or_f32_tensor` で f32 のまま保持する。層 0 の GDN tensor について
    byte 一致を実 checkpoint で検証するのは `test_qwen35_mtp_weight_real`
- `include/shelf/models/qwen35/model/qwen35_model.h` / `src/shelf/models/qwen35/model/qwen35_model.cpp`
  - `validate_qwen35_weights(weights, Qwen35TextConfig)`：
    model-level / layer-body invariant に加え、
    gate / up = `[intermediate, hidden]`、down = `[hidden, intermediate]`、
    MTP block（backbone・FFN・fc・3 norms）を検査する。partition を考慮するので
    TP rank の weight でも成立する
- `src/shelf/runtime/program/program.cpp`
  - `build_program`
  - `build_program_set`
  - `emit_node`
  - `finalize_layout`

### 定義

- `include/shelf/runtime/program/program.h`
  - `Program` / `ProgramSet` / `DispatchBinding` / `WeightSlot`
- `include/shelf/runtime/program/kernel_id.h`
  - `KernelId` enum

### Looped Adapter（後付け中間層ループ + `<think>` ゲート付き LoopCD-Hidden）

- `include/shelf/runtime/loop_gate.h` / `include/shelf/models/qwen35/model/looped_adapter.h` / `src/shelf/models/qwen35/model/looped_adapter.cpp`
  - `LoopedAdapterWeights` は `ckpt_*.json` と `ckpt_*.safetensors` を読み込み、slot clamping（$\hat{p} = \min(e, T_{\max}-2)$, $\hat{q} = \min(T-2-e, T_{\max}-2)$）をロード時に解決した上で、WorkspaceEntry ゲート（$\tanh(g_{\text{state}})$ / $g_{\text{mix}}$）・CrossPassMixer ゲート（$\gamma$ / $\delta\kappa$）・rank-16 LoRA pass ゲートを F32 静的パラメータ、低ランク射影行列を BF16 `MatrixWeight` として GPU arena へ配置する。
- `src/shelf/models/qwen35/model/lower_to_primitives.cpp`
  - `loop_depth == 1`（およびアダプタ未指定時）は従来と同一の単一パス lowering を生成する。
  - `loop_depth >= 2` では Prelude (`[0, core_start)`) の出力を `anchor` として保持し、Core (`[core_start, core_end)`) を $T$ 回反復する。各パスごとに独立した KV / GDN 状態スロット（`attention_layers + (T-1) * core_attn`、`gdn_layers + (T-1) * core_gdn`）を割り当て、追加パス先頭で `LoopedWorkspaceEntryNode`、各 Core 層前で `LoopedCrossPassMixerNode`、対象 linear 後へ `LoopedLoraAddNode` を挿入する。`DFlash2` の hidden tap が Core 内を指す場合は最終 Core パス（`pass == T - 1`）の出力を接続する。Core 終了後、`alpha != 0` かつ `loop_gate != Off` の場合は `LoopedCdHiddenNode` を経て Coda（先頭 `coda_lora_layers` に LoRA）へ進む。
- `src/shelf/kernels/arch/looped_qwen/looped_qwen.hip` / `src/shelf/inference/execution/looped_qwen_dispatch.hip`
  - HIP Graph キャプチャ安全な `looped_think_mask_kernel` と `looped_cd_hidden_kernel` により、Decode / Prefill（`ExecutionClass != SPEC_VERIFY`）と投機 Verify（chain および `tree_row_parent` による木構造）の双方で `<think>...</think>`（`include_end_token = false`）の逐次等価マスク $\mu_m \in \{0, 1\}$ を評価し、Verify 完了後は `commit_loop_think_row` で勝ち残り行 $m^*$ の状態を `loop_think_state[slot]` へ確定する。
  - ゲート用の状態と行マスクは `think` で外挿が有効なときだけ確保する。各要求の先頭行は保存済みスロットから開始し、接頭辞長 0 では初期値 0 に戻す。木の親番号はバッチ全体の行番号であり、検証要求の行範囲内で親から子の順に評価する。通常の prefill と decode は同じバッチ内でも要求ごとに逐次処理する。

### Selector

- `include/shelf/inference/execution/selectors/elementwise_selector.h`
- `include/shelf/inference/execution/selectors/embedding_selector.h`
- `include/shelf/inference/execution/selectors/gdn_conv_selector.h`
- `include/shelf/inference/execution/selectors/gdn_recurrence_selector.h`
- `include/shelf/inference/execution/selectors/kv_append_selector.h`
- `include/shelf/inference/execution/selectors/l2_normalize_selector.h`
- `include/shelf/inference/execution/selectors/linear_selector.h`
- `include/shelf/inference/execution/selectors/paged_attention_selector.h`
- `include/shelf/inference/execution/selectors/rmsnorm_selector.h`
- `include/shelf/inference/execution/selectors/rope_selector.h`
- `include/shelf/inference/execution/selectors/sampling_selector.h`
