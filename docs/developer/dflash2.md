# DFlash2 speculative decoding

DFlash2 は target model の途中層 hidden を入力に取り、1 anchor block 分の draft token を
まとめて提案する drafter による greedy speculative decoding である。target が提案 block を
verify し、一致した prefix だけを commit する。

対象:

- target: `models/Qwen3.8-27B-*`（Qwen3.8-27B、64 層）
- target: `models/Qwen3.8-Flash-Next-Quark-MXFP4`（Qwen4Exp、48 層、hidden 2560）。
  [qwen4exp.md](qwen4exp.md) の DFlash2 target tap を参照
- target: Qwen4-35B-A3B（`qwen4_moe`、40 層、hidden 2048、4-stream HyperConnection）。BF16 / FP8 / EXL3-INT8 drafter（`Int8W32` codebook を含む）に対応する。EXL3 / BF16 の target では `--dflash2-drafts 7` を指定しても実効値は最大 6 になる。FP8 MoE の target にはこの制限がない。[既定ポリシー](default_policies.md)を参照。target tap は 4 ストリームの平均（`MEAN_STREAMS`）を書き出す。
- drafter: `models/Qwen3.8-27B-DFlash2`（BF16、指定は `--dflash2-model-dir`）
- `--dflash2-model-dir` を指定したときだけ DFlash2 経路に入る。未指定時は既存の
  `ContinuousBatcher` 経路を変更しない。

現在の性能値は [current performance](../perf/current.md) を参照。

---

## Scope

- greedy（`temperature == 0`）と stochastic（`temperature > 0`）の両方に対応する。
  stochastic の verify は target の sample 結果と draft を比較する sample-and-compare
  方式で、出力分布は target の分布に一致する。round で消費した row 数だけ
  `sample_index` を進め、RNG key の再利用を避けている。
- BF16 GEMM の選択は行数・重みの形状・整列などの入力条件で決まり、decode と verify を区別しない。
  1〜16 行には `ExactRows` 系、17〜128 行には `WmmaSmallM` がある。
  適用条件と例外は [kernels.md](kernels.md#optimized) を参照。
  GDN recurrence だけは execution role が Verify のとき serial 系 variant を固定選択する。
  32 行以下の非ツリー verify と exact compact commit は既定で `decode_vec` 互換の
  純粋 FP32 kernel を使う（`SHELF_GDN_VERIFY_FP32`、[qwen35moe.md](qwen35moe.md#投機-verifymtp--dflash2)）。
- drafter は 1 round で anchor 1 row + draft `block_size - 1` row を陽に処理する
  block-parallel 構成である。提案 block 内は非 causal。
- target 層数・tap 位置などは drafter の config が宣言し、target の層数と shape に
  突き合わせる。27B の既定は target 64 層、tap `[5, 19, 33, 47, 61]`。
- runtime 統合は `shelf-compute` の `run_dflash2_shot()` にある。executor / pool /
  arena / stream は `Qwen35ComputeRuntime` の accessor から取得する。
- `--serve-stdio` は `DFlashServeContext` 経由で同じ decoder 設定を作る。
  `shelf-server` も `--dflash2-model-dir` / `--dflash2-drafts` / `--dflash2-max-sessions` を転送する。
- プロンプトの prefill と候補数ゼロの単一トークン decode は、その場で状態を確定するため、検証用の履歴や compact log を target に渡さない。prefill の prefix 境界保存と PLE 入力、単一トークン decode の TP Graph 再利用設定は各 rank に渡す。
- serve mode は複数 request の target verify を 1 batch に統合する（batched verify）。
  scheduler の in-flight request をまとめて 1 round 実行し、draft も 1 回の batched
  drafter forward（`dflash2_propose_batch`）で生成する。

---

## 単一 request の木検証

`shelf-compute` の単一 request で `--dflash2-tree-extra B` を明示すると、
DFlash2 の候補を木として verify する。省略時は従来の chain 経路を使う。
B は 0、1、2、4 のいずれかで、0 は枝のない chain を木として扱う。B が正の場合は
先頭２位置の selector による２位候補を、対応する親の兄弟葉として最大 B 個追加する。
候補位置は２つなので追加葉は最大２個である。単一 request、TP=1、greedy に限る。

各行の親・祖先・depth に対応する RoPE 位置を target に渡し、全行の GDN conv と
recurrent history を保持する。target の greedy 出力と一致する子をたどり、採用した
経路の paged KV と target tap を連続位置へ集め、最終行の GDN recurrent / conv
history を復元する。葉の再実行は行わない。B=0 は chain との bit 一致を維持し、
B>0 は異なる行配置による数値差と僅差での greedy 出力の不一致を許容する。
これは浮動小数点の計算順序による差であり、投機検証の採否規則とは別の問題である。
非投機の厳密な有限精度分布との一致を保証するものではない。数値検証は非投機との
最初の不一致位置における top-1/top-2 logit 差を評価する。実験的経路は opt-in の
ままである。

---

## Checkpoint contract

### config

`config.json` は flat（`text_config` を持たない）。`read_dflash2_config()` が読む key:

| key | 意味 |
| --- | --- |
| `architectures[0]` | `DFlash2DraftModel` のみ許可 |
| `vocab_size` / `hidden_size` / `intermediate_size` / `num_hidden_layers` | 形状 |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | attention 形状 |
| `sliding_window` | sliding attention の窓幅 |
| `is_causal` | `false`（draft block 内は非 causal）または `true`（causal sliding window） |
| `num_target_layers` | target の層数（`null` または省略時は `0` として受理、明示 `0` は拒否） |
| `rms_norm_eps` | RMSNorm の eps |
| `tie_word_embeddings` | **false のみ許可**（drafter は embedding/lm_head を持たない） |
| `dflash_config.block_size` | anchor + draft の合計 row 数（8 なら anchor 1 + draft 7） |
| `dflash_config.conv_group_size` / `conv_kernel_size` | dynamic convolution 形状 |
| `dflash_config.mask_token_id` | noise block の MASK token |
| `dflash_config.selector_rank` / `selector_top_k` | candidate selector 形状 |
| `dflash_config.target_layer_ids` | target から tap する layer（昇順、`num_target_layers` 未満） |
| `rope_parameters` | 任意。存在する場合 `rope_type == "default"` のみ許可 |
| `layer_types` | 任意。存在する場合すべて `sliding_attention` のみ許可 |

契約検証（違反はすべて load 時の error。既定値で黙って補わない）:

- `block_size ∈ [2, 16]`（`kMaxBlockSize`）。
- `target_layer_ids` は空でなく、最大 `kMaxTargetLayerIds`（8）個、strictly increasing。
  `num_target_layers != 0` のときは各要素 `< num_target_layers`。
- `hidden_size % conv_group_size == 0`。
- `num_attention_heads % num_key_value_heads == 0`。
- `mask_token_id < vocab_size`、`selector_top_k <= vocab_size`。
- 必須次元（vocab / hidden / intermediate / layers / attention / sliding_window）は
  0 でない（`num_target_layers` は省略・`null` 可、明示 `0` のみ拒否）。

導出値:

- `max_draft_tokens = block_size - 1`
- `conv_groups = hidden_size / conv_group_size`
- `conv_projection_rows = 2 * conv_kernel_size * conv_groups`
- `attention_q_rows = num_attention_heads * head_dim`
- `attention_kv_rows = num_key_value_heads * head_dim`
- `tap_feature_size = num_target_layer_ids * hidden_size`

`create_dflash2_executor()` は加えて次を要求する。

- `1 <= num_target_layer_ids <= kDFlash2MaxTargetTaps`（上限 8）
- `conv_kernel_size == kDFlash2ConvKernelSize`（2）

### weight

- BF16 safetensors、Shelf 量子化 bundle、HF 形式の EXL3-INT8 mul24 または
  block128 FP8、および事前量子化 `Int8W32`（`int8_w32_fp16_g32`）codebook を受け付ける。`--dflash2-model-dir` の metadata、`quantization_config`、または `.int8_w32` / `.int8_w32_scales` テンソル有無により形式を判定する（起動時のオンザフライ量子化は行わない）。
- `fc.weight` と各層の Q/K/V/O・gate/up/down projection は BF16、EXL3-INT8、
  FP8 を層ごとに混在できる。`candidate_selector.predecessor_codebook` と
  `candidate_selector.successor_codebook` は `BF16` または事前量子化 `Int8W32`（group-32 symmetric `I8` + `F16` scale、`selector_rank % 32 == 0` 必須、`<base>.int8_w32` + `<base>.int8_w32_scales`）を受け付ける。`candidate_selector.hidden_projection.weight`、dynamic convolution、norm は BF16 を要求する。
- tensor 名と shape は `dflash2_expected_tensors(config)` が定義する。欠落、余分な
  tensor、shape または dtype の不一致、`Int8W32` の片側欠損・`selector_rank % 32 != 0`・非有限/負 FP16 scale・BF16 との重複はロード時に拒否する。EXL3 は整数 bit rate の
  mul24、FP8 は 128×128 block scale の E4M3 を要求する。
- HF 形式の EXL3 では `.trellis`、`.suh`、`.svh`、`.mul1` を、FP8 では
  `.weight` と `.weight_scale_inv` を、`Int8W32` codebook では `.int8_w32` と `.int8_w32_scales` を既存の HF adapter で読む。Shelf bundle の
  `architecture` は `dflash2_draft` または `DFlash2DraftModel` である。
  BF16 drafter から block128 FP8 の Shelf bundle を作るには
  `tools/quantize/dflash2_quantize.py --format fp8`（既定で codebook を `int8_w32` 化、`--codebook-quant bf16` で BF16 維持）を使い、既存チェックポイントの codebook のみを高速変換するには `tools/quantize/shelf_quantize.py quantize-dflash2-codebooks` を使う。
- 量子化 linear は共通の `shelf::drafter::quantized_linear` で実行し、出力を BF16 に
  戻す。EXL3-INT8 は group-scale fused GEMM、FP8 は activation を量子化して既存の
  block128 GEMM を使う。作業領域は executor が確保して再利用する。
- embedding / lm_head は checkpoint に存在せず、target 側を再利用する。ロード後は
  `hipStreamSynchronize` する。

---

## Target bridge

### hidden taps

DFlash2 drafter は target の途中層の出力を入力に使う。tap は
`Qwen35LowerOptions::hidden_taps`（executor 側は `ExecutorConfig::target_hidden_taps`）で明示指定し、**自動推測しない**。

値の定義:

- tap する値は target graph の各層 final output、すなわち residual 加算後の値である
  （Transformers の `hidden_states[layer_id + 1]` に相当）。graph 上では
  debug name `L<layer>.output` の node の出力がこれに一致する。

不変条件:

- tap を指定しない場合、target graph の external output は 4 個のままで、buffer 確保も
  kernel 追加も行わない。出力 token は一切変わらない。
- tap を指定した場合、external output の index `4..4+n-1` に tap が追加される。
- tap buffer は `Executor` が所有する `dflash_target_hidden[k]`（`[Npad, hidden]` BF16。
  `Npad` は executor の padded token-row capacity）で、`token_hidden` とは別 buffer に
  明示的に bind する（alias させない）。
- executor の host 側 external I/O 静的 capacity は `kHostExternalCapacity = 16`。
- tap は layer の row 数分（token rows）を保持する。
- 出力射影が EXL3 mul24、SiLU gate、value 幅 6144・head 幅 128 の GDN では、
  recurrence の出力と gate の入力を乗算まで保持する。融合カーネルが両方を読むため、
  tap の有無によらず、乗算の出力には別の作業領域を割り当てる。
- `kMaxTargetHiddenTaps = 8`。`target_hidden_tap_count` がこれを超える場合は executor
  create が error。

`test_dflash2_target_taps` が、同じ layer output を `ValueTraceSink` で捕捉し、
external tap と internal layer output の bit 一致を確認する。tap の有無で sampled token が
一致することも同時に確認する。

### target feature projection

`dflash2_project_target_features()` は次の 3 段を 1 回の呼び出しで enqueue する。

1. `launch_dflash2_feature_concat`: 5 本の tap `[rows, 5120]` を feature 軸へ連結し
   `target_concat [rows, 25600]` を作る。tap の順序は `target_layer_ids` の順。
2. `dflash2_linear`: `fc.weight [5120, 25600]` を bf16 GEMM で掛けて
   `target_fc [rows, 5120]`。
3. `launch_dflash2_rmsnorm_direct_bf16`: `hidden_norm.weight` で
   `target_feature [rows, 5120]`。

`tp >= 1`、sliding window が 256 以上、block size が 8 または 16 の場合、単発 CLI と stdio serving は
prefill の feature projection と context append を最大 256 行ずつ実行する。それ以外の構成と `SHELF_DFLASH2_PREFILL_ROWS=8` では従来の容量を使う。block size が 16 の場合は `16` でも同じ容量を選べる。
バッチ用 executor が複数 request 分を持つ場合、従来の容量は block size より大きい。
単発 CLI は server と同様に、入力の最後の token を含むページの手前で target prefill を区切る。
Prefix Cache 未使用かつプロンプト長が `sliding_window` を超える場合、末尾 `sliding_window` トークンより手前のリング上書き区間は feature projection と context append を省略し位置のみ進める。
チェーン検証では、確定したアンカーと受理した候補だけを `dflash2_append_target_taps_multi` でまとめて投影する。作業領域の行数を超える場合は分割する。リングの物理容量には Prefix Cache 用の余白を含め、参照する長さは `sliding_window` までに制限する。

通常デコードの混在がなく、全スロットがアンカーだけのチェーンは `ExecutionClass::DECODE` で実行し、投機用の状態復元を行わない。自動 AR 中は境界保存も構造化出力も不要なスロットに限りリングの更新を省く。再開時に位置がずれていれば、最初の 1 ステップは現在位置でリングを初期化してアンカーを追記し、次のラウンドから候補を生成する。

`sampled_ids_only` は呼び出し側が ID だけを要求した場合に使う。TP の分散 argmax は、出力行がすべて greedy でマスクやペナルティなどの制約がない場合に限る。確率的サンプリングや構造化出力ではターゲットが logits を使ってトークンを選ぶ。チェーンの受理判定はターゲットの選択結果と候補 ID を照合するため、ドラフターの正規化定数を使わない。木の候補確率には全語彙の正規化定数が必要になる。
FC の 8 行経路は `ExactRowsDot2`、256 行経路は `WmmaWide` を選ぶため、K/V は
bit 一致せず 2 ULP を超える差も生じる。原因と測定条件は
[行数による K/V 差の調査](../research/20261109/dflash2_prefill_rows_kv_diff.md)を参照。

RMSNorm は **DIRECT**（`ONE_PLUS` は使わない）、`group_size = hidden_size`、
`eps = rms_norm_eps`。公式実装の `Qwen3RMSNorm` と同じく、norm を bf16 に落としてから
weight を掛ける。

### target embedding / noise

- `DFlash2ExecutorConfig::target_embed_tokens` で target の `embed_tokens` を借りる。
  所有も複製もしない。`DFlash2Executor` は同 pointer を保持し shutdown で nullptr にする。
- `create_dflash2_executor()` 時点で `embed_tokens` の shape が
  `[vocab_size, hidden_size]` であることを検証する。
- `noise_token_ids [block_size] I32` と `noise_embedding [block_size, hidden] BF16` を
  create 時に確保する（`target_embed_tokens` 指定時のみ）。
- `launch_dflash2_noise_token_ids()` が row0=anchor、row1 以降に `mask_token_id` を書く。
  anchor は kernel argument で渡す（H2D memcpy を毎回しない）。
- `dflash2_prepare_noise_embedding()` が token id 生成と embedding lookup を行う。
  `BF16` encoding は `launch_embedding_bf16` / `launch_embedding_shards_bf16`、`Int8W32` encoding は `launch_embedding_int8_w32` / `launch_embedding_shards_int8_w32` で処理し、その他の encoding は `Status::unsupported` を返す。

### target lm_head 共有

- DFlash2 専用の lm_head を作らない。target の `MatrixWeight` を
  `DFlash2ExecutorConfig::target_lm_head` で借りる。`DFlash2Executor` は参照のみで
  複製も所有もしない。
- `lm_head` の encoding に応じて計算する。
  - BF16: `select_bf16_gemm_config` による bf16 GEMM を F32 で受け取る。
  - FP8 K128N128: `launch_activation_quantize_fp8_finegrained`（活性は行ごとの
    `peak/448` scale、累算 F32）で activation を e4m3 へ量子化し、block-scaled
    W8A8 WMMA GEMM で F32 logits を作る。
  - EXL3（mul24）: activation の回転・INT8 量子化、INT8 GEMM、出力回転の順に実行する。
    INT8 GEMM の F32 累加 buffer `exl3_lm_head_accum`
    （`[max_rows, vocab_size]` F32）を `create_dflash2_executor` で確保する。
    BF16 / FP8 では確保しない。
- proposal logits は **F32** で出す（bf16 へ落とさない。top-16 ordering が proposal に
  直結するため）。
- `create_dflash2_spec_decoder()` が target との shape 一致
  （`hidden_size` / `vocab_size` / `lm_head` shape）と target 層数 > 最大 tap を検証する。

### tensor parallel proposal

TP>1 では target head を rank ごとの語彙 shard に分割し、drafter は rank 0 に残す。

- `DFlash2TpProposal` が `DFlash2ProposalDistributor` を実装する。rank 0 が final
  hidden を各 rank に peer store し、各 rank が自分の語彙 shard の logits・局所 top-k・
  行 logsumexp を計算する。rank 0 が候補と分母を merge して selector に渡す。
- 対応する head encoding は Int8W32 と EXL3（mul24）。EXL3 は activation の回転・
  INT8 量子化・INT8 GEMM・出力回転で計算し、rank ごとに activation workspace と
  `[max_rows, local_vocab]` F32 accum を確保する。
- `create_proposal_shard_buffers()` は head から必要な workspace を決める。
- 使用する語彙 shard は target head の `partition`（axis 0）から決まる。

### ownership

- target tap buffer は `Executor` が所有し、`create_model_executor` で arena から確保、
  `executor_shutdown` で解放する。
- DFlash2 drafter の workspace は `DFlash2Executor` が所有し、
  `create_dflash2_executor` で確保、`dflash2_executor_shutdown` で解放する
  （arena ownership のため shutdown は pointer を nullptr に戻すだけ）。
- DFlash2 の persistent sequence state は `DFlash2ContextState` が所有し、
  `create_dflash2_context_state` で確保、`dflash2_context_shutdown` で解放する。
- `DFlash2ExecutorConfig::target_lm_head` / `target_embed_tokens` は借りるだけで所有しない。
- serving 経路（`ContinuousBatcher`）の per-request state は **`DFlash2SessionPool` が所有する**。
  pool は起動時に `max_concurrent_requests` 分のスロットを確保し、各スロットは
  `DFlash2ContextState` と `DFlash2SpecWorkspace`（verify staging、hipEvent 4 本、
  rank ごとの GDN snapshot / history / compact buffer / commit descriptor）を持つ。
  リクエストは `acquire` / `release` でスロットを借り、`release` は
  `dflash2_context_reset` までを行う。`GpuArena` は bump allocator で返却できないため、
  **リクエスト処理中に arena から DFlash2 用の領域を追加確保してはならない**。
  `DFlash2BatcherBinding::sessions` は必須で、容量が `max_scheduled_requests` 未満なら
  束ねられない。
- `create_dflash2_spec_decoder` の `workspace` 引数が非 null なら decoder はその
  workspace を**借りる**（`owns_workspace = false`、`dflash2_spec_decoder_shutdown` は
  hipEvent を破棄しない）。null なら従来どおり arena から確保して所有する
  （`shelf-compute` の単発経路と unit test がこの経路）。

---

## Drafter execution

### layer execution

`dflash2_forward_layer_stateless()` は次の順で enqueue する。順序を変えない。

1. layer input norm: `input_layernorm.weight` で `layer_input_norm` を作る。
2. `attention_prepared = conv_prepare(layer_input_norm, attention_conv)`
   （kernel_projection と phase 0 conv。phase 1 の dynamic を保持）。
3. `q_raw = q_proj(attention_prepared)`
4. `k_ctx_raw = k_proj(target_feature)`, `v_ctx = v_proj(target_feature)`
5. `k_noise_raw = k_proj(attention_prepared)`, `v_noise = v_proj(attention_prepared)`
6. `q_norm` / `k_ctx_norm` / `k_noise_norm`（RMSNorm head_dim 単位、V は norm しない）
7. RoPE: Q は block positions、K_ctx は context positions、K_noise は block positions
8. DFlash2 attention（context + noise の 2 segment）
9. `attention_o = o_proj(attention_context)`
10. `attention_finished = conv_finish(attention_o, attention_conv)`
11. `attention_residual = hidden_in + attention_finished`
12. `post_attention_norm = post_attention_layernorm(attention_residual)`
13. `mlp_prepared = conv_prepare(post_attention_norm, mlp_conv)`（`conv_dynamic` を上書き）
14. MLP: gate/up、SwiGLU、down
15. `mlp_finished = conv_finish(down, mlp_conv)`
16. `output = attention_residual + mlp_finished`

`conv_dynamic` は attention prepare → attention finish → MLP prepare → MLP finish の順で
使い回す単一 buffer である。attention finish より前に MLP prepare を enqueue してはならない
（single stream の順序で保証する）。

`dflash2_forward_backbone_stateless()` / `dflash2_forward_backbone_cached()` は
`num_hidden_layers` を 0→N-1 の順に直列 enqueue し、最後に final RMSNorm（`norm.weight`）を
掛けて caller の output pointer へ直接書く。

- 入力は `noise_embedding [block_rows, hidden]` と `target_feature [context_rows, hidden]`。
  target feature projection は **呼び出し側で 1 回だけ**実行し、全 layer で同じ pointer を
  共有する。
- layer 間の relay は **ping-pong buffer の pointer 渡し**のみ。D2D memcpy を挟まない。
  `backbone_hidden_a`（偶数 layer）/ `backbone_hidden_b`（奇数 layer）を使う。
- intermediate tensor へ書いた後に copy しない。final norm は output へ直接書く。
- 引数の contract: `block_rows <= min(max_rows, block_size)`、
  `context_rows <= max_context_rows`、`context_position_start + context_rows ==
  block_position_start`（stateless のみ。cached は `block_position_start ==
  context.next_position`）。
- stateless path は同一入力・同一 position の複数回実行が bit 一致する
  （conv_dynamic の残留、ping-pong lifetime、layer 間 state leakage が無い）。

host 側の layer loop は enqueue のみで、GPU→CPU の read も途中判断も無い。禁止するのは
「GPU → CPU へ token → CPU 判断 → 次 GPU」であり、noise token id や anchor は kernel
argument として渡す。

### GroupedDynamicCausalConv

- `kernel_projection` の出力 `[rows, 1280]` は `[rows, 2 (phase), 2 (offset), 320 (group)]`
  として解釈する。group が最内。
- `base_kernel [2, 2, 5120]` は `[phase][offset][feature]`。
- 出力の各要素は
  `Σ_offset (base[phase][offset][f] + dynamic[row][phase][offset][group]) * input[row - offset][f]`
  （`row - offset < 0` の項は 0）。
- dynamic は **`row` の行**を使う（`row - offset` ではない）。block-local causal conv であり、
  persistent conv state は持たない。
- `prepare` は kernel_projection を実行し、phase 0 の conv 結果を返し、phase 1 の dynamic を
  executor の `conv_dynamic` に保持する。
- `finish` は kernel_projection を再実行せず、保持した `conv_dynamic` と phase 1 の base を
  使う。`prepare` → `finish` の順で呼ぶこと。

### attention

- mask 条件は `is_causal = false` のとき `abs(key_position - query_position) < sliding_window`
  （block 内の future row も visible）、`is_causal = true` のとき `distance <= 0 && -distance < sliding_window`
  （`distance = key_position - query_position`、causal sliding window）。
- Q の position は block、K_ctx の position は context、K_noise の position は block。
- GQA: `kv_head = q_head / (q_heads / kv_heads)`。27B checkpoint は 32 / 8 = 4、Qwen4-35B-A3B 系 drafter は 16 / 2 = 8。
- 実装は 3 系統:
  - `launch_dflash2_attention_bf16`: stateless contiguous。context と noise を別 segment で
    受け取り、物理 concat buffer を作らない。1 workgroup = 1 query row × 1 q head。
    correctness oracle として残す。
  - `launch_dflash2_attention_ring_bf16`: persistent ring から slot 計算で context を読む
    汎用実装。任意の GQA 比・`is_causal` 両対応で、mask / GQA / softmax は stateless と同一。
  - `launch_dflash2_attention_ring_gqa_bf16` / `launch_dflash2_attention_ring_gqa_requests_bf16` は、1 個の KV head に対応する query head を 2 個ずつ 8 wave（256 スレッド）で処理する。ループ外で sliding window の有効範囲と ring の 2 セグメント境界を事前クランプし、`load_bf16x4`（2 キー展開）と `exp2f`（`scale * log2(e)` 事前乗算）・wave32 shuffle による online softmax で 2 query head へ K/V を共有した後、固定サイズ LDS（約 8.1 KiB、コンテキスト長非依存）で 1 回の同期のみにより統合する。GQA 比が 8 の Qwen4-35B-A3B では、1 個の KV head を 4 個のワークグループが担当する。
- ベクトル化経路は GQA 比が 2 の倍数、`head_dim = 128`、行ストライドが 4 要素の倍数で、起動引数の Q / 出力 / K / V が 8 バイト境界にそろう場合に使う。要求記述子は自然境界に配置し、ring の層オフセットは 4 要素の倍数とする。コンテキスト長に依存する LDS 上限はない。
- 単一要求・複数要求とも 8 wave の GQA 経路を優先し、非対応の形状では汎用 ring に切り替える。
  `SHELF_DFLASH2_ATTENTION_REFERENCE=1` で汎用 ring 参照実装を固定できる。
- 単発起動とバッチの要求作成では空の context を拒否する。各要求は `context_rows <= ring_capacity`、`context_rows + block_rows <= max_keys` を満たし、8 キー刻みのループ用にキー総数の上限を `UINT32_MAX - 7` とする。
- 有効な窓には自身の noise 行が含まれる。GQA の統合では重みの和が 0 の wave を除き、すべての重みが 0 なら 0 を返す。窓外の K/V は読まない。窓内のスコアは `-Inf` を重み 0 とし、`NaN` と `+Inf` は出力に `NaN` を伝える。

### final normalization / dtype contract

公式実装は bf16 tensor 同士の演算で各 op ごとに丸める。Shelf は次の 3 か所で同じ
丸め列を再現する（`round_to_bf16_f32`）。

- GroupedDynamicCausalConv: `round(kernel * values)` → `round(out + ...)` → `addcmul`
- RoPE: cos/sin を bf16 に丸め、積と和も bf16 に丸める
- SwiGLU: `silu(gate)` を bf16 に丸めてから `up` と掛け、積も bf16 に丸める

RMSNorm は公式の `weight * norm.to(bf16)` と同じく、norm を bf16 に落としてから weight を
掛ける（`launch_dflash2_rmsnorm_direct_bf16`）。公式 forward の中間 tensor はすべて bf16、
attention_mask は bool である。

RoPE の角度は `double(position) * inv_freq` で計算し、`inv_freq` も double の `pow` で求める。
`float(position)` では 262,144 以上の位置で角度の量子化誤差が無視できなくなるためである。
cos/sin は double で求めてから f32 へ丸め、以後の積と和は従来どおり bf16 に丸める。
Drafter の RoPE は target の `--rope-factor` に追従せず、checkpoint の `rope_theta` と
`rope_type=default` だけを使う。target が YaRN でも speculative verify は target の logits で
判定するため、drafter の位置外挿が弱くても生成結果の正しさは変わらない。

### primitive dispatch

DFlash2 executor は FP8 fine-grained / BF16 / EXL3-INT8 の各ドラフター経路で、
融合カーネルと HIP Graph キャプチャを組み合わせてカーネル起動数と中間メモリ往復を削減する。

- FP8 fine-grained ドラフター線形層では、1 回の入力量子化から QKV 融合 GEMM（`launch_gemm_fp8_finegrained_w8a8_qkv_bf16`）および Gate+Up+SwiGLU 融合 GEMM（`launch_gemm_fp8_finegrained_w8a8_gate_up_swiglu_bf16`）を使用する。
- 事前計算した `double` 型 `rope_inv_freq` を用い、QK-Norm+RoPE 融合（`launch_dflash2_qk_norm_rope_*`）、K-Norm+RoPE+Ring-Append 融合（`launch_dflash2_k_norm_rope_ring_append_*`）、GroupedDynamicCausalConv Finish+Residual+RMSNorm 融合（`launch_dflash2_conv_finish_residual_rmsnorm_bf16`）を使用する。
- `head_screen` は選択ブロックのロジットを再計算し、未選択ブロックの概算値も含む全語彙から Top-K を選ぶ。
- 単一要求ではドラフト長 `K`（`1..draft_rows`）ごとの `proposal_graphs`、複数要求バッチでは形状キーごとの `batch_proposal_graphs`（最大 32 スロット）で提案経路を HIP Graph に記録して再生する。要求記述子は起動引数として値渡しし、同じストリーム上で再生前に更新する。

### drafter linear kernel（bf16）

drafter の bf16 linear（q/k/v/o/gate/up/down/fc）は
`Bf16GemmConfigId::ExactRowsDot2` を選ぶ。1 wave が 1 出力特徴を担当し、kRows 行分を
まとめて計算する点は `ExactRows` と同じで、内側の 8 要素を `v_dot2c_f32_bf16`
（bf16 pair dot）で畳む点だけが異なる。

- 決定論的・非ロスで、host 参照に対して tolerance 内（`test_gemm_bf16_exact_rows` が
  tolerance と determinism を検証する）。
- **byte-exact ではない**。drafter の proposal は draft 品質にのみ影響し、出力の正しさは
  target verify が担保する。
- target verify と decode は同じ行数なら同じ config（`ExactRows`）を選ぶ。dot2 経路は
  drafter からのみ opt-in する（`allow_dot2_rows`）。
- kernel 選択は execution role に依存せず行数だけで決まるため、単一 request（rows=1）と
  batch（rows=2..16）の違いは kernel の差ではなく行数の差だけである。

### hot-path contract

`dflash2_project_target_features` / `dflash2_grouped_conv_prepare` /
`dflash2_grouped_conv_finish` / `dflash2_forward_layer_*` / `dflash2_forward_backbone_*` /
`dflash2_select_draft_tokens` / `dflash2_propose_cached` / `dflash2_propose_batch` /
`dflash2_append_target_taps` / `dflash2_prepare_noise_embedding` は非同期 enqueue API で
ある。以下を含んではならない。

- `hipStreamSynchronize` / `hipDeviceSynchronize`
- `hipMemcpyDeviceToHost` / `hipMemcpyHostToDevice`（例外は `dflash2_propose_batch` の
  device descriptor 配列の async H2D のみ。同期はしない）
- ホットパスでの allocation（arena / hipMalloc）

buffer 確保は `create_dflash2_executor` と `create_dflash2_spec_batch_context` で行う。
host へ戻るのは `dflash2_spec_step` / `dflash2_spec_step_batch` の decision の D2H と、
テスト側の比較・計測のときだけである。batch 経路の decision D2H は 1 round に 1 回である。

### no-D2D relay contract

kernel の出力 buffer を次 kernel の入力 pointer として直接渡す。D2D memcpy による relay を
行わない。context append も wrap 対応の scatter kernel で書き、D2D memcpy を使わない。

---

## Persistent context state

`DFlash2ContextState` は target が確定した context の K/V を保持する sequence state である。

### ownership

- `DFlash2ContextState` は `DFlash2Executor` から分離した sequence state である。
  executor の scratch ではない。
- `create_dflash2_context_state()` が arena から ring を確保し、
  `dflash2_context_shutdown()` で解放する。destructor には依存しない。
- `dflash2_context_reset(state, next_position)` は GPU buffer を memset しない。
  `length = 0`、`next_position = requested` を設定するだけである。stale data は
  `length` 外なので読まない。

### layout / memory

| buffer | shape | dtype |
| --- | --- | --- |
| `k_ring` | `[num_layers, capacity, kv_features]` | BF16 |
| `v_ring` | `[num_layers, capacity, kv_features]` | BF16 |

ring は target KV pool と独立して所有し、target が RotG4 の場合も BF16 のままである。
target の RotG4 descriptor、page table、Sink-16 テーブルを drafter へ伝播しない。

- production では `capacity == config.sliding_window`（2048）を要求する。
- `kv_features = attention_kv_rows() = num_key_value_heads * head_dim`（27B は 8 × 128 = 1024）。
- 27B の実 allocation は `2 * 5 * 2048 * 1024 * 2 = 41,943,040 bytes`（40 MiB / sequence）。

### ring が保持する値

- K は raw K を保持しない。`target_feature -> k_proj -> k_norm(RMSNorm head_dim) ->
  RoPE(absolute position)` の結果を保存する。
- V は `target_feature -> v_proj` の結果を保存する。
- proposal ごとに k_norm / RoPE をやり直さない。

### physical mapping

- write index を別管理しない。physical slot は `absolute_position % capacity`。
- logical row `i` の absolute position は `context_start + i`、
  `context_start = next_position - length`。
- この `slot = position % capacity` を append kernel と ring attention kernel で共通に使う。

### next_position 契約

- `state.next_position` は target が次に consume する absolute position。
- `context.length <= capacity`、`context_start = next_position - length`。
- cached backbone は `block_position_start == state.next_position` を要求する
  （block row 0 が anchor の position と一致する）。

### append 契約

`dflash2_context_append(executor, state, target_feature, rows, position_start, stream)`:

- input は `target_feature [rows, hidden]`、`position_start == state.next_position`。
- layer ごとに `k_proj -> k_norm -> RoPE(effective_position)` と `v_proj` を実行し、
  `k_ctx_raw` / `k_ctx_norm` / `k_ctx_rope` / `v_ctx` scratch を一時 buffer として再利用する。
  これらの scratch は cached proposal では使わない。
- `rows > capacity` のときは最後の `capacity` row だけ生成する。
  `skip = max(0, rows - capacity)`、`effective_position = position_start + skip`。
  metadata の `next_position` は `position_start + rows` まで進める。
- append 後: `length = min(capacity, old_length + rows)`、`next_position += rows`。
- host metadata は kernel を enqueue した後に更新する。GPU completion 待ちはしない
  （`hipStreamSynchronize` を呼ばない）。
- `effective_rows > max_context_rows` は error。

### commit-only semantics

- ring に入るのは **target が consume して commit した row** だけである。
- noise / MASK block、DFlash draft hidden、reject された target row は入れない。
- DFlash2 側に rollback API は無い。accepted row だけを append する。
- prefill / target embedding からの自動構築はしない。呼び出し側が明示的に append する。

### cached attention / backbone

`dflash2_forward_layer_cached()` は stateless layer から context K/V 生成 4 段
(`k_ctx_proj` / `v_ctx_proj` / `k_ctx_norm` / `k_ctx_rope`) を除いた経路である。

- noise 側は stateless と同一。
- context は ring を直接読む。
- attention の実装は[要求数と LDS 使用量](#attention)に応じて選ぶ。
- attention 以降の `o_proj -> residual -> post norm -> MLP -> residual` は stateless と
  共通の内部 helper を使う。

### proposal read-only

- `dflash2_forward_backbone_cached()` / `dflash2_forward_and_select_cached()` /
  `dflash2_propose_cached()` は context state を read-only として扱う。
  `length` / `next_position` / ring K/V を変更しない。
- 同一 context state に対する proposal は何回呼んでも同じ結果になる。
- noise K/V を ring へ commit する設計にはしない。

---

## Proposal pipeline

### candidate selector API

公開 API は次の 4 つである。

- `dflash2_compute_target_logits()`: `final_hidden` から target lm_head の logits を計算する。
- `dflash2_run_candidate_selector()`: hidden_proj / top-k から draft token 列を確定する。
- `dflash2_select_draft_tokens()`: backbone output から draft token 列までを一括で行う。
- `dflash2_forward_and_select_stateless()`: stateless backbone + select の便宜 API。

`dflash2_select_draft_tokens()` の流れ:

```
final_hidden の anchor row を除く draft row
  -> selector hidden_projection (exact bf16 gemm)
  -> proposal head
  -> top-16
  -> CandidateSelector
  -> draft_tokens[draft_rows]
```

すべて device 上で実行する。D2H / H2D / D2D relay / allocation は無い。
`lm_head` の入力は `final_hidden + hidden_size`（row 1 以降）で、anchor row は渡さない。

### proposal head

- `lm_head_logits()` が target `lm_head` の encoding（BF16 / FP8 K128N128 / EXL3）に
  応じた GEMM で `proposal_logits [draft_rows, vocab_size]` F32 を作る。

### top-16

`launch_dflash2_topk_f32()` は 2 stage 構成である。

1. 1 row = 1 workgroup。各 thread が自分の shard を走査して local top-16 を保持し、
   256 thread 分（256×16 候補）を scratch へ書く。
2. 1 row = 1 thread が 256×16 候補から top-k を選び、降順で出力する。

ordering は **logit 降順、同値なら token id 昇順**。f32 の同値判定は bit 等価で行う
（丸め誤差による擬似 tie は許容しない）。full sort はしない。

production は `launch_dflash2_topk_f32_optimized`（hierarchical reduction）。

- partition stage: grid = `rows * partitions`。1 WG が vocab partition を担当し、
  thread local top16 から WG 内 cooperative selection で partition top16 を求める。
- merge stage: grid = `rows`。1 WG が `partitions * 16` candidate から cooperative
  selection で top16 を求める。
- scratch は `[rows, kDflash2TopKScratchPerRow]`（`kDflash2TopKThreads *
  kDflash2TopKMaxK = 256 * 16 = 4096`）を再利用する。
- plan は `DFlash2TopKPlan`。production default は partitions=32 / threads=256。
- `dflash2_select_draft_tokens` は optimized を呼ぶ。`top_k != 16` または
  `SHELF_DFLASH2_TOPK_REFERENCE=1` のときは reference に切り替える。
- 契約は不変: logit descending、exact tie は token id ascending、NaN は既存 comparator を
  維持、出力 IDs は exact。

### CandidateSelector

```
pred_0 = anchor_token
for r in 0..draft_rows-1:
    score_j = top16_logit[r][j]
              + dot(predecessor_codebook[pred_r] * hidden_proj[r],
                    successor_codebook[top16_id[r][j]])
    best_j  = argmax_j score_j     # 同値なら candidate token id 小
    draft_token[r] = top16_id[r][best_j]
    pred_{r+1} = draft_token[r]
```

`hidden_proj[r] = hidden_projection(final_hidden[r + 1])` は selector の前に draft row 分を
一括で計算する（position loop 内で再計算しない）。

累算は F32。`hidden_proj` は bf16 load、codebook は BF16 load または `Int8W32`（group-32 `int8 * fp16_scale` を F32 復元）で読み出し、積 `pred * hidden * successor` を F32 で足し込む。`anchor_token`・`row_predecessors`・`topk_ids` は境界チェックを行い、範囲外トークン ID は host 側引数検査（`hipErrorInvalidValue`）および device 側 `ProgramStatus::INVALID_BINDING` 報告・`-1` 出力で拒否する。

selector は **1 workgroup で draft 列全体を確定する**。position ごとに kernel を分けたり、
token を host へ戻して次の position を決めたりしない。`draft_rows` は引数で受け、
固定 7 回 loop はしない。

### block_rows と draft_rows

`draft_rows = block_rows - 1`。

| block_rows | draft_rows |
| --- | --- |
| 2 | 1 |
| 4 | 3 |
| 8 | 7 |

## Speculative transaction

### prefill

`dflash2_spec_prefill(decoder, prompt_tokens, prompt_count, prefix_tokens = 0)`:

- `prefix_tokens` は prefix cache から復元済みの先頭 token 数である。prefill は
  `offset = prefix_tokens` から再開する。`0 < prefix_tokens < prompt_count` の場合のみ
  有効で、`prefix_tokens >= prompt_count` は error である
  （[prefix_cache.md](prefix_cache.md)）。
- prompt を `target->config.max_batch_rows` 単位で chunk 実行する。
- `checkpoint_position` が非 0 のとき、その位置で chunk を必ず区切る。slot strategy の
  prefix checkpoint 保存位置（[prefix_cache.md](prefix_cache.md)）である。
- intermediate chunk: `compute_logits=false`, `sample=false`。
- final chunk: `compute_logits=true`, `sample=true`, `num_output_rows=1`。
- 通常は各 chunk 実行直後に target tap を ring へ append する。適応チェーンの自動予算で、生成可能な要求に新しい要求を加えると自動 AR になる場合は、Prefix Cache と構造化出力を使わない新規要求に限り ring の作成を遅らせる。ターゲットの事前充填と最初のトークンの選択は通常どおり行う。
- final chunk の sampled token を pending token（anchor）として返す。
- prefill 後は `sequence.position == prompt_count`。通常は `context.next_position == prompt_count`、`context.length == min(prompt_count, sliding_window)`。作成を遅らせた ring は位置と長さを 0 のまま保ち、投機再開時に現在のアンカーから初期化する。
- anchor の absolute position は `prompt_count` であり、まだ ring へ commit しない。

### step

`dflash2_spec_step(decoder, pending_token, remaining_tokens)`:

1. 検証幅は `min(config.num_drafts, verify_limit, remaining_tokens - 1, room - 1)` で決まる。
   `room = sequence.max_seq_len - position`。空きがないときはエラーを返す。残りの生成数または空きが 1 なら `K = 0`。
2. `K == 0` のときは単一 target decode（`execution_class = DECODE`,
   `speculative_verify = false`, `num_output_rows = 1`）を行い、
   sampled token を emit して target tap 1 row を ring へ append する。
3. `K > 0` のとき:
   - DFlash proposal（`dflash2_propose_cached`）を行い、draft 列を得る。
   - target verify: `[anchor, composite]` の `1 + K` 行を
     `execution_class = SPEC_VERIFY`（行数 > 1 のとき）, `speculative_verify = true`,
     `num_output_rows = 1 + K`, `prefix_tokens = position` で実行する。
     GEMM の kernel は行数だけで決まり（`2 <= rows <= 16` は `ExactRows`）、
     GDN recurrence は role 固定の serial variant である。
   - target samples から `spec_greedy_accept` で longest-prefix acceptance を行う。

### rolling state の rollback

verify は target の rolling state を進めるため、reject された draft の分を戻す。

- GDN の単一 GPU 線形検証では、対応形状の再帰状態をラウンド開始時点に保ち、受理行の更新ログを一度適用する。その他の単発経路は状態を退避してから検証する。
- QSA key state: `shelf::state::SpecStateHistory` の per-row history を使う。
  QSA key cache は verify 中に「その row を処理する前の partial と counts」を
  row ごとに保存し、`restore_spec_state()` が指定 row の状態を書き戻す。
  - chain: `row = accepted + 1`。
  - tree: `row = 0`（round 開始）へ戻し、受理 path を journal から再適用する。
    journal は verify 中に保存した各 row の normed indexer key で、
    `Executor::replay_qsa_spec_state()` が受理 path の row と position で
    同じ QSA key cache を回す。tree は受理 path が兄弟 row を飛ばすため、
    per-row history の単純復元では足りない。
- PLE conv state: 同じ history で row 単位に戻す。Qwen4-35B-A3B など PLE を持つ target の tree verify は
  未対応で、decoder 作成時に `Status::unsupported` を返す。

buffer は rank ごとに `create_spec_state_history()`（`QSA / PLE` の optional pool と
行数）で確保する。single decoder は自分の workspace、batched serve は
`DFlash2SpecBatchContext` が所有する。行数は single が
`max(history_rows, num_drafts + 1, tree_budget)`、batched が `max_rows` である。
serve の TP=1 経路では rank binding に `executor` と `model_state` を渡す必要がある。

QSA の journal を target に渡すのはツリー検証時だけである。各行に `head_dim` 個の BF16 キーを書き込む。

### batched step

複数 request の target verify を 1 つの `ScheduledBatch` に統合する。serve mode の
既定経路であり、scheduler が in-flight な request をまとめて駆動する。

`create_dflash2_spec_batch_context(bindings, max_rows, tree_budget)` は binding ごとに共有の
`GdnSpecHistory`（conv のみ）と compact log を `max_rows` 行分確保する。`max_rows` は
1 回の batch verify の行合計の上限であり、`kDFlash2SpecMaxVerifyRows`（512）
以下でなければならない。serve は通常デコードとの混在および履歴からのコピー提案を含む検証用の行数を渡す。
非ゼロの tree budget では parent、祖先、RoPE、受理経路の metadata も共有する。
あわせて leader rank の arena から device token buffer を確保する。

| buffer | bytes | 用途 |
| --- | ---: | --- |
| `verify_token_ids_device` | `max_rows * 4` | `[anchor, draft...]` を slot 順に連結 |
| `decision_staging_device` | `2 * max_rows * 4` | 前半 verify token / 後半 sampled |

release は `shutdown_dflash2_spec_batch_context()`。

`dflash2_spec_step_batch(context, slots, other_decoding_requests)` は slots を 1 round 実行する。
最後の引数は slot 以外で通常 decode する request 数で、auto の budget 選択に使う。

1. slot ごとに `K` を clamp する（`dflash2_spec_step` と同じ規則）。
2. `K == 0` の slot は batch に含めず、`run_single_target`（単一 target decode）へ
   フォールバックし、verify 行数に数えない。
3. `K > 0` の slot を連結する。draft は全 slot 分を 1 回の `dflash2_propose_batch` で
   生成し、token 列は slot 順に `[anchor, draft₀..draft_{K-1}]`、row 範囲は
   `row_begin` から `K+1` 行、`prefix_tokens = position` とする。tree では
   request ごとに確率正規化と best-first 選択を行い、選択した木の行を配置する。
4. batch 全体を `execution_class = SPEC_VERIFY`, `num_verify_requests = slot 数`,
   `speculative_verify = true`, `num_output_rows = 合計行数` の 1 回の `execute_batch` で
   実行する。実行は先頭 slot の target を使い、複数 rank は `tp_hook->on_execute` で
   展開する。tree の logits は request ごとに host へコピーして結果に含める。
5. slot ごとに chain の prefix または tree の受理経路を求める。共有 compact log を
   replay して recurrent state を確定し、conv history と KV / target tap を復元する。
6. slot ごとに verify した物理行数だけ `sample_index` を進める。

出力は入力 slot と同順の `DFlash2SpecIterationOutput` 列で、`total_rows` は batch の
実 verify 行数、`rounds` は常に 1 である。`DFlash2SpecBatchOutput` は timing として
`round_ms` / `draft_gpu_ms`（batched proposal 全体の GPU 時間）/ `verify_gpu_ms`
（batch verify の GPU 時間）を持つ。timing は参加 slot の decoder が `timing` を
持つときだけ記録する。

契約:

- verify 行合計 `Σ(Kᵢ+1)` は `context.max_rows` と `kDFlash2SpecMaxVerifyRows` の
  両方以下である。超えると error になり、batch は実行しない。
- GDN history / compact log は batch 専用に確保する。decoder 個別の history /
  compact log は `dflash2_spec_step` 用であり、両者は独立である。
- 全 slot の decoder が同一の drafter executor と同一 stream を共有することを要求する。
  共有でない場合は `unsupported` を返し、batch は実行しない（silent fallback しない）。

### batched proposal

`dflash2_propose_batch(executor, requests, output_drafts, request_count, stream)` は
複数 request の proposal を 1 回の drafter forward で生成する。

- device descriptor（`DFlash2RequestDescriptor`）を 1 round に 1 回 async H2D する。
  内容は `ring_k` / `ring_v` / `context_rows` / `context_start_position` /
  `block_position_start` / `block_rows` / `row_begin` / `num_drafts` / `anchor_token` /
  `output_drafts` である。
- scratch の row 軸は executor の `max_rows`。request `r` の行は
  `row_begin` から `block_rows` 行を占める packed layout とする。
- ring pointer は descriptor が layer 0 を指し、kernel が
  `ring_layer_offset` を加算する（層ごとの descriptor 再アップロードを行わない）。
- RoPE の position は `block_position_start + row_in_block`、conv の causal 参照は
  `row_has_prev`（request の先頭行で 0）で request 境界を越えさせない。
- `CandidateSelector` は 1 request = 1 workgroup とし、`row_begin + 1` 行を基点にする。
- `request_count == 1` は `dflash2_propose_cached`（単一 request 経路）へ委譲する。
- `output_drafts` は各 request の draft 列の書き込み先である。batch 経路は
  `verify_token_ids_device + row_begin + 1` を渡し、proposal の結果を D2D relay せずに
  verify の入力にする。
- proposal の kernel は単一 request 経路と共通の device body を持ち、同一入力・同一
  config で同一の draft 列になる。

### device token bridge（batch）

`SHELF_DFLASH2_DEVICE_TOKEN_BRIDGE`（既定 1）が有効で、全 slot の decoder が
device bridge を許可しているとき、batch 経路は draft を host へ戻さない。

1. slot ごとに anchor を `verify_token_ids_device[row_begin]` へ H2D する
   （descriptor の `anchor_token` は selector 用であり、verify batch は token buffer を
   読むため別途必要である）。draft は `dflash2_propose_batch` が直接
   `verify_token_ids_device[row_begin+1]` へ書く。
2. verify batch は `token_ids = verify_token_ids_device`、
   `token_ids_location = Device` で構築する。CPU は draft token の値を知らない。
3. verify 完了後、verify token buffer と sampled tokens を `decision_staging_device`
   の前半 / 後半へ D2D で relay し、round に 1 回だけ `hipStreamSynchronize` する。
4. decision staging を 1 回だけ D2H し、`spec_greedy_accept` を CPU で実行する。

bridge が無効なときは batch の draft を `verify_token_ids_device` から
round に 1 回 D2H し、Host 由来の token 列で batch を構築する（legacy Host bridge）。

### accept / reject / commit

`spec_greedy_accept(drafts, K, sampled, bonus_token_enabled=true)`:

- draft と target sampled token が先頭から何 row 一致するかを数える（longest prefix）。
- `accepted < K` のとき correction token（最初に reject した row の target token）を返す。
- `accepted == K` のとき bonus token（block 末尾で target が sample した次 token）を返す。

commit は target state が確定してから行う（commit-only）。DFlash ring は proposal / verify /
acceptance の間は変更しない。

- full accept（`accepted == K`）: 書き込みを遅延した再帰状態には全行の更新ログを適用する。verify の target tap `K+1` 行を
  `position_start = position` で ring へ append し、余剰 KV page を
  `rollback_sequence_append(ceil(sequence.position / page_tokens))` で trim する。
  pending は bonus token。
- partial（`accepted < K`）では
  `restore_gdn_spec_conv(pool, slot, history, accepted)` で conv を live へ戻した後、
  `commit_gdn_compact_log(pool, slot, log, requests, accepted + 1, key_heads)` で
  accept prefix の recurrent を再構成する。`sequence.position = position + accepted + 1` に
  設定し、verify の target tap rows `0..accepted` を ring へ append し、KV page を trim する。
  pending は correction token。target rerun は行わない。

batched step（serve）の verify は live の recurrent state を書き換えない
（`GdnCompactLogDeviceView::defer_state_store`、verify kernel は最終 state の store を
省略する）。live slot は base state のままなので、recurrent の snapshot / restore は
無く、full accept でも `commit_gdn_compact_log` で `K + 1` 行を replay して確定する。
conv は shift register のため、従来どおり conv snapshot（約 2.8 MiB）から戻す。
単発の線形検証では、ヘッド次元が 128 であり、全ランクで鍵・値のヘッド数がそれぞれ一致し、各ランクの compact log と層ごとのストライドが有効で、chunk 検証が有効な場合に、単一 GPU（鍵 16・値 32 または 48）、2 ランク（鍵 8・値 16 または 24、および複製時の鍵 16・値 32 または 48）、または 4 ランク（鍵 4・値 8 または 12、鍵 8・値 16 または 24、および複製時の鍵 16・値 32 または 48）の形状で `defer_state_store = 1` により再帰状態の保存を遅らせ、実行時の適格性条件を満たせば Verify Megakernel を適用する。部分受理時は各ランクの畳み込み履歴を復元し、各ランクのローカル鍵ヘッド数で compact log を再生して確定する。TP と EP の通信グループが重なる EP=2（ローカルの鍵 8・値 16）と、複数 GPU のツリー検証では、各ランクで事前保存と復元を行う。

### GDN state history

partial reject 時に full target rerun を不要にするため、verify の各 row 直後の GDN state を
その場で記録する。**compact log path のみ**である。

- **recurrent** は `{a_i, k_i, δ_i}` の compact log を保存し、accept prefix を逐次 replay で
  再構成する。
- **conv** は `GdnSpecHistory` の conv のみを保持する（shift register であり、受け入れ済み
  token から再計算できないため）。`create_gdn_spec_history` は `with_recurrent=false` で
  呼び、rec buffer を作らない。
- partial reject の base 復元用に conv / recurrent の slot snapshot（各 1 slot 分）を
  書き込みを遅延できない経路用に decoder に確保する。

decoder あたりの GDN 消費（27B geometry、K=7）:

| path | 計 |
| --- | --- |
| compact | conv history 19.7 MiB + snapshot 146.8 MiB + compact log 18.1 MiB = **184.6 MiB** |

- `GdnSpecHistory` は decoder 専用の single-sequence checkpoint で、sequence slot の
  GDN state を row 数分保持する。`GdnStatePool` 自体へは埋め込まない。
  - `conv`: `[row][num_gdn_states][conv_history][conv_history_stride]` BF16
    （live slot と同一 layout）
- conv history rows = `config.verify_drafts()`。capture_rows は round の実 draft 数（`K`）。
- compact log rows = `config.verify_drafts() + 1`（anchor + draft の実使用行）。
- allocation は create 時の 1 回のみ。hot path allocation は行わない。
- history / compact log は `DFlash2SpecDecoder` ごとに確保する（単一 request 用）。
  serve の session pool は確保しない（`step_buffers=false`）。batched step は
  `DFlash2SpecBatchContext` の共有 history / compact log だけを使う。
- serve の session ごとの確保は、drafter context ring（約 40 MiB）と conv snapshot
  （約 2.8 MiB）である。recurrent snapshot（約 72 MiB）は全 session で 1 つを共有する。
  共有 buffer を使うのは直列に実行される prefix cache の shadow prefill だけである。
- arena は bump のみで個別 free が無いため、同時 N session はこの値を N 倍で確保する。
- 15 draft の単発 chain は conv 履歴を 15 行、compact log を 16 行確保する。
  部分受理では最後に受理した行の conv 履歴を復元し、全受理では verify 後の conv state を使う。
- `DFlash2SpecDecoderConfig::num_drafts` は `1..max_draft_tokens()` でなければ error。
- `kDFlash2SpecMaxVerifyRows` は compact log 行数とは独立で、batch verify 行合計
  `Σ(Kᵢ+1)` の上限に使う。per-request の draft 上限は
  `dflash2::kMaxBlockSize - 1`（`max_draft_tokens()` の compile-time 上限）。

batch context（`DFlash2SpecBatchContext`）は binding ごとに conv history（`max_rows`
行）と compact log（`max_rows` 行 × `{δ, k, a}` 個別アライン＋`replay_rows` /
`replay_positions`）を確保する。27B geometry では conv
約 2.8 MiB/行、compact 約 2.3 MiB/行である。`max_rows` は 1 round の verify 行合計
の上限に合わせる。tree では budget に応じて増やす。`dflash2_footprint` では
共有の recurrent snapshot に、バッチ検証と単一要求検証のうち大きい方の作業量を加える。
各経路はそれぞれの行数で QSA・PLE 履歴と replay 用の行番号・位置配列を計上する。

capture:

- `execute_batch` に `ExecuteBatchOptions`（`GdnSpecHistoryDeviceView`）を渡す。
  scheduler contract へは漏らさない。history の書き込みは `role == Verify` の実行で
  `GdnSpecHistoryDeviceView` が渡され `capture_rows != 0` のときに行い、mixed batch では
  `capture_verify_only` で verify 行だけを mirror する。
- GDN recurrence は `row_override` 番目の writeback で live state と同一の local offset へ
  mirror store する。GDN conv は row 更新直後に `s0/s1/s2` を BF16 で mirror store する。
  いずれも kernel 内で書くため per-row / per-layer の D2D copy を作らない。

restore:

- `restore_gdn_spec_conv(pool, slot, history, history_row)` は conv を 1 回の D2D copy で
  live へ戻す。recurrent は compact log から逐次 replay で再構成する。
- `restore_gdn_spec_history(pool, slot, history, history_row)` は conv / recurrent を
  各 1 回の D2D copy で live へ戻す。

target verify の GDN recurrence 本体:

- verify（`role == Verify`）は `WmmaVerify` を固定選択する。geometry 非対応時のみ `F32`。
- `WmmaVerify` は 1 回の launch で合計 32 行（M32）までを処理する。
  最大 4 request × 8 行（anchor + drafts）を同時に verify できる。
  launcher は pure verify launch で `actual_rows > 32` または `num_requests > 4` を拒否する。
- `max_concurrent_requests 4` / DFlash2 `block_size 8` の server E2E で、
  `SHELF_BATCH_STEP requests=4 tokens=32` の verify batch を確認済みである。
- request ごとに 1 block が割り当てられ、その request の verify 行を処理する。
  行ごとに `recurrent_history` と compact log を保存し、`row_parent` が示す
  分岐行は history から親 state を復元する。
- `WmmaVerify` は lossy / exact の両 decomposition を持ち、切替は
  `SHELF_GDN_RECURRENCE_EXACT` で行う。未設定または `0` が lossy（既定）、
  それ以外が exact。`SHELF_GDN_RECURRENCE_LOSSY` は使用しない。
- decode / prefill は `Wmma` / `F32` の通常選択のままである。
- batch に verify と decode/prefill が混在する場合、executor 内部で
  verify region（`execution_class == SPEC_VERIFY`）とそれ以外へ分け、
  `WmmaVerify` と `Wmma` を別々に launch する。verify request 数の上限は
  M32 の範囲（最大 4 request・合計 32 行）で決まり、旧来の
  「mixed batch は verify 1 request まで」制約は無い。

### EOS

`config.eos_tokens` が空でないとき、emit 列の最初の stop token で truncate して
`finished = true`。pending token が stop token でも `finished = true`。

### state invariant

各 step 終了時:

- `context.next_position == sequence.position`
- `context.length == min(sequence.position, capacity)`
- proposal は context を変更しない
- proposal / verify / acceptance の間、DFlash ring を変更しない

### hot path（transaction）

- per-round の host allocation をしない（verify/draft は固定長 `std::array`）。
- device bridge path では 1 round に 1 回だけ `hipStreamSynchronize` する（後述）。
- `dflash2_spec_step` は timing を `DFlash2SpecDecoder::timing` に記録する。

---

## Device-resident path

DFlash proposal を Host へ戻さず、そのまま target verify の入力にする。

### env

`SHELF_DFLASH2_DEVICE_TOKEN_BRIDGE`（既定 1）。

- `1`: device-resident bridge。
- `0`: legacy Host bridge。

### ScheduledBatch の token source

`ScheduledBatch::token_ids_location`（`TokenIdsLocation::Host` / `Device`、既定 Host）で
memory location を明示する。Device のときも pointer 非 null を要求する。Host CPU が
`token_ids` を dereference することはない。

executor の upload は Host source なら `hipMemcpyHostToDevice`、Device source なら
`hipMemcpyDeviceToDevice` を使う。対象は `executor.input_ids` と
`batch_context_storage.token_ids` の 2 箇所である。

### graph cache

`GraphCacheSlot` は replay 条件として token count / output 数 / attention plan key /
exec role / spec history / capture rows / history pointer に加えて、
Device source のときの source pointer（`token_device_src`）、および外部入力（PLE）を
device token から直接構築するか否か（`use_device_token_external_input` /
`external_input_device_slices_device_ptr`）を保持する。Device source では
Host staging への `std::memcpy` を行わず、capture 内で device verify token buffer →
executor input buffer の D2D をそのまま capture する。Qwen4 系の PLE モデルでも、
`ple_fill_row_ids_device_kernel` による GPU 側ローハッシュ計算と GPU ギャザーにより、
Verify 前の提案トークンのホスト転送を省略できる。履歴にはアンカーと受理したドラフトだけを追加する。GPU でのハッシュ計算やステージング領域の確保ができない場合、または TP フックを使用する場合は、ホスト経由の経路を使う。

単一要求の 8・10・16 行の verify は、行数と greedy / sampled の組み合わせごとに
Graph を初回の実行時に作成する。capture 中の 3-bit EXL3 射影は、入力を共有する連続した射影を最大 16 行までまとめて計算する。radix top-k を使う場合は実際の `top_k` も再利用条件に含める。
temperature、top-p、min-p、seed、sample index は毎回更新する request descriptor から読む。
`SHELF_GRAPH_VERIFY=0` で verify を eager 実行できる。

単一要求で全 draft 行を提案する場合、drafter は noise token の展開から selector までを
1 個の Graph に収める。ring のアドレス・有効長・位置、anchor token、候補の出力先は
提案ごとに同じ stream 上で device descriptor に書く。語彙射影と top-k は anchor を除く
最大 15 行の draft を処理する。`SHELF_DFLASH2_DRAFT_GRAPH=0` で提案を eager 実行できる。
複数要求と分散語彙射影はそれぞれ既存のバッチ経路と分散経路を使う。

単一 GPU で非分割の EXL3-INT8 6-bit `lm_head` を使う場合、DFlash2 は target Executor が構築した
3-bit の語彙テーブルを共有する。1〜64 行の提案で入力回転と activation scale を再利用し、
128 語ごとの最大 logit から各行の候補ブロックを選ぶ。複数行で同じブロックを選んだときは
選択した行を最大 16 行ずつまとめて元の重みを読み、該当する logit を上書きする。selector は精査した値と
残りの語彙の近似値を使う。

語彙分割時は各ランクのローカル語彙に対応するテーブルと投影用の領域をメモリ計画に含める。チェーンでは各シャードの上位候補だけを統合する。`top_k == 16` は 32 分割の階層的な選択を使い、それ以外は参照実装を使う。同点では小さいグローバル ID を優先する。テーブルや作業領域が不足する場合、対象外の重み形式や行数、木検証、厳密な logits を要求した場合は元の射影を使う。
`SHELF_DFLASH2_COARSE_HEAD=0` でドラフト側をフル 6-bit に戻せる。
[共通テーブルの設定](../user/env_vars.md) を参照。

### device buffer

`create_dflash2_spec_decoder()` が arena から以下を確保する。decoder lifetime 中
アドレス不変で、shutdown では arena ownership のため free せず pointer を nullptr に戻す。

| buffer | bytes | 用途 |
| --- | ---: | --- |
| `verify_token_ids_device` | `kDFlash2SpecMaxVerifyRows * 4`（2048） | `[pending, composite...]` |
| `decision_staging_device` | `2 * kDFlash2SpecMaxVerifyRows * 4`（4096） | 前半 drafts / 後半 target samples |

### round 契約

1. `pending_token` を `verify_token_ids_device[0]` へ H2D（4 byte）。
2. `dflash2_propose_cached` を同一 stream へ enqueue。proposal output は
   `decoder.draft->proposal_tokens` に残す。
3. `proposal_tokens[0:K]` → `verify_token_ids_device[1:K+1]` の D2D を enqueue。
   ここに sync を入れない。
4. verify 用 `ScheduledBatch` を `token_ids = verify_token_ids_device`、
   `token_ids_location = Device` で構築する。CPU は draft token の値を知らないまま
   `submit_batch` まで先行できる。
5. `submit_batch` 後、proposal tokens と sampled tokens を decision staging へ D2D。
6. `hipStreamSynchronize` を round 中唯一の Host synchronization point として実行。
7. decision staging を 1 回だけ D2H し、`spec_greedy_accept` を CPU で実行する。

proposal → target verify の間に `hipStreamSynchronize` も D2H も存在しない。

legacy Host bridge では proposal 直後に `hipStreamSynchronize` + D2H を行い、target
samples を別途 D2H する。

### timing

`DFlash2SpecTiming` は `draft_gpu_ms` / `proposal_wait_ms` / `proposal_copy_ms` /
`verify_gpu_ms` / `decision_wait_ms` / `decision_copy_ms` を持つ。legacy 比較用に
`draft_ms` / `draft_d2h_ms` / `verify_ms` / `round_ms` も持つ。

`draft_d2h_ms` は legacy metric である。`DFLASH2_D2H_MS` は純粋な PCIe 転送時間では
なく、先頭の `hipStreamSynchronize` のため draft completion wait を含む。
`proposal_wait_ms` と `proposal_copy_ms` は分離して測る。

---

## Runtime configuration

### CLI（`shelf-compute`）

- `--dflash2-model-dir PATH`: DFlash2 draft model directory（指定で DFlash mode）
- `--dflash2-drafts N`: 1 round の DFlash draft 数（既定は 7、上限は `block_size - 1`。block size 16 では最大 15）
- `--dflash2-stats 0|1`: speculative decode 統計行の出力（default 1）
- `--dflash2-tree-budget N|auto`: TP=1・greedy 用の実験的な木検証。
  anchor を含む総行数を指定し、`--dflash2-tree-extra` とは併用できない。
  0 は無効。非ゼロの N は draft 数 + 1 以上、単一 request では 512 以下、
  serve では 32 以下。draft 数 + 1 の場合は通常の chain を使う。
  より大きな予算では各位置の drafter logits を全語彙で softmax 正規化し、
  top 4 の確率の積を使って prefix-closed な木を best-first で選ぶ。
  分岐後も位置ごとの marginal を共有し、親条件付き補正は選択に使わない。
  選択候補の外にある確率の平均は `DFLASH2_TREE_RESIDUAL_MASS` に出力する。
  採用した経路の KV と target tap は連続位置に集め、GDN state は受理経路から確定する。
  浮動小数点の累算順序の差により非投機生成との完全一致は保証しない。
  省略時は 0 で chain verify を使う。明示的な `auto` は draft 数 7・TP=1 で、
  その round の生成中 request が 1 本だけで投機中なら 10 行、それ以外は chain の 8 行を使う。
  通常 decode 中や policy により投機を停止中の request も数え、prefill 中と待機中は数えない。
  auto では stochastic request を投機せず通常 decode する。単発の greedy
  生成でも 10 行を使う。明示的な整数指定は同時数に依存しない。
  他の draft 数で `auto` を指定すると起動時にエラーを返す。
- `--dflash2-max-sessions N`: serve で同時に投機を行う request 数（default
  `min(--max-concurrent-requests, 8)`）。session pool の容量、batch verify の行数
  （`N × session ごとの verify 行数上限`）、drafter scratch の大きさがこの値で決まる。
  pool に空きが無い間に
  admit された request は投機せず通常 decode になる（その request は完了まで投機しない）。
  session pool の VRAM は `--max-concurrent-requests` ではなくこの値に比例する。

DFlash2 有効時の既定構成は **DFlash2 K=7**、GDN は compact log path である。

`shelf-server` は `--dflash2-model-dir` / `--dflash2-drafts` /
`--dflash2-max-sessions` / `--dflash2-tree-budget` を
`shelf-compute` へ転送する。

### invalid combinations（model load 前に exit 2）

- `--dump-logits`
- `--dflash2-drafts` が `block_size - 1` を超える

silent fallback は行わない。

### serve mode（`--serve-stdio`）

`--dflash2-model-dir` は `--serve-stdio` と併用できる。server backend 経由で
DFlash2 の投機デコードを有効にする唯一の経路である。

- DFlash2 有効時の serve は通常 decode（`--dflash2-model-dir` 未指定時）と同じ
  `ContinuousBatcher` 経路を通る。request 状態は `RuntimeRequest` が所有し、
  `generated_ids` / `finish_reason` / `prompt_tokens` / `restored_tokens` /
  `cache_checkpoint_tokens` は `done` event で `RuntimeRequest` から出る。
- drafter weight と `DFlash2Executor` は `run_serve_stdio()` が serve 間保持し、
  `DFlash2SpecBatchContext` を 1 つだけ作成する。`max_rows` は
  session 数と session ごとの verify 行数の積を `kDFlash2SpecMaxVerifyRows` で
  上限した値である。
  serve 終了時に `shutdown_dflash2_spec_batch_context()` →
  `dflash2_executor_shutdown()` の順で解放する。
- `ContinuousBatcher::set_dflash2` に drafter を bind すると、`submit` した request は
  admission 時に `DFlash2ContextState` / `DFlash2SpecDecoder` を request 専用に作成し、
  prompt を `dflash2_spec_prefill` で chunk prefill する。release は
  `finish_request` が decoder → context → sequence の順に行う。
- `step()` は DFlash2 request を `DFlash2SpecBatchSlot` に詰めて
  `dflash2_spec_step_batch()` を 1 round 実行し、続けて通常 decode 経路を同じ step で
  実行する。複数 request の target verify は 1 つの batch に統合される
  （draft も同じラウンドの要求をまとめて提案する）。admission / retire / cancel / prefix cache /
  KV admission は通常 decode と同一の `ContinuousBatcher` 契約に従う。
- `request` は `speculative_decode` で種別を持つ。`--dflash2-model-dir` 指定時の serve は
  全 request を speculative として submit する。
- tree budget が draft 数 + 1 より大きい場合は、request ごとの候補木と祖先 mask を
  batch context に置き、GDN chunk verify の compact log から受理経路を replay する。
  verify は既定の lossy chunk を使い、tree 経路の replay は exact decomposition を使う。
  木の物理行数は残りの sequence 容量で制限する。prefix capture の境界処理は
  [prefix cache の DFlash2 経路](prefix_cache.md#dflash2-経路) に従う。
  この経路の request は greedy sampling を要求し、chunk verify を無効化できない。
- serve 側に DFlash 専用の admission / prefix cache / KV 容量の自動拡張は無い。

### target executor config（DFlash 有効時）

- `target_hidden_taps = dflash_config.target_layer_ids`、順序も config 通り
- `target_hidden_tap_count = dflash_config.num_target_layer_ids`
- `max_scheduled_output_rows = max(block_size + tree_extra, tree_budget)`
  （`shelf-compute` の単一 request 経路）。
  serve では各投機セッションに `max(min(block_size, K + 1), tree_budget)` 行、
  同時リクエスト上限のうち投機セッション数を超える分に通常デコード用の 1 行ずつを割り当てる。
  履歴からのコピー提案も使う場合は、検証用の行数を `copy_drafts + 1` 以上に引き上げる。
  検証用の行数の上限は `kDFlash2SpecMaxVerifyRows` である。
  batch の history と compact log はこの行数を使う。QSA を使う target では partial、count、
  key journal を、PLE を使う target では畳み込み履歴を rank ごとに予約する。
- 単一 request の `max_batch_rows = min(2048, max(prompt_tokens, max_scheduled_output_rows))`
- `max_scheduled_output_rows` は `max(max_scheduled_output_rows, max_scheduled_requests)`
  で切り上げられた後 `max_batch_rows` で上限されるため、
  `block_size <= max_batch_rows` を満たす必要がある。prefill は
  `max_batch_rows` 単位で chunk 実行する。

### DFlash2 drafter executor config

- `max_rows = block_size`（単一 request の proposal 行数）
- 提案用の `max_batch_rows` は `dflash2_batch_max_rows` にドラフターの提案幅、
  投機セッション上限、最大同時要求数、木の予算を渡して求める。コピー提案の追加行は検証側だけが使う。
- executor の scratch は `max(max_rows, max_batch_rows)` 行で確保し、
  単一 GPU の serve では各テンソルを 128 バイト境界で計上し、合計を 256 バイト境界に切り上げる。
- `max_context_rows = sliding_window`
- `target_lm_head = target.weights().lm_head`
- `target_embed_tokens = target.weights().embed_tokens`

batch proposal の scratch は `proposal_logits` が
`max(max_rows, max_batch_rows) × vocab_size × 4` bytes になる（F32）。
語彙統計用に各行 2 個の F32 も確保する。

`dflash2_draft_scratch_bytes` / `dflash2_footprint` は target lm_head の形式
（`exl3_mul24_head`）と drafter の量子化有無（`quantized_linear`、既定 `true`）を受け取り、
EXL3（mul24）のときだけ `exl3_lm_head_accum` 分の logits buffer を 1 つ、`quantized_linear`
のときだけ INT8 activation linear workspace（`codes` / `scales` / `accum`）を加算する。
BF16 / FP8 target では `proposal_logits` 1 つ分のみ、BF16 drafter（`!quantized_linear`）では
INT8 linear workspace を計上しない。呼び出し側は target の `lm_head` の `quant_spec` から
`exl3_mul24_head` を、drafter ディレクトリの `is_quantized_model_dir` から `quantized_linear`
を導く（TP では drafter が実際に借りる head、すなわち
Qwen4Exp の `weights().lm_head` か rank 0 の `private_lm_head()`）。

TP（`tp_size > 1`）で target lm_head が shard されているときは、`DFlash2TpProposal` の
rank ごとの確保も reserve に含める。内訳は `proposal_shard_bytes()` の shard buffer
（logits / top-k / top-k scratch / stats / EXL3 mul24 workspace）と、
rank 0 は `proposal_leader_bytes()`、それ以外は `proposal_peer_bytes()` である。
これは KV pool が arena 残量を取る前に必要で、計上しないと `session pool` の確保で
arena 超過になる。

### env 一覧

| env | 既定 | 意味 |
| --- | --- | --- |
| `SHELF_DFLASH2_DEVICE_TOKEN_BRIDGE` | 1 | 0 で legacy Host bridge（単一 / batch 経路の両方） |
| `SHELF_DFLASH2_HOST_PROPOSAL_D2H` | 0 | 1 で proposal を host へ戻して可視化（timing 用） |
| `SHELF_DFLASH2_SERVE_STATS` | 0 | 1 で serve 終了時に `DFLASH2_*` を stderr へ出す |
| `SHELF_DFLASH2_TOPK_REFERENCE` | 0 | 1 で reference top-k |
| `SHELF_DFLASH2_ATTENTION_REFERENCE` | 0 | 1 で ring attention 参照実装 |

### resource lifecycle

DFlash mode の生成後は次の順で解放する。

1. `DFlash2SpecDecoder` shutdown
2. `DFlash2ContextState` shutdown
3. `PagedSequenceState` release
4. `DFlash2Executor` shutdown

serve mode は request の解放を `ContinuousBatcher::finish_request` が行い（decoder →
context → sequence）、serve 終了時に `DFlash2SpecBatchContext` を
`shutdown_dflash2_spec_batch_context()` し（request ごとではない）、その後に
`DFlash2Executor` を shutdown する。

その後、共通経路で target `Executor` shutdown → stream destroy → arena shutdown を行う。
pool leak 検査（kv page / seq slot / gdn slot）は DFlash mode でも共通経路で実施する。

### 統計行

`--dflash2-stats 1` のとき以下を stdout に出力する。

```
DFLASH2_DRAFTS, DFLASH2_BLOCK_SIZE, DFLASH2_ROUNDS, DFLASH2_FULL_ACCEPTS,
DFLASH2_PARTIAL_ACCEPTS,
DFLASH2_GDN_HISTORY_BYTES, DFLASH2_GDN_SNAPSHOT_BYTES, DFLASH2_GDN_COMPACT_BYTES,
DFLASH2_GDN_MODE, DFLASH2_ACCEPTED_DRAFTS,
DFLASH2_MEAN_ACCEPTED, DFLASH2_FULL_ACCEPT_RATE, DFLASH2_EMITTED_PER_ROUND,
DFLASH2_DRAFT_MS, DFLASH2_D2H_MS, DFLASH2_DRAFT_GPU_MS, DFLASH2_PROPOSAL_WAIT_MS,
DFLASH2_PROPOSAL_COPY_MS, DFLASH2_VERIFY_MS, DFLASH2_VERIFY_GPU_MS,
DFLASH2_DECISION_WAIT_MS, DFLASH2_DECISION_D2H_MS, DFLASH2_DEVICE_TOKEN_BRIDGE,
DFLASH2_RERUN_MS, DFLASH2_GDN_SNAPSHOT_MS, DFLASH2_GDN_RESTORE_MS, DFLASH2_COMMIT_MS,
DFLASH2_ROUND_MS
```

単発の線形検証では、各ステップの `num_drafts` の合計を `DFLASH2_PROPOSED_DRAFTS`、
受理数をその合計で割った値を `DFLASH2_ACCEPTANCE_RATE` として出力する。提案がない場合の受理率は 0 とする。
`DFLASH2_GDN_MODE` は線形検証で `compact`、木検証で `tree-history` となる。

`GENERATED_IDS=` 形式は target-only と完全に同一である。

---

## Invariants

- proposal は context state を変更しない（read-only）。
- DFlash ring に入るのは target が consume して commit した row だけ（commit-only）。
- step 終了時に `context.next_position == sequence.position`、
  `context.length == min(sequence.position, capacity)`。
- serve の chunk verify は単一 request でも target-only greedy と生成列が異なる場合がある。
  serial verify は `SHELF_GDN_VERIFY_CHUNKED=0` で選べる。
- target verify は通常の forward 経路を共有し、GDN recurrence は verify 用 kernel を使う。
- drafter kernel は D2D memcpy による relay を行わない。
- hot-path enqueue API は sync / D2H / H2D / allocation を行わない。
- すべての契約違反・非対応構成は明示的な error とし、silent fallback しない。
- buffer は所有側（`Executor` / `DFlash2Executor` / `DFlash2ContextState` /
  `DFlash2SpecDecoder`）が確保し、明示的な shutdown 経路を持つ。

---

## Qwen4Exp target

Qwen3.8-Flash-Next は 48 層で、drafter の `dflash_config.target_layer_ids` は
`[5, 15, 25, 35, 45]` である。Qwen4Exp の hidden は 4 本の hyper stream を持つため、
target tap は層の完了出力を stream 方向に平均した `[rows, hidden=2560]` とする
（`MEAN_STREAMS` primitive）。tap は head の 4 出力の後ろに external output として
追加され、`Executor` の `dflash_target_hidden` に bind される。

- Qwen4Exp の attention / GDN は複製で、TP 集約は MoE combine だけである。
  DFlash2 の target verify も同じ TP 経路を使う。
- CLI: `--dflash2-model-dir models/Qwen3.8-Flash-Next-DFlash2`。
- serve: `--serve-stdio` と併用できる。
- `--dflash2-drafts` は **6 以下**。block_size 8 の 8 行 verify は
  target-only greedy と 64 token で分岐する未解決課題があるため、7 以上を要求すると
  6 に cap して stderr に出す。
- 生成一致アンカー: `The capital of France is` → ` Paris. The capital of Germany is Berlin`
  （`11751,13,561,6511,314,9564,369,19241`）。drafts=6 の 64 token は target-only と
  完全一致する。

## Known limitations

- `--dump-logits` との併用は非対応。
- `--serve-stdio` と `--kv-cache-dtype fp8|rotg4[:FORMAT]` は serve mode と併用できる。
- target 層数 > 最大 tap、`conv_kernel_size == 2` を要求する。
- attention の可視長は `sliding_window` である。radix 用 ring の追加容量は [prefix cache の DFlash2 経路](prefix_cache.md#dflash2-経路) に従う。
- attention GQA kernel は `(q_heads / kv_heads) % 2 == 0`、`head_dim == 128` を要求し、それ以外は
  ring 参照実装へフォールバックする（不成立自体はエラーではない）。
- `--dflash2-drafts` は `block_size - 1` 以下。`block_size <= max_batch_rows` を
  満たす必要がある。
- batched verify は 1 round の行合計が `max_scheduled_output_rows` と
  `kDFlash2SpecMaxVerifyRows`（512）以下でなければならない。serve では
  session 数と各 session の行数上限の積が 512 以下である必要がある。
- batched proposal は drafter の weight traffic が request 数に比例して増える。draft の
  batching は launch 数と host stall を削減するが、weight 再読込は drafter の GEMM
  config に依存する。

---

## Source map

### drafter

- `include/shelf/runtime/dflash2_config.h`
- `include/shelf/runtime/dflash2/{weights.h,executor.h,context_state.h}`
- `src/shelf/runtime/dflash2_config.cpp`
- `src/shelf/runtime/dflash2/{weights.cpp,executor.hip,context_state.hip,proposal_shard.cpp,tp_proposal.hip}`

`include/shelf/models/qwen35/dflash2/` は test harness 向けの alias header だけを持つ。

### kernels

- `include/shelf/kernels/dflash2/` と `src/shelf/kernels/dflash2/`
  - `feature_concat` / `grouped_dynamic_conv` / `rmsnorm` / `rope` /
    `swiglu` / `attention` / `kv_ring` / `noise_input`
  - `candidate_selector` / `topk` / `topk_optimized`
  - `radix_topn`
  - `detail/`（`coarse_topn_device.h` / `rmsnorm_device.h` / `rope_device.h` /
    `swiglu_device.h`）

### runtime

- `include/shelf/runtime/dflash2_spec_decoder.h`
- `src/shelf/runtime/dflash2_spec_decoder.cpp`
- `src/shelf/runtime/gdn_spec_history.hip` と
  `include/shelf/runtime/gdn_spec_history.h`
- `src/shelf/runtime/spec_decode.{h,cpp}`
- `include/shelf/inference/scheduling/scheduled_batch.h`

### engine

- `include/shelf/engine/compute_session.h`
- `src/shelf/engine/speculation.hip`（単発 DFlash2）
- `src/shelf/engine/serve.hip`（DFlash2 session / batcher binding）

### apps

- `src/apps/compute/main.hip`（mode 選択）
- `src/apps/compute/single_request.hip`（表示のみ）
- `src/shelf/engine/speculation.hip`（DFlash2 の実行編成）
- `src/shelf/engine/compute_session.hip`（max output rows / tap の引き継ぎ）

### build / tests

- `cmake/options.cmake`
- `cmake/targets.cmake` / `cmake/apps.cmake` / `cmake/tests.cmake`
- required: `test_dflash2_config` /
  `test_dflash2_weight_contract` / `test_dflash2_feature_concat` /
  `test_dflash2_grouped_dynamic_conv` / `test_dflash2_bf16_geometry` /
  `test_dflash2_rope` / `test_dflash2_attention` / `test_dflash2_topk` /
  `test_dflash2_candidate_selector` / `test_dflash2_kv_ring` /
  `test_dflash2_attention_ring` / `test_dflash2_radix_topn` /
  `test_gdn_spec_history`
- perf（label `gpu1;perf`、正しさテストと分離）: `test_dflash2_radix_topn_perf` /
  `test_dflash2_batch_perf`
- optional / external files（model dir が必要）: `test_dflash2_weight_real` /
  `test_dflash2_target_taps` / `test_dflash2_mixed_batch` /
  `test_dflash2_batch_e2e` / `test_dflash2_tp_e2e`（label `gpu2`）

verify の受理結果は残り token 数と停止 token の最初の位置で制限してから、
target と DFlash2 context の状態を確定する。停止 token 自体は出力し、その後の行は確定しない。round の入力 `pending_token` が停止 token の場合は、
step の先頭で何も draft せず `finished=true`（出力 0 個）を返す。

### 構造化出力との併用

トークンの許可マスクは単一 GPU 専用である。`TpCoordinator::on_execute` はマスク付き要求を実行前に `unsupported` で拒否する。木検証は PLE 状態を持つターゲットでは利用できない。

単一 GPU の DFlash2 有効時は、構造化出力付き要求で draft と verify の
間で server と行別 bitmask を 1 往復交換する 2 phase round で動作する（MTP は引き続き
通常 decode へフォールバックする）。

- **prefill**: `dflash2_spec_prefill` の最終 chunk に初期 `token_bitmask` を適用する
  （reasoning 遅延 grammar 中は適用しない）。
- **Phase A（draft）**: `dflash2_spec_propose_slot` で最大 `K` 個の draft token を生成し、
  `draft_round_id` を進めて mask 待ち状態（`DraftMaskState::PendingMask`）へ移す。
  stdio server は `{"event":"draft","request_id":...,"round_id":...,"draft_tokens":[...]}`
  を送信する。
- **server 応答（`draft_masks`）**: server は `draft_tokens` を先頭から grammar で検証し、
  受理可能な先頭長 `valid_prefix` と `valid_prefix + 1` 行分の bitmask を
  `{"op":"draft_masks","request_id":...,"round_id":...,"valid_prefix":...,"bitmasks":[...]}`
  で返す。stdio server は `valid_prefix` を超える行を全許可（`0xffffffff`）で埋めた
  固定 `K + 1` 行の device buffer を用意し、`DraftMaskState::Ready` へ進める。
- **Phase B（verify）**: `dflash2_spec_step_batch` は事前生成済み draft
  （`precomputed_drafts`）と行別 bitmask（`token_bitmask` / `token_bitmask_row_stride_words`）
  を使って固定 `K + 1` 行の verify を実行し、受理 draft 数の上限を
  `max_accept_drafts = valid_prefix` で制限する（`valid_prefix == 0` のときは row 0 の
  correction token のみを採用する）。
- **reasoning 遅延 grammar**: thinking 中（`grammar_delayed == true`）は server との
  mask 往復を行わず通常どおり DFlash2 を実行する。`stop_after_token` に close token を
  設定し、自然な出力または thinking 予算による強制置換で close token を検出した位置で
  出力と commit（GDN / KV / DFlash2 context）を切り詰め、次 round から grammar を有効化する。
- **`need_mask` 抑止**: DFlash2 の構造化出力経路で出力する `token` event には
  `"need_mask": false` を付与する。server は `grammar.accept(token)` で状態のみを進め、
  不要な単一行 `mask` コマンドを送らない。
- **HIP graph と高速経路**: bitmask 付き verify（8 / 10 / 16 行）は executor の固定
  device bitmask staging（`graph_token_bitmask_staging`）と `has_token_bitmask` 付きの
  graph cache key により HIP graph capture / replay に対応する（[sampling.md](sampling.md)）。
  制約付き slot では tree verify・device token bridge・`--dflash2-adaptive` による通常 decode
  への切り替えを無効化する一方、非制約 batch は既存の device token bridge + HIP graph
  高速経路を維持する。

### 投機の適応制御

DFlash2 の適応制御（`--dflash2-adaptive`）は既定で有効であり、単発 CLI とバッチャーで要求ごとに幅を決める。固定幅で実行したい場合は `--no-dflash2-adaptive` を指定する。TP 実行ではホストが決めた検証列と行境界を全ランクに渡す。
N-gram のヒットと制約付き slot は観測回数に含めない。予算クランプ等で検証幅が `current_k` と異なるラウンドも打ち切り幾何分布の最尤推定として観測に組み込む。
chain と tree は設定した最大幅で作業領域を確保し、ラウンドごとの幅はその範囲に収める。

- **Geometric-MLE 継続率推定**: 検証幅 `K > 0`・受理数 `a` に対し、分子 `a`・分母 `a + I[a < K]` の EMA（係数 `0.12`）の比を `[0, 1]` へクランプして継続率 `p_hat` を推定する。最小切替間隔は `4` ラウンド。
- **並列度連動上限 `K_max(c)` とコスト認識選択**: 候補幅は `K = 1` を除外した `{0} ∪ [2, K_max(c)]`（設定値が `1` の場合のみ `{0, 1}`）とする。`K_max(c)` は `c = 1` で設定値、`c = 2..4` で最大 `3`、`c >= 5` で最大 `2` とし、自動予算と自動配分を併用する場合は、さらに予算を同時要求数で割って候補幅を制限する。明示予算や配分方式を指定した場合は、配分器が要求ごとの幅を調整する。実測ベースのラウンドコストモデル `C(c, K)` に対して `(1 + Σ_{j=1}^K p_hat^j) / C(c, K)` を最大化する `K*` を選ぶ。微小振動と一部の要求によるバッチ全体の遅延を防ぐため、通常切替は `4%`、AR 突入は `c = 1` で `12%`（2 連続判定）、`c >= 2` で `28%`（3 連続判定）のヒステリシスを適用し、`K > 2` からは一旦 `K = 2` を経由する。AR が現在の幅と中間の幅の両方を突入しきい値以上に上回る場合、中間の幅へ移る際に通常切替の 4% は要求しない。
- **動的 AR 退避と定期プローブ復帰**: 受理率低下により動的 AR（`K = 0`）へ退避した場合、初期 `12` ラウンド（失敗時倍増、最大 `32` ラウンド）ごとに `K = 2` で 1 ラウンドのプローブ検証を行い、受理率回復時に自動復帰する。`</think>` 境界を検出した際は EMA の重みを軽量減衰（`0.5` 倍）し、動的 AR 中は即時プローブを予約する。境界を越えたら低受理の連続判定をやり直す。
- `--spec-verify-budget 0` と `--spec-budget-policy auto` が既定である。チェーン検証の自動予算は [既定ポリシー](default_policies.md) に従う。実効予算が 64 行なら `c <= 21` で投機を許可し、`3 × 同時要求数 > 実効予算` となる `c >= 22` で自動 AR へ移行する。正の明示予算または `balanced` / `concentrate` の指定時には、このしきい値で一律に AR へ移行しない。制約付きの要求もチェーン検証の総行数に含め、予算を使い切った後のアンカーは個別に処理する。木検証は独自の検証計画に従う。
- チェーンで一部の候補を棄却した場合は、最初の棄却行の直前に保存した QSA の部分キー・件数と PLE の履歴を復元する。ツリーでは採用した行のキーを `key_journal` から順に再生する。適応バッチで複数要求が Verify Megakernel を使えるときは HIP Graph の再キャプチャを省く。
- 並列度上限は次の検証の前に適用し、この変更も切替回数に含める。終了時の `acc_ema` は最後の観測値までの `p_hat` で、観測がまだなければ `samples=0 acc_ema=0` になる。幅と同時投機数は [compute の操作方法](../user/compute.md) と [環境変数一覧](../user/env_vars.md) を参照。

- 生成上限、系列の空き、thinking budget に応じて実際の検証幅を短くする。線形の適応型 verify は、draft 数がゼロのセッションもターゲットの1行として同じバッチに含める。バッチ検証で共有した中間結果は、単独 forward によって上書きされる前に各要求が消費する。
- GDN commit のスロットはセッションに結び付けたときに設定する。チェーン検証では
  compact log の先頭をその要求の開始行まで進め、木検証では採用経路の絶対行を使う。
  各 rank は同じ commit 用 descriptor を次のラウンドでも再利用する。
- prefix の境界で保存できるセッションは、受理した区間の途中でも境界時点の状態を保存する。経路別の条件は [prefix cache の DFlash2 経路](prefix_cache.md#dflash2-経路) を参照。
- `DFLASH2_ACCEPTANCE_RATE` は受理した提案数を検証した提案数で割った値である。`DFLASH2_FULL_ACCEPT_RATE` は全提案を受理した要求ラウンドの割合で、提案数ゼロの要求は分母に含めない。
- DFlash2 の serve における compact verify は request 数と draft 数に関係なく、
  既定で lossy chunk を使う。`SHELF_GDN_VERIFY_CHUNKED=0` で serial に戻せる。
  `SHELF_GDN_VERIFY_CHUNKED_EXACT=1` を指定すると exact chunk を使う。

chunk verify は lossy・exact とも逐次計算との bit 一致を保証せず、単一 request でも
非投機 greedy と生成列が異なる場合がある。batch 形状でも生成列は分岐する。
速度と生成列の評価、制限は [調査結果](../research/20261111/dflash2_policy.md) を参照。

## Online N-gram との併用

単一要求の線形検証ではドラフタの候補と履歴からのコピーを組み合わせる。複数要求では各スロットの行予算に従う。[照合と検証の仕様](online_ngram.md)
