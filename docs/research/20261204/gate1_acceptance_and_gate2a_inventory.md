# Gate 1 受入と Gate 2-A 棚卸し

- 実施日: 2026-12-04
- baseline: Gate 1 完了時点の `41f59367`
- 対象: `docs/refactor/Shelf_Gate1_Runtime_Decoupling_Guide.md` の G1-H、`Shelf_Gate2_ModelDefinition_Unification_Guide.md` の G2-A

## Gate 1-H 受入結果

### ビルド

`cmake --build build-gate1 --parallel 16` が全ターゲットで成功した。HIP Graph の既定構成で確認した。

### required suite

`ctest --test-dir build-gate1 -L '^required$' --output-on-failure` を実行した。

- 278 件中 275 件成功
- 失敗 3 件
  - `test_inkling2_gpu`
  - `test_inkling2_exl3_gpu`
  - `test_fp8_kernel_spill_contract`

上記 3 件は base commit の `build/` でも同一に失敗することを確認した。今回の変更対象外である。

### GPU 実行

モデル `models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw`、gfx1201、GPU 0、1 rank で実行した。

| 項目 | 変更前 (main `2386dc92`) | 変更後 (`41f59367`) |
|---|---|---|
| pp 128 tokens | 262.45 tok/s | 269.59 tok/s |
| tg context 128, 8 tokens | 32.02 tok/s | 32.04 tok/s |
| execution_workspace_bytes | 326167040 | 326167040 |
| rank0_arena_used_bytes | 13676604544 | 13676604544 |

`execution_workspace_bytes` と `rank0_arena_used_bytes` は一致した。pp/tg の差は測定ばらつきの範囲で、有意な劣化は確認されなかった。

greedy 生成の決定論的一致を確認した。同一プロンプト（token id 100..107）と `--max-new-tokens 4` で、両 build の生成結果は次のとおり一致した。

```text
GENERATED_IDS=16362,32392,48,32392
```

### 未検証

以下は今回の受入では未実施である。PASS として扱わない。

- TP/PP/EP の実 checkpoint 実行
- Qwen4Exp / Qwen4MoE の実 checkpoint 実行
- MTP / DFlash2 の実 checkpoint 実行
- Looped 実行の実 checkpoint 実行
- 上記構成の性能・メモリ比較
- HIP Graph OFF 構成のビルドと実行

## Gate 2-A producer / consumer 棚卸し

### 正本

- 定義契約: `shelf::runtime::ExecutorModelInput`
- コンパイル: `shelf::runtime::plan_executor`
- 実行器構築: `shelf::runtime::create_executor_from_plan`
- 計画: `shelf::runtime::ExecutorPlan`

### 現行 producer

| family | 定義生成の入口 | Single | TP rank | PP stage |
|---|---|---|---|---|
| Qwen35 Dense | `qwen35/runtime/executor_model.cpp::plan_model_executor` | `LoadedModel::plan_executor` | `Qwen35TpRankModel::plan_executor` | `Qwen35PipelineStageModel::plan_executor` |
| Qwen35 MoE | `qwen35moe/runtime/tp_rank_model.cpp::plan_moe_model_executor` | `LoadedModel::plan_executor` | `MoeTpRankModel::plan_executor` | `Qwen35MoePipelineStageModel::plan_executor` |
| Qwen4Exp | `qwen4exp/runtime/tp_rank_model.cpp::plan_qwen4exp_model_executor` | `LoadedModel::plan_executor` | `Qwen4ExpTpRankModel::plan_executor` | `Qwen4ExpPipelineStageModel::plan_executor` |
| Qwen4MoE | `qwen4moe/runtime/executor.cpp::plan_model_executor` | `LoadedModel::plan_executor` | `Qwen4MoeTpRankModel::plan_executor` | 未対応 |
| PLaMo3 | `LoadedModel::plan_executor` 内で lowering | `LoadedModel::plan_executor` | 未対応 | 未対応 |
| Hunyuan Dense | `LoadedModel::plan_executor` 内で lowering | `LoadedModel::plan_executor` | 未対応 | 未対応 |
| MTP draft | `runtime/mtp/mtp_drafter.cpp` の single / shared draft | drafter executor | per-rank input | 対象外 |

### consumer

- `engine/compute_session.hip`: Single の `plan_executor` と呼出し
- `runtime/tp/tensor_parallel.cpp`: rank の `plan_executor`
- `runtime/tp/pipeline_parallel.cpp`: stage の `plan_executor`
- `runtime/mtp/mtp_drafter.cpp`: target の plan と draft の plan
- `runtime/dflash2/dflash2_spec_decoder.cpp`: target executor の状態参照
- `tests/` と `src/apps/bench`: producer を直接構築する経路

### hook

`post_create`、`after_batch`、`external_input_preparer`、`external_prefix_restore`、`external_input_stateless`、`validate_geometry` の登録箇所を棚卸し対象とする。Qwen4Exp / Qwen4MoE の PLE hook と expert cache hook は Gate 2-B の移送対象である。

### Gate 2-A の残作業

- 各 producer の差分比較用 baseline fixture の作成
- Single / TP / PP で同一入力から同一 `ExecutorModelInput` が得られることの比較テスト
- `plan_executor` が保持する lowering 結果と `ExecutorConfig` 解決値の一覧化
