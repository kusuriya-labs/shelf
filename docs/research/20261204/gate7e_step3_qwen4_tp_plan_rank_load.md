# Gate 7-E step 3 受入記録 — Qwen4 TP plan と rank load orchestration の共通化

- 実施日: 2026-12-04
- 基点 commit: `90eb5c7f`（G7-E step 2）
- build: `build-gate1`

## 1. TP plan の共通化

`include/shelf/models/common/qwen4_hybrid/tp_plan.h` を追加した。

```cpp
struct Qwen4TpPlanRequest {
    std::uint32_t tp_size = 1;
    std::uint32_t tp_rank = 0;
    std::uint32_t backbone_tp_size = 0;
    std::uint32_t backbone_tp_rank = 0;
    bool shard_lm_head = false;
    bool shard_mtp = false;
};

Result<::shelf::weights::TensorPartitionPlan> build_qwen4_tp_plan(
    const Qwen4TextConfig& config, const Qwen4TpPlanRequest& request);
```

両 loader の `build_tp_plan` は `Qwen4TpPlanRequest` を組み立てて共通関数を呼ぶだけに
なった。backbone の `build_hybrid_partition` / `add_hybrid_layer_partitions` /
`add_lm_head_partitions`、TP=1 の早期 return、1/2/4 の検証、layer 順序は同一実装。

`ep_size` での `num_experts` 検証は、Exp だけが plan 構築前に明示的に行っていたため
family 側に残し、メッセージも維持した。MoE 側は同じ検証を expert load 内で行う。

## 2. rank load orchestration の共通化

`include/shelf/models/common/qwen4_hybrid/rank_load.h` を追加した。

| helper | 共有する処理 |
|---|---|
| `load_qwen4_embedding` | pinned host を設定して `embed_tokens` を読む |
| `load_qwen4_lm_head` | `quantize_int8_w32` を設定して `lm_head` を読む |
| `load_qwen4_layer_body` | attn HC → mlp HC → attention → FFN → PLE の順で 1 層を読む |
| `qwen4_layer_range` | stage の layer range / embed / final の first-last 規則 |

FFN だけは checkpoint 契約ごとに異なるため、`emit_ffn` コールバックで渡す。

- Exp: `hybrid ? load_shared_moe : load_moe(...expert_host...)`
- MoE: `load_moe(...)`

両 loader の `load_qwen4exp_rank` / `load_rank` は同じ層順序・同じ
`hipStreamSynchronize` 位置・同じ MTP 条件を使う。Exp 固有の CPU MoE 予備計算
（`SHELF_MOE_CPU_RESERVE_MIB`、hot/cold slot 決定）と host expert slot map は
そのまま family 側に残した。

## 3. 重複削減

```text
qwen4exp_load.cpp: 1,915 → 1,885 行
qwen4moe_load.cpp:   850 →   820 行
新規共通: tp_plan.h 72 行 + rank_load.h 93 行
```

## 4. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS |
| `test_architecture_boundaries` | passed=1984, failed=0 |
| `test_qwen4exp_load`（実 checkpoint 74 GiB） | PASS |
| `test_qwen4moe_load`（実 checkpoint 57 GiB） | PASS |
| `test_qwen4moe_fp8_grouped` | PASS（grouped == dense bitwise、CPU 参照一致） |
| `test_qwen4exp_ngram` / `test_qwen4exp_ple_prefetch` | PASS |
| `test_qwen4_definition_contract` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

実 checkpoint の証拠:

```text
qwen4exp_load rc=0  ok: EXL3 expert TP rejects an unaligned N/K split
qwen4moe_load rc=0  PASS
qwen4moe_fp8_grouped: grouped output is bitwise identical to the dense path
```

境界テストは family loader が `load_qwen4_embedding` / `load_qwen4_lm_head` /
`load_qwen4_layer_body` を再定義した場合に失敗する規則を追加した。`build_tp_plan`
は family 固有の入口（検証メッセージと ep 規則）を残すため、再定義禁止の対象外にした。

## 5. 未実施

- G7-E step 4〜6: `load_rank` の reader open / plan / names 組み立ての更なる共通化、
  resident bytes / EXL3 shape / residency descriptor。
- G7-B（`ModelFamily` 分類分離）、G7-C（qwen35/moe）、G7-D（`shelf::qwen4` 集約）、
  G7-F（hybrid 解体）、G7-G/H（CMake・境界・性能）。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。

## 6. 判定

Qwen4 の TP plan と 1 rank 分の load orchestration は 1 実装になり、encoding と FFN の
差分だけが family に残った。build、境界テスト、2 つの実 checkpoint、FP8 grouped の
bitwise 一致は PASS。G7-E の残り step と G7-B〜H が残るため、Gate 7 全体は **未検証**。
