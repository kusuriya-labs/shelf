# Gate 6-F 受入記録 — block / head / weight_slot helper の backbone 集約

- 実施日: 2026-12-04
- 基点 commit: `50a06fd6`（Gate 6-B/F）
- build: `build-gate1`、clean build `build-gate6f-clean`

## 1. 移動した共有 helper

| 旧 | 新 |
|---|---|
| `qwen_hybrid/block_lowering.h` | `qwen_backbone/block_lowering.h`（`shelf::qwen_backbone`） |
| `qwen_hybrid/head_lowering.h` | `qwen_backbone/head_lowering.h`（`shelf::qwen_backbone`） |
| `qwen_hybrid/weight_slot.h` / `.cpp` | `qwen_backbone/weight_slot.h` / `.cpp`（`shelf::qwen_backbone`） |

移動した型・関数:

- `HybridBlockLowering` / `HybridBlockOutput` /
  `emit_hybrid_block_input_norm` / `emit_hybrid_block_attention` / `emit_hybrid_block`
- `HybridHeadLowering` / `HybridHeadOutput` / `emit_hybrid_head`
- `make_weight_slot`

`qwen_hybrid/block_lowering.h`、`head_lowering.h`、`weight_slot.h` は
`qwen_backbone` の using alias だけを持つ互換 header にした。既存 caller の
`QH::emit_hybrid_block` / `QH::make_weight_slot` はそのまま動く。

## 2. 依存の変化

- `block_lowering.h` / `head_lowering.h` / `weight_slot.h` の実装を
  `shelf::qwen_backbone` に置くことで、`qwen_backbone` の namespace 内で型が閉じた。
- `weight_slot.cpp` を `shelf_qwen_hybrid` から `shelf_qwen_backbone` の source list
  へ移した。`qwen_hybrid` の source list から外れている。
- `qwen_backbone` の header/source に `qwen_hybrid` への参照は 0 件。

```text
$ rg -n "qwen_hybrid" include/shelf/models/common/qwen_backbone src/shelf/models/common/qwen_backbone
（なし）
```

## 3. 重複 weight view の扱い

- `GdnWeightView` / `GatedAttentionWeightView` は component 固有の引数（使用する
  MatrixWeight の組）なので、`qwen_backbone` 側にそのまま残した。
- `GdnLoweringWeights` / `GatedAttentionLoweringWeights` は lowering で使う
  ポインタ組で、geometry 側 view と役割が異なる。統合すると
  `emit_*` の引数が増えるため、今回は統合しない。
- `make_weight_slot` が全 family の weight binding の唯一の変換であることを
  `test_weight_slot_validation` が引き続き検証する。

## 4. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS |
| clean build (`build-gate6f-clean`) | PASS（`shelf-compute` まで） |
| `test_architecture_boundaries` | passed=1902, failed=0 |
| `test_qwen35_lowering_contract` | PASS（16 passed） |
| `test_qwen35moe_lowering` | PASS（69 passed） |
| `test_qwen4exp_lower` | PASS（22 passed） |
| `test_qwen4exp_layer` / `qsa_layer` / `qsa_site` / `ple_site` / `hyper_site` / `gdn_gate` | PASS |
| `test_ple_batch_gather` / `test_qwen4exp_ngram` | PASS |
| `test_weight_slot_validation` | PASS |
| `test_qwen4_definition_contract` / `test_entry_point_parity` | PASS |
| `test_qwen35moe_executor` / `test_qwen35moe_exl3` / `test_qwen35_pipeline_lowering` | PASS |
| `test_model_definition_contract` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

Graph / Program 署名:

- `test_qwen4exp_lower` の sequence head は移動前と同じ
  `EMBEDDING_LOOKUP,REPEAT_STREAMS,RMS_NORM,LINEAR,LINEAR,SILU,LINEAR,HYPER_MIX,...`
  で PASS。
- `test_qwen35_lowering_contract` / `test_qwen35moe_lowering` /
  `test_qwen4_definition_contract` / `test_entry_point_parity` が同じ plan・
  program・external I/O を検証して PASS。

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | 18541969408 | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328（PLE 24.44 GiB） |

移動前と一致した。

## 5. 未実施

- `GdnWeightView` / `GatedAttentionWeightView` と lowering weights の統合。
  現状は役割が異なるため見送り。
- family ごとの rank / stage weight view の追加共通化。
- `docs/refactor` の Gate 6-H（全体 parity・性能比較）。
- Gate 7〜9、Gate 5 の qwen4exp loader 移動、failure injection、MTP/loop 実 checkpoint。

## 6. 判定

block / head / weight_slot の共有 helper を `qwen_backbone` に集約し、
`qwen_backbone` から `qwen_hybrid` への参照を 0 にした。Graph / Program 署名と
実 checkpoint の token・arena・KV は不変である。weight view の統合と Gate 6-H 以降が
残るため、Gate 6 全体は **未検証**。
