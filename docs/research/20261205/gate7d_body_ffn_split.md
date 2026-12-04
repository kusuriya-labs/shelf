# Gate 7-D 続き 受入記録 — Qwen4 の body / FFN 分離と namespace 集約

- 実施日: 2025-12-05
- 基点 commit: `024b3e6b`（qwen4_hybrid / qwen4exp / qwen4moe の models/qwen4 集約）
- build: `build-gate1`

## 1. 目的

`docs/refactor/Shelf_Gate7_QwenFamily_Unification_Guide.md` §5.2 の完了条件のうち、
次を満たしていなかった。

- `emit_qwen4_layer()` が無条件に `emit_qwen4_moe()` を呼び、Qwen4 の layer 配線が
  MoE 専用設定を直接要求していた。
- `Qwen4TextConfig` の読み込みが MoE 固有 field の検証を必須にしていた。
- `qwen4exp::` / `qwen4moe::` が旧 namespace の alias として残り、型の正本が
  2 つに見えていた。
- `qwen4exp` / `qwen4moe` の `executor_definition.cpp` が state pool layout と
  PLE hook を二重実装していた。

## 2. Layer 配線から FFN を切り離した

`include/shelf/models/qwen4/model/layer_lowering.h` から MoE 固有 field
（`moe_geometry` / `moe_weights` / `moe_indices`）を除去した。共通 layer 配線は
次の 2 関数に分かれる。

```cpp
Result<Qwen4LayerBodyOutput> emit_qwen4_layer_body(
    Emitter&, const Qwen4LayerLowering&, ValueId hyper, const char* prefix);
Result<ValueId> emit_qwen4_layer_apply(
    Emitter&, const Qwen4LayerLowering&, const Qwen4LayerBodyOutput&,
    ValueId ffn_output, const char* prefix);
```

`Qwen4LayerBodyOutput` は `residual_after_attn` / `ffn_input` / `ffn_injection` を返す。
FFN の emit は producer 側が選ぶ。

`include/shelf/models/qwen4/moe/moe_lowering.h` に MoE producer を置いた。

```cpp
struct Qwen4MoeLayerLowering : Qwen4LayerLowering {
    Qwen4MoeLoweringGeometry moe_geometry;
    Qwen4MoeWeights moe_weights;
    Qwen4MoeLoweringIndices moe_indices;
};
Result<ValueId> emit_qwen4_moe_layer(...);
```

Qwen4 の lowering は `Qwen4MoeLayerLowering` と `emit_qwen4_moe_layer` を使う。
将来 Dense FFN を追加するときは `Qwen4LayerLowering` を再利用し、`emit_*` と
後段の `emit_qwen4_layer_apply` だけを差し替えればよい。

## 3. MoE 固有 config 検証を qwen4/moe へ移した

`include/shelf/models/qwen4/moe/config.h` を追加した。

```cpp
Status validate_moe_ffn_config(const MoeConfig& ffn);
Result<Qwen4TextConfig> read_qwen4_moe_text_config(const std::string& model_dir);
```

`read_qwen4_text_config()` から次を削除した。

- `norm_topk_prob` の unsupported 判定
- `num_experts` / `num_experts_per_tok` / `moe_intermediate_size` /
  `shared_expert_intermediate_size` の必須検証

現在の公開 checkpoint は必ず MoE なので、読み込み経路は
`read_qwen4_moe_text_config()` を通し、既存の拒否条件を維持した。

- `qwen4/exp/config.h` の `read_qwen4exp_text_config()` は MoE 検証付き reader を呼ぶ
- `qwen4/moe/{load,model,tp_rank_model}.cpp` は `read_qwen4_moe_text_config()` を呼ぶ
- `model_weights_factory` は `num_experts != 0` のとき MoE 検証を通す

## 4. namespace の集約

`qwen4exp::` を `shelf::qwen4::exp::`、`qwen4moe::` を `shelf::qwen4::moe::` に
統一した。

- `namespace qwen4exp {` → `namespace qwen4 { namespace exp {`
- `namespace qwen4moe {` → `namespace qwen4 { namespace moe {`
- 参照側の `qwen4exp::` / `qwen4moe::` を一括置換

`include/shelf/models/tp_rank_model.h` と `pipeline_stage_model.h` の前置宣言も
`qwen4::exp` / `qwen4::moe` に統合した。

## 5. executor_definition の重複除去

`qwen4exp` と `qwen4moe` の `executor_definition.cpp` に重複していた
state pool layout と PLE hook を共通化した。

- `include/shelf/models/qwen4/model/state_pool_layouts.h`:
  `qwen4_state_pool_layouts()` を 1 実装
- `include/shelf/models/qwen4/model/ple_hook.h`:
  `install_ple_input_hook()` を 1 実装
- `qwen4/exp/state_pool_layouts.h` は共通実装を呼ぶ薄い wrapper にした

## 6. 境界テストの実効性回復

`test_architecture_boundaries` は削除済みの `models/qwen4exp` / `models/qwen4moe`
を scan していたため、これらの規則が空回りしていた。実在する
`models/qwen4` を scan するよう修正した。

- family が Executor / state pool を生成しないことの検査対象を `models/qwen4` に変更
- Qwen4 logical schema の重複検査を `qwen4/exp` / `qwen4/moe` に変更
- compute app / engine の禁止 header を `shelf/models/qwen4` に変更

```text
test_architecture_boundaries: passed=1987 failed=0
```

## 7. 検証

| 項目 | 結果 |
|---|---|
| configure / incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=1987, failed=0 |
| `test_qwen4_definition_contract` | PASS |
| `test_qwen4exp_lower` | PASS（22 passed） |
| `test_qwen4exp_layer` / `qsa_layer` / `qsa_site` / `ple_site` / `hyper_site` / `gdn_gate` | PASS |
| `test_qwen4exp_ngram` / `ple_prefetch` / `test_ple_batch_gather` | PASS |
| `test_qwen4moe_fp8_grouped` / `test_qwen4moe_embedding` | PASS |
| `test_looped_qwen4exp_contract` | PASS |
| `test_model_identity` / `test_executor_footprint` | PASS |
| `test_qwen4exp_load`（実 checkpoint 74 GiB） | PASS |
| `test_qwen4moe_load`（実 checkpoint 57 GiB） | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

Graph/Program 署名は `2386dc92` baseline と一致:

```text
$ diff base3_test_qwen4exp_lower.log test_qwen4exp_lower.log
（差分なし）
```

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.980 | — | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.982 | 7019692032 | 487,198,262,328 |

EP=2 の KV 予約が記録済みの `7021854720` から `7019692032` に変わったのは、
他プロセスの VRAM 使用で auto arena の容量がわずかに変動したためである。
空き VRAM が `31.79 GiB` の状態で再実行すると `7021854720` に戻ることを確認した。
token は一致しており、コード由来の差ではない。

```text
$ amd-smi metric --mem-usage（空き 31.79 GiB のとき）
ARENA auto: device=0 free=31.79 GiB capacity=30.98 GiB
KV_POOL_RESERVED_BYTES=7021854720
GENERATED_IDS=487,198,262,328
```

## 8. 未実施

- Dense Qwen4 の FFN producer 実装（未公開仕様のため対象外）。
- `Qwen4LayerWeights::mlp` を MoE 専用 owner へ移す weight 構造の分離。現時点では
  `Qwen4LayerWeights` が `Qwen4MoeWeights mlp` を保持している。
- `exp/` に残る alias header（`layer_lowering.h` など）の削除。G7-F で扱う。
- target 名の統合（`shelf_qwen4*` → `shelf_qwen4`）。G7-F / G7-G で扱う。
- G7-E 残り、G7-F、G7-G、G7-H、Gate 8〜9。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。

## 9. 判定

Qwen4 の layer 配線は FFN producer から独立し、共有 config は MoE 固有検証を
要求しなくなった。旧 namespace は `shelf::qwen4::exp` / `shelf::qwen4::moe` に
集約され、`executor_definition` の state pool / PLE hook は 1 実装になった。
build、境界テスト、Qwen4 の lowering / load / FP8 grouped、実 checkpoint は PASS。
weight 構造の分離と G7-E 以降が残るため Gate 7 全体は **未検証**。
