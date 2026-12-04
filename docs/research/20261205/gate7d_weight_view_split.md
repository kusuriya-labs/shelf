# Gate 7-D 完了 受入記録 — Qwen4 body weight と MoE FFN weight view の分離

- 実施日: 2025-12-05
- 基点 commit: `28b017da`（G7-D layer/FFN 分離・namespace 集約）
- build: `build-gate1`

## 1. 目的

`docs/refactor/Shelf_Gate7_QwenFamily_Unification_Guide.md` §5.2 の
「`Qwen4LayerWeights::mlp` のような MoE 固有 member は MoE 構造に所属させる。
HC/attention/PLE の body weight view と FFN weight view を分ける」を満たす。

変更前は `Qwen4LayerWeights` が `Qwen4MoeWeights mlp` を必須 member として持ち、
`Qwen4RankWeights` が expert host arena / slot map / route freq / expert 数を
直接保持していた。Qwen4 Dense を追加するとき、body weight view が MoE FFN を
要求してしまう構造だった。

## 2. body weight view

`include/shelf/models/qwen4/model/weights.h`

```cpp
struct Qwen4LayerWeights {
    Qwen4HyperConnectionWeights attn_hyper_connection;
    Qwen4HyperConnectionWeights mlp_hyper_connection;
    Qwen4AttentionWeights attention;
    Qwen4PleWeights ple;
};
```

`Qwen4RankWeights` は embed_tokens / lm_head / mixer / body layers / MTP body /
pinned_host のみを持つ。`resident_bytes()`、`exl3_linear_shape()`、
`mtp_exl3_linear_shape()` も body 分だけを数える。

## 3. MoE FFN weight view

`include/shelf/models/qwen4/moe/weights.h`

```cpp
struct Qwen4MoeWeights { router, shared_gate, shared_*, gate/up/down_experts,
                         *_host, Qwen4ExpertRange experts };

struct Qwen4MoeRankWeights : Qwen4RankWeights {
    std::vector<Qwen4MoeWeights> ffn;   // layers と同じ添字
    Qwen4MoeWeights mtp_ffn;            // MTP draft の FFN
    PinnedHostArena expert_host;
    gpu::Tensor expert_slot_map;
    gpu::Tensor expert_route_freq;
    std::uint32_t vram_experts;
    std::uint32_t host_experts;
    resident_bytes();                   // body + ffn + mtp_ffn
    host_expert_bytes();
};
```

body へのアクセスは継承で維持し、FFN だけ `ffn[i]` / `mtp_ffn` に変えた。
`Qwen4ExpRankWeights` と `qwen4::moe::RankWeights` は
`Qwen4MoeRankWeights` を指す。

## 4. 参照の更新

| 変更前 | 変更後 |
|---|---|
| `weights.layers[l].mlp.*` | `weights.ffn[l].*` |
| `weights.mtp.layer.mlp.*` | `weights.mtp_ffn.*` |
| `Qwen4RankWeights`（MoE 経路） | `Qwen4MoeRankWeights` |
| `expert_residency(const Qwen4RankWeights&)` | `expert_residency(const Qwen4MoeRankWeights&)` |

`qwen4/weights/rank_load.h` は body と FFN を別の引数で受け取るようにし、
`load_qwen4_layer_body(..., Qwen4LayerWeights& out, Qwen4MoeWeights& ffn_out, ...)`
とした。`load_qwen4_rank_body` は `out.ffn[layer]` を渡す。

## 5. 検証

| 項目 | 結果 |
|---|---|
| configure / incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=1987, failed=0 |
| `test_qwen4_definition_contract` | PASS |
| `test_qwen4exp_lower` | PASS（22 passed）。署名は baseline と一致 |
| `test_qwen4exp_layer` / `qsa_layer` / `qsa_site` / `ple_site` / `hyper_site` / `gdn_gate` | PASS |
| `test_qwen4exp_ngram` / `ple_prefetch` / `test_ple_batch_gather` | PASS |
| `test_qwen4moe_fp8_grouped` / `test_qwen4moe_embedding` | PASS |
| `test_looped_qwen4exp_contract` / `test_looped_qwen4exp_kernels` | PASS |
| `test_weight_slot_validation` | PASS |
| `test_qwen35moe_lowering` / `test_qwen35_lowering_contract` | PASS（非回帰） |
| `test_qwen4exp_load`（実 checkpoint 74 GiB） | PASS |
| `test_qwen4moe_load`（実 checkpoint 57 GiB） | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

Graph/Program 署名:

```text
$ diff base3_test_qwen4exp_lower.log test_qwen4exp_lower.log
（差分なし）
```

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | 18541969408 | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328 |

## 6. 未実施

- `test_qwen4exp_mtp` はこの build で `SHELF_BUILD_OPTIONAL_TESTS=OFF` のため未登録。
  MTP lowering のコードは `mtp_ffn` へ追従済みで、`test_qwen4exp_lower` の
  MTP 相当の検証は通っているが、実 checkpoint の MTP 実行は未検証。
- `exp/` に残る alias header（`layer_lowering.h` など）の削除。G7-F で扱う。
- target 名の統合（`shelf_qwen4*` → `shelf_qwen4`）。G7-F / G7-G で扱う。
- G7-E 残り、G7-F、G7-G、G7-H、Gate 8〜9。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。

## 7. 判定

Qwen4 の body weight view から MoE FFN が外れ、FFN weight view は
`qwen4/moe` の `Qwen4MoeWeights` / `Qwen4MoeRankWeights` が所有するようになった。
build、境界テスト、Qwen4 lowering / load / FP8 grouped、Qwen35 非回帰、
実 checkpoint は PASS。G7-D はここで完了。G7-E 以降が残るため Gate 7 全体は
**未検証**。
