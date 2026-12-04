# Gate 7-C 続き 受入記録 — block geometry の Dense/MoE 共通化

- 実施日: 2025-12-05
- 基点 commit: `abfc67d6`（G7-C ディレクトリ統合）
- build: `build-gate1`

## 1. 何が重複していたか

Dense と MoE の lowering は、どちらも 1 層ごとに `HybridBlockLowering` を組み立て、
config から同じ寸法を読んでいた。

| 項目 | Dense | MoE |
|---|---|---|
| `key_heads` / `value_heads` / `key_head_dim` / `value_head_dim` / `conv_kernel` | config から設定 | config から設定（同一式） |
| `query_heads` / `kv_heads` / `head_dim` / `rotary_dim` / `rope_theta` | 同上 | 同上 |
| `out_dtype` | `tp_combine_f32` で F32/BF16 | BF16 固定 |

## 2. 共通化した helper

`include/shelf/models/common/qwen_backbone/block_geometry.h` を追加した。

```cpp
struct LayerGeometryInputs {
    std::uint32_t local_key_heads, local_value_heads, local_query_heads, local_kv_heads;
    std::uint32_t key_head_dim, value_head_dim, conv_kernel, attention_head_dim;
    std::uint32_t rotary_dim;
    float rope_theta, rope_attention_factor, eps;
};

void fill_gdn_lowering_geometry(const LayerGeometryInputs&, GdnLoweringGeometry&);
void fill_gated_attention_lowering_geometry(const LayerGeometryInputs&,
                                            GatedAttentionLoweringGeometry&);
void fill_block_geometry(const LayerGeometryInputs&, bool is_gdn, bool tp_combine_f32,
                         HybridBlockLowering&);
```

`QwenHybridConfig` を引数に取らないのは、`qwen_backbone` が config 型に依存しない
という既存の境界規則（`test_architecture_boundaries`）に従うためである。呼び出し側が
config から解決した寸法値を渡す。

MoE lowering はこの helper を使うよう変更し、Dense 側の値設定と同じ経路になった。

## 3. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=1968, failed=0 |
| `test_qwen35moe_lowering` | PASS（69 passed） |
| `test_qwen35moe_executor` | PASS（failed=0） |
| `test_qwen35_lowering_contract` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

Graph/Program 署名は `2386dc92` baseline と一致:

```text
$ diff base3_test_qwen35moe_lowering.log fresh_moe_lowering.log（数値正規化）
（差分なし）
$ diff base3_moe_executor.log fresh_moe_executor.log（sampled / PASS 行）
（差分なし）
```

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | — | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328 |

## 4. 途中で見つけた回帰

最初の実装で `LayerGeometryInputs` の `key_head_dim` / `value_head_dim` /
`conv_kernel` / `attention_head_dim` を設定し忘れ、GDN view の feature range が 0 に
なって `invalid shape key` で失敗した。テストログで検出し、値を設定して解消した。
最終状態では baseline と一致している。

## 5. 未実施

- **config と weights の実装統合**: `MoeFfnConfig` / `MoeFfnWeights` は MoE 固有の
  構造（routed expert plane・router・shared expert）を持ち、Dense の
  `DenseFfnConfig` / `DenseFfnWeights` と統合できる共通部分がない。統合すると
  片方に不要な field が入るため、G7-C の範囲では統合しない。
- G7-D（`shelf::qwen4` 集約と `qwen4_hybrid` 解体）、G7-F、G7-G/H。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。
- Gate 8〜9。

## 6. 判定

block geometry の per-layer 設定は 1 実装になった。config / weights の型は FFN 構造が
本質的に異なるため統合せず、その判断根拠を記録した。build、境界テスト、
Qwen35 Dense/MoE 回帰、実 checkpoint は PASS。G7-D 以降が残るため、Gate 7 全体は
**未検証**。
