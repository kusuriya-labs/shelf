# Gate 6-C/D/E 受入記録 — Qwen backbone component の正本化

- 実施日: 2026-12-04
- 基点 commit: `a76bd2d2`（GDN 移動前は `b62d5732`）
- build: `build-gate1`（Release、gfx1201）

## 1. 移動したもの

| 旧 | 新 |
|---|---|
| `common/qwen_hybrid/gdn_geometry.h` | `common/qwen_backbone/gdn/geometry.h` |
| `common/qwen_hybrid/gdn_lowering.h` | `common/qwen_backbone/gdn/lowering.h` |
| `common/qwen_hybrid/attention_geometry.h` | `common/qwen_backbone/gated_attention/geometry.h` |
| `common/qwen_hybrid/attention_lowering.h` | `common/qwen_backbone/gated_attention/lowering.h` |
| `common/qwen_hybrid/rope_profile.h` / `.cpp` | `common/qwen_backbone/rope/profile.h` / `.cpp` |
| `common/qwen_hybrid/qsa_indexer_lowering.h` | `common/qwen_backbone/qsa/indexer_lowering.h` |
| `common/qwen4_hybrid/hyper_connection_lowering.h` / `.cpp` | `common/qwen_backbone/hyper_connection/lowering.h` / `.cpp` |
| `common/qwen4_hybrid/ple_lowering.h` / `.cpp` | `common/qwen_backbone/ple/lowering.h` / `.cpp` |

- namespace を `shelf::qwen_hybrid` から `shelf::qwen_backbone` へ移した。
- GDN の `GdnGeometry` / `GdnWeightView` / `GdnFeatureSizes` / `gdn_feature_sizes` /
  `validate_gdn_geometry` / `GdnLowering*` / `emit_gdn`。
- GatedAttention の `GatedAttentionGeometry` / `GatedAttentionWeightView` /
  `GatedAttentionFeatureSizes` / `GatedAttentionLowering*` / `emit_gated_attention`。
- RoPE の `QwenRopeParameters` / `RopeFactorSelection` / `read_qwen_rope_parameters` /
  `resolve_effective_rope_profile` / `rope_max_seq_len_cap`。
- QSA の `QsaIndexerGeometry` / `QsaIndexerWeights` / `QsaIndexerIndices` /
  `QsaIndexerOutputs` / `emit_qsa_indexer`。
- HyperConnection の `HyperConnectionSiteGeometry` / `Weights` / `Indices` /
  `emit_hyper_connection_mix` / `apply` / `site`。
- PLE の `Qwen4PleLoweringGeometry` / `Weights` / `Indices` / `emit_qwen4_ple`。
- 数式、dtype、index、Lora binding、RoPE の factor 選択、CLI override の優先順位は
  変更していない。

## 2. caller の移行

| caller | 変更 |
|---|---|
| `qwen35/model/lower_to_primitives.cpp` | GDN / GatedAttention の新 header を直接 include |
| `qwen_hybrid/block_lowering.h` | GDN / GatedAttention の型と emit を `using` で受ける |
| `qwen4_hybrid/layer_lowering.h` / `.cpp` | GDN / GatedAttention を `shelf::qwen_backbone::*` へ変更 |
| `qwen4_hybrid/qsa_lowering.h` / `.cpp` | GatedAttention の型と emit を `shelf::qwen_backbone::*` へ変更 |
| `qwen35/model/rope_profile.h` | `qwen_backbone/rope/profile.h` を参照 |
| `test_qwen4exp_gdn_gate.cpp` | GDN の新 header と namespace へ変更 |
| `qwen4_hybrid/qsa_lowering.*` | QSA indexer を `qwen_backbone::*` へ変更 |
| `qwen4_hybrid/layer_lowering.*` / `lower_to_primitives.cpp` | HyperConnection / PLE を `qwen_backbone::*` へ変更 |
| `qwen4exp/model/{hyper_connection,ple}_lowering.h` | 新 header を参照 |

## 3. 依存の現状

- GDN / GatedAttention は `qwen_hybrid/geometry_check.h` の
  `checked_product` / `checked_u32` / `checked_double` / `MatrixwiseShapeKey` /
  `validate_matrix` を `using` で利用する。
- GDN / GatedAttention の lowering は `qwen_hybrid/emitter.h` の `Emitter` /
  `LoraLoweringBinding` を `using` で利用する。
- RoPE の `read_qwen_rope_parameters` は `qwen_hybrid::check_config_identity` を
  呼ぶ。identity gate は checkpoint 接続の契約であり、Gate 1/6 の範囲で残す。
- `gdn_state_layout.h` は `QwenHybridConfig` に依存するため今回は移動していない。

## 4. 検証

| test | 結果 |
|---|---|
| full build（incremental） | PASS |
| clean build (`build-gate6-clean`) | PASS（`shelf-bench` / `shelf-compute` まで） |
| `test_architecture_boundaries` | passed=1752, failed=0 |
| `test_qwen35_lowering_contract` | PASS |
| `test_qwen35moe_lowering` | PASS（69 passed） |
| `test_qwen4exp_layer` | PASS（7 passed） |
| `test_qwen4exp_lower` | PASS（22 passed） |
| `test_qwen4exp_qsa_layer` | PASS（7 passed） |
| `test_qwen4exp_gdn_gate` | PASS（2 passed） |
| `test_qwen35_rope_profile` | PASS |
| `test_model_identity` | PASS |
| `test_rope` / `test_rope_yarn` | PASS |
| `test_qsa_indexer_lowering` | PASS（12 passed） |
| `test_qwen4exp_qsa_layer` / `qsa_site` | PASS（7 / 11 passed） |
| `test_hyper_connection` / `test_hyper_apply_rmsnorm_program` | PASS |
| `test_qwen4exp_hyper_site` | PASS（2 passed） |
| `test_qwen4exp_ple_site` | PASS（3 passed） |
| `test_qwen4exp_ple_prefetch` | PASS |
| `test_architecture_boundaries`（qwen_backbone 検査追加後） | passed=1762, failed=0 |

実 checkpoint（GDN 移動後に取得）:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | 18541969408 | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328 |

いずれも移動前の値と一致した。

## 5. 未実施

- `qwen4_hybrid/ple_table.*` / `ple_input.*` の移動。`PleTable` の load API が
  `Qwen4TextConfig` 全体を要求するため、G6-E の geometry 分離後に移動する。
- `qwen4_hybrid/qsa_lowering.*` の Qwen4 geometry 変換部分の family 配置の確認。
- `emitter.h` / `geometry_check.h` の家族非依存化。
- `gdn_state_layout.h` の config 依存解消。
- `shelf_qwen_backbone` 相当の CMake target 新設。backbone の source はまだ
  `shelf_qwen_hybrid` / `shelf_qwen4_hybrid` の source list にあり、
  `check_config_identity` と `emitter.h` の移動後に分離する。
- `test_architecture_boundaries` に qwen_backbone が具体 family、
  `QwenHybridConfig`、`Qwen4TextConfig`、`Executor`、`LocalRuntime` を参照しない
  検査を追加した。
- `shelf_qwen_backbone` target 分離後の clean build（今回は `build-gate6-clean` で
  source 移動後の clean build を確認済み）。

## 6. 判定

GDN / GatedAttention / RoPE のファイル・namespace・caller 移行と既存 Graph の
等価性は PASS。Gate 6 全体は未完了であり、判定は **未検証**。
