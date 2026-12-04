# Gate 6-C 受入記録 — GDN component の正本化

- 実施日: 2026-12-04
- 基点 commit: `b62d5732`（Gate 5 最終）
- build: `build-gate1`（Release、gfx1201）

## 1. 移動したもの

| 旧 | 新 |
|---|---|
| `include/shelf/models/common/qwen_hybrid/gdn_geometry.h` | `include/shelf/models/common/qwen_backbone/gdn/geometry.h` |
| `include/shelf/models/common/qwen_hybrid/gdn_lowering.h` | `include/shelf/models/common/qwen_backbone/gdn/lowering.h` |

- namespace を `shelf::qwen_hybrid` から `shelf::qwen_backbone` へ移した。
- `GdnGeometry` / `GdnWeightView` / `GdnFeatureSizes` / `gdn_feature_sizes` /
  `validate_gdn_geometry` と `GdnLoweringGeometry` / `GdnLoweringWeights` /
  `GdnLoweringIndices` / `emit_gdn` が新しい正本である。
- 数式、conv1d、recurrent state、gate、dtype、index、Lora binding、debug prefix は
  変更していない。

## 2. caller の移行

| caller | 変更 |
|---|---|
| `qwen35/model/lower_to_primitives.cpp` | 新 header を直接 include し、GDN geometry を `shelf::qwen_backbone::*` で参照 |
| `qwen_hybrid/block_lowering.h` | 新 header を include し、GDN 型と `emit_gdn` を `using` で受ける |
| `qwen4_hybrid/layer_lowering.h` / `.cpp` | GDN 型と `emit_gdn` を `shelf::qwen_backbone::*` へ変更 |
| `test_qwen4exp_gdn_gate.cpp` | 新 header と namespace へ変更 |

## 3. 依存の現状

- `geometry.h` は `qwen_hybrid/geometry_check.h` の `checked_product` /
  `checked_u32` / `MatrixwiseShapeKey` / `validate_matrix` を `using` で利用する。
- `lowering.h` は `qwen_hybrid/emitter.h` の `Emitter` / `LoraLoweringBinding` を
  `using` で利用する。
- これは Gate 6-B の「backbone は既存 Graph/Emitter 契約を使ってよい」の範囲だが、
  最終的には emitter を家族非依存の正本へ整理する必要がある。
- `gdn_state_layout.h` は `QwenHybridConfig` に依存するため、今回は移動していない。
  state layout は Gate 6-F の共有 view / checkpoint helper で扱う。

## 4. 検証

| test | 結果 |
|---|---|
| full build | PASS |
| `test_architecture_boundaries` | passed=1756, failed=0 |
| `test_qwen4exp_gdn_gate` | PASS（2 passed） |
| `test_qwen4exp_layer` | PASS（7 passed） |
| `test_qwen4exp_lower` | PASS（22 passed） |
| `test_qwen35_lowering_contract` | PASS |
| `test_qwen35moe_lowering` | PASS（69 passed） |
| `test_qwen4exp_ple_site` | PASS（3 passed） |

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | 18541969408 | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328 |

いずれも移動前の値と一致した。

## 5. 未実施

- GatedAttention / RoPE / QSA / PLE / HyperConnection の移動。
- `emitter.h` と `geometry_check.h` の家族非依存化。
- `gdn_state_layout.h` の config 依存解消。
- `shelf_qwen_backbone` 相当の CMake target 新設（今回は header-only のため不要）。
- clean build。

## 6. 判定

GDN component のファイル・namespace・caller 移行と既存 Graph の等価性は PASS。
Gate 6 全体は未完了であり、判定は **未検証**。
