# Gate 7-C 受入記録 — qwen35moe を qwen35/moe へ統合

- 実施日: 2025-12-05
- 基点 commit: `33ffe49c`（G7-B caller 移行）
- build: `build-gate1`

## 1. ディレクトリ統合

`include/shelf/models/qwen35moe/` と `src/shelf/models/qwen35moe/` の 25 file を
`include/shelf/models/qwen35/moe/` と `src/shelf/models/qwen35/moe/` へ `git mv` した。
旧ディレクトリは削除済み。

```text
$ find include/shelf/models/qwen35/moe src/shelf/models/qwen35/moe -type f | wc -l
25
$ ls -d include/shelf/models/qwen35moe src/shelf/models/qwen35moe
ls: cannot access ...: No such file or directory
```

## 2. namespace

`namespace qwen35moe` を `namespace shelf::qwen35::moe` に統一した。

- 411 箇所の参照を `qwen35moe::` → `qwen35::moe::` へ置換。
- 入れ子 namespace 内で `shelf::` が `shelf::shelf::` に解決される問題を、
  ヘッダ/ソース内の `shelf::` を `::shelf::` に正規化して解消した。
- `moe::ExpertResidency` などの裸の `moe::` は、外側の `shelf::moe` を指すよう
  `::shelf::moe::` に明示した。
- `include/shelf/models/{tp_rank_model,pipeline_stage_model}.h` の前置宣言を
  `qwen35 { namespace moe { ... } }` の形に直した。

## 3. CMake target の統合

`shelf_qwen35moe` を削除し、12 個の MoE source を `shelf_qwen35` の
`SHELF_QWEN35_SOURCES` へ移した。

```cmake
target_link_libraries(shelf_qwen35 PUBLIC
    shelf_dflash2 shelf_moe shelf_qwen_backbone shelf_qwen_hybrid shelf_weights
    ...)
```

`shelf_models` と `cmake/tests.cmake` の `shelf_qwen35moe` link を `shelf_qwen35` に
置き換えた。target 数は 1 減った。

## 4. 境界テスト

`test_architecture_boundaries` を新構造に合わせた。

- `shelf_qwen35moe` の target 規則を削除。
- `qwen35/moe` の検査を「`Qwen35TextConfig` / `Qwen35MtpWeights` / `DenseFfnConfig` /
  `DenseFfnWeights` / `quantized_model_body` / dense lowering を参照しない」へ変更。
- `qwen35` 全体に対する `"moe"` 文字列禁止を削除（配下に `moe/` を持つため）。
- compute app / engine の禁止 header 一覧から `shelf/models/qwen35moe` を削除。

```text
test_architecture_boundaries: passed=1964 failed=0
```

## 5. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=1964, failed=0 |
| `test_moe_config` / `test_moe_weight_plan` | PASS |
| `test_qwen35moe_tensor_parallel_plan` | PASS |
| `test_qwen35moe_lowering` | PASS（69 passed）。署名は `2386dc92` baseline と一致 |
| `test_qwen35moe_executor` | PASS。sampled 列が baseline と一致（`PLAN_ACTUAL` 診断のみ追加） |
| `test_qwen35moe_exl3` | PASS |
| `test_qwen35moe_rows_parity` | PASS |
| `test_qwen35moe_model_load` | PASS |
| `test_moe_expert_load` / `test_moe_expert_slice_fixture` / `test_moe_layer_e2e` | PASS |
| `test_model_identity` / `test_weight_slot_validation` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

Graph/Program 署名:

```text
$ diff base3_test_qwen35moe_lowering.log test_qwen35moe_lowering.log（数値正規化）
（差分なし）
```

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | 18541969408 | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328 |

## 6. 未実施

- config / weights / lowering の**中身の重複解消**（Dense との共通化）。今回は
  ディレクトリ・namespace・target の統合であり、コード本体の統合はしていない。
- `docs/developer/qwen35moe.md` と `quantization.md` の記述更新。
- G7-D（`shelf::qwen4` 集約と `qwen4_hybrid` 解体）、G7-F、G7-G/H。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。
- Gate 8〜9。

## 7. 判定

qwen35moe は `qwen35/moe` 配下の MoE module になり、独立 family ではなくなった。
build、境界テスト、Qwen35 MoE 回帰、実 checkpoint は PASS。config / weights /
lowering の実装統合と G7-D 以降が残るため、Gate 7 全体は **未検証**。
