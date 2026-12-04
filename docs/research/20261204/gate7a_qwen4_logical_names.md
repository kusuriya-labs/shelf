# Gate 7-A/E 受入記録 — Qwen4 logical schema の共通化（小工程 1）

- 実施日: 2026-12-04
- 基点 commit: `0bd070ac`（Gate 6-H）
- build: `build-gate1`

## 1. 着手前の棚卸し（G7-A 抜粋）

| 対象 | 現状 |
|---|---|
| `src/shelf/models/qwen4exp/weights/qwen4exp_load.cpp` | 2,158 行。Module 名生成、load/validate/partition、EXL3/MXFP4 expert plane、CPU MoE |
| `src/shelf/models/qwen4moe/weights/qwen4moe_load.cpp` | 1,077 行。同じ Module 名生成、FP8 block expert plane |
| `src/shelf/models/qwen35moe/weights/qwen35moe_model_load.cpp` | 685 行。Dense と共通 body を再利用 |
| `ModelFamily` | `Dense` / `Moe` / `Qwen4Exp` / `Qwen4Moe` が architecture と FFN と checkpoint を混在 |
| `qwen35moe/runtime/`、`qwen4moe/runtime/` | rank / stage loader が残存 |

Name list を機械的に比較した結果、Qwen4 の 2 loader は次が完全一致した。

- `layer_prefix` / `hyper_names` / `attention_names` / `moe_names` / `ple_names` /
  `mtp_names`
- `qwen4exp_rank_logical_names` と `rank_logical_names` の本体（改行位置だけの差）

## 2. 実施した変更

### 2.1 残存 runtime/ の整理（G7-F の一部）

| 旧 | 新 |
|---|---|
| `qwen35moe/runtime/executor_footprint.{h,cpp}` | `qwen35moe/model/executor_footprint.{h,cpp}` |
| `qwen35moe/runtime/tp_rank_model.{h,cpp}` | `qwen35moe/weights/tp_rank_model.{h,cpp}` |
| `qwen35moe/runtime/pipeline_stage_model.{h,cpp}` | `qwen35moe/weights/pipeline_stage_model.{h,cpp}` |
| `qwen4moe/runtime/tp_rank_model.{h,cpp}` | `qwen4moe/weights/tp_rank_model.{h,cpp}` |

`qwen35moe/runtime/` と `qwen4moe/runtime/` は空になり削除した。これで全 family に
`runtime/` ディレクトリは存在しない。

### 2.2 logical name schema の正本（G7-E step 1）

`include/shelf/models/common/qwen4_hybrid/logical_names.h` を追加し、次を 1 箇所に
集約した。

- `layer_prefix` / `hyper_names` / `attention_names` / `moe_names` / `ple_names` /
  `mtp_names`
- `rank_logical_names_for(config, load_mtp, mtp_only, stage, ep_size, ep_rank,
  mtp_split)`

両 loader の `qwen4exp_rank_logical_names` と `rank_logical_names` は、この共通関数へ
委譲する薄い入口だけになった。Tensor 名、集約順序、expert begin/count、stage first/last、
MTP split の意味は変更していない。

削除した重複:

| 関数 | 削除元 |
|---|---|
| `layer_prefix` / `hyper_names` / `attention_names` / `moe_names` / `ple_names` / `mtp_names` | 両 loader |
| `rank_logical_names` 本体（57 行） | 両 loader |

## 3. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS |
| `test_architecture_boundaries` | passed=1967, failed=0 |
| `test_qwen4_definition_contract` | PASS |
| `test_qwen4moe_fp8_grouped` | PASS |
| `test_qwen4exp_ngram` | PASS |
| `test_qwen4exp_load`（実 checkpoint） | PASS（EXL3 expert TP の拒否まで確認） |
| `test_qwen4moe_load`（実 checkpoint） | PASS |

実 checkpoint は `Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw`（74 GiB）と
`Qwen4-35B-A3B-FP8`（57 GiB）を使用した。どちらも `SHELF_QWEN4EXP_MODEL_DIR` /
`SHELF_QWEN4MOE_MODEL_DIR` で指定し、load / validate / PLE gather / expert plane の
検証を通過している。

```text
qwen4exp_load rc=0  ok: EXL3 expert TP rejects an unaligned N/K split
qwen4moe_load rc=0  PASS
```

## 4. 未実施

- G7-B: `ModelFamily` から architecture / FFN / checkpoint / encoding の分類分離。
- G7-C: Qwen35 Dense/MoE の `qwen35/moe` 集約。
- G7-D: Qwen4 の `shelf::qwen4` への集約と `qwen4_hybrid` の解体。
- G7-E step 2 以降: `load_matrix` / `load_small` / `load_hyper` / `load_attention` /
  `load_ple` / `expect_*` / `build_tp_plan` / `load_rank` の共通化。
- G7-G/H: CMake、境界テストの新構造対応、clean build、性能比較。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。

## 5. 判定

Qwen4 の logical name schema と rank logical name 集約は 1 実装になった。
全 family の `runtime/` ディレクトリは解消し、build・境界テスト・実 checkpoint の
load 検証は PASS。G7-B〜H が残るため、Gate 7 全体は **未検証**。
