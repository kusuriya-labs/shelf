# G7-B caller 移行 受入記録 — ModelClassification への切り替え

- 実施日: 2026-12-04
- 基点 commit: `5b032879`（G7-E step 6 / G7-B 分類導入）
- build: `build-gate1`

## 1. 移行した caller

| ファイル | 変更 |
|---|---|
| `src/shelf/models/loaded_model.cpp` | `probe_model_dir` → `classify_model_dir`。分岐を `classification.architecture` / `classification.checkpoint` に置換 |
| `src/shelf/models/tp_rank_model.cpp` | `family.value() == ModelFamily::Dense/Qwen4Exp` → `checkpoint == Qwen35Dense/Qwen4Exp`。FFN 選択を `classification.ffn` に変更 |
| `src/shelf/models/pipeline_stage_model.cpp` | `ModelFamily::Moe` → `CheckpointContract::Qwen35Moe`、architecture は `ModelArchitecture` で判定 |

```text
$ rg -n "ModelFamily::" src/shelf/models/loaded_model.cpp \
     src/shelf/models/tp_rank_model.cpp src/shelf/models/pipeline_stage_model.cpp
（なし）
```

## 2. 意味の対応

| 旧 | 新 |
|---|---|
| `ModelFamily::Dense` | `CheckpointContract::Qwen35Dense`（combine backend）/ `FfnKind::Dense`（rank builder） |
| `ModelFamily::Moe` | `CheckpointContract::Qwen35Moe` |
| `ModelFamily::Qwen4Exp` / `Qwen4Moe` | `CheckpointContract::Qwen4Exp` / `Qwen4Moe` |
| `ModelFamily::Plamo3` / `HunyuanDense` / `Inkling2` | `ModelArchitecture::*` |
| `--mtp-dir` の受理条件 | `checkpoint == CheckpointContract::Qwen35Moe` |
| `SHELF_MOE_CPU` の受理条件 | `checkpoint == CheckpointContract::Qwen4Exp` |
| TP rank builder の選択 | `classification.ffn == FfnKind::Moe` |

`ModelFamily` は `LoadedModel::family()` の公開値と `probe_model_dir` の戻り値のために残し、
内部の分岐からは使わない。

## 3. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=1990, failed=0 |
| `test_model_identity` | PASS |
| `test_qwen4_definition_contract` | PASS |
| `test_qwen35moe_model_load` | PASS |
| `test_qwen35_tp_context` | PASS |
| `test_qwen35_pipeline_stage` | PASS |
| `test_parallel_topology` | 33 passed |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | 18541969408 | 16362,32392,48,32392 |
| TP=2 Qwen3.8-27B EXL3 | 30.984 | 25877282816 | 16362,32392,48,32392 |

変更前と一致した。TP=2 は `TP_COMBINE_BACKEND=stream-signal` の分岐を
`CheckpointContract::Qwen35Dense` で通っている。

## 4. 未実施

- G7-C（qwen35/moe 統合）、G7-D（`shelf::qwen4` 集約と `qwen4_hybrid` 解体）、
  G7-F（hybrid 残存削除）、G7-G/H（CMake・境界・clean build・性能）。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。
- Gate 8〜9。

## 5. 判定

`loaded_model` / `tp_rank_model` / `pipeline_stage_model` の `ModelFamily` 直接比較は
architecture / FFN / checkpoint の 3 軸に置き換わり、内部に直接比較は残っていない。
build、境界テスト、TP/PP 系テスト、実 checkpoint は PASS。G7-C 以降が残るため、
Gate 7 全体は **未検証**。
