# Gate 7-E step 2 受入記録 — Qwen4 load / validate helper の共通化

- 実施日: 2026-12-04
- 基点 commit: `4376b2f0`（G7-E step 1）
- build: `build-gate1`

## 1. 抽出した共通 helper

| 新規 header | 内容 |
|---|---|
| `common/qwen4_hybrid/weight_load_helpers.h` | `load_qwen4_matrix` / `load_qwen4_small` / `load_qwen4_hyper` / `load_qwen4_mixer` / `load_qwen4_attention` / `load_qwen4_ple` |
| `common/qwen4_hybrid/weight_validation.h` | `expect_qwen4_tensor_1d` / `expect_qwen4_conv` / `expect_qwen4_hyper` |

`who` 引数だけが checkpoint 契約ごとの差（`"Qwen4Exp"` / `"qwen4moe"`）である。
それ以外の tensor 名、読み込み順、`load_quantized_matrix` / `load_quantized_small` の
呼び出し、`present` フラグの設定は同一実装になった。

### 1.1 両 loader の入口

| 関数 | 変更後 |
|---|---|
| `load_matrix` | `load_qwen4_matrix(..., "Qwen4Exp"/"qwen4moe")` へ委譲 |
| `load_small` | `load_qwen4_small(...)` へ委譲 |
| `load_hyper` | `load_qwen4_hyper(...)` へ委譲 |
| `load_attention` | `load_qwen4_attention(...)` へ委譲 |
| `load_ple` | `load_qwen4_ple(...)` へ委譲 |
| `expect_tensor_1d` | `expect_qwen4_tensor_1d(...)` へ委譲 |
| `expect_conv` | `expect_qwen4_conv(...)` へ委譲 |
| `expect_hyper` | `expect_qwen4_hyper(...)` へ委譲。matrix 検査だけ family の `expect_matrix` を lambda で渡す |

`expect_matrix` / `expect_experts` は encoding 固有の検査（EXL3 / MXFP4 / per-channel FP8
と FP8 block）を含むため、family 側に残した。これは G7-E 6.5 の「共通 shape 検査と
physical encoding 検査を分離する」に沿う判断である。

## 2. 重複削減

```text
qwen4exp_load.cpp: 1,923 → 1,915 行
qwen4moe_load.cpp: 1,077 →   850 行
```

MoE loader から 227 行の重複が消え、共通 helper は 177 行 + 検証 62 行で、
両 loader 合計の重複（約 300 行）を置き換えている。

`rg` で両 loader に残る `load_matrix` / `load_small` / `load_hyper` / `load_attention` /
`load_ple` は、共通 helper へ委譲する薄い入口だけで、読み込み本体の定義は 1 箇所に
なった。境界テストは family loader が `load_qwen4_*` を再定義したら失敗する。

## 3. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS |
| `test_architecture_boundaries` | passed=1978, failed=0 |
| `test_qwen4exp_load`（実 checkpoint 74 GiB） | PASS |
| `test_qwen4moe_load`（実 checkpoint 57 GiB） | PASS |
| `test_qwen4moe_fp8_grouped` | PASS |
| `test_qwen4exp_ngram` | PASS |
| `test_qwen4exp_ple_prefetch` | PASS |
| `test_qwen4_definition_contract` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

実 checkpoint の証拠:

```text
qwen4exp_load rc=0  ok: EXL3 expert TP rejects an unaligned N/K split
qwen4moe_load rc=0  PASS（preshuffle / expert scale / embedding 検証を含む）
```

`test_qwen4moe_load` は code / scale が checkpoint の preshuffle と一致することまで
検証して PASS している。`test_qwen4exp_load` は EXL3 expert TP の拒否まで含めて PASS。

## 4. 未実施

- `build_tp_plan` / `load_rank` orchestration の共通化（G7-E step 3〜5）。
- resident bytes / EXL3 shape / residency descriptor の共通化（step 6）。
- G7-B（`ModelFamily` 分類分離）、G7-C（qwen35/moe）、G7-D（qwen4 namespace 集約）、
  G7-F（hybrid 解体）、G7-G/H（CMake・境界・性能）。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。

## 5. 判定

Qwen4 の load / shape 検証 helper は 1 実装になり、encoding 固有検査だけが family に
残った。build、境界テスト、2 つの実 checkpoint の load 検証は PASS。
G7-E の残り step と G7-B〜H が残るため、Gate 7 全体は **未検証**。
