# Gate 6-E 受入記録 — PLE table / input の config 依存分離

- 実施日: 2026-12-04
- 基点 commit: `4c7b6c30`（Gate 5 最終）
- build: `build-gate1`、clean build `build-gate6e-clean`

## 1. 変更した契約

`PleTable` の load API が `Qwen4TextConfig` 全体を要求していたのを、
解決済みの PLE row/hash geometry を入力する形へ変えた。

```cpp
// include/shelf/models/common/qwen_backbone/ple/geometry.h
struct PleGeometry {
    std::uint32_t row_width;
    std::uint32_t ngram_size;
    std::uint32_t heads_per_ngram;
    std::int32_t eos_token_id;
    std::uint32_t split_ngram_parts;
    std::uint32_t layer;
    std::uint64_t padded_rows;
    std::vector<std::int64_t> head_offsets;
    std::vector<std::int64_t> head_vocab_sizes;
    std::vector<std::int64_t> layer_multipliers;
};

Result<PleTable> PleTable::load(const std::string& model_dir, const PleGeometry&);
Result<std::shared_ptr<const PleTable>> PleTable::load_shared(
    const std::string& model_dir, const PleGeometry&);
```

`PleInputRuntime` は `PleTable` を受け取るだけなので public API は変えていない。

family 側に config → geometry の変換を 1 箇所だけ置いた。

```cpp
// include/shelf/models/common/qwen4_hybrid/ple_geometry.h
Result<qwen_backbone::PleGeometry> make_qwen4_ple_geometry(
    const Qwen4TextConfig& config, std::size_t ple_layer_index = 0);
```

変換は `qwen4_ple_head_vocab_sizes` / `qwen4_ple_head_offsets` /
`qwen4_ple_layer_multipliers` / `qwen4_ple_padded_rows` を呼び、`validate_ple_geometry`
で head 数と multiplier 長を検査する。数式・hash 規則は変更していない。

## 2. 移動したもの

| 旧 | 新 |
|---|---|
| `common/qwen4_hybrid/ple_table.h` / `.cpp` | `common/qwen_backbone/ple/table.h` / `.cpp` |
| `common/qwen4_hybrid/ple_input.h` / `.cpp` | `common/qwen_backbone/ple/input.h` / `.cpp` |
| `qwen4exp/weights/ple_table.cpp`（forwarding） | 削除 |

`PleTable` / `PleInputRuntime` の namespace は `shelf::qwen_backbone` になった。
`qwen4exp::PleTable` は互換 alias として残す。

## 3. caller の移行

| caller | 変更 |
|---|---|
| `qwen4exp/model/qwen4exp_model.cpp` | `make_qwen4_ple_geometry` → `PleTable::load_shared` |
| `qwen4moe/model/qwen4moe_model.cpp` | 同上 |
| `qwen4exp/runtime/tp_rank_model.cpp` | prefetch で geometry を解決し、`PleInputRuntime` を `qwen_backbone` から取得 |
| `qwen4moe/runtime/tp_rank_model.cpp` | 同上 |
| `qwen4moe/model/executor_definition.cpp` | `qwen_backbone::PleInputRuntime` |
| `test_qwen4moe_load.cpp` / `test_qwen4exp_ple_prefetch.cpp` / `test_ple_batch_gather.cpp` / `test_qwen4exp_ngram.cpp` | geometry を明示的に解決してから load |

`cmake/targets.cmake` の `shelf_qwen4_hybrid` source list を新しい path へ更新し、
`qwen4exp/weights/ple_table.cpp` の登録を削除した。

## 4. 境界

`qwen_backbone` の `ple/table.h` / `input.h` は `Qwen4TextConfig` を include しない。
`test_architecture_boundaries` の qwen_backbone 規則が
`Qwen4TextConfig` / `QwenHybridConfig` / family 名 / `Executor` / `LocalRuntime` の
参照を禁止している。

## 5. 検証

| test | 結果 |
|---|---|
| full build | PASS |
| clean build (`build-gate6e-clean`) | PASS（`shelf-compute` / tests まで） |
| `test_architecture_boundaries` | passed=1786, failed=0 |
| `test_ple_batch_gather` | PASS（ngram / FP8 の bitwise gather） |
| `test_qwen4exp_ngram` | PASS（CPU fixture） |
| `test_qwen4exp_ple_prefetch` | PASS（prefetch と baseline が bit-identical） |
| `test_qwen4exp_ple_site` | PASS |
| `test_qwen4exp_layer` / `test_qwen4exp_lower` | PASS |
| `test_qwen4moe_fp8_grouped` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

実 checkpoint（`Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw`、EP=2）:

```text
PLE table            24.44 GiB
ARENA_USED_GB=30.984
KV_POOL_RESERVED_BYTES=7021854720
GENERATED_IDS=487,198,262,328
```

移動前と同じ token、arena、KV、PLE host 24.44 GiB を返した。
`SHELF_QWEN4EXP_MODEL_DIR` を指定した `test_qwen4exp_ngram` は実 checkpoint で
`rows=320001446`、`hidden=2560`、`ngram=3`、`eos=248044` を読み、rc=0 で終了した。

## 6. 未実施

- `PleConfig` の hash 関数（`qwen4_ple_*`）を `qwen_backbone/ple` へ移す判断。
  vocab size / offset / multiplier の生成式は現在 `qwen4_hybrid/config.cpp` にあり、
  checkpoint の宣言値との比較もここにある。Gate 7 の family 統合で扱う。
- `PleGeometry` を `PleConfig` から直接生成する API の追加。
- `shelf_qwen_backbone` target の分離。`ple/table.cpp` / `input.cpp` はまだ
  `shelf_qwen4_hybrid` の source list にある。
- Qwen4Exp / Qwen4MoE の PP、TP=4、実 checkpoint の性能比較。

## 7. 判定

PleTable / PleInputRuntime の config 全体依存は解消し、解決済み geometry を入力する
契約へ移行した。build、PLE 関連 test、実 checkpoint の EP=2 は PASS。
`qwen_backbone` target 分離と hash 関数の配置は未完了であり、Gate 6 全体は
**未検証**。
