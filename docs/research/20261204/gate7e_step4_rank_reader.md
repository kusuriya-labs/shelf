# Gate 7-E step 4 受入記録 — rank load 入口（reader open / names）の共通化

- 実施日: 2026-12-04
- 基点 commit: `898354ad`（G7-E step 3）
- build: `build-gate1`

## 1. 共通化した範囲

`include/shelf/models/common/qwen4_hybrid/rank_reader.h` を追加した。

```cpp
struct Qwen4RankReader {
    ::shelf::quantization::bundle::QuantizedModelReader reader;
    weights::WeightLoadOptions weight_options;
    std::vector<std::string> names;
};

struct Qwen4RankReaderRequest {
    bool load_mtp = false;
    bool mtp_only = false;
    bool mtp_split = false;
    bool verify_quantized_payload_crc = false;
    std::uint32_t ep_size = 1;
    std::uint32_t ep_rank = 0;
    runtime::PipelineStage stage;
};

Result<Qwen4RankReader> open_qwen4_rank_reader(
    const std::string& model_dir, const Qwen4TextConfig& config,
    const weights::TensorPartitionPlan& plan, const Qwen4RankReaderRequest& request);
```

両 loader で重複していた次の 4 ステップが 1 箇所になった。

1. `rank_logical_names_for(...)` でこの rank の logical tensor 名を組み立てる
2. `open_quantized_model_reader(model_dir, names, verify_crc)` で reader を開く
3. `WeightLoadOptions` に partition plan を設定する
4. reader と names と options をまとめて返す

`Qwen4RankReaderRequest` を primitive にした理由は、qwen4moe が
`qwen4moe::LoadOptions` という独自の options 型を使っており、Exp の
`Qwen4LoadOptions` と型が別だからである。共通 header がどちらの family 型にも
依存しないようにした。

両 loader の入口はこうなった。

```cpp
Qwen4RankReaderRequest reader_request;
reader_request.load_mtp = options.load_mtp;
...
auto opened = open_qwen4_rank_reader(model_dir, config, plan, reader_request);
if (!opened.ok()) return opened.status();
const qqq::QuantizedModelReader& reader = opened.value().reader;
const WeightLoadOptions& weight_options = opened.value().weight_options;
```

## 2. 変更規模

```text
qwen4exp_load.cpp: 1,885 → 1,892 行（reader への request 組み立てが入るため微増）
qwen4moe_load.cpp:   820 →   828 行
新規共通: rank_reader.h 58 行
```

行数はほぼ横ばいだが、reader open と名前組み立ての**実装**が 1 箇所になり、
両 loader にあった 9 行の重複と `qqb::` への直接依存が消えた。

## 3. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS |
| `test_architecture_boundaries` | passed=1987, failed=0 |
| `test_qwen4exp_load`（実 checkpoint 74 GiB） | PASS |
| `test_qwen4moe_load`（実 checkpoint 57 GiB） | PASS |
| `test_qwen4moe_fp8_grouped` | PASS |
| `test_qwen4exp_ngram` / `test_qwen4exp_ple_prefetch` | PASS |
| `test_qwen4_definition_contract` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

実 checkpoint の証拠:

```text
qwen4exp_load rc=0  ok: EXL3 expert TP rejects an unaligned N/K split
qwen4moe_load rc=0  PASS
qwen4moe_fp8_grouped rc=0 PASS
```

境界テストは family loader が `open_qwen4_rank_reader` を再定義した場合に失敗する
規則を追加した。

## 4. 未実施

- G7-E step 5〜6: `load_rank` 全体の単一 orchestration 化、resident bytes / EXL3 shape /
  residency descriptor の共通化。
- G7-B（`ModelFamily` 分類分離）、G7-C（qwen35/moe）、G7-D（`shelf::qwen4` 集約）、
  G7-F（hybrid 解体）、G7-G/H（CMake・境界・性能）。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。

## 5. 判定

Qwen4 の rank load 入口（config 解決後の reader open と logical name 組み立て）は
1 実装になった。build、境界テスト、2 つの実 checkpoint、FP8 grouped は PASS。
G7-E の残り step と G7-B〜H が残るため、Gate 7 全体は **未検証**。
