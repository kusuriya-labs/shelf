# Gate 7-E step 6 / G7-B 受入記録 — 確保ヘルパー共通化と ModelFamily 分類分離

- 実施日: 2026-12-04
- 基点 commit: `fd3b4a55`（G7-E step 5）
- build: `build-gate1`

## 1. G7-E step 6: resident bytes / EXL3 shape / residency descriptor

棚卸しの結果、この 3 つは既に `qwen4_hybrid` に 1 実装しかなかった。

| 項目 | 実装 |
|---|---|
| resident bytes | `Qwen4RankWeights::resident_bytes()`（`include/shelf/models/common/qwen4_hybrid/weights.h`） |
| EXL3 shape | `qwen4_hybrid::exl3_linear_shape` / `mtp_exl3_linear_shape` |
| residency descriptor | `qwen4_hybrid::expert_residency(const Qwen4RankWeights&)` |

どちらかの loader に重複定義はなく、削除対象はなかった。

代わりに、両 loader に重複していた arena 確保と H2D 転送を新しい共通 header へ移した。

`include/shelf/models/common/qwen4_hybrid/tensor_alloc.h`:

```cpp
inline constexpr std::uint64_t kQwen4TensorAlignment = 256u;
inline gpu::Tensor qwen4_alloc_u8(...);
inline gpu::Tensor qwen4_alloc_u16(...);
inline gpu::Tensor qwen4_alloc_i32(...);
inline gpu::Tensor qwen4_alloc_f32(...);
inline Status qwen4_copy_async(...);
inline Status qwen4_copy_from_staging(...);
```

両 loader から `kTensorAlignment`、`alloc_u8` / `alloc_u16` / `alloc_i32` /
`alloc_tensor_f32` / `copy_async` / `copy_from_staging` の定義を削除し、
`qwen4_alloc_*` / `qwen4_copy_*` の呼び出しへ置き換えた。

```text
qwen4exp_load.cpp: 1,732 → 1,689 行
qwen4moe_load.cpp:   719 →   695 行
新規共通: tensor_alloc.h 89 行
```

## 2. G7-B: architecture / FFN / checkpoint の分離

`include/shelf/models/model_weights_factory.h` に 3 軸を追加した。

```cpp
enum class ModelArchitecture : std::uint8_t {
    Qwen35, Qwen4, Plamo3, HunyuanDense, Inkling2,
};
enum class FfnKind : std::uint8_t { Dense, Moe };
enum class CheckpointContract : std::uint8_t {
    Qwen35Dense, Qwen35Moe, Qwen4Exp, Qwen4Moe, Plamo3, HunyuanDense, Inkling2,
};

struct ModelClassification {
    ModelArchitecture architecture;
    FfnKind ffn;
    CheckpointContract checkpoint;
};

Result<ModelClassification> classify_model_dir(const std::string& model_dir);
ModelFamily family_of(const ModelClassification& classification) noexcept;
```

- `classify_model_dir` は config の構造から architecture と checkpoint 契約を決め、
  FFN は `num_experts`（Qwen35 系）と `qwen4.ffn.num_experts`（Qwen4 系）から決める。
- `probe_model_dir` は `classify_model_dir` → `family_of` の薄い wrapper になり、
  既存 caller と `LoadedModel::family()` の公開値を変えない。
- `ModelFamily` は coarse label として残す。architecture / FFN / checkpoint を
  1 つの enum に押し込まない。
- checkpoint identity は引き続き allowlist gate のみで、FFN topology や実行経路の
  選択には使っていない。

## 3. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=1990, failed=0 |
| `test_model_identity` | PASS |
| `test_qwen4_definition_contract` | PASS |
| `test_qwen35moe_model_load` | PASS |
| `test_qwen4exp_ngram` / `test_qwen4exp_ple_prefetch` | PASS |
| `test_qwen4exp_load`（実 checkpoint 74 GiB） | PASS |
| `test_qwen4moe_load`（実 checkpoint 57 GiB） | PASS |
| `test_qwen4moe_fp8_grouped` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.983 | 18541969408 | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328（PLE 24.44 GiB） |

変更前と一致した。

## 4. 未実施

- G7-B の残り: `LoadedModel` / rank / stage loader の `ModelFamily` 直接比較を
  `ModelClassification` へ置き換える整理。
- G7-C（qwen35/moe 統合）、G7-D（`shelf::qwen4` 集約と `qwen4_hybrid` 解体）、
  G7-F（hybrid 残存削除）、G7-G/H（CMake・境界・clean build・性能）。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。
- Gate 8〜9。

## 5. 判定

G7-E step 6 の対象は既に共通化済みで、残る確保/転送の重複も解消した。G7-B の
3 軸分類を導入し、coarse な `ModelFamily` は互換 label として維持した。build、
境界テスト、実 checkpoint は PASS。G7-B の caller 整理と G7-C〜H が残るため、
Gate 7 全体は **未検証**。
