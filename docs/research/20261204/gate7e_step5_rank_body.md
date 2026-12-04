# Gate 7-E step 5 受入記録 — load_rank 本体の単一 orchestration 化

- 実施日: 2026-12-04
- 基点 commit: `136ca7e7`（G7-E step 4）
- build: `build-gate1`

## 1. 共通化した orchestration

`include/shelf/models/common/qwen4_hybrid/rank_load.h` に rank 1 個分の本体を追加した。

```cpp
struct Qwen4RankLoadOptions {
    bool load_mtp = false;
    bool mtp_only = false;
    bool mtp_split = false;
    bool quantize_lm_head_int8_w32 = true;
    std::uint32_t tp_rank = 0;
    std::uint32_t ep_size = 1;
    std::uint32_t ep_rank = 0;
    runtime::PipelineStage stage;
    const char* tag = "qwen4";
};

Status qwen4_sync_upload(hipStream_t stream, const char* what);

template <typename FfnLoader>
Status load_qwen4_mtp(const QuantizedModelReader&, gpu::GpuArena&, hipStream_t,
                      const WeightLoadOptions&, Qwen4MtpWeights&, const char* who,
                      FfnLoader emit_ffn);

template <typename FfnLoader>
Status load_qwen4_rank_body(const QuantizedModelReader&, const Qwen4TextConfig&,
                            const Qwen4RankLoadOptions&,
                            const WeightLoadOptions&, gpu::GpuArena&, hipStream_t,
                            Qwen4RankWeights&, FfnLoader emit_ffn);
```

共通本体が持つ処理:

1. `qwen4_layer_range` で stage の layer range / embed / final を決める
2. embedding / lm_head / mixer を first-last 規則で読む
3. layer range を回し、`load_qwen4_layer_body` で attn HC → mlp HC → attention → FFN → PLE
4. 各層の後に `hipStreamSynchronize`
5. MTP 条件（`load_mtp && (mtp_split || tp_rank == 0)`）を評価し、`load_qwen4_mtp`
6. MTP の後に再度 `hipStreamSynchronize`

## 2. family 固有フックとして残したもの

| 項目 | 残した理由 |
|---|---|
| `emit_ffn` ラムダ | Exp は EXL3/MXFP4 と CPU MoE (`load_shared_moe`) の 2 経路、MoE は FP8 block の 1 経路 |
| CPU MoE 予備計算 | `SHELF_MOE_CPU` 判定、AVX2/FMA/F16C 検査、`SHELF_MOE_CPU_RESERVE_MIB` から hot/cold を決める処理 |
| host expert slot map 生成 | `expert_slot_map` / `expert_route_freq` の確保と upload |
| `validate_qwen4exp_rank` / `validate_qwen4exp_stage` vs `validate_rank` | checkpoint 契約ごとの検証 |
| `build_tp_plan` 入口 | Exp だけが持つ `num_experts` / ep 検証メッセージ |

## 3. 削除した死コード

共通化の結果、両 loader から次の未使用関数・定数を削除した。

```text
qwen4exp: kLayerFormat, tensor_bytes, matrix_bytes, checked_add, add_matrix,
          add_tensor, load_hyper, load_mixer_prefix, load_mixer, load_attention,
          load_ple, load_mtp, load_small
qwen4moe: kLayerFormat, load_hyper, load_mixer, load_attention, load_ple,
          load_mtp, load_small
```

`-Wunused-function` / `-Wunused-const-variable` の警告はビルドから消えた。

## 4. 変更規模

```text
qwen4exp_load.cpp: 1,892 → 1,732 行（−160）
qwen4moe_load.cpp:   828 →   719 行（−109）
新規共通: rank_load.h 202 行（step 4 の 93 行から拡張）
```

## 5. 検証

| 項目 | 結果 |
|---|---|
| incremental build（warning なし） | PASS |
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

## 6. 未実施

- G7-E step 6: resident bytes / EXL3 shape / residency descriptor の共通化。
- G7-B（`ModelFamily` 分類分離）、G7-C（qwen35/moe）、G7-D（`shelf::qwen4` 集約）、
  G7-F（hybrid 解体）、G7-G/H（CMake・境界・clean build・性能）。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。

## 7. 判定

Qwen4 の rank load 本体は 1 orchestration になり、FFN と CPU-MoE 予備計算だけが
family 固有フックとして残った。build（warning なし）、境界テスト、2 実 checkpoint、
FP8 grouped は PASS。G7-E step 6 と G7-B〜H が残るため、Gate 7 全体は **未検証**。
