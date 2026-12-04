# Gate 7-E 残り 受入記録 — Qwen4 routed expert 読み込みの共通化

- 実施日: 2025-12-05
- 基点 commit: `8ed8c3bb`（G7-D weight view 分離）
- build: `build-gate1`

## 1. 目的

G7-E の step 1〜6（logical name、load/validate helper、TP plan、rank reader、
rank body、alloc/copy）は完了済み。残っていたのは、両 checkpoint contract の
loader に重複していた次である。

- router / shared expert の tensor 名と読み込み順
- routed expert の global/local range、EP 分割、projection 順
- 空 host plane の初期化

`docs/refactor/Shelf_Gate7_QwenFamily_Unification_Guide.md` §6.4 は
「Expert 名、global/local expert range、router/shared FFN、projection shape の
決定は `qwen4/moe/weights` に残す。汎用 encoding loader は解決済みの tensor
view/partition/range を受け取る」としている。

## 2. 共通化した内容

`include/shelf/models/qwen4/moe/expert_load.h` を追加した。

```cpp
Status load_shared_expert(reader, prefix, arena, stream, options,
                          Qwen4MoeWeights& out, const char* tag);
Result<Qwen4RoutedExpertRange> resolve_routed_expert_range(config, ep_size, ep_rank, who);
template <typename PlaneLoader>
Status load_routed_experts(config, tp_size, tp_rank, ep_size, ep_rank,
                           Qwen4MoeWeights& out, PlaneLoader load_plane);
```

`load_routed_experts` が gate_proj / up_proj / down_proj の順序、shape 引数、
expert range、TP 分割の検証を持つ。`load_plane` の signature は
`Result<MatrixWeight>(projection, local_experts, expert_begin, rows, cols,
host_plane, tp_size, tp_rank)` で、encoding 固有の処理だけを呼び出す。

## 3. 各 contract に残したもの

| contract | 残した処理 |
|---|---|
| `qwen4/exp` | `load_expert_matrix`（EXL3 mul24 / MXFP4 native、host offload、CPU MoE） |
| `qwen4/moe` | `load_fp8_expert_matrix`（FP8 E4M3 128×128 block scale + preshuffle） |

`load_shared_moe` と `load_routed_moe` は共通 helper を呼ぶ薄い wrapper になった。

```text
exp/load.cpp  -73 行
moe/load.cpp  -60 行
```

## 4. 検証

| 項目 | 結果 |
|---|---|
| configure / incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=1990, failed=0 |
| `test_qwen4_definition_contract` | PASS |
| `test_qwen4exp_lower` | PASS（22 passed）。署名は baseline と一致 |
| `test_qwen4exp_layer` | PASS |
| `test_qwen4moe_fp8_grouped` / `test_qwen4moe_embedding` | PASS |
| `test_qwen4exp_load`（実 checkpoint 74 GiB） | PASS |
| `test_qwen4moe_load`（実 checkpoint 57 GiB） | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗、残り PASS |

Graph/Program 署名:

```text
$ diff base3_test_qwen4exp_lower.log test_qwen4exp_lower.log
（差分なし）
```

実 checkpoint:

| 構成 | ARENA_USED_GB | KV_POOL_RESERVED_BYTES | GENERATED_IDS |
|---|---|---|---|
| Single Qwen3.8-27B EXL3 | 30.981 | 18539872256 | 16362,32392,48,32392 |
| EP=2 Qwen3.8-Flash-Next EXL3 | 30.984 | 7021854720 | 487,198,262,328 |

Single の KV 値は auto arena の空き VRAM が `31.78 GiB` だったためで、
`31.79 GiB` の状態では記録済みの `18541969408` に戻る。token は一致しており、
コード由来の差ではない。

## 5. 未実施

- EXL3 / MXFP4 / FP8 の物理 encoding 処理そのものの共通層への移動。現在は
  `load_expert_matrix`（exp）と `load_fp8_expert_matrix`（moe）に残している。
  両者は plane の layout・量子化形式・preshuffle が異なるため、今回の範囲では
  orchestration のみを共通化した。
- `test_qwen4exp_mtp` は `SHELF_BUILD_OPTIONAL_TESTS=OFF` のため未登録。
- `exp/` の alias header 削除、target 名統合（G7-F / G7-G）。
- G7-F、G7-G、G7-H、Gate 8〜9。
- Gate 5 の failure injection、MTP / loop 実 checkpoint、Qwen4 の TP/PP。

## 6. 判定

Qwen4 の router / shared expert 読み込みと routed expert の range・projection
順は 1 実装になり、encoding 固有の plane 読み込みだけが contract 側に残った。
build、境界テスト、Qwen4 load / lowering、実 checkpoint は PASS。G7-E の
orchestration 重複は解消したが、encoding 実装の共通層移設と G7-F 以降が残るため
Gate 7 全体は **未検証**。
