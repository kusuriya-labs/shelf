# Gate 9-C / 9-E 受入記録 — 重複実装の棚卸しと target/source ownership 監査

- 実施日: 2025-12-05
- 基点 commit: `86ee4929`（G9-A/B/D/F）
- build: `build-gate1`

## 1. G9-C: 重複実装・旧生成経路の棚卸し

### 1.1 旧生成経路

`plan_model_executor` / `create_model_executor` / `create_executor_from_plan` /
`plan_executor` を検索した。

| 検索結果 | 判定 |
|---|---|
| `create_model_executor` | `src/apps/bench/tg.hip` / `quality.hip` のエラーメッセージ文字列のみ。関数は存在しない |
| `create_executor_from_plan` / `plan_executor` | `shelf_runtime` の正本のみ |

family 別の `plan_*` / `create_*` 生成経路は Gate 5 で既に廃止済みで、残存は無い。

### 1.2 Definition producer の命名

`ModelDefinition` を返す関数が 4 通りに分かれていた。

| path | 関数 |
|---|---|
| `qwen35` | `qwen35::build_model_definition` |
| `qwen35::moe` | `qwen35::moe::build_moe_model_definition` |
| `qwen4::exp` | `qwen4::exp::build_qwen4exp_model_definition` |
| `qwen4::moe` | `qwen4::moe::build_model_definition` |

`qwen35::moe` と `qwen4::exp` だけが非対称な名前を持つ。

### 1.3 未使用の forwarding 関数

参照カウントで単一出現のみの定義を抽出した。

| 関数 | 状態 | 判定 |
|---|---|---|
| `qwen35_stage_layer_count` | 参照 0（定義のみ） | DELETE |
| `make_qwen35_gdn_state_layout_stage` | 参照 0（定義のみ） | DELETE |
| `lm_head_tp_supported`（hy4） | 参照 1 | KEEP（hy4 の将来分岐ではなく現行 API） |

`make_qwen35_gdn_state_layout_stage` は `qwen_hybrid::make_gdn_state_layout_stage` の
単純 forwarding だった。`qwen35_stage_layer_count` も同様。

## 2. 実施した削除

`include/shelf/models/qwen35/model/gdn_state_layout.h` から 2 関数を削除した。

```text
qwen35_stage_layer_count(...)              -> 削除
make_qwen35_gdn_state_layout_stage(...)    -> 削除
```

残した関数は同じヘッダの `qwen35_stage_gdn_layers` / `qwen35_stage_attention_layers` /
`make_qwen35_gdn_state_layout` / `make_qwen35_gdn_state_layout_local` /
`make_qwen35_gdn_state_layout_tp` で、いずれも参照 2 件以上ある。

## 3. 台帳（G9-C の候補）

| 旧 item | 正本 | caller | 意味差分 | 処置 |
|---|---|---|---|---|
| `qwen35_stage_layer_count` | `qwen_hybrid::stage_layer_count` | なし | なし | DELETE（実施） |
| `make_qwen35_gdn_state_layout_stage` | `qwen_hybrid::make_gdn_state_layout_stage` | なし | なし | DELETE（実施） |
| `qwen35::moe::build_moe_model_definition` | `qwen35::moe::build_model_definition` へ改名候補 | 4 | なし | BLOCKED（下記） |
| `qwen4::exp::build_qwen4exp_model_definition` | `qwen4::exp::build_model_definition` へ改名候補 | 4 | なし | BLOCKED（下記） |
| `qwen4::exp` / `qwen4::moe` の `executor_definition.cpp` | — | — | loop adapter の有無という実差分 | KEEP_SPECIALIZATION |
| `shelf_qwen35_runtime` target | — | `shelf_models` | Dense の producer/rank/stage | KEEP（所有権が実体と一致） |

### 3.1 命名統合を BLOCKED にした理由

`build_moe_model_definition` と `build_qwen4exp_model_definition` は、いずれかの親
namespace に `build_model_definition` が既に存在するため、単純改名では
overload 衝突が起きる。

- `qwen35::moe` には `build_tp_rank_model` があり、`build_model_definition` を
  追加すると `qwen35::moe::build_model_definition` が新設される（衝突はしないが、
  既存 caller の `build_moe_model_definition` との二重 API が残る）。
- `qwen4::exp` の `tp_rank_model.cpp` / `pipeline_stage_model.cpp` は
  クラスメンバとして `build_model_definition` を実装しており、namespace 関数の
  同名追加は名前探索を複雑にする。

この改名は API 互換性と caller の移行を伴うため、Gate 10 の最終命名確定に委ねる。
現時点では「非対称な名前が残っている」ことを台帳に記録する。

## 4. G9-E: target / source ownership 監査

### 4.1 source 登録の重複

`add_library` の source list を解析した。

| source | target | 判定 |
|---|---|---|
| `shelf_io/safetensors_reader.cpp` | `shelf_io`, `shelf_ngram_quant_c` | KEEP（`shelf_ngram_quant_c` は自己完結の共有ライブラリで `shelf_io` を link しない） |

偽陽性として `set_source_files_properties` が `fp8.cpp` 等を再掲していたが、
これは compile definition の付与であり二重コンパイルではない。
`test_architecture_boundaries` の重複検査を `add_library` と行頭 `set(` のみに
限定し、この偽陽性を除去した。

### 4.2 stale / orphan source

| 検査 | 結果 |
|---|---|
| CMake に列挙されているが存在しない source | 0 |
| `src/shelf/models/**` で CMake 未登録の `.cpp` / `.hip` | 0 |

### 4.3 推移的 link closure

`target_link_libraries` から target graph を構築し、下位層から family への到達を
検査した。

```text
low-layer -> family violations: 0
```

対象の下位層: `shelf_runtime` / `shelf_weights` / `shelf_io` /
`shelf_qwen_backbone` / `shelf_model_common` / `shelf_qwen_hybrid` / `shelf_moe` /
`shelf_mtp`。対象 family: `shelf_qwen35` / `shelf_qwen4`。

### 4.4 HIP Graph の compile definition

`shelf_qwen35_runtime` の `set_source_files_properties` が
`program_executor.hip` / `runtime/executor.hip` / `runtime/dflash2/executor.hip` に
`SHELF_HIP_GRAPH` を付与している。Gate 9 の facade 削除後も source path は有効で、
変更していない。

## 5. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=3541, failed=0 |
| `test_qwen35_lowering_contract` | PASS（baseline と byte 一致） |
| `test_qwen35moe_lowering` | PASS（69 passed、byte 一致） |
| `test_qwen4exp_lower` | PASS（22 passed、byte 一致） |
| `test_executor_footprint` / `test_entry_point_parity` | PASS |
| `test_qwen35_tp_execution` / `test_qwen35_spec_verify` | PASS（236 checks） |
| `test_mtp_reserve` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗 |

## 6. 未実施

- `build_moe_model_definition` / `build_qwen4exp_model_definition` の改名（BLOCKED、
  Gate 10 で確定）。
- G9-G（tools / README / 全 docs の参照確認）。
- G9-H の GPU2 / GPU4 / HIP Graph OFF / MTP 実 checkpoint。
- Gate 5 failure injection、Gate 6-H 未検証項目。
- 新規 `build-gate9` の再 build（G9-A 時点の build を継承）。

## 7. 判定

旧生成経路は Gate 5 で既に廃止済みで残存せず、未使用 forwarding 2 件を削除した。
未使用 symbol の棚卸しで見つかった残存は 2 件のみである。
source 重複は意図的な 1 件（自己完結共有ライブラリ）のみ、stale / orphan source は 0、
下位層から family への推移的 link は 0 だった。
命名の非対称 2 件は collision を避けるため Gate 10 へ引き継ぐ。
build、境界テスト、lowering / loader 回帰は PASS。G9-G / G9-H が残るため
Gate 9 全体は **未検証**。
