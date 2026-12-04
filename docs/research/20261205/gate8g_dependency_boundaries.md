# Gate 8-G 受入記録 — 依存境界の強化と重複整理

- 実施日: 2025-12-05
- 基点 commit: `fa2800e1`（G8-F request lifecycle）
- build: `build-gate1`

## 1. 目的

`docs/refactor/Shelf_Gate8_Speculation_Lifecycle_Unification_Guide.md` §8（G8-G）に
従い、共通 state/decision helper が具体 family へ逆依存しないことを機械的に検査し、
CMake 依存と重複 helper を整理する。

## 2. 現状確認

実装に違反は無かった。`src/shelf/runtime` / `include/shelf/runtime` /
`src/shelf/inference` / `include/shelf/inference` から `models/qwen35` /
`models/qwen4` / `models/common/qwen_backbone` への include は 0 件だった。
`models/common` から具体 family への include も 0 件だった。

つまり G8-A〜F の変更は境界を壊していない。G8-G の作業は「壊れていないことを
自動検出できるようにする」ことと、見つかった不要な CMake 依存の削除になる。

## 3. 追加した境界検査

`tests/unit/test_architecture_boundaries.cpp` の `check_family_include_graph` に
3 つの規則を追加した。

| 検査対象 | 禁止する include |
|---|---|
| `shelf/runtime` / `shelf/inference` | `models/qwen35`、`models/qwen4`、`models/common/qwen_backbone`、他 family、`loaded_model.h`、`tp_rank_model.h`、`pipeline_stage_model.h` |
| `shelf/engine` | 具体 family の header のみ（接続層 `loaded_model.h` 等は許可） |
| `models/common` | 具体 family |
| `models/common/qwen_backbone` | 具体 family と `models/common/qwen_hybrid` |

engine は `LoadedModel` / `TpRankModel` / `PipelineStageModel` を通じてモデルを
編成する立場なので、接続層の header は許可し、family header だけを禁止した。

CMake の禁止 edge にも 2 件追加した。

```text
{"shelf_mtp", "shelf_qwen_backbone"},
{"shelf_mtp", "shelf_dflash2"},
```

## 4. 削除した CMake 依存

`shelf_mtp` は `mtp_drafter.cpp` 1 本だけを持ち、そこから DFlash2 の symbol も
header も参照していなかった。`include/shelf/runtime/mtp/` に dflash2 の include は
無く、`mtp_drafter.h` も runtime の共通型だけを使う。

```cmake
# 変更前
target_link_libraries(shelf_mtp PUBLIC
    shelf_runtime
    shelf_dflash2          # <- 未使用
    shelf_inference_state ...)

# 変更後
target_link_libraries(shelf_mtp PUBLIC
    shelf_runtime
    shelf_inference_state ...)
```

削除後も build は成功し（未定義参照なし）、`test_mtp_reserve` /
`test_qwen35_mtp_lowering` / `test_qwen35_mtp_weight_load` は PASS した。

## 5. 残した重複

| 項目 | 残した理由 |
|---|---|
| `rewind_one_sequence`（MTP） | `position` を別引数で受け取り、rollback 後に位置を上書きする MTP 固有の巻き戻し |
| `exact_replay` 判定（N-gram） | `SHELF_GDN_VERIFY_FP32` / chunked 条件が verify 形状に依存 |
| GDN conv / QSA / PLE の restore row | 方式ごとに受理 row の意味が異なる（G8-D 記録 §3） |

G8-D / G8-E で `spec_pages_for_tokens` / `spec_trim_kv_to_position` /
`make_gdn_compact_view` / `spec_loop_think_row` / `make_verify_options` /
`publish_emitted_tokens` が正本になり、これらを使わない重複は残っていない。

## 6. 検査の実効性確認

`include/shelf/runtime/spec_verify_options.h` に `models/qwen4/model/config.h` を
故意に include し、検出されることを確認した。

```text
FAIL: .../include/shelf/runtime/spec_verify_options.h contains forbidden shelf/models/qwen
FAIL: .../include/shelf/runtime/spec_verify_options.h includes shelf/models/qwen4/model/config.h (shelf/models/qwen4)
test_architecture_boundaries: passed=3568 failed=2
```

復元後は `passed=3568 failed=0` に戻る。

## 7. 検証

| 項目 | 結果 |
|---|---|
| configure / incremental build | PASS（新規 warning なし） |
| `test_architecture_boundaries` | passed=3568, failed=0 |
| spec / DFlash2 / MTP / N-gram / prefix（25 test） | 24 PASS / 1 skip（`test_dflash2_tp_e2e`、外部 checkpoint 不在） |
| `test_mtp_reserve` / `test_qwen35_mtp_lowering` / `test_qwen35_mtp_weight_load` | PASS |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗 |

性能（Single Qwen3.8-27B EXL3、context 128 / tokens 32 / warmup 4）:

| 指標 | G8-F | 本変更後 |
|---|---:|---:|
| gpu_tokens_per_sec | 33.09 | 33.14 |
| rank0_arena_used_bytes | 13678701696 | 13678701696 |
| kv_reserved_bytes | 12582912 | 12582912 |

CMake 依存の削除は link 時間と生成物サイズにのみ影響し、実行時性能は変わらない。
arena と KV は一致し、decode は測定ばらつきの範囲である。

## 8. 未検証

- `shelf_dflash2` から `shelf_runtime` の依存方向そのものの再設計（現状は
  dflash2 が runtime の型を使う下向き依存で、循環は無い）。
- MTP / DFlash2 / N-gram の実 checkpoint 投機実行（MTP は VRAM 不足で BLOCKED）。
- multi-request / mixed batch、cancel / 部分失敗。
- G8-H（clean build・全 test・性能受入）。
- Gate 5 failure injection、Gate 6-H 未検証項目、Gate 9。

## 9. 判定

runtime / inference / engine / models/common / qwen_backbone から具体 family への
逆依存を自動検査する規則を追加し、故意の違反を検出できることを確認した。
`shelf_mtp` の未使用 `shelf_dflash2` 依存を削除した。
build、境界テスト、spec 回帰、性能は PASS。G8-H が残るため Gate 8 全体は
**未検証**。
