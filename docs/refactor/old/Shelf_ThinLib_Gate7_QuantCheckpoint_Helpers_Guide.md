# Shelf ThinLib Gate 7 — 量子化テンソル検証・TP スライス・サイズ見積もり補助の低レベルライブラリ化

上位方針: [Shelf_ThinLibrary_Architecture_Principles.md](Shelf_ThinLibrary_Architecture_Principles.md)

## 0. 実行前の前提と禁止事項

- [AGENTS.md](../../AGENTS.md)、[docs/developer/architecture.md](../developer/architecture.md)、[docs/developer/tensor_partition.md](../developer/tensor_partition.md)、[docs/developer/workflow.md](../developer/workflow.md) を確認し、`<repo>/.worktrees/` に専用 worktree を作成して作業する。
- コード内にコメントを書かない。
- 本 Gate の目的は、縦切りモデル 3 系統（`mistral5`・`hy4_flash`・`inkling2`）に重複している **Safetensors 上の量子化テンソル（EXL3 / `int8_w32` / MXFP4 / MXFP8 / BF16）のサフィックス解決・形状／型検証・TP N/K スライス・バイト数見積もり** を、`LoadedModel` や `WeightStore` に縛らない低レベル関数群として正本化することである。
- 各モデルの重みレイアウト（GPU 上の独自構造体 `DeviceMatrix`・`Hy4ExpertProjection`・`inkling2::ModelWeights::Layer`）やチェックポイント層名マッピングはモデル側に残す。

| 本 Gate で行う | 本 Gate で行わない |
|---|---|
| EXL3（`.trellis`, `.suh`, `.svh`, `.mul1`, `.rowblk_*`）・`int8_w32`・MXFP4 の検証＆スライス低レベル関数群の抽出 | 縦切りモデルを `LoadedModel` / `ModelFamily` variant へ強制統合 |
| 量子化行列サイズ見積もり・KV 自動トリム計算の純粋関数化 | GPU 上の preshuffle カーネルや重みパック形式の変更 |
| `mistral5`・`hy4_flash`・`inkling2` の重複するフォーマット検証コードの置換 | 既存チェックポイント形式の互換性破壊 |

---

## 1. 現状の棚卸し

| 実装箇所 | 規模 | 重複しているフォーマット検証・スライス処理 |
|---|---|---|
| [mistral5/checkpoint.cpp](../../src/shelf/models/mistral5/checkpoint.cpp) | 約 1,970 行 | `validate_exl3_mul1_marker`、EXL3 `.trellis`/`.suh`/`.svh` の 128 要素 Hadamard ブロック境界チェックと N/K スライス、`.rowblk_rates`/`.rowblk_word_offs` 検証、`int8_w32` / `int8_w32_scales` 検証、MXFP4 エキスパート読み込み |
| [mistral5/residency.cpp](../../src/shelf/models/mistral5/residency.cpp) | 約 2,120 行 | `estimate_exl3_matrix_bytes`、`estimate_int8_w32_matrix_bytes`、`estimate_mxfp8_matrix_bytes`、`plan_rank_kv_pages_and_arena`（`KvAutoTrimPlan`）、`upload_buffer` / `upload_matrix` |
| [hy4_flash/checkpoint.cpp](../../src/shelf/models/hy4_flash/checkpoint.cpp) | 約 865 行 | `.suh`/`.svh`/`.trellis`/`.mul1` の検証・TP N/K スライス、`resolve_linear_bits`、`int8_w32` / `int8_w32_scales` 検証、`model.safetensors.index.json` のシャード探索 |
| [inkling2/checkpoint.cpp](../../src/shelf/models/inkling2/checkpoint.cpp) | 約 400 行超 | シャード列挙、`.mul1` 検証、`int8_w32` 判定 |
| 既存 `shelf_weights`（[weight_loader.h](../../include/shelf/weights/weight_loader.h), [exl3_linear_loader.h](../../include/shelf/weights/exl3_linear_loader.h), [weight_bytes.h](../../include/shelf/weights/weight_bytes.h)） | — | `qwen35` / `qwen4` 向けに共通化済みだが、`shelf_hy4_model` / `shelf_mistral5_model` からはリンクされていない（`StagedH2DUploader` 等も未利用） |

---

## 2. 目標設計

### 2.1 新規または分離ターゲット: `shelf_quant_io`（あるいは `shelf_weights` 下位の軽量ターゲット）

既存の `shelf_weights` が持つ依存を確認し、`SHELF_HY4_ONLY` ビルドでも問題なくリンクできる軽量ターゲット `shelf_quant_io`（依存: `shelf_core`, `shelf_io`, `shelf_quant_format`, `shelf_quant_reference` のみ。`shelf_runtime` や `shelf_models` に一切依存しない）を `cmake/targets.cmake` の `SHELF_HY4_ONLY` ガードより前に定義する。既存の `shelf_weights` も `shelf_quant_io` を `PUBLIC` リンクして二重実装を避ける。

配置候補:
- `include/shelf/weights/safetensors_index.h`（単一／複数シャード `model.safetensors.index.json` の安全な索引・パス検証）
- `include/shelf/weights/quant_tensor_slice.h`（EXL3 / `int8_w32` / MXFP4 / MXFP8 / BF16 の検証・TP N/K スライス計画・バイト読み込み）
- `include/shelf/weights/quant_size_estimate.h`（行列形式別の VRAM バイト数見積もり＋汎用 `KvAutoTrimPlan` 計算）
- 対応する `src/shelf/weights/*.cpp`

### 2.2 最小契約（モデル非依存・純粋 I/O と計画）

1. **`SafetensorsShardIndex`**
   - `model.safetensors.index.json` または単一 `model.safetensors` を開き、ディレクトリトラバーサル防止付きのシャード解決とテンソル一覧検索を提供する。
   - `has_tensor(name)` / `find_spec(name)` / `read_bytes(name, offset, length, dst)`。
2. **EXL3 検証・スライス補助**
   - `validate_exl3_mul1_marker(index, prefix)`（I32・4 バイト・`kExl3Mul24Multiplier` 検査）
   - `resolve_exl3_geometry(index, prefix, expected_rows, expected_cols, n_slice, k_slice)` → `Exl3SliceSpec`（`.trellis` / `.suh` / `.svh` の 128 要素 Hadamard 整列検査、ビット幅算出、`.rowblk_rates` / `.rowblk_word_offs` の整合検証）
   - 読み込み関数は「ホストバッファ（`std::vector<std::byte>` または呼び出し側確保先）へのスライス読み出し」だけを担い、モデル固有の `HostMatrix` / `Checkpoint` 型を知らない。
3. **`int8_w32` / MXFP4 / MXFP8 検証・スライス補助**
   - `validate_and_slice_int8_w32(index, prefix, expected_rows, expected_cols, row_slice, col_slice)`（コード列と F16 スケールの整合・有限値チェック）
   - `validate_and_slice_mxfp4(...)`（パック済みデータと E8M0 スケールの整合チェック）
4. **VRAM 見積もり・KV 自動トリム計算**
   - `estimate_exl3_matrix_bytes(rows, cols, bpw)` / `estimate_int8_w32_matrix_bytes(rows, cols)` / `estimate_mxfp8_matrix_bytes(rows, cols)`（既存 `weight_bytes.h` と統合）。
   - `plan_kv_auto_trim(free_vram_bytes, fixed_bytes, bytes_per_page, min_pages, requested_pages, headroom_bytes)` → `KvAutoTrimPlan`（純粋 CPU 計算）。

---

## 3. 実装手順（小工程）

| 小工程 | 作業内容 | ビルド可能な完了状態 |
|---|---|---|
| **G7-A** | 3 モデル＋`shelf_weights` のフォーマット検証・スライス仕様の差分棚卸し | 許容 dtype・整列単位・エラー条件の完全な対照表を作成 |
| **G7-B** | `shelf_quant_io` の実装（`SafetensorsShardIndex`・EXL3/`int8_w32`/MXFP4 検証＆スライス・見積もり関数）＋CPU 単体テスト | 合成 Safetensors / 異常系入力テストが ASan/UBSan で PASS |
| **G7-C** | `mistral5/checkpoint.cpp` と `residency.cpp` の見積もり・検証処理を移行 | `mistral5` の重複検証コードを大幅削減し、全テストが PASS |
| **G7-D** | `hy4_flash/checkpoint.cpp` の EXL3/`int8_w32` 検証・スライスを移行 | `hy4_flash` のロードテスト（`test_hy4_5bit_load` 等）が PASS |
| **G7-E** | `inkling2/checkpoint.cpp` と既存 `shelf_weights` との整合整理・境界テスト・文書同期 | `test_architecture_boundaries` と `SHELF_HY4_ONLY` ビルドが PASS |

### G7-A: 差分確認で特に注意すべき点

- **`mistral5` の `rowblk`（行ブロック可変ビットレート EXL3）**: K スライス時は未サポートとして明示拒否する契約を維持する。
- **`hy4_flash` の 5-bit / mixed bit-rate EXL3 と `linear_storage` 照合**: ビット幅解決（`resolve_linear_bits`）の検証条件を緩めない。
- **読み取り専用 `mmap` からの GPU 転送**: `docs/developer/architecture.md` の契約（ROCm で読み取り専用 `mmap` 領域を直接 GPU 転送せず書き込み可能バッファ経由または `StagedH2DUploader` 経由にする）を維持する。
- **エラーメッセージと `Status` / 例外の境界**: `shelf_quant_io` は `Status` / `Result<T>` を正本とし、`hy4_flash` 側では既存どおりの変換ヘルパ（`take(...)`）で受け取る。

### G7-B: 必須 CPU 単体テスト（`test_quant_io_cpu`）

1. EXL3: 正常な 2/3/4/5/6/8-bit `.trellis` + `.suh` + `.svh` + `.mul1` の N スライス・K スライス、Hadamard 128 非整列の拒否、不正 `mul1` マーカーの拒否、`rowblk` 正常／K スライス拒否／不完全メタデータ拒否。
2. `int8_w32`: 正常なコード＋F16 スケールの行スライス、非有限スケール・形状不一致の拒否。
3. シャード索引: `../` を含む不正シャードファイル名の拒否、重複キー・欠損シャードの拒否。
4. `plan_kv_auto_trim`: 余裕十分・ヘッドルーム境界・最小ページ数未満の失敗判定・オーバーフロー防止。

---

## 4. 検証手順・受入条件

### 必須 CPU 検証

```bash
cmake --build build --parallel
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
```

対象テスト:
- 新規: `test_quant_io_cpu`（ASan + UBSan 必須）
- 既存: `test_quant_spec`, `test_mistral5_cpu`, `test_hy4_5bit_load`, `test_hy4_backend`, `test_architecture_boundaries`
- Python: `pytest tests/unit/test_exl3_mistral5.py tests/unit/test_hy4_flash_quantize.py`（該当環境で）
- `-DSHELF_HY4_ONLY=ON` ビルドが通ること。

### GPU 回帰検証（GPU 環境がある場合）

- `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build`
- `mistral5`（単一 GPU / TP=2 / EXL3 / MXFP4 / `int8_w32`）・`hy4_flash`（EXL3 4/5-bit）・`inkling2` の実ロードおよび CPU 参照／既存出力との一致、ロード時間の有意な退行がないことを確認する。
- [docs/developer/architecture.md](../developer/architecture.md) のターゲット一覧および依存図へ `shelf_quant_io` を反映する。
