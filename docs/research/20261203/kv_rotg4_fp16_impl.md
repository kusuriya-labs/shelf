# A-15 Stage 2 本実装：FP16 WMMA `RotG4` KV キャッシュ（`g=32` 階層スケール・2-Mode・`Sink-16`）と旧 `octave` KV の統合置換

- **ブランチ / ベース**: `exp/a15-kv-rotg4-fp16`（ベース `ab3e9b3b`）
- **根拠 PoC**: A-15 Stage 1 PoC（`RotG4` + `g=32` 6-bit 階層スケール + exact-MSE 2-Mode + `Sink-16` 検証、`Qwen3.8-27B EXL3-4bpw`）
- **対象環境**: AMD Radeon AI PRO R9700 (`gfx1201`) / ROCm 10.2 / Release ビルド
- **方針**: PoC で確認した `RotG4`（`g=32` 6-bit 階層スケール + exact-MSE 2-mode `Gauss4`/`MidRise16` + イミュータブル `Sink-16` + FP16 WMMA）を本実装し、ユーザー承認に基づき旧 `octave` KV キャッシュ一式を廃止・削除して `rotg4` へ統一した。

---

## 1. フォーマット・物理レイアウトと 16B アラインメント

実装正本: [kv_types.h](../../../include/shelf/kernels/kv_types.h), [rotg4_common.h](../../../include/shelf/kernels/fused/detail/rotg4_common.h), [paged_kv_pool.h](../../../include/shelf/inference/state/paged_kv_pool.h)。

- **CLI 指定**: `--kv-cache-dtype rotg4`（= `rotg4:k4v4` 4.25 bpw）、`rotg4:k4v4`、`rotg4:k5v4`（4.75 bpw）、および `:s0` / `:s16`（既定 `sink_tokens = 16`）。
- **トークン単位スロット構造**:
  - `k4v4` / V 側（`136 B/vec`, `4.25 bpw`）: 128 B（RHT-256 後の 256×4-bit ニブルパック）+ 8 B `uint64_t` ヘッダ（`[0..14]`: positive FP16 `s_vec`, `[15]`: `mode` [`0=Gauss4`, `1=MidRise16`], `[16..63]`: `8 × 6-bit r_g`）。
  - `k5v4` K 側（`168 B/vec`, `4.75 bpw`）: 128 B（下位 4-bit）+ 32 B（1-bit MSB 平面）+ 8 B ヘッダ。
  - いずれも 8 B の倍数であり、`page_tokens = 16`・`TP = 1 / 2 / 4`（`kv_heads` が 1 の場合でも 16 token × 136/168 B が 16 B 境界に整合）で厳密な 16B アラインを維持する。
- **イミュータブル `Sink-16` 設計**:
  - `PagedKVPool` 内に `k_sink_pool_` / `v_sink_pool_`（RHT-256 回転済み FP16、`max_sink_slots = min(64, num_pages)`）とデバイス写像配列 `d_page_sink_id_[num_pages]`（未割当 `0xFFFFFFFFu`）を確保する。
  - `PagedSequenceState` の `page 0` 割当／インポート時（`reserve_sequence_append` / `import_sequence_block_table`）に `ensure_sink_page` を呼び出し、シーケンス先頭 16 トークン（`pos < 16`）を非破壊 FP16 で保持する。
  - 監査後は先頭 16 トークンの確定前に始まる投機を直列の候補に限定する。保護スロットが枯渇した新規ページは量子化本体を使う。FP16 データを保存しない ColdPageCodec は保護ページの転送を拒否し、kv-tier 連携は `:s0` を使う。

---

## 2. HIP カーネル実装と ISA 資源契約

| カーネル | ファイル | VGPR | spill | SGPR | spill | priv | LDS (B) | 実装要点 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `kv_append_rotg4_kernel` | [kv_append_rotg4.hip](../../../src/shelf/kernels/fused/kv_append_rotg4.hip) | 56 | 0 | 30 | 0 | 0 | 0 | 64T（warp 0=K, warp 1=V）、4 候補 Gauss4/5 + 2 候補 MidRise16 refit 後の厳密再量子化 MSE 比較、`Sink-16` FP16 書込 |
| `rotg4_split_wmma` (4 変種) | [rotg4.hip](../../../src/shelf/kernels/fused/attention/rotg4.hip) | 142–149 | 0 | 64–70 | 0 | 0 | 21,760–21,764 | 128T 4-wave、`v_wmma_f32_16x16x16_f16_w32_gfx12`、`s_vec` をスコアおよび `p_tile` へ畳み込み、Sink-16 直接読込、DFlash2 tree / QSA マスク対応 |
| `rotg4_reduce` | 同上 | 8 | 0 | 20 | 0 | 0 | 1,024 | split-KV softmax 結合・V 出力の逆 RHT-256（`sign_of(tid, kSaltVO)`）・F32 / BF16 出力 |
| `rotg4_dequant_kernel` | [optimized/attention/rotg4.hip](../../../src/shelf/kernels/optimized/attention/rotg4.hip) | 18 | 0 | 38 | 0 | 0 | 1,024 | 256T 参照・デバッグ用 dequant（`Sink-16` 対応） |
| `verify_pages` (ROTG4 含む 8 変種) | [paged_verify.hip](../../../src/shelf/kernels/optimized/attention/paged_verify.hip) | 234–255 | 0 | 29–58 | 0 | 0 | 18,688–18,816 | K/V 復号スコープ分離により 12-row `k5v4` 変種の VGPR spill (2→0) 解消、DFlash2 multi-split 経路統合 |
| `attention_paged_prefill_rotg4_unpack_block` | [paged_prefill.hip](../../../src/shelf/kernels/optimized/attention/paged_prefill.hip) | 32 | 0 | 34 | 0 | 0 | 0 | 2048-tok ブロック単位で BF16 scratch へ `Sink-16` 含む展開し `attention_paged_prefill_bf16_impl`（VGPR 108–151, spill 0）へ供給 |
| QSA スパース経路 (`rotg4_split_wmma<kQsa=true>` / `QsaKVReader<ROTG4>`) | [fused/attention/rotg4.hip](../../../src/shelf/kernels/fused/attention/rotg4.hip) / [qsa_sparse.hip](../../../src/shelf/kernels/optimized/attention/qsa_sparse.hip) | 142–149 | 0 | 64–70 | 0 | 0 | 21,760–21,764 | 実推論は `QsaSparseRotG4` → `rotg4_split_wmma<kQsa=true>`（spill 0）を使用。参照 `QsaKVReader<ROTG4>` もオンデマンド復号で VGPR 157→92–93 へ削減 |

---

## 3. 廃止・統合整理

- 旧 `octave` KV 実装ファイル一式（`include/shelf/kernels/fused/detail/octave_common.h`, `kv_append_octave.h`, `attention/octave.h`, `src/shelf/kernels/fused/kv_append_octave.hip`, `attention/octave.hip`, `src/shelf/kernels/optimized/attention/octave.hip`, `tests/kernels/optimized/test_kv_octave.hip`, `tests/server/test_compute_dflash2_octave.py`, `docs/perf/kv-octave.md`）を削除。
- `hy4_flash` の `sign_of` 参照を [src/shelf/models/hy4_flash/attention.hip](../../../src/shelf/models/hy4_flash/attention.hip) へローカルインライン化し、依存を切り離し。
- `docs/user/*`, `docs/developer/*`, `docs/perf/*`, `README*.md`, `tools/check_kernel_spills.py`, `tools/gen_cli_docs.py` を `rotg4` に完全統一。

---

## 4. 検証ゲート結果（ビルド / CPU / ISA / GPU 単体 / 実機 E2E）

| 検証項目 | 結果 | shelf-lab ジョブ | 備考 |
|---|---|---|---|
| Release ビルド（ROCm 10.2 + llvm-23, `SHELF_BUILD_OPTIONAL_TESTS=ON`） | **成功** | `job-20261202T170509Z-d81884df` / `a2008a29` / `job-20261202T183808Z-883a889b` | `paged_kv_pool`・`paged_verify.hip`・`test_kv_rotg4.hip`・`qsa_sparse.hip`（SGPR spill 0 化）反映全ビルド込み |
| ISA スピル契約 (`tools/check_kernel_spills.py --build-dir build --list`) | **288 / 288 OK** | `job-20261202T183808Z-883a889b` | `vgpr_spill=0`, `sgpr_spill=0`, `private=0`（`qsa_sparse_` 14 カーネル追加後も `test_fp8_kernel_spill_contract` 通過） |
| CPU 全テスト (`ctest -L '^cpu$'`) + Python/CLI 文書検証 | **167 / 167 PASS** (`test_server_cli` `75/75`) | `job-20261202T190330Z-67fb27cc` / `job-20261202T190136Z-496a50ac` | `test_fp8_kernel_spill_contract` (`288/288`)・`test_cli_docs_sync*`・`test_server_cli.py` (`75/75`)・`test_inference_budget.py` (`13/13`)・セレクタ/プラン/footprint 全通過 |
| GPU 単体／統合テスト (`test_qsa_sparse_attention` 他コア KV 9 件 / `gpu1;required` 106/108) | **9 / 9 PASS** (`test_qsa_sparse_attention` リファクタ後 `1/1 PASS`・`6/6` 再確認済) | `job-20261202T165916Z-21b2299d` / `21184273` / `job-20261202T184121Z-16d8ae15` / `job-20261202T182322Z-9de7e639` | コア KV 9/9 (`8.84s`)、`9de7e639` 6/6 (`8.54s`)、`qsa_sparse.hip` 修正後の `test_qsa_sparse_attention` (`0.22s`) すべて合格。`gpu1;required` 残 2 件 (`test_moe_layer_e2e`, `test_qwen35_gdn_gate_reference`) は未取得 Git LFS 131B ポインタ起因 |
| DFlash2 + `rotg4` 結合 (`test_compute_dflash2_rotg4.py`, `test_compute_dflash2.py`) | **26/26 PASS + 99/99 PASS** | `job-20261202T165929Z-7076fd43` | 逐次 0..3 / 並列 2..4 ストリーム / 決定性 / `bf16`・`fp8`・`rotg4:k4v4` の Prefix/Replay/Serve-Greedy 一致全通過 |
| 実機 `Qwen3.8-27B EXL3-4bpw` E2E ベンチマーク（KLD / Top-1 / PPL / `tg` / `pp` / VRAM / DFlash2） | **完了** (`exit_code=0`) | `job-20261202T165929Z-7076fd43` / `job-20261202T182322Z-9de7e639` | 詳細は [kv-rotg4.md](../../perf/kv-rotg4.md) および下表。`9de7e639` で `8K tg` / `2K pp` ABBA 交互および `32K pp` 再計測も完了 |

## 5. 実機 E2E 結果（`Qwen3.8-27B EXL3-4bpw-mul24`, R9700）

- 数値および BF16 / FP8 / 旧 `octave` 対比表は正本 [../../perf/kv-rotg4.md](../../perf/kv-rotg4.md) を参照。
- **品質**: `natural_2k` / `natural_4k` / `code_4k` / `coding_8k` の 4 コーパス全てで `KL ≤ 0.00776`（閾値 `0.05` に対し 6.4x 以上余裕）・`Top-1 ≥ 97.66%` を達成。`8064` トークンの `coding_8k` では `rotg4:k5v4` が `Top-1 = 99.61%` と `fp8`（`98.43%`）を上回り、`Sink-16` 有効時（`0.001962`）は無効時（`:s0`, `0.002303`）より KL を `14.8%` 低減した。
- **VRAM**: `32768` 文脈予約量で `bf16` `2,149,580,800 B` → `fp8` `1,091,584,000 B` → `rotg4:k4v4` **`638,099,464 B`**（**`-70.3%` vs BF16, `-41.5%` vs FP8**）・`rotg4:k5v4` **`705,273,864 B`**（**`-67.2%` vs BF16**）。
- **Decode (`8192` ABBA / `32768`)**: `rotg4:k4v4 = 31.55 / 27.47 tok/s`, `rotg4:k5v4 = 31.48 / 27.39 tok/s` と `fp8`（`31.58 / 27.17 tok/s`）と同等〜上回った。
- **Prefill (`2048` ABBA / `8192` / `32768`)**: `rotg4:k4v4 = 3034.43 / 2666.16 / 1915.51 tok/s`, `rotg4:k5v4 = 3031.23 / 2657.39 / 1910.45 tok/s`（`2048` で `fp8 3029.15 tok/s` を超過）。
- **DFlash2 (`--dflash2-drafts 7`, `code_1024`)**: `rotg4:k4v4` (`141.32 tok/s`)・`rotg4:k5v4` (`141.05 tok/s`) ともに **`mean_accepted = 6.056` / `emitted/round = 7.056` / `greedy_match_prefix = 128/128`** で `bf16` (`143.57 tok/s`) と完全一致の受理率・出力系列を維持した。

### 5.1 BF16 / FP8 / 旧 `octave` vs 新 `rotg4` 横並び比較（Qwen3.8-27B EXL3-4bpw-mul24, R9700）

| 軸 / 指標 | `bf16` | `fp8` | 旧 `octave:c4v4` *(参照 `641ffe4` / PoC)* | 旧 `octave:c5v5` *(参照 `641ffe4` / PoC)* | **`rotg4:k4v4` (`Sink-16`)** | **`rotg4:k5v4` (`Sink-16`)** |
|---|---:|---:|---:|---:|---:|---:|
| 実質 bpw / 32Ki 理論値 | `16.0` / `2.000 GiB` | `8.125` / `1.016 GiB` | `4.063` / `0.508 GiB` | `5.063` / `0.633 GiB` | **`4.25` / `0.531 GiB`** *(+Sink 64MiB)* | **`4.75` / `0.594 GiB`** *(+Sink 64MiB)* |
| 32768 実予約 `kv_reserved_bytes` | `2,149,580,800 B` | `1,091,584,000 B` | *(N/A: 廃止前)* | *(N/A: 廃止前)* | **`638,099,464 B`** (`-70.3%`) | **`705,273,864 B`** (`-67.2%`) |
| PoC 対照 Core 2K+4K KL / Top-1 | ref (`0` / `100%`) | `0.00261` / `99.21%` | `0.03329` / `97.25%` (`math_2k 0.1163`) | `0.06261` / `98.23%` (`math_2k 0.2448`) | `0.01138` / `98.82%` *(s16_l0)* | **`0.00582` / `99.41%`** *(k5v4)* |
| E2E 品質 `natural_2k` (KL / Top-1) | ref | `0.00186` / `96.88%` | *(廃止前 `s2k_0..2` 平均 `0.00565`)* | *(廃止前 `kv-octave.md` 参照)* | `0.00771` / **`98.44%`** | **`0.00406` / `98.44%`** |
| E2E 品質 `code_4k` (KL / Top-1 / dPPL) | ref | `0.00143` / `96.88%` / `-0.95%` | *(PoC `0.01320`)* | *(PoC `0.00375`)* | `0.00306` / **`97.66%`** / `-1.09%` | **`0.00168` / `97.66%` / `-0.60%`** |
| E2E 品質 `coding_8k` (KL / Top-1) | ref | `0.00167` / `98.43%` | *(PoC `0.00664`)* | *(PoC `0.00277`)* | `0.00196` / `98.43%` | **`0.00182` / `99.61%`** |
| Decode `tg` `2K / 8K / 32K` (tok/s p50) | `33.29 / 32.09 / 27.97` | `32.97 / 31.58 / 27.17` | `27.17 / 26.55 / 24.49` *(旧基線)* | `27.11 / 26.48 / 24.29` *(旧基線)* | `32.80` / **`31.55`** / **`27.47`** | `32.79` / **`31.48`** / **`27.39`** |
| Prefill `pp` `2K / 8K / 32K` (tok/s med) | `3048 / 2394 / 1943` | `3029 / 2771 / 2110` | `1886 / 1741 / 1379` *(旧基線)* | `1879 / 1738 / 1376` *(旧基線)* | **`3034 / 2666 / 1916`** | **`3031 / 2657 / 1910`** |
| DFlash2 (`drafts=7`, `19 input` vs `code_1024`) | `67.50` / **`143.57 tok/s`** (`6.056` acc) | `68.09` / `142.55` (`6.056` acc) | `68.13` (`2.788` acc, `19 in`) | `68.18` (`2.827` acc, `19 in`) | **`141.32`** (`6.056` acc, `128/128`) | **`141.05`** (`6.056` acc, `128/128`) |

## 総括と再現手順

1. **精度・速度・VRAM の総合改善**: `rotg4:k4v4` (4.25 bpw) / `rotg4:k5v4` (4.75 bpw) は旧 `octave:c4v4/c5v5` と比較し、Decode `tg` 32K で `+12%`（`27.47 / 27.39` vs `24.49 / 24.29 tok/s`、`fp8 27.17` 超過）、Prefill `pp` 2K〜32K で `+39〜61%`（`3034 / 2666 / 1916` vs `1886 / 1741 / 1379 tok/s`）の高速化を達成しつつ、32K 予約 KV VRAM を `bf16` 比 `-70.3%`（`638.1 MB` vs `2,149.6 MB`）・`fp8` 比 `-41.5%` に圧縮し、`coding_8k` で Top-1 `99.61%` / KL `0.001820`（`rotg4:k5v4`）および DFlash2 128/128 完全一致を維持した。
2. **ABBA 再検証の安定性 (`job-20261202T182322Z-9de7e639`)**: 初回計測 (`7076fd43`) で一部に見られた単独ラン一過性低下を 2 サイクル ABBA 交互計測で再検証した結果、`8K tg` は `rotg4:k4v4 31.55` (`31.61`/`31.49`)・`rotg4:k5v4 31.48` (`31.50`/`31.46`)・`fp8 31.58`、`2K pp` は `rotg4:k4v4 3034.43` (`3030.27`/`3038.58`)・`rotg4:k5v4 3031.23` (`3031.09`/`3031.37`)・`fp8 3029.15 tok/s` と全条件で一貫した再現性を確認した。
3. **再現コマンド（R9700 単体）**:
   - コア KV + 結合テスト: `ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55 HIP_VISIBLE_DEVICES=0 SHELF_TEST_DEVICE=0 ctest --test-dir build --output-on-failure -R "^(test_kv_rotg4|test_kv_append|test_cold_page_codec|test_prefix_cache|test_prefix_cache_batcher|test_paged_attention|test_qsa_sparse_attention)$"`
   - 性能・品質ベンチ: `build/shelf-bench {tg,pp,quality} --model-dir <MODEL_DIR> --kv-cache-dtype rotg4:k4v4`（または `rotg4:k5v4`）
