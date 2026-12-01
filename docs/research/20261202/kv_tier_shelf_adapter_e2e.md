# Issue #74: `kv-tier` 薄い C++ アダプタ + `ColdPageCodec` + Samsung 990 PRO L3 復元 E2E 実証

[Issue #74](https://github.com/jyohukuchan/shelf-swarm-lab/issues/74) に対応する実装および実測記録である。公開 Rust クレート [jyohukuchan/kv-tier](https://github.com/jyohukuchan/kv-tier)（`libkv_tier.a` / `include/kv_tier.h`）を `shelf-swarm` へ統合し、R9700 上で実モデルによる L3 NVMe（Samsung 990 PRO ext4）退避→VRAM 完全破棄→L3 冷復元 E2E 実証を行った。

## 1. アーキテクチャと実装概要

### 1.1 オプショナル CMake 連携（既定 OFF）

- `cmake/options.cmake` に `SHELF_ENABLE_KV_TIER`（既定 `OFF`）および `SHELF_KV_TIER_DIR` を追加した。
- `SHELF_ENABLE_KV_TIER=ON` かつ `-DSHELF_KV_TIER_DIR=<path>` 指定時のみ、`shelf_kv_tier_rust`（`target/release/libkv_tier.a` + `include/kv_tier.h` + `Threads::Threads;dl;m`）を `shelf_runtime` へリンクし、`SHELF_HAS_KV_TIER=1` を定義する。
- 既定値 `OFF` のままでは外部 Rust 依存を一切リンクせず、既存ビルドおよび既存テストへ非破壊である。

### 1.2 `ColdPageCodec`（Layer-Major ↔ Page-First 変換 HIP カーネル）

- 実装: `include/shelf/inference/state/cold_page_codec.h`、`src/shelf/inference/state/cold_page_codec.hip`（`shelf_inference_state` 所属）。
- `PagedKVPool` の Layer-Major 配置（`k_pool`, `v_pool`, FP8 時 `k_scale_pool`, `v_scale_pool`）を、1 論理ページ単位の連続バイト列（Page-First）へパック／アンパックする HIP カーネル `cold_page_transfer_kernel<kPack>` を実装した。
- `BF16`・`FP8_E4M3`・`OCTAVE` 全形式に対応し、16 バイトアライン時は `uint4` ベクトル転送を行う。
- `tools/check_kernel_spills.py` の検査対象へ登録し、`pack` / `unpack` 両変種で `VGPR=10, vgpr_spill=0, SGPR=34, sgpr_spill=0, private=0, LDS=0` を確認した。

### 1.3 `KvTierAdapter` と `PrefixCache` / `ComputeSession` 連携

- 実装: `include/shelf/runtime/kv_tier_adapter.h`、`src/shelf/runtime/kv_tier_adapter.cpp`、`include/shelf/runtime/prefix_cache.h`、`src/shelf/runtime/prefix_cache.cpp`。
- `KvTierAdapter` は `kv_tier_handle_t*`（L1/L2/L3 + 連鎖 SHA-256 Radix 索引）とホスト側ステージングのみを所有し、VRAM を保持しないため、`ComputeSession` 破棄後も `shared_kv_tier` として生存できる。
- テナント分離（`KvTierTenantScope {tenant_id, shared_namespace}`）、レイアウト識別用 `state_tag`（`compute_kv_tier_state_tag`）、`SpecRing` メタデータを含む `StateBlob` ヘッダ直列化、および RAII ガードによるリース即時解放を備える。
- `ComputeConfig` / `shelf-compute` CLI（`--kv-tier-dir`, `--kv-tier-l2-mib`, `--kv-tier-l3-mib`）は既定無効（空文字）である。

## 2. 検証結果

### 2.1 Class 0（CPU ビルド・ISA 契約・CPU CTest）

| 項目 | 条件 | 結果 | ジョブ ID |
| --- | --- | --- | --- |
| Release ビルド + CPU CTest + spill 検査 | `SHELF_ENABLE_KV_TIER=ON` | **164 / 164 PASS**（`required` 160 / 160、`test_kv_tier_adapter` 含む）、`check_kernel_spills.py` **OK** | `job-20261201T173151Z-4cb7b683` |
| Release ビルド + CPU CTest + spill 検査 | `SHELF_ENABLE_KV_TIER=OFF`（既定） | **164 / 164 PASS**（`required` 160 / 160、`test_kv_tier_adapter` 含む）、`check_kernel_spills.py` **OK** | `job-20261201T173942Z-3614f7e3` |

`cold_page_transfer_kernel` ISA 資源実測（ROCm 10.2, `gfx1201`）:

- `cold_page_transfer_kernel<true>` / `<false>`: `VGPR=10`, `vgpr_spill=0`, `SGPR=34`, `sgpr_spill=0`, `private=0`, `LDS=0`

### 2.2 Class 2（R9700 GPU 単体テスト）

- `test_cold_page_codec`（`BF16` / `FP8_E4M3` / `OCTAVE c4v4` の非連続ページ一括パック／アンパック・バイト完全一致）: **3 / 3 PASS**（`job-20261201T173405Z-b10c2406`）
- `test_prefix_cache`: **330 / 330 PASS**（`job-20261201T173405Z-b10c2406`）
- `test_prefix_cache_batcher`: **PASS**（`job-20261201T173838Z-f08dc320`）

### 2.3 R9700 実モデル E2E 実証（Samsung 990 PRO L3 復元）

- 実行コマンドクラス: `shelf-lab submit --class perf --gpus r9700 --vram-gb 32`
- ジョブ ID: `job-20261201T173838Z-f08dc320`（`contamination_flag=0`, `exit_code=0`）
- 対象モデル: `/home/homelab1/datapool/ai_models/safetensors/Qwen3.5-35B-A3B-EXL3-INT8-mul24-E4Q-colab`
- 条件:
  - GPU: AMD Radeon AI PRO R9700（`ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`）
  - L3 キャッシュ配置先: Samsung 990 PRO ext4（`/home/homelab1/.cache/shelf-kv-tier/e2e_run`、計測完了後に削除）
  - プロンプト長: `8,208` tokens（プレフィックス `8,192` tokens = `512` pages + 末尾 `16` tokens）
  - KV キャッシュ型: `BF16`（1 ページ = `320 KiB`）、`temperature=0`（greedy）、`max_new_tokens=16`
- 手順:
  1. **Baseline**: `prefix_cache=false` の新規 `ComputeSession` で `8,208` トークンをフル Prefill し、TTFT と生成トークン列（16 個）を取得後セッション破棄。
  2. **Offload**: `shared_kv_tier` を接続した `ComputeSession #1` で同プレフィックスを実行し、`drain_kv_tier_l2_to_l3()` で L2 RAM から 990 PRO L3 へ全 513 ブロック（512 KV ページ + 1 GDN `StateBlob`）を退避後、`ComputeSession #1` を `shutdown()` して VRAM（`GpuArena` / `PagedKVPool` / `GdnStatePool`）を完全に破棄。
  3. **L3 Cold Restore**: 新規 `ComputeSession #2`（空の VRAM）を起動し、同プロンプト `8,208` トークンを投入して L3 990 PRO から `8,192` トークン分の KV + GDN 状態を復元し、残余 `16` トークンを Prefill して 16 トークン生成。

| 指標 | Baseline（フル Prefill） | L3 990 PRO 冷復元（VRAM 破棄後） | 比率・判定 |
| --- | ---: | ---: | --- |
| 復元トークン数 | 0 | **8,192 / 8,192** | **100% ヒット** |
| 生成トークン ID 一致率（16 tokens） | 基準 | **16 / 16（100% 一致）** | **ACCEPT（lossless）** |
| 実測 TTFT（`baseline_ttft_ms` / `restored_ttft_ms`） | `2326.731 ms` | **`383.538 ms`** | **`6.07x` 短縮** |
| Prefill 時間（`prefill_ms`） | `2326.627 ms` | **`33.064 ms`** | **`70.37x` 短縮** |
| L3 読み出しヒット数 / CRC32 エラー / 残留リース | — | `l3_hits=513` / `crc_failures=0` / `active_leases=0` | **健全** |
| L3 書込量 / 読込量 | — | `296,886,272 B` / `232,165,376 B` | `O_DIRECT` + `io_uring` |

## 3. 結論

`ACCEPT`: 公開 Rust エンジン `jyohukuchan/kv-tier` と `shelf-swarm` 側薄い C++ アダプタ + `ColdPageCodec` により、既定 `OFF` 非破壊性を維持したまま、R9700 上の実モデルで L3 990 PRO からの完全無損失（100% トークン ID 一致）かつ高速（TTFT `6.07x` 短縮）なコンテキスト復元を実証した。
