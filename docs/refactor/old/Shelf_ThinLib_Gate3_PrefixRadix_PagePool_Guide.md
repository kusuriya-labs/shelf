# Shelf ThinLib Gate 3 — `PagedKVPool` 非依存の純粋 Radix Tree・ページ Refcount / CoW・Banker 予約ライブラリ化

上位方針: [Shelf_ThinLibrary_Architecture_Principles.md](Shelf_ThinLibrary_Architecture_Principles.md)

## 0. 実行前の前提と禁止事項

- [AGENTS.md](../../AGENTS.md)、[docs/developer/prefix_cache.md](../developer/prefix_cache.md)、[docs/developer/architecture.md](../developer/architecture.md)、[docs/developer/workflow.md](../developer/workflow.md) を確認し、`<repo>/.worktrees/` に専用 worktree を作成して作業する。
- コード内にコメントを書かない。
- 本 Gate の目的は、GPU バッファや `PagedKVPool` に一切依存しない**純粋 CPU データ構造としての Prefix Radix Tree・ランク別ページ表・参照カウント・CoW 計画・Eviction / Retention Policy・Banker 予約判定**を薄いライブラリ（`shelf_prefix_radix`）として抽出し、`mistral5`・`hy4_flash`・将来の新モデルが共有できるようにすることである。
- 本 Gate では GPU 状態スナップショット（GDP / SWA / GDN / QSA / PLE / DFlash2 ring）のバイナリ形式や D2H / H2D 転送方式を変更しない。

| 本 Gate で行う | 本 Gate で行わない |
|---|---|
| `PagedKVPool` 非依存の `shelf_prefix_radix` ライブラリ新設 | `PagedKVPool` や `FamilyPrefixState` の GPU レイアウト変更 |
| `mistral5` の `SlotPagePool` 内部ロジックを `shelf_prefix_radix` ベースへ移行 | `PrefixKVStore` の L2/L3 KV tier フォーマット変更 |
| `hy4_flash` のフラット `Hy4PrefixSlot`・ページ refcount を共通部品へ移行（段階的） | モデル固有の状態退避・復元カーネルの共通化 |
| 既存の `prefix_retention.{h,cpp}`（Geometric / TipOnly / KeepAll）を縦切りモデルからも利用可能にする | Prefix Cache の既定値（`--prefix-cache-policy` 等）の無断変更 |

---

## 1. 現状の棚卸し

| 実装箇所 | 役割と構造 | 共通化を阻んでいる要因 |
|---|---|---|
| [slot_pool.h](../../include/shelf/models/mistral5/slot_pool.h) / [slot_pool.cpp](../../src/shelf/models/mistral5/slot_pool.cpp)（約 400 行） | DCP ランク別（1/2/4 ランク）の物理ページ割り当て、圧縮 Radix 木（`RadixNode`）、`refs_` / `active_refs_` の二層参照カウント、LRU 追い出し、末尾ページ CoW（`make_tail_writable` → `PageCopy`）、Banker 安全判定、ホストバイト予算管理 | `mistral5` 固有の `SlotState`（`gdp_ring_idx`, `pending_mtp_tokens`, `budget_state`）と `dcp_local_valid_len` が同一クラスに混在している |
| [generate.h](../../include/shelf/models/hy4_flash/generate.h)（`Hy4PrefixSlot`）＋ [residency.cpp](../../src/shelf/models/hy4_flash/residency.cpp)（`allocate_slot_pages`, `retain_pages`, `release_pages`） | 単一／スロット単位のプレフィックス保持と独自ページ refcount。Radix 木による分岐共有や Geometric 間引きを持たない | `PrefixKVStore` が `PagedKVPool` に強結合しているため利用できなかった |
| [prefix_kv_cache.h](../../include/shelf/inference/prefix/prefix_kv_cache.h)（`PrefixKVStore`） | 共通 `runtime` 用の圧縮 Radix 木＋`PrefixCachePolicy`（Geometric / TipOnly / KeepAll）＋pin 保護＋Tier 優先追い出し | `PagedKVPool*`・`GpuArena&`・`hipStream_t` を直接所有・操作している |
| [prefix_retention.h](../../include/shelf/inference/prefix/prefix_retention.h) | Geometric Backoff・保持位置選択・チェックポイント自動枠算定の**純粋関数群** | `shelf_inference_prefix` に属しており、縦切りモデルから単独でリンクしにくい |

---

## 2. 目標設計

### 2.1 新規ターゲット: `shelf_prefix_radix`

`cmake/targets.cmake` の `SHELF_HY4_ONLY` ガードより前に定義する。依存は `shelf_core` のみ（HIP / GPU / `PagedKVPool` / `Executor` に一切依存しない完全 CPU ライブラリ）。

配置候補:
- `include/shelf/inference/prefix/prefix_retention.h`（既存正本を `shelf_prefix_radix` へ所属変更し、`shelf_inference_prefix` から `PUBLIC` リンク）
- `include/shelf/inference/prefix/paged_radix_pool.h`
- `src/shelf/inference/prefix/paged_radix_pool.cpp`

### 2.2 責務分離の設計

モデル固有のフィールド（`gdp_ring_idx`、`pending_mtp_tokens`、`swa_snap` 等）をプールから追い出し、プールは **「ページ番号の集合・参照カウント・不透明ペイロード（`std::vector<std::byte>` または `uint64_t handle`）・トークン列」** だけを管理する。

```text
PageDistributionMode (ランクへのページ分配規則):
  - Replicated: 全ランクが同一ページ数を持つ（標準 TP / 単一 GPU / Hy4）
  - RoundRobinModulo: page_id % world_size で各ランクへ分配（Mistral 5 の DCP）

PagedRadixConfig:
  - uint32_t max_slots
  - uint32_t max_seq_len
  - uint32_t page_size (2 のべき乗)
  - uint32_t world_size (1..4)
  - uint32_t total_local_pages_per_rank
  - PageDistributionMode distribution
  - uint32_t max_cache_entries (0 ならキャッシュ無効)
  - uint32_t save_interval
  - size_t host_budget_bytes
  - PrefixCachePolicy retention_policy (LRU / Geometric / TipOnly)

PagedRadixPool の主要操作（すべて純粋 CPU、GPU 呼び出しゼロ）:
  - can_admit(prompt_len, max_new_tokens) -> bool  (Banker 予約判定)
  - acquire_slot(prompt_len, max_new_tokens) -> Result<uint32_t>
  - release_slot(slot_id) -> Status
  - ensure_pages(slot_id, required_global_len) -> Status  (不足時は eviction で回収)
  - attach_prefix(slot_id, prompt_tokens) -> const RadixCheckpoint*
  - reserve_prefix(tokens, payload_bytes, reuse_buf*) -> bool
  - save_prefix(slot_id, tokens, next_token, payload) -> void
  - make_tail_writable(slot_id) -> Result<PageCopy>  (CoW が必要ならコピー元/先のみ返す)
  - fill_host_page_table(rank, out_span) -> void
  - stats() -> PagedRadixPoolStats
```

**重要ポイント**:
- `make_tail_writable` は物理ページの割り当てと参照カウント更新だけを行い、`PageCopy{rank, src_page, dst_page}` を返す。実際の D2D ページコピー（KV と DSA 索引などモデル固有の複数バッファ）は呼び出し側（モデル）が実行する。
- `save_prefix` / `attach_prefix` も、GPU 状態の D2H / H2D 転送自体はモデル側がストリーム同期した上で不透明バイト列（または外部スロット ID）を預けるだけにする。
- これにより、**「ページ番号・参照カウント・Radix 木分岐・CoW・eviction・Banker 予約」という最もバグが出やすい領域だけを完全に共有**しつつ、GPU レイアウトの自由度を 100% 保てる。

---

## 3. 実装手順（小工程）

| 小工程 | 作業内容 | ビルド可能な完了状態 |
|---|---|---|
| **G3-A** | `prefix_retention` の独立ターゲット化と `PagedRadixPool` の仕様確定 | `shelf_prefix_radix` が `SHELF_HY4_ONLY` 含め独立ビルド可能 |
| **G3-B** | `PagedRadixPool` の実装と網羅的 CPU 単体テスト（Fuzz / 不変条件テスト含む） | 参照カウント不変条件・CoW・eviction・Geometric 間引き・Banker 判定が ASan/UBSan で PASS |
| **G3-C** | `mistral5::SlotPagePool` を `PagedRadixPool` への薄いラッパへ移行 | `mistral5` の独自 Radix 木・FreeList・Refcount コードを削除し、全 `mistral5` テストが PASS |
| **G3-D** | `hy4_flash` のページ refcount・prefix cache 管理を `PagedRadixPool` へ接続（または移行範囲の確定） | `hy4_flash` のページリーク・eviction 不整合テスト（`test_hy4_prefix_cache` 等）が PASS |
| **G3-E** | 既存 `PrefixKVStore` との重複評価・境界テスト更新・文書同期 | 依存境界テスト PASS、`docs/developer/prefix_cache.md` の契約が実装と一致 |

### G3-B: 必須で検証すべき不変条件（CPU 単体テスト）

`test_paged_radix_pool_cpu` を新設し、以下を全数検証する。

1. **参照カウント保存則**: すべてのランク `r`・ページ `p` について、`refs[r][p]` ==（全アクティブスロットの参照数）＋（全キャッシュエントリの参照数）。`active_refs[r][p]` ==（全アクティブスロットの参照数）。`free_pages[r].size() + used_local_pages[r] == total_local_pages`。
2. **CoW（`make_tail_writable`）**:
   - キャッシュと共有中の末尾ページへ書き込む前に新ページが払い出され、キャッシュ側のページ番号は不変であること。
   - 空きページが 0 のときに他エントリを evict してページを捻出でき、evict 対象が自分の参照中ページだけだった場合は `refs == 1` となってコピー不要（`PageCopy` 空）で成功すること。
   - 複数アクティブスロットが同一末尾ページを共有中で空きページがない場合は、`insufficient_memory` を返し参照カウントが壊れないこと。
3. **Radix 木の分割と縮退**:
   - 既存エッジの途中で分岐した際の `split` で、親・子・チェックポイントの対応が保たれること。
   - 全エントリ evict 後（または `clear_prefix_cache` 後）に不要な中間ノードがすべて回収されメモリリークが 0 であること。
4. **Banker 予約判定**:
   - 共有による節約を見込まない保守的予約（`can_admit`）が、同時要求の最大長合計でページ枯渇を起こさないこと。
5. **分配モード**:
   - `Replicated` と `RoundRobinModulo`（`world_size = 1, 2, 4`）の両方で `needed_local_pages` と `fill_host_page_table` が境界長（0, 1, `page_size - 1`, `page_size`, `page_size + 1`, `world_size * page_size`）で正確であること。
6. **ランダム操作列テスト（決定論シード）**: acquire / attach / ensure / make_tail_writable / save / release / clear を数千ステップ実行し、毎ステップで不変条件 1 を検証する。

### G3-C: `mistral5` の移行時の注意点

- `mistral5::SlotState` にはモデル固有フィールド（`mtp_seq_len`, `mtp_synced`, `gdp_ring_idx`, `pending_mtp_tokens`, `budget_state`）を残し、ページ・Radix 管理だけを内部メンバー `inference::prefix::PagedRadixPool pool_;` へ委譲する。
- `reuse` バッファ再利用（evict 時の同サイズ `std::vector<std::byte>` 使い回し）を維持し、ホストメモリの再確保を増やさない。
- `docs/developer/prefix_cache.md#mistral-5` の契約（`charge` 計算、MTP 末尾ページ CoW、画像入力時の省略）をすべて維持する。

### G3-D: `hy4_flash` の移行時の注意点

- `hy4_flash` は `kv_page_tokens = 256`、`PageDistributionMode::Replicated` で構成される。
- `hy4_flash` 特有の SWA（Sliding Window Attention）スナップショットの復元可否判定（`snap_pos`, `live_swa_slot`, `live_swa_gen`）はモデル側メタデータとして残し、物理ページ割り当て・refcount・Radix 検索を共通プールへ委譲する。
- 既存の `test_hy4_prefix_cache` の期待値（ヒット率・統計・SWA スナップショット整合）をすべて維持する。

---

## 4. 検証手順・受入条件

### 必須 CPU 検証

```bash
cmake --build build --parallel
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
```

対象テスト:
- 新規: `test_paged_radix_pool_cpu`（ASan + UBSan 実行必須）
- 既存: `test_prefix_cache_retention`, `test_a302_tp_l2_prefix_cpu`, `test_mistral5_cpu`, `test_hy4_prefix_cache`, `test_architecture_boundaries`
- `-DSHELF_HY4_ONLY=ON` ビルドが通ること。

### GPU 回帰検証（GPU 環境がある場合）

- `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build`
- `test_prefix_cache`・`test_prefix_cache_batcher`・`test_mistral5_cb_gpu.py` 等で、prefix cache 有効／無効の出力一致、キャンセル後の空きページ完全回収（`free_pages == total_pages`）を確認する。
- 既定値（`--prefix-cache-policy` 等）への影響有無を [docs/developer/default_policies.md](../developer/default_policies.md) と照合してレポートへ明記する。
