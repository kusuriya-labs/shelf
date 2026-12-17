# KV キャッシュ ホット・コールド分離（`KVCacheDType::HYBRID`）詳細設計

- **作成日**: 2026-12-17
- **ステータス**: 設計提案（未実装・R&D 設計仕様）
- **対象プラットフォーム**: AMD RDNA4（R9700 / `gfx1201`）・ROCm・HIP・Linux
- **主要ターゲット**: `Qwen4-35B-A3B`（1〜4× R9700、GPU-MCU MTP / Batch Decode / Batch MTP・QSA 10 層・`kv_heads=2`・`head_dim=256`・`page_tokens=16`）

> 本ドキュメントは未実装機能の詳細設計仕様である。記載する転送速度・変換時間の数値は理論見積もり（仮説）であり、実装完了後の実測値は `docs/perf/` へ、確定した contract は `docs/developer/` へ分離・昇格させる。

---

## 1. 背景と設計方針

### 1.1 背景

現行の `shelf` GPU-MCU 実行経路（`mcu_mtp_verify.hip` / `mcu_batch_decode.hip` / `mcu_batch_mtp.hip`）は、KV キャッシュ DType として `BF16` / `FP8_E4M3` / `ROTG4` に対応し、`ROTG4` についてはすでに VRAM と PinnedHostRAM の 2 層ティアリング（`k_host_pool` / `v_host_pool`）および VRAM 上の 4-token ブロック LRU キャッシュ（`RotG4FarLruDeviceView`）を備えている。

一方、単一 DType のままでは以下のトレードオフが残る。

- **全量 `FP8_E4M3`**: 高精度・低量子化誤差だが、長文コンテキストや大規模 Prefix Cache を PinnedHostRAM へ退避する際のメモリ容量および PCIe 転送帯域が大きい。
- **全量 `ROTG4`**: 4.25 bpw の高圧縮と Host L2 ティアリングに優れるが、直近のホットな KV やアクティブ生成中のトークンまで常に 4-bit 量子化される。

### 1.2 確定した設計方針

本設計では、既存の `BF16` / `FP8_E4M3` / `ROTG4` と並立する新規 DType **`KVCacheDType::HYBRID`**（CLI 指定: `hybrid`、必要に応じ `hybrid:k4v4` / `hybrid:k5v4`）を導入し、以下の 6 原則でホット・コールド分離を実現する。

1. **表現空間の統一（RHT-256 回転空間）**:
   - Hot（VRAM 上の `FP8_E4M3`）、Cold（PinnedHostRAM 上の `ROTG4`）、および先頭 1 Page 保護（VRAM 上の FP16 Sink-16）の **3 層すべてを同一の RHT-256 回転空間** で格納する。
   - これにより、Attention は回転済み Q 1 系統・単一 `o_acc`・末尾 1 回の逆 RHT-256 のみで Hot / Cold / Sink を混在参照でき、VGPR 増加を抑えて `spill=0` 契約を維持できる。さらに `FP8(rot) → RotG4` 変換時に RHT-256 回転をやり直す必要がなくなる。
2. **先頭 Sink-16 の仕様統一**:
   - `FP8` Hot ページであっても先頭 1 Page（16 トークン）は現行 `ROTG4` と同一仕様の **FP16 Sink-16 スロット**（`k_sink_pool` / `v_sink_pool` / `d_page_sink_id`）を保持する。
3. **弾性ウォーターマーク構成（`page_tokens=16` 換算）**:
   - 現リクエストで生成中のページ（既存の生成用ページ／Ring）はキャッシュ上限カウントから除外する。
   - Prefix Cache 用の Hot FP8 領域は **定常上限（Soft）= 8,192 Page（131,072 tok）**、**弾性上限（Hard）= 12,288 Page（196,608 tok）** とし、Cold 領域は **`(全体 - 8,192)` Page** を PinnedHostRAM に配置する（`page_tokens=4` 想定時の 32,768 / 49,152 Page に対して 1/4 換算）。
4. **降格対象の厳格限定（完了済み Prefix Cache のみ）**:
   - Hot → Cold 降格の対象は **アクティブ参照が離れた完了済み Prefix Cache ページ（`seq_refs == 0 && cache_refs > 0`）のみ** とする。実行中リクエストの `block_table` をバックグラウンドで書き換える並行競合を構造上排除する。
5. **SDMA 送出＋CPU 並列量子化＋2 段スピル（Host FP8 ランディング帯）**:
   - 変換は GPU-MCU 本体ではなく、**SDMA 非同期 D2H ＋ CPU バックグラウンドスレッド（AVX2 / AVX-512）** で実行する。
   - 弾性上限（12,288 Page）超過時は、CPU 量子化完了を待たず PinnedHostRAM 上の **FP8(rot) Landing 領域** へ即時スピルして VRAM Hot ページを即解放し、後から CPU が Host RAM 内で `FP8(rot) → RotG4` へインメモリ圧縮する。
6. **Cold 再参照は再展開せず `RotG4FarLruDeviceView` で VRAM 配置**:
   - 一度 `RotG4` 化したページを `FP8` へ再展開は行わない。Cold ページの再参照時は既存の **`RotG4FarLruDeviceView`** により、QSA が選択した 4-token ブロックのみを `RotG4` のまま VRAM キャッシュへオンデマンド配置する。

### 1.3 不採用とした代替案の根拠

- **常駐 FSM からの HSACO インダイレクト関数呼出＋スタック退避（不採用）**:
  - RDNA4（`gfx1201`）の VGPR 割り当てはカーネル起動時に静的固定される。AMDGPU LLVM ABI ではインダイレクト呼び出し（`s_swappc_b64`）を含めると呼び出し規約上 VGPR が膨らみ、かつ `uses_dynamic_stack=true` / `private_segment_fixed_size > 0` が強制される。
  - これは `tools/check_kernel_spills.py` および `scripts/check_mcu_hsaco_static_safety.py` が強制する `vgpr_spill == 0 / sgpr_spill == 0 / private == 0 / dynamic_stack == false` 契約に抵触し、共有 WGP 0 の常駐収容数も悪化させる。
  - また GPU-MCU 自律ループ中はホスト CPU コアがほぼアイドル状態にあるため、RHT-256 回転済みの軽量な 4-bit パック処理は SDMA＋CPU 側へ逃がす方が GPU 計算・VRAM 帯域への干渉を完全にゼロにできる。

---

## 2. アーキテクチャ全体像

```mermaid
flowchart TD
    Active["Active Generation (VRAM Hot FP8 rot / 生成中枠・降格対象外)"]
    Sink["Sink-16 Pool (VRAM FP16 rot / 先頭 16 tok 保護)"]
    Hot["Hot Prefix Cache (VRAM FP8 rot / Soft: 8192, Pre-Spill: 11264, Hard: 12288 Page)"]
    SDMA["SDMA Async D2H Copy Stream"]
    Landing["Host FP8 rot Landing Pool (PinnedHostRAM / Staging 兼 即時スピル先)"]
    CPU["CPU Worker Pool (AVX2 / AVX-512 RotG4 量子化器・回転不要)"]
    Cold["Cold Pool (PinnedHostRAM RotG4 / 全体 - 8192 Page)"]
    FarLRU["Existing RotG4FarLruDeviceView (VRAM 4-tok ブロック LRU)"]
    Attn["Hybrid QSA Attention (RHT-256 単一ループ / phys 比較 1 命令分岐)"]

    Active -->|"リクエスト完了 / seq_refs == 0"| Hot
    Hot -->|"Hot > Soft (8192) 超過分"| SDMA
    SDMA -->|"FP8(rot) + scale D2H"| Landing
    Landing -->|"CPU インメモリ量子化"| CPU
    CPU -->|"RotG4 書込 + epoch 更新"| Cold
    Cold -->|"QSA 選択ブロックのみオンデマンド H2D"| FarLRU

    Sink --> Attn
    Active --> Attn
    Hot --> Attn
    FarLRU --> Attn
    Cold -->|"Far-LRU ミス時の直接参照"| Attn
```

### 2.1 データプレーンと制御プレーンの分離

- **データプレーン（GPU カーネル）**:
  - `phys < vram_num_pages` か `phys >= vram_num_pages` かの **1 命令比較** のみで Hot（VRAM `FP8(rot)`）と Cold（PinnedHostRAM `RotG4`）を判別する。別メタデータ配列に対する追加 VRAM リードは発生させない。
  - `LANDING_FP8` 状態のページは、実行開始前にホスト側で Cold へ確定（または Hot 復帰）させるため、GPU カーネルは 2 階層（＋Sink-16・Far-LRU）のみを扱えばよい。
- **制御プレーン（ホスト側 `PagedKVPool` / `PrefixCache` / `HybridDemotionController`）**:
  - ページのライフサイクル状態・水位監視・SDMA 投入・CPU 量子化・Prefix Cache の参照差し替え（`page_migrator_`）をすべてホスト側で一元管理し、CPU と GPU-MCU の二重所有を防止する。

---

## 3. メモリレイアウト・容量予算・ページ ID 空間

### 3.1 新規 DType 定義（`include/shelf/kernels/kv_types.h`）

```cpp
enum class KVCacheDType : uint8_t {
    BF16 = 0,
    FP8_E4M3 = 1,
    ROTG4 = 2,
    HYBRID = 3,
};
```

- CLI / 設定パース:
  - `hybrid` → `KVCacheDType::HYBRID`、`RotG4KVCacheFormat{k_bits=4, v_bits=4, sink_tokens=16}`
  - `hybrid:k4v4` / `hybrid:k5v4` → Cold 側フォーマットのみ指定可能（`sink_tokens` は仕様統一のため `16` を既定・必須推奨、`s0` の扱いは検証用オプションに限定）
- 制約:
  - `head_dim == 256` 必須（RHT-256 および RotG4 と同一制約）。
  - `host_pages > 0`（ティアリング有効）を前提とする。`host_pages == 0` 指定時は `Status::invalid_argument` または `FP8_E4M3` 相当へ落とさず明示エラーとする（挙動の透明性を優先）。

### 3.2 容量見積もり（`Qwen4-35B-A3B`・`page_tokens=16` 基準）

前提ジオメトリ: `num_attention_layers = 10`（QSA 層）、`kv_heads = 2`（TP=1）、`head_dim = 256`、`page_tokens = 16`。

| 単位 | Hot FP8(rot)（VRAM） | Cold RotG4 `k4v4`（Host） | Cold RotG4 `k5v4`（Host） |
|---|---:|---:|---:|
| **1 token（全 10 層 K+V）** | `10,400 B` (10.16 KiB) | `5,440 B` (5.31 KiB) | `6,080 B` (5.94 KiB) |
| **1 Page（16 tok）** | `166,400 B` (162.5 KiB) | `87,040 B` (85.0 KiB) | `97,280 B` (95.0 KiB) |
| **Soft 上限: 8,192 Page (131K tok)** | **1.27 GiB** | — | — |
| **Pre-Spill 閾値: 11,264 Page (180K tok)** | **1.75 GiB** | — | — |
| **Hard 上限: 12,288 Page (196K tok)** | **1.90 GiB** | — | — |
| **Landing 領域: 4,096 Page (65K tok, 既定例)** | — | 650 MiB（FP8 形式・Host） | 650 MiB（FP8 形式・Host） |
| **Cold 例: 65,536 Page (1.05M tok)** | — | **5.31 GiB**（Host） | **5.94 GiB**（Host） |
| **Far-LRU（VRAM L2 キャッシュ）** | 最大 **256 MiB**（既定 Auto 上限） | — | — |

計算式:
- Hot FP8 1 Page バイト数:
  $$\text{hot\_page\_bytes} = 2 \cdot L \cdot P_t \cdot H_{kv} \cdot (D \cdot 1 + 4)$$
- Cold RotG4 1 Page バイト数:
  $$\text{cold\_page\_bytes} = L \cdot P_t \cdot H_{kv} \cdot (\text{k\_slot\_bytes} + \text{v\_slot\_bytes})$$
  （`k4v4`: `136 + 136 = 272 B`、`k5v4`: `168 + 136 = 304 B`）
- 物理 VRAM プール事前確保ページ数:
  $$\text{vram\_num\_pages} = \text{hard\_hot\_cache\_pages} + \text{active\_generation\_reserve\_pages}$$
  （`GpuArena` の連続事前割り当て原則に従い、実行中の動的 VRAM 再確保は一切行わない）

### 3.3 物理ページ ID 空間とテンソルレイアウト

物理ページ ID `phys ∈ [0, num_pages)` を以下のように 2 分割する（既存 `ROTG4` ティアリングと完全互換）。

| ID 範囲 | 配置 | 添字変換 | 格納形式 |
|---|---|---|---|
| `0 ≤ phys < vram_num_pages` | VRAM（`GpuArena`） | `local = phys` | `k_pool` / `v_pool` (`fp8e4m3_storage_t`) ＋ `k_scale_pool` / `v_scale_pool` (`float`) |
| `vram_num_pages ≤ phys < num_pages` | PinnedHostRAM（Mapped） | `local = phys - vram_num_pages` | `k_host_pool` / `v_host_pool` (`uint8_t`, RotG4 136B/168B スロット) |

#### 各プールのメモリレイアウト（層優先・連続レイアウト）

1. **VRAM Hot FP8 プール**:
   - `k_pool_`, `v_pool_`: `[L, vram_num_pages, page_tokens, kv_heads, 256]`（`fp8e4m3_storage_t`, 1B/要素）
   - `k_scale_pool_`, `v_scale_pool_`: `[L, vram_num_pages, page_tokens, kv_heads]`（`float`, 4B/ベクトル）
   - ベクトル添字:
     `si = ((layer * vram_num_pages + phys) * page_tokens + tok_in_page) * kv_heads + kv_head`
2. **VRAM Sink-16 プール（既存 `ROTG4` と同一）**:
   - `k_sink_pool_`, `v_sink_pool_`: `[L, sink_slots, sink_slot_tokens, kv_heads, 256]`（`uint16_t`, FP16 回転済）
   - `d_page_sink_id_`: `[num_pages]`（`uint32_t`、未割当時は `kInvalidSinkSlot = 0xFFFFFFFFu`）
3. **PinnedHostRAM Cold RotG4 プール（既存 `ROTG4` と同一）**:
   - `k_host_buf_` / `k_host_dev_`: `[L, host_num_pages, page_tokens, kv_heads, k_slot_bytes]`（`hipHostMallocMapped | hipHostMallocPortable`）
   - `v_host_buf_` / `v_host_dev_`: `[L, host_num_pages, page_tokens, kv_heads, v_slot_bytes]`
   - `d_host_page_epoch_`: `[host_num_pages]`（`uint32_t`、Far-LRU タグ世代検証用）
4. **VRAM Far-LRU キャッシュ（既存 `ROTG4` と同一）**:
   - `RotG4FarLruDeviceView`（8-way セットアソシアティブ、4-token ブロック粒度、`k_blk_bytes = 4 * kv_heads * k_slot_bytes`）
5. **PinnedHostRAM FP8(rot) Landing プール（新規・ホスト管理）**:
   - `landing_slots` 個の連続スロット（既定例: `4,096` スロット、設定可能）。
   - 1 スロットは **ページ単位で全層連続パッキング** した固定サイズバッファ:
     `slot_bytes = align_up(L * (k_fp8_page_bytes + v_fp8_page_bytes + 2 * scale_page_bytes), 256)`
   - ページ単位連続配置にすることで、CPU 側エンコーダが 1 ページ分の全層をキャッシュフレンドリーに逐次走査でき、かつ SDMA 転送も `ColdPageCodec` 方式のバッチパックと親和性が高い。

### 3.4 デバイスビュー構造体案（`include/shelf/inference/state/paged_kv_pool.h`）

既存の `PagedKVPoolRotG4View` と `PagedKVPoolFP8View` を統合した軽量 POD ビュー `PagedKVPoolHybridView` を追加する（`Qwen4_35bMegakernelArgs` への展開を簡潔にするため）。

```cpp
struct PagedKVPoolHybridView {
    fp8e4m3_storage_t* k_hot_pool = nullptr;
    fp8e4m3_storage_t* v_hot_pool = nullptr;
    float* k_hot_scale_pool = nullptr;
    float* v_hot_scale_pool = nullptr;

    uint8_t* k_cold_host_pool = nullptr;
    uint8_t* v_cold_host_pool = nullptr;
    const uint32_t* host_page_epoch = nullptr;

    uint16_t* k_sink_pool = nullptr;
    uint16_t* v_sink_pool = nullptr;
    const uint32_t* page_sink_ids = nullptr;

    uint32_t page_tokens = 0;
    uint32_t num_pages = 0;
    uint32_t vram_num_pages = 0;
    uint32_t host_num_pages = 0;
    uint32_t num_attention_layers = 0;
    uint32_t kv_heads = 0;
    uint32_t head_dim = 0;

    uint32_t k_cold_slot_bytes = 0;
    uint32_t v_cold_slot_bytes = 0;
    uint32_t sink_slots = 0;
    uint32_t sink_slot_tokens = 0;

    RotG4KVCacheFormat rotg4_format{};
    RotG4FarLruDeviceView far_lru{};
};
```

---

## 4. ページ状態機械・水位制御・並行安全契約

### 4.1 ページ状態遷移

```mermaid
stateDiagram-v2
    [*] --> FREE_HOT
    FREE_HOT --> ACTIVE_SEQ : "allocate() (生成中・Prefill)"
    ACTIVE_SEQ --> FREE_HOT : "リクエスト終了 (cache_refs == 0)"
    ACTIVE_SEQ --> HOT_CACHED : "Prefix 登録完了 & seq_refs == 0"
    HOT_CACHED --> ACTIVE_SEQ : "Prefix ヒット (seq_refs > 0)"
    HOT_CACHED --> PRE_SPILLED : "SDMA D2H 完了 (Landing へ複製済)"
    PRE_SPILLED --> ACTIVE_SEQ : "Prefix ヒット (Landing 側キャンセル)"
    PRE_SPILLED --> COLD_ROTG4 : "CPU 量子化完了 -> 参照差し替え & VRAM 解放"
    PRE_SPILLED --> LANDING_FP8 : "Hard 上限 (12288) 到達 -> VRAM 即解放"
    LANDING_FP8 --> COLD_ROTG4 : "CPU 量子化完了 (通常 or Priority Boost)"
    LANDING_FP8 --> HOT_CACHED : "ヒット時 VRAM 空きあり -> H2D 復帰 (任意)"
    COLD_ROTG4 --> COLD_ACTIVE : "Prefix ヒット (seq_refs > 0, Host 参照)"
    COLD_ACTIVE --> COLD_ROTG4 : "リクエスト終了 (seq_refs == 0)"
    COLD_ROTG4 --> FREE_COLD : "LRU Eviction (cache_refs == 0)"
    FREE_COLD --> [*]
```

### 4.2 降格適格条件と Sink-16 ページの扱い

降格対象ページは既存 `PagedKVPool::demote_cached_vram_pages`（`src/shelf/inference/state/paged_kv_pool.cpp`）の契約を踏襲し、以下をすべて満たすページに限定する。

1. `phys < vram_num_pages`（VRAM Hot 領域に存在）
2. `seq_refs_[phys] == 0`（どのアクティブ実行中リクエストからも参照されていない）
3. `cache_refs_[phys] > 0`（Prefix Cache に保持されている）
4. `page_sink_slot(phys) == kInvalidSinkSlot`（先頭 Sink-16 保護ページではない）

**Sink-16 ページの扱い**:
- 先頭 1 Page（`pos < 16`）は FP16 `k_sink_pool` / `v_sink_pool` スロットを保有する。
- **第一段階（推奨・安全）**: 現行 `PagedKVPool` / `ColdPageCodec` の契約通り、`page_sink_slot(pg) != kInvalidSinkSlot` のページは降格対象外とし、VRAM に常駐させる（Prefix エントリ 1 本あたり 1 Page = 162.5 KiB のみ。1,000 本の独立システムプロンプトでも 160 MiB 未満であり、Radix Tree 共有下ではさらに極小）。
- **将来拡張（必要時のみ）**: 独立 Prefix が数千本を超える運用で Sink ページの VRAM 占有が問題になった場合のみ、Cold 側ページ ID へ `d_page_sink_id[cold_phys] = sid` を移譲して先頭ページ本体も降格可能にする。

### 4.3 3 水位（Soft / Pre-Spill / Hard）による 2 段スピル制御

Prefix Cache 内の Hot ページ数 `N_hot_cached`（`HOT_CACHED` ＋ `PRE_SPILLED` の合計、アクティブ生成中ページと Sink 固定ページを除く）を監視する。

| 水位 | 既定値（`page_tokens=16`） | 動作 |
|---|---:|---|
| **Soft Watermark (`W_soft`)** | `8,192 Page` | `N_hot_cached > W_soft` のとき、超過数 `N_hot_cached - W_soft` を LRU 順（最古の完了済み Prefix ページから）に **通常降格キュー** へ投入する。SDMA D2H → Landing → CPU 量子化 → Cold 確定後に初めて VRAM Hot を解放する（変換中も Hot ヒット継続）。 |
| **Pre-Spill Watermark (`W_prespill`)** | `11,264 Page`（Hard の約 91.7%） | `N_hot_cached >= W_prespill` に達したら、CPU 量子化を待たずに SDMA 専用ストリームで先行 D2H を走らせ、`PRE_SPILLED` 状態のページ在庫を常に数百〜千 Page 分確保しておく。 |
| **Hard Watermark (`W_hard`)** | `12,288 Page` | `N_hot_cached >= W_hard` に達した瞬間、`PRE_SPILLED`（D2H 完了済）ページから順に **転送待ち 0 µs で VRAM Hot を即座に解放** し、ページ状態を `LANDING_FP8` へ遷移させる。`PRE_SPILLED` 在庫が切れた場合のみ、直近の SDMA バッチ完了イベント（`hipEventSynchronize`）を待って即解放する。 |

#### `LANDING_FP8` ページへの Prefix Cache ヒット時プロトコル

`PrefixCache::restore()` / `try_restore()` が参照するページ列に `LANDING_FP8` 状態のページが含まれていた場合：

1. **Priority Boost（既定）**:
   - 該当する `LANDING_FP8` ページ ID 群を CPU ワーカースレッドの **最優先キュー（High-Priority Queue）** 先頭へ押し上げる。
   - 並列 CPU スレッドが該当ページのみ最優先で `FP8(rot) → RotG4` 圧縮して Cold プールへ確定させ、`page_migrator_` で参照を `cold_page` へ差し替える。
   - 仮に 100 Page（1,600 tok）が `LANDING_FP8` であっても、マルチスレッド CPU（後述見積もり: 10〜30 µs/Page）なら **約 1〜3 ms** で確定し、そのまま通常 Cold ページとして Prefill/Decode を開始できる。
2. **VRAM 空き時の直接 Hot 復帰（最適化オプション）**:
   - ヒット時点で `N_hot_cached < W_soft` に戻っている場合は、量子化せずに Landing から VRAM Hot へ H2D 復帰する経路も許容する。
3. **Landing 領域自体が満杯になった場合の安全弁**:
   - 連続バーストが Landing 容量（例: 4,096 Page = 65K tok）すら超える極端な状況では、
     1. まず CPU ワーカーの現在バッチ完了を短時間待機して Landing スロット回収を試みる。
     2. なお不足する場合は、最古の `LANDING_FP8` / `HOT_CACHED` エントリ（`seq_refs == 0`）を Prefix Cache の LRU ポリシーで破棄して空きを作り、推論のデッドロックや OOM を絶対に起こさない（Fail-Safe）。

### 4.4 並行安全とホスト・GPU 同期契約

1. **SDMA 読み出し前のストリーム順序保証**:
   - ページが `ACTIVE_SEQ → HOT_CACHED` へ遷移する際、そのページへの最終 KV 書き込みを行った Compute ストリーム上で `hipEvent_t write_done_event` を記録しておく。
   - SDMA コピーストリームは `hipStreamWaitEvent(copy_stream, write_done_event, 0)` を挟んでから D2H を開始するため、書き込み未完了のページを読む競合が一切起きない。
2. **Prefix ヒットとの競合排除**:
   - ホスト側のページ状態テーブルおよび `PrefixCache` の遷移は `std::mutex`（制御プレーン専用・推論ホットパス外）で保護する。
   - `PRE_SPILLED` 状態のページに Prefix ヒットが来た場合：
     - `seq_refs` をインクリメントして `ACTIVE_SEQ` へ戻し、CPU 量子化ジョブ側には `cancelled = true` フラグを立てる。
     - CPU ワーカーはジョブ完了時に `cancelled` を確認し、キャンセル済みなら Cold スロットと Landing スロットを単に返却して何もしない。
3. **Cold ページ再利用時の Far-LRU タグ無効化（必須）**:
   - CPU エンコーダが Cold プール内の再利用ページ `cold_phys` へ RotG4 データを書き終えたら、参照公開前に必ず既存の `PagedKVPool::mark_host_page_written(cold_phys)`（`host_page_epoch_` インクリメント）を呼ぶ。
   - 次の GPU 実行前に既存の `PagedKVPool::sync_host_page_epochs(compute_stream)` が `d_host_page_epoch_` を更新するため、旧コンテンツの `RotG4FarLruDeviceView` キャッシュラインが誤ヒットするリスクを完全に防ぐ。
4. **明示的シャットダウンと決定論的解放順序**:
   - `HybridDemotionController::shutdown()` は以下の決定的順序でリソースを解放する（途中エラー時も残りを解放）：
     1. 新規ジョブ受付停止・キュー全キャンセル・CPU ワーカースレッド群の `join()`。
     2. SDMA コピーストリームの同期（`hipStreamSynchronize`）とイベント・ストリーム破棄。
     3. GPU パック用 staging バッファ解放。
     4. PinnedHostRAM Landing バッファ解放（`hipHostFree`）。
   - `PagedKVPool` / `GpuArena` の解放より必ず先に `HybridDemotionController::shutdown()` を完了させる。デストラクタは最終フォールバックとする。

---

## 5. GPU カーネル詳細設計

### 5.1 KV 書込パス（`kv_append_hybrid` および `mcu_qsa_batch.h`）

`KVCacheDType::HYBRID` における書き込み先は常に **VRAM Hot 領域（`phys < vram_num_pages`）** である（生成中ページはすべて Hot 割当）。

各 `(row, kv_head)` の 256 次元ベクトル（K と V の 2 ワープ＝64 スレッド、または QSA 融合カーネル内の 1 ワープ＝32 スレッド、各レーン 8 要素）に対する処理：

1. **入力ロード・クランプ・符号反転**:
   - `kv_append_rotg4.hip` と完全同一の `sign_of(lane * 8u + j, salt)` を適用（K は `kSaltKQ = 11u`、V は `kSaltVO = 29u`、NaN/Inf は `0.0f`、範囲は `[-65504, 65504]`）。
2. **RHT-256 変換**:
   - `wht32_warp(x, lane)` を実行し、`x[j]` を `[-65504, 65504]` へクランプ。
3. **Sink-16 保護書込（`pos < 16` のとき、`ROTG4` と 100% 同一）**:
   - `sid = page_sink_ids[page]` が有効（`sid < sink_slots`）かつ `tok_in_page < sink_slot_tokens` なら、`__float2half(x[j])` を `k_sink_pool` / `v_sink_pool` へ 16 バイト（`uint16_t[8]`）書込。
4. **FP8 E4M3 量子化・書込（Hot VRAM プール）**:
   - ワープ内全 256 要素の最大絶対値 `amax = warp_reduce_max(max_j |x[j]|)` を算出。
   - `scale = fmaxf(amax / 448.0f, 1e-12f)`（`amax == 0` のときは `scale = 1.0f`）、`inv_scale = (amax > 0.0f) ? (1.0f / scale) : 0.0f`。
   - 各要素を `__hip_cvt_float_to_fp8(fminf(fmaxf(x[j] * inv_scale, -448.0f), 448.0f), __HIP_SATFINITE, __HIP_E4M3)` で 1 バイト FP8 へ変換し、`uint2`（8 バイト）で `k_hot_pool` / `v_hot_pool` へ結合書込。
   - `lane == 0` が `k_hot_scale_pool[si]` / `v_hot_scale_pool[si]` へ `scale` を書込。

### 5.2 Hybrid QSA Attention 読込パス

対象カーネル：
- MCU Verify / Batch Decode / Batch MTP：`src/shelf/kernels/fused/qwen4_35b/detail/mcu_qsa_batch.h` および `detail/common_device.h`（`rotg4_scalar_attn_cta` / `rotg4_wmma_attn_cta` の `kHybrid` テンプレート特殊化）
- 非 MCU Prefill / Decode / Verify：`paged_prefill.hip` / `paged_decode.hip` / `paged_verify.hip` / `qsa_sparse.hip`

#### 統一 Attention アルゴリズム（`kKvDType == KVCacheDType::HYBRID`）

1. **Q の前処理（既存 `ROTG4` と 100% 同一）**:
   - Q ベクトルに `sign_of(..., kSaltKQ)` ＋ `wht32_warp(q_reg, lane)` ＋ `* attn_scale` を適用し、`q_src`（レジスタまたは LDS）に 1 系統だけ保持する。
2. **Far-LRU 前処理（既存 `ROTG4` と 100% 同一）**:
   - `rotg4_far_lru_run_batch` をそのまま実行する。
   - `rotg4_far_lru_run_batch` は元々 `phys >= vram_num_pages` のブロックのみを対象として `slot_map` を埋めるため、**Hot FP8 ページ（`phys < vram_num_pages`）は自動的に `lru_slot = -1` となり素通りする**。
3. **トークン単位の読込・内積・V 累積（1 本のオンライン Softmax ループ）**:
   各選択ブロック内のトークン `kpos` に対し、以下 4 経路の優先順で分岐する：

   | 優先順 | 判定条件 | 読込元 | 復号処理 |
   |---:|---|---|---|
   | **1** | `use_sink`（`kpos < 16` かつ `sid < sink_slots`） | VRAM `k_sink_pool` / `v_sink_pool` | FP16 そのまま（既存 `ROTG4` と完全同一） |
   | **2** | `lru_slot >= 0` | VRAM `far_lru.k_cache` / `v_cache` | RotG4 4-bit 復号（既存 `ROTG4` と完全同一） |
   | **3** | `phys < vram_num_pages` | VRAM `k_hot_pool` / `v_hot_pool` ＋ `scale` | `uint2` ロード → `__builtin_amdgcn_cvt_pk_f32_fp8` × 4 → `dot *= k_scale` / `pv = p * v_scale` |
   | **4** | `phys >= vram_num_pages` | Host `k_cold_host_pool` / `v_cold_host_pool` | RotG4 4-bit 復号（既存 `ROTG4` と完全同一） |

   ※Hot ページと Cold ページは **ページ単位（16 トークン単位）かつ QSA ブロック単位（4 トークン単位）で揃う** ため、同一ブロック内（`c = 0..3`）の 32 レーンは 100% 均一分岐（ワープダイバージェンスなし）で実行される。
4. **出力の後処理（既存 `ROTG4` と 100% 同一）**:
   - 全 Split-K パーシャルをマージした最終出力に対し、`wht32_warp(o, lane)` ＋ `sign_of(..., kSaltVO)` の逆 RHT-256 を 1 回だけ適用する。

#### `Qwen4_35bMegakernelArgs` と MCU バリアントへの組み込み

- 現行 `mcu_qsa_batch.h` の `FP8_E4M3` 経路では `args.k_rotg4_host_pool_mut` を `k_scale_pool` ポインタとして流用している（`src/shelf/kernels/fused/qwen4_35b/detail/mcu_qsa_batch.h:908-909`）。
- `HYBRID` では `k_cold_host_pool` と `k_hot_scale_pool` の両方が必要なため、`Qwen4_35bMegakernelArgs` に専用の `float* k_fp8_scale_pool` / `float* v_fp8_scale_pool` フィールドを明示追加する（構造体サイズ・kernarg スロット上限 `[0, 384)` 内に収まることを `static_assert` で検証する）。
- **MCU HSACO バリアント追加**:
  - `mcu_verify_megakernel.hip` に `KVCacheDType::HYBRID` インスタンス（`co_verify_hybrid`）を追加。
  - `mcu_batch_decode_megakernel.hip` / `mcu_batch_decode_m16_megakernel.hip` にも同様に `HYBRID` バリアントを追加。
  - **常駐 FSM 本体（`micro_fsm.hip`）の命令セット・制御ロジック・VGPR/LDS 消費は一切変更しない**（`h_vars` 配列へのバリアント登録のみ、最大 36 バリアント上限に十分余裕あり）。
  - すべての新規・変更 HSACO は `tools/check_kernel_spills.py` と `scripts/check_mcu_hsaco_static_safety.py` で `spill=0`・共有 WGP 収容性を機械検証する。

---

## 6. SDMA 送出 ＋ CPU 並列 RotG4 エンコーダ詳細設計

### 6.1 SDMA 転送方式（GPU パック vs 層別直接 D2H）

`PagedKVPool` の VRAM バッファは `[L, vram_num_pages, ...]` の層優先レイアウトのため、1 Page のデータは 10 層 × 4 バッファ（`k_hot`, `v_hot`, `k_scale`, `v_scale`）＝40 箇所に分散している。

- **方式 1（層別直接 `hipMemcpyAsync`）**: 1 Page あたり 40 回の微小コピー（`k_scale` は 128 B/層）になり、コピー起動オーバーヘッドが支配的になる。
- **方式 2（推奨・既存 `ColdPageCodec` 方式のバッチパック＋単発 SDMA D2H）**:
  - 既存の `cold_page_transfer_kernel<true>`（`src/shelf/inference/state/cold_page_codec.hip`）を `HYBRID` Hot プールに対応させ、1 バッチ（例: `B = 16〜64 Page` = `2.6〜10.4 MiB`）を VRAM 上の小さなダブルバッファ Staging（10〜20 MiB）へ連続パックする。
  - パックカーネルは `grid = (B, 10)` の小グリッド（実測負荷極小）または計算の合間に投入し、直後に **単発のバルク `hipMemcpyAsync(..., hipMemcpyDeviceToHost, copy_stream)`** で PinnedHostRAM の Landing 領域へ SDMA 転送する。
  - 1 回の SDMA 転送で 2.6〜10.4 MiB を連続転送できるため、PCIe Gen4 x16 のピーク帯域近く（仮説: ~20 GB/s、1 Page あたり ~8 µs）を引き出せる。
  - なお、バッチサイズ `B` は Decode 中の帯域干渉を抑えるため、**通常弾性帯では小バッチ（例: `B = 8〜16 Page`）**、**高水位（Pre-Spill / Hard）やアイドル時は大バッチ（例: `B = 64 Page`）** に切り替える。

### 6.2 CPU 側 `FP8(rot) → RotG4` エンコーダ仕様

GPU 側実装（`include/shelf/kernels/fused/detail/rotg4_common.h`・`include/shelf/kernels/fused/detail/rotg4_encode.h`）と **フォーマットおよび数式を完全一致** させる。

#### 入力と出力（1 ベクトルあたり）
- **入力**: `fp8_vec[256]`（`uint8_t[256]`, RHT-256 回転済み FP8 E4M3）＋ `float fp8_scale`
- **出力**:
  - `k4v4`（4-bit）: **136 バイト**（`[0..127]` 4-bit パック 256 要素、`[128..135]` 8-byte ヘッダ）
  - `k5v4` の K（5-bit）: **168 バイト**（`[0..127]` 下位 4-bit、`[128..159]` 8 × 32-bit MSB プレーン、`[160..167]` 8-byte ヘッダ）

#### エンコード手順（1 ベクトル＝8 グループ × 32 要素）

1. **FP8 E4M3 → FP32 復号（RHT-256 回転なし）**:
   - 256 エントリの事前計算済み `constexpr float kFp8E4m3Lut[256]`（1 KiB、L1 キャッシュ常駐）で復号し、`x[i] = kFp8E4m3Lut[fp8_vec[i]] * fp8_scale` を得る（`[-65504, 65504]` クランプ）。
2. **グループ統計量（`g = 0..7`, 各 32 要素 `x[g*32 .. g*32+31]`）**:
   - `rms_g = sqrt(sum(x^2) / 32.0f + 1e-12f)`、`amax_g = max(|x|)`。
3. **モード 0: Gauss4（`kBits == 4` / `kBits == 5` 共通）**:
   - 候補係数 `kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f}` に対し、`s0 = c * rms_g` で `nearest_g4`（5-bit 時は `nearest_g5`）の量子化値 `q` を求め、`xc = sum(x * q)`, `cc = sum(q * q)` から最適スケール `s1 = xc / cc`・スコア `xc^2 / cc` 最大の `best_s0[g]` を選択。
   - 全 8 グループ最大 `s_vec0 = max_g best_s0[g]` を FP16 丸めした `h_vec0`（`s_vec0_q`）を算出し、各グループの 6-bit 比率 `rg0[g] = clamp(lrintf(63.0f * best_s0[g] / s_vec0_q), 0, 63)` を決定。
   - 量子化スケール `s_qg0 = s_vec0_q * (rg0[g] / 63.0f)` で最終コード `c0[0..255]` と二乗誤差総和 `e0 = sum((x - s_qg0 * kG4F32[c0])^2)` を算出。
4. **モード 1: MidRise16（`kBits == 4` のみ）**:
   - 候補係数 `kMidCands[2] = {0.92f, 1.02f}`、`kMidRiseMaxF32 = 15.0f / 5.5f` に対し、`sm0 = c * (amax_g / kMidRiseMaxF32)`、`odd = 2 * code - 15` で `best_s1[g]` を選択。
   - `s_vec1` → FP16 丸め `h_vec1`、`rg1[g]`、`s_qg1` を同様に算出し、最終コード `c1[0..255]` と二乗誤差総和 `e1 = sum((x - s_qg1 * (odd / 5.5f))^2)` を算出。
5. **2-Mode 選択とパッキング**:
   - `kBits == 4` では `use_midrise = (e1 < e0)` で `final_mode ∈ {0, 1}` を選択（`kBits == 5` は常に `final_mode = 0`）。
   - 8 要素ずつ 32-bit ワードへパック（`packed4 |= (c[j] & 0xFu) << (j * 4u)`、`lane = 0..31` 順のレイアウトは `slot_ptr[dim >> 1]` の下位／上位ニブルと完全一致）。
   - 8-byte ヘッダを小エンディアンで末尾 8 バイトへ格納:
     - `bits[0..14]`: `final_h16 & 0x7FFFu`（正の FP16 `s_vec`）
     - `bit[15]`: `final_mode & 1u`
     - `bits[16..63]`: `sum_{g=0..7} ((uint64_t)(rg[g] & 0x3F) << (16 + g * 6))`

#### CPU 最適化方針とスループット見積もり（仮説）
- 1 Page = `10 層 × 16 tok × 2 head × (K+V) = 640 ベクトル`（163,840 要素）。
- 各ベクトル・各グループ（32 要素）は完全に独立しているため、**SIMD（AVX2: 8 float 並列 / AVX-512: 16 float 並列）** で 32 要素を 2〜4 レジスタに収めたまま `nearest_g4` の 7 閾値比較・`xc`/`cc` 積和・`mse` 計算を分岐なしで展開できる。
- 見積もり（仮説）: 1 コアあたり ~50〜100 µs/Page、専用バックグラウンドワーカー 4 スレッドで **~15〜30 µs/Page（毎秒 33,000〜66,000 Page ≒ 53万〜105万トークン/秒）**。

### 6.3 ワーカースレッド構成と優先度キュー

- **スレッド数**: 既定 `min(4, max(1, hardware_concurrency / 4))`（環境変数 `SHELF_KV_HYBRID_CPU_THREADS` で上書き可能）。推論スレッドと競合しないよう控えめな既定値とする。
- **2 段階キュー**:
  - `high_prio_queue`: `LANDING_FP8` ヒット時の Priority Boost ページ群（最優先で消化し、完了を `std::condition_variable` で呼び出し元へ即時通知）。
  - `normal_queue`: Soft / Pre-Spill 超過分の通常 FIFO 降格キュー。
- **Cold プール書き込み先**:
  - CPU ワーカーはジョブ取得時に割り当て済みの `cold_phys`（`local = cold_phys - vram_num_pages`）に対応する Mapped PinnedHostRAM（`k_host_buf_` / `v_host_buf_` のホスト仮想アドレス）へ直接 136B/168B スロットを書き込む（余分な Host→Host コピーなし）。
  - 書き込み完了後、メモリバリア（リリースストア）を経て完了キューへ `(hot_phys, landing_slot, cold_phys)` を返し、ホスト制御スレッドが `mark_host_page_written(cold_phys)`＋`page_migrator_` 差し替え＋`hot_phys`（未解放時）および `landing_slot` 解放を確定する。

---

## 7. 既存コンポーネントとの統合ポイント

| 対象ファイル（現行） | 変更内容 |
|---|---|
| `include/shelf/kernels/kv_types.h` | `KVCacheDType::HYBRID` 追加、`parse_hybrid_kv_cache_format` 追加 |
| `include/shelf/inference/state/paged_kv_pool.h`<br>`src/shelf/inference/state/paged_kv_pool.cpp` | `HYBRID` プール生成（VRAM FP8＋Scale＋Sink-16＋Far-LRU ＋ Host Mapped RotG4 ＋ `d_host_page_epoch`）、`PagedKVPoolHybridView`、`page_bytes()` 対応、非同期降格向け状態フック追加 |
| `include/shelf/runtime/memory_plan.h`<br>`src/shelf/runtime/memory_plan.cpp` | `HYBRID` 向けの VRAM（Hot FP8＋Sink＋Far-LRU）および Host（Cold RotG4＋Landing）予算計算、Soft/Hard 既定値（8,192 / 12,288 Page 相当）の計画 |
| `include/shelf/inference/state/hybrid_demotion_controller.h`（新規）<br>`src/shelf/inference/state/hybrid_demotion_controller.cpp`（新規）<br>`src/shelf/inference/state/rotg4_cpu_encoder.cpp`（新規） | 3 水位監視、Landing プール管理、SDMA 非同期パック・転送制御、CPU 並列 RotG4 エンコーダ、Priority Boost、決定的 `shutdown()` |
| `src/shelf/inference/state/cold_page_codec.hip` | `HYBRID` Hot プール（VRAM FP8＋Scale）からの連続ページパック経路対応 |
| `src/shelf/runtime/prefix_cache.cpp` / `prefix_cache.h` | `LANDING_FP8` 状態追跡、ヒット時の Priority Boost 解決、`page_migrator_` による Hot→Cold 透過差し替え |
| `src/shelf/kernels/fused/kv_append_hybrid.hip`（新規） | 非 MCU 経路向け RHT-256 回転＋Sink-16 FP16＋Hot FP8 書込カーネル |
| `src/shelf/kernels/fused/qwen4_35b/detail/mcu_qsa_batch.h`<br>`src/shelf/kernels/fused/qwen4_35b/detail/common_device.h` | `KVCacheDType::HYBRID` の KV 書込（回転 FP8＋Sink-16）および単一回転空間 Attention（Sink / Far-LRU / Hot FP8 / Cold RotG4）追加 |
| `src/shelf/kernels/fused/qwen4_35b/mcu_verify_megakernel.hip`<br>`mcu_batch_decode_megakernel.hip`<br>`mcu_batch_decode_m16_megakernel.hip` | `HYBRID` バリアント追加・HSACO 埋め込み（`cmake/gpu_mcu/substrate.cmake` 等） |
| `src/shelf/models/qwen4/model/megakernel_dispatch.hip`<br>`mcu_mtp_verify.hip` / `mcu_batch_decode.hip` / `mcu_batch_mtp.hip` | `HYBRID` 引数バインド（`k_fp8_scale_pool` / `v_fp8_scale_pool` 含む）とバリアント選択 |
| `src/shelf/kernels/optimized/attention/paged_prefill.hip`<br>`paged_decode.hip` / `paged_verify.hip` / `qsa_sparse.hip` | 非 MCU の Prefill / Decode / Verify 向け `HYBRID` Attention 対応 |
| CLI / サーバー設定（`shelf-compute`, `shelf-server`, `shelf-bench`） | `--kv-dtype hybrid` および水位・Landing 容量・CPU スレッド数オプション（環境変数含む）追加 |

---

## 8. 段階的実装ロードマップと検証・受入基準

`AGENTS.md` および `docs/developer/workflow.md` の検証原則（CPU 単体 → 1-GPU 正しさ・`spill=0` → 精度 KLD → 性能ベンチマーク）に従い、4 フェーズに分けて段階的に進める。

### Phase 1: 型・レイアウト・CPU エンコーダ基盤（CPU テスト完結）
- **実装**: `KVCacheDType::HYBRID`、`PagedKVPool` の Hybrid アロケーション、CPU `FP8(rot) → RotG4` エンコーダ（スカラー＋SIMD）。
- **受入基準**:
  - CPU 単体テストで、ランダム入力・外れ値・ゼロベクトル・エッジケース（`k4v4` / `k5v4`）に対する CPU エンコーダ出力が、GPU リファレンス実装（`encode_rotg4_warp`）と **ヘッダ・モード選択・量子化誤差において厳密一致（浮動小数点丸め境界を除く再現誤差 < 1e-6）** すること。
  - `PagedKVPool` のメモリ見積もり・境界値・オーバーフロー検査・`shutdown()` テストが全件 PASS すること。

### Phase 2: GPU カーネル（書込・Hybrid Attention・MCU HSACO）
- **実装**: `kv_append_hybrid`、`paged_prefill` / `paged_decode` / `qsa_sparse`、`mcu_qsa_batch.h` / `common_device.h`、MCU Verify / Batch Decode / Batch MTP の `HYBRID` HSACO。
- **受入基準**:
  - `tools/check_kernel_spills.py` および `scripts/check_mcu_hsaco_static_safety.py` で **全カーネル `vgpr_spill == 0`, `sgpr_spill == 0`, `private == 0`, `dynamic_stack == false`** かつ共有 WGP 0 の常駐収容数を維持すること。
  - 1-GPU 正しさテスト（全ページ Hot FP8(rot) / 全ページ Cold RotG4 / Hot・Cold 混在＋Sink-16＋Far-LRU）で、FP32 リファレンス Attention に対する最大誤差・コサイン類似度が既定基準内であること。
  - `Qwen4-35B-A3B` における KLD 評価（BF16 基準に対し、Hot FP8(rot) 単独・Hot/Cold 混在・全 Cold の各条件で `ROTG4` 以上・`FP8` 並みの品質を確認）。

### Phase 3: 非同期降格コントローラ（SDMA ＋ Landing 2 段スピル ＋ Prefix Cache 統合）
- **実装**: `HybridDemotionController`、3 水位制御、Priority Boost、`PrefixCache` 統合、`host_page_epoch` 同期。
- **受入基準**:
  - CPU 状態機械テスト（`ACTIVE ↔ HOT_CACHED ↔ PRE_SPILLED ↔ LANDING_FP8 ↔ COLD_ROTG4`、キャンセル競合、Landing 満杯時 Fail-Safe、シャットダウン決定性）が全件 PASS すること。
  - 1-GPU E2E ストレス結合テスト：
    - 8,192 Page 超過時のバックグラウンド自動降格と VRAM 解放確認。
    - 12,288 Page 超過バースト時の `LANDING_FP8` 即時スピル確認（推論停止なし）。
    - `LANDING_FP8` ページへの意図的キャッシュヒット（Priority Boost）での出力一致確認。
    - Cold ページ再利用後の `Far-LRU` 世代無効化（`d_host_page_epoch`）の正確性確認。

### Phase 4: 性能計測・既定ポリシー再評価・ドキュメント昇格
- **計測項目**（`docs/perf/methodology.md` 準拠、再現条件・VRAM・Host RAM・KLD を併記）:
  - 短文〜長文（1K〜128K tok）単体 `tok/s`（`bf16` / `fp8` / `rotg4` / `hybrid` 比較）。
  - マルチリクエスト連続サービング（Prefix Cache 超過バースト下での TTFT・P99 TPOT・Hot/Cold/Far-LRU ヒット率）。
  - CPU エンコーダ実測スループット（Page/s）およびバックグラウンド降格中の Decode `tok/s` 劣化幅（目標: 実質 0%）。
- **仕上げ**:
  - `docs/developer/default_policies.md` の既定値再評価チェックを実施。
  - 確定した contract を `docs/developer/` へ、実測性能値を `docs/perf/current.md` へ反映し、本ドキュメントへ採否結果と実測リンクを記録する。
