# Shelf ThinLib Gate 1 — Logit Processor・サンプリング補助・ガード群の独立ライブラリ化

上位方針: [Shelf_ThinLibrary_Architecture_Principles.md](Shelf_ThinLibrary_Architecture_Principles.md)

## 0. 実行前の前提と禁止事項

- [AGENTS.md](../../AGENTS.md)、[docs/developer/architecture.md](../developer/architecture.md)、[docs/developer/workflow.md](../developer/workflow.md) を確認し、`<repo>/.worktrees/` に専用 worktree を作成して作業する。
- コード内にコメントを書かない。
- 本 Gate の目的は、モデル計算と直交するロジット後処理（grammar bitmask・presence penalty・repetition / ループ防止フック・logit bias・`ja_langmix_guard`）を `ScheduledRequest` や `Executor` に依存しない薄いライブラリへ切り出し、`mistral5`・`hy4_flash`・共通 `runtime` から同一契約で利用できるようにすることである。
- 各モデルの GPU 高速経路（greedy fast path・GPU Gumbel-Max バッチカーネル等）を CPU 経由へ退化させない。

| 本 Gate で行う | 本 Gate で行わない |
|---|---|
| `ScheduledRequest` 非依存の純粋 Logit Processor API の抽出 | GPU サンプリングカーネルのアルゴリズム刷新 |
| `mistral5` の `SamplingContext::apply` を共通正本へ置換 | stdio JSONL サービングループ自体の統合（Gate 2） |
| `hy4_flash` から利用可能な境界の整備（対応範囲の明確化） | 新しいモデル固有の量子化・アーキテクチャ変更 |
| 既存の `presence_penalty`・`logit_bias`・`ja_langmix_guard` との正本一本化 | `shelf_spec_coupling` のサンプリング分布・RNG 契約の変更 |

---

## 1. 現状の棚卸し

| 機能 | 現在の実装箇所 | 問題点 |
|---|---|---|
| Presence penalty | [presence_penalty.h](../../include/shelf/runtime/presence_penalty.h) / [presence_penalty.cpp](../../src/shelf/runtime/presence_penalty.cpp) | `ScheduledRequest` と `device_batch_context.h` に依存し、`shelf_runtime` 全体に抱き合わせになっている |
| Mistral 5 のマスク＋ペナルティ | [backend.cpp](../../src/shelf/models/mistral5/backend.cpp) (`SamplingContext::apply`, `sample_logits_cpu`) | bitmask 適用と「確定履歴＋下書き和集合」の presence penalty を独自再実装。`logit_bias`・`ja_langmix_guard` 未接続 |
| Hy4-flash の扱い | [hy4_compute.cpp](../../src/apps/compute/hy4_compute.cpp) | `presence_penalty`・`grammar`・`ja_langmix_guard` をすべて明示拒否しており、共通処理を呼び出せない |
| 日本語言語混入ガード | [ja_langmix_guard.h](../../include/shelf/runtime/ja_langmix_guard.h) / [ja_langmix_guard.cpp](../../src/shelf/runtime/ja_langmix_guard.cpp) | 設計自体はほぼモデル非依存だが、`shelf_runtime` に同梱されており `SHELF_HY4_ONLY` 等から独立利用できない |
| Logit bias | [logit_bias.h](../../include/shelf/runtime/logit_bias.h) / [logit_bias.cpp](../../src/shelf/runtime/logit_bias.cpp) | 同上。単体ライブラリとして切り出せば縦切りモデルからも利用できる |
| 投機サンプリング結合 | [spec_sampling_coupling.h](../../include/shelf/runtime/spec_sampling_coupling.h) | **既に独立ターゲット `shelf_spec_coupling` として成功しているお手本** |

---

## 2. 目標設計

### 2.1 新規ターゲットと配置

既存の `shelf_spec_coupling` と同じ規約で、`cmake/targets.cmake` の `SHELF_HY4_ONLY` 早期リターンより前に独立静的ライブラリ `shelf_logit_processors` を定義する。

- **ターゲット名**: `shelf_logit_processors`（依存: `shelf_core`、`shelf_inference_scheduling` の値型ヘッダのみ、必要に応じて `hip::host`）。`shelf_runtime` や `shelf_models` に依存しない。
- **配置候補**:
  - `include/shelf/runtime/logit_processor.h`（または既存 `presence_penalty.h` / `logit_bias.h` / `ja_langmix_guard.h` と同階層に整理）
  - `src/shelf/runtime/logit_processor.cpp`

### 2.2 最小データ契約（POD / `std::span` ベース）

仮想クラスやヒープ確保を伴うチェーンを避け、固定レイアウトの記述子と純粋関数で構成する。

```text
LogitProcessRequest (値型・非所有ビュー):
  - std::span<const uint32_t> grammar_bitmask      (空なら無効)
  - float presence_penalty                          (0 なら無効)
  - std::span<const int32_t> history_tokens         (確定済みトークン列)
  - std::span<const int32_t> draft_prefix_tokens    (投機検証時の先行下書き列; 空可)
  - std::span<const LogitBiasEntry> logit_biases    (空なら無効)
  - const RepetitionGuardView* repetition_guard     (将来のループ防止・n-gram 反復抑止用の拡張点; nullptr なら無効)
  - const JaLangMixRowView* ja_langmix              (nullptr なら無効)

主要関数:
  - bool needs_host_logit_processing(const LogitProcessRequest&) noexcept
  - Status validate_grammar_bitmask(std::span<const uint32_t> mask, size_t vocab_size)
  - Status apply_grammar_bitmask_host(std::span<float> logits, std::span<const uint32_t> mask)
  - Status apply_presence_penalty_tokens_host(
        std::span<float> logits, float penalty,
        std::span<const int32_t> history, std::span<const int32_t> draft_prefix,
        std::vector<uint32_t>& scratch_seen_words)
  - Status apply_logit_bias_host(std::span<float> logits, std::span<const LogitBiasEntry> biases)
  - Status apply_logit_processors_host(
        std::span<float> logits, const LogitProcessRequest& req,
        std::vector<uint32_t>& scratch_seen_words)
```

適用順を仕様として固定する（例: `logit_bias` → `presence_penalty` → `repetition_guard` / `ja_langmix` → `grammar_bitmask` による `-inf` マスク）。grammar bitmask を最後に適用することで、不許可トークンがバイアスやペナルティで復活する不具合を構造的に防ぐ。

また `scratch_seen_words` を呼び出し側から再利用可能にし、毎ステップの `std::vector` 確保を避ける。

---

## 3. 実装手順（小工程）

| 小工程 | 作業内容 | ビルド可能な完了状態 |
|---|---|---|
| **G1-A** | 既存利用箇所と `SHELF_HY4_ONLY` 依存の調査 | `presence_penalty`・`logit_bias`・`ja_langmix_guard`・`SamplingContext` の全参照先を把握 |
| **G1-B** | `shelf_logit_processors` ターゲット新設と純粋ホスト処理の実装 | 単体ライブラリとしてビルドでき、新規 CPU 単体テストが全件通る |
| **G1-C** | `mistral5` の `SamplingContext::apply` と `sample_logits_cpu` を移行 | `mistral5` が自前のマスク・ペナルティ適用ロジックを持たず正本を呼ぶ |
| **G1-D** | 共通 `runtime` 側の `presence_penalty` / `logit_bias` / `ja_langmix_guard` の重複統合 | `shelf_runtime` が `shelf_logit_processors` にリンクし、重複実装を除去 |
| **G1-E** | `hy4_flash` 側の接続可否確認とホスト経路配線 | `hy4_flash` の CPU ロジット処理経路へ接続（または未対応オプションの能力判定を明文化） |
| **G1-F** | 境界テスト・回帰検証・文書同期 | 全必須テスト PASS、`test_architecture_boundaries` で逆依存ゼロを確認 |

### G1-A: 事前調査

以下を実行し、既存参照とテストを列挙する。

```bash
rg -n 'SamplingContext|apply_presence_penalty|presence_penalty|ja_langmix|logit_bias' \
  include/shelf src/shelf src/apps tests
```

### G1-B: `shelf_logit_processors` の実装

1. `cmake/targets.cmake` で `shelf_spec_coupling` の直後に `shelf_logit_processors` を追加する（`SHELF_HY4_ONLY` ガードより前）。
2. `validate_grammar_bitmask`・`apply_grammar_bitmask_host`・`apply_presence_penalty_tokens_host`・`apply_logit_bias_host`・`apply_logit_processors_host` を実装する。
3. 以下の境界条件を必ず検証する:
   - `mask.size() != (vocab_size + 31) / 32` の拒否。
   - `penalty` が `[kMinPresencePenalty, kMaxPresencePenalty]` 外、または `NaN` の拒否。
   - `history` / `draft_prefix` に負値または `>= vocab_size` が混入した場合の拒否。
   - 同一トークンが `history` と `draft_prefix` の両方に含まれる場合でもペナルティが **1 回のみ** 適用されること。
   - grammar mask で不許可とされたトークンが必ず `-inf` になり、他の処理で上書きされないこと。
4. `logit_bias` および `ja_langmix_guard` のモデル非依存部分（テーブル読込・トークン分類・状態機械 `JaLangMixRequestState`）を `shelf_logit_processors` へ移動または再公開する。GPU デバイス配列を持つ部分は `hip::host` で扱える範囲にとどめ、`Executor` 依存を持ち込まない。

### G1-C: `mistral5` の移行

1. [include/shelf/models/mistral5/backend.h](../../include/shelf/models/mistral5/backend.h) および [src/shelf/models/mistral5/backend.cpp](../../src/shelf/models/mistral5/backend.cpp) の `SamplingContext::apply` 内部実装を `apply_logit_processors_host` 呼び出しへ置き換える（あるいは `SamplingContext` 自体を `LogitProcessRequest` の薄い構築ヘルパに縮小する）。
2. `Executor` 内に再利用可能な `scratch_seen_words` バッファを保持し、デコードステップごとの `std::vector` 確保をなくす。
3. GPU 高速経路の判定（`is_greedy` や `gpu_gumbel_row_eligible`）が `needs_host_logit_processing` と完全に一致することを確認し、従来の GPU 高速経路が退化しないことを保証する。

### G1-D: 共通 `runtime` 側の整理

1. `src/shelf/runtime/presence_penalty.cpp` の `apply_presence_penalty_host` が内部ロジックを重複保持しないよう、`shelf_logit_processors` の共通関数と整合させる（ただし GPU バッチ用の bitset 同期計画 `plan_presence_sync` は `ScheduledRequest` 契約として `shelf_runtime` 側に残す）。
2. `shelf_runtime` から `shelf_logit_processors` へリンクする。

### G1-E: `hy4_flash` 側の接続確認

1. `shelf_hy4_model` が `shelf_logit_processors` をリンクできるようにする。
2. `hy4_flash` のホストサンプリング経路で `presence_penalty` や `grammar` を受け入れる場合は、投機検証（DFly2）のロールバック・履歴整合を含めてテストで担保する。本 Gate で `hy4_flash` へ新機能解禁まで含めるか、接続準備（共通 API のリンクと能力フラグ整理）にとどめるかは、既存テストの通過条件を崩さない範囲で明確に分ける。

### G1-F: 境界検査と仕上げ

1. `tests/unit/test_architecture_boundaries.cpp` に、`shelf_logit_processors` 関連ヘッダ・ソースが具体モデルおよび `Executor` / `ScheduledBatch` を参照しない検査を追加する。
2. `docs/developer/architecture.md` のターゲット一覧へ `shelf_logit_processors` を反映する。

---

## 4. 検証手順・受入条件

### 必須 CPU 検証（GPU テストより前に全件通過すること）

```bash
cmake --build build --parallel
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
```

対象となる既存＋新規単体テスト:
- 新規: `test_logit_processors_cpu`（bitmask 幅・重複履歴＋draft 和集合・範囲外 ID・適用順・scratch 再利用・`ja_langmix` 連携）
- 既存: `test_presence_penalty`, `test_spec_sampling_coupling_cpu`, `test_ja_langmix_vocab`, `test_mistral5_cpu`, `test_hy4_backend`, `test_architecture_boundaries`
- Python: `pytest tests/unit/test_server_presence_penalty.py tests/unit/test_server_ja_langmix_guard.py`（該当環境で）
- サニタイザー: `test_logit_processors_cpu` を ASan + UBSan で実行しリーク・未定義動作 0 を確認する。
- 単体ビルド: `-DSHELF_HY4_ONLY=ON` でのビルドが通ることを確認する。

### GPU 回帰検証（GPU 環境がある場合）

- `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build`
- `mistral5` の greedy / stochastic + `presence_penalty` + `grammar` で移行前と出力トークン ID が完全一致することを確認する。
- 性能（tok/s）が退行していないことを確認する（特に `presence_penalty=0` かつ `grammar=false` の通常高速経路でオーバーヘッド 0 であること）。
