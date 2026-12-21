# Shelf ThinLib Gate 4 — TP ホスト基盤・中断伝播・PCIe トポロジ検出の独立ライブラリ化

上位方針: [Shelf_ThinLibrary_Architecture_Principles.md](Shelf_ThinLibrary_Architecture_Principles.md)

## 0. 実行前の前提と禁止事項

- [AGENTS.md](../../AGENTS.md)、[docs/developer/architecture.md](../developer/architecture.md)、[docs/developer/workflow.md](../developer/workflow.md) を確認し、`<repo>/.worktrees/` に専用 worktree を作成して作業する。
- コード内にコメントを書かない。
- 本 Gate の対象は **TP のホスト側スレッドプール・中断可能バリア・致命的中断状態・4-GPU PCIe switch トポロジ検出・P2P 疎通プローブ** であり、GPU 上のモデル固有融合通信カーネル（`all_reduce_bf16_wr_fused_tp2`・`all_gather_dcp_topk`・`reduce_scatter_dcp_lse`・`tp_sum_f32_bcast` 等）はモデル側に残す。
- 既存の P2P タイムアウト診断出力（待機ランク、相手、バリア番号、期待世代、観測値、層番号、CTA 番号、起動箇所）や、異常終了時のデッドロック防止・確実なワーカー join 契約を劣化させない。

| 本 Gate で行う | 本 Gate で行わない |
|---|---|
| `RankWorkerPool`・`AbortableBarrier`・`ServeFatalState` の抽出 | モデル固有の GPU P2P 融合カーネルの統合 |
| `detect_switch_topology_4` / `resolve_switch_topology_4` の共通化 | 共通 `runtime/tp/TpBarrierGroup` の仮想インターフェース刷新 |
| P2P 方向別疎通プローブと transport 選択ロジックの整理 | 通信リングのメモリ配置やバリア巡回数の無断変更 |
| `mistral5` と `hy4_flash` の重複するホスト側 TP 管理コードの置換 | 2-GPU / 4-GPU の既存性能チューニング（2-shot / switch-aware）の書き換え |

---

## 1. 現状の棚卸し

| 部品 | `mistral5` の現状 | `hy4_flash` の現状 | 備考 |
|---|---|---|---|
| ホスト側バリア | [tp_team.h](../../include/shelf/models/mistral5/tp_team.h) (`RankBarrier`: `arrive_and_wait` / `abort` / `reset`) | [sync.h](../../include/shelf/models/hy4_flash/sync.h) (`SyncBarrier`: `arrive_and_wait` / `abort` / `reset`) | アルゴリズムがほぼ完全一致。`bool` 返却 vs 例外送出の差のみ |
| TP ワーカースレッドプール | [tp_team.h](../../include/shelf/models/mistral5/tp_team.h) / [tp_team.hip](../../src/shelf/models/mistral5/tp_team.hip) (`TpTeam`: `workers_`, `epoch_`, `remaining_`, `stop_`, `run(fn)`, `rank_status_`) | [tp_team.h](../../include/shelf/models/hy4_flash/tp_team.h) (`TpTeam`: `workers`, `epoch`, `remaining`, `stop`, `run(fn)`, `errors`) | ランク 0 を呼び出しスレッドで実行し、ランク `1..N-1` を常駐ワーカーで駆動する構成が完全一致 |
| P2P 中断・致命的状態 | [serve_state.h](../../include/shelf/models/mistral5/serve_state.h) (`ServeFatalState`)、[residency.h](../../include/shelf/models/mistral5/residency.h) (`P2pWaitInfo` / `P2pTimeout` / `P2pAbort`) | [sync.h](../../include/shelf/models/hy4_flash/sync.h) (`CollectiveAborted`, `WorkerError`) | 中断発生時のワーカー巻き戻しと再利用禁止の責務が共通 |
| 4-GPU PCIe switch トポロジ検出 | [graph.h](../../include/shelf/models/mistral5/graph.h) / [graph.cpp](../../src/shelf/models/mistral5/graph.cpp) (`Mistral5SwitchTopology4`, `resolve_switch_topology_4`, `detect_switch_topology_4`) | 未利用（将来の 4-GPU 最適化で流用可能） | `/sys/bus/pci/devices/<bdf>` の `realpath` 共通プレフィックス深さから 4-GPU ペアを解決する**完全にモデル非依存な処理** |
| P2P 疎通プローブ・Transport 選択 | [tp_team.hip](../../src/shelf/models/mistral5/tp_team.hip) (`probe_p2p_reduce`) | [sync.h](../../include/shelf/models/hy4_flash/sync.h) (`ReduceTransport`, `select_reduce_transport`)＋[residency.cpp](../../src/shelf/models/hy4_flash/residency.cpp) (`probe_peer_direction`, `configure_transports`) | 細粒度メモリ＋P2P 可否検査とホストフォールバック判定が重複 |

---

## 2. 目標設計

### 2.1 新規ターゲット: `shelf_tp_host`

`cmake/targets.cmake` の `SHELF_HY4_ONLY` ガードより前に定義する。依存は `shelf_core` と `hip::host` のみ。`shelf_runtime` や具体モデルに一切依存しない。

配置候補:
- `include/shelf/runtime/tp/abortable_barrier.h`
- `include/shelf/runtime/tp/rank_worker_pool.h`
- `include/shelf/runtime/tp/pcie_topology.h`
- `include/shelf/runtime/tp/p2p_probe.h`
- `src/shelf/runtime/tp/rank_worker_pool.cpp`
- `src/shelf/runtime/tp/pcie_topology.cpp`
- `src/shelf/runtime/tp/p2p_probe.cpp`

### 2.2 各コンポーネントの最小契約

1. **`AbortableBarrier`**
   - `explicit AbortableBarrier(uint32_t participants) noexcept`
   - `bool arrive_and_wait() noexcept`（正常通過なら `true`、中断されたら `false`）
   - `void abort() noexcept` / `void reset() noexcept`
   - 例外を必要とする呼び出し側（`hy4_flash`）は、`if (!barrier.arrive_and_wait()) throw CollectiveAborted();` の 1 行で包むだけで済む。
2. **`RankWorkerPool`**
   - コンストラクタ／`init(std::span<const int> physical_devices, std::function<void()> on_abort)` で `rank 1..N-1` の常駐スレッドを起動する。単一ランク時はスレッドを起動しない。
   - `Status run(const std::function<Status(uint32_t rank)>& fn)`:
     - 全ランクで `hipSetDevice(physical_devices[rank])` を設定してから `fn(rank)` を実行する。
     - いずれかのランクが非 OK の `Status` または例外を返したら、即座に `on_abort()` を呼んで他ランクのバリア待機を解除し、全ワーカー完了を待ってから最初のエラーを返す。
   - 明示的な `shutdown() noexcept` を提供し、デストラクタはフォールバックとする。コンストラクタ途中でスレッド起動に失敗した場合も生成済みワーカーを確実に join して解放する。
   - `ServeFatalState`（または `CollectiveFatalState`）を同梱し、P2P 中断後の再利用禁止判定を一貫させる。
3. **`PcieSwitchTopology4`**
   - `resolve_switch_topology_4(const std::array<std::string, 4>& sysfs_paths) noexcept`（純粋 CPU 関数、単体テスト容易）
   - `detect_switch_topology_4(std::span<const int> devices)`（`hipDeviceGetPCIBusId` + `realpath`）
   - フィールドは既存の `symmetric`, `intra`, `cross`, `diag`, `switch_id`, `half_owner` をそのまま維持する。
4. **`ReduceTransport` / P2P 疎通プローブ補助**
   - `enum class ReduceTransport : uint8_t { Push, Peer, Host };`
   - `select_reduce_transport(bool push, bool source_access, bool destination_access) noexcept`
   - 方向別 P2P プローブ（`hipDeviceCanAccessPeer` + `hipDeviceEnablePeerAccess` + 小サイズ実転送確認）のヘルパを提供し、`mistral5`・`hy4_flash` の双方が細粒度メモリ確保失敗時に安全に `Host` 経路へフォールバックできるようにする。

---

## 3. 実装手順（小工程）

| 小工程 | 作業内容 | ビルド可能な完了状態 |
|---|---|---|
| **G4-A** | `AbortableBarrier`・`RankWorkerPool`・`PcieSwitchTopology4` の実装と単体テスト作成 | `shelf_tp_host` が独立ビルドでき、マルチスレッド中断・トポロジ単体テストが PASS |
| **G4-B** | `mistral5` の `RankBarrier`・`TpTeam` スレッド管理・`Mistral5SwitchTopology4` を `shelf_tp_host` へ移行 | `mistral5` から重複コードが消え、P2P 中断テスト・CPU テストが PASS |
| **G4-C** | `hy4_flash` の `SyncBarrier`・`TpTeam`・`ReduceTransport` を `shelf_tp_host` へ移行 | `hy4_flash` の `tp_team.h` / `sync.h` が薄いラッパ化または整理され、既存テストが PASS |
| **G4-D** | P2P 疎通プローブの共通化と境界テスト・文書更新 | `SHELF_HY4_ONLY` 含め全ビルド・境界テスト・GPU テストが PASS |

### G4-A: 必須で検証すべき CPU 単体テスト

`test_tp_host_cpu` を新設し、以下を検証する（TSan / ASan での実行を推奨）:
1. **`AbortableBarrier`**: 1/2/4 スレッドでの連続世代通過（数千ラウンド）、途中 `abort()` による待機スレッドの即時解除、`reset()` 後の再利用。
2. **`RankWorkerPool`**:
   - 単一ランク（ワーカー 0 本）での `run()` 正常終了・エラー返却。
   - 複数ランクで rank 0 または rank `k` が失敗・例外送出したときに `on_abort` が必ず呼ばれ、他ランクがデッドロックせず全スレッド完了後にエラーが返ること。
   - `shutdown()` の多重呼び出し安全性とデストラクタフォールバック。
3. **`resolve_switch_topology_4`**:
   - 対称 2-switch 構成（`(0,1)-(2,3)`, `(0,2)-(1,3)`, `(0,3)-(1,2)`）の全 3 マッチング。
   - 非対称・空パス・同一パス異常系で `symmetric == false` かつクラッシュしないこと。
4. **`select_reduce_transport`**: 全 8 通りの真理値表。

### G4-B / G4-C: 移行時の注意点

- `mistral5` の `TpTeam` は GPU 通信メソッド（`all_reduce_bf16_wr_fused_tp2` 等）とデバイス側カーソル（`p2p_barrier_cursor_`, `p2p_ring_cursor_`, `p2p_wait_`）をそのまま持ち、ホスト側スレッドプールとバリアだけを `RankWorkerPool` / `AbortableBarrier` へ委譲する。
- `hy4_flash` の `TpTeam::run` は例外ベース、`mistral5` の `TpTeam::run` は `Status` ベースであるため、`RankWorkerPool` は `Status` 返却を正本とし、`hy4_flash` 側ラッパで例外と `Status` を変換する（`hy4_flash` 既存呼び出し元への大規模書き換えを避ける）。
- `mistral5` の `ServeFatalState` は `P2pAbort` メッセージ判定の互換性を維持する。

---

## 4. 検証手順・受入条件

### 必須 CPU 検証

```bash
cmake --build build --parallel
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
```

対象テスト:
- 新規: `test_tp_host_cpu`（ASan + UBSan 必須、可能なら TSan も実施）
- 既存: `test_mistral5_p2p_abort_cpu`, `test_mistral5_cpu`, `test_hy4_reduce`, `test_hy4_peer_transfer`, `test_architecture_boundaries`
- `-DSHELF_HY4_ONLY=ON` ビルドが通ること。

### GPU 回帰検証（マルチ GPU 環境がある場合）

- `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build`
- TP=2 / TP=4 での `test_mistral5_p2p_gpu`・`test_mistral5_gather_topp_tp2_gpu`・`hy4_flash` TP 回帰を通し、P2P タイムアウト・中断・終了時のワーカー停止とリソース解放にリークやハングがないことを確認する。
- マルチ GPU 実機がない場合は、TP=2 / TP=4 実測を「未検証」と明記する。
