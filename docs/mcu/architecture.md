# `shelf` GPU-MCU アーキテクチャ詳細解説

本ドキュメントは、`shelf` が AMD RDNA4（R9700 / `gfx1201`）向けに実装している **GPU-MCU（GPU-resident Micro-Controller Unit）** の設計思想、ハードウェア資源分割、AQL / Doorbell / 連鎖起動の低レベル基盤、常駐 FSM（Finite State Machine）、各応用パイプライン、安全性契約（ライフサイクル・形式検証・`spill=0` 検査）、および環境変数とソース構成を体系的に解説する。

関連ドキュメント:
- 今後の実装候補・拡張アイデア: [ideas.md](ideas.md)
- Lean 4 形式検証の詳細契約・コマンド手順: [gpu_mcu_formal_verification.md](../developer/gpu_mcu_formal_verification.md)
- ユーザー向け環境変数一覧: [env_vars.md](../user/env_vars.md)

---

## 1. GPU-MCU とは何か

### 1.1 背景と課題

LLM の推論（特に小バッチ Decode や投機的デコード）では、1 ステップの計算時間が極めて短く、従来のホスト CPU 主導の実行モデル（HIP ストリーム投入や HIP Graph）には以下の構造的な制約がある。

- **ホスト起動・同期ジッタ**: 層ごと・ステップごとのカーネル起動や、トークン受理判定・停止判定・MoE 動的ルーティング・TP 通信に伴う CPU 往復（D2H / H2D / ストリーム同期）がレイテンシを支配する。
- **静的グラフの限界**: HIP Graph は起動オーバーヘッドを削減できるが、実行時の値に応じた条件分岐（Dynamic K 打切り、Shadow N-gram のスキップ、Top-2 ミニツリー分岐、MoE の sparse/dense 切替、EOS による早期終了など）をグラフ単体で表現できない。

### 1.2 GPU-MCU の発想と 2 つの構造的優位性

GPU-MCU は、**R9700（32 WGP / 64 CU）の WGP 0 に常駐制御カーネル（1 CTA・256 スレッド・128 KiB LDS）を配置し、GPU 自身に制御プレーンを移管する**アーキテクチャである。

これにより、通常の HIP 経路にはない 2 つの非対称な優位性が生まれる。

1. **ホスト往復 0 µs の制御プレーン**: 常駐 FSM が HSA AQL（Architected Queuing Language）リングへカーネルディスパッチパケットを直接書き込み、ハードウェア Doorbell を鳴らし、条件分岐・自律マルチラウンドループ・動的バインディング書換えを GPU 完結で実行する。
2. **Verify 裏のシャドウ実行枠と In-WGP 並列処理**: Worker WGP が重い行列演算（Verify や Batch Decode）を実行している間、制御 WGP（256 スレッド + 128 KiB LDS）は空き時間を持つ。この枠を使って、追加カーネル起動なしで Shadow N-gram 探索、PLE 埋め込み収集、制約付きサンプリング（Presence / DRY / JSON DFA）、ロールバック制御などを WGP 内で直接実行できる。

```mermaid
flowchart TD
    Host["Host CPU (shelf-compute / shelf-server)"]
    Host -->|"1. 起動要求: epoch 更新 (SCOPE_SYS)"| FSM["Control WGP 0: shelf_gpu_mcu_fsm_kernel (1 CTA / 256 threads / 128 KiB LDS)"]
    FSM -->|"2. AQL パケット書込 & HW Doorbell 直接発行"| AQL["Worker AQL Queue (HSA Ring)"]
    AQL -->|"3. ハードウェアディスパッチ"| Workers["Worker WGPs (31 WGP 隔離 124 CTA / 共有 32 WGP 128 CTA)"]
    Workers -->|"4. Chain Counter 完了通知 (agent scope)"| FSM
    FSM <-->|"5. In-WGP 並列処理 (MoE Router / Accept / Draft / Sampling / Shadow N-gram)"| FSM
    FSM -->|"6. 完了通知 & 出力リング公開 (SCOPE_SYS)"| Host
```

---

## 2. ハードウェア分割と実行モデル

### 2.1 R9700（`gfx1201`）の資源定数とマスク粒度差

GPU-MCU の対象判定 `gpu_mcu_device_props_supported`（`src/shelf/components/gpu_mcu/infrastructure/cu_partition.hip`）は、R9700 のハードウェア構成を前提とする（16 WGP の GPU 等は `Status::unsupported` で拒否される）。

| 定数名（`cu_partition.h`） | 値 | 意味 |
|---|---:|---|
| `kGpuMcuRequiredWgps` | `32` | 必須 WGP 数（64 CU） |
| `kGpuMcuCusPerWgp` | `2` | 1 WGP あたりの CU 数 |
| `kGpuMcuR9700SimdsPerWgp` | `4` | 1 WGP あたりの SIMD 数 |
| `kGpuMcuR9700WaveSize` | `32` | Wave32 実行 |
| `kGpuMcuR9700MaxWavesPerSimd` | `16` | SIMD あたり最大常駐ウェーブ数 |
| `kGpuMcuR9700VgprsPerSimd` | `1536` | SIMD あたり VGPR 総数（割当粒度 `24`） |
| `kGpuMcuR9700LdsPerWgpBytes` | `131072` | WGP あたり LDS 容量 128 KiB（割当粒度 `1024` B） |
| `kGpuMcuDefaultFsmDynamicLdsBytes` | `2048` | FSM 動的 LDS 予算 2 KiB |

CU マスクの指定には HIP と HSA で粒度の違いがあるため、`GpuMcuCuPartition` が両方を一貫管理する。

- **HIP（`hipExtStreamCreateWithCUMask`）**: **WGP 単位**（32 bit = 1 ワード）。生成後に `hipExtStreamGetCUMask` で readback 一致を厳格検証する。
- **HSA（`hsa_amd_queue_cu_set_mask`）**: **CU 単位**（64 bit = 2 ワード）。同一 WGP の隣接 2 CU を必ずペアで有効化することを `aql_cu_mask_is_wgp_paired` で検証し、`HSA_STATUS_CU_MASK_REDUCED` は失敗扱いとする。

### 2.2 隔離モデル vs 共有 WGP 0 モデル

GPU-MCU は 2 つの CU パーティションモードを持つ。

| 項目 | 専有 1 WGP 隔離モデル（既定 `shared_wgp=false`） | 共有 WGP 0 モデル（`SHELF_MCU_SHARED_WGP=1`） |
|---|---|---|
| Control マスク | WGP 0（2 CU: HIP bit 0 / HSA CU 0..1） | WGP 0（2 CU: HIP bit 0 / HSA CU 0..1） |
| Worker マスク | WGP 1..31（62 CU: HIP bits 1..31 / HSA CU 2..63） | 全 WGP 0..31（64 CU: HIP bits 0..31 / HSA CU 0..63） |
| マスク関係 | 厳密排他（`control & worker == 0`） | 包含（`control & worker == control`、WGP 0 で FSM と Worker が同居） |
| 協調起動 CTA 数 | `31 × 4 = 124` CTA（`kMultiReqR9700MaxCoopGrid`） | `128` CTA（`krn::kQwen4_35bGrid`、全 64 CU を活用） |

### 2.3 共有 WGP の保守的収容判定

共有 WGP モードでは、FSM と Worker が WGP 0 で同時常駐してデッドロックしないことを起動前に `gpu_mcu_compute_shared_wgp_capacity` で検証する。各カーネルの埋め込み HSACO から実 VGPR 数・静的 LDS・`hipModuleOccupancyMaxActiveBlocksPerMultiprocessor` を取得し、256 スレッド（SIMD あたり 2 ウェーブ）前提で以下を計算する。

- `vgprs_per_block_per_simd = 2 × align_up(vgpr_count, 24)`
- `lds_per_block = align_up(lds_bytes, 1024)`（FSM には動的 LDS 2 KiB を加算）
- **専用 31 WGP**（1 WGP あたり上限 `5` CTA）:
  `min(5, worker.max_blocks_per_wgp, 16/2, 1536 / worker_vgprs, 131072 / worker_lds)`
- **共有 WGP 0**（FSM 1 CTA 分を差し引いた残量から上限 `3` CTA）:
  `min(3, worker.max_blocks_per_wgp, (16 - 2)/2, (1536 - mcu_vgprs) / worker_vgprs, (131072 - mcu_lds) / worker_lds)`
- **総協調収容容量**: `total_coop_capacity = 31 × exclusive_blocks + 1 × shared_blocks`
  （保守的上限は 5 ブロック構成で `31×5+3 = 158`、4 ブロック構成で `31×4+3 = 127`）

共有 WGP が成立しない（`shared_blocks == 0` または `req_blocks > total_coop_capacity`）場合や `SHELF_MCU_SHARED_WGP=0` 指定時は、共通ヘルパー `gpu_mcu_select_coop_grid`（`worker_runtime.h`）が自動的に制御用 1 WGP を隔離した `N-1` WGP 構成（R9700 では 31 WGP × 4 CTA = 124 CTA、28 WGP SKU では 27 WGP × 4 CTA = 108 CTA）へフォールバックし、単一の動的グリッド対応 HSACO へ `active_grid` を渡して起動する。

- **MTP Verify（`mcu_mtp_verify.hip`）・Batch Decode（`mcu_batch_decode.hip`）・Batch MTP（`mcu_batch_mtp.hip`）**: 3 経路すべてが共通の `GpuMcuWorkerSubstrate` / `GpuMcuPersistentSession` と単一動的グリッド HSACO を使い、共有 `N`-WGP（128 CTA）と隔離 `N-1`-WGP（124 CTA）を自動切替する。共有時に常駐数が不足する場合は隔離時の容量を再検査し、隔離しても不足する場合は起動を拒否する。

---

## 3. 低レベル実行基盤

### 3.1 AQL パケット展開と Kernarg レイアウト

GPU-MCU は HSA AQL キューの 64 B パケット（`kAqlPacketBytes = 64`）をデバイスコードから直接生成する（`include/shelf/components/gpu_mcu/infrastructure/aql.h`, `retained_packet.h`）。

1. **テンプレート事前構成**: ホスト初期化時に各カーネルバリアントの `GpuAqlPacketTemplate` を `GpuMcuRetainedPacket`（64 B）へパックし、FSM 起動時に動的 LDS へコピーしておく。
2. **2 段階公開プロトコル（`expand_retained_packet` / `gpu_mcu_aql_stage_retained_packet`）**:
   - スロットの `dw0` に `kAqlInvalidDw0 (1u)` を relaxed 書込し、Command Processor（CP）による途中フェッチを防止。
   - オフセット 4..63 の本体をコピーしつつ、`kernarg_address` や実行時の `workgroup_count_x/y/z`・`dimensions` を上書き。
   - `barrier` ビット（bit 8）とメモリポリシー（`kMcuSystemAqlPolicy` / `kMcuAgentAqlPolicy` / `kMcuAqlFastPolicy`）を反映した `dw0` を `__ATOMIC_RELEASE` で公開。
   - `DeviceAqlQueueView::write_index`（`hsa_queue_t` オフセット 56 B）を `__MEMORY_SCOPE_SYSTEM` で更新。

**Kernarg スロットのメモリ配置**:
各ディスパッチに割り当てる kernarg スロットは、明示引数 → 8 B 整列後 `kAqlHiddenArgsBytes`（24 B: `block_count` / `group_size` / `remainder`）→ 16 B 整列後 16 B 起動メタデータで構成される（`aql_kernarg_slot_stride(sz) = align16(sz) + 16`）。連鎖起動を有効にする場合、`GpuMcuFsm::configure()` は以下を必須検証する。

- 通常引数＋メタデータ領域が **384 B 以下**（`[0, 384)`）
- `kernarg_slot_stride` が **416 B 以上**
- 末尾の 32 B（`[384, 416)`）を `McuChainRec` 専用領域として確保

### 3.2 ハードウェア Doorbell 直接書込と Coalescing

`GpuMcuAqlQueue::create_impl` は `AmdSignalDoorbell` の `kind == -1` を確認してハードウェア Doorbell アドレスを保存する。GFX12 では、パケット本文、32 ビットの `dw0`、64 ビットの `write_index`、Doorbell の順で公開する。`dw0` と `write_index` はグローバルアドレス空間でシステムスコープの release ストアを使う。ハードウェア Doorbell には `s_wait_storecnt 0` の後にシステムスコープの 64 ビット relaxed ストアを行う。

`WaitChain` では 4,096 スピンごとに読み取り位置を確認し、進行がなく未処理パケットがあれば GPU が再通知する。ホストの世代待ちでは 250 ms 間隔で進行を調べる。再通知は `HSA_QUEUE_TYPE_MULTI` の既に公開済みの位置に限り、パケットの予約も書き換えもしない。

ホストが世代を通知する常駐 FSM の起動・再開後、最初のワーカーパケットはシステムスコープで acquire する。以降は各パケットの計画に従う。デバイス側のキューは単一のプロデューサーが所有する。バッチ公開でも全パケットの `dw0` を公開してから `write_index` を進める。ホスト側は HSA の予約操作で範囲を確保し、本文の書き込み後、32 ビットの `dw0` をアトミックに release 公開してから `hsa_signal_store_screlease` で通知する。GPU 側からホスト側への所有権移行にはプロデューサーの停止が必要となる。

ドレインではリングの空き、`BARRIER_AND` の完了、スロット退役を同じ期限内に確認する。キュー位置は 64 ビット符号なしの差で比較し、未退役数がリング容量以内であることを前提とする。位置 0 も周回直後の有効な値として扱う。タイムアウト後の再試行では発行済みシグナルを再利用する。`wait_pc` は 1,024 回以上待った直近の `WaitChain` の位置で、現在位置とは限らない。`dispatches` と `completions` は個別のアトミックカウンターである。

Doorbell 発行頻度は `McuDoorbellMode` で制御できる。

| モード | 挙動 |
|---|---|
| `per_packet (0)` | パケットごとに即座に Doorbell を発行 |
| `coalesce (1)` | 初回パケット、`SyncChain` / `WaitChain` 完了直後、`pending_doorbell >= doorbell_batch`、リング空間枯渇時、および `Wait` / `WaitChain` / In-WGP / PlanEnd 境界でまとめて発行（MTP では `doorbell_batch = 8`） |
| `first_only (2)` | 最初の 1 回のみ発行 |

リングの空き待ち（`mcu_make_queue_space`）は `cached_read` でシステムスコープの `read_index`（`hsa_queue_t` オフセット 128 B）読込を抑え、空きがない場合は `s_sleep(8)` しつつ `stop_requested` と `kMcuCompletionSpinLimit` を監視する。

### 3.3 連鎖起動（Chain Counter）による AQL Barrier 省略

通常の AQL `barrier=1` は前カーネルの全ウェーブ完全終了まで次カーネルの起動を止めるため、ディスパッチ間にバブルが生じる。GPU-MCU の連鎖起動（`include/shelf/components/gpu_mcu/infrastructure/mcu_chain.h`）は、AQL `barrier=0` で次カーネルを先行起動し、GPU 内の共有カウンタで依存を解決する。

- **`McuChainRec`（32 B, `[384, 416)`）**: `magic (0x5053434841494E31)`, `target`, `ctr`, `check`（XOR チェックサム）。独立した 2 レーン（Lane 0: `chain_counter`、Lane 1: `kMcuNodeChainLane1` → `chain_counter + 1`）を持つ。
- **FSM 側（`mcu_apply_chain_record`）**: 現在の発行済みブロック累計 `issued` を `target` に書き込み、`issued += gx * gy * gz` を加算。`kMcuNodeChainCapable` かつ `!kMcuNodeForceBarrier` かつ `active_rows <= chain_max_rows`（既定 32）であれば `barrier=0` で先行投入する。
- **Worker 側**:
  - 入口の `mcu_chain_wait<UsesScalarDataCache>()` で `threadIdx==0` が `*r->ctr` を agent-relaxed で監視し、グリッド規模に応じた `s_sleep(1/4/16)` で待機。到達後 `__syncthreads()` → `agent` acquire フェンス → `gfx12` でスカラデータキャッシュを使う場合は `s_dcache_inv; s_wait_kmcnt 0x0` を実行。
  - 出口の `mcu_chain_done()` で `agent` release フェンス → `__syncthreads()` → `threadIdx==0` が `*r->ctr` を agent-release で `+1` 加算する。

### 3.4 周回耐性（Wraparound）算術

常駐ループは長時間連続稼働するため、3 種類のカウンタすべてに桁あふれ周回へ耐える算術を採用している（Lean 4 `WraparoundArith` / `P2pBarrierSafety` で機械証明済み）。

1. **64-bit Chain Counter（`mcu_chain_pending`）**: `(completed - target) >> 63u`。符号なし 64-bit 差分の最上位ビットが 1（半周 $2^{63}$ 未満だけ遅れている）なら未達、0 なら到達と判定する。
2. **32-bit 外部 Epoch（ホスト ↔ FSM 起動要求）**: ホスト側は `if (++host_epoch == 0u) ++host_epoch;` で `0` をスキップして `1..UINT32_MAX` を周回させ、FSM 側は `request == ctx.run_consumed` の等値判定で新規要求を検知する。
3. **P2P バリア Epoch（32-bit / 64-bit）**: `static_cast<uint32_t>(seen - expected) < 0x80000000u`（64-bit は `< (1ull << 63u)`）の半周比較で到達判定する。

---

## 4. 常駐制御プレーン（Micro FSM と In-WGP 協調実行）

### 4.1 LDS プリロードとスカラー均一制御

常駐カーネル `shelf_gpu_mcu_fsm_kernel`（`src/shelf/components/gpu_mcu/execution/micro_fsm.hip`, `detail/micro_fsm_control.h`）は **1 workgroup × 256 スレッド**（`__launch_bounds__(256, 1)`、`micro_fsm.hip` は `-Os` コンパイル）で常駐する。

起動直後に 256 スレッド協調で以下を LDS へプリロードし、実行中の VRAM 参照を極小化する。

- `lds_cfg`（`GpuMcuFsmState`）、`lds_ctx`（`GpuMcuFsmRunContext`）、`wgp_mb`（`McuWgpMailbox`）
- `lds_plan`（最大 64 ノード）、`lds_srcs`（最大 64 ソース）、`lds_vars`（最大 36 バリアント）
- 動的 LDS に `GpuMcuRetainedPacket` 群

また、制御分岐は `mcu_control_predicate`（`__builtin_amdgcn_readfirstlane`）で全レーン均一なスカラー分岐に統一し、VGPR 消費とレジスタ退避（spill）を抑えている。

### 4.2 状態遷移とノード命令セット

```mermaid
stateDiagram-v2
    [*] --> boot
    boot --> idle : "LDS 初期化完了 (started = 1)"
    idle --> running : "新規 epoch 検知"
    running --> idle : "プラン完了 (mcu_publish_done rc=0)"
    running --> fault : "検証失敗・タイムアウト (mcu_fault)"
    idle --> stopping : "stop_requested != 0"
    running --> stopping : "Wait / WaitChain 中に stop_requested != 0"
    fault --> stopping : "stop_requested != 0"
    stopping --> [*] : "統計書戻し & started = 0"
```

プランの各ノードは `McuPlanNode::flags`（`include/shelf/components/gpu_mcu/execution/fsm_contract.h`）のビットフラグで動作を指定する。

| フラグ定数 | 役割 |
|---|---|
| `kMcuNodeDispatch` | AQL カーネルディスパッチ発行（`McuRuntimeNodeBinding` による無効化スキップ、grid / variant の動的書換え、次パケット先読みステージング対応） |
| `kMcuNodeWait` | `GpuMcuDeviceCompletion` の完了＋世代一致を待機 |
| `kMcuNodeWaitChain` | 未通知 Doorbell をフラッシュ後、`mcu_wait_chain_counter` で Chain Counter 到達を待機 |
| `kMcuNodeChainCapable` / `kMcuNodeForceBarrier` / `kMcuNodeChainSignal` / `kMcuNodeChainLane1` | 連鎖起動による barrier 省略、強制 barrier、非連鎖時のカウント保証、補助レーン切替 |
| `kMcuNodeDynamicMoE` / `kMcuNodeSyncChain` | ルーター完了待ち＋`s_dcache_inv`＋`McuMoEDynamicRule` に基づく後続 MoE ノードの grid / sparse・dense バリアント動的書換え |
| `kMcuNodeInWgpRouter` | WGP 内 256 スレッドで MoE デコードルーティング計画を生成（`kMcuWgpCmdMoeDecodePlan`） |
| `kMcuNodeInWgpCombineHc4` | WGP 内 256 スレッドで hc=4 MoE Combine + HyperApply（+ RMSNorm）を実行（`kMcuWgpCmdMoeCombineHc4`） |
| `kMcuNodeInWgpMtpAccept` | WGP 内 256 スレッドで MTP 受理判定・制約サンプリング・Top-2 救済・継続判定を実行（`kMcuWgpCmdMtpAccept`） |
| `kMcuNodeInWgpMtpDraftStep` | WGP 内 256 スレッドで MTP ドラフト更新・Shadow N-gram・PLE 収集を実行（`kMcuWgpCmdMtpDraftStep`） |
| `kMcuNodeMtpLoopBranch` | デバイス側 `loop_continue_flag` を acquire 読込し、非ゼロなら `pc = node.variant_id` へ分岐する。後方辺（`node.variant_id <= pc`）でのみ `region_seq` を 0 に戻し、前方へのスキップでは使用中の kernarg スロットを再利用しない |
| `kMcuNodeEnd` | プラン終了 |

複数層を 1 エポック内で回す用途では、`McuLayerScheduleEntry` 配列により `pc >= stop_pc` 到達時に次層の `entry_pc`・`ptr_args_byte_offset`・`bindings_offset`・`rule_idx` へ切り替える。

### 4.3 `WaitChain` のスリープ挙動と In-WGP 協調ルーティング

- **`WaitChain`（`micro_fsm_run_once.h`）**: `chain_counter` を agent-relaxed 監視しつつ、共有 WGP 0 の同居 Worker へ SIMD 発行枠を譲るため 3 段階バックオフを行う（`spins < 32` は `s_sleep(2)`、`32..127` は `s_sleep(16)`、`>= 128` は `s_sleep(127)` × 4 回連続）。4,096 スピンごとに `stop_requested` を確認し、上限 `4,000,000,000` スピンで `completion_generation_mismatch` フォルトを出す。
- **In-WGP 協調実行（`micro_fsm_control.h`, `micro_fsm_in_wgp_router.h`）**:
  - 通常制御は `threadIdx.x == 0` のみが進め、残り 255 スレッドは `__syncthreads()` で待機する。
  - In-WGP ノードに到達すると、`threadIdx.x == 0` が未通知 Doorbell をフラッシュし、LDS の `McuWgpMailbox` に引数ポインタと再開位置（`resume_active = 1`, `resume_pc`）を書き込んで `kMcuWgpCmd*`（2..5）を返す。
  - `__syncthreads()` で全 256 スレッド（8 ウェーブ）が一斉起床して並列処理を実行し、完了後の `__syncthreads()` で `threadIdx.x == 0` のプラン実行へ復帰する。

---

## 5. 主要な応用パイプライン

### 5.1 Qwen4-35B-A3B MTP Verify と自律投機ループ（`SHELF_MCU_MTP=1/2`）

**対象**: 単一 GPU・単一リクエスト（`c=1`）・EXL3-INT8 6 bpw LM Head + Bit3 HeadScreen・KV dtype `ROTG4` / `BF16` / `FP8_E4M3`・128 CTA 協調グリッド。
**主要ファイル**: `src/shelf/models/qwen4/model/mcu_mtp_verify.hip`, `src/shelf/models/qwen4/kernels/qwen4_35b/mcu_verify_megakernel.hip`, `mtp_draft_megakernel.hip`, `micro_fsm_in_wgp_router.h`。

固定プランは 64 ノード、25 バリアントで構成する。単発 Verify は PC 50〜62、自律ループは PC 0〜47 を使い、どちらも PC 63 で終了する。単一要求のサービングでは自律ループで 2〜4 個、単発 Verify で 1〜4 個のドラフトを扱う（明示的な拡幅時は最大 15 ドラフト・16 行まで対応）。2 個目以降のドラフトには同じノード列を繰り返し使う。

```mermaid
flowchart TD
    D0["PC 0〜1　最初のドラフトと履歴の更新"] --> B0{"PC 2　全提案を N-gram で確定できるか"}
    B0 -->|はい| V["PC 29　ターゲットを検証"]
    B0 -->|いいえ| HS0["PC 3〜8　最初の候補を選択"]
    HS0 --> B1{"PC 9〜10　次の処理"}
    B1 -->|再探索| HS0
    B1 -->|検証| V
    B1 -->|続行| D1["PC 11〜12　次のドラフトと PLE の準備"]
    D1 --> HS1["PC 13〜18　候補を選択"]
    HS1 --> B2{"PC 19〜20　次の処理"}
    B2 -->|再探索| HS1
    B2 -->|続行| D1
    B2 -->|検証| V
    V --> HSV["PC 31〜36　検証用 HeadScreen"]
    HSV --> S["PC 37〜41　条件に応じて Multi-WGP でサンプリング"]
    S --> ACC["PC 42　受理判定と出力"]
    ACC --> LB{"PC 43　ラウンドを続けるか"}
    LB -->|はい| D0
    LB -->|いいえ| FIN["PC 44〜47　ロールバックと GDN の確定"]
```

4 行以下の検証では 4 行以下に対応する Verify（バリアント 0、1、13）と非 WMMA HeadScreen を使う。5 行の検証（`K=4`）は 5 行専用 Verify（バリアント 22、23、24：5 行 HC 高速経路と `dotM<5>` を分離搭載）と WMMA HeadScreen（バリアント 17、18）へ動的に切り替える。6〜16 行の拡幅検証（明示的な Shadow N-gram 拡幅または Elastic-K 時）はバッチ Verify 経路（バリアント 19、20、21）と WMMA HeadScreen を選択する。Multi-WGP サンプリングの作業領域は最大 16 行分（`kMcuMultiWgpMaxRows = 16`）を持ち、実際の検証行数とサンプリング条件に従って使う。

自律ループには以下の高速化機構が組み込まれている。

- **Dynamic K（`SHELF_MCU_MTP_DYN_K` / 別名 `SHELF_MTP_DYN_K`）** は、1 層 MTP の単一 GPU `c=1` 自律ループかつ `--mtp-drafts` 未指定（自動）のとき既定で有効（`K=4`・`M==5` 高速 Verify と併用、`c >= 2` バッチ時は自動的に固定 `K=2` へバイパス）。`--mtp-drafts N` 明示時は既定で無効（`1` で強制有効、`0` で強制無効）。最初のドラフトには `SHELF_MCU_MTP_TH1`（既定 1.0）、以降には `SHELF_MCU_MTP_TH3`（既定 3.0）を使い、上位 2 候補のロジット差が正のしきい値を下回ると検証に移る。Gumbel-Max の乱数を共有するときは Presence Penalty 適用後、温度調整と乱数加算の前に差を求める。同点なら差は 0、`top_k=1` や有効候補が 2 個未満の場合は正の無限大とする。NaN や正の無限大を含む場合は抽出に失敗し、差による打ち切りも行わない。確率サンプリングの [乱数位置](../developer/sampling.md#sample_index) は実際に検証した行数だけ進む。
- **Verify 裏 Shadow N-gram（`McuShadowNgramState`, `SHELF_MCU_MTP_NGRAM`）**: 16,384 エントリのリングと 16,384 バケット × 4-way の 3-gram / 4-gram ハッシュ表を GPU 上に持ち、`bg0` で前ラウンド確定トークンを取り込み最長一致（最大 16 トークン遡り）を探索する。連続 2 ラウンド全受理で `copy_mode` に入り一致長が閾値以上なら Draft HeadScreen を全スキップ（`full_skip`）、通常時も Draft 1 位と一致すれば残枠を埋める `replace` や Dynamic K 打切り時の `extend` を行う。
- **低マージン Top-2 ミニツリー Verify（`McuTop2TreeState`, `SHELF_MCU_MTP_TOP2_TREE`）**: 制約サンプリング無効・KV コピー適格・ページ境界制約内かつ `margin` が閾値未満のとき、2 位候補 `tok2` を兄弟葉（`verify_tree_branch_leaf = 1`、RoPE 位置を兄弟と同一化）として Verify へ並べて投入する。1 位が外れて 2 位が的中した場合、Accept 時に `verify_wide_hidden` 行コピー、次ラウンド `bg0`（終了時は即時）での KV 位置コピー、および GDN ping-pong 行マスクで厳密に救済する。
- **GDN Ping-Pong 遅延コミット・ロールバック・In-WGP PLE Gather**: 2 バンクの ping-pong バッファにより、確定行のみを次ラウンドの Verify メガカーネル冒頭で GDN 再帰状態へ融合コミットする（終了ラウンドのみ `gdn_commit_compact_log` を実行）。GDN conv / QSA / PLE のロールバックと 4-bit コードブック圧縮 N-gram の PLE 展開も継続ラウンドでは `bg0`〜`bg2` の In-WGP 処理に統合されている。

### 5.2 In-WGP 制約付きサンプリング（Presence / DRY / 圧縮 JSON DFA）

**主要ファイル**: `include/shelf/components/gpu_mcu/sampling/in_wgp_*.h`

GPU-MCU MTP の自律ループをホスト往復ゼロのまま維持しつつ、反復抑止と構造化出力を実現する。制約が有効な場合、`refine_argmax` のグリッドを `vocab / 128` へ拡張して全語彙ロジットを出力し、`in_wgp_sample_block_candidates_wgp`（256 スレッド）が WGP 内で並列採点する。

- **128 KiB LDS 予算レイアウト（`InWgpSamplingLdsLayout`）**:
  - History Ring: 既定 4,096 × 4 B = **16 KiB**
  - Penalty Table: 既定 512 × 4 B = **2 KiB**
  - DFA 遷移表: 最大 **32 KiB**（`kInWgpDefaultDfaMaxTableBytes`）
  - Scratch: 既定 **16 KiB**（合計最大 66 KiB ≤ 128 KiB）
  - 実行時 DRY ハッシュ表（`s_ht_tok[512]`, `s_ht_len[512]`, 4 KiB）と 8-wave リダクション領域も LDS に収まる。
- **Presence / Frequency / Repetition Penalty**: `|presence| ≤ 2.0`、`frequency ∈ [-2.0, 2.0]`、`repetition ∈ (0, 10.0]` を検証の上、Repetition → Presence → Frequency の順に適用。単純 Presence は 262,144 トークン分の `presence_bitset` で O(1) 判定する。
- **DRY Penalty（`SHELF_MCU_DRY_*`）**: 256 スレッドが履歴末尾トークンの過去出現を並列走査し、後方一致長 `len ≥ allowed_length` の後続トークンを LDS オープンアドレスハッシュ表（512 スロット、最大 32 プローブ）へ登録、`min(cap, multiplier * base^(len - allowed_length))` を減算する。
- **圧縮 JSON DFA（`SHELF_MCU_JSON_DFA_TOKENIZER`）**: 平坦な JSON オブジェクト文法を固定 **51 状態** で表現し、最大 262,144 語彙の遷移シグネチャが同一なトークンを `token_class`（`uint16_t`）へ同値クラス圧縮して 32 KiB 以下に収める。各状態から受理状態（`Done = 18`）までの最短トークン数 `min_tokens_to_accept` による到達可能性フィルタと、Draft 側の DFA 許可優先選択（`use_dfa_draft`）も備える。
- **Fail-Closed とホスト退避**: `InWgpSamplingFallbackReason` として 11 種の理由（LDS 超過、DFA 表超過、DRY ハッシュ表オーバーフロー、デッドエンド、非有限候補のみ等）を定義。起動前・実行時のいずれでも安全側へ倒し、`fallback_to_host = 1` でホストへ制御を戻す。

### 5.3 マルチリクエスト Batch Decode（`SHELF_MCU_BATCH_DECODE=1`, `c=1..16`）

**対象**: 単一 GPU・純粋 Decode（2〜16 要求、`SHELF_MCU_BATCH_DECODE_MIN_ROWS=1` で 1 要求も含む）・KV dtype `ROTG4` / `BF16` / `FP8_E4M3`。
**主要ファイル**: `src/shelf/models/qwen4/model/mcu_batch_decode.hip`, `mcu_batch_decode_megakernel.hip`, `mcu_batch_decode_m16_megakernel.hip`, `mcu_batch_lm_head.hip`, `src/shelf/runtime/continuous_batcher.cpp`。

単一要求の 5 行専用 Verify は HC の高速演算を 5 行まで使う。それ以外では `kQwen4_35bHcFastMaxM` を使う。通常の Verify と MCU の Batch Decode、Batch MTP の Verify は 4 行以下の BF16 注入部分和と HC の高速演算を共有する。Batch MTP の Verify では検証行数を使う。ドラフト専用の重みと作業領域は別に扱う。線形演算の K 分割数は MCU の実行グリッドから求める。

- **カーネル経路の分離（単一動的グリッド HSACO）**:
  - 1〜4 行: `detail/mcu_verify_body.h` を `mcu_verify_megakernel.hip` と共有する `qwen4_batch_decode` HSACO（`dotM<1..4>`・40 層の HC 融合・VGPR=120）。共有 WGP では 128 CTA、隔離時は 124 CTA で動的実行し、`c=1` ROTG4 は 64 分割スカラー経路で両グリッド同一の縮約順を保つ。
  - 5〜16 行: 16 行 WMMA 経路の単一動的グリッド `qwen4_batch_decode_m16` HSACO（共有 128 CTA / 隔離 124 CTA）。
- **3 種の出力層テールモード（`BatchTailMode`）**:
  1. `HeadScreenExl3`: 6 bpw EXL3 LM Head + Bit3 HeadScreen（5〜16 行は WMMA、`max_unique ≤ 1024`）
  2. `Int8W32` は 1〜4 行でスカラー、5〜16 行で WMMA を使う（最大 216 CTA）。LM Head から次トークン決定へは連鎖カウンターで同期する。
  3. `HipBackboneOnly`: 貪欲以外等はバックボーンのみ MCU 実行し、出力層を通常 HIP 経路へ委譲
- **自律複数歩ループ（`SHELF_MCU_BATCH_BURST`, 既定 16 / 上限 32）**: `shelf_gpu_mcu_qwen4_35b_batch_decode_loop_step` が各歩末尾で argmax 確定・出力リング書込・次歩のトークン／位置／PLE 履歴更新を 1 CTA で実行し、`kMcuNodeMtpLoopBranch` でループバックする。いずれかの行が EOS・生成上限・KV 予約上限・デバイスエラーに到達した時点で全行を安全に停止する。
- **欠番スロット分離と Banker ページ予約**:
  - 物理スロット `0..15` を `active_mask` と密配列 `row_slots[]` で管理し、世代ハンドル `request_handle_key` 変更時の出力リング初期化と、全行の KV ページ非重複（`batch_pages_disjoint`）を検証する。
  - `ContinuousBatcher` 側では、複数歩バースト起動前に全行の残余長・空きページ数・`KVAdmissionPolicy::BankerSafe` の安全性を満たす最大歩数 `safe_steps` を算出し、`reserve_sequence_append` で先行予約。完了後は実際の `steps_done` に応じて未使用ページを `spec_trim_kv_to_position` で返却する（エラー時は全行ロールバック）。

### 5.4 TP=2 0-Host P2P AllReduce 融合経路（`SHELF_MCU_TP_P2P=1`）

**主要ファイル**: `include/shelf/components/gpu_mcu/p2p/p2p_barrier_abi.h`, `src/shelf/components/gpu_mcu/p2p/p2p_allreduce_mcu.hip`, `p2p_ring_setup.hip`, `src/shelf/models/qwen4/model/mcu_tp_p2p.hip`, `src/shelf/runtime/tp/hip_peer_tp_transport.hip`。

小バッチ（1〜4 行 × hidden ≤ 2048 の BF16 = **4〜16 KiB**）の TP=2 AllReduce を、ホスト同期・RCCL なしで実行する。

- **Fine-grained P2P と `SCOPE_SYS` 命令**: 双方向 P2P 有効化の上、通信バッファ（4 スロットリング）と 64 B キャッシュライン分離フラグを `hipDeviceMallocFinegrained`（PCIe BAR1 経由のシステム可視 VRAM）に配置。送信側は `global_store_b128 ... scope:SCOPE_SYS` + `s_wait_storecnt 0` + `RELEASE/SYSTEM` フラグ書込、受信側は `ACQUIRE/SYSTEM` ポーリング（64 ポールごとに `abort_flag` 検査、タイムアウト時は全 peer へアボート伝播）→ `global_load_b128 ... scope:SCOPE_SYS` を実行する。
- **4 種のワンショット融合カーネル（`<<<rows, 256>>>`）**: `Plain` / `ResidualAdd` / `HyperApply (hc=4)` / `HyperApplyRmsNorm (hc=4)`。`has_moe_combine != 0` 時は送信前に routed + shared expert の合成まで CTA 内で融合する。
- **永続デーモンによるオーバーラップ実行**: `shelf_gpu_mcu_p2p_persistent_daemon`（Control stream 上に 1 CTA 常駐）と `shelf_gpu_mcu_p2p_overlap_worker` により、Qwen4 TP=2 の 40 層 × 2 = 80 ラウンドをホスト非介入で通信・計算オーバーラップ実行する経路（`run_qwen4_tp2_mcu_overlap_chain`）も実装されている。

### 5.6 `shelf-server` の `c=1` GPU-MCU MTP 動的切替ブリッジ

`src/shelf/engine/serve.hip` の `ServeController::Impl::try_mtp_c1_mcu_step` が、サービング中に GPU-MCU MTP と通常／バッチ経路を安全かつ動的に切り替える。

- **発動条件**: 単一 GPU、純粋 `c=1`（`active.size() == 1 && pending_prefill.empty() && inflight.empty()`）、`K ∈ {2, 3, 4}`（自律ループ、単発 Verify は `K ∈ {1..4}`）、Greedy または対応確率サンプリング（Gumbel-Max カップリング・Presence Penalty 含む）、langmix / logit_bias / 非対応制約なし、残余トークンおよび thinking / prefix capture 境界を満たす場合のみ発動。
- **応答性ガード**: `ScopedMcuMtpBurstGuard` が 1 回の `step()` あたり自律反復回数を `SHELF_MCU_SERVE_MTP_BURST`（既定 8、範囲 1..256）に制限し、`ScopedMcuStopTokensGuard` が thinking 終了トークン等を一時登録して思考境界の踏み越しを防ぐ。
- **排他と解放ポイント**: 新規リクエスト到着（`c=1 → c≥2`）、Pending Prefill 実行前、リクエスト完了／キャンセル、エラー・フォールバック、非 MTP バッチ実行時（`executor.hip` の `release_resident_mcu_mtp()`）に必ず常駐 FSM を停止・解放する。そのため `SHELF_MCU_MTP=2` と `SHELF_MCU_BATCH_DECODE=1` を同時指定しても同一 Executor 内で相互排他的に共存できる。
- **異常時の Quarantine**: `stop_mcu_mtp` に失敗した場合は `exit_requested = true` とし、全 active シーケンスを `mark_poisoned()` して隔離、以後の `admit()` を拒否する。

---

## 6. ライフサイクル・安全契約・ビルド検証

### 6.1 起動・停止・多段ワークスペース保持契約

常駐 GPU カーネルは、ホストが誤って VRAM アリーナや AQL キューを先に解放すると GPU ページフォルトやハングを引き起こす。`shelf` では以下の厳格な寿命契約を全レイヤで貫徹している。

1. **起動確認（`GpuMcuFsm::start`）**: AQL 投入前に `started = 2`（`kLaunchPending`）をセットし、デバイスが LDS 初期化完了後に `started = 1` を公開するまで最大 2,000 ms 待機する。未起動タイムアウト時は `poisoned_ = true` とする。
2. **実行タイムアウト**　バッチデコードは 15 秒、単一系列 MTP は 10 秒、バッチ MTP は 20 秒。超過または非ゼロの結果コードで停止処理へ移行する。
3. **停止確認とキュー排出（`GpuMcuFsm::stop`）**　ワーカーキューの完了シグナルを確保してから `stop_requested = 1` を release で公開する。制御 CTA は終了直前にワーカーキューへ `BARRIER_AND` を発行し、退役の目標位置と発行済みフラグを公開する。ホストは `started == 0` を最大 5 秒待ち、失敗時は `poisoned_ = true` にしてもう一度 5 秒待つ。続いて制御キューの排出とワーカー側の完了・退役を順に確認する。ワーカー側が未発行の場合のみ、停止確認後にホストが代わって発行する。
4. **停止未確認時の解放拒否（多段保持）**:
   - `GpuMcuFsm::shutdown` / `~GpuMcuFsm`: 停止未確認なら一切解放せず早期リターン。
   - `McuBatchDecodeRuntime` / `McuMtpVerifyRuntime` / `McuBatchMtpRuntime` / `McuMoeDeviceRuntime`: `fsm.valid()` が真のままなら全 VRAM・コードオブジェクト・キュー・CU パーティション・ホスト構造体を保持。
   - `executor_shutdown` / `ComputeSession::shutdown` / `~ComputeSession`: 下位の `release_resident_decode()` が失敗した場合は GPU セッションとアリーナを解放せず保持してエラーを返す。
5. **有限ストリーム同期と生 AQL 引数ガード**:
   - 常駐セッションはデバイスごとに完了イベントを所有し、転送のたびに `GpuMcuStreamWait::wait` で再記録する。最初の 32 マイクロ秒は `hipEventQuery` で完了を確認し、その後は 2～50 マイクロ秒の範囲で待機間隔を延ばす。正常終了時にイベントを破棄する。期限超過や致命的な照会エラーでは完了を確認できないため、イベントの再利用と破棄を避け、転送先を保持して再起動を拒否する。
   - 生 AQL ホスト投入は `validate_aql_kernarg_buffer` / `prepare_and_build_aql_packet` / `submit_host_checked` により `kernarg_segment_size`（連鎖時は `kAqlChainedKernargMinBytes`（416 バイト） を含む）・`hidden_args`・`kernel_object` を CPU 側で事前検証してからリングへ書き込む。

### 6.2 HSACO 静的埋め込みと `spill=0` 強制

- **ビルド埋め込み（`cmake/gpu_mcu/substrate.cmake`, `cmake/targets.cmake`, `embed.cmake`）**: 合計 **30 個の単独 `.elf.hsaco`**（`shelf_gpu_mcu` の `worker_image.cpp` へモデル非依存／汎用ブロック 15 個＋`p2p_ring_setup.hip` へ `p2p_allreduce_mcu` 1 個、`shelf_qwen4` の `mcu_worker_images.cpp` へ Qwen4 メガカーネル 4 個＋`mcu_batch_mtp.hip` へ `qwen4_batch_mtp_draft` 1 個、`shelf_mistral5_model` の `mcu_v2/worker_images.cpp` へ Mistral 5 8 個、`shelf_models` の `muse_glimmer/model/mcu_worker_images.cpp` へ MuseGlimmer 1 個）を `-x hip --cuda-device-only --no-gpu-bundle-output -DSHELF_GPU_MCU_HSACO=1 --offload-arch=gfx1201` でビルドし（`micro_fsm` は `-Os`、他は `-O3`）、`alignas(64)` の C++ バイト配列 `.inc` として静的埋め込みする。`*_g124` / `*_g128` の二重 HSACO は動的グリッド対応により一本化済みで、全イメージパスは `build/gpu_mcu_images.txt` へ出力される。
- **レジスタスピルゼロ検査（`tools/check_kernel_spills.py`）**: 全製品 `.hip.o` および `gpu_mcu_images.txt` の全 `.hsaco` を `llvm-readelf --notes` で解析し、全カーネルについて以下 4 条件を CI / ビルドゲートで強制する。
  - `.vgpr_spill_count == 0`
  - `.sgpr_spill_count == 0`
  - `.private_segment_fixed_size == 0`
  - `.uses_dynamic_stack == false`

### 6.3 Lean 4 形式検証と信頼性テスト群

`formal/gpu_mcu/` では、Mathlib 不使用の **Lean 4 v4.36.0** により GPU-MCU の安全契約を CPU 単体で機械証明している（詳細は [gpu_mcu_formal_verification.md](../developer/gpu_mcu_formal_verification.md) を参照）。

- **Stage A（実行基盤）**: `Constants`（5 定理）、`AqlRingSafety`（16 定理）、`WraparoundArith`（8 定理）、`CuPartitionCoop`（11 定理）、`PlanAndAbiChecker`（10 定理）。
- **Stage B（応用機能）**: `P2pBarrierSafety`（22 定理）、`MultiReqSlotSafety`（22 定理）、`InWgpSamplingSafety`（16 定理）。
- **公開定理 計 110 件**（Stage C 含む全 135 件、＋内部補題 32 件）に対し `AxiomAudit.lean` と `tools/check_lean_hygiene.py --axioms` が `sorry=0`、`unsafe/extern/implemented_by=0`、許可公理 `{propext, Classical.choice, Quot.sound}` のみを強制する。
- ネイティブ検証 CLI `shelf-mcu-cert`（`verify`, `verify-batch`, `check-p2p`, `check-multireq`, `check-sampling`, `constants`）は受理時に各安全性定理の成立を保証する（`checkPlan_sound`, `checkStageB_sound`）。

**単体・結合テスト群（`cmake/tests.cmake` 登録、全 19 テスト）**:
- **CPU 必須（4〜5 件）**: `test_gpu_mcu_chain_contract`, `test_gpu_mcu_in_wgp_sampling_cpu`, `test_gpu_mcu_multireq_cpu`, `test_gpu_mcu_lean_static`（および `lake` 存在時の `test_gpu_mcu_lean_verify`）
- **1-GPU（12 件）**: `chained_launch`, `doorbell_coalesce`, `scalar_cache`, `chained_perf`, `moe_dynamic`, `qwen4_moe_exl3_layer`, `exl3_dotm`, `qsa_split`, `in_wgp_sampling_gpu`, `shared_wgp_gpu`, `multireq_gpu`, `test_serve_c1_mcu_mtp_bridge_gpu`
- **2-GPU（2 件）**: `test_gpu_mcu_p2p_barrier_gpu`, `test_gpu_mcu_p2p_tp2_qwen4_gpu`

---

## 7. ソースコード構成マップ

| 区分 | 主なファイルパス | 役割 |
|---|---|---|
| **Public ABI / 基盤ヘッダ** | `include/shelf/components/gpu_mcu/infrastructure/` (`aql.h`, `retained_packet.h`, `mcu_chain.h`, `cu_partition.h`, `worker_runtime.h`, `completion.h`, `device_completion.h`, `worker_image.h`, `fsm_worker.h`, `wall_clock.h`) | AQL・Doorbell・Chain・CU 分割・共有／隔離グリッド自動選択・完了同期・HSACO ビュー |
| **実行契約・バインディング** | `include/shelf/components/gpu_mcu/execution/` (`fsm_contract.h`, `micro_fsm.h`, `persistent_session.h`, `shadow_ngram.h`, `multi_req_batch_abi.h`, `multi_req_batch_options.h`), `binding/` (`kernarg_source_contract.h`, `plan_binding_contract.h`) | FSM 命令セット・常駐セッション共通ヘルパー・共通 Shadow N-gram・マルチリクエストスロット契約・動的バインディング |
| **P2P / Sampling ABI** | `include/shelf/components/gpu_mcu/p2p/` (`p2p_barrier_abi.h`, `p2p_allreduce_mcu.h`), `sampling/` (`in_wgp_*.h`), `workers/moe_worker_abi.h` | P2P バリア・Presence/DRY/JSON DFA・汎用 MoE/EXL3 ワーカー引数 ABI（`shelf_gpu_mcu_abi` INTERFACE 経由でカーネル層へ公開） |
| **基盤・FSM 実装** | `src/shelf/components/gpu_mcu/infrastructure/` (`aql.hip`, `cu_partition.hip`, `worker_runtime.hip`, `worker_image.cpp`, `worker_probe.hip`, `wall_clock.cpp`), `execution/` (`micro_fsm.hip`, `persistent_session.hip`, `detail/micro_fsm_*.h`, `detail/mcu_log.h`) | HSA/HIP 操作、共有／隔離 WGP 構築、常駐 FSM 本体、共通セッション管理、In-WGP ルーター |
| **P2P 実装** | `src/shelf/components/gpu_mcu/p2p/` (`p2p_ring_setup.hip`, `p2p_allreduce_mcu.hip`) | BAR1 P2P リング構築、ワンショット融合・永続デーモンカーネル |
| **モデル・推論ランタイム統合** | `src/shelf/models/qwen4/model/` (`mcu_worker_images.cpp`, `mcu_mtp_verify.hip`, `mcu_batch_decode.hip`, `mcu_batch_mtp.hip`, `mcu_tp_p2p.hip`), `src/shelf/engine/serve.hip`, `src/shelf/runtime/continuous_batcher.cpp` | Qwen4 HSACO アクセサ、MTP 自律ループ、Batch Decode、Batch MTP、TP=2 オーバーラップ、`shelf-server` 切替、Banker 予約 |
| **専用メガカーネル・ABI** | `include/shelf/kernels/arch/mcu_arch_abi.h`, `include/shelf/models/qwen4/kernels/qwen4_35b/` (`megakernel.h`, `mtp_draft_megakernel.h`, `mcu_symbols.h`, `mcu_batch_mtp_abi.h`, `mcu_qwen4_abi.h`), `src/shelf/models/qwen4/kernels/qwen4_35b/` (`detail/mcu_verify_body.h`, `mcu_verify_megakernel.hip`, `mtp_draft_megakernel.hip`, `mcu_batch_decode_megakernel.hip`, `mcu_batch_decode_m16_megakernel.hip`, `mcu_batch_mtp_draft.hip`, `mcu_batch_lm_head.hip`) | Arch / Qwen4 専用シンボル・Batch MTP ABI・動的グリッド Verify / Draft / Batch Decode / Batch MTP / Batch LM Head カーネル群 |
| **ビルド・検証・形式証明** | `cmake/gpu_mcu/` (`substrate.cmake`, `embed.cmake`), `tools/check_kernel_spills.py`, `scripts/check_mcu_hsaco_static_safety.py`, `tools/check_lean_hygiene.py`, `formal/gpu_mcu/` | HSACO の生成と埋め込み、`spill=0`・静的常駐検査、Lean 4 証明と `shelf-mcu-cert` |

---

## 8. 環境変数リファレンス

### 8.1 公開環境変数（`docs/user/env_vars.md` 準拠）

| 環境変数 | 既定値 | 説明 |
|---|---:|---|
| `SHELF_MCU_SHARED_WGP` | `0` | `1` で WGP 0 を Control / Worker 共有（64 CU / 128 CTA）。単独では GPU-MCU を有効化しない |
| `SHELF_MCU_MTP` | `0` | `1` で Qwen4-35B-A3B 単一 GPU の MTP 検証を GPU-MCU 実行、`2` で Draft→Verify 自律ループを有効化 |
| `SHELF_MCU_SERVE_MTP_BURST` | `8` | `shelf-server` で `SHELF_MCU_MTP=2` 自律ループがホストへ戻るまでの最大反復数（1〜256） |
| `SHELF_MCU_MTP_DYN_K`（別名 `SHELF_MTP_DYN_K`） | 自動（`c=1` 自動時 `1` / 明示 `--mtp-drafts` 時 `0`） | `SHELF_MCU_MTP=2` のマージンに応じた早期 Verify 打切りを制御（`0` で強制無効・自動時は固定 `K=2`、`1` で強制有効） |
| `SHELF_MCU_DRAFT_HOT` | `16` | 自律ループのドラフト HeadScreen で再評価する語彙ブロック上限（4〜64） |
| `SHELF_MCU_BATCH_DECODE` | `0` | `1` で Qwen4-35B-A3B 単一 GPU の純粋デコード（2〜16 要求）を GPU-MCU 実行 |
| `SHELF_MCU_BATCH_DECODE_MIN_ROWS` | `2` | `1` 指定で単一要求（1〜16 要求）もバッチデコード対象に含める |
| `SHELF_MCU_BATCH_BURST` | `16` | バッチデコードの GPU 内自律連続生成上限（1〜32） |
| `SHELF_MCU_BATCH_MTP_BURST` | `8` | バッチ MTP の GPU 内自律連続ラウンド上限（1〜16） |
| `SHELF_MCU_BATCH_MTP_NGRAM` | 未設定 | バッチ MTP のスロット別 GPU 内 Shadow N-gram 制御（`0`=無効 / `1`=履歴がある最大 16 件で有効 / 未設定時は `SHELF_MCU_MTP_NGRAM` を継承し、自動設定では履歴がある 1～4 件で有効） |
| `SHELF_MCU_DRY_MULTIPLIER` / `_BASE` / `_ALLOWED_LENGTH` / `_LAST_N` | `0` / `1.75` / `2` / `0` | GPU-MCU MTP における In-WGP DRY ペナルティ設定 |
| `SHELF_MCU_JSON_DFA_TOKENIZER` | 未設定 | In-WGP 平坦 JSON オブジェクト制約生成用の `tokenizer.json` パス |
| `SHELF_MCU_SAMPLING_CHECK` / `_DUMP_PLAN` | `0` / 未設定 | CPU 全語彙リプレイ照合（VRAM +256 MiB）／Lean 検証用 JSON 計画ダンプ |
| `SHELF_MCU_TP_P2P` | `0` | `1` で TP=2 BF16 ワンショット AllReduce（1〜4 行・幅 2048 以下）に GPU-MCU 融合経路を使用 |
| `SHELF_MCU_MOE_DYNAMIC` | `0` | `1` で対応 EXL3 MoE ディスパッチを GPU-MCU へ委譲 |

**代表的な運用組み合わせ例**:
- 単一 GPU 最速 MTP（共有 WGP + 自律ループ + Dynamic K）:
  `SHELF_MCU_SHARED_WGP=1 SHELF_MCU_MTP=2 SHELF_MCU_MTP_DYN_K=1`
- `shelf-server` での `c=1` MTP と `c=2..16` バッチデコード併用:
  `SHELF_MCU_SHARED_WGP=1 SHELF_MCU_MTP=2 SHELF_MCU_BATCH_DECODE=1 SHELF_MCU_SERVE_MTP_BURST=8`
- 2 GPU TP=2 P2P 融合 AllReduce:
  `SHELF_MCU_TP_P2P=1`

### 8.2 開発・チューニング用の詳細環境変数

| 環境変数 | 既定値 | 対象・用途 |
|---|---:|---|
| `SHELF_MCU_MTP_TH1` / `SHELF_MCU_MTP_TH3` | `1.0` / `3.0` | `SHELF_MCU_MTP_DYN_K` の最初のドラフトと、それ以降のドラフトに使うしきい値 |
| `SHELF_MCU_MTP_NGRAM_MAX_DRAFTS` | 未設定 | 単一要求の Greedy で Shadow による基本 K 超過を明示的に許可する。上限と履歴の扱いは [MTP の契約](../developer/mtp.md) を参照 |
| `SHELF_MCU_MTP_NGRAM` / `_REP` / `_EXT` / `_FULL` / `SHELF_MCU_NGRAM_STATS` | 未設定（オンライン N-gram に連動） / `6` / `5` / `8` / 未設定 | Shadow N-gram 有効化、replace / extend / full-skip 最小一致長、統計出力 |
| `SHELF_MCU_MTP_TOP2_TREE` / `SHELF_MCU_TOP2_TH` / `_TH1` / `_PROBE` / `_STATS` | `0` / `1.0` / `2.0` / `0` / 未設定 | Top-2 ミニツリー Verify 有効化、d0 / d1 閾値、プローブ・統計出力 |
| `SHELF_MCU_FAST_AQL_POLICY` / `SHELF_MCU_CHAIN_MAX_ROWS` / `SHELF_MCU_DOORBELL_BATCH` | `0` / `32` / `1` | 動的 MoE の AQL メモリポリシー、Chain 最大行数、Doorbell バッチ数 |
| `SHELF_MCU_QSA_SPLITS` / `SHELF_MCU_OUT_PROJ_SPLITS` / `SHELF_MCU_SHARED_SPLITK` | `0`（自動） / `4` / `4` | 動的 MoE 連鎖経路の分割数上書き |
| `SHELF_MCU_DISABLE_GDN_CHAIN` / `_QSA_CHAIN` / `_SUBBLOCK` / `SHELF_MCU_SUBBLOCK_MAX_ROWS` | 未設定 / `1` | 動的 MoE 連鎖・サブブロック経路の個別無効化と最大適用行数 |

## 9. Mistral 5 非協調 AQL GPU-MCU v2 制御プレーン

Mistral 5 では既存最速カーネル群を 128-CTA スカラー協調カーネルへ書き直さず、非協調 HSACO 8 モジュール（`m5_ops`・`m5_moe`・`m5_gdp`・`m5_dsa`・`m5_tp`・`m5_mtp`・`m5_ext_linear`・`m5_ctrl`）として埋め込み、WGP 0 共有（`shared_wgp=1`）の常駐 `micro_fsm` から直接 AQL パケットを投入する。

- **既定と切替**: `SHELF_MISTRAL5_MCU=0`（既定 OFF、`--mistral5-mcu on` または `SHELF_MISTRAL5_MCU=1` で有効化）。無効時は MCU セッションや計画用 VRAM を確保しない。通常経路と共用する P2P カーネルでも、システムスコープのフェンスには `__MEMORY_SCOPE_SYSTEM` を使う。
- **計画登録と上限・FSM 最適化**: 初回ステップ時に `ScopedKernelLaunchRecorder` が既存 `run_rank_chunk` / `run_mtp_rank_chunk` のディスパッチ列と AMDHSA COV5 明示引数を記録し、遅延バリアント登録（上限 128、Lean 4 から生成した定数 `kVerifiedMcuMaxVariants=128` 準拠、満杯時は自動 `reset_plan_cache()` と世代更新で安全に再利用）を行う。引数は事前に作成した領域を直接参照する（`kMcuKernargSourceDirect`）。AQL パケットのテンプレートは 128 エントリ・8 KiB の LDS に必要時に読み込む（`template_source=2`）。独立ノード間では選択的に `kMcuNodeNoBarrier` を使う。間接分岐は計画の先頭以上、終了位置未満に限定し、`0xffff` は終了を表す。追加 VRAM は 1 ランク当たり約 7.44 MiB（上限 16 MiB/rank 以下）。
- **制御カーネルと自律 AR / MTP / GPU サンプリング**: 16 KiB 細粒度 P2P 制御領域（`M5FgCtrlAux`、4 スロット × 4 KiB ピンポン）上で、13 本の非協調 `m5_ctrl` カーネルが`SCOPE_SYS` 書き込みにより TP=2 統合（Top-1 / Top-2 マージン / MaxValidate / BarrierOnly / BcastTokens）と制御遷移を担う。
  - **自律 AR**: `shelf_gpu_mcu_m5_ar_step_advance` が EOS・最大ステップ・境界到達を判定し、`kMcuNodeWaitChain` + `kMcuNodeMtpLoopBranch` で自律 AR バースト（既定最大 8 ステップ、待機中 prefill あり時は 1 ステップ制限）を実行する。
  - **自律 MTP（`K=1..3` / `Dyn-K`・バッチ `c=1..32`）**: 単一スロットおよびバッチ MTP で Draft → Verify → Accept 長確定 → 単一ディスパッチ多層 GDP コミット・ロールバック → `Dyn-K` EMA 更新・早期打ち切りまでを GPU 内で完結させ、ラウンド間のホスト同期を省いた自律 MTP ループを実行する。`rows > 32` の EXL3 非融合線形等、未対応形状は自動で `MCU=0` へフォールバックする。
  - **GPU サンプリング結合**: 1 段／2 段 Gumbel-Max Min-P（公式推奨 `T=1.0, top_p=1.0, min_p=0.005` 含む）を AR と MTP で実行する。Radix Top-P は AR が対象で、TP=2 でロジットの集約領域を拡張するときは、旧アドレスを記録した両ランクの Top-P 計画を破棄する。
- **Watchdog 契約**: `Device < Host` の三重 Watchdog（`abort_device->flag`・`wall_clock64()` の 3/4 ホスト期限・ポーリング回数上限）で異常を検出する。転送失敗やタイムアウト時は該当ランクを再利用不可にし、ホスト側の共有フラグで対向ランクに中断を通知する。未対応形状へのフォールバックと区別し、以後の推論とリセットを拒否する。全ランクの停止と `safe_to_free()` を確認してから通信領域を解放する。完了を確認できない場合はプロセス終了まで関連リソースを保持する。
