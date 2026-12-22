import ShelfMcu.SyncIr
import ShelfMcu.AqlProtocolSafety

/-!
# ShelfMcu.SlotReuseSafety

AQL `kernarg` スロット・リングスロット・P2P 共有バッファの寿命と再利用安全性、
および RDNA4 スカラーデータキャッシュ（K$）無効化（`s_dcache_inv` + `s_wait_kmcnt 0x0`）の
順序規約を機械証明する。
-/

namespace ShelfMcu.SlotReuseSafety

open ShelfMcu.SyncIr
open ShelfMcu.AqlProtocolSafety

/-- 2 回連続ディスパッチの再利用サイクル（Acquire 観測＋`s_dcache_inv`＋再発行＋`done`）。 -/
def aqlReuseCycleProg : Prog :=
  rdna4AqlCommitDispatchProg ++ [
    .observeSlotFree .cp .mcuCtrl .system .acquire .aqlReadIdx,
    .invScalarCache,
    .scalarLoad .aqlReadIdx
  ] ++ rdna4AqlCommitDispatchProg ++ [.publishDone .mcuCtrl .host .system .release]

/-- 不変条件 3a: `kernargBound = false`（空きスロット未観測）の状態からの `writeKernarg` は
    常に `.error .kernargNotBound` で拒否される。 -/
theorem no_kernarg_overwrite_before_acquire (s : ProtoState)
    (hUnbound : s.kernargBound = false) :
    execStmt s (.writeKernarg .aqlKernargSlot) = .error .kernargNotBound := by
  simp [execStmt, hUnbound]

/-- 不変条件 3b: `observeSlotFree`（CP からの `read_index` `Acquire(System)` または
    ワーカーからの完了通知 `Acquire(Device)`）のみが `kernargBound` を再取得し、
    同時に RDNA4 K$ 鮮度フラグ `scalarCacheStale` を立てる。 -/
theorem observe_slot_free_rebinds_kernarg (s : ProtoState) :
    execStmt s (.observeSlotFree .cp .mcuCtrl .system .acquire .aqlReadIdx) =
      .ok { s with
        aqlSlot := .free
        kernargBound := true
        kernargWritten := false
        scalarCacheStale := true } := rfl

/-- 不変条件 3c: Doorbell 通知直後（`aqlSlot = .doorbellRung`）から `observeSlotFree` を経ずに
    次の `writeAqlInvalid` を試みると必ず拒否される。 -/
theorem no_aql_reuse_without_free_slot (s : ProtoState)
    (hRung : s.aqlSlot = .doorbellRung) :
    execStmt s (.writeAqlInvalid .aqlPktDw0) =
      .error (.invalidAqlPhase .free .doorbellRung) := by
  simp [execStmt, hRung]

/-- 不変条件 3d: ピア世代の `Acquire(System)` 観測が完了していない（`p2pBuf ≠ .peersObserved`）
    状態での `p2pLoadPayload` は常に拒否される。 -/
theorem no_p2p_read_before_peer_acquire (s : ProtoState)
    (hNotObs : s.p2pBuf ≠ .peersObserved) :
    execStmt s (.p2pLoadPayload .system) =
      .error (.invalidP2pPhase .peersObserved s.p2pBuf) := by
  unfold execStmt
  cases hB : s.p2pBuf with
  | peersObserved => exact False.elim (hNotObs hB)
  | idle => rfl
  | payloadSent => rfl
  | payloadVisible => rfl
  | signalPublished => rfl
  | aborted => rfl

/-- 不変条件 3e: 還元バリアで `.idle` へ戻る前（`p2pBuf ≠ .idle`）の次ラウンド
    `p2pStorePayload` は常に拒否される。 -/
theorem no_p2p_reuse_before_reduce_barrier (s : ProtoState)
    (hNotIdle : s.p2pBuf ≠ .idle) (nt : Bool) :
    execStmt s (.p2pStorePayload .system nt) =
      .error (.invalidP2pPhase .idle s.p2pBuf) := by
  unfold execStmt
  cases hB : s.p2pBuf with
  | idle => exact False.elim (hNotIdle hB)
  | payloadSent => rfl
  | payloadVisible => rfl
  | signalPublished => rfl
  | peersObserved => rfl
  | aborted => rfl

/-- 不変条件 3f: `Acquire` 観測後は `invScalarCache`（`s_dcache_inv` + `s_wait_kmcnt 0x0`）を
    実行するまで `scalarLoad` が拒否される。 -/
theorem scalar_load_requires_dcache_inv_after_acquire (s : ProtoState) (place : Place)
    (hStale : s.scalarCacheStale = true) :
    execStmt s (.scalarLoad place) = .error .scalarCacheNotInvalidated := by
  simp [execStmt, hStale]

/-- 2 連続ディスパッチの再利用サイクル（Acquire + K$ 無効化 + 再発行 + `done`）の健全性定理。 -/
theorem aql_reuse_cycle_sound :
    ∃ s', execProg {} aqlReuseCycleProg = .ok s' ∧
      s'.aqlSlot = .doorbellRung ∧
      s'.pendingDoorbell = 0 ∧
      s'.donePublished = true ∧
      s'.scalarCacheStale = false := by
  refine ⟨{ aqlSlot := .doorbellRung
            kernargBound := false
            kernargWritten := false
            storeCntDrained := false
            pendingDoorbell := 0
            donePublished := true
            p2pBuf := .idle
            scalarCacheStale := false
            fsmPhase := .running }, rfl, rfl, rfl, rfl, rfl⟩

/-- 反例拒否: 1 回目の発行完了後、`observeSlotFree` なしで直ちに `writeKernarg` を行うと拒否される。 -/
theorem premature_kernarg_reuse_rejected :
    execProg {} (rdna4AqlCommitDispatchProg ++ [.writeKernarg .aqlKernargSlot]) =
      .error .kernargNotBound := rfl

/-- 反例拒否: `observeSlotFree` 直後に `invScalarCache` を省いて `scalarLoad` を行うと拒否される。 -/
theorem stale_scalar_load_rejected :
    execProg {} (rdna4AqlCommitDispatchProg ++ [
      .observeSlotFree .cp .mcuCtrl .system .acquire .aqlReadIdx,
      .scalarLoad .aqlReadIdx
    ]) = .error .scalarCacheNotInvalidated := rfl

/-- 反例拒否: ピア世代未観測での `p2pLoadPayload` は拒否される。 -/
theorem premature_p2p_load_rejected :
    execProg {} [
      .p2pStorePayload .system false,
      .fence .worker .peerGpu .system .release,
      .p2pLoadPayload .system
    ] = .error (.invalidP2pPhase .peersObserved .payloadVisible) := rfl

/-- 反例拒否: 還元バリア前の次ラウンド `p2pStorePayload` は拒否される。 -/
theorem premature_p2p_store_reuse_rejected :
    execProg {} [
      .p2pStorePayload .system false,
      .fence .worker .peerGpu .system .release,
      .ctaBarrier,
      .atomicStore .worker .peerGpu .system .release .p2pPeerFlag,
      .atomicPollUntil .peerGpu .worker .system .acquire .p2pMyFlag true,
      .ctaBarrier,
      .fence .peerGpu .worker .system .acquire,
      .p2pLoadPayload .system,
      .p2pStorePayload .system false
    ] = .error (.invalidP2pPhase .idle .peersObserved) := rfl

theorem spoofed_slot_observation_rejected (s : ProtoState) :
    execStmt s (.observeSlotFree .mcuCtrl .mcuCtrl .workgroup .acquire .aqlReadIdx) =
      .error (.invalidActors .mcuCtrl .mcuCtrl) := rfl

end ShelfMcu.SlotReuseSafety
