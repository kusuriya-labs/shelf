import ShelfMcu.SyncIr
import ShelfMcu.AqlRingSafety

/-!
# ShelfMcu.AqlProtocolSafety

GPU-MCU の AQL パケット発行プロトコル（`kernarg` → `INVALID` → Body → 32-bit `dw0` `Release(System)`
→ `write_index` `Release(System)` → `s_wait_storecnt 0` → 64-bit `Relaxed(System)` HW Doorbell
→ `done` 公開）の順序安全性と、承認済み RDNA4 最適化ローワリングの健全性を機械証明する。
-/

namespace ShelfMcu.AqlProtocolSafety

open ShelfMcu.SyncIr
open ShelfMcu.AqlRingSafety

/-- RDNA4 の公開手順。命令列、HIP の組み込み関数、ISA 契約は同じ値を参照する。 -/
structure CommitSpec where
  scope : MemScope
  dw0Width : Nat
  dw0Order : MemOrder
  indexOrder : MemOrder
  bellOrder : MemOrder
  waitBeforeBell : Bool
  deriving DecidableEq, Repr

def rdna4 : CommitSpec := ⟨.system, 32, .release, .release, .relaxed, true⟩

def CommitSpec.publish (c : CommitSpec) : Prog := [
  .publishAqlDw0 .mcuCtrl .cp c.scope c.dw0Order c.dw0Width,
  .storeWriteIdx .mcuCtrl .cp c.scope c.indexOrder
]

def CommitSpec.notify (c : CommitSpec) : Prog :=
  (if c.waitBeforeBell then [.waitStoreCnt] else []) ++
    [.ringDoorbell64 .mcuCtrl .cp c.scope c.bellOrder]

def dispatchStage : Prog := [
  .writeKernarg .aqlKernargSlot,
  .writeAqlInvalid .aqlPktDw0,
  .writeAqlBody .aqlPktBody true
]

def rdna4AqlCommitDispatchProg : Prog :=
  dispatchStage ++ rdna4.publish ++ rdna4.notify

def rdna4AqlStopBarrierProg : Prog :=
  [.writeAqlInvalid .aqlPktDw0, .writeAqlBody .aqlPktBody false] ++
    rdna4.publish ++ rdna4.notify

/-- 通知を保留したまま次の空きスロットに発行し、最後にまとめて通知する。 -/
def deferredDispatch : Prog := dispatchStage ++ rdna4.publish

def rdna4CoalescedFlushAndDoneProg : Prog :=
  deferredDispatch ++ [.observeSlotFree .cp .mcuCtrl .system .acquire .aqlReadIdx] ++
    deferredDispatch ++ rdna4.notify ++ [.publishDone .mcuCtrl .host .system .release]

theorem deferred_pair_pending :
    ∃ s, execProg {} (deferredDispatch ++
      [.observeSlotFree .cp .mcuCtrl .system .acquire .aqlReadIdx] ++ deferredDispatch) = .ok s ∧
      s.pendingDoorbell = 2 ∧ execStmt s (.publishDone .mcuCtrl .host .system .release) =
        .error (.unnotifiedDoorbellOnDone 2) := by
  exact ⟨{ aqlSlot := .writeIdxPublished, kernargBound := false, storeCntDrained := false,
           pendingDoorbell := 2, scalarCacheStale := true }, rfl, rfl, rfl⟩

/-- 不変条件 1a: `publishAqlDw0` が成功するためには、事前に `aqlSlot = .payloadReady`
    （`INVALID` 書込＋Body 書込完了）、`scope = .system`、`ord = .release`、
    幅 16 または 32 bit が必須であり、未初期化パケット起動は発生しない。 -/
theorem aql_no_uninitialized_launch (s s' : ProtoState)
    (src dst : Actor) (scope : MemScope) (ord : MemOrder) (widthBits : Nat)
    (hOk : execStmt s (.publishAqlDw0 src dst scope ord widthBits) = .ok s') :
    s.aqlSlot = .payloadReady ∧
    scope = .system ∧
    ord = .release ∧
    (widthBits = 16 ∨ widthBits = 32) ∧
    s'.aqlSlot = .headerPublished ∧
    s'.pendingDoorbell = s.pendingDoorbell + 1 := by
  unfold execStmt at hOk
  cases hChk : checkScope src dst scope with
  | error e => simp [hChk] at hOk
  | ok u =>
    simp only [hChk] at hOk
    split at hOk
    · contradiction
    · split at hOk
      · contradiction
      · split at hOk
        · contradiction
        · split at hOk
          · contradiction
          · split at hOk
            · contradiction
            · injection hOk with hEq
              rename_i hSrc hDst hOrd hWidth hPhase
              have hDstEq : dst = .cp := by
                cases dst <;> simp_all
              have hSrcEq : src = .mcuCtrl ∨ src = .host := by
                cases src <;> simp_all
              have hScopeSys : scope = .system := by
                rcases hSrcEq with rfl | rfl <;> subst hDstEq <;>
                  cases scope <;> simp [checkScope, minRequiredScope, MemScope.geBool, MemScope.rank] at hChk ⊢
              have hOrdEq : ord = .release := by
                cases ord <;> simp_all
              have hWidthOr : widthBits = 16 ∨ widthBits = 32 := by
                by_cases h16 : widthBits = 16
                · exact Or.inl h16
                · by_cases h32 : widthBits = 32
                  · exact Or.inr h32
                  · simp [h16, h32] at hWidth
              have hPhaseEq : s.aqlSlot = .payloadReady := by
                cases hP : s.aqlSlot <;> simp_all
              subst hEq
              exact ⟨hPhaseEq, hScopeSys, hOrdEq, hWidthOr, rfl, rfl⟩

/-- 不変条件 1b: 64-bit HW Doorbell 通知は、`write_index` 公開完了（`writeIdxPublished`）と
    `scope = .system`、および `Release` または `s_wait_storecnt 0` 済み `Relaxed` でのみ成功し、
    完了後は `pendingDoorbell = 0` となる。 -/
theorem aql_no_premature_doorbell (s s' : ProtoState)
    (src dst : Actor) (scope : MemScope) (ord : MemOrder)
    (hOk : execStmt s (.ringDoorbell64 src dst scope ord) = .ok s') :
    scope = .system ∧ s.aqlSlot = .writeIdxPublished ∧
    ((ord = .relaxed ∧ s.storeCntDrained = true) ∨ ord = .release) ∧
    s'.aqlSlot = .doorbellRung ∧
    s'.pendingDoorbell = 0 := by
  unfold execStmt at hOk
  cases hChk : checkScope src dst scope with
  | error e => simp [hChk] at hOk
  | ok u =>
    simp only [hChk] at hOk
    split at hOk
    · contradiction
    · rename_i hActors
      have hSys : scope = .system := by
        cases src <;> cases dst <;> cases scope <;>
          simp [checkScope, minRequiredScope, MemScope.geBool, MemScope.rank] at hActors hChk ⊢
      refine ⟨hSys, ?_⟩
      split at hOk
      · contradiction
      rename_i hPhase
      have hPhaseEq : s.aqlSlot = .writeIdxPublished := by
        cases hP : s.aqlSlot <;> simp_all
      cases ord with
      | release =>
        injection hOk with hEq
        subst hEq
        exact ⟨hPhaseEq, Or.inr rfl, rfl, rfl⟩
      | relaxed =>
        dsimp only at hOk
        split at hOk
        · contradiction
        · rename_i hDrain
          have hDr : s.storeCntDrained = true := by
            cases hD : s.storeCntDrained <;> simp_all
          injection hOk with hEq
          subst hEq
          exact ⟨hPhaseEq, Or.inl ⟨rfl, hDr⟩, rfl, rfl⟩
      | acquire => contradiction
      | acqRel => contradiction

/-- 不変条件 1c: `publishDone` が成功した状態は必ず `pendingDoorbell = 0` を満たし、
    `AqlRingSafety` の完了時未通知ゼロ契約と一致する。 -/
theorem aql_no_unnotified_done (s s' : ProtoState)
    (src dst : Actor) (scope : MemScope) (ord : MemOrder)
    (hOk : execStmt s (.publishDone src dst scope ord) = .ok s') :
    s.pendingDoorbell = 0 ∧
    s'.pendingDoorbell = 0 ∧
    s'.donePublished = true := by
  unfold execStmt at hOk
  cases hChk : checkScope src dst scope with
  | error e => simp [hChk] at hOk
  | ok u =>
    simp only [hChk] at hOk
    split at hOk
    · contradiction
    · split at hOk
      · contradiction
      · rename_i _ hZero
        have hP0 : s.pendingDoorbell = 0 := by
          simpa using hZero
        injection hOk with hEq
        subst hEq
        exact ⟨hP0, hP0, rfl⟩

/-- 承認済み RDNA4 AQL ディスパッチ発行（32-bit `dw0` + `s_wait_storecnt 0` + 64-bit `Relaxed(System)` Doorbell）
    の健全性定理。 -/
theorem rdna4_32bit_dw0_relaxed_doorbell_sound :
    ∃ s', execProg {} rdna4AqlCommitDispatchProg = .ok s' ∧
      s'.aqlSlot = .doorbellRung ∧
      s'.pendingDoorbell = 0 := by
  refine ⟨{ aqlSlot := .doorbellRung
            kernargBound := false
            kernargWritten := false
            storeCntDrained := false
            pendingDoorbell := 0
            donePublished := false
            p2pBuf := .idle
            scalarCacheStale := false
            fsmPhase := .running }, rfl, rfl, rfl⟩

/-- 承認済み RDNA4 停止用 `BARRIER_AND` パケット発行プロトコルの健全性定理。 -/
theorem rdna4_stop_barrier_prog_sound :
    ∃ s', execProg {} rdna4AqlStopBarrierProg = .ok s' ∧
      s'.aqlSlot = .doorbellRung ∧
      s'.pendingDoorbell = 0 := by
  refine ⟨{ aqlSlot := .doorbellRung
            kernargBound := false
            kernargWritten := false
            storeCntDrained := false
            pendingDoorbell := 0
            donePublished := false
            p2pBuf := .idle
            scalarCacheStale := false
            fsmPhase := .running }, rfl, rfl, rfl⟩

/-- 発行・Doorbell フラッシュ・ホスト向け `done` 公開の結合プロトコル健全性定理。 -/
theorem rdna4_coalesced_commit_and_flush_sound :
    ∃ s', execProg {} rdna4CoalescedFlushAndDoneProg = .ok s' ∧
      s'.aqlSlot = .doorbellRung ∧
      s'.pendingDoorbell = 0 ∧
      s'.donePublished = true := by
  refine ⟨{ aqlSlot := .doorbellRung
            kernargBound := false
            kernargWritten := false
            storeCntDrained := false
            pendingDoorbell := 0
            donePublished := true
            p2pBuf := .idle
            scalarCacheStale := true
            fsmPhase := .running }, rfl, rfl, rfl, rfl⟩

/-- 反例拒否: `publishAqlDw0` 前に Doorbell を鳴らそうとすると必ず拒否される。 -/
theorem premature_doorbell_before_dw0_rejected :
    execProg {} [
      .writeKernarg .aqlKernargSlot,
      .writeAqlInvalid .aqlPktDw0,
      .writeAqlBody .aqlPktBody true,
      .waitStoreCnt,
      .ringDoorbell64 .mcuCtrl .cp .system .relaxed
    ] = .error (.invalidAqlPhase .writeIdxPublished .payloadReady) := rfl

/-- 反例拒否: `write_index` 公開前に Doorbell を鳴らそうとすると必ず拒否される。 -/
theorem premature_doorbell_before_write_idx_rejected :
    execProg {} [
      .writeKernarg .aqlKernargSlot,
      .writeAqlInvalid .aqlPktDw0,
      .writeAqlBody .aqlPktBody true,
      .publishAqlDw0 .mcuCtrl .cp .system .release 32,
      .waitStoreCnt,
      .ringDoorbell64 .mcuCtrl .cp .system .relaxed
    ] = .error (.invalidAqlPhase .writeIdxPublished .headerPublished) := rfl

/-- 反例拒否: `s_wait_storecnt 0` なしで `Relaxed(System)` Doorbell を鳴らすと必ず拒否される。 -/
theorem relaxed_doorbell_without_wait_storecnt_rejected :
    execProg {} [
      .writeKernarg .aqlKernargSlot,
      .writeAqlInvalid .aqlPktDw0,
      .writeAqlBody .aqlPktBody true,
      .publishAqlDw0 .mcuCtrl .cp .system .release 32,
      .storeWriteIdx .mcuCtrl .cp .system .release,
      .ringDoorbell64 .mcuCtrl .cp .system .relaxed
    ] = .error .doorbellNotDrained := rfl

/-- 反例拒否: 未通知 Doorbell が残ったまま `publishDone` を実行すると必ず拒否される。 -/
theorem done_with_pending_doorbell_rejected :
    execProg {} [
      .writeKernarg .aqlKernargSlot,
      .writeAqlInvalid .aqlPktDw0,
      .writeAqlBody .aqlPktBody true,
      .publishAqlDw0 .mcuCtrl .cp .system .release 32,
      .storeWriteIdx .mcuCtrl .cp .system .release,
      .publishDone .mcuCtrl .host .system .release
    ] = .error (.unnotifiedDoorbellOnDone 1) := rfl

/-- 反例拒否: Body 書込前に `publishAqlDw0` を実行すると必ず拒否される。 -/
theorem publish_dw0_without_body_rejected :
    execProg {} [
      .writeKernarg .aqlKernargSlot,
      .writeAqlInvalid .aqlPktDw0,
      .publishAqlDw0 .mcuCtrl .cp .system .release 32
    ] = .error (.invalidAqlPhase .payloadReady .invalidated) := rfl

/-- 反例拒否: 16/32-bit 以外の不正な幅での `publishAqlDw0` は必ず拒否される。 -/
theorem invalid_dw0_width_rejected :
    execProg {} [
      .writeKernarg .aqlKernargSlot,
      .writeAqlInvalid .aqlPktDw0,
      .writeAqlBody .aqlPktBody true,
      .publishAqlDw0 .mcuCtrl .cp .system .release 64
    ] = .error (.invalidDw0Width 64) := rfl

theorem device_fence_cannot_drain_doorbell :
    execProg {} (deferredDispatch ++ [.fence .worker .mcuCtrl .device .release,
      .ringDoorbell64 .mcuCtrl .cp .system .relaxed]) = .error .doorbellNotDrained := rfl

end ShelfMcu.AqlProtocolSafety
