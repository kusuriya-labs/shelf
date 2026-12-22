import ShelfMcu.SyncIr
import ShelfMcu.AqlProtocolSafety
import ShelfMcu.PersistentFsmLifecycle

/-!
# ShelfMcu.ShutdownBridge

GPU-MCU DSL v2 Phase 2: 層 1 効果付き命令列 IR（`SyncIr`）と Stage C 永続 FSM ライフサイクル
（`PersistentFsmLifecycle.fsmStepAt`）の直接接続（ShutdownBridge）。

ホスト側の `stop_requested = 1` (`Release/System`) → MCU 制御 CTA の停止用 `BARRIER_AND` 発行
（`AqlProtocolSafety.rdna4`）＋ `stop_barrier_submitted = 1` ＋ `started = 0` (`Release/System`) →
ホスト側の `ctaStoppedAck` → 制御キュー AQL バリア（`ctrlBarrierComplete`）→
ワーカーキュー AQL バリア（`workerBarrierComplete`）→ `finishStopReuse` → `freeGpuResources`
の結合順序、および任意タイムアウト時の `poisoned` 吸収・GPU 資源保持を機械証明する。
-/

namespace ShelfMcu.ShutdownBridge

open ShelfMcu.SyncIr
open ShelfMcu.AqlProtocolSafety
open ShelfMcu.PersistentFsmLifecycle

/-- 永続 FSM 停止ハンドシェイクの単一仕様。Lean 証明と `Codegen.lean` が同一値を参照する。 -/
structure ShutdownSpec where
  hostScope : MemScope
  stopReqOrder : MemOrder
  ctaAckOrder : MemOrder
  stopBarrierCommit : CommitSpec
  stopSubmittedOrder : MemOrder
  startedClearOrder : MemOrder
  drainPollOrder : MemOrder
  withAbortCheck : Bool
  deriving DecidableEq, Repr

/-- 承認済み RDNA4 永続 FSM 停止仕様。 -/
def rdna4Shutdown : ShutdownSpec :=
  ⟨.system, .release, .acquire, AqlProtocolSafety.rdna4, .release, .release, .acquire, true⟩

/-- `SyncIr` の幽霊状態と Stage C `FsmRuntimeState` を同時に保持する結合状態。 -/
structure BridgeState where
  proto : ProtoState
  fsm : FsmRuntimeState
  stepIdx : Nat := 0
  initGenSeed : Nat := 0
  stopRequestedPublished : Bool := false
  stopBarrierCommitted : Bool := false
  stopBarrierSubmitted : Bool := false
  ctaStartedCleared : Bool := false
  deriving DecidableEq, Repr

/-- 結合停止プロトコルの操作。 -/
inductive ShutdownOp where
  | hostRequestStop
  | mcuEmitStopBarrierAndExit
  | mcuExitWithoutStopBarrier
  | hostCtaStoppedAck
  | hostStopTimeout
  | hostCtrlBarrierComplete
  | hostCtrlBarrierTimeout
  | hostWorkerBarrierComplete
  | hostWorkerBarrierTimeout
  | hostFinishStopReuse
  | hostFreeGpuResources
  deriving DecidableEq, Repr

/-- 結合評価器が返すエラー。 -/
inductive BridgeError where
  | syncError (err : ProtoError)
  | fsmError (err : FsmLifecycleError)
  | missingStopRequest
  | missingCtaStartedClear
  | duplicateCtaExit
  | phaseDesync (protoPhase fsmPhase : FsmPhase)
  deriving DecidableEq, Repr

/-- 各操作に対応する `SyncIr` 命令列。MCU 停止バリアは `CommitSpec` を直接再利用する。 -/
def ShutdownOp.syncProg (spec : ShutdownSpec) : ShutdownOp → Prog
  | .hostRequestStop => [
      .atomicStore .host .mcuCtrl spec.hostScope spec.stopReqOrder .fsmHostState,
      .fsmTransition .requestStop
    ]
  | .mcuEmitStopBarrierAndExit =>
      [.atomicPollUntil .host .mcuCtrl spec.hostScope spec.ctaAckOrder .fsmHostState spec.withAbortCheck,
       .observeSlotFree .cp .mcuCtrl spec.hostScope spec.drainPollOrder .aqlReadIdx,
       .writeAqlInvalid .aqlPktDw0,
       .writeAqlBody .aqlPktBody false] ++
      spec.stopBarrierCommit.publish ++
      spec.stopBarrierCommit.notify ++ [
       .atomicStore .mcuCtrl .host spec.hostScope spec.stopSubmittedOrder .fsmHostState,
       .atomicStore .mcuCtrl .host spec.hostScope spec.startedClearOrder .fsmHostState
      ]
  | .mcuExitWithoutStopBarrier => [
      .atomicPollUntil .host .mcuCtrl spec.hostScope spec.ctaAckOrder .fsmHostState spec.withAbortCheck,
      .atomicStore .mcuCtrl .host spec.hostScope spec.startedClearOrder .fsmHostState
    ]
  | .hostCtaStoppedAck => [
      .atomicPollUntil .mcuCtrl .host spec.hostScope spec.ctaAckOrder .fsmHostState spec.withAbortCheck,
      .fsmTransition .ctaStoppedAck
    ]
  | .hostStopTimeout => [
      .fsmTransition .stopTimeout
    ]
  | .hostCtrlBarrierComplete => [
      .atomicPollUntil .cp .host spec.hostScope spec.drainPollOrder .completionSig spec.withAbortCheck,
      .atomicPollUntil .cp .host spec.hostScope spec.drainPollOrder .aqlReadIdx spec.withAbortCheck,
      .fsmTransition .ctrlBarrierComplete
    ]
  | .hostCtrlBarrierTimeout => [
      .fsmTransition .ctrlBarrierTimeout
    ]
  | .hostWorkerBarrierComplete => [
      .atomicPollUntil .cp .host spec.hostScope spec.drainPollOrder .completionSig spec.withAbortCheck,
      .atomicPollUntil .cp .host spec.hostScope spec.drainPollOrder .aqlReadIdx spec.withAbortCheck,
      .fsmTransition .workerBarrierComplete
    ]
  | .hostWorkerBarrierTimeout => [
      .fsmTransition .workerBarrierTimeout
    ]
  | .hostFinishStopReuse => [
      .fsmTransition .finishStopReuse
    ]
  | .hostFreeGpuResources => [
      .fsmTransition .freeGpuResources
    ]

/-- 各操作に対応する Stage C `FsmAction`（MCU 側操作は `none`）。 -/
def ShutdownOp.fsmAction? : ShutdownOp → Option FsmAction
  | .hostRequestStop           => some .requestStop
  | .mcuEmitStopBarrierAndExit => none
  | .mcuExitWithoutStopBarrier => none
  | .hostCtaStoppedAck         => some .ctaStoppedAck
  | .hostStopTimeout           => some .stopTimeout
  | .hostCtrlBarrierComplete   => some .ctrlBarrierComplete
  | .hostCtrlBarrierTimeout    => some .ctrlBarrierTimeout
  | .hostWorkerBarrierComplete => some .workerBarrierComplete
  | .hostWorkerBarrierTimeout  => some .workerBarrierTimeout
  | .hostFinishStopReuse       => some .finishStopReuse
  | .hostFreeGpuResources      => some .freeGpuResources

/-- `SyncIr.execProg` と `PersistentFsmLifecycle.fsmStepAt` を同期実行する結合ステップ関数。 -/
def bridgeStep (spec : ShutdownSpec) (bs : BridgeState) (op : ShutdownOp) :
    Except BridgeError BridgeState :=
  let preOk : Except BridgeError Unit :=
    match op with
    | .mcuEmitStopBarrierAndExit | .mcuExitWithoutStopBarrier =>
        if !bs.stopRequestedPublished then .error .missingStopRequest
        else if bs.ctaStartedCleared then .error .duplicateCtaExit
        else .ok ()
    | .hostCtaStoppedAck =>
        if bs.ctaStartedCleared then .ok () else .error .missingCtaStartedClear
    | _ => .ok ()
  match preOk with
  | .error e => .error e
  | .ok () =>
    match execProg bs.proto (op.syncProg spec) with
    | .error e => .error (.syncError e)
    | .ok proto' =>
      match op.fsmAction? with
      | none =>
        if proto'.fsmPhase != bs.fsm.phase then
          .error (.phaseDesync proto'.fsmPhase bs.fsm.phase)
        else
          match op with
          | .mcuEmitStopBarrierAndExit =>
            .ok { bs with
              proto := proto'
              stopBarrierCommitted := true
              stopBarrierSubmitted := true
              ctaStartedCleared := true }
          | _ =>
            .ok { bs with
              proto := proto'
              ctaStartedCleared := true }
      | some act =>
        match fsmStepAt bs.stepIdx bs.initGenSeed bs.fsm act with
        | .error e => .error (.fsmError e)
        | .ok fsm' =>
          if proto'.fsmPhase != fsm'.phase then
            .error (.phaseDesync proto'.fsmPhase fsm'.phase)
          else
            .ok { bs with
              proto := proto'
              fsm := fsm'
              stepIdx := bs.stepIdx + 1
              stopRequestedPublished :=
                match op with
                | .hostRequestStop => true
                | .hostFinishStopReuse => false
                | _ => bs.stopRequestedPublished
              stopBarrierCommitted :=
                match op with
                | .hostFinishStopReuse => false
                | _ => bs.stopBarrierCommitted
              stopBarrierSubmitted :=
                match op with
                | .hostFinishStopReuse => false
                | _ => bs.stopBarrierSubmitted
              ctaStartedCleared :=
                match op with
                | .hostFinishStopReuse => false
                | _ => bs.ctaStartedCleared }

/-- 結合操作列の順次実行。 -/
def bridgeRun (spec : ShutdownSpec) (bs : BridgeState) :
    List ShutdownOp → Except BridgeError BridgeState
  | [] => .ok bs
  | op :: rest =>
      match bridgeStep spec bs op with
      | .error e => .error e
      | .ok bs' => bridgeRun spec bs' rest

/-- 結合状態の一貫性不変条件: `SyncIr` フェーズと `FsmRuntimeState` フェーズが一致し、
    Stage C `FsmInvariant` が常に成り立つ。 -/
structure BridgeCoherent (baseActive : Nat) (bs : BridgeState) : Prop where
  phaseMatch : bs.proto.fsmPhase = bs.fsm.phase
  fsmInv : FsmInvariant baseActive bs.fsm

/-- 実行中（`running`）の標準結合初期状態（`init → beginStart → startAck` 後）。 -/
def runningBridgeState (baseActive : Nat := 0) : BridgeState where
  proto := { fsmPhase := .running }
  fsm := {
    phase := .running
    gpuResourcesHeld := true
    activeFsms := baseActive + 1
    fsmCounted := true
    aqlCreateCount := 1
    generation := 2
    ctaPossiblyAlive := true
    ctrlBarrierPassed := false
    workerBarrierPassed := false
    completedCycles := 0
  }
  stepIdx := 3
  initGenSeed := 0

/-- 正常終了シーケンス（GPU 側停止用 `BARRIER_AND` 発行あり）。 -/
def fullShutdownWithGpuBarrierOps : List ShutdownOp := [
  .hostRequestStop,
  .mcuEmitStopBarrierAndExit,
  .hostCtaStoppedAck,
  .hostCtrlBarrierComplete,
  .hostWorkerBarrierComplete,
  .hostFinishStopReuse,
  .hostFreeGpuResources
]

/-- 正常終了シーケンス（GPU 側停止バリア未使用・ホスト側フォールバック排出経路）。 -/
def fullShutdownWithHostFallbackOps : List ShutdownOp := [
  .hostRequestStop,
  .mcuExitWithoutStopBarrier,
  .hostCtaStoppedAck,
  .hostCtrlBarrierComplete,
  .hostWorkerBarrierComplete,
  .hostFinishStopReuse,
  .hostFreeGpuResources
]

/-- 実行中の標準結合初期状態が一貫性不変条件を満たすこと。 -/
theorem runningBridgeState_coherent (baseActive : Nat) :
    BridgeCoherent baseActive (runningBridgeState baseActive) := by
  refine ⟨rfl, ?_⟩
  exact {
    activeExact := by simp [runningBridgeState]
    countedMatchesPhase := by simp [runningBridgeState]
    resourcesHeldMatchesPhase := by simp [runningBridgeState]
    aqlCreateExact := by simp [runningBridgeState]
    genNonZeroWhenLive := by intro _; simp [runningBridgeState, kGenModulus]
    barriersWhenIdle := by intro h; simp [runningBridgeState] at h
    barriersWhenCtrlDone := by intro h; simp [runningBridgeState] at h
    barriersWhenWorkerDone := by intro h; simp [runningBridgeState] at h
    barriersBeforeWorkerDone := by intro _; simp [runningBridgeState]
  }

/-- `bridgeStep` は任意の操作に対して `BridgeCoherent`（`SyncIr` と `FsmRuntimeState` の一致
    および Stage C `FsmInvariant`）を保存する。 -/
theorem bridgeStep_preserves_coherent (baseActive : Nat) (spec : ShutdownSpec)
    (bs bs' : BridgeState) (op : ShutdownOp)
    (hCoh : BridgeCoherent baseActive bs)
    (hOk : bridgeStep spec bs op = .ok bs') :
    BridgeCoherent baseActive bs' := by
  unfold bridgeStep at hOk
  dsimp only at hOk
  split at hOk
  · contradiction
  · cases hProg : execProg bs.proto (op.syncProg spec) with
    | error e => simp [hProg] at hOk
    | ok proto' =>
      simp only [hProg] at hOk
      cases hAct : op.fsmAction? with
      | none =>
        simp only [hAct] at hOk
        split at hOk
        · contradiction
        · rename_i hEqPhase
          have hPhase : proto'.fsmPhase = bs.fsm.phase := by
            simpa using hEqPhase
          split at hOk <;> (injection hOk with hSt; subst hSt; exact ⟨hPhase, hCoh.fsmInv⟩)
      | some act =>
        simp only [hAct] at hOk
        cases hFsm : fsmStepAt bs.stepIdx bs.initGenSeed bs.fsm act with
        | error e => simp [hFsm] at hOk
        | ok fsm' =>
          simp only [hFsm] at hOk
          split at hOk
          · contradiction
          · rename_i hEqPhase
            have hPhase : proto'.fsmPhase = fsm'.phase := by
              simpa using hEqPhase
            have hInv' := fsmStepAt_preserves_invariant baseActive bs.stepIdx bs.initGenSeed
              bs.fsm fsm' act hCoh.fsmInv hFsm
            injection hOk with hSt
            subst hSt
            exact ⟨hPhase, hInv'⟩

/-- `bridgeRun` は任意の操作列に対して `BridgeCoherent` を保存する。 -/
theorem bridgeRun_preserves_coherent (baseActive : Nat) (spec : ShutdownSpec)
    (bs bs' : BridgeState) (ops : List ShutdownOp)
    (hCoh : BridgeCoherent baseActive bs)
    (hOk : bridgeRun spec bs ops = .ok bs') :
    BridgeCoherent baseActive bs' := by
  induction ops generalizing bs with
  | nil =>
    unfold bridgeRun at hOk
    injection hOk with hEq
    subst hEq
    exact hCoh
  | cons op rest ih =>
    unfold bridgeRun at hOk
    cases hStep : bridgeStep spec bs op with
    | error e => simp [hStep] at hOk
    | ok bs1 =>
      simp only [hStep] at hOk
      exact ih bs1 (bridgeStep_preserves_coherent baseActive spec bs bs1 op hCoh hStep) hOk

/-- 主定理（Stage C ShutdownBridge）: `hostFreeGpuResources` が成功する任意の一貫結合状態では、
    事前に `initializedIdle` へ復帰し、制御・ワーカー両キューの AQL バリア通過および
    制御 CTA 停止確認・常駐カウンタ返却がすべて完了していなければならない。 -/
theorem shutdown_requires_both_aql_barriers (baseActive : Nat) (spec : ShutdownSpec)
    (bs bs' : BridgeState)
    (hCoh : BridgeCoherent baseActive bs)
    (hOk : bridgeStep spec bs .hostFreeGpuResources = .ok bs') :
    bs.fsm.phase = .initializedIdle ∧
    bs.fsm.ctrlBarrierPassed = true ∧
    bs.fsm.workerBarrierPassed = true ∧
    bs.fsm.ctaPossiblyAlive = false ∧
    bs.fsm.fsmCounted = false ∧
    bs'.fsm.phase = .destroyed ∧
    bs'.fsm.gpuResourcesHeld = false := by
  unfold bridgeStep at hOk
  dsimp only [ShutdownOp.fsmAction?] at hOk
  cases hProg : execProg bs.proto (ShutdownOp.hostFreeGpuResources.syncProg spec) with
  | error e => simp [hProg] at hOk
  | ok proto' =>
    simp only [hProg] at hOk
    cases hFsm : fsmStepAt bs.stepIdx bs.initGenSeed bs.fsm .freeGpuResources with
    | error e => simp [hFsm] at hOk
    | ok fsm' =>
      simp only [hFsm] at hOk
      split at hOk
      · contradiction
      · injection hOk with hSt
        subst hSt
        obtain ⟨hIdle, hNotCnt, _hAct, hCtrl, hWork, hDead, hDest, hFree⟩ :=
          free_gpu_resources_requires_initialized_idle baseActive bs.stepIdx bs.initGenSeed
            bs.fsm fsm' hCoh.fsmInv hFsm
        exact ⟨hIdle, hCtrl, hWork, hDead, hNotCnt, hDest, hFree⟩

/-- 不変条件: 両キューの AQL バリア未完了または CTA 生存中または非 `initializedIdle` 状態からの
    `hostFreeGpuResources` は常に拒否される。 -/
theorem shutdown_free_rejected_before_both_barriers (spec : ShutdownSpec) (bs : BridgeState)
    (hNotReady : bs.fsm.phase ≠ .initializedIdle ∨ bs.fsm.ctrlBarrierPassed = false ∨
                 bs.fsm.workerBarrierPassed = false ∨ bs.fsm.ctaPossiblyAlive = true) :
    ∀ bs', bridgeStep spec bs .hostFreeGpuResources ≠ .ok bs' := by
  intro bs' hOk
  unfold bridgeStep at hOk
  dsimp only [ShutdownOp.fsmAction?] at hOk
  cases hProg : execProg bs.proto (ShutdownOp.hostFreeGpuResources.syncProg spec) with
  | error e => simp [hProg] at hOk
  | ok proto' =>
    simp only [hProg] at hOk
    cases hFsm : fsmStepAt bs.stepIdx bs.initGenSeed bs.fsm .freeGpuResources with
    | error e => simp [hFsm] at hOk
    | ok fsm' =>
      unfold fsmStepAt at hFsm
      split at hFsm
      · contradiction
      dsimp only at hFsm
      split at hFsm
      · rename_i hCond
        simp only [Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hCond
        obtain ⟨⟨⟨⟨⟨hPh, _⟩, _⟩, hCtrl⟩, hWork⟩, hCta⟩ := hCond
        rcases hNotReady with h1 | h2 | h3 | h4
        · exact h1 hPh
        · rw [hCtrl] at h2; contradiction
        · rw [hWork] at h3; contradiction
        · rw [hCta] at h4; contradiction
      · contradiction

/-- 不変条件: 停止シーケンス各段の厳格順序（`ctaStoppedAck` → `ctrlBarrierComplete` →
    `workerBarrierComplete` → `finishStopReuse`）。 -/
theorem shutdown_barrier_order_enforced (spec : ShutdownSpec) (bs bs' : BridgeState) :
    (bridgeStep spec bs .hostCtaStoppedAck = .ok bs' →
      bs.ctaStartedCleared = true ∧ bs.fsm.phase = .stopRequested ∧ bs'.fsm.phase = .ctaStopped) ∧
    (bridgeStep spec bs .hostCtrlBarrierComplete = .ok bs' →
      bs.fsm.phase = .ctaStopped ∧ bs'.fsm.phase = .ctrlBarrierDone ∧ bs'.fsm.ctrlBarrierPassed = true) ∧
    (bridgeStep spec bs .hostWorkerBarrierComplete = .ok bs' →
      bs.fsm.phase = .ctrlBarrierDone ∧ bs.fsm.ctrlBarrierPassed = true ∧
      bs'.fsm.phase = .workerBarrierDone ∧ bs'.fsm.workerBarrierPassed = true) ∧
    (bridgeStep spec bs .hostFinishStopReuse = .ok bs' →
      bs.fsm.phase = .workerBarrierDone ∧ bs.fsm.ctrlBarrierPassed = true ∧
      bs.fsm.workerBarrierPassed = true ∧ bs'.fsm.phase = .initializedIdle) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hOk
    unfold bridgeStep at hOk
    dsimp only [ShutdownOp.fsmAction?] at hOk
    cases hClr : bs.ctaStartedCleared with
    | false => simp [hClr] at hOk
    | true =>
      simp only [hClr, ↓reduceIte] at hOk
      cases hProg : execProg bs.proto (ShutdownOp.hostCtaStoppedAck.syncProg spec) with
      | error e => simp [hProg] at hOk
      | ok proto' =>
        simp only [hProg] at hOk
        cases hFsm : fsmStepAt bs.stepIdx bs.initGenSeed bs.fsm .ctaStoppedAck with
        | error e => simp [hFsm] at hOk
        | ok fsm' =>
          simp only [hFsm] at hOk
          split at hOk
          · contradiction
          · injection hOk with hSt; subst hSt
            unfold fsmStepAt at hFsm
            split at hFsm; · contradiction
            dsimp only at hFsm
            split at hFsm
            · rename_i hPh
              injection hFsm with hEq; subst hEq
              exact ⟨rfl, by simpa using hPh, rfl⟩
            · contradiction
  · intro hOk
    unfold bridgeStep at hOk
    dsimp only [ShutdownOp.fsmAction?] at hOk
    cases hProg : execProg bs.proto (ShutdownOp.hostCtrlBarrierComplete.syncProg spec) with
    | error e => simp [hProg] at hOk
    | ok proto' =>
      simp only [hProg] at hOk
      cases hFsm : fsmStepAt bs.stepIdx bs.initGenSeed bs.fsm .ctrlBarrierComplete with
      | error e => simp [hFsm] at hOk
      | ok fsm' =>
        simp only [hFsm] at hOk
        split at hOk
        · contradiction
        · injection hOk with hSt; subst hSt
          unfold fsmStepAt at hFsm
          split at hFsm; · contradiction
          dsimp only at hFsm
          split at hFsm
          · rename_i hPh
            injection hFsm with hEq; subst hEq
            exact ⟨by simpa using hPh, rfl, rfl⟩
          · contradiction
  · intro hOk
    unfold bridgeStep at hOk
    dsimp only [ShutdownOp.fsmAction?] at hOk
    cases hProg : execProg bs.proto (ShutdownOp.hostWorkerBarrierComplete.syncProg spec) with
    | error e => simp [hProg] at hOk
    | ok proto' =>
      simp only [hProg] at hOk
      cases hFsm : fsmStepAt bs.stepIdx bs.initGenSeed bs.fsm .workerBarrierComplete with
      | error e => simp [hFsm] at hOk
      | ok fsm' =>
        simp only [hFsm] at hOk
        split at hOk
        · contradiction
        · injection hOk with hSt; subst hSt
          unfold fsmStepAt at hFsm
          split at hFsm; · contradiction
          dsimp only at hFsm
          split at hFsm
          · rename_i hCond
            simp only [Bool.and_eq_true, beq_iff_eq] at hCond
            injection hFsm with hEq; subst hEq
            exact ⟨hCond.1, hCond.2, rfl, rfl⟩
          · contradiction
  · intro hOk
    unfold bridgeStep at hOk
    dsimp only [ShutdownOp.fsmAction?] at hOk
    cases hProg : execProg bs.proto (ShutdownOp.hostFinishStopReuse.syncProg spec) with
    | error e => simp [hProg] at hOk
    | ok proto' =>
      simp only [hProg] at hOk
      cases hFsm : fsmStepAt bs.stepIdx bs.initGenSeed bs.fsm .finishStopReuse with
      | error e => simp [hFsm] at hOk
      | ok fsm' =>
        simp only [hFsm] at hOk
        split at hOk
        · contradiction
        · injection hOk with hSt; subst hSt
          unfold fsmStepAt at hFsm
          split at hFsm; · contradiction
          dsimp only at hFsm
          split at hFsm
          · rename_i hCond
            simp only [Bool.and_eq_true, beq_iff_eq] at hCond
            injection hFsm with hEq; subst hEq
            exact ⟨hCond.1.1.1.1, hCond.1.2, hCond.2, rfl⟩
          · split at hFsm <;> contradiction

/-- タイムアウト吸収性定理: `stopTimeout` / `ctrlBarrierTimeout` / `workerBarrierTimeout` により
    `poisoned` へ遷移すると `gpuResourcesHeld = true` が保持され、以降の任意ホスト操作
    （`hostFreeGpuResources` を含む）はすべて拒否される。 -/
theorem shutdown_timeout_poisons_and_retains_resources (spec : ShutdownSpec)
    (bs bs' : BridgeState) (op : ShutdownOp)
    (hTimeout : op = .hostStopTimeout ∨ op = .hostCtrlBarrierTimeout ∨ op = .hostWorkerBarrierTimeout)
    (hOk : bridgeStep spec bs op = .ok bs') :
    bs'.fsm.phase = .poisoned ∧
    bs'.proto.fsmPhase = .poisoned ∧
    bs'.fsm.gpuResourcesHeld = true ∧
    (∀ nextOp act, nextOp.fsmAction? = some act →
      ∀ bs'', bridgeStep spec bs' nextOp ≠ .ok bs'') := by
  have hPoison : bs'.fsm.phase = .poisoned ∧ bs'.proto.fsmPhase = .poisoned ∧
      bs'.fsm.gpuResourcesHeld = true := by
    rcases hTimeout with rfl | rfl | rfl <;>
    · unfold bridgeStep at hOk
      dsimp only [ShutdownOp.fsmAction?] at hOk
      cases hProg : execProg bs.proto (ShutdownOp.syncProg spec _) with
      | error e => rw [hProg] at hOk; contradiction
      | ok proto' =>
        rw [hProg] at hOk
        dsimp only at hOk
        cases hFsm : fsmStepAt bs.stepIdx bs.initGenSeed bs.fsm _ with
        | error e => rw [hFsm] at hOk; contradiction
        | ok fsm' =>
          rw [hFsm] at hOk
          dsimp only at hOk
          split at hOk
          · contradiction
          · rename_i hEqPhase
            injection hOk with hSt; subst hSt
            unfold fsmStepAt at hFsm
            split at hFsm; · contradiction
            dsimp only at hFsm
            split at hFsm
            · injection hFsm with hEq; subst hEq
              exact ⟨rfl, by simpa using hEqPhase, rfl⟩
            · contradiction
  refine ⟨hPoison.1, hPoison.2.1, hPoison.2.2, ?_⟩
  intro nextOp act hAct bs'' hNext
  unfold bridgeStep at hNext
  dsimp only at hNext
  split at hNext
  · contradiction
  · cases hProg : execProg bs'.proto (nextOp.syncProg spec) with
    | error e => simp [hProg] at hNext
    | ok proto'' =>
      simp only [hProg, hAct] at hNext
      have hRej := poisoned_rejects_all_actions bs'.stepIdx bs'.initGenSeed bs'.fsm act hPoison.1
      rw [hRej] at hNext
      contradiction

/-- 承認済み RDNA4 永続 FSM 正常終了（GPU 停止用 `BARRIER_AND` 発行あり）の完全トレース健全性。 -/
theorem rdna4_full_shutdown_with_gpu_stop_barrier_sound :
    ∃ bs', bridgeRun rdna4Shutdown (runningBridgeState 0) fullShutdownWithGpuBarrierOps = .ok bs' ∧
      bs'.fsm.phase = .destroyed ∧
      bs'.proto.fsmPhase = .destroyed ∧
      bs'.fsm.gpuResourcesHeld = false ∧
      bs'.fsm.activeFsms = 0 ∧
      bs'.proto.pendingDoorbell = 0 := by
  refine ⟨{
    proto := {
      aqlSlot := .doorbellRung
      kernargBound := false
      kernargWritten := false
      storeCntDrained := false
      pendingDoorbell := 0
      donePublished := false
      p2pBuf := .idle
      p2pSendCtaSynced := false
      p2pRecvCtaSynced := false
      p2pPayloadLoaded := false
      scalarCacheStale := true
      fsmPhase := .destroyed
    }
    fsm := {
      phase := .destroyed
      gpuResourcesHeld := false
      activeFsms := 0
      fsmCounted := false
      aqlCreateCount := 1
      generation := 2
      ctaPossiblyAlive := false
      ctrlBarrierPassed := true
      workerBarrierPassed := true
      completedCycles := 1
    }
    stepIdx := 9
    initGenSeed := 0
    stopRequestedPublished := false
    stopBarrierCommitted := false
    stopBarrierSubmitted := false
    ctaStartedCleared := false
  }, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- 承認済み RDNA4 永続 FSM 正常終了（ホスト側フォールバック排出経路）の完全トレース健全性。 -/
theorem rdna4_full_shutdown_with_host_fallback_sound :
    ∃ bs', bridgeRun rdna4Shutdown (runningBridgeState 0) fullShutdownWithHostFallbackOps = .ok bs' ∧
      bs'.fsm.phase = .destroyed ∧
      bs'.fsm.gpuResourcesHeld = false ∧
      bs'.fsm.activeFsms = 0 := by
  refine ⟨{
    proto := {
      aqlSlot := .free
      kernargBound := true
      kernargWritten := false
      storeCntDrained := false
      pendingDoorbell := 0
      donePublished := false
      p2pBuf := .idle
      p2pSendCtaSynced := false
      p2pRecvCtaSynced := false
      p2pPayloadLoaded := false
      scalarCacheStale := true
      fsmPhase := .destroyed
    }
    fsm := {
      phase := .destroyed
      gpuResourcesHeld := false
      activeFsms := 0
      fsmCounted := false
      aqlCreateCount := 1
      generation := 2
      ctaPossiblyAlive := false
      ctrlBarrierPassed := true
      workerBarrierPassed := true
      completedCycles := 1
    }
    stepIdx := 9
    initGenSeed := 0
    stopRequestedPublished := false
    stopBarrierCommitted := false
    stopBarrierSubmitted := false
    ctaStartedCleared := false
  }, rfl, rfl, rfl, rfl⟩

/-- 反例拒否: ワーカー AQL バリア完了前の `hostFreeGpuResources` は拒否される。 -/
theorem shutdown_free_before_worker_barrier_rejected :
    bridgeRun rdna4Shutdown (runningBridgeState 0) [
      .hostRequestStop,
      .mcuEmitStopBarrierAndExit,
      .hostCtaStoppedAck,
      .hostCtrlBarrierComplete,
      .hostFreeGpuResources
    ] = .error (.syncError (.invalidFsmTransition .ctrlBarrierDone .freeGpuResources)) := rfl

/-- 反例拒否: 制御 AQL バリア完了前の `hostWorkerBarrierComplete` は拒否される。 -/
theorem shutdown_worker_barrier_before_ctrl_barrier_rejected :
    bridgeRun rdna4Shutdown (runningBridgeState 0) [
      .hostRequestStop,
      .mcuEmitStopBarrierAndExit,
      .hostCtaStoppedAck,
      .hostWorkerBarrierComplete
    ] = .error (.syncError (.invalidFsmTransition .ctaStopped .workerBarrierComplete)) := rfl

/-- 反例拒否: デバイス側の `started = 0` 公開前の `hostCtaStoppedAck` は拒否される。 -/
theorem shutdown_cta_ack_before_device_clear_rejected :
    bridgeRun rdna4Shutdown (runningBridgeState 0) [
      .hostRequestStop,
      .hostCtaStoppedAck
    ] = .error .missingCtaStartedClear := rfl

/-- 反例拒否: `stop_requested = 1` 公開前の MCU 停止バリア発行は拒否される。 -/
theorem shutdown_mcu_stop_before_host_request_rejected :
    bridgeStep rdna4Shutdown (runningBridgeState 0) .mcuEmitStopBarrierAndExit =
      .error .missingStopRequest := rfl

/-- 反例拒否: ワーカーバリアタイムアウトで `poisoned` になった後の `hostFreeGpuResources` は拒否される。 -/
theorem shutdown_free_after_timeout_poison_rejected :
    bridgeRun rdna4Shutdown (runningBridgeState 0) [
      .hostRequestStop,
      .mcuEmitStopBarrierAndExit,
      .hostCtaStoppedAck,
      .hostCtrlBarrierComplete,
      .hostWorkerBarrierTimeout,
      .hostFreeGpuResources
    ] = .error (.syncError (.invalidFsmTransition .poisoned .freeGpuResources)) := rfl

theorem shutdown_duplicate_exit_rejected :
    bridgeRun rdna4Shutdown (runningBridgeState 0)
      [.hostRequestStop, .mcuExitWithoutStopBarrier, .mcuEmitStopBarrierAndExit] =
      .error .duplicateCtaExit := rfl

def timeoutRetains (ops : List ShutdownOp) : Bool :=
  match bridgeRun rdna4Shutdown (runningBridgeState 0) ops with
  | .ok bs => bs.fsm.phase == .poisoned && bs.proto.fsmPhase == .poisoned &&
      bs.fsm.gpuResourcesHeld && bs.fsm.fsmCounted
  | .error _ => false

theorem shutdown_timeouts_reachable :
    timeoutRetains [.hostRequestStop, .hostStopTimeout] = true ∧
    timeoutRetains [.hostRequestStop, .mcuExitWithoutStopBarrier, .hostCtaStoppedAck,
      .hostCtrlBarrierTimeout] = true ∧
    timeoutRetains [.hostRequestStop, .mcuEmitStopBarrierAndExit, .hostCtaStoppedAck,
      .hostCtrlBarrierComplete, .hostWorkerBarrierTimeout] = true := ⟨rfl, rfl, rfl⟩

end ShelfMcu.ShutdownBridge
