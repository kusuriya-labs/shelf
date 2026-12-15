import ShelfMcu.Constants

/-!
# ShelfMcu.PersistentFsmLifecycle

永続 `GpuMcuFsm` のライフサイクル・停止順・両キュー AQL バリア・`poisoned_` 吸収性・
原子的常駐カウンタ `active_fsms` 単一減算・非ゼロ世代番号周回・再利用時 AQL 再確保ゼロを
Mathlib 非依存（Lean 4.36.0 標準ライブラリのみ）で形式モデル化・機械証明する（Stage C）。

対応する C++/HIP 実装:
- `src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_host.h` (`GpuMcuFsm::create_aql`, `start`, `stop`, `shutdown`, `poisoned_`, `aql_create_count`)
- `src/shelf/models/qwen4/model/mcu_mtp_verify.hip` (`g_active_mcu_mtp_fsms`, `ensure_fsm_started`, `release_fsm`, `shutdown`)
- `src/shelf/runtime/gpu_mcu/infrastructure/aql.h` (`drain_after_producer_stop`)

対象とする実バグ系統（`[A-432/444/448/455]`）:
1. 制御 CTA 停止・制御キュー AQL バリア・ワーカーキュー AQL バリア完了前の早期解放（Use-After-Free）
2. `active_fsms` の二重減算・アンダーフロー・停止漏れ残存
3. タイムアウト後の `poisoned_` 状態からの誤再起動・誤再利用・GPU 参照中メモリ解放
4. 32-bit 世代番号周回時の `0` 衝突（`0xFFFFFFFF -> 0` ではなく `1` へ周回）
5. 永続 FSM 再利用サイクルでの不要な AQL キュー再確保（`aql_create_count` 増加）
-/

namespace ShelfMcu.PersistentFsmLifecycle

/-- 世代番号の 32-bit 法（`2^32`）。 -/
def kGenModulus : Nat := 2 ^ 32

/-- 永続 `GpuMcuFsm` のライフサイクル状態。 -/
inductive FsmPhase where
  | uninitialized
  | initializedIdle
  | starting
  | running
  | stopRequested
  | ctaStopped
  | ctrlBarrierDone
  | workerBarrierDone
  | poisoned
  | destroyed
  deriving DecidableEq, Repr

def FsmPhase.toName : FsmPhase → String
  | .uninitialized     => "uninitialized"
  | .initializedIdle   => "initialized_idle"
  | .starting          => "starting"
  | .running           => "running"
  | .stopRequested     => "stop_requested"
  | .ctaStopped        => "cta_stopped"
  | .ctrlBarrierDone   => "ctrl_barrier_done"
  | .workerBarrierDone => "worker_barrier_done"
  | .poisoned          => "poisoned"
  | .destroyed         => "destroyed"

/-- 永続 FSM 状態機械の遷移アクション。 -/
inductive FsmAction where
  | init
  | beginStart
  | startAck
  | startSubmitFail
  | startTimeout
  | requestStop
  | ctaStoppedAck
  | stopTimeout
  | ctrlBarrierComplete
  | ctrlBarrierTimeout
  | workerBarrierComplete
  | workerBarrierTimeout
  | finishStopReuse
  | freeGpuResources
  deriving DecidableEq, Repr

def FsmAction.toName : FsmAction → String
  | .init                  => "init"
  | .beginStart            => "begin_start"
  | .startAck              => "start_ack"
  | .startSubmitFail       => "start_submit_fail"
  | .startTimeout          => "start_timeout"
  | .requestStop           => "request_stop"
  | .ctaStoppedAck         => "cta_stopped_ack"
  | .stopTimeout           => "stop_timeout"
  | .ctrlBarrierComplete   => "ctrl_barrier_complete"
  | .ctrlBarrierTimeout    => "ctrl_barrier_timeout"
  | .workerBarrierComplete => "worker_barrier_complete"
  | .workerBarrierTimeout  => "worker_barrier_timeout"
  | .finishStopReuse       => "finish_stop_reuse"
  | .freeGpuResources      => "free_gpu_resources"

/-- `UInt32` 上の非ゼロ世代番号インクリメント（`0xFFFFFFFF -> 1`）。 -/
def nextGenU32 (g : UInt32) : UInt32 :=
  let nxt := g + 1
  if nxt == 0 then 1 else nxt

/-- `Nat`（mod `2^32`）上の非ゼロ世代番号インクリメント（`0xFFFFFFFF -> 1`）。 -/
def nextGenNat (g : Nat) : Nat :=
  let nxt := (g + 1) % kGenModulus
  if nxt == 0 then 1 else nxt

/-- 永続 FSM ランタイム 1 インスタンスと共有カウンタのモデル状態。 -/
structure FsmRuntimeState where
  phase : FsmPhase
  gpuResourcesHeld : Bool
  activeFsms : Nat
  fsmCounted : Bool
  aqlCreateCount : Nat
  generation : Nat
  ctaPossiblyAlive : Bool
  ctrlBarrierPassed : Bool
  workerBarrierPassed : Bool
  completedCycles : Nat
  deriving DecidableEq, Repr

/-- 未初期化状態（他 FSM の既存常駐数 `baseActive` を保持可能）。 -/
def initialFsmState (baseActive : Nat := 0) : FsmRuntimeState where
  phase := .uninitialized
  gpuResourcesHeld := false
  activeFsms := baseActive
  fsmCounted := false
  aqlCreateCount := 0
  generation := 0
  ctaPossiblyAlive := false
  ctrlBarrierPassed := false
  workerBarrierPassed := false
  completedCycles := 0

/-- ライフサイクル遷移・トレース検証で返す構造化エラー。 -/
inductive FsmLifecycleError where
  | emptyEvents
  | baseActiveOverflow (baseActive : Nat)
  | initialGenerationOverflow (gen : Nat)
  | poisonedAbsorbing (index : Nat) (action : FsmAction)
  | earlyFreeGpuResources (index : Nat) (phase : FsmPhase)
  | secondAqlCreate (index : Nat) (phase : FsmPhase)
  | doubleDecrement (index : Nat) (phase : FsmPhase)
  | barrierOrderViolation (index : Nat) (phase : FsmPhase) (action : FsmAction)
  | invalidTransition (index : Nat) (phase : FsmPhase) (action : FsmAction)
  | observedGenerationZero (index : Nat)
  | observedGenerationMismatch (index expected actual : Nat)
  | observedActiveFsmsMismatch (index expected actual : Nat)
  | observedAqlCreateCountMismatch (index expected actual : Nat)
  | observedGpuResourcesMismatch (index : Nat) (phase : FsmPhase) (expected actual : Bool)
  deriving DecidableEq, Repr

def FsmLifecycleError.toMessage : FsmLifecycleError → String
  | .emptyEvents =>
      "events must not be empty"
  | .baseActiveOverflow b =>
      s!"base_active_fsms ({b}) must satisfy base_active_fsms + 1 < 2^32"
  | .initialGenerationOverflow g =>
      s!"initial_generation ({g}) must fit uint32 (< 2^32)"
  | .poisonedAbsorbing i act =>
      s!"event[{i}]: poisoned FSM is absorbing; action '{act.toName}' is rejected and GPU resources must remain held"
  | .earlyFreeGpuResources i ph =>
      s!"event[{i}]: free_gpu_resources rejected in phase '{ph.toName}' (use-after-free prevented; require initialized_idle after worker barrier)"
  | .secondAqlCreate i ph =>
      s!"event[{i}]: second init / aql_create rejected in phase '{ph.toName}' (persistent FSM must reuse existing AQL queue)"
  | .doubleDecrement i ph =>
      s!"event[{i}]: finish_stop_reuse rejected in phase '{ph.toName}' (double decrement / active_fsms underflow prevented)"
  | .barrierOrderViolation i ph act =>
      s!"event[{i}]: barrier order violation: action '{act.toName}' is not allowed in phase '{ph.toName}'"
  | .invalidTransition i ph act =>
      s!"event[{i}]: invalid transition: action '{act.toName}' is not allowed in phase '{ph.toName}'"
  | .observedGenerationZero i =>
      s!"event[{i}]: observed_generation must be non-zero (0 is forbidden after init)"
  | .observedGenerationMismatch i exp act =>
      s!"event[{i}]: observed_generation ({act}) does not match expected ({exp})"
  | .observedActiveFsmsMismatch i exp act =>
      s!"event[{i}]: observed_active_fsms ({act}) does not match expected ({exp})"
  | .observedAqlCreateCountMismatch i exp act =>
      s!"event[{i}]: observed_aql_create_count ({act}) does not match expected ({exp})"
  | .observedGpuResourcesMismatch i ph exp act =>
      s!"event[{i}]: observed_gpu_resources_held ({act}) does not match expected ({exp}) in phase '{ph.toName}'"

/-- `init` 時の初期世代番号（`seed == 0` なら `1`、`0 < seed < 2^32` なら `seed`）。 -/
def initGeneration (seed : Nat) : Nat :=
  let m := seed % kGenModulus
  if m == 0 then 1 else m

/-- 永続 FSM の 1 ステップ遷移関数（`initGenSeed` は `init` 時の開始世代番号テスト用シード）。 -/
def fsmStepAt (idx : Nat) (initGenSeed : Nat) (s : FsmRuntimeState) (act : FsmAction) :
    Except FsmLifecycleError FsmRuntimeState :=
  if s.phase == .poisoned then
    .error (.poisonedAbsorbing idx act)
  else
    match act with
    | .init =>
      if s.phase == .uninitialized then
        .ok {
          phase := .initializedIdle
          gpuResourcesHeld := true
          activeFsms := s.activeFsms
          fsmCounted := false
          aqlCreateCount := 1
          generation := initGeneration initGenSeed
          ctaPossiblyAlive := false
          ctrlBarrierPassed := true
          workerBarrierPassed := true
          completedCycles := 0
        }
      else
        .error (.secondAqlCreate idx s.phase)
    | .beginStart =>
      if s.phase == .initializedIdle && s.gpuResourcesHeld && !s.fsmCounted &&
         s.ctrlBarrierPassed && s.workerBarrierPassed && !s.ctaPossiblyAlive then
        .ok {
          s with
          phase := .starting
          activeFsms := s.activeFsms + 1
          fsmCounted := true
          generation := nextGenNat s.generation
          ctaPossiblyAlive := true
          ctrlBarrierPassed := false
          workerBarrierPassed := false
        }
      else
        .error (.invalidTransition idx s.phase act)
    | .startAck =>
      if s.phase == .starting && s.fsmCounted then
        .ok { s with phase := .running }
      else
        .error (.invalidTransition idx s.phase act)
    | .startSubmitFail =>
      if s.phase == .starting && s.fsmCounted && s.activeFsms > 0 then
        .ok {
          s with
          phase := .initializedIdle
          activeFsms := s.activeFsms - 1
          fsmCounted := false
          ctaPossiblyAlive := false
          ctrlBarrierPassed := true
          workerBarrierPassed := true
        }
      else
        .error (.invalidTransition idx s.phase act)
    | .startTimeout =>
      if s.phase == .starting then
        .ok { s with phase := .poisoned, gpuResourcesHeld := true, ctaPossiblyAlive := true }
      else
        .error (.invalidTransition idx s.phase act)
    | .requestStop =>
      if s.phase == .running then
        .ok { s with phase := .stopRequested }
      else
        .error (.invalidTransition idx s.phase act)
    | .ctaStoppedAck =>
      if s.phase == .stopRequested then
        .ok { s with phase := .ctaStopped }
      else
        .error (.barrierOrderViolation idx s.phase act)
    | .stopTimeout =>
      if s.phase == .stopRequested then
        .ok { s with phase := .poisoned, gpuResourcesHeld := true, ctaPossiblyAlive := true }
      else
        .error (.invalidTransition idx s.phase act)
    | .ctrlBarrierComplete =>
      if s.phase == .ctaStopped then
        .ok { s with phase := .ctrlBarrierDone, ctrlBarrierPassed := true }
      else
        .error (.barrierOrderViolation idx s.phase act)
    | .ctrlBarrierTimeout =>
      if s.phase == .ctaStopped then
        .ok { s with phase := .poisoned, gpuResourcesHeld := true, ctaPossiblyAlive := true }
      else
        .error (.invalidTransition idx s.phase act)
    | .workerBarrierComplete =>
      if s.phase == .ctrlBarrierDone && s.ctrlBarrierPassed then
        .ok { s with phase := .workerBarrierDone, workerBarrierPassed := true }
      else
        .error (.barrierOrderViolation idx s.phase act)
    | .workerBarrierTimeout =>
      if s.phase == .ctrlBarrierDone then
        .ok { s with phase := .poisoned, gpuResourcesHeld := true, ctaPossiblyAlive := true }
      else
        .error (.invalidTransition idx s.phase act)
    | .finishStopReuse =>
      if s.phase == .workerBarrierDone && s.fsmCounted && s.activeFsms > 0 &&
         s.ctrlBarrierPassed && s.workerBarrierPassed then
        .ok {
          s with
          phase := .initializedIdle
          activeFsms := s.activeFsms - 1
          fsmCounted := false
          ctaPossiblyAlive := false
          completedCycles := s.completedCycles + 1
        }
      else if s.phase == .initializedIdle || s.phase == .destroyed || s.phase == .uninitialized then
        .error (.doubleDecrement idx s.phase)
      else
        .error (.barrierOrderViolation idx s.phase act)
    | .freeGpuResources =>
      if s.phase == .initializedIdle && s.gpuResourcesHeld && !s.fsmCounted &&
         s.ctrlBarrierPassed && s.workerBarrierPassed && !s.ctaPossiblyAlive then
        .ok { s with phase := .destroyed, gpuResourcesHeld := false }
      else
        .error (.earlyFreeGpuResources idx s.phase)

/-- 既定シード (`initGenSeed = 0`, 初期世代 `1`) での 1 ステップ遷移。 -/
def fsmStep (s : FsmRuntimeState) (act : FsmAction) :
    Except FsmLifecycleError FsmRuntimeState :=
  fsmStepAt 0 0 s act

/-- アクション列を順次実行するマルチステップ遷移。 -/
def fsmRunTraceAt (idx : Nat) (initGenSeed : Nat) (s : FsmRuntimeState) :
    List FsmAction → Except FsmLifecycleError FsmRuntimeState
  | [] => .ok s
  | act :: rest =>
      match fsmStepAt idx initGenSeed s act with
      | .error e => .error e
      | .ok s'   => fsmRunTraceAt (idx + 1) initGenSeed s' rest

def fsmRunTrace (s : FsmRuntimeState) (acts : List FsmAction) :
    Except FsmLifecycleError FsmRuntimeState :=
  fsmRunTraceAt 0 0 s acts

/-! ## 状態不変条件 `FsmInvariant` -/

/-- 永続 `GpuMcuFsm` 状態機械が全到達可能状態で維持する不変条件。 -/
structure FsmInvariant (baseActive : Nat) (s : FsmRuntimeState) : Prop where
  activeExact : s.activeFsms = baseActive + (if s.fsmCounted then 1 else 0)
  countedMatchesPhase :
    s.fsmCounted = match s.phase with
      | .uninitialized | .initializedIdle | .destroyed => false
      | .starting | .running | .stopRequested | .ctaStopped
      | .ctrlBarrierDone | .workerBarrierDone | .poisoned => true
  resourcesHeldMatchesPhase :
    s.gpuResourcesHeld = match s.phase with
      | .uninitialized | .destroyed => false
      | _ => true
  aqlCreateExact :
    s.aqlCreateCount = if s.phase = .uninitialized then 0 else 1
  genNonZeroWhenLive :
    s.phase ≠ .uninitialized → 0 < s.generation ∧ s.generation < kGenModulus
  barriersWhenIdle :
    s.phase = .initializedIdle →
      s.ctrlBarrierPassed = true ∧ s.workerBarrierPassed = true ∧ s.ctaPossiblyAlive = false
  barriersWhenCtrlDone :
    s.phase = .ctrlBarrierDone → s.ctrlBarrierPassed = true
  barriersWhenWorkerDone :
    s.phase = .workerBarrierDone →
      s.ctrlBarrierPassed = true ∧ s.workerBarrierPassed = true
  barriersBeforeWorkerDone :
    (s.phase = .starting ∨ s.phase = .running ∨ s.phase = .stopRequested ∨
     s.phase = .ctaStopped ∨ s.phase = .ctrlBarrierDone) →
      s.workerBarrierPassed = false

/-! ## 定理群（安全性定理 1〜6 および基本補題） -/

/-- 定理 C.1（非ゼロ世代番号周回 / `UInt32`）:
`nextGenU32` は任意の 32-bit 入力に対して `0` を決して返さない。 -/
theorem nextGenU32_ne_zero (g : UInt32) : nextGenU32 g ≠ 0 := by
  unfold nextGenU32
  dsimp only
  split
  · decide
  · rename_i h
    intro hZero
    apply h
    simp [hZero]

/-- 定理 C.2（`UInt32` 最大値周回）: `0xFFFFFFFF` の次の世代番号は `0` を飛ばして `1` になる。 -/
theorem nextGenU32_max_wraps_to_one : nextGenU32 (UInt32.ofNat 0xFFFFFFFF) = 1 := by
  decide

/-- 定理 C.3（非ゼロ世代番号周回 / `Nat`）:
`nextGenNat` は常に `0 < nextGenNat g < 2^32` を満たし、`0` を返さない。 -/
theorem nextGenNat_bounds (g : Nat) : 0 < nextGenNat g ∧ nextGenNat g < kGenModulus := by
  unfold nextGenNat kGenModulus
  dsimp only
  split
  · constructor <;> omega
  · rename_i h
    have hNe : (g + 1) % 2 ^ 32 ≠ 0 := by
      intro hz
      apply h
      simp [hz]
    have hLt : (g + 1) % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
    omega

/-- 定理 C.4（世代番号の非停滞性）:
任意の有効世代 `0 < g < 2^32` に対して `nextGenNat g ≠ g` が成り立つ。 -/
theorem nextGenNat_ne_self (g : Nat) (hPos : 0 < g) (hLt : g < kGenModulus) :
    nextGenNat g ≠ g := by
  unfold nextGenNat kGenModulus at *
  dsimp only
  split
  · rename_i h
    have hEq : (g + 1) % 2 ^ 32 = 0 := by simpa using h
    omega
  · rename_i h
    have hNe : (g + 1) % 2 ^ 32 ≠ 0 := by
      intro hz
      apply h
      simp [hz]
    have hDiv : g + 1 < 2 ^ 32 := by
      by_cases hMax : g + 1 = 2 ^ 32
      · exfalso; apply hNe; simp [hMax]
      · omega
    rw [Nat.mod_eq_of_lt hDiv]
    omega

private theorem initGeneration_bounds (seed : Nat) :
    0 < initGeneration seed ∧ initGeneration seed < kGenModulus := by
  unfold initGeneration kGenModulus
  dsimp only
  split
  · constructor <;> omega
  · rename_i h
    have hNe : seed % 2 ^ 32 ≠ 0 := by
      intro hz; apply h; simp [hz]
    have hLt : seed % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
    omega

/-- 定理 C.5（初期状態の不変条件成立） -/
theorem initialFsmState_invariant (baseActive : Nat) :
    FsmInvariant baseActive (initialFsmState baseActive) := by
  refine
    { activeExact := by simp [initialFsmState]
      countedMatchesPhase := rfl
      resourcesHeldMatchesPhase := rfl
      aqlCreateExact := rfl
      genNonZeroWhenLive := by intro h; exact False.elim (h rfl)
      barriersWhenIdle := by intro h; cases h
      barriersWhenCtrlDone := by intro h; cases h
      barriersWhenWorkerDone := by intro h; cases h
      barriersBeforeWorkerDone := by
        intro h
        rcases h with h | h | h | h | h <;> cases h }

/-- 定理 C.6（1 ステップ遷移による不変条件保存） -/
theorem fsmStepAt_preserves_invariant (baseActive idx seed : Nat) (s s' : FsmRuntimeState)
    (act : FsmAction) (hInv : FsmInvariant baseActive s)
    (hStep : fsmStepAt idx seed s act = .ok s') :
    FsmInvariant baseActive s' := by
  unfold fsmStepAt at hStep
  split at hStep
  · contradiction
  rename_i hNotPois
  cases act with
  | init =>
    dsimp only at hStep
    split at hStep
    · rename_i hPh
      have hU : s.phase = .uninitialized := by simpa using hPh
      injection hStep with hEq
      subst hEq
      have hCnt : s.fsmCounted = false := by rw [hInv.countedMatchesPhase, hU]
      have hAct : s.activeFsms = baseActive := by simpa [hCnt] using hInv.activeExact
      refine
        { activeExact := by simpa using hAct
          countedMatchesPhase := rfl
          resourcesHeldMatchesPhase := rfl
          aqlCreateExact := rfl
          genNonZeroWhenLive := fun _ => initGeneration_bounds seed
          barriersWhenIdle := fun _ => ⟨rfl, rfl, rfl⟩
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := by
            intro h; rcases h with h | h | h | h | h <;> cases h }
    · contradiction
  | beginStart =>
    dsimp only at hStep
    split at hStep
    · rename_i hCond
      simp only [Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hCond
      obtain ⟨⟨⟨⟨⟨hPh, _⟩, hCnt⟩, _⟩, _⟩, _⟩ := hCond
      injection hStep with hEq
      subst hEq
      have hAct : s.activeFsms = baseActive := by simpa [hCnt] using hInv.activeExact
      refine
        { activeExact := by simp [hAct]
          countedMatchesPhase := rfl
          resourcesHeldMatchesPhase := by
            have hr := hInv.resourcesHeldMatchesPhase
            rw [hPh] at hr
            exact hr
          aqlCreateExact := by
            have ha := hInv.aqlCreateExact
            rw [hPh] at ha
            simpa using ha
          genNonZeroWhenLive := fun _ => nextGenNat_bounds s.generation
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := fun _ => rfl }
    · contradiction
  | startAck =>
    dsimp only at hStep
    split at hStep
    · rename_i hCond
      simp only [Bool.and_eq_true, beq_iff_eq] at hCond
      obtain ⟨hPh, hCnt⟩ := hCond
      injection hStep with hEq
      subst hEq
      refine
        { activeExact := hInv.activeExact
          countedMatchesPhase := hCnt
          resourcesHeldMatchesPhase := by simpa [hPh] using hInv.resourcesHeldMatchesPhase
          aqlCreateExact := by simpa [hPh] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hPh]; decide)
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := fun _ => hInv.barriersBeforeWorkerDone (.inl hPh) }
    · contradiction
  | startSubmitFail =>
    dsimp only at hStep
    split at hStep
    · rename_i hCond
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hCond
      obtain ⟨⟨hPh, hCnt⟩, _⟩ := hCond
      injection hStep with hEq
      subst hEq
      have hAct : s.activeFsms = baseActive + 1 := by simpa [hCnt] using hInv.activeExact
      refine
        { activeExact := by simp [hAct]
          countedMatchesPhase := rfl
          resourcesHeldMatchesPhase := by simpa [hPh] using hInv.resourcesHeldMatchesPhase
          aqlCreateExact := by simpa [hPh] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hPh]; decide)
          barriersWhenIdle := fun _ => ⟨rfl, rfl, rfl⟩
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := by
            intro h; rcases h with h | h | h | h | h <;> cases h }
    · contradiction
  | startTimeout =>
    dsimp only at hStep
    split at hStep
    · rename_i hPh
      have hS : s.phase = .starting := by simpa using hPh
      injection hStep with hEq
      subst hEq
      refine
        { activeExact := hInv.activeExact
          countedMatchesPhase := by simpa [hS] using hInv.countedMatchesPhase
          resourcesHeldMatchesPhase := rfl
          aqlCreateExact := by simpa [hS] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hS]; decide)
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := by
            intro h; rcases h with h | h | h | h | h <;> cases h }
    · contradiction
  | requestStop =>
    dsimp only at hStep
    split at hStep
    · rename_i hPh
      have hR : s.phase = .running := by simpa using hPh
      injection hStep with hEq
      subst hEq
      refine
        { activeExact := hInv.activeExact
          countedMatchesPhase := by simpa [hR] using hInv.countedMatchesPhase
          resourcesHeldMatchesPhase := by simpa [hR] using hInv.resourcesHeldMatchesPhase
          aqlCreateExact := by simpa [hR] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hR]; decide)
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := fun _ => hInv.barriersBeforeWorkerDone (.inr (.inl hR)) }
    · contradiction
  | ctaStoppedAck =>
    dsimp only at hStep
    split at hStep
    · rename_i hPh
      have hSR : s.phase = .stopRequested := by simpa using hPh
      injection hStep with hEq
      subst hEq
      refine
        { activeExact := hInv.activeExact
          countedMatchesPhase := by simpa [hSR] using hInv.countedMatchesPhase
          resourcesHeldMatchesPhase := by simpa [hSR] using hInv.resourcesHeldMatchesPhase
          aqlCreateExact := by simpa [hSR] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hSR]; decide)
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := fun _ =>
            hInv.barriersBeforeWorkerDone (.inr (.inr (.inl hSR))) }
    · contradiction
  | stopTimeout =>
    dsimp only at hStep
    split at hStep
    · rename_i hPh
      have hSR : s.phase = .stopRequested := by simpa using hPh
      injection hStep with hEq
      subst hEq
      refine
        { activeExact := hInv.activeExact
          countedMatchesPhase := by simpa [hSR] using hInv.countedMatchesPhase
          resourcesHeldMatchesPhase := rfl
          aqlCreateExact := by simpa [hSR] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hSR]; decide)
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := by
            intro h; rcases h with h | h | h | h | h <;> cases h }
    · contradiction
  | ctrlBarrierComplete =>
    dsimp only at hStep
    split at hStep
    · rename_i hPh
      have hCS : s.phase = .ctaStopped := by simpa using hPh
      injection hStep with hEq
      subst hEq
      refine
        { activeExact := hInv.activeExact
          countedMatchesPhase := by simpa [hCS] using hInv.countedMatchesPhase
          resourcesHeldMatchesPhase := by simpa [hCS] using hInv.resourcesHeldMatchesPhase
          aqlCreateExact := by simpa [hCS] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hCS]; decide)
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := fun _ => rfl
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := fun _ =>
            hInv.barriersBeforeWorkerDone (.inr (.inr (.inr (.inl hCS)))) }
    · contradiction
  | ctrlBarrierTimeout =>
    dsimp only at hStep
    split at hStep
    · rename_i hPh
      have hCS : s.phase = .ctaStopped := by simpa using hPh
      injection hStep with hEq
      subst hEq
      refine
        { activeExact := hInv.activeExact
          countedMatchesPhase := by simpa [hCS] using hInv.countedMatchesPhase
          resourcesHeldMatchesPhase := rfl
          aqlCreateExact := by simpa [hCS] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hCS]; decide)
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := by
            intro h; rcases h with h | h | h | h | h <;> cases h }
    · contradiction
  | workerBarrierComplete =>
    dsimp only at hStep
    split at hStep
    · rename_i hCond
      simp only [Bool.and_eq_true, beq_iff_eq] at hCond
      obtain ⟨hPh, hCtrl⟩ := hCond
      injection hStep with hEq
      subst hEq
      refine
        { activeExact := hInv.activeExact
          countedMatchesPhase := by simpa [hPh] using hInv.countedMatchesPhase
          resourcesHeldMatchesPhase := by simpa [hPh] using hInv.resourcesHeldMatchesPhase
          aqlCreateExact := by simpa [hPh] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hPh]; decide)
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := fun _ => ⟨hCtrl, rfl⟩
          barriersBeforeWorkerDone := by
            intro h; rcases h with h | h | h | h | h <;> cases h }
    · contradiction
  | workerBarrierTimeout =>
    dsimp only at hStep
    split at hStep
    · rename_i hPh
      have hCB : s.phase = .ctrlBarrierDone := by simpa using hPh
      injection hStep with hEq
      subst hEq
      refine
        { activeExact := hInv.activeExact
          countedMatchesPhase := by simpa [hCB] using hInv.countedMatchesPhase
          resourcesHeldMatchesPhase := rfl
          aqlCreateExact := by simpa [hCB] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hCB]; decide)
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := by
            intro h; rcases h with h | h | h | h | h <;> cases h }
    · contradiction
  | finishStopReuse =>
    dsimp only at hStep
    split at hStep
    · rename_i hCond
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hCond
      obtain ⟨⟨⟨⟨hPh, hCnt⟩, _⟩, hCtrl⟩, hWork⟩ := hCond
      injection hStep with hEq
      subst hEq
      have hAct : s.activeFsms = baseActive + 1 := by simpa [hCnt] using hInv.activeExact
      refine
        { activeExact := by simp [hAct]
          countedMatchesPhase := rfl
          resourcesHeldMatchesPhase := by simpa [hPh] using hInv.resourcesHeldMatchesPhase
          aqlCreateExact := by simpa [hPh] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hPh]; decide)
          barriersWhenIdle := fun _ => ⟨hCtrl, hWork, rfl⟩
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := by
            intro h; rcases h with h | h | h | h | h <;> cases h }
    · split at hStep <;> contradiction
  | freeGpuResources =>
    dsimp only at hStep
    split at hStep
    · rename_i hCond
      simp only [Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hCond
      obtain ⟨⟨⟨⟨⟨hPh, _⟩, hCnt⟩, _⟩, _⟩, _⟩ := hCond
      injection hStep with hEq
      subst hEq
      refine
        { activeExact := hInv.activeExact
          countedMatchesPhase := hCnt
          resourcesHeldMatchesPhase := rfl
          aqlCreateExact := by simpa [hPh] using hInv.aqlCreateExact
          genNonZeroWhenLive := fun _ => hInv.genNonZeroWhenLive (by rw [hPh]; decide)
          barriersWhenIdle := by intro h; cases h
          barriersWhenCtrlDone := by intro h; cases h
          barriersWhenWorkerDone := by intro h; cases h
          barriersBeforeWorkerDone := by
            intro h; rcases h with h | h | h | h | h <;> cases h }
    · contradiction

/-- 定理 C.7（マルチステップ遷移による不変条件保存） -/
theorem fsmRunTraceAt_preserves_invariant (baseActive idx seed : Nat) (s s' : FsmRuntimeState)
    (acts : List FsmAction) (hInv : FsmInvariant baseActive s)
    (hRun : fsmRunTraceAt idx seed s acts = .ok s') :
    FsmInvariant baseActive s' := by
  induction acts generalizing idx s with
  | nil =>
    unfold fsmRunTraceAt at hRun
    injection hRun with hEq
    subst hEq
    exact hInv
  | cons act rest ih =>
    unfold fsmRunTraceAt at hRun
    cases hStep : fsmStepAt idx seed s act with
    | error e => rw [hStep] at hRun; contradiction
    | ok sMid =>
      rw [hStep] at hRun
      exact ih (idx + 1) sMid (fsmStepAt_preserves_invariant baseActive idx seed s sMid act hInv hStep) hRun

/-- 定理 C.8（安全性定理 1a — 早期解放禁止 / No Use-After-Free）:
`free_gpu_resources` が成功した場合、解放直前状態は必ず `initializedIdle` であり、
`fsmCounted = false`（本 FSM の `active_fsms` 寄与 = 0）、両キュー AQL バリア通過済み、
`ctaPossiblyAlive = false`、解放後は `destroyed` かつ `gpuResourcesHeld = false` である。 -/
theorem free_gpu_resources_requires_initialized_idle (baseActive idx seed : Nat)
    (s s' : FsmRuntimeState) (hInv : FsmInvariant baseActive s)
    (hFree : fsmStepAt idx seed s .freeGpuResources = .ok s') :
    s.phase = .initializedIdle ∧
    s.fsmCounted = false ∧
    s.activeFsms = baseActive ∧
    s.ctrlBarrierPassed = true ∧
    s.workerBarrierPassed = true ∧
    s.ctaPossiblyAlive = false ∧
    s'.phase = .destroyed ∧
    s'.gpuResourcesHeld = false := by
  unfold fsmStepAt at hFree
  split at hFree
  · contradiction
  dsimp only at hFree
  split at hFree
  · rename_i hCond
    simp only [Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hCond
    obtain ⟨⟨⟨⟨⟨hPh, _⟩, hCnt⟩, hCtrl⟩, hWork⟩, hCta⟩ := hCond
    injection hFree with hEq
    subst hEq
    have hAct : s.activeFsms = baseActive := by simpa [hCnt] using hInv.activeExact
    exact ⟨hPh, hCnt, hAct, hCtrl, hWork, hCta, rfl, rfl⟩
  · contradiction

/-- 定理 C.9（安全性定理 1b — 実行中・停止途中・`Poisoned` 状態からの解放不能）:
`Starting / Running / StopRequested / CtaStopped / CtrlBarrierDone / WorkerBarrierDone / Poisoned`
のいずれの状態からも `free_gpu_resources` は必ずエラーで拒否される。 -/
theorem free_gpu_resources_rejected_before_idle (idx seed : Nat) (s : FsmRuntimeState)
    (hBad : s.phase = .starting ∨ s.phase = .running ∨ s.phase = .stopRequested ∨
            s.phase = .ctaStopped ∨ s.phase = .ctrlBarrierDone ∨
            s.phase = .workerBarrierDone ∨ s.phase = .poisoned) :
    ∃ e, fsmStepAt idx seed s .freeGpuResources = .error e := by
  unfold fsmStepAt
  rcases hBad with h | h | h | h | h | h | h <;> simp [h]

/-- 定理 C.10（安全性定理 2a — `Poisoned` 状態の完全吸収性・単一ステップ）:
一度 `Poisoned` に遷移すると、`beginStart` / `finishStopReuse` / `freeGpuResources` を含む
すべてのアクションが拒否される。 -/
theorem poisoned_rejects_all_actions (idx seed : Nat) (s : FsmRuntimeState) (act : FsmAction)
    (hPois : s.phase = .poisoned) :
    fsmStepAt idx seed s act = .error (.poisonedAbsorbing idx act) := by
  unfold fsmStepAt
  simp [hPois]

/-- 定理 C.11（安全性定理 2b — `Poisoned` の多ステップ吸収性と GPU 資源保持）:
不変条件を満たす `Poisoned` 状態から成功する任意のトレースは空列のみであり、
`Poisoned` から脱出できず GPU 参照中メモリ (`gpuResourcesHeld = true`) を必ず保持する。 -/
theorem poisoned_absorbing_and_retains_gpu_resources (baseActive idx seed : Nat)
    (s s' : FsmRuntimeState) (acts : List FsmAction)
    (hInv : FsmInvariant baseActive s) (hPois : s.phase = .poisoned)
    (hRun : fsmRunTraceAt idx seed s acts = .ok s') :
    acts = [] ∧ s' = s ∧ s'.phase = .poisoned ∧ s'.gpuResourcesHeld = true := by
  cases acts with
  | nil =>
    unfold fsmRunTraceAt at hRun
    injection hRun with hEq
    subst hEq
    have hHeld : s.gpuResourcesHeld = true := by simpa [hPois] using hInv.resourcesHeldMatchesPhase
    exact ⟨rfl, rfl, hPois, hHeld⟩
  | cons act rest =>
    unfold fsmRunTraceAt at hRun
    rw [poisoned_rejects_all_actions idx seed s act hPois] at hRun
    contradiction

/-- 定理 C.12（安全性定理 3a — 原子的常駐数 `active_fsms` の非負・単一計上・残存ゼロ）:
任意の到達可能状態で `baseActive ≤ activeFsms ≤ baseActive + 1` が成り立ち、
`InitializedIdle` / `Destroyed` では停止漏れ残存がなく `activeFsms = baseActive` となる。 -/
theorem active_fsms_bounded_and_clean_on_idle (baseActive : Nat) (s : FsmRuntimeState)
    (hInv : FsmInvariant baseActive s) :
    baseActive ≤ s.activeFsms ∧
    s.activeFsms ≤ baseActive + 1 ∧
    ((s.phase = .initializedIdle ∨ s.phase = .destroyed) → s.activeFsms = baseActive) := by
  have hAct := hInv.activeExact
  refine ⟨?_, ?_, ?_⟩
  · cases hc : s.fsmCounted <;> simp [hc] at hAct <;> omega
  · cases hc : s.fsmCounted <;> simp [hc] at hAct <;> omega
  · intro hPh
    rcases hPh with h | h <;>
    · have hc : s.fsmCounted = false := by rw [hInv.countedMatchesPhase, h]
      simpa [hc] using hAct

/-- 定理 C.13（安全性定理 3b — `finishStopReuse` のちょうど 1 回減算と二重減算拒否）:
`finishStopReuse` は `activeFsms` をちょうど 1 だけ減算し、直後の 2 回目 `finishStopReuse` は
`doubleDecrement` で必ず拒否される。 -/
theorem finish_stop_single_decrement_no_double_sub (baseActive idx seed : Nat)
    (s s' : FsmRuntimeState) (hInv : FsmInvariant baseActive s)
    (hStep : fsmStepAt idx seed s .finishStopReuse = .ok s') :
    s'.activeFsms + 1 = s.activeFsms ∧
    s'.activeFsms = baseActive ∧
    fsmStepAt (idx + 1) seed s' .finishStopReuse = .error (.doubleDecrement (idx + 1) .initializedIdle) := by
  unfold fsmStepAt at hStep
  split at hStep; · contradiction
  dsimp only at hStep
  split at hStep
  · rename_i hCond
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hCond
    obtain ⟨⟨⟨⟨_, hCnt⟩, _⟩, _⟩, _⟩ := hCond
    injection hStep with hEq
    subst hEq
    have hAct : s.activeFsms = baseActive + 1 := by simpa [hCnt] using hInv.activeExact
    refine ⟨by dsimp only; omega, by dsimp only; omega, ?_⟩
    unfold fsmStepAt
    simp
  · split at hStep <;> contradiction

/-- 定理 C.14（安全性定理 3c — 起動失敗共通回収 `startSubmitFail` の単一減算）:
`beginStart` 直後の `startSubmitFail` は `activeFsms` をちょうど 1 戻し、元の `baseActive` に復帰する。 -/
theorem start_submit_fail_restores_active_fsms (baseActive idx seed : Nat)
    (s s' : FsmRuntimeState) (hInv : FsmInvariant baseActive s)
    (hStep : fsmStepAt idx seed s .startSubmitFail = .ok s') :
    s'.activeFsms + 1 = s.activeFsms ∧ s'.activeFsms = baseActive ∧ s'.phase = .initializedIdle := by
  unfold fsmStepAt at hStep
  split at hStep; · contradiction
  dsimp only at hStep
  split at hStep
  · rename_i hCond
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hCond
    obtain ⟨⟨_, hCnt⟩, _⟩ := hCond
    injection hStep with hEq
    subst hEq
    have hAct : s.activeFsms = baseActive + 1 := by simpa [hCnt] using hInv.activeExact
    exact ⟨by dsimp only; omega, by dsimp only; omega, rfl⟩
  · contradiction

/-- 定理 C.15（安全性定理 4 — 初期化以降の全到達可能状態で世代番号は非ゼロ） -/
theorem reachable_post_init_generation_nonzero (baseActive seed : Nat)
    (acts : List FsmAction) (s' : FsmRuntimeState)
    (hRun : fsmRunTraceAt 0 seed (initialFsmState baseActive) acts = .ok s')
    (hLive : s'.phase ≠ .uninitialized) :
    0 < s'.generation ∧ s'.generation < kGenModulus := by
  have hInv := fsmRunTraceAt_preserves_invariant baseActive 0 seed _ s' acts
    (initialFsmState_invariant baseActive) hRun
  exact hInv.genNonZeroWhenLive hLive

/-- 定理 C.16（安全性定理 5 — 再利用サイクルで AQL キュー再確保ゼロ）:
初回 `init` 後の任意の状態から任意の正当な遷移列（複数回の `beginStart → ... → finishStopReuse` 含む）を
実行しても、`aqlCreateCount` は常に `1` のまま不変である。 -/
theorem reuse_trace_preserves_aql_create_count_one (baseActive idx seed : Nat)
    (s s' : FsmRuntimeState) (acts : List FsmAction)
    (hInv : FsmInvariant baseActive s) (hInit : s.phase ≠ .uninitialized)
    (hRun : fsmRunTraceAt idx seed s acts = .ok s') :
    s'.aqlCreateCount = 1 ∧ s'.aqlCreateCount = s.aqlCreateCount := by
  have hStepNeUninit : ∀ i sd st act st', st.phase ≠ .uninitialized →
      fsmStepAt i sd st act = .ok st' → st'.phase ≠ .uninitialized := by
    intro i sd st act st' hNe hSt
    unfold fsmStepAt at hSt
    split at hSt; · contradiction
    cases act <;> dsimp only at hSt
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · split at hSt <;> contradiction
    · split at hSt
      · injection hSt with hEq; subst hEq; simp
      · contradiction
  have hStayLive : ∀ i st as st', st.phase ≠ .uninitialized →
      fsmRunTraceAt i seed st as = .ok st' → st'.phase ≠ .uninitialized := by
    intro i st as st'
    induction as generalizing i st with
    | nil =>
      intro hNe hR
      unfold fsmRunTraceAt at hR
      injection hR with hEq
      subst hEq
      exact hNe
    | cons a rest ih =>
      intro hNe hR
      unfold fsmRunTraceAt at hR
      cases hS : fsmStepAt i seed st a with
      | error e => rw [hS] at hR; contradiction
      | ok sMid =>
        rw [hS] at hR
        exact ih (i + 1) sMid (hStepNeUninit i seed st a sMid hNe hS) hR
  have hInv' := fsmRunTraceAt_preserves_invariant baseActive idx seed s s' acts hInv hRun
  have hLive' := hStayLive idx s acts s' hInit hRun
  have ha1 : s.aqlCreateCount = 1 := by simpa [hInit] using hInv.aqlCreateExact
  have ha2 : s'.aqlCreateCount = 1 := by simpa [hLive'] using hInv'.aqlCreateExact
  exact ⟨ha2, by rw [ha1, ha2]⟩

/-- 定理 C.17（安全性定理 6 — 停止→制御バリア→ワーカーバリアの厳密順序強制）:
1. `StopRequested` では `ctrlBarrierComplete` / `workerBarrierComplete` / `finishStopReuse` がすべて拒否される。
2. `CtaStopped` では `workerBarrierComplete` / `finishStopReuse` がともに拒否される。 -/
theorem stop_barrier_order_enforced (idx seed : Nat) (s : FsmRuntimeState) :
    (s.phase = .stopRequested →
      (∃ e, fsmStepAt idx seed s .ctrlBarrierComplete = .error e) ∧
      (∃ e, fsmStepAt idx seed s .workerBarrierComplete = .error e) ∧
      (∃ e, fsmStepAt idx seed s .finishStopReuse = .error e)) ∧
    (s.phase = .ctaStopped →
      (∃ e, fsmStepAt idx seed s .workerBarrierComplete = .error e) ∧
      (∃ e, fsmStepAt idx seed s .finishStopReuse = .error e)) := by
  constructor
  · intro hSR
    refine ⟨?_, ?_, ?_⟩ <;> (unfold fsmStepAt; simp [hSR])
  · intro hCS
    refine ⟨?_, ?_⟩ <;> (unfold fsmStepAt; simp [hCS])

/-! ## 実行トレース検証チェッカー（`shelf-mcu-cert check-fsm-lifecycle` 用） -/

/-- 実行トレース JSON の 1 イベント仕様。 -/
structure FsmTraceEvent where
  action : FsmAction
  observedActiveFsms : Nat
  observedAqlCreateCount : Nat
  observedGeneration : Nat
  observedGpuResourcesHeld : Bool
  deriving DecidableEq, Repr

/-- 永続 FSM ライフサイクル実行トレース仕様。 -/
structure FsmLifecycleTraceSpec where
  baseActiveFsms : Nat
  initialGeneration : Nat
  events : List FsmTraceEvent
  deriving DecidableEq, Repr

/-- トレースの各イベントがモデル状態遷移と観測値に完全一致するか再帰検査する。 -/
def checkTraceEvents (initGenSeed : Nat) (idx : Nat) (s : FsmRuntimeState) :
    List FsmTraceEvent → Except FsmLifecycleError FsmRuntimeState
  | [] => .ok s
  | ev :: rest =>
      match fsmStepAt idx initGenSeed s ev.action with
      | .error e => .error e
      | .ok s' =>
          if ev.observedGeneration == 0 then
            .error (.observedGenerationZero idx)
          else if ev.observedGeneration != s'.generation then
            .error (.observedGenerationMismatch idx s'.generation ev.observedGeneration)
          else if ev.observedActiveFsms != s'.activeFsms then
            .error (.observedActiveFsmsMismatch idx s'.activeFsms ev.observedActiveFsms)
          else if ev.observedAqlCreateCount != s'.aqlCreateCount then
            .error (.observedAqlCreateCountMismatch idx s'.aqlCreateCount ev.observedAqlCreateCount)
          else if ev.observedGpuResourcesHeld != s'.gpuResourcesHeld then
            .error (.observedGpuResourcesMismatch idx s'.phase s'.gpuResourcesHeld ev.observedGpuResourcesHeld)
          else
            checkTraceEvents initGenSeed (idx + 1) s' rest

/-- 永続 FSM ライフサイクル実行トレースの決定可能チェッカー。 -/
def checkFsmLifecycleTrace (spec : FsmLifecycleTraceSpec) :
    Except FsmLifecycleError FsmRuntimeState :=
  if spec.events.isEmpty then
    .error .emptyEvents
  else if spec.baseActiveFsms + 1 ≥ kGenModulus then
    .error (.baseActiveOverflow spec.baseActiveFsms)
  else if spec.initialGeneration ≥ kGenModulus then
    .error (.initialGenerationOverflow spec.initialGeneration)
  else
    checkTraceEvents spec.initialGeneration 0 (initialFsmState spec.baseActiveFsms) spec.events

/-- 永続 FSM ライフサイクル実行トレースの安全性述語。 -/
structure FsmLifecycleTraceSafe (spec : FsmLifecycleTraceSpec) (finalState : FsmRuntimeState) : Prop where
  nonEmpty : 0 < spec.events.length
  baseInRange : spec.baseActiveFsms + 1 < kGenModulus
  initGenInRange : spec.initialGeneration < kGenModulus
  traceValid :
    fsmRunTraceAt 0 spec.initialGeneration (initialFsmState spec.baseActiveFsms)
      (spec.events.map (·.action)) = .ok finalState
  finalInvariant : FsmInvariant spec.baseActiveFsms finalState
  allObservedGensNonZero : ∀ ev ∈ spec.events, 0 < ev.observedGeneration

private theorem checkTraceEvents_sound (baseActive seed idx : Nat) (s finalState : FsmRuntimeState)
    (evs : List FsmTraceEvent) (hInv : FsmInvariant baseActive s)
    (hOk : checkTraceEvents seed idx s evs = .ok finalState) :
    fsmRunTraceAt idx seed s (evs.map (·.action)) = .ok finalState ∧
    FsmInvariant baseActive finalState ∧
    (∀ ev ∈ evs, 0 < ev.observedGeneration) := by
  induction evs generalizing idx s with
  | nil =>
    unfold checkTraceEvents at hOk
    injection hOk with hEq
    subst hEq
    exact ⟨rfl, hInv, by intro _ hm; cases hm⟩
  | cons ev rest ih =>
    unfold checkTraceEvents at hOk
    cases hStep : fsmStepAt idx seed s ev.action with
    | error e => rw [hStep] at hOk; contradiction
    | ok sMid =>
      rw [hStep] at hOk
      dsimp only at hOk
      split at hOk; · contradiction
      split at hOk; · contradiction
      split at hOk; · contradiction
      split at hOk; · contradiction
      split at hOk; · contradiction
      rename_i hGenNz _ _ _ _
      have hEvGenPos : 0 < ev.observedGeneration := by
        have hNe : ev.observedGeneration ≠ 0 := by
          intro hz
          apply hGenNz
          simp [hz]
        omega
      have hInvMid := fsmStepAt_preserves_invariant baseActive idx seed s sMid ev.action hInv hStep
      obtain ⟨hRestRun, hFinalInv, hRestGen⟩ := ih (idx + 1) sMid hInvMid hOk
      refine ⟨?_, hFinalInv, ?_⟩
      · simp only [List.map_cons, fsmRunTraceAt, hStep]
        exact hRestRun
      · intro x hMem
        cases hMem with
        | head => exact hEvGenPos
        | tail _ hIn => exact hRestGen x hIn

/-- 定理 C.18（Stage C 実行トレースチェッカー健全性定理）:
`checkFsmLifecycleTrace spec = .ok finalState` が成立すれば、
`FsmLifecycleTraceSafe spec finalState` が必ず成り立つ。 -/
theorem checkFsmLifecycleTrace_sound (spec : FsmLifecycleTraceSpec) (finalState : FsmRuntimeState)
    (hOk : checkFsmLifecycleTrace spec = .ok finalState) :
    FsmLifecycleTraceSafe spec finalState := by
  unfold checkFsmLifecycleTrace at hOk
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  rename_i hNonEmpty hBase hGen
  have hLenPos : 0 < spec.events.length := by
    cases he : spec.events with
    | nil => exfalso; apply hNonEmpty; simp [he]
    | cons _ _ => simp
  obtain ⟨hRun, hInv, hObsGen⟩ :=
    checkTraceEvents_sound spec.baseActiveFsms spec.initialGeneration 0
      (initialFsmState spec.baseActiveFsms) finalState spec.events
      (initialFsmState_invariant spec.baseActiveFsms) hOk
  exact
    { nonEmpty := hLenPos
      baseInRange := by omega
      initGenInRange := by omega
      traceValid := hRun
      finalInvariant := hInv
      allObservedGensNonZero := hObsGen }

/-! ## 代表的正例・5 種違反反例の機械証明 -/

/-- 定理 C.19（正例受理: `init → start → stop(cta+ctrl+worker) → start → stop → shutdown`）:
永続 FSM を 2 サイクル再利用してから正常解放するトレースは受理され、`aqlCreateCount = 1`・
`completedCycles = 2`・`activeFsms = 0`・`phase = destroyed` となる。 -/
theorem checkFsmLifecycleTrace_accepts_reuse_and_shutdown :
    ∃ s, checkFsmLifecycleTrace
      { baseActiveFsms := 0
        initialGeneration := 0xFFFFFFFF
        events :=
          [ ⟨.init, 0, 1, 0xFFFFFFFF, true⟩
          , ⟨.beginStart, 1, 1, 1, true⟩
          , ⟨.startAck, 1, 1, 1, true⟩
          , ⟨.requestStop, 1, 1, 1, true⟩
          , ⟨.ctaStoppedAck, 1, 1, 1, true⟩
          , ⟨.ctrlBarrierComplete, 1, 1, 1, true⟩
          , ⟨.workerBarrierComplete, 1, 1, 1, true⟩
          , ⟨.finishStopReuse, 0, 1, 1, true⟩
          , ⟨.beginStart, 1, 1, 2, true⟩
          , ⟨.startAck, 1, 1, 2, true⟩
          , ⟨.requestStop, 1, 1, 2, true⟩
          , ⟨.ctaStoppedAck, 1, 1, 2, true⟩
          , ⟨.ctrlBarrierComplete, 1, 1, 2, true⟩
          , ⟨.workerBarrierComplete, 1, 1, 2, true⟩
          , ⟨.finishStopReuse, 0, 1, 2, true⟩
          , ⟨.freeGpuResources, 0, 1, 2, false⟩ ] } = .ok s ∧
      s.phase = .destroyed ∧ s.aqlCreateCount = 1 ∧ s.completedCycles = 2 ∧ s.activeFsms = 0 := by
  refine ⟨_, rfl, rfl, rfl, rfl, rfl⟩

/-- 定理 C.20（反例拒否 1: ワーカーバリア完了前の早期解放） -/
theorem checkFsmLifecycleTrace_rejects_free_before_worker_barrier :
    ∃ e, checkFsmLifecycleTrace
      { baseActiveFsms := 0
        initialGeneration := 0
        events :=
          [ ⟨.init, 0, 1, 1, true⟩
          , ⟨.beginStart, 1, 1, 2, true⟩
          , ⟨.startAck, 1, 1, 2, true⟩
          , ⟨.requestStop, 1, 1, 2, true⟩
          , ⟨.ctaStoppedAck, 1, 1, 2, true⟩
          , ⟨.ctrlBarrierComplete, 1, 1, 2, true⟩
          , ⟨.freeGpuResources, 1, 1, 2, false⟩ ] } = .error e :=
  ⟨.earlyFreeGpuResources 6 .ctrlBarrierDone, rfl⟩

/-- 定理 C.21（反例拒否 2: `active_fsms` 二重減算） -/
theorem checkFsmLifecycleTrace_rejects_double_decrement :
    ∃ e, checkFsmLifecycleTrace
      { baseActiveFsms := 0
        initialGeneration := 0
        events :=
          [ ⟨.init, 0, 1, 1, true⟩
          , ⟨.beginStart, 1, 1, 2, true⟩
          , ⟨.startAck, 1, 1, 2, true⟩
          , ⟨.requestStop, 1, 1, 2, true⟩
          , ⟨.ctaStoppedAck, 1, 1, 2, true⟩
          , ⟨.ctrlBarrierComplete, 1, 1, 2, true⟩
          , ⟨.workerBarrierComplete, 1, 1, 2, true⟩
          , ⟨.finishStopReuse, 0, 1, 2, true⟩
          , ⟨.finishStopReuse, 0, 1, 2, true⟩ ] } = .error e :=
  ⟨.doubleDecrement 8 .initializedIdle, rfl⟩

/-- 定理 C.22（反例拒否 3: 世代番号 0 の観測） -/
theorem checkFsmLifecycleTrace_rejects_generation_zero :
    ∃ e, checkFsmLifecycleTrace
      { baseActiveFsms := 0
        initialGeneration := 0xFFFFFFFF
        events :=
          [ ⟨.init, 0, 1, 0xFFFFFFFF, true⟩
          , ⟨.beginStart, 1, 1, 0, true⟩ ] } = .error e :=
  ⟨.observedGenerationZero 1, rfl⟩

/-- 定理 C.23（反例拒否 4: `poisoned` 遷移後の誤再起動） -/
theorem checkFsmLifecycleTrace_rejects_restart_after_poisoned :
    ∃ e, checkFsmLifecycleTrace
      { baseActiveFsms := 0
        initialGeneration := 0
        events :=
          [ ⟨.init, 0, 1, 1, true⟩
          , ⟨.beginStart, 1, 1, 2, true⟩
          , ⟨.startAck, 1, 1, 2, true⟩
          , ⟨.requestStop, 1, 1, 2, true⟩
          , ⟨.stopTimeout, 1, 1, 2, true⟩
          , ⟨.beginStart, 2, 1, 3, true⟩ ] } = .error e :=
  ⟨.poisonedAbsorbing 5 .beginStart, rfl⟩

/-- 定理 C.24（反例拒否 5: 永続 FSM での 2 回目 `init` / `aql_create`） -/
theorem checkFsmLifecycleTrace_rejects_second_aql_create :
    ∃ e, checkFsmLifecycleTrace
      { baseActiveFsms := 0
        initialGeneration := 0
        events :=
          [ ⟨.init, 0, 1, 1, true⟩
          , ⟨.init, 0, 2, 1, true⟩ ] } = .error e :=
  ⟨.secondAqlCreate 1 .initializedIdle, rfl⟩

end ShelfMcu.PersistentFsmLifecycle
