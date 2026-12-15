/-!
# ShelfMcu.AqlRingSafety

GPU-MCU の AQL リングバッファ状態機械の安全性・進行性（デッドロック不在）・
停止プロトコル不変条件・終了通知前の未通知 Doorbell ゼロ順序保証を機械証明する。

対応する実コード:
- `src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_host.h` (`queue_ahead_depth <= queue.size`)
- `src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_kernarg.h` (`mcu_make_queue_space`)
- `src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_run_once.h` (`mcu_flush_doorbell`, `mcu_publish_done`)
-/

namespace ShelfMcu.AqlRingSafety

/-- AQL リングバッファおよび GPU-MCU プロデューサの状態。 -/
structure RingState where
  ringCap : Nat
  writeIdx : Nat
  readIdx : Nat
  pendingDoorbell : Nat
  queueAheadDepth : Nat
  stopped : Bool
  donePublished : Bool
  deriving DecidableEq, Repr

def flushLimit (ringCap queueAheadDepth : Nat) : Nat :=
  if queueAheadDepth = 0 then max 1 (ringCap - 1) else queueAheadDepth

def effectiveLimit (ringCap queueAheadDepth : Nat) : Nat :=
  min ringCap (flushLimit ringCap queueAheadDepth)

/-- 最後に Doorbell 通知が完了しているインデックス（コンシューマが可視な上限）。 -/
def RingState.doorbellIdx (s : RingState) : Nat :=
  s.writeIdx - s.pendingDoorbell

/-- リング内に未消費のパケット数。 -/
def RingState.inFlight (s : RingState) : Nat :=
  s.writeIdx - s.readIdx

/-- 空き待ち判定（`mcu_make_queue_space` の `(write_cursor - cached_read) < effective` に対応）。 -/
def RingState.hasQueueSpace (s : RingState) : Prop :=
  s.inFlight < effectiveLimit s.ringCap s.queueAheadDepth

/-- ハードウェアリングの物理空き容量があること（未消費スロットを上書きしない条件）。 -/
def RingState.hasPhysicalSpace (s : RingState) : Prop :=
  s.inFlight < s.ringCap

/-- GPU パケットプロセッサ（コンシューマ）が少なくとも 1 パケットを消費して `readIdx` を進められる条件。 -/
def RingState.consumerCanProgress (s : RingState) : Prop :=
  s.readIdx < s.doorbellIdx

/-- リング状態機械の基本不変条件。 -/
structure RingState.WellFormed (s : RingState) : Prop where
  capPos : 0 < s.ringCap
  readLeWrite : s.readIdx ≤ s.writeIdx
  noOverwrite : s.inFlight ≤ s.ringCap
  pendingBounded : s.pendingDoorbell ≤ s.inFlight
  doneZeroPending : s.donePublished = true → s.pendingDoorbell = 0

/-- 事前通知フラッシュ操作（`mcu_flush_doorbell` に対応）。 -/
def RingState.flushDoorbell (s : RingState) : RingState :=
  { s with pendingDoorbell := 0 }

def RingState.needsFlush (s : RingState) : Bool :=
  let limit := flushLimit s.ringCap s.queueAheadDepth
  decide (s.pendingDoorbell > 0 ∧ s.inFlight ≥ limit ∧
      (s.pendingDoorbell ≥ limit ∨ s.readIdx ≥ s.doorbellIdx))

def RingState.preWaitFlush (s : RingState) : RingState :=
  if s.needsFlush then
    s.flushDoorbell
  else
    s

theorem queue_space_implies_physical_space (s : RingState)
    (hSpace : s.hasQueueSpace) : s.hasPhysicalSpace := by
  unfold RingState.hasQueueSpace effectiveLimit at hSpace
  exact Nat.lt_of_lt_of_le hSpace (Nat.min_le_left _ _)

/-- GPU-MCU AQL リングの小ステップアクション。 -/
inductive RingAction where
  /-- 通常投入パスからのパケット書込み。 -/
  | publishNormal
  /-- 先読み（append-ahead）パスからのパケット書込み。 -/
  | publishAhead
  /-- 未通知 Doorbell のフラッシュ。 -/
  | flushDoorbell
  /-- コンシューマ（GPU パケットプロセッサ）による 1 パケット消費。 -/
  | consumerConsume
  /-- ホスト／タイムアウトによる停止遷移 (`stop_requested` / `McuQueueSpace::stopped`)。 -/
  | requestStop
  /-- プラン完了通知 (`mcu_publish_done`)。 -/
  | publishDone
  deriving DecidableEq, Repr

/-- 小ステップ遷移関係。 -/
inductive RingStep : RingState → RingAction → RingState → Prop where
  | publishNormal {s : RingState}
      (hNotStopped : s.stopped = false)
      (hNotDone : s.donePublished = false)
      (hSpace : s.hasQueueSpace) :
      RingStep s .publishNormal
        { s with writeIdx := s.writeIdx + 1, pendingDoorbell := s.pendingDoorbell + 1 }
  | publishAhead {s : RingState}
      (hNotStopped : s.stopped = false)
      (hNotDone : s.donePublished = false)
      (hSpace : s.hasQueueSpace) :
      RingStep s .publishAhead
        { s with writeIdx := s.writeIdx + 1, pendingDoorbell := s.pendingDoorbell + 1 }
  | flushDoorbell {s : RingState} :
      RingStep s .flushDoorbell s.flushDoorbell
  | consumerConsume {s : RingState}
      (hProg : s.consumerCanProgress) :
      RingStep s .consumerConsume { s with readIdx := s.readIdx + 1 }
  | requestStop {s : RingState} :
      RingStep s .requestStop { s with stopped := true }
  | publishDone {s : RingState}
      (hNoPending : s.pendingDoorbell = 0) :
      RingStep s .publishDone { s with donePublished := true }

/-- 複数ステップ到達可能性（反射推移閉包）。 -/
inductive RingReach : RingState → RingState → Prop where
  | refl (s : RingState) : RingReach s s
  | step {s₁ s₂ s₃ : RingState} {a : RingAction}
      (hStep : RingStep s₁ a s₂)
      (hRest : RingReach s₂ s₃) :
      RingReach s₁ s₃

/-- 初期状態は健全である。 -/
theorem init_wellFormed (cap depth : Nat) (hCap : 0 < cap) :
    RingState.WellFormed
      { ringCap := cap
        writeIdx := 0
        readIdx := 0
        pendingDoorbell := 0
        queueAheadDepth := depth
        stopped := false
        donePublished := false } where
  capPos := hCap
  readLeWrite := by simp
  noOverwrite := by simp [RingState.inFlight]
  pendingBounded := by simp [RingState.inFlight]
  doneZeroPending := by simp

/-- 1 ステップ遷移は常に `WellFormed`（未消費スロットの上書き禁止と `done` 時の未通知ゼロを含む）を保存する。 -/
theorem ringStep_preserves_wellFormed {s s' : RingState} {a : RingAction}
    (hwf : s.WellFormed) (hstep : RingStep s a s') : s'.WellFormed := by
  cases hstep with
  | publishNormal hNotStopped hNotDone hSpace =>
    have hPhys := queue_space_implies_physical_space _ hSpace
    unfold RingState.hasPhysicalSpace RingState.inFlight at hPhys
    refine ⟨hwf.capPos, ?_, ?_, ?_, ?_⟩
    · dsimp only; have := hwf.readLeWrite; omega
    · dsimp only [RingState.inFlight]; have := hwf.readLeWrite; omega
    · dsimp only [RingState.inFlight]; have := hwf.pendingBounded; have := hwf.readLeWrite
      unfold RingState.inFlight at *; omega
    · dsimp only; intro hDone; simp [hNotDone] at hDone
  | publishAhead hNotStopped hNotDone hSpace =>
    have hPhys := queue_space_implies_physical_space _ hSpace
    unfold RingState.hasPhysicalSpace RingState.inFlight at hPhys
    refine ⟨hwf.capPos, ?_, ?_, ?_, ?_⟩
    · dsimp only; have := hwf.readLeWrite; omega
    · dsimp only [RingState.inFlight]; have := hwf.readLeWrite; omega
    · dsimp only [RingState.inFlight]; have := hwf.pendingBounded; have := hwf.readLeWrite
      unfold RingState.inFlight at *; omega
    · dsimp only; intro hDone; simp [hNotDone] at hDone
  | flushDoorbell =>
    refine ⟨hwf.capPos, hwf.readLeWrite, hwf.noOverwrite, ?_, ?_⟩
    · simp [RingState.flushDoorbell]
    · intro _; rfl
  | consumerConsume hProg =>
    simp only [RingState.consumerCanProgress, RingState.doorbellIdx] at hProg
    refine ⟨hwf.capPos, ?_, ?_, ?_, hwf.doneZeroPending⟩
    · dsimp only; omega
    · dsimp only [RingState.inFlight]; have := hwf.noOverwrite; unfold RingState.inFlight at *; omega
    · dsimp only [RingState.inFlight]; have := hwf.pendingBounded; unfold RingState.inFlight at *; omega
  | requestStop =>
    exact ⟨hwf.capPos, hwf.readLeWrite, hwf.noOverwrite, hwf.pendingBounded, hwf.doneZeroPending⟩
  | publishDone hNoPending =>
    refine ⟨hwf.capPos, hwf.readLeWrite, hwf.noOverwrite, hwf.pendingBounded, ?_⟩
    dsimp only; intro _; exact hNoPending

/-- 複数ステップ到達でも `WellFormed` は保存される。 -/
theorem ringReach_preserves_wellFormed {s s' : RingState}
    (hwf : s.WellFormed) (hreach : RingReach s s') : s'.WellFormed := by
  induction hreach with
  | refl _ => exact hwf
  | step hStep _ ih => exact ih (ringStep_preserves_wellFormed hwf hStep)

theorem ring_no_deadlock_if_depth_le_cap (s : RingState)
    (hwf : s.WellFormed) (hDepth : s.queueAheadDepth ≤ s.ringCap)
    (hWait : ¬ s.hasQueueSpace) :
    s.preWaitFlush.consumerCanProgress := by
  have hCap := hwf.capPos
  have hLimit : 0 < flushLimit s.ringCap s.queueAheadDepth ∧
      flushLimit s.ringCap s.queueAheadDepth ≤ s.ringCap := by
    unfold flushLimit
    split <;> omega
  unfold RingState.hasQueueSpace effectiveLimit RingState.inFlight at hWait
  unfold RingState.preWaitFlush RingState.consumerCanProgress RingState.doorbellIdx
  split
  · simp only [RingState.flushDoorbell, Nat.sub_zero]
    omega
  · rename_i hn
    apply Classical.byContradiction
    intro h
    apply hn
    unfold RingState.needsFlush
    apply decide_eq_true
    unfold RingState.inFlight RingState.doorbellIdx
    omega

theorem ring_global_progress (s : RingState)
    (hwf : s.WellFormed) (hDepth : s.queueAheadDepth ≤ s.ringCap)
    (hNotStopped : s.stopped = false) (hNotDone : s.donePublished = false) :
    (∃ s', RingStep s .publishNormal s' ∧ RingStep s .publishAhead s') ∨
    (RingReach s s.preWaitFlush ∧ ∃ s', RingStep s.preWaitFlush .consumerConsume s') := by
  by_cases hSpace : s.hasQueueSpace
  · exact .inl ⟨_, .publishNormal hNotStopped hNotDone hSpace, .publishAhead hNotStopped hNotDone hSpace⟩
  · refine .inr ⟨?_, _, .consumerConsume (ring_no_deadlock_if_depth_le_cap s hwf hDepth hSpace)⟩
    unfold RingState.preWaitFlush
    split
    · exact .step .flushDoorbell (.refl _)
    · exact .refl _

theorem ring_depth_gt_cap_counterexample :
    ∃ s : RingState, s.WellFormed ∧ s.ringCap < s.queueAheadDepth ∧
      ¬ s.hasQueueSpace ∧ ¬ s.preWaitFlush.consumerCanProgress := by
  refine ⟨⟨64, 64, 0, 64, 128, false, false⟩, ?_, by decide, ?_, ?_⟩
  · constructor <;> decide
  · unfold RingState.hasQueueSpace
    decide
  · unfold RingState.consumerCanProgress
    decide

theorem ring_unflushed_doorbell_deadlock_counterexample :
    ∃ s : RingState, s.WellFormed ∧ s.queueAheadDepth = s.ringCap ∧
      ¬ s.hasQueueSpace ∧ ¬ s.consumerCanProgress ∧ s.preWaitFlush.consumerCanProgress := by
  refine ⟨⟨64, 64, 0, 64, 64, false, false⟩, ?_, rfl, ?_, ?_, ?_⟩
  · constructor <;> decide
  · unfold RingState.hasQueueSpace
    decide
  all_goals unfold RingState.consumerCanProgress; decide

/-- 定理 1.3a（停止遷移後の通常投入禁止）:
`stopped = true` の状態から通常パケット書込み (`publishNormal`) は絶対に発火しない。 -/
theorem no_normal_write_after_stop {s s' : RingState}
    (hStopped : s.stopped = true) : ¬ RingStep s .publishNormal s' := by
  intro h
  cases h with
  | publishNormal hNotStopped _ _ =>
    rw [hStopped] at hNotStopped
    cases hNotStopped

/-- 定理 1.3b（停止遷移後の先読み投入禁止）:
`stopped = true` の状態から先読みパケット書込み (`publishAhead`) も絶対に発火しない。 -/
theorem no_ahead_write_after_stop {s s' : RingState}
    (hStopped : s.stopped = true) : ¬ RingStep s .publishAhead s' := by
  intro h
  cases h with
  | publishAhead hNotStopped _ _ =>
    rw [hStopped] at hNotStopped
    cases hNotStopped

/-- 定理 1.3c（停止後の単調不変条件：任意の複数ステップ遷移で停止状態が維持され、`writeIdx` が一切進まない）。 -/
theorem stopped_forbids_all_writes_reachable {s s' : RingState}
    (hStopped : s.stopped = true) (hReach : RingReach s s') :
    s'.stopped = true ∧ s'.writeIdx = s.writeIdx := by
  induction hReach with
  | refl _ => exact ⟨hStopped, rfl⟩
  | step hStep _ ih =>
    cases hStep with
    | publishNormal hNotStopped _ _ =>
      rw [hStopped] at hNotStopped; cases hNotStopped
    | publishAhead hNotStopped _ _ =>
      rw [hStopped] at hNotStopped; cases hNotStopped
    | flushDoorbell =>
      exact ih hStopped
    | consumerConsume _ =>
      exact ih hStopped
    | requestStop =>
      exact ih rfl
    | publishDone _ =>
      exact ih hStopped

/-- 定理 1.4（終了通知前の未通知 Doorbell ゼロ順序保証）:
`publishDone` 発火時には未通知 Doorbell が必ず 0 であり、遷移後も 0 が維持される。 -/
theorem done_requires_zero_pending_doorbell {s s' : RingState}
    (hStep : RingStep s .publishDone s') :
    s.pendingDoorbell = 0 ∧ s'.pendingDoorbell = 0 ∧ s'.donePublished = true := by
  cases hStep with
  | publishDone hNoPending =>
    exact ⟨hNoPending, hNoPending, rfl⟩

theorem done_state_has_zero_pending_doorbell {s t : RingState}
    (hwf : s.WellFormed) (hDone : s.donePublished = true) (hr : RingReach s t) :
    t.donePublished = true ∧ t.pendingDoorbell = 0 ∧ t.writeIdx = s.writeIdx := by
  induction hr with
  | refl _ => exact ⟨hDone, hwf.doneZeroPending hDone, rfl⟩
  | step hStep _ ih =>
    have hw := ringStep_preserves_wellFormed hwf hStep
    cases hStep with
    | publishNormal _ h _ | publishAhead _ h _ => simp [hDone] at h
    | publishDone _ => exact ih hw rfl
    | _ => exact ih hw hDone

theorem flush_then_publish_done (s : RingState) :
    RingReach s { s.flushDoorbell with donePublished := true } :=
  .step .flushDoorbell (.step (.publishDone rfl) (.refl _))

/-- 定理 1.5（周回境界を跨ぐ物理スロット無衝突性）:
`inFlight ≤ ringCap` が成り立つ任意の周回位置（例: `readIdx ≥ 4096, 8192`）において、
未消費範囲 `[readIdx, writeIdx)` 内の異なる 2 パケット ID が同一物理リングスロットへ衝突しない。 -/
theorem ring_slot_no_collision_across_wrap (s : RingState) (hwf : s.WellFormed)
    (p₁ p₂ : Nat)
    (hp₁Lo : s.readIdx ≤ p₁) (hp₁Hi : p₁ < s.writeIdx)
    (hp₂Lo : s.readIdx ≤ p₂) (hp₂Hi : p₂ < s.writeIdx)
    (hMod : p₁ % s.ringCap = p₂ % s.ringCap) :
    p₁ = p₂ := by
  have hNoOv : s.writeIdx - s.readIdx ≤ s.ringCap := hwf.noOverwrite
  have h1 : p₁ = s.ringCap * (p₁ / s.ringCap) + p₁ % s.ringCap := (Nat.div_add_mod p₁ s.ringCap).symm
  have h2 : p₂ = s.ringCap * (p₂ / s.ringCap) + p₂ % s.ringCap := (Nat.div_add_mod p₂ s.ringCap).symm
  by_cases hlt : p₁ / s.ringCap < p₂ / s.ringCap
  · have : s.ringCap * (p₁ / s.ringCap) + s.ringCap ≤ s.ringCap * (p₂ / s.ringCap) := by
      have hle : p₁ / s.ringCap + 1 ≤ p₂ / s.ringCap := hlt
      calc s.ringCap * (p₁ / s.ringCap) + s.ringCap
          = s.ringCap * (p₁ / s.ringCap + 1) := by rw [Nat.mul_add, Nat.mul_one]
        _ ≤ s.ringCap * (p₂ / s.ringCap) := Nat.mul_le_mul_left s.ringCap hle
    omega
  · by_cases hgt : p₂ / s.ringCap < p₁ / s.ringCap
    · have : s.ringCap * (p₂ / s.ringCap) + s.ringCap ≤ s.ringCap * (p₁ / s.ringCap) := by
        have hle : p₂ / s.ringCap + 1 ≤ p₁ / s.ringCap := hgt
        calc s.ringCap * (p₂ / s.ringCap) + s.ringCap
            = s.ringCap * (p₂ / s.ringCap + 1) := by rw [Nat.mul_add, Nat.mul_one]
          _ ≤ s.ringCap * (p₁ / s.ringCap) := Nat.mul_le_mul_left s.ringCap hle
      omega
    · have heq : p₁ / s.ringCap = p₂ / s.ringCap := by omega
      rw [heq] at h1
      omega

/-- 定理 1.6（ホスト停止ドレイン後のリング再開健全性）:
停止ドレイン（`BARRIER_AND` 完了と `readIdx = writeIdx = n` までのスロット退役）後の
任意周回位置 `n`（`4251`, `8192` 等）から FSM を再開しても `WellFormed` を満たす。 -/
theorem restart_after_host_drain_wellFormed {s drained : RingState}
    (hwf : s.WellFormed) (hstop : s.stopped = true) (hr : RingReach s drained)
    (hretired : s.writeIdx ≤ drained.readIdx) :
    drained.pendingDoorbell = 0 ∧ drained.readIdx = s.writeIdx ∧
    (∀ t, RingReach { drained with stopped := false, donePublished := false } t →
      t.WellFormed) := by
  have hd := ringReach_preserves_wellFormed hwf hr
  have hw := (stopped_forbids_all_writes_reachable hstop hr).2
  have heq := Nat.le_antisymm (Nat.le_trans hd.readLeWrite (Nat.le_of_eq hw)) hretired
  have hp := hd.pendingBounded
  simp only [RingState.inFlight, hw, heq, Nat.sub_self, Nat.le_zero] at hp
  refine ⟨hp, heq, ?_⟩
  intro t ht
  apply ringReach_preserves_wellFormed _ ht
  exact
    ⟨hd.capPos, hd.readLeWrite, hd.noOverwrite, hd.pendingBounded, by simp⟩

end ShelfMcu.AqlRingSafety
