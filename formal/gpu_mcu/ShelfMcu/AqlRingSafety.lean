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

/-- `micro_fsm_run_once.h` と同一の有効先読み上限。`queueAheadDepth = 0` の場合は `ringCap` を用いる。 -/
def effectiveLimit (ringCap queueAheadDepth : Nat) : Nat :=
  if queueAheadDepth = 0 then ringCap else queueAheadDepth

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

/-- `micro_fsm_run_once.h:870-874, 1158-1162` に対応する空き待ち前 Doorbell フラッシュ規約。
未通知パケットがあり、先読み上限以上たまっているか、コンシューマが未通知境界へ追いついた場合は
空き待ち前に必ず `flushDoorbell` を実行する。 -/
def RingState.preWaitFlush (s : RingState) : RingState :=
  if s.pendingDoorbell > 0 ∧
      (s.pendingDoorbell ≥ effectiveLimit s.ringCap s.queueAheadDepth ∨
       s.readIdx ≥ s.doorbellIdx) then
    s.flushDoorbell
  else
    s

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
      (hSpace : s.hasQueueSpace)
      (hPhys : s.hasPhysicalSpace) :
      RingStep s .publishNormal
        { s with writeIdx := s.writeIdx + 1, pendingDoorbell := s.pendingDoorbell + 1 }
  | publishAhead {s : RingState}
      (hNotStopped : s.stopped = false)
      (hNotDone : s.donePublished = false)
      (hSpace : s.hasQueueSpace)
      (hPhys : s.hasPhysicalSpace) :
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
  | publishNormal hNotStopped hNotDone hSpace hPhys =>
    unfold RingState.hasPhysicalSpace RingState.inFlight at hPhys
    refine ⟨hwf.capPos, ?_, ?_, ?_, ?_⟩
    · dsimp only; have := hwf.readLeWrite; omega
    · dsimp only [RingState.inFlight]; have := hwf.readLeWrite; omega
    · dsimp only [RingState.inFlight]; have := hwf.pendingBounded; have := hwf.readLeWrite
      unfold RingState.inFlight at *; omega
    · dsimp only; intro hDone; simp [hNotDone] at hDone
  | publishAhead hNotStopped hNotDone hSpace hPhys =>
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

/-- 定理 1.1（進行性 / デッドロック不在）:
`1 ≤ queueAheadDepth ≤ ringCap` かつ事前通知フラッシュ規約 (`preWaitFlush`) の下では、
プロデューサが空き待ち (`¬ hasQueueSpace`) に入るとき、
必ずコンシューマが進行可能 (`consumerCanProgress`) でありデッドロックしない（かつ空きがあれば物理容量内）。 -/
theorem ring_no_deadlock_if_depth_le_cap (s : RingState)
    (hwf : s.WellFormed)
    (hDepthPos : 1 ≤ s.queueAheadDepth)
    (hDepthLeCap : s.queueAheadDepth ≤ s.ringCap)
    (hWait : ¬ s.hasQueueSpace) :
    s.preWaitFlush.consumerCanProgress ∧ s.queueAheadDepth ≤ s.ringCap := by
  refine ⟨?_, hDepthLeCap⟩
  unfold RingState.preWaitFlush RingState.consumerCanProgress RingState.doorbellIdx RingState.flushDoorbell
  unfold RingState.hasQueueSpace RingState.inFlight effectiveLimit at hWait
  have hDepthNe : s.queueAheadDepth ≠ 0 := by omega
  simp only [hDepthNe, ↓reduceIte] at hWait ⊢
  have hInFlightGe : s.queueAheadDepth ≤ s.writeIdx - s.readIdx := by omega
  have hReadLe := hwf.readLeWrite
  have hPending := hwf.pendingBounded
  unfold RingState.inFlight at hPending
  split
  · -- preWaitFlush executed: pendingDoorbell becomes 0
    simp only [Nat.sub_zero]
    omega
  · -- preWaitFlush not needed: either pendingDoorbell = 0 or readIdx < writeIdx - pendingDoorbell
    rename_i hNotFlush
    by_cases hp : s.pendingDoorbell = 0
    · simp only [hp, Nat.sub_zero]; omega
    · have hpPos : s.pendingDoorbell > 0 := by omega
      by_cases hlt : s.readIdx < s.writeIdx - s.pendingDoorbell
      · exact hlt
      · exfalso
        exact hNotFlush ⟨hpPos, Or.inr (by omega)⟩

/-- 定理 1.1b（空き容量があれば物理リング上書きも起きない）:
`1 ≤ queueAheadDepth ≤ ringCap` なら `hasQueueSpace` は常に `hasPhysicalSpace` を含意する。 -/
theorem queue_space_implies_physical_space (s : RingState)
    (hDepthPos : 1 ≤ s.queueAheadDepth)
    (hDepthLeCap : s.queueAheadDepth ≤ s.ringCap)
    (hSpace : s.hasQueueSpace) :
    s.hasPhysicalSpace := by
  unfold RingState.hasQueueSpace effectiveLimit at hSpace
  unfold RingState.hasPhysicalSpace
  have hDepthNe : s.queueAheadDepth ≠ 0 := by omega
  simp only [hDepthNe, ↓reduceIte] at hSpace
  omega

/-- 定理 1.1c（進行性ステップの存在）:
`1 ≤ queueAheadDepth ≤ ringCap` かつ未停止・未完了の健全状態では、
「直ちに投入可能」または「事前フラッシュ後にコンシューマが 1 パケット消費可能」のいずれかが必ず成立する。 -/
theorem ring_global_progress (s : RingState)
    (hwf : s.WellFormed)
    (hDepthPos : 1 ≤ s.queueAheadDepth)
    (hDepthLeCap : s.queueAheadDepth ≤ s.ringCap)
    (hNotStopped : s.stopped = false)
    (hNotDone : s.donePublished = false) :
    (∃ s', RingStep s .publishNormal s') ∨
    (∃ s', RingStep s.preWaitFlush .consumerConsume s') := by
  by_cases hSpace : s.hasQueueSpace
  · left
    have hPhys := queue_space_implies_physical_space s hDepthPos hDepthLeCap hSpace
    exact ⟨_, RingStep.publishNormal hNotStopped hNotDone hSpace hPhys⟩
  · right
    have hProg := (ring_no_deadlock_if_depth_le_cap s hwf hDepthPos hDepthLeCap hSpace).1
    exact ⟨_, RingStep.consumerConsume hProg⟩

/-- 定理 1.2（A-376 High #6 の反例再現）:
`queue_ahead_depth > ring_cap`（例: `ringCap = 64, queueAheadDepth = 128`）を許すと、
物理リングが満杯（`writeIdx - readIdx = 64 = ringCap`）であるにもかかわらず `hasQueueSpace` が真と誤判定され、
未消費スロット上書きまたはハードウェア空き待ちとの食い違いが発生する。 -/
theorem ring_depth_gt_cap_counterexample :
    ∃ s : RingState,
      s.WellFormed ∧
      s.ringCap < s.queueAheadDepth ∧
      s.hasQueueSpace ∧
      ¬ s.hasPhysicalSpace := by
  refine ⟨{ ringCap := 64
            writeIdx := 64
            readIdx := 0
            pendingDoorbell := 0
            queueAheadDepth := 128
            stopped := false
            donePublished := false }, ?_, ?_, ?_, ?_⟩
  · exact ⟨by decide, by decide, by simp [RingState.inFlight], by simp [RingState.inFlight], by simp⟩
  · decide
  · simp [RingState.hasQueueSpace, RingState.inFlight, effectiveLimit]
  · simp [RingState.hasPhysicalSpace, RingState.inFlight]

/-- 定理 1.2b（事前 Doorbell フラッシュ省略時のデッドロック反例）:
`pendingDoorbell = ringCap = 64` のまま空き待ちへ入ると、プロデューサは待ち続け
コンシューマも `readIdx = doorbellIdx = 0` で進行不能となり完全にデッドロックする。 -/
theorem ring_unflushed_doorbell_deadlock_counterexample :
    ∃ s : RingState,
      s.WellFormed ∧
      s.queueAheadDepth = s.ringCap ∧
      ¬ s.hasQueueSpace ∧
      ¬ s.consumerCanProgress := by
  refine ⟨{ ringCap := 64
            writeIdx := 64
            readIdx := 0
            pendingDoorbell := 64
            queueAheadDepth := 64
            stopped := false
            donePublished := false }, ?_, rfl, ?_, ?_⟩
  · exact ⟨by decide, by decide, by simp [RingState.inFlight], by simp [RingState.inFlight], by simp⟩
  · simp [RingState.hasQueueSpace, RingState.inFlight, effectiveLimit]
  · simp [RingState.consumerCanProgress, RingState.doorbellIdx]

/-- 定理 1.3a（停止遷移後の通常投入禁止）:
`stopped = true` の状態から通常パケット書込み (`publishNormal`) は絶対に発火しない。 -/
theorem no_normal_write_after_stop {s s' : RingState}
    (hStopped : s.stopped = true) : ¬ RingStep s .publishNormal s' := by
  intro h
  cases h with
  | publishNormal hNotStopped _ _ _ =>
    rw [hStopped] at hNotStopped
    cases hNotStopped

/-- 定理 1.3b（停止遷移後の先読み投入禁止）:
`stopped = true` の状態から先読みパケット書込み (`publishAhead`) も絶対に発火しない。 -/
theorem no_ahead_write_after_stop {s s' : RingState}
    (hStopped : s.stopped = true) : ¬ RingStep s .publishAhead s' := by
  intro h
  cases h with
  | publishAhead hNotStopped _ _ _ =>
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
    | publishNormal hNotStopped _ _ _ =>
      rw [hStopped] at hNotStopped; cases hNotStopped
    | publishAhead hNotStopped _ _ _ =>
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

/-- 定理 1.4b（`donePublished = true` 以降の任意到達状態でも未通知 Doorbell は 0）。 -/
theorem done_state_has_zero_pending_doorbell {s : RingState}
    (hwf : s.WellFormed) (hDone : s.donePublished = true) :
    s.pendingDoorbell = 0 :=
  hwf.doneZeroPending hDone

end ShelfMcu.AqlRingSafety
