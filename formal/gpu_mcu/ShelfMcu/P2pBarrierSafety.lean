import ShelfMcu.Constants
import ShelfMcu.WraparoundArith

/-!
# ShelfMcu.P2pBarrierSafety

TP=2 / TP=4 の分散バリアの安全性と進行性、計算と通信の並行実行時の領域分離、
タイムアウト／アボート収束性を Lean 4（Mathlib 非依存）で機械証明する。

対応する契約
- `include/shelf/runtime/tp/p2p_protocol_contract.h` (`kP2pGenerationWrapHalf`, `p2p_generation_reached`)
- GPU-MCU 0-Host P2P TP=2 / TP=4 分散バリア・In-WGP Reduce・独立ブランチ裏通信
-/

namespace ShelfMcu.P2pBarrierSafety

open ShelfMcu.Constants
open ShelfMcu.WraparoundArith

/-! ## 1. TP ランク数制約および 32-bit / 64-bit 世代カウンタ周回安全性 -/

/-- 0-Host P2P で許可される TP ランク数（`R ∈ {2, 4}`）。 -/
def ValidTpRanks (r : Nat) : Prop :=
  r = 2 ∨ r = kP2pMaxRanks

def checkValidTpRanks (r : Nat) : Bool :=
  r == 2 || r == kP2pMaxRanks

theorem checkValidTpRanks_iff (r : Nat) :
    checkValidTpRanks r = true ↔ ValidTpRanks r := by
  unfold checkValidTpRanks ValidTpRanks
  simp

/-- 32-bit 世代カウンタの到達判定（`p2p_generation_reached`: `(seen - expected) < 2^31`）。 -/
def p2pGenReached32 (seen expected : UInt32) : Bool :=
  decide ((seen - expected) < UInt32.ofNat kP2pGenerationWrapHalf)

/-- 64-bit 世代カウンタの到達判定（`WraparoundArith.mcuChainReachedU64` を直接再利用）。 -/
def p2pGenReached64 (seen expected : UInt64) : Bool :=
  mcuChainReachedU64 seen expected

private theorem u32_sub_toNat (a b : UInt32) :
    (a - b).toNat = (a.toNat + 2 ^ 32 - b.toNat) % 2 ^ 32 := by
  have ha : a.toBitVec.toNat < 2 ^ 32 := a.toBitVec.isLt
  have hb : b.toBitVec.toNat < 2 ^ 32 := b.toBitVec.isLt
  change (a.toBitVec - b.toBitVec).toNat = (a.toBitVec.toNat + 2 ^ 32 - b.toBitVec.toNat) % 2 ^ 32
  rw [BitVec.toNat_sub]
  omega

private theorem u32_toNat_ofNat (k : Nat) : (UInt32.ofNat k).toNat = k % 2 ^ 32 := by
  change (BitVec.ofNat 32 k).toNat = k % 2 ^ 32
  exact BitVec.toNat_ofNat k 32

/-- 定理 5.1a（32-bit 世代交差・旧世代フラグ誤認不在）:
単調増加する 32-bit 世代カウンタにおいて、旧世代 `stale < target` かつ差が半周未満
（`target - stale < 2^31`）であれば、`0xFFFF_FFFF → 0` の周回を跨いでも
旧世代の完了フラグを新世代の完了と誤認しない（`p2pGenReached32 = false`）。 -/
theorem p2pGen32_stale_not_reached (base : UInt32) (stale target : Nat)
    (hLt : stale < target) (hGap : target - stale < 2 ^ 31) :
    p2pGenReached32 (base + UInt32.ofNat stale) (base + UInt32.ofNat target) = false := by
  have hDiff : ((base + UInt32.ofNat stale) - (base + UInt32.ofNat target)).toNat =
      2 ^ 32 - (target - stale) := by
    rw [u32_sub_toNat, UInt32.toNat_add, UInt32.toNat_add,
        u32_toNat_ofNat, u32_toNat_ofNat]
    have hb : base.toNat < 2 ^ 32 := base.toBitVec.isLt
    omega
  unfold p2pGenReached32
  refine decide_eq_false ?_
  change ¬ (((base + UInt32.ofNat stale) - (base + UInt32.ofNat target)).toNat < 2 ^ 31)
  omega

/-- 定理 5.1b（32-bit 世代到達判定の正当性）:
観測世代 `seen ≥ target` かつ超過分 `seen - target < 2^31` であれば、
周回を跨いでも必ず到達済み（`p2pGenReached32 = true`）と判定される。 -/
theorem p2pGen32_current_reached (base : UInt32) (seen target : Nat)
    (hGe : target ≤ seen) (hGap : seen - target < 2 ^ 31) :
    p2pGenReached32 (base + UInt32.ofNat seen) (base + UInt32.ofNat target) = true := by
  have hDiff : ((base + UInt32.ofNat seen) - (base + UInt32.ofNat target)).toNat =
      seen - target := by
    rw [u32_sub_toNat, UInt32.toNat_add, UInt32.toNat_add,
        u32_toNat_ofNat, u32_toNat_ofNat]
    have hb : base.toNat < 2 ^ 32 := base.toBitVec.isLt
    omega
  unfold p2pGenReached32
  refine decide_eq_true ?_
  change ((base + UInt32.ofNat seen) - (base + UInt32.ofNat target)).toNat < 2 ^ 31
  omega

/-- 定理 5.1c（64-bit 世代交差・ABA 不在：`WraparoundArith` の直接再利用）:
64-bit 世代カウンタでは、差が `2^63` 未満の範囲で旧世代フラグが新世代の完了と誤認されず、
到達後は常に完了と判定される。 -/
theorem p2pGen64_no_stale_misdetection (base : UInt64) (stale seen target : Nat)
    (hStaleLt : stale < target) (hStaleGap : target - stale < 2 ^ 63)
    (hSeenGe : target ≤ seen) (hSeenGap : seen - target < 2 ^ 63) :
    p2pGenReached64 (base + UInt64.ofNat stale) (base + UInt64.ofNat target) = false ∧
    p2pGenReached64 (base + UInt64.ofNat seen) (base + UInt64.ofNat target) = true := by
  unfold p2pGenReached64
  exact ⟨(chain64_pending_before_target base stale target hStaleLt hStaleGap).2,
         (chain64_reached_at_or_after_target base seen target hSeenGe hSeenGap).1⟩

/-- 定理 5.1d（32-bit 周回境界の具体検証） -/
theorem p2pGen32_wrap_boundary_concrete :
    p2pGenReached32 0xFFFFFFFF 0 = false ∧
    p2pGenReached32 0 0xFFFFFFFF = true ∧
    p2pGenReached32 0x7FFFFFFF 0 = true ∧
    p2pGenReached32 0x80000000 0 = false := by
  decide

/-! ## 2. 複数ランク P2P バリア遷移モデル（TP=2 / TP=4） -/

/-- 各ランクの 1 層バリア遷移フェーズ。 -/
inductive RankPhase where
  /-- ローカル演算中（独立ブランチ `Shared Expert` / `hc` を含む）。 -/
  | localCompute
  /-- ローカル演算完了・P2P 信号書込待ち。 -/
  | localDone
  /-- P2P 信号書込完了・全ピア到達待ち。 -/
  | signalWritten
  /-- 全ピア到達後に In-WGP Reduce 完了・次層 AQL 発行待ち。 -/
  | reduceDone
  /-- タイムアウトまたはエラーによる停止状態。 -/
  | aborted
  deriving DecidableEq, Repr

/-- 単一ランクの状態。 -/
structure RankState where
  phase : RankPhase
  epoch : Nat
  signalEpoch : Nat
  abortFlag : Bool
  deriving DecidableEq, Repr

/-- `R` ランク全体の P2P システム状態。 -/
structure P2pSystem (R : Nat) where
  ranks : Fin R → RankState

/-- ランク `i` の状態を更新する補助関数。 -/
def P2pSystem.setRank {R : Nat} (sys : P2pSystem R) (i : Fin R) (st : RankState) : P2pSystem R where
  ranks j := if j = i then st else sys.ranks j

/-- 全ピアが目標世代 `targetEpoch` の P2P 信号を書き込み済みか。 -/
def P2pSystem.allPeersSignaled {R : Nat} (sys : P2pSystem R) (targetEpoch : Nat) : Prop :=
  ∀ p : Fin R, targetEpoch ≤ (sys.ranks p).signalEpoch

/-- いずれかのランクがアボートフラグを立てているか。 -/
def P2pSystem.anyAborted {R : Nat} (sys : P2pSystem R) : Prop :=
  ∃ p : Fin R, (sys.ranks p).abortFlag = true

/-- 全ランクがアボート停止状態へ収束しているか。 -/
def P2pSystem.allAborted {R : Nat} (sys : P2pSystem R) : Prop :=
  ∀ p : Fin R, (sys.ranks p).phase = .aborted ∧ (sys.ranks p).abortFlag = true

/-- ランク `i` が In-WGP Reduce を開始可能な状態（`reduce_ready`）か。 -/
def P2pSystem.reduceReady {R : Nat} (sys : P2pSystem R) (i : Fin R) : Prop :=
  (sys.ranks i).phase = .signalWritten ∧
  (sys.ranks i).abortFlag = false ∧
  sys.allPeersSignaled ((sys.ranks i).epoch + 1)

/-- P2P システムの帰納的健全性不変条件。 -/
structure P2pSystem.WellFormed {R : Nat} (sys : P2pSystem R) : Prop where
  validRanks : ValidTpRanks R
  signalInvariant : ∀ i : Fin R,
    match (sys.ranks i).phase with
    | .localCompute | .localDone => (sys.ranks i).signalEpoch = (sys.ranks i).epoch
    | .signalWritten | .reduceDone => (sys.ranks i).signalEpoch = (sys.ranks i).epoch + 1
    | .aborted => (sys.ranks i).signalEpoch ≤ (sys.ranks i).epoch + 1
  abortConsistency : ∀ i : Fin R, (sys.ranks i).abortFlag = true ↔ (sys.ranks i).phase = .aborted
  /-- `reduceDone` に到達したランクは、全ピアが `epoch + 1` の信号を書き込み済みであることを保証する。 -/
  reduceDonePeersSignaled : ∀ i : Fin R,
    (sys.ranks i).phase = .reduceDone → sys.allPeersSignaled ((sys.ranks i).epoch + 1)
  /-- 任意 2 ランク間の世代差は高々 1（全ピア同期バリアの基本不変条件）。 -/
  epochSkewLeOne : ∀ i j : Fin R, (sys.ranks i).epoch ≤ (sys.ranks j).epoch + 1
  /-- 任意ランクの世代は他ランクの送信済み信号世代を超えない。 -/
  epochLePeerSignal : ∀ i j : Fin R, (sys.ranks i).epoch ≤ (sys.ranks j).signalEpoch

/-- P2P バリア遷移アクション。 -/
inductive P2pAction (R : Nat) where
  | finishLocal (i : Fin R)
  | writeSignal (i : Fin R)
  | inWgpReduce (i : Fin R)
  | issueNextLayerAql (i : Fin R)
  | triggerAbort (i : Fin R)
  | observePeerAbort (i p : Fin R)
  deriving DecidableEq, Repr

/-- 小ステップ遷移関係。 -/
inductive P2pStep {R : Nat} : P2pSystem R → P2pAction R → P2pSystem R → Prop where
  | finishLocal {sys : P2pSystem R} {i : Fin R}
      (hRunning : ¬ sys.anyAborted)
      (hPhase : (sys.ranks i).phase = .localCompute)
      (hNoAbort : (sys.ranks i).abortFlag = false) :
      P2pStep sys (.finishLocal i)
        (sys.setRank i { sys.ranks i with phase := .localDone })
  | writeSignal {sys : P2pSystem R} {i : Fin R}
      (hRunning : ¬ sys.anyAborted)
      (hPhase : (sys.ranks i).phase = .localDone)
      (hNoAbort : (sys.ranks i).abortFlag = false) :
      P2pStep sys (.writeSignal i)
        (sys.setRank i { sys.ranks i with
          phase := .signalWritten,
          signalEpoch := (sys.ranks i).epoch + 1 })
  | inWgpReduce {sys : P2pSystem R} {i : Fin R}
      (hRunning : ¬ sys.anyAborted)
      (hPhase : (sys.ranks i).phase = .signalWritten)
      (hNoAbort : (sys.ranks i).abortFlag = false)
      (hPeers : sys.allPeersSignaled ((sys.ranks i).epoch + 1)) :
      P2pStep sys (.inWgpReduce i)
        (sys.setRank i { sys.ranks i with phase := .reduceDone })
  | issueNextLayerAql {sys : P2pSystem R} {i : Fin R}
      (hRunning : ¬ sys.anyAborted)
      (hPhase : (sys.ranks i).phase = .reduceDone)
      (hNoAbort : (sys.ranks i).abortFlag = false) :
      P2pStep sys (.issueNextLayerAql i)
        (sys.setRank i { sys.ranks i with
          phase := .localCompute,
          epoch := (sys.ranks i).epoch + 1 })
  | triggerAbort {sys : P2pSystem R} {i : Fin R} (hRunning : ¬ sys.anyAborted) :
      P2pStep sys (.triggerAbort i)
        (sys.setRank i { sys.ranks i with phase := .aborted, abortFlag := true })
  | observePeerAbort {sys : P2pSystem R} {i p : Fin R}
      (hPeerAbort : (sys.ranks p).abortFlag = true)
      (hSelfLive : (sys.ranks i).phase ≠ .aborted) :
      P2pStep sys (.observePeerAbort i p)
        (sys.setRank i { sys.ranks i with phase := .aborted, abortFlag := true })

/-- ステップ数付き多ステップ到達関係。 -/
inductive P2pSteps {R : Nat} : Nat → P2pSystem R → P2pSystem R → Prop where
  | refl (sys : P2pSystem R) : P2pSteps 0 sys sys
  | step {n : Nat} {s₁ s₂ s₃ : P2pSystem R} {a : P2pAction R}
      (hStep : P2pStep s₁ a s₂)
      (hRest : P2pSteps n s₂ s₃) :
      P2pSteps (n + 1) s₁ s₃

private theorem p2pSteps_trans {R n₁ n₂ : Nat} {s₁ s₂ s₃ : P2pSystem R}
    (h₁ : P2pSteps n₁ s₁ s₂) (h₂ : P2pSteps n₂ s₂ s₃) :
    P2pSteps (n₁ + n₂) s₁ s₃ := by
  induction h₁ with
  | refl _ => simpa using h₂
  | step hStep _ ih =>
    have h := P2pSteps.step hStep (ih h₂)
    simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using h

/-- 初期状態（全ランク epoch 0, `localCompute`, 未アボート）。 -/
def initP2pSystem (R : Nat) : P2pSystem R where
  ranks _ := { phase := .localCompute, epoch := 0, signalEpoch := 0, abortFlag := false }

/-- 定理 5.2a（初期状態の健全性） -/
theorem p2p_init_wellFormed (R : Nat) (hValid : ValidTpRanks R) :
    (initP2pSystem R).WellFormed where
  validRanks := hValid
  signalInvariant _ := rfl
  abortConsistency _ := by simp [initP2pSystem]
  reduceDonePeersSignaled _ h := by cases h
  epochSkewLeOne _ _ := by simp [initP2pSystem]
  epochLePeerSignal _ _ := by simp [initP2pSystem]

private theorem signal_le_epoch_succ {R : Nat} {sys : P2pSystem R}
    (hwf : sys.WellFormed) (i : Fin R) :
    (sys.ranks i).signalEpoch ≤ (sys.ranks i).epoch + 1 := by
  have h := hwf.signalInvariant i
  cases hp : (sys.ranks i).phase <;> rw [hp] at h <;> dsimp at h <;> omega

/-- 定理 5.2b（遷移の健全性保存：世代差 ≤ 1・全ピア信号単調性を含む不変条件の保存） -/
theorem p2pStep_preserves_wellFormed {R : Nat} {sys sys' : P2pSystem R} {a : P2pAction R}
    (hwf : sys.WellFormed) (hStep : P2pStep sys a sys') :
    sys'.WellFormed := by
  cases hStep with
  | @finishLocal i _ hPhase hNoAbort =>
    refine ⟨hwf.validRanks, ?_, ?_, ?_, ?_, ?_⟩
    · intro j
      by_cases hji : j = i
      · subst hji
        simp only [P2pSystem.setRank, ↓reduceIte]
        have h := hwf.signalInvariant j
        rw [hPhase] at h
        exact h
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.signalInvariant j
    · intro j
      by_cases hji : j = i
      · subst hji
        simp [P2pSystem.setRank, hNoAbort]
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.abortConsistency j
    · intro j hj p
      by_cases hji : j = i
      · subst hji
        simp [P2pSystem.setRank] at hj
      · simp only [P2pSystem.setRank, hji, ↓reduceIte] at hj ⊢
        have hps := hwf.reduceDonePeersSignaled j hj p
        by_cases hpi : p = i
        · subst hpi; simp [hps]
        · simp [hpi, hps]
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i <;>
        simp [P2pSystem.setRank, hji, hki, hwf.epochSkewLeOne]
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i <;>
        simp [P2pSystem.setRank, hji, hki, hwf.epochLePeerSignal]
  | @writeSignal i _ hPhase hNoAbort =>
    refine ⟨hwf.validRanks, ?_, ?_, ?_, ?_, ?_⟩
    · intro j
      by_cases hji : j = i
      · subst hji; simp [P2pSystem.setRank]
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.signalInvariant j
    · intro j
      by_cases hji : j = i
      · subst hji; simp [P2pSystem.setRank, hNoAbort]
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.abortConsistency j
    · intro j hj p
      by_cases hji : j = i
      · subst hji; simp [P2pSystem.setRank] at hj
      · simp only [P2pSystem.setRank, hji, ↓reduceIte] at hj ⊢
        have hps := hwf.reduceDonePeersSignaled j hj p
        by_cases hpi : p = i
        · subst hpi
          simp only [↓reduceIte]
          have hsig := hwf.signalInvariant p
          rw [hPhase] at hsig
          dsimp at hsig ⊢
          omega
        · simp [hpi, hps]
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i <;>
        simp [P2pSystem.setRank, hji, hki, hwf.epochSkewLeOne]
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i
      · subst hji; subst hki; simp [P2pSystem.setRank]
      · subst hji; simp [P2pSystem.setRank, hki, hwf.epochLePeerSignal]
      · subst hki
        simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.epochSkewLeOne j k
      · simp [P2pSystem.setRank, hji, hki, hwf.epochLePeerSignal]
  | @inWgpReduce i _ hPhase hNoAbort hPeers =>
    refine ⟨hwf.validRanks, ?_, ?_, ?_, ?_, ?_⟩
    · intro j
      by_cases hji : j = i
      · subst hji
        simp only [P2pSystem.setRank, ↓reduceIte]
        have h := hwf.signalInvariant j
        rw [hPhase] at h
        exact h
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.signalInvariant j
    · intro j
      by_cases hji : j = i
      · subst hji; simp [P2pSystem.setRank, hNoAbort]
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.abortConsistency j
    · intro j hj p
      by_cases hji : j = i
      · subst hji
        by_cases hpi : p = j
        · subst hpi; simp only [P2pSystem.setRank, ↓reduceIte]; exact hPeers p
        · simp only [P2pSystem.setRank, ↓reduceIte, hpi]; exact hPeers p
      · simp only [P2pSystem.setRank, hji, ↓reduceIte] at hj ⊢
        have hps := hwf.reduceDonePeersSignaled j hj p
        by_cases hpi : p = i
        · subst hpi; simp only [↓reduceIte]; exact hps
        · simp only [hpi, ↓reduceIte]; exact hps
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i <;>
        simp [P2pSystem.setRank, hji, hki, hwf.epochSkewLeOne]
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i <;>
        simp [P2pSystem.setRank, hji, hki, hwf.epochLePeerSignal]
  | @issueNextLayerAql i _ hPhase hNoAbort =>
    have hAllSig : sys.allPeersSignaled ((sys.ranks i).epoch + 1) :=
      hwf.reduceDonePeersSignaled i hPhase
    refine ⟨hwf.validRanks, ?_, ?_, ?_, ?_, ?_⟩
    · intro j
      by_cases hji : j = i
      · subst hji
        simp only [P2pSystem.setRank, ↓reduceIte]
        have h := hwf.signalInvariant j
        rw [hPhase] at h
        exact h
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.signalInvariant j
    · intro j
      by_cases hji : j = i
      · subst hji; simp [P2pSystem.setRank, hNoAbort]
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.abortConsistency j
    · intro j hj p
      by_cases hji : j = i
      · subst hji; simp [P2pSystem.setRank] at hj
      · simp only [P2pSystem.setRank, hji, ↓reduceIte] at hj ⊢
        have hps := hwf.reduceDonePeersSignaled j hj p
        by_cases hpi : p = i
        · subst hpi; simp only [↓reduceIte]; exact hps
        · simp only [hpi, ↓reduceIte]; exact hps
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i
      · subst hji; subst hki; simp [P2pSystem.setRank]
      · subst hji
        simp only [P2pSystem.setRank, ↓reduceIte, hki]
        have h1 := hAllSig k
        have h2 := signal_le_epoch_succ hwf k
        omega
      · subst hki
        simp only [P2pSystem.setRank, hji, ↓reduceIte]
        have := hwf.epochSkewLeOne j k
        omega
      · simp [P2pSystem.setRank, hji, hki, hwf.epochSkewLeOne]
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i
      · subst hji; subst hki
        simp only [P2pSystem.setRank, ↓reduceIte]
        have h := hwf.signalInvariant k
        rw [hPhase] at h
        dsimp at h; omega
      · subst hji
        simp only [P2pSystem.setRank, ↓reduceIte, hki]
        exact hAllSig k
      · subst hki
        simp [P2pSystem.setRank, hji, hwf.epochLePeerSignal]
      · simp [P2pSystem.setRank, hji, hki, hwf.epochLePeerSignal]
  | @triggerAbort i _ =>
    refine ⟨hwf.validRanks, ?_, ?_, ?_, ?_, ?_⟩
    · intro j
      by_cases hji : j = i
      · subst hji
        simp only [P2pSystem.setRank, ↓reduceIte]
        exact signal_le_epoch_succ hwf j
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.signalInvariant j
    · intro j
      by_cases hji : j = i
      · subst hji; simp [P2pSystem.setRank]
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.abortConsistency j
    · intro j hj p
      by_cases hji : j = i
      · subst hji; simp [P2pSystem.setRank] at hj
      · simp only [P2pSystem.setRank, hji, ↓reduceIte] at hj ⊢
        have hps := hwf.reduceDonePeersSignaled j hj p
        by_cases hpi : p = i
        · subst hpi; simp only [↓reduceIte]; exact hps
        · simp only [hpi, ↓reduceIte]; exact hps
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i <;>
        simp [P2pSystem.setRank, hji, hki, hwf.epochSkewLeOne]
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i <;>
        simp [P2pSystem.setRank, hji, hki, hwf.epochLePeerSignal]
  | @observePeerAbort i p _ _ =>
    refine ⟨hwf.validRanks, ?_, ?_, ?_, ?_, ?_⟩
    · intro j
      by_cases hji : j = i
      · subst hji
        simp only [P2pSystem.setRank, ↓reduceIte]
        exact signal_le_epoch_succ hwf j
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.signalInvariant j
    · intro j
      by_cases hji : j = i
      · subst hji; simp [P2pSystem.setRank]
      · simp only [P2pSystem.setRank, hji, ↓reduceIte]
        exact hwf.abortConsistency j
    · intro j hj q
      by_cases hji : j = i
      · subst hji; simp [P2pSystem.setRank] at hj
      · simp only [P2pSystem.setRank, hji, ↓reduceIte] at hj ⊢
        have hps := hwf.reduceDonePeersSignaled j hj q
        by_cases hqi : q = i
        · subst hqi; simp only [↓reduceIte]; exact hps
        · simp only [hqi, ↓reduceIte]; exact hps
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i <;>
        simp [P2pSystem.setRank, hji, hki, hwf.epochSkewLeOne]
    · intro j k
      by_cases hji : j = i <;> by_cases hki : k = i <;>
        simp [P2pSystem.setRank, hji, hki, hwf.epochLePeerSignal]

/-- 定理 5.2c（プロトコル水準の旧世代フラグ誤認不在）:
健全な P2P システムでは任意 2 ランク間の世代差が高々 1 (`< 2^31 < 2^63`) であるため、
未信号ピア `p`（`signalEpoch = e`）の旧世代フラグは、目標世代 `e + 1` に対する
32-bit および 64-bit のいずれの周回判定でも決して完了と誤認されない。 -/
theorem p2p_no_stale_flag_misdetection {R : Nat} (sys : P2pSystem R)
    (hwf : sys.WellFormed) (i p : Fin R)
    (hTarget : (sys.ranks p).signalEpoch < (sys.ranks i).epoch + 1)
    (base32 : UInt32) (base64 : UInt64) :
    p2pGenReached32
      (base32 + UInt32.ofNat (sys.ranks p).signalEpoch)
      (base32 + UInt32.ofNat ((sys.ranks i).epoch + 1)) = false ∧
    p2pGenReached64
      (base64 + UInt64.ofNat (sys.ranks p).signalEpoch)
      (base64 + UInt64.ofNat ((sys.ranks i).epoch + 1)) = false := by
  have hLe : (sys.ranks i).epoch ≤ (sys.ranks p).signalEpoch := hwf.epochLePeerSignal i p
  have hGap32 : (sys.ranks i).epoch + 1 - (sys.ranks p).signalEpoch < 2 ^ 31 := by omega
  have hGap64 : (sys.ranks i).epoch + 1 - (sys.ranks p).signalEpoch < 2 ^ 63 := by omega
  exact ⟨p2pGen32_stale_not_reached base32 _ _ hTarget hGap32,
         (p2pGen64_no_stale_misdetection base64 _ ((sys.ranks i).epoch + 1)
            ((sys.ranks i).epoch + 1) hTarget hGap64 (Nat.le_refl _) (by omega)).1⟩

theorem p2p_peer_flag_equivalence {R : Nat} (s : P2pSystem R) (hwf : s.WellFormed)
    (i p : Fin R) (b32 : UInt32) (b64 : UInt64) :
    let seen := (s.ranks p).signalEpoch
    let target := (s.ranks i).epoch + 1
    (p2pGenReached32 (b32 + UInt32.ofNat seen) (b32 + UInt32.ofNat target) = true ↔ target ≤ seen) ∧
    (p2pGenReached64 (b64 + UInt64.ofNat seen) (b64 + UInt64.ofNat target) = true ↔ target ≤ seen) := by
  dsimp
  by_cases h : (s.ranks i).epoch + 1 ≤ (s.ranks p).signalEpoch
  · have := signal_le_epoch_succ hwf p
    have := hwf.epochSkewLeOne p i
    exact ⟨⟨fun _ => h, fun _ => p2pGen32_current_reached b32 _ _ h (by omega)⟩,
      ⟨fun _ => h, fun _ => (chain64_reached_at_or_after_target b64 _ _ h (by omega)).1⟩⟩
  · obtain ⟨h32, h64⟩ := p2p_no_stale_flag_misdetection s hwf i p (by omega) b32 b64
    rw [h32, h64]
    simp [h]

/-! ## 3. デッドロック不在・全ランク前進性（TP=2 / TP=4） -/

private theorem running_of_live {R : Nat} {s : P2pSystem R}
    (h : ∀ j, (s.ranks j).abortFlag = false) : ¬ s.anyAborted := by
  rintro ⟨j, hj⟩
  simp [h j] at hj

private theorem advance_prefix_finishLocal {R : Nat} (e : Nat) :
    ∀ k ≤ R, ∀ sys : P2pSystem R,
      (∀ j : Fin R, (sys.ranks j).epoch = e ∧ (sys.ranks j).abortFlag = false ∧
        (sys.ranks j).phase ≠ .aborted ∧
        ((sys.ranks j).phase = .signalWritten ∨ (sys.ranks j).phase = .reduceDone →
          (sys.ranks j).signalEpoch = e + 1)) →
      ∃ n ≤ k, ∃ sys' : P2pSystem R,
        P2pSteps n sys sys' ∧
        (∀ j : Fin R, (sys'.ranks j).epoch = e ∧ (sys'.ranks j).abortFlag = false ∧
          (sys'.ranks j).phase ≠ .aborted ∧
          ((sys'.ranks j).phase = .signalWritten ∨ (sys'.ranks j).phase = .reduceDone →
            (sys'.ranks j).signalEpoch = e + 1)) ∧
        (∀ j : Fin R, j.val < k → (sys'.ranks j).phase ≠ .localCompute) := by
  intro k hk sys hInv
  induction k with
  | zero =>
    exact ⟨0, Nat.le_refl 0, sys, .refl sys, hInv, fun j hj => by omega⟩
  | succ k ih =>
    obtain ⟨n, hnLe, s₁, hSteps, hInv₁, hPref⟩ := ih (Nat.le_of_succ_le hk)
    let i : Fin R := ⟨k, hk⟩
    by_cases hLC : (s₁.ranks i).phase = .localCompute
    · have hNoAbort : (s₁.ranks i).abortFlag = false := (hInv₁ i).2.1
      let s₂ := s₁.setRank i { s₁.ranks i with phase := .localDone }
      have hStep : P2pStep s₁ (.finishLocal i) s₂ :=
        .finishLocal (running_of_live fun j => (hInv₁ j).2.1) hLC hNoAbort
      refine ⟨n + 1, Nat.succ_le_succ hnLe, s₂,
        p2pSteps_trans hSteps (.step hStep (.refl s₂)), ?_, ?_⟩
      · intro j
        by_cases hji : j = i
        · subst hji
          simp only [s₂, P2pSystem.setRank, ↓reduceIte]
          refine ⟨(hInv₁ i).1, (hInv₁ i).2.1, by simp, fun h => ?_⟩
          cases h with
          | inl h => cases h
          | inr h => cases h
        · simp only [s₂, P2pSystem.setRank, hji, ↓reduceIte]
          exact hInv₁ j
      · intro j hj
        by_cases hji : j = i
        · subst hji; simp [s₂, P2pSystem.setRank]
        · simp only [s₂, P2pSystem.setRank, hji, ↓reduceIte]
          have hlt : j.val < k := by
            have : j.val ≠ k := fun heq => hji (Fin.ext heq)
            omega
          exact hPref j hlt
    · refine ⟨n, Nat.le_succ_of_le hnLe, s₁, hSteps, hInv₁, ?_⟩
      intro j hj
      by_cases heq : j.val = k
      · have hji : j = i := Fin.ext heq
        rw [hji]; exact hLC
      · exact hPref j (by omega)

private theorem advance_prefix_writeSignal {R : Nat} (e : Nat) :
    ∀ k ≤ R, ∀ sys : P2pSystem R,
      (∀ j : Fin R, (sys.ranks j).epoch = e ∧ (sys.ranks j).abortFlag = false ∧
        (sys.ranks j).phase ≠ .aborted ∧ (sys.ranks j).phase ≠ .localCompute ∧
        ((sys.ranks j).phase = .signalWritten ∨ (sys.ranks j).phase = .reduceDone →
          (sys.ranks j).signalEpoch = e + 1)) →
      ∃ n ≤ k, ∃ sys' : P2pSystem R,
        P2pSteps n sys sys' ∧
        (∀ j : Fin R, (sys'.ranks j).epoch = e ∧ (sys'.ranks j).abortFlag = false ∧
          (sys'.ranks j).phase ≠ .aborted ∧ (sys'.ranks j).phase ≠ .localCompute ∧
          ((sys'.ranks j).phase = .signalWritten ∨ (sys'.ranks j).phase = .reduceDone →
            (sys'.ranks j).signalEpoch = e + 1)) ∧
        (∀ j : Fin R, j.val < k →
          ((sys'.ranks j).phase = .signalWritten ∨ (sys'.ranks j).phase = .reduceDone) ∧
          (sys'.ranks j).signalEpoch = e + 1) := by
  intro k hk sys hInv
  induction k with
  | zero =>
    exact ⟨0, Nat.le_refl 0, sys, .refl sys, hInv, fun j hj => by omega⟩
  | succ k ih =>
    obtain ⟨n, hnLe, s₁, hSteps, hInv₁, hPref⟩ := ih (Nat.le_of_succ_le hk)
    let i : Fin R := ⟨k, hk⟩
    by_cases hLD : (s₁.ranks i).phase = .localDone
    · have hNoAbort : (s₁.ranks i).abortFlag = false := (hInv₁ i).2.1
      let s₂ := s₁.setRank i { s₁.ranks i with phase := .signalWritten, signalEpoch := (s₁.ranks i).epoch + 1 }
      have hStep : P2pStep s₁ (.writeSignal i) s₂ :=
        .writeSignal (running_of_live fun j => (hInv₁ j).2.1) hLD hNoAbort
      refine ⟨n + 1, Nat.succ_le_succ hnLe, s₂,
        p2pSteps_trans hSteps (.step hStep (.refl s₂)), ?_, ?_⟩
      · intro j
        by_cases hji : j = i
        · subst hji
          simp only [s₂, P2pSystem.setRank, ↓reduceIte]
          refine ⟨(hInv₁ i).1, (hInv₁ i).2.1, by simp, by simp, fun _ => ?_⟩
          rw [(hInv₁ i).1]
        · simp only [s₂, P2pSystem.setRank, hji, ↓reduceIte]
          exact hInv₁ j
      · intro j hj
        by_cases hji : j = i
        · subst hji
          simp only [s₂, P2pSystem.setRank, ↓reduceIte]
          exact ⟨.inl trivial, by rw [(hInv₁ i).1]⟩
        · simp only [s₂, P2pSystem.setRank, hji, ↓reduceIte]
          have hlt : j.val < k := by
            have : j.val ≠ k := fun heq => hji (Fin.ext heq)
            omega
          exact hPref j hlt
    · refine ⟨n, Nat.le_succ_of_le hnLe, s₁, hSteps, hInv₁, ?_⟩
      intro j hj
      by_cases heq : j.val = k
      · have hji : j = i := Fin.ext heq
        rw [hji]
        have hCases : (s₁.ranks i).phase = .signalWritten ∨ (s₁.ranks i).phase = .reduceDone := by
          have ⟨_, _, hna, hnlc, _⟩ := hInv₁ i
          cases hp : (s₁.ranks i).phase
          · exact absurd hp hnlc
          · exact absurd hp hLD
          · exact .inl rfl
          · exact .inr rfl
          · exact absurd hp hna
        exact ⟨hCases, (hInv₁ i).2.2.2.2 hCases⟩
      · exact hPref j (by omega)

private theorem advance_prefix_inWgpReduce {R : Nat} (e : Nat) :
    ∀ k ≤ R, ∀ sys : P2pSystem R,
      (∀ j : Fin R, (sys.ranks j).epoch = e ∧ (sys.ranks j).abortFlag = false ∧
        ((sys.ranks j).phase = .signalWritten ∨ (sys.ranks j).phase = .reduceDone) ∧
        (sys.ranks j).signalEpoch = e + 1) →
      ∃ n ≤ k, ∃ sys' : P2pSystem R,
        P2pSteps n sys sys' ∧
        (∀ j : Fin R, (sys'.ranks j).epoch = e ∧ (sys'.ranks j).abortFlag = false ∧
          ((sys'.ranks j).phase = .signalWritten ∨ (sys'.ranks j).phase = .reduceDone) ∧
          (sys'.ranks j).signalEpoch = e + 1) ∧
        (∀ j : Fin R, j.val < k → (sys'.ranks j).phase = .reduceDone) := by
  intro k hk sys hInv
  induction k with
  | zero =>
    exact ⟨0, Nat.le_refl 0, sys, .refl sys, hInv, fun j hj => by omega⟩
  | succ k ih =>
    obtain ⟨n, hnLe, s₁, hSteps, hInv₁, hPref⟩ := ih (Nat.le_of_succ_le hk)
    let i : Fin R := ⟨k, hk⟩
    by_cases hSW : (s₁.ranks i).phase = .signalWritten
    · have hNoAbort : (s₁.ranks i).abortFlag = false := (hInv₁ i).2.1
      have hPeers : s₁.allPeersSignaled ((s₁.ranks i).epoch + 1) := by
        intro p
        rw [(hInv₁ i).1, (hInv₁ p).2.2.2]
        exact Nat.le_refl _
      let s₂ := s₁.setRank i { s₁.ranks i with phase := .reduceDone }
      have hStep : P2pStep s₁ (.inWgpReduce i) s₂ :=
        .inWgpReduce (running_of_live fun j => (hInv₁ j).2.1) hSW hNoAbort hPeers
      refine ⟨n + 1, Nat.succ_le_succ hnLe, s₂,
        p2pSteps_trans hSteps (.step hStep (.refl s₂)), ?_, ?_⟩
      · intro j
        by_cases hji : j = i
        · subst hji
          simp only [s₂, P2pSystem.setRank, ↓reduceIte]
          exact ⟨(hInv₁ i).1, (hInv₁ i).2.1, .inr trivial, (hInv₁ i).2.2.2⟩
        · simp only [s₂, P2pSystem.setRank, hji, ↓reduceIte]
          exact hInv₁ j
      · intro j hj
        by_cases hji : j = i
        · subst hji; simp [s₂, P2pSystem.setRank]
        · simp only [s₂, P2pSystem.setRank, hji, ↓reduceIte]
          have hlt : j.val < k := by
            have : j.val ≠ k := fun heq => hji (Fin.ext heq)
            omega
          exact hPref j hlt
    · refine ⟨n, Nat.le_succ_of_le hnLe, s₁, hSteps, hInv₁, ?_⟩
      intro j hj
      by_cases heq : j.val = k
      · have hji : j = i := Fin.ext heq
        rw [hji]
        cases (hInv₁ i).2.2.1 with
        | inl h => exact absurd h hSW
        | inr h => exact h
      · exact hPref j (by omega)

private theorem advance_prefix_issueNextLayerAql {R : Nat} (e : Nat) :
    ∀ k ≤ R, ∀ sys : P2pSystem R,
      (∀ j : Fin R, (sys.ranks j).abortFlag = false ∧
        (sys.ranks j).signalEpoch = e + 1 ∧
        ((j.val < k ∧ (sys.ranks j).phase = .localCompute ∧ (sys.ranks j).epoch = e + 1) ∨
         (k ≤ j.val ∧ (sys.ranks j).phase = .reduceDone ∧ (sys.ranks j).epoch = e))) →
      ∃ n ≤ R - k, ∃ sys' : P2pSystem R,
        P2pSteps n sys sys' ∧
        (∀ j : Fin R, (sys'.ranks j).phase = .localCompute ∧
          (sys'.ranks j).epoch = e + 1 ∧
          (sys'.ranks j).signalEpoch = e + 1 ∧
          (sys'.ranks j).abortFlag = false) := by
  intro k hk sys hInv
  suffices hGen : ∀ rem, ∀ k, k + rem = R → ∀ s : P2pSystem R,
      (∀ j : Fin R, (s.ranks j).abortFlag = false ∧
        (s.ranks j).signalEpoch = e + 1 ∧
        ((j.val < k ∧ (s.ranks j).phase = .localCompute ∧ (s.ranks j).epoch = e + 1) ∨
         (k ≤ j.val ∧ (s.ranks j).phase = .reduceDone ∧ (s.ranks j).epoch = e))) →
      ∃ n ≤ rem, ∃ s' : P2pSystem R,
        P2pSteps n s s' ∧
        (∀ j : Fin R, (s'.ranks j).phase = .localCompute ∧
          (s'.ranks j).epoch = e + 1 ∧
          (s'.ranks j).signalEpoch = e + 1 ∧
          (s'.ranks j).abortFlag = false) by
    exact hGen (R - k) k (by omega) sys hInv
  intro rem
  induction rem with
  | zero =>
    intro k hkEq s hS
    refine ⟨0, Nat.le_refl 0, s, .refl s, fun j => ?_⟩
    have hj := hS j
    cases hj.2.2 with
    | inl h => exact ⟨h.2.1, h.2.2, hj.2.1, hj.1⟩
    | inr h => have := j.isLt; omega
  | succ rem ih =>
    intro k hkEq s hS
    let i : Fin R := ⟨k, by omega⟩
    have hi := hS i
    have hiRD : (s.ranks i).phase = .reduceDone ∧ (s.ranks i).epoch = e := by
      cases hi.2.2 with
      | inl h => dsimp [i] at h; omega
      | inr h => exact h.2
    let s₁ := s.setRank i { s.ranks i with phase := .localCompute, epoch := (s.ranks i).epoch + 1 }
    have hStep : P2pStep s (.issueNextLayerAql i) s₁ :=
      .issueNextLayerAql (running_of_live fun j => (hS j).1) hiRD.1 hi.1
    have hS₁ : ∀ j : Fin R, (s₁.ranks j).abortFlag = false ∧
        (s₁.ranks j).signalEpoch = e + 1 ∧
        ((j.val < k + 1 ∧ (s₁.ranks j).phase = .localCompute ∧ (s₁.ranks j).epoch = e + 1) ∨
         (k + 1 ≤ j.val ∧ (s₁.ranks j).phase = .reduceDone ∧ (s₁.ranks j).epoch = e)) := by
      intro j
      dsimp only [s₁, P2pSystem.setRank]
      split
      · subst_vars
        refine ⟨hi.1, hi.2.1, .inl ⟨by dsimp [i]; omega, rfl, by dsimp; rw [hiRD.2]⟩⟩
      · rename_i hne
        have hj := hS j
        refine ⟨hj.1, hj.2.1, ?_⟩
        cases hj.2.2 with
        | inl h => exact .inl ⟨by omega, h.2.1, h.2.2⟩
        | inr h =>
          have hneVal : j.val ≠ k := fun heq => hne (Fin.ext heq)
          exact .inr ⟨by omega, h.2.1, h.2.2⟩
    obtain ⟨n, hnLe, s', hRest, hDone⟩ := ih (k + 1) (by omega) s₁ hS₁
    exact ⟨n + 1, Nat.succ_le_succ hnLe, s', .step hStep hRest, hDone⟩

/-- 定理 5.3（デッドロック不在・全ランク前進性）:
健全な TP=2 / TP=4 システムにおいて、全ランクが未アボートで同一世代 `e` に到達しているならば、
循環待ちは一切発生せず、必ず高々 `4 * R` ステップ以内の有限遷移で全ランクが
`In-WGP Reduce` を完了し次層 AQL を発行して世代 `e + 1`（`localCompute`）へ前進できる。 -/
theorem p2p_all_ranks_advance_epoch {R : Nat} (sys : P2pSystem R) (e : Nat)
    (hwf : sys.WellFormed)
    (hSync : ∀ i : Fin R, (sys.ranks i).epoch = e ∧ (sys.ranks i).abortFlag = false) :
    ∃ n ≤ 4 * R, ∃ sys' : P2pSystem R,
      P2pSteps n sys sys' ∧
      (∀ i : Fin R, (sys'.ranks i).phase = .localCompute ∧
        (sys'.ranks i).epoch = e + 1 ∧
        (sys'.ranks i).signalEpoch = e + 1 ∧
        (sys'.ranks i).abortFlag = false) := by
  have hInit1 : ∀ j : Fin R, (sys.ranks j).epoch = e ∧ (sys.ranks j).abortFlag = false ∧
      (sys.ranks j).phase ≠ .aborted ∧
      ((sys.ranks j).phase = .signalWritten ∨ (sys.ranks j).phase = .reduceDone →
        (sys.ranks j).signalEpoch = e + 1) := by
    intro j
    have ⟨he, hna⟩ := hSync j
    refine ⟨he, hna, ?_, ?_⟩
    · intro hab
      have := (hwf.abortConsistency j).mpr hab
      rw [hna] at this; cases this
    · intro hp
      have hsig := hwf.signalInvariant j
      cases hp with
      | inl h => rw [h] at hsig; dsimp at hsig; omega
      | inr h => rw [h] at hsig; dsimp at hsig; omega
  obtain ⟨n₁, hn₁, s₁, hSt₁, hInv₁, hNoLC⟩ := advance_prefix_finishLocal e R (Nat.le_refl R) sys hInit1
  have hInit2 : ∀ j : Fin R, (s₁.ranks j).epoch = e ∧ (s₁.ranks j).abortFlag = false ∧
      (s₁.ranks j).phase ≠ .aborted ∧ (s₁.ranks j).phase ≠ .localCompute ∧
      ((s₁.ranks j).phase = .signalWritten ∨ (s₁.ranks j).phase = .reduceDone →
        (s₁.ranks j).signalEpoch = e + 1) := by
    intro j
    have h1 := hInv₁ j
    exact ⟨h1.1, h1.2.1, h1.2.2.1, hNoLC j j.isLt, h1.2.2.2⟩
  obtain ⟨n₂, hn₂, s₂, hSt₂, hInv₂, hAllSig⟩ := advance_prefix_writeSignal e R (Nat.le_refl R) s₁ hInit2
  have hInit3 : ∀ j : Fin R, (s₂.ranks j).epoch = e ∧ (s₂.ranks j).abortFlag = false ∧
      ((s₂.ranks j).phase = .signalWritten ∨ (s₂.ranks j).phase = .reduceDone) ∧
      (s₂.ranks j).signalEpoch = e + 1 := by
    intro j
    have h2 := hAllSig j j.isLt
    exact ⟨(hInv₂ j).1, (hInv₂ j).2.1, h2.1, h2.2⟩
  obtain ⟨n₃, hn₃, s₃, hSt₃, hInv₃, hAllRD⟩ := advance_prefix_inWgpReduce e R (Nat.le_refl R) s₂ hInit3
  have hInit4 : ∀ j : Fin R, (s₃.ranks j).abortFlag = false ∧
      (s₃.ranks j).signalEpoch = e + 1 ∧
      ((j.val < 0 ∧ (s₃.ranks j).phase = .localCompute ∧ (s₃.ranks j).epoch = e + 1) ∨
       (0 ≤ j.val ∧ (s₃.ranks j).phase = .reduceDone ∧ (s₃.ranks j).epoch = e)) := by
    intro j
    exact ⟨(hInv₃ j).2.1, (hInv₃ j).2.2.2, .inr ⟨Nat.zero_le _, hAllRD j j.isLt, (hInv₃ j).1⟩⟩
  obtain ⟨n₄, hn₄, s₄, hSt₄, hFinal⟩ := advance_prefix_issueNextLayerAql e 0 (Nat.zero_le R) s₃ hInit4
  refine ⟨n₁ + n₂ + n₃ + n₄, by omega, s₄,
    p2pSteps_trans (p2pSteps_trans (p2pSteps_trans hSt₁ hSt₂) hSt₃) hSt₄, hFinal⟩

/-! ## 4. 独立ブランチ裏通信（Overlap）安全性 -/

/-- デバイス／P2P メモリ上の連続バイト領域 `[base, base + size)`。 -/
structure MemRegion where
  base : Nat
  size : Nat
  deriving DecidableEq, Repr

/-- アドレス `addr` がメモリ領域 `[base, base + size)` に含まれるか。 -/
def MemRegion.contains (r : MemRegion) (addr : Nat) : Prop :=
  r.base ≤ addr ∧ addr < r.base + r.size

/-- 2 つのメモリ領域が互いに素である条件。 -/
def MemRegion.disjoint (a b : MemRegion) : Prop :=
  a.base + a.size ≤ b.base ∨ b.base + b.size ≤ a.base

def MemRegion.checkDisjoint (a b : MemRegion) : Bool :=
  decide (a.base + a.size ≤ b.base ∨ b.base + b.size ≤ a.base)

theorem memRegion_checkDisjoint_iff (a b : MemRegion) :
    a.checkDisjoint b = true ↔ a.disjoint b := by
  unfold MemRegion.checkDisjoint MemRegion.disjoint
  simp

/-- 独立ブランチ裏通信（Overlap）の排他・順序契約:
- Worker がローカル完結ブランチ（`Shared Expert` / `hc`）で読み書きする領域 `localBranchBuf` と
  MCU が P2P 通信に書き込む領域 `p2pCommBuf` は完全に排他。
- `p2pCommBuf` の読出し（In-WGP Reduce）は `reduceReady`（全ピア到達後）のみ許可。 -/
structure OverlapContract where
  localBranchBuf : MemRegion
  p2pCommBuf : MemRegion
  bufferSlots : Nat
  overlapEnabled : Bool
  deriving DecidableEq, Repr

def OverlapContract.Valid (c : OverlapContract) : Prop :=
  0 < c.localBranchBuf.size ∧
  0 < c.p2pCommBuf.size ∧
  c.localBranchBuf.disjoint c.p2pCommBuf ∧
  (c.overlapEnabled = true → 2 ≤ c.bufferSlots) ∧
  (c.overlapEnabled = false → 1 ≤ c.bufferSlots)

/-- 定理 5.4a（独立ブランチ裏通信の領域排他性）:
`OverlapContract.Valid` を満たす構成では、MCU が書き込む P2P バッファ上の任意のアドレス `addr` は
Worker のローカル完結ブランチ（`Shared Expert` / `hc`）領域と絶対に衝突しない。 -/
theorem p2p_overlap_buffers_disjoint (c : OverlapContract) (hValid : c.Valid)
    (addr : Nat) (hInP2p : c.p2pCommBuf.contains addr) :
    ¬ c.localBranchBuf.contains addr := by
  intro hInLocal
  unfold MemRegion.contains at hInP2p hInLocal
  cases hValid.2.2.1 with
  | inl h => omega
  | inr h => omega

/-- 定理 5.4b（`reduce_ready` 前の P2P バッファ読出し禁止）:
健全なシステムにおいて、ランク `i` が `localCompute` または `localDone`（ローカル完結ブランチ実行中）
である間、あるいはいずれかのピア `p` が目標世代 `epoch + 1` の信号未到達である間は、
`reduceReady` は成立せず `inWgpReduce`（P2P バッファ読出し）は絶対に発火しない。 -/
theorem p2p_no_read_before_reduce_ready {R : Nat} {sys sys' : P2pSystem R} (i : Fin R)
    (hNotReady : ¬ sys.reduceReady i) :
    ¬ P2pStep sys (.inWgpReduce i) sys' := by
  intro hStep
  cases hStep with
  | inWgpReduce _ hPhase hNoAbort hPeers =>
    exact hNotReady ⟨hPhase, hNoAbort, hPeers⟩

/-- 定理 5.4c（ダブルバッファによる連続世代の非干渉）:
裏通信有効（`bufferSlots ≥ 2`）のとき、連続する世代 `e` と `e + 1` は必ず異なる P2P スロット
`e % bufferSlots ≠ (e + 1) % bufferSlots` を使用し、次世代書込みが進行中世代と干渉しない。 -/
theorem p2p_double_buffer_disjoint_epochs (slots e : Nat) (hGe2 : 2 ≤ slots) :
    e % slots ≠ (e + 1) % slots := by
  intro hEq
  have h1 : e % slots < slots := Nat.mod_lt e (by omega)
  by_cases hWrap : e % slots + 1 < slots
  · have hNext : (e + 1) % slots = e % slots + 1 := by
      rw [Nat.add_mod, Nat.mod_eq_of_lt (by omega : 1 < slots)]
      exact Nat.mod_eq_of_lt hWrap
    omega
  · have hTop : e % slots = slots - 1 := by omega
    have hNext : (e + 1) % slots = 0 := by
      rw [Nat.add_mod, hTop, Nat.mod_eq_of_lt (by omega : 1 < slots)]
      have : slots - 1 + 1 = slots := by omega
      rw [this, Nat.mod_self]
    omega

/-! ## 5. タイムアウト／アボート時フェイルセーフ収束性 -/

def P2pAction.isForward {R : Nat} : P2pAction R → Bool
  | .triggerAbort _ | .observePeerAbort _ _ => false
  | _ => true

theorem p2p_forward_step_exists {R : Nat} (sys : P2pSystem R)
    (hwf : sys.WellFormed) (hr : ¬ sys.anyAborted) :
    ∃ a sys', a.isForward = true ∧ P2pStep sys a sys' := by
  have live (i : Fin R) : (sys.ranks i).abortFlag = false := by
    cases he : (sys.ranks i).abortFlag
    · rfl
    · exact absurd ⟨i, he⟩ hr
  by_cases h : ∀ i, (sys.ranks i).phase = .signalWritten
  · have hp : 0 < R := by have := hwf.validRanks; unfold ValidTpRanks kP2pMaxRanks at this; omega
    let i : Fin R := ⟨0, hp⟩
    have hmin : ∃ j, ∀ k, (sys.ranks j).epoch ≤ (sys.ranks k).epoch := by
      by_cases hi : ∀ k, (sys.ranks i).epoch ≤ (sys.ranks k).epoch
      · exact ⟨i, hi⟩
      · obtain ⟨j, hj⟩ := Classical.not_forall.mp hi
        exact ⟨j, fun k => by have := hwf.epochSkewLeOne i k; omega⟩
    obtain ⟨j, hj⟩ := hmin
    refine ⟨.inWgpReduce j, _, rfl, .inWgpReduce hr (h j) (live j) ?_⟩
    intro k
    have hk := hwf.signalInvariant k
    rw [h k] at hk
    dsimp at hk
    exact hk.symm ▸ Nat.succ_le_succ (hj k)
  · obtain ⟨i, hi⟩ := Classical.not_forall.mp h
    cases he : (sys.ranks i).phase with
    | localCompute => exact ⟨.finishLocal i, _, rfl, .finishLocal hr he (live i)⟩
    | localDone => exact ⟨.writeSignal i, _, rfl, .writeSignal hr he (live i)⟩
    | signalWritten => exact absurd he hi
    | reduceDone => exact ⟨.issueNextLayerAql i, _, rfl, .issueNextLayerAql hr he (live i)⟩
    | aborted => exact absurd ⟨i, (hwf.abortConsistency i).mpr he⟩ hr

def P2pSystem.liveRanks {R : Nat} (s : P2pSystem R) : List (Fin R) :=
  (List.finRange R).filter fun i => !(s.ranks i).abortFlag

private theorem abort_step_decreases {R : Nat} {s t : P2pSystem R} {a : P2pAction R}
    (hwf : s.WellFormed) (ha : s.anyAborted) (step : P2pStep s a t) :
    t.anyAborted ∧ t.liveRanks.length < s.liveRanks.length := by
  cases step with
  | @observePeerAbort i p _ hi =>
    let t := s.setRank i { s.ranks i with phase := .aborted, abortFlag := true }
    have hfilter : t.liveRanks = s.liveRanks.filter (· != i) := by
      unfold P2pSystem.liveRanks
      rw [List.filter_filter]
      apply List.filter_congr
      intro j _
      by_cases h : j = i <;> simp [t, P2pSystem.setRank, h]
    refine ⟨⟨i, by simp [P2pSystem.setRank]⟩, ?_⟩
    rw [hfilter, List.length_filter_lt_length_iff_exists]
    have hl : (s.ranks i).abortFlag ≠ true := fun h => hi ((hwf.abortConsistency i).mp h)
    exact ⟨i, by simp [P2pSystem.liveRanks, hl, List.mem_finRange], by simp⟩
  | _ => contradiction

theorem p2p_abort_all_paths_bounded {R n : Nat} {s t : P2pSystem R}
    (hwf : s.WellFormed) (ha : s.anyAborted) (steps : P2pSteps n s t) :
    n + t.liveRanks.length ≤ s.liveRanks.length ∧ s.liveRanks.length < R := by
  constructor
  · induction steps with
    | refl => simp
    | step step _ ih =>
      obtain ⟨ht, hlt⟩ := abort_step_decreases hwf ha step
      have := ih (p2pStep_preserves_wellFormed hwf step) ht
      omega
  · obtain ⟨i, hi⟩ := ha
    unfold P2pSystem.liveRanks
    exact Nat.lt_of_lt_of_eq (List.length_filter_lt_length_iff_exists.mpr
      ⟨i, List.mem_finRange i, by simp [hi]⟩) List.length_finRange

theorem p2p_abort_terminal_iff {R : Nat} (s : P2pSystem R) (hwf : s.WellFormed)
    (ha : s.anyAborted) : (¬ ∃ a t, P2pStep s a t) ↔ s.allAborted := by
  constructor
  · intro h i
    obtain ⟨p, hp⟩ := ha
    have hi : (s.ranks i).phase = .aborted := by
      apply Classical.byContradiction
      exact fun hn => h ⟨.observePeerAbort i p, _, .observePeerAbort hp hn⟩
    exact ⟨hi, (hwf.abortConsistency i).mpr hi⟩
  · rintro h ⟨a, t, step⟩
    have hlt := (abort_step_decreases hwf ha step).2
    have hz : s.liveRanks = [] := List.filter_eq_nil_iff.mpr fun i _ => by simp [(h i).2]
    simp [hz] at hlt

private theorem abort_converge_prefix {R : Nat} (p : Fin R) :
    ∀ k ≤ R, ∀ sys : P2pSystem R,
      sys.WellFormed →
      (sys.ranks p).abortFlag = true →
      ∃ n ≤ k, ∃ sys' : P2pSystem R,
        P2pSteps n sys sys' ∧
        sys'.WellFormed ∧
        (sys'.ranks p).abortFlag = true ∧
        (∀ j : Fin R, j.val < k → (sys'.ranks j).phase = .aborted ∧ (sys'.ranks j).abortFlag = true) := by
  intro k hk sys hwf hpAbort
  induction k with
  | zero =>
    exact ⟨0, Nat.le_refl 0, sys, .refl sys, hwf, hpAbort, fun j hj => by omega⟩
  | succ k ih =>
    obtain ⟨n, hnLe, s₁, hSteps, hwf₁, hp₁, hPref⟩ := ih (Nat.le_of_succ_le hk)
    let i : Fin R := ⟨k, hk⟩
    by_cases hAb : (s₁.ranks i).phase = .aborted
    · have hiFlag : (s₁.ranks i).abortFlag = true := (hwf₁.abortConsistency i).mpr hAb
      refine ⟨n, Nat.le_succ_of_le hnLe, s₁, hSteps, hwf₁, hp₁, ?_⟩
      intro j hj
      by_cases heq : j.val = k
      · have hji : j = i := Fin.ext heq
        rw [hji]; exact ⟨hAb, hiFlag⟩
      · exact hPref j (by omega)
    · let s₂ := s₁.setRank i { s₁.ranks i with phase := .aborted, abortFlag := true }
      have hStep : P2pStep s₁ (.observePeerAbort i p) s₂ := .observePeerAbort hp₁ hAb
      have hwf₂ : s₂.WellFormed := p2pStep_preserves_wellFormed hwf₁ hStep
      have hp₂ : (s₂.ranks p).abortFlag = true := by
        dsimp only [s₂, P2pSystem.setRank]
        split
        · rfl
        · exact hp₁
      refine ⟨n + 1, Nat.succ_le_succ hnLe, s₂,
        p2pSteps_trans hSteps (.step hStep (.refl s₂)), hwf₂, hp₂, ?_⟩
      intro j hj
      dsimp only [s₂, P2pSystem.setRank]
      split
      · exact ⟨rfl, rfl⟩
      · rename_i hne
        have hlt : j.val < k := by
          have : j.val ≠ k := fun heq => hne (Fin.ext heq)
          omega
        exact hPref j hlt

/-- 定理 5.5a（アボート時有限ステップ収束保証）:
健全な TP=2 / TP=4 システムにおいて 1 ランクでも `abort_flag = true` を立てた場合、
全ピアは無限スピンに陥らず、高々 `R` ステップ以内の有限遷移で全ランク停止状態（`allAborted`）へ収束する。 -/
theorem p2p_abort_converges_in_finite_steps {R : Nat} (sys : P2pSystem R)
    (hwf : sys.WellFormed) (hAny : sys.anyAborted) :
    ∃ n ≤ R, ∃ sys' : P2pSystem R,
      P2pSteps n sys sys' ∧ sys'.WellFormed ∧ sys'.allAborted := by
  obtain ⟨p, hpAbort⟩ := hAny
  obtain ⟨n, hnLe, s', hSteps, hwf', _, hAll⟩ := abort_converge_prefix p R (Nat.le_refl R) sys hwf hpAbort
  exact ⟨n, hnLe, s', hSteps, hwf', fun j => hAll j j.isLt⟩

/-- 定理 5.5b（全ランク停止状態の終端性：アボート後は前進アクションが一切発火しない） -/
theorem p2p_aborted_forbids_forward_progress {R : Nat} {sys sys' : P2pSystem R} (i : Fin R)
    (hAbort : (sys.ranks i).abortFlag = true) :
    (¬ P2pStep sys (.finishLocal i) sys') ∧
    (¬ P2pStep sys (.writeSignal i) sys') ∧
    (¬ P2pStep sys (.inWgpReduce i) sys') ∧
    (¬ P2pStep sys (.issueNextLayerAql i) sys') := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h; cases h with | finishLocal _ _ hna => rw [hAbort] at hna; cases hna
  · intro h; cases h with | writeSignal _ _ hna => rw [hAbort] at hna; cases hna
  · intro h; cases h with | inWgpReduce _ _ hna _ => rw [hAbort] at hna; cases hna
  · intro h; cases h with | issueNextLayerAql _ _ hna => rw [hAbort] at hna; cases hna

/-! ## 6. 実行可能検証器 `checkP2pPlan` と健全性定理 -/

/-- CLI (`shelf-mcu-cert check-p2p`) 用の 0-Host P2P バリア計画仕様。 -/
structure P2pPlanSpec where
  tpRanks : Nat
  epochBits : Nat
  barrierEpochs : Nat
  p2pBufferSlots : Nat
  overlapEnabled : Bool
  localBranchBufBase : Nat
  localBranchBufBytes : Nat
  p2pCommBufBase : Nat
  p2pCommBufBytes : Nat
  timeoutPollLimit : Nat
  rankIds : List Nat
  deriving DecidableEq, Repr

/-- P2P 検証器の構造化エラー。 -/
inductive P2pCheckError where
  | invalidTpRanks (ranks : Nat)
  | invalidEpochBits (bits : Nat)
  | invalidBarrierEpochs (epochs halfModulus : Nat)
  | invalidBufferSlots (slots minRequired : Nat)
  | invalidSlotStorage
  | zeroBufferSize
  | bufferAddressOverflow
  | buffersOverlap
  | invalidTimeoutPollLimit (limit : Nat)
  | rankIdsLengthMismatch (actual expected : Nat)
  | rankIdOutOfRange (rankId tpRanks : Nat)
  | duplicateRankId (rankId : Nat)
  deriving DecidableEq, Repr

def P2pCheckError.toMessage : P2pCheckError → String
  | .invalidTpRanks r =>
      s!"tp_ranks ({r}) must be 2 or 4 for 0-Host P2P"
  | .invalidEpochBits b =>
      s!"epoch_bits ({b}) must be 32 or 64"
  | .invalidBarrierEpochs e lim =>
      s!"barrier_epochs ({e}) must satisfy 1 <= barrier_epochs < 2^(epoch_bits-1) ({lim})"
  | .invalidBufferSlots s req =>
      s!"p2p_buffer_slots ({s}) must be >= {req}"
  | .invalidSlotStorage => "p2p_buffer_slots must fit uint32 and not exceed p2p_comm_buf_bytes"
  | .zeroBufferSize =>
      "local_branch_buf_bytes and p2p_comm_buf_bytes must both be > 0"
  | .bufferAddressOverflow =>
      "buffer [base, base + size) overflows 64-bit address space"
  | .buffersOverlap =>
      "local_branch_buf and p2p_comm_buf must be disjoint for overlap safety"
  | .invalidTimeoutPollLimit l =>
      s!"timeout_poll_limit ({l}) must satisfy 1 <= timeout_poll_limit < 2^32"
  | .rankIdsLengthMismatch actual expected =>
      s!"rank_ids length ({actual}) must equal tp_ranks ({expected})"
  | .rankIdOutOfRange rid r =>
      s!"rank_id ({rid}) is out of range [0, {r})"
  | .duplicateRankId rid =>
      s!"duplicate rank_id ({rid}) in rank_ids"

def epochHalfModulus (bits : Nat) : Nat :=
  if bits == 32 then kP2pGenerationWrapHalf else if bits == 64 then kChainHalfModulus else 0

def P2pPlanSpec.overlapContract (spec : P2pPlanSpec) : OverlapContract where
  localBranchBuf := { base := spec.localBranchBufBase, size := spec.localBranchBufBytes }
  p2pCommBuf := { base := spec.p2pCommBufBase, size := spec.p2pCommBufBytes }
  bufferSlots := spec.p2pBufferSlots
  overlapEnabled := spec.overlapEnabled

/-- P2P 計画仕様の安全性述語。 -/
structure P2pPlanSafe (spec : P2pPlanSpec) : Prop where
  validRanks : ValidTpRanks spec.tpRanks
  validEpochBits : spec.epochBits = 32 ∨ spec.epochBits = 64
  epochsInWrapWindow : 1 ≤ spec.barrierEpochs ∧ spec.barrierEpochs < epochHalfModulus spec.epochBits
  overlapValid : spec.overlapContract.Valid
  slotStorage : spec.p2pBufferSlots < 2 ^ 32 ∧ spec.p2pBufferSlots ≤ spec.p2pCommBufBytes
  noAddrOverflow :
    spec.localBranchBufBase + spec.localBranchBufBytes < 2 ^ 64 ∧
    spec.p2pCommBufBase + spec.p2pCommBufBytes < 2 ^ 64
  finiteTimeout : 1 ≤ spec.timeoutPollLimit ∧ spec.timeoutPollLimit < 2 ^ 32
  rankIdsLen : spec.rankIds.length = spec.tpRanks
  rankIdsBounded : ∀ r ∈ spec.rankIds, r < spec.tpRanks
  rankIdsNodup : spec.rankIds.Nodup

private def checkRankIdsLoop (tpRanks : Nat) (seen : List Nat) : List Nat → Except P2pCheckError Unit
  | [] => .ok ()
  | r :: rest =>
      if r ≥ tpRanks then
        .error (.rankIdOutOfRange r tpRanks)
      else if seen.contains r then
        .error (.duplicateRankId r)
      else
        checkRankIdsLoop tpRanks (r :: seen) rest

private theorem checkRankIdsLoop_sound (tpRanks : Nat) (seen rest : List Nat)
    (hOk : checkRankIdsLoop tpRanks seen rest = .ok ()) :
    (∀ r ∈ rest, r < tpRanks) ∧ (∀ r ∈ rest, r ∉ seen) ∧ rest.Nodup := by
  induction rest generalizing seen with
  | nil => exact ⟨(fun _ h => nomatch h), (fun _ h => nomatch h), List.nodup_nil⟩
  | cons r tl ih =>
    unfold checkRankIdsLoop at hOk
    split at hOk; · contradiction
    split at hOk; · contradiction
    rename_i hGe hSeen
    have hLt : r < tpRanks := by omega
    have hNotInSeen : r ∉ seen := by
      intro hMem
      exact hSeen (List.contains_iff_mem.mpr hMem)
    obtain ⟨hTlBound, hTlSeen, hTlNodup⟩ := ih (r :: seen) hOk
    refine ⟨?_, ?_, ?_⟩
    · intro x hx
      cases hx with
      | head => exact hLt
      | tail _ hIn => exact hTlBound x hIn
    · intro x hx
      cases hx with
      | head => exact hNotInSeen
      | tail _ hIn =>
        have hNotCons := hTlSeen x hIn
        exact fun hm => hNotCons (.tail _ hm)
    · refine List.nodup_cons.mpr ⟨?_, hTlNodup⟩
      intro hInTl
      exact hTlSeen r hInTl (.head _)

def minP2pBufferSlots (overlapEnabled : Bool) : Nat :=
  if overlapEnabled then 2 else 1

/-- 0-Host P2P 計画の実行可能検証器。 -/
def checkP2pPlan (spec : P2pPlanSpec) : Except P2pCheckError Unit :=
  if !checkValidTpRanks spec.tpRanks then
    .error (.invalidTpRanks spec.tpRanks)
  else if !(spec.epochBits == 32 || spec.epochBits == 64) then
    .error (.invalidEpochBits spec.epochBits)
  else if spec.barrierEpochs == 0 || spec.barrierEpochs ≥ epochHalfModulus spec.epochBits then
    .error (.invalidBarrierEpochs spec.barrierEpochs (epochHalfModulus spec.epochBits))
  else if spec.p2pBufferSlots < minP2pBufferSlots spec.overlapEnabled then
    .error (.invalidBufferSlots spec.p2pBufferSlots (minP2pBufferSlots spec.overlapEnabled))
  else if spec.localBranchBufBytes == 0 || spec.p2pCommBufBytes == 0 then
    .error .zeroBufferSize
  else if spec.p2pBufferSlots ≥ 2 ^ 32 || spec.p2pBufferSlots > spec.p2pCommBufBytes then
    .error .invalidSlotStorage
  else if spec.localBranchBufBase + spec.localBranchBufBytes ≥ 2 ^ 64 ||
          spec.p2pCommBufBase + spec.p2pCommBufBytes ≥ 2 ^ 64 then
    .error .bufferAddressOverflow
  else if !spec.overlapContract.localBranchBuf.checkDisjoint spec.overlapContract.p2pCommBuf then
    .error .buffersOverlap
  else if spec.timeoutPollLimit == 0 || spec.timeoutPollLimit ≥ 2 ^ 32 then
    .error (.invalidTimeoutPollLimit spec.timeoutPollLimit)
  else if spec.rankIds.length != spec.tpRanks then
    .error (.rankIdsLengthMismatch spec.rankIds.length spec.tpRanks)
  else
    checkRankIdsLoop spec.tpRanks [] spec.rankIds

/-- 定理 5.6（`checkP2pPlan` の健全性定理）:
`checkP2pPlan spec = .ok ()` が成立すれば、必ず `P2pPlanSafe spec` が成り立つ。 -/
theorem checkP2pPlan_sound (spec : P2pPlanSpec) (hOk : checkP2pPlan spec = .ok ()) :
    P2pPlanSafe spec := by
  unfold checkP2pPlan at hOk
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  rename_i hRanks hBits hEpochs hSlots hZero hStorage hOvf hDisj hTimeout hLen
  simp only [Bool.or_eq_true, decide_eq_true_eq] at hStorage
  have hValidRanks : ValidTpRanks spec.tpRanks := by
    apply (checkValidTpRanks_iff spec.tpRanks).mp
    cases hc : checkValidTpRanks spec.tpRanks
    · exfalso; apply hRanks; simp [hc]
    · rfl
  have hValidBits : spec.epochBits = 32 ∨ spec.epochBits = 64 := by
    simp only [Bool.not_eq_true', Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hBits
    by_cases h32 : spec.epochBits = 32
    · exact .inl h32
    · by_cases h64 : spec.epochBits = 64
      · exact .inr h64
      · exact absurd ⟨h32, h64⟩ hBits
  have hEpochsOk : 1 ≤ spec.barrierEpochs ∧ spec.barrierEpochs < epochHalfModulus spec.epochBits := by
    simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hEpochs
    omega
  have hZeroOk : 0 < spec.localBranchBufBytes ∧ 0 < spec.p2pCommBufBytes := by
    simp only [Bool.or_eq_true, beq_iff_eq] at hZero
    omega
  have hOvfOk : spec.localBranchBufBase + spec.localBranchBufBytes < 2 ^ 64 ∧
      spec.p2pCommBufBase + spec.p2pCommBufBytes < 2 ^ 64 := by
    simp only [Bool.or_eq_true, decide_eq_true_eq] at hOvf
    omega
  have hDisjOk : spec.overlapContract.localBranchBuf.disjoint spec.overlapContract.p2pCommBuf := by
    apply (memRegion_checkDisjoint_iff _ _).mp
    cases hd : spec.overlapContract.localBranchBuf.checkDisjoint spec.overlapContract.p2pCommBuf
    · exfalso; apply hDisj; simp [hd]
    · rfl
  have hOverlapOk : spec.overlapContract.Valid := by
    refine ⟨hZeroOk.1, hZeroOk.2, hDisjOk, ?_, ?_⟩
    · intro hEn
      dsimp only [P2pPlanSpec.overlapContract] at hEn ⊢
      unfold minP2pBufferSlots at hSlots
      rw [hEn] at hSlots
      dsimp at hSlots; omega
    · intro hDis
      dsimp only [P2pPlanSpec.overlapContract] at hDis ⊢
      unfold minP2pBufferSlots at hSlots
      rw [hDis] at hSlots
      dsimp at hSlots; omega
  have hTimeoutOk : 1 ≤ spec.timeoutPollLimit ∧ spec.timeoutPollLimit < 2 ^ 32 := by
    simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hTimeout
    omega
  have hLenOk : spec.rankIds.length = spec.tpRanks := by
    simp only [bne_iff_ne, ne_eq] at hLen
    omega
  obtain ⟨hBound, _, hNodup⟩ := checkRankIdsLoop_sound spec.tpRanks [] spec.rankIds hOk
  exact
    { validRanks := hValidRanks
      validEpochBits := hValidBits
      epochsInWrapWindow := hEpochsOk
      overlapValid := hOverlapOk
      slotStorage := by omega
      noAddrOverflow := hOvfOk
      finiteTimeout := hTimeoutOk
      rankIdsLen := hLenOk
      rankIdsBounded := hBound
      rankIdsNodup := hNodup }

/-- 定理 5.7（代表反例の拒否証明：TP=3 ランク不正・裏通信バッファ重複） -/
theorem checkP2pPlan_rejects_bad_configs :
    (∃ e, checkP2pPlan
      { tpRanks := 3, epochBits := 32, barrierEpochs := 64, p2pBufferSlots := 2,
        overlapEnabled := true, localBranchBufBase := 0, localBranchBufBytes := 4096,
        p2pCommBufBase := 4096, p2pCommBufBytes := 4096, timeoutPollLimit := 1000000,
        rankIds := [0, 1, 2] } = .error e) ∧
    (∃ e, checkP2pPlan
      { tpRanks := 2, epochBits := 32, barrierEpochs := 64, p2pBufferSlots := 2,
        overlapEnabled := true, localBranchBufBase := 0, localBranchBufBytes := 4096,
        p2pCommBufBase := 2048, p2pCommBufBytes := 4096, timeoutPollLimit := 1000000,
        rankIds := [0, 1] } = .error e) :=
  ⟨⟨.invalidTpRanks 3, rfl⟩, ⟨.buffersOverlap, rfl⟩⟩

theorem p2p_accepts_and_can_abort :
    (∃ spec, checkP2pPlan spec = .ok () ∧ spec.overlapEnabled = true) ∧
    ∃ s, P2pStep (initP2pSystem 2) (.triggerAbort 0) s ∧ s.anyAborted ∧ ¬ s.allAborted := by
  refine ⟨⟨⟨2, 32, 64, 2, true, 0, 4096, 4096, 4096, 1000, [0, 1]⟩, rfl, rfl⟩,
    _, .triggerAbort (running_of_live fun _ => rfl), ⟨0, rfl⟩, ?_⟩
  intro h
  have := (h 1).2
  contradiction

end ShelfMcu.P2pBarrierSafety
