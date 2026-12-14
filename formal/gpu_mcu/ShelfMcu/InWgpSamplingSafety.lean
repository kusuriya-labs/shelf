import ShelfMcu.Constants

/-!
# ShelfMcu.InWgpSamplingSafety

In-WGP DRY / `presence_penalty` / 圧縮 JSON DFA 制約サンプリングの安全性契約を
Lean 4（Mathlib 非依存）で機械証明する。

主な保証:
1. 128 KiB LDS 予算内に収まるトークン履歴リング・ペナルティ表・DFA テーブルの境界と非重複
2. 有限ペナルティ適用下での非有限化（`-∞` / `NaN` による全候補消滅）不在
3. 圧縮 JSON DFA 遷移表の閉包性（全遷移先が `[0, S)` 内に閉じる）
4. Dead-End（許可トークン集合空）時の決定論的ホストフォールバック遷移（`fallback_to_host = true`）
5. テーブル容量超過・未対応制約オプション時のフェイルクローズ契約
-/

namespace ShelfMcu.InWgpSamplingSafety

open ShelfMcu.Constants

/-! ## 1. 128 KiB LDS 予算と DRY トークン履歴リング境界安全性 -/

/-- `uint32_t` トークン履歴エントリ 1 件のバイト数。 -/
def kHistoryTokenBytes : Nat := 4

/-- `float32` / 固定小数ペナルティ表エントリ 1 件のバイト数。 -/
def kPenaltyEntryBytes : Nat := 4

/-- In-WGP サンプリング用 LDS メモリレイアウト。 -/
structure SamplingLdsLayout where
  historyRingLen : Nat
  penaltyTableEntries : Nat
  dfaTableBytes : Nat
  scratchBytes : Nat
  ldsBudgetBytes : Nat := kR9700LdsBudgetBytes
  deriving DecidableEq, Repr

def SamplingLdsLayout.historyBytes (l : SamplingLdsLayout) : Nat :=
  l.historyRingLen * kHistoryTokenBytes

def SamplingLdsLayout.penaltyBytes (l : SamplingLdsLayout) : Nat :=
  l.penaltyTableEntries * kPenaltyEntryBytes

def SamplingLdsLayout.totalBytes (l : SamplingLdsLayout) : Nat :=
  l.historyBytes + l.penaltyBytes + l.dfaTableBytes + l.scratchBytes

/-- LDS 予算適合条件（128 KiB 上限以下かつ合計バイト数が予算内）。 -/
def SamplingLdsLayout.Fits (l : SamplingLdsLayout) : Prop :=
  0 < l.ldsBudgetBytes ∧
  l.ldsBudgetBytes ≤ kR9700LdsBudgetBytes ∧
  l.totalBytes ≤ l.ldsBudgetBytes

/-- 定理 7.1a（DRY トークン履歴リング添字とバイト範囲の LDS 境界内保証）:
`l.Fits` かつ `0 < l.historyRingLen` のとき、任意の単調ステップ `step : Nat` に対する
リング書込み位置 `idx = step % l.historyRingLen` は必ず `idx < l.historyRingLen` を満たし、
書込みバイト範囲 `[idx * 4, idx * 4 + 4)` は履歴リングおよび 128 KiB LDS 予算内に完全に収まる。 -/
theorem dry_ring_index_in_bounds (l : SamplingLdsLayout) (step : Nat)
    (hFits : l.Fits) (hLenPos : 0 < l.historyRingLen) :
    let idx := step % l.historyRingLen
    idx < l.historyRingLen ∧
    idx * kHistoryTokenBytes + kHistoryTokenBytes ≤ l.historyBytes ∧
    l.historyBytes ≤ l.ldsBudgetBytes ∧
    l.ldsBudgetBytes ≤ kR9700LdsBudgetBytes := by
  have hMod : step % l.historyRingLen < l.historyRingLen := Nat.mod_lt step hLenPos
  have hFitsTotal : l.totalBytes ≤ l.ldsBudgetBytes := hFits.2.2
  unfold SamplingLdsLayout.totalBytes SamplingLdsLayout.historyBytes kHistoryTokenBytes at *
  refine ⟨hMod, ?_, by omega, hFits.2.1⟩
  omega

/-- 定理 7.1b（LDS 内 4 領域の連続非重複配置と 128 KiB 収容保証）:
履歴リング・ペナルティ表・圧縮 DFA テーブル・スクラッチ領域を順に配置すると、
各領域の終端は次領域の始端以下であり、全領域が `[0, kR9700LdsBudgetBytes)` に収まる。 -/
theorem sampling_lds_regions_disjoint_and_bounded (l : SamplingLdsLayout) (hFits : l.Fits) :
    let histEnd := l.historyBytes
    let penEnd := histEnd + l.penaltyBytes
    let dfaEnd := penEnd + l.dfaTableBytes
    let scratchEnd := dfaEnd + l.scratchBytes
    histEnd ≤ penEnd ∧ penEnd ≤ dfaEnd ∧ dfaEnd ≤ scratchEnd ∧
    scratchEnd ≤ l.ldsBudgetBytes ∧ l.ldsBudgetBytes ≤ kR9700LdsBudgetBytes := by
  have hTotal : l.totalBytes ≤ l.ldsBudgetBytes := hFits.2.2
  unfold SamplingLdsLayout.totalBytes at hTotal
  exact ⟨by omega, by omega, by omega, hTotal, hFits.2.1⟩

/-! ## 2. 有限ペナルティ適用保存性（`-∞` / `NaN` による全候補消滅不在） -/

/-- 有限値を任意精度整数で表す抽象モデル。浮動小数点演算の丸めや桁あふれは扱わない。 -/
inductive LogitVal where
  /-- 有限値（スケール済み整数表現）。 -/
  | finite (scaled : Int)
  /-- 負の無限大（文法マスク等による禁止トークン）。 -/
  | negInf
  /-- 正の無限大（異常値）。 -/
  | posInf
  /-- NaN（異常値）。 -/
  | nan
  deriving DecidableEq, Repr

def LogitVal.isFinite : LogitVal → Bool
  | .finite _ => true
  | _ => false

/-- ロジットへのペナルティ減算モデル（有限ペナルティは有限値を有限値に、`-∞` を `-∞` に写す）。 -/
def applyPenalty (logit penalty : LogitVal) : LogitVal :=
  match logit, penalty with
  | .finite x, .finite p => .finite (x - p)
  | .negInf, .finite _ => .negInf
  | _, _ => .nan

/-- `presence_penalty` と DRY ペナルティの連続適用。 -/
def applyDryAndPresence (logit presencePen dryPen : LogitVal) : LogitVal :=
  applyPenalty (applyPenalty logit presencePen) dryPen

/-- 候補ロジット列全体への一括ペナルティ適用。 -/
def applyPenaltiesAll (logits : List LogitVal) (presencePen dryPen : LogitVal) : List LogitVal :=
  logits.map (fun x => applyDryAndPresence x presencePen dryPen)

/-- 定理 7.2a（有限ペナルティ適用による有限性保存）:
ロジット・`presence_penalty`・DRY ペナルティがすべて有限であれば、
適用後のロジットも必ず有限（`-∞` / `+∞` / `NaN` にならない）である。 -/
theorem finite_penalty_preserves_finiteness (logit presencePen dryPen : LogitVal)
    (hLogit : logit.isFinite = true)
    (hPres : presencePen.isFinite = true)
    (hDry : dryPen.isFinite = true) :
    (applyDryAndPresence logit presencePen dryPen).isFinite = true := by
  cases logit <;> cases presencePen <;> cases dryPen <;> simp_all [LogitVal.isFinite, applyDryAndPresence, applyPenalty]

/-- 定理 7.2b（文法マスク済み `-∞` トークンの安全保存）:
文法ゲートで `-∞` にマスクされたトークンへ有限ペナルティを適用しても、
`NaN` に化けたり有限値へ復活したりせず正確に `-∞` が維持される。 -/
theorem finite_penalty_preserves_masked_negInf (presencePen dryPen : LogitVal)
    (hPres : presencePen.isFinite = true)
    (hDry : dryPen.isFinite = true) :
    applyDryAndPresence .negInf presencePen dryPen = .negInf := by
  cases presencePen <;> cases dryPen <;> simp_all [LogitVal.isFinite, applyDryAndPresence, applyPenalty]

/-- 定理 7.2c（全候補非有限化・全滅不在）:
候補ロジット列に少なくとも 1 つ有限な候補が存在すれば、
任意の有限 `presence_penalty` および有限上限付き DRY ペナルティを全候補へ適用しても、
適用後の候補列に必ず少なくとも 1 つ有限な候補が残存する。 -/
theorem finite_penalty_preserves_nonempty_candidates (logits : List LogitVal)
    (presencePen dryPen : LogitVal)
    (hPres : presencePen.isFinite = true)
    (hDry : dryPen.isFinite = true)
    (hExists : ∃ x ∈ logits, x.isFinite = true) :
    ∃ y ∈ applyPenaltiesAll logits presencePen dryPen, y.isFinite = true := by
  obtain ⟨x, hxMem, hxFin⟩ := hExists
  refine ⟨applyDryAndPresence x presencePen dryPen, ?_,
    finite_penalty_preserves_finiteness x presencePen dryPen hxFin hPres hDry⟩
  unfold applyPenaltiesAll
  exact List.mem_map.mpr ⟨x, hxMem, rfl⟩

/-! ## 3. 圧縮 JSON DFA 文法ゲートと決定論的ホストフォールバック -/

/-- 圧縮 JSON DFA テーブルの形式モデル。
`transitions` は長さ `numStates * numTokenClasses` の平坦化配列で、
`some nextState` は遷移許可、`none` はマスク（不許可）を表す。 -/
structure CompressedDfa where
  numStates : Nat
  numTokenClasses : Nat
  startState : Nat
  maxTableBytes : Nat
  actualTableBytes : Nat
  transitions : List (Option Nat)
  deriving DecidableEq, Repr

/-- `(state, tokenClass)` に対する遷移先の参照。 -/
def CompressedDfa.transitionAt (dfa : CompressedDfa) (state tc : Nat) : Option Nat :=
  if state < dfa.numStates && tc < dfa.numTokenClasses then
    (dfa.transitions[state * dfa.numTokenClasses + tc]?).getD none
  else
    none

/-- 圧縮 JSON DFA の健全性条件（状態数・開始状態・テーブル容量・全遷移先 `[0, S)` 閉包）。 -/
structure CompressedDfa.ValidTable (dfa : CompressedDfa) : Prop where
  statesPos : 0 < dfa.numStates
  classesPos : 0 < dfa.numTokenClasses
  startInBounds : dfa.startState < dfa.numStates
  storage : dfa.transitions.length * 4 ≤ dfa.actualTableBytes
  tableLen : dfa.transitions.length = dfa.numStates * dfa.numTokenClasses
  transitionsClosed : ∀ entry ∈ dfa.transitions, ∀ next, entry = some next → next < dfa.numStates

structure CompressedDfa.WellFormed (dfa : CompressedDfa) : Prop extends dfa.ValidTable where
  tableFits : dfa.actualTableBytes ≤ dfa.maxTableBytes

theorem dfa_access_in_bounds (dfa : CompressedDfa) (h : dfa.ValidTable) (state tc : Nat)
    (hs : state < dfa.numStates) (ht : tc < dfa.numTokenClasses) :
    let i := state * dfa.numTokenClasses + tc
    i < dfa.transitions.length ∧ i * 4 + 4 ≤ dfa.actualTableBytes := by
  have hm := Nat.mul_le_mul_right dfa.numTokenClasses (Nat.succ_le_of_lt hs)
  rw [Nat.succ_mul, ← h.tableLen] at hm
  have := h.storage
  dsimp
  omega

/-- 現在状態 `state` から遷移可能な（許可された）トークンクラス集合。 -/
def CompressedDfa.allowedNextClasses (dfa : CompressedDfa) (state : Nat)
    (eligible : Nat → Bool) : List Nat :=
  (List.range dfa.numTokenClasses).filter (fun tc => (dfa.transitionAt state tc).isSome && eligible tc)

/-- DFA 1 ステップ実行の結果。 -/
structure DfaStepOutcome where
  nextState : Nat
  fallbackToHost : Bool
  emittedTokenClass : Option Nat
  deriving DecidableEq, Repr

/-- 許可トークン候補から優先トークンまたは先頭許可トークンを選択する。 -/
def chooseDfaToken (first : Nat) (rest : List Nat) (pref : Option Nat) : Nat :=
  match pref with
  | some pc => if pc ∈ first :: rest then pc else first
  | none => first

/-- In-WGP 圧縮 JSON DFA ゲートの決定論的 1 ステップ遷移。
- 未対応制約オプション（`unsupportedOption = true`）
- 圧縮 DFA テーブル容量超過（`actualTableBytes > maxTableBytes`）
- 状態範囲外（`state ≥ numStates`）
- Dead-End（`allowedNextClasses dfa state = []`、全トークンマスク）
のいずれの場合も、無効トークンを強制出力せず決定論的に `fallbackToHost = true` へ遷移する。 -/
def dfaStep (dfa : CompressedDfa) (state : Nat) (preferredClass : Option Nat)
    (unsupportedOption : Bool) (eligible : Nat → Bool) : DfaStepOutcome :=
  if unsupportedOption || dfa.actualTableBytes > dfa.maxTableBytes || state ≥ dfa.numStates then
    { nextState := state, fallbackToHost := true, emittedTokenClass := none }
  else
    match dfa.allowedNextClasses state eligible with
    | [] =>
        { nextState := state, fallbackToHost := true, emittedTokenClass := none }
    | firstAllowed :: rest =>
        let chosen := chooseDfaToken firstAllowed rest preferredClass
        match dfa.transitionAt state chosen with
        | some nxt =>
            if nxt < dfa.numStates then
              { nextState := nxt, fallbackToHost := false, emittedTokenClass := some chosen }
            else
              { nextState := state, fallbackToHost := true, emittedTokenClass := none }
        | none =>
            { nextState := state, fallbackToHost := true, emittedTokenClass := none }

/-- 定理 7.3a（圧縮 DFA 遷移表の `[0, S)` 閉包性）:
健全な DFA において任意の有効 `(state, tc)` の許可遷移先 `next` は必ず `next < numStates` を満たす。 -/
theorem dfa_transition_closed_in_bounds (dfa : CompressedDfa) (hwf : dfa.WellFormed)
    (state tc next : Nat) (hTr : dfa.transitionAt state tc = some next) :
    next < dfa.numStates := by
  unfold CompressedDfa.transitionAt at hTr
  split at hTr
  · rename_i hCond
    have hBounds : state < dfa.numStates ∧ tc < dfa.numTokenClasses := by
      simpa [Bool.and_eq_true] using hCond
    have hIdx := (dfa_access_in_bounds dfa hwf.toValidTable state tc hBounds.1 hBounds.2).1
    rw [List.getElem?_eq_getElem hIdx] at hTr
    simp only [Option.getD_some] at hTr
    exact hwf.transitionsClosed dfa.transitions[state * dfa.numTokenClasses + tc]
      (List.getElem_mem hIdx) next hTr
  · cases hTr

/-- 定理 7.3b（DFA ステップの状態境界保存）:
健全な DFA と有効状態 `state < numStates` から任意の入力で `dfaStep` を 1 回実行しても、
次状態 `nextState` は常に `[0, numStates)` 内に留まる。 -/
theorem dfa_step_preserves_state_bounds (dfa : CompressedDfa) (state : Nat)
    (pref : Option Nat) (unsup : Bool) (eligible : Nat → Bool)
    (hState : state < dfa.numStates) :
    (dfaStep dfa state pref unsup eligible).nextState < dfa.numStates := by
  unfold dfaStep
  split
  · exact hState
  · split
    · exact hState
    · dsimp only
      split
      · rename_i nxt _
        split
        · rename_i hLt; exact hLt
        · exact hState
      · exact hState

/-- 定理 7.3c（Dead-End / 全マスク禁止不変条件：空許可集合は必ずホストフォールバックへ遷移）:
現在状態 `state` で許可トークン集合 `allowedNextClasses dfa state` が空（Dead-End）になった場合、
`dfaStep` は無効トークンを一切出力せず、決定論的に `fallbackToHost = true`・`emittedTokenClass = none`
を返す（無限ループや不正トークン強制出力を起こさない）。 -/
theorem dfa_dead_end_forces_host_fallback (dfa : CompressedDfa) (state : Nat)
    (pref : Option Nat) (unsup : Bool) (eligible : Nat → Bool)
    (hEmpty : dfa.allowedNextClasses state eligible = []) :
    (dfaStep dfa state pref unsup eligible).fallbackToHost = true ∧
    (dfaStep dfa state pref unsup eligible).emittedTokenClass = none := by
  unfold dfaStep
  split
  · exact ⟨rfl, rfl⟩
  · rw [hEmpty]
    exact ⟨rfl, rfl⟩

/-- 定理 7.3d（非フォールバック時は必ず非空の許可集合から有効な遷移トークンが選ばれる）:
`dfaStep` が `fallbackToHost = false` を返したならば、
許可集合は非空であり、出力されたトークンクラス `tc` は許可集合に属し、
かつ `dfa.transitionAt state tc = some nextState` と `nextState < numStates` を満たす。 -/
theorem dfa_non_fallback_implies_valid_transition (dfa : CompressedDfa) (state : Nat)
    (pref : Option Nat) (unsup : Bool) (eligible : Nat → Bool)
    (hNoFallback : (dfaStep dfa state pref unsup eligible).fallbackToHost = false) :
    dfa.allowedNextClasses state eligible ≠ [] ∧
    ∃ tc, (dfaStep dfa state pref unsup eligible).emittedTokenClass = some tc ∧
      tc < dfa.numTokenClasses ∧ eligible tc = true ∧
      dfa.transitionAt state tc = some (dfaStep dfa state pref unsup eligible).nextState ∧
      (dfaStep dfa state pref unsup eligible).nextState < dfa.numStates := by
  unfold dfaStep at hNoFallback
  split at hNoFallback
  · cases hNoFallback
  · rename_i hGuard
    split at hNoFallback
    · cases hNoFallback
    · rename_i firstAllowed rest hAllowedEq
      dsimp only at hNoFallback
      have hm : chooseDfaToken firstAllowed rest pref ∈ dfa.allowedNextClasses state eligible := by
        rw [hAllowedEq]
        cases pref with
        | none => exact .head _
        | some pc =>
          simp only [chooseDfaToken]
          split
          · assumption
          · exact .head _
      obtain ⟨hRange, hEnabled⟩ := List.mem_filter.mp hm
      have hChosenLt := List.mem_range.mp hRange
      simp only [Bool.and_eq_true] at hEnabled
      have hEligible := hEnabled.2
      cases hTr : dfa.transitionAt state (chooseDfaToken firstAllowed rest pref) with
      | none =>
        rw [hTr] at hNoFallback
        cases hNoFallback
      | some nxt =>
        rw [hTr] at hNoFallback
        dsimp only at hNoFallback
        split at hNoFallback
        · rename_i hNxtLt
          have hOut : dfaStep dfa state pref unsup eligible =
              { nextState := nxt, fallbackToHost := false,
                emittedTokenClass := some (chooseDfaToken firstAllowed rest pref) } := by
            unfold dfaStep
            simp [hGuard, hAllowedEq, hTr, hNxtLt]
          refine ⟨by rw [hAllowedEq]; simp, chooseDfaToken firstAllowed rest pref, ?_, hChosenLt, hEligible, ?_, ?_⟩
          · rw [hOut]
          · rw [hOut]; exact hTr
          · rw [hOut]; exact hNxtLt
        · cases hNoFallback

/-- 定理 7.3e（未対応オプション時のフェイルクローズ保証）:
未対応制約オプション（`unsupportedOption = true`）が指定された場合、
MCU は黙殺してトークン出力を行わず、必ず `fallbackToHost = true`・`emittedTokenClass = none`
としてホスト経路へ退避する。 -/
theorem dfa_fail_closed_on_unsupported_option (dfa : CompressedDfa) (state : Nat)
    (pref : Option Nat) (eligible : Nat → Bool) :
    (dfaStep dfa state pref true eligible).fallbackToHost = true ∧
    (dfaStep dfa state pref true eligible).emittedTokenClass = none := by
  unfold dfaStep
  simp

/-- 定理 7.3f（圧縮 DFA テーブル容量超過時のフェイルクローズ保証）:
`actualTableBytes > maxTableBytes` の場合、MCU 側で切り詰め実行せず必ずホスト経路へ退避する。 -/
theorem dfa_fail_closed_on_table_overflow (dfa : CompressedDfa) (state : Nat)
    (pref : Option Nat) (unsup : Bool) (eligible : Nat → Bool)
    (hOverflow : dfa.actualTableBytes > dfa.maxTableBytes) :
    (dfaStep dfa state pref unsup eligible).fallbackToHost = true ∧
    (dfaStep dfa state pref unsup eligible).emittedTokenClass = none := by
  unfold dfaStep
  have hCond : (unsup || decide (dfa.actualTableBytes > dfa.maxTableBytes) || decide (state ≥ dfa.numStates)) = true := by
    simp [hOverflow]
  simp [hCond]

theorem dfa_no_finite_candidate_falls_back (dfa : CompressedDfa) (state : Nat)
    (pref : Option Nat) (logit : Nat → LogitVal)
    (h : ∀ tc, tc < dfa.numTokenClasses → (dfa.transitionAt state tc).isSome = true →
      (logit tc).isFinite = false) :
    dfaStep dfa state pref false (fun tc => (logit tc).isFinite) = ⟨state, true, none⟩ := by
  have he : dfa.allowedNextClasses state (fun tc => (logit tc).isFinite) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro tc ht hc
    simp only [Bool.and_eq_true] at hc
    obtain ⟨htr, hf⟩ := hc
    exact Bool.false_ne_true ((h tc (List.mem_range.mp ht) htr).symm.trans hf)
  unfold dfaStep
  split <;> simp [he]

/-! ## 4. 実行可能検証器 `checkSamplingPlan` と健全性定理 -/

/-- CLI (`shelf-mcu-cert check-sampling`) 用の In-WGP サンプリング仕様。 -/
structure InWgpSamplingSpec where
  ldsBudgetBytes : Nat := kR9700LdsBudgetBytes
  historyRingLen : Nat
  penaltyTableEntries : Nat
  scratchBytes : Nat
  presencePenaltyFinite : Bool
  presencePenaltyAbsMilli : Nat
  dryEnabled : Bool
  dryPenaltyFinite : Bool
  dryMaxMatchLen : Nat
  dryPenaltyCapMilli : Nat
  dfaEnabled : Bool
  dfaNumStates : Nat
  dfaNumTokenClasses : Nat
  dfaStartState : Nat
  dfaMaxTableBytes : Nat
  dfaTableBytes : Nat
  dfaTransitions : List (Option Nat)
  unsupportedConstraints : Bool
  hostFallbackEnabled : Bool
  inWgpExecutionAllowed : Bool
  deriving DecidableEq, Repr

def InWgpSamplingSpec.ldsLayout (spec : InWgpSamplingSpec) : SamplingLdsLayout where
  historyRingLen := spec.historyRingLen
  penaltyTableEntries := spec.penaltyTableEntries
  dfaTableBytes := if spec.dfaEnabled && spec.inWgpExecutionAllowed then spec.dfaTableBytes else 0
  scratchBytes := spec.scratchBytes
  ldsBudgetBytes := spec.ldsBudgetBytes

def InWgpSamplingSpec.dfa (spec : InWgpSamplingSpec) : CompressedDfa where
  numStates := spec.dfaNumStates
  numTokenClasses := spec.dfaNumTokenClasses
  startState := spec.dfaStartState
  maxTableBytes := spec.dfaMaxTableBytes
  actualTableBytes := spec.dfaTableBytes
  transitions := spec.dfaTransitions

/-- In-WGP サンプリング検証器の構造化エラー。 -/
inductive SamplingCheckError where
  | invalidLdsBudget (budget maxBudget : Nat)
  | ldsUsageExceedsBudget (used budget : Nat)
  | nonFinitePresencePenalty
  | presencePenaltyOutOfRange (absMilli maxMilli : Nat)
  | dryRequiresPositiveHistoryRing
  | nonFiniteDryPenalty
  | dryMaxMatchExceedsRing (maxMatch ringLen : Nat)
  | dryPenaltyCapOverflow (cap : Nat)
  | unsupportedConstraintsMustFailClosed
  | dfaRequiresHostFallback
  | noExecutionPath
  | disabledDfaPayload
  | dfaStorageTooSmall
  | dfaTableExceedsMaxBytes (actual maxBytes : Nat)
  | dfaZeroStatesOrClasses (states classes : Nat)
  | dfaStartStateOutOfBounds (start numStates : Nat)
  | dfaTransitionsLengthMismatch (actual expected : Nat)
  | dfaTransitionTargetOutOfBounds (idx target numStates : Nat)
  deriving DecidableEq, Repr

def SamplingCheckError.toMessage : SamplingCheckError → String
  | .invalidLdsBudget b m =>
      s!"lds_budget_bytes ({b}) must satisfy 1 <= lds_budget_bytes <= kR9700LdsBudgetBytes ({m})"
  | .ldsUsageExceedsBudget u b =>
      s!"LDS usage ({u} B) exceeds lds_budget_bytes ({b} B)"
  | .nonFinitePresencePenalty =>
      "presence_penalty must be finite (non-NaN / non-Inf)"
  | .presencePenaltyOutOfRange a m =>
      s!"presence_penalty_abs_milli ({a}) exceeds kMaxPresencePenaltyMilli ({m})"
  | .dryRequiresPositiveHistoryRing =>
      "dry_enabled=true requires history_ring_len > 0"
  | .nonFiniteDryPenalty =>
      "dry_enabled=true requires finite DRY penalty parameters"
  | .dryMaxMatchExceedsRing m r =>
      s!"dry_max_match_len ({m}) exceeds history_ring_len ({r})"
  | .dryPenaltyCapOverflow c =>
      s!"dry_penalty_cap_milli ({c}) must be < 2^31 to guarantee finite capped penalty"
  | .unsupportedConstraintsMustFailClosed =>
      "unsupported_constraints=true requires host_fallback_enabled=true and in_wgp_execution_allowed=false (fail-closed)"
  | .noExecutionPath => "host fallback or in-WGP execution must be enabled"
  | .disabledDfaPayload => "disabled DFA must have zero dimensions, start, table bytes and no transitions"
  | .dfaStorageTooSmall => "dfa_table_bytes must reserve at least 4 bytes per transition"
  | .dfaRequiresHostFallback =>
      "dfa_enabled=true requires host_fallback_enabled=true for deterministic dead-end fallback"
  | .dfaTableExceedsMaxBytes a m =>
      s!"dfa_table_bytes ({a}) exceeds dfa_max_table_bytes ({m}) while in_wgp_execution_allowed=true"
  | .dfaZeroStatesOrClasses s c =>
      s!"DFA requires dfa_num_states ({s}) > 0 and dfa_num_token_classes ({c}) > 0"
  | .dfaStartStateOutOfBounds st n =>
      s!"dfa_start_state ({st}) must be < dfa_num_states ({n})"
  | .dfaTransitionsLengthMismatch a e =>
      s!"dfa_transitions length ({a}) must equal dfa_num_states * dfa_num_token_classes ({e})"
  | .dfaTransitionTargetOutOfBounds i t n =>
      s!"dfa_transitions[{i}] target state ({t}) is out of bounds [0, {n})"

/-- In-WGP サンプリング計画の安全性述語。 -/
structure InWgpSamplingSafe (spec : InWgpSamplingSpec) : Prop where
  ldsFits : spec.ldsLayout.Fits
  presenceFinite : spec.presencePenaltyFinite = true
  presenceBounded : spec.presencePenaltyAbsMilli ≤ kMaxPresencePenaltyMilli
  drySafe : spec.dryEnabled = true →
    0 < spec.historyRingLen ∧
    spec.dryPenaltyFinite = true ∧
    spec.dryMaxMatchLen ≤ spec.historyRingLen ∧
    spec.dryPenaltyCapMilli < 2 ^ 31
  unsupportedFailClosed : spec.unsupportedConstraints = true →
    spec.hostFallbackEnabled = true ∧ spec.inWgpExecutionAllowed = false
  dfaHostFallbackRequired : spec.dfaEnabled = true → spec.hostFallbackEnabled = true
  executionPath : spec.hostFallbackEnabled = true ∨ spec.inWgpExecutionAllowed = true
  dfaValid : spec.dfaEnabled = true → spec.dfa.ValidTable
  dfaWellFormedWhenInWgp :
    spec.dfaEnabled = true → spec.inWgpExecutionAllowed = true → spec.dfa.WellFormed

private def checkDfaTransitionsLoop (numStates : Nat) : Nat → List (Option Nat) → Except SamplingCheckError Unit
  | _, [] => .ok ()
  | idx, none :: rest => checkDfaTransitionsLoop numStates (idx + 1) rest
  | idx, some nxt :: rest =>
      if nxt ≥ numStates then
        .error (.dfaTransitionTargetOutOfBounds idx nxt numStates)
      else
        checkDfaTransitionsLoop numStates (idx + 1) rest

private theorem checkDfaTransitionsLoop_sound (numStates idx : Nat) (ts : List (Option Nat))
    (hOk : checkDfaTransitionsLoop numStates idx ts = .ok ()) :
    ∀ entry ∈ ts, ∀ next, entry = some next → next < numStates := by
  induction ts generalizing idx with
  | nil => intro _ hm; cases hm
  | cons hd tl ih =>
    cases hd with
    | none =>
      unfold checkDfaTransitionsLoop at hOk
      intro entry hm next hEq
      cases hm with
      | head => cases hEq
      | tail _ hIn => exact ih (idx + 1) hOk entry hIn next hEq
    | some nxt =>
      unfold checkDfaTransitionsLoop at hOk
      split at hOk; · contradiction
      rename_i hGe
      intro entry hm next hEq
      cases hm with
      | head =>
        injection hEq with hN
        omega
      | tail _ hIn => exact ih (idx + 1) hOk entry hIn next hEq

private def checkSamplingLdsAndPenalties (spec : InWgpSamplingSpec) : Except SamplingCheckError Unit :=
  if spec.ldsBudgetBytes == 0 || spec.ldsBudgetBytes > kR9700LdsBudgetBytes then
    .error (.invalidLdsBudget spec.ldsBudgetBytes kR9700LdsBudgetBytes)
  else if spec.ldsLayout.totalBytes > spec.ldsBudgetBytes then
    .error (.ldsUsageExceedsBudget spec.ldsLayout.totalBytes spec.ldsBudgetBytes)
  else if !spec.presencePenaltyFinite then
    .error .nonFinitePresencePenalty
  else if spec.presencePenaltyAbsMilli > kMaxPresencePenaltyMilli then
    .error (.presencePenaltyOutOfRange spec.presencePenaltyAbsMilli kMaxPresencePenaltyMilli)
  else if spec.dryEnabled && spec.historyRingLen == 0 then
    .error .dryRequiresPositiveHistoryRing
  else if spec.dryEnabled && !spec.dryPenaltyFinite then
    .error .nonFiniteDryPenalty
  else if spec.dryEnabled && spec.dryMaxMatchLen > spec.historyRingLen then
    .error (.dryMaxMatchExceedsRing spec.dryMaxMatchLen spec.historyRingLen)
  else if spec.dryEnabled && spec.dryPenaltyCapMilli ≥ 2 ^ 31 then
    .error (.dryPenaltyCapOverflow spec.dryPenaltyCapMilli)
  else
    .ok ()

private def checkSamplingDfaAndFailClosed (spec : InWgpSamplingSpec) : Except SamplingCheckError Unit :=
  if spec.unsupportedConstraints && (!spec.hostFallbackEnabled || spec.inWgpExecutionAllowed) then
    .error .unsupportedConstraintsMustFailClosed
  else if spec.dfaEnabled && !spec.hostFallbackEnabled then
    .error .dfaRequiresHostFallback
  else if !spec.hostFallbackEnabled && !spec.inWgpExecutionAllowed then
    .error .noExecutionPath
  else if !spec.dfaEnabled then
    if spec.dfaNumStates != 0 || spec.dfaNumTokenClasses != 0 || spec.dfaStartState != 0 ||
        spec.dfaTableBytes != 0 || !spec.dfaTransitions.isEmpty then
      .error .disabledDfaPayload
    else .ok ()
  else if spec.dfaNumStates == 0 || spec.dfaNumTokenClasses == 0 then
    .error (.dfaZeroStatesOrClasses spec.dfaNumStates spec.dfaNumTokenClasses)
  else if spec.dfaStartState ≥ spec.dfaNumStates then
    .error (.dfaStartStateOutOfBounds spec.dfaStartState spec.dfaNumStates)
  else if spec.inWgpExecutionAllowed && spec.dfaTableBytes > spec.dfaMaxTableBytes then
    .error (.dfaTableExceedsMaxBytes spec.dfaTableBytes spec.dfaMaxTableBytes)
  else if spec.dfaTransitions.length != spec.dfaNumStates * spec.dfaNumTokenClasses then
    .error (.dfaTransitionsLengthMismatch spec.dfaTransitions.length (spec.dfaNumStates * spec.dfaNumTokenClasses))
  else if spec.dfaTransitions.length * 4 > spec.dfaTableBytes then
    .error .dfaStorageTooSmall
  else
    checkDfaTransitionsLoop spec.dfaNumStates 0 spec.dfaTransitions

/-- In-WGP サンプリング契約の実行可能検証器。 -/
def checkSamplingPlan (spec : InWgpSamplingSpec) : Except SamplingCheckError Unit :=
  match checkSamplingLdsAndPenalties spec with
  | .error e => .error e
  | .ok () => checkSamplingDfaAndFailClosed spec

/-- 定理 7.4（`checkSamplingPlan` の健全性定理）:
`checkSamplingPlan spec = .ok ()` が成立すれば、必ず `InWgpSamplingSafe spec`
（128 KiB LDS 予算・有限ペナルティ・DRY リング整合・DFA 境界閉包・フェイルクローズ）が成り立つ。 -/
theorem checkSamplingPlan_sound (spec : InWgpSamplingSpec)
    (hOk : checkSamplingPlan spec = .ok ()) :
    InWgpSamplingSafe spec := by
  unfold checkSamplingPlan at hOk
  cases hLds : checkSamplingLdsAndPenalties spec with
  | error e => rw [hLds] at hOk; contradiction
  | ok u =>
    rw [hLds] at hOk
    dsimp only at hOk
    unfold checkSamplingLdsAndPenalties at hLds
    split at hLds; · contradiction
    split at hLds; · contradiction
    split at hLds; · contradiction
    split at hLds; · contradiction
    split at hLds; · contradiction
    split at hLds; · contradiction
    split at hLds; · contradiction
    split at hLds; · contradiction
    rename_i hBud hTot hPresFin hPresMag hDryRing hDryFin hDryMatch hDryCap
    have hLdsFits : spec.ldsLayout.Fits := by
      simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hBud
      have hBudEq : spec.ldsLayout.ldsBudgetBytes = spec.ldsBudgetBytes := rfl
      refine ⟨by omega, by omega, by omega⟩
    have hPresFinOk : spec.presencePenaltyFinite = true := by
      cases hf : spec.presencePenaltyFinite
      · exfalso; apply hPresFin; simp [hf]
      · rfl
    have hPresMagOk : spec.presencePenaltyAbsMilli ≤ kMaxPresencePenaltyMilli := by omega
    have hDrySafe : spec.dryEnabled = true →
        0 < spec.historyRingLen ∧ spec.dryPenaltyFinite = true ∧
        spec.dryMaxMatchLen ≤ spec.historyRingLen ∧ spec.dryPenaltyCapMilli < 2 ^ 31 := by
      intro hEn
      refine ⟨?_, ?_, ?_, ?_⟩
      · by_cases hz : spec.historyRingLen = 0
        · exfalso; apply hDryRing; simp [hEn, hz]
        · omega
      · cases hf : spec.dryPenaltyFinite
        · exfalso; apply hDryFin; simp [hEn, hf]
        · rfl
      · by_cases hg : spec.dryMaxMatchLen > spec.historyRingLen
        · exfalso; apply hDryMatch; simp [hEn, hg]
        · omega
      · by_cases hc : spec.dryPenaltyCapMilli ≥ 2 ^ 31
        · exfalso; apply hDryCap; simp [hEn, hc]
        · omega
    unfold checkSamplingDfaAndFailClosed at hOk
    split at hOk; · contradiction
    split at hOk; · contradiction
    rename_i hUnsup hDfaFb
    have hUnsupOk : spec.unsupportedConstraints = true →
        spec.hostFallbackEnabled = true ∧ spec.inWgpExecutionAllowed = false := by
      intro hU
      constructor
      · cases hfb : spec.hostFallbackEnabled
        · exfalso; apply hUnsup; simp [hU, hfb]
        · rfl
      · cases hiw : spec.inWgpExecutionAllowed
        · rfl
        · exfalso; apply hUnsup; simp [hU, hiw]
    have hDfaFbOk : spec.dfaEnabled = true → spec.hostFallbackEnabled = true := by
      intro hD
      cases hfb : spec.hostFallbackEnabled
      · exfalso; apply hDfaFb; simp [hD, hfb]
      · rfl
    split at hOk; · contradiction
    rename_i hRoute
    have route : spec.hostFallbackEnabled = true ∨ spec.inWgpExecutionAllowed = true := by
      cases hf : spec.hostFallbackEnabled <;> cases hi : spec.inWgpExecutionAllowed <;>
        simp [hf, hi] at hRoute ⊢
    have valid : spec.dfaEnabled = true → spec.dfa.ValidTable ∧
        (spec.inWgpExecutionAllowed = true → spec.dfa.actualTableBytes ≤ spec.dfa.maxTableBytes) := by
      intro hd
      split at hOk
      · rename_i hOff
        simp [hd] at hOff
      split at hOk; · contradiction
      split at hOk; · contradiction
      split at hOk; · contradiction
      split at hOk; · contradiction
      split at hOk; · contradiction
      rename_i _ hZeroSC hStart hTab hLen hStorage
      simp only [Bool.or_eq_true, beq_iff_eq] at hZeroSC
      simp only [bne_iff_ne, ne_eq] at hLen
      refine ⟨?_, ?_⟩
      · exact
          { statesPos := by dsimp [InWgpSamplingSpec.dfa]; omega
            classesPos := by dsimp [InWgpSamplingSpec.dfa]; omega
            startInBounds := by dsimp [InWgpSamplingSpec.dfa]; omega
            storage := Nat.le_of_not_gt hStorage
            tableLen := by dsimp [InWgpSamplingSpec.dfa]; omega
            transitionsClosed := checkDfaTransitionsLoop_sound spec.dfaNumStates 0 spec.dfaTransitions hOk }
      · intro hi
        simp [hi] at hTab
        exact hTab
    exact
      { ldsFits := hLdsFits
        presenceFinite := hPresFinOk
        presenceBounded := hPresMagOk
        drySafe := hDrySafe
        unsupportedFailClosed := hUnsupOk
        dfaHostFallbackRequired := hDfaFbOk
        executionPath := route
        dfaValid := fun hd => (valid hd).1
        dfaWellFormedWhenInWgp := fun hd hi => ⟨(valid hd).1, (valid hd).2 hi⟩ }

/-- 定理 7.5（代表反例の拒否証明：128 KiB LDS 予算超過・DFA 遷移先 OOB・未対応制約の黙殺） -/
theorem checkSamplingPlan_rejects_bad_configs :
    (∃ e, checkSamplingPlan
      { ldsBudgetBytes := 131072, historyRingLen := 16384, penaltyTableEntries := 16384,
        scratchBytes := 4096, presencePenaltyFinite := true, presencePenaltyAbsMilli := 500,
        dryEnabled := true, dryPenaltyFinite := true, dryMaxMatchLen := 64, dryPenaltyCapMilli := 10000,
        dfaEnabled := false, dfaNumStates := 0, dfaNumTokenClasses := 0, dfaStartState := 0,
        dfaMaxTableBytes := 0, dfaTableBytes := 0, dfaTransitions := [],
        unsupportedConstraints := false, hostFallbackEnabled := true, inWgpExecutionAllowed := true } = .error e) ∧
    (∃ e, checkSamplingPlan
      { ldsBudgetBytes := 131072, historyRingLen := 1024, penaltyTableEntries := 1024,
        scratchBytes := 4096, presencePenaltyFinite := true, presencePenaltyAbsMilli := 500,
        dryEnabled := true, dryPenaltyFinite := true, dryMaxMatchLen := 32, dryPenaltyCapMilli := 10000,
        dfaEnabled := true, dfaNumStates := 2, dfaNumTokenClasses := 2, dfaStartState := 0,
        dfaMaxTableBytes := 4096, dfaTableBytes := 64,
        dfaTransitions := [some 1, none, some 2, some 0],
        unsupportedConstraints := false, hostFallbackEnabled := true, inWgpExecutionAllowed := true } = .error e) ∧
    (∃ e, checkSamplingPlan
      { ldsBudgetBytes := 131072, historyRingLen := 1024, penaltyTableEntries := 1024,
        scratchBytes := 4096, presencePenaltyFinite := true, presencePenaltyAbsMilli := 500,
        dryEnabled := true, dryPenaltyFinite := true, dryMaxMatchLen := 32, dryPenaltyCapMilli := 10000,
        dfaEnabled := false, dfaNumStates := 0, dfaNumTokenClasses := 0, dfaStartState := 0,
        dfaMaxTableBytes := 0, dfaTableBytes := 0, dfaTransitions := [],
        unsupportedConstraints := true, hostFallbackEnabled := true, inWgpExecutionAllowed := true } = .error e) :=
  ⟨⟨.ldsUsageExceedsBudget 135168 131072, rfl⟩,
   ⟨.dfaTransitionTargetOutOfBounds 2 2 2, rfl⟩,
   ⟨.unsupportedConstraintsMustFailClosed, rfl⟩⟩

theorem sampling_accepts_live_and_dead_states :
    ∃ spec, checkSamplingPlan spec = .ok () ∧ spec.dfaEnabled = true ∧
      spec.inWgpExecutionAllowed = true ∧
      dfaStep spec.dfa 0 none false (fun _ => true) = ⟨1, false, some 0⟩ ∧
      dfaStep spec.dfa 1 none false (fun _ => true) = ⟨1, true, none⟩ ∧
      dfaStep spec.dfa 0 (some 0) false (fun _ => false) = ⟨0, true, none⟩ :=
  ⟨⟨131072, 256, 16, 128, true, 2000, true, true, 32, 10000,
    true, 2, 1, 0, 8, 8, [some 1, none], false, true, true⟩, rfl, rfl, rfl, rfl, rfl, rfl⟩

end ShelfMcu.InWgpSamplingSafety
