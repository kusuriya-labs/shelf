import Std.Data.TreeSet.Lemmas
import ShelfMcu.Constants
import ShelfMcu.CuPartitionCoop

/-!
# ShelfMcu.MultiReqSlotSafety

Qwen4 複数リクエスト同時バッチ Decode（`B ∈ [1, 16]`、主対象 `c=1..16`）における
スロット／KV `block_table`／GDN 状態スロット／出力リング位置の分離契約、
EOS 解放・圧縮・再利用遷移の保存性、およびバッチ総行数・Cooperative Grid 上限契約を
Lean 4（Mathlib 非依存）で機械証明する。
-/

namespace ShelfMcu.MultiReqSlotSafety

open ShelfMcu.Constants
open ShelfMcu.CuPartitionCoop

/-! ## 1. スロット定義と基本集計関数 -/

/-- バッチ内の単一リクエストスロット状態。 -/
structure SlotEntry where
  active : Bool
  seqId : Nat
  gdnStateSlot : Nat
  kvWritePage : Nat
  kvPages : List Nat
  outputRingSlot : Nat
  outputRingPos : Nat
  activeRows : Nat
  deriving DecidableEq, Repr

/-- 空きスロットの標準表現。 -/
def emptyFreeSlot : SlotEntry where
  active := false
  seqId := 0
  gdnStateSlot := 0
  kvWritePage := 0
  kvPages := []
  outputRingSlot := 0
  outputRingPos := 0
  activeRows := 0

/-- 出力リング上の平坦化トークン書込み位置（`outputRingSlot * outputRingCap + outputRingPos`）。 -/
def SlotEntry.outputFlatPos (s : SlotEntry) (outputRingCap : Nat) : Nat :=
  s.outputRingSlot * outputRingCap + s.outputRingPos

/-- 2 つのスロット間でリソース（`seqId` / GDN / 出力リングスロット / KV ページ集合）が非干渉か。 -/
def SlotsDisjoint (a b : SlotEntry) : Prop :=
  a.seqId ≠ b.seqId ∧
  a.gdnStateSlot ≠ b.gdnStateSlot ∧
  a.outputRingSlot ≠ b.outputRingSlot ∧
  a.kvWritePage ≠ b.kvWritePage ∧
  (∀ p ∈ a.kvPages, p ∉ b.kvPages)

theorem slotsDisjoint_symm {a b : SlotEntry} (h : SlotsDisjoint a b) : SlotsDisjoint b a := by
  refine ⟨Ne.symm h.1, Ne.symm h.2.1, Ne.symm h.2.2.1, Ne.symm h.2.2.2.1, ?_⟩
  intro p hpB hpA
  exact h.2.2.2.2 p hpA hpB

/-- 2 つの自然数リストが互いに素かを判定する決定可能関数。 -/
def listDisjointBool (xs ys : List Nat) : Bool :=
  let pages := Std.TreeSet.ofList ys
  xs.all (fun x => !pages.contains x)

theorem listDisjointBool_iff (xs ys : List Nat) :
    listDisjointBool xs ys = true ↔ ∀ p ∈ xs, p ∉ ys := by
  simp only [listDisjointBool, Std.TreeSet.contains_ofList]
  constructor
  · intro h p hp hpY
    have hItem := List.all_eq_true.mp h p hp
    have hCont := List.contains_iff_mem.mpr hpY
    rw [hCont] at hItem
    cases hItem
  · intro h
    apply List.all_eq_true.mpr
    intro p hp
    cases hc : ys.contains p
    · rfl
    · exact absurd (List.contains_iff_mem.mp hc) (h p hp)

def checkSlotsDisjoint (a b : SlotEntry) : Bool :=
  (a.seqId != b.seqId) &&
  (a.gdnStateSlot != b.gdnStateSlot) &&
  (a.outputRingSlot != b.outputRingSlot) &&
  (a.kvWritePage != b.kvWritePage) &&
  listDisjointBool a.kvPages b.kvPages

theorem checkSlotsDisjoint_iff (a b : SlotEntry) :
    checkSlotsDisjoint a b = true ↔ SlotsDisjoint a b := by
  unfold checkSlotsDisjoint SlotsDisjoint
  simp only [Bool.and_eq_true, bne_iff_ne, listDisjointBool_iff, and_assoc]

/-- スロット列からアクティブビットマスクを構築する（ビット `i` がスロット `i` の `active` に対応）。 -/
def maskOfSlots : List SlotEntry → Nat
  | [] => 0
  | s :: rest => (if s.active then 1 else 0) + 2 * maskOfSlots rest

theorem maskOfSlots_lt_pow (slots : List SlotEntry) :
    maskOfSlots slots < 2 ^ slots.length := by
  induction slots with
  | nil => simp [maskOfSlots]
  | cons s rest ih =>
    simp only [maskOfSlots, List.length_cons, Nat.pow_succ]
    cases s.active <;> simp <;> omega

/-- アクティブスロット数。 -/
def activeCount : List SlotEntry → Nat
  | [] => 0
  | s :: rest => (if s.active then 1 else 0) + activeCount rest

/-- 空きスロット数。 -/
def freeCount : List SlotEntry → Nat
  | [] => 0
  | s :: rest => (if s.active then 0 else 1) + freeCount rest

/-- バッチ全体のアクティブ総行数（`sum(active_rows)`）。 -/
def totalActiveRows : List SlotEntry → Nat
  | [] => 0
  | s :: rest => (if s.active then s.activeRows else 0) + totalActiveRows rest

theorem activeCount_add_freeCount (slots : List SlotEntry) :
    activeCount slots + freeCount slots = slots.length := by
  induction slots with
  | nil => rfl
  | cons s rest ih =>
    cases hs : s.active <;> simp [activeCount, freeCount, hs] <;> omega

theorem activeCount_eq_filter_length (slots : List SlotEntry) :
    activeCount slots = (slots.filter (·.active)).length := by
  induction slots with
  | nil => rfl
  | cons s rest ih =>
    cases hs : s.active <;> simp [activeCount, List.filter, hs, ih] <;> omega

theorem totalActiveRows_append (xs ys : List SlotEntry) :
    totalActiveRows (xs ++ ys) = totalActiveRows xs + totalActiveRows ys := by
  induction xs with
  | nil => simp [totalActiveRows]
  | cons s rest ih =>
    cases s.active <;> simp [totalActiveRows, ih] <;> omega

theorem totalActiveRows_replicate_empty (n : Nat) :
    totalActiveRows (List.replicate n emptyFreeSlot) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ, totalActiveRows]
    simp only [emptyFreeSlot, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
    exact ih

theorem totalActiveRows_eq_filter (slots : List SlotEntry) :
    totalActiveRows (slots.filter (·.active)) = totalActiveRows slots := by
  induction slots with
  | nil => rfl
  | cons s rest ih =>
    cases hs : s.active <;> simp [List.filter, totalActiveRows, hs, ih]

/-! ## 2. 複数リクエストバッチスロットテーブルと健全性不変条件 -/

/-- アクティブスロット単体の境界条件。 -/
def SlotEntry.ActiveValid (maxGdnSlots maxKvPages maxOutputSlots outputRingCap : Nat) (s : SlotEntry) : Prop :=
  0 < s.activeRows ∧
  s.gdnStateSlot < maxGdnSlots ∧
  s.kvWritePage < maxKvPages ∧
  s.kvWritePage ∈ s.kvPages ∧
  (∀ p ∈ s.kvPages, p < maxKvPages) ∧
  s.outputRingSlot < maxOutputSlots ∧
  s.outputRingPos < outputRingCap ∧
  s.kvPages.Nodup ∧ s.seqId < 2 ^ 64 ∧ s.outputFlatPos outputRingCap < 2 ^ 64

private def freshPages (seen : Std.TreeSet Nat) : List Nat → Bool
  | [] => true
  | x :: xs => if x ∈ seen then false else freshPages (seen.insert x) xs

private theorem freshPages_iff (seen : Std.TreeSet Nat) (xs : List Nat) :
    freshPages seen xs = true ↔ xs.Nodup ∧ ∀ x ∈ xs, x ∉ seen := by
  induction xs generalizing seen with
  | nil => simp [freshPages]
  | cons x xs ih =>
    rw [freshPages]
    by_cases hm : x ∈ seen
    · simp [hm]
    simp only [hm, ↓reduceIte, ih, List.nodup_cons, List.forall_mem_cons, Std.TreeSet.mem_insert,
      Std.compare_eq_iff_eq]
    constructor
    · rintro ⟨hn, ha⟩
      exact ⟨⟨fun h => ha x h (.inl rfl), hn⟩, fun h => h, fun y hy h => ha y hy (.inr h)⟩
    · rintro ⟨⟨hx, hn⟩, _, ha⟩
      refine ⟨hn, fun y hy h => ?_⟩
      rcases h with rfl | hy'
      · exact hx hy
      · exact ha y hy hy'

private theorem freshPages_empty (xs : List Nat) : freshPages ∅ xs = true ↔ xs.Nodup := by
  simp [freshPages_iff]

/-- アクティブスロット単体の決定可能境界チェッカー。 -/
def SlotEntry.checkActiveValid (maxGdnSlots maxKvPages maxOutputSlots outputRingCap : Nat)
    (s : SlotEntry) : Bool :=
  decide (0 < s.activeRows) &&
  decide (s.gdnStateSlot < maxGdnSlots) &&
  decide (s.kvWritePage < maxKvPages) &&
  s.kvPages.contains s.kvWritePage &&
  s.kvPages.all (fun p => decide (p < maxKvPages)) &&
  decide (s.outputRingSlot < maxOutputSlots) &&
  decide (s.outputRingPos < outputRingCap) &&
  freshPages ∅ s.kvPages && decide (s.seqId < 2 ^ 64) &&
  decide (s.outputFlatPos outputRingCap < 2 ^ 64)

theorem checkActiveValid_iff (maxGdnSlots maxKvPages maxOutputSlots outputRingCap : Nat)
    (s : SlotEntry) :
    s.checkActiveValid maxGdnSlots maxKvPages maxOutputSlots outputRingCap = true ↔
    s.ActiveValid maxGdnSlots maxKvPages maxOutputSlots outputRingCap := by
  unfold SlotEntry.checkActiveValid SlotEntry.ActiveValid
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.contains_iff_mem, List.all_eq_true, and_assoc, freshPages_empty]

/-- リスト内の任意 2 つの異なるアクティブ要素が `SlotsDisjoint` を満たす述語（帰納定義）。 -/
inductive ActivePairwiseDisjoint : List SlotEntry → Prop where
  | nil : ActivePairwiseDisjoint []
  | cons {s : SlotEntry} {rest : List SlotEntry}
      (hHead : s.active = true → ∀ t ∈ rest, t.active = true → SlotsDisjoint s t)
      (hRest : ActivePairwiseDisjoint rest) :
      ActivePairwiseDisjoint (s :: rest)

private theorem activePairwiseDisjoint_getElem {slots : List SlotEntry}
    (hpd : ActivePairwiseDisjoint slots) :
    ∀ (i j : Nat) (hi : i < slots.length) (hj : j < slots.length),
      i ≠ j → slots[i].active = true → slots[j].active = true →
      SlotsDisjoint slots[i] slots[j] := by
  induction hpd with
  | nil => intro i _ hi; cases hi
  | @cons s rest hHead _ ih =>
    intro i j hi hj hne hai haj
    cases i with
    | zero =>
      cases j with
      | zero => exact absurd rfl hne
      | succ j' =>
        simp only [List.getElem_cons_zero, List.getElem_cons_succ] at hai haj ⊢
        have hj' : j' < rest.length := Nat.lt_of_succ_lt_succ hj
        exact hHead hai (rest[j']'hj') (List.getElem_mem hj') haj
    | succ i' =>
      cases j with
      | zero =>
        simp only [List.getElem_cons_zero, List.getElem_cons_succ] at hai haj ⊢
        have hi' : i' < rest.length := Nat.lt_of_succ_lt_succ hi
        exact slotsDisjoint_symm (hHead haj (rest[i']'hi') (List.getElem_mem hi') hai)
      | succ j' =>
        simp only [List.getElem_cons_succ] at hai haj ⊢
        exact ih i' j' (Nat.lt_of_succ_lt_succ hi) (Nat.lt_of_succ_lt_succ hj) (by omega) hai haj

private theorem activePairwiseDisjoint_of_getElem {slots : List SlotEntry}
    (h : ∀ (i j : Nat) (hi : i < slots.length) (hj : j < slots.length),
      i ≠ j → slots[i].active = true → slots[j].active = true →
      SlotsDisjoint slots[i] slots[j]) :
    ActivePairwiseDisjoint slots := by
  induction slots with
  | nil => exact .nil
  | cons s rest ih =>
    refine .cons ?_ ?_
    · intro hs t htMem htAct
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem htMem
      have h0 := h 0 (j + 1) (by simp) (by simp [hj]) (by omega) hs htAct
      simpa using h0
    · apply ih
      intro i j hi hj hne hai haj
      have h1 := h (i + 1) (j + 1) (by simp [hi]) (by simp [hj]) (by omega) hai haj
      simpa using h1

private theorem activePairwiseDisjoint_filter {slots : List SlotEntry}
    (hpd : ActivePairwiseDisjoint slots) :
    ActivePairwiseDisjoint (slots.filter (·.active)) := by
  induction hpd with
  | nil => exact .nil
  | @cons s rest hHead _ ih =>
    cases hs : s.active
    · simp only [List.filter, hs]
      exact ih
    · simp only [List.filter, hs]
      refine .cons ?_ ih
      intro _ t htMem htAct
      have hInRest : t ∈ rest := (List.mem_filter.mp htMem).1
      exact hHead hs t hInRest htAct

private theorem activePairwiseDisjoint_append_inactive {xs ys : List SlotEntry}
    (hxs : ActivePairwiseDisjoint xs)
    (hys : ∀ y ∈ ys, y.active = false) :
    ActivePairwiseDisjoint (xs ++ ys) := by
  induction hxs with
  | nil =>
    simp only [List.nil_append]
    induction ys with
    | nil => exact .nil
    | cons y rest ih =>
      refine .cons ?_ (ih (fun z hz => hys z (.tail _ hz)))
      intro hyAct
      have hf := hys y (.head _)
      rw [hf] at hyAct; cases hyAct
  | @cons s rest hHead _ ih =>
    simp only [List.cons_append]
    refine .cons ?_ ih
    intro hsAct t htMem htAct
    cases List.mem_append.mp htMem with
    | inl hInRest => exact hHead hsAct t hInRest htAct
    | inr hInYs =>
      have hf := hys t hInYs
      rw [hf] at htAct; cases htAct

/-- 複数リクエスト同時バッチのスロットテーブル全体。 -/
structure BatchSlotTable where
  capacity : Nat
  outputRingCap : Nat
  maxGdnSlots : Nat
  maxKvPages : Nat
  maxOutputSlots : Nat
  activeMask : Nat
  slots : List SlotEntry
  deriving DecidableEq, Repr

/-- スロットテーブルの健全性不変条件。 -/
structure BatchSlotTable.WellFormed (tbl : BatchSlotTable) : Prop where
  capRange : 1 ≤ tbl.capacity ∧ tbl.capacity ≤ kMultiReqMaxSlots
  outputCapPos : 0 < tbl.outputRingCap
  lenEqCap : tbl.slots.length = tbl.capacity
  maskConsistent : tbl.activeMask = maskOfSlots tbl.slots
  activeBounds : ∀ s ∈ tbl.slots, s.active = true →
    s.ActiveValid tbl.maxGdnSlots tbl.maxKvPages tbl.maxOutputSlots tbl.outputRingCap
  pairwiseDisjoint : ActivePairwiseDisjoint tbl.slots

/-- 定理 6.1（スロット間メモリ非干渉 / No Cross-Slot Aliasing）:
健全な `BatchSlotTable` の任意の異なる 2 つのアクティブスロット `i ≠ j` について、
1. GDN 状態スロットが互いに異なる
2. 平坦化出力トークンリング書込み位置 `outputRingSlot * outputRingCap + outputRingPos` が互いに異なる
3. KV 書込み先ページおよび `block_table` 全所有ページ集合が互いに素である。 -/
theorem multireq_no_cross_slot_aliasing (tbl : BatchSlotTable) (hwf : tbl.WellFormed)
    (i j : Nat) (hi : i < tbl.slots.length) (hj : j < tbl.slots.length)
    (hne : i ≠ j)
    (hai : tbl.slots[i].active = true) (haj : tbl.slots[j].active = true) :
    tbl.slots[i].gdnStateSlot ≠ tbl.slots[j].gdnStateSlot ∧
    tbl.slots[i].outputFlatPos tbl.outputRingCap ≠ tbl.slots[j].outputFlatPos tbl.outputRingCap ∧
    tbl.slots[i].kvWritePage ≠ tbl.slots[j].kvWritePage ∧
    (∀ p ∈ tbl.slots[i].kvPages, p ∉ tbl.slots[j].kvPages) := by
  have hDisj := activePairwiseDisjoint_getElem hwf.pairwiseDisjoint i j hi hj hne hai haj
  have hBi := hwf.activeBounds tbl.slots[i] (List.getElem_mem hi) hai
  have hBj := hwf.activeBounds tbl.slots[j] (List.getElem_mem hj) haj
  refine ⟨hDisj.2.1, ?_, hDisj.2.2.2.1, hDisj.2.2.2.2⟩
  intro hEq
  unfold SlotEntry.outputFlatPos at hEq
  have hCap := hwf.outputCapPos
  have hPi : tbl.slots[i].outputRingPos < tbl.outputRingCap := hBi.2.2.2.2.2.2.1
  have hPj : tbl.slots[j].outputRingPos < tbl.outputRingCap := hBj.2.2.2.2.2.2.1
  have hSlotNe : tbl.slots[i].outputRingSlot ≠ tbl.slots[j].outputRingSlot := hDisj.2.2.1
  have hDivI : (tbl.slots[i].outputRingSlot * tbl.outputRingCap + tbl.slots[i].outputRingPos) /
      tbl.outputRingCap = tbl.slots[i].outputRingSlot := by
    rw [Nat.mul_comm _ tbl.outputRingCap, Nat.mul_add_div hCap, Nat.div_eq_of_lt hPi, Nat.add_zero]
  have hDivJ : (tbl.slots[j].outputRingSlot * tbl.outputRingCap + tbl.slots[j].outputRingPos) /
      tbl.outputRingCap = tbl.slots[j].outputRingSlot := by
    rw [Nat.mul_comm _ tbl.outputRingCap, Nat.mul_add_div hCap, Nat.div_eq_of_lt hPj, Nat.add_zero]
  rw [hEq] at hDivI
  exact hSlotNe (hDivI.symm.trans hDivJ)

/-! ## 3. Active / Free 状態遷移の保存性（EOS 解放・圧縮・再利用） -/

/-- EOS 到達によるスロット解放エラー。 -/
inductive SlotOpError where
  | indexOutOfRange (idx cap : Nat)
  | doubleFreeOrInactive (idx : Nat)
  | slotAlreadyActive (idx : Nat)
  | invalidNewEntry
  | batchTooLarge
  | resourceConflict
  deriving DecidableEq, Repr

/-- EOS 到達時のスロット解放操作（非アクティブスロットへの二重解放を拒否する）。 -/
def releaseEos (tbl : BatchSlotTable) (idx : Nat) : Except SlotOpError BatchSlotTable :=
  if hLt : idx < tbl.slots.length then
    if tbl.slots[idx].active == false then
      .error (.doubleFreeOrInactive idx)
    else
      let newSlots := tbl.slots.set idx emptyFreeSlot
      .ok { tbl with slots := newSlots, activeMask := maskOfSlots newSlots }
  else
    .error (.indexOutOfRange idx tbl.slots.length)

private theorem activeCount_set_false (slots : List SlotEntry) (idx : Nat) (hLt : idx < slots.length)
    (hAct : slots[idx].active = true) :
    activeCount (slots.set idx emptyFreeSlot) + 1 = activeCount slots := by
  induction slots generalizing idx with
  | nil => cases hLt
  | cons s rest ih =>
    cases idx with
    | zero =>
      simp only [List.getElem_cons_zero] at hAct
      simp [List.set, activeCount, emptyFreeSlot, hAct]
      omega
    | succ idx' =>
      simp only [List.getElem_cons_succ] at hAct
      have hRest := ih idx' (Nat.lt_of_succ_lt_succ hLt) hAct
      simp only [List.set, activeCount]
      cases s.active <;> simp <;> omega

private theorem activeCount_set_true (slots : List SlotEntry) (idx : Nat) (entry : SlotEntry)
    (hLt : idx < slots.length) (hInact : slots[idx].active = false) (hEntryAct : entry.active = true) :
    activeCount (slots.set idx entry) = activeCount slots + 1 := by
  induction slots generalizing idx with
  | nil => cases hLt
  | cons s rest ih =>
    cases idx with
    | zero =>
      simp only [List.getElem_cons_zero] at hInact
      simp [List.set, activeCount, hInact, hEntryAct]
      omega
    | succ idx' =>
      simp only [List.getElem_cons_succ] at hInact
      have hRest := ih idx' (Nat.lt_of_succ_lt_succ hLt) hInact
      simp only [List.set, activeCount]
      cases s.active <;> simp <;> omega

/-- 定理 6.2a（二重解放の不在）:
既に解放済み（`active = false`）のスロットに対する `releaseEos` は必ずエラーで拒否される。 -/
theorem eos_release_rejects_double_free (tbl : BatchSlotTable) (idx : Nat)
    (hLt : idx < tbl.slots.length) (hInactive : tbl.slots[idx].active = false) :
    releaseEos tbl idx = .error (.doubleFreeOrInactive idx) := by
  unfold releaseEos
  simp [hLt, hInactive]

theorem eos_release_twice_fails {tbl mid : BatchSlotTable} {idx : Nat}
    (h : releaseEos tbl idx = .ok mid) :
    releaseEos mid idx = .error (.doubleFreeOrInactive idx) := by
  unfold releaseEos at h
  split at h
  · rename_i hi
    split at h
    · contradiction
    · injection h with he
      subst mid
      apply eos_release_rejects_double_free _ _ (by simpa using hi)
      simp [List.getElem_set_self, emptyFreeSlot]
  · contradiction

/-- 定理 6.2b（EOS 解放の健全性・生存スロット保存・リーク不在）:
アクティブなスロット `idx` を `releaseEos` で解放すると、
1. `WellFormed` が保存される
2. 生存する他スロット `j ≠ idx` のエントリ（`seqId`・GDN・KV・出力リング）が完全に保存される
3. アクティブ数がちょうど 1 減少し、空きスロット数がちょうど 1 増加する（リーク不在）。 -/
theorem eos_release_preserves_wellFormed_and_survivors (tbl tbl' : BatchSlotTable) (idx : Nat)
    (hwf : tbl.WellFormed) (hOk : releaseEos tbl idx = .ok tbl') :
    tbl'.WellFormed ∧
    idx < tbl.slots.length ∧
    tbl'.slots.length = tbl.slots.length ∧
    activeCount tbl'.slots + 1 = activeCount tbl.slots ∧
    freeCount tbl'.slots = freeCount tbl.slots + 1 ∧
    (∀ (j : Nat) (hj : j < tbl.slots.length), j ≠ idx →
      tbl'.slots[j]'(by rw [show tbl'.slots.length = tbl.slots.length by
        unfold releaseEos at hOk; split at hOk
        · split at hOk
          · contradiction
          · injection hOk with hEq; subst hEq; simp
        · contradiction]; exact hj) = tbl.slots[j]) := by
  unfold releaseEos at hOk
  split at hOk
  · rename_i hLt
    split at hOk
    · contradiction
    · rename_i hNotFalse
      have hAct : tbl.slots[idx].active = true := by
        cases ha : tbl.slots[idx].active
        · exfalso; apply hNotFalse; simp [ha]
        · rfl
      injection hOk with hEq
      subst hEq
      have hLen : (tbl.slots.set idx emptyFreeSlot).length = tbl.slots.length := List.length_set
      have hActDec := activeCount_set_false tbl.slots idx hLt hAct
      have hSumOld := activeCount_add_freeCount tbl.slots
      have hSumNew := activeCount_add_freeCount (tbl.slots.set idx emptyFreeSlot)
      have hWfNew : BatchSlotTable.WellFormed
          { tbl with slots := tbl.slots.set idx emptyFreeSlot,
                     activeMask := maskOfSlots (tbl.slots.set idx emptyFreeSlot) } := by
        refine ⟨hwf.capRange, hwf.outputCapPos, by simp [hwf.lenEqCap], rfl, ?_, ?_⟩
        · intro s hsMem hsAct
          obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hsMem
          have hjOrig : j < tbl.slots.length := by simpa [hLen] using hj
          by_cases hji : j = idx
          · subst hji
            rw [List.getElem_set_self] at hsAct
            simp [emptyFreeSlot] at hsAct
          · rw [List.getElem_set_ne (Ne.symm hji)] at hsAct ⊢
            exact hwf.activeBounds tbl.slots[j] (List.getElem_mem hjOrig) hsAct
        · apply activePairwiseDisjoint_of_getElem
          intro a b ha hb hne haAct hbAct
          have haOrig : a < tbl.slots.length := by simpa [hLen] using ha
          have hbOrig : b < tbl.slots.length := by simpa [hLen] using hb
          by_cases hai : a = idx
          · subst hai; rw [List.getElem_set_self] at haAct; simp [emptyFreeSlot] at haAct
          · by_cases hbi : b = idx
            · subst hbi; rw [List.getElem_set_self] at hbAct; simp [emptyFreeSlot] at hbAct
            · rw [List.getElem_set_ne (Ne.symm hai)] at haAct ⊢
              rw [List.getElem_set_ne (Ne.symm hbi)] at hbAct ⊢
              exact activePairwiseDisjoint_getElem hwf.pairwiseDisjoint a b haOrig hbOrig hne haAct hbAct
      refine ⟨hWfNew, hLt, hLen, hActDec, by dsimp only; omega, ?_⟩
      intro j hj hne
      exact List.getElem_set_ne (Ne.symm hne) _
  · contradiction

/-- スロット圧縮操作：生存アクティブスロットを前方へ詰め、残余を空きスロットで埋める。 -/
def compactSlots (tbl : BatchSlotTable) : BatchSlotTable :=
  let survivors := tbl.slots.filter (·.active)
  let newSlots := survivors ++ List.replicate (tbl.capacity - survivors.length) emptyFreeSlot
  { tbl with slots := newSlots, activeMask := maskOfSlots newSlots }

/-- 定理 6.2c（圧縮時の生存スロット完全保存・総行数保存・リーク不在）:
健全な `BatchSlotTable` に対する `compactSlots` は、
1. `WellFormed` を保存する
2. アクティブなスロット列（`seqId`・GDN・KV・出力リングの対応と順序）を完全に保存する
3. アクティブ数・空きスロット数・バッチ総行数 `totalActiveRows` をすべて保存する。 -/
theorem compact_preserves_wellFormed_and_survivors (tbl : BatchSlotTable) (hwf : tbl.WellFormed) :
    let tbl' := compactSlots tbl
    tbl'.WellFormed ∧
    tbl'.slots.filter (·.active) = tbl.slots.filter (·.active) ∧
    activeCount tbl'.slots = activeCount tbl.slots ∧
    freeCount tbl'.slots = freeCount tbl.slots ∧
    totalActiveRows tbl'.slots = totalActiveRows tbl.slots := by
  dsimp only [compactSlots]
  let survivors := tbl.slots.filter (·.active)
  have hSurvLe : survivors.length ≤ tbl.capacity := by
    rw [← hwf.lenEqCap]
    exact List.length_filter_le _ _
  let pad := List.replicate (tbl.capacity - survivors.length) emptyFreeSlot
  have hPadInact : ∀ y ∈ pad, y.active = false := by
    intro y hy
    have hEq := List.eq_of_mem_replicate hy
    subst hEq; rfl
  have hNewLen : (survivors ++ pad).length = tbl.capacity := by
    simp [pad]; omega
  have hFilterEq : (survivors ++ pad).filter (·.active) = survivors := by
    rw [List.filter_append]
    have hSurvFilter : survivors.filter (·.active) = survivors := by
      apply List.filter_eq_self.mpr
      intro s hs
      exact (List.mem_filter.mp hs).2
    have hPadFilter : pad.filter (·.active) = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro y hy
      simp [hPadInact y hy]
    rw [hSurvFilter, hPadFilter, List.append_nil]
  have hWfNew : BatchSlotTable.WellFormed
      { tbl with slots := survivors ++ pad, activeMask := maskOfSlots (survivors ++ pad) } := by
    refine ⟨hwf.capRange, hwf.outputCapPos, hNewLen, rfl, ?_, ?_⟩
    · intro s hsMem hsAct
      cases List.mem_append.mp hsMem with
      | inl hInSurv =>
        exact hwf.activeBounds s (List.mem_filter.mp hInSurv).1 hsAct
      | inr hInPad =>
        have hf := hPadInact s hInPad
        rw [hf] at hsAct; cases hsAct
    · exact activePairwiseDisjoint_append_inactive
        (activePairwiseDisjoint_filter hwf.pairwiseDisjoint) hPadInact
  have hActEq : activeCount (survivors ++ pad) = activeCount tbl.slots := by
    rw [activeCount_eq_filter_length, activeCount_eq_filter_length, hFilterEq]
  have hFreeEq : freeCount (survivors ++ pad) = freeCount tbl.slots := by
    have h1 := activeCount_add_freeCount (survivors ++ pad)
    have h2 := activeCount_add_freeCount tbl.slots
    have hLenEq : (survivors ++ pad).length = tbl.slots.length := by rw [hNewLen, hwf.lenEqCap]
    omega
  have hRowsEq : totalActiveRows (survivors ++ pad) = totalActiveRows tbl.slots := by
    rw [totalActiveRows_append, totalActiveRows_replicate_empty, Nat.add_zero]
    exact totalActiveRows_eq_filter tbl.slots
  exact ⟨hWfNew, hFilterEq, hActEq, hFreeEq, hRowsEq⟩

/-- 空きスロット `idx` への新規リクエスト差し込み操作。 -/
def insertNewRequest (tbl : BatchSlotTable) (idx : Nat) (entry : SlotEntry) :
    Except SlotOpError BatchSlotTable :=
  if hLt : idx < tbl.slots.length then
    if tbl.slots[idx].active == true then
      .error (.slotAlreadyActive idx)
    else if !entry.active || !entry.checkActiveValid tbl.maxGdnSlots tbl.maxKvPages tbl.maxOutputSlots tbl.outputRingCap then
      .error .invalidNewEntry
    else if !tbl.slots.all (fun s => !s.active || checkSlotsDisjoint entry s) then
      .error .resourceConflict
    else if totalActiveRows (tbl.slots.set idx entry) > kMaxBatchRows then
      .error .batchTooLarge
    else
      let newSlots := tbl.slots.set idx entry
      .ok { tbl with slots := newSlots, activeMask := maskOfSlots newSlots }
  else
    .error (.indexOutOfRange idx tbl.slots.length)

/-- 定理 6.2d（空きスロット再利用・新規差し込みの健全性と既存生存スロット非破壊）:
健全なテーブルの空きスロット `idx` へ `insertNewRequest` で新規リクエストを差し込むと、
`WellFormed` が保存され、既存の全生存スロット `j ≠ idx` が一切破壊されず、アクティブ数が 1 増加する。 -/
theorem insert_preserves_wellFormed_and_survivors (tbl tbl' : BatchSlotTable) (idx : Nat) (entry : SlotEntry)
    (hwf : tbl.WellFormed) (hOk : insertNewRequest tbl idx entry = .ok tbl') :
    tbl'.WellFormed ∧
    activeCount tbl'.slots = activeCount tbl.slots + 1 ∧
    totalActiveRows tbl'.slots ≤ kMaxBatchRows ∧
    (∀ (j : Nat) (hj : j < tbl.slots.length), j ≠ idx →
      tbl'.slots[j]'(by
        unfold insertNewRequest at hOk
        split at hOk
        · split at hOk; · contradiction
          split at hOk; · contradiction
          split at hOk; · contradiction
          split at hOk; · contradiction
          injection hOk with hEq; subst hEq; simp [hj]
        · contradiction) = tbl.slots[j]) := by
  unfold insertNewRequest at hOk
  split at hOk
  · rename_i hLt
    split at hOk; · contradiction
    split at hOk; · contradiction
    split at hOk; · contradiction
    split at hOk; · contradiction
    rename_i hNotAct hValidCond hDisjCond hRows
    have hSlotFalse : tbl.slots[idx].active = false := by
      cases ha : tbl.slots[idx].active
      · rfl
      · exfalso; apply hNotAct; simp [ha]
    have hEntryAct : entry.active = true := by
      cases ha : entry.active
      · exfalso; apply hValidCond; simp [ha]
      · rfl
    have hEntryValid : entry.ActiveValid tbl.maxGdnSlots tbl.maxKvPages tbl.maxOutputSlots tbl.outputRingCap := by
      apply (checkActiveValid_iff _ _ _ _ _).mp
      cases hv : entry.checkActiveValid tbl.maxGdnSlots tbl.maxKvPages tbl.maxOutputSlots tbl.outputRingCap
      · exfalso; apply hValidCond; simp [hv]
      · rfl
    have hEntryDisjAll : ∀ s ∈ tbl.slots, s.active = true → SlotsDisjoint entry s := by
      have hAllTrue : tbl.slots.all (fun s => !s.active || checkSlotsDisjoint entry s) = true := by
        cases hb : tbl.slots.all (fun s => !s.active || checkSlotsDisjoint entry s)
        · exfalso; apply hDisjCond; simp [hb]
        · rfl
      intro s hsMem hsAct
      have hItem := List.all_eq_true.mp hAllTrue s hsMem
      rw [hsAct] at hItem
      simp only [Bool.not_true, Bool.false_or] at hItem
      exact (checkSlotsDisjoint_iff entry s).mp hItem
    injection hOk with hEq
    subst hEq
    have hLen : (tbl.slots.set idx entry).length = tbl.slots.length := List.length_set
    have hWfNew : BatchSlotTable.WellFormed
        { tbl with slots := tbl.slots.set idx entry,
                   activeMask := maskOfSlots (tbl.slots.set idx entry) } := by
      refine ⟨hwf.capRange, hwf.outputCapPos, by simp [hwf.lenEqCap], rfl, ?_, ?_⟩
      · intro s hsMem hsAct
        obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hsMem
        have hjOrig : j < tbl.slots.length := by simpa [hLen] using hj
        by_cases hji : j = idx
        · subst hji; rw [List.getElem_set_self]; exact hEntryValid
        · rw [List.getElem_set_ne (Ne.symm hji)] at hsAct ⊢
          exact hwf.activeBounds tbl.slots[j] (List.getElem_mem hjOrig) hsAct
      · apply activePairwiseDisjoint_of_getElem
        intro a b ha hb hne haAct hbAct
        have haOrig : a < tbl.slots.length := by simpa [hLen] using ha
        have hbOrig : b < tbl.slots.length := by simpa [hLen] using hb
        by_cases hai : a = idx
        · subst hai
          have hbi : b ≠ a := Ne.symm hne
          rw [List.getElem_set_self]
          rw [List.getElem_set_ne (Ne.symm hbi)] at hbAct ⊢
          exact hEntryDisjAll tbl.slots[b] (List.getElem_mem hbOrig) hbAct
        · by_cases hbi : b = idx
          · subst hbi
            rw [List.getElem_set_self]
            rw [List.getElem_set_ne (Ne.symm hai)] at haAct ⊢
            exact slotsDisjoint_symm (hEntryDisjAll tbl.slots[a] (List.getElem_mem haOrig) haAct)
          · rw [List.getElem_set_ne (Ne.symm hai)] at haAct ⊢
            rw [List.getElem_set_ne (Ne.symm hbi)] at hbAct ⊢
            exact activePairwiseDisjoint_getElem hwf.pairwiseDisjoint a b haOrig hbOrig hne haAct hbAct
    refine ⟨hWfNew, activeCount_set_true tbl.slots idx entry hLt hSlotFalse hEntryAct, Nat.le_of_not_gt hRows, ?_⟩
    intro j hj hne
    exact List.getElem_set_ne (Ne.symm hne) _
  · contradiction

/-- 定理 6.2e（EOS 解放→同一スロット再利用の連続遷移安全性）:
EOS 解放後に同一スロットへ新規リクエストを差し込んだ場合、全不変条件が維持されアクティブ数が復元される。 -/
theorem eos_release_then_reuse_safe (tbl tblMid tblFinal : BatchSlotTable) (idx : Nat) (entry : SlotEntry)
    (hwf : tbl.WellFormed)
    (hRel : releaseEos tbl idx = .ok tblMid)
    (hIns : insertNewRequest tblMid idx entry = .ok tblFinal) :
    tblFinal.WellFormed ∧ activeCount tblFinal.slots = activeCount tbl.slots ∧
    totalActiveRows tblFinal.slots ≤ kMaxBatchRows := by
  have ⟨hwfMid, _, _, hDec, _, _⟩ := eos_release_preserves_wellFormed_and_survivors tbl tblMid idx hwf hRel
  have ⟨hwfFinal, hInc, hRows, _⟩ := insert_preserves_wellFormed_and_survivors tblMid tblFinal idx entry hwfMid hIns
  exact ⟨hwfFinal, by omega, hRows⟩

/-! ## 4. バッチ総行数・Cooperative Grid 上限契約と実行可能チェッカー -/

/-- CLI (`shelf-mcu-cert check-multireq`) 用の複数リクエストバッチ仕様。 -/
structure MultiReqPlanSpec where
  table : BatchSlotTable
  maxBatchRows : Nat
  totalWgps : Nat
  mcuWgps : Nat
  maxCoopPerWgp : Nat
  workerWgpsUsed : Nat
  workerCusUsed : Nat
  workerGridBlocks : Nat
  coopLaunch : Bool
  deriving DecidableEq, Repr

def MultiReqPlanSpec.partition (spec : MultiReqPlanSpec) : PartitionConfig where
  totalWgps := spec.totalWgps
  mcuWgps := spec.mcuWgps
  maxCoopBlocksPerWgp := spec.maxCoopPerWgp

/-- 複数リクエスト検証器の構造化エラー。 -/
inductive MultiReqCheckError where
  | invalidStorage
  | invalidWorkers
  | invalidCapacity (cap maxSlots : Nat)
  | zeroOutputRingCap
  | slotsLengthMismatch (actual cap : Nat)
  | activeMaskMismatch (provided expected : Nat)
  | invalidPartition (mcuWgps totalWgps maxCoopPerWgp : Nat)
  | invalidMaxBatchRows (configured limit : Nat)
  | zeroActiveRows
  | totalRowsExceedsLimit (totalRows limit : Nat)
  | workerWgpsExceedsPartition (used avail : Nat)
  | workerCusExceedsPartition (used avail : Nat)
  | zeroWorkerGridBlocks
  | coopGridExceedsWorkerCap (req cap : Nat)
  | slotInvalidBounds (idx : Nat)
  | slotAliasingConflict (idxA idxB : Nat)
  deriving DecidableEq, Repr

def MultiReqCheckError.toMessage : MultiReqCheckError → String
  | .invalidStorage => "slot capacities must fit uint32 and inactive slots must not own rows or KV pages"
  | .invalidWorkers => "require R9700 limits, positive paired worker CUs, uint32 grid and sufficient active WGPs"
  | .invalidCapacity c m =>
      s!"capacity ({c}) must satisfy 1 <= capacity <= kMultiReqMaxSlots ({m})"
  | .zeroOutputRingCap =>
      "output_ring_cap must be positive"
  | .slotsLengthMismatch a c =>
      s!"slots length ({a}) must equal capacity ({c})"
  | .activeMaskMismatch p e =>
      s!"active_mask ({p}) does not match slot active flags ({e})"
  | .invalidPartition m t c =>
      s!"invalid WGP partition: require 0 < mcu_wgps ({m}) < total_wgps ({t}) and max_coop_per_wgp ({c}) > 0"
  | .invalidMaxBatchRows cfg lim =>
      s!"max_batch_rows ({cfg}) must satisfy 1 <= max_batch_rows <= kMaxBatchRows ({lim})"
  | .zeroActiveRows =>
      "total active rows must be positive"
  | .totalRowsExceedsLimit tot lim =>
      s!"total_rows ({tot}) exceeds max_batch_rows ({lim})"
  | .workerWgpsExceedsPartition u a =>
      s!"worker_wgps_used ({u}) exceeds partition worker WGP budget ({a})"
  | .workerCusExceedsPartition u a =>
      s!"worker_cus_used ({u}) exceeds partition worker CU budget ({a})"
  | .zeroWorkerGridBlocks =>
      "worker_grid_blocks must be positive"
  | .coopGridExceedsWorkerCap req cap =>
      s!"coop worker_grid_blocks ({req}) exceeds worker WGP coop capacity ({cap})"
  | .slotInvalidBounds i =>
      s!"slot[{i}]: active slot violates GDN / KV / output ring / active_rows bounds"
  | .slotAliasingConflict i j =>
      s!"slot[{i}] and slot[{j}]: cross-slot aliasing in seq_id / GDN / output_ring / KV pages"

abbrev BatchSlotTable.StorageValid (t : BatchSlotTable) : Prop :=
  t.maxGdnSlots < 2 ^ 32 ∧ t.maxKvPages < 2 ^ 32 ∧
  t.maxOutputSlots < 2 ^ 32 ∧ t.outputRingCap < 2 ^ 32 ∧
  ∀ s ∈ t.slots, s.active = false → s.activeRows = 0 ∧ s.kvPages = []

abbrev MultiReqPlanSpec.WorkersValid (s : MultiReqPlanSpec) : Prop :=
  s.totalWgps ≤ kR9700TotalWgps ∧ s.maxCoopPerWgp ≤ kR9700DefaultMaxCoopPerWgp ∧
  0 < s.workerWgpsUsed ∧ s.workerCusUsed = s.workerWgpsUsed * kGpuMcuCusPerWgp ∧
  s.workerGridBlocks < 2 ^ 32 ∧
  (s.coopLaunch = true → s.workerGridBlocks ≤ s.workerWgpsUsed * s.maxCoopPerWgp)

/-- 複数リクエストバッチ計画の安全性述語。 -/
structure MultiReqPlanSafe (spec : MultiReqPlanSpec) : Prop where
  storageValid : spec.table.StorageValid
  workersValid : spec.WorkersValid
  tableWellFormed : spec.table.WellFormed
  maxBatchRowsValid : 1 ≤ spec.maxBatchRows ∧ spec.maxBatchRows ≤ kMaxBatchRows
  totalRowsPos : 0 < totalActiveRows spec.table.slots
  totalRowsBounded : totalActiveRows spec.table.slots ≤ spec.maxBatchRows ∧
    totalActiveRows spec.table.slots ≤ kMaxBatchRows
  partitionValid : spec.partition.Valid
  workerWgpsBounded : spec.workerWgpsUsed ≤ spec.partition.workerWgps
  workerCusBounded : spec.workerCusUsed ≤ spec.partition.workerCus
  gridBlocksPos : 0 < spec.workerGridBlocks
  coopSafe : spec.coopLaunch = true → CoopLaunchSafe spec.partition spec.workerGridBlocks

private def checkActiveBoundsLoop (tbl : BatchSlotTable) : Nat → List SlotEntry → Except MultiReqCheckError Unit
  | _, [] => .ok ()
  | idx, s :: rest =>
      if s.active && !s.checkActiveValid tbl.maxGdnSlots tbl.maxKvPages tbl.maxOutputSlots tbl.outputRingCap then
        .error (.slotInvalidBounds idx)
      else
        checkActiveBoundsLoop tbl (idx + 1) rest

private theorem checkActiveBoundsLoop_sound (tbl : BatchSlotTable) (idx : Nat) (slots : List SlotEntry)
    (hOk : checkActiveBoundsLoop tbl idx slots = .ok ()) :
    ∀ s ∈ slots, s.active = true →
      s.ActiveValid tbl.maxGdnSlots tbl.maxKvPages tbl.maxOutputSlots tbl.outputRingCap := by
  induction slots generalizing idx with
  | nil => intro s hs; cases hs
  | cons s rest ih =>
    unfold checkActiveBoundsLoop at hOk
    split at hOk; · contradiction
    rename_i hCond
    intro x hx hxAct
    cases hx with
    | head =>
      apply (checkActiveValid_iff _ _ _ _ _).mp
      cases hv : s.checkActiveValid tbl.maxGdnSlots tbl.maxKvPages tbl.maxOutputSlots tbl.outputRingCap
      · exfalso; apply hCond; simp [hxAct, hv]
      · rfl
    | tail _ hIn => exact ih (idx + 1) hOk x hIn hxAct

private def checkSlotAgainstRest (i : Nat) (s : SlotEntry) : Nat → List SlotEntry → Except MultiReqCheckError Unit
  | _, [] => .ok ()
  | j, t :: rest =>
      if s.active && t.active && !checkSlotsDisjoint s t then
        .error (.slotAliasingConflict i j)
      else
        checkSlotAgainstRest i s (j + 1) rest

private theorem checkSlotAgainstRest_sound (i j : Nat) (s : SlotEntry) (rest : List SlotEntry)
    (hOk : checkSlotAgainstRest i s j rest = .ok ()) :
    s.active = true → ∀ t ∈ rest, t.active = true → SlotsDisjoint s t := by
  induction rest generalizing j with
  | nil => intro _ _ ht; cases ht
  | cons t tl ih =>
    unfold checkSlotAgainstRest at hOk
    split at hOk; · contradiction
    rename_i hCond
    intro hsAct x hx hxAct
    cases hx with
    | head =>
      apply (checkSlotsDisjoint_iff s t).mp
      cases hc : checkSlotsDisjoint s t
      · exfalso; apply hCond; simp [hsAct, hxAct, hc]
      · rfl
    | tail _ hIn => exact ih (j + 1) hOk hsAct x hIn hxAct

private def checkPairwiseLoop : Nat → List SlotEntry → Except MultiReqCheckError Unit
  | _, [] => .ok ()
  | i, s :: rest =>
      match checkSlotAgainstRest i s (i + 1) rest with
      | .error e => .error e
      | .ok () => checkPairwiseLoop (i + 1) rest

private theorem checkPairwiseLoop_sound (i : Nat) (slots : List SlotEntry)
    (hOk : checkPairwiseLoop i slots = .ok ()) :
    ActivePairwiseDisjoint slots := by
  induction slots generalizing i with
  | nil => exact .nil
  | cons s rest ih =>
    unfold checkPairwiseLoop at hOk
    cases hHd : checkSlotAgainstRest i s (i + 1) rest with
    | error e => rw [hHd] at hOk; contradiction
    | ok u =>
      rw [hHd] at hOk
      exact .cons (checkSlotAgainstRest_sound i (i + 1) s rest hHd) (ih (i + 1) hOk)

private def checkMultiReqTableHeader (tbl : BatchSlotTable) : Except MultiReqCheckError Unit :=
  if tbl.capacity == 0 || tbl.capacity > kMultiReqMaxSlots then
    .error (.invalidCapacity tbl.capacity kMultiReqMaxSlots)
  else if tbl.outputRingCap == 0 then
    .error .zeroOutputRingCap
  else if tbl.slots.length != tbl.capacity then
    .error (.slotsLengthMismatch tbl.slots.length tbl.capacity)
  else if tbl.activeMask != maskOfSlots tbl.slots then
    .error (.activeMaskMismatch tbl.activeMask (maskOfSlots tbl.slots))
  else if ¬ tbl.StorageValid then
    .error .invalidStorage
  else
    .ok ()

private def checkMultiReqDispatchHeader (spec : MultiReqPlanSpec) : Except MultiReqCheckError Unit :=
  if !(0 < spec.mcuWgps && spec.mcuWgps < spec.totalWgps && 0 < spec.maxCoopPerWgp) then
    .error (.invalidPartition spec.mcuWgps spec.totalWgps spec.maxCoopPerWgp)
  else if spec.maxBatchRows == 0 || spec.maxBatchRows > kMaxBatchRows then
    .error (.invalidMaxBatchRows spec.maxBatchRows kMaxBatchRows)
  else if totalActiveRows spec.table.slots == 0 then
    .error .zeroActiveRows
  else if totalActiveRows spec.table.slots > spec.maxBatchRows then
    .error (.totalRowsExceedsLimit (totalActiveRows spec.table.slots) spec.maxBatchRows)
  else if spec.workerWgpsUsed > spec.partition.workerWgps then
    .error (.workerWgpsExceedsPartition spec.workerWgpsUsed spec.partition.workerWgps)
  else if spec.workerCusUsed > spec.partition.workerCus then
    .error (.workerCusExceedsPartition spec.workerCusUsed spec.partition.workerCus)
  else if spec.workerGridBlocks == 0 then
    .error .zeroWorkerGridBlocks
  else if spec.coopLaunch && spec.workerGridBlocks > spec.partition.workerCoopCap then
    .error (.coopGridExceedsWorkerCap spec.workerGridBlocks spec.partition.workerCoopCap)
  else if ¬ spec.WorkersValid then
    .error .invalidWorkers
  else
    .ok ()

/-- 複数リクエストバッチ計画の実行可能検証器。 -/
def checkMultiReqPlan (spec : MultiReqPlanSpec) : Except MultiReqCheckError Unit :=
  match checkMultiReqTableHeader spec.table with
  | .error e => .error e
  | .ok () =>
    match checkMultiReqDispatchHeader spec with
    | .error e => .error e
    | .ok () =>
      match checkActiveBoundsLoop spec.table 0 spec.table.slots with
      | .error e => .error e
      | .ok () => checkPairwiseLoop 0 spec.table.slots

/-- 定理 6.3（`checkMultiReqPlan` の健全性定理）:
`checkMultiReqPlan spec = .ok ()` が成立すれば、必ず `MultiReqPlanSafe spec`
（スロット非干渉・マスク整合・総行数上限・R9700 Worker CU/WGP/Coop 上限）が成り立つ。 -/
theorem checkMultiReqPlan_sound (spec : MultiReqPlanSpec)
    (hOk : checkMultiReqPlan spec = .ok ()) :
    MultiReqPlanSafe spec := by
  unfold checkMultiReqPlan at hOk
  cases hTbl : checkMultiReqTableHeader spec.table with
  | error e => rw [hTbl] at hOk; contradiction
  | ok u =>
    rw [hTbl] at hOk
    cases hDisp : checkMultiReqDispatchHeader spec with
    | error e => rw [hDisp] at hOk; contradiction
    | ok u =>
      rw [hDisp] at hOk
      cases hBounds : checkActiveBoundsLoop spec.table 0 spec.table.slots with
      | error e => rw [hBounds] at hOk; contradiction
      | ok u =>
        rw [hBounds] at hOk
        unfold checkMultiReqTableHeader at hTbl
        split at hTbl; · contradiction
        split at hTbl; · contradiction
        split at hTbl; · contradiction
        split at hTbl; · contradiction
        split at hTbl; · contradiction
        rename_i hCap hOutCap hLen hMask hStorage
        unfold checkMultiReqDispatchHeader at hDisp
        split at hDisp; · contradiction
        split at hDisp; · contradiction
        split at hDisp; · contradiction
        split at hDisp; · contradiction
        split at hDisp; · contradiction
        split at hDisp; · contradiction
        split at hDisp; · contradiction
        split at hDisp; · contradiction
        split at hDisp; · contradiction
        rename_i hPart hMaxRows hZeroRows hTotRows hWgp hCu hGrid hCoop hWorkers
        have hCapOk : 1 ≤ spec.table.capacity ∧ spec.table.capacity ≤ kMultiReqMaxSlots := by
          simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hCap; omega
        have hOutOk : 0 < spec.table.outputRingCap := by
          simp only [beq_iff_eq] at hOutCap; omega
        have hLenOk : spec.table.slots.length = spec.table.capacity := by
          simp only [bne_iff_ne, ne_eq] at hLen; omega
        have hMaskOk : spec.table.activeMask = maskOfSlots spec.table.slots := by
          simp only [bne_iff_ne, ne_eq] at hMask; omega
        have hPartOk : spec.partition.Valid := by
          simp only [Bool.not_eq_true', Bool.and_eq_false_iff, decide_eq_false_iff_not] at hPart
          unfold PartitionConfig.Valid MultiReqPlanSpec.partition
          dsimp only
          omega
        have hMaxRowsOk : 1 ≤ spec.maxBatchRows ∧ spec.maxBatchRows ≤ kMaxBatchRows := by
          simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hMaxRows; omega
        have hZeroRowsOk : 0 < totalActiveRows spec.table.slots := by
          simp only [beq_iff_eq] at hZeroRows; omega
        have hTotRowsOk : totalActiveRows spec.table.slots ≤ spec.maxBatchRows := by omega
        have hGridPos : 0 < spec.workerGridBlocks := by
          simp only [beq_iff_eq] at hGrid; omega
        have hCoopOk : spec.coopLaunch = true → CoopLaunchSafe spec.partition spec.workerGridBlocks := by
          intro hEn
          refine ⟨hPartOk, hGridPos, ?_⟩
          by_cases hGt : spec.workerGridBlocks > spec.partition.workerCoopCap
          · exfalso; apply hCoop; simp [hEn, hGt]
          · omega
        exact
          { storageValid := Classical.byContradiction hStorage
            workersValid := Classical.byContradiction hWorkers
            tableWellFormed :=
              { capRange := hCapOk
                outputCapPos := hOutOk
                lenEqCap := hLenOk
                maskConsistent := hMaskOk
                activeBounds := checkActiveBoundsLoop_sound spec.table 0 spec.table.slots hBounds
                pairwiseDisjoint := checkPairwiseLoop_sound 0 spec.table.slots hOk }
            maxBatchRowsValid := hMaxRowsOk
            totalRowsPos := hZeroRowsOk
            totalRowsBounded := ⟨hTotRowsOk, by omega⟩
            partitionValid := hPartOk
            workerWgpsBounded := by omega
            workerCusBounded := by omega
            gridBlocksPos := hGridPos
            coopSafe := hCoopOk }

theorem multireq_r9700_limits (spec : MultiReqPlanSpec) (h : checkMultiReqPlan spec = .ok ()) :
    spec.workerWgpsUsed ≤ 31 ∧ spec.workerCusUsed ≤ 62 ∧
    (spec.coopLaunch = true → spec.workerGridBlocks ≤ 124) := by
  have safe := checkMultiReqPlan_sound spec h
  obtain ⟨ht, hm, _, hcu, _, hc⟩ := safe.workersValid
  have hw := safe.workerWgpsBounded
  have hp := safe.partitionValid.1
  simp only [MultiReqPlanSpec.partition, PartitionConfig.workerWgps, kR9700TotalWgps,
    kR9700DefaultMaxCoopPerWgp, kGpuMcuCusPerWgp] at ht hm hcu hw hp
  have hw31 : spec.workerWgpsUsed ≤ 31 := by omega
  exact ⟨hw31, by omega, fun en => Nat.le_trans (hc en) (Nat.mul_le_mul hw31 hm)⟩

set_option maxRecDepth 2048 in
theorem multireq_release_reuse_witness :
    ∃ tbl mid final entry, BatchSlotTable.WellFormed tbl ∧ releaseEos tbl 0 = .ok mid ∧
      insertNewRequest mid 0 entry = .ok final ∧ activeCount final.slots = 2 := by
  let a : SlotEntry := ⟨true, 100, 0, 10, [10], 0, 0, 1⟩
  let b : SlotEntry := ⟨true, 101, 1, 20, [20], 1, 0, 1⟩
  let t : BatchSlotTable := ⟨2, 256, 16, 1024, 16, 3, [a,b]⟩
  let spec : MultiReqPlanSpec := ⟨t, 64, 32, 1, 4, 31, 62, 124, true⟩
  let c := { a with seqId := 102 }
  exact ⟨t, { t with activeMask := 2, slots := [emptyFreeSlot,b] },
    { t with slots := [c,b] }, c, (checkMultiReqPlan_sound spec rfl).tableWellFormed,
    rfl, rfl, rfl⟩

/-- 定理 6.4（R9700 `c=4` 正常バッチ受理およびスロット衝突の拒否証明） -/
theorem multireq_r9700_c4_accept_and_rejects :
    (checkMultiReqPlan
      { table :=
          { capacity := 4, outputRingCap := 256, maxGdnSlots := 16, maxKvPages := 1024,
            maxOutputSlots := 16, activeMask := 15,
            slots :=
              [ ⟨true, 100, 0, 10, [10, 11], 0, 0, 4⟩
              , ⟨true, 101, 1, 20, [20, 21], 1, 0, 4⟩
              , ⟨true, 102, 2, 30, [30, 31], 2, 0, 4⟩
              , ⟨true, 103, 3, 40, [40, 41], 3, 0, 4⟩ ] }
        maxBatchRows := 64, totalWgps := 32, mcuWgps := 1, maxCoopPerWgp := 4,
        workerWgpsUsed := 31, workerCusUsed := 62, workerGridBlocks := 124,
        coopLaunch := true } = .ok ()) ∧
    (∃ e, checkMultiReqPlan
      { table :=
          { capacity := 2, outputRingCap := 256, maxGdnSlots := 16, maxKvPages := 1024,
            maxOutputSlots := 16, activeMask := 3,
            slots :=
              [ ⟨true, 100, 0, 10, [10, 11], 0, 0, 1⟩
              , ⟨true, 101, 0, 20, [20, 21], 1, 0, 1⟩ ] }
        maxBatchRows := 64, totalWgps := 32, mcuWgps := 1, maxCoopPerWgp := 4,
        workerWgpsUsed := 31, workerCusUsed := 62, workerGridBlocks := 124,
        coopLaunch := true } = .error e) :=
  ⟨rfl, ⟨.slotAliasingConflict 0 1, rfl⟩⟩

set_option maxRecDepth 4096 in
/-- 定理 6.5（R9700 `c=16` 同時バッチ受理証明） -/
theorem multireq_r9700_c16_accept :
    checkMultiReqPlan
      { table :=
          { capacity := 16, outputRingCap := 256, maxGdnSlots := 16, maxKvPages := 1024,
            maxOutputSlots := 16, activeMask := 65535,
            slots :=
              [ ⟨true, 100,  0,  10, [ 10],  0, 0, 1⟩
              , ⟨true, 101,  1,  20, [ 20],  1, 0, 1⟩
              , ⟨true, 102,  2,  30, [ 30],  2, 0, 1⟩
              , ⟨true, 103,  3,  40, [ 40],  3, 0, 1⟩
              , ⟨true, 104,  4,  50, [ 50],  4, 0, 1⟩
              , ⟨true, 105,  5,  60, [ 60],  5, 0, 1⟩
              , ⟨true, 106,  6,  70, [ 70],  6, 0, 1⟩
              , ⟨true, 107,  7,  80, [ 80],  7, 0, 1⟩
              , ⟨true, 108,  8,  90, [ 90],  8, 0, 1⟩
              , ⟨true, 109,  9, 100, [100],  9, 0, 1⟩
              , ⟨true, 110, 10, 110, [110], 10, 0, 1⟩
              , ⟨true, 111, 11, 120, [120], 11, 0, 1⟩
              , ⟨true, 112, 12, 130, [130], 12, 0, 1⟩
              , ⟨true, 113, 13, 140, [140], 13, 0, 1⟩
              , ⟨true, 114, 14, 150, [150], 14, 0, 1⟩
              , ⟨true, 115, 15, 160, [160], 15, 0, 1⟩ ] }
        maxBatchRows := 64, totalWgps := 32, mcuWgps := 1, maxCoopPerWgp := 4,
        workerWgpsUsed := 31, workerCusUsed := 62, workerGridBlocks := 124,
        coopLaunch := true } = .ok () :=
  rfl

end ShelfMcu.MultiReqSlotSafety
