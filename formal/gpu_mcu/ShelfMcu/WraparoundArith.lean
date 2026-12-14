/-!
# ShelfMcu.WraparoundArith

32-bit 外部完了番号および 64-bit `chain_counter` の周回（wraparound）算術の厳密機械証明。
すべて Lean 4 コアカーネル上の算術・ビットベクトル証明（`omega` / `decide`）で完結し、
`native_decide`・外部 SAT リフレクタ公理 (`_native.*` / `Lean.ofReduceBool`) を一切導入しない。

対応する実コード:
- `include/shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h:37-39` (`mcu_chain_pending`)
- `src/shelf/runtime/gpu_mcu/execution/detail/micro_fsm_run_once.h` (32-bit 外部完了番号の等値判定)
-/

namespace ShelfMcu.WraparoundArith

/-! ## 1. 32-bit 外部完了番号の周回（A-376 Med #7） -/

/-- `UInt32` における 1 ステップ進捗判定（旧バグ実装: 大小比較 `<`）。 -/
def epoch32LtCheck (consumed requested : UInt32) : Bool :=
  decide (consumed < requested)

/-- `UInt32` における正当な進捗判定（修正後実装: 等値／非等値比較 `!=` / `==`）。 -/
def epoch32HasPending (consumed requested : UInt32) : Bool :=
  consumed != requested

/-- 定理 2.1（A-376 Med #7 反例）:
32-bit 外部完了番号が `0xFFFF_FFFF → 0` へ周回するとき、
大小比較 `<` (`consumed < requested`) は `0xFFFF_FFFF < 0 = false` となって破綻し、
完了済み／未完了を誤判定する。一方 `!=` (`==`) は正しく未処理あり (`true`) を返す。 -/
theorem epoch32_lt_fails_at_wraparound :
    let consumed : UInt32 := 0xFFFFFFFF
    let requested : UInt32 := consumed + 1
    requested = 0 ∧
    epoch32LtCheck consumed requested = false ∧
    epoch32HasPending consumed requested = true := by
  decide

/-- 定理 2.2（32-bit 等値比較の周回正当性）:
任意の 32-bit 完了番号 `c : UInt32` について、1 ステップ進めた要求 `r = c + 1`（`0xFFFF_FFFF → 0` の周回を含む）は
常に `c ≠ r`（`epoch32HasPending c r = true`）であり、さらに `c` を 1 進めると `c + 1 = r`（`epoch32HasPending (c + 1) r = false`）
となって正確に完了と一致する。 -/
theorem epoch32_eq_wrap_safe (c : UInt32) :
    epoch32HasPending c (c + 1) = true ∧
    epoch32HasPending (c + 1) (c + 1) = false := by
  constructor
  · unfold epoch32HasPending
    have hne : c ≠ c + 1 := by
      intro h
      have hNat := congrArg UInt32.toNat h
      rw [UInt32.toNat_add] at hNat
      have h1 : (1 : UInt32).toNat = 1 := rfl
      rw [h1] at hNat
      have hc : c.toNat < 2 ^ 32 := c.toBitVec.isLt
      omega
    simp [hne]
  · simp [epoch32HasPending]

private theorem u32_toNat_ofNat (k : Nat) : (UInt32.ofNat k).toNat = k % 2 ^ 32 := by
  change (BitVec.ofNat 32 k).toNat = k % 2 ^ 32
  exact BitVec.toNat_ofNat k 32

private theorem u64_toNat_ofNat (k : Nat) : (UInt64.ofNat k).toNat = k % 2 ^ 64 := by
  change (BitVec.ofNat 64 k).toNat = k % 2 ^ 64
  exact BitVec.toNat_ofNat k 64

/-- 定理 2.2b（一般ステップ数 `1 ≤ k < 2^32` での 32-bit 等値比較の正当性）:
`k` 回の未処理要求（`1 ≤ k < 2^32`）がある場合、周回を跨いでも `c != c + k` が必ず `true` になる。 -/
theorem epoch32_ne_for_nonzero_delta (c : UInt32) (k : Nat) (hPos : 0 < k) (hLt : k < 2 ^ 32) :
    epoch32HasPending c (c + UInt32.ofNat k) = true := by
  unfold epoch32HasPending
  have hne : c ≠ c + UInt32.ofNat k := by
    intro h
    have hNat := congrArg UInt32.toNat h
    rw [UInt32.toNat_add, u32_toNat_ofNat] at hNat
    have hc : c.toNat < 2 ^ 32 := c.toBitVec.isLt
    omega
  simp [hne]

/-! ## 2. 64-bit `chain_counter` の半周未満差比較（`mcu_chain_pending`） -/

/-- `include/shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h:37-39`:
`bool mcu_chain_pending(uint64_t completed, uint64_t target) { return (completed - target) >> 63u; }`
を `UInt64` 上でそのまま形式化したもの。 -/
def mcuChainPendingU64 (completed target : UInt64) : Bool :=
  ((completed - target) >>> 63) == 1

/-- `BitVec 64` 版の同一定義。 -/
def mcuChainPendingBV (completed target : BitVec 64) : Bool :=
  ((completed - target) >>> 63) == 1#64

/-- `UInt64` での到達判定 `(done - target) < 2^63`（`mcuChainPendingU64 = false` と双対）。 -/
def mcuChainReachedU64 (completed target : UInt64) : Bool :=
  decide ((completed - target) < (0x8000000000000000 : UInt64))

private theorem u64_sub_toNat (a b : UInt64) :
    (a - b).toNat = (a.toNat + 2 ^ 64 - b.toNat) % 2 ^ 64 := by
  have ha : a.toBitVec.toNat < 2 ^ 64 := a.toBitVec.isLt
  have hb : b.toBitVec.toNat < 2 ^ 64 := b.toBitVec.isLt
  change (a.toBitVec - b.toBitVec).toNat = (a.toBitVec.toNat + 2 ^ 64 - b.toBitVec.toNat) % 2 ^ 64
  rw [BitVec.toNat_sub]
  omega

private theorem u64_shr63_toNat (x : UInt64) :
    (x >>> (63 : UInt64)).toNat = x.toNat / 2 ^ 63 := by
  rw [UInt64.toNat_shiftRight]
  simp only [Nat.shiftRight_eq_div_pow]
  rfl

/-- 定理 2.3（`mcu_chain_pending` と半周比較 `< 2^63` の完全等価性）:
任意の `completed, target : UInt64` に対し、
`mcuChainPendingU64 completed target = false` であることと
`mcuChainReachedU64 completed target = true`（すなわち `(completed - target) < 2^63`）であることは完全に同値である。 -/
theorem mcuChainPending_eq_not_reached (completed target : UInt64) :
    mcuChainPendingU64 completed target = !(mcuChainReachedU64 completed target) := by
  unfold mcuChainPendingU64 mcuChainReachedU64
  have hd : (completed - target).toNat < 2 ^ 64 := (completed - target).toBitVec.isLt
  have hshr : ((completed - target) >>> (63 : UInt64)).toNat =
      (completed - target).toNat / 2 ^ 63 := u64_shr63_toNat (completed - target)
  have hlt : ((completed - target) < (0x8000000000000000 : UInt64)) ↔
      (completed - target).toNat < 2 ^ 63 := by
    change (completed - target).toBitVec.toNat < (0x8000000000000000 : UInt64).toBitVec.toNat ↔ _
    rfl
  by_cases h : (completed - target).toNat < 2 ^ 63
  · have hltTrue : decide ((completed - target) < (0x8000000000000000 : UInt64)) = true :=
      decide_eq_true (hlt.mpr h)
    have hDiv : ((completed - target) >>> (63 : UInt64)).toNat = 0 := by omega
    have hNe1 : ((completed - target) >>> (63 : UInt64)) ≠ (1 : UInt64) := by
      intro heq
      have := congrArg UInt64.toNat heq
      simp only [hDiv] at this
      exact absurd this (by decide)
    simp [hltTrue, hNe1]
  · have hltFalse : decide ((completed - target) < (0x8000000000000000 : UInt64)) = false :=
      decide_eq_false (fun hc => h (hlt.mp hc))
    have hDiv : ((completed - target) >>> (63 : UInt64)).toNat = 1 := by omega
    have hEq1 : ((completed - target) >>> (63 : UInt64)) = (1 : UInt64) := by
      apply UInt64.eq_of_toBitVec_eq
      apply BitVec.eq_of_toNat_eq
      exact hDiv
    simp [hltFalse, hEq1]

/-- 定理 2.4（64-bit `chain_counter` の周回跨ぎ到達判定の正当性 — 未到達側）:
基準 `base : UInt64` から総加算数 `total < 2^63` を設定した目標 `target = base + total` に対し、
進捗 `step < total` の間は `UINT64_MAX → 0` の周回を跨いでも必ず `mcuChainPendingU64 (base + step) target = true`
（すなわち未到達: `mcuChainReachedU64 = false`）となる。 -/
theorem chain64_pending_before_target (base : UInt64) (step total : Nat)
    (hStepLt : step < total) (hTotalLt : total < 2 ^ 63) :
    mcuChainPendingU64 (base + UInt64.ofNat step) (base + UInt64.ofNat total) = true ∧
    mcuChainReachedU64 (base + UInt64.ofNat step) (base + UInt64.ofNat total) = false := by
  have hStepU64 : step < 2 ^ 64 := by omega
  have hTotalU64 : total < 2 ^ 64 := by omega
  have hDiff : ((base + UInt64.ofNat step) - (base + UInt64.ofNat total)).toNat =
      2 ^ 64 - (total - step) := by
    rw [u64_sub_toNat, UInt64.toNat_add, UInt64.toNat_add,
        u64_toNat_ofNat, u64_toNat_ofNat]
    have hb : base.toNat < 2 ^ 64 := base.toBitVec.isLt
    omega
  have hNotReached : mcuChainReachedU64 (base + UInt64.ofNat step) (base + UInt64.ofNat total) = false := by
    unfold mcuChainReachedU64
    refine decide_eq_false ?_
    change ¬ (((base + UInt64.ofNat step) - (base + UInt64.ofNat total)).toNat < 2 ^ 63)
    omega
  have hPend : mcuChainPendingU64 (base + UInt64.ofNat step) (base + UInt64.ofNat total) = true := by
    rw [mcuChainPending_eq_not_reached, hNotReached]
    rfl
  exact ⟨hPend, hNotReached⟩

/-- 定理 2.5（64-bit `chain_counter` の周回跨ぎ到達判定の正当性 — 到達後側）:
基準 `base : UInt64`、目標 `target = base + total` に対し、
完了数 `done = base + step` が `total ≤ step` かつ超過分 `step - total < 2^63` を満たすとき、
`UINT64_MAX → 0` の周回を跨いでも必ず `mcuChainReachedU64 done target = true`
かつ `mcuChainPendingU64 done target = false`（到達済み）と正しく判定される。 -/
theorem chain64_reached_at_or_after_target (base : UInt64) (step total : Nat)
    (hGe : total ≤ step) (hExcessLt : step - total < 2 ^ 63)
    (hStepLt : step < 2 ^ 64) :
    mcuChainReachedU64 (base + UInt64.ofNat step) (base + UInt64.ofNat total) = true ∧
    mcuChainPendingU64 (base + UInt64.ofNat step) (base + UInt64.ofNat total) = false := by
  have hTotalU64 : total < 2 ^ 64 := by omega
  have hDiff : ((base + UInt64.ofNat step) - (base + UInt64.ofNat total)).toNat =
      step - total := by
    rw [u64_sub_toNat, UInt64.toNat_add, UInt64.toNat_add,
        u64_toNat_ofNat, u64_toNat_ofNat]
    have hb : base.toNat < 2 ^ 64 := base.toBitVec.isLt
    omega
  have hReached : mcuChainReachedU64 (base + UInt64.ofNat step) (base + UInt64.ofNat total) = true := by
    unfold mcuChainReachedU64
    refine decide_eq_true ?_
    change ((base + UInt64.ofNat step) - (base + UInt64.ofNat total)).toNat < 2 ^ 63
    omega
  have hPend : mcuChainPendingU64 (base + UInt64.ofNat step) (base + UInt64.ofNat total) = false := by
    rw [mcuChainPending_eq_not_reached, hReached]
    rfl
  exact ⟨hReached, hPend⟩

/-- 定理 2.6（`UINT64_MAX → 0` 境界の具体検証：`test_gpu_mcu_chain_contract.cpp` との完全一致） -/
theorem chain64_wrap_boundary_concrete :
    mcuChainPendingU64 0xFFFFFFFFFFFFFFFF 0 = true ∧
    mcuChainPendingU64 0 0xFFFFFFFFFFFFFFFF = false ∧
    mcuChainPendingU64 42 42 = false ∧
    mcuChainReachedU64 0 0xFFFFFFFFFFFFFFFF = true := by
  decide

/-- 定理 2.7（`BitVec 64` における `mcuChainPendingBV` と `UInt64` 実装の一致）。 -/
theorem mcuChainPendingBV_iff_ge_half (c t : BitVec 64) :
    mcuChainPendingBV c t = true ↔ 2 ^ 63 ≤ (c - t).toNat := by
  unfold mcuChainPendingBV
  have hd : (c - t).toNat < 2 ^ 64 := (c - t).isLt
  have hshr : ((c - t) >>> 63).toNat = (c - t).toNat / 2 ^ 63 := by
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  constructor
  · intro h
    have heq : ((c - t) >>> 63) = 1#64 := eq_of_beq h
    have hNat := congrArg BitVec.toNat heq
    rw [hshr] at hNat
    change (c - t).toNat / 2 ^ 63 = 1 at hNat
    omega
  · intro hGe
    have hDiv : ((c - t) >>> 63).toNat = 1 := by omega
    have heq : ((c - t) >>> 63) = 1#64 := BitVec.eq_of_toNat_eq hDiv
    simp [heq]

end ShelfMcu.WraparoundArith
