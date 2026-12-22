import ShelfMcu.SyncIr

/-!
# ShelfMcu.MemScopeContract

Actor ペア間の最小可視性スコープ規約と、C++/HIP 生成器における
Clang `__scoped_atomic_*` / HIP `__hip_atomic_*` マクロ体系の分離健全性を機械証明する。
`[A-832]` 型のスコープ定数混用（`__HIP_MEMORY_SCOPE_SYSTEM` (=5) の誤渡しによる `SCOPE_DEV` 降格）を
プロトコル検査層およびコード生成層の双方で構造的に排除する。
-/

namespace ShelfMcu.MemScopeContract

open ShelfMcu.SyncIr

/-- Clang `__scoped_atomic_*` 呼び出し生成ヘルパ。 -/
def emitScopedAtomicCall (fnName : String) (argsPrefix : String)
    (ord : MemOrder) (scope : MemScope) : String :=
  "__scoped_atomic_" ++ fnName ++ "(" ++ argsPrefix ++ ", " ++
    ord.toAtomicMacro ++ ", " ++ scope.toScopedMacro ++ ")"

/-- HIP `__hip_atomic_*` 呼び出し生成ヘルパ。 -/
def emitHipAtomicCall (fnName : String) (argsPrefix : String)
    (ord : MemOrder) (scope : MemScope) : String :=
  "__hip_atomic_" ++ fnName ++ "(" ++ argsPrefix ++ ", " ++
    ord.toAtomicMacro ++ ", " ++ scope.toHipMacro ++ ")"

/-- Clang `__scoped_atomic_thread_fence` 呼び出し生成ヘルパ。 -/
def emitScopedFenceCpp (ord : MemOrder) (scope : MemScope) : String :=
  "__scoped_atomic_thread_fence(" ++ ord.toAtomicMacro ++ ", " ++ scope.toScopedMacro ++ ")"

/-- 文字列プレフィックス判定（カーネル還元可能な純粋リスト比較）。 -/
def strHasPrefix (s pref : String) : Bool :=
  pref.toList.isPrefixOf s.toList

/-- 文字列サフィックス判定（カーネル還元可能な純粋リスト比較）。 -/
def strHasSuffix (s suf : String) : Bool :=
  suf.toList.reverse.isPrefixOf s.toList.reverse

/-- 任意アクターとの Peer GPU 越え通信は必ず `system` スコープを要求する。 -/
theorem minRequiredScope_peerGpu_left (dst : Actor) :
    minRequiredScope .peerGpu dst = .system := by
  cases dst <;> rfl

theorem minRequiredScope_peerGpu_right (src : Actor) :
    minRequiredScope src .peerGpu = .system := by
  cases src <;> rfl

/-- `checkScope` がシステム必須境界で弱いスコープを拒否する基本補題。 -/
theorem checkScope_system_rejects_non_system (src dst : Actor) (scope : MemScope)
    (hReq : minRequiredScope src dst = .system)
    (hNotSys : scope ≠ .system) :
    checkScope src dst scope = .error (.scopeTooWeak .system scope) := by
  unfold checkScope
  rw [hReq]
  cases scope with
  | workgroup => rfl
  | device => rfl
  | system => exact False.elim (hNotSys rfl)

/-- Peer GPU が関与する全同期命令は `scope = .system` 以外を必ず拒否する。 -/
theorem cross_gpu_requires_system_scope (s : ProtoState) (src dst : Actor)
    (scope : MemScope) (ord : MemOrder) (place : Place) (withAbort : Bool)
    (hPeer : src = .peerGpu ∨ dst = .peerGpu)
    (hNotSys : scope ≠ .system) :
    execStmt s (.fence src dst scope ord) = .error (.scopeTooWeak .system scope) ∧
    execStmt s (.atomicStore src dst scope ord place) = .error (.scopeTooWeak .system scope) ∧
    execStmt s (.atomicPollUntil src dst scope ord place withAbort) = .error (.scopeTooWeak .system scope) ∧
    execStmt s (.observeSlotFree src dst scope ord place) = .error (.scopeTooWeak .system scope) := by
  have hReq : minRequiredScope src dst = .system := by
    rcases hPeer with rfl | rfl
    · exact minRequiredScope_peerGpu_left dst
    · exact minRequiredScope_peerGpu_right src
  have hChk := checkScope_system_rejects_non_system src dst scope hReq hNotSys
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp [execStmt, hChk]

/-- MCU 制御 CTA と CP/Host 間の同期命令は `scope = .system` 以外を必ず拒否する。 -/
theorem mcu_cp_host_requires_system_scope (s : ProtoState) (src dst : Actor)
    (scope : MemScope) (ord : MemOrder) (widthBits : Nat)
    (hBoundary :
      (src = .mcuCtrl ∧ dst = .cp) ∨
      (src = .cp ∧ dst = .mcuCtrl) ∨
      (src = .mcuCtrl ∧ dst = .host) ∨
      (src = .host ∧ dst = .mcuCtrl))
    (hNotSys : scope ≠ .system) :
    execStmt s (.fence src dst scope ord) = .error (.scopeTooWeak .system scope) ∧
    execStmt s (.publishAqlDw0 src dst scope ord widthBits) = .error (.scopeTooWeak .system scope) ∧
    execStmt s (.storeWriteIdx src dst scope ord) = .error (.scopeTooWeak .system scope) ∧
    execStmt s (.ringDoorbell64 src dst scope ord) = .error (.scopeTooWeak .system scope) ∧
    execStmt s (.publishDone src dst scope ord) = .error (.scopeTooWeak .system scope) := by
  have hReq : minRequiredScope src dst = .system := by
    rcases hBoundary with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl
  have hChk := checkScope_system_rejects_non_system src dst scope hReq hNotSys
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp [execStmt, hChk]

/-- コード生成におけるスコープマクロ体系の分離健全性。
    `__scoped_atomic_*` は常に `__MEMORY_SCOPE_*` のみを使い、`__HIP_MEMORY_SCOPE_*` へは絶対に落ちない。
    同様に `__hip_atomic_*` は常に `__HIP_MEMORY_SCOPE_*` のみを使う。 -/
theorem codegen_scope_macro_sound (scope : MemScope) :
    (strHasPrefix scope.toScopedMacro "__MEMORY_SCOPE_" = true) ∧
    (strHasPrefix scope.toScopedMacro "__HIP_MEMORY_SCOPE_" = false) ∧
    (strHasPrefix scope.toHipMacro "__HIP_MEMORY_SCOPE_" = true) ∧
    (strHasPrefix scope.toHipMacro "__MEMORY_SCOPE_" = false) ∧
    (scope.toScopedMacro ≠ scope.toHipMacro) := by
  cases scope <;> decide

/-- 生成されるフェンス呼び出し文字列が常に `__MEMORY_SCOPE_*` で終端し、
    `__scoped_atomic_thread_fence(` で始まること。 -/
theorem emitScopedFenceCpp_uses_clang_scope (ord : MemOrder) (scope : MemScope) :
    (strHasSuffix (emitScopedFenceCpp ord scope) (scope.toScopedMacro ++ ")") = true) ∧
    (strHasPrefix (emitScopedFenceCpp ord scope) "__scoped_atomic_thread_fence(" = true) := by
  cases ord <;> cases scope <;> decide

/-- 反例拒否: P2P フェンスを `device` スコープへ降格したプログラムは必ず拒否される。 -/
theorem downgraded_p2p_fence_rejected (s : ProtoState) :
    execStmt s (.fence .worker .peerGpu .device .release) =
      .error (.scopeTooWeak .system .device) := rfl

/-- 反例拒否: AQL DW0 公開を `device` スコープへ降格した操作は必ず拒否される。 -/
theorem downgraded_aql_dw0_scope_rejected (s : ProtoState) :
    execStmt s (.publishAqlDw0 .mcuCtrl .cp .device .release 32) =
      .error (.scopeTooWeak .system .device) := rfl

/-- 反例拒否: 64-bit HW Doorbell 書込を `device` スコープへ降格した操作は必ず拒否される。 -/
theorem downgraded_doorbell_scope_rejected (s : ProtoState) :
    execStmt s (.ringDoorbell64 .mcuCtrl .cp .device .relaxed) =
      .error (.scopeTooWeak .system .device) := rfl

/-- 反例拒否: ホスト向け `done` 公開を `device` スコープへ降格した操作は必ず拒否される。 -/
theorem downgraded_host_done_scope_rejected (s : ProtoState) :
    execStmt s (.publishDone .mcuCtrl .host .device .release) =
      .error (.scopeTooWeak .system .device) := rfl

end ShelfMcu.MemScopeContract
