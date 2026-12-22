import Lean
import ShelfMcu.Constants
import ShelfMcu.AqlRingSafety
import ShelfMcu.WraparoundArith
import ShelfMcu.CuPartitionCoop
import ShelfMcu.P2pBarrierSafety
import ShelfMcu.MultiReqSlotSafety
import ShelfMcu.InWgpSamplingSafety
import ShelfMcu.PersistentFsmLifecycle
import ShelfMcu.PlanAndAbiChecker
import ShelfMcu.VerifiedControlPlane
import ShelfMcu.SyncIr
import ShelfMcu.MemScopeContract
import ShelfMcu.AqlProtocolSafety
import ShelfMcu.SlotReuseSafety
import ShelfMcu.P2pProtocolSafety
import ShelfMcu.ShutdownBridge
import ShelfMcu.Sha256
import ShelfMcu.Codegen

namespace ShelfMcu.AxiomAudit

open Lean Elab Command

def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

def auditAll : CommandElabM Unit := do
  let env ← getEnv
  let mut checked : Nat := 0
  let mut decls := env.constants.foldStage2 (fun ds _ d => ds.push d) (#[] : Array ConstantInfo)
  for mod in env.header.moduleNames, data in env.header.moduleData do
    unless (`ShelfMcu).isPrefixOf mod || mod == `Main do continue
    decls := decls ++ data.constants
  for decl in decls do
    if let .axiomInfo _ := decl then
      throwError "custom axiom: {decl.name}"
    let deps ← Lean.collectAxioms decl.name
    for ax in deps do
      unless allowedAxioms.contains ax do
        throwError "forbidden axiom {ax} in {decl.name}"
    if decl.isTheorem then checked := checked + 1
  if checked == 0 then throwError "no theorem declarations found"
  logInfo m!"ShelfMcu axiom audit: {checked} theorems (including generated and private) within {allowedAxioms}"

end ShelfMcu.AxiomAudit

run_cmd ShelfMcu.AxiomAudit.auditAll
