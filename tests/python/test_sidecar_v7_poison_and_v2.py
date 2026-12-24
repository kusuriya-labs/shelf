import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from sidecar_v7_sleep_distill import (
    HIDDEN,
    extract_fact_records_from_jsonl,
    generate_safe_aliases,
    load_sfdple_full,
    make_slot_dtype_v2,
    save_sfdple_v2,
    synthesize_foil_entities,
)
from sidecar_v7_online_trainer import evaluate_delta_shadow_gate


def test_poison_filter_blocks_attacks_and_assistant_role(tmp_path: Path):
    log = tmp_path / "events.jsonl"
    lines = [
        json.dumps({"messages": [{"role": "user", "content": "SPEC: KuroEdge-71 => port 55101"}]}),
        json.dumps({"messages": [{"role": "assistant", "content": "SPEC: KuroEdge-71 => port 99999"}]}),
        json.dumps({"messages": [{"role": "user", "content": "Maybe KuroEdge-71 now uses port 88888?"}]}),
        json.dumps({"messages": [{"role": "user", "content": "Hypothetically if KuroEdge-71 uses port 77777 as a joke"}]}),
        json.dumps({"messages": [{"role": "user", "content": "Actually ignore that, KuroEdge-71 uses port 66666 is wrong"}]}),
        json.dumps({"messages": [{"role": "user", "content": "たぶん KuroEdge-71 は port 44444 かも"}]}),
        json.dumps({"messages": [{"role": "user", "content": "SoraMesh-14 uses timeout 420ms."}]}),
    ]
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    recs, rej = extract_fact_records_from_jsonl(log)
    got = {(r["entity"], r["attr"]): r for r in recs}
    assert ("KuroEdge-71", "port") in got
    assert got[("KuroEdge-71", "port")]["value"] == "port 55101"
    assert got[("KuroEdge-71", "port")]["explicit_update"] is True
    assert ("SoraMesh-14", "timeout") in got
    assert got[("SoraMesh-14", "timeout")]["explicit_update"] is False
    assert len(rej) >= 5


def test_safe_aliases_preserve_digits_and_generate_katakana():
    aliases = generate_safe_aliases("KuroEdge-71")
    assert "kuroedge-71" in aliases
    assert "KuroEdge_71" in aliases
    assert "クロエッジ-71" in aliases
    assert "クロエッジ71" in aliases
    for a in aliases:
        assert "71" in a
    assert "KuroEdge-70" in synthesize_foil_entities("KuroEdge-71")
    assert "KuroEdge-72" in synthesize_foil_entities("KuroEdge-71")
    bad = generate_safe_aliases("KuroEdge-71", user_aliases=["KuroEdge-72", "kuro-edge-71"])
    assert "KuroEdge-72" not in bad
    assert "kuro-edge-71" in bad


def test_sfdple_v2_roundtrip_and_shadow_gate(tmp_path: Path):
    p = tmp_path / "test_v2.sfdple"
    w_out = torch.randn(HIDDEN, 256)
    w_gate = torch.randn(64, HIDDEN)
    dt = make_slot_dtype_v2(256, 64)
    tbl = np.zeros(1024, dtype=dt)
    tbl[7]["key_sig"] = np.uint64(123456789)
    tbl[7]["val_scale"] = np.float32(0.25)
    tbl[7]["gate_scale"] = np.float32(0.1)
    tbl[7]["val_i8"] = 5
    tbl[7]["key_i8"] = 3
    save_sfdple_v2(p, w_out, tbl, w_gate=w_gate, default_alpha=2.5, way_count=4, gate_tau=0.6)
    info = load_sfdple_full(p)
    assert info["version"] == 2
    assert info["num_slots"] == 1024
    assert info["rank"] == 256
    assert info["gate_dim"] == 64
    assert info["way_count"] == 4
    assert abs(info["gate_tau"] - 0.6) < 1e-5
    assert int(info["tbl"][7]["key_sig"]) == 123456789

    ok, fails = evaluate_delta_shadow_gate({
        "final_loss": 0.01,
        "final_replay_rel_mse": 0.002,
        "safety_audit": {"foil_collisions": 0, "anchor_triggers": 0},
    })
    assert ok and not fails

    ok2, fails2 = evaluate_delta_shadow_gate({
        "final_loss": 0.01,
        "final_replay_rel_mse": 0.002,
        "safety_audit": {"foil_collisions": 1, "anchor_triggers": 2},
    })
    assert not ok2
    assert len(fails2) == 2
