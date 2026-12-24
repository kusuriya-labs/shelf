import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from sidecar_v7_sleep_consolidate import (
    HIDDEN,
    build_ivf_clusters,
    evaluate_l2_consolidation_gate,
    extract_salient_concepts,
    load_sfl2m,
    save_sfl2m,
)


def test_salient_concept_extraction_filters_poison_and_low_salience(tmp_path: Path):
    ev = tmp_path / "events.jsonl"
    lines = [
        json.dumps({"concept_id": "spill_rule", "answer": "policy ZERO_SPILL", "paraphrases": ["What about spills?"], "salience": 0.9, "ts": 100.0}),
        json.dumps({"concept_id": "spill_rule", "answer": "policy ZERO_SPILL_V2", "paraphrases": ["Updated spill policy?"], "salience": 0.9, "ts": 200.0}),
        json.dumps({"concept_id": "chatter", "answer": "hello", "paraphrases": ["hi"], "salience": 0.1, "ts": 150.0}),
        json.dumps({"messages": [{"role": "assistant", "content": "RULE: fake_rule => policy BAD"}]}),
        json.dumps({"messages": [{"role": "user", "content": "Maybe RULE: rumor_rule => policy MAYBE?"}]}),
    ]
    ev.write_text("\n".join(lines) + "\n", encoding="utf-8")
    concepts, rej = extract_salient_concepts(ev, {})
    assert list(concepts.keys()) == ["spill_rule"]
    assert concepts["spill_rule"]["answer"] == "policy ZERO_SPILL_V2"
    assert len(rej) == 3


def test_sfl2m_roundtrip_ivf_and_gate(tmp_path: Path):
    rng = np.random.default_rng(7)
    keys = rng.standard_normal((16, 128)).astype(np.float32)
    cents, offs, order = build_ivf_clusters(keys, num_clusters=4)
    assert cents.shape == (4, 128)
    assert offs[0] == 0 and offs[-1] == 16
    p = tmp_path / "l2.sfl2m"
    wq = torch.randn(128, HIDDEN)
    wo = torch.randn(HIDDEN, 128)
    nst = np.full(16, 3, dtype=np.uint32)
    stk = np.ones((16, 8), dtype=np.int32) * 55
    vals = rng.standard_normal((16, 8, 128)).astype(np.float32)
    save_sfl2m(p, wq, wo, cents, offs, keys[order], nst, stk, vals, default_alpha=2.5, tau_sim=0.72, tau_margin=0.18)
    ld = load_sfl2m(p)
    assert ld["num_entries"] == 16
    assert ld["num_clusters"] == 4
    assert ld["query_dim"] == 128
    assert ld["rank"] == 128
    assert abs(ld["tau_sim"] - 0.72) < 1e-5

    ok, fails = evaluate_l2_consolidation_gate({
        "val_concept_recall": 0.94,
        "foil_false_fire_rate": 0.0,
        "anchor_false_fire_rate": 0.0,
        "long_corpus_kld": 0.0001,
        "readout_loss": 0.002,
    })
    assert ok and not fails

    ok2, fails2 = evaluate_l2_consolidation_gate({
        "val_concept_recall": 0.50,
        "foil_false_fire_rate": 0.15,
        "anchor_false_fire_rate": 0.10,
        "long_corpus_kld": 0.02,
        "readout_loss": 0.25,
    })
    assert not ok2 and len(fails2) == 5
