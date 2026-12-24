import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/apps/server"))
sys.path.insert(0, str(ROOT / "tools"))

import shelf_server
import sidecar_v7_online_trainer


def test_muse_sidecar_v7_defaults_auto_discover_and_opt_out(tmp_path: Path, monkeypatch):
    for env_key in (
        "SHELF_SIDECAR_V7_QSA",
        "SHELF_SIDECAR_V7_DELTA_PLE",
        "SHELF_SIDECAR_V7_SEMANTIC_L2",
        "SHELF_SIDECAR_V7_SLEEP_LORA",
        "SHELF_SIDECAR_V7_SHALLOW_PLE",
        "SHELF_SIDECAR_V7_TELEMETRY",
        "SHELF_SIDECAR_V7_ONLINE_TRAIN",
        "SHELF_SIDECAR_V7_TRAIN_GPUS",
        "SHELF_SIDECAR_V7_DATA_DIR",
    ):
        monkeypatch.delenv(env_key, raising=False)

    model_dir = tmp_path / "Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw"
    sidecar_dir = model_dir / "sidecar"
    sidecar_dir.mkdir(parents=True)
    qsa_file = sidecar_dir / "muse_glimmer_qsa_v7_scaled_i8.sfqsa"
    delta_file = sidecar_dir / "active_online.sfdple"
    sem_file = sidecar_dir / "active_mip2_l2.sfl2m"
    sleep_file = sidecar_dir / "muse_30b_l2_swiglu_lora_4layer.sflr"
    loop_file = sidecar_dir / "muse_30b_dist_loop_lora_v7_ml_qaware.sflr"
    shallow_file = sidecar_dir / "shallow_ple.sfmp"
    for f in (qsa_file, delta_file, sem_file, sleep_file, loop_file, shallow_file):
        f.write_bytes(b"stub")

    opts = shelf_server.parse_args(["--model-dir", str(model_dir), "--device", "0,1", "--tensor-parallel", "2"])
    resolved = shelf_server.resolve_muse_sidecar_v7_defaults(
        opts, str(model_dir), is_muse_glimmer=True, available_gpu_indices=[0, 1, 2, 3]
    )
    assert resolved["qsa_path"] == str(qsa_file)
    assert resolved["qsa_sparse_prefill"] is True
    assert resolved["qsa_pin_recent"] == 2048
    assert resolved["delta_ple_path"] == str(delta_file)
    assert resolved["semantic_l2_path"] == str(sem_file)
    assert resolved["sleep_lora_path"] == str(sleep_file)
    assert resolved["shallow_ple_path"] == str(shallow_file)
    assert resolved["telemetry_dir"] == str(model_dir / ".shelf_sidecar/telemetry")
    assert resolved["online_train_enabled"] is True
    assert resolved["train_gpus"] == [2, 3]
    reserve_mb = shelf_server.estimate_muse_sidecar_vram_reserve_mb(opts, resolved, 524288)
    assert reserve_mb >= 1200

    opts_non_muse = shelf_server.resolve_muse_sidecar_v7_defaults(
        opts, str(model_dir), is_muse_glimmer=False, available_gpu_indices=[0, 1, 2, 3]
    )
    assert shelf_server.estimate_muse_sidecar_vram_reserve_mb(opts, opts_non_muse, 524288) == 0
    assert opts_non_muse["qsa_path"] is None
    assert opts_non_muse["delta_ple_path"] is None
    assert opts_non_muse["online_train_enabled"] is False
    assert opts_non_muse["telemetry_dir"] is None

    opts_off = shelf_server.parse_args([
        "--model-dir", str(model_dir),
        "--no-sidecar-v7-qsa",
        "--no-sidecar-v7-qsa-sparse-prefill",
        "--no-sidecar-v7-delta-ple",
        "--no-sidecar-v7-semantic-l2",
        "--no-sidecar-v7-sleep-lora",
        "--no-sidecar-v7-shallow-ple",
        "--no-sidecar-v7-online-train",
        "--no-sidecar-v7-telemetry",
    ])
    resolved_off = shelf_server.resolve_muse_sidecar_v7_defaults(
        opts_off, str(model_dir), is_muse_glimmer=True, available_gpu_indices=[0, 1, 2, 3]
    )
    assert resolved_off["qsa_path"] is None
    assert resolved_off["qsa_sparse_prefill"] is False
    assert resolved_off["delta_ple_path"] is None
    assert resolved_off["semantic_l2_path"] is None
    assert resolved_off["sleep_lora_path"] is None
    assert resolved_off["shallow_ple_path"] is None
    assert resolved_off["telemetry_dir"] is None
    assert resolved_off["online_train_enabled"] is False
    assert resolved_off["train_gpus"] == []


def test_muse_sidecar_v7_sleep_lora_never_picks_loop_lora_and_work_dir_takes_priority(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SHELF_SIDECAR_V7_DATA_DIR", raising=False)
    model_dir = tmp_path / "MuseModel"
    (model_dir / "sidecar").mkdir(parents=True)
    (model_dir / "sidecar/muse_30b_dist_loop_lora_v7.sflr").write_bytes(b"loop")
    (model_dir / "sidecar/base.sfdple").write_bytes(b"base")
    work_dir = model_dir / ".shelf_sidecar/work"
    work_dir.mkdir(parents=True)
    active_dp = work_dir / "active_online.sfdple"
    active_dp.write_bytes(b"active")

    opts = shelf_server.parse_args(["--model-dir", str(model_dir), "--device", "0"])
    resolved = shelf_server.resolve_muse_sidecar_v7_defaults(
        opts, str(model_dir), is_muse_glimmer=True, available_gpu_indices=[0]
    )
    assert resolved["sleep_lora_path"] is None
    assert resolved["delta_ple_path"] == str(active_dp)
    assert resolved["online_train_enabled"] is True
    assert resolved["train_gpus"] == []


def test_online_trainer_sleep_consolidate_default_on(tmp_path: Path):
    tel_dir = tmp_path / "telemetry"
    work_dir = tmp_path / "work"
    tel_dir.mkdir()
    ev = tel_dir / "dialog_events.jsonl"
    ev.write_text(
        json.dumps({
            "concept_id": "audit_rule",
            "answer": "policy ZERO_SPILL",
            "paraphrases": ["What is our spill policy?"],
            "salience": 0.9,
            "ts": 100.0,
        }) + "\n",
        encoding="utf-8",
    )
    args = SimpleNamespace(
        model_dir=tmp_path,
        telemetry_dir=tel_dir,
        work_dir=work_dir,
        base_sfdple=None,
        base_sfqsa=None,
        qsa_anchor_val_dir=None,
        delta_steps=10,
        delta_alpha=2.5,
        max_active_slots=1000,
        delta_format="v2",
        delta_num_slots=1024,
        delta_rank=64,
        delta_way_count=4,
        gate_bank=None,
        expand_aliases=True,
        sleep_consolidate=True,
        verifier_url="",
        qsa_steps=10,
        qsa_layers="",
        server_url="",
    )
    summary = sidecar_v7_online_trainer.run_cycle(args, "cpu", None, {})
    sc = summary["sleep_consolidate"]
    assert sc["updated"] is True
    assert sc["canonical_concepts"] == 1
    db_path = Path(sc["canonical_db"])
    assert db_path.is_file()
    saved = json.loads(db_path.read_text(encoding="utf-8"))
    assert saved["concepts"]["audit_rule"]["answer"] == "policy ZERO_SPILL"
