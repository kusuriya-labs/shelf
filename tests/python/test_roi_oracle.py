#!/usr/bin/env python3
"""CPU unit tests for tools/perf_model/roi_oracle.py (HeteroSim Fast Oracle style)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
ORACLE_PATH = ROOT / "tools" / "perf_model" / "roi_oracle.py"

SPEC = importlib.util.spec_from_file_location("roi_oracle", ORACLE_PATH)
assert SPEC is not None and SPEC.loader is not None
oracle = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = oracle
SPEC.loader.exec_module(oracle)


def _write_fake_safetensors_header_only(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    """Write a valid safetensors JSON header (with zero-byte payload stub) for CPU header-only inspection."""
    header: dict[str, object] = {}
    off = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)


class TestRoiOracle(unittest.TestCase):
    def test_all_six_presets_run_fast_and_consistent(self):
        proc = subprocess.run(
            [sys.executable, str(ORACLE_PATH), "--all-presets", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        results = data["results"]
        self.assertEqual(len(results), 6)
        by_name = {r["model_spec"]["name"]: r for r in results}

        self.assertGreater(by_name["Hy-MT3-1.8B"]["ar_c1"]["tok_per_s"], 200.0)
        self.assertLess(by_name["MuseGlimmer-1.5-30B"]["ar_c1"]["tok_per_s"], 60.0)
        self.assertLess(by_name["Qwen3.8-27B"]["ar_c1"]["tok_per_s"], 60.0)

        q4_mcu = by_name["Qwen4-35B-A3B"]["gpu_mcu_ceiling"]
        mg_mcu = by_name["MuseGlimmer-1.5-30B"]["gpu_mcu_ceiling"]
        m5_mcu = by_name["Mistral-5-95B"]["gpu_mcu_ceiling"]
        self.assertGreater(q4_mcu["spec_mcu_ceiling_delta_pct"], mg_mcu["ar_mcu_ceiling_delta_pct"] * 3.0)
        self.assertEqual(q4_mcu["roi_verdict"], "HIGH_ROI")
        self.assertEqual(mg_mcu["roi_verdict"], "LOW_ROI")
        self.assertLessEqual(m5_mcu["ar_mcu_ceiling_delta_pct"], 1.0)

    def test_mixed_batch_split_cliff_flagged_for_museglimmer(self):
        profile = oracle.load_hw_profile()
        spec = oracle.PRESET_MODELS["museglimmer-1.5-30b"]
        vb = oracle.predict_verify_budget(spec, profile, candidate_budget=30)
        self.assertTrue(any("MIXED_BATCH_SPLIT_CLIFF" in w for w in vb["warnings"]))
        self.assertLessEqual(vb["optimal_verify_budget_B"], 24)

    def test_long_context_monotonic_decay_and_swa_advantage(self):
        profile = oracle.load_hw_profile()
        mg = oracle.PRESET_MODELS["museglimmer-1.5-30b"]
        curve_rotg4 = oracle.predict_long_context_curve(mg, profile, kv_dtype="rotg4:k5v4")
        curve_bf16 = oracle.predict_long_context_curve(mg, profile, kv_dtype="bf16")
        self.assertGreater(curve_rotg4[0]["tok_per_s"], curve_rotg4[-1]["tok_per_s"])
        self.assertGreater(curve_rotg4[-1]["tok_per_s"], curve_bf16[-1]["tok_per_s"])
        self.assertGreater(curve_rotg4[-1]["retention_pct"], 80.0)

    def test_load_from_hf_config_json(self):
        cfg = {
            "model_type": "hunyuan_v1_dense",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 120818,
            "quantization_config": {"bits": 4.0, "head_bits": 6},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            spec = oracle.load_model_spec_from_config(p)
            self.assertEqual(spec.hidden_size, 2048)
            self.assertEqual(spec.num_layers, 32)
            self.assertEqual(spec.bpw, 4.0)

    def test_coupon_collector_moe_experts(self):
        self.assertAlmostEqual(oracle.expected_unique_experts(256, 8, 1), 8.0, places=4)
        e4 = oracle.expected_unique_experts(256, 8, 4)
        self.assertGreater(e4, 28.0)
        self.assertLess(e4, 32.0)

    def test_fused_moe_footprint_and_replicated_hc_weights(self):
        fn = oracle.PRESET_MODELS["qwen3.8-flash-next"]
        bd_tp1 = oracle._compute_weight_and_flop_breakdown(fn, batch_rows=1, tp=1)
        bd_tp2 = oracle._compute_weight_and_flop_breakdown(fn, batch_rows=1, tp=2)
        # Replicated F16 HyperConnection + PLE + QSA + router must NOT shrink with TP=2
        self.assertAlmostEqual(bd_tp1["replicated_f16_bytes"], bd_tp2["replicated_f16_bytes"], delta=1.0)
        self.assertGreater(bd_tp2["replicated_f16_bytes"], 1.2e9)
        # Fused MoE kernel footprint at top-10 must be multi-MB (not isolated ~0.4 MB single expert)
        self.assertGreater(bd_tp2["moe_kernel_mat_bytes"], 3.0 * 1024 * 1024)
        # Sharded weights must halve at TP=2
        self.assertAlmostEqual(bd_tp2["moe_routed_bytes"] * 2.0, bd_tp1["moe_routed_bytes"], delta=10.0)

    def test_model_dir_header_inspection_dedup_and_exclusion(self):
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "fake_qwen4"
            ddir = Path(td) / "fake_drafter"
            mdir.mkdir()
            ddir.mkdir()
            cfg = {
                "text_config": {
                    "model_type": "qwen4_exp_text",
                    "hidden_size": 2560,
                    "num_hidden_layers": 2,
                    "layer_types": ["linear_attention", "full_attention"],
                    "num_attention_heads": 24,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "vocab_size": 248320,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 640,
                    "shared_expert_intermediate_size": 640,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 48,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "hc_count": 4,
                    "hc_lowrank": 320,
                    "ple_layer_ids": [1],
                    "ple_embed_dim": 2560,
                    "indexer_n_heads": 4,
                    "indexer_head_dim": 128,
                    "indexer_kv_heads": 1,
                },
                "quantization_config": {"bits": 3.05, "head_bits": 6},
            }
            (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

            shard1 = "model-00001-of-00001.safetensors"
            _write_fake_safetensors_header_only(
                mdir / shard1,
                {
                    "model.language_model.embed_tokens.weight": ("BF16", [248320, 2560], 600_000_000),
                    "model.visual.blocks.0.attn.qkv.weight": ("BF16", [1024, 1024], 50_000_000),
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.trellis": ("I16", [160, 640, 80], 16_000_000),
                    "model.language_model.layers.1.self_attn.q_proj.trellis": ("I16", [160, 384, 80], 12_000_000),
                    "model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight": ("F16", [640, 2560], 3_000_000),
                    "model.language_model.layers.1.ple.key_proj.weight": ("F16", [10240, 2560], 52_000_000),
                    "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": ("F16", [320, 10240], 6_553_600),
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.trellis": ("I16", [160, 40, 64], 1_000_000),
                    "model.language_model.layers.0.mlp.experts.1.gate_proj.trellis": ("I16", [160, 40, 64], 1_000_000),
                    "model.language_model.layers.0.mlp.experts.2.gate_proj.trellis": ("I16", [160, 40, 64], 1_000_000),
                    "model.language_model.layers.0.mlp.experts.3.gate_proj.trellis": ("I16", [160, 40, 64], 1_000_000),
                    "model.language_model.layers.0.mlp.shared_expert.gate_proj.trellis": ("I16", [160, 40, 64], 2_000_000),
                    "model.language_model.layers.0.mlp.gate.weight": ("F16", [4, 2560], 20_480),
                    "lm_head.trellis": ("I16", [160, 15520, 96], 400_000_000),
                },
            )
            # Stale duplicate shard + PLE Ngram lookup table shard NOT in index.json (must be ignored!)
            _write_fake_safetensors_header_only(
                mdir / "model-00001-of-00001.stale.safetensors",
                {"lm_head.trellis": ("I16", [160, 15520, 96], 999_000_000)},
            )
            _write_fake_safetensors_header_only(
                mdir / "table_0000.safetensors",
                {"table_0000.codes": ("U8", [1000000, 16], 16_000_000)},
            )
            wmap = {
                k: shard1
                for k in (
                    "model.language_model.embed_tokens.weight",
                    "model.visual.blocks.0.attn.qkv.weight",
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.trellis",
                    "model.language_model.layers.1.self_attn.q_proj.trellis",
                    "model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight",
                    "model.language_model.layers.1.ple.key_proj.weight",
                    "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.trellis",
                    "model.language_model.layers.0.mlp.experts.1.gate_proj.trellis",
                    "model.language_model.layers.0.mlp.experts.2.gate_proj.trellis",
                    "model.language_model.layers.0.mlp.experts.3.gate_proj.trellis",
                    "model.language_model.layers.0.mlp.shared_expert.gate_proj.trellis",
                    "model.language_model.layers.0.mlp.gate.weight",
                    "lm_head.trellis",
                )
            }
            (mdir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

            _write_fake_safetensors_header_only(
                ddir / "model.safetensors",
                {
                    "layers.0.mlp.gate_proj.trellis": ("I16", [128, 128, 64], 50_000_000),
                    "layers.1.mlp.gate_proj.trellis": ("I16", [128, 128, 64], 50_000_000),
                    "candidate_selector.predecessor_codebook.weight": ("BF16", [1000, 1000], 80_000_000),
                },
            )

            spec = oracle.load_model_spec_from_model_dir(mdir, drafter_dir=ddir, tp=2)
            ew = spec.exact_weights
            self.assertIsNotNone(ew)
            assert ew is not None
            self.assertEqual(ew.shards_read, 1)
            self.assertEqual(ew.gdn_bytes, 16_000_000)
            self.assertEqual(ew.attention_bytes, 12_000_000)
            self.assertEqual(ew.qsa_indexer_bytes, 3_000_000)
            self.assertEqual(ew.ple_proj_bytes, 52_000_000)
            self.assertEqual(ew.hyper_connection_bytes, 6_553_600)
            self.assertEqual(ew.moe_routed_total_bytes, 4_000_000)
            self.assertEqual(ew.moe_routed_experts_per_layer, 4)
            self.assertEqual(ew.lm_head_bytes, 400_000_000)
            self.assertEqual(ew.embed_excluded_bytes, 600_000_000)
            self.assertEqual(ew.vision_excluded_bytes, 50_000_000)
            self.assertEqual(ew.external_drafter_bytes, 100_000_000)
            self.assertEqual(ew.external_drafter_layers, 2)
            self.assertEqual(ew.drafter_codebook_excluded_bytes, 80_000_000)
            self.assertEqual(spec.drafter_weight_bytes, 100_000_000.0)

    def test_v2_calibrated_primitives_consumed(self):
        base = oracle.load_hw_profile()
        v2 = json.loads(json.dumps(base))
        v2["coop_grid_barrier"] = {"grid_barrier_64cta_us": 2.5, "grid_barrier_128cta_us": 3.5}
        v2["quant_gemv_bw"] = {
            "m_values": [1, 4, 8, 16, 32],
            "footprint_mb": [0.5, 2.0, 8.0, 32.0],
            "large_m1_bw_gbps": 520.0,
            "large_m1_hbm_eff": 0.85,
            "s_half_mb": 0.6,
            "bw_gbps": {
                "1": {"0.5": 240.0, "2.0": 420.0, "8.0": 500.0, "32.0": 520.0},
                "4": {"0.5": 260.0, "2.0": 440.0, "8.0": 510.0, "32.0": 525.0},
                "8": {"0.5": 250.0, "2.0": 430.0, "8.0": 495.0, "32.0": 510.0},
                "16": {"0.5": 230.0, "2.0": 390.0, "8.0": 450.0, "32.0": 470.0},
                "32": {"0.5": 190.0, "2.0": 310.0, "8.0": 360.0, "32.0": 380.0},
            },
        }
        v2["kv_decode_bw"] = {
            "bf16_gbps": 540.0,
            "fp8_gbps": 460.0,
            "rotg4_k4v4_gbps": 360.0,
        }
        self.assertAlmostEqual(oracle.get_coop_grid_barrier_us(v2, 128), 3.5)
        self.assertAlmostEqual(oracle.get_kv_decode_bw_gbps(v2, "rotg4:k5v4"), 360.0)
        self.assertAlmostEqual(oracle.get_kv_decode_bw_gbps(v2, "fp8"), 460.0)
        self.assertAlmostEqual(oracle.interp_quant_gemv_bw_gbps(v2, 1, 8.0 * 1024 * 1024), 500.0, places=2)
        bw_mid = oracle.interp_quant_gemv_bw_gbps(v2, 2, 4.0 * 1024 * 1024)
        self.assertGreater(bw_mid, 420.0)
        self.assertLess(bw_mid, 510.0)

        # Concurrency AR throughput must increase monotonically from c=1 to c=16
        mg = oracle.PRESET_MODELS["museglimmer-1.5-30b"]
        tps = [oracle.predict_decode_step(mg, v2, batch_rows=c)["tok_per_s"] for c in (1, 4, 8, 16)]
        self.assertLess(tps[0], tps[1])
        self.assertLess(tps[1], tps[2])
        self.assertLess(tps[2], tps[3])

    def test_edge_cases_and_malformed_inputs(self):
        profile = oracle.load_hw_profile()
        mg = oracle.PRESET_MODELS["museglimmer-1.5-30b"]
        vb_zero = oracle.predict_verify_budget(mg, profile, session_pool_slots=0)
        self.assertEqual(vb_zero["optimal_verify_budget_B"], 0)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            huge_dir = td_path / "huge_hdr"
            huge_dir.mkdir()
            (huge_dir / "config.json").write_text(json.dumps({
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "sliding_window": None,
            }), encoding="utf-8")
            (huge_dir / "model.safetensors").write_bytes(struct.pack("<Q", 0xFFFFFFFFFFFFFFFF))
            r_huge = subprocess.run(
                [sys.executable, str(ORACLE_PATH), "--model-dir", str(huge_dir)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_huge.returncode, 0)
            self.assertNotIn("Traceback", r_huge.stderr)

            trav_dir = td_path / "trav"
            trav_dir.mkdir()
            (trav_dir / "config.json").write_text(json.dumps({
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
            }), encoding="utf-8")
            (trav_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w.weight": "../outside.safetensors"}}),
                encoding="utf-8",
            )
            r_trav = subprocess.run(
                [sys.executable, str(ORACLE_PATH), "--model-dir", str(trav_dir)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_trav.returncode, 0)
            self.assertNotIn("Traceback", r_trav.stderr)

            bad_json_dir = td_path / "bad_json"
            bad_json_dir.mkdir()
            (bad_json_dir / "config.json").write_text(json.dumps({
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
            }), encoding="utf-8")
            (bad_json_dir / "model.safetensors").write_bytes(struct.pack("<Q", 5) + b"{bad!")
            r_bad_sf = subprocess.run(
                [sys.executable, str(ORACLE_PATH), "--model-dir", str(bad_json_dir)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_bad_sf.returncode, 0)
            self.assertNotIn("Traceback", r_bad_sf.stderr)

            empty_cfg = td_path / "empty.json"
            empty_cfg.write_text("{}", encoding="utf-8")
            for args in (
                ["--config", str(empty_cfg)],
                ["--preset", "qwen4-35b-a3b", "--tp", "0"],
                ["--preset", "qwen4-35b-a3b", "--bpw", "0"],
                ["--preset", "qwen4-35b-a3b", "--kv-dtype", "int2"],
            ):
                r = subprocess.run(
                    [sys.executable, str(ORACLE_PATH), *args],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(r.returncode, 0, f"expected failure for {args}")
                self.assertNotIn("Traceback", r.stderr, f"unexpected traceback for {args}")


if __name__ == "__main__":
    unittest.main()
