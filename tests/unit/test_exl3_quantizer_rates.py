import importlib.util
from pathlib import Path
import sys
import unittest


EXT = Path(__file__).resolve().parents[2] / "tools/quantize/exl3_int8"
spec = importlib.util.spec_from_file_location("exl3_alloc", EXT / "exllamav3/conversion/allocation.py")
allocation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = allocation
spec.loader.exec_module(allocation)


class ExpertAllocationTest(unittest.TestCase):
    def test_ranking_and_budget(self):
        prefix = "model.layers.7.mlp.experts."
        heat = {prefix + str(i): v for i, v in enumerate((42, 100, 1, 67, 11))}
        targets = {f"{expert}.{proj}": allocation.QTarget(32, rate, 0, 0)
                   for expert in heat for proj, rate in (("gate_proj", 3.5), ("down_proj", 4))}
        allocation.allocate_expert_rates(targets, heat)
        for proj, expected in (("gate_proj", (3.5, 4, 3, 4, 3)), ("down_proj", (4, 4.5, 3.5, 4.5, 3.5))):
            self.assertEqual(tuple(targets[f"{expert}.{proj}"].target_bpw for expert in heat), expected)

    def test_missing_expert(self):
        targets = {"model.layers.0.experts.3.up_proj": allocation.QTarget(32, 3.5, 0, 0)}
        with self.assertRaises(ValueError):
            allocation.allocate_expert_rates(targets, {})


class TargetRoleClassificationTest(unittest.TestCase):
    def test_shared_expert_and_non_shared_keys(self):
        shared_keys = (
            "model.language_model.layers.0.mlp.shared_expert.gate_proj",
            "model.language_model.layers.0.mlp.shared_expert.up_proj",
            "model.language_model.layers.0.mlp.shared_expert.down_proj",
            "mtp.layers.0.mlp.shared_expert.gate_proj",
            "model.layers.1.mlp.shared_experts.gate_proj",
            "model.layers.1.mlp.shared_experts.up_proj",
            "model.layers.1.mlp.shared_experts.down_proj",
            "model.layers.1.mlp.shared_mlp.gate_proj",
            "model.layers.80.mlp.shared_mlp.down_proj",
            "layers.3.ffn.shared_experts.w1",
            "layers.3.ffn.shared_experts.w2",
            "layers.3.ffn.shared_experts.w3",
        )
        non_shared_keys = (
            "model.language_model.layers.0.mlp.experts.0.gate_proj",
            "model.language_model.layers.0.mlp.experts.255.down_proj",
            "model.language_model.layers.0.mlp.shared_expert_gate",
            "model.layers.0.mlp.gate_proj",
            "model.layers.1.mlp.routed_expert_down_proj",
            "model.layers.1.mlp.routed_expert_up_proj",
            "model.layers.80.shared_head.norm",
            "lm_head",
        )
        for key in shared_keys:
            with self.subTest(shared=key):
                self.assertTrue(allocation.is_shared_expert_key(key))
        for key in non_shared_keys:
            with self.subTest(non_shared=key):
                self.assertFalse(allocation.is_shared_expert_key(key))

    def test_attention_indexer_and_gdn_classification(self):
        attn_q_keys = (
            "model.language_model.layers.3.self_attn.q_proj",
            "mtp.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.q_b_proj",
        )
        attn_kvo_keys = (
            "model.language_model.layers.3.self_attn.k_proj",
            "model.language_model.layers.3.self_attn.v_proj",
            "model.language_model.layers.3.self_attn.o_proj",
            "model.layers.0.self_attn.kv_a_proj_with_mqa",
            "model.layers.0.self_attn.kv_b_proj",
            "model.layers.0.self_attn.o_proj",
        )
        attn_other_keys = (
            "model.layers.0.self_attn.linear_gate",
            "model.dfly_layers.0.self_attn.linear_gate",
        )
        excluded_keys = (
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
            "mtp.layers.0.self_attn.indexer.index_qk_proj",
            "model.layers.0.self_attn.indexer.wq_b",
            "model.layers.0.self_attn.compressed_indexer.token_key_projection",
            "model.layers.0.self_attn.compressed_indexer.query_projection",
            "model.layers.0.self_attn.compressed_indexer.key_value_projection",
            "model.layers.0.self_attn.compressed_indexer.key_gate_projection",
            "model.layers.0.self_attn.compressed_indexer.head_weight_projection",
            "model.language_model.layers.0.linear_attn.in_proj_qkv",
            "model.language_model.layers.0.linear_attn.in_proj_z",
            "model.language_model.layers.0.linear_attn.out_proj",
            "model.layers.1.engram_layer.value_proj",
        )
        for key, flags in (
            ("model.layers.0.self_attn.experts.0.q_proj", {"in_attn": True, "in_shared": True}),
            ("model.layers.0.mlp.shared_expert.up_proj", {"in_indexer": True}),
            ("model.layers.0.mlp.shared_expert.up_proj", {"in_gdn": True}),
        ):
            self.assertEqual(allocation.classify_target_roles(key, **flags), (False,) * 4)
        for key in attn_q_keys:
            with self.subTest(attn_q=key):
                self.assertTrue(allocation.is_attention_key(key))
                self.assertTrue(allocation.is_attention_q_key(key))
                self.assertFalse(allocation.is_attention_kvo_key(key))
        for key in attn_kvo_keys:
            with self.subTest(attn_kvo=key):
                self.assertTrue(allocation.is_attention_key(key))
                self.assertTrue(allocation.is_attention_kvo_key(key))
                self.assertFalse(allocation.is_attention_q_key(key))
        for key in attn_other_keys:
            with self.subTest(attn_other=key):
                self.assertTrue(allocation.is_attention_key(key))
                self.assertFalse(allocation.is_attention_q_key(key))
                self.assertFalse(allocation.is_attention_kvo_key(key))
        for key in excluded_keys:
            with self.subTest(excluded=key):
                self.assertFalse(allocation.is_attention_key(key))
                self.assertFalse(allocation.is_attention_q_key(key))
                self.assertFalse(allocation.is_attention_kvo_key(key))

        self.assertFalse(
            allocation.is_attention_key("model.layers.0.self_attn.qkv_proj", in_gdn=True)
        )
        self.assertTrue(
            allocation.is_attention_q_key("layers.0.attn.wq_a", in_attn=True)
        )
        self.assertFalse(
            allocation.is_attention_key("layers.0.attn.indexer.wq_b", in_attn=True)
        )


class TileRoundtripTest(unittest.TestCase):
    def test_mul24_states_and_values(self):
        try:
            import numpy as np
            import torch
        except ImportError as exc:
            self.skipTest(f"numpy/torch unavailable: {exc}")
        if not torch.cuda.is_available():
            self.skipTest("GPU runtime unavailable")
        sys.path.insert(0, str(EXT))
        try:
            from exllamav3.modules.quant.exl3_lib.quantize import pack_trellis, quantize_tiles
        except ImportError as exc:
            self.skipTest(f"exllamav3_ext unavailable: {exc}")
        from exllamav3.util.exl3_int8_ref import MUL24, S_FIX, byte_sum, states
        torch.manual_seed(291)
        tiles = torch.randn(13, 256, device="cuda")
        for rate in (5, 7, 9):
            with self.subTest(rate=rate):
                args = {"K": rate // 2, "half_bit": True, "mul1": True}
                reconstructed, indices = quantize_tiles(tiles, args)
                packed = pack_trellis(indices[None], args).cpu().numpy()
                self.assertEqual(packed.shape, (1, 13, 8 * rate))
                decoded = states(packed)[0]
                np.testing.assert_array_equal(decoded, indices.cpu().numpy().view(np.uint16))
                q = (byte_sum(decoded, MUL24).astype(np.int32) - 509) >> 2
                np.testing.assert_array_equal(reconstructed.cpu().numpy(), q.astype(np.float32) * S_FIX)


if __name__ == "__main__":
    unittest.main()
