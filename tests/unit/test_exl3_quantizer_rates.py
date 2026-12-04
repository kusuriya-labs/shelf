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
