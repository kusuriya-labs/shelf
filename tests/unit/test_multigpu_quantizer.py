import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/quantize/exl3_int8"))


def routed_down_outputs(devices, width=128, experts=32):
    from exllamav3.conversion import convert_model as convert
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    from exllamav3.modules.block_sparse_mlp_routing import pool_sparse_down_hessians
    from exllamav3.modules.linear import Linear
    from exllamav3.modules.quant import LinearFP16

    gen = torch.Generator().manual_seed(71)
    weights = [torch.randn(width, width, generator=gen).half() for _ in range(experts)]
    rows = [torch.randint(-2, 3, (256, width), generator=gen).half() for _ in range(8)]
    routes = [torch.full((256, 1), i % (experts - 1), dtype=torch.long) for i in range(8)]
    for selection in routes:
        selection[:160] = 0

    def route(bsz, config, x, params):
        selection = params["input_ids"].to(x.device)
        return selection, torch.ones_like(selection, dtype=torch.float16)

    replicas = []
    for dev in devices:
        down = []
        for i, weight in enumerate(weights):
            key = f"model.layers.0.mlp.experts.{i}.down_proj"
            proj = Linear(None, key, width, width, qmap=key)
            proj.device = torch.device(dev)
            proj.inner = LinearFP16(width, width, weight.to(dev), None, width, width, out_dtype=torch.float32)
            down.append(proj)
        up = Linear(None, "up", width, width, qmap="up")
        up.device = torch.device(dev)
        up.forward = lambda x, params: x
        mlp = SimpleNamespace(
            alt_residual_channel=False, hidden_size=width, expert_size=width,
            router_pre_norm=None, routing_gate=True, routed_pre_norm=None, latent_in=None,
            routing_fn=route, routing_cfg=None, routing_device=None, intermediate_size=width,
            num_local_experts=experts, num_experts=experts, routed_down_calibration=True,
            ups=[up] * experts, downs=down, gated=False, gateless_act=lambda x: x,
            latent_out=None, tp_reduce=False, routed_post_norm=None, shared_experts=None,
        )
        mlp.prepare_for_device = lambda x, params, d=dev: x.to(d)
        mlp.forward = lambda x, params, m=mlp: BlockSparseMLP.forward(m, x, params)
        replicas.append(mlp)

    if len(devices) == 1:
        capture = {}
        for row, selection in zip(rows, routes):
            replicas[0].forward(row.to(devices[0]), {"input_ids": selection, "capture": capture})
    else:
        capture, _ = convert.capture_module_parallel(
            SimpleNamespace(calibration_all_experts=False), replicas, devices, None, rows, routes,
            lambda *args: None, lambda *args: None, False, None, None, set())
    down = replicas[0].downs
    raw_counts = [capture.get(proj.qmap, {}).get("count", 0) for proj in down]
    pool_sparse_down_hessians(down, capture)
    grams = {proj.key: (capture[proj.qmap]["count"], capture[proj.qmap]["H"].cpu()) for proj in down}
    for data in capture.values():
        data["H_swap_device"] = data["H"].device
        data["H"] = data["H"].cpu()
    for proj in down:
        proj.inner.swap_cpu()

    args = dict(work_dir=".", apply_out_scales=True, codebook="mul1", image_dump=False, verbose=False)
    config = SimpleNamespace(stc=SimpleNamespace(max_key_len=lambda: 40))
    strategy = {proj.key: 4 for proj in down}
    quantize = convert.quantize_linears_single if len(devices) == 1 else convert.quantize_linears_parallel
    quantize(args, down, config, strategy, 0, devices, None, capture, rows)
    tensors = {k: t for proj in down for k, t in proj.get_tensors().items()}
    return raw_counts, grams, tensors


@unittest.skipUnless(torch.cuda.device_count() >= 2, "GPU が 2 枚必要です")
class RoutedDownTest(unittest.TestCase):
    @torch.inference_mode()
    def test_tile_split_on_caller_stream(self):
        from exllamav3.modules.quant.exl3_lib.quantize import quantize_tiles_multigpu

        gen = torch.Generator().manual_seed(100)
        tiles = torch.randn(384, 256, generator=gen)
        for primary, secondary in ((1, 0), (0, 1)):
            producer = torch.cuda.Stream(device=primary)
            with torch.cuda.device(primary), torch.cuda.stream(producer):
                values = tiles.to(primary).square()
                qa = {"devices": [primary], "K": 4, "mul1": True}
                expected = quantize_tiles_multigpu(values, qa)
                actual = quantize_tiles_multigpu(
                    values, dict(qa, devices=[primary, secondary], device_ratios=[1, 2.5]))
                for observed, reference in zip(actual, expected):
                    torch.testing.assert_close(observed, reference, atol=0, rtol=0)

    @torch.inference_mode()
    def test_two_devices(self):
        one_counts, one_grams, one_tensors = routed_down_outputs([0])
        two_counts, two_grams, two_tensors = routed_down_outputs([1, 0])
        self.assertEqual(one_counts, two_counts)
        self.assertGreater(one_counts[0], 1024)
        self.assertEqual(one_counts[-1], 0)
        self.assertEqual(sum(one_counts), 2048)
        for key, (count, gram) in one_grams.items():
            self.assertEqual(two_grams[key][0], count)
            torch.testing.assert_close(two_grams[key][1], gram, atol=0, rtol=0)
        self.assertEqual(two_tensors.keys(), one_tensors.keys())
        self.assertEqual(len(one_tensors), 32 * 4)
        for key in one_tensors:
            with self.subTest(key=key):
                torch.testing.assert_close(two_tensors[key], one_tensors[key], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
