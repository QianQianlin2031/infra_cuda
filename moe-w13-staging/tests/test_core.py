"""CPU checks. No GPU, FlashInfer, vLLM or additional test framework needed."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock

import torch

from w13.__main__ import arguments, available_modes
from w13.bench import recommend, summary, validate
from w13.operators import flashinfer_call, scales
from w13.staging import HostBank, scratch_bytes
from w13.workload import SHAPES, Shape, make_routes, pack, tile_schedule, traffic


class RoutingTests(unittest.TestCase):
    def test_packing_and_dtype(self):
        ids = torch.tensor([[0, 255, 1, 1023]])
        weights = torch.tensor([[0.25, 1.0, -0.5, 0.33]])
        bits = pack(ids, weights)
        self.assertTrue(bits.is_contiguous())
        self.assertEqual(bits.dtype, torch.int32)
        self.assertTrue(torch.equal(bits >> 16, ids))
        self.assertTrue(torch.equal(bits.short().view(torch.bfloat16), weights.bfloat16()))
        self.assertEqual(scales((1,), "cpu").float().item(), 1 / 16)

    def test_size_and_tile_boundary(self):
        shape = SHAPES["prefill"]
        self.assertEqual(shape.w13_shape, (256, 4096, 3072))
        self.assertEqual(shape.w2_shape, (256, 6144, 1024))
        self.assertEqual(shape.row_bytes, 12 * 2**20)
        for count, scans in [(0, 0), (1, 1), (192, 1), (193, 2), (384, 2), (385, 3)]:
            self.assertEqual(tile_schedule([0, count], 192), [1] * scans)
        self.assertEqual(tile_schedule([1, 192, 0, 193], 192), [0, 1, 3, 3])

    def test_identical_mean_different_traffic(self):
        shape = SHAPES["prefill"]
        a = make_routes(shape, 6144, "balanced", 7, "cpu")
        b = make_routes(shape, 6144, "boundary", 7, "cpu")
        self.assertEqual(a.counts, [192] * 256)
        self.assertEqual(b.counts, [191] * 128 + [193] * 128)
        self.assertEqual((a.ids != b.ids).sum().item(), 128)
        self.assertEqual(sum(a.counts), sum(b.counts))
        for counts, expected in [(a.counts, 3), (b.counts, 4.5), ([256] * 256, 6)]:
            model = traffic(shape, counts, 192)
            self.assertEqual(model["unique_bytes"], 3 * 2**30)
            pred = model["predicted_w13_rx_bytes"]
            self.assertEqual(pred["uva"], expected * 2**30)
            self.assertEqual(pred["active"], 3 * 2**30)
            self.assertEqual(pred["resident"], 0)

    def test_random_routing(self):
        s = SHAPES["small"]
        for pattern in ("uniform", "hot", "balanced", "boundary"):
            routes = make_routes(s, 256, pattern, 9, "cpu")
            self.assertTrue(torch.equal(routes.ids, routes.packed >> 16))
            self.assertTrue((routes.ids.sort().values.diff(dim=-1) > 0).all())
            scores = routes.packed.short().view(torch.bfloat16).float()
            torch.testing.assert_close(scores.sum(1), torch.full((256,), 2.5), rtol=0.004, atol=0)
            self.assertTrue(
                torch.equal(routes.packed, make_routes(s, 256, pattern, 9, "cpu").packed)
            )
            self.assertEqual(sum(routes.counts), 256 * s.top_k)
            if pattern == "hot":
                pred = traffic(s, routes.counts, 192)["predicted_w13_rx_bytes"]
                self.assertEqual(pred["active"] * 4, pred["copy"])
                self.assertEqual(pred["pipeline"], pred["active"])

    def test_hot_placement(self):
        s = SHAPES["small"]
        hot = make_routes(s, 321, "hot", 10, "cpu")
        spread = make_routes(s, 321, "striped", 10, "cpu")
        self.assertTrue(torch.equal(hot.ids * 4, spread.ids))
        self.assertEqual(sorted(hot.counts), sorted(spread.counts))
        self.assertTrue(torch.equal(hot.packed.short(), spread.packed.short()))

    def test_invalid_values(self):
        for bad in (
            lambda: Shape(8, 33, 16, 2),
            lambda: Shape(8, 16, 32, 9),
            lambda: make_routes(SHAPES["small"], 31, "boundary", 0, "cpu"),
            lambda: tile_schedule([0, -1], 50),
            lambda: tile_schedule([1], 0),
            lambda: traffic(SHAPES["small"], [0] * 64, 192),
            lambda: HostBank.wrap(torch.empty(3, 17, dtype=torch.uint8)),
            lambda: HostBank.wrap(torch.empty(4, 16)),
            lambda: HostBank.wrap(torch.empty(16, 16, dtype=torch.uint8).T),
            lambda: scratch_bytes("pipeline", 8, 16, 3),
        ):
            with self.assertRaises(ValueError):
                bad()


class ProtocolTests(unittest.TestCase):
    def test_budget_and_cli(self):
        shape = SHAPES["prefill"]
        args = arguments(
            "plan --backend flashinfer --shape prefill --budget-mib 1536 "
            "--modes uva copy active serial pipeline resident".split()
        )
        self.assertEqual(args.tokens, [8192])
        self.assertEqual(args.chunk_experts, 64)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(available_modes(args, shape), ["uva", "serial", "pipeline"])
        for mode, mib in [("uva", 0), ("active", 3072), ("serial", 768), ("pipeline", 1536)]:
            self.assertEqual(scratch_bytes(mode, 256, shape.row_bytes, 64), mib * 2**20)
        for flags in [
            "bench --routing fused --backend flashinfer --modes active",
            "bench --modes pipeline",
            "profile --modes uva copy",
            "bench --graph --host-memory pageable",
            "bench --samples 0",
            "bench --tokens 1 1",
            "bench --budget-mib nan",
        ]:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(flags.split())

    def test_flashinfer_contract(self):
        # Simulate both public return conventions and check global vs local IDs.
        shape = Shape(8, 64, 32, 2)
        routes = make_routes(shape, 19, "uniform", 5, "cpu")
        module = Mock()
        output = torch.rand(19, 64)
        module.trtllm_fp4_block_scale_routed_moe.return_value = output
        module.trtllm_fp4_block_scale_moe.return_value = [output]
        bias = torch.zeros(8)
        for routed, first, count in [(True, 4, 2), (False, 0, 8)]:
            items = tuple(torch.empty(count, 16) for _ in range(5))
            actual = flashinfer_call(
                module, routes, output, output, bias, items, shape, first, routed
            )
            self.assertIs(actual, output)
            op = (
                module.trtllm_fp4_block_scale_routed_moe
                if routed
                else module.trtllm_fp4_block_scale_moe
            )
            kw = op.call_args.kwargs
            self.assertEqual(kw["num_experts"], 8)
            self.assertEqual(kw["local_expert_offset"], first)
            self.assertEqual(kw["local_num_experts"], count)
            self.assertIs(kw["gemm1_weights"], items[0])
            self.assertIs(kw["gemm2_weights"], items[2])
            self.assertTrue(kw["do_finalize"])
            if routed:
                self.assertIs(kw["topk_ids"], routes.packed)
                self.assertIsNone(kw["routed_scaling_factor"])
                self.assertNotIn("routing_logits", kw)
            else:
                self.assertIs(kw["routing_logits"], routes.logits)
                self.assertEqual(kw["routed_scaling_factor"], 2.5)
                self.assertNotIn("topk_ids", kw)

    def test_validation(self):
        x = torch.ones(1025, 8)
        self.assertTrue(validate(x, x, "flashinfer")["exact"])
        self.assertFalse(validate(x * 1.002, x, "flashinfer")["exact"])
        broken = x.clone()
        broken[-1, -1] += 0.03
        for actual in [x.half(), x[1:], broken, x * float("nan"), x * float("inf"), x * 1.03]:
            with self.assertRaises(AssertionError):
                validate(actual, x, "flashinfer")
        with self.assertRaises(AssertionError):
            validate(x * 0, x * 0, "flashinfer")
        with self.assertRaises(AssertionError):
            validate(x.int(), (x * 2).int(), "traffic")

    def test_shortlist_and_p90(self):
        self.assertEqual(summary(list(range(10)))["p90"], 8)

        def result(mode, p50, p90, wall):
            return {
                "mode": mode,
                "gpu_ms": {"median": p50, "p90": p90},
                "wall_ms": {"median": wall},
            }

        rows = [
            result("uva", 10, 11, 11),
            result("resident", 1, 1, 1),
            result("active", 9.8, 10, 10),
            result("serial", 7, 8, 12),
            result("pipeline", 7, 12, 10),
        ]
        self.assertEqual(recommend(rows, "flashinfer"), "uva")
        rows.append(result("copy", 8, 9, 10))
        self.assertEqual(recommend(rows, "flashinfer"), "copy")
        self.assertIsNone(recommend(rows, "traffic"))
        self.assertIsNone(recommend(rows[1:], "flashinfer"))
        rows.append(result("fused_uva", 8.1, 9, 9))
        self.assertEqual(recommend(rows, "flashinfer"), "fused_uva")
        rows[0]["memory_pressure"] = True
        self.assertIsNone(recommend(rows, "flashinfer"))
