"""CUDA correctness tests run on ordinary GPUs without FlashInfer or a model."""

import io
import unittest
from contextlib import ExitStack, redirect_stdout
from unittest.mock import patch

import torch
import torch.nn.functional as F

from w13.__main__ import arguments, measure
from w13.bench import _graph
from w13.operators import FlashLayer, TorchFC1, TrafficProbe, random_bytes
from w13.staging import CHUNK_BYTES, MODES, HostBank, W13Runner
from w13.workload import Shape, make_routes, pack


def unpack_fp4(x):
    """Low nibble first, E2M1 values and one constant scale for the toy layer."""
    b = torch.stack((x & 15, x >> 4), dim=-1).flatten(-2)
    exp, mant = ((b >> 1) & 3).float(), (b & 1).float()
    v = torch.where(exp > 0, (1 + mant * 0.5) * (2 ** (exp - 1)), mant * 0.5)
    return torch.where(b < 8, v, -v) / 16


def cpu_moe(x, w13, w2, bits):
    # Dense oracle computes all experts, then gathers by global ID.
    bank = []
    for a, b in zip(unpack_fp4(w13), unpack_fp4(w2), strict=True):
        gate, up = (x @ a.T).chunk(2, dim=-1)
        bank.append((F.silu(gate) * up) @ b.T)
    all_outputs = torch.stack(bank, dim=1)
    selected = all_outputs[torch.arange(len(x))[:, None], (bits >> 16).long()]
    return (selected * bits.short().view(torch.bfloat16).float().unsqueeze(-1)).sum(1)


def gpu_moe(x, local_w13, w2, bits, first):
    # Sparse gather with global weights and masked contributions outside this shard.
    t, k = bits.shape
    count = len(local_w13)
    local = (bits >> 16) - first
    valid = (local >= 0) & (local < count)
    indices = local.clamp(0, count - 1).reshape(-1)
    a = unpack_fp4(local_w13.index_select(0, indices))
    b = unpack_fp4(w2[first : first + count].index_select(0, indices))
    inputs = x.repeat_interleave(k, dim=0).unsqueeze(-1)
    gate, up = torch.bmm(a, inputs).chunk(2, dim=1)
    outputs = torch.bmm(b, F.silu(gate) * up).view(t, k, -1)
    scores = bits.short().view(torch.bfloat16).float()
    return (outputs * torch.where(valid, scores, 0).unsqueeze(-1)).sum(1)


class ToyOperators:
    """Exercise the adapter on real GPU tensors without pretending to run FlashInfer."""

    @staticmethod
    def trtllm_fp4_block_scale_routed_moe(topk_ids, **kw):
        local_bits = topk_ids - (kw["local_expert_offset"] << 16)
        return gpu_moe(
            unpack_fp4(kw["hidden_states"]), kw["gemm1_weights"], kw["gemm2_weights"], local_bits, 0
        )

    @staticmethod
    def trtllm_fp4_block_scale_moe(routing_logits, **kw):
        scores, indices = routing_logits.sigmoid().sort(dim=1, descending=True)
        k = kw["top_k"]
        selected = scores[:, :k]
        weight = selected / selected.sum(1, keepdim=True) * kw["routed_scaling_factor"]
        ids = pack(indices[:, :k], weight)
        return [ToyOperators.trtllm_fp4_block_scale_routed_moe(ids, **kw)]


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class CudaTests(unittest.TestCase):
    def setUp(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        stack = ExitStack()
        stack.enter_context(torch.cuda.stream(stream))
        self.addCleanup(stack.close)
        self.addCleanup(torch.cuda.synchronize)

    def test_selective_stage_tail_and_changing_mask(self):
        for row in (16, 240, CHUNK_BYTES, CHUNK_BYTES + 16, 2 * CHUNK_BYTES + 1040):
            bank = HostBank.wrap(random_bytes((8, row), 9, pinned=True))
            runner = W13Runner(bank, "active")
            for indices in ([0, 0, 7, 4], [2, 1, 2, 2], [3] * 257, list(range(8))):
                ids = torch.tensor([indices], device="cuda")
                bits = pack(ids, torch.ones_like(ids))
                runner.buffers[0].fill_(177)
                got = runner(bits, lambda buf, _: buf).cpu()
                wanted = torch.full_like(bank.cpu, 177)
                wanted[indices] = bank.cpu[indices]
                self.assertTrue(torch.equal(got, wanted), f"bad row {row}")
                self.assertEqual(runner.mask.sum().item(), len(set(indices)))
            with self.assertRaises(ValueError):
                runner(torch.ones(8, 1, device="cuda"), lambda *_: None)
            with torch.cuda.stream(torch.cuda.Stream()), self.assertRaises(RuntimeError):
                runner(bits, lambda *_: None)

    def test_probe_against_independent_hbm(self):
        shape = Shape(8, 128, 272, 2)
        bank = HostBank.wrap(random_bytes(shape.w13_shape, 100, pinned=True))
        routes = make_routes(shape, 191, "hot", 13, "cuda")
        probe = TrafficProbe(bank, routes, 47)
        expected = probe(bank.cpu.cuda(), 0).clone()
        self.assertGreater(expected.count_nonzero().item(), 0)
        for mode in ["uva", "copy", "active", "resident"]:
            run = W13Runner(bank, mode)
            self.assertTrue(torch.equal(expected, run(routes.packed, probe)))

    def test_layer_all_modes(self):
        self.exercise_layer(graph=False)

    def test_native_nvfp4_fc1(self):
        if torch.cuda.get_device_capability()[0] not in (10, 11, 12) or not hasattr(F, "scaled_mm"):
            self.skipTest("needs native NVFP4 scaled_mm")
        s = Shape(8, 256, 128, 2)
        data = random_bytes(s.w13_shape, 6, pinned=True)
        bank = HostBank.wrap(data)
        route = make_routes(s, 259, "hot", 2, "cuda")
        order = route.ids.cpu().flatten().argsort(stable=True)
        w = unpack_fp4(data)
        for split in [0, 192]:
            op = TorchFC1(s, route, 33, split)
            self.assertEqual(len(op.jobs), 2 if split == 0 else 4)
            # Compute the same projection from plain nibbles on the CPU.
            a = unpack_fp4(op.x.cpu())[order // s.top_k]
            expected = torch.cat(
                [block @ b.T for block, b in zip(a.split(route.counts), w, strict=True)]
            )
            for mode in MODES:
                with self.subTest(mode=mode, split=split):
                    runner = W13Runner(bank, mode, chunk_experts=2, merge="cat")
                    actual = runner(route.packed, op).cpu()
                    torch.testing.assert_close(actual, expected.bfloat16(), atol=1e-4, rtol=0.008)

    def test_layer_graph_replay_with_new_routes(self):
        self.exercise_layer(graph=True)

    def test_online_router_vs_same_input_fused_oracle(self):
        s = Shape(8, 64, 32, 2)
        bank = HostBank.wrap(random_bytes(s.w13_shape, 12, pinned=True))
        routes = make_routes(s, 29, "uniform", 9, "cuda")
        original = routes.packed.clone()
        routes.packed.zero_()  # The timed path must regenerate the routing.
        args = arguments(
            (
                "bench --backend flashinfer --routing online --modes uva active "
                "pipeline pipeline_copy --samples 2 --warmup 1 --chunk-experts 2 --graph"
            ).split()
        )
        case = {"results": []}
        api = (ToyOperators, "stub")
        with (
            patch("w13.operators.flashinfer_api", return_value=api),
            patch("w13.__main__.flashinfer_api", return_value=api),
            redirect_stdout(io.StringIO()),
        ):
            op = FlashLayer(s, routes, 9, True, "host", True)
            measure(bank, routes, op, args, args.modes, case)
        self.assertTrue(op.routed)
        self.assertTrue(torch.equal(original, routes.packed))
        self.assertEqual([r["mode"] for r in case["results"]], ["fused_uva", *args.modes])

    def exercise_layer(self, graph):
        shape = Shape(8, 64, 32, 2)
        t = 17
        w13 = random_bytes(shape.w13_shape, 1, pinned=True)
        w2 = random_bytes(shape.w2_shape, 2)
        x = unpack_fp4(random_bytes((t, shape.hidden // 2), 3))
        bits = [
            make_routes(shape, t, kind, 5, "cpu").packed for kind in ("uniform", "balanced", "hot")
        ]
        # Disjoint active sets exercise empty shards and a later slot becoming live.
        bits.append(bits[-1] + (6 << 16))
        reference = torch.stack([cpu_moe(x, w13, w2, b) for b in bits])
        bank = HostBank.wrap(w13)
        x_gpu, w2_gpu, packed = x.cuda(), w2.cuda(), bits[0].cuda()
        routes = [b.cuda() for b in bits]

        def consume(buf, first):
            return gpu_moe(x_gpu, buf, w2_gpu, packed, first)

        for mode in MODES:
            runner = W13Runner(bank, mode, chunk_experts=2)

            def forward(runner=runner):
                return runner(packed, consume)

            for _ in range(3):
                forward()
            torch.cuda.synchronize()
            step = _graph(forward) if graph else forward
            actual = []
            # Queue many invocations with no synchronization between them.
            for _ in range(3):
                for route in routes:
                    packed.copy_(route)
                    actual.append(step().clone())
            got = torch.stack(actual).cpu()
            with self.subTest(mode=mode, graph=graph):
                torch.testing.assert_close(got, reference.repeat(3, 1, 1), atol=2e-6, rtol=1e-4)
