"""Independent consumers for link diagnostics and real FlashInfer MoE."""

from __future__ import annotations

import importlib
import inspect

import torch
import torch.nn.functional as F

from .cuda import launch
from .staging import CHUNK_BYTES, HostBank
from .workload import ROUTE_SCALE, tile_schedule


def random_bytes(shape, seed, device="cpu", pinned=False):
    rng = torch.Generator(device=device).manual_seed(seed)
    data = torch.empty(shape, dtype=torch.uint8, device=device, pin_memory=pinned)
    return data.random_(0, 256, generator=rng)


def scales(shape, device):
    # Uniform E4M3 scale 2^-4. Constant scales are invariant under SF swizzles.
    return torch.full(shape, 0x18, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)


class TrafficProbe:
    """One full-bank consumer. Duplicate reads are intentional in this probe."""

    def __init__(self, bank, routes, tile):
        ids = tile_schedule(routes.counts, tile)
        if len(ids) > 65535:
            raise ValueError("Too many probe tiles for grid.y")
        self.ids = torch.tensor(ids, device=bank.view.device, dtype=torch.int32)
        self.experts = bank.cpu.size(0)
        self.row_vecs = bank.row_bytes // 16
        self.blocks = (bank.row_bytes + CHUNK_BYTES - 1) // CHUNK_BYTES
        self.out = torch.empty(
            (len(ids), self.blocks, 8), device=bank.view.device, dtype=torch.int32
        )

    def __call__(self, w13, first):
        if first or w13.shape[0] != self.experts:
            raise ValueError("traffic does not simulate expert-parallel reductions")
        launch("scan_w13", self.blocks, self.ids.numel(), w13, self.ids, self.out, self.row_vecs)
        return self.out


class TorchFC1:
    """A real NVFP4 gate/up projection, one scaled_mm per nonempty expert.

    Grouping is prepared once. No activation, W2 or router reduction here.
    A nonzero split is a control that manually partitions the token dimension,
    independent of the library's own internal GEMM tiling.
    """

    def __init__(self, shape, routes, seed, split=0):
        if not hasattr(F, "scaled_mm") or not hasattr(torch, "float4_e2m1fn_x2"):
            raise RuntimeError("fc1 needs torch.nn.functional.scaled_mm with NVFP4 support")
        t, k = routes.ids.shape
        device = routes.ids.device
        h, n = shape.hidden, 2 * shape.intermediate
        if h % 64 or n % 128 or split < 0:
            raise ValueError("fc1 needs K aligned to 64 and N aligned to 128, split >= 0")
        self.shape = shape
        self.x = random_bytes((t, h // 2), seed + 1, device=device)
        # Row order of the returned matrix is (expert, then token).
        order = routes.ids.flatten().argsort(stable=True) // k
        grouped = self.x.index_select(0, order).view(torch.float4_e2m1fn_x2)
        # Uniform block scales are invariant to cuBLAS' swizzle. Round rows up
        # to multiples of 128; K/16 is already a multiple of four.
        cap = max(routes.counts)
        cap = min(cap, split) if split else cap
        sf = scales((((cap + 127) // 128) * 128 * (h // 16),), device)
        self.w_sf = scales((shape.experts, n * (h // 16)), device)
        self.jobs = []
        self.offsets = [0]
        start = 0
        for e, count in enumerate(routes.counts):
            for offset in range(0, count, split or max(1, count)):
                length = min(count - offset, split or count)
                x = grouped.narrow(0, start + offset, length)
                padded = (length + 127) // 128 * 128
                self.jobs.append((e, x, sf[: padded * (h // 16)], self.w_sf[e]))
            start += count
            self.offsets.append(len(self.jobs))

    def __call__(self, w13, first):
        start, stop = self.offsets[first], self.offsets[first + len(w13)]
        if start == stop:
            # A shard without routed tokens still participates in event ordering.
            return self.x.new_empty((0, 2 * self.shape.intermediate), dtype=torch.bfloat16)
        weights = w13.view(torch.float4_e2m1fn_x2)
        recipe = F.ScalingType.BlockWise1x16
        swizzle = F.SwizzleType.SWIZZLE_32_4_4
        outputs = [
            F.scaled_mm(
                a,
                weights[e - first].T,
                a_sf,
                recipe,
                b_sf,
                recipe,
                swizzle,
                swizzle,
                output_dtype=torch.bfloat16,
            )
            for e, a, a_sf, b_sf in self.jobs[start:stop]
        ]
        return torch.cat(outputs, dim=0)


def flashinfer_call(fused, routes, x, x_sf, bias, weights, shape, first, routed):
    """Build the public pre-routed or fused FP4 invocation.

    Pre-routed scores already include the global scaling factor. Sharding only
    changes the expert window; all shards receive identical packed scores.
    """
    w13, w13_sf, w2, w2_sf, one = weights
    options = {
        "hidden_states": x,
        "hidden_states_scale": x_sf,
        "gemm1_weights": w13,
        "gemm1_weights_scale": w13_sf,
        "gemm1_bias": None,
        "gemm1_alpha": None,
        "gemm1_beta": None,
        "gemm1_clamp_limit": None,
        "gemm2_weights": w2,
        "gemm2_weights_scale": w2_sf,
        "gemm2_bias": None,
        "output1_scale_scalar": one,
        "output1_scale_gate_scalar": one,
        "output2_scale_scalar": one,
        "num_experts": shape.experts,
        "top_k": shape.top_k,
        "intermediate_size": shape.intermediate,
        "local_expert_offset": first,
        "local_num_experts": w13.shape[0],
        "do_finalize": True,
    }
    if routed:
        result = fused.trtllm_fp4_block_scale_routed_moe(
            topk_ids=routes.packed,
            routing_bias=None,
            routed_scaling_factor=None,
            n_group=0,
            topk_group=0,
            routing_method_type=1,
            **options,
        )
    else:
        result = fused.trtllm_fp4_block_scale_moe(
            routing_logits=routes.logits,
            routing_bias=bias,
            routed_scaling_factor=ROUTE_SCALE,
            n_group=1,
            topk_group=1,
            routing_method_type=2,
            **options,
        )
    return result[0] if isinstance(result, (list, tuple)) else result


def flashinfer_api(routed):
    try:
        module = importlib.import_module("flashinfer.fused_moe")
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import flashinfer.fused_moe. Use your working NVFP4 FlashInfer environment "
            "for the full layer. The fc1 and traffic experiments do not import FlashInfer."
        ) from exc
    name = "trtllm_fp4_block_scale" + ("_routed" if routed else "") + "_moe"
    if not hasattr(module, name):
        fallback = " Use --routing fused for the full-copy control." if routed else ""
        raise RuntimeError(f"Missing FlashInfer entry point {name}.{fallback}")
    return module, str(inspect.signature(getattr(module, name)))


class FlashLayer:
    """Synthetic single GPU FP4 gate/up + activation + down + finalization."""

    def __init__(self, shape, routes, seed, routed, w2_location, pinned):
        self.ops, self.signature = flashinfer_api(routed)
        self.shape = shape
        self.routed = routed
        self.parts = {}
        e, h, i = shape.experts, shape.hidden, shape.intermediate
        dev = routes.packed.device
        self.set_routes(routes, seed)
        self.bias = torch.zeros(e, device=dev, dtype=torch.float32)
        self.one = torch.ones(e, device=dev, dtype=torch.float32)
        self.w13_sf = scales((e, 2 * i, h // 16), dev)
        self.w2_sf = scales((e, h, i // 16), dev)
        w2 = random_bytes(shape.w2_shape, seed + 2, pinned=pinned)
        if w2_location == "host":
            self.w2_bank = HostBank.wrap(w2)
            self.w2 = self.w2_bank.view
        else:
            self.w2 = w2.to(dev)

    def set_routes(self, routes, seed):
        self.routes = routes
        t, h = routes.packed.size(0), self.shape.hidden
        dev = routes.packed.device
        self.x = random_bytes((t, h // 2), seed + 1, device=dev)
        self.x_sf = scales((t, h // 16), dev)

    def __call__(self, w13, first):
        count = w13.size(0)
        if not self.routed and (first or count != self.shape.experts):
            raise ValueError("The fused track only accepts full banks")
        key = first, count
        if key not in self.parts:
            region = slice(first, first + count)
            self.parts[key] = tuple(x[region] for x in (self.w13_sf, self.w2, self.w2_sf, self.one))
        return flashinfer_call(
            self.ops,
            self.routes,
            self.x,
            self.x_sf,
            self.bias,
            (w13, *self.parts[key]),
            self.shape,
            first,
            self.routed,
        )
