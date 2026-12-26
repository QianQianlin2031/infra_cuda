"""Check before timing. All transfers apart from 'resident' stay inside the step."""

from __future__ import annotations

import math
import statistics
import time
from contextlib import nullcontext

import torch

from .staging import W13Runner
from .workload import select_experts


def summary(samples):
    ordered = sorted(samples)
    return {
        "median": statistics.median(ordered),
        "p90": ordered[math.ceil(len(ordered) * 0.90) - 1],
        "samples": samples,
    }


def validate(actual, reference, backend, *, rel_limit=0.01, peak_limit=0.02):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise AssertionError(f"Shape/dtype mismatch: {actual.shape}, {actual.dtype}")
    if backend == "traffic":
        if not torch.equal(reference, actual):
            raise AssertionError("Per-warp scan checksums differ from UVA")
        return {"exact": True}

    # Chunk the FP32 comparison so checking a long prefill does not require
    # additional full-sized FP32 copies of the entire output.
    if not actual.is_floating_point() or actual.ndim != 2 or not actual.numel():
        raise AssertionError("Expected a dense floating point MoE output")
    stats = []
    for a, b in zip(actual.split(512), reference.split(512), strict=True):
        a, b = a.float(), b.float()
        error = a - b
        stats.append(
            torch.stack((error.square().sum(), b.square().sum(), error.abs().max(), b.abs().max()))
        )
    stats = torch.stack(stats)
    sq, base_sq = stats[:, :2].sum(0).tolist()
    peak, base_peak = stats[:, 2:].amax(0).tolist()
    if not all(map(math.isfinite, (sq, base_sq, peak, base_peak))) or base_sq == 0:
        raise AssertionError("Nonfinite result or degenerate all-zero reference")
    rel, max_rel = math.sqrt(sq / base_sq), peak / base_peak
    if rel > rel_limit or max_rel > peak_limit:
        raise AssertionError(
            f"Output mismatch: relative L2={rel:.6g}, peak-normalized error={max_rel:.6g}"
        )
    return {"exact": peak == 0, "rel_l2": rel, "max_abs": peak, "peak_normalized": max_rel}


def _graph(step):
    # Called on a non-default stream after eager warmup, with fixed addresses.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = step()

    def replay():
        graph.replay()
        return result

    return replay


def timed_steps(step, label, samples, profile):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    end.synchronize()
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    gpu_ms, wall_ms = [], []
    with torch.cuda.profiler.profile() if profile else nullcontext():
        for index in range(samples):
            with torch.cuda.nvtx.range(f"{label}/step{index}"):
                t0 = time.perf_counter()
                start.record()
                step()
                end.record()
                end.synchronize()
                wall_ms.append((time.perf_counter() - t0) * 1000)
                gpu_ms.append(start.elapsed_time(end))
    if min(gpu_ms) <= 0:
        raise RuntimeError("Invalid CUDA event duration")
    reserved = torch.cuda.max_memory_reserved()
    return {
        "gpu_ms": summary(gpu_ms),
        "wall_ms": summary(wall_ms),
        "peak_torch_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": reserved,
        "free_before_bytes": free,
        "memory_pressure": free == 0 or reserved > total,
    }


def benchmark_mode(bank, routes, op, reference, mode, args):
    # In particular, on WDDM cached split blocks can push later modes beyond
    # the local device budget. Release unused segments *before* warmup, never
    # inside a forward or in the timed range.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    runner = W13Runner(
        bank, mode, args.chunk_experts, merge="cat" if args.backend == "fc1" else "sum"
    )
    packed = routes.packed if args.routing != "fused" else None

    def forward():
        if args.routing == "online":
            # Both mask and MoE consume this exact buffer. Keep its address
            # stable under replay and charge the extra write to the candidate.
            _, decision = select_experts(routes.logits, packed.size(1))
            packed.copy_(decision)
        return runner(packed, op)

    for _ in range(args.warmup):
        forward()
    torch.cuda.synchronize()
    step = _graph(forward) if args.graph else forward
    check = validate(step(), reference, args.backend)
    torch.cuda.synchronize()
    label = f"w13/{args.backend}/{args.routing}/{mode}/T{routes.packed.size(0)}"
    result = timed_steps(step, label, args.samples, args.command == "profile")
    result.update(mode=mode, validation=check, w13_hbm_bytes=runner.weight_bytes)
    # Check the final result too. Repeated slot reuse must not change semantics.
    validate(step(), reference, args.backend)
    torch.cuda.synchronize()
    return result


def recommend(rows, backend, margin=0.05):
    """Conservative per-case recommendation, not a generalized online policy."""
    indexed = {row["mode"]: row for row in rows}
    if (
        backend != "flashinfer"
        or "uva" not in indexed
        or any(r.get("memory_pressure") for r in rows)
    ):
        return None
    bases = [indexed[k] for k in ("fused_uva", "uva") if k in indexed]
    baseline = min(base["gpu_ms"]["median"] for base in bases)
    viable = [
        r
        for r in rows
        if r["mode"] not in ("resident", "uva", "fused_uva")
        and r["gpu_ms"]["median"] <= baseline * (1 - margin)
        and all(r["gpu_ms"]["p90"] <= b["gpu_ms"]["p90"] for b in bases)
        and all(r["wall_ms"]["median"] <= b["wall_ms"]["median"] for b in bases)
    ]
    return min(viable, key=lambda r: r["gpu_ms"]["median"], default=bases[0])["mode"]
