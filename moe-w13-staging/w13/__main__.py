"""Run with python -m w13 from the moe-w13-staging directory."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from copy import copy
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import torch

from .bench import benchmark_mode, recommend, validate
from .operators import FlashLayer, TorchFC1, TrafficProbe, flashinfer_api, random_bytes
from .staging import MODES, SELECTIVE, SHARDED, HostBank, W13Runner, scratch_bytes
from .workload import PATTERNS, SHAPES, make_routes, traffic


def arguments(argv=None):
    p = argparse.ArgumentParser(description="Profile single-pass NVFP4 W13 staging")
    p.add_argument("command", choices=["plan", "bench", "profile"])
    p.add_argument("--backend", choices=["traffic", "fc1", "flashinfer"], default="traffic")
    p.add_argument("--routing", choices=["routed", "fused", "online"], default="routed")
    p.add_argument("--shape", choices=SHAPES, default="small")
    p.add_argument("--tokens", type=int, nargs="+")
    p.add_argument("--patterns", choices=PATTERNS, nargs="+", default=["uniform"])
    p.add_argument(
        "--tile",
        type=int,
        default=192,
        help="Traffic model, probe and optional FC1 split. Does not set library tiling.",
    )
    p.add_argument(
        "--split-fc1",
        action="store_true",
        help="Control only: launch separate scaled_mm calls for every --tile rows",
    )
    p.add_argument("--modes", nargs="+", choices=MODES)
    p.add_argument("--chunk-experts", type=int, help="Experts per EP window (serial / pipeline)")
    p.add_argument("--budget-mib", type=float, help="Cap only W13 staging/residency in HBM")
    p.add_argument("--host-memory", choices=["pinned", "pageable"], default="pinned")
    p.add_argument("--w2", choices=["host", "hbm"], default="host")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--samples", type=int)
    p.add_argument("--graph", action="store_true", help="Replay static CUDA graphs")
    p.add_argument("--json", type=Path, help="Save raw samples and metadata")
    args = p.parse_args(argv)
    dims = SHAPES[args.shape]
    profile = args.command == "profile"
    default = ["uva", "copy", "resident"]
    if args.routing != "fused":
        default.insert(2, "active")
    if args.modes is None:
        args.modes = default
    if args.tokens is None:
        args.tokens = [256 * dims.experts // dims.top_k]
    if args.chunk_experts is None:
        args.chunk_experts = dims.experts // 4
    if args.samples is None:
        args.samples = 1 if profile else 15
    if min(*args.tokens, args.tile, args.warmup, args.samples, args.chunk_experts) < 1:
        p.error("Counts and sizes must be positive")
    if not 0 <= args.seed < 2**63 - 4:
        p.error("Use a nonnegative 63-bit seed")
    if args.budget_mib is not None and not 0 <= args.budget_mib < float("inf"):
        p.error("Invalid W13 budget")
    for values in (args.tokens, args.modes, args.patterns):
        if len(set(values)) != len(values):
            p.error("Do not repeat tokens, patterns or modes")
    if profile and (len(args.modes) != 1 or len(args.tokens) != 1 or len(args.patterns) != 1):
        p.error("profile takes exactly one --modes value, pattern, and token count")
    if "boundary" in args.patterns and any(t * dims.top_k % dims.experts for t in args.tokens):
        p.error("boundary needs tokens * top_k divisible by experts")
    if args.routing == "fused" and set(args.modes).intersection((*SELECTIVE, *SHARDED)):
        p.error("Selective or sharded staging needs precomputed routing. Pass --routing routed.")
    if args.backend != "flashinfer" and args.routing != "routed":
        p.error("fused and online require FlashInfer")
    if args.backend == "traffic" and set(args.modes).intersection(SHARDED):
        p.error("traffic uses full banks only")
    if args.split_fc1 and args.backend != "fc1":
        p.error("--split-fc1 requires --backend fc1")
    if set(args.modes).intersection(SHARDED) and (
        args.chunk_experts >= dims.experts or dims.experts % args.chunk_experts
    ):
        p.error("--chunk-experts must be a proper divisor of the number of experts")
    if args.graph and args.host_memory == "pageable":
        p.error("Use pinned memory for graph capture")
    return args


def available_modes(args, shape):
    selected = []
    for mode in args.modes:
        n = scratch_bytes(mode, shape.experts, shape.row_bytes, args.chunk_experts)
        if args.budget_mib is None or n <= args.budget_mib * 2**20:
            selected.append(mode)
        else:
            print(f"Skipping {mode}: needs {n / 2**20:g} MiB of W13 buffers")
    if not selected:
        raise ValueError("No modes within W13 memory budget")
    return selected


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def identify(cmd):
    try:
        return subprocess.check_output(
            cmd, cwd=Path(__file__).parent, stderr=subprocess.DEVNULL, timeout=5, text=True
        ).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def environment(device):
    info = {
        "python": platform.python_version(),
        "os": platform.system(),
        "arch": platform.machine(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": device,
        "flashinfer": version("flashinfer-python"),
        "vllm": version("vllm"),
        "revision": identify(["git", "rev-parse", "HEAD"]),
    }
    if device == "cuda":
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        info.update(
            gpu=props.name,
            sm=f"{props.major}{props.minor}",
            sm_count=props.multi_processor_count,
            memory_bytes=props.total_memory,
            driver=identify(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
        )
    return info


def save(report, path):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)


def measure(bank, routes, op, args, modes, case):
    ref_op = op
    runs = [(mode, op, args) for mode in modes]
    if args.routing == "online":
        # Share inputs, logits, bias, scales, W2 and local slices by identity.
        # The fused operator is the correctness oracle and timing anchor.
        ref_op = copy(op)
        ref_op.routed = False
        ref_op.ops, ref_op.signature = flashinfer_api(False)
        if args.command == "bench":
            fused_args = copy(args)
            fused_args.routing = "fused"
            runs.insert(0, ("uva", ref_op, fused_args))
    reference = W13Runner(bank, "uva")(routes.packed, ref_op).clone()
    if args.backend == "flashinfer" and tuple(reference.shape) != (
        len(routes.ids),
        op.shape.hidden,
    ):
        raise AssertionError(f"Unexpected output shape {reference.shape}")
    if args.backend == "fc1" and tuple(reference.shape) != (
        routes.ids.numel(),
        2 * op.shape.intermediate,
    ):
        raise AssertionError(f"Unexpected FC1 output shape {reference.shape}")
    validate(reference, reference, args.backend)
    for mode, consumer, timing_args in runs:
        result = benchmark_mode(bank, routes, consumer, reference, mode, timing_args)
        if args.routing == "online" and timing_args.routing == "fused":
            mode = result["mode"] = "fused_uva"
        case["results"].append(result)
        if result["memory_pressure"]:
            print(f"  WARNING: possible memory pressure in {mode}. Rerun in a fresh process.")
        q = result["gpu_ms"]
        check = result["validation"]
        err = "exact" if check["exact"] else f"rel-L2 {check['rel_l2']:.5f}"
        print(
            f"  {mode:13} p50 {q['median']:8.3f} ms  p90 {q['p90']:8.3f} ms  "
            f"wall p50 {result['wall_ms']['median']:8.3f} ms  "
            f"W13 {result['w13_hbm_bytes'] / 2**20:6.0f} MiB  {err}",
            flush=True,
        )
    if args.command == "bench":
        case["suggested_mode"] = recommend(case["results"], args.backend)
        if case["suggested_mode"]:
            print(f"  Shortlist for retest: {case['suggested_mode']}")


@torch.inference_mode()
def run(args):
    shape = SHAPES[args.shape]
    device = "cpu" if args.command == "plan" else "cuda"
    modes = available_modes(args, shape)
    pinned = args.host_memory == "pinned"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Use CUDA PyTorch on an NVIDIA GPU, or run 'python -m w13 plan' on CPU")
    report = {
        "schema": 1,
        "environment": environment(device),
        "shape": asdict(shape),
        "options": {k: v for k, v in vars(args).items() if k != "json"},
        "cases": [],
    }
    print(json.dumps(report["environment"]), flush=True)
    if device == "cuda" and args.backend == "flashinfer":
        _, report["flashinfer_signature"] = flashinfer_api(args.routing != "fused")
        if args.routing == "online":
            _, report["fused_signature"] = flashinfer_api(False)
    if device == "cuda":
        bank = HostBank.wrap(random_bytes(shape.w13_shape, args.seed + 3, pinned=pinned))
    op = None
    for tokens in args.tokens:
        for pattern in args.patterns:
            routes = make_routes(shape, tokens, pattern, args.seed, device)
            model = traffic(shape, routes.counts, args.tile)
            case = {
                "tokens": tokens,
                "pattern": pattern,
                "counts": routes.counts,
                "model": model,
                "results": [],
            }
            report["cases"].append(case)
            print(
                f"{args.backend}/{args.routing} T={tokens} {pattern}  "
                f"active={model['active_experts']}  N={model['min_per_expert']}.."
                f"{model['max_per_expert']}  tiles={model['token_tiles']}  "
                f"modeled amplification={model['amplification']:.3f}x",
                flush=True,
            )
            if device == "cuda":
                if args.backend != "flashinfer":
                    op = None
                torch.cuda.empty_cache()
                if args.backend == "traffic":
                    op = TrafficProbe(bank, routes, args.tile)
                elif args.backend == "fc1":
                    op = TorchFC1(shape, routes, args.seed, args.tile if args.split_fc1 else 0)
                    case["fc1_gemms"] = len(op.jobs)
                elif op is None:
                    op = FlashLayer(
                        shape, routes, args.seed, args.routing != "fused", args.w2, pinned
                    )
                else:
                    op.set_routes(routes, args.seed)
                measure(bank, routes, op, args, modes, case)
            else:
                print(
                    "  Modeled W13 RX MiB:",
                    {m: model["predicted_w13_rx_bytes"][m] / 2**20 for m in modes},
                )
            save(report, args.json)
    return report


def main():
    args = arguments()
    if args.command == "plan" or not torch.cuda.is_available():
        return run(args)
    # Use a side stream for both eager and graph measurements.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        return run(args)


if __name__ == "__main__":
    main()
