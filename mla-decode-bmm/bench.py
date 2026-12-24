"""BF16 MLA value up-projection. Run with a CUDA build of PyTorch."""

import argparse
import importlib
import json
import math
import platform
import statistics
from pathlib import Path

import torch


K, N = 512, 128
MIB = 1024**2


def bmm(x, w, out):
    # Token-major X and Y, head-major W. Transposes are views.
    torch.bmm(x.transpose(0, 1), w, out=out.transpose(0, 1))


def make_weights(heads, pool_mib, layout):
    # Mimic a contiguous [out, in] kv_b_proj, where each head stores K_nope then V.
    v_bytes = heads * N * K * 2
    copies = max(2, math.ceil(pool_mib * MIB / v_bytes))
    raw = torch.randn(copies, heads, 2 * N, K, device="cuda", dtype=torch.bfloat16)
    v = raw[:, :, N:, :].mul_(1 / math.sqrt(K))
    if layout == "packed":
        v = v.contiguous()  # Done once, outside timing. Only the head stride changes.
    return v.transpose(-1, -2).unbind(0)


def reference(x, w):
    return torch.einsum("mhk,hkn->mhn", x.float(), w.float())


def check(out, expected):
    actual = out.float()
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-3)
    err = actual - expected
    rel = err.norm() / expected.norm().clamp_min(1e-12)
    return {"max_abs": err.abs().max().item(), "rel_l2": rel.item()}


def capture(op, x, weights, out, calls):
    # Warm up the library / extension on the same non-default stream.
    for _ in range(5):
        op(x, weights[0], out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for i in range(calls):
            op(x, weights[i % len(weights)], out)
    return graph


def run_case(ops, x, pool, args):
    tokens, heads, _ = x.shape
    # Equal graph lengths for both modes. End exactly on the last buffer.
    calls = math.ceil(64 / len(pool)) * len(pool)
    modes = {"same": pool[:1], "rotate": pool}
    if args.mode != "both":
        modes = {args.mode: modes[args.mode]}
    out = x.new_empty((tokens, heads, N))
    inputs = [x]
    if args.check_only:
        # Zeros catch stale results. A different basis vector per row catches stride bugs.
        basis = torch.zeros_like(x)
        rows = torch.arange(tokens * heads, device=x.device)
        basis.view(-1, K)[rows, (rows * 37 + K - 1) % K] = 1
        inputs.extend([torch.zeros_like(x), basis])
    for data in inputs:
        ref = reference(data, pool[0])
        for op in ops.values():
            out.fill_(float("nan"))
            op(data, pool[0], out)
            check(out, ref)
    if args.check_only:
        print(f"H={heads} M={tokens} eager check passed")
        return []

    graphs, errors, samples = {}, {}, {}
    for mode, weights in modes.items():
        expected = reference(x, weights[-1])
        for name, op in ops.items():
            key = (mode, name)
            graph = capture(op, x, weights, out, calls)
            out.fill_(float("nan"))
            graph.replay()
            errors[key] = check(out, expected)
            graphs[key] = graph
            samples[key] = []

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    # Reverse the order every round. Prime each mode separately before measuring it.
    keys = list(graphs)
    for _ in range(args.samples):
        for key in keys:
            graph = graphs[key]
            graph.replay()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples[key].append(round(start.elapsed_time(end) * 1000 / calls, 5))
        keys.reverse()

    results = []
    for (mode, name), values in samples.items():
        median = statistics.median(values)
        p90 = sorted(values)[math.ceil(0.9 * len(values)) - 1]
        weights = modes[mode]
        print(f"H={heads:3} M={tokens:2} {mode:6} {name:12} "
              f"median={median:8.3f} us  p90={p90:8.3f} us")
        results.append(dict(
            heads=heads, tokens=tokens, mode=mode, op=name, calls_per_graph=calls,
            weights=len(weights), useful_v_mib=len(weights) * heads * N * K * 2 / MIB,
            w_stride=list(weights[0].stride()), median_us=median, p90_us=p90,
            **errors[(mode, name)], samples_us=values,
        ))
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, nargs="+", default=[16, 128])
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--mode", choices=["both", "same", "rotate"], default="both")
    parser.add_argument("--layout", choices=["kv", "packed"], default="kv")
    parser.add_argument("--pool-mib", type=int, help="Rotating V weight pool, excludes K_nope")
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate", help="Python module providing run(x, w, out)")
    parser.add_argument("--check-only", action="store_true", help="Eager checks on random, zero and one-hot inputs")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if min(*args.heads, *args.tokens, args.samples) < 1 or (
        args.pool_mib is not None and args.pool_mib < 1
    ):
        parser.error("heads, tokens, samples and pool-mib must be positive")
    if not torch.cuda.is_available():
        parser.error("Use a CUDA-enabled PyTorch environment with an NVIDIA GPU.")

    props = torch.cuda.get_device_properties(0)
    l2 = getattr(props, "L2_cache_size", 0)
    pool_mib = args.pool_mib or max(128, math.ceil(3 * l2 / MIB))
    if args.check_only or args.mode == "same":
        pool_mib = 1
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    ops = {"torch.bmm": bmm}
    if args.candidate:
        ops["candidate"] = importlib.import_module(args.candidate).run
    meta = dict(
        gpu=props.name, cc=f"{props.major}.{props.minor}", sm_count=props.multi_processor_count,
        l2_bytes=l2, torch=torch.__version__, cuda=torch.version.cuda,
        os=platform.system(), arch=platform.machine(), python=platform.python_version(),
        bf16_reduced_precision=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        args={k: v for k, v in vars(args).items() if k != "json"},
    )
    print(json.dumps(meta, ensure_ascii=False))
    rows = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for heads in args.heads:
            pool = make_weights(heads, pool_mib, args.layout)
            for tokens in args.tokens:
                x = torch.randn(tokens, heads, K, device="cuda", dtype=torch.bfloat16)
                rows.extend(run_case(ops, x, pool, args))
            del pool
    stream.synchronize()
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"meta": meta, "results": rows}, indent=2) + "\n",
                             encoding="utf-8")


if __name__ == "__main__":
    main()
