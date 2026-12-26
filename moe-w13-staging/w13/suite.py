"""Run controlled comparisons in fresh processes, on one visible GPU."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .report import export


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=["gb300", "fc1", "traffic"], default="gb300")
    p.add_argument("--shape", choices=["prefill", "small"])
    p.add_argument(
        "--extended",
        action="store_true",
        help="Add token sweep, boundary, scalar, sharding and placement controls",
    )
    p.add_argument("--out", type=Path, help="Fresh output directory. Default runs/<target>-<time>")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--host-memory", choices=["pinned", "pageable"], default="pinned")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--reverse", action="store_true", help="Reverse mode order to check for drift")
    p.add_argument("--dry-run", action="store_true", help="Just print the comparison commands")
    opts = p.parse_args(argv)
    if opts.shape is None:
        opts.shape = "prefill" if opts.target == "gb300" else "small"
    if opts.out is None:
        opts.out = Path("runs") / f"{opts.target}-{datetime.now():%Y%m%d-%H%M%S}"
    if opts.graph and opts.host_memory == "pageable":
        p.error("Use pinned memory with --graph")
    if opts.samples < 1 or opts.warmup < 1 or not 0 <= opts.seed < 2**63 - 4:
        p.error("Invalid samples, warmup or seed")
    return opts


def jobs(opts):
    fi = opts.target == "gb300"
    backend = "flashinfer" if fi else opts.target
    t = 8192 if opts.shape == "prefill" else 2048
    base = [
        sys.executable,
        "-m",
        "w13",
        "bench",
        "--shape",
        opts.shape,
        "--backend",
        backend,
        "--host-memory",
        opts.host_memory,
        "--seed",
        str(opts.seed),
        "--warmup",
        str(opts.warmup),
        "--samples",
        str(opts.samples),
    ]
    if opts.graph:
        base.append("--graph")

    def job(key, modes, *, tokens=(t,), patterns=("uniform", "hot"), extra=()):
        path = opts.out / (key + ".json")
        order = modes[::-1] if opts.reverse else modes
        args = [
            *base,
            "--tokens",
            *map(str, tokens),
            "--patterns",
            *patterns,
            "--modes",
            *order,
            *extra,
            "--json",
            str(path),
        ]
        return path, args

    standard = ["uva", "copy", "active", "resident"]
    # Each job has its own UVA. Never cross-compare fused and pre-routed timings.
    if fi:
        yield job("01-fused", ["uva", "copy", "resident"], extra=("--routing", "fused"))
    yield job("02-routed", standard)
    if not opts.extended:
        return
    yield job("03-sweep", standard, tokens=(t // 2, 3 * t // 4), patterns=("uniform",))
    yield job("04-boundary", standard, tokens=(3 * t // 4,), patterns=("balanced", "boundary"))
    yield job("05-ablation", ["uva", "copy", "scalar", "active"])
    if fi:
        yield job("06-w2-hbm", standard, extra=("--w2", "hbm"))
        yield job("06b-online", standard, extra=("--routing", "online"))
    if backend == "fc1":
        yield job(
            "06-split-fc1",
            standard,
            tokens=(3 * t // 4,),
            patterns=("balanced", "boundary"),
            extra=("--split-fc1",),
        )
    if backend != "traffic":
        yield job(
            "07-shards",
            ["uva", "copy", "active", "serial", "pipeline", "pipeline_copy"],
            patterns=("uniform", "hot", "striped"),
        )


def main():
    opts = arguments()
    if not opts.dry_run:
        opts.out.mkdir(parents=True, exist_ok=False)
    completed = []
    for path, command in jobs(opts):
        print(shlex.join(command), flush=True)
        if not opts.dry_run:
            subprocess.run(command, check=True)
            completed.append(path)
            # Preserve earlier controls even when a later experimental EP call fails.
            export(completed, opts.out / "summary.csv")


if __name__ == "__main__":
    main()
