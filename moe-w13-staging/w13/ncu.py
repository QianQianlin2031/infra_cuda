"""Collect kernel RX bytes for one step per mode with W2 held in device memory.

Use benchmark JSON for latency. Kernel counter reports cannot account for
copy-engine DMA, so the two explicit copy modes are deliberately excluded.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_METRIC = "ctc__rx_bytes_data_user.sum"
MODES = ("uva", "active", "resident")


def parse_csv(lines, metric):
    """Read NCU --page raw --csv --print-units base, rejecting partial results."""
    header = None
    launches = []
    for row in csv.reader(lines):
        if not row or row[0].startswith("=="):
            continue
        if "Kernel Name" in row and "ID" in row:
            if metric not in row:
                raise ValueError(f"{metric} missing. Query the metrics available on this GPU.")
            header = (row.index("ID"), row.index("Kernel Name"), row.index(metric))
            continue
        if header is None:
            continue
        i, k, m = header
        if len(row) <= max(header):
            raise ValueError(f"Truncated NCU row {row[:2]}")
        value = row[m].strip()
        if not row[i].strip():
            if value.lower() not in ("byte", "bytes", "b"):
                raise ValueError(f"Expected a byte counter with base units, got {value!r}")
            continue
        if not row[i].isdecimal() or not re.fullmatch(
            r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.0+)?", value
        ):
            raise ValueError(f"Invalid kernel ID or byte counter {row[i]!r}, {value!r}")
        count = int(value.split(".")[0].replace(",", ""))
        launches.append({"id": int(row[i]), "kernel": row[k], "bytes": count})
    if not launches:
        raise ValueError("No kernel counters. Check permissions, metric name and capture range.")
    ids = [entry["id"] for entry in launches]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate launch IDs. Expected a single process and one captured step.")
    return launches


def analyze(folder, metric):
    output = {"metric": metric, "modes": {}}
    basis = None
    for mode in MODES:
        run = json.loads((folder / f"{mode}.json").read_text(encoding="utf-8"))
        opt = run["options"]
        if (
            opt["command"] != "profile"
            or opt["modes"] != [mode]
            or opt["samples"] != 1
            or opt["w2"] != "hbm"
            or opt["graph"]
            or len(run["cases"]) != 1
        ):
            raise ValueError(f"{mode}: expected one eager profiling step with W2 in HBM")
        case = run["cases"][0]
        key = ({k: v for k, v in opt.items() if k != "modes"}, case["counts"], run["environment"])
        if basis is not None and key != basis:
            raise ValueError(
                "Profile cases differ. Recapture with the same environment and workload."
            )
        basis = key
        with (folder / f"{mode}.csv").open(encoding="utf-8-sig", newline="") as f:
            launches = parse_csv(f, metric)
        if mode == "active" and not any("stage_w13" in r["kernel"] for r in launches):
            raise ValueError("Missing active staging kernel. Check profiler filters.")
        total = sum(r["bytes"] for r in launches)
        predicted = case["model"]["predicted_w13_rx_bytes"][mode]
        output["modes"][mode] = {
            "kernel_rx_bytes": total,
            "modeled_w13_bytes": predicted,
            "launches": launches,
        }
        print(f"{mode:9} kernel RX {total:,} B    model W13 {predicted:,} B")
        for row in sorted(launches, key=lambda r: -r["bytes"])[:4]:
            if row["bytes"]:
                print(f"  {row['bytes']:>14,} B  {row['kernel'][:110]}")
    uva, active, resident = (output["modes"][m]["kernel_rx_bytes"] for m in MODES)
    if uva > 0:
        output["rx_reduction_vs_uva"] = 1 - active / uva
        print(f"Kernel RX reduction vs UVA {1 - active / uva:.2%}")
    if not uva or not active or resident > 0.05 * uva:
        print("Warning: zero or high control traffic. Check the metric and unrelated link usage.")
    (folder / "rx.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def commands(opts):
    for mode in MODES:
        base = opts.out / mode
        yield [
            "ncu",
            "--profile-from-start",
            "off",
            "--metrics",
            opts.metric,
            "--export",
            str(base),
            sys.executable,
            "-m",
            "w13",
            "profile",
            "--backend",
            opts.backend,
            "--shape",
            opts.shape,
            "--routing",
            "routed",
            "--w2",
            "hbm",
            "--host-memory",
            opts.host_memory,
            "--modes",
            mode,
            "--patterns",
            opts.pattern,
            "--tokens",
            str(opts.tokens),
            "--seed",
            str(opts.seed),
            "--json",
            str(base.with_suffix(".json")),
        ]
        yield [
            "ncu",
            "--import",
            str(base.with_suffix(".ncu-rep")),
            "--csv",
            "--page",
            "raw",
            "--print-units",
            "base",
            "--log-file",
            str(base.with_suffix(".csv")),
        ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Fresh capture folder")
    p.add_argument("--metric", default=DEFAULT_METRIC, help="A supported C2C RX byte count")
    p.add_argument("--backend", choices=["flashinfer", "traffic", "fc1"], default="flashinfer")
    p.add_argument("--shape", choices=["prefill", "small"], default="prefill")
    p.add_argument(
        "--pattern",
        choices=["uniform", "hot", "striped", "balanced", "boundary"],
        default="uniform",
    )
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--host-memory", choices=["pinned", "pageable"], default="pinned")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true")
    group.add_argument(
        "--analyze-only", action="store_true", help="Re-read existing JSON + raw CSV"
    )
    opts = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_]+\.sum", opts.metric):
        p.error("Supply a single aggregate byte count ending in .sum")
    if not opts.analyze_only:
        if not opts.dry_run:
            if shutil.which("ncu") is None:
                p.error("Install Nsight Compute CLI or add ncu to PATH")
            opts.out.mkdir(exist_ok=False, parents=True)
        for cmd in commands(opts):
            print(shlex.join(cmd), flush=True)
            if not opts.dry_run:
                subprocess.run(cmd, check=True)
    if not opts.dry_run:
        analyze(opts.out, opts.metric)


if __name__ == "__main__":
    main()
