"""Turn one or more benchmark JSON files into a per-case CSV, without pooling runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def speedup(indexed, baseline, timing):
    if baseline not in indexed:
        return ""
    return round(indexed[baseline]["gpu_ms"]["median"] / timing["median"], 4)


def rows(report, source=""):
    if report.get("schema") != 1 or report["options"]["command"] != "bench":
        raise ValueError(f"{source}: expected a benchmark JSON, not a profile or plan")
    opt, env = report["options"], report["environment"]
    for case in report["cases"]:
        indexed = {r["mode"]: r for r in case["results"]}
        model = case["model"]
        for mode, r in indexed.items():
            timing, check = r["gpu_ms"], r["validation"]
            model_mode = "uva" if mode == "fused_uva" else mode

            yield {
                "file": source,
                "revision": env.get("revision"),
                "gpu": env.get("gpu"),
                "torch": env["torch"],
                "flashinfer": env.get("flashinfer"),
                "backend": opt["backend"],
                "routing": opt["routing"],
                "w2": opt["w2"] if opt["backend"] == "flashinfer" else "",
                "host_memory": opt["host_memory"],
                "graph": opt["graph"],
                "shape": opt["shape"],
                "seed": opt["seed"],
                "tokens": case["tokens"],
                "pattern": case["pattern"],
                "active_experts": model["active_experts"],
                "model_tile": model["token_tile"],
                "model_amplification": round(model["amplification"], 4),
                "split_fc1": opt.get("split_fc1", False),
                "fc1_gemms": case.get("fc1_gemms", ""),
                "mode": mode,
                "chunk_experts": opt["chunk_experts"],
                "modeled_w13_rx_mib": model["predicted_w13_rx_bytes"][model_mode] / 2**20,
                "w13_hbm_mib": r["w13_hbm_bytes"] / 2**20,
                "torch_peak_mib": round(r["peak_torch_bytes"] / 2**20, 2),
                "torch_reserved_mib": round(r["peak_reserved_bytes"] / 2**20, 2)
                if "peak_reserved_bytes" in r
                else "",
                "free_before_mib": round(r["free_before_bytes"] / 2**20, 2)
                if "free_before_bytes" in r
                else "",
                "memory_pressure": r.get("memory_pressure", ""),
                "samples": len(timing["samples"]),
                "gpu_p50_ms": round(timing["median"], 5),
                "gpu_p90_ms": round(timing["p90"], 5),
                "wall_p50_ms": round(r["wall_ms"]["median"], 5),
                "vs_uva": speedup(indexed, "uva", timing),
                "vs_fused_uva": speedup(indexed, "fused_uva", timing),
                "vs_copy": speedup(indexed, "copy", timing),
                "exact": check["exact"],
                "relative_l2": check.get("rel_l2", ""),
                "peak_normalized": check.get("peak_normalized", ""),
                "shortlist_for_retest": case.get("suggested_mode") == mode,
            }


def export(paths, output):
    collected = []
    for path in paths:
        collected.extend(rows(json.loads(path.read_text(encoding="utf-8")), path.name))
    if not collected:
        raise ValueError("No completed cases")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(collected[0]))
        writer.writeheader()
        writer.writerows(collected)
    print(f"Saved {len(collected)} per-mode rows in {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.resolve() in [x.resolve() for x in args.inputs]:
        p.error("Choose a separate path for the CSV")
    export(args.inputs, args.out)


if __name__ == "__main__":
    main()
