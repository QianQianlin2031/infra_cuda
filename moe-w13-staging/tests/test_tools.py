"""Dry-run the experiment matrix and validate the report/NCU parsers."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from w13 import ncu, suite
from w13.__main__ import arguments
from w13.bench import summary
from w13.report import export, rows
from w13.workload import SHAPES, traffic


def fixture(modes, command):
    args = arguments([command, "--backend", "flashinfer", "--w2", "hbm", "--modes", *modes])
    results = []
    for m in modes:
        timing = summary([{"uva": 10, "copy": 6, "active": 5, "resident": 2}[m]] * args.samples)
        results.append(
            {
                "mode": m,
                "gpu_ms": timing,
                "wall_ms": timing,
                "w13_hbm_bytes": 128 * 2**20,
                "peak_torch_bytes": 512 * 2**20,
                "validation": {"exact": True},
            }
        )
    counts = [256] * 64
    model = traffic(SHAPES["small"], counts, args.tile)
    return {
        "schema": 1,
        "options": vars(args),
        "environment": {"torch": "test"},
        "cases": [
            {
                "pattern": "uniform",
                "tokens": 2048,
                "counts": counts,
                "model": model,
                "results": results,
            }
        ],
    }


def ncu_lines(mode, count):
    name = "stage_w13" if mode == "active" else "bmm"
    return [
        "==PROF== Connected",
        f'"ID","Kernel Name","{ncu.DEFAULT_METRIC}"',
        '"","","byte"',
        f'"0","{name}","{count}"',
        '"1","helper, with comma","0"',
    ]


class ToolTests(unittest.TestCase):
    def test_all_suite_commands_parse(self):
        for target in ("gb300", "fc1", "traffic"):
            opts = suite.arguments(["--target", target, "--extended", "--out", "demo", "--graph"])
            plans = list(suite.jobs(opts))
            self.assertEqual(len({p for p, _ in plans}), len(plans))
            for filename, cmd in plans:
                args = arguments(cmd[3:])
                self.assertEqual(args.json, filename)
                self.assertIn("uva", args.modes)
                self.assertTrue(args.graph)
                self.assertEqual(args.command, "bench")
            if target == "gb300":
                self.assertEqual(arguments(plans[0][1][3:]).routing, "fused")
                self.assertEqual(arguments(plans[1][1][3:]).routing, "routed")
                self.assertIn("pipeline_copy", arguments(plans[-1][1][3:]).modes)
            opts.reverse = True
            for (_, fwd), (_, rev) in zip(plans, suite.jobs(opts), strict=True):
                self.assertEqual(arguments(fwd[3:]).modes[::-1], arguments(rev[3:]).modes)

    def test_csv_scope_and_speedup(self):
        data = fixture(["copy", "active", "uva"], "bench")
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / "bench.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            dest = Path(directory) / "summary.csv"
            export([path], dest)
            with dest.open(encoding="utf-8", newline="") as f:
                results = list(csv.DictReader(f))
            self.assertEqual(len(results), 3)
            self.assertEqual(float(results[1]["vs_uva"]), 2)
            self.assertEqual(float(results[1]["vs_copy"]), 1.2)
            self.assertEqual(float(results[1]["modeled_w13_rx_mib"]), 128)
            self.assertEqual(list(rows(fixture(["copy"], "bench")))[0]["vs_uva"], "")
            with self.assertRaises(ValueError):
                list(rows(fixture(["uva"], "profile")))

    def test_raw_ncu(self):
        valid = ncu_lines("active", "1,234.00")
        self.assertEqual(ncu.parse_csv(valid, ncu.DEFAULT_METRIC)[0]["bytes"], 1234)
        for bad in (
            [],
            valid[:-2],
            valid + valid[-1:],
            valid[:2] + ['"","","Gbyte"'] + valid[3:],
            ncu_lines("uva", "n/a"),
            ncu_lines("uva", "1.28"),
            ncu_lines("active", "1,2"),
        ):
            with self.assertRaises(ValueError):
                ncu.parse_csv(bad, ncu.DEFAULT_METRIC)
        with self.assertRaises(ValueError):
            ncu.parse_csv(valid, "missing.sum")

    def test_online_csv_has_two_anchors(self):
        data = fixture(["uva", "active"], "bench")
        data["options"]["routing"] = "online"
        results = data["cases"][0]["results"]
        results.insert(0, {**results[0], "mode": "fused_uva", "gpu_ms": summary([8])})
        row = list(rows(data))[-1]
        self.assertEqual(row["vs_fused_uva"], 1.6)
        self.assertEqual(row["vs_uva"], 2)

    def test_profile_capture_and_analysis(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            folder = Path(directory)
            opts = SimpleNamespace(
                out=folder,
                metric=ncu.DEFAULT_METRIC,
                shape="small",
                tokens=2048,
                backend="flashinfer",
                host_memory="pinned",
                pattern="uniform",
                seed=42,
            )
            cmds = list(ncu.commands(opts))
            self.assertEqual(len(cmds), 6)
            for capture in cmds[::2]:
                args = arguments(capture[capture.index("profile") :])
                self.assertEqual(args.samples, 1)
                self.assertEqual(args.w2, "hbm")
                self.assertNotIn("copy", args.modes)
            for mode, count in zip(ncu.MODES, [128, 64, 0], strict=True):
                (folder / f"{mode}.csv").write_text(
                    "\n".join(ncu_lines(mode, count)), encoding="utf-8"
                )
                (folder / f"{mode}.json").write_text(
                    json.dumps(fixture([mode], "profile")), encoding="utf-8"
                )
            result = ncu.analyze(folder, ncu.DEFAULT_METRIC)
            self.assertEqual(result["rx_reduction_vs_uva"], 0.5)
            data = fixture(["active"], "profile")
            data["options"]["seed"] += 1
            (folder / "active.json").write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                ncu.analyze(folder, ncu.DEFAULT_METRIC)
