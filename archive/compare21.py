"""Paired generator comparison and single-thread CPU forward timing."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from . import geometry21 as g, geometry21_data, organic16
from .organic16_mesh import check


def paired(rows, left, right):
    """Resample whole matched designs. Invalid predictions remain in the denominator."""
    values = []
    failures = [0, 0]
    for row in rows:
        pair = []
        for i, key in enumerate((left, right)):
            item = row[key]
            failed = "failure" in item
            failures[i] += int(failed)
            score = 0.0 if failed else float(item["iou"])
            check(0 <= score <= 1, "invalid material overlap")
            pair.append(score)
        values.append(pair)
    check(bool(values), "no matched designs")
    x = np.asarray(values)
    delta = x[:, 1] - x[:, 0]
    rng = np.random.default_rng(21)
    means = np.concatenate([rng.choice(delta, (100, len(delta))).mean(axis=1) for _ in range(100)])
    return dict(
        order=[left, right],
        designs=len(x),
        failed=failures,
        mean=x.mean(axis=0).tolist(),
        median=np.median(x, axis=0).tolist(),
        wins=[int((delta < -1e-9).sum()), int((delta > 1e-9).sum())],
        ties=int((np.abs(delta) <= 1e-9).sum()),
        second_minus_first=float(delta.mean()),
        paired_bootstrap_95=np.quantile(means, [0.025, 0.975]).tolist(),
    )


def compare(report):
    rows = report["rows"]
    if rows and "methods" in rows[0]:
        methods = [r["methods"] for r in rows]
        return dict(
            refined=paired(methods, "joint", "large_joint"),
            network=paired(methods, "network", "large_network"),
        )
    check(
        len({r["project"] for r in rows}) == len(rows), "expected one external design per project"
    )
    methods = [{c["name"]: c for c in r["candidates"]} for r in rows]
    check(
        methods and all({"small", "large"} <= m.keys() for m in methods),
        "both generator predictions required",
    )
    result = dict(refined=paired(methods, "small", "large"))
    if any("previous" in m for m in methods):
        check(all("previous" in m for m in methods), "incomplete baseline")
        result["baseline"] = paired(methods, "previous", "small")
    return result


@torch.inference_mode()
def timing(paths):
    torch.set_num_threads(1)
    _, _, a = geometry21_data.example(0, test=True)
    x, mask, _ = g.observe(a, ("points", "views"))
    inputs = (torch.from_numpy(x[None]), torch.from_numpy(mask[None]))
    models = {key: g.load(path) for key, path in paths.items()}
    samples = {key: [] for key in paths}
    for i in range(220):
        for key in list(models) if i % 2 else reversed(models):
            start = perf_counter_ns()
            models[key](*inputs)
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= 20:
                samples[key].append(elapsed)
    result = {}
    for key, m in models.items():
        check(m.size == key, "mismatched model size")
        result[key] = dict(
            trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
            checkpoint_bytes=paths[key].stat().st_size,
            median_ms=float(np.median(samples[key])),
            p95_ms=float(np.quantile(samples[key], 0.95)),
        )
    return dict(
        scope="Single CPU thread, batch one, 20 warmups and 200 alternating forward calls per model on one synthetic input. Excludes preprocessing, decoding, geometry and file operations.",
        torch=str(torch.__version__),
        models=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    for key in ("small", "large"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    report = json.loads(args.report.read_text())
    result = compare(dict(rows=report) if isinstance(report, list) else report)
    if args.small or args.large:
        if not (args.small and args.large):
            parser.error("supply both checkpoints")
        paths = dict(small=args.small, large=args.large)
        if isinstance(report, dict) and "checkpoints" in report:
            for name, path in paths.items():
                check(
                    organic16.digest(path.read_bytes()) == report["checkpoints"][name],
                    "timing checkpoint differs from scored checkpoint",
                )
        result["timing"] = timing(paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    check(not args.output.exists(), "choose a fresh output")
    organic16.write(args.output, result)
