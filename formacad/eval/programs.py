"""Frozen all-attempt comparisons. Camera-only inference, with private per-case evidence."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from archive.rule53 import stock_family as original
from formacad.data import camera, programs
from formacad.data.private_io import private_output, read_unique
from formacad.eval import mixed_review
from formacad.kernel import program
from formacad.kernel.axial_program import bounds, require
from formacad.solvers import program_fit, stock_family

SEEDS = (5501, 5502, 5503)
NOISE = (10, 30, 50)
FIXED = [["box", 80.0, 80.0, 36.0], ["through", "top", 0.0, 0.0, 25.0], ["move", 0.0, 0.0, 0.0]]


def cases():
    for i in range(192):
        group = mixed_review.GROUPS[i // 64]
        target, anchor, edit = mixed_review.example(group, i % 64, 5300000)
        code = program.from_legacy(target)
        yield "anchor10", group, code, anchor, edit
        tri = program.triangles(code)
        for level in NOISE:
            yield (
                f"mixed{level}",
                group,
                code,
                programs.capture(tri, 5600000 + i, level / 100),
                edit,
            )
    for i in range(5500002, 5500098):
        code, tri = programs.sample(i, held=True)
        for level in NOISE:
            yield f"held{level}", code[0][0], code, programs.capture(tri, i, level / 100), None


def frozen_panel(directory):
    """Materialize once for byte-identical cameras across initialization and retry."""
    if not directory.exists():
        private_output(directory)
        for index, (label, group, truth, obs, edit) in enumerate(cases()):
            np.savez(
                directory / f"{index:04d}.npz",
                metadata=json.dumps([label, group, truth, edit]),
                **obs,
            )
        checks = [
            hashlib.sha256((directory / f"{i:04d}.npz").read_bytes()).hexdigest()
            for i in range(1056)
        ]
        (directory / "seal.json").write_text(json.dumps(checks))
    checks = read_unique(directory / "seal.json")
    require(len(checks) == 1056, "incomplete evaluation panel")
    for i, expected in enumerate(checks):
        path = directory / f"{i:04d}.npz"
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "changed frozen capture")
        with np.load(path, allow_pickle=False) as data:
            label, group, truth, edit = json.loads(str(data["metadata"]))
            obs = {key: data[key] for key in camera.CAMERA_FIELDS}
        camera.validate_observation(obs)
        yield label, group, truth, obs, edit


def blocks(code):
    """Discrete typed multiset. A repeat belongs to its preceding cut."""
    groups = defaultdict(list)
    rows = []
    for row in code:
        if row[0] in program.PATTERNS:
            rows[-1].append(row)
        else:
            rows.append([row])
    for block in rows:
        key, dims = [], {}
        for op, *args in block:
            key.append(op)
            for name, value in zip(program.SPEC[op], args, strict=True):
                if name in ("face", "count"):
                    key.append(value)
                else:
                    if name == "depth":
                        key.append(value == 0)
                    dims[f"{op}.{name}"] = value
        groups[tuple(key)].append(dims)
    return groups


def errors(expected, actual):
    left, right = blocks(expected), blocks(actual)
    if {k: len(v) for k, v in left.items()} != {k: len(v) for k, v in right.items()}:
        return None
    result = defaultdict(list)
    for key, rows in left.items():
        names = list(rows[0])
        a, b = (np.array([[row[n] for n in names] for row in data]) for data in (rows, right[key]))
        diff = abs(a[:, None, :] - b[None, :, :])
        ix, iy = linear_sum_assignment(diff.sum(2))
        for name, column in zip(names, diff[ix, iy].T, strict=True):
            result[name].extend(column.tolist())
    return dict(result)


def change(code, edit):
    result = copy.deepcopy(code)
    pos = program.SPEC[result[0][0]].index(edit["field"]) + 1
    result[0][pos] += edit["delta_mm"]
    return result


def close(diff):
    return diff is not None and all(v <= 1 for values in diff.values() for v in values)


def spans(shape):
    low, high = bounds(shape)
    return high - low


def score(truth, candidate, edit, target_spans=None):
    record = dict(executable=False, exact=False, reopened=False, complete=False, errors={})
    if candidate is None:
        return record
    try:
        shape = program.build(candidate)
        record["executable"] = True
        if target_spans is not None:
            record["span_error_mm"] = abs(spans(shape) - target_spans).tolist()
        diff = errors(truth, candidate)
        record.update(exact=diff is not None, errors=diff or {})
        with TemporaryDirectory() as folder:
            program.reopen(shape, Path(folder) / "source.step")
            if edit:
                edited = change(candidate, edit)
                program.roundtrip(edited, Path(folder) / "edited.step")
                if not close(errors(change(truth, edit), edited)):
                    return dict(record, reopened=True)
        record.update(reopened=True, complete=close(diff))
    except Exception as exc:
        # CAD errors and refusals count. Store only the class, never exception text.
        record["failure"] = type(exc).__name__
    return record


def descriptor(obs):
    """Six 8x8 grids each of ray support and signed metric depth, plus frame scale."""
    pitch = np.atleast_1d(obs["pitch_mm"]).astype("f4")
    grids = []
    for prefix in camera.VIEWS:
        for name, scale in (("mask", 1), ("depth_mm", 0.03)):
            value = np.asarray(obs[prefix + name], dtype="f4").reshape(len(pitch), 3, 8, 8, 8, 8)
            grids.append(value.mean((3, 5)).reshape(len(pitch), -1) * scale)
    return np.column_stack([*grids, pitch * 3])


def nearest(directory, count, queries):
    # Exhaustive Euclidean search, streamed to bound memory. Transfer relative
    # placement using the new camera origin. No target program enters retrieval.
    q = np.vstack([descriptor(obs) for obs in queries])
    best = np.full(len(q), np.inf)
    found = [None] * len(q)
    seen = 0
    for codes, views in programs.shards(directory):
        if seen == count:
            break
        require(seen + len(codes) <= count, "unexpected shard boundary")
        for code in codes:
            ops = {row[0] for row in code}
            require(not any(set(pair) <= ops for pair in programs.HELD), "held pairing leaked")
        x = descriptor(views)
        distances = (x * x).sum(1) - 2 * (q @ x.T)
        for j, i in enumerate(distances.argmin(1)):
            if distances[j, i] < best[j]:
                best[j] = distances[j, i]
                code = copy.deepcopy(codes[i])
                shift = queries[j]["center_mm"] - views["center_mm"][i]
                code[-1][1:] = (np.asarray(code[-1][1:]) + shift).tolist()
                found[j] = code
        seen += len(codes)
    require(seen == count, "incomplete retrieval bank")
    return found


def box(obs):
    spans, center = camera.measure(obs)
    code = copy.deepcopy(FIXED)
    code[0][1:] = spans.tolist()
    code[1][-1] = float(min(spans[:2]) * 25 / 80)
    code[-1][1:] = center.tolist()
    return code


def rules(route, obs):
    try:
        return program.from_legacy(route.reconstruct(obs)[0])
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return None


def evaluate(job):
    index, case, source, output = job
    panel, group, truth, obs, edit = case
    path = output / f"{index:04d}.json"
    digest = camera.camera_digest(obs)
    if path.exists():
        row = read_unique(path)
        require(row["camera"] == digest, "changed evaluation case")
        return row
    if isinstance(source, Path):
        from formacad.models import program as network

        if not hasattr(evaluate, "model"):
            torch.set_num_threads(1)
            evaluate.model = network.load(source)
        try:
            raw = network.predict(evaluate.model, obs)
        except ValueError:
            raw = None
        try:
            fitted = program_fit.refine(raw, obs)[0] if raw else None
        except (ValueError, np.linalg.LinAlgError):
            fitted = None
        drafts = {"e": raw, "f": fitted}
    else:
        drafts = dict(
            a=FIXED, b=box(obs), c=source, d=rules(original, obs), revised=rules(stock_family, obs)
        )
    target_spans = spans(program.build(truth))
    row = dict(
        panel=panel,
        group=group,
        camera=digest,
        drafts=drafts,
        scores={name: score(truth, code, edit, target_spans) for name, code in drafts.items()},
    )
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(row, allow_nan=False))
    temp.replace(path)
    return row


def stats(rows):
    counts = {
        k: sum(int(row[k]) for row in rows) for k in ("executable", "exact", "reopened", "complete")
    }
    dims = defaultdict(list)
    for row in rows:
        for name, values in row["errors"].items():
            dims[name].extend(values)
    measured = [row["span_error_mm"] for row in rows if "span_error_mm" in row]
    return dict(
        span_n=len(measured),
        span_mae_mm=np.mean(measured, axis=0).tolist() if measured else None,
        n=len(rows),
        **counts,
        dimensions={name: [len(v), float(np.mean(v))] for name, v in dims.items()},
    )


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(list))
    require(len({r["camera"] for r in rows}) == len(rows) == 1056, "missing or repeated capture")
    for row in rows:
        for name, score_row in row["scores"].items():
            for label in (row["panel"], row["panel"] + "/" + row["group"]):
                groups[label][name].append(score_row)
    return {
        panel: {name: stats(values) for name, values in methods.items()}
        for panel, methods in groups.items()
    }


def gates(root):
    base = read_unique(root / "base" / "summary.json")
    reference = read_unique(root / "base" / "binding.json")
    results = {}
    for seed in SEEDS:
        binding = read_unique(root / str(seed) / "binding.json")
        require(
            all(binding[k] == reference[k] for k in ("count", "panel", "protocol")),
            "unpaired study arms",
        )
        model = read_unique(root / str(seed) / "summary.json")
        a = all(
            model[key]["f"]["complete"] + 0.05 * 192 >= base[key]["d"]["complete"]
            for key in ("anchor10", "mixed10")
        )
        b = all(
            row["executable"] >= 0.8 * 96 and row["exact"] >= base[key]["c"]["exact"] + 0.1 * 96
            for key in ("held10", "held30", "held50")
            for row in model[key].values()
        )
        results[seed] = dict(a=a, b=b)
    return dict(
        seeds=results,
        b=all(v["b"] for v in results.values()),
        c=base["mixed30"]["revised"]["executable"] >= 0.8 * 192,
    )


def tables(root):
    """Aggregate rates only. Seeds stay separate to expose variation."""
    base = read_unique(root / "base" / "summary.json")
    models = [read_unique(root / str(seed) / "summary.json") for seed in SEEDS]
    labels = [
        "constant",
        "bounding box",
        "retrieval",
        "Gen-53 rules",
        "raw network",
        "after solver",
    ]
    lines = []
    for panel in ("anchor10", "mixed10", "mixed30", "mixed50", "held10", "held30", "held50"):
        n = base[panel]["a"]["n"]
        lines.extend(
            [
                f"### {panel} · {n} attempts per method and seed",
                "",
                "| Rung | Executable | Exact features | STEP round-trip | Complete | XYZ span MAE (mm) |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )

        def cells(method, rows):
            def errors_text(row):
                return ", ".join(f"{x:.2f}" for x in row["span_mae_mm"]) if row["span_n"] else "—"

            counts = [
                " / ".join(str(row[key]) for row in rows)
                for key in ("executable", "exact", "reopened", "complete")
            ]
            return " | ".join([method, *counts, " / ".join(map(errors_text, rows))])

        for key, label in zip("abcdef", labels, strict=True):
            rows = [m[panel][key] for m in models] if key in "ef" else [base[panel][key]]
            lines.append("| " + cells(key + " · " + label, rows) + " |")
        row = base[panel]["revised"]
        lines.extend(
            [
                "",
                f"Revised rules returned {row['executable']}/{n}, matched {row['exact']} feature sets, reopened {row['reopened']} and completed {row['complete']}.",
                "",
            ]
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=["base", "gates", "tables", *map(str, SEEDS)])
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--count", type=int, choices=(100000, 200000), default=100000)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    os.umask(0o077)
    if args.arm == "tables":
        print(tables(args.root))
        return
    if args.arm == "gates":
        print(json.dumps(gates(args.root)))
        return
    out = args.root / args.arm
    if not out.exists():
        private_output(out)
    require(
        not any((p / ".git").exists() for p in (out.resolve(), *out.resolve().parents)),
        "private output only",
    )
    checkpoint = None if args.arm == "base" else args.models / (args.arm + ".pt")
    panel = list(frozen_panel(args.panel or (args.root / "panel")))
    digest = hashlib.sha256()
    for label, group, truth, obs, edit in panel:
        digest.update(
            json.dumps(
                [label, group, truth, camera.camera_digest(obs), edit], sort_keys=True
            ).encode()
        )
    from formacad.models import program as network

    protocol = hashlib.sha256()
    for path in (
        __file__,
        network.__file__,
        program_fit.__file__,
        program.__file__,
        programs.__file__,
    ):
        protocol.update(Path(path).read_bytes())
    if checkpoint:
        meta = torch.load(checkpoint, map_location="cpu", weights_only=True)["summary"]
        require(
            meta["programs"] == args.count and str(meta["seed"]) == args.arm, "wrong training run"
        )
    else:
        programs.verify(args.train, args.count)
    binding = dict(
        panel=digest.hexdigest(),
        protocol=protocol.hexdigest(),
        count=args.count,
        checkpoint=hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None,
    )
    config = out / "binding.json"
    if config.exists():
        require(read_unique(config) == binding, "changed study arm")
    else:
        config.write_text(json.dumps(binding))
    sources = (
        [checkpoint] * len(panel)
        if checkpoint
        else nearest(args.train, args.count, [case[3] for case in panel])
    )
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(
            pool.map(
                evaluate, ((i, panel[i], sources[i], out) for i in reversed(range(len(panel))))
            )
        )
    (out / "summary.json").write_text(json.dumps(summarize(rows), allow_nan=False))


if __name__ == "__main__":
    main()
